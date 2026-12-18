//! wgpu native GPU painter contexts and render-pass integration.
//!
//! # Errors
//!
//! On native targets every painter callback (`prepare`, `finish_prepare`,
//! `draw_in_pass`, and `paint`) runs inside a wgpu validation error scope.
//! Validation errors raised by device calls in the callback, such as creating
//! an invalid pipeline or buffer, are returned as the callback's error and show
//! up in [`gpui::GpuPainterStatus::last_error`] instead of the device's
//! uncaptured error handler, so they don't count as failed GPUI frames.
//!
//! Errors in commands *encoded* into a render pass or command encoder are not
//! reported by the scope: wgpu defers them to `CommandEncoder::finish`, where
//! they invalidate the whole frame's command buffer, just like a GPUI bug
//! would. Painters must only encode valid commands.
//!
//! On the web, error scopes resolve asynchronously, so painter errors fall
//! through to the device's uncaptured error handler.
//!
//! # Uploads
//!
//! `queue.write_buffer` and `queue.write_texture` are staged on the queue and
//! execute before *any* command recorded in the frame's encoder, regardless of
//! when they were called. A painter that draws several surfaces in one frame
//! must therefore not reuse one buffer region for different surfaces: every
//! draw would see the data written last. Give each surface its own region (for
//! example, an offset per surface into a larger buffer), or record ordered
//! copies into the encoder with `encoder.copy_buffer_to_buffer` or
//! `wgpu::util::StagingBelt`.
//!
//! # Shared-pass limits
//!
//! A [`gpui::GpuDrawMode::SharedPass`] surface whose bounds exceed the
//! device's `max_texture_dimension_2d` (the largest viewport wgpu accepts) is
//! not drawn; GPUI records an error for its painter instead. Use
//! [`gpui::GpuDrawMode::OwnPass`] and set your own viewport for such surfaces.

use anyhow::{Context as _, Result};
use gpui::{
    GpuBackend, GpuPaintContext, GpuPaintPreparation, GpuPaintSurface, GpuPaintTarget,
    GpuPassContext, GpuPreparationPhase, GpuPrepareContext, NativeGpuContextFamily,
    NativeGpuPassContextFamily, prepare_gpu_paints,
};

/// Native wgpu resources borrowed during [`gpui::GpuPainter::prepare`] and
/// [`gpui::GpuPainter::finish_prepare`].
///
/// Encode offscreen passes, compute work, or buffer copies into `encoder`, or
/// upload buffers/textures through `queue`. Never submit `encoder` or present
/// the surface.
pub struct WgpuPrepareContext<'a> {
    /// Geometry and inherited opacity of the surface being prepared.
    pub target: GpuPaintTarget,
    /// Resources must be created on this device.
    pub device: &'a wgpu::Device,
    /// Queue for buffer/texture uploads; never submit command buffers on it.
    pub queue: &'a wgpu::Queue,
    /// Command encoder executed before ordinary UI drawing begins.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Color format of the eventual window attachment.
    pub color_format: wgpu::TextureFormat,
}

/// Family tag for downcasting [`GpuPrepareContext`] to [`WgpuPrepareContext`].
pub enum WgpuPrepareContextFamily {}

impl NativeGpuContextFamily for WgpuPrepareContextFamily {
    type Context<'a> = WgpuPrepareContext<'a>;
}

/// Native wgpu drawing access inside GPUI's active UI render pass when
/// [`gpui::GpuDrawMode::SharedPass`] is selected.
///
/// GPUI sets the viewport to `target.bounds` and clips writes to
/// `target.scissor_rect()`. Match `color_format` and `depth_format` in your
/// render pipeline, preserve existing color, apply `target.opacity`, and leave
/// the pass open. GPUI restores its viewport, scissor, blend constant, stencil
/// reference, and global bind group afterwards, even on error.
pub struct WgpuDrawContext<'a, 'pass: 'a> {
    /// Geometry and inherited opacity of the surface being drawn.
    pub target: GpuPaintTarget,
    /// Resources must be created on this device.
    pub device: &'a wgpu::Device,
    /// Borrowed UI render pass.
    pub pass: &'a mut wgpu::RenderPass<'pass>,
    /// Color attachment format of the current pass.
    pub color_format: wgpu::TextureFormat,
    /// Depth attachment format bound on GPUI's current UI pass, if any.
    /// Shared-pass pipelines must declare a matching `depth_stencil` state
    /// (typically with `depth_write_enabled: Some(false)` and
    /// `depth_compare: Some(wgpu::CompareFunction::Always)`).
    pub depth_format: Option<wgpu::TextureFormat>,
}

/// Family tag for downcasting [`GpuPassContext`] to [`WgpuDrawContext`].
pub enum WgpuDrawContextFamily {}

impl NativeGpuPassContextFamily for WgpuDrawContextFamily {
    type Context<'a, 'pass>
        = WgpuDrawContext<'a, 'pass>
    where
        'pass: 'a;
}

/// Native wgpu resources borrowed during [`gpui::GpuPainter::paint`] when
/// [`gpui::GpuDrawMode::OwnPass`] is selected.
///
/// GPUI ends its active UI pass before invoking `paint` and resumes it
/// afterwards with `LoadOp::Load`. Create your own render pass(es) targeting
/// `color_target` with `LoadOp::Load` / `StoreOp::Store` to preserve existing
/// UI contents, obey `target.clip`, apply `target.opacity`, and drop all
/// render passes before returning.
pub struct WgpuPaintContext<'a> {
    /// Geometry and inherited opacity of the surface being drawn.
    pub target: GpuPaintTarget,
    /// Resources must be created on this device.
    pub device: &'a wgpu::Device,
    /// Queue for uploads; never submit command buffers on it.
    pub queue: &'a wgpu::Queue,
    /// Frame command encoder for independent passes; never finish or submit it.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Window color attachment view.
    pub color_target: &'a wgpu::TextureView,
    /// Color attachment format of `color_target`.
    pub color_format: wgpu::TextureFormat,
}

/// Family tag for downcasting [`GpuPaintContext`] to [`WgpuPaintContext`].
pub enum WgpuPaintContextFamily {}

impl NativeGpuContextFamily for WgpuPaintContextFamily {
    type Context<'a> = WgpuPaintContext<'a>;
}

/// Extension methods for borrowing [`WgpuPrepareContext`] from [`GpuPrepareContext`].
pub trait WgpuGpuPrepareContextExt<'a> {
    /// Returns the wgpu preparation context if this frame uses wgpu.
    fn as_wgpu(&mut self) -> Option<&mut WgpuPrepareContext<'a>>;

    /// Borrows the wgpu preparation context or returns an error.
    fn wgpu(&mut self) -> Result<&mut WgpuPrepareContext<'a>> {
        self.as_wgpu()
            .context("expected a wgpu GPU prepare context")
    }
}

impl<'a> WgpuGpuPrepareContextExt<'a> for GpuPrepareContext<'a> {
    fn as_wgpu(&mut self) -> Option<&mut WgpuPrepareContext<'a>> {
        self.downcast_mut::<WgpuPrepareContextFamily>()
    }
}

/// Extension methods for borrowing [`WgpuDrawContext`] from [`GpuPassContext`].
pub trait WgpuGpuPassContextExt<'a, 'pass: 'a> {
    /// Returns the wgpu shared-pass context if this frame uses wgpu.
    fn as_wgpu(&mut self) -> Option<&mut WgpuDrawContext<'a, 'pass>>;

    /// Borrows the wgpu shared-pass context or returns an error.
    fn wgpu(&mut self) -> Result<&mut WgpuDrawContext<'a, 'pass>> {
        self.as_wgpu().context("expected a wgpu GPU pass context")
    }
}

impl<'a, 'pass: 'a> WgpuGpuPassContextExt<'a, 'pass> for GpuPassContext<'a, 'pass> {
    fn as_wgpu(&mut self) -> Option<&mut WgpuDrawContext<'a, 'pass>> {
        self.downcast_mut::<WgpuDrawContextFamily>()
    }
}

/// Extension methods for borrowing [`WgpuPaintContext`] from [`GpuPaintContext`].
pub trait WgpuGpuPaintContextExt<'a> {
    /// Returns the wgpu independent-paint context if this frame uses wgpu.
    fn as_wgpu(&mut self) -> Option<&mut WgpuPaintContext<'a>>;

    /// Borrows the wgpu independent-paint context or returns an error.
    fn wgpu(&mut self) -> Result<&mut WgpuPaintContext<'a>> {
        self.as_wgpu().context("expected a wgpu GPU paint context")
    }
}

impl<'a> WgpuGpuPaintContextExt<'a> for GpuPaintContext<'a> {
    fn as_wgpu(&mut self) -> Option<&mut WgpuPaintContext<'a>> {
        self.downcast_mut::<WgpuPaintContextFamily>()
    }
}

pub(crate) fn prepare_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    color_format: wgpu::TextureFormat,
    surfaces: &[GpuPaintSurface],
    target_size: [u32; 2],
) -> GpuPaintPreparation {
    if surfaces.is_empty() {
        return GpuPaintPreparation::default();
    }
    prepare_gpu_paints(
        surfaces,
        target_size,
        1,
        GpuBackend::Wgpu.capabilities(),
        |painter, draw, target, phase| {
            let mut native = WgpuPrepareContext {
                target,
                device,
                queue,
                encoder,
                color_format,
            };
            with_validation_scope(device, || {
                GpuPrepareContext::with_native::<WgpuPrepareContextFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut native,
                    |context| match phase {
                        GpuPreparationPhase::Prepare => {
                            painter.prepare_erased(context, draw.data.as_ref())
                        }
                        GpuPreparationPhase::FinishPrepare => {
                            painter.finish_prepare_erased(context, draw.data.as_ref())
                        }
                    },
                )
            })
        },
    )
}

std::cfg_select! {
    target_family = "wasm" => {
        /// Runs a painter callback.
        ///
        /// WebGPU resolves error scopes asynchronously, after the frame has been
        /// submitted, so errors can't be attributed to the callback in time. They
        /// fall through to the device's uncaptured error handler instead.
        fn with_validation_scope(
            _device: &wgpu::Device,
            callback: impl FnOnce() -> Result<()>,
        ) -> Result<()> {
            callback()
        }
    }
    _ => {
        /// Runs a painter callback inside a validation error scope and returns
        /// any validation error it caused as the callback's error, so that it is
        /// recorded on the painter rather than reported as a failed frame.
        fn with_validation_scope(
            device: &wgpu::Device,
            callback: impl FnOnce() -> Result<()>,
        ) -> Result<()> {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let result = callback();
            // Native backends resolve the scope as soon as it is popped, so this
            // doesn't block.
            let validation_error = gpui::block_on(scope.pop());
            match (result, validation_error) {
                (result, None) => result,
                (Ok(()), Some(error)) => Err(anyhow::anyhow!("wgpu validation error: {error}")),
                (Err(error), Some(validation_error)) => {
                    Err(error.context(format!("wgpu validation error: {validation_error}")))
                }
            }
        }
    }
}

pub(crate) fn draw_in_pass<'pass>(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
    globals_bind_group: &wgpu::BindGroup,
    painter: &mut dyn gpui::ErasedGpuPainter,
    target: GpuPaintTarget,
    data: &dyn std::any::Any,
    pass: &mut wgpu::RenderPass<'pass>,
) -> Result<()> {
    let bounds = target.bounds;
    let max_dim = device.limits().max_texture_dimension_2d as f32;
    let max_pos = max_dim * 2.0;
    anyhow::ensure!(
        bounds.origin.x.0.is_finite()
            && bounds.origin.y.0.is_finite()
            && bounds.size.width.0.is_finite()
            && bounds.size.height.0.is_finite()
            && bounds.size.width.0 > 0.0
            && bounds.size.height.0 > 0.0
            && bounds.size.width.0 <= max_dim
            && bounds.size.height.0 <= max_dim
            && bounds.origin.x.0 >= -max_pos
            && bounds.origin.y.0 >= -max_pos
            && bounds.right().0 <= max_pos - 1.0
            && bounds.bottom().0 <= max_pos - 1.0,
        "GPU painter viewport exceeds the device's supported range: {bounds:?}"
    );
    let [left, top, width, height] = target.scissor_rect();
    pass.set_viewport(
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
        0.0,
        1.0,
    );
    pass.set_scissor_rect(left, top, width, height);

    let result = {
        let mut native = WgpuDrawContext {
            target,
            device,
            pass,
            color_format,
            depth_format,
        };
        with_validation_scope(device, || {
            GpuPassContext::with_native::<WgpuDrawContextFamily, _>(
                target,
                GpuBackend::Wgpu,
                &mut native,
                |context| painter.draw_in_pass_erased(context, data),
            )
        })
    };

    // Unconditionally restore UI render-pass state even if the callback failed.
    pass.set_viewport(
        0.0,
        0.0,
        target.size[0] as f32,
        target.size[1] as f32,
        0.0,
        1.0,
    );
    pass.set_scissor_rect(0, 0, target.size[0], target.size[1]);
    pass.set_blend_constant(wgpu::Color::TRANSPARENT);
    pass.set_stencil_reference(0);
    pass.set_bind_group(0, globals_bind_group, &[]);

    result
}

pub(crate) fn draw_own_pass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    color_target: &wgpu::TextureView,
    color_format: wgpu::TextureFormat,
    painter: &mut dyn gpui::ErasedGpuPainter,
    target: GpuPaintTarget,
    data: &dyn std::any::Any,
) -> Result<()> {
    let mut native = WgpuPaintContext {
        target,
        device,
        queue,
        encoder,
        color_target,
        color_format,
    };
    with_validation_scope(device, || {
        GpuPaintContext::with_native::<WgpuPaintContextFamily, _>(
            target,
            GpuBackend::Wgpu,
            &mut native,
            |context| painter.paint_erased(context, data),
        )
    })
}

// These tests drive a full headless app, which needs `gpui/test-support`.
#[cfg(all(test, feature = "test-support", not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::WgpuHeadlessRenderer;
    use gpui::{
        AppContext as _, GpuDrawMode, GpuPainter, GpuPainterHandle, HeadlessAppContext,
        ParentElement as _, Styled as _, px, rgb, size,
    };
    use std::sync::Arc;

    struct WgslSnap {
        mode: GpuDrawMode,
        color: [f32; 4],
        fail: bool,
    }

    #[derive(Default)]
    struct WgslSolidPainter {
        shared_pipeline: Option<wgpu::RenderPipeline>,
        own_pipeline: Option<wgpu::RenderPipeline>,
        uniform_buffer: Option<wgpu::Buffer>,
        bind_group: Option<wgpu::BindGroup>,
        bind_group_layout: Option<wgpu::BindGroupLayout>,
    }

    impl WgslSolidPainter {
        const WGSL: &'static str = r#"
            @group(0) @binding(0) var<uniform> u_color: vec4<f32>;

            @vertex
            fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                var pos = array<vec2<f32>, 3>(
                    vec2(-1.0, -1.0),
                    vec2(3.0, -1.0),
                    vec2(-1.0, 3.0),
                );
                return vec4(pos[vid], 0.0, 1.0);
            }

            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return u_color;
            }
        "#;

        fn ensure_uniforms(&mut self, device: &wgpu::Device) {
            if self.uniform_buffer.is_some() {
                return;
            }
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wgsl_solid_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgsl_solid_color"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wgsl_solid_bg"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.bind_group_layout = Some(layout);
            self.uniform_buffer = Some(buffer);
            self.bind_group = Some(bind_group);
        }

        fn build_pipeline(
            device: &wgpu::Device,
            layout: &wgpu::BindGroupLayout,
            color_format: wgpu::TextureFormat,
            depth_format: Option<wgpu::TextureFormat>,
        ) -> wgpu::RenderPipeline {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wgsl_solid_shader"),
                source: wgpu::ShaderSource::Wgsl(Self::WGSL.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wgsl_solid_pl"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wgsl_solid_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        }
    }

    impl GpuPainter for WgslSolidPainter {
        type Snapshot = WgslSnap;

        fn supports_backend(&self, backend: GpuBackend) -> bool {
            backend == GpuBackend::Wgpu
        }

        fn prepare(
            &mut self,
            context: &mut GpuPrepareContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let wgpu = context.wgpu()?;
            self.ensure_uniforms(wgpu.device);
            let mut color = snapshot.color;
            color[3] *= wgpu.target.opacity;
            wgpu.queue.write_buffer(
                self.uniform_buffer.as_ref().unwrap(),
                0,
                bytemuck::cast_slice(&color),
            );
            Ok(())
        }

        fn draw_mode(
            &self,
            _capabilities: gpui::GpuCapabilities,
            snapshot: &Self::Snapshot,
        ) -> GpuDrawMode {
            snapshot.mode
        }

        fn draw_in_pass(
            &mut self,
            context: &mut GpuPassContext<'_, '_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let wgpu = context.wgpu()?;
            let pipeline = self.shared_pipeline.get_or_insert_with(|| {
                Self::build_pipeline(
                    wgpu.device,
                    self.bind_group_layout.as_ref().unwrap(),
                    wgpu.color_format,
                    wgpu.depth_format,
                )
            });
            wgpu.pass.set_pipeline(pipeline);
            wgpu.pass
                .set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            wgpu.pass.draw(0..3, 0..1);
            if snapshot.fail {
                // Deliberately dirty pass state to verify restoration.
                wgpu.pass.set_viewport(0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
                wgpu.pass.set_scissor_rect(0, 0, 1, 1);
                anyhow::bail!("simulated shared-pass error after drawing");
            }
            Ok(())
        }

        fn paint(
            &mut self,
            context: &mut GpuPaintContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let wgpu = context.wgpu()?;
            let pipeline = self.own_pipeline.get_or_insert_with(|| {
                Self::build_pipeline(
                    wgpu.device,
                    self.bind_group_layout.as_ref().unwrap(),
                    wgpu.color_format,
                    None,
                )
            });
            let [left, top, width, height] = wgpu.target.scissor_rect();
            let mut pass = wgpu.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wgsl_own_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: wgpu.color_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_viewport(
                wgpu.target.bounds.origin.x.0,
                wgpu.target.bounds.origin.y.0,
                wgpu.target.bounds.size.width.0,
                wgpu.target.bounds.size.height.0,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(left, top, width, height);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            pass.draw(0..3, 0..1);
            if snapshot.fail {
                anyhow::bail!("simulated own-pass error");
            }
            Ok(())
        }

        fn reset(&mut self, _reason: gpui::GpuResetReason) {
            self.shared_pipeline = None;
            self.own_pipeline = None;
            self.uniform_buffer = None;
            self.bind_group = None;
            self.bind_group_layout = None;
        }
    }

    #[test]
    fn custom_wgsl_shared_and_own_pass_preserve_opaque_hud_and_restore_state() -> Result<()> {
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );
        let shared_handle_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<WgslSnap>>>> =
            Arc::default();
        let own_handle_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<WgslSnap>>>> =
            Arc::default();
        let shared_slot_clone = Arc::clone(&shared_handle_slot);
        let own_slot_clone = Arc::clone(&own_handle_slot);

        struct DualViewportView {
            shared: GpuPainterHandle<WgslSnap>,
            own: GpuPainterHandle<WgslSnap>,
        }
        impl gpui::Render for DualViewportView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let shared = self.shared.clone();
                let own = self.own.clone();
                gpui::div()
                    .size(px(80.0))
                    .bg(rgb(0x202020))
                    .relative()
                    // Left viewport: SharedPass (blue), simulates error after draw
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(4.0))
                            .top(px(8.0))
                            .size(px(30.0))
                            .overflow_hidden()
                            .child(
                                gpui::canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        window
                                            .paint_gpu(
                                                bounds,
                                                &shared,
                                                Arc::new(WgslSnap {
                                                    mode: GpuDrawMode::SharedPass,
                                                    color: [0.0, 0.0, 1.0, 1.0],
                                                    fail: true,
                                                }),
                                            )
                                            .unwrap();
                                    },
                                )
                                .size(px(50.0)),
                            ),
                    )
                    // Right viewport: OwnPass (red)
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(44.0))
                            .top(px(8.0))
                            .size(px(30.0))
                            .overflow_hidden()
                            .child(
                                gpui::canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        window
                                            .paint_gpu(
                                                bounds,
                                                &own,
                                                Arc::new(WgslSnap {
                                                    mode: GpuDrawMode::OwnPass,
                                                    color: [1.0, 0.0, 0.0, 1.0],
                                                    fail: false,
                                                }),
                                            )
                                            .unwrap();
                                    },
                                )
                                .size(px(50.0)),
                            ),
                    )
                    // Opaque green HUD bar spanning across BOTH viewports
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(12.0))
                            .top(px(20.0))
                            .w(px(56.0))
                            .h(px(10.0))
                            .bg(rgb(0x00ff00)),
                    )
            }
        }

        let window = cx.open_window(size(px(80.0), px(80.0)), move |window, cx| {
            let shared = window
                .register_gpu_painter(WgslSolidPainter::default())
                .expect("register wgpu shared painter");
            let own = window
                .register_gpu_painter(WgslSolidPainter::default())
                .expect("register wgpu own painter");
            *shared_slot_clone.lock() = Some(shared.clone());
            *own_slot_clone.lock() = Some(own.clone());
            cx.new(|_| DualViewportView { shared, own })
        })?;

        let image = cx.capture_screenshot(window.into())?;
        let scale = image.width() / 80;
        assert!(scale >= 1);

        // Background
        let bg = image.get_pixel(2 * scale, 2 * scale).0;
        assert_eq!([bg[0], bg[1], bg[2]], [0x20, 0x20, 0x20]);

        // Left viewport (SharedPass): pure blue
        let left_vp = image.get_pixel(10 * scale, 12 * scale).0;
        assert_eq!([left_vp[0], left_vp[1], left_vp[2]], [0x00, 0x00, 0xff]);

        // Right viewport (OwnPass): pure red
        let right_vp = image.get_pixel(50 * scale, 12 * scale).0;
        assert_eq!([right_vp[0], right_vp[1], right_vp[2]], [0xff, 0x00, 0x00]);

        // Opaque HUD above SharedPass viewport: pure green
        let hud_left = image.get_pixel(18 * scale, 24 * scale).0;
        assert_eq!([hud_left[0], hud_left[1], hud_left[2]], [0x00, 0xff, 0x00]);

        // Opaque HUD above OwnPass viewport: pure green
        let hud_right = image.get_pixel(56 * scale, 24 * scale).0;
        assert_eq!(
            [hud_right[0], hud_right[1], hud_right[2]],
            [0x00, 0xff, 0x00]
        );

        // Clipped region between the two viewports: dark gray background
        let gap = image.get_pixel(39 * scale, 12 * scale).0;
        assert_eq!([gap[0], gap[1], gap[2]], [0x20, 0x20, 0x20]);

        let shared_status = shared_handle_slot.lock().as_ref().unwrap().status();
        assert_eq!(shared_status.encoded, 0);
        assert!(
            shared_status
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("simulated shared-pass error"))
        );
        let own_status = own_handle_slot.lock().as_ref().unwrap().status();
        assert_eq!(own_status.encoded, 1);
        assert!(own_status.last_error.is_none());

        Ok(())
    }

    #[test]
    fn gpu_paint_only_scene_with_failed_prepare_still_clears_framebuffer() -> Result<()> {
        struct FailingPreparePainter;
        impl GpuPainter for FailingPreparePainter {
            type Snapshot = ();
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::Wgpu
            }
            fn prepare(&mut self, _: &mut GpuPrepareContext<'_>, _: &()) -> Result<()> {
                anyhow::bail!("prepare failed intentionally")
            }
            fn reset(&mut self, _: gpui::GpuResetReason) {}
        }

        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );

        struct OnlyGpuView {
            handle: GpuPainterHandle<()>,
        }
        impl gpui::Render for OnlyGpuView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                gpui::canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        window.paint_gpu(bounds, &handle, Arc::new(())).unwrap();
                    },
                )
                .size(px(32.0))
            }
        }

        let window = cx.open_window(size(px(32.0), px(32.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(FailingPreparePainter)
                .expect("register painter");
            cx.new(|_| OnlyGpuView { handle })
        })?;

        let image = cx.capture_screenshot(window.into())?;
        let px_val = image.get_pixel(8, 8).0;
        // Headless wgpu clears to opaque black.
        assert_eq!(px_val, [0, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn offscreen_msaa_prepare_reuses_cache_and_composites_with_opacity() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        struct OffscreenSnap {
            version: u32,
            color: [f64; 4],
        }

        struct OffscreenMsaaPainter {
            bgl: Option<wgpu::BindGroupLayout>,
            sampler: Option<wgpu::Sampler>,
            opacity_buf: Option<wgpu::Buffer>,
            comp_pipeline: Option<wgpu::RenderPipeline>,
            msaa_view: Option<wgpu::TextureView>,
            resolved_view: Option<wgpu::TextureView>,
            comp_bg: Option<wgpu::BindGroup>,
            cached_version: Option<u32>,
            offscreen_renders: Arc<AtomicUsize>,
            cache_hits: Arc<AtomicUsize>,
        }

        impl GpuPainter for OffscreenMsaaPainter {
            type Snapshot = OffscreenSnap;

            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::Wgpu
            }

            fn prepare(
                &mut self,
                context: &mut GpuPrepareContext<'_>,
                snapshot: &Self::Snapshot,
            ) -> Result<()> {
                let wgpu = context.wgpu()?;
                if self.bgl.is_none() {
                    let bgl =
                        wgpu.device
                            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("offscreen_test_bgl"),
                                entries: &[
                                    wgpu::BindGroupLayoutEntry {
                                        binding: 0,
                                        visibility: wgpu::ShaderStages::FRAGMENT,
                                        ty: wgpu::BindingType::Texture {
                                            sample_type: wgpu::TextureSampleType::Float {
                                                filterable: true,
                                            },
                                            view_dimension: wgpu::TextureViewDimension::D2,
                                            multisampled: false,
                                        },
                                        count: None,
                                    },
                                    wgpu::BindGroupLayoutEntry {
                                        binding: 1,
                                        visibility: wgpu::ShaderStages::FRAGMENT,
                                        ty: wgpu::BindingType::Sampler(
                                            wgpu::SamplerBindingType::Filtering,
                                        ),
                                        count: None,
                                    },
                                    wgpu::BindGroupLayoutEntry {
                                        binding: 2,
                                        visibility: wgpu::ShaderStages::FRAGMENT,
                                        ty: wgpu::BindingType::Buffer {
                                            ty: wgpu::BufferBindingType::Uniform,
                                            has_dynamic_offset: false,
                                            min_binding_size: None,
                                        },
                                        count: None,
                                    },
                                ],
                            });
                    let sampler = wgpu
                        .device
                        .create_sampler(&wgpu::SamplerDescriptor::default());
                    let opacity_buf = wgpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("offscreen_test_opacity"),
                        size: 16,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let extent = wgpu::Extent3d {
                        width: 32,
                        height: 32,
                        depth_or_array_layers: 1,
                    };
                    let msaa = wgpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("offscreen_test_msaa"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 4,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu.color_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    let resolved = wgpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("offscreen_test_resolved"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu.color_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    let resolved_view =
                        resolved.create_view(&wgpu::TextureViewDescriptor::default());
                    let comp_bg = wgpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("offscreen_test_bg"),
                        layout: &bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&resolved_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: opacity_buf.as_entire_binding(),
                            },
                        ],
                    });
                    self.bgl = Some(bgl);
                    self.sampler = Some(sampler);
                    self.opacity_buf = Some(opacity_buf);
                    self.msaa_view =
                        Some(msaa.create_view(&wgpu::TextureViewDescriptor::default()));
                    self.resolved_view = Some(resolved_view);
                    self.comp_bg = Some(comp_bg);
                }

                let opacity = [wgpu.target.opacity, 0.0_f32, 0.0, 0.0];
                wgpu.queue.write_buffer(
                    self.opacity_buf.as_ref().unwrap(),
                    0,
                    bytemuck::cast_slice(&opacity),
                );

                if self.cached_version == Some(snapshot.version) {
                    self.cache_hits.fetch_add(1, Ordering::SeqCst);
                    return Ok(());
                }

                let _pass = wgpu.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("offscreen_msaa_clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: self.msaa_view.as_ref().unwrap(),
                        resolve_target: self.resolved_view.as_ref(),
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: snapshot.color[0],
                                g: snapshot.color[1],
                                b: snapshot.color[2],
                                a: snapshot.color[3],
                            }),
                            store: wgpu::StoreOp::Discard,
                        },
                    })],
                    ..Default::default()
                });
                self.cached_version = Some(snapshot.version);
                self.offscreen_renders.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }

            fn draw_mode(
                &self,
                _capabilities: gpui::GpuCapabilities,
                _snapshot: &Self::Snapshot,
            ) -> GpuDrawMode {
                GpuDrawMode::SharedPass
            }

            fn draw_in_pass(
                &mut self,
                context: &mut GpuPassContext<'_, '_>,
                _snapshot: &Self::Snapshot,
            ) -> Result<()> {
                let wgpu = context.wgpu()?;
                let pipeline = self.comp_pipeline.get_or_insert_with(|| {
                    let shader = wgpu
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("offscreen_comp_shader"),
                            source: wgpu::ShaderSource::Wgsl(
                                r#"
                                @group(0) @binding(0) var u_tex: texture_2d<f32>;
                                @group(0) @binding(1) var u_samp: sampler;
                                @group(0) @binding(2) var<uniform> u_opacity: vec4<f32>;
                                struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
                                @vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
                                    var pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                                    var o: VsOut;
                                    o.pos = vec4(pos[vid], 0.0, 1.0);
                                    o.uv = vec2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
                                    return o;
                                }
                                @fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
                                    return textureSample(u_tex, u_samp, i.uv) * u_opacity.x;
                                }
                                "#
                                .into(),
                            ),
                        });
                    let pl = wgpu
                        .device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("offscreen_comp_pl"),
                            bind_group_layouts: &[Some(self.bgl.as_ref().unwrap())],
                            immediate_size: 0,
                        });
                    wgpu.device
                        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some("offscreen_comp_pipeline"),
                            layout: Some(&pl),
                            vertex: wgpu::VertexState {
                                module: &shader,
                                entry_point: Some("vs_main"),
                                buffers: &[],
                                compilation_options: Default::default(),
                            },
                            fragment: Some(wgpu::FragmentState {
                                module: &shader,
                                entry_point: Some("fs_main"),
                                targets: &[Some(wgpu::ColorTargetState {
                                    format: wgpu.color_format,
                                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                                    write_mask: wgpu::ColorWrites::ALL,
                                })],
                                compilation_options: Default::default(),
                            }),
                            primitive: Default::default(),
                            depth_stencil: wgpu.depth_format.map(|format| {
                                wgpu::DepthStencilState {
                                    format,
                                    depth_write_enabled: Some(false),
                                    depth_compare: Some(wgpu::CompareFunction::Always),
                                    stencil: wgpu::StencilState::default(),
                                    bias: wgpu::DepthBiasState::default(),
                                }
                            }),
                            multisample: Default::default(),
                            multiview_mask: None,
                            cache: None,
                        })
                });
                wgpu.pass.set_pipeline(pipeline);
                wgpu.pass
                    .set_bind_group(0, self.comp_bg.as_ref().unwrap(), &[]);
                wgpu.pass.draw(0..3, 0..1);
                Ok(())
            }

            fn reset(&mut self, _: gpui::GpuResetReason) {
                self.cached_version = None;
            }
        }

        let renders = Arc::new(AtomicUsize::new(0));
        let hits = Arc::new(AtomicUsize::new(0));
        let renders_c = Arc::clone(&renders);
        let hits_c = Arc::clone(&hits);

        struct OffscreenView {
            handle: GpuPainterHandle<OffscreenSnap>,
            opacity: f32,
        }
        impl gpui::Render for OffscreenView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                gpui::div().size(px(48.0)).bg(rgb(0x000000)).child(
                    gpui::div().size_full().opacity(self.opacity).child(
                        gpui::canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                window
                                    .paint_gpu(
                                        bounds,
                                        &handle,
                                        Arc::new(OffscreenSnap {
                                            version: 1,
                                            color: [200.0 / 255.0, 0.0, 0.0, 1.0],
                                        }),
                                    )
                                    .unwrap();
                            },
                        )
                        .size_full(),
                    ),
                )
            }
        }

        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(48.0), px(48.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(OffscreenMsaaPainter {
                    bgl: None,
                    sampler: None,
                    opacity_buf: None,
                    comp_pipeline: None,
                    msaa_view: None,
                    resolved_view: None,
                    comp_bg: None,
                    cached_version: None,
                    offscreen_renders: renders_c,
                    cache_hits: hits_c,
                })
                .expect("register wgpu offscreen MSAA painter");
            cx.new(|_| OffscreenView {
                handle,
                opacity: 1.0,
            })
        })?;

        let frame1 = cx.capture_screenshot(window.into())?;
        let p1 = frame1.get_pixel(16, 16).0;
        assert!((p1[0] as i32 - 200).abs() <= 2 && p1[1] == 0 && p1[2] == 0);
        assert_eq!(renders.load(Ordering::SeqCst), 1);
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        window.update(&mut cx, |view, _, cx| {
            view.opacity = 0.5;
            cx.notify();
        })?;
        let frame2 = cx.capture_screenshot(window.into())?;
        let p2 = frame2.get_pixel(16, 16).0;
        assert!((p2[0] as i32 - 100).abs() <= 3 && p2[1] == 0 && p2[2] == 0);
        assert_eq!(renders.load(Ordering::SeqCst), 1);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn own_pass_as_first_batch_clears_background_and_supports_hud_above() -> Result<()> {
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );

        struct FirstOwnPassView {
            handle: GpuPainterHandle<WgslSnap>,
        }
        impl gpui::Render for FirstOwnPassView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                // No background quad before the OwnPass viewport!
                gpui::div()
                    .size(px(64.0))
                    .relative()
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(16.0))
                            .top(px(16.0))
                            .size(px(32.0))
                            .child(
                                gpui::canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        window
                                            .paint_gpu(
                                                bounds,
                                                &handle,
                                                Arc::new(WgslSnap {
                                                    mode: GpuDrawMode::OwnPass,
                                                    color: [0.0, 0.0, 1.0, 1.0],
                                                    fail: false,
                                                }),
                                            )
                                            .unwrap();
                                    },
                                )
                                .size_full(),
                            ),
                    )
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(24.0))
                            .top(px(24.0))
                            .size(px(16.0))
                            .bg(rgb(0x00ff00)),
                    )
            }
        }

        let window = cx.open_window(size(px(64.0), px(64.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(WgslSolidPainter::default())
                .expect("register painter");
            cx.new(|_| FirstOwnPassView { handle })
        })?;

        let image = cx.capture_screenshot(window.into())?;
        let scale = image.width() / 64;
        assert_eq!(image.get_pixel(4 * scale, 4 * scale).0, [0, 0, 0, 255]);
        let vp = image.get_pixel(18 * scale, 18 * scale).0;
        assert_eq!([vp[0], vp[1], vp[2]], [0x00, 0x00, 0xff]);
        let hud = image.get_pixel(30 * scale, 30 * scale).0;
        assert_eq!([hud[0], hud[1], hud[2]], [0x00, 0xff, 0x00]);
        Ok(())
    }

    #[test]
    fn rejects_unsupported_backend_validates_shared_viewport_and_resets_on_drop() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct D3D11OnlyPainter;
        impl GpuPainter for D3D11OnlyPainter {
            type Snapshot = ();
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::D3D11
            }
            fn reset(&mut self, _: gpui::GpuResetReason) {}
        }

        struct ResetTrackingSharedPainter {
            resets: Arc<AtomicUsize>,
        }
        impl GpuPainter for ResetTrackingSharedPainter {
            type Snapshot = ();
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::Wgpu
            }
            fn draw_mode(&self, _: gpui::GpuCapabilities, _: &()) -> GpuDrawMode {
                GpuDrawMode::SharedPass
            }
            fn draw_in_pass(&mut self, _: &mut GpuPassContext<'_, '_>, _: &()) -> Result<()> {
                Ok(())
            }
            fn reset(&mut self, reason: gpui::GpuResetReason) {
                assert_eq!(reason, gpui::GpuResetReason::WindowDestroyed);
                self.resets.fetch_add(1, Ordering::SeqCst);
            }
        }

        let resets = Arc::new(AtomicUsize::new(0));
        let resets_c = Arc::clone(&resets);
        let handle_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<()>>>> = Arc::default();
        let handle_slot_c = Arc::clone(&handle_slot);

        struct HugeSharedView {
            handle: GpuPainterHandle<()>,
        }
        impl gpui::Render for HugeSharedView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                gpui::div()
                    .size(px(32.0))
                    .bg(rgb(0x101010))
                    .overflow_hidden()
                    .child(
                        gpui::canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                window.paint_gpu(bounds, &handle, Arc::new(())).unwrap();
                            },
                        )
                        // Exceeds max_texture_dimension_2d on typical GPUs (e.g. 16384 / 32768)
                        .w(px(1_000_000.0))
                        .h(px(32.0)),
                    )
            }
        }

        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(32.0), px(32.0)), move |window, cx| {
            assert!(window.register_gpu_painter(D3D11OnlyPainter).is_err());
            let handle = window
                .register_gpu_painter(ResetTrackingSharedPainter { resets: resets_c })
                .expect("register wgpu painter");
            *handle_slot_c.lock() = Some(handle.clone());
            cx.new(|_| HugeSharedView { handle })
        })?;

        let image = cx.capture_screenshot(window.into())?;
        let bg = image.get_pixel(8, 8).0;
        assert_eq!([bg[0], bg[1], bg[2]], [0x10, 0x10, 0x10]);

        let status = handle_slot.lock().as_ref().unwrap().status();
        assert_eq!(status.encoded, 0);
        assert!(
            status
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("supported range"))
        );

        drop(cx);
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn painter_validation_errors_are_recorded_on_the_painter_not_the_frame() -> Result<()> {
        #[derive(Clone, Copy, PartialEq)]
        enum FailIn {
            Prepare,
            FinishPrepare,
            DrawInPass,
            Paint,
        }

        /// Creates a buffer that is invalid without `MAPPABLE_PRIMARY_BUFFERS`,
        /// which raises a device validation error.
        fn create_invalid_buffer(device: &wgpu::Device) {
            let _ = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("invalid_painter_buffer"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE,
                mapped_at_creation: false,
            });
        }

        struct InvalidResourcePainter;
        impl GpuPainter for InvalidResourcePainter {
            type Snapshot = FailIn;
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::Wgpu
            }
            fn prepare(
                &mut self,
                context: &mut GpuPrepareContext<'_>,
                fail: &FailIn,
            ) -> Result<()> {
                if *fail == FailIn::Prepare {
                    create_invalid_buffer(context.wgpu()?.device);
                }
                Ok(())
            }
            fn finish_prepare(
                &mut self,
                context: &mut GpuPrepareContext<'_>,
                fail: &FailIn,
            ) -> Result<()> {
                if *fail == FailIn::FinishPrepare {
                    create_invalid_buffer(context.wgpu()?.device);
                }
                Ok(())
            }
            fn draw_mode(&self, _: gpui::GpuCapabilities, fail: &FailIn) -> GpuDrawMode {
                if *fail == FailIn::Paint {
                    GpuDrawMode::OwnPass
                } else {
                    GpuDrawMode::SharedPass
                }
            }
            fn draw_in_pass(
                &mut self,
                context: &mut GpuPassContext<'_, '_>,
                fail: &FailIn,
            ) -> Result<()> {
                if *fail == FailIn::DrawInPass {
                    create_invalid_buffer(context.wgpu()?.device);
                }
                Ok(())
            }
            fn paint(&mut self, context: &mut GpuPaintContext<'_>, fail: &FailIn) -> Result<()> {
                if *fail == FailIn::Paint {
                    create_invalid_buffer(context.wgpu()?.device);
                }
                Ok(())
            }
            fn reset(&mut self, _: gpui::GpuResetReason) {}
        }

        const CASES: [FailIn; 4] = [
            FailIn::Prepare,
            FailIn::FinishPrepare,
            FailIn::DrawInPass,
            FailIn::Paint,
        ];

        struct InvalidResourceView {
            handles: Vec<GpuPainterHandle<FailIn>>,
        }
        impl gpui::Render for InvalidResourceView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                gpui::div()
                    .size(px(64.0))
                    .bg(rgb(0x303030))
                    .flex()
                    .children(self.handles.iter().zip(CASES).map(|(handle, fail)| {
                        let handle = handle.clone();
                        gpui::canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                window.paint_gpu(bounds, &handle, Arc::new(fail)).unwrap();
                            },
                        )
                        .size(px(16.0))
                    }))
            }
        }

        let handles_slot: Arc<parking_lot::Mutex<Vec<GpuPainterHandle<FailIn>>>> = Arc::default();
        let handles_slot_c = Arc::clone(&handles_slot);
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(64.0), px(64.0)), move |window, cx| {
            let handles: Vec<_> = CASES
                .iter()
                .map(|_| {
                    window
                        .register_gpu_painter(InvalidResourcePainter)
                        .expect("register painter")
                })
                .collect();
            *handles_slot_c.lock() = handles.clone();
            cx.new(|_| InvalidResourceView { handles })
        })?;

        // The headless renderer fails a frame when the device reported an
        // uncaptured error since the previous frame, so render twice.
        cx.capture_screenshot(window.into())?;
        window.update(&mut cx, |_, _, cx| cx.notify())?;
        let image = cx.capture_screenshot(window.into())?;
        let scale = image.width() / 64;
        let bg = image.get_pixel(60 * scale, 60 * scale).0;
        assert_eq!([bg[0], bg[1], bg[2]], [0x30, 0x30, 0x30]);

        for handle in handles_slot.lock().iter() {
            let status = handle.status();
            assert_eq!(status.encoded, 0);
            assert!(
                status
                    .last_error
                    .as_deref()
                    .is_some_and(|e| e.contains("wgpu validation error")),
                "unexpected status: {status:?}"
            );
        }
        Ok(())
    }
}
