//! Metal (`objc2-metal`) native GPU painter contexts and encoder integration.

use anyhow::{Context as _, Result};
use gpui::{
    GpuBackend, GpuPaintContext, GpuPaintPreparation, GpuPaintSurface, GpuPaintTarget,
    GpuPassContext, GpuPreparationPhase, GpuPrepareContext, GpuViewport, NativeGpuContextFamily,
    NativeGpuPassContextFamily, prepare_gpu_paints,
};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLDevice, MTLPixelFormat, MTLRenderCommandEncoder, MTLTexture,
};

/// Native Metal resources borrowed during [`gpui::GpuPainter::prepare`] and
/// [`gpui::GpuPainter::finish_prepare`].
///
/// Encode offscreen passes, compute work, or blits into `command_buffer`.
/// Never commit `command_buffer` or leave a command encoder active on return.
pub struct MetalPrepareContext<'a> {
    /// Geometry and inherited opacity of the surface being prepared.
    pub target: GpuPaintTarget,
    /// Resources must be created on this Metal device.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// Frame command buffer executed before ordinary UI drawing begins.
    pub command_buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    /// Pixel format of the eventual window color attachment.
    pub color_format: MTLPixelFormat,
}

/// Family tag for downcasting [`GpuPrepareContext`] to [`MetalPrepareContext`].
pub enum MetalPrepareContextFamily {}

impl NativeGpuContextFamily for MetalPrepareContextFamily {
    type Context<'a> = MetalPrepareContext<'a>;
}

/// Native Metal drawing access inside GPUI's active UI render pass when
/// [`gpui::GpuDrawMode::SharedPass`] is selected.
///
/// GPUI sets the viewport to `viewport.rect`, the part of `target.bounds`
/// inside the render target, and clips writes to `target.scissor_rect()`.
/// Apply `viewport`'s clip-space remap in your vertex shader
/// (`clip.xy = clip.xy * clip_scale + clip_offset * clip.w`) so geometry lands
/// where a viewport covering all of `target.bounds` would put it; the remap is
/// the identity unless the surface is partly outside the window. Match
/// `color_format` and `depth_format` in your `MTLRenderPipelineDescriptor`,
/// preserve existing color, apply `target.opacity`, and do not end the
/// encoder. GPUI restores its encoder state afterwards, even on error.
pub struct MetalDrawContext<'a> {
    /// Geometry and inherited opacity of the surface being drawn.
    pub target: GpuPaintTarget,
    /// The viewport GPUI set on `encoder`, from
    /// [`GpuPaintTarget::clamped_viewport`]. If you set your own viewport,
    /// keep it inside the render target.
    pub viewport: GpuViewport,
    /// Resources must be created on this Metal device.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// Borrowed UI render command encoder.
    pub encoder: &'a ProtocolObject<dyn MTLRenderCommandEncoder>,
    /// Color attachment pixel format of the current pass.
    pub color_format: MTLPixelFormat,
    /// Depth attachment pixel format bound on GPUI's current UI pass.
    pub depth_format: MTLPixelFormat,
}

/// Family tag for downcasting [`GpuPassContext`] to [`MetalDrawContext`].
pub enum MetalDrawContextFamily {}

impl NativeGpuPassContextFamily for MetalDrawContextFamily {
    type Context<'a, 'pass>
        = MetalDrawContext<'a>
    where
        'pass: 'a;
}

/// Native Metal resources borrowed during [`gpui::GpuPainter::paint`] when
/// [`gpui::GpuDrawMode::OwnPass`] is selected.
///
/// GPUI ends its active UI render encoder before invoking `paint` and resumes
/// UI rendering afterwards with `MTLLoadAction::Load`. Use `Load`/`Store` on
/// `color_target` to preserve existing UI contents, obey `target.clip`, apply
/// `target.opacity`, and call `endEncoding` on any encoder you create before
/// returning.
///
/// Metal requires viewports to lie inside the render target, but
/// `target.bounds` extends past it when the surface is partly scrolled out of
/// the window. When encoding to `color_target`, set the viewport from
/// [`GpuPaintTarget::clamped_viewport`] and apply its clip-space remap in your
/// vertex shader.
pub struct MetalPaintContext<'a> {
    /// Geometry and inherited opacity of the surface being drawn.
    pub target: GpuPaintTarget,
    /// Resources must be created on this Metal device.
    pub device: &'a ProtocolObject<dyn MTLDevice>,
    /// Frame command buffer; never commit it.
    pub command_buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    /// Window color attachment texture.
    ///
    /// Use it only as a render pass color attachment: window drawables are
    /// `framebufferOnly` in release builds, so they can't be sampled, read, or
    /// used in blits.
    pub color_target: &'a ProtocolObject<dyn MTLTexture>,
    /// Pixel format of `color_target`.
    pub color_format: MTLPixelFormat,
}

/// Family tag for downcasting [`GpuPaintContext`] to [`MetalPaintContext`].
pub enum MetalPaintContextFamily {}

impl NativeGpuContextFamily for MetalPaintContextFamily {
    type Context<'a> = MetalPaintContext<'a>;
}

/// Extension methods for borrowing [`MetalPrepareContext`] from [`GpuPrepareContext`].
pub trait MetalGpuPrepareContextExt<'a> {
    /// Returns the Metal preparation context if this frame uses Metal.
    fn as_metal(&mut self) -> Option<&mut MetalPrepareContext<'a>>;

    /// Borrows the Metal preparation context or returns an error.
    fn metal(&mut self) -> Result<&mut MetalPrepareContext<'a>> {
        self.as_metal()
            .context("expected a Metal GPU prepare context")
    }
}

impl<'a> MetalGpuPrepareContextExt<'a> for GpuPrepareContext<'a> {
    fn as_metal(&mut self) -> Option<&mut MetalPrepareContext<'a>> {
        self.downcast_mut::<MetalPrepareContextFamily>()
    }
}

/// Extension methods for borrowing [`MetalDrawContext`] from [`GpuPassContext`].
pub trait MetalGpuPassContextExt<'a, 'pass: 'a> {
    /// Returns the Metal shared-pass context if this frame uses Metal.
    fn as_metal(&mut self) -> Option<&mut MetalDrawContext<'a>>;

    /// Borrows the Metal shared-pass context or returns an error.
    fn metal(&mut self) -> Result<&mut MetalDrawContext<'a>> {
        self.as_metal().context("expected a Metal GPU pass context")
    }
}

impl<'a, 'pass: 'a> MetalGpuPassContextExt<'a, 'pass> for GpuPassContext<'a, 'pass> {
    fn as_metal(&mut self) -> Option<&mut MetalDrawContext<'a>> {
        self.downcast_mut::<MetalDrawContextFamily>()
    }
}

/// Extension methods for borrowing [`MetalPaintContext`] from [`GpuPaintContext`].
pub trait MetalGpuPaintContextExt<'a> {
    /// Returns the Metal independent-paint context if this frame uses Metal.
    fn as_metal(&mut self) -> Option<&mut MetalPaintContext<'a>>;

    /// Borrows the Metal independent-paint context or returns an error.
    fn metal(&mut self) -> Result<&mut MetalPaintContext<'a>> {
        self.as_metal()
            .context("expected a Metal GPU paint context")
    }
}

impl<'a> MetalGpuPaintContextExt<'a> for GpuPaintContext<'a> {
    fn as_metal(&mut self) -> Option<&mut MetalPaintContext<'a>> {
        self.downcast_mut::<MetalPaintContextFamily>()
    }
}

pub(crate) fn prepare_scene(
    device: &ProtocolObject<dyn MTLDevice>,
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    surfaces: &[GpuPaintSurface],
) -> GpuPaintPreparation {
    if surfaces.is_empty() {
        return GpuPaintPreparation::default();
    }
    prepare_gpu_paints(
        surfaces,
        [texture.width() as u32, texture.height() as u32],
        texture.sampleCount() as u32,
        GpuBackend::Metal.capabilities(),
        |painter, draw, target, phase| {
            let mut native = MetalPrepareContext {
                target,
                device,
                command_buffer,
                color_format: texture.pixelFormat(),
            };
            GpuPrepareContext::with_native::<MetalPrepareContextFamily, _>(
                target,
                GpuBackend::Metal,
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
        },
    )
}

pub(crate) fn invoke_draw_in_pass(
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    color_format: MTLPixelFormat,
    depth_format: MTLPixelFormat,
    painter: &mut dyn gpui::ErasedGpuPainter,
    target: GpuPaintTarget,
    viewport: GpuViewport,
    data: &dyn std::any::Any,
) -> Result<()> {
    let mut native = MetalDrawContext {
        target,
        viewport,
        device,
        encoder,
        color_format,
        depth_format,
    };
    GpuPassContext::with_native::<MetalDrawContextFamily, _>(
        target,
        GpuBackend::Metal,
        &mut native,
        |context| painter.draw_in_pass_erased(context, data),
    )
}

pub(crate) fn invoke_own_pass(
    device: &ProtocolObject<dyn MTLDevice>,
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    color_target: &ProtocolObject<dyn MTLTexture>,
    painter: &mut dyn gpui::ErasedGpuPainter,
    target: GpuPaintTarget,
    data: &dyn std::any::Any,
) -> Result<()> {
    let mut native = MetalPaintContext {
        target,
        device,
        command_buffer,
        color_target,
        color_format: color_target.pixelFormat(),
    };
    GpuPaintContext::with_native::<MetalPaintContextFamily, _>(
        target,
        GpuBackend::Metal,
        &mut native,
        |context| painter.paint_erased(context, data),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_renderer::MetalHeadlessRenderer;
    use gpui::{
        AppContext as _, GpuDrawMode, GpuPainter, GpuPainterHandle, GpuResetReason,
        HeadlessAppContext, ParentElement as _, Styled as _, px, rgb, size,
    };
    use objc2::rc::Retained;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBlendFactor, MTLBlendOperation, MTLCommandEncoder, MTLCullMode, MTLLibrary,
        MTLLoadAction, MTLPrimitiveType, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
        MTLRenderPipelineState, MTLScissorRect, MTLStoreAction, MTLViewport,
    };
    use std::{
        mem, ptr,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    struct MetalSnap {
        mode: GpuDrawMode,
        color: [f32; 4],
        fail: bool,
    }

    #[derive(Default)]
    struct SolidMetalPainter {
        shared_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
        own_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
        resets: Arc<AtomicUsize>,
    }

    impl SolidMetalPainter {
        // Covers the whole viewport, remapped so a viewport clamped to the
        // target still places geometry relative to the surface bounds.
        const MSL: &'static str = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(
                uint vid [[vertex_id]],
                constant float4 &remap [[buffer(0)]]
            ) {
                const float2 pos[3] = {
                    float2(-1.0, -1.0),
                    float2(3.0, -1.0),
                    float2(-1.0, 3.0)
                };
                float4 clip = float4(pos[vid], 0.0, 1.0);
                clip.xy = clip.xy * remap.xy + remap.zw * clip.w;
                return clip;
            }
            fragment float4 fs_main(constant float4 &color [[buffer(0)]]) {
                return color;
            }
        "#;

        /// Packs `clip_scale` and `clip_offset` for `vs_main`'s `remap`.
        fn remap(viewport: &GpuViewport) -> [f32; 4] {
            [
                viewport.clip_scale[0],
                viewport.clip_scale[1],
                viewport.clip_offset[0],
                viewport.clip_offset[1],
            ]
        }

        fn encode_draw(
            encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
            viewport: &GpuViewport,
            color: [f32; 4],
        ) {
            let remap = Self::remap(viewport);
            // SAFETY: Metal copies `remap` and `color`, which are valid for
            // their sizes and match the `float4` arguments of `vs_main` and
            // `fs_main` at index 0.
            unsafe {
                encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&remap).cast(),
                    mem::size_of_val(&remap),
                    0,
                );
                encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&color).cast(),
                    mem::size_of_val(&color),
                    0,
                );
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
        }

        fn build_pipeline(
            device: &ProtocolObject<dyn MTLDevice>,
            color_format: MTLPixelFormat,
            depth_format: Option<MTLPixelFormat>,
        ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
            let source = NSString::from_str(Self::MSL);
            let library = device
                .newLibraryWithSource_options_error(&source, None)
                .map_err(|err| anyhow::anyhow!("Metal test shader compile failed: {err:?}"))?;
            let vs = library
                .newFunctionWithName(&NSString::from_str("vs_main"))
                .context("missing vs_main")?;
            let fs = library
                .newFunctionWithName(&NSString::from_str("fs_main"))
                .context("missing fs_main")?;
            let desc = MTLRenderPipelineDescriptor::new();
            desc.setVertexFunction(Some(&vs));
            desc.setFragmentFunction(Some(&fs));
            if let Some(depth_format) = depth_format {
                desc.setDepthAttachmentPixelFormat(depth_format);
            }
            // SAFETY: Index zero is within the descriptor's color attachment array.
            let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
            color.setPixelFormat(color_format);
            color.setBlendingEnabled(true);
            color.setRgbBlendOperation(MTLBlendOperation::Add);
            color.setAlphaBlendOperation(MTLBlendOperation::Add);
            color.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
            color.setSourceAlphaBlendFactor(MTLBlendFactor::SourceAlpha);
            color.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            color.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            device
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .map_err(|err| anyhow::anyhow!("Metal test pipeline failed: {err:?}"))
        }
    }

    impl GpuPainter for SolidMetalPainter {
        type Snapshot = MetalSnap;

        fn supports_backend(&self, backend: GpuBackend) -> bool {
            backend == GpuBackend::Metal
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
            let metal = context.metal()?;
            if self.shared_pipeline.is_none() {
                self.shared_pipeline = Some(Self::build_pipeline(
                    metal.device,
                    metal.color_format,
                    Some(metal.depth_format),
                )?);
            }
            let mut color = snapshot.color;
            color[3] *= metal.target.opacity;
            metal
                .encoder
                .setRenderPipelineState(self.shared_pipeline.as_ref().unwrap());
            Self::encode_draw(metal.encoder, &metal.viewport, color);
            if snapshot.fail {
                // Deliberately dirty encoder state to verify GPUI restores it.
                metal.encoder.setViewport(MTLViewport {
                    originX: 0.0,
                    originY: 0.0,
                    width: 1.0,
                    height: 1.0,
                    znear: 0.0,
                    zfar: 1.0,
                });
                metal.encoder.setScissorRect(MTLScissorRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                });
                metal.encoder.setCullMode(MTLCullMode::Front);
                anyhow::bail!("simulated Metal shared-pass error");
            }
            Ok(())
        }

        fn paint(
            &mut self,
            context: &mut GpuPaintContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let metal = context.metal()?;
            if self.own_pipeline.is_none() {
                self.own_pipeline = Some(Self::build_pipeline(
                    metal.device,
                    metal.color_format,
                    None,
                )?);
            }
            // Metal rejects viewports that extend past the render target.
            let viewport = metal
                .target
                .clamped_viewport()
                .context("GPU surface doesn't overlap the render target")?;
            let pass_desc = MTLRenderPassDescriptor::new();
            // SAFETY: Index zero is within the pass's color attachment array.
            let att = unsafe { pass_desc.colorAttachments().objectAtIndexedSubscript(0) };
            att.setTexture(Some(metal.color_target));
            att.setLoadAction(MTLLoadAction::Load);
            att.setStoreAction(MTLStoreAction::Store);

            let encoder = metal
                .command_buffer
                .renderCommandEncoderWithDescriptor(&pass_desc)
                .context("creating Metal own-pass encoder")?;
            let [left, top, width, height] = metal.target.scissor_rect();
            encoder.setViewport(MTLViewport {
                originX: viewport.rect.origin.x.0 as f64,
                originY: viewport.rect.origin.y.0 as f64,
                width: viewport.rect.size.width.0 as f64,
                height: viewport.rect.size.height.0 as f64,
                znear: 0.0,
                zfar: 1.0,
            });
            encoder.setScissorRect(MTLScissorRect {
                x: left as usize,
                y: top as usize,
                width: width as usize,
                height: height as usize,
            });
            let mut color = snapshot.color;
            color[3] *= metal.target.opacity;
            encoder.setRenderPipelineState(self.own_pipeline.as_ref().unwrap());
            Self::encode_draw(&encoder, &viewport, color);
            encoder.endEncoding();
            Ok(())
        }

        fn reset(&mut self, _reason: GpuResetReason) {
            self.shared_pipeline = None;
            self.own_pipeline = None;
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn metal_shared_and_own_pass_preserve_opaque_hud_and_restore_state() -> Result<()> {
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(MetalHeadlessRenderer::new()?))),
        );
        let shared_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<MetalSnap>>>> =
            Arc::default();
        let own_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<MetalSnap>>>> = Arc::default();
        let shared_slot_clone = Arc::clone(&shared_slot);
        let own_slot_clone = Arc::clone(&own_slot);
        let resets = Arc::new(AtomicUsize::new(0));
        let resets_clone = Arc::clone(&resets);

        struct DualView {
            shared: GpuPainterHandle<MetalSnap>,
            own: GpuPainterHandle<MetalSnap>,
        }
        impl gpui::Render for DualView {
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
                                                Arc::new(MetalSnap {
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
                                                Arc::new(MetalSnap {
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
                .register_gpu_painter(SolidMetalPainter {
                    resets: Arc::clone(&resets_clone),
                    ..Default::default()
                })
                .expect("register Metal shared painter");
            let own = window
                .register_gpu_painter(SolidMetalPainter::default())
                .expect("register Metal own painter");
            *shared_slot_clone.lock() = Some(shared.clone());
            *own_slot_clone.lock() = Some(own.clone());
            cx.new(|_| DualView { shared, own })
        })?;

        let image = cx.capture_screenshot(window.into())?;
        let scale = image.width() / 80;
        assert!(scale >= 1);

        let left_vp = image.get_pixel(10 * scale, 12 * scale).0;
        assert_eq!([left_vp[0], left_vp[1], left_vp[2]], [0x00, 0x00, 0xff]);

        let right_vp = image.get_pixel(50 * scale, 12 * scale).0;
        assert_eq!([right_vp[0], right_vp[1], right_vp[2]], [0xff, 0x00, 0x00]);

        let hud_left = image.get_pixel(18 * scale, 24 * scale).0;
        assert_eq!([hud_left[0], hud_left[1], hud_left[2]], [0x00, 0xff, 0x00]);

        let hud_right = image.get_pixel(56 * scale, 24 * scale).0;
        assert_eq!(
            [hud_right[0], hud_right[1], hud_right[2]],
            [0x00, 0xff, 0x00]
        );

        let shared_status = shared_slot.lock().as_ref().unwrap().status();
        assert_eq!(shared_status.encoded, 0);
        assert!(
            shared_status
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("simulated Metal shared-pass error"))
        );
        let own_status = own_slot.lock().as_ref().unwrap().status();
        assert_eq!(own_status.encoded, 1);
        assert!(own_status.last_error.is_none());

        drop(cx);
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        Ok(())
    }
}
