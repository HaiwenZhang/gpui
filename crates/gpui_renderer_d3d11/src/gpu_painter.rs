//! Direct3D 11 native GPU painter contexts and state-isolated execution.

use crate::directx_renderer::RENDER_TARGET_FORMAT;
use anyhow::{Context as _, Result, anyhow};
use gpui::{
    GpuBackend, GpuPaintContext, GpuPaintPreparation, GpuPaintSurface, GpuPaintTarget,
    GpuPainterRegistration, GpuPainterRegistry, GpuPreparationPhase, GpuPrepareContext,
    GpuResetReason, NativeGpuContextFamily, prepare_gpu_paints,
};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D11::{
                D3D11_1_CREATE_DEVICE_CONTEXT_STATE_SINGLETHREADED,
                D3D11_CREATE_DEVICE_SINGLETHREADED, D3D11_CULL_NONE, D3D11_FILL_SOLID,
                D3D11_RASTERIZER_DESC, D3D11_SDK_VERSION, D3D11_VIEWPORT,
                D3D11_VIEWPORT_BOUNDS_MAX, D3D11_VIEWPORT_BOUNDS_MIN, ID3D11Device, ID3D11Device1,
                ID3D11DeviceContext, ID3D11DeviceContext1, ID3D11RasterizerState,
                ID3D11RenderTargetView, ID3DDeviceContextState,
            },
            Dxgi::Common::DXGI_FORMAT,
        },
    },
    core::Interface,
};

/// Native Direct3D 11 resources borrowed during [`gpui::GpuPainter::prepare`]
/// and [`gpui::GpuPainter::finish_prepare`].
///
/// The immediate context runs under an isolated `ID3DDeviceContextState` that
/// GPUI clears and restores on return, including on errors.
pub struct D3D11PrepareContext<'a> {
    /// Geometry and inherited opacity of the surface being prepared.
    pub target: GpuPaintTarget,
    /// Resources must be created on this device.
    pub device: &'a ID3D11Device,
    /// Immediate context for uploads, compute shaders, and offscreen passes.
    pub context: &'a ID3D11DeviceContext,
    /// Pixel format of the window color attachment.
    pub color_format: DXGI_FORMAT,
}

/// Family tag for downcasting [`GpuPrepareContext`] to [`D3D11PrepareContext`].
pub enum D3D11PrepareContextFamily {}

impl NativeGpuContextFamily for D3D11PrepareContextFamily {
    type Context<'a> = D3D11PrepareContext<'a>;
}

/// Native Direct3D 11 resources borrowed during [`gpui::GpuPainter::paint`].
///
/// The context starts from cleared pipeline state. GPUI pre-binds
/// `color_target`, sets the viewport to `target.bounds`, sets the scissor rect
/// to `target.scissor_rect()`, and binds a rasterizer state with solid fill, no
/// culling, depth clipping and scissor testing enabled. A painter that binds its
/// own rasterizer state must set `ScissorEnable`, or its draws can escape the
/// inherited content clip. Bind an application-owned depth/stencil view if
/// needed. GPUI restores its own pipeline state on return.
///
/// `color_target` is `DXGI_FORMAT_B8G8R8A8_UNORM` and is composited by
/// DirectComposition as premultiplied alpha. GPUI blends with `ONE` /
/// `INV_SRC_ALPHA` for alpha, so painters should write premultiplied color and
/// blend alpha the same way to keep the window's alpha channel correct.
pub struct D3D11PaintContext<'a> {
    /// Geometry and inherited opacity of the surface being drawn.
    pub target: GpuPaintTarget,
    /// Resources must be created on this device.
    pub device: &'a ID3D11Device,
    /// State-isolated immediate context.
    pub context: &'a ID3D11DeviceContext,
    /// Window color attachment; preserve existing contents outside your draw.
    pub color_target: &'a ID3D11RenderTargetView,
    /// Pixel format of `color_target` (`DXGI_FORMAT_B8G8R8A8_UNORM`).
    pub color_format: DXGI_FORMAT,
}

/// Family tag for downcasting [`GpuPaintContext`] to [`D3D11PaintContext`].
pub enum D3D11PaintContextFamily {}

impl NativeGpuContextFamily for D3D11PaintContextFamily {
    type Context<'a> = D3D11PaintContext<'a>;
}

/// Extension methods for borrowing [`D3D11PrepareContext`] from [`GpuPrepareContext`].
pub trait D3D11GpuPrepareContextExt<'a> {
    /// Returns the Direct3D 11 preparation context if this frame uses D3D11.
    fn as_d3d11(&mut self) -> Option<&mut D3D11PrepareContext<'a>>;

    /// Borrows the Direct3D 11 preparation context or returns an error.
    fn d3d11(&mut self) -> Result<&mut D3D11PrepareContext<'a>> {
        self.as_d3d11()
            .context("expected a Direct3D 11 GPU prepare context")
    }
}

impl<'a> D3D11GpuPrepareContextExt<'a> for GpuPrepareContext<'a> {
    fn as_d3d11(&mut self) -> Option<&mut D3D11PrepareContext<'a>> {
        self.downcast_mut::<D3D11PrepareContextFamily>()
    }
}

/// Extension methods for borrowing [`D3D11PaintContext`] from [`GpuPaintContext`].
pub trait D3D11GpuPaintContextExt<'a> {
    /// Returns the Direct3D 11 paint context if this frame uses D3D11.
    fn as_d3d11(&mut self) -> Option<&mut D3D11PaintContext<'a>>;

    /// Borrows the Direct3D 11 paint context or returns an error.
    fn d3d11(&mut self) -> Result<&mut D3D11PaintContext<'a>> {
        self.as_d3d11()
            .context("expected a Direct3D 11 GPU paint context")
    }
}

impl<'a> D3D11GpuPaintContextExt<'a> for GpuPaintContext<'a> {
    fn as_d3d11(&mut self) -> Option<&mut D3D11PaintContext<'a>> {
        self.downcast_mut::<D3D11PaintContextFamily>()
    }
}

#[derive(Default)]
pub(crate) struct D3D11GpuPainterState {
    registry: GpuPainterRegistry,
    context_state: Option<ID3DDeviceContextState>,
    /// Bound before each `paint`; created on the same device as `context_state`.
    rasterizer_state: Option<ID3D11RasterizerState>,
}

impl D3D11GpuPainterState {
    pub(crate) fn register(
        &mut self,
        device: &ID3D11Device,
        registration: GpuPainterRegistration,
    ) -> Result<()> {
        registration.validate(GpuBackend::D3D11)?;
        self.ensure_context_state(device)?;
        self.registry.register(registration);
        Ok(())
    }

    pub(crate) fn reset(&mut self, reason: GpuResetReason) {
        self.registry.reset(reason);
        self.context_state = None;
        self.rasterizer_state = None;
    }

    fn ensure_context_state(&mut self, device: &ID3D11Device) -> Result<()> {
        if self.rasterizer_state.is_none() {
            let desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ScissorEnable: true.into(),
                ..Default::default()
            };
            // SAFETY: `desc` is a fully initialized rasterizer description that
            // lives across the call, and `rasterizer_state` receives the new COM
            // object.
            unsafe {
                device.CreateRasterizerState(&desc, Some(&mut self.rasterizer_state))?;
            }
        }
        if self.context_state.is_none() {
            let device1: ID3D11Device1 = device
                .cast()
                .context("D3D11 GPU painters require ID3D11Device1 for state isolation")?;
            // SAFETY: `device` is a valid D3D11.1 device, `feature_levels` points to
            // a valid single-element slice, and `context_state` receives the newly
            // created COM object.
            unsafe {
                let flags = if device.GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED.0 != 0
                {
                    D3D11_1_CREATE_DEVICE_CONTEXT_STATE_SINGLETHREADED.0 as u32
                } else {
                    0
                };
                device1.CreateDeviceContextState(
                    flags,
                    &[device.GetFeatureLevel()],
                    D3D11_SDK_VERSION,
                    &ID3D11Device::IID,
                    None,
                    Some(&mut self.context_state),
                )?;
            }
        }
        Ok(())
    }

    fn enter_isolated_state(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
    ) -> Result<StateRestore> {
        self.ensure_context_state(device)?;
        let context1: ID3D11DeviceContext1 = context
            .cast()
            .context("D3D11 GPU painters require ID3D11DeviceContext1 for state isolation")?;
        let mut previous = None;
        let state = self
            .context_state
            .as_ref()
            .context("D3D11 painter context state missing")?;
        // SAFETY: `state` was created on the same device and `previous` receives
        // GPUI's prior context state, which `StateRestore::drop` swaps back.
        unsafe {
            context1.SwapDeviceContextState(state, Some(&mut previous));
        }
        let Some(previous) = previous else {
            // The API documents a non-null previous state, but OS annotations
            // aren't trusted. Without it GPUI's state can't be swapped back, so
            // the immediate context now runs on the painter's state object.
            // Clear it and forget the object so that the next painter call
            // creates a fresh isolated state instead of sharing GPUI's, and
            // report the failure rather than running the painter.
            // SAFETY: `context1` is the valid immediate context; clearing only
            // resets bindings, which GPUI rebinds before drawing.
            unsafe { context1.ClearState() };
            self.context_state = None;
            let error = anyhow!(
                "SwapDeviceContextState returned no previous state; D3D11 painter state isolation failed"
            );
            log::error!("{error}");
            return Err(error);
        };
        Ok(StateRestore { context1, previous })
    }

    pub(crate) fn prepare(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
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
            GpuBackend::D3D11.capabilities(),
            |painter, draw, target, phase| {
                let _restore = self.enter_isolated_state(device, device_context)?;
                // SAFETY: Unbinding render targets in the isolated painter state
                // ensures preparation cannot accidentally write to the window target.
                unsafe {
                    device_context.OMSetRenderTargets(None, None);
                }
                let mut native = D3D11PrepareContext {
                    target,
                    device,
                    context: device_context,
                    color_format: RENDER_TARGET_FORMAT,
                };
                GpuPrepareContext::with_native::<D3D11PrepareContextFamily, _>(
                    target,
                    GpuBackend::D3D11,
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

    pub(crate) fn draw_range(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        color_target: &ID3D11RenderTargetView,
        target_size: [u32; 2],
        surfaces: &[GpuPaintSurface],
        range: std::ops::Range<usize>,
        preparation: &GpuPaintPreparation,
    ) -> Result<()> {
        for index in range {
            let Some(surface) = surfaces.get(index) else {
                continue;
            };
            if preparation.draw_mode(index).is_none() {
                continue;
            }
            let target = surface
                .draw
                .target(target_size, surface.bounds, surface.content_mask, 1);
            let [left, top, width, height] = target.scissor_rect();
            if width == 0 || height == 0 {
                continue;
            }
            let bounds = target.bounds;
            let min_pos = D3D11_VIEWPORT_BOUNDS_MIN as f32;
            let max_pos = D3D11_VIEWPORT_BOUNDS_MAX as f32;
            let viewport_valid = bounds.origin.x.0.is_finite()
                && bounds.origin.y.0.is_finite()
                && bounds.size.width.0.is_finite()
                && bounds.size.height.0.is_finite()
                && bounds.size.width.0 > 0.0
                && bounds.size.height.0 > 0.0
                && bounds.origin.x.0 >= min_pos
                && bounds.origin.y.0 >= min_pos
                && bounds.right().0 <= max_pos
                && bounds.bottom().0 <= max_pos;
            if !viewport_valid {
                surface.draw.handle.record_error(anyhow!(
                    "GPU painter viewport exceeds D3D11 supported range: {bounds:?}"
                ));
                continue;
            }
            let _restore = match self.enter_isolated_state(device, device_context) {
                Ok(restore) => restore,
                Err(error) => {
                    surface.draw.handle.record_error(error);
                    continue;
                }
            };
            // SAFETY: In the isolated painter context state, binding the window's
            // color RTV, viewport, scissor rect, and a rasterizer state created on
            // `device` are valid D3D11 calls, and `StateRestore` clears and swaps
            // back GPUI's state on exit.
            unsafe {
                device_context.OMSetRenderTargets(Some(&[Some(color_target.clone())]), None);
                device_context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: target.bounds.origin.x.0,
                    TopLeftY: target.bounds.origin.y.0,
                    Width: target.bounds.size.width.0,
                    Height: target.bounds.size.height.0,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                device_context.RSSetScissorRects(Some(&[RECT {
                    left: left as i32,
                    top: top as i32,
                    right: (left + width) as i32,
                    bottom: (top + height) as i32,
                }]));
                // `ClearState` leaves the default rasterizer state bound, which
                // disables the scissor test.
                device_context.RSSetState(self.rasterizer_state.as_ref());
            }
            let _ = surface.draw.handle.invoke(|painter| {
                let mut native = D3D11PaintContext {
                    target,
                    device,
                    context: device_context,
                    color_target,
                    color_format: RENDER_TARGET_FORMAT,
                };
                GpuPaintContext::with_native::<D3D11PaintContextFamily, _>(
                    target,
                    GpuBackend::D3D11,
                    &mut native,
                    |context| painter.paint_erased(context, surface.draw.data.as_ref()),
                )
            });
        }
        Ok(())
    }
}

struct StateRestore {
    context1: ID3D11DeviceContext1,
    previous: ID3DDeviceContextState,
}

impl Drop for StateRestore {
    fn drop(&mut self) {
        // SAFETY: Clears all bindings left in the painter's isolated state
        // before restoring GPUI's saved `ID3DDeviceContextState`, which was
        // returned by the swap on this same context.
        unsafe {
            self.context1.ClearState();
            self.context1.SwapDeviceContextState(&self.previous, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::D3D11HeadlessRenderer;
    use gpui::{
        AppContext as _, GpuPainter, GpuPainterHandle, HeadlessAppContext, ParentElement as _,
        Styled as _, px, rgb, size,
    };
    use std::{ffi::c_void, mem, sync::Arc};
    use windows::Win32::Graphics::{
        Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::D3DCompile},
        Direct3D11::{
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA,
            D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD, D3D11_BLEND_SRC_ALPHA, D3D11_BUFFER_DESC,
            D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_CULL_NONE, D3D11_FILL_SOLID, D3D11_RASTERIZER_DESC,
            D3D11_RENDER_TARGET_BLEND_DESC, D3D11_SUBRESOURCE_DATA, D3D11_USAGE_DEFAULT,
            ID3D11BlendState, ID3D11Buffer, ID3D11PixelShader, ID3D11RasterizerState,
            ID3D11VertexShader,
        },
    };
    use windows::core::PCSTR;

    struct SolidSnap {
        color: [f32; 4],
        fail: bool,
    }

    #[derive(Default)]
    struct SolidHlslPainter {
        vs: Option<ID3D11VertexShader>,
        ps: Option<ID3D11PixelShader>,
        rasterizer: Option<ID3D11RasterizerState>,
        blend: Option<ID3D11BlendState>,
        color_buf: Option<ID3D11Buffer>,
        /// Leave GPUI's rasterizer state bound instead of binding `rasterizer`.
        use_gpui_rasterizer: bool,
        prepared: usize,
        finished: usize,
        resets: usize,
    }

    fn compile_hlsl(source: &str, entry: &str, target: &str) -> Result<Vec<u8>> {
        let entry_c = std::ffi::CString::new(entry)?;
        let target_c = std::ffi::CString::new(target)?;
        let mut blob = None;
        let mut errors = None;
        // SAFETY: `source` bytes and null-terminated CStrings stay alive across `D3DCompile`.
        let hr = unsafe {
            D3DCompile(
                source.as_ptr().cast::<c_void>(),
                source.len(),
                PCSTR::null(),
                None,
                None,
                PCSTR(entry_c.as_ptr().cast()),
                PCSTR(target_c.as_ptr().cast()),
                0,
                0,
                &mut blob,
                Some(&mut errors),
            )
        };
        if let Err(err) = hr {
            let msg = errors
                .map(|b| {
                    // SAFETY: `b` is the error blob returned by `D3DCompile`; its
                    // buffer pointer is valid for `GetBufferSize()` bytes while `b`
                    // is alive, which covers the copy below.
                    unsafe {
                        let slice = std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        );
                        String::from_utf8_lossy(slice).into_owned()
                    }
                })
                .unwrap_or_default();
            anyhow::bail!("D3DCompile failed: {err} {msg}");
        }
        let blob = blob.context("D3DCompile returned empty blob")?;
        // SAFETY: `blob` buffer pointer is valid for `GetBufferSize()` bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec()
        };
        Ok(bytes)
    }

    impl SolidHlslPainter {
        fn ensure_pipeline(&mut self, device: &ID3D11Device) -> Result<()> {
            if self.vs.is_some() {
                return Ok(());
            }
            const HLSL: &str = r#"
                cbuffer Params : register(b0) {
                    float4 u_color;
                };
                float4 vs_main(uint vid : SV_VertexID) : SV_Position {
                    float2 pos[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
                    return float4(pos[vid], 0.0, 1.0);
                }
                float4 ps_main() : SV_Target {
                    return u_color;
                }
            "#;
            let vs_bytes = compile_hlsl(HLSL, "vs_main", "vs_5_0")?;
            let ps_bytes = compile_hlsl(HLSL, "ps_main", "ps_5_0")?;
            let mut vs = None;
            let mut ps = None;
            let mut rasterizer = None;
            let mut blend = None;
            // SAFETY: Valid D3D11 device and compiled shader bytecode / descriptors.
            unsafe {
                device.CreateVertexShader(&vs_bytes, None, Some(&mut vs))?;
                device.CreatePixelShader(&ps_bytes, None, Some(&mut ps))?;
                let rs_desc = D3D11_RASTERIZER_DESC {
                    FillMode: D3D11_FILL_SOLID,
                    CullMode: D3D11_CULL_NONE,
                    ScissorEnable: true.into(),
                    DepthClipEnable: true.into(),
                    ..Default::default()
                };
                device.CreateRasterizerState(&rs_desc, Some(&mut rasterizer))?;
                let mut blend_desc = D3D11_BLEND_DESC::default();
                blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: true.into(),
                    SrcBlend: D3D11_BLEND_SRC_ALPHA,
                    DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                    BlendOp: D3D11_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D11_BLEND_ONE,
                    DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                    BlendOpAlpha: D3D11_BLEND_OP_ADD,
                    RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                };
                device.CreateBlendState(&blend_desc, Some(&mut blend))?;
            }
            self.vs = vs;
            self.ps = ps;
            self.rasterizer = rasterizer;
            self.blend = blend;
            Ok(())
        }
    }

    impl GpuPainter for SolidHlslPainter {
        type Snapshot = SolidSnap;

        fn supports_backend(&self, backend: GpuBackend) -> bool {
            backend == GpuBackend::D3D11
        }

        fn prepare(
            &mut self,
            context: &mut GpuPrepareContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let d3d = context.d3d11()?;
            self.ensure_pipeline(d3d.device)?;
            let mut rgba = snapshot.color;
            rgba[3] *= d3d.target.opacity;
            let buf_desc = D3D11_BUFFER_DESC {
                ByteWidth: mem::size_of::<[f32; 4]>() as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA {
                pSysMem: rgba.as_ptr().cast(),
                ..Default::default()
            };
            let mut buf = None;
            // SAFETY: `rgba` lives across `CreateBuffer` and matches `ByteWidth`.
            unsafe {
                d3d.device
                    .CreateBuffer(&buf_desc, Some(&init), Some(&mut buf))?;
            }
            self.color_buf = buf;
            self.prepared += 1;
            Ok(())
        }

        fn finish_prepare(
            &mut self,
            context: &mut GpuPrepareContext<'_>,
            _snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let _ = context.d3d11()?;
            self.finished += 1;
            Ok(())
        }

        fn paint(
            &mut self,
            context: &mut GpuPaintContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let d3d = context.d3d11()?;
            // SAFETY: All pipeline objects were created on `d3d.device`.
            unsafe {
                d3d.context
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                d3d.context.VSSetShader(self.vs.as_ref(), None);
                d3d.context.PSSetShader(self.ps.as_ref(), None);
                d3d.context
                    .PSSetConstantBuffers(0, Some(std::slice::from_ref(&self.color_buf)));
                if !self.use_gpui_rasterizer {
                    d3d.context.RSSetState(self.rasterizer.as_ref());
                }
                d3d.context
                    .OMSetBlendState(self.blend.as_ref(), None, 0xFFFF_FFFF);
                d3d.context.Draw(3, 0);
            }
            if snapshot.fail {
                anyhow::bail!("simulated D3D11 painter error after drawing");
            }
            Ok(())
        }

        fn reset(&mut self, _reason: GpuResetReason) {
            self.vs = None;
            self.ps = None;
            self.rasterizer = None;
            self.blend = None;
            self.color_buf = None;
            self.resets += 1;
        }
    }

    #[test]
    fn custom_hlsl_shader_respects_scissor_opaque_hud_and_error_isolation() -> Result<()> {
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(D3D11HeadlessRenderer::new()?))),
        );
        let painter_handle: Arc<parking_lot::Mutex<Option<GpuPainterHandle<SolidSnap>>>> =
            Arc::default();
        let painter_handle_clone = Arc::clone(&painter_handle);

        struct CadTestView {
            handle: GpuPainterHandle<SolidSnap>,
        }
        impl gpui::Render for CadTestView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                gpui::div()
                    .size(px(64.0))
                    .bg(rgb(0x202020))
                    .relative()
                    // Custom HLSL shader clipped to [10..50, 10..50]
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(10.0))
                            .top(px(10.0))
                            .size(px(40.0))
                            .overflow_hidden()
                            .child(
                                gpui::canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        window
                                            .paint_gpu(
                                                bounds,
                                                &handle,
                                                Arc::new(SolidSnap {
                                                    color: [0.0, 0.0, 1.0, 1.0], // pure blue
                                                    fail: true,
                                                }),
                                            )
                                            .unwrap();
                                    },
                                )
                                .size(px(60.0)),
                            ),
                    )
                    // Opaque HUD quad drawn ON TOP of the custom GPU viewport at [20..36, 20..36]
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(20.0))
                            .top(px(20.0))
                            .size(px(16.0))
                            .bg(rgb(0x00ff00)), // pure green
                    )
            }
        }

        let visual_window = cx.open_window(size(px(64.0), px(64.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(SolidHlslPainter::default())
                .expect("register D3D11 painter");
            *painter_handle_clone.lock() = Some(handle.clone());
            cx.new(|_| CadTestView { handle })
        })?;
        let image = cx.capture_screenshot(visual_window.into())?;
        let scale = image.width() / 64;
        assert!(scale >= 1);

        // Background outside clipped GPU viewport: dark gray (0x20, 0x20, 0x20)
        let bg = image.get_pixel(4 * scale, 4 * scale).0;
        assert_eq!([bg[0], bg[1], bg[2]], [0x20, 0x20, 0x20]);

        // Inside clipped GPU viewport, outside HUD: pure blue from custom HLSL shader
        let gpu_px = image.get_pixel(14 * scale, 14 * scale).0;
        assert_eq!([gpu_px[0], gpu_px[1], gpu_px[2]], [0x00, 0x00, 0xff]);

        // Inside opaque HUD on top of GPU viewport: pure green (proving opaque quad was NOT swallowed!)
        let hud_px = image.get_pixel(28 * scale, 28 * scale).0;
        assert_eq!([hud_px[0], hud_px[1], hud_px[2]], [0x00, 0xff, 0x00]);

        // Outside clipped right edge (55, 14): clipped back to dark gray background
        let clipped_px = image.get_pixel(55 * scale, 14 * scale).0;
        assert_eq!(
            [clipped_px[0], clipped_px[1], clipped_px[2]],
            [0x20, 0x20, 0x20]
        );

        // Status recorded the simulated error without breaking subsequent HUD rendering.
        let status = painter_handle.lock().as_ref().unwrap().status();
        assert_eq!(status.encoded, 0);
        assert!(
            status
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("simulated D3D11 painter error"))
        );
        Ok(())
    }

    #[test]
    fn painter_without_rasterizer_state_is_clipped_by_gpui_scissor() -> Result<()> {
        struct ClipTestView {
            handle: GpuPainterHandle<SolidSnap>,
        }
        impl gpui::Render for ClipTestView {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl gpui::IntoElement {
                let handle = self.handle.clone();
                gpui::div()
                    .size(px(64.0))
                    .bg(rgb(0x202020))
                    .relative()
                    .child(
                        gpui::div()
                            .absolute()
                            .left(px(10.0))
                            .top(px(10.0))
                            .size(px(40.0))
                            .overflow_hidden()
                            .child(
                                gpui::canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        window
                                            .paint_gpu(
                                                bounds,
                                                &handle,
                                                Arc::new(SolidSnap {
                                                    color: [0.0, 0.0, 1.0, 1.0],
                                                    fail: false,
                                                }),
                                            )
                                            .unwrap();
                                    },
                                )
                                // Extends past the 40px content clip on the right and bottom.
                                .size(px(60.0)),
                            ),
                    )
            }
        }

        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(D3D11HeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(64.0), px(64.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(SolidHlslPainter {
                    use_gpui_rasterizer: true,
                    ..Default::default()
                })
                .expect("register D3D11 painter");
            cx.new(|_| ClipTestView { handle })
        })?;
        let image = cx.capture_screenshot(window.into())?;
        let scale = image.width() / 64;
        assert!(scale >= 1);

        let inside = image.get_pixel(14 * scale, 14 * scale).0;
        assert_eq!([inside[0], inside[1], inside[2]], [0x00, 0x00, 0xff]);
        for (x, y) in [(55, 14), (14, 55), (55, 55)] {
            let outside = image.get_pixel(x * scale, y * scale).0;
            assert_eq!(
                [outside[0], outside[1], outside[2]],
                [0x20, 0x20, 0x20],
                "pixel ({x}, {y}) outside the content clip was overwritten"
            );
        }
        Ok(())
    }

    #[test]
    fn offscreen_prepare_reuses_cached_texture_and_applies_opacity() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows::Win32::Graphics::{
            Direct3D11::{
                D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_SAMPLER_DESC, D3D11_TEXTURE_ADDRESS_CLAMP,
                D3D11_TEXTURE2D_DESC, ID3D11SamplerState, ID3D11ShaderResourceView,
                ID3D11Texture2D,
            },
            Dxgi::Common::DXGI_SAMPLE_DESC,
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        struct OffscreenSnap {
            version: u32,
            color: [u8; 4],
        }

        struct OffscreenPainter {
            comp_vs: Option<ID3D11VertexShader>,
            comp_ps: Option<ID3D11PixelShader>,
            rasterizer: Option<ID3D11RasterizerState>,
            blend: Option<ID3D11BlendState>,
            sampler: Option<ID3D11SamplerState>,
            opacity_buf: Option<ID3D11Buffer>,
            rtv: Option<ID3D11RenderTargetView>,
            srv: Option<ID3D11ShaderResourceView>,
            cached_version: Option<u32>,
            offscreen_renders: Arc<AtomicUsize>,
            cache_hits: Arc<AtomicUsize>,
        }

        impl GpuPainter for OffscreenPainter {
            type Snapshot = OffscreenSnap;

            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::D3D11
            }

            fn prepare(
                &mut self,
                context: &mut GpuPrepareContext<'_>,
                snapshot: &Self::Snapshot,
            ) -> Result<()> {
                let d3d = context.d3d11()?;
                if self.comp_vs.is_none() {
                    const COMP_HLSL: &str = r#"
                        cbuffer Params : register(b0) { float4 u_opacity; };
                        Texture2D u_tex : register(t0);
                        SamplerState u_samp : register(s0);
                        struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
                        VsOut vs_comp(uint vid : SV_VertexID) {
                            float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
                            VsOut o;
                            o.pos = float4(pos[vid], 0.0, 1.0);
                            o.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
                            return o;
                        }
                        float4 ps_comp(VsOut i) : SV_Target {
                            float4 c = u_tex.Sample(u_samp, i.uv);
                            return float4(c.rgb, c.a * u_opacity.x);
                        }
                    "#;
                    let vs_bytes = compile_hlsl(COMP_HLSL, "vs_comp", "vs_5_0")?;
                    let ps_bytes = compile_hlsl(COMP_HLSL, "ps_comp", "ps_5_0")?;
                    // SAFETY: `d3d.device` is a valid device, the shader bytecode and
                    // every descriptor outlive their creation calls, and each output
                    // slot receives a newly created COM object.
                    unsafe {
                        d3d.device
                            .CreateVertexShader(&vs_bytes, None, Some(&mut self.comp_vs))?;
                        d3d.device
                            .CreatePixelShader(&ps_bytes, None, Some(&mut self.comp_ps))?;
                        d3d.device.CreateRasterizerState(
                            &D3D11_RASTERIZER_DESC {
                                FillMode: D3D11_FILL_SOLID,
                                CullMode: D3D11_CULL_NONE,
                                ScissorEnable: true.into(),
                                DepthClipEnable: true.into(),
                                ..Default::default()
                            },
                            Some(&mut self.rasterizer),
                        )?;
                        let mut blend_desc = D3D11_BLEND_DESC::default();
                        blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                            BlendEnable: true.into(),
                            SrcBlend: D3D11_BLEND_SRC_ALPHA,
                            DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOp: D3D11_BLEND_OP_ADD,
                            SrcBlendAlpha: D3D11_BLEND_ONE,
                            DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOpAlpha: D3D11_BLEND_OP_ADD,
                            RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                        };
                        d3d.device
                            .CreateBlendState(&blend_desc, Some(&mut self.blend))?;
                        d3d.device.CreateSamplerState(
                            &D3D11_SAMPLER_DESC {
                                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                                MaxLOD: f32::MAX,
                                ..Default::default()
                            },
                            Some(&mut self.sampler),
                        )?;
                        d3d.device.CreateBuffer(
                            &D3D11_BUFFER_DESC {
                                ByteWidth: 16,
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut self.opacity_buf),
                        )?;
                        let mut tex: Option<ID3D11Texture2D> = None;
                        d3d.device.CreateTexture2D(
                            &D3D11_TEXTURE2D_DESC {
                                Width: 32,
                                Height: 32,
                                MipLevels: 1,
                                ArraySize: 1,
                                Format: d3d.color_format,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: (D3D11_BIND_RENDER_TARGET.0
                                    | D3D11_BIND_SHADER_RESOURCE.0)
                                    as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut tex),
                        )?;
                        let tex = tex.context("offscreen texture missing")?;
                        d3d.device
                            .CreateRenderTargetView(&tex, None, Some(&mut self.rtv))?;
                        d3d.device
                            .CreateShaderResourceView(&tex, None, Some(&mut self.srv))?;
                    }
                }

                let opacity = [d3d.target.opacity, 0.0, 0.0, 0.0];
                // SAFETY: `opacity_buf` is a 16-byte default-usage constant buffer
                // created above on this device, and `opacity` holds 16 bytes that
                // outlive the call.
                unsafe {
                    d3d.context.UpdateSubresource(
                        self.opacity_buf.as_ref().unwrap(),
                        0,
                        None,
                        opacity.as_ptr().cast(),
                        0,
                        0,
                    );
                }

                if self.cached_version == Some(snapshot.version) {
                    self.cache_hits.fetch_add(1, Ordering::SeqCst);
                    return Ok(());
                }

                let clear = [
                    snapshot.color[0] as f32 / 255.0,
                    snapshot.color[1] as f32 / 255.0,
                    snapshot.color[2] as f32 / 255.0,
                    snapshot.color[3] as f32 / 255.0,
                ];
                // SAFETY: `rtv` was created above on this device and no render
                // targets are bound in the isolated preparation state.
                unsafe {
                    d3d.context
                        .ClearRenderTargetView(self.rtv.as_ref().unwrap(), &clear);
                }
                self.cached_version = Some(snapshot.version);
                self.offscreen_renders.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }

            fn paint(
                &mut self,
                context: &mut GpuPaintContext<'_>,
                _snapshot: &Self::Snapshot,
            ) -> Result<()> {
                let d3d = context.d3d11()?;
                let srv = self.srv.clone();
                // SAFETY: All pipeline objects and the SRV were created on
                // `d3d.device`, and the SRV's texture is not bound as a render
                // target while it is sampled.
                unsafe {
                    d3d.context
                        .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    d3d.context.VSSetShader(self.comp_vs.as_ref(), None);
                    d3d.context.PSSetShader(self.comp_ps.as_ref(), None);
                    d3d.context
                        .PSSetConstantBuffers(0, Some(std::slice::from_ref(&self.opacity_buf)));
                    d3d.context
                        .PSSetShaderResources(0, Some(std::slice::from_ref(&srv)));
                    d3d.context
                        .PSSetSamplers(0, Some(std::slice::from_ref(&self.sampler)));
                    d3d.context.RSSetState(self.rasterizer.as_ref());
                    d3d.context
                        .OMSetBlendState(self.blend.as_ref(), None, 0xFFFF_FFFF);
                    d3d.context.Draw(3, 0);
                }
                Ok(())
            }

            fn reset(&mut self, _reason: GpuResetReason) {
                self.comp_vs = None;
                self.comp_ps = None;
                self.rtv = None;
                self.srv = None;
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
                                            color: [200, 0, 0, 255],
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
            || Ok(Some(Box::new(D3D11HeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(48.0), px(48.0)), move |window, cx| {
            let handle = window
                .register_gpu_painter(OffscreenPainter {
                    comp_vs: None,
                    comp_ps: None,
                    rasterizer: None,
                    blend: None,
                    sampler: None,
                    opacity_buf: None,
                    rtv: None,
                    srv: None,
                    cached_version: None,
                    offscreen_renders: renders_c,
                    cache_hits: hits_c,
                })
                .expect("register offscreen D3D11 painter");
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

        // Change opacity only: offscreen texture is reused (cache hit) and blended at 50%.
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
    fn rejects_unsupported_backend_validates_viewport_and_resets_on_drop() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MetalOnlyPainter;
        impl GpuPainter for MetalOnlyPainter {
            type Snapshot = ();
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::Metal
            }
            fn reset(&mut self, _: GpuResetReason) {}
        }

        struct ResetTrackingPainter {
            resets: Arc<AtomicUsize>,
        }
        impl GpuPainter for ResetTrackingPainter {
            type Snapshot = ();
            fn supports_backend(&self, backend: GpuBackend) -> bool {
                backend == GpuBackend::D3D11
            }
            fn paint(&mut self, _: &mut GpuPaintContext<'_>, _: &()) -> Result<()> {
                Ok(())
            }
            fn reset(&mut self, reason: GpuResetReason) {
                assert_eq!(reason, GpuResetReason::WindowDestroyed);
                self.resets.fetch_add(1, Ordering::SeqCst);
            }
        }

        let resets = Arc::new(AtomicUsize::new(0));
        let resets_c = Arc::clone(&resets);
        let handle_slot: Arc<parking_lot::Mutex<Option<GpuPainterHandle<()>>>> = Arc::default();
        let handle_slot_c = Arc::clone(&handle_slot);

        struct HugeViewportView {
            handle: GpuPainterHandle<()>,
        }
        impl gpui::Render for HugeViewportView {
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
                        // Ends past D3D11_VIEWPORT_BOUNDS_MAX (32767)
                        .w(px(40000.0))
                        .h(px(32.0)),
                    )
            }
        }

        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(gpui::NoopTextSystem::new()),
            Arc::new(()),
            || Ok(Some(Box::new(D3D11HeadlessRenderer::new()?))),
        );
        let window = cx.open_window(size(px(32.0), px(32.0)), move |window, cx| {
            assert!(window.register_gpu_painter(MetalOnlyPainter).is_err());
            let handle = window
                .register_gpu_painter(ResetTrackingPainter { resets: resets_c })
                .expect("register D3D11 painter");
            *handle_slot_c.lock() = Some(handle.clone());
            cx.new(|_| HugeViewportView { handle })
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
                .is_some_and(|e| e.contains("D3D11 supported range"))
        );

        drop(cx);
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        Ok(())
    }
}
