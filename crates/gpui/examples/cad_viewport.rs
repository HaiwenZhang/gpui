//! Demonstrates custom native 3D CAD viewports rendered via `gpui::GpuPainter`
//! on Windows (D3D11), Linux (wgpu), and macOS (Metal) with depth testing,
//! custom shaders, interactive orbit camera, and GPUI HUD overlays.
//!
//! Run with:
//! `cargo run -p gpui --example cad_viewport`

#[path = "example_support/fonts.rs"]
mod example_support;

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use gpui::{
    App, AppContext, Bounds, Context, GpuBackend, GpuPaintContext, GpuPainter, GpuPainterHandle,
    GpuPrepareContext, GpuResetReason, GpuViewport, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, Point, Render, SharedString, Window, WindowBounds, WindowOptions, canvas,
    div, prelude::*, px, rgb, rgba, size,
};
use gpui_platform::application;

#[derive(Clone, Debug)]
pub struct CadSnapshot {
    yaw: f32,
    pitch: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    mvp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    opacity: [f32; 4],
    /// Clip-space remap `[scale.x, scale.y, offset.x, offset.y]` applied as
    /// `clip.xy = clip.xy * scale + offset * clip.w` (see
    /// `GpuPaintTarget::clamped_viewport`).
    clip: [f32; 4],
}

/// Returns the clip-space remap for `viewport`, or the identity when the
/// backend's viewport already covers the full element bounds.
fn clip_remap(viewport: Option<GpuViewport>) -> [f32; 4] {
    viewport.map_or([1.0, 1.0, 0.0, 0.0], |viewport| {
        [
            viewport.clip_scale[0],
            viewport.clip_scale[1],
            viewport.clip_offset[0],
            viewport.clip_offset[1],
        ]
    })
}

fn build_cad_part_mesh() -> Vec<Vertex> {
    let mut vertices = Vec::new();
    // Base block + stepped boss to make depth testing and 3D orientation obvious.
    push_box(
        &mut vertices,
        [-0.75, -0.35, -0.55],
        [0.75, 0.15, 0.55],
        [
            [0.24, 0.56, 0.92], // +X
            [0.18, 0.44, 0.78], // -X
            [0.36, 0.72, 0.98], // +Y
            [0.14, 0.30, 0.52], // -Y
            [0.28, 0.64, 0.95], // +Z
            [0.20, 0.48, 0.82], // -Z
        ],
    );
    push_box(
        &mut vertices,
        [-0.35, 0.15, -0.30],
        [0.35, 0.65, 0.30],
        [
            [0.95, 0.58, 0.22], // +X
            [0.80, 0.46, 0.18], // -X
            [0.98, 0.74, 0.36], // +Y
            [0.65, 0.35, 0.14], // -Y
            [0.90, 0.52, 0.20], // +Z
            [0.75, 0.42, 0.16], // -Z
        ],
    );
    vertices
}

fn push_box(out: &mut Vec<Vertex>, min: [f32; 3], max: [f32; 3], colors: [[f32; 3]; 6]) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let faces: [([[f32; 3]; 4], [f32; 3], [f32; 3]); 6] = [
        (
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
            colors[0],
        ),
        (
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
            colors[1],
        ),
        (
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 1.0, 0.0],
            colors[2],
        ),
        (
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
            colors[3],
        ),
        (
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            colors[4],
        ),
        (
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
            colors[5],
        ),
    ];
    for (quad, normal, color) in faces {
        let indices = [0, 1, 2, 0, 2, 3];
        for i in indices {
            out.push(Vertex {
                position: quad[i],
                normal,
                color,
            });
        }
    }
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}

fn mat4_rot_y(angle: f32) -> [[f32; 4]; 4] {
    let (s, c) = angle.sin_cos();
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_rot_x(angle: f32) -> [[f32; 4]; 4] {
    let (s, c) = angle.sin_cos();
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, s, 0.0],
        [0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_translate(x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [x, y, z, 1.0],
    ]
}

fn mat4_perspective_zo(fov_y: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        [f / aspect.max(0.01), 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far * nf, -1.0],
        [0.0, 0.0, near * far * nf, 0.0],
    ]
}

fn compute_uniforms(
    snapshot: &CadSnapshot,
    width: f32,
    height: f32,
    opacity: f32,
    clip: [f32; 4],
) -> Uniforms {
    let aspect = (width / height.max(1.0)).max(0.01);
    let model = mat4_mul(mat4_rot_x(snapshot.pitch), mat4_rot_y(snapshot.yaw));
    let view = mat4_translate(0.0, -0.05, -2.8);
    let proj = mat4_perspective_zo(45.0_f32.to_radians(), aspect, 0.1, 20.0);
    let mvp = mat4_mul(proj, mat4_mul(view, model));
    Uniforms {
        mvp,
        model,
        opacity: [opacity, 0.0, 0.0, 0.0],
        clip,
    }
}

cfg_select! {
    target_os = "windows" => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui_renderer_d3d11::{
                D3D11GpuPaintContextExt as _, D3D11GpuPrepareContextExt as _,
            };
            use std::ffi::c_void;
            use std::mem;
            use windows::Win32::Graphics::{
                Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::D3DCompile},
                Direct3D11::{
                    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_VERTEX_BUFFER,
                    D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD,
                    D3D11_BLEND_SRC_ALPHA, D3D11_BUFFER_DESC, D3D11_CLEAR_DEPTH,
                    D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_COMPARISON_LESS, D3D11_CULL_BACK,
                    D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_WRITE_MASK_ALL, D3D11_FILL_SOLID,
                    D3D11_INPUT_ELEMENT_DESC, D3D11_INPUT_PER_VERTEX_DATA, D3D11_RASTERIZER_DESC,
                    D3D11_RENDER_TARGET_BLEND_DESC, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC,
                    D3D11_USAGE_DEFAULT, ID3D11BlendState, ID3D11Buffer, ID3D11DepthStencilState,
                    ID3D11DepthStencilView, ID3D11Device, ID3D11InputLayout, ID3D11PixelShader,
                    ID3D11RasterizerState, ID3D11Texture2D, ID3D11VertexShader,
                },
                Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_SAMPLE_DESC,
                },
            };
            use windows::core::PCSTR;

            const HLSL: &str = r#"
                cbuffer Uniforms : register(b0) {
                    float4x4 u_mvp;
                    float4x4 u_model;
                    float4 u_opacity;
                    float4 u_clip;
                };
                struct VsIn {
                    float3 pos : POSITION;
                    float3 normal : NORMAL;
                    float3 color : COLOR;
                };
                struct VsOut {
                    float4 pos : SV_Position;
                    float3 normal : NORMAL;
                    float3 color : COLOR;
                };
                VsOut vs_main(VsIn input) {
                    VsOut o;
                    o.pos = mul(u_mvp, float4(input.pos, 1.0));
                    o.pos.xy = o.pos.xy * u_clip.xy + u_clip.zw * o.pos.w;
                    o.normal = normalize(mul((float3x3)u_model, input.normal));
                    o.color = input.color;
                    return o;
                }
                float4 ps_main(VsOut input) : SV_Target {
                    float3 light_dir = normalize(float3(0.55, 0.85, 0.65));
                    float ndotl = max(dot(normalize(input.normal), light_dir), 0.0);
                    float3 lit = input.color * (0.28 + 0.72 * ndotl);
                    return float4(lit, u_opacity.x);
                }
            "#;

            fn compile(entry: &str, target: &str) -> Result<Vec<u8>> {
                let entry_c = std::ffi::CString::new(entry)?;
                let target_c = std::ffi::CString::new(target)?;
                let mut blob = None;
                let mut errors = None;
                // SAFETY: the source pointer and length describe `HLSL`, the entry and
                // target C strings outlive the call, and `blob`/`errors` are valid
                // out-parameters.
                let hr = unsafe {
                    D3DCompile(
                        HLSL.as_ptr().cast::<c_void>(),
                        HLSL.len(),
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
                        // SAFETY: the blob owns `GetBufferSize` readable bytes at
                        // `GetBufferPointer`, and `b` outlives the copied slice.
                        .map(|b| unsafe {
                            String::from_utf8_lossy(std::slice::from_raw_parts(
                                b.GetBufferPointer().cast::<u8>(),
                                b.GetBufferSize(),
                            ))
                            .into_owned()
                        })
                        .unwrap_or_default();
                    anyhow::bail!("HLSL compile error ({entry}): {err} {msg}");
                }
                let blob = blob.context("empty D3DCompile blob")?;
                // SAFETY: the blob owns `GetBufferSize` readable bytes at
                // `GetBufferPointer`, and `blob` outlives the copied slice.
                Ok(unsafe {
                    std::slice::from_raw_parts(
                        blob.GetBufferPointer().cast::<u8>(),
                        blob.GetBufferSize(),
                    )
                    .to_vec()
                })
            }

            #[derive(Default)]
            pub struct CadViewportPainter {
                vs: Option<ID3D11VertexShader>,
                ps: Option<ID3D11PixelShader>,
                layout: Option<ID3D11InputLayout>,
                vertex_buf: Option<ID3D11Buffer>,
                vertex_count: u32,
                uniform_buf: Option<ID3D11Buffer>,
                rasterizer: Option<ID3D11RasterizerState>,
                depth_state: Option<ID3D11DepthStencilState>,
                blend_state: Option<ID3D11BlendState>,
                depth_size: [u32; 2],
                depth_view: Option<ID3D11DepthStencilView>,
            }

            impl CadViewportPainter {
                fn ensure_pipeline(&mut self, device: &ID3D11Device) -> Result<()> {
                    if self.vs.is_some() {
                        return Ok(());
                    }
                    let vs_bytes = compile("vs_main", "vs_5_0")?;
                    let ps_bytes = compile("ps_main", "ps_5_0")?;

                    let vertices = build_cad_part_mesh();
                    self.vertex_count = vertices.len() as u32;

                    let pos_name = std::ffi::CString::new("POSITION")?;
                    let norm_name = std::ffi::CString::new("NORMAL")?;
                    let col_name = std::ffi::CString::new("COLOR")?;
                    let elements = [
                        D3D11_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(pos_name.as_ptr().cast()),
                            SemanticIndex: 0,
                            Format: DXGI_FORMAT_R32G32B32_FLOAT,
                            InputSlot: 0,
                            AlignedByteOffset: 0,
                            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                            InstanceDataStepRate: 0,
                        },
                        D3D11_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(norm_name.as_ptr().cast()),
                            SemanticIndex: 0,
                            Format: DXGI_FORMAT_R32G32B32_FLOAT,
                            InputSlot: 0,
                            AlignedByteOffset: 12,
                            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                            InstanceDataStepRate: 0,
                        },
                        D3D11_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(col_name.as_ptr().cast()),
                            SemanticIndex: 0,
                            Format: DXGI_FORMAT_R32G32B32_FLOAT,
                            InputSlot: 0,
                            AlignedByteOffset: 24,
                            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                            InstanceDataStepRate: 0,
                        },
                    ];

                    // SAFETY: the shader bytecode, descriptors, semantic-name C strings
                    // and initial vertex data outlive each call that reads them (D3D11
                    // copies initial data during `CreateBuffer`), and every out-parameter
                    // is a valid `Option` slot.
                    unsafe {
                        let mut vs = None;
                        let mut ps = None;
                        let mut layout = None;
                        device.CreateVertexShader(&vs_bytes, None, Some(&mut vs))?;
                        device.CreatePixelShader(&ps_bytes, None, Some(&mut ps))?;
                        device.CreateInputLayout(&elements, &vs_bytes, Some(&mut layout))?;

                        let mut vbuf = None;
                        device.CreateBuffer(
                            &D3D11_BUFFER_DESC {
                                ByteWidth: (vertices.len() * mem::size_of::<Vertex>()) as u32,
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
                                ..Default::default()
                            },
                            Some(&D3D11_SUBRESOURCE_DATA {
                                pSysMem: vertices.as_ptr().cast(),
                                ..Default::default()
                            }),
                            Some(&mut vbuf),
                        )?;

                        let mut ubuf = None;
                        device.CreateBuffer(
                            &D3D11_BUFFER_DESC {
                                ByteWidth: mem::size_of::<Uniforms>() as u32,
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut ubuf),
                        )?;

                        let mut rs = None;
                        device.CreateRasterizerState(
                            &D3D11_RASTERIZER_DESC {
                                FillMode: D3D11_FILL_SOLID,
                                CullMode: D3D11_CULL_BACK,
                                FrontCounterClockwise: true.into(),
                                ScissorEnable: true.into(),
                                DepthClipEnable: true.into(),
                                ..Default::default()
                            },
                            Some(&mut rs),
                        )?;

                        let mut ds = None;
                        device.CreateDepthStencilState(
                            &D3D11_DEPTH_STENCIL_DESC {
                                DepthEnable: true.into(),
                                DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ALL,
                                DepthFunc: D3D11_COMPARISON_LESS,
                                ..Default::default()
                            },
                            Some(&mut ds),
                        )?;

                        let mut blend_desc = D3D11_BLEND_DESC::default();
                        blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                            BlendEnable: true.into(),
                            SrcBlend: D3D11_BLEND_SRC_ALPHA,
                            DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOp: D3D11_BLEND_OP_ADD,
                            SrcBlendAlpha: D3D11_BLEND_SRC_ALPHA,
                            DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOpAlpha: D3D11_BLEND_OP_ADD,
                            RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                        };
                        let mut bs = None;
                        device.CreateBlendState(&blend_desc, Some(&mut bs))?;

                        self.vs = vs;
                        self.ps = ps;
                        self.layout = layout;
                        self.vertex_buf = vbuf;
                        self.uniform_buf = ubuf;
                        self.rasterizer = rs;
                        self.depth_state = ds;
                        self.blend_state = bs;
                    }
                    Ok(())
                }

                fn ensure_depth(&mut self, device: &ID3D11Device, size: [u32; 2]) -> Result<()> {
                    if self.depth_view.is_some() && self.depth_size == size {
                        return Ok(());
                    }
                    // SAFETY: the descriptor outlives the call, no initial data is read,
                    // and the out-parameters are valid `Option` slots.
                    unsafe {
                        let mut tex: Option<ID3D11Texture2D> = None;
                        device.CreateTexture2D(
                            &D3D11_TEXTURE2D_DESC {
                                Width: size[0].max(1),
                                Height: size[1].max(1),
                                MipLevels: 1,
                                ArraySize: 1,
                                Format: DXGI_FORMAT_D32_FLOAT,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut tex),
                        )?;
                        let tex = tex.context("depth texture missing")?;
                        let mut dsv = None;
                        device.CreateDepthStencilView(&tex, None, Some(&mut dsv))?;
                        self.depth_view = dsv;
                        self.depth_size = size;
                    }
                    Ok(())
                }
            }

            impl GpuPainter for CadViewportPainter {
                type Snapshot = CadSnapshot;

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
                    self.ensure_depth(d3d.device, d3d.target.size)?;
                    // GPUI sets the D3D11 viewport to the full element bounds, which
                    // D3D11 accepts even past the render target, so no remap is needed.
                    let uniforms = compute_uniforms(
                        snapshot,
                        d3d.target.bounds.size.width.0,
                        d3d.target.bounds.size.height.0,
                        d3d.target.opacity,
                        clip_remap(None),
                    );
                    let uniform_buf = self
                        .uniform_buf
                        .as_ref()
                        .context("uniform buffer missing")?;
                    // SAFETY: `uniforms` is a `#[repr(C)]` value exactly the size of
                    // `uniform_buf`, and D3D11 copies it before returning.
                    unsafe {
                        d3d.context.UpdateSubresource(
                            uniform_buf,
                            0,
                            None,
                            (&uniforms as *const Uniforms).cast(),
                            0,
                            0,
                        );
                    }
                    Ok(())
                }

                fn paint(
                    &mut self,
                    context: &mut GpuPaintContext<'_>,
                    _snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let d3d = context.d3d11()?;
                    let dsv = self.depth_view.as_ref().context("depth view missing")?;
                    // SAFETY: every bound object was created on `d3d.device` and is kept
                    // alive by `self` (D3D11 also holds references while bound), the
                    // vertex buffer holds `vertex_count` vertices of `stride` bytes, and
                    // the state-isolated immediate context is only used on this thread.
                    unsafe {
                        d3d.context
                            .ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH.0, 1.0, 0);
                        d3d.context
                            .OMSetRenderTargets(Some(&[Some(d3d.color_target.clone())]), dsv);
                        d3d.context.RSSetState(self.rasterizer.as_ref());
                        d3d.context
                            .OMSetBlendState(self.blend_state.as_ref(), None, 0xFFFF_FFFF);
                        d3d.context
                            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                        // Draw depth-tested 3D CAD part directly over the GPUI viewport background.
                        d3d.context
                            .OMSetDepthStencilState(self.depth_state.as_ref(), 0);
                        let stride = mem::size_of::<Vertex>() as u32;
                        let offset = 0u32;
                        d3d.context.IASetInputLayout(self.layout.as_ref());
                        d3d.context.IASetVertexBuffers(
                            0,
                            1,
                            Some(&self.vertex_buf),
                            Some(&stride),
                            Some(&offset),
                        );
                        d3d.context.VSSetShader(self.vs.as_ref(), None);
                        d3d.context.PSSetShader(self.ps.as_ref(), None);
                        d3d.context
                            .VSSetConstantBuffers(0, Some(std::slice::from_ref(&self.uniform_buf)));
                        d3d.context
                            .PSSetConstantBuffers(0, Some(std::slice::from_ref(&self.uniform_buf)));
                        d3d.context.Draw(self.vertex_count, 0);
                    }
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    *self = Self::default();
                }
            }
        }
    }
    any(target_os = "linux", target_os = "freebsd") => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui_renderer_wgpu::{
                WgpuGpuPaintContextExt as _, WgpuGpuPrepareContextExt as _, wgpu,
            };
            use std::mem;

            const WGSL: &str = r#"
                struct Uniforms {
                    mvp: mat4x4<f32>,
                    model: mat4x4<f32>,
                    opacity: vec4<f32>,
                    clip: vec4<f32>,
                };
                @group(0) @binding(0) var<uniform> u: Uniforms;

                struct VsIn {
                    @location(0) pos: vec3<f32>,
                    @location(1) normal: vec3<f32>,
                    @location(2) color: vec3<f32>,
                };
                struct VsOut {
                    @builtin(position) pos: vec4<f32>,
                    @location(0) normal: vec3<f32>,
                    @location(1) color: vec3<f32>,
                };

                @vertex
                fn vs_main(input: VsIn) -> VsOut {
                    var out: VsOut;
                    let pos = u.mvp * vec4(input.pos, 1.0);
                    out.pos = vec4(pos.xy * u.clip.xy + u.clip.zw * pos.w, pos.zw);
                    out.normal = normalize((u.model * vec4(input.normal, 0.0)).xyz);
                    out.color = input.color;
                    return out;
                }

                @fragment
                fn fs_main(input: VsOut) -> @location(0) vec4<f32> {
                    let light_dir = normalize(vec3(0.55, 0.85, 0.65));
                    let ndotl = max(dot(normalize(input.normal), light_dir), 0.0);
                    let lit = input.color * (0.28 + 0.72 * ndotl);
                    return vec4(lit, u.opacity.x);
                }
            "#;

            #[derive(Default)]
            pub struct CadViewportPainter {
                pipeline: Option<wgpu::RenderPipeline>,
                vertex_buf: Option<wgpu::Buffer>,
                vertex_count: u32,
                uniform_buf: Option<wgpu::Buffer>,
                bind_group: Option<wgpu::BindGroup>,
                depth_size: [u32; 2],
                depth_view: Option<wgpu::TextureView>,
            }

            impl CadViewportPainter {
                fn ensure_resources(
                    &mut self,
                    device: &wgpu::Device,
                    queue: &wgpu::Queue,
                    format: wgpu::TextureFormat,
                    size: [u32; 2],
                ) {
                    if self.pipeline.is_none() {
                        let vertices = build_cad_part_mesh();
                        self.vertex_count = vertices.len() as u32;
                        // SAFETY: `Vertex` is `#[repr(C)]` with only `f32` fields and no
                        // padding, so the initialized `vertices` allocation can be viewed
                        // as bytes while `vertices` is alive.
                        let vertex_bytes = unsafe {
                            std::slice::from_raw_parts(
                                vertices.as_ptr().cast::<u8>(),
                                vertices.len() * mem::size_of::<Vertex>(),
                            )
                        };
                        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("cad_vertices"),
                            size: vertex_bytes.len() as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        queue.write_buffer(&vertex_buf, 0, vertex_bytes);

                        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("cad_uniforms"),
                            size: mem::size_of::<Uniforms>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let bgl =
                            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("cad_bgl"),
                                entries: &[wgpu::BindGroupLayoutEntry {
                                    binding: 0,
                                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Uniform,
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                }],
                            });
                        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("cad_bg"),
                            layout: &bgl,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform_buf.as_entire_binding(),
                            }],
                        });
                        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("cad_shader"),
                            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
                        });
                        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("cad_pl"),
                            bind_group_layouts: &[Some(&bgl)],
                            immediate_size: 0,
                        });
                        let pipeline =
                            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("cad_pipeline"),
                                layout: Some(&pl),
                                vertex: wgpu::VertexState {
                                    module: &shader,
                                    entry_point: Some("vs_main"),
                                    buffers: &[Some(wgpu::VertexBufferLayout {
                                        array_stride: mem::size_of::<Vertex>() as u64,
                                        step_mode: wgpu::VertexStepMode::Vertex,
                                        attributes: &[
                                            wgpu::VertexAttribute {
                                                format: wgpu::VertexFormat::Float32x3,
                                                offset: 0,
                                                shader_location: 0,
                                            },
                                            wgpu::VertexAttribute {
                                                format: wgpu::VertexFormat::Float32x3,
                                                offset: 12,
                                                shader_location: 1,
                                            },
                                            wgpu::VertexAttribute {
                                                format: wgpu::VertexFormat::Float32x3,
                                                offset: 24,
                                                shader_location: 2,
                                            },
                                        ],
                                    })],
                                    compilation_options: Default::default(),
                                },
                                fragment: Some(wgpu::FragmentState {
                                    module: &shader,
                                    entry_point: Some("fs_main"),
                                    targets: &[Some(wgpu::ColorTargetState {
                                        format,
                                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                                        write_mask: wgpu::ColorWrites::ALL,
                                    })],
                                    compilation_options: Default::default(),
                                }),
                                primitive: wgpu::PrimitiveState {
                                    cull_mode: Some(wgpu::Face::Back),
                                    ..Default::default()
                                },
                                depth_stencil: Some(wgpu::DepthStencilState {
                                    format: wgpu::TextureFormat::Depth32Float,
                                    depth_write_enabled: Some(true),
                                    depth_compare: Some(wgpu::CompareFunction::Less),
                                    stencil: wgpu::StencilState::default(),
                                    bias: wgpu::DepthBiasState::default(),
                                }),
                                multisample: Default::default(),
                                multiview_mask: None,
                                cache: None,
                            });

                        self.pipeline = Some(pipeline);
                        self.vertex_buf = Some(vertex_buf);
                        self.uniform_buf = Some(uniform_buf);
                        self.bind_group = Some(bind_group);
                    }

                    if self.depth_view.is_none() || self.depth_size != size {
                        let tex = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("cad_depth"),
                            size: wgpu::Extent3d {
                                width: size[0].max(1),
                                height: size[1].max(1),
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Depth32Float,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        self.depth_view =
                            Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
                        self.depth_size = size;
                    }
                }
            }

            impl GpuPainter for CadViewportPainter {
                type Snapshot = CadSnapshot;

                fn supports_backend(&self, backend: GpuBackend) -> bool {
                    backend == GpuBackend::Wgpu
                }

                fn prepare(
                    &mut self,
                    context: &mut GpuPrepareContext<'_>,
                    snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let wgpu = context.wgpu()?;
                    self.ensure_resources(
                        wgpu.device,
                        wgpu.queue,
                        wgpu.color_format,
                        wgpu.target.size,
                    );
                    let uniforms = compute_uniforms(
                        snapshot,
                        wgpu.target.bounds.size.width.0,
                        wgpu.target.bounds.size.height.0,
                        wgpu.target.opacity,
                        clip_remap(wgpu.target.clamped_viewport()),
                    );
                    // SAFETY: `Uniforms` is `#[repr(C)]` with only `f32` fields and no
                    // padding, so `uniforms` can be viewed as bytes while it is alive.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            (&uniforms as *const Uniforms).cast::<u8>(),
                            mem::size_of::<Uniforms>(),
                        )
                    };
                    let uniform_buf = self
                        .uniform_buf
                        .as_ref()
                        .context("uniform buffer missing")?;
                    wgpu.queue.write_buffer(uniform_buf, 0, bytes);
                    Ok(())
                }

                fn paint(
                    &mut self,
                    context: &mut GpuPaintContext<'_>,
                    _snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let wgpu = context.wgpu()?;
                    let Some(viewport) = wgpu.target.clamped_viewport() else {
                        return Ok(());
                    };
                    let [left, top, width, height] = wgpu.target.scissor_rect();
                    let pipeline = self.pipeline.as_ref().context("pipeline missing")?;
                    let bind_group = self.bind_group.as_ref().context("bind group missing")?;
                    let vertex_buf = self.vertex_buf.as_ref().context("vertex buffer missing")?;
                    let depth_view = self.depth_view.as_ref().context("depth view missing")?;
                    let mut pass = wgpu.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("cad_viewport_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: wgpu.color_target,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    // The vertex shader applies the matching clip-space remap.
                    pass.set_viewport(
                        viewport.rect.origin.x.0,
                        viewport.rect.origin.y.0,
                        viewport.rect.size.width.0,
                        viewport.rect.size.height.0,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(left, top, width, height);
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.set_vertex_buffer(0, vertex_buf.slice(..));
                    pass.draw(0..self.vertex_count, 0..1);
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    *self = Self::default();
                }
            }
        }
    }
    target_os = "macos" => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui_platform_apple::{
                MetalGpuPaintContextExt as _, MetalGpuPrepareContextExt as _,
            };
            use objc2::{rc::Retained, runtime::ProtocolObject};
            use objc2_foundation::NSString;
            use objc2_metal::{
                MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
                MTLCompareFunction, MTLCullMode, MTLDepthStencilDescriptor, MTLDepthStencilState,
                MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
                MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
                MTLRenderPipelineState, MTLResourceOptions, MTLScissorRect, MTLStorageMode,
                MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
                MTLWinding,
            };
            use std::{mem, ptr};

            const MSL: &str = r#"
                #include <metal_stdlib>
                using namespace metal;

                struct Vertex {
                    packed_float3 pos;
                    packed_float3 normal;
                    packed_float3 color;
                };
                struct Uniforms {
                    float4x4 mvp;
                    float4x4 model;
                    float4 opacity;
                    float4 clip;
                };
                struct VsOut {
                    float4 pos [[position]];
                    float3 normal;
                    float3 color;
                };

                vertex VsOut vs_main(
                    uint vid [[vertex_id]],
                    constant Vertex *vertices [[buffer(0)]],
                    constant Uniforms &u [[buffer(1)]]
                ) {
                    Vertex v = vertices[vid];
                    VsOut out;
                    float4 pos = u.mvp * float4(float3(v.pos), 1.0);
                    out.pos = float4(pos.xy * u.clip.xy + u.clip.zw * pos.w, pos.zw);
                    out.normal = normalize((u.model * float4(float3(v.normal), 0.0)).xyz);
                    out.color = float3(v.color);
                    return out;
                }

                fragment float4 fs_main(VsOut in [[stage_in]], constant Uniforms &u [[buffer(1)]]) {
                    float3 light_dir = normalize(float3(0.55, 0.85, 0.65));
                    float ndotl = max(dot(normalize(in.normal), light_dir), 0.0);
                    float3 lit = in.color * (0.28 + 0.72 * ndotl);
                    return float4(lit, u.opacity.x);
                }
            "#;

            #[derive(Default)]
            pub struct CadViewportPainter {
                pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
                depth_state: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
                vertex_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
                vertex_count: usize,
                depth_size: [u32; 2],
                depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
                uniforms: Option<Uniforms>,
            }

            impl CadViewportPainter {
                fn ensure_resources(
                    &mut self,
                    device: &ProtocolObject<dyn MTLDevice>,
                    color_format: MTLPixelFormat,
                    size: [u32; 2],
                ) -> Result<()> {
                    if self.pipeline.is_none() {
                        let source = NSString::from_str(MSL);
                        let library = device
                            .newLibraryWithSource_options_error(&source, None)
                            .map_err(|err| {
                                anyhow::anyhow!("Metal shader compile failed: {err:?}")
                            })?;
                        let vs_name = NSString::from_str("vs_main");
                        let fs_name = NSString::from_str("fs_main");
                        let vs = library
                            .newFunctionWithName(&vs_name)
                            .context("missing vs_main")?;
                        let fs = library
                            .newFunctionWithName(&fs_name)
                            .context("missing fs_main")?;

                        let desc = MTLRenderPipelineDescriptor::new();
                        desc.setVertexFunction(Some(&vs));
                        desc.setFragmentFunction(Some(&fs));
                        desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                        // SAFETY: index 0 is within Metal's color attachment array.
                        let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
                        color.setPixelFormat(color_format);
                        color.setBlendingEnabled(true);
                        color.setRgbBlendOperation(MTLBlendOperation::Add);
                        color.setAlphaBlendOperation(MTLBlendOperation::Add);
                        color.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
                        color.setSourceAlphaBlendFactor(MTLBlendFactor::SourceAlpha);
                        color.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
                        color.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);

                        let pipeline = device
                            .newRenderPipelineStateWithDescriptor_error(&desc)
                            .map_err(|err| anyhow::anyhow!("Metal pipeline failed: {err:?}"))?;

                        let ds_desc = MTLDepthStencilDescriptor::new();
                        ds_desc.setDepthCompareFunction(MTLCompareFunction::Less);
                        ds_desc.setDepthWriteEnabled(true);
                        let depth_state = device
                            .newDepthStencilStateWithDescriptor(&ds_desc)
                            .context("creating depth stencil state")?;

                        let vertices = build_cad_part_mesh();
                        self.vertex_count = vertices.len();
                        let byte_len = vertices.len() * mem::size_of::<Vertex>();
                        // SAFETY: the pointer and `byte_len` describe the initialized
                        // `vertices` allocation, which Metal copies before returning.
                        let vertex_buf = unsafe {
                            device
                                .newBufferWithBytes_length_options(
                                    ptr::NonNull::from(vertices.as_slice()).cast(),
                                    byte_len,
                                    MTLResourceOptions::StorageModeShared,
                                )
                                .context("creating vertex buffer")?
                        };

                        self.pipeline = Some(pipeline);
                        self.depth_state = Some(depth_state);
                        self.vertex_buf = Some(vertex_buf);
                    }

                    if self.depth_texture.is_none() || self.depth_size != size {
                        let desc = MTLTextureDescriptor::new();
                        // SAFETY: the dimensions are nonzero and no larger than the
                        // window drawable, which Metal already allocated.
                        unsafe {
                            desc.setWidth(size[0].max(1) as usize);
                            desc.setHeight(size[1].max(1) as usize);
                        }
                        desc.setPixelFormat(MTLPixelFormat::Depth32Float);
                        desc.setUsage(MTLTextureUsage::RenderTarget);
                        desc.setStorageMode(MTLStorageMode::Private);
                        self.depth_texture = Some(
                            device
                                .newTextureWithDescriptor(&desc)
                                .context("creating Metal depth texture")?,
                        );
                        self.depth_size = size;
                    }
                    Ok(())
                }
            }

            impl GpuPainter for CadViewportPainter {
                type Snapshot = CadSnapshot;

                fn supports_backend(&self, backend: GpuBackend) -> bool {
                    backend == GpuBackend::Metal
                }

                fn prepare(
                    &mut self,
                    context: &mut GpuPrepareContext<'_>,
                    snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let metal = context.metal()?;
                    self.ensure_resources(metal.device, metal.color_format, metal.target.size)?;
                    self.uniforms = Some(compute_uniforms(
                        snapshot,
                        metal.target.bounds.size.width.0,
                        metal.target.bounds.size.height.0,
                        metal.target.opacity,
                        clip_remap(metal.target.clamped_viewport()),
                    ));
                    Ok(())
                }

                fn paint(
                    &mut self,
                    context: &mut GpuPaintContext<'_>,
                    _snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let metal = context.metal()?;
                    let uniforms = self.uniforms.context("uniforms not prepared")?;
                    // Metal rejects viewports that extend past the render target, so
                    // clamp it and let the vertex shader apply the matching remap.
                    let Some(viewport) = metal.target.clamped_viewport() else {
                        return Ok(());
                    };
                    let [left, top, width, height] = metal.target.scissor_rect();
                    if width == 0 || height == 0 {
                        return Ok(());
                    }
                    let pipeline = self.pipeline.as_ref().context("pipeline missing")?;
                    let depth_texture = self
                        .depth_texture
                        .as_deref()
                        .context("depth texture missing")?;
                    let vertex_buf = self
                        .vertex_buf
                        .as_deref()
                        .context("vertex buffer missing")?;
                    let pass_desc = MTLRenderPassDescriptor::new();
                    // SAFETY: index 0 is within Metal's color attachment array.
                    let color = unsafe { pass_desc.colorAttachments().objectAtIndexedSubscript(0) };
                    color.setTexture(Some(metal.color_target));
                    color.setLoadAction(MTLLoadAction::Load);
                    color.setStoreAction(MTLStoreAction::Store);

                    let depth = pass_desc.depthAttachment();
                    depth.setTexture(Some(depth_texture));
                    depth.setLoadAction(MTLLoadAction::Clear);
                    depth.setClearDepth(1.0);
                    depth.setStoreAction(MTLStoreAction::DontCare);

                    let encoder = metal
                        .command_buffer
                        .renderCommandEncoderWithDescriptor(&pass_desc)
                        .context("creating CAD render encoder")?;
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
                    encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
                    encoder.setCullMode(MTLCullMode::Back);
                    encoder.setRenderPipelineState(pipeline);
                    encoder.setDepthStencilState(self.depth_state.as_deref());
                    // SAFETY: buffer indices match the shader's `[[buffer(n)]]` bindings,
                    // Metal copies `uniforms` during the `set*Bytes` calls, and
                    // `vertex_buf` holds `vertex_count` vertices.
                    unsafe {
                        encoder.setVertexBuffer_offset_atIndex(Some(vertex_buf), 0, 0);
                        encoder.setVertexBytes_length_atIndex(
                            ptr::NonNull::from(&uniforms).cast(),
                            mem::size_of::<Uniforms>(),
                            1,
                        );
                        encoder.setFragmentBytes_length_atIndex(
                            ptr::NonNull::from(&uniforms).cast(),
                            mem::size_of::<Uniforms>(),
                            1,
                        );
                        encoder.drawPrimitives_vertexStart_vertexCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            self.vertex_count,
                        );
                    }
                    encoder.endEncoding();
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    *self = Self::default();
                }
            }
        }
    }
    _ => {
        mod backend {
            use super::*;

            #[derive(Default)]
            pub struct CadViewportPainter;

            impl GpuPainter for CadViewportPainter {
                type Snapshot = CadSnapshot;
                fn supports_backend(&self, _backend: GpuBackend) -> bool {
                    false
                }
                fn reset(&mut self, _reason: GpuResetReason) {}
            }
        }
    }
}

struct CadApp {
    left_painter: GpuPainterHandle<CadSnapshot>,
    right_painter: GpuPainterHandle<CadSnapshot>,
    yaw: f32,
    pitch: f32,
    animating: bool,
    last_tick: Instant,
    drag_origin: Option<Point<Pixels>>,
}

impl CadApp {
    fn new(window: &mut Window) -> Result<Self> {
        let left_painter = window.register_gpu_painter(backend::CadViewportPainter::default())?;
        let right_painter = window.register_gpu_painter(backend::CadViewportPainter::default())?;

        Ok(Self {
            left_painter,
            right_painter,
            yaw: 0.6,
            pitch: 0.45,
            animating: true,
            last_tick: Instant::now(),
            drag_origin: None,
        })
    }

    fn viewport_card(
        &self,
        title: &'static str,
        handle: GpuPainterHandle<CadSnapshot>,
        snapshot: CadSnapshot,
    ) -> impl IntoElement {
        let encoded = handle.status().encoded;
        let last_error = handle.status().last_error;
        div()
            .flex_1()
            .h_full()
            .relative()
            .rounded_md()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(0x30363d))
            .bg(rgb(0x141920))
            .child(
                canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let _ = window.paint_gpu(bounds, &handle, Arc::new(snapshot.clone()));
                    },
                )
                .size_full(),
            )
            // Opaque HUD overlay above the native 3D viewport
            .child(
                div()
                    .absolute()
                    .top(px(12.0))
                    .left(px(12.0))
                    .px_3()
                    .py_1()
                    .rounded_sm()
                    .bg(rgba(0x161b22ee))
                    .border_1()
                    .border_color(rgb(0x3b434d))
                    .text_xs()
                    .text_color(rgb(0xe6edf3))
                    .child(SharedString::from(match last_error {
                        Some(err) => format!("{title} | error: {err}"),
                        None => format!("{title} | frames: {encoded}"),
                    })),
            )
    }
}

impl Render for CadApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last_tick).as_secs_f32();
        self.last_tick = now;
        if self.animating {
            if self.drag_origin.is_none() {
                self.yaw += dt * 0.85;
            }
            // Keep rendering while the orbit runs; dragging only pauses it.
            window.request_animation_frame();
        }

        let left_snap = CadSnapshot {
            yaw: self.yaw,
            pitch: self.pitch,
        };
        let right_snap = CadSnapshot {
            yaw: -self.yaw + 1.2,
            pitch: 0.85,
        };

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x0d1117))
            .p_4()
            .gap_3()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, _| {
                    this.drag_origin = Some(event.position);
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if let Some(prev) = this.drag_origin {
                    let dx = (event.position.x - prev.x).as_f32();
                    let dy = (event.position.y - prev.y).as_f32();
                    this.yaw += dx * 0.01;
                    this.pitch = (this.pitch + dy * 0.01).clamp(-1.4, 1.4);
                    this.drag_origin = Some(event.position);
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, _| {
                    this.drag_origin = None;
                }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(0x161b22))
                    .border_1()
                    .border_color(rgb(0x30363d))
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(0xe6edf3))
                            .child("GPUI Native GPU Painter — CAD 3D Viewport (drag to orbit)"),
                    )
                    .child(
                        div()
                            .id("toggle-anim")
                            .px_3()
                            .py_1()
                            .rounded_sm()
                            .bg(rgb(0x238636))
                            .text_xs()
                            .text_color(rgb(0xffffff))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.animating = !this.animating;
                                this.last_tick = Instant::now();
                                cx.notify();
                            }))
                            .child(if self.animating {
                                "Pause Orbit"
                            } else {
                                "Resume Orbit"
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .gap_3()
                    .child(self.viewport_card(
                        "Perspective Viewport",
                        self.left_painter.clone(),
                        left_snap,
                    ))
                    .child(self.viewport_card(
                        "Top-Isometric Viewport",
                        self.right_painter.clone(),
                        right_snap,
                    )),
            )
    }
}

fn main() {
    env_logger::init();
    application().run(|cx: &mut App| {
        example_support::load_fonts(cx);
        let bounds = Bounds::centered(None, size(px(1080.0), px(640.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |window, cx| {
                cx.new(|_| CadApp::new(window).expect("failed to initialize CAD viewport"))
            },
        )
        .detach();
    });
}
