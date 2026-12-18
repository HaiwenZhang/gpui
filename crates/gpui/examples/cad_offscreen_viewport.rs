//! Demonstrates offscreen MSAA + depth CAD rendering with cached texture
//! reuse and fast composition into GPUI via `gpui::GpuPainter`.
//!
//! Key behaviors shown:
//! - `prepare` renders a 3D CAD part into an application-owned 4x MSAA color +
//!   depth target and resolves it into a 1x texture.
//! - When camera angle and viewport size have not changed (e.g., while orbiting
//!   is paused and only GPUI UI elements update or opacity changes), `prepare`
//!   skips 3D rendering entirely and reuses the cached offscreen texture.
//! - Composition draws the resolved texture into GPUI using `SharedPass` on
//!   Linux (wgpu) and macOS (Metal), or `OwnPass` on Windows (D3D11).
//!
//! Run with:
//! `cargo run -p gpui --example cad_offscreen_viewport`

#[path = "example_support/fonts.rs"]
mod example_support;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::Result;
use gpui::{
    App, AppContext, Bounds, Context, GpuBackend, GpuPainter, GpuPainterHandle, GpuResetReason,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, Point, Render, SharedString,
    Window, WindowBounds, WindowOptions, canvas, div, prelude::*, px, rgb, rgba, size,
};
use gpui_platform::application;

#[derive(Clone, Default)]
struct OffscreenMetrics {
    offscreen_renders: Arc<AtomicU64>,
    cache_hits: Arc<AtomicU64>,
}

// Camera snapshot plus the scene helpers shared by the native backends below.
cfg_select! {
    any(target_os = "windows", target_os = "linux", target_os = "freebsd", target_os = "macos") => {
        use gpui::GpuPrepareContext;
        use scene_math::*;

        #[derive(Clone, Debug)]
        pub struct OffscreenCadSnapshot {
            yaw: f32,
            pitch: f32,
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        struct CacheKey {
            yaw_bits: u32,
            pitch_bits: u32,
            width: u32,
            height: u32,
        }

        impl CacheKey {
            fn new(snapshot: &OffscreenCadSnapshot, width: u32, height: u32) -> Self {
                Self {
                    yaw_bits: snapshot.yaw.to_bits(),
                    pitch_bits: snapshot.pitch.to_bits(),
                    width,
                    height,
                }
            }
        }

        mod scene_math {
            use super::OffscreenCadSnapshot;

            #[repr(C)]
            #[derive(Clone, Copy)]
            pub struct Vertex {
                pub position: [f32; 3],
                pub normal: [f32; 3],
                pub color: [f32; 3],
            }

            #[repr(C)]
            #[derive(Clone, Copy)]
            pub struct SceneUniforms {
                pub mvp: [[f32; 4]; 4],
                pub model: [[f32; 4]; 4],
            }

            pub fn build_cad_assembly_mesh() -> Vec<Vertex> {
                let mut vertices = Vec::new();
                // Base flange plate
                push_box(
                    &mut vertices,
                    [-0.85, -0.40, -0.60],
                    [0.85, -0.10, 0.60],
                    [
                        [0.24, 0.56, 0.92],
                        [0.18, 0.44, 0.78],
                        [0.36, 0.72, 0.98],
                        [0.14, 0.30, 0.52],
                        [0.28, 0.64, 0.95],
                        [0.20, 0.48, 0.82],
                    ],
                );
                // Mid housing block
                push_box(
                    &mut vertices,
                    [-0.50, -0.10, -0.35],
                    [0.40, 0.35, 0.35],
                    [
                        [0.95, 0.58, 0.22],
                        [0.80, 0.46, 0.18],
                        [0.98, 0.74, 0.36],
                        [0.65, 0.35, 0.14],
                        [0.90, 0.52, 0.20],
                        [0.75, 0.42, 0.16],
                    ],
                );
                // Offset vertical boss
                push_box(
                    &mut vertices,
                    [-0.25, 0.35, -0.20],
                    [0.15, 0.72, 0.20],
                    [
                        [0.32, 0.80, 0.55],
                        [0.24, 0.65, 0.44],
                        [0.44, 0.90, 0.66],
                        [0.18, 0.48, 0.32],
                        [0.36, 0.84, 0.58],
                        [0.26, 0.68, 0.46],
                    ],
                );
                vertices
            }

            fn push_box(
                out: &mut Vec<Vertex>,
                min: [f32; 3],
                max: [f32; 3],
                colors: [[f32; 3]; 6],
            ) {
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
                    for i in [0, 1, 2, 0, 2, 3] {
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
                        out[c][r] = a[0][r] * b[c][0]
                            + a[1][r] * b[c][1]
                            + a[2][r] * b[c][2]
                            + a[3][r] * b[c][3];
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

            pub fn compute_scene_uniforms(
                snapshot: &OffscreenCadSnapshot,
                width: u32,
                height: u32,
            ) -> SceneUniforms {
                let aspect = (width as f32 / height.max(1) as f32).max(0.01);
                let model = mat4_mul(mat4_rot_x(snapshot.pitch), mat4_rot_y(snapshot.yaw));
                let view = mat4_translate(0.0, -0.08, -3.1);
                let proj = mat4_perspective_zo(45.0_f32.to_radians(), aspect, 0.1, 20.0);
                SceneUniforms {
                    mvp: mat4_mul(proj, mat4_mul(view, model)),
                    model,
                }
            }

            pub fn offscreen_dimensions(
                bounds_width: f32,
                bounds_height: f32,
                max_dim: u32,
            ) -> [u32; 2] {
                [
                    (bounds_width.round().max(1.0) as u32).min(max_dim),
                    (bounds_height.round().max(1.0) as u32).min(max_dim),
                ]
            }
        }
    }
    _ => {
        /// Unsupported platforms never draw the scene, so the camera fields
        /// are only carried along.
        #[derive(Clone, Debug)]
        #[allow(dead_code)]
        pub struct OffscreenCadSnapshot {
            yaw: f32,
            pitch: f32,
        }
    }
}

cfg_select! {
    target_os = "windows" => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui::GpuPaintContext;
            use gpui_renderer_d3d11::{
                D3D11GpuPaintContextExt as _, D3D11GpuPrepareContextExt as _,
            };
            use std::{ffi::c_void, mem};
            use windows::Win32::Graphics::{
                Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::D3DCompile},
                Direct3D11::{
                    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET,
                    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_VERTEX_BUFFER, D3D11_BLEND_DESC,
                    D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                    D3D11_BUFFER_DESC, D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL,
                    D3D11_COMPARISON_LESS, D3D11_CULL_BACK, D3D11_CULL_NONE,
                    D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_WRITE_MASK_ALL, D3D11_FILL_SOLID,
                    D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_INPUT_ELEMENT_DESC,
                    D3D11_INPUT_PER_VERTEX_DATA, D3D11_RASTERIZER_DESC,
                    D3D11_RENDER_TARGET_BLEND_DESC, D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION,
                    D3D11_SAMPLER_DESC, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE_ADDRESS_CLAMP,
                    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_VIEWPORT, ID3D11BlendState,
                    ID3D11Buffer, ID3D11DepthStencilState, ID3D11DepthStencilView, ID3D11Device,
                    ID3D11InputLayout, ID3D11PixelShader, ID3D11RasterizerState,
                    ID3D11RenderTargetView, ID3D11SamplerState, ID3D11ShaderResourceView,
                    ID3D11Texture2D, ID3D11VertexShader,
                },
                Dxgi::Common::{
                    DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT,
                    DXGI_SAMPLE_DESC,
                },
            };
            use windows::core::PCSTR;

            const HLSL: &str = r#"
                cbuffer SceneUniforms : register(b0) {
                    float4x4 u_mvp;
                    float4x4 u_model;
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
                VsOut vs_scene(VsIn input) {
                    VsOut o;
                    o.pos = mul(u_mvp, float4(input.pos, 1.0));
                    o.normal = normalize(mul((float3x3)u_model, input.normal));
                    o.color = input.color;
                    return o;
                }
                float4 ps_scene(VsOut input) : SV_Target {
                    float3 light_dir = normalize(float3(0.55, 0.85, 0.65));
                    float ndotl = max(dot(normalize(input.normal), light_dir), 0.0);
                    float3 lit = input.color * (0.28 + 0.72 * ndotl);
                    return float4(lit, 1.0);
                }

                cbuffer CompositeUniforms : register(b0) {
                    float4 u_opacity;
                };
                Texture2D u_offscreen : register(t0);
                SamplerState u_sampler : register(s0);
                struct CompositeOut {
                    float4 pos : SV_Position;
                    float2 uv : TEXCOORD0;
                };
                CompositeOut vs_composite(uint vid : SV_VertexID) {
                    float2 pos[3] = {
                        float2(-1.0, -1.0),
                        float2(3.0, -1.0),
                        float2(-1.0, 3.0)
                    };
                    CompositeOut o;
                    o.pos = float4(pos[vid], 0.0, 1.0);
                    o.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
                    return o;
                }
                float4 ps_composite(CompositeOut input) : SV_Target {
                    // MSAA resolve over a transparent (0,0,0,0) clear produces premultiplied alpha.
                    return u_offscreen.Sample(u_sampler, input.uv) * u_opacity.x;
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
                    anyhow::bail!("HLSL compile failed ({entry}): {err} {msg}");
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

            struct OffscreenTargets {
                size: [u32; 2],
                format: DXGI_FORMAT,
                sample_count: u32,
                msaa_color: Option<ID3D11Texture2D>,
                render_rtv: ID3D11RenderTargetView,
                depth_dsv: ID3D11DepthStencilView,
                resolved_color: ID3D11Texture2D,
                resolved_srv: ID3D11ShaderResourceView,
            }

            pub struct OffscreenCadPainter {
                metrics: OffscreenMetrics,
                scene_vs: Option<ID3D11VertexShader>,
                scene_ps: Option<ID3D11PixelShader>,
                scene_layout: Option<ID3D11InputLayout>,
                scene_rs: Option<ID3D11RasterizerState>,
                scene_ds: Option<ID3D11DepthStencilState>,
                vertex_buf: Option<ID3D11Buffer>,
                vertex_count: u32,
                scene_ubuf: Option<ID3D11Buffer>,

                comp_vs: Option<ID3D11VertexShader>,
                comp_ps: Option<ID3D11PixelShader>,
                comp_rs: Option<ID3D11RasterizerState>,
                comp_blend: Option<ID3D11BlendState>,
                comp_sampler: Option<ID3D11SamplerState>,
                comp_ubuf: Option<ID3D11Buffer>,

                targets: Option<OffscreenTargets>,
                cached_key: Option<CacheKey>,
            }

            impl OffscreenCadPainter {
                pub fn new(metrics: OffscreenMetrics) -> Self {
                    Self {
                        metrics,
                        scene_vs: None,
                        scene_ps: None,
                        scene_layout: None,
                        scene_rs: None,
                        scene_ds: None,
                        vertex_buf: None,
                        vertex_count: 0,
                        scene_ubuf: None,
                        comp_vs: None,
                        comp_ps: None,
                        comp_rs: None,
                        comp_blend: None,
                        comp_sampler: None,
                        comp_ubuf: None,
                        targets: None,
                        cached_key: None,
                    }
                }

                fn ensure_pipelines(&mut self, device: &ID3D11Device) -> Result<()> {
                    if self.scene_vs.is_some() {
                        return Ok(());
                    }
                    let scene_vs_bytes = compile("vs_scene", "vs_5_0")?;
                    let scene_ps_bytes = compile("ps_scene", "ps_5_0")?;
                    let comp_vs_bytes = compile("vs_composite", "vs_5_0")?;
                    let comp_ps_bytes = compile("ps_composite", "ps_5_0")?;

                    let vertices = build_cad_assembly_mesh();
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
                        let mut scene_vs = None;
                        let mut scene_ps = None;
                        let mut scene_layout = None;
                        let mut comp_vs = None;
                        let mut comp_ps = None;
                        device.CreateVertexShader(&scene_vs_bytes, None, Some(&mut scene_vs))?;
                        device.CreatePixelShader(&scene_ps_bytes, None, Some(&mut scene_ps))?;
                        device.CreateInputLayout(
                            &elements,
                            &scene_vs_bytes,
                            Some(&mut scene_layout),
                        )?;
                        device.CreateVertexShader(&comp_vs_bytes, None, Some(&mut comp_vs))?;
                        device.CreatePixelShader(&comp_ps_bytes, None, Some(&mut comp_ps))?;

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

                        let mut scene_ubuf = None;
                        device.CreateBuffer(
                            &D3D11_BUFFER_DESC {
                                ByteWidth: mem::size_of::<SceneUniforms>() as u32,
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut scene_ubuf),
                        )?;

                        let mut comp_ubuf = None;
                        device.CreateBuffer(
                            &D3D11_BUFFER_DESC {
                                ByteWidth: mem::size_of::<[f32; 4]>() as u32,
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut comp_ubuf),
                        )?;

                        let mut scene_rs = None;
                        device.CreateRasterizerState(
                            &D3D11_RASTERIZER_DESC {
                                FillMode: D3D11_FILL_SOLID,
                                CullMode: D3D11_CULL_BACK,
                                FrontCounterClockwise: true.into(),
                                MultisampleEnable: true.into(),
                                DepthClipEnable: true.into(),
                                ..Default::default()
                            },
                            Some(&mut scene_rs),
                        )?;

                        let mut scene_ds = None;
                        device.CreateDepthStencilState(
                            &D3D11_DEPTH_STENCIL_DESC {
                                DepthEnable: true.into(),
                                DepthWriteMask: D3D11_DEPTH_WRITE_MASK_ALL,
                                DepthFunc: D3D11_COMPARISON_LESS,
                                ..Default::default()
                            },
                            Some(&mut scene_ds),
                        )?;

                        let mut comp_rs = None;
                        device.CreateRasterizerState(
                            &D3D11_RASTERIZER_DESC {
                                FillMode: D3D11_FILL_SOLID,
                                CullMode: D3D11_CULL_NONE,
                                ScissorEnable: true.into(),
                                DepthClipEnable: true.into(),
                                ..Default::default()
                            },
                            Some(&mut comp_rs),
                        )?;

                        let mut blend_desc = D3D11_BLEND_DESC::default();
                        blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                            BlendEnable: true.into(),
                            // Premultiplied alpha blending matches the resolved offscreen output.
                            SrcBlend: D3D11_BLEND_ONE,
                            DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOp: D3D11_BLEND_OP_ADD,
                            SrcBlendAlpha: D3D11_BLEND_ONE,
                            DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                            BlendOpAlpha: D3D11_BLEND_OP_ADD,
                            RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
                        };
                        let mut comp_blend = None;
                        device.CreateBlendState(&blend_desc, Some(&mut comp_blend))?;

                        let mut comp_sampler = None;
                        device.CreateSamplerState(
                            &D3D11_SAMPLER_DESC {
                                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                                MaxLOD: f32::MAX,
                                ..Default::default()
                            },
                            Some(&mut comp_sampler),
                        )?;

                        self.scene_vs = scene_vs;
                        self.scene_ps = scene_ps;
                        self.scene_layout = scene_layout;
                        self.scene_rs = scene_rs;
                        self.scene_ds = scene_ds;
                        self.vertex_buf = vbuf;
                        self.scene_ubuf = scene_ubuf;
                        self.comp_vs = comp_vs;
                        self.comp_ps = comp_ps;
                        self.comp_rs = comp_rs;
                        self.comp_blend = comp_blend;
                        self.comp_sampler = comp_sampler;
                        self.comp_ubuf = comp_ubuf;
                    }
                    Ok(())
                }

                fn ensure_targets(
                    &mut self,
                    device: &ID3D11Device,
                    format: DXGI_FORMAT,
                    size: [u32; 2],
                ) -> Result<()> {
                    if self
                        .targets
                        .as_ref()
                        .is_some_and(|t| t.size == size && t.format == format)
                    {
                        return Ok(());
                    }
                    self.cached_key = None;

                    // SAFETY: `CheckMultisampleQualityLevels` only reads its by-value
                    // arguments on a valid device.
                    let sample_count = unsafe {
                        let color_ok =
                            device.CheckMultisampleQualityLevels(format, 4).unwrap_or(0) > 0;
                        let depth_ok = device
                            .CheckMultisampleQualityLevels(DXGI_FORMAT_D32_FLOAT, 4)
                            .unwrap_or(0)
                            > 0;
                        if color_ok && depth_ok { 4 } else { 1 }
                    };

                    // SAFETY: each descriptor outlives the call that reads it, no initial
                    // data is passed, every view is created from a texture created just
                    // above on the same device, and out-parameters are valid `Option`s.
                    unsafe {
                        let mut resolved_tex: Option<ID3D11Texture2D> = None;
                        device.CreateTexture2D(
                            &D3D11_TEXTURE2D_DESC {
                                Width: size[0],
                                Height: size[1],
                                MipLevels: 1,
                                ArraySize: 1,
                                Format: format,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: (D3D11_BIND_SHADER_RESOURCE.0
                                    | D3D11_BIND_RENDER_TARGET.0)
                                    as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut resolved_tex),
                        )?;
                        let resolved_color =
                            resolved_tex.context("resolved color texture missing")?;
                        let mut resolved_srv = None;
                        device.CreateShaderResourceView(
                            &resolved_color,
                            None,
                            Some(&mut resolved_srv),
                        )?;
                        let resolved_srv = resolved_srv.context("resolved SRV missing")?;

                        let (msaa_color, render_rtv) = if sample_count > 1 {
                            let mut msaa_tex: Option<ID3D11Texture2D> = None;
                            device.CreateTexture2D(
                                &D3D11_TEXTURE2D_DESC {
                                    Width: size[0],
                                    Height: size[1],
                                    MipLevels: 1,
                                    ArraySize: 1,
                                    Format: format,
                                    SampleDesc: DXGI_SAMPLE_DESC {
                                        Count: sample_count,
                                        Quality: 0,
                                    },
                                    Usage: D3D11_USAGE_DEFAULT,
                                    BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                                    ..Default::default()
                                },
                                None,
                                Some(&mut msaa_tex),
                            )?;
                            let msaa_tex = msaa_tex.context("MSAA color texture missing")?;
                            let mut rtv = None;
                            device.CreateRenderTargetView(&msaa_tex, None, Some(&mut rtv))?;
                            (Some(msaa_tex), rtv.context("MSAA RTV missing")?)
                        } else {
                            let mut rtv = None;
                            device.CreateRenderTargetView(&resolved_color, None, Some(&mut rtv))?;
                            (None, rtv.context("offscreen RTV missing")?)
                        };

                        let mut depth_tex: Option<ID3D11Texture2D> = None;
                        device.CreateTexture2D(
                            &D3D11_TEXTURE2D_DESC {
                                Width: size[0],
                                Height: size[1],
                                MipLevels: 1,
                                ArraySize: 1,
                                Format: DXGI_FORMAT_D32_FLOAT,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: sample_count,
                                    Quality: 0,
                                },
                                Usage: D3D11_USAGE_DEFAULT,
                                BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
                                ..Default::default()
                            },
                            None,
                            Some(&mut depth_tex),
                        )?;
                        let depth_tex = depth_tex.context("offscreen depth texture missing")?;
                        let mut depth_dsv = None;
                        device.CreateDepthStencilView(&depth_tex, None, Some(&mut depth_dsv))?;
                        let depth_dsv = depth_dsv.context("offscreen DSV missing")?;

                        self.targets = Some(OffscreenTargets {
                            size,
                            format,
                            sample_count,
                            msaa_color,
                            render_rtv,
                            depth_dsv,
                            resolved_color,
                            resolved_srv,
                        });
                    }
                    Ok(())
                }
            }

            impl GpuPainter for OffscreenCadPainter {
                type Snapshot = OffscreenCadSnapshot;

                fn supports_backend(&self, backend: GpuBackend) -> bool {
                    backend == GpuBackend::D3D11
                }

                fn prepare(
                    &mut self,
                    context: &mut GpuPrepareContext<'_>,
                    snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let d3d = context.d3d11()?;
                    self.ensure_pipelines(d3d.device)?;
                    let offscreen_size = offscreen_dimensions(
                        d3d.target.bounds.size.width.0,
                        d3d.target.bounds.size.height.0,
                        D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION,
                    );
                    self.ensure_targets(d3d.device, d3d.color_format, offscreen_size)?;

                    let opacity = [d3d.target.opacity, 0.0, 0.0, 0.0];
                    let comp_ubuf = self
                        .comp_ubuf
                        .as_ref()
                        .context("composite uniform buffer missing")?;
                    // SAFETY: `opacity` is 16 bytes, exactly the size of `comp_ubuf`,
                    // and D3D11 copies it before returning.
                    unsafe {
                        d3d.context.UpdateSubresource(
                            comp_ubuf,
                            0,
                            None,
                            opacity.as_ptr().cast(),
                            0,
                            0,
                        );
                    }

                    let key = CacheKey::new(snapshot, offscreen_size[0], offscreen_size[1]);
                    if self.cached_key == Some(key) {
                        self.metrics.cache_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }

                    let uniforms =
                        compute_scene_uniforms(snapshot, offscreen_size[0], offscreen_size[1]);
                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    let scene_ubuf = self
                        .scene_ubuf
                        .as_ref()
                        .context("scene uniform buffer missing")?;
                    let stride = mem::size_of::<Vertex>() as u32;
                    let offset = 0u32;
                    // SAFETY: `uniforms` is a `#[repr(C)]` value exactly the size of
                    // `scene_ubuf` and is copied before `UpdateSubresource` returns; all
                    // bound objects were created on `d3d.device` and are kept alive by
                    // `self`; the vertex buffer holds `vertex_count` vertices of
                    // `stride` bytes; and the resolve source and destination share size
                    // and format.
                    unsafe {
                        d3d.context.UpdateSubresource(
                            scene_ubuf,
                            0,
                            None,
                            (&uniforms as *const SceneUniforms).cast(),
                            0,
                            0,
                        );
                        d3d.context
                            .ClearRenderTargetView(&targets.render_rtv, &[0.0, 0.0, 0.0, 0.0]);
                        d3d.context.ClearDepthStencilView(
                            &targets.depth_dsv,
                            D3D11_CLEAR_DEPTH.0,
                            1.0,
                            0,
                        );
                        d3d.context.OMSetRenderTargets(
                            Some(&[Some(targets.render_rtv.clone())]),
                            &targets.depth_dsv,
                        );
                        d3d.context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                            TopLeftX: 0.0,
                            TopLeftY: 0.0,
                            Width: offscreen_size[0] as f32,
                            Height: offscreen_size[1] as f32,
                            MinDepth: 0.0,
                            MaxDepth: 1.0,
                        }]));
                        d3d.context.RSSetState(self.scene_rs.as_ref());
                        d3d.context
                            .OMSetDepthStencilState(self.scene_ds.as_ref(), 0);
                        d3d.context
                            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                        d3d.context.IASetInputLayout(self.scene_layout.as_ref());
                        d3d.context.IASetVertexBuffers(
                            0,
                            1,
                            Some(&self.vertex_buf),
                            Some(&stride),
                            Some(&offset),
                        );
                        d3d.context.VSSetShader(self.scene_vs.as_ref(), None);
                        d3d.context.PSSetShader(self.scene_ps.as_ref(), None);
                        d3d.context
                            .VSSetConstantBuffers(0, Some(std::slice::from_ref(&self.scene_ubuf)));
                        d3d.context.Draw(self.vertex_count, 0);

                        if targets.sample_count > 1
                            && let Some(msaa_color) = &targets.msaa_color
                        {
                            d3d.context.ResolveSubresource(
                                &targets.resolved_color,
                                0,
                                msaa_color,
                                0,
                                d3d.color_format,
                            );
                        }
                    }
                    self.cached_key = Some(key);
                    self.metrics
                        .offscreen_renders
                        .fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }

                fn paint(
                    &mut self,
                    context: &mut GpuPaintContext<'_>,
                    _snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let d3d = context.d3d11()?;
                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    let srv = Some(targets.resolved_srv.clone());
                    // SAFETY: all bound objects were created on `d3d.device` and are kept
                    // alive by `self`; GPUI pre-bound the window target, viewport and
                    // scissor, and the full-screen triangle needs no vertex buffer.
                    unsafe {
                        d3d.context.RSSetState(self.comp_rs.as_ref());
                        d3d.context
                            .OMSetBlendState(self.comp_blend.as_ref(), None, 0xFFFF_FFFF);
                        d3d.context
                            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                        d3d.context.IASetInputLayout(None);
                        d3d.context.VSSetShader(self.comp_vs.as_ref(), None);
                        d3d.context.PSSetShader(self.comp_ps.as_ref(), None);
                        d3d.context
                            .PSSetConstantBuffers(0, Some(std::slice::from_ref(&self.comp_ubuf)));
                        d3d.context
                            .PSSetShaderResources(0, Some(std::slice::from_ref(&srv)));
                        d3d.context
                            .PSSetSamplers(0, Some(std::slice::from_ref(&self.comp_sampler)));
                        d3d.context.Draw(3, 0);
                    }
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    let metrics = self.metrics.clone();
                    *self = Self::new(metrics);
                }
            }
        }
    }
    any(target_os = "linux", target_os = "freebsd") => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui::{GpuCapabilities, GpuDrawMode, GpuPassContext};
            use gpui_renderer_wgpu::{
                WgpuGpuPassContextExt as _, WgpuGpuPrepareContextExt as _, wgpu,
            };
            use std::mem;

            const SCENE_WGSL: &str = r#"
                struct SceneUniforms {
                    mvp: mat4x4<f32>,
                    model: mat4x4<f32>,
                };
                @group(0) @binding(0) var<uniform> u: SceneUniforms;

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
                fn vs_scene(input: VsIn) -> VsOut {
                    var out: VsOut;
                    out.pos = u.mvp * vec4(input.pos, 1.0);
                    out.normal = normalize((u.model * vec4(input.normal, 0.0)).xyz);
                    out.color = input.color;
                    return out;
                }

                @fragment
                fn fs_scene(input: VsOut) -> @location(0) vec4<f32> {
                    let light_dir = normalize(vec3(0.55, 0.85, 0.65));
                    let ndotl = max(dot(normalize(input.normal), light_dir), 0.0);
                    let lit = input.color * (0.28 + 0.72 * ndotl);
                    return vec4(lit, 1.0);
                }
            "#;

            const COMPOSITE_WGSL: &str = r#"
                @group(0) @binding(0) var u_tex: texture_2d<f32>;
                @group(0) @binding(1) var u_sampler: sampler;
                @group(0) @binding(2) var<uniform> u_opacity: vec4<f32>;

                struct VsOut {
                    @builtin(position) pos: vec4<f32>,
                    @location(0) uv: vec2<f32>,
                };

                @vertex
                fn vs_composite(@builtin(vertex_index) vid: u32) -> VsOut {
                    var pos = array<vec2<f32>, 3>(
                        vec2(-1.0, -1.0),
                        vec2(3.0, -1.0),
                        vec2(-1.0, 3.0),
                    );
                    var out: VsOut;
                    out.pos = vec4(pos[vid], 0.0, 1.0);
                    out.uv = vec2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
                    return out;
                }

                @fragment
                fn fs_composite(input: VsOut) -> @location(0) vec4<f32> {
                    return textureSample(u_tex, u_sampler, input.uv) * u_opacity.x;
                }
            "#;

            struct OffscreenTargets {
                size: [u32; 2],
                format: wgpu::TextureFormat,
                msaa_view: wgpu::TextureView,
                depth_view: wgpu::TextureView,
                resolved_view: wgpu::TextureView,
                composite_bind_group: wgpu::BindGroup,
            }

            pub struct OffscreenCadPainter {
                metrics: OffscreenMetrics,
                scene_format: Option<wgpu::TextureFormat>,
                scene_pipeline: Option<wgpu::RenderPipeline>,
                vertex_buf: Option<wgpu::Buffer>,
                vertex_count: u32,
                scene_ubuf: Option<wgpu::Buffer>,
                scene_bg: Option<wgpu::BindGroup>,

                comp_bgl: Option<wgpu::BindGroupLayout>,
                comp_sampler: Option<wgpu::Sampler>,
                comp_ubuf: Option<wgpu::Buffer>,
                comp_pipeline_key: Option<(wgpu::TextureFormat, Option<wgpu::TextureFormat>)>,
                comp_pipeline: Option<wgpu::RenderPipeline>,

                targets: Option<OffscreenTargets>,
                cached_key: Option<CacheKey>,
            }

            impl OffscreenCadPainter {
                pub fn new(metrics: OffscreenMetrics) -> Self {
                    Self {
                        metrics,
                        scene_format: None,
                        scene_pipeline: None,
                        vertex_buf: None,
                        vertex_count: 0,
                        scene_ubuf: None,
                        scene_bg: None,
                        comp_bgl: None,
                        comp_sampler: None,
                        comp_ubuf: None,
                        comp_pipeline_key: None,
                        comp_pipeline: None,
                        targets: None,
                        cached_key: None,
                    }
                }

                fn ensure_scene_resources(
                    &mut self,
                    device: &wgpu::Device,
                    queue: &wgpu::Queue,
                    format: wgpu::TextureFormat,
                    size: [u32; 2],
                ) -> Result<()> {
                    if self.scene_pipeline.is_none() || self.scene_format != Some(format) {
                        self.scene_format = Some(format);
                        self.cached_key = None;
                        let vertices = build_cad_assembly_mesh();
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
                            label: Some("cad_offscreen_vertices"),
                            size: vertex_bytes.len() as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        queue.write_buffer(&vertex_buf, 0, vertex_bytes);

                        let scene_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("cad_offscreen_scene_u"),
                            size: mem::size_of::<SceneUniforms>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let scene_bgl =
                            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("cad_offscreen_scene_bgl"),
                                entries: &[wgpu::BindGroupLayoutEntry {
                                    binding: 0,
                                    visibility: wgpu::ShaderStages::VERTEX,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Uniform,
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                }],
                            });
                        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("cad_offscreen_scene_bg"),
                            layout: &scene_bgl,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: scene_ubuf.as_entire_binding(),
                            }],
                        });
                        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("cad_offscreen_scene_shader"),
                            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
                        });
                        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("cad_offscreen_scene_pl"),
                            bind_group_layouts: &[Some(&scene_bgl)],
                            immediate_size: 0,
                        });
                        let scene_pipeline =
                            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("cad_offscreen_scene_pipeline"),
                                layout: Some(&pl),
                                vertex: wgpu::VertexState {
                                    module: &shader,
                                    entry_point: Some("vs_scene"),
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
                                    entry_point: Some("fs_scene"),
                                    targets: &[Some(format.into())],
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
                                multisample: wgpu::MultisampleState {
                                    count: 4,
                                    ..Default::default()
                                },
                                multiview_mask: None,
                                cache: None,
                            });

                        let comp_bgl =
                            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("cad_offscreen_comp_bgl"),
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
                        let comp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                            label: Some("cad_offscreen_sampler"),
                            mag_filter: wgpu::FilterMode::Linear,
                            min_filter: wgpu::FilterMode::Linear,
                            ..Default::default()
                        });
                        let comp_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("cad_offscreen_comp_u"),
                            size: 16,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });

                        self.scene_pipeline = Some(scene_pipeline);
                        self.vertex_buf = Some(vertex_buf);
                        self.scene_ubuf = Some(scene_ubuf);
                        self.scene_bg = Some(scene_bg);
                        self.comp_bgl = Some(comp_bgl);
                        self.comp_sampler = Some(comp_sampler);
                        self.comp_ubuf = Some(comp_ubuf);
                    }

                    if self
                        .targets
                        .as_ref()
                        .is_none_or(|t| t.size != size || t.format != format)
                    {
                        self.cached_key = None;
                        let extent = wgpu::Extent3d {
                            width: size[0],
                            height: size[1],
                            depth_or_array_layers: 1,
                        };
                        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("cad_offscreen_msaa"),
                            size: extent,
                            mip_level_count: 1,
                            sample_count: 4,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("cad_offscreen_depth"),
                            size: extent,
                            mip_level_count: 1,
                            sample_count: 4,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Depth32Float,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        let resolved_tex = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("cad_offscreen_resolved"),
                            size: extent,
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        let resolved_view =
                            resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());
                        let comp_bgl = self
                            .comp_bgl
                            .as_ref()
                            .context("composite bind group layout missing")?;
                        let comp_sampler = self
                            .comp_sampler
                            .as_ref()
                            .context("composite sampler missing")?;
                        let comp_ubuf = self
                            .comp_ubuf
                            .as_ref()
                            .context("composite uniform buffer missing")?;
                        let composite_bind_group =
                            device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("cad_offscreen_comp_bg"),
                                layout: comp_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(
                                            &resolved_view,
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(comp_sampler),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: comp_ubuf.as_entire_binding(),
                                    },
                                ],
                            });
                        self.targets = Some(OffscreenTargets {
                            size,
                            format,
                            msaa_view: msaa_tex
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                            depth_view: depth_tex
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                            resolved_view,
                            composite_bind_group,
                        });
                    }
                    Ok(())
                }
            }

            impl GpuPainter for OffscreenCadPainter {
                type Snapshot = OffscreenCadSnapshot;

                fn supports_backend(&self, backend: GpuBackend) -> bool {
                    backend == GpuBackend::Wgpu
                }

                fn prepare(
                    &mut self,
                    context: &mut GpuPrepareContext<'_>,
                    snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let wgpu = context.wgpu()?;
                    let offscreen_size = offscreen_dimensions(
                        wgpu.target.bounds.size.width.0,
                        wgpu.target.bounds.size.height.0,
                        wgpu.device.limits().max_texture_dimension_2d,
                    );
                    self.ensure_scene_resources(
                        wgpu.device,
                        wgpu.queue,
                        wgpu.color_format,
                        offscreen_size,
                    )?;

                    let opacity = [wgpu.target.opacity, 0.0, 0.0, 0.0];
                    // SAFETY: `[f32; 4]` has no padding, so `opacity` can be viewed as
                    // bytes while it is alive.
                    let opacity_bytes = unsafe {
                        std::slice::from_raw_parts(
                            opacity.as_ptr().cast::<u8>(),
                            mem::size_of_val(&opacity),
                        )
                    };
                    let comp_ubuf = self
                        .comp_ubuf
                        .as_ref()
                        .context("composite uniform buffer missing")?;
                    wgpu.queue.write_buffer(comp_ubuf, 0, opacity_bytes);

                    let key = CacheKey::new(snapshot, offscreen_size[0], offscreen_size[1]);
                    if self.cached_key == Some(key) {
                        self.metrics.cache_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }

                    let uniforms =
                        compute_scene_uniforms(snapshot, offscreen_size[0], offscreen_size[1]);
                    // SAFETY: `SceneUniforms` is `#[repr(C)]` with only `f32` fields and
                    // no padding, so `uniforms` can be viewed as bytes while it is alive.
                    let uniform_bytes = unsafe {
                        std::slice::from_raw_parts(
                            (&uniforms as *const SceneUniforms).cast::<u8>(),
                            mem::size_of::<SceneUniforms>(),
                        )
                    };
                    let scene_ubuf = self
                        .scene_ubuf
                        .as_ref()
                        .context("scene uniform buffer missing")?;
                    wgpu.queue.write_buffer(scene_ubuf, 0, uniform_bytes);

                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    let scene_pipeline = self
                        .scene_pipeline
                        .as_ref()
                        .context("scene pipeline missing")?;
                    let scene_bg = self.scene_bg.as_ref().context("scene bind group missing")?;
                    let vertex_buf = self.vertex_buf.as_ref().context("vertex buffer missing")?;
                    let mut pass = wgpu.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("cad_offscreen_3d_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &targets.msaa_view,
                            resolve_target: Some(&targets.resolved_view),
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Discard,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &targets.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(scene_pipeline);
                    pass.set_bind_group(0, scene_bg, &[]);
                    pass.set_vertex_buffer(0, vertex_buf.slice(..));
                    pass.draw(0..self.vertex_count, 0..1);

                    self.cached_key = Some(key);
                    self.metrics
                        .offscreen_renders
                        .fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }

                fn draw_mode(
                    &self,
                    _capabilities: GpuCapabilities,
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
                    let key = (wgpu.color_format, wgpu.depth_format);
                    if self.comp_pipeline.is_none() || self.comp_pipeline_key != Some(key) {
                        let comp_bgl = self
                            .comp_bgl
                            .as_ref()
                            .context("composite bind group layout missing")?;
                        self.comp_pipeline_key = Some(key);
                        let shader =
                            wgpu.device
                                .create_shader_module(wgpu::ShaderModuleDescriptor {
                                    label: Some("cad_offscreen_comp_shader"),
                                    source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
                                });
                        let pl =
                            wgpu.device
                                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                                    label: Some("cad_offscreen_comp_pl"),
                                    bind_group_layouts: &[Some(comp_bgl)],
                                    immediate_size: 0,
                                });
                        self.comp_pipeline = Some(wgpu.device.create_render_pipeline(
                            &wgpu::RenderPipelineDescriptor {
                                label: Some("cad_offscreen_comp_pipeline"),
                                layout: Some(&pl),
                                vertex: wgpu::VertexState {
                                    module: &shader,
                                    entry_point: Some("vs_composite"),
                                    buffers: &[],
                                    compilation_options: Default::default(),
                                },
                                fragment: Some(wgpu::FragmentState {
                                    module: &shader,
                                    entry_point: Some("fs_composite"),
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
                            },
                        ));
                    }
                    let pipeline = self
                        .comp_pipeline
                        .as_ref()
                        .context("composite pipeline missing")?;
                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    wgpu.pass.set_pipeline(pipeline);
                    wgpu.pass
                        .set_bind_group(0, &targets.composite_bind_group, &[]);
                    wgpu.pass.draw(0..3, 0..1);
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    let metrics = self.metrics.clone();
                    *self = Self::new(metrics);
                }
            }
        }
    }
    target_os = "macos" => {
        mod backend {
            use super::*;
            use anyhow::Context as _;
            use gpui::{GpuCapabilities, GpuDrawMode, GpuPassContext};
            use gpui_platform_apple::{
                MetalGpuPassContextExt as _, MetalGpuPrepareContextExt as _,
            };
            use objc2::{rc::Retained, runtime::ProtocolObject};
            use objc2_foundation::NSString;
            use objc2_metal::{
                MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
                MTLCommandEncoder, MTLCompareFunction, MTLCullMode, MTLDepthStencilDescriptor,
                MTLDepthStencilState, MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat,
                MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
                MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions,
                MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType,
                MTLTextureUsage, MTLViewport, MTLWinding,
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
                struct SceneUniforms {
                    float4x4 mvp;
                    float4x4 model;
                };
                struct VsOut {
                    float4 pos [[position]];
                    float3 normal;
                    float3 color;
                };

                vertex VsOut vs_scene(
                    uint vid [[vertex_id]],
                    constant Vertex *vertices [[buffer(0)]],
                    constant SceneUniforms &u [[buffer(1)]]
                ) {
                    Vertex v = vertices[vid];
                    VsOut out;
                    out.pos = u.mvp * float4(float3(v.pos), 1.0);
                    out.normal = normalize((u.model * float4(float3(v.normal), 0.0)).xyz);
                    out.color = float3(v.color);
                    return out;
                }

                fragment float4 fs_scene(VsOut in [[stage_in]]) {
                    float3 light_dir = normalize(float3(0.55, 0.85, 0.65));
                    float ndotl = max(dot(normalize(in.normal), light_dir), 0.0);
                    float3 lit = in.color * (0.28 + 0.72 * ndotl);
                    return float4(lit, 1.0);
                }

                struct CompositeOut {
                    float4 pos [[position]];
                    float2 uv;
                };

                vertex CompositeOut vs_composite(
                    uint vid [[vertex_id]],
                    constant float4 &clip [[buffer(0)]]
                ) {
                    const float2 pos[3] = {
                        float2(-1.0, -1.0),
                        float2(3.0, -1.0),
                        float2(-1.0, 3.0)
                    };
                    float2 p = pos[vid];
                    CompositeOut out;
                    // Remap from the full element bounds into the clamped viewport.
                    out.pos = float4(p * clip.xy + clip.zw, 0.0, 1.0);
                    out.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
                    return out;
                }

                fragment float4 fs_composite(
                    CompositeOut in [[stage_in]],
                    texture2d<float> offscreen [[texture(0)]],
                    constant float &opacity [[buffer(0)]]
                ) {
                    constexpr sampler s(filter::linear, address::clamp_to_edge);
                    return offscreen.sample(s, in.uv) * opacity;
                }
            "#;

            struct OffscreenTargets {
                size: [u32; 2],
                format: MTLPixelFormat,
                msaa_color: Retained<ProtocolObject<dyn MTLTexture>>,
                msaa_depth: Retained<ProtocolObject<dyn MTLTexture>>,
                resolved_color: Retained<ProtocolObject<dyn MTLTexture>>,
            }

            pub struct OffscreenCadPainter {
                metrics: OffscreenMetrics,
                library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
                scene_format: Option<MTLPixelFormat>,
                scene_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
                depth_state: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
                vertex_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
                vertex_count: usize,
                comp_pipeline_key: Option<(MTLPixelFormat, MTLPixelFormat, u32)>,
                comp_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
                targets: Option<OffscreenTargets>,
                cached_key: Option<CacheKey>,
            }

            impl OffscreenCadPainter {
                pub fn new(metrics: OffscreenMetrics) -> Self {
                    Self {
                        metrics,
                        library: None,
                        scene_format: None,
                        scene_pipeline: None,
                        depth_state: None,
                        vertex_buf: None,
                        vertex_count: 0,
                        comp_pipeline_key: None,
                        comp_pipeline: None,
                        targets: None,
                        cached_key: None,
                    }
                }

                fn ensure_scene_resources(
                    &mut self,
                    device: &ProtocolObject<dyn MTLDevice>,
                    color_format: MTLPixelFormat,
                    size: [u32; 2],
                ) -> Result<()> {
                    if self.scene_pipeline.is_none() || self.scene_format != Some(color_format) {
                        self.scene_format = Some(color_format);
                        self.cached_key = None;
                        let source = NSString::from_str(MSL);
                        let library = device
                            .newLibraryWithSource_options_error(&source, None)
                            .map_err(|err| {
                                anyhow::anyhow!("Metal shader compile failed: {err:?}")
                            })?;
                        let vs = library
                            .newFunctionWithName(&NSString::from_str("vs_scene"))
                            .context("missing vs_scene")?;
                        let fs = library
                            .newFunctionWithName(&NSString::from_str("fs_scene"))
                            .context("missing fs_scene")?;

                        let desc = MTLRenderPipelineDescriptor::new();
                        desc.setVertexFunction(Some(&vs));
                        desc.setFragmentFunction(Some(&fs));
                        desc.setRasterSampleCount(4);
                        desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                        // SAFETY: index 0 is within Metal's color attachment array.
                        let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
                        color.setPixelFormat(color_format);

                        let scene_pipeline = device
                            .newRenderPipelineStateWithDescriptor_error(&desc)
                            .map_err(|err| {
                                anyhow::anyhow!("Metal scene pipeline failed: {err:?}")
                            })?;

                        let ds_desc = MTLDepthStencilDescriptor::new();
                        ds_desc.setDepthCompareFunction(MTLCompareFunction::Less);
                        ds_desc.setDepthWriteEnabled(true);
                        let depth_state = device
                            .newDepthStencilStateWithDescriptor(&ds_desc)
                            .context("creating depth state")?;

                        let vertices = build_cad_assembly_mesh();
                        self.vertex_count = vertices.len();
                        // SAFETY: the pointer and length describe the initialized
                        // `vertices` allocation, which Metal copies before returning.
                        let vertex_buf = unsafe {
                            device
                                .newBufferWithBytes_length_options(
                                    ptr::NonNull::from(vertices.as_slice()).cast(),
                                    vertices.len() * mem::size_of::<Vertex>(),
                                    MTLResourceOptions::StorageModeShared,
                                )
                                .context("creating vertex buffer")?
                        };

                        self.library = Some(library);
                        self.scene_pipeline = Some(scene_pipeline);
                        self.depth_state = Some(depth_state);
                        self.vertex_buf = Some(vertex_buf);
                    }

                    if self
                        .targets
                        .as_ref()
                        .is_none_or(|t| t.size != size || t.format != color_format)
                    {
                        self.cached_key = None;
                        let make_msaa = |format: MTLPixelFormat| -> Result<_> {
                            let d = MTLTextureDescriptor::new();
                            d.setTextureType(MTLTextureType::Type2DMultisample);
                            d.setPixelFormat(format);
                            // SAFETY: `offscreen_dimensions` keeps both dimensions in
                            // `1..=16384`, and every Metal device supports 4x MSAA for
                            // these color and depth formats.
                            unsafe {
                                d.setWidth(size[0] as usize);
                                d.setHeight(size[1] as usize);
                                d.setSampleCount(4);
                            }
                            d.setUsage(MTLTextureUsage::RenderTarget);
                            d.setStorageMode(MTLStorageMode::Private);
                            device
                                .newTextureWithDescriptor(&d)
                                .context("creating Metal MSAA texture")
                        };
                        let resolved_desc = MTLTextureDescriptor::new();
                        resolved_desc.setPixelFormat(color_format);
                        // SAFETY: `offscreen_dimensions` keeps both dimensions in
                        // `1..=16384`.
                        unsafe {
                            resolved_desc.setWidth(size[0] as usize);
                            resolved_desc.setHeight(size[1] as usize);
                        }
                        resolved_desc
                            .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                        resolved_desc.setStorageMode(MTLStorageMode::Private);
                        let resolved_color = device
                            .newTextureWithDescriptor(&resolved_desc)
                            .context("creating Metal resolved texture")?;

                        self.targets = Some(OffscreenTargets {
                            size,
                            format: color_format,
                            msaa_color: make_msaa(color_format)?,
                            msaa_depth: make_msaa(MTLPixelFormat::Depth32Float)?,
                            resolved_color,
                        });
                    }
                    Ok(())
                }
            }

            impl GpuPainter for OffscreenCadPainter {
                type Snapshot = OffscreenCadSnapshot;

                fn supports_backend(&self, backend: GpuBackend) -> bool {
                    backend == GpuBackend::Metal
                }

                fn prepare(
                    &mut self,
                    context: &mut GpuPrepareContext<'_>,
                    snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let metal = context.metal()?;
                    let offscreen_size = offscreen_dimensions(
                        metal.target.bounds.size.width.0,
                        metal.target.bounds.size.height.0,
                        16384,
                    );
                    self.ensure_scene_resources(metal.device, metal.color_format, offscreen_size)?;

                    let key = CacheKey::new(snapshot, offscreen_size[0], offscreen_size[1]);
                    if self.cached_key == Some(key) {
                        self.metrics.cache_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }

                    let uniforms =
                        compute_scene_uniforms(snapshot, offscreen_size[0], offscreen_size[1]);
                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    let scene_pipeline = self
                        .scene_pipeline
                        .as_ref()
                        .context("scene pipeline missing")?;
                    let vertex_buf = self
                        .vertex_buf
                        .as_deref()
                        .context("vertex buffer missing")?;
                    let pass_desc = MTLRenderPassDescriptor::new();
                    // SAFETY: index 0 is within Metal's color attachment array.
                    let color = unsafe { pass_desc.colorAttachments().objectAtIndexedSubscript(0) };
                    color.setTexture(Some(&targets.msaa_color));
                    color.setResolveTexture(Some(&targets.resolved_color));
                    color.setLoadAction(MTLLoadAction::Clear);
                    color.setClearColor(MTLClearColor {
                        red: 0.0,
                        green: 0.0,
                        blue: 0.0,
                        alpha: 0.0,
                    });
                    color.setStoreAction(MTLStoreAction::MultisampleResolve);

                    let depth = pass_desc.depthAttachment();
                    depth.setTexture(Some(&targets.msaa_depth));
                    depth.setLoadAction(MTLLoadAction::Clear);
                    depth.setClearDepth(1.0);
                    depth.setStoreAction(MTLStoreAction::DontCare);

                    let encoder = metal
                        .command_buffer
                        .renderCommandEncoderWithDescriptor(&pass_desc)
                        .context("creating offscreen CAD encoder")?;
                    encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
                    encoder.setCullMode(MTLCullMode::Back);
                    encoder.setRenderPipelineState(scene_pipeline);
                    encoder.setDepthStencilState(self.depth_state.as_deref());
                    // SAFETY: buffer indices match the shader's `[[buffer(n)]]` bindings,
                    // Metal copies `uniforms` during `setVertexBytes`, and `vertex_buf`
                    // holds `vertex_count` vertices.
                    unsafe {
                        encoder.setVertexBuffer_offset_atIndex(Some(vertex_buf), 0, 0);
                        encoder.setVertexBytes_length_atIndex(
                            ptr::NonNull::from(&uniforms).cast(),
                            mem::size_of::<SceneUniforms>(),
                            1,
                        );
                        encoder.drawPrimitives_vertexStart_vertexCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            self.vertex_count,
                        );
                    }
                    encoder.endEncoding();

                    self.cached_key = Some(key);
                    self.metrics
                        .offscreen_renders
                        .fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }

                fn draw_mode(
                    &self,
                    _capabilities: GpuCapabilities,
                    _snapshot: &Self::Snapshot,
                ) -> GpuDrawMode {
                    GpuDrawMode::SharedPass
                }

                fn draw_in_pass(
                    &mut self,
                    context: &mut GpuPassContext<'_, '_>,
                    _snapshot: &Self::Snapshot,
                ) -> Result<()> {
                    let metal = context.metal()?;
                    // Metal rejects viewports that extend past the render target, which
                    // happens when the element is partly scrolled out of the window.
                    let Some(viewport) = metal.target.clamped_viewport() else {
                        return Ok(());
                    };
                    let comp_key = (
                        metal.color_format,
                        metal.depth_format,
                        metal.target.sample_count.max(1),
                    );
                    if self.comp_pipeline.is_none() || self.comp_pipeline_key != Some(comp_key) {
                        self.comp_pipeline_key = Some(comp_key);
                        let library = self.library.as_ref().context("Metal library missing")?;
                        let vs = library
                            .newFunctionWithName(&NSString::from_str("vs_composite"))
                            .context("missing vs_composite")?;
                        let fs = library
                            .newFunctionWithName(&NSString::from_str("fs_composite"))
                            .context("missing fs_composite")?;
                        let desc = MTLRenderPipelineDescriptor::new();
                        desc.setVertexFunction(Some(&vs));
                        desc.setFragmentFunction(Some(&fs));
                        desc.setRasterSampleCount(comp_key.2 as usize);
                        desc.setDepthAttachmentPixelFormat(metal.depth_format);
                        // SAFETY: index 0 is within Metal's color attachment array.
                        let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
                        color.setPixelFormat(metal.color_format);
                        color.setBlendingEnabled(true);
                        color.setRgbBlendOperation(MTLBlendOperation::Add);
                        color.setAlphaBlendOperation(MTLBlendOperation::Add);
                        color.setSourceRGBBlendFactor(MTLBlendFactor::One);
                        color.setSourceAlphaBlendFactor(MTLBlendFactor::One);
                        color.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
                        color.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
                        let pipeline = metal
                            .device
                            .newRenderPipelineStateWithDescriptor_error(&desc)
                            .map_err(|err| {
                                anyhow::anyhow!("Metal composite pipeline failed: {err:?}")
                            })?;
                        self.comp_pipeline = Some(pipeline);
                    }

                    let targets = self.targets.as_ref().context("offscreen targets missing")?;
                    let comp_pipeline = self
                        .comp_pipeline
                        .as_ref()
                        .context("composite pipeline missing")?;
                    let opacity = metal.target.opacity;
                    let clip = [
                        viewport.clip_scale[0],
                        viewport.clip_scale[1],
                        viewport.clip_offset[0],
                        viewport.clip_offset[1],
                    ];
                    // GPUI restores its encoder state, including the viewport, after
                    // `draw_in_pass` returns.
                    metal.encoder.setViewport(MTLViewport {
                        originX: viewport.rect.origin.x.0 as f64,
                        originY: viewport.rect.origin.y.0 as f64,
                        width: viewport.rect.size.width.0 as f64,
                        height: viewport.rect.size.height.0 as f64,
                        znear: 0.0,
                        zfar: 1.0,
                    });
                    metal.encoder.setRenderPipelineState(comp_pipeline);
                    // SAFETY: texture and buffer indices match the composite shader's
                    // bindings, Metal copies `clip` and `opacity` during the `set*Bytes`
                    // calls, and `resolved_color` is kept alive by `self`.
                    unsafe {
                        metal.encoder.setVertexBytes_length_atIndex(
                            ptr::NonNull::from(&clip).cast(),
                            mem::size_of_val(&clip),
                            0,
                        );
                        metal
                            .encoder
                            .setFragmentTexture_atIndex(Some(&targets.resolved_color), 0);
                        metal.encoder.setFragmentBytes_length_atIndex(
                            ptr::NonNull::from(&opacity).cast(),
                            mem::size_of::<f32>(),
                            0,
                        );
                        metal.encoder.drawPrimitives_vertexStart_vertexCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            3,
                        );
                    }
                    Ok(())
                }

                fn reset(&mut self, _reason: GpuResetReason) {
                    let metrics = self.metrics.clone();
                    *self = Self::new(metrics);
                }
            }
        }
    }
    _ => {
        mod backend {
            use super::*;

            pub struct OffscreenCadPainter;
            impl OffscreenCadPainter {
                pub fn new(_metrics: OffscreenMetrics) -> Self {
                    Self
                }
            }
            impl GpuPainter for OffscreenCadPainter {
                type Snapshot = OffscreenCadSnapshot;
                fn supports_backend(&self, _backend: GpuBackend) -> bool {
                    false
                }
                fn reset(&mut self, _reason: GpuResetReason) {}
            }
        }
    }
}

struct OffscreenCadApp {
    painter: GpuPainterHandle<OffscreenCadSnapshot>,
    metrics: OffscreenMetrics,
    yaw: f32,
    pitch: f32,
    animating: bool,
    dimmed: bool,
    ui_repaints: u64,
    last_tick: Instant,
    drag_origin: Option<Point<Pixels>>,
}

impl OffscreenCadApp {
    fn new(window: &mut Window) -> Result<Self> {
        let metrics = OffscreenMetrics::default();
        let painter =
            window.register_gpu_painter(backend::OffscreenCadPainter::new(metrics.clone()))?;

        Ok(Self {
            painter,
            metrics,
            yaw: 0.65,
            pitch: 0.48,
            animating: true,
            dimmed: false,
            ui_repaints: 0,
            last_tick: Instant::now(),
            drag_origin: None,
        })
    }
}

impl Render for OffscreenCadApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last_tick).as_secs_f32();
        self.last_tick = now;
        if self.animating {
            if self.drag_origin.is_none() {
                self.yaw += dt * 0.75;
            }
            // Keep rendering while the orbit runs; dragging only pauses it.
            window.request_animation_frame();
        }

        let snapshot = OffscreenCadSnapshot {
            yaw: self.yaw,
            pitch: self.pitch,
        };
        let handle = self.painter.clone();
        let status = handle.status();
        let renders = self.metrics.offscreen_renders.load(Ordering::Relaxed);
        let hits = self.metrics.cache_hits.load(Ordering::Relaxed);
        let opacity = if self.dimmed { 0.55 } else { 1.0 };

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
                            .child("Offscreen 4x MSAA CAD Viewport (pause & click Repaint UI to observe cache reuse)"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(
                                div()
                                    .id("toggle-orbit")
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
                            )
                            .child(
                                div()
                                    .id("repaint-ui")
                                    .px_3()
                                    .py_1()
                                    .rounded_sm()
                                    .bg(rgb(0x1f6feb))
                                    .text_xs()
                                    .text_color(rgb(0xffffff))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ui_repaints += 1;
                                        cx.notify();
                                    }))
                                    .child(SharedString::from(format!(
                                        "Repaint UI ({})",
                                        self.ui_repaints
                                    ))),
                            )
                            .child(
                                div()
                                    .id("toggle-opacity")
                                    .px_3()
                                    .py_1()
                                    .rounded_sm()
                                    .bg(rgb(0x6e7681))
                                    .text_xs()
                                    .text_color(rgb(0xffffff))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.dimmed = !this.dimmed;
                                        cx.notify();
                                    }))
                                    .child(if self.dimmed {
                                        "Opacity: 55%"
                                    } else {
                                        "Opacity: 100%"
                                    }),
                            ),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .relative()
                    .rounded_md()
                    .overflow_hidden()
                    .border_1()
                    .border_color(rgb(0x30363d))
                    .bg(rgb(0x141920))
                    .child(
                        div()
                            .size_full()
                            .opacity(opacity)
                            .child(
                                canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        let _ = window.paint_gpu(
                                            bounds,
                                            &handle,
                                            Arc::new(snapshot.clone()),
                                        );
                                    },
                                )
                                .size_full(),
                            ),
                    )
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
                            .child(SharedString::from(match status.last_error {
                                Some(err) => format!("Error: {err}"),
                                None => format!(
                                    "Offscreen 3D renders: {renders} | Cache hits: {hits} | Composites: {}",
                                    status.encoded
                                ),
                            })),
                    ),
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
                cx.new(|_| {
                    OffscreenCadApp::new(window)
                        .expect("failed to initialize offscreen CAD viewport")
                })
            },
        )
        .detach();
    });
}
