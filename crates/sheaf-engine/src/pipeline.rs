//! Shader pipeline cache, automatic fullscreen-triangle vertex prelude,
//! and built-in linear-HDR composite & ACES filmic tonemap pipelines.

use crate::reflect::{ReflectedShader, reflect_wgsl};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

/// Linear HDR intermediate texture format shared across all render-graph passes.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Final display / PNG capture format with hardware linear-to-sRGB encoding.
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Prepended automatically when a `.wgsl` file provides only `@fragment`.
pub const FULLSCREEN_VS_PRELUDE: &str = r#"
struct _SheafVsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) index: u32) -> _SheafVsOut {
    let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: _SheafVsOut;
    out.position = vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    return out;
}
"#;

/// Built-in linear-HDR layer compositor supporting `over`, `add`, `multiply`, and `screen`.
pub const COMPOSITE_WGSL: &str = r#"
struct CompositeUniforms {
    mode: u32,
    opacity: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var layer_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: CompositeUniforms;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let b = textureSample(base_tex, samp, uv);
    let l_raw = textureSample(layer_tex, samp, uv);
    let a = clamp(l_raw.a * u.opacity, 0.0, 1.0);
    let l_rgb = l_raw.rgb * u.opacity;

    if u.mode == 1u {
        // Add (HDR linear additive glow)
        return vec4<f32>(b.rgb + l_rgb, clamp(b.a + a, 0.0, 1.0));
    }
    if u.mode == 2u {
        // Multiply
        let blended = b.rgb * mix(vec3<f32>(1.0), l_raw.rgb, u.opacity);
        return vec4<f32>(blended, b.a);
    }
    if u.mode == 3u {
        // Screen (clamped to avoid negative inversion on HDR values)
        let b_c = clamp(b.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        let l_c = clamp(l_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        let screened = 1.0 - (1.0 - b_c) * (1.0 - l_c);
        return vec4<f32>(max(b.rgb, screened), clamp(b.a + a * (1.0 - b.a), 0.0, 1.0));
    }
    // Over (standard alpha over)
    let rgb = mix(b.rgb, l_raw.rgb, a);
    let out_a = a + b.a * (1.0 - a);
    return vec4<f32>(rgb, out_a);
}
"#;

/// Built-in sprite/text overlay shader targeting `Rgba16Float`.
///
/// Maps normalized screen `uv` into `[0, 1]^2` inside `u.rect = [pos_x, pos_y, width, height]`,
/// tints sampled RGBA pixels by `u.color = [r, g, b, opacity]`, and applies an optional
/// horizontal feathered mask driven by `u.reveal_params = [reveal, feather, 0, 0]`.
pub const OVERLAY_WGSL: &str = r#"
struct OverlayUniforms {
    rect: vec4<f32>,
    color: vec4<f32>,
    reveal_params: vec4<f32>,
}

@group(0) @binding(0) var overlay_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: OverlayUniforms;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let local = (uv - u.rect.xy) / max(u.rect.zw, vec2<f32>(1e-5));
    let sample = textureSample(overlay_tex, samp, clamp(local, vec2<f32>(0.0), vec2<f32>(1.0)));
    let inside = all(local >= vec2<f32>(0.0)) && all(local <= vec2<f32>(1.0));
    if !inside {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let rev = clamp(u.reveal_params.x, 0.0, 1.0);
    let feather = max(u.reveal_params.y, 0.001);
    var mask = 1.0;
    if rev < 0.999 {
        let edge = rev * (1.0 + 2.0 * feather) - feather;
        mask = 1.0 - smoothstep(edge - feather, edge + feather, local.x);
    }
    let a = clamp(sample.a * u.color.a * mask, 0.0, 1.0);
    return vec4<f32>(sample.rgb * u.color.rgb * mask, a);
}
"#;

/// Built-in ACES filmic tonemapper from linear `Rgba16Float` to `Rgba8UnormSrgb`.
pub const TONEMAP_WGSL: &str = r#"
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, samp, uv);
    let mapped = aces_filmic(max(hdr.rgb, vec3<f32>(0.0)));
    return vec4<f32>(mapped, clamp(hdr.a, 0.0, 1.0));
}
"#;

/// Compiled GPU pipeline and Naga reflection metadata for a single shader pass.
pub struct CompiledShaderPass {
    pub reflected: ReflectedShader,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline: wgpu::RenderPipeline,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    hash: [u8; 32],
    entry: Option<String>,
    target_format: wgpu::TextureFormat,
}

/// Content-hashed cache of reflected and compiled WGSL render pipelines.
#[derive(Default)]
pub struct PipelineCache {
    passes: HashMap<CacheKey, Arc<CompiledShaderPass>>,
}

impl PipelineCache {
    pub fn get_or_compile(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        entry: Option<&str>,
        target_format: wgpu::TextureFormat,
    ) -> Result<&CompiledShaderPass> {
        Ok(self
            .shared(device, label, source, entry, target_format)?
            .as_ref())
    }

    pub(crate) fn shared(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        source: &str,
        entry: Option<&str>,
        target_format: wgpu::TextureFormat,
    ) -> Result<&Arc<CompiledShaderPass>> {
        let hash = *blake3::hash(source.as_bytes()).as_bytes();
        let key = CacheKey {
            hash,
            entry: entry.map(str::to_string),
            target_format,
        };

        if !self.passes.contains_key(&key) {
            let compiled = compile_shader_pass(device, label, source, entry, target_format)?;
            self.passes.insert(key.clone(), Arc::new(compiled));
        }

        Ok(&self.passes[&key])
    }
}

fn compile_shader_pass(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry: Option<&str>,
    target_format: wgpu::TextureFormat,
) -> Result<CompiledShaderPass> {
    let reflected =
        reflect_wgsl(source, entry).with_context(|| format!("reflect shader `{label}`"))?;

    let full_source = if reflected.has_vertex_entry {
        source.to_string()
    } else {
        format!("{FULLSCREEN_VS_PRELUDE}\n{source}")
    };

    let mut entries = Vec::new();
    for tex in &reflected.textures {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: tex.binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    for samp in &reflected.samplers {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: samp.binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Sampler(if samp.comparison {
                wgpu::SamplerBindingType::Comparison
            } else {
                wgpu::SamplerBindingType::Filtering
            }),
            count: None,
        });
    }
    if let Some(block) = &reflected.uniform_block {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: block.binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(u64::from(block.total_size)),
            },
            count: None,
        });
    }
    entries.sort_by_key(|e| e.binding);

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("{label} bind group layout")),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label} pipeline layout")),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(full_source.into()),
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(&reflected.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: if reflected.ribbons.is_some() {
                wgpu::PrimitiveTopology::TriangleStrip
            } else {
                wgpu::PrimitiveTopology::TriangleList
            },
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(&reflected.fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: reflected.ribbons.map(|_| wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent::OVER,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    Ok(CompiledShaderPass {
        reflected,
        bind_group_layout,
        pipeline,
    })
}
