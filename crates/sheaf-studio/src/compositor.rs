//! Zero-copy Rune compositor running `sheaf_engine::RenderEngine` on Rune's shared `wgpu::Device`.

use crate::state::StudioState;
use rune::compose::{Compositor, DeviceKey, Frame};
use sheaf_engine::RenderEngine;
use std::collections::HashMap;

/// Slot mark placed on the viewport `El::effect(VIEWPORT_SLOT)` box.
pub const VIEWPORT_SLOT: u32 = 1;

const BLIT_WGSL: &str = r#"
struct Place {
    rect: vec4<f32>,
    viewport: vec2<f32>,
    srgb_encode: f32,
    _pad: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> place: Place;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let corner = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    let ndc = (place.rect.xy + corner * place.rect.zw) / place.viewport * 2.0 - 1.0;
    return VsOut(vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0), corner);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // `FrameResult::texture` is `Rgba8UnormSrgb`, so `textureSample` returns linear RGB.
    let c = textureSample(src_tex, samp, in.uv);
    let out_rgb = select(c.rgb, linear_to_srgb(c.rgb), place.srgb_encode > 0.5);
    return vec4<f32>(out_rgb, 1.0);
}
"#;

struct BlitGpu {
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl BlitGpu {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sheaf studio blit layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sheaf studio blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sheaf studio blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sheaf studio blit place"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            module,
            sampler,
            uniform,
            pipelines: HashMap::new(),
        }
    }

    fn pipeline_for(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        let layout_ref = &self.layout;
        let module_ref = &self.module;
        self.pipelines.entry(format).or_insert_with(|| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sheaf studio blit pl"),
                bind_group_layouts: &[Some(layout_ref)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sheaf studio blit pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: module_ref,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: module_ref,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Custom Rune compositor sharing the GPU device with `sheaf_engine::RenderEngine`.
#[derive(Default)]
pub struct SheafCompositor {
    replay_timeline: bool,
    device_key: Option<DeviceKey>,
    engine: Option<RenderEngine>,
    blit: Option<BlitGpu>,
    cached_bind_group: Option<wgpu::BindGroup>,
    cached_size: [u32; 2],
    last_revision: u64,
    asset_revision: u64,
    prepared: Option<(u64, sheaf_engine::PreparedGraph<'static>)>,
}

impl SheafCompositor {
    pub fn new() -> Self {
        Self {
            replay_timeline: std::env::var("SHEAF_REPLAY").as_deref() == Ok("1"),
            ..Self::default()
        }
    }
}

impl Compositor<StudioState> for SheafCompositor {
    fn render(&mut self, f: &mut Frame<'_, StudioState>) {
        if self.device_key != Some(f.device_key()) {
            self.prepared = None;
            self.device_key = Some(f.device_key());
            self.engine = Some(RenderEngine::new(f.device.clone(), f.queue.clone()));
            self.blit = Some(BlitGpu::new(f.device));
            self.cached_bind_group = None;
            self.last_revision = 0;
        }

        let revision = f.rt.state.scene_revision;
        let mut invalidated = false;
        if self.cached_bind_group.is_none() || self.last_revision != revision {
            let state = &mut f.rt.state;
            let sample = state.current_sample();
            let engine = self.engine.as_mut().expect("engine initialized");
            let blit = self.blit.as_ref().expect("blit initialized");

            if self.asset_revision != state.asset_revision {
                self.prepared = None;
                engine.invalidate_assets();
                self.asset_revision = state.asset_revision;
            }
            engine.clear_switch_overrides();
            if state.graph.scene.mode == sheaf_graph::ExecutionMode::Stateful {
                for (nid, ov) in &state.switch_overrides {
                    engine.set_switch_override(nid.clone(), *ov);
                }
                if state.audio.is_live_input_active() {
                    engine.set_live_tracks(state.audio.live_tracks());
                    engine.upload_audio_fft(state.audio.live_fft_256x2(), true);
                } else {
                    engine.clear_live_audio();
                }
            } else {
                engine.clear_live_audio();
            }

            if state.graph.scene.mode == sheaf_graph::ExecutionMode::Stateful {
                for (id, value) in &state.live.values {
                    engine.set_live_track(id.clone(), Some(*value));
                }
            }

            // Playback, live input and scale changes reuse the immutable snapshot.
            let render = (|| -> anyhow::Result<_> {
                if self
                    .prepared
                    .as_ref()
                    .is_none_or(|(key, _)| *key != state.plan_revision)
                {
                    let plan = engine.prepare(
                        &state.graph,
                        &state.base_dir,
                        state.inspect_node.as_ref(),
                    )?;
                    self.prepared = Some((state.plan_revision, plan.into_owned()));
                    engine.reset_feedback();
                }
                let (_, plan) = self.prepared.as_ref().expect("preview prepared");
                if self.replay_timeline
                    && state.graph.scene.mode == sheaf_graph::ExecutionMode::Timeline
                {
                    engine.render_replayed(plan, sample.frame, state.preview_scale)
                } else {
                    engine.render_prepared(plan, sample, state.preview_scale)
                }
            })();
            match render {
                Ok(res) => {
                    state.last_pool_stats = res.pool_stats;
                    state.last_pass_count = res.passes.len();
                    state.last_error = None;
                    let view = res
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    let bg = f.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("sheaf studio viewport bg"),
                        layout: &blit.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&blit.sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: blit.uniform.as_entire_binding(),
                            },
                        ],
                    });
                    self.cached_bind_group = Some(bg);
                    self.cached_size = res.size;
                    self.last_revision = revision;
                    invalidated = true;
                }
                Err(err) => {
                    state.last_error = Some(format!("{err:#}"));
                    self.last_revision = revision;
                    invalidated = true;
                }
            }
        }
        if invalidated {
            f.rt.invalidate();
        }

        let (device, queue, clear) = (f.device, f.queue, f.rt.clear_color());
        let Some(blit) = self.blit.as_mut() else {
            return f.draw_ui();
        };
        let Some(bg) = self.cached_bind_group.as_ref() else {
            return f.draw_ui();
        };
        let tex_size = self.cached_size;

        f.prepare_ui();
        f.ui.draw_with(f.encoder, f.target, clear, &mut |pass, site| {
            if site.mark != VIEWPORT_SLOT {
                return;
            }
            let [sx, sy, sw, sh] = site.instance.rect;
            let local_x = sx - site.origin[0];
            let local_y = sy - site.origin[1];

            // Aspect-fit scene output inside the viewport slot.
            let tex_aspect = tex_size[0] as f32 / (tex_size[1].max(1) as f32);
            let slot_aspect = sw / sh.max(1.0);
            let (fit_w, fit_h) = if slot_aspect > tex_aspect {
                (sh * tex_aspect, sh)
            } else {
                (sw, sw / tex_aspect.max(1e-4))
            };
            let fit_x = local_x + (sw - fit_w) * 0.5;
            let fit_y = local_y + (sh - fit_h) * 0.5;

            let place: [f32; 8] = [
                fit_x,
                fit_y,
                fit_w,
                fit_h,
                site.size[0] as f32,
                site.size[1] as f32,
                if site.srgb_blend { 1.0 } else { 0.0 },
                0.0,
            ];
            queue.write_buffer(&blit.uniform, 0, bytemuck::cast_slice(&place));
            pass.set_pipeline(blit.pipeline_for(device, site.format));
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..4, 0..1);
        });
    }

    fn release_gpu(&mut self) {
        self.prepared = None;
        self.engine = None;
        self.blit = None;
        self.cached_bind_group = None;
        self.device_key = None;
    }

    fn animating(&self) -> bool {
        true
    }
}
