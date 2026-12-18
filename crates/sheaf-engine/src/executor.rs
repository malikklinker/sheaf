//! Multi-pass render-graph executor running on an injected `wgpu::Device` and `wgpu::Queue`.

use crate::audio::{
    DecodedAudio, FFT_TEX_HEIGHT, FFT_TEX_WIDTH, f32_to_f16, fft_spectrum_and_wave_256x2,
    mix_audio_clips,
};
use crate::pipeline::{
    COMPOSITE_WGSL, HDR_FORMAT, OUTPUT_FORMAT, OVERLAY_WGSL, PipelineCache, TONEMAP_WGSL,
};
use crate::pool::{PoolHandle, PoolStats, TexturePool, TextureSpec};
use crate::reflect::pack_uniforms;
use crate::text::{
    interpolate_text_template, load_png_rgba, rasterize_text_kinetic, render_typst_rgba,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use sheaf_graph::{
    AudioClip, ExecutionMode, Graph, NodeId, NodeKind, ParamExpr, ParamValue, Sample, TextAlign,
    Track, TrackId, validate,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Per-pass execution summary returned alongside a rendered frame.
#[derive(Debug, Clone, Serialize)]
pub struct PassReport {
    pub pass_index: usize,
    pub id: NodeId,
    pub kind: String,
    pub last_use_pass: usize,
    pub textures_bound: usize,
    pub uniform_bytes: u32,
}

/// Rendered frame output texture and pass/pool diagnostics.
pub struct FrameResult {
    pub texture: wgpu::Texture,
    pub size: [u32; 2],
    pub passes: Vec<PassReport>,
    pub pool_stats: PoolStats,
}

struct CachedStaticTexture {
    size: [u32; 2],
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct FeedbackState {
    spec: TextureSpec,
    texture: wgpu::Texture,
}

/// Runtime state overrides active only when [`ExecutionMode::Stateful`] is enabled.
#[derive(Debug, Clone, Default)]
pub struct StatefulContext {
    pub switch_overrides: HashMap<NodeId, usize>,
    pub live_tracks: HashMap<TrackId, f32>,
}

/// Stateful render-graph executor that owns GPU caches and transient HDR render targets.
pub struct RenderEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    sampler: wgpu::Sampler,
    cache: PipelineCache,
    pool: TexturePool,
    uniform_buffers: HashMap<(NodeId, usize), (u64, wgpu::Buffer)>,
    static_textures: HashMap<String, CachedStaticTexture>,
    dynamic_text_textures: HashMap<NodeId, (String, CachedStaticTexture)>,
    audio_fft_texture: CachedStaticTexture,
    live_fft_uploaded: bool,
    cached_audio_mix: Option<(String, DecodedAudio)>,
    feedback_textures: HashMap<NodeId, FeedbackState>,
    last_rendered_frame: Option<u64>,
    stateful: StatefulContext,
}

impl RenderEngine {
    /// Creates an engine using a caller-provided `(Device, Queue)` pair (headless or Rune-shared).
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sheaf linear clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let audio_fft_texture = create_audio_fft_texture(&device);
        let silence = vec![[0.0_f32, 0.0, 0.0, 1.0]; (FFT_TEX_WIDTH * FFT_TEX_HEIGHT) as usize];
        write_audio_fft_texture(&queue, &audio_fft_texture._texture, &silence);

        Self {
            device,
            queue,
            sampler,
            cache: PipelineCache::default(),
            pool: TexturePool::new(),
            uniform_buffers: HashMap::new(),
            static_textures: HashMap::new(),
            dynamic_text_textures: HashMap::new(),
            audio_fft_texture,
            live_fft_uploaded: false,
            cached_audio_mix: None,
            feedback_textures: HashMap::new(),
            last_rendered_frame: None,
            stateful: StatefulContext::default(),
        }
    }

    pub fn set_switch_override(&mut self, node: NodeId, case_idx: Option<usize>) {
        match case_idx {
            Some(idx) => {
                self.stateful.switch_overrides.insert(node, idx);
            }
            None => {
                self.stateful.switch_overrides.remove(&node);
            }
        }
    }

    pub fn clear_switch_overrides(&mut self) {
        self.stateful.switch_overrides.clear();
    }

    pub fn set_live_track(&mut self, track: TrackId, value: Option<f32>) {
        match value {
            Some(v) => {
                self.stateful.live_tracks.insert(track, v);
            }
            None => {
                self.stateful.live_tracks.remove(&track);
            }
        }
    }

    pub fn set_live_tracks(&mut self, tracks: HashMap<TrackId, f32>) {
        self.stateful.live_tracks = tracks;
    }

    pub fn clear_live_audio(&mut self) {
        self.stateful.live_tracks.clear();
        self.live_fft_uploaded = false;
    }

    pub fn upload_audio_fft(&mut self, rows_256x2: &[[f32; 4]], is_live: bool) {
        if rows_256x2.len() == (FFT_TEX_WIDTH * FFT_TEX_HEIGHT) as usize {
            write_audio_fft_texture(&self.queue, &self.audio_fft_texture._texture, rows_256x2);
            self.live_fft_uploaded = is_live;
        }
    }

    pub fn stateful_context(&self) -> &StatefulContext {
        &self.stateful
    }

    /// Clears all cross-frame feedback history buffers so the next frame starts fresh.
    pub fn reset_feedback(&mut self) {
        self.feedback_textures.clear();
        self.last_rendered_frame = None;
    }

    /// Evaluates and executes the render graph at `sample` into a fresh `Rgba8UnormSrgb` texture.
    ///
    /// Pass `inspect_node = Some(id)` to view any intermediate node's texture directly (pruning
    /// downstream passes automatically).
    pub fn render_frame(
        &mut self,
        graph: &Graph,
        base_dir: &Path,
        sample: Sample,
        inspect_node: Option<&NodeId>,
    ) -> Result<FrameResult> {
        self.render_frame_with_scale(graph, base_dir, sample, inspect_node, 1.0)
    }

    /// Evaluates and executes the render graph at a scaled resolution (`scale` in `0.25..=1.0`),
    /// scaling shader targets and kinetic text rasterization uniformly while preserving exact layout geometry.
    pub fn render_frame_with_scale(
        &mut self,
        graph: &Graph,
        base_dir: &Path,
        sample: Sample,
        inspect_node: Option<&NodeId>,
        scale: f32,
    ) -> Result<FrameResult> {
        let compiled = validate::compile(graph, inspect_node)?;
        let scene_size = [compiled.scene.width, compiled.scene.height];
        let size = [
            scaled_even(scene_size[0], scale),
            scaled_even(scene_size[1], scale),
        ];
        let eff_scale_y = size[1] as f32 / scene_size[1].max(1) as f32;
        let max_dim = self.device.limits().max_texture_dimension_2d;
        ensure!(
            size[0] > 0 && size[1] > 0 && size[0] <= max_dim && size[1] <= max_dim,
            "scene dimensions {size:?} exceed adapter limit {max_dim} or are zero"
        );

        let hdr_spec = TextureSpec {
            width: size[0],
            height: size[1],
            format: HDR_FORMAT,
        };
        let time_seconds = sample.seconds();
        let is_sequential = sample.frame > 0 && self.last_rendered_frame == Some(sample.frame - 1);
        if !is_sequential {
            self.feedback_textures.clear();
        }
        self.pool.begin_frame();

        if !graph.audio.is_empty()
            && (graph.scene.mode == ExecutionMode::Timeline || !self.live_fft_uploaded)
        {
            self.update_timeline_audio_fft(graph, base_dir, time_seconds)?;
        }

        let live_tracks = if graph.scene.mode == ExecutionMode::Stateful {
            &self.stateful.live_tracks
        } else {
            &empty_live_tracks()
        };

        // Pre-compile/reflect shader passes & validate wire names against Naga bindings.
        let mut shader_sources = HashMap::new();
        for pass in &compiled.passes {
            let node = &graph.nodes[pass.node_index];
            if let NodeKind::Shader {
                path,
                entry,
                inputs,
                ..
            } = &node.kind
            {
                let full_path = base_dir.join(path);
                let source = std::fs::read_to_string(&full_path).with_context(|| {
                    format!(
                        "read WGSL shader `{}` for node `{}`",
                        full_path.display(),
                        node.id
                    )
                })?;
                let compiled_pass = self.cache.get_or_compile(
                    &self.device,
                    node.id.as_str(),
                    &source,
                    entry.as_deref(),
                    HDR_FORMAT,
                )?;
                validate_shader_wires(node.id.as_str(), inputs, &compiled_pass.reflected)?;
                shader_sources.insert(pass.pass_index, (source, entry.clone()));
            }
        }

        // Ensure built-in composite, overlay, and tonemap pipelines are compiled before encoding.
        self.cache.get_or_compile(
            &self.device,
            "__sheaf_composite",
            COMPOSITE_WGSL,
            Some("fs_main"),
            HDR_FORMAT,
        )?;
        self.cache.get_or_compile(
            &self.device,
            "__sheaf_overlay",
            OVERLAY_WGSL,
            Some("fs_main"),
            HDR_FORMAT,
        )?;
        self.cache.get_or_compile(
            &self.device,
            "__sheaf_tonemap",
            TONEMAP_WGSL,
            Some("fs_main"),
            OUTPUT_FORMAT,
        )?;

        let feedback_latched_indices: HashSet<usize> = compiled
            .feedback_sources
            .iter()
            .map(|&(_, idx)| idx)
            .collect();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sheaf render graph"),
            });

        let mut live_handles: HashMap<usize, PoolHandle> = HashMap::new();
        let mut reports = Vec::with_capacity(compiled.passes.len());

        for pass in &compiled.passes {
            let node = &graph.nodes[pass.node_index];
            match &node.kind {
                NodeKind::Shader { inputs, params, .. } => {
                    let (source, entry) = &shader_sources[&pass.pass_index];
                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());

                    let evaluated: BTreeMap<String, ParamValue> = params
                        .iter()
                        .map(|(k, expr)| {
                            (
                                k.clone(),
                                eval_with_live(expr, time_seconds, &graph.tracks, live_tracks),
                            )
                        })
                        .collect();

                    // Pack uniform bytes first so we don't hold immutable borrow of `self.cache`
                    // across `uniform_buffer` mutation.
                    let uniform_bytes = {
                        let compiled_pass = self.cache.get_or_compile(
                            &self.device,
                            node.id.as_str(),
                            source,
                            entry.as_deref(),
                            HDR_FORMAT,
                        )?;
                        compiled_pass
                            .reflected
                            .uniform_block
                            .as_ref()
                            .map(|block| pack_uniforms(block, &evaluated, sample, size))
                    };

                    let uniform_len = uniform_bytes.as_ref().map_or(0, |b| b.len() as u32);
                    if let Some(bytes) = &uniform_bytes {
                        let buf = ensure_uniform_buffer(
                            &self.device,
                            &mut self.uniform_buffers,
                            (node.id.clone(), 0),
                            bytes.len() as u64,
                            node.id.as_str(),
                        );
                        self.queue.write_buffer(buf, 0, bytes);
                    }

                    let compiled_pass = self.cache.get_or_compile(
                        &self.device,
                        node.id.as_str(),
                        source,
                        entry.as_deref(),
                        HDR_FORMAT,
                    )?;

                    let mut bg_entries = Vec::new();
                    for tex in &compiled_pass.reflected.textures {
                        if tex.name == "audio_fft" && !inputs.contains_key("audio_fft") {
                            bg_entries.push(wgpu::BindGroupEntry {
                                binding: tex.binding,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.audio_fft_texture.view,
                                ),
                            });
                            continue;
                        }
                        let src_node_id = &inputs[&tex.name];
                        let dep_pass_idx = compiled
                            .passes
                            .iter()
                            .find(|p| &p.id == src_node_id)
                            .map(|p| p.pass_index)
                            .context("resolved dependency missing in schedule")?;
                        let src_handle = live_handles[&dep_pass_idx];
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: tex.binding,
                            resource: wgpu::BindingResource::TextureView(
                                self.pool.view(src_handle),
                            ),
                        });
                    }
                    for samp in &compiled_pass.reflected.samplers {
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: samp.binding,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        });
                    }
                    if let Some(block) = &compiled_pass.reflected.uniform_block {
                        let buf = &self.uniform_buffers[&(node.id.clone(), 0)].1;
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: block.binding,
                            resource: buf.as_entire_binding(),
                        });
                    }
                    bg_entries.sort_by_key(|e| e.binding);

                    let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("{} bind group", node.id)),
                        layout: &compiled_pass.bind_group_layout,
                        entries: &bg_entries,
                    });

                    draw_fullscreen(
                        &mut encoder,
                        &format!("pass {} ({})", pass.pass_index, node.id),
                        self.pool.view(target_handle),
                        &compiled_pass.pipeline,
                        &bind_group,
                    );

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "shader".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: compiled_pass.reflected.textures.len(),
                        uniform_bytes: uniform_len,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
                NodeKind::Composite { base, layers } => {
                    let base_pass_idx = compiled
                        .passes
                        .iter()
                        .find(|p| &p.id == base)
                        .map(|p| p.pass_index)
                        .context("composite base missing in schedule")?;
                    let base_handle = live_handles[&base_pass_idx];

                    let out_handle = if layers.is_empty() {
                        copy_to_pooled(
                            &self.device,
                            &mut self.pool,
                            &mut encoder,
                            hdr_spec,
                            node.id.as_str(),
                            base_handle,
                            size,
                        )
                    } else {
                        let mut accum_handle = base_handle;
                        let mut owned_intermediate: Option<PoolHandle> = None;

                        for (layer_idx, layer) in layers.iter().enumerate() {
                            let opacity = eval_with_live(
                                &layer.opacity,
                                time_seconds,
                                &graph.tracks,
                                live_tracks,
                            )
                            .as_f32()
                            .unwrap_or(1.0);
                            if opacity <= 1e-4 {
                                continue;
                            }

                            let layer_pass_idx = compiled
                                .passes
                                .iter()
                                .find(|p| p.id == layer.source)
                                .map(|p| p.pass_index)
                                .context("composite layer missing in schedule")?;
                            let layer_handle = live_handles[&layer_pass_idx];

                            let next_handle = self.pool.acquire(
                                &self.device,
                                hdr_spec,
                                &format!("{}_layer_{layer_idx}", node.id),
                            );

                            let mut uniform_data = [0u8; 16];
                            uniform_data[0..4].copy_from_slice(&layer.blend.as_u32().to_le_bytes());
                            uniform_data[4..8].copy_from_slice(&opacity.to_le_bytes());

                            let buf = ensure_uniform_buffer(
                                &self.device,
                                &mut self.uniform_buffers,
                                (node.id.clone(), layer_idx),
                                16,
                                node.id.as_str(),
                            );
                            self.queue.write_buffer(buf, 0, &uniform_data);

                            let comp_pass = self.cache.get_or_compile(
                                &self.device,
                                "__sheaf_composite",
                                COMPOSITE_WGSL,
                                Some("fs_main"),
                                HDR_FORMAT,
                            )?;
                            let bind_group =
                                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some(&format!("{} layer {layer_idx} bg", node.id)),
                                    layout: &comp_pass.bind_group_layout,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: wgpu::BindingResource::TextureView(
                                                self.pool.view(accum_handle),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: wgpu::BindingResource::TextureView(
                                                self.pool.view(layer_handle),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 3,
                                            resource: buf.as_entire_binding(),
                                        },
                                    ],
                                });

                            draw_fullscreen(
                                &mut encoder,
                                &format!("composite {} layer {layer_idx}", node.id),
                                self.pool.view(next_handle),
                                &comp_pass.pipeline,
                                &bind_group,
                            );

                            if let Some(prev_owned) = owned_intermediate.take() {
                                self.pool.release(prev_owned);
                            }
                            accum_handle = next_handle;
                            owned_intermediate = Some(next_handle);
                        }

                        owned_intermediate.unwrap_or_else(|| {
                            copy_to_pooled(
                                &self.device,
                                &mut self.pool,
                                &mut encoder,
                                hdr_spec,
                                node.id.as_str(),
                                base_handle,
                                size,
                            )
                        })
                    };

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "composite".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 1 + layers.len(),
                        uniform_bytes: (layers.len() * 16) as u32,
                    });
                    live_handles.insert(pass.pass_index, out_handle);
                }
                NodeKind::Text {
                    content,
                    size: font_size_expr,
                    pos,
                    color,
                    opacity,
                    align,
                    reveal,
                    font,
                } => {
                    let opacity_val =
                        eval_with_live(opacity, time_seconds, &graph.tracks, live_tracks)
                            .as_f32()
                            .unwrap_or(1.0);
                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());
                    if opacity_val <= 1e-4 {
                        clear_texture(
                            &mut encoder,
                            &format!("skip text {}", node.id),
                            self.pool.view(target_handle),
                        );
                    } else {
                        let font_size = eval_with_live(
                            font_size_expr,
                            time_seconds,
                            &graph.tracks,
                            live_tracks,
                        )
                        .as_f32()
                        .unwrap_or(48.0);
                        let scaled_font_size = (font_size * eff_scale_y).max(6.0);
                        let reveal_val =
                            eval_with_live(reveal, time_seconds, &graph.tracks, live_tracks)
                                .as_f32()
                                .unwrap_or(1.0)
                                .clamp(0.0, 1.0);
                        let resolved_text = interpolate_text_template(
                            content,
                            time_seconds,
                            sample.frame,
                            &graph.tracks,
                            live_tracks,
                        );
                        let q_rev = (reveal_val * 240.0).round() as u32;
                        let font_path = font.as_ref().map(|f| base_dir.join(f));
                        let cache_key = format!(
                            "text:{}:{}:{}:{:08x}:{}",
                            resolved_text,
                            align,
                            q_rev,
                            scaled_font_size.to_bits(),
                            font.as_deref().unwrap_or("")
                        );
                        let needs_raster = self
                            .dynamic_text_textures
                            .get(&node.id)
                            .is_none_or(|(k, _)| k != &cache_key);
                        if needs_raster {
                            let (tex_size, rgba) = rasterize_text_kinetic(
                                &resolved_text,
                                scaled_font_size,
                                *align,
                                reveal_val,
                                font_path.as_deref(),
                            )?;
                            let uploaded = upload_srgb_texture(
                                &self.device,
                                &self.queue,
                                &cache_key,
                                tex_size,
                                &rgba,
                            );
                            self.dynamic_text_textures
                                .insert(node.id.clone(), (cache_key, uploaded));
                        }

                        let pos_val = eval_vec2(
                            eval_with_live(pos, time_seconds, &graph.tracks, live_tracks),
                            [0.05, 0.05],
                        );
                        let color_val = eval_vec4(
                            eval_with_live(color, time_seconds, &graph.tracks, live_tracks),
                            [1.0, 1.0, 1.0, 1.0],
                        );
                        let tex_entry = &self.dynamic_text_textures[&node.id].1;
                        let norm_w = tex_entry.size[0] as f32 / size[0] as f32;
                        let norm_h = tex_entry.size[1] as f32 / size[1] as f32;
                        let rect = [
                            aligned_rect_x(pos_val[0], norm_w, *align),
                            pos_val[1],
                            norm_w,
                            norm_h,
                        ];
                        let tint = [
                            color_val[0],
                            color_val[1],
                            color_val[2],
                            color_val[3] * opacity_val,
                        ];

                        render_overlay_quad(
                            &self.device,
                            &self.queue,
                            &self.sampler,
                            &mut self.cache,
                            &mut self.uniform_buffers,
                            &mut encoder,
                            &node.id,
                            &tex_entry.view,
                            self.pool.view(target_handle),
                            pass.pass_index,
                            rect,
                            tint,
                            1.0,
                            0.0,
                        )?;
                    }

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "text".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 1,
                        uniform_bytes: 48,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
                NodeKind::Typst {
                    source,
                    ppi,
                    pos,
                    scale,
                    opacity,
                    align,
                    reveal,
                } => {
                    let opacity_val =
                        eval_with_live(opacity, time_seconds, &graph.tracks, live_tracks)
                            .as_f32()
                            .unwrap_or(1.0);
                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());
                    if opacity_val <= 1e-4 {
                        clear_texture(
                            &mut encoder,
                            &format!("skip typst {}", node.id),
                            self.pool.view(target_handle),
                        );
                    } else {
                        let key = format!(
                            "typst:{}:{:08x}",
                            blake3::hash(source.as_bytes()).to_hex(),
                            ppi.to_bits()
                        );
                        if !self.static_textures.contains_key(&key) {
                            let (tex_size, rgba) = render_typst_rgba(source, *ppi)?;
                            let uploaded = upload_srgb_texture(
                                &self.device,
                                &self.queue,
                                &key,
                                tex_size,
                                &rgba,
                            );
                            self.static_textures.insert(key.clone(), uploaded);
                        }

                        let pos_val = eval_vec2(
                            eval_with_live(pos, time_seconds, &graph.tracks, live_tracks),
                            [0.5, 0.5],
                        );
                        let scale_val =
                            eval_with_live(scale, time_seconds, &graph.tracks, live_tracks)
                                .as_f32()
                                .unwrap_or(1.0);
                        let reveal_val =
                            eval_with_live(reveal, time_seconds, &graph.tracks, live_tracks)
                                .as_f32()
                                .unwrap_or(1.0);

                        let tex_entry = &self.static_textures[&key];
                        let norm_w = (tex_entry.size[0] as f32 * scale_val) / scene_size[0] as f32;
                        let norm_h = (tex_entry.size[1] as f32 * scale_val) / scene_size[1] as f32;
                        let rect = [
                            aligned_rect_x(pos_val[0], norm_w, *align),
                            pos_val[1],
                            norm_w,
                            norm_h,
                        ];

                        render_overlay_quad(
                            &self.device,
                            &self.queue,
                            &self.sampler,
                            &mut self.cache,
                            &mut self.uniform_buffers,
                            &mut encoder,
                            &node.id,
                            &tex_entry.view,
                            self.pool.view(target_handle),
                            pass.pass_index,
                            rect,
                            [1.0, 1.0, 1.0, opacity_val],
                            reveal_val,
                            0.045,
                        )?;
                    }

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "typst".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 1,
                        uniform_bytes: 48,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
                NodeKind::Overlay {
                    path,
                    pos,
                    scale,
                    opacity,
                } => {
                    let full_path = base_dir.join(path);
                    let key = format!("png:{}", full_path.display());
                    if !self.static_textures.contains_key(&key) {
                        let (tex_size, rgba) = load_png_rgba(&full_path)?;
                        let uploaded =
                            upload_srgb_texture(&self.device, &self.queue, &key, tex_size, &rgba);
                        self.static_textures.insert(key.clone(), uploaded);
                    }

                    let pos_val = eval_vec2(
                        eval_with_live(pos, time_seconds, &graph.tracks, live_tracks),
                        [0.0, 0.0],
                    );
                    let scale_val = eval_with_live(scale, time_seconds, &graph.tracks, live_tracks)
                        .as_f32()
                        .unwrap_or(1.0);
                    let opacity_val =
                        eval_with_live(opacity, time_seconds, &graph.tracks, live_tracks)
                            .as_f32()
                            .unwrap_or(1.0);
                    let tex_entry = &self.static_textures[&key];
                    let rect = [
                        pos_val[0],
                        pos_val[1],
                        (tex_entry.size[0] as f32 * scale_val) / scene_size[0] as f32,
                        (tex_entry.size[1] as f32 * scale_val) / scene_size[1] as f32,
                    ];

                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());
                    render_overlay_quad(
                        &self.device,
                        &self.queue,
                        &self.sampler,
                        &mut self.cache,
                        &mut self.uniform_buffers,
                        &mut encoder,
                        &node.id,
                        &tex_entry.view,
                        self.pool.view(target_handle),
                        pass.pass_index,
                        rect,
                        [1.0, 1.0, 1.0, opacity_val],
                        1.0,
                        0.0,
                    )?;

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "overlay".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 1,
                        uniform_bytes: 48,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
                NodeKind::Feedback { init, .. } => {
                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());
                    if let Some(prev) = self.feedback_textures.get(&node.id)
                        && prev.spec == hdr_spec
                    {
                        encoder.copy_texture_to_texture(
                            prev.texture.as_image_copy(),
                            self.pool.texture(target_handle).as_image_copy(),
                            wgpu::Extent3d {
                                width: size[0],
                                height: size[1],
                                depth_or_array_layers: 1,
                            },
                        );
                    } else if let Some(init_id) = init {
                        let init_pass_idx = compiled
                            .passes
                            .iter()
                            .find(|p| &p.id == init_id)
                            .map(|p| p.pass_index)
                            .context("feedback init node missing in schedule")?;
                        let init_handle = live_handles[&init_pass_idx];
                        encoder.copy_texture_to_texture(
                            self.pool.texture(init_handle).as_image_copy(),
                            self.pool.texture(target_handle).as_image_copy(),
                            wgpu::Extent3d {
                                width: size[0],
                                height: size[1],
                                depth_or_array_layers: 1,
                            },
                        );
                    } else {
                        clear_texture(
                            &mut encoder,
                            &format!("clear feedback {}", node.id),
                            self.pool.view(target_handle),
                        );
                    }

                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "feedback".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 0,
                        uniform_bytes: 0,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
                NodeKind::Switch {
                    selector,
                    cases,
                    default,
                } => {
                    let branch_idx = if graph.scene.mode == ExecutionMode::Stateful
                        && let Some(&over) = self.stateful.switch_overrides.get(&node.id)
                    {
                        Some(over)
                    } else {
                        match eval_with_live(selector, time_seconds, &graph.tracks, live_tracks) {
                            ParamValue::Uint(v) => Some(v as usize),
                            ParamValue::Int(v) if v >= 0 => Some(v as usize),
                            ParamValue::Bool(b) => Some(usize::from(b)),
                            ParamValue::Float(v) if v >= 0.0 => Some(v.round() as usize),
                            _ => None,
                        }
                    };
                    let chosen_id = branch_idx.and_then(|i| cases.get(i)).unwrap_or(default);
                    let chosen_pass_idx = compiled
                        .passes
                        .iter()
                        .find(|p| &p.id == chosen_id)
                        .map(|p| p.pass_index)
                        .context("switch branch missing in schedule")?;
                    let src_handle = live_handles[&chosen_pass_idx];

                    let target_handle = self.pool.acquire(&self.device, hdr_spec, node.id.as_str());
                    encoder.copy_texture_to_texture(
                        self.pool.texture(src_handle).as_image_copy(),
                        self.pool.texture(target_handle).as_image_copy(),
                        wgpu::Extent3d {
                            width: size[0],
                            height: size[1],
                            depth_or_array_layers: 1,
                        },
                    );
                    reports.push(PassReport {
                        pass_index: pass.pass_index,
                        id: node.id.clone(),
                        kind: "switch".to_string(),
                        last_use_pass: pass.last_use_pass,
                        textures_bound: 1,
                        uniform_bytes: 0,
                    });
                    live_handles.insert(pass.pass_index, target_handle);
                }
            }

            // Release any upstream intermediate textures whose last consumer was this pass,
            // except feedback-latched sources which stay live until the end-of-frame copy.
            for &dep_idx in &pass.depends_on {
                if !feedback_latched_indices.contains(&dep_idx)
                    && compiled.passes[dep_idx].last_use_pass == pass.pass_index
                    && let Some(handle) = live_handles.remove(&dep_idx)
                {
                    self.pool.release(handle);
                }
            }
        }

        // Latch feedback sources for the next frame before releasing remaining handles.
        let last_pass_idx = compiled.passes.len() - 1;
        for (fb_id, src_pass_idx) in &compiled.feedback_sources {
            let src_handle = live_handles[src_pass_idx];
            let entry = self
                .feedback_textures
                .entry(fb_id.clone())
                .or_insert_with(|| FeedbackState {
                    spec: hdr_spec,
                    texture: create_feedback_texture(&self.device, hdr_spec, fb_id.as_str()),
                });
            if entry.spec != hdr_spec {
                entry.spec = hdr_spec;
                entry.texture = create_feedback_texture(&self.device, hdr_spec, fb_id.as_str());
            }
            encoder.copy_texture_to_texture(
                self.pool.texture(src_handle).as_image_copy(),
                entry.texture.as_image_copy(),
                wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
            );
        }
        for &src_pass_idx in &feedback_latched_indices {
            if src_pass_idx != last_pass_idx
                && let Some(handle) = live_handles.remove(&src_pass_idx)
            {
                self.pool.release(handle);
            }
        }

        // Tonemap final HDR target to `Rgba8UnormSrgb`.
        let final_hdr = live_handles
            .remove(&last_pass_idx)
            .context("final pass handle missing")?;

        let output_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sheaf frame output"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTPUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let tonemap = self.cache.get_or_compile(
            &self.device,
            "__sheaf_tonemap",
            TONEMAP_WGSL,
            Some("fs_main"),
            OUTPUT_FORMAT,
        )?;
        let tonemap_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap bind group"),
            layout: &tonemap.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(self.pool.view(final_hdr)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        draw_fullscreen(
            &mut encoder,
            "tonemap",
            &output_view,
            &tonemap.pipeline,
            &tonemap_bg,
        );

        self.pool.release(final_hdr);
        self.queue.submit([encoder.finish()]);
        self.last_rendered_frame = Some(sample.frame);

        Ok(FrameResult {
            texture: output_texture,
            size,
            passes: reports,
            pool_stats: self.pool.stats(),
        })
    }
}

pub fn validate_shader_wires(
    node_name: &str,
    inputs: &BTreeMap<String, NodeId>,
    reflected: &crate::reflect::ReflectedShader,
) -> Result<()> {
    for tex in &reflected.textures {
        if tex.name == "audio_fft" {
            continue;
        }
        if !inputs.contains_key(&tex.name) {
            bail!(
                "shader node `{node_name}` requires texture input `{}` (binding {}), which is not wired in the graph",
                tex.name,
                tex.binding
            );
        }
    }
    for input_name in inputs.keys() {
        if !reflected.textures.iter().any(|t| &t.name == input_name) {
            bail!(
                "shader node `{node_name}` wires unknown input `{input_name}`; shader textures are: {:?}",
                reflected
                    .textures
                    .iter()
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

fn ensure_uniform_buffer<'a>(
    device: &wgpu::Device,
    map: &'a mut HashMap<(NodeId, usize), (u64, wgpu::Buffer)>,
    key: (NodeId, usize),
    required_size: u64,
    label: &str,
) -> &'a wgpu::Buffer {
    let min_size = required_size.max(16);
    let needs_alloc = map.get(&key).is_none_or(|(cap, _)| *cap < min_size);
    if needs_alloc {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label} uniforms")),
            size: min_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        map.insert(key.clone(), (min_size, buf));
    }
    &map[&key].1
}

fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn copy_to_pooled(
    device: &wgpu::Device,
    pool: &mut TexturePool,
    encoder: &mut wgpu::CommandEncoder,
    spec: TextureSpec,
    label: &str,
    src_handle: PoolHandle,
    size: [u32; 2],
) -> PoolHandle {
    let dst = pool.acquire(device, spec, label);
    encoder.copy_texture_to_texture(
        pool.texture(src_handle).as_image_copy(),
        pool.texture(dst).as_image_copy(),
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
    );
    dst
}

fn clear_texture(encoder: &mut wgpu::CommandEncoder, label: &str, target: &wgpu::TextureView) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

fn create_feedback_texture(device: &wgpu::Device, spec: TextureSpec, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("feedback history ({label})")),
        size: wgpu::Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: spec.format,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn upload_srgb_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: [u32; 2],
    rgba: &[u8],
) -> CachedStaticTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 4),
            rows_per_image: Some(size[1]),
        },
        texture.size(),
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    CachedStaticTexture {
        size,
        _texture: texture,
        view,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_overlay_quad(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sampler: &wgpu::Sampler,
    cache: &mut PipelineCache,
    uniform_buffers: &mut HashMap<(NodeId, usize), (u64, wgpu::Buffer)>,
    encoder: &mut wgpu::CommandEncoder,
    node_id: &NodeId,
    src_view: &wgpu::TextureView,
    dst_view: &wgpu::TextureView,
    pass_index: usize,
    rect: [f32; 4],
    color: [f32; 4],
    reveal: f32,
    feather: f32,
) -> Result<()> {
    let reveal_params = [reveal.clamp(0.0, 1.0), feather, 0.0_f32, 0.0_f32];
    let mut udata = [0u8; 48];
    for (i, v) in rect.iter().enumerate() {
        udata[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in color.iter().enumerate() {
        udata[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in reveal_params.iter().enumerate() {
        udata[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    let buf = ensure_uniform_buffer(
        device,
        uniform_buffers,
        (node_id.clone(), 0),
        48,
        node_id.as_str(),
    );
    queue.write_buffer(buf, 0, &udata);

    let overlay_pass = cache.get_or_compile(
        device,
        "__sheaf_overlay",
        OVERLAY_WGSL,
        Some("fs_main"),
        HDR_FORMAT,
    )?;
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{node_id} overlay bg")),
        layout: &overlay_pass.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf.as_entire_binding(),
            },
        ],
    });
    draw_fullscreen(
        encoder,
        &format!("pass {pass_index} ({node_id})"),
        dst_view,
        &overlay_pass.pipeline,
        &bind_group,
    );
    Ok(())
}

impl RenderEngine {
    fn update_timeline_audio_fft(
        &mut self,
        graph: &Graph,
        base_dir: &Path,
        time_seconds: f64,
    ) -> Result<()> {
        let key = audio_mix_cache_key(&graph.audio, base_dir, graph.scene.duration);
        let needs_mix = self
            .cached_audio_mix
            .as_ref()
            .is_none_or(|(k, _)| k != &key);
        if needs_mix {
            let mixed = mix_audio_clips(&graph.audio, base_dir, 0.0, graph.scene.duration, 48_000)?;
            self.cached_audio_mix = Some((key, mixed));
        }
        if let Some((_, mix)) = &self.cached_audio_mix {
            let center = (time_seconds.max(0.0) * f64::from(mix.sample_rate)).round() as usize;
            let tex_rows = fft_spectrum_and_wave_256x2(&mix.mono, center, mix.sample_rate);
            write_audio_fft_texture(&self.queue, &self.audio_fft_texture._texture, &tex_rows);
        }
        Ok(())
    }
}

fn audio_mix_cache_key(clips: &[AudioClip], base_dir: &Path, duration: f64) -> String {
    let mut parts = vec![format!("{}|{:.4}", base_dir.display(), duration)];
    for c in clips {
        parts.push(format!(
            "{}:{}:{}:{}:{}",
            c.id, c.path, c.start, c.offset, c.gain
        ));
    }
    parts.join(";")
}

fn create_audio_fft_texture(device: &wgpu::Device) -> CachedStaticTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sheaf builtin audio_fft (256x2)"),
        size: wgpu::Extent3d {
            width: FFT_TEX_WIDTH,
            height: FFT_TEX_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    CachedStaticTexture {
        size: [FFT_TEX_WIDTH, FFT_TEX_HEIGHT],
        _texture: texture,
        view,
    }
}

fn write_audio_fft_texture(queue: &wgpu::Queue, texture: &wgpu::Texture, rows_256x2: &[[f32; 4]]) {
    let mut bytes = Vec::with_capacity(rows_256x2.len() * 8);
    for px in rows_256x2 {
        for ch in px {
            bytes.extend_from_slice(&f32_to_f16(*ch).to_le_bytes());
        }
    }
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(FFT_TEX_WIDTH * 8),
            rows_per_image: Some(FFT_TEX_HEIGHT),
        },
        texture.size(),
    );
}

fn empty_live_tracks() -> HashMap<TrackId, f32> {
    HashMap::new()
}

fn eval_with_live(
    expr: &ParamExpr,
    time_seconds: f64,
    tracks: &BTreeMap<TrackId, Track>,
    live_tracks: &HashMap<TrackId, f32>,
) -> ParamValue {
    if let ParamExpr::Track(tid) = expr
        && let Some(&live_val) = live_tracks.get(tid)
    {
        return ParamValue::Float(live_val);
    }
    expr.eval_with_tracks(time_seconds, tracks)
}

fn aligned_rect_x(anchor_x: f32, norm_w: f32, align: TextAlign) -> f32 {
    match align {
        TextAlign::Left => anchor_x,
        TextAlign::Center => anchor_x - 0.5 * norm_w,
        TextAlign::Right => anchor_x - norm_w,
    }
}

fn eval_vec2(val: ParamValue, default: [f32; 2]) -> [f32; 2] {
    match val {
        ParamValue::Vec2(v) => v,
        _ => default,
    }
}

fn eval_vec4(val: ParamValue, default: [f32; 4]) -> [f32; 4] {
    match val {
        ParamValue::Vec4(v) | ParamValue::Color(v) => v,
        ParamValue::Vec3([r, g, b]) => [r, g, b, 1.0],
        _ => default,
    }
}

fn scaled_even(dim: u32, scale: f32) -> u32 {
    if !scale.is_finite() || (scale - 1.0).abs() < 1e-4 {
        return dim;
    }
    let s = f64::from(scale.clamp(0.25, 1.0));
    let min_dim = dim.min(64);
    let raw = ((f64::from(dim) * s).round() as u32).clamp(min_dim, dim);
    let even = raw & !1;
    if even == 0 { dim.max(1) } else { even }
}

#[cfg(test)]
mod tests {
    use super::scaled_even;

    #[test]
    fn scaled_even_preserves_full_and_rounds_to_even() {
        assert_eq!(scaled_even(1280, 1.0), 1280);
        assert_eq!(scaled_even(1920, 0.5), 960);
        assert_eq!(scaled_even(1080, 0.5), 540);
        assert_eq!(scaled_even(129, 0.5), 64);
        assert_eq!(scaled_even(100, 0.5), 64);
        assert_eq!(scaled_even(100, 0.1), 64);
    }
}
