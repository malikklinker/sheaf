use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use sheaf_engine::assets::{FileStamps, collect_stamps, watched_files};
use sheaf_engine::{
    Backend, CaptureSlot, ExportOptions, GpuOptions, ReflectedShader, RenderEngine,
    VideoEncoderKind, create_headless, decode_audio_file, enumerate_adapters, export_mp4,
    extract_band_track, extract_onset_track, extract_rms_track, load_graph, read_rgba8,
    reflect_wgsl, render_typst_rgba, track_store_path, validate_shader_wires,
    validate_text_glyphs_with_font, write_png,
};
use sheaf_graph::{CompiledGraph, Graph, NodeId, NodeKind, Track, TrackKind, dsl, validate};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "sheaf-cli",
    about = "Headless inspection, validation, hot-watch, and rendering for Sheaf WGSL graphs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    Vulkan,
    Gl,
    All,
}

impl From<BackendArg> for Backend {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Vulkan => Backend::Vulkan,
            BackendArg::Gl => Backend::Gl,
            BackendArg::All => Backend::All,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum EncoderArg {
    Nvenc,
    Libx264,
}

impl From<EncoderArg> for VideoEncoderKind {
    fn from(value: EncoderArg) -> Self {
        match value {
            EncoderArg::Nvenc => VideoEncoderKind::Nvenc,
            EncoderArg::Libx264 => VideoEncoderKind::Libx264,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum TemplateArg {
    Wave,
    Feedback,
}

#[derive(Subcommand)]
enum Command {
    /// List embedded shader presets or print one preset's WGSL.
    Presets { name: Option<String> },
    /// List available GPU / Vulkan adapters.
    Adapters {
        #[arg(long, value_enum, default_value_t = BackendArg::Vulkan)]
        backend: BackendArg,
    },
    /// Scaffold a new starter Sheaf scene and WGSL shader(s) in <dir>.
    Init {
        dir: PathBuf,
        #[arg(long, value_enum, default_value_t = TemplateArg::Wave)]
        template: TemplateArg,
        #[arg(long)]
        overwrite: bool,
    },
    /// Format a .sheaf pipeline using canonical DSL formatting.
    Fmt {
        scene: PathBuf,
        #[arg(long, conflicts_with = "check")]
        write: bool,
        #[arg(long)]
        check: bool,
    },
    /// Validate a .sheaf graph, WGSL shaders, texture wires, and text glyphs on CPU.
    Validate {
        scene: PathBuf,
        #[arg(long)]
        node: Option<String>,
    },
    /// Parse, compile, and reflect a render graph (.sheaf, .json, or .py) on CPU.
    Inspect {
        scene: PathBuf,
        #[arg(long)]
        node: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// List all animation tracks (F-curves and sampled LUTs) in a scene on CPU.
    Signals {
        scene: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Sample a track across [0, duration] and print values + sparkline on CPU.
    Sample {
        scene: PathBuf,
        track: String,
        #[arg(long, default_value_t = 16)]
        steps: usize,
    },
    /// Analyze an audio clip on CPU and print FFT band / RMS / onset sparklines.
    AudioAnalyze {
        path: PathBuf,
        #[arg(long, default_value_t = 60.0)]
        fps: f64,
        #[arg(long, default_value_t = 16)]
        steps: usize,
    },
    /// Render a single frame from a .sheaf render graph to a PNG file.
    RenderFrame {
        /// Replay earlier frames for accurate feedback history (can be slow).
        #[arg(long)]
        replay: bool,
        scene: PathBuf,
        #[arg(long, default_value_t = 0)]
        frame: u64,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        node: Option<String>,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Vulkan)]
        backend: BackendArg,
        #[arg(long)]
        allow_software: bool,
    },
    /// Render a half-open frame range [start, end) to numbered PNG files.
    RenderRange {
        /// Replay earlier frames for accurate feedback history (can be slow).
        #[arg(long)]
        replay: bool,
        scene: PathBuf,
        #[arg(long, default_value_t = 0)]
        start: u64,
        #[arg(long)]
        end: Option<u64>,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        node: Option<String>,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Vulkan)]
        backend: BackendArg,
        #[arg(long)]
        allow_software: bool,
        #[arg(long)]
        overwrite: bool,
    },
    /// Watch a .sheaf file and its shaders/overlays, re-rendering on edits.
    Watch {
        /// Rebuild feedback history from frame zero after every watched edit.
        #[arg(long)]
        replay: bool,
        scene: PathBuf,
        #[arg(long, default_value_t = 0)]
        frame: u64,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        node: Option<String>,
        #[arg(long, default_value_t = 250)]
        interval_ms: u64,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Vulkan)]
        backend: BackendArg,
        #[arg(long)]
        allow_software: bool,
    },
    /// Stream rendered frames to FFmpeg (`h264_nvenc` or `libx264`) to produce an MP4 video.
    Export {
        /// Replay earlier frames for accurate feedback history (can be slow).
        #[arg(long)]
        replay: bool,
        scene: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0)]
        start: u64,
        #[arg(long)]
        end: Option<u64>,
        #[arg(long)]
        node: Option<String>,
        #[arg(long, value_enum, default_value_t = EncoderArg::Nvenc)]
        encoder: EncoderArg,
        #[arg(long, default_value_t = 18)]
        quality: u8,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: PathBuf,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Vulkan)]
        backend: BackendArg,
        #[arg(long)]
        allow_software: bool,
        #[arg(long)]
        overwrite: bool,
    },
}

#[derive(Serialize)]
struct InspectShaderEntry {
    id: NodeId,
    path: String,
    reflected: ReflectedShader,
}

#[derive(Serialize)]
struct InspectOutput {
    compiled: CompiledGraph,
    shaders: Vec<InspectShaderEntry>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Presets { name } => {
            use sheaf_engine::presets::{PREFIX, PRESETS, lookup};
            if let Some(name) = name {
                print!(
                    "{}",
                    lookup(name.strip_prefix(PREFIX).unwrap_or(&name))?.source
                );
            } else {
                for preset in PRESETS {
                    println!("{PREFIX}{:<16} {}", preset.name, preset.description);
                }
            }
            Ok(())
        }
        Command::Adapters { backend } => cmd_adapters(backend.into()),
        Command::Init {
            dir,
            template,
            overwrite,
        } => cmd_init(&dir, template, overwrite),
        Command::Fmt {
            scene,
            write,
            check,
        } => cmd_fmt(&scene, write, check),
        Command::Validate { scene, node } => cmd_validate(&scene, node.as_deref()),
        Command::Inspect { scene, node, json } => cmd_inspect(&scene, node.as_deref(), json),
        Command::Signals { scene, json } => cmd_signals(&scene, json),
        Command::Sample {
            scene,
            track,
            steps,
        } => cmd_sample(&scene, &track, steps),
        Command::AudioAnalyze { path, fps, steps } => cmd_audio_analyze(&path, fps, steps),
        Command::RenderFrame {
            replay,
            scene,
            frame,
            output,
            node,
            adapter,
            backend,
            allow_software,
        } => cmd_render_frame(
            replay,
            &scene,
            frame,
            &output,
            node.as_deref(),
            GpuOptions {
                adapter,
                backend: backend.into(),
                allow_software,
            },
        ),
        Command::RenderRange {
            replay,
            scene,
            start,
            end,
            output_dir,
            node,
            adapter,
            backend,
            allow_software,
            overwrite,
        } => cmd_render_range(
            replay,
            &scene,
            start,
            end,
            &output_dir,
            node.as_deref(),
            overwrite,
            GpuOptions {
                adapter,
                backend: backend.into(),
                allow_software,
            },
        ),
        Command::Watch {
            replay,
            scene,
            frame,
            output,
            node,
            interval_ms,
            adapter,
            backend,
            allow_software,
        } => cmd_watch(
            replay,
            &scene,
            frame,
            &output,
            node.as_deref(),
            interval_ms,
            GpuOptions {
                adapter,
                backend: backend.into(),
                allow_software,
            },
        ),
        Command::Export {
            replay,
            scene,
            output,
            start,
            end,
            node,
            encoder,
            quality,
            audio,
            ffmpeg,
            adapter,
            backend,
            allow_software,
            overwrite,
        } => cmd_export(
            &scene,
            &output,
            node.as_deref(),
            ExportOptions {
                replay,
                start,
                end,
                encoder: encoder.into(),
                overwrite,
                crf_or_cq: quality,
                audio,
                ffmpeg,
            },
            GpuOptions {
                adapter,
                backend: backend.into(),
                allow_software,
            },
        ),
    }
}

fn cmd_adapters(backend: Backend) -> Result<()> {
    let adapters = pollster::block_on(enumerate_adapters(&GpuOptions {
        backend,
        ..Default::default()
    }));
    if adapters.is_empty() {
        println!("No {:?} adapters found.", backend);
        return Ok(());
    }
    for a in adapters {
        println!(
            "[{}] {} ({}, {}, driver: {}, max_2d: {})",
            a.index, a.name, a.backend, a.device_type, a.driver, a.max_texture_dimension_2d
        );
    }
    Ok(())
}

fn cmd_init(dir: &Path, template: TemplateArg, overwrite: bool) -> Result<()> {
    let scene_path = dir.join("scene.sheaf");
    if scene_path.exists() && !overwrite {
        bail!(
            "{} already exists; pass --overwrite to replace",
            scene_path.display()
        );
    }
    let shaders_dir = dir.join("shaders");
    std::fs::create_dir_all(&shaders_dir)
        .with_context(|| format!("create {}", shaders_dir.display()))?;

    match template {
        TemplateArg::Wave => {
            std::fs::write(shaders_dir.join("field.wgsl"), TEMPLATE_WAVE_WGSL)?;
            std::fs::write(shaders_dir.join("bloom.wgsl"), TEMPLATE_BLOOM_WGSL)?;
            std::fs::write(&scene_path, TEMPLATE_WAVE_SHEAF)?;
        }
        TemplateArg::Feedback => {
            std::fs::write(shaders_dir.join("trails.wgsl"), TEMPLATE_FEEDBACK_WGSL)?;
            std::fs::write(&scene_path, TEMPLATE_FEEDBACK_SHEAF)?;
        }
    }

    println!("Initialized Sheaf project in {}", dir.display());
    println!("  scene: {}", scene_path.display());
    Ok(())
}

fn cmd_fmt(scene_path: &Path, write: bool, check: bool) -> Result<()> {
    let src = std::fs::read_to_string(scene_path)
        .with_context(|| format!("read scene {}", scene_path.display()))?;
    let graph = dsl::parse_str(&src).context("parse .sheaf DSL")?;
    let formatted = dsl::format_graph(&graph);

    if check {
        if src != formatted {
            bail!(
                "{} is not canonically formatted; run `sheaf-cli fmt --write`",
                scene_path.display()
            );
        }
        return Ok(());
    }
    if write {
        std::fs::write(scene_path, formatted)
            .with_context(|| format!("write formatted {}", scene_path.display()))?;
        println!("Formatted {}", scene_path.display());
    } else {
        print!("{formatted}");
    }
    Ok(())
}

fn validate_scene_cpu(
    scene_path: &Path,
    node: Option<&str>,
) -> Result<(Graph, CompiledGraph, Vec<InspectShaderEntry>)> {
    let graph = load_graph(scene_path)?;
    let target = node.map(NodeId::from);
    let compiled = validate::compile(&graph, target.as_ref()).context("compile render graph")?;
    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));

    for clip in &graph.audio {
        let full = base_dir.join(&clip.path);
        ensure!(
            full.is_file(),
            "audio clip `{}` (`{}`) does not exist",
            clip.id,
            full.display()
        );
    }

    let mut shaders = Vec::new();
    for pass in &compiled.passes {
        let gnode = &graph.nodes[pass.node_index];
        match &gnode.kind {
            NodeKind::Shader {
                path,
                entry,
                inputs,
                ..
            } => {
                let wgsl_src = sheaf_engine::presets::shader_source(base_dir, path)?;
                let reflected = reflect_wgsl(&wgsl_src, entry.as_deref())
                    .with_context(|| format!("reflect `{}` ({})", gnode.id, path))?;
                validate_shader_wires(gnode.id.as_str(), inputs, &reflected)?;
                shaders.push(InspectShaderEntry {
                    id: gnode.id.clone(),
                    path: path.clone(),
                    reflected,
                });
            }
            NodeKind::Text { content, font, .. } => {
                let font_path = font.as_ref().map(|f| base_dir.join(f));
                validate_text_glyphs_with_font(content, font_path.as_deref())
                    .with_context(|| format!("validate text glyphs for node `{}`", gnode.id))?;
            }
            NodeKind::Typst { source, ppi, .. } => {
                render_typst_rgba(source, *ppi)
                    .with_context(|| format!("compile typst node `{}`", gnode.id))?;
            }
            NodeKind::Overlay { path, .. } => {
                let full_path = base_dir.join(path);
                ensure!(
                    full_path.is_file(),
                    "overlay PNG `{}` for node `{}` does not exist",
                    full_path.display(),
                    gnode.id
                );
            }
            NodeKind::Composite { .. } | NodeKind::Feedback { .. } | NodeKind::Switch { .. } => {}
        }
    }

    Ok((graph, compiled, shaders))
}

fn cmd_validate(scene_path: &Path, node: Option<&str>) -> Result<()> {
    let (_, compiled, shaders) = validate_scene_cpu(scene_path, node)?;
    println!(
        "OK: {} ({}x{} @ {}fps, {}s) — {} passes, {} reflected shader(s)",
        scene_path.display(),
        compiled.scene.width,
        compiled.scene.height,
        compiled.scene.fps,
        compiled.scene.duration,
        compiled.passes.len(),
        shaders.len()
    );
    Ok(())
}

fn cmd_inspect(scene_path: &Path, node: Option<&str>, as_json: bool) -> Result<()> {
    let (graph, compiled, shaders) = validate_scene_cpu(scene_path, node)?;

    if as_json {
        let payload = InspectOutput { compiled, shaders };
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!(
        "Scene: {}x{} @ {}fps, duration {}s (target: `{}`)",
        compiled.scene.width,
        compiled.scene.height,
        compiled.scene.fps,
        compiled.scene.duration,
        compiled.target
    );
    println!("\nPass Schedule ({} reachable):", compiled.passes.len());
    for pass in &compiled.passes {
        let gnode = &graph.nodes[pass.node_index];
        let kind = match &gnode.kind {
            NodeKind::Shader { path, .. } => format!("shader({path})"),
            NodeKind::Composite { base, layers } => {
                format!("composite(base={base}, layers={})", layers.len())
            }
            NodeKind::Text { content, .. } => {
                let preview = content.replace('\n', " ");
                format!("text(\"{preview}\")")
            }
            NodeKind::Typst { source, ppi, .. } => {
                let preview = source.replace('\n', " ");
                format!("typst(\"{preview}\", {ppi}ppi)")
            }
            NodeKind::Overlay { path, .. } => format!("overlay({path})"),
            NodeKind::Feedback { source, init } => match init {
                Some(i) => format!("feedback({source}, init={i})"),
                None => format!("feedback({source})"),
            },
            NodeKind::Switch { cases, default, .. } => {
                format!("switch(cases={}, default={default})", cases.len())
            }
        };
        println!(
            "  [{}] {:<12} {:<38} deps={:?} last_use_pass={}",
            pass.pass_index, pass.id, kind, pass.depends_on, pass.last_use_pass
        );
    }

    println!("\nReflected Shaders (Naga):");
    for s in &shaders {
        println!(
            "  {} -> {} (vs={}, fs={})",
            s.id,
            s.path,
            if s.reflected.has_vertex_entry {
                s.reflected.vertex_entry.as_str()
            } else {
                "auto:vs_fullscreen"
            },
            s.reflected.fragment_entry
        );
        for tex in &s.reflected.textures {
            println!(
                "    texture  @group({}) @binding({}): {}",
                tex.group, tex.binding, tex.name
            );
        }
        for samp in &s.reflected.samplers {
            println!(
                "    sampler  @group({}) @binding({}): {} (auto-bound)",
                samp.group, samp.binding, samp.name
            );
        }
        if let Some(block) = &s.reflected.uniform_block {
            println!(
                "    uniforms @group({}) @binding({}): {} ({} bytes)",
                block.group, block.binding, block.name, block.total_size
            );
            println!(
                "      {:<14} {:<11} {:<8} {:<6} {:<16} range",
                "field", "type", "offset", "size", "default"
            );
            for field in &block.fields {
                let def = field
                    .default
                    .map_or_else(|| "-".to_string(), |v| v.to_string());
                let rng = field
                    .range
                    .map_or_else(|| "-".to_string(), |(lo, hi)| format!("{lo}..{hi}"));
                println!(
                    "      {:<14} {:<11} {:<8} {:<6} {:<16} {}",
                    field.name,
                    field.ty.to_string(),
                    field.offset,
                    field.size,
                    def,
                    rng
                );
            }
        }
    }

    Ok(())
}

fn cmd_signals(scene_path: &Path, json_out: bool) -> Result<()> {
    let graph = load_graph(scene_path)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&graph.tracks)?);
        return Ok(());
    }

    println!(
        "Scene `{}`: mode={:?}, tracks={}",
        scene_path.display(),
        graph.scene.mode,
        graph.tracks.len()
    );
    if graph.tracks.is_empty() {
        println!("  (no animation tracks)");
        return Ok(());
    }

    for track in graph.tracks.values() {
        let (lo, hi) = track.value_bounds(graph.scene.duration);
        match &track.kind {
            TrackKind::Curve(curve) => {
                println!(
                    "  {:<20} curve   keys={:<4} range={:.4}..{:.4}",
                    track.id.0,
                    curve.keys.len(),
                    lo,
                    hi
                );
            }
            TrackKind::Sampled(sampled) => {
                println!(
                    "  {:<20} sampled len={:<4} fps={:.2}Hz range={:.4}..{:.4}",
                    track.id.0,
                    sampled.values.len(),
                    sampled.fps,
                    lo,
                    hi
                );
            }
        }
    }
    Ok(())
}

fn track_sparkline(track: &Track, dur: f64, steps: usize) -> (String, f32, f32, Vec<(f64, f32)>) {
    let steps = steps.max(2);
    let mut samples = Vec::with_capacity(steps);
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..steps {
        let t = dur * (i as f64 / (steps - 1) as f64);
        let v = track.eval(t);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        samples.push((t, v));
    }

    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let span = (hi - lo).max(1e-6);
    let sparkline: String = samples
        .iter()
        .map(|(_, v)| {
            let norm = ((*v - lo) / span).clamp(0.0, 1.0);
            let idx = (norm * 7.0).round() as usize;
            BARS[idx.min(7)]
        })
        .collect();
    (sparkline, lo, hi, samples)
}

fn cmd_sample(scene_path: &Path, track_name: &str, steps: usize) -> Result<()> {
    let graph = load_graph(scene_path)?;
    let track = graph
        .tracks
        .values()
        .find(|t| t.id.0 == track_name)
        .with_context(|| format!("track `{track_name}` not found in {}", scene_path.display()))?;

    let (sparkline, lo, hi, samples) = track_sparkline(track, graph.scene.duration, steps);
    println!(
        "Track `{}` ({}): {}  [{:.4}..{:.4}]",
        track.id.0,
        match &track.kind {
            TrackKind::Curve(c) => format!("curve, {} keys", c.keys.len()),
            TrackKind::Sampled(s) => format!("sampled, {} pts", s.values.len()),
        },
        sparkline,
        lo,
        hi
    );
    for (t, v) in &samples {
        println!("  t={t:>7.3}s  val={v:>10.5}");
    }
    Ok(())
}

fn cmd_audio_analyze(path: &Path, fps: f64, steps: usize) -> Result<()> {
    let decoded = decode_audio_file(path)?;
    let duration = (decoded.mono.len() as f64 / f64::from(decoded.sample_rate)).max(0.1);
    println!(
        "Audio `{}`: {} Hz · {}ch · {:.2}s",
        path.display(),
        decoded.sample_rate,
        decoded.channels,
        duration
    );

    let tracks = [
        extract_band_track("bass", &decoded, 20.0, 160.0, fps, duration, 0.012, 0.14),
        extract_band_track("mids", &decoded, 250.0, 2000.0, fps, duration, 0.012, 0.14),
        extract_band_track(
            "highs", &decoded, 4000.0, 14000.0, fps, duration, 0.008, 0.10,
        ),
        extract_rms_track("rms", &decoded, fps, duration, 0.015, 0.14),
        extract_onset_track("onset", &decoded, fps, duration),
    ];

    for tr in &tracks {
        let (spark, lo, hi, _) = track_sparkline(tr, duration, steps);
        println!("  {:<8} {}  [{:.3}..{:.3}]", tr.id.0, spark, lo, hi);
    }
    Ok(())
}

fn cmd_render_frame(
    replay: bool,
    scene_path: &Path,
    frame: u64,
    output: &Path,
    node: Option<&str>,
    gpu_options: GpuOptions,
) -> Result<()> {
    let graph = load_graph(scene_path)?;
    let total_frames = graph.scene.fps.frame_count(graph.scene.duration)?;
    ensure!(
        frame < total_frames,
        "frame {frame} is outside scene frame range 0..{total_frames}"
    );

    let sample = graph.scene.fps.sample(frame);
    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let target = node.map(NodeId::from);

    let (device, queue, adapter) = pollster::block_on(create_headless(&gpu_options))?;
    let mut engine = RenderEngine::new(device, queue);
    let prepared = engine.prepare(&graph, base_dir, target.as_ref())?;
    let result = if replay {
        engine.render_replayed(&prepared, frame, 1.0)?
    } else {
        engine.render_prepared(&prepared, sample, 1.0)?
    };
    let pixels = read_rgba8(&engine.device, &engine.queue, &result.texture, result.size)?;
    write_png(output, result.size, &pixels)?;

    println!(
        "Rendered {}x{} frame {} ({:.3}s) on `{}` ({}) -> {}",
        result.size[0],
        result.size[1],
        frame,
        sample.seconds(),
        adapter.name,
        adapter.device_type,
        output.display()
    );
    println!(
        "Passes: {}, Pool: allocated={}, peak_live={}, reuses={}",
        result.passes.len(),
        result.pool_stats.allocated,
        result.pool_stats.peak_live,
        result.pool_stats.reuses
    );
    Ok(())
}

fn cmd_render_range(
    replay: bool,
    scene_path: &Path,
    start: u64,
    end: Option<u64>,
    output_dir: &Path,
    node: Option<&str>,
    overwrite: bool,
    gpu_options: GpuOptions,
) -> Result<()> {
    let graph = load_graph(scene_path)?;
    let total_frames = graph.scene.fps.frame_count(graph.scene.duration)?;
    let end = end.unwrap_or(total_frames).min(total_frames);
    ensure!(
        start < end,
        "range [{start}, {end}) is empty or exceeds scene frames (0..{total_frames})"
    );

    if !overwrite {
        for frame in start..end {
            let p = output_dir.join(format!("frame-{frame:06}.png"));
            ensure!(
                !p.exists(),
                "{} already exists; pass --overwrite to replace",
                p.display()
            );
        }
    }
    std::fs::create_dir_all(output_dir)
        .with_context(|| format!("create {}", output_dir.display()))?;

    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let target = node.map(NodeId::from);
    let (device, queue, adapter) = pollster::block_on(create_headless(&gpu_options))?;
    let mut engine = RenderEngine::new(device, queue);
    let mut slot = CaptureSlot::default();

    let prepared = engine.prepare(&graph, base_dir, target.as_ref())?;
    if replay {
        engine.replay_before(&prepared, start, 1.0)?;
    }
    for frame in start..end {
        let sample = graph.scene.fps.sample(frame);
        let result = engine.render_prepared(&prepared, sample, 1.0)?;
        let pixels =
            slot.read_rgba8(&engine.device, &engine.queue, &result.texture, result.size)?;
        let out_path = output_dir.join(format!("frame-{frame:06}.png"));
        write_png(&out_path, result.size, &pixels)?;
    }

    println!(
        "Rendered {} frame(s) [{start}, {end}) on `{}` ({}) -> {}",
        end - start,
        adapter.name,
        adapter.device_type,
        output_dir.display()
    );
    Ok(())
}

fn cmd_watch(
    replay: bool,
    scene_path: &Path,
    frame: u64,
    output: &Path,
    node: Option<&str>,
    interval_ms: u64,
    gpu_options: GpuOptions,
) -> Result<()> {
    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let target = node.map(NodeId::from);
    let (device, queue, adapter) = pollster::block_on(create_headless(&gpu_options))?;
    let mut engine = RenderEngine::new(device, queue);
    let mut slot = CaptureSlot::default();

    println!(
        "Watching {} (frame {frame}, adapter `{}`) -> {}",
        scene_path.display(),
        adapter.name,
        output.display()
    );

    let mut last_stamps = FileStamps::new();
    let mut watched_paths = vec![scene_path.to_path_buf(), track_store_path(scene_path)];

    loop {
        let current = collect_stamps(&watched_paths);
        if current != last_stamps {
            last_stamps = current;
            match try_watch_render(
                replay,
                &mut engine,
                &mut slot,
                scene_path,
                base_dir,
                frame,
                output,
                target.as_ref(),
            ) {
                Ok(new_paths) => {
                    watched_paths = new_paths;
                    last_stamps = collect_stamps(&watched_paths);
                    println!("[ok] rendered frame {frame} -> {}", output.display());
                }
                Err(err) => {
                    eprintln!("[error] keeping last valid output: {err:#}");
                }
            }
        }
        std::thread::sleep(Duration::from_millis(interval_ms.max(50)));
    }
}

fn try_watch_render(
    replay: bool,
    engine: &mut RenderEngine,
    slot: &mut CaptureSlot,
    scene_path: &Path,
    base_dir: &Path,
    frame: u64,
    output: &Path,
    target: Option<&NodeId>,
) -> Result<Vec<PathBuf>> {
    let graph = load_graph(scene_path)?;
    let total = graph.scene.fps.frame_count(graph.scene.duration)?;
    let clamped_frame = frame.min(total.saturating_sub(1));
    let sample = graph.scene.fps.sample(clamped_frame);

    let paths = watched_files(scene_path, base_dir, &graph);
    engine.invalidate_assets();
    let prepared = engine.prepare(&graph, base_dir, target)?;
    let result = if replay {
        engine.render_replayed(&prepared, clamped_frame, 1.0)?
    } else {
        engine.render_prepared(&prepared, sample, 1.0)?
    };
    let pixels = slot.read_rgba8(&engine.device, &engine.queue, &result.texture, result.size)?;
    write_png(output, result.size, &pixels)?;
    Ok(paths)
}

fn cmd_export(
    scene_path: &Path,
    output: &Path,
    node: Option<&str>,
    export_options: ExportOptions,
    gpu_options: GpuOptions,
) -> Result<()> {
    let graph = load_graph(scene_path)?;
    let base_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let target = node.map(NodeId::from);

    let (device, queue, adapter) = pollster::block_on(create_headless(&gpu_options))?;
    let mut engine = RenderEngine::new(device, queue);
    let report = export_mp4(
        &mut engine,
        &graph,
        base_dir,
        output,
        target.as_ref(),
        &export_options,
    )?;

    println!(
        "Exported {} frames ({}x{} @ {}fps) via {} on `{}` ({}) -> {}",
        report.frames,
        report.size[0],
        report.size[1],
        report.fps,
        report.encoder,
        adapter.name,
        adapter.device_type,
        output.display()
    );
    println!(
        "Elapsed: {:.2}s ({:.1} fps)",
        report.elapsed_secs, report.effective_fps
    );
    Ok(())
}

const TEMPLATE_WAVE_SHEAF: &str = r#"scene 1280x720 @ 60fps, duration 6s

phase_shift = anim(0.0 -> 3.14159, 0s..6s, ease: smoothstep)

field = shader("shaders/field.wgsl", freq: 14.0, shift: phase_shift)
glow = shader("shaders/bloom.wgsl", src: field, threshold: 0.85, intensity: 0.9)
title = text("f(x, y, t) = sin(k·r − ωt)", size: 40.0, pos: [0.05, 0.05], color: [0.95, 0.98, 1.0, 1.0], opacity: 1.0)
out = composite(field, glow: add, title: over)
"#;

const TEMPLATE_WAVE_WGSL: &str = r#"struct Params {
    time: f32,
    resolution: vec2<f32>,
    // @default(14.0)
    // @range(2.0, 40.0)
    freq: f32,
    // @default(0.0)
    // @range(0.0, 6.283)
    shift: f32,
}

@group(0) @binding(0) var<uniform> params: Params;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let p = (uv - vec2<f32>(0.5)) * vec2<f32>(aspect, 1.0) * 2.0;
    let r1 = length(p - vec2<f32>(-0.35, 0.0));
    let r2 = length(p - vec2<f32>( 0.35, 0.0));
    let w = sin(r1 * params.freq - params.time * 2.5) + sin(r2 * params.freq - params.time * 2.5 + params.shift);
    let pos_col = vec3<f32>(0.22, 0.95, 1.75) * pow(max(w, 0.0), 1.5);
    let neg_col = vec3<f32>(1.20, 0.24, 0.78) * pow(max(-w, 0.0), 1.5);
    return vec4<f32>(vec3<f32>(0.012, 0.016, 0.032) + pos_col + neg_col, 1.0);
}
"#;

const TEMPLATE_BLOOM_WGSL: &str = r#"struct BloomParams {
    resolution: vec2<f32>,
    // @default(0.85)
    // @range(0.0, 2.0)
    threshold: f32,
    // @default(0.9)
    // @range(0.0, 3.0)
    intensity: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: BloomParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<f32>(1.0) / max(params.resolution, vec2<f32>(1.0));
    var sum = vec3<f32>(0.0);
    for (var i = -2; i <= 2; i += 1) {
        for (var j = -2; j <= 2; j += 1) {
            let c = textureSampleLevel(src, samp, clamp(uv + vec2<f32>(f32(i), f32(j)) * texel * 3.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            sum += c * max(lum - params.threshold, 0.0) / max(lum, 1e-4);
        }
    }
    return vec4<f32>((sum / 25.0) * params.intensity, 1.0);
}
"#;

const TEMPLATE_FEEDBACK_SHEAF: &str = r#"scene 1280x720 @ 60fps, duration 6s

prev = feedback(state)
state = shader("shaders/trails.wgsl", prev: prev, decay: 0.94, radius: 0.035)
title = text("Feedback Trail Attractor", size: 38.0, pos: [0.05, 0.05], color: [0.95, 0.98, 1.0, 1.0], opacity: 1.0)
out = composite(state, title: over)
"#;

const TEMPLATE_FEEDBACK_WGSL: &str = r#"struct Params {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.94)
    // @range(0.5, 0.995)
    decay: f32,
    // @default(0.035)
    // @range(0.005, 0.12)
    radius: f32,
}

@group(0) @binding(0) var prev: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: Params;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let old = textureSample(prev, samp, uv).rgb * params.decay;
    let orbit = vec2<f32>(0.5 + 0.28 * cos(params.time * 2.1), 0.5 + 0.28 * sin(params.time * 3.1));
    let d = length((uv - orbit) * vec2<f32>(aspect, 1.0));
    let dot_glow = exp(-pow(d / params.radius, 2.0)) * vec3<f32>(0.35, 1.25, 1.95);
    return vec4<f32>(old + dot_glow, 1.0);
}
"#;
