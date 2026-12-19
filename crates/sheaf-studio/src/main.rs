//! Native Rune visual compositor entry point for `sheaf-studio`.
//!
//! Launches an interactive GPU-accelerated window by default, or renders a
//! complete studio screenshot (UI chrome + zero-copy `sheaf-engine` viewport)
//! headlessly when `--snap <path.png>` is supplied.

const FONTS: &[&[u8]] = &[include_bytes!("../../../assets/dm-sans/DMSans.ttf")];
// Both Rune font slots use proportional text, including numeric readouts.
const FAMILIES: (&str, &str) = ("DM Sans", "DM Sans");

mod audio_rt;
mod compositor;
mod live;
mod state;
mod theme;
mod ui;

use anyhow::{Context, Result};
use clap::Parser;
use compositor::SheafCompositor;
use rune::compose::Frame;
use rune::render::{Gpu, OFFSCREEN_FORMAT, Offscreen, Renderer};
use rune::{App, AppSpec, Compositor, Env, Key, KeyEvent, Runtime, Tx};
use sheaf_engine::write_png;
use sheaf_graph::NodeId;
use state::{AnimDrawerMode, StudioState};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "sheaf-studio",
    about = "Native Rune visual compositor for Sheaf"
)]
struct Args {
    /// Scene file (.sheaf, .py, .json).
    #[arg(default_value = "examples/wave_interference/wave.sheaf")]
    scene: PathBuf,
    /// Initial frame to display.
    #[arg(long)]
    frame: Option<u64>,
    /// Intermediate node ID to inspect in the viewport.
    #[arg(long)]
    node: Option<String>,
    /// Render one complete GUI frame headlessly to a PNG file and exit.
    #[arg(long)]
    snap: Option<PathBuf>,
    /// Window or snapshot width in logical points.
    #[arg(long, default_value_t = 1280)]
    width: u32,
    /// Window or snapshot height in logical points.
    #[arg(long, default_value_t = 800)]
    height: u32,
    /// Studio palette preset (`oled`, `desktop`, `ink`, `mono`, `void-amethyst`, `sakura`, `glacier`, `violet`, `crimson`, `emerald`).
    #[arg(long, default_value = "oled")]
    theme: String,
    /// Focus the signal generated at this one-based line of the Python scene.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    source_line: Option<u32>,
    /// Bottom studio drawer (`collapsed`, `graph`, `signals`, `dopesheet`, `curve`).
    #[arg(long)]
    drawer: Option<String>,
    /// Preview resolution scale factor (`0.25..=1.0`, e.g. `0.5` for half-res preview).
    #[arg(long)]
    scale: Option<f32>,
}

fn on_poll(s: &mut StudioState, dt: f64, _: &mut Tx) -> bool {
    let advanced = s.advance(dt);
    let reloaded = s.check_hot_reload();
    let live_audio = s.poll_live_audio();
    let signals = s.poll_signals(dt).unwrap_or_else(|err| {
        s.live.status = err.to_string();
        true
    });
    if signals {
        s.scene_revision = s.scene_revision.wrapping_add(1);
    }
    s.sync_audio_playback();
    advanced || reloaded || live_audio || signals
}

fn focus_source_line(s: &mut StudioState, line: u32) -> Result<()> {
    let program = s
        .graph
        .signals
        .as_ref()
        .context("scene has no signal program")?;
    let index = program
        .instruction_at_line(line)
        .with_context(|| format!("no signal generated at line {line}"))?;
    s.signal_focus = Some(index);
    s.signal_socket = None;
    s.drawer_mode = AnimDrawerMode::Signals;
    s.selected_track = program
        .outputs
        .iter()
        .find(|&(_, &i)| i == index)
        .map(|(id, _)| id.clone());
    s.selected_key = None;
    Ok(())
}

fn open_signal_source(s: &StudioState) -> Result<String> {
    let program = s
        .graph
        .signals
        .as_ref()
        .context("scene has no signal program")?;
    let index = s
        .signal_focus
        .filter(|&i| i < program.ops.len())
        .or_else(|| {
            s.selected_track
                .as_ref()
                .and_then(|t| program.outputs.get(t).copied())
        })
        .or_else(|| program.outputs.values().next().copied())
        .context("select a signal first")?;
    let line = program
        .source_line(index)
        .context("signal has no Python source line")?;
    // The IR can supply line numbers only. The scene and editor are chosen by
    // the user, and passed as literal arguments without shell interpretation.
    let path = s.scene_path.canonicalize()?;
    anyhow::ensure!(
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("py")),
        "open the original Python scene to navigate to source"
    );
    let source = std::fs::read_to_string(&path)?;
    let text = source
        .lines()
        .nth(line as usize - 1)
        .context("source line no longer exists")?;
    let preview = format!("{}:{line}   {}", path.display(), text.trim());
    let editor = std::env::var_os("SHEAF_EDITOR").unwrap_or_else(|| "code".into());
    let mut target = path.into_os_string();
    target.push(format!(":{line}"));
    let mut child = std::process::Command::new(editor)
        .arg("--goto")
        .arg(target)
        .spawn()
        .with_context(|| format!("{preview}  •  Set SHEAF_EDITOR to a --goto compatible editor"))?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(preview)
}

fn on_key(s: &mut StudioState, ev: &KeyEvent, _: &mut Tx) -> bool {
    match &ev.key {
        Key::Function(4) if !ev.mods.alt && !ev.mods.cmd => {
            let message = open_signal_source(s).unwrap_or_else(|err| err.to_string());
            if s.live.has_take() {
                // Keep the capture indicator visible until the take is saved.
                eprintln!("{message}");
            } else {
                s.live.status = message;
            }
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("c") && !ev.mods.ctrl => {
            if let Err(err) = s.toggle_capture() {
                s.live.status = err.to_string();
            }
            true
        }
        Key::Text(t) if t == " " => {
            s.playing = !s.playing;
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("f") && !ev.mods.ctrl => {
            s.focus_mode = !s.focus_mode;
            true
        }
        Key::Left => {
            s.step_frame(if ev.mods.shift { -30 } else { -1 });
            true
        }
        Key::Right => {
            s.step_frame(if ev.mods.shift { 30 } else { 1 });
            true
        }
        Key::Home => {
            s.playing = false;
            s.set_frame(0);
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("z") && ev.mods.ctrl => {
            if ev.mods.shift {
                s.redo()
            } else {
                s.undo()
            }
        }
        Key::Text(t) if t.eq_ignore_ascii_case("y") && ev.mods.ctrl => s.redo(),
        Key::Delete | Key::Backspace => s.delete_selected_key(),
        Key::Text(t) if t.eq_ignore_ascii_case("k") => s.add_key_at_playhead(),
        Key::Tab => {
            s.drawer_mode = s.drawer_mode.next();
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("h") => {
            s.toggle_preview_scale();
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("r") => {
            if ev.mods.shift {
                s.discard_and_reload();
            } else {
                s.reload_from_disk();
            }
            true
        }
        Key::Text(t) if t.eq_ignore_ascii_case("s") => {
            if ev.mods.shift {
                s.save_copy();
            } else {
                s.save_scene();
            }
            true
        }
        _ => false,
    }
}

fn render_headless_snap(
    state: StudioState,
    snap_path: &Path,
    width: u32,
    height: u32,
) -> Result<()> {
    let gpu = Gpu::try_with_features(Gpu::instance(), None, wgpu::Features::empty())
        .map_err(|err| anyhow::anyhow!("create Rune headless GPU: {err}"))?;
    let mut rt = Runtime::new(
        state,
        ui::view,
        (width as f32, height as f32),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    for &font in FONTS {
        rt.add_static_font(font);
    }
    rt.set_font_families(FAMILIES.0, FAMILIES.1);
    let mut ui_renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    ui_renderer.attach_text(&mut rt.text.atlas);
    let offscreen = Offscreen::new(&gpu.device, width, height);
    let mut compositor = SheafCompositor::new();

    // Run two frames: first warms layout and renders the GPU scene + UI; second settles layout and reflects updated telemetry.
    for pass in 0..2 {
        rt.frame(0.0);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut frame = Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &offscreen.view,
            format: OFFSCREEN_FORMAT,
            size: (offscreen.width, offscreen.height),
            dt: 0.0,
            update_ms: 0.0,
            rt: &mut rt,
            ui: &mut ui_renderer,
        };
        compositor.render(&mut frame);
        offscreen.copy(&mut encoder);
        ui_renderer.submit(&gpu.queue, encoder);
        if pass == 0 {
            rt.settle_all();
        }
    }

    let pixels = offscreen.read(&gpu.device);
    write_png(snap_path, [width, height], &pixels)?;
    println!(
        "Snapped {}x{} studio frame (frame {}, {} passes, pool alloc={}) -> {}",
        width,
        height,
        rt.state.frame,
        rt.state.last_pass_count,
        rt.state.last_pool_stats.allocated,
        snap_path.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut state = StudioState::load(
        args.scene,
        args.frame,
        args.node.map(NodeId),
        Some(&args.theme),
        args.drawer.as_deref(),
        args.scale,
    )
    .context("load scene into sheaf-studio")?;

    if let Some(line) = args.source_line {
        focus_source_line(&mut state, line)?;
    }
    if let Some(snap_path) = args.snap {
        return render_headless_snap(state, &snap_path, args.width, args.height);
    }

    let mut spec = AppSpec::without_init(
        "Sheaf Studio",
        (args.width as f32, args.height as f32),
        ui::view,
    );
    spec.fonts = FONTS;
    spec.families = FAMILIES;
    spec.poll = Some(on_poll);
    spec.on_key = Some(on_key);
    App::new(spec)
        .with_state(state)
        .compositor(SheafCompositor::new())
        .run();
    Ok(())
}
