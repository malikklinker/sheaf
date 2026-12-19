//! Native Rune visual compositor entry point for `sheaf-studio`.
//!
//! Launches an interactive GPU-accelerated window by default, or renders a
//! complete studio screenshot (UI chrome + zero-copy `sheaf-engine` viewport)
//! headlessly when `--snap <path.png>` is supplied.

const FONTS: &[&[u8]] = &[
    include_bytes!("../../../assets/plex/IBMPlexSans.ttf"),
    include_bytes!("../../../assets/plex/IBMPlexMono-Regular.ttf"),
];
const FAMILIES: (&str, &str) = ("IBM Plex Sans", "IBM Plex Mono");

mod audio_rt;
mod compositor;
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
use state::StudioState;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "sheaf-studio",
    about = "Native Rune visual compositor for Sheaf"
)]
struct Args {
    /// Path to a `.sheaf` pipeline file.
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
    /// Bottom studio drawer (`collapsed`, `graph`, `dopesheet`, `curve`).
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
    s.sync_audio_playback();
    advanced || reloaded || live_audio
}

fn on_key(s: &mut StudioState, ev: &KeyEvent, _: &mut Tx) -> bool {
    match &ev.key {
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
    let state = StudioState::load(
        args.scene,
        args.frame,
        args.node.map(NodeId),
        Some(&args.theme),
        args.drawer.as_deref(),
        args.scale,
    )
    .context("load scene into sheaf-studio")?;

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
