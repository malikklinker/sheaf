# Sheaf

A pass-based WGSL render-graph compositor and mathematical visualization engine in Rust (`wgpu` + `naga`), with a native compositor UI (`sheaf-studio`), synchronized audio/FFT pipelines, cached Typst mathematics, and one-way Python procedural scripting (`python/sheaf.py`).

<p align="center">
  <img src="docs/previews/harmonic_explainer.png" alt="Harmonic Geometry Explainer — Audio-reactive FFT waves, Helmholtz eigenmodes, and RK4 Duffing Hamiltonian phase space with Typst equations" width="900">
</p>

## Why Sheaf?

Instead of compiling micro-nodes into generated shaders, every node in a Sheaf graph is a coarse GPU pass—hand-written WGSL, cached `typst` math typeset layers, kinetic Unicode text (`fontdue`), PNG overlays, cross-frame `Feedback` buffers, timeline/stateful `Switch` branches, or linear-HDR composites—wired together by lifetime-aliased `Rgba16Float` textures.

- **Two-Domain Animation System (`sheaf-graph`)** — Blender-style monotonic 2D cubic Bézier `FCurve`s (with Fritsch–Carlson `Auto`, `Vector`, `Aligned`, `Free`, `EaseIn`/`Out`/`InOut` handles and `Bezier`/`Linear`/`Hold` interpolation) alongside dense `SampledTrack` LUTs from Python ODE solvers and audio FFT analysis.
- **Audio & Live FFT Pipeline (`sheaf-engine`, `sheaf-studio`)** — Attach stereo audio clips for synchronized studio playback (`rune::AudioOutput`), extract deterministic FFT band/RMS/onset tracks (`audio_band`, `audio_rms`, `audio_onsets`), sample the built-in `256×2` `Rgba16Float` `audio_fft` texture directly inside WGSL shaders, mux AAC audio into exported MP4s, or toggle `Stateful` live input (`Mic` + OS device cycling via `rune::list_audio_input_devices`).
- **Cached Typst Math & Kinetic Native Text** — Author crisp Typst equations (`scene.typst`) cached by `blake3` hash with feathered wipe reveals, alongside fast per-frame `fontdue` Unicode HUD templates (`{time}`, `{frame}`, `{track:.2}`) for real-time telemetry and VJ performance.
- **One-Way Python Scripting + `.tracks.json` Sidecars ([`python/sheaf.py`](python/sheaf.py))** — Author RK4 ODE integrators, audio feature extractors, parametric curves, and graph-level conditionals (`scene.py -> IR`), while GUI edits persist cleanly in `<scene>.tracks.json` and `<scene>.layout`.
- **Zero-Boilerplate Naga Reflection & Lifetime-Aliased `Rgba16Float` Pool** — `sheaf-engine` parses `.wgsl` files via `naga` for uniform byte offsets and `// @default(...)` / `// @range(...)` metadata; 3-color DFS `validate::compile` prunes dead passes, validates cross-frame `Feedback` + `Switch` lifetimes, and aliases transient GPU textures across non-overlapping `last_use_pass` ranges.
- **Native Zero-Copy Studio (`sheaf-studio`)** — Built on `anomalyco/rune`, sharing Rune's `wgpu::Device`/`Queue` directly with `RenderEngine` for intermediate pass inspection (`--node`), interactive `Graph` DAG wire view (`--drawer graph` with active `Switch` highlighting & `Feedback` loops), `1×`/`½×` half-res preview scrubbing (`H` / `--scale 0.5`), Dopesheet with audio waveform peaks, GPU `Shape` F-Curve Editor, unified Shader/Typst/Text/Composite keyframing (`◆`), and undo/redo.
- **Fast CLI & Video Export (`sheaf-cli`)** — Validates graphs on CPU, inspects animated signals (`signals`, `sample`, `audio-analyze`), renders stills/sequences, hot-watches edits, and streams ACES-tonemapped frames to FFmpeg (`h264_nvenc` or `libx264`, with automatic AAC mixdown).

## Workspace Structure

Dependencies flow strictly downward (see [ARCHITECTURE.md](ARCHITECTURE.md) for the full design):

- `crates/sheaf-graph` — Pure CPU core: rational `FrameRate`/`Sample` time math, `FCurve` / `SampledTrack` tracks, IR (`ExecutionMode`, `NodeKind::Switch`, `NodeKind::Typst`, `AudioClip`), cycle/dead-node/lifetime compiler, and bidirectional `.sheaf` parser/formatter.
- `crates/sheaf-engine` — Headless `wgpu` + `naga` execution engine, texture pool allocator, audio mixer & radix-2 FFT analyzer, `fontdue` Unicode kinetic text + cached `typst` rasterizer, and MP4 + AAC streamer.
- `crates/sheaf-cli` — Developer & agent CLI (`init`, `validate`, `fmt`, `inspect`, `signals`, `sample`, `audio-analyze`, `render-frame`, `render-range`, `watch`, `export`, `adapters`).
- `crates/sheaf-studio` — Native Rune GPU compositor workstation with Pass Graph drawer, half-res preview (`1×`/`½×`), Dopesheet + waveform lane, GPU F-Curve Editor, live Mic device selector, and headless `--snap` renderer.
- `python/sheaf.py` — Stdlib-only Python SDK compiling procedural scenes, audio feature tracks, & ODE solvers directly to Sheaf IR.

## Quick Start

Inside the Nix dev shell (or a local Rust toolchain with Vulkan, `typst`, and `ffmpeg`):

```bash
nix develop

# Validate a multi-act explainer graph (WGSL bindings, Switch/Feedback, Typst math, audio)
cargo run -p sheaf-cli -- validate examples/harmonic_explainer/scene.py

# Inspect & sparkline-sample animation/ODE/FFT tracks on CPU
cargo run -p sheaf-cli -- signals examples/harmonic_explainer/scene.py
cargo run -p sheaf-cli -- sample examples/harmonic_explainer/scene.py osc_q

# Render a still frame to PNG on GPU
cargo run -p sheaf-cli -- render-frame examples/kerr_singularity/scene.py \
  --frame 210 --output out/kerr_210.png

# Export synchronized 720p60 MP4 with AAC soundtrack (supports --encoder nvenc or libx264)
cargo run -p sheaf-cli -- export examples/harmonic_explainer/scene.py \
  --encoder nvenc --quality 16 --output out/harmonic_explainer.mp4

# Launch Sheaf Studio with interactive Pass Graph & optional half-res preview (`H`)
cargo run -p sheaf-studio -- examples/harmonic_explainer/scene.py --drawer graph
cargo run -p sheaf-studio -- examples/kerr_singularity/scene.py --drawer graph --scale 0.5
```

Or scaffold a new `.sheaf` project:

```bash
cargo run -p sheaf-cli -- init my_visual --template wave
cargo run -p sheaf-cli -- watch my_visual/scene.sheaf --output out/preview.png
```

## Rendering feedback scenes

A fresh render starts with the feedback initializer or transparent black. For a still or partial export that matches sequential playback, add `--replay` to `render-frame`, `render-range`, or `export`. Sheaf renders frames from zero up to the requested start and discards their output. This can take time on long scenes. Scenes without reachable feedback skip the warm-up.

```bash
cargo run -p sheaf-cli -- render-frame examples/harmonic_explainer/scene.py \
  --frame 120 --replay --output out/frame-120.png
```

Studio scrubbing resets feedback on nonsequential jumps. Replay uses the scene timeline and cannot reconstruct past microphone input or interactive overrides.

## Studio edits and reloads

- **S** saves the scene. Python and JSON files keep their original contents. The adjacent `.tracks.json` stores tracks, changed nodes and execution mode overrides.
- **R** reloads a clean document. Shader, image, font and audio changes refresh assets while keeping edits and undo history.
- If the source or sidecar changes externally while the document is dirty, Studio blocks saving over it. **Shift+S** writes a standalone `<scene>.local.json` beside the scene, preserving relative asset paths. Move an existing copy first. **Shift+R** discards local edits and reloads from disk.
- If the source changes an overridden node, the loader reports a conflict. Back up the sidecar and reconcile the affected `node_overrides` entry. Removing just that entry accepts the source version of that node.

## Trefoil knot

[Open the portrait example](examples/trefoil/README.md) to explore a 12-second 3D knot, a Typst plate and a two-against-three score. Studio defaults to **OLED**, with black panels and pale cyan highlights. Use `--theme desktop` to follow the desktop palette or `--theme ink` for the earlier amber theme. Press **F** to focus on the canvas.

![Trefoil knot in Studio](docs/previews/trefoil-studio.png)

## Examples & Studio Showcase

| Preview | Scene | Highlights |
| :--- | :--- | :--- |
| ![Harmonic Explainer](docs/previews/harmonic_explainer.png) | [`examples/harmonic_explainer/`](examples/harmonic_explainer/scene.py) | 14-pass 3-act synthesis: FFT audio waves, Helmholtz Chladni eigenmodes, RK4 Moon–Holmes Duffing phase space, `Switch`, `Feedback` trails, `Typst`, kinetic HUD, & muxed AAC MP4 |
| ![Sonic Typst](docs/previews/sonic_typst.png) | [`examples/sonic_typst/`](examples/sonic_typst/scene.py) | 8-pass audio-reactive spectral ring (`audio_fft`), glowing Typst Plancherel theorem before bloom, and live HUD metrics |
| ![Sheaf Studio](docs/previews/sheaf_studio.png) | [`sheaf-studio`](crates/sheaf-studio/src/ui.rs) | Obsidian workstation showing 14-pass interactive DAG wires (`Switch` active vs pruned + `Feedback` return arc), Inspector keyframing across `Composite`/`Typst`, and live viewport |
| ![Kerr Singularity](docs/previews/kerr_singularity.png) | [`examples/kerr_singularity/`](examples/kerr_singularity/scene.py) | 9-pass 4× RGSS curved null-geodesic black hole, RK4 coronal flare LUT, cascaded bloom & Panavision anamorphic streaks |
| ![Hopf Fibration](docs/previews/hopf_fibration.png) | [`examples/hopf_fibration/`](examples/hopf_fibration/hopf.sheaf) | 4× RGSS cone-traced volumetric Hopf bundle (`68` linked fibers) + `pdflatex` equations |
| ![Algebraic Topology](docs/previews/algebraic_topology.png) | [`examples/algebraic_topology/`](examples/algebraic_topology/homology.sheaf) | 17-pass differential/algebraic topology explainer (`S¹ → T²` cup product & homology) |

Also check [`examples/procedural_switch/`](examples/procedural_switch/scene.py) for a compact Python `NodeKind::Switch` + RK4 damped pendulum demo and [`examples/wave_interference/`](examples/wave_interference/wave.sheaf) for a standalone `.sheaf` DSL pipeline.

## Assets & License Notes

Bundled Unicode math text rendering uses `assets/DejaVuSans.ttf`; see [`assets/DejaVuSans-LICENSE.txt`](assets/DejaVuSans-LICENSE.txt) for its license terms.

Studio bundles IBM Plex Sans and IBM Plex Mono under the [SIL Open Font License](assets/plex/OFL.txt). The interface fonts do not affect rendered scenes.
