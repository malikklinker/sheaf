# Sheaf

A pass-based WGSL render-graph compositor and mathematical visualization engine in Rust (`wgpu` + `naga`), with a native Obsidian-styled compositor UI (`sheaf-studio`) and one-way Python procedural scripting (`python/sheaf.py`).

<p align="center">
  <img src="docs/previews/kerr_singularity.png" alt="Kerr Singularity — 4x RGSS curved null-geodesic accretion disk with cascaded HDR bloom and Panavision anamorphic streaks" width="900">
</p>

## Why Sheaf?

Instead of compiling micro-nodes into generated shaders, every node in a Sheaf graph is a coarse GPU pass—hand-written WGSL, rasterized Unicode math text, PNG overlays, cross-frame feedback buffers, timeline/stateful `Switch` branches, or linear-HDR composites—wired together by lifetime-aliased `Rgba16Float` textures.

- **Two-Domain Animation System (`sheaf-graph`)** — Blender-style monotonic 2D cubic Bézier `FCurve`s (with Fritsch–Carlson `Auto`, `Vector`, `Aligned`, `Free`, `EaseIn`/`Out`/`InOut` handles and `Bezier`/`Linear`/`Hold` interpolation) alongside dense `SampledTrack` LUTs from Python solvers.
- **One-Way Python Scripting + `.tracks.json` Sidecars ([`python/sheaf.py`](python/sheaf.py))** — Author RK4 ODE integrators, parametric curves, and graph-level conditionals (`scene.py -> IR`), while GUI curve edits persist cleanly in `<scene>.tracks.json` without rewriting source code.
- **Zero-Boilerplate Naga Reflection** — `sheaf-engine` parses `.wgsl` files directly via `naga` to inspect bindings, exact uniform byte offsets, and `// @default(...)` / `// @range(...)` metadata.
- **Lifetime-Aliased `Rgba16Float` Pool** — 3-color DFS validation (`compile`) prunes dead passes, checks cross-frame feedback and `Switch` branch lifetimes, and aliases GPU render targets across non-overlapping `last_use_pass` ranges.
- **Native Zero-Copy Studio (`sheaf-studio`)** — Built on `anomalyco/rune` in the Obsidian aesthetic, sharing Rune's `wgpu::Device`/`Queue` directly with `RenderEngine` for pass isolation (`--node`), live Naga uniform keyframing (`◆`), collapsible Dopesheet, GPU `Shape` F-Curve Graph Editor, undo/redo, and `Timeline`/`Stateful` mode switching.
- **Fast CLI & Video Export (`sheaf-cli`)** — Validates graphs on CPU, inspects animated signals (`signals`, `sample`), renders stills/sequences, hot-watches edits, and streams ACES-tonemapped `Rgba8UnormSrgb` frames directly over a bounded pipe to FFmpeg (`h264_nvenc` or `libx264`).

## Workspace Structure

Dependencies flow strictly downward (see [ARCHITECTURE.md](ARCHITECTURE.md) for the full design):

- `crates/sheaf-graph` — Pure CPU core: rational `FrameRate`/`Sample` time math, `FCurve` / `SampledTrack` tracks, IR (`ExecutionMode`, `NodeKind::Switch`), cycle/dead-node/lifetime compiler, and bidirectional `.sheaf` parser/formatter.
- `crates/sheaf-engine` — Headless `wgpu` + `naga` execution engine, texture pool allocator, unified `.sheaf`/`.json`/`.py` + `.tracks.json` loader, `fontdue` Unicode math rasterizer, and MP4 streamer.
- `crates/sheaf-cli` — Developer & agent CLI (`init`, `validate`, `fmt`, `inspect`, `signals`, `sample`, `render-frame`, `render-range`, `watch`, `export`, `adapters`).
- `crates/sheaf-studio` — Native Rune GPU compositor workstation with Dopesheet, GPU F-Curve Graph Editor, theme syncing, and headless `--snap` renderer.
- `python/sheaf.py` — Stdlib-only Python SDK compiling procedural scenes & ODE tracks directly to Sheaf IR.

## Quick Start

Inside the Nix dev shell (or a local Rust toolchain with Vulkan + `ffmpeg`):

```bash
nix develop

# Validate a scene graph (.sheaf, .json, or .py), WGSL bindings, wires, and glyphs
cargo run -p sheaf-cli -- validate examples/kerr_singularity/scene.py

# Inspect & sparkline-sample animation tracks on CPU
cargo run -p sheaf-cli -- signals examples/kerr_singularity/scene.py
cargo run -p sheaf-cli -- sample examples/kerr_singularity/scene.py flare_pulse

# Render a still frame to PNG on GPU
cargo run -p sheaf-cli -- render-frame examples/kerr_singularity/scene.py \
  --frame 210 --output out/kerr_210.png

# Export 1080p60 MP4 (supports --encoder nvenc or libx264)
cargo run -p sheaf-cli -- export examples/kerr_singularity/scene.py \
  --encoder nvenc --quality 14 --output out/kerr_singularity.mp4

# Launch the interactive Obsidian Rune studio (F-Curve editor open)
cargo run -p sheaf-studio -- examples/kerr_singularity/scene.py --drawer curve
```

Or scaffold a new `.sheaf` project:

```bash
cargo run -p sheaf-cli -- init my_visual --template wave
cargo run -p sheaf-cli -- watch my_visual/scene.sheaf --output out/preview.png
```

## Examples & Studio Showcase

| Preview | Scene | Highlights |
| :--- | :--- | :--- |
| ![Kerr Singularity](docs/previews/kerr_singularity.png) | [`examples/kerr_singularity/`](examples/kerr_singularity/scene.py) | 9-pass 4× RGSS curved null-geodesic black hole, RK4 coronal flare LUT, cascaded bloom & Panavision anamorphic streaks |
| ![Sheaf Studio](docs/previews/sheaf_studio.png) | [`sheaf-studio`](crates/sheaf-studio/src/ui.rs) | Obsidian workstation UI isolating `kerr` with live Naga uniform sliders, vector keyframe diamonds, and GPU F-Curve Editor |
| ![Hopf Fibration](docs/previews/hopf_fibration.png) | [`examples/hopf_fibration/`](examples/hopf_fibration/hopf.sheaf) | 4× RGSS cone-traced volumetric Hopf bundle (`68` linked fibers) + `pdflatex` equations |
| ![Algebraic Topology](docs/previews/algebraic_topology.png) | [`examples/algebraic_topology/`](examples/algebraic_topology/homology.sheaf) | 17-pass differential/algebraic topology explainer (`S¹ → T²` cup product & homology) |

Also check [`examples/procedural_switch/`](examples/procedural_switch/scene.py) for a Python-scripted `NodeKind::Switch` + RK4 damped pendulum demo and [`examples/wave_interference/`](examples/wave_interference/wave.sheaf) for a compact `.sheaf` DSL pipeline.

## Assets & License Notes

Bundled Unicode math text rendering uses `assets/DejaVuSans.ttf`; see [`assets/DejaVuSans-LICENSE.txt`](assets/DejaVuSans-LICENSE.txt) for its license terms.
