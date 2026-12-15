# Sheaf

A pass-based WGSL render-graph compositor and mathematical visualization engine in Rust (`wgpu` + `naga`).

<p align="center">
  <img src="docs/previews/hopf_fibration.png" alt="Hopf Fibration — volumetric optical accumulation on pure black with Computer Modern LaTeX equations" width="900">
</p>

## Why Sheaf?

Instead of compiling micro-nodes into generated shaders, every node in a Sheaf graph is a coarse GPU pass—either hand-written WGSL, rasterized Unicode math text, PNG overlays, cross-frame feedback buffers, or linear-HDR composites—wired together by lifetime-aliased `Rgba16Float` textures.

- **Declarative SSA `.sheaf` DSL** — Bidirectional parser and formatter (`sheaf_graph`) with rational `FrameRate`/`Sample` time math and animated `anim(...)` / `keyframes(...)` curves.
- **Zero-Boilerplate Naga Reflection** — `sheaf_engine` parses `.wgsl` files directly via `naga` to inspect bindings, exact uniform byte offsets, and `// @default(...)` / `// @range(...)` comment metadata.
- **Lifetime-Aliased `Rgba16Float` Pool** — 3-color DFS validation (`compile`) prunes dead passes, verifies texture wires and cross-frame feedback edges, and aliases GPU render targets across non-overlapping `last_use_pass` lifetimes.
- **Native Zero-Copy Studio (`sheaf-studio`)** — Built on `anomalyco/rune`, sharing Rune's `wgpu::Device`/`Queue` directly with `RenderEngine` for interactive pass-isolation (`--node`), live Naga uniform stepping, `.sheaf` hot-reload, and sidecar `.layout` persistence.
- **Fast Hardware Video Export (`sheaf-cli`)** — Streams ACES-tonemapped `Rgba8UnormSrgb` frames directly over a bounded pipe to FFmpeg (`h264_nvenc` or `libx264`).

## Workspace Structure

Dependencies flow strictly downward (see [ARCHITECTURE.md](ARCHITECTURE.md) for the full design):

- `crates/sheaf-graph` — Pure CPU core: rational time math, animated parameters, IR, cycle/dead-node/lifetime compiler, and `.sheaf` parser/formatter.
- `crates/sheaf-engine` — Headless `wgpu` + `naga` execution engine, texture pool allocator, Unicode math rasterizer (`fontdue`), and MP4 streamer.
- `crates/sheaf-cli` — Developer CLI (`init`, `validate`, `fmt`, `inspect`, `render-frame`, `render-range`, `watch`, `export`, `adapters`).
- `crates/sheaf-studio` — Native Rune GPU compositor app and headless `--snap` renderer.

## Quick Start

Inside the Nix dev shell (or a local Rust toolchain with Vulkan + `ffmpeg`):

```bash
nix develop

# Validate a scene graph, reflected WGSL bindings, wires, and glyphs
cargo run -p sheaf-cli -- validate examples/hopf_fibration/hopf.sheaf

# Render a still frame to PNG
cargo run -p sheaf-cli -- render-frame examples/hopf_fibration/hopf.sheaf \
  --frame 0 --output out/hopf_0.png

# Export 1080p60 MP4 (supports --encoder nvenc or libx264)
cargo run -p sheaf-cli -- export examples/hopf_fibration/hopf.sheaf \
  --encoder nvenc --quality 14 --output out/hopf_fibration.mp4

# Launch the interactive Rune studio
cargo run -p sheaf-studio -- examples/wave_interference/wave.sheaf
```

Or scaffold a new project:

```bash
cargo run -p sheaf-cli -- init my_visual --template wave
cargo run -p sheaf-cli -- watch my_visual/scene.sheaf --output out/preview.png
```

## Examples & Studio Showcase

| Preview | Scene | Highlights |
| :--- | :--- | :--- |
| ![Sheaf Studio](docs/previews/sheaf_studio.png) | [`examples/wave_interference/`](examples/wave_interference/wave.sheaf) | Zero-copy Rune viewport isolating `field` with live Naga uniform sliders (`--node field`) |
| ![Algebraic Topology](docs/previews/algebraic_topology.png) | [`examples/algebraic_topology/`](examples/algebraic_topology/homology.sheaf) | 17-pass differential/algebraic topology explainer (`S¹ → T²` cup product & homology) |
| ![Hopf Fibration](docs/previews/hopf_fibration.png) | [`examples/hopf_fibration/`](examples/hopf_fibration/hopf.sheaf) | 4× RGSS cone-traced volumetric Hopf bundle (`68` linked fibers) + `pdflatex` equations |

## Assets & License Notes

Bundled Unicode math text rendering uses `assets/DejaVuSans.ttf`; see [`assets/DejaVuSans-LICENSE.txt`](assets/DejaVuSans-LICENSE.txt) for its license terms.
