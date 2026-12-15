# Sheaf Architecture

**Sheaf** is a pass-based WGSL render-graph compositor for mathematical and scientific visuals. Instead of compiling micro-nodes into generated shaders, every node in a Sheaf graph is a coarse GPU pass (typically a hand-written `.wgsl` file or a built-in composite pass) wired together by linear HDR `Rgba16Float` textures.

## 1. Four-Crate Workspace DAG

Dependencies strictly flow downward:

```text
          ┌──────────────┐       ┌──────────────┐
          │  sheaf-cli   │       │ sheaf-studio │  ◀── Binaries (CLI runner vs. Rune UI)
          └──────┬───────┘       └──────┬───────┘
                 │                      │
                 ▼                      ▼
          ┌─────────────────────────────────────┐
          │            sheaf-engine             │  ◀── wgpu + Naga reflection + texture pool
          └──────────────────┬──────────────────┘
                             │
                             ▼
          ┌─────────────────────────────────────┐
          │             sheaf-graph             │  ◀── Pure CPU IR, DSL, time, validation
          └─────────────────────────────────────┘
```

- **`sheaf-graph`**: Zero GPU or UI dependencies (`serde`, `thiserror` only). Owns rational `FrameRate`/`Sample` time math, typed animated parameters (`ParamExpr`), the graph `IR`, 3-color DFS cycle detection + dead-node pruning + `last_use_pass` lifetime analysis, and the bidirectional `.sheaf` SSA DSL parser/formatter.
- **`sheaf-engine`**: Headless `wgpu` + `naga` execution engine. Knows nothing about the UI. `RenderEngine` accepts a `wgpu::Device` and `wgpu::Queue` via dependency injection so `sheaf-cli` can pass a headless device and `sheaf-studio` can share Rune's GPU device for zero-copy viewports.
- **`sheaf-cli`**: Headless validation (`validate`), canonical formatting (`fmt`), inspection (`inspect`), project scaffolding (`init`), single/batch rendering (`render-frame`, `render-range`), file-watching (`watch`), hardware MP4 export (`export`), and GPU enumeration (`adapters`).
- **`sheaf-studio`**: Native GPU compositor UI built on `anomalyco/rune`, sharing Rune's `wgpu::Device`/`Queue` via `Compositor` + `El::effect` for zero-copy viewports, live Naga-reflected parameter editing, upstream pass isolation, and sidecar `.layout` persistence.

## 2. Pass-Based Render-Graph Lifecycle

1. **Parse (`.sheaf` -> `Graph`)** — `sheaf_graph::dsl::parse_str` lexes and parses the SSA `.sheaf` pipeline into `SceneConfig`, typed `Node` definitions (`Shader`, `Composite`, `Text`, `Overlay`, `Feedback`), and animated `ParamExpr` expressions.
2. **Validate & Plan (`Graph` -> `CompiledGraph`)** — `sheaf_graph::validate::compile` checks scene invariants and wire targets, walks upstream from the target node (`graph.output` or an inspected intermediate node) via 3-color DFS to detect cycles and prune unreachable nodes, and computes `last_use_pass` for each pass.
3. **Reflect (`.wgsl` -> `ReflectedShader`)** — `sheaf_engine::reflect::reflect_wgsl` parses and validates WGSL with `naga`, extracting `@group`/`@binding` textures, samplers, and uniform structs (including exact WGSL byte offsets, struct `span`, and `// @default(...)` / `// @range(...)` comment metadata).
4. **Execute (`CompiledGraph` -> `Rgba16Float` Pool -> `Rgba8UnormSrgb`)** — `sheaf_engine::executor::RenderEngine::render_frame` runs passes in topological order on one `wgpu::CommandEncoder`:
   - Acquires an `Rgba16Float` target from `TexturePool` (aliasing textures across passes whose `last_use_pass` has expired).
   - Evaluates animated parameters at the exact rational `Sample` timestamp and packs uniform bytes directly into the reflected byte offsets.
   - Prepends a fullscreen-triangle vertex shader (`vs_fullscreen`) automatically for fragment-only shaders.
   - Releases each upstream texture handle back to `TexturePool` immediately after its `last_use_pass`.
   - Applies ACES filmic tonemapping to the final inspected/output texture into `Rgba8UnormSrgb`.
