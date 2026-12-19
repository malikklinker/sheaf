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

## 2. Scene and render lifecycle

1. **Load a document.** The engine loader accepts the DSL, JSON, or Python output. The Python SDK emits `schema_version: 1`. The loader accepts legacy unversioned JSON as v1 and rejects unknown versions. Studio retains the source node definitions separately from the edited graph. Generated scenes use optional `node_overrides` and `mode_override` fields in the existing track sidecar.
2. **Compile the schedule.** `sheaf_graph::compile` validates references, cycles and tracks across the graph. It traverses same-frame dependencies from the requested target, then schedules each reachable feedback producer as another root. Temporal edges may form loops. `CompiledGraph::target_pass` identifies the image to present even when feedback producers execute later.
3. **Prepare the device.** `RenderEngine::prepare` reads WGSL, resolves cached GPU pipelines, checks Naga bindings and records feedback sources. A `PreparedGraph` borrows the scene and asset directory. Studio uses `into_owned()` to keep a snapshot across redraws. PNG ranges and video exports borrow the input for the whole job.
4. **Evaluate one sample.** `render_prepared` walks the schedule backward from the target and feedback sources. Each active switch selects one dependency from its timeline value or live override. Shared dependencies run once. Feedback producers keep advancing when hidden. The static schedule includes every branch for validation and conservative texture lifetimes.
5. **Encode and present.** Active passes write linear HDR textures. Even skipped passes retire textures at their scheduled last use. The renderer retains the presentation target and feedback sources, copies history for the next frame, then tonemaps the target to sRGB. `replay_before` can rebuild history before an offline range.

## 3. Studio invalidation

| Event | Effect |
| --- | --- |
| Playhead, preview scale or live input | Redraw with the prepared snapshot |
| Document edit, undo, redo or inspection target change | Rebuild the snapshot and reset history |
| Watched asset change | Refresh reflection, invalidate file-backed caches and rebuild the snapshot |
| External scene or sidecar change | Reload a clean document or protect pending edits and report a conflict |
| GPU device replacement | Drop device-bound resources and prepare again |

Studio and CLI watch share dependency discovery in `sheaf_engine::assets`. Polling compares modification times and lengths. Studio keeps the last observed stamps separate from the last accepted document version. Saving replaces each file through a same-directory rename. The DSL and its track sidecar are separate writes.

## 4. Verification

Run `cargo test --locked --workspace` with Python 3 and Typst available. For the software rendering check, build `sheaf-cli` and run `python3 tests/render_feedback.py target/debug/sheaf-cli` with Mesa OpenGL, FFmpeg and ffprobe installed. The test inspects a feedback-only target, compares sequential frames with replay and reset, and verifies the exported frame count.

## 5. Procedural ribbon passes

A WGSL shader with its own vertex entry can declare `// @ribbons(segments, instances)` on a separate line. Sheaf draws a triangle strip per instance with two vertices per sample, including both endpoints. Use `vertex_index / 2u` for the sample index, `vertex_index % 2u` for the side and `instance_index` for the strand. Output premultiplied radiance and coverage. RGB adds in the HDR target and alpha uses source-over. The pass has no depth buffer.

Both counts must be positive and their total draw must fit within 4,194,304 vertices. Shaders without the directive still draw one fullscreen triangle. See [silk.wgsl](examples/trefoil/silk.wgsl) for a complete implementation.
