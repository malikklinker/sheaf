# Seeking through feedback

Use `--replay` on `render-frame`, `watch`, `render-range` or `export` to rebuild reachable feedback from frame zero before the requested frame. For example, from the workspace root with a scene containing a feedback loop:

```sh
cargo run -p sheaf-cli -- render-frame scene.sheaf --frame 48 --replay --output still.png
cargo run -p sheaf-cli -- watch scene.sheaf --frame 48 --replay --output preview.png
SHEAF_REPLAY=1 cargo run -p sheaf-studio -- scene.sheaf
```

Watch rebuilds the history after each edit. Studio enables this behavior in Timeline mode only. Forward jumps compute the missing frames on the GPU. Backward jumps, same-frame redraws, preview scale changes and revised plans start over. A long timeline can stall the UI during replay. Leave replay off when prioritizing fast previews. Ordinary discontinuous seeks start with fresh history.

Replay uses the scene's frame rate, current assets and chosen render resolution. For recorded controls, load the same take and scene settings first. A GPU feedback simulation can change if you change the frame rate, resolution, shaders, assets or GPU. Live hardware signals and interactive switch selections are excluded. This feature recomputes history in memory and does not save GPU checkpoints.

To check repeated seeks against sequential frames with a software OpenGL adapter:

```sh
LIBGL_ALWAYS_SOFTWARE=1 cargo test -p sheaf-cli --test feedback_seek -- --ignored
```

To exercise the recording path, run the Python integration check against a built CLI. It creates a synthetic 120 Hz take, smooths the input, feeds the result to a feedback shader and compares out-of-order stills with a 24 fps sequence.

```sh
cargo build -p sheaf-cli
python3 crates/sheaf-cli/tests/replay_take.py target/debug/sheaf-cli
```
