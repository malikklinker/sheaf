# Trefoil knot

![Trefoil in Sheaf Studio](../../docs/previews/trefoil-studio.png)

Run from the repository root with Python 3, Typst and FFmpeg on PATH.

```sh
cargo run -p sheaf-studio -- examples/trefoil/scene.py --drawer curve --theme oled
cargo run -p sheaf-cli -- export examples/trefoil/scene.py \
  --output out/trefoil.mp4 --encoder libx264 --quality 14
```

On a machine with Mesa software OpenGL, append `--backend gl --allow-software` to the export command. The portrait canvas is 864 × 1440 at 30 fps. Press **F** in Studio to toggle focus mode. Drag the waveform to scrub.

The middle strand follows the torus knot T(2,3). The amber dial makes two turns around the axis while the green dial makes three around the cross section. A bright point travels the entire curve in twelve seconds.

- **silk.wgsl** draws 45 windings and their wider glow strips. Edit the spread curve to fan the windings apart. The sampled tilt track comes from Python.
- **light.wgsl** draws the dials, perimeter scale and background.
- **scene.py** contains the transparent Typst page for the title and equations. The Python SDK emits the editable pass graph.
- **score.py** synthesizes the bundled soundtrack. Run `python3 examples/trefoil/score.py` to regenerate it. Each three-second bar has two low notes against three higher ones.
