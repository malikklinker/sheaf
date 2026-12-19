# Reactive animation

The [harmonic contours example](../examples/reactive/scene.py) works without a microphone or controller. The gain curve is editable in Studio. The knob changes the number of lobes and the speed of rotation. A bass transient opens the envelope.

## Play the demo

From the repository root, create a synthetic 12-second take in a fresh directory and open the expression that drives speed. The generator writes a JSON controller sequence and a stereo WAV. Use a different directory to generate another take.

```sh
python3 examples/reactive/demo_take.py /tmp/sheaf-demo
SHEAF_TAKE=/tmp/sheaf-demo/demo.json cargo run -p sheaf-studio -- examples/reactive/scene.py --source-line 15
```

Press Space to play. The bass envelope drives brightness while a slow controller sweep changes lobe count and speed. Select **Integral** downstream from speed to see how the oscillator accumulates phase.

## Try a performance

Run these commands from the repository root in separate terminals.

```sh
SHEAF_CONTROL_PORT=9120 cargo run -p sheaf-studio -- examples/reactive/scene.py --drawer curve
python3 python/sheaf_controls.py --pad
```

Move horizontally in the Tk window and press Space there to trigger a bass pulse. A single value also works without Tk.

```sh
python3 python/sheaf_controls.py --value 0.85
```

Select a signal in Studio to inspect its recent history. Press **C in Studio** to start a take from tick zero. Press C again to save early, or let the take run for the scene duration. Studio saves a new file beside the script and shows its name. Finish recording before closing Studio. An edit stops a take and retains the partial samples in memory until you press C to save them.

Substitute the saved filename in these commands. The example interprets a relative path from its own directory.

```sh
SHEAF_TAKE=take-123.json cargo run -p sheaf-studio -- examples/reactive/scene.py --drawer curve
SHEAF_TAKE=take-123.json cargo run -p sheaf-cli -- sample examples/reactive/scene.py energy
```

Use Timeline mode for replay. A saved mode override in a Studio sidecar takes precedence over the script. To see the signal dependencies, operand order and Python line numbers, export the diagram with Graphviz.

```sh
python3 examples/reactive/scene.py --signal-dot /tmp/controls.dot
dot -Tsvg /tmp/controls.dot -o /tmp/controls.svg
```

## Editing the graph

Open **Signals** from the track list, or launch Studio at a line in the example.

```sh
cargo run -p sheaf-studio -- examples/reactive/scene.py --source-line 16
```

Follow the inputs on the left to inspect an expression. Change an operand by selecting an earlier operation. The order prevents cycles. The middle panel edits numeric values, including spring parameters and filter times. The right side shows downstream uses. Press **F4** to open the Python line in VS Code. Set `SHEAF_EDITOR` to another executable that accepts `--goto file:line`.

Each change runs a trial bake. Invalid edits leave the document and undo history untouched. Use Ctrl+Z and Ctrl+Y for undo and redo. Save with S. Studio writes the changed instructions and the original graph layout to the sidecar. It checks the layout on reload to catch conflicts with Python edits. Moving source lines or changing the samples in a take is safe. If the source program changes incompatibly, back up the sidecar, remove its `signal_override` field and reapply the intended edits. The Python diagram shows the source before Studio overrides.

## Microphone recording

Scalar recording is the default. To include a WAV, start Studio with `SHEAF_RECORD_AUDIO=1`, turn on the microphone and press C. Look for **REC + MIC WAV**. Only enable this in a setting where everyone present consents to recording. When you save, the take references a sibling float32 WAV at the input device rate. Replay adds it to the timeline. A device change, dropped samples or the 128 MiB audio limit stops capture. Press C to save a partial take. The microphone and signal clocks run independently. Sample-accurate alignment is unverified.

## Authoring

Python appends instructions to an ordered scalar graph. Rust validates references and evaluates them once per tick. Shared expressions reuse the same instruction. Use `.named("speed")` to expose an intermediate signal in Studio. Unnamed shader expressions get automatic names based on instruction order. Use explicit names for persistent references.

```python
knob = scene.input("knob", 0.35)
hz = knob.smooth(0.08).remap(0, 1, 0.15, 0.75)
phase = (math.tau * hz.integrate()).sin().named("phase")
```

Integrating frequency preserves phase when the knob moves. A curve, sampled solver output or Python audio analysis track can replace the knob. Use `scene.time` for elapsed seconds and `scene.noise(seed)` for repeatable uniform noise. Arithmetic includes reflected scalar operations, power, Euclidean modulo and absolute value. Signals also support sin, cos, exp, floor, clamp, remap, quantize, smooth, highpass, spring, integrate, derivative, delay, threshold, trigger, decay and hold.

The graph uses f64 arithmetic internally and f32 track boundaries. The trapezoidal integral and backward difference start at zero. Smooth starts at the first input. Delay rounds seconds to ticks and pads with zeros. Trigger emits one tick at each rising threshold crossing. Hold samples on a positive gate transition. Spring uses an implicit Euler step with unit mass. Noise is indexed by seed and tick. Nonfinite results stop evaluation.

## Input adapters

The receiver is opt-in and binds only to IPv4 loopback in Stateful mode. It accepts JSON maps of names to finite numbers up to 4096 bytes per datagram. Any local process can send values. Only declared inputs are used. Latest values persist. With the microphone enabled, bass, mids, highs, rms and onset come from the existing analyzer unless a local controller overrides the same name.

| Command after python3 python/sheaf_controls.py | Dependency | Source |
|---|---|---|
| `--osc 9000` | python-osc | First number at /knob on loopback |
| `--midi 14` | mido and python-rtmidi | CC 14 on the default input, scaled to 0–1 |
| `--gamepad 0` | pygame | First joystick, axis 0 scaled to 0–1 |
| `--camera 0` | opencv-python | Mean absolute difference of local grayscale frames divided by 255 |
| `--pad` | tkinter | Horizontal position and a Space gate |

Use `--name` to change the target and `--port` to match Studio. An external Python process can import `Controls` from `python/sheaf_controls.py` and call `Controls(9120).send(knob=0.7, bass=0.3)`.

## Reproducibility limits

- Offline loading bakes named outputs after applying source overrides. They stay out of the tracks sidecar. The default rate is 120 Hz, configurable with `Scene(signal_hz=...)`. Baked tracks interpolate linearly between ticks, including at gates. Align the rate with render frames to sample sharp events exactly.
- Live evaluation runs on its own clock during control or microphone input, including while the playhead is paused. Studio samples the latest controls at each poll. Several ticks can share one value. The recording preserves those sampled inputs, including any missed or held events. An early take holds its final input values.
- Replay requires the same input names and rate. Keep the scene, source curves, seeds and runtime version with the take. The take contains scalar values and an optional microphone WAV reference. It omits FFT textures, GPU feedback, render timing and shader state. For Timeline feedback, [rebuild prior frames](../crates/sheaf-cli/REPLAY.md) with `SHEAF_REPLAY=1` in Studio or `--replay` on the CLI. Cross-platform bit identity is unverified.
- The editor changes existing operations and connections. Add new operations or inputs in Python. Bakes are synchronous and capped at 16 million output samples and 200 million operations. Large scenes can pause while recomputing.
