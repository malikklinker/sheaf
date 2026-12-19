"""Live harmonic contours. Use C in Studio to capture a take."""
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sheaf import Scene

scene = Scene(duration=12, mode="stateful", script_path=__file__, signal_hz=120)
gain = scene.curve("gain", [(0, 0.5), (6, 1.0), (12, 0.5)])
bass = scene.input("bass")
knob = scene.input("knob", 0.35)
pulse = bass.trigger(0.3).decay(0.25).named("pulse")
speed = (0.15 + knob.smooth(0.08) * 0.6).named("speed")
phase = (math.tau * speed.integrate()).sin().named("phase")
energy = (gain * (0.8 + pulse + bass.smooth(0.04))).clamp(0, 2.5).named("energy")
lobes = (3 + 9 * knob.clamp(0, 1).spring()).named("lobes")

if take := os.getenv("SHEAF_TAKE"):
    scene.replay(take)

output = scene.shader("contours", "contours.wgsl",
                      params={"drive": scene.time.named("drive"), "phase": phase, "energy": energy, "lobes": lobes})
scene.emit_cli(output)
