"""Sonic Typst — Audio-Reactive FFT Ring, Glowing Typst Plancherel Theorem & Kinetic Native HUD."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sheaf import Scene  # noqa: E402

scene = Scene(
    width=1280,
    height=720,
    fps=60,
    duration=6.0,
    mode="timeline",
    script_path=__file__,
)

# Attach rhythmic track for studio playback, GPU `audio_fft` texture, and MP4 export
scene.audio("beat.wav")

# Extract deterministic FFT & onset envelope tracks scannable in O(1)
bass = scene.audio_band("beat.wav", "bass", 25.0, 160.0, attack=0.012, release=0.14)
highs = scene.audio_band("beat.wav", "highs", 3500.0, 11000.0, attack=0.008, release=0.10)
onset = scene.audio_onsets("beat.wav", "onset")

eq_reveal = scene.curve(
    "eq_reveal",
    [
        (0.0, 0.0, "bezier", "auto"),
        (0.25, 0.08, "bezier", "auto"),
        (1.65, 1.0, "bezier", "auto"),
        (6.0, 1.0, "bezier", "auto"),
    ],
)

hud_reveal = scene.curve(
    "hud_reveal",
    [
        (0.0, 0.0, "bezier", "auto"),
        (0.55, 0.15, "bezier", "auto"),
        (1.85, 1.0, "bezier", "auto"),
        (6.0, 1.0, "bezier", "auto"),
    ],
)

ring = scene.shader(
    "ring",
    "shaders/spectral_ring.wgsl",
    params={
        "bass": bass,
        "highs": highs,
        "onset": onset,
        "ring_radius": 0.33,
        "glow_gain": 1.30,
    },
)

# Typst math theorem composited BEFORE bloom so the equation glows gently in linear HDR space.
eq = scene.typst(
    "eq",
    "$ hat(f)(xi) = integral_(-oo)^oo f(t) e^(-2 pi i xi t) dif t quad ==> quad norm(hat(f))_(L^2) = norm(f)_(L^2) $",
    ppi=288.0,
    pos=(0.5, 0.065),
    scale=0.58,
    opacity=0.96,
    align="center",
    reveal=eq_reveal,
)

pre_bloom = scene.composite("pre_bloom", ring, [(eq, "over", 0.96)])

bloom_h = scene.shader(
    "bloom_h",
    "shaders/bloom_h.wgsl",
    inputs={"src": pre_bloom},
    params={"threshold": 0.65, "knee": 0.45, "spread": 1.4},
)
bloom_v = scene.shader(
    "bloom_v",
    "shaders/bloom_v.wgsl",
    inputs={"src": bloom_h},
    params={"spread": 1.4, "intensity": 1.0},
)

lit = scene.composite("lit", pre_bloom, [(bloom_v, "add", 0.52)])

# Native fontdue kinetic text with real-time live audio readout templates (ultra-fast for live VJ).
hud = scene.text(
    "hud",
    "BASS {bass:.2f}  ·  HIGHS {highs:.2f}  ·  ONSET {onset:.2f}  ·  t = {time:.2f}s",
    size=20.0,
    pos=(0.5, 0.90),
    color=(0.82, 0.88, 1.0, 0.92),
    opacity=1.0,
    align="center",
    reveal=hud_reveal,
)

out = scene.composite("out", lit, [(hud, "over", 1.0)])

scene.emit_cli(out)
