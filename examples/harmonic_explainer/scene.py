"""Harmonic Geometry Explainer — 3-Act Synthesis of All Sheaf Capabilities.

Demonstrates:
  1. Embedded stereo audio + built-in GPU `audio_fft` texture (`audio_fft`)
  2. Deterministic FFT band & onset extraction (`audio_band`, `audio_onsets`)
  3. Python RK4 driven Duffing oscillator ODE -> `SampledTrack` (`osc_q`, `osc_p`)
  4. Blender-style cubic Bezier & Hold `FCurve` tracks
  5. 3-way `NodeKind::Switch` branching across Act I -> Act II -> Act III
  6. Cross-frame `NodeKind::Feedback` luminous trail buffer (`trail_prev` <-> `trail_accum`)
  7. Separable HDR Gaussian bloom (`bloom_h` -> `bloom_v`)
  8. Cached Typst mathematics with feathered reveal wipes (`eq_1`, `eq_2`, `eq_3`)
  9. Real-time interpolated kinetic native text HUD (`hud`)
"""

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sheaf import Scene  # noqa: E402

scene = Scene(
    width=1280,
    height=720,
    fps=60,
    duration=10.0,
    mode="timeline",
    script_path=__file__,
)

# 1. Soundtrack + audio-derived LUT tracks
scene.audio("soundtrack.wav")
bass = scene.audio_band("soundtrack.wav", "bass", 30.0, 175.0, attack=0.012, release=0.14)
mids = scene.audio_band("soundtrack.wav", "mids", 200.0, 2000.0, attack=0.018, release=0.16)
highs = scene.audio_band("soundtrack.wav", "highs", 3200.0, 11000.0, attack=0.008, release=0.10)
onset = scene.audio_onsets("soundtrack.wav", "onset")

# 2. Pure-Python RK4 solver for driven double-well Duffing oscillator (Moon-Holmes chaotic regime):
#    dq/dtau = p,  dp/dtau = q - q^3 - 0.25*p + (0.36 + 0.10*bass(t))*cos(1.05*tau),  tau = 2.2*t
sub_hz = 240
tau_scale = 2.2
n_total = int(round(scene.duration * sub_hz)) + 1
dt = tau_scale / sub_hz
q, p = 0.20, 0.80
q_samples = []
p_samples = []

def rk4_step(t_s: float, q0: float, p0: float, b_drive: float) -> tuple[float, float]:
    drive = 0.36 + 0.10 * b_drive

    def accel(ts: float, qs: float, ps: float) -> float:
        return qs - qs * qs * qs - 0.25 * ps + drive * math.cos(1.05 * tau_scale * ts)

    k1q, k1p = p0, accel(t_s, q0, p0)
    k2q, k2p = p0 + 0.5 * dt * k1p, accel(t_s + 0.5 / sub_hz, q0 + 0.5 * dt * k1q, p0 + 0.5 * dt * k1p)
    k3q, k3p = p0 + 0.5 * dt * k2p, accel(t_s + 0.5 / sub_hz, q0 + 0.5 * dt * k2q, p0 + 0.5 * dt * k2p)
    k4q, k4p = p0 + dt * k3p, accel(t_s + 1.0 / sub_hz, q0 + dt * k3q, p0 + dt * k3p)
    return (
        q0 + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q),
        p0 + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
    )

for step in range(n_total):
    t_now = step / sub_hz
    if step % 4 == 0:
        q_samples.append(q)
        p_samples.append(p)
    q, p = rk4_step(t_now, q, p, bass.eval(t_now))

osc_q = scene.sample_values("osc_q", q_samples, fps=60.0)
osc_p = scene.sample_values("osc_p", p_samples, fps=60.0)

# 3. Timeline control F-curves
act_idx = scene.curve(
    "act_idx",
    [
        (0.0, 0.0, "hold", "vector"),
        (3.5, 1.0, "hold", "vector"),
        (7.0, 2.0, "hold", "vector"),
        (10.0, 2.0, "hold", "vector"),
    ],
)

mode_n = scene.curve(
    "mode_n",
    [
        (0.0, 2.0, "bezier", "auto"),
        (3.5, 2.0, "bezier", "auto"),
        (4.8, 3.1, "bezier", "auto"),
        (6.8, 4.9, "bezier", "auto"),
        (10.0, 4.9, "bezier", "auto"),
    ],
)

trail_decay = scene.curve(
    "trail_decay",
    [
        (0.0, 0.78, "bezier", "auto"),
        (3.32, 0.78, "linear", "vector"),
        (3.50, 0.16, "linear", "vector"),
        (3.75, 0.72, "bezier", "auto"),
        (6.82, 0.72, "linear", "vector"),
        (7.00, 0.16, "linear", "vector"),
        (7.28, 0.92, "bezier", "auto"),
        (10.0, 0.90, "bezier", "auto"),
    ],
)

def act_envelope(name: str, t_start: float, t_end: float) -> tuple[object, object]:
    rev = scene.curve(
        f"{name}_rev",
        [
            (0.0, 0.0, "hold", "vector"),
            (t_start, 0.0, "bezier", "auto"),
            (min(t_start + 1.15, t_end - 0.3), 1.0, "bezier", "auto"),
            (10.0, 1.0, "hold", "vector"),
        ],
    )
    op = scene.curve(
        f"{name}_op",
        [
            (0.0, 0.0 if t_start > 0.0 else 0.96, "linear", "vector"),
            (max(0.0, t_start - 0.01), 0.0, "linear", "vector") if t_start > 0.0 else (0.25, 0.96, "linear", "vector"),
            (t_start + 0.25, 0.96, "linear", "vector") if t_start > 0.0 else (3.30, 0.96, "linear", "vector"),
            (t_end - 0.22, 0.96, "linear", "vector"),
            (t_end - 0.02, 0.0, "hold", "vector"),
            (10.0, 0.0, "hold", "vector"),
        ],
    )
    return rev, op

eq1_rev, eq1_op = act_envelope("eq1", 0.0, 3.5)
eq2_rev, eq2_op = act_envelope("eq2", 3.5, 7.0)
eq3_rev, eq3_op = act_envelope("eq3", 7.0, 10.0)

hud_rev = scene.curve(
    "hud_rev",
    [
        (0.0, 0.0, "bezier", "auto"),
        (0.35, 0.15, "bezier", "auto"),
        (1.40, 1.0, "bezier", "auto"),
        (10.0, 1.0, "hold", "vector"),
    ],
)

# 4. Act WGSL Generators + 3-Way Switch
act1_wave = scene.shader(
    "act1_wave",
    "shaders/act1_fourier.wgsl",
    params={"bass": bass, "highs": highs, "onset": onset, "gain": 1.30},
)

act2_chladni = scene.shader(
    "act2_chladni",
    "shaders/act2_helmholtz.wgsl",
    params={"bass": bass, "mids": mids, "onset": onset, "mode_n": mode_n, "osc_q": osc_q},
)

act3_phase = scene.shader(
    "act3_phase",
    "shaders/act3_hamilton.wgsl",
    params={"osc_q": osc_q, "osc_p": osc_p, "bass": bass, "highs": highs, "onset": onset},
)

active_act = scene.switch(
    "active_act",
    selector=act_idx,
    cases=[act1_wave, act2_chladni, act3_phase],
    default=act1_wave,
)

# 5. Cross-Frame Feedback Trails + HDR Separable Bloom
trail_prev = scene.feedback("trail_prev", "trail_accum", init=active_act)
trail_accum = scene.shader(
    "trail_accum",
    "shaders/trail_accum.wgsl",
    inputs={"cur": active_act, "prev": trail_prev},
    params={"decay": trail_decay, "drift": 0.0035, "onset": onset},
)

bloom_h = scene.shader(
    "bloom_h",
    "shaders/bloom_h.wgsl",
    inputs={"src": trail_accum},
    params={"threshold": 0.65, "knee": 0.45, "spread": 1.45},
)
bloom_v = scene.shader(
    "bloom_v",
    "shaders/bloom_v.wgsl",
    inputs={"src": bloom_h},
    params={"spread": 1.45, "intensity": 1.0},
)

hdr_lit = scene.composite("hdr_lit", trail_accum, [(bloom_v, "add", 0.50)])

# 6. Typst Theorem Overlays + Kinetic HUD Telemetry
eq_1 = scene.typst(
    "eq_1",
    """
#set align(center)
#text(size: 11.5pt, fill: rgb("#7dd3fc"))[*ACT I  ·  FOURIER DUALITY*]
#v(-4pt)
$ hat(f)(xi) = integral_(-oo)^oo f(t) e^(-2 pi i xi t) dif t quad arrow.double quad norm(hat(f))_(L^2) = norm(f)_(L^2) $
""".strip(),
    ppi=288.0,
    pos=(0.5, 0.044),
    scale=0.46,
    opacity=eq1_op,
    align="center",
    reveal=eq1_rev,
)

eq_2 = scene.typst(
    "eq_2",
    """
#set align(center)
#text(size: 11.5pt, fill: rgb("#c4b5fd"))[*ACT II  ·  HELMHOLTZ EIGENMODES*]
#v(-4pt)
$ (Delta + k_(m n)^2) u_(m n) = 0, quad u_(m n) = cos(m pi x) cos(n pi y) - cos(n pi x) cos(m pi y) $
""".strip(),
    ppi=288.0,
    pos=(0.5, 0.044),
    scale=0.40,
    opacity=eq2_op,
    align="center",
    reveal=eq2_rev,
)

eq_3 = scene.typst(
    "eq_3",
    """
#set align(center)
#text(size: 11.5pt, fill: rgb("#fdba74"))[*ACT III  ·  HAMILTONIAN PHASE SPACE*]
#v(-4pt)
$ cal(H) = 1/2 p^2 - 1/2 q^2 + 1/4 q^4, quad dot(q) = H_p, quad dot(p) = -H_q - gamma p + F cos(omega t) $
""".strip(),
    ppi=288.0,
    pos=(0.5, 0.044),
    scale=0.40,
    opacity=eq3_op,
    align="center",
    reveal=eq3_rev,
)

hud = scene.text(
    "hud",
    "t = {time:.2}s  ·  BASS {bass:.2}  ·  MIDS {mids:.2}  ·  RK4 q = {osc_q:+.2}  ·  p = {osc_p:+.2}",
    size=19.0,
    pos=(0.5, 0.905),
    color=(0.84, 0.90, 1.0, 0.92),
    opacity=1.0,
    align="center",
    reveal=hud_rev,
)

out = scene.composite(
    "out",
    hdr_lit,
    [
        (eq_1, "over", eq1_op),
        (eq_2, "over", eq2_op),
        (eq_3, "over", eq3_op),
        (hud, "over", 1.0),
    ],
)

scene.emit_cli(out)
