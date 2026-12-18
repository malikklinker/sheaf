"""Kerr Singularity — Relativistic Null-Geodesic Raymarcher + Cascaded Anamorphic HDR Bloom.

Combines:
1. Smooth 4x RGSS general-relativistic raymarching in WGSL (`kerr_field.wgsl`)
2. Python RK4 coronal flare resonator (`flare_pulse` sampled track)
3. Smooth Blender-style F-curves for camera orbit, inclination, exposure, and lens streak gain
4. Dual-stage isotropic Gaussian bloom + cascaded 25-tap horizontal anamorphic streak (`Rgba16Float`)
"""

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sheaf import Scene  # noqa: E402


def integrate_coronal_flare(duration: float, fps: int) -> list[float]:
    """RK4 integrate a nonlinear driven magnetospheric flare oscillator over [0, duration]."""
    dt = 1.0 / fps
    steps = int(round(duration * fps)) + 1
    x = 0.72
    v = 0.0
    out: list[float] = []

    def rhs(t: float, pos: float, vel: float) -> float:
        drive = 0.95 * math.sin(1.45 * t - 1.1) + 0.55 * math.cos(2.6 * t)
        return -0.34 * vel - 1.85 * (pos - 0.85) + 0.65 * drive

    for i in range(steps):
        t = i * dt
        # Clamp into a luminous astrophysical envelope around [0.35, 1.75]
        out.append(max(0.35, min(1.75, 0.72 + 0.52 * x)))
        k1_x, k1_v = v, rhs(t, x, v)
        k2_x, k2_v = v + 0.5 * dt * k1_v, rhs(t + 0.5 * dt, x + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v)
        k3_x, k3_v = v + 0.5 * dt * k2_v, rhs(t + 0.5 * dt, x + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v)
        k4_x, k4_v = v + dt * k3_v, rhs(t + dt, x + dt * k3_x, v + dt * k3_v)
        x += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return out


scene = Scene(
    width=1920,
    height=1080,
    fps=60,
    duration=12.0,
    mode="timeline",
    script_path=__file__,
)

cam_orbit = scene.curve(
    "cam_orbit",
    [
        (0.0, 0.25, "bezier", "auto"),
        (6.0, 1.15, "bezier", "auto"),
        (12.0, 2.05, "bezier", "auto"),
    ],
)

cam_incl = scene.curve(
    "cam_incl",
    [
        (0.0, 0.10, "bezier", "auto"),
        (3.5, 0.13, "bezier", "auto"),
        (8.0, 0.27, "bezier", "auto"),
        (12.0, 0.16, "bezier", "auto"),
    ],
)

cam_dist = scene.curve(
    "cam_dist",
    [
        (0.0, 15.8, "bezier", "auto"),
        (3.5, 14.2, "bezier", "auto"),
        (8.0, 14.8, "bezier", "auto"),
        (12.0, 15.6, "bezier", "auto"),
    ],
)

flare_pulse = scene.sample_values(
    "flare_pulse",
    integrate_coronal_flare(scene.duration, 60),
    fps=60.0,
)

streak_gain = scene.curve(
    "streak_gain",
    [
        (0.0, 0.22, "bezier", "auto"),
        (3.5, 0.44, "bezier", "auto"),
        (8.0, 0.38, "bezier", "auto"),
        (12.0, 0.24, "bezier", "auto"),
    ],
)

exposure = scene.curve(
    "exposure",
    [
        (0.0, 0.92, "bezier", "auto"),
        (3.5, 1.12, "bezier", "auto"),
        (8.0, 1.06, "bezier", "auto"),
        (12.0, 0.96, "bezier", "auto"),
    ],
)

# Pass 1: 4x RGSS curved null-geodesic relativistic accretion field
kerr = scene.shader(
    "kerr",
    "shaders/kerr_field.wgsl",
    params={
        "cam_orbit": cam_orbit,
        "cam_incl": cam_incl,
        "cam_dist": cam_dist,
        "flare": flare_pulse,
        "spin": 0.86,
        "exposure": exposure,
    },
)

# Pass 2-5: Cascaded 19-tap Gaussian HDR bloom (tight core halo + wide atmospheric corona)
bloom_h1 = scene.shader(
    "bloom_h1",
    "shaders/bloom_h.wgsl",
    inputs={"src": kerr},
    params={"threshold": 0.95, "knee": 0.45, "spread": 1.15},
)
bloom_v1 = scene.shader(
    "bloom_v1",
    "shaders/bloom_v.wgsl",
    inputs={"src": bloom_h1},
    params={"spread": 1.15, "intensity": 1.0},
)
bloom_h2 = scene.shader(
    "bloom_h2",
    "shaders/bloom_h.wgsl",
    inputs={"src": bloom_v1},
    params={"threshold": 0.0, "knee": 0.08, "spread": 4.2},
)
bloom_v2 = scene.shader(
    "bloom_v2",
    "shaders/bloom_v.wgsl",
    inputs={"src": bloom_h2},
    params={"spread": 4.2, "intensity": 1.0},
)

# Pass 6-7: Cascaded 25-tap Panavision horizontal anamorphic lens streak
streak_h1 = scene.shader(
    "streak_h1",
    "shaders/anamorphic_streak.wgsl",
    inputs={"src": kerr},
    params={"threshold": 1.85, "knee": 0.45, "spread": 2.4, "cool_tint": 0.75},
)
streak_h2 = scene.shader(
    "streak_h2",
    "shaders/anamorphic_streak.wgsl",
    inputs={"src": streak_h1},
    params={"threshold": 0.0, "knee": 0.1, "spread": 7.5, "cool_tint": 1.05},
)

# Pass 8: Linear HDR additive optical composite
hdr_lit = scene.composite(
    "hdr_lit",
    kerr,
    [
        (bloom_v1, "add", 0.36),
        (bloom_v2, "add", 0.52),
        (streak_h2, "add", streak_gain),
    ],
)

# Pass 9: Radial chromatic dispersion, cinema vignette & shadow-only dithering
out = scene.shader(
    "out",
    "shaders/cinema_grade.wgsl",
    inputs={"src": hdr_lit},
    params={"chroma": 0.0020, "vignette": 0.28},
)

scene.emit_cli(out)
