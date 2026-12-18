"""Procedural Sheaf scene combining:
1. Smooth F-curve keyframes (`energy`)
2. RK4-integrated nonlinear damped pendulum ODE (`pendulum`) -> Sampled LUT track
3. Discrete timeline `hold` switch selector (`branch`) -> `NodeKind::Switch` (`active`)
4. Graph-level Python meta-conditional adding an HDR glow stage when peak energy > 0.7
"""

import math
from pathlib import Path
import sys

# Allow running directly from the repo without installing the Python package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sheaf import Scene  # noqa: E402


def integrate_damped_pendulum(duration: float, fps: int, theta0: float = 2.45, gamma: float = 0.28, omega0: float = 3.1) -> list[float]:
    """RK4 integrate theta'' = -gamma * theta' - omega0^2 * sin(theta)."""
    dt = 1.0 / fps
    steps = int(round(duration * fps)) + 1
    theta, omega = theta0, 0.0
    out: list[float] = []

    def accel(th: float, w: float) -> float:
        return -gamma * w - (omega0 * omega0) * math.sin(th)

    for _ in range(steps):
        out.append(theta)
        k1_t, k1_w = omega, accel(theta, omega)
        k2_t, k2_w = omega + 0.5 * dt * k1_w, accel(theta + 0.5 * dt * k1_t, omega + 0.5 * dt * k1_w)
        k3_t, k3_w = omega + 0.5 * dt * k2_w, accel(theta + 0.5 * dt * k2_t, omega + 0.5 * dt * k2_w)
        k4_t, k4_w = omega + dt * k3_w, accel(theta + dt * k3_t, omega + dt * k3_w)
        theta += (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        omega += (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return out


scene = Scene(
    width=1280,
    height=720,
    fps=60,
    duration=6.0,
    mode="timeline",
    script_path=__file__,
)

# 1. Blender-style F-curve editable in sheaf-studio (overrides persist to scene.py.tracks.json)
energy = scene.curve(
    "energy",
    [
        (0.0, 0.35, "bezier", "auto"),
        (1.6, 1.35, "bezier", "auto"),
        (3.4, 0.65, "bezier", "auto"),
        (4.8, 1.55, "bezier", "auto"),
        (6.0, 0.45, "bezier", "auto"),
    ],
)

# 2. Dense ODE-integrated sampled track (scrubs in O(1))
pendulum_vals = integrate_damped_pendulum(scene.duration, 60)
pendulum = scene.sample_values("pendulum", pendulum_vals, fps=60.0)

# 3. Discrete branch selector (0 = harmonic Chladni modes, 1 = prism orbit trap)
branch = scene.curve(
    "branch",
    [
        (0.0, 0.0, "hold", "vector"),
        (3.0, 1.0, "hold", "vector"),
    ],
)

harmonic = scene.shader(
    "harmonic",
    "shaders/harmonic.wgsl",
    params={
        "phase": pendulum,
        "energy": energy,
        "lobes": 6.0,
    },
)

prism = scene.shader(
    "prism",
    "shaders/prism.wgsl",
    params={
        "twist": pendulum,
        "energy": energy,
    },
)

active = scene.switch("active", branch, cases=[harmonic, prism], default=harmonic)

# Graph-level Python meta-conditional: wire an HDR bloom pass only when peak energy > 0.7
if energy.max() > 0.7:
    glow = scene.shader(
        "glow",
        "shaders/glow.wgsl",
        inputs={"src": active},
        params={
            "threshold": 0.78,
            "radius": 7.5,
            "intensity": energy,
        },
    )
    out = scene.composite("out", active, [(glow, "add", 0.9)])
else:
    out = active

scene.emit_cli(out)
