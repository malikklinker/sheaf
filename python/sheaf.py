"""Sheaf Python Scene & Signal SDK.

One-way compiler from procedural Python math / ODE solvers / graph builders to
Sheaf IR JSON (`sheaf-graph::Graph`). GUI curve edits made in `sheaf-studio`
live in `<scene>.tracks.json` beside the Python script and are overlaid cleanly
without ever attempting to rewrite Python source.
"""

from __future__ import annotations

import argparse
import cmath
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any, Callable, Iterable
import wave


def _rational_fps(fps: int | float | tuple[int, int] | Fraction) -> dict[str, int]:
    if isinstance(fps, tuple) and len(fps) == 2:
        frac = Fraction(int(fps[0]), int(fps[1]))
    elif isinstance(fps, Fraction):
        frac = fps
    elif isinstance(fps, int):
        frac = Fraction(fps, 1)
    else:
        frac = Fraction(float(fps)).limit_denominator(1001)
    return {"numerator": int(frac.numerator), "denominator": int(frac.denominator)}


def _param_const(val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"Const": {"Bool": val}}
    if isinstance(val, int):
        return {"Const": {"Int": val}}
    if isinstance(val, float):
        return {"Const": {"Float": val}}
    if isinstance(val, (list, tuple)):
        nums = [float(x) for x in val]
        if len(nums) == 2:
            return {"Const": {"Vec2": nums}}
        if len(nums) == 3:
            return {"Const": {"Vec3": nums}}
        if len(nums) == 4:
            return {"Const": {"Color": nums}}
    raise TypeError(f"Unsupported constant param value: {val!r}")


def _to_param_expr(val: Any) -> dict[str, Any]:
    if isinstance(val, TrackHandle):
        return {"Track": val.id}
    if isinstance(val, dict) and any(
        k in val for k in ("Const", "Anim", "Keyframes", "Curve", "Track")
    ):
        return val
    return _param_const(val)


def _fritsch_carlson_slopes(xs: list[float], ys: list[float]) -> list[float]:
    n = len(xs)
    if n <= 1:
        return [0.0] * n
    d = []
    for i in range(n - 1):
        dx = max(xs[i + 1] - xs[i], 1e-9)
        d.append((ys[i + 1] - ys[i]) / dx)
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            w1 = 2.0 * (xs[i + 1] - xs[i]) + (xs[i] - xs[i - 1])
            w2 = (xs[i + 1] - xs[i]) + 2.0 * (xs[i] - xs[i - 1])
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        else:
            m[i] = 0.0
    m[0] = 0.0
    m[-1] = 0.0
    for i in range(n - 1):
        if abs(d[i]) < 1e-12:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            a = m[i] / d[i]
            b = m[i + 1] / d[i]
            h = math.hypot(a, b)
            if h > 3.0:
                tau = 3.0 / h
                m[i] = tau * a * d[i]
                m[i + 1] = tau * b * d[i]
    return m


def _effective_handles(keys: list[dict[str, Any]], slopes: list[float], idx: int) -> tuple[list[float], list[float]]:
    n = len(keys)
    k = keys[idx]
    prev_dt = max(k["time"] - keys[idx - 1]["time"], 1e-4) if idx > 0 else 0.5
    next_dt = max(keys[idx + 1]["time"] - k["time"], 1e-4) if idx + 1 < n else 0.5
    mode = k.get("handle_mode", "auto")
    if mode == "auto":
        m = slopes[idx]
        return [-prev_dt / 3.0, -m * prev_dt / 3.0], [next_dt / 3.0, m * next_dt / 3.0]
    if mode == "vector":
        in_h = (
            [-(prev_dt / 3.0), (keys[idx - 1]["value"] - k["value"]) / 3.0]
            if idx > 0
            else [-0.2, 0.0]
        )
        out_h = (
            [(next_dt / 3.0), (keys[idx + 1]["value"] - k["value"]) / 3.0]
            if idx + 1 < n
            else [0.2, 0.0]
        )
        return in_h, out_h
    if mode == "ease_in":
        return [-prev_dt * 0.42, 0.0], [next_dt * 0.42, 0.0]
    if mode == "ease_out":
        return [-prev_dt * 0.42, 0.0], [next_dt * 0.42, 0.0]
    if mode == "ease_in_out":
        return [-prev_dt * 0.42, 0.0], [next_dt * 0.42, 0.0]
    return list(k.get("in_handle", [-0.2, 0.0])), list(k.get("out_handle", [0.2, 0.0]))


def _eval_fcurve(curve: dict[str, Any], time: float) -> float:
    keys = curve.get("keys", [])
    if not keys:
        return 0.0
    if len(keys) == 1 or time <= keys[0]["time"]:
        return float(keys[0]["value"])
    if time >= keys[-1]["time"]:
        return float(keys[-1]["value"])

    idx = 0
    for i in range(len(keys) - 1):
        if keys[i]["time"] <= time <= keys[i + 1]["time"]:
            idx = i
            break

    k0, k1 = keys[idx], keys[idx + 1]
    interp = k0.get("interp", "bezier")
    if interp == "hold":
        return float(k0["value"])
    dt = max(k1["time"] - k0["time"], 1e-9)
    if interp == "linear":
        u = (time - k0["time"]) / dt
        return float(k0["value"] + (k1["value"] - k0["value"]) * u)

    xs = [float(k["time"]) for k in keys]
    ys = [float(k["value"]) for k in keys]
    slopes = _fritsch_carlson_slopes(xs, ys)
    _, h0_out = _effective_handles(keys, slopes, idx)
    h1_in, _ = _effective_handles(keys, slopes, idx + 1)

    p0x, p0y = float(k0["time"]), float(k0["value"])
    p3x, p3y = float(k1["time"]), float(k1["value"])
    p1x = min(max(p0x + max(h0_out[0], 0.0), p0x), p3x)
    p2x = min(max(p3x + min(h1_in[0], 0.0), p0x), p3x)
    p1y = p0y + h0_out[1]
    p2y = p3y + h1_in[1]

    lo, hi = 0.0, 1.0
    u = (time - p0x) / dt
    for _ in range(18):
        v = 1.0 - u
        x = (
            v * v * v * p0x
            + 3.0 * v * v * u * p1x
            + 3.0 * v * u * u * p2x
            + u * u * u * p3x
        )
        err = x - time
        if abs(err) < 1e-8:
            break
        dx = (
            3.0 * v * v * (p1x - p0x)
            + 6.0 * v * u * (p2x - p1x)
            + 3.0 * u * u * (p3x - p2x)
        )
        if err < 0.0:
            lo = max(lo, u)
        else:
            hi = min(hi, u)
        if abs(dx) > 1e-8:
            nxt = u - err / dx
            u = nxt if lo < nxt < hi else 0.5 * (lo + hi)
        else:
            u = 0.5 * (lo + hi)

    v = 1.0 - u
    return float(
        v * v * v * p0y
        + 3.0 * v * v * u * p1y
        + 3.0 * v * u * u * p2y
        + u * u * u * p3y
    )


def _eval_sampled(track: dict[str, Any], time: float) -> float:
    vals = track.get("values", [])
    if not vals:
        return 0.0
    fps = float(track.get("fps", 60.0))
    start = float(track.get("start", 0.0))
    if len(vals) == 1 or fps <= 0.0:
        return float(vals[0])
    pos = (time - start) * fps
    if pos <= 0.0:
        return float(vals[0])
    last = len(vals) - 1
    if pos >= last:
        return float(vals[last])
    i = int(math.floor(pos))
    frac = pos - i
    return float(vals[i] + (vals[min(i + 1, last)] - vals[i]) * frac)


@dataclass(frozen=True)
class NodeRef:
    """Handle to a declared pass node inside a [`Scene`]."""

    id: str


class TrackHandle:
    """Handle to a named first-class animation track inside a [`Scene`]."""

    def __init__(self, scene: "Scene", track_id: str) -> None:
        self._scene = scene
        self.id = track_id

    def eval(self, time: float) -> float:
        """Evaluate the track (including any GUI `.tracks.json` override) at `time`."""
        track = self._scene.tracks[self.id]
        if track.get("kind") == "sampled":
            return _eval_sampled(track, time)
        return _eval_fcurve(track, time)

    def max(self, steps: int = 120) -> float:
        """Maximum sampled value of the track across `[0, duration]`."""
        dur = self._scene.duration
        n = max(steps, 2)
        return max(self.eval(dur * i / (n - 1)) for i in range(n))

    def min(self, steps: int = 120) -> float:
        """Minimum sampled value of the track across `[0, duration]`."""
        dur = self._scene.duration
        n = max(steps, 2)
        return min(self.eval(dur * i / (n - 1)) for i in range(n))


def _decode_audio_mono(path: Path) -> tuple[int, list[float]]:
    """Decode an audio file into `(sample_rate, mono_samples)` using stdlib `wave` or `ffmpeg`."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                ch = wf.getnchannels()
                sr = wf.getframerate()
                sw = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            mono: list[float] = []
            if sw == 1:
                vals = [(b - 128) / 128.0 for b in raw]
            elif sw == 2:
                vals = [v / 32768.0 for v in struct.unpack(f"<{len(raw) // 2}h", raw)]
            elif sw == 3:
                vals = []
                for i in range(0, len(raw), 3):
                    sign = 0xFF if (raw[i + 2] & 0x80) else 0x00
                    v = struct.unpack("<i", bytes([raw[i], raw[i + 1], raw[i + 2], sign]))[0]
                    vals.append(v / 8388608.0)
            elif sw == 4:
                vals = [v / 2147483648.0 for v in struct.unpack(f"<{len(raw) // 4}i", raw)]
            else:
                raise ValueError(f"unsupported sample width {sw}")
            if ch == 1:
                return sr, vals
            for i in range(0, len(vals) - ch + 1, ch):
                mono.append(sum(vals[i : i + ch]) / ch)
            return sr, mono
        except wave.Error:
            pass  # e.g. IEEE float WAV -> fall back to ffmpeg

    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1"],
        capture_output=True,
        check=True,
    )
    count = len(proc.stdout) // 4
    mono = list(struct.unpack(f"<{count}f", proc.stdout))
    return 48000, mono


def _fft_radix2(samples: list[float]) -> list[float]:
    n = len(samples)
    j = 0
    buf = [complex(x, 0.0) for x in samples]
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            buf[i], buf[j] = buf[j], buf[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = cmath.exp(1j * ang)
        half = length // 2
        for start in range(0, n, length):
            w = 1.0 + 0j
            for off in range(half):
                u = buf[start + off]
                v = buf[start + off + half] * w
                buf[start + off] = u + v
                buf[start + off + half] = u - v
                w *= wlen
        length <<= 1
    scale = 1.0 / (n * 0.25)
    return [abs(c) * scale for c in buf[: n // 2]]


def _window_mags(mono: list[float], center: int, fft_n: int = 1024) -> list[float]:
    half = fft_n // 2
    start = center - half
    n_mono = len(mono)
    win = [0.0] * fft_n
    for i in range(fft_n):
        idx = start + i
        s = mono[idx] if 0 <= idx < n_mono else 0.0
        win[i] = s * 0.5 * (1.0 - math.cos(2.0 * math.pi * i / (fft_n - 1)))
    return _fft_radix2(win)


def _envelope_smooth(raw: list[float], fps: float, attack: float, release: float) -> list[float]:
    dt = 1.0 / max(fps, 1.0)
    a_atk = 1.0 if attack <= 1e-4 else 1.0 - math.exp(-dt / attack)
    a_rel = 1.0 if release <= 1e-4 else 1.0 - math.exp(-dt / release)
    env = 0.0
    out = []
    for x in raw:
        env += (x - env) * (a_atk if x > env else a_rel)
        out.append(env)
    peak = max(out) if out else 0.0
    if peak > 1e-4:
        inv = 1.0 / peak
        out = [min(max(v * inv, 0.0), 1.0) for v in out]
    return out


class Scene:
    """Declarative builder for Sheaf render graphs and Python-generated signals."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int | float | tuple[int, int] | Fraction = 60,
        duration: float = 6.0,
        mode: str = "timeline",
        script_path: str | Path | None = None,
    ) -> None:
        if mode not in ("timeline", "stateful"):
            raise ValueError(f"mode must be 'timeline' or 'stateful', got {mode!r}")
        self.width = int(width)
        self.height = int(height)
        self.fps_ir = _rational_fps(fps)
        self.fps_float = self.fps_ir["numerator"] / self.fps_ir["denominator"]
        self.duration = float(duration)
        self.mode = mode
        self.tracks: dict[str, dict[str, Any]] = {}
        self.audio_clips: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self._sidecar_tracks: dict[str, dict[str, Any]] = {}
        self._audio_cache: dict[Path, tuple[int, list[float]]] = {}

        source = Path(script_path) if script_path else Path(sys.argv[0])
        self._base_dir = source.resolve().parent
        sidecar = Path(f"{source}.tracks.json")
        if sidecar.exists():
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                self._sidecar_tracks = dict(data.get("tracks", {}))
            except (OSError, json.JSONDecodeError):
                self._sidecar_tracks = {}

    def _register_track(self, name: str, payload: dict[str, Any]) -> TrackHandle:
        # Respect GUI edits stored in `<scene.py>.tracks.json` when present so
        # Python meta-scripting conditionals react consistently with rendering.
        merged = self._sidecar_tracks.get(name, payload)
        merged = dict(merged)
        merged["id"] = name
        self.tracks[name] = merged
        return TrackHandle(self, name)

    def curve(
        self,
        name: str,
        keys: Iterable[tuple[Any, ...]],
        default_interp: str = "bezier",
        default_handle: str = "auto",
    ) -> TrackHandle:
        """Define an F-curve track from `(time, value[, interp[, handle_mode]])` keyframes."""
        parsed: list[dict[str, Any]] = []
        for item in keys:
            if isinstance(item, dict):
                t = float(item["time"])
                v = float(item["value"])
                interp = str(item.get("interp", default_interp))
                hmode = str(item.get("handle_mode", default_handle))
                in_h = list(item.get("in_handle", [-0.2, 0.0]))
                out_h = list(item.get("out_handle", [0.2, 0.0]))
            else:
                t = float(item[0])
                v = float(item[1])
                interp = str(item[2]) if len(item) > 2 else default_interp
                hmode = str(item[3]) if len(item) > 3 else default_handle
                in_h = [-0.2, 0.0]
                out_h = [0.2, 0.0]
            parsed.append(
                {
                    "time": t,
                    "value": v,
                    "interp": interp,
                    "handle_mode": hmode,
                    "in_handle": in_h,
                    "out_handle": out_h,
                }
            )
        parsed.sort(key=lambda k: k["time"])
        return self._register_track(name, {"id": name, "kind": "curve", "keys": parsed})

    def sample_fn(
        self,
        name: str,
        fn: Callable[[float], float],
        fps: float | None = None,
        start: float = 0.0,
    ) -> TrackHandle:
        """Sample a Python function/solver onto a uniform LUT track across `[start, duration]`."""
        hz = float(fps if fps is not None else self.fps_float)
        steps = max(2, int(round((self.duration - start) * hz)) + 1)
        values = [float(fn(start + i / hz)) for i in range(steps)]
        return self._register_track(
            name,
            {
                "id": name,
                "kind": "sampled",
                "start": float(start),
                "fps": hz,
                "values": values,
            },
        )

    def sample_values(
        self,
        name: str,
        values: Iterable[float],
        fps: float | None = None,
        start: float = 0.0,
    ) -> TrackHandle:
        """Store a precomputed sequence of solver samples as a dense `Sampled` track."""
        hz = float(fps if fps is not None else self.fps_float)
        vals = [float(v) for v in values]
        return self._register_track(
            name,
            {
                "id": name,
                "kind": "sampled",
                "start": float(start),
                "fps": hz,
                "values": vals,
            },
        )

    def audio(
        self,
        path: str,
        id: str | None = None,
        start: float = 0.0,
        offset: float = 0.0,
        gain: float = 1.0,
    ) -> str:
        """Attach an audio clip to the scene timeline (playback, FFT texture, MP4 muxing)."""
        clip_id = id or f"audio_{len(self.audio_clips)}"
        self.audio_clips.append(
            {
                "id": clip_id,
                "path": path,
                "start": float(start),
                "offset": float(offset),
                "gain": float(gain),
            }
        )
        return clip_id

    def _load_audio_cached(self, path: str | Path) -> tuple[int, list[float]]:
        p = Path(path)
        if not p.is_absolute():
            p = (self._base_dir / p).resolve()
        if p not in self._audio_cache:
            self._audio_cache[p] = _decode_audio_mono(p)
        return self._audio_cache[p]

    def audio_band(
        self,
        path: str | Path,
        name: str,
        lo_hz: float,
        hi_hz: float,
        attack: float = 0.012,
        release: float = 0.14,
        fps: float | None = None,
    ) -> TrackHandle:
        """Extract an envelope-smoothed FFT frequency band `[lo_hz, hi_hz]` into a `Sampled` track."""
        sr, mono = self._load_audio_cached(path)
        hz = float(fps if fps is not None else self.fps_float)
        steps = max(2, int(round(self.duration * hz)) + 1)
        fft_n = 1024
        k0 = max(1, min(int(math.floor(lo_hz * fft_n / sr)), fft_n // 2 - 1))
        k1 = max(k0 + 1, min(int(math.ceil(hi_hz * fft_n / sr)), fft_n // 2))
        raw = []
        for i in range(steps):
            center = int(round((i / hz) * sr))
            mags = _window_mags(mono, center, fft_n)
            energy = sum(m * m for m in mags[k0:k1])
            raw.append(math.sqrt(energy / (k1 - k0)))
        return self.sample_values(name, _envelope_smooth(raw, hz, attack, release), fps=hz)

    def audio_rms(
        self,
        path: str | Path,
        name: str,
        attack: float = 0.015,
        release: float = 0.14,
        fps: float | None = None,
    ) -> TrackHandle:
        """Extract normalized RMS loudness envelope from an audio clip into a `Sampled` track."""
        sr, mono = self._load_audio_cached(path)
        hz = float(fps if fps is not None else self.fps_float)
        steps = max(2, int(round(self.duration * hz)) + 1)
        half = 512
        n_mono = len(mono)
        raw = []
        for i in range(steps):
            center = int(round((i / hz) * sr))
            lo = max(0, center - half)
            hi = min(n_mono, center + half)
            if hi <= lo:
                raw.append(0.0)
            else:
                sq = sum(mono[k] * mono[k] for k in range(lo, hi))
                raw.append(math.sqrt(sq / (hi - lo)))
        return self.sample_values(name, _envelope_smooth(raw, hz, attack, release), fps=hz)

    def audio_onsets(
        self,
        path: str | Path,
        name: str,
        fps: float | None = None,
    ) -> TrackHandle:
        """Extract spectral-flux beat/onset transient pulses normalized to `[0, 1]`."""
        sr, mono = self._load_audio_cached(path)
        hz = float(fps if fps is not None else self.fps_float)
        steps = max(2, int(round(self.duration * hz)) + 1)
        fft_n = 1024
        prev = [0.0] * (fft_n // 2)
        flux = []
        for i in range(steps):
            center = int(round((i / hz) * sr))
            mags = _window_mags(mono, center, fft_n)
            f = sum(max(0.0, mags[k] - prev[k]) for k in range(1, fft_n // 2))
            prev = mags
            flux.append(f)
        spikes = []
        for i in range(len(flux)):
            lo = max(0, i - 6)
            hi = min(len(flux), i + 7)
            mean = sum(flux[lo:hi]) / (hi - lo)
            spikes.append(max(0.0, flux[i] - mean * 1.25))
        return self.sample_values(name, _envelope_smooth(spikes, hz, 0.004, 0.16), fps=hz)

    def cues(self, json_path: str | Path) -> dict[str, float]:
        """Load word/cue timestamps from a JSON mapping `{label: seconds}`."""
        p = Path(json_path)
        if not p.is_absolute():
            p = (self._base_dir / p).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items()}
        if isinstance(data, list):
            return {str(item["word"]): float(item["start"]) for item in data}
        raise ValueError(f"unsupported cue JSON shape in {p}")

    def shader(
        self,
        name: str,
        path: str,
        inputs: dict[str, NodeRef | str] | None = None,
        params: dict[str, Any] | None = None,
        entry: str | None = None,
    ) -> NodeRef:
        in_map = {k: (v.id if isinstance(v, NodeRef) else str(v)) for k, v in (inputs or {}).items()}
        param_map = {k: _to_param_expr(v) for k, v in (params or {}).items()}
        self.nodes.append(
            {
                "id": name,
                "kind": {
                    "Shader": {
                        "path": path,
                        "entry": entry,
                        "inputs": in_map,
                        "params": param_map,
                    }
                },
                "span": None,
            }
        )
        return NodeRef(name)

    def bloom(
        self,
        name: str,
        src: NodeRef | str,
        *,
        threshold: Any = 0.68,
        knee: Any = 0.45,
        spread: Any = 1.4,
        intensity: Any = 1.0,
    ) -> NodeRef:
        """Return a two-pass HDR halo layer for additive compositing."""
        horizontal = self.shader(
            f"{name}_h", "preset:bloom_h", inputs={"src": src},
            params={"threshold": threshold, "knee": knee, "spread": spread},
        )
        return self.shader(
            f"{name}_v", "preset:bloom_v", inputs={"src": horizontal},
            params={"spread": spread, "intensity": intensity},
        )

    def trails(
        self,
        name: str,
        src: NodeRef | str,
        *,
        decay: Any = 0.84,
        drift: Any = 0.004,
    ) -> NodeRef:
        """Accumulate a drifting trail, seeded with the first input frame."""
        prev = self.feedback(f"{name}_prev", name, init=src)
        return self.shader(
            name, "preset:trails", inputs={"cur": src, "prev": prev},
            params={"decay": decay, "drift": drift},
        )

    def composite(
        self,
        name: str,
        base: NodeRef | str,
        layers: Iterable[tuple[NodeRef | str, str, Any] | tuple[NodeRef | str, str]],
    ) -> NodeRef:
        blend_map = {
            "over": "Over",
            "add": "Add",
            "multiply": "Multiply",
            "screen": "Screen",
        }
        layer_list = []
        for layer in layers:
            src = layer[0].id if isinstance(layer[0], NodeRef) else str(layer[0])
            blend_key = str(layer[1]).lower()
            blend = blend_map.get(blend_key, layer[1])
            opacity = _to_param_expr(layer[2] if len(layer) > 2 else 1.0)
            layer_list.append({"source": src, "blend": blend, "opacity": opacity})
        base_id = base.id if isinstance(base, NodeRef) else str(base)
        self.nodes.append(
            {
                "id": name,
                "kind": {"Composite": {"base": base_id, "layers": layer_list}},
                "span": None,
            }
        )
        return NodeRef(name)

    def switch(
        self,
        name: str,
        selector: Any,
        cases: Iterable[NodeRef | str],
        default: NodeRef | str,
    ) -> NodeRef:
        case_ids = [c.id if isinstance(c, NodeRef) else str(c) for c in cases]
        def_id = default.id if isinstance(default, NodeRef) else str(default)
        self.nodes.append(
            {
                "id": name,
                "kind": {
                    "Switch": {
                        "selector": _to_param_expr(selector),
                        "cases": case_ids,
                        "default": def_id,
                    }
                },
                "span": None,
            }
        )
        return NodeRef(name)

    def text(
        self,
        name: str,
        content: str,
        size: Any = 36,
        pos: Any = (0.06, 0.08),
        color: Any = (0.94, 0.96, 1.0, 1.0),
        opacity: Any = 1.0,
        align: str = "left",
        reveal: Any = 1.0,
        font: str | None = None,
    ) -> NodeRef:
        self.nodes.append(
            {
                "id": name,
                "kind": {
                    "Text": {
                        "content": content,
                        "size": _to_param_expr(size),
                        "pos": _to_param_expr(pos),
                        "color": _to_param_expr(color),
                        "opacity": _to_param_expr(opacity),
                        "align": align,
                        "reveal": _to_param_expr(reveal),
                        "font": font,
                    }
                },
                "span": None,
            }
        )
        return NodeRef(name)

    def typst(
        self,
        name: str,
        source: str,
        ppi: float = 288.0,
        pos: Any = (0.5, 0.5),
        scale: Any = 1.0,
        opacity: Any = 1.0,
        align: str = "center",
        reveal: Any = 1.0,
    ) -> NodeRef:
        """Render cached Typst mathematics/markup onto a linear-HDR layer with reveal wipe."""
        self.nodes.append(
            {
                "id": name,
                "kind": {
                    "Typst": {
                        "source": source,
                        "ppi": float(ppi),
                        "pos": _to_param_expr(pos),
                        "scale": _to_param_expr(scale),
                        "opacity": _to_param_expr(opacity),
                        "align": align,
                        "reveal": _to_param_expr(reveal),
                    }
                },
                "span": None,
            }
        )
        return NodeRef(name)

    def overlay(
        self,
        name: str,
        path: str,
        pos: Any = (0.0, 0.0),
        scale: Any = 1.0,
        opacity: Any = 1.0,
    ) -> NodeRef:
        self.nodes.append(
            {
                "id": name,
                "kind": {
                    "Overlay": {
                        "path": path,
                        "pos": _to_param_expr(pos),
                        "scale": _to_param_expr(scale),
                        "opacity": _to_param_expr(opacity),
                    }
                },
                "span": None,
            }
        )
        return NodeRef(name)

    def feedback(
        self,
        name: str,
        source: NodeRef | str,
        init: NodeRef | str | None = None,
    ) -> NodeRef:
        src_id = source.id if isinstance(source, NodeRef) else str(source)
        init_id = init.id if isinstance(init, NodeRef) else init
        self.nodes.append(
            {
                "id": name,
                "kind": {"Feedback": {"source": src_id, "init": init_id}},
                "span": None,
            }
        )
        return NodeRef(name)

    def to_ir(self, output: NodeRef | str) -> dict[str, Any]:
        out_id = output.id if isinstance(output, NodeRef) else str(output)
        return {
            "schema_version": 1,
            "scene": {
                "width": self.width,
                "height": self.height,
                "fps": self.fps_ir,
                "duration": self.duration,
                "mode": self.mode,
            },
            "tracks": self.tracks,
            "audio": self.audio_clips,
            "nodes": self.nodes,
            "output": out_id,
        }

    def emit_cli(self, output: NodeRef | str) -> None:
        parser = argparse.ArgumentParser(description="Sheaf Python Scene Emitter")
        parser.add_argument(
            "--emit-ir",
            default="-",
            help="Write compiled Sheaf IR JSON to path or '-' for stdout",
        )
        args = parser.parse_args()
        payload = json.dumps(self.to_ir(output), indent=2)
        if args.emit_ir == "-":
            sys.stdout.write(payload)
        else:
            Path(args.emit_ir).write_text(payload, encoding="utf-8")
