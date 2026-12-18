"""Synthesize a crisp 6-second 24 kHz stereo rhythmic electronic beat (`beat.wav`)
for `examples/sonic_typst/` using pure Python stdlib (`math`, `struct`, `wave`).
"""

import math
from pathlib import Path
import random
import struct
import wave


def synth_beat(out_path: Path, duration: float = 6.0, sr: int = 24_000) -> None:
    rng = random.Random(42)
    n_frames = int(round(duration * sr))
    beat_sec = 0.5  # 120 BPM

    # Harmonic minor synth arpeggio chord degrees (Hz)
    arp = [196.0, 233.08, 293.66, 392.0, 466.16, 392.0, 349.23, 293.66]
    # Sub-bass progression per 2-beat measure
    roots = [49.0, 58.27, 43.65, 65.41]

    buf = bytearray()
    for i in range(n_frames):
        t = i / sr
        bar = int(t / (beat_sec * 2.0)) % len(roots)
        beat_idx = int(t / beat_sec)
        bt = t - beat_idx * beat_sec
        step16 = int(t / (beat_sec * 0.25))
        st = t - step16 * (beat_sec * 0.25)

        # 1. Punchy pitched sub-bass kick on every quarter beat (t = 0.0, 0.5, 1.0, ...)
        kick_freq = roots[bar] + 155.0 * math.exp(-bt * 28.0)
        kick_phase = 2.0 * math.pi * (roots[bar] * bt + (155.0 / 28.0) * (1.0 - math.exp(-bt * 28.0)))
        kick = math.sin(kick_phase) * math.exp(-bt * 7.2) * 0.72

        # 2. Crisp off-beat snare / clap noise burst on odd beats (beat_idx % 2 == 1)
        snare = 0.0
        if beat_idx % 2 == 1:
            n = rng.uniform(-1.0, 1.0)
            tone = math.sin(2.0 * math.pi * 210.0 * bt) * math.exp(-bt * 22.0)
            snare = (0.36 * n * math.exp(-bt * 19.0) + 0.22 * tone)

        # 3. 16th-note shimmering hi-hat ticks
        hat = rng.uniform(-1.0, 1.0) * math.exp(-st * 45.0) * (0.14 if step16 % 2 == 1 else 0.06)

        # 4. Wide stereo detuned harmonic arpeggio synth
        f0 = arp[step16 % len(arp)] * (1.0 if (beat_idx // 4) % 2 == 0 else 1.12246)
        arp_env = math.exp(-st * 9.5) * (0.85 if step16 % 4 == 0 else 0.55)
        synth_l = (
            math.sin(2.0 * math.pi * (f0 * 0.996) * t)
            + 0.45 * math.sin(2.0 * math.pi * (f0 * 2.003) * t)
        ) * 0.22 * arp_env
        synth_r = (
            math.sin(2.0 * math.pi * (f0 * 1.004) * t)
            + 0.45 * math.sin(2.0 * math.pi * (f0 * 1.997) * t)
        ) * 0.22 * arp_env

        # Gentle fade-out at the very end
        fade = min(1.0, (duration - t) * 4.0) if t > duration - 0.25 else 1.0
        l = max(-0.98, min(0.98, (kick + snare + hat + synth_l) * fade))
        r = max(-0.98, min(0.98, (kick + snare + hat + synth_r) * fade))

        buf.extend(struct.pack("<hh", int(l * 32767.0), int(r * 32767.0)))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "beat.wav"
    synth_beat(target)
    print(f"Generated {target} ({target.stat().st_size} bytes)")
