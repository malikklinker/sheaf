"""Synthesize a 10-second 24 kHz stereo 3-act soundtrack (`soundtrack.wav`)
for `examples/harmonic_explainer/` using pure Python stdlib.

Act I  (0.0 - 3.5s): Pure pulse + overtone partials (Fourier Spectrum -> Time Domain)
Act II (3.5 - 7.0s): Resonant fifth & minor-9th swells (2D Helmholtz Eigenmodes)
Act III(7.0 -10.0s): Crystalline arpeggio climax resolving on Dmin9 (Hamiltonian Phase Space)
"""

import math
from pathlib import Path
import random
import struct
import wave


def synth_soundtrack(out_path: Path, duration: float = 10.0, sr: int = 24_000) -> None:
    rng = random.Random(2026)
    n_frames = int(round(duration * sr))
    beat_sec = 0.5  # 120 BPM

    buf = bytearray()
    for i in range(n_frames):
        t = i / sr
        beat_idx = int(t / beat_sec)
        bt = t - beat_idx * beat_sec
        step16 = int(t / (beat_sec * 0.25))
        st = t - step16 * (beat_sec * 0.25)

        # Crossfaded act gains so harmonic beds evolve organically across transitions
        g1 = max(0.0, min(1.0, 1.0 - max(0.0, t - 3.15) / 0.45))
        g2 = max(0.0, min(1.0, min((t - 3.15) / 0.45, 1.0 - max(0.0, t - 6.65) / 0.45))) if t >= 3.15 else 0.0
        g3 = max(0.0, min(1.0, (t - 6.65) / 0.45)) if t >= 6.65 else 0.0

        # Act-aligned root bass note (D2=73.42, A1=55.00, Bb1=58.27, C2=65.41)
        if t < 3.5:
            root = 73.42 if (beat_idx // 4) % 2 == 0 else 55.00
        elif t < 7.0:
            bar2 = int((t - 3.5) / 1.15) % 3
            root = [58.27, 65.41, 73.42][bar2]
        else:
            root = 73.42 if t > 8.75 else (65.41 if beat_idx % 4 >= 2 else 58.27)

        # Sub kick transient on every quarter beat (strong bass anchor)
        kick_phase = 2.0 * math.pi * (root * bt + (135.0 / 26.0) * (1.0 - math.exp(-bt * 26.0)))
        kick = math.sin(kick_phase) * math.exp(-bt * 6.8) * 0.62

        # Crisp percussive snare on odd beats
        snare = 0.0
        if beat_idx % 2 == 1:
            noise = rng.uniform(-1.0, 1.0)
            snare_tone = math.sin(2.0 * math.pi * 220.0 * bt) * math.exp(-bt * 22.0)
            snare = 0.28 * noise * math.exp(-bt * 18.0) + 0.18 * snare_tone

        # Fine 16th-note air hat ticks
        hat = rng.uniform(-1.0, 1.0) * math.exp(-st * 44.0) * (0.12 if step16 % 2 == 1 else 0.05)

        # Act I harmonic overtone bell stack (clear FFT peaks)
        act1_l = 0.0
        act1_r = 0.0
        if g1 > 1e-4:
            partials = [293.66, 440.0, 698.46, 880.0, 1318.51]
            env = math.exp(-st * 6.5) * (0.85 if step16 % 2 == 0 else 0.45)
            for idx_p, freq in enumerate(partials):
                w = 0.16 / (1.0 + 0.55 * idx_p)
                det = 0.997 if idx_p % 2 == 0 else 1.003
                act1_l += math.sin(2.0 * math.pi * freq * det * t) * w * env * g1
                act1_r += math.sin(2.0 * math.pi * freq / det * t) * w * env * g1

        # Act II resonant Chladni drone pad (fifth + minor 9th swells)
        act2_l = 0.0
        act2_r = 0.0
        if g2 > 1e-4:
            chord = [root * 2.0, root * 3.0, root * 4.0, root * 5.99]
            pulse = 0.65 + 0.35 * math.sin(2.0 * math.pi * 2.0 * t)
            for idx_c, freq in enumerate(chord):
                det_l = freq * (1.0 - 0.0025 * (idx_c + 1))
                det_r = freq * (1.0 + 0.0025 * (idx_c + 1))
                act2_l += math.sin(2.0 * math.pi * det_l * t) * 0.13 * pulse * g2
                act2_r += math.sin(2.0 * math.pi * det_r * t) * 0.13 * pulse * g2

        # Act III crystalline Hamiltonian arpeggio resolving to Dmin9
        act3_l = 0.0
        act3_r = 0.0
        if g3 > 1e-4:
            arp = [293.66, 349.23, 440.0, 523.25, 659.25, 523.25, 440.0, 349.23]
            f_arp = arp[step16 % len(arp)]
            arp_env = math.exp(-st * 8.5) * (0.95 if step16 % 4 == 0 else 0.65)
            pad_f = [146.83, 220.0, 329.63, 349.23]
            pad_l = sum(math.sin(2.0 * math.pi * (pf * 0.997) * t) for pf in pad_f) * 0.085
            pad_r = sum(math.sin(2.0 * math.pi * (pf * 1.003) * t) for pf in pad_f) * 0.085
            act3_l += (
                (math.sin(2.0 * math.pi * (f_arp * 0.996) * t) + 0.4 * math.sin(2.0 * math.pi * (f_arp * 2.0) * t))
                * 0.19
                * arp_env
                + pad_l
            ) * g3
            act3_r += (
                (math.sin(2.0 * math.pi * (f_arp * 1.004) * t) + 0.4 * math.sin(2.0 * math.pi * (f_arp * 2.0) * t))
                * 0.19
                * arp_env
                + pad_r
            ) * g3

        fade = min(1.0, (duration - t) / 0.75) if t > duration - 0.75 else 1.0
        fade_in = min(1.0, t / 0.05) if t < 0.05 else 1.0
        gain = fade * fade_in

        l = max(-0.96, min(0.96, (kick + snare + hat + act1_l + act2_l + act3_l) * gain))
        r = max(-0.96, min(0.96, (kick + snare + hat + act1_r + act2_r + act3_r) * gain))
        buf.extend(struct.pack("<hh", int(l * 32767.0), int(r * 32767.0)))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "soundtrack.wav"
    synth_soundtrack(target)
    print(f"Generated {target} ({target.stat().st_size} bytes)")
