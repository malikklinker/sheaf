#!/usr/bin/env python3
"""Builds offline Piper neural narration, ambient bed, and synced homology.sheaf timeline."""

import argparse
from array import array
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

DEFAULT_VOICE = Path("/home/malikk/Projects/lemma-rs/.lemma-cache/tts/voices/en_US-ljspeech-medium.onnx")
SAMPLE_RATE = 48_000
INTRO_PAD_S = 0.8
GAP_PAD_S = 1.2
OUTRO_PAD_S = 1.5

CHAPTERS = [
    {
        "id": "ch0",
        "title": "1. From Homotopy to Holes",
        "formula": "π₁(X): loops up to continuous deformation",
        "narration": (
            "In point-set topology, we care about continuous maps and open sets. "
            "Algebraic topology asks a sharper question: when can one space be continuously deformed into another? "
            "To detect a hole in a plane, you lasso it with loops anchored at a base point. "
            "A cyan loop off to the side shrinks smoothly down to a point, so it is trivial. "
            "But a magenta loop wrapped around the missing puncture catches on the hole and cannot shrink away. "
            "The fundamental group, pi one, classifies loops up to homotopy."
        ),
    },
    {
        "id": "ch1",
        "title": "2. Why π₁ Gets Hard",
        "formula": "π₁(S¹ ∨ S¹) = ⟨a, b⟩   (ab ≠ ba)",
        "narration": (
            "The fundamental group is wonderfully geometric, yet it quickly turns into a nightmare to compute. "
            "On a simple figure eight made of two loops, tracing loop A then loop B is not homotopic to tracing B then A. "
            "Pi one is non-abelian, and higher-dimensional spheres have homotopy groups that remain unsolved to this day. "
            "So mathematicians made a brilliant trade: replace messy non-commutative loops with linear algebra, "
            "where paths add cleanly like vectors, and the order no longer tangles the calculation."
        ),
    },
    {
        "id": "ch2",
        "title": "3. Simplices, Chains, and χ",
        "formula": "C₂ → C₁ → C₀   |   χ = V − E + F",
        "narration": (
            "To bring linear algebra in, we triangulate our space out of simple building blocks called simplices: "
            "zero-simplices are vertices, one-simplices are oriented edges, and two-simplices are oriented triangles. "
            "Taking formal integer sums of these building blocks gives the chain groups C zero, C one, and C two. "
            "And remember the Euler characteristic, V minus E plus F? "
            "It turns out that alternating sum is really just the alternating dimensions of this chain complex."
        ),
    },
    {
        "id": "ch3",
        "title": "4. The Boundary Operator ∂",
        "formula": "∂₁ ∘ ∂₂ = 0   ⇒   im(∂₂) ⊆ ker(∂₁)",
        "narration": (
            "Next comes the heart of homology: the boundary operator, partial. "
            "Applying partial two to a filled triangle extracts its three oriented boundary edges, running head to tail around the perimeter. "
            "Now apply partial one to those three edges: each edge contributes plus one at its head and minus one at its tail. "
            "At every single vertex, one head meets one tail and cancels to zero. "
            "The boundary of a boundary is always zero, so every boundary is automatically a closed cycle."
        ),
    },
    {
        "id": "ch4",
        "title": "5. Homology: Cycles mod Boundaries",
        "formula": "Hₖ(X) = ker(∂ₖ) / im(∂ₖ₊₁)   |   χ = β₀ − β₁ + β₂",
        "narration": (
            "Now we can isolate genuine holes using pure algebra. "
            "A closed loop with no endpoints sits in the kernel of partial one; we call it a cycle. "
            "On a filled disk on the left, any closed loop is the boundary of the triangles inside it, so it lives in the image of partial two and dies in the quotient. "
            "On a punctured annulus on the right, the loop around the center is a cycle that bounds nothing, giving first homology Z. "
            "And the alternating sum of those Betti numbers equals V minus E plus F, explaining why chi is a topological invariant."
        ),
    },
    {
        "id": "ch5",
        "title": "6. Cohomology: Measuring Cycles",
        "formula": "Hᵏ(X) = ker(δᵏ) / im(δᵏ⁻¹)   |   ⟨α, c⟩ = ∮ α",
        "narration": (
            "To reach cohomology, we dualize chains into cochains: linear functions that take an edge and return a number, just like integrating a vector field along a path. "
            "Dualizing reverses the arrows, turning the boundary operator into the coboundary delta. "
            "In a radial gradient field, the loop integral around the hole always cancels back to zero. "
            "But a swirling vortex field around the puncture is closed—its curl vanishes locally—yet integrating it around the hole climbs cleanly to two pi. "
            "Cohomology measures obstructions using detectors rather than chains."
        ),
    },
    {
        "id": "ch6",
        "title": "7. Cohomology's Superpower: The Cup Product",
        "formula": "α ∪ β ≠ 0 ∈ H²(T²)   |   T² vs S² ∨ S¹ ∨ S¹",
        "narration": (
            "At first glance, cohomology might seem like homology read backwards. "
            "Its superpower is that functions can be multiplied pointwise, giving cohomology a ring multiplication called the cup product. "
            "On the torus on the left, the meridian alpha and the longitude beta cross transversely at a single point, so alpha cup beta is nonzero in H two. "
            "Meanwhile, a sphere wedged with two separate circles on the right has the exact same homology groups as the torus, "
            "yet its loops never intersect, so its cup product vanishes—proving the two spaces cannot be homotopy equivalent."
        ),
    },
]


def synthesize_piper(voice, text: str, wav_path: Path, length_scale: float = 1.04) -> None:
    from piper import SynthesisConfig

    with wave.open(str(wav_path), "wb") as out:
        voice.synthesize_wav(
            text,
            out,
            syn_config=SynthesisConfig(
                length_scale=length_scale,
                noise_scale=0.55,
                noise_w_scale=0.65,
            ),
        )


def normalize_pcm(wav_in: Path) -> array:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(wav_in),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=8",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    samples = array("h")
    samples.frombytes(proc.stdout)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def build_ambient_bed(total_samples: int) -> list[float]:
    """Generates a gentle, consonant Dmaj9 / Bm7 / Gmaj7 / Asus4 ambient pad at ~-28 dB."""
    chords = [
        (146.83, 220.00, 277.18, 329.63),  # Dmaj9
        (123.47, 185.00, 220.00, 293.66),  # Bm7
        (98.00, 146.83, 246.94, 293.66),   # Gmaj7
        (110.00, 164.81, 220.00, 293.66),  # Asus4
    ]
    chord_len = 8.0
    fade_in = int(1.5 * SAMPLE_RATE)
    fade_out = int(2.0 * SAMPLE_RATE)
    out = [0.0] * total_samples
    tau = 2.0 * math.pi

    for i in range(total_samples):
        t = i / SAMPLE_RATE
        c_pos = t / chord_len
        idx0 = int(c_pos) % len(chords)
        idx1 = (idx0 + 1) % len(chords)
        blend = c_pos - math.floor(c_pos)
        # Smooth crossfade in the final 1.5s of each chord
        mix_t = max(0.0, min(1.0, (blend - 0.8) / 0.2))
        mix_t = mix_t * mix_t * (3.0 - 2.0 * mix_t)

        val0 = sum(math.sin(tau * f * t) for f in chords[idx0]) * 0.25
        val1 = sum(math.sin(tau * f * t) for f in chords[idx1]) * 0.25
        val = val0 * (1.0 - mix_t) + val1 * mix_t

        env = 1.0
        if i < fade_in:
            env = i / max(fade_in, 1)
        elif i > total_samples - fade_out:
            env = max(0.0, (total_samples - i) / max(fade_out, 1))
        out[i] = val * 0.038 * env

    return out


def format_sheaf(cues: list[dict], total_duration: float) -> str:
    lines = [
        f"scene 1280x720 @ 60fps, duration {total_duration:.3f}s",
        "",
        "# Chapter index (stepped u32 keyframes aligned to Piper neural narration)",
    ]
    chap_kfs = ["0.000s: 0u"]
    for i, c in enumerate(cues[1:], start=1):
        chap_kfs.append(f"{c['start']:.3f}s: {i}u")
    lines.append(f"chapter = keyframes({', '.join(chap_kfs)})")

    prog_kfs = ["0.000s: 0.0"]
    for c in cues:
        s = c["start"]
        e = c["end"]
        if s > 0.01:
            prog_kfs.append(f"{s:.3f}s: 0.0")
        prog_kfs.append(f"{max(s + 0.05, e - 0.05):.3f}s: 1.0")
    lines.append(f"progress = keyframes({', '.join(prog_kfs)})")

    fade_kfs = ["0.000s: 0.0"]
    for i, c in enumerate(cues):
        s = c["start"]
        e = c["end"]
        fade_in_end = min(s + 0.45, (s + e) * 0.5)
        fade_out_start = max(fade_in_end + 0.05, e - 0.45)
        if i > 0:
            fade_kfs.append(f"{s:.3f}s: 0.0 ease smoothstep")
        fade_kfs.append(f"{fade_in_end:.3f}s: 1.0 ease smoothstep")
        fade_kfs.append(f"{fade_out_start:.3f}s: 1.0")
        fade_kfs.append(f"{e:.3f}s: 0.0 ease smoothstep")
    fade_kfs.append(f"{total_duration:.3f}s: 0.0")
    lines.append(f"fade = keyframes({', '.join(fade_kfs)})")
    lines.append("")

    for c in cues:
        cid = c["id"]
        s = c["start"]
        e = c["end"]
        fi = min(s + 0.45, (s + e) * 0.5)
        fo = max(fi + 0.05, e - 0.45)
        op_kfs = [
            "0.000s: 0.0",
            f"{s:.3f}s: 0.0",
            f"{fi:.3f}s: 1.0 ease smoothstep",
            f"{fo:.3f}s: 1.0",
            f"{e:.3f}s: 0.0 ease smoothstep",
            f"{total_duration:.3f}s: 0.0",
        ]
        lines.append(f"{cid}_op = keyframes({', '.join(op_kfs)})")

    lines.append("")
    lines.append(
        'field = shader("shaders/topology_visuals.wgsl", chapter: chapter, progress: progress, fade: fade)'
    )
    lines.append(
        'glow = shader("shaders/bloom.wgsl", src: field, threshold: 0.90, radius: 7.0, intensity: 0.75)'
    )
    lines.append("")

    comp_layers = ["field", "glow: add"]
    for c in cues:
        cid = c["id"]
        t_esc = c["title"].replace('"', '\\"')
        f_esc = c["formula"].replace('"', '\\"')
        lines.append(
            f'{cid}_title = text("{t_esc}", size: 38.0, pos: [0.045, 0.045], color: [0.92, 0.96, 1.0, 1.0], opacity: {cid}_op)'
        )
        lines.append(
            f'{cid}_eq = text("{f_esc}", size: 28.0, pos: [0.045, 0.895], color: [0.76, 0.90, 1.0, 1.0], opacity: {cid}_op)'
        )
        comp_layers.append(f"{cid}_title: over @ {cid}_op")
        comp_layers.append(f"{cid}_eq: over @ {cid}_op")

    lines.append("")
    lines.append(f"out = composite({', '.join(comp_layers)})")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-model", type=Path, default=DEFAULT_VOICE)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/malikk/Projects/sheaf/out/algebraic_topology"),
    )
    parser.add_argument(
        "--sheaf-out",
        type=Path,
        default=Path("/home/malikk/Projects/sheaf/examples/algebraic_topology/homology.sheaf"),
    )
    args = parser.parse_args()

    from piper import PiperVoice
    from piper.config import PiperConfig
    import onnxruntime

    if not args.voice_model.is_file():
        raise FileNotFoundError(f"Piper voice missing: {args.voice_model}")

    sess_opts = onnxruntime.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    cfg = json.loads(Path(str(args.voice_model) + ".json").read_text())
    voice = PiperVoice(
        session=onnxruntime.InferenceSession(
            str(args.voice_model), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        ),
        config=PiperConfig.from_dict(cfg),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mixed_pcm = [0.0] * int(INTRO_PAD_S * SAMPLE_RATE)
    cursor_s = INTRO_PAD_S
    cues = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, ch in enumerate(CHAPTERS):
            raw_wav = tmp_dir / f"{ch['id']}.wav"
            print(f"Synthesizing {ch['id']}: {ch['title']}...", flush=True)
            synthesize_piper(voice, ch["narration"], raw_wav)
            pcm = normalize_pcm(raw_wav)
            dur_s = len(pcm) / SAMPLE_RATE

            start_s = cursor_s
            end_s = start_s + dur_s
            cues.append(
                {
                    "id": ch["id"],
                    "title": ch["title"],
                    "formula": ch["formula"],
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "duration": round(dur_s, 3),
                    "mid_frame": int(round(((start_s + end_s) * 0.5) * 60)),
                }
            )
            mixed_pcm.extend(s / 32768.0 for s in pcm)
            pad_s = GAP_PAD_S if idx + 1 < len(CHAPTERS) else OUTRO_PAD_S
            mixed_pcm.extend([0.0] * int(pad_s * SAMPLE_RATE))
            cursor_s = end_s + pad_s

    total_duration = len(mixed_pcm) / SAMPLE_RATE
    bed = build_ambient_bed(len(mixed_pcm))
    final_samples = array("h")
    for s, b in zip(mixed_pcm, bed):
        clamped = max(-0.98, min(0.98, s + b))
        final_samples.append(int(clamped * 32767.0))

    narration_wav = args.out_dir / "narration.wav"
    with wave.open(str(narration_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        if sys.byteorder != "little":
            final_samples.byteswap()
        w.writeframes(final_samples.tobytes())

    cues_path = args.out_dir / "cues.json"
    cues_path.write_text(
        json.dumps({"total_duration": round(total_duration, 3), "chapters": cues}, indent=2) + "\n"
    )
    sheaf_text = format_sheaf(cues, total_duration)
    args.sheaf_out.parent.mkdir(parents=True, exist_ok=True)
    args.sheaf_out.write_text(sheaf_text)

    print(f"Wrote {narration_wav} ({total_duration:.2f}s)")
    print(f"Wrote {cues_path}")
    print(f"Wrote {args.sheaf_out}")


if __name__ == "__main__":
    main()
