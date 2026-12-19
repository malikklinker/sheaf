"""Generate a reproducible 12-second synthetic controller take and stereo cue."""
import argparse
import json
import math
from pathlib import Path
import struct
import wave


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    hz, rate, duration = 120, 48000, 12
    bpm = 120
    beat = 60 / bpm
    times = [i / hz for i in range(duration * hz + 1)]
    knob = [0.48 - 0.39 * math.cos(math.tau * t / 6) for t in times]
    bass = [math.exp(-13 * (t % beat)) for t in times]
    audio = folder / "demo.wav"
    take = folder / "demo.json"
    # Bass hits and upper partials follow the same gesture as the contours.
    intervals = (0, 7, 12, 15, 19, 15, 12, 7)
    with audio.open("xb") as out, wave.open(out, "wb") as wav:
        wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        frames = bytearray()
        for i in range(rate * duration):
            t = i / rate
            u = t % beat
            f = 110 * 2 ** (intervals[int(t / beat) % len(intervals)] / 12)
            pan = knob[i * hz // rate]
            hit = 0.52 * math.exp(-13 * u) * math.sin(math.tau * (55 * u - 0.48 * math.exp(-70 * u)))
            chime = 0.32 * math.exp(-6 * u) * (math.sin(math.tau * f * u) +
                                             0.25 * math.sin(math.tau * 3 * f * u))
            fade = 32000 * min(1, u * 500, (beat - u) * 100, (duration - t) * 2)
            frames.extend(struct.pack("<hh", int(fade * (hit + chime * (1 - pan))),
                                      int(fade * (hit + chime * pan))))
        wav.writeframes(frames)
    with take.open("x", encoding="utf-8") as out:
        json.dump({"version": 1, "hz": hz, "inputs": {"knob": knob, "bass": bass},
                   "audio": audio.name}, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new or empty directory for demo.json and demo.wav")
    generate(parser.parse_args().folder)
