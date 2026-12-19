"""Twelve-second score. Run with Python 3 to rebuild the bundled mono master."""
from array import array
from math import exp, sin, tau
from pathlib import Path
import sys
import wave

rate = 24000
length = rate * 12
mix = [0.] * length


def chime(start, midi, level, decay, attack):
    pitch = 440 * 2 ** ((midi - 69) / 12)
    start = round(start * rate)
    for n in range(min(length, round(decay * rate * 9))):
        t = n / rate
        phase = pitch * tau * t
        env = exp(-t / decay) * (1 - exp(-t / attack))
        tone = sin(phase) + .45*sin(phase*1.002)
        tone += .35*sin(2*phase) + .18*env*sin(phase*3.01) + .12*env**3*sin(phase*5.04)
        mix[(start + n) % length] += level * env * tone


def write():
    for bar, (bass, low, high) in enumerate([
        (38, (57, 62), (74, 81, 76)),
        (35, (54, 61), (78, 74, 71)),
        (31, (50, 57), (71, 76, 74)),
        (33, (52, 59), (69, 73, 76)),
    ]):
        # Two soft attacks against three glass harmonics in each bar.
        chime(3*bar, bass, .44, 1.42, .16)
        for i, key in enumerate(low):
            chime(3*bar + 1.5*i, key, .22, .92, .035)
        for i, key in enumerate(high):
            chime(3*bar + i, key, .13 if i == 0 else .09, .68, .009)

    for delay, gain in [(0.375, .25), (.753, .16), (.131, .09), (.203, .09)]:
        tap = round(rate * delay)
        mix[:] = [x + gain*mix[i-tap] for i, x in enumerate(mix)]
    scale = 26000 / max(map(abs, mix))
    pcm = array("h", (round(scale*x) for x in mix))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(Path(__file__).with_name("winding.wav")), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


if __name__ == "__main__":
    write()
