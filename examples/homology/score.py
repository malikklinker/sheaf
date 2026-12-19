"""Render the original five-phrase score using only Python's standard library."""
from array import array
from math import exp, sin, tau
from pathlib import Path
import sys
import wave

rate = 24000
samples = [0.] * (25 * rate)


def note(at, key, level, decay, attack=.016):
    start = int(rate * at)
    omega = tau * 440 * 2**((key-69)/12)
    for i in range(min(len(samples)-start, int(rate*decay*7))):
        t = i / rate
        x = omega * t
        env = (1-exp(-t/attack)) * exp(-t/decay)
        tone = sin(x) + .54*sin(1.0016*x) + .32*sin(2*x) + .22*env*sin(3.007*x)
        samples[start+i] += level * tone * env


for bar, (root, motif) in enumerate([
    (38, [62, 69, 76, 78]), (35, [62, 69, 76, 81]),
    (31, [59, 66, 74, 78]), (33, [61, 69, 71, 76]),
    (38, [62, 69, 78, 86]),
]):
    at = 5*bar
    note(at, root, .56, 2.7, .28)
    note(at, root+19, .19, 2., .16)
    for i, key in enumerate(motif):
        note(at+i*.625+.05, key, .24-i*.023, 1.28)
    if bar < 4:
        note(at+3.125, motif[2], .12, .91)
        note(at+3.75, motif[1], .14, .84)
        note(at+4.375, motif[0]+12, .09, .72)

for offset, gain in [(.46875, .24), (.9375, .13), (.083, .12)]:
    delay = round(offset*rate)
    for i in range(delay, len(samples)):
        samples[i] += gain*samples[i-delay]
gain = 24500/max(map(abs, samples))
pcm = array('h', (round(gain*s*min(1., (len(samples)-i)/rate)**2) for i,s in enumerate(samples)))
if sys.byteorder == "big":
    pcm.byteswap()
with wave.open(str(Path(__file__).with_name("cycles.wav")), "wb") as out:
    out.setparams((1, 2, rate, 0, "NONE", ""))
    out.writeframes(pcm.tobytes())
