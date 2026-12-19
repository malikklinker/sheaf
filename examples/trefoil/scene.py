"""A torus knot, its winding numbers and their common period."""
from math import sin, tau
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sheaf import Scene

scene = Scene(width=864, height=1440, fps=30, duration=12, script_path=__file__)
scene.audio("winding.wav")
tilt = scene.sample_fn("tilt", lambda t: 0.32 + 0.83*sin(tau*t/12))
width = scene.curve("spread", [(0, .84), (1.5, 1.02), (4.5, .52), (6, .84),
                               (7.5, 1.06), (10.5, .60), (12, .84)])
silk = scene.shader("silk", "silk.wgsl", params={"tilt": tilt, "spread": width})
light = scene.shader("light", "light.wgsl", inputs={"silk": silk})
plate = scene.typst("plate", r"""
#set page(width: 864pt, height: 1440pt, margin: 0pt, fill: none)
#set text(font: "Libertinus Serif", fill: rgb("#fff1d9"))
#let gold = rgb("#ffae65")
#let ice = rgb("#71e6d7")
#place(top + center, dy: 78pt, text(size: 100pt, weight: "bold")[Trefoil #text(style: "italic", fill: gold)[knot]])
#place(top + center, dy: 222pt, text(size: 45pt)[$ T(#text(fill: gold)[2], #text(fill: ice)[3]) $])
#place(top + center, dy: 1184pt, text(size: 49pt)[$
 x + i y = (2 + cos #text(fill: ice)[3]t) e^(#text(fill: gold)[2]i t) \
 z = sin #text(fill: ice)[3]t
$])
""", ppi=72, pos=(.5, 0.))
scene.emit_cli(scene.composite("print", light, [(plate, "over")]))
