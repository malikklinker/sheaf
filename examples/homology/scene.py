"""First homology of an annulus, followed by attaching a disk."""
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from sheaf import Scene

scene = Scene(width=768, height=1152, fps=24, duration=25, script_path=__file__)
scene.audio("cycles.wav")
mesh = scene.shader("surface", "surface.wgsl")
halo = scene.shader("halo", "preset:glow", inputs={"src": mesh},
                    params={"threshold": .32, "radius": 8., "intensity": 1.2})

# The two boundary circles have the same orientation. S is the annular 2-chain.
cards = [
    ("A cycle", r"partial a = 0",
     "Follow the pink edges around the hole.",
     "The path closes, so it has no endpoints."),
    ("Two cycles", r"partial a = partial b = 0",
     "The blue loop also winds once around the hole.",
     "Do they represent different classes?"),
    ("One class", r"partial S = b - a quad arrow.r quad [a] = [b]",
     "Add the triangles between the loops.",
     "Shared edges cancel, leaving the two rims."),
    ("Filling the hole", r'H_1 = frac(ker partial_1, "im" partial_2)',
     "Cycles in one class differ by a boundary.",
     "Now fill the pink loop with a disk."),
    ("No hole", r"partial D = a quad arrow.r quad [a] = [b] = 0",
     "The pink loop now bounds a disk.",
     "Both loops represent the zero class."),
]
chapter = scene.curve("chapter", [(5*i, float(i), "hold") for i in range(len(cards))])
fade = scene.sample_fn("fade", lambda t: min(1., (5 - t % 5)*3, (t % 5)*3))
plates = []
for i, (title, equation, first, second) in enumerate(cards):
    source = r"""
#set page(width: 768pt, height: 1152pt, margin: 0pt, fill: none)
#set text(font: "Libertinus Serif", fill: rgb("#faf8ff"))
#let pink = rgb("#ff86bb")
#let ice = rgb("#6adfff")
#show math.equation: set text(size: 45pt)
#place(top + center, dy: 54pt, text(size: 31pt, style: "italic", fill: rgb("#c4adf5"))[First homology])
#place(top + center, dy: 109pt, text(size: 78pt, weight: "bold")[TITLE])
#place(top + center, dy: 213pt)[$ EQUATION $]
#place(top + center, dy: 940pt, text(size: 32pt)[LINEONE])
#place(top + center, dy: 993pt, text(size: 32pt, fill: rgb("#d1cedf"))[LINETWO])
"""
    for token, color in (("a", "pink"), ("b", "ice")):
        equation = re.sub(rf"\b{token}\b", f"#text(fill: {color})[${token}$]", equation)
    source = (source.replace("TITLE", title).replace("EQUATION", equation)
              .replace("LINEONE", first).replace("LINETWO", second))
    for j in range(len(cards)):
        color = "#c4adf5" if i == j else "#4d475e"
        source += f'#place(top + left, dx: {276+j*46}pt, dy: 1080pt, line(length: 32pt, stroke: 3pt + rgb("{color}")))\n'
    plates.append(scene.typst(f"step_{i}", source, ppi=72, pos=(.5, 0.)))
caption = scene.switch("caption", chapter, plates, plates[0])
scene.emit_cli(scene.composite("film", mesh, [(halo, "add", .68), (caption, "over", fade)]))
