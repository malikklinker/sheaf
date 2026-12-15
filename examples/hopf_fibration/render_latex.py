#!/usr/bin/env python3
"""Render Computer Modern LaTeX equation overlays to transparent RGBA8 PNGs."""

from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "overlays"

TEX_PREAMBLE = r"""\documentclass[12pt]{article}
\pagestyle{empty}
\usepackage{amsmath,amssymb}
\begin{document}
"""

TEX_POSTAMBLE = r"""
\end{document}
"""

OVERLAYS = {
    "hopf_header.png": r"\[ S^{1} \hookrightarrow S^{3} \xrightarrow{\;\pi\;} S^{2} \]",
    "hopf_equations.png": (
        r"\begin{gather*}"
        "\n"
        r"\begin{aligned}"
        "\n"
        r"\sigma^{-1}(x) &= \frac{(2x,\; \|x\|^2 - 1)}{1 + \|x\|^2} \in S^3 \subset \mathbb{C}^2 \\[6pt]"
        "\n"
        r"\pi(z_1, z_2) &= \big(2\operatorname{Re}(z_1\bar{z}_2),\; 2\operatorname{Im}(z_1\bar{z}_2),\; |z_1|^2 - |z_2|^2\big) \in S^2"
        "\n"
        r"\end{aligned}"
        "\n"
        r"\end{gather*}"
    ),
}


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    w, h = struct.unpack(">II", header[16:24])
    return w, h


def render_one(name: str, body: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sheaf_tex_") as tmp:
        tmp_dir = Path(tmp)
        tex_path = tmp_dir / "eq.tex"
        dvi_path = tmp_dir / "eq.dvi"
        raw_png = tmp_dir / "raw.png"
        out_png = OUT_DIR / name

        tex_path.write_text(TEX_PREAMBLE + body + TEX_POSTAMBLE, encoding="utf-8")

        subprocess.run(
            ["pdflatex", "-output-format=dvi", "-interaction=nonstopmode", "eq.tex"],
            cwd=tmp_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        subprocess.run(
            [
                "dvipng",
                "-D",
                "380",
                "-T",
                "tight",
                "-bg",
                "Transparent",
                "-fg",
                "rgb 1.0 1.0 1.0",
                "-o",
                str(raw_png),
                str(dvi_path),
            ],
            cwd=tmp_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        # Uniform ice-white RGB across all semi-transparent edge pixels + 8px padding
        subprocess.run(
            [
                "magick",
                str(raw_png),
                "-bordercolor",
                "none",
                "-border",
                "8",
                "-fill",
                "#e8f1ff",
                "-colorize",
                "100",
                f"PNG32:{out_png}",
            ],
            check=True,
        )
        w, h = png_size(out_png)
        print(f"Rendered {out_png}: {w}x{h}")


def main() -> None:
    for tool in ("pdflatex", "dvipng", "magick"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"missing required tool: {tool}")
    for name, body in OVERLAYS.items():
        render_one(name, body)


if __name__ == "__main__":
    main()
