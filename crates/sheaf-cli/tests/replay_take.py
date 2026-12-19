"""Compare a recorded Python signal feeding a feedback shader across CLI paths."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from sheaf import Scene


def check(cli: Path, root: Path) -> None:
    scene = Scene(width=64, height=64, duration=1, fps=24, signal_hz=120,
                  script_path=root / "scene.py")
    knob = scene.input("knob", 0.0)
    step = (knob.smooth(0.03) * 0.1).named("step")
    prev = scene.feedback("prev", "state")
    out = scene.shader("state", "step.wgsl", inputs={"prev": prev}, params={"gain": step})
    (root / "step.wgsl").write_text("""
struct Params { gain: f32 }
@group(0) @binding(0) var prev: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let old = textureLoad(prev, vec2<i32>(0, 0), 0);
    return vec4<f32>(old.r + params.gain, uv, 1.);
}
""")
    (root / "take.json").write_text(json.dumps({
        "version": 1, "hz": 120, "inputs": {"knob": [0.0] * 3 + [1.0] * 8 + [0.2] * 30}
    }))
    scene.replay("take.json")
    (root / "scene.json").write_text(json.dumps(scene.to_ir(out)))

    def render(command: str, *args: str) -> None:
        subprocess.run([cli, command, "scene.json", "--backend", "all",
                        "--allow-software", *args], cwd=root, check=True)

    render("render-range", "--end", "8", "--output-dir", "frames")
    reference = [p.read_bytes() for p in sorted((root / "frames").glob("*.png"))]
    assert len(reference) == len(set(reference)) == 8
    for frame in [7, 2, 5]:
        render("render-frame", "--frame", str(frame), "--replay", "--output", "still.png")
        assert (root / "still.png").read_bytes() == reference[frame]
    render("render-frame", "--frame", "7", "--output", "cold.png")
    assert (root / "cold.png").read_bytes() != reference[7]


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        check(Path(sys.argv[1]).resolve(), Path(temp))
