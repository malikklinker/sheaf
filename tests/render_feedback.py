"""Exercise feedback, replay, MP4 trimming and switch pruning with Mesa software GL."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check(cli: Path, root: Path) -> None:
    (root / "feedback.sheaf").write_text(
        'scene 64x64 @ 24fps, duration 1s\n\n'
        'prev = feedback(state)\n'
        'state = shader("step.wgsl", prev: prev)\n'
    )
    (root / "step.wgsl").write_text("""
@group(0) @binding(0) var prev: texture_2d<f32>;
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let old = textureLoad(prev, vec2<i32>(0, 0), 0);
    return vec4<f32>(old.r + 0.1, uv, 1.);
}
""")

    def render(command: str, *args: str, node: str = "prev") -> None:
        subprocess.run(
            [cli, command, "feedback.sheaf", "--node", node,
             "--backend", "gl", "--allow-software", *args],
            cwd=root, check=True,
        )

    render("render-range", "--end", "4", "--output-dir", "frames")
    frames = [p.read_bytes() for p in sorted((root / "frames").glob("*.png"))]
    assert len(frames) == len(set(frames)) == 4
    render("render-frame", "--frame", "0", "--output", "source.png", node="state")
    assert (root / "source.png").read_bytes() == frames[1]
    render("render-frame", "--frame", "3", "--replay", "--output", "still.png")
    assert (root / "still.png").read_bytes() == frames[3]
    render("render-frame", "--frame", "3", "--output", "reset.png")
    assert (root / "reset.png").read_bytes() == frames[0]
    render("export", "--start", "2", "--end", "4", "--replay",
           "--output", "result.mp4", "--encoder", "libx264")
    count = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", "result.mp4"],
        cwd=root, text=True,
    )
    assert int(count) == 2


def check_switch(cli: Path, root: Path) -> None:
    (root / "switch.sheaf").write_text("""
scene 64x64 @ 24fps, duration 1s
branch = curve(0s: 0.0 hold, 0.5s: 1.0 hold)
a = shader("red.wgsl")
b = shader("blue.wgsl")
out = switch(branch, a, b, default: a)
""")
    for name, color in [("red", "1.,0.,0."), ("blue", "0.,0.,1.")]:
        (root / f"{name}.wgsl").write_text(
            "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {"
            f"return vec4<f32>({color}, 1.); }}"
        )
    for frame in (0, 12):
        report = subprocess.check_output(
            [cli, "render-frame", "switch.sheaf", "--backend", "gl", "--allow-software",
             "--frame", str(frame), "--output", f"switch-{frame}.png"],
            cwd=root, text=True,
        )
        assert "Passes: 2," in report, report
    assert (root / "switch-0.png").read_bytes() != (root / "switch-12.png").read_bytes()


def check_ribbons(cli: Path, root: Path) -> None:
    """Two additive strips must match a reference fullscreen pass."""
    (root / "strips.sheaf").write_text(
        'scene 64x64 @ 24fps, duration 1s\n'
        'strips = shader("strips.wgsl")\n'
        'reference = shader("reference.wgsl")\n'
    )
    (root / "strips.wgsl").write_text("""
// @ribbons(1, 2)
struct V { @builtin(position) pos: vec4f, @location(0) color: vec3f }
@vertex fn vs(@builtin(vertex_index) i:u32, @builtin(instance_index) j:u32) -> V {
    let p = vec2f(f32(i%2u), f32(i/2u))*2.-1.;
    return V(vec4f(p,0.,1.),vec3f(f32(j),1.-f32(j),0.));
}
@fragment fn fs_main(v:V) -> @location(0) vec4f { return vec4f(v.color,1.); }
""")
    (root / "reference.wgsl").write_text("""
@fragment fn fs_main(@location(0) uv:vec2f) -> @location(0) vec4f {
    return vec4f(1.,1.,0.,1.);
}
""")
    for node in ("strips", "reference"):
        subprocess.run([cli, "render-frame", "strips.sheaf", "--node", node,
                        "--output", node + ".png", "--backend", "gl", "--allow-software"],
                       cwd=root, check=True)
    assert (root / "strips.png").read_bytes() == (root / "reference.png").read_bytes()


def check_presets(cli: Path, root: Path) -> None:
    """A preset graph must render identically after exporting its passes to disk."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from sheaf import Scene

    (root / "spot.wgsl").write_text("""
@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
    let spot = select(0., 4., distance(uv, vec2f(0.3, 0.6)) < 0.1);
    return vec4f(spot, spot, spot, 1.);
}
""")
    scene = Scene(width=64, height=64, fps=24, duration=1)
    source = scene.shader("spot", "spot.wgsl")
    trails = scene.trails("echo", source)
    bloom = scene.bloom("halo", trails, spread=1.2)
    glow = scene.shader("glow", "preset:glow", inputs={"src": trails})
    streak = scene.shader("flare", "preset:streak", inputs={"src": trails})
    lit = scene.composite("lit", trails, [(layer, "add") for layer in (bloom, glow, streak)])
    grade = scene.shader("grade", "preset:grade", inputs={"src": lit})
    out = scene.shader("out", "preset:cinema_grade", inputs={"src": grade})
    graph = scene.to_ir(out)

    def render(label: str) -> bytes:
        (root / "fx.json").write_text(json.dumps(graph))
        subprocess.run([cli, "render-frame", "fx.json", "--backend", "gl", "--allow-software",
                        "--frame", "1", "--replay", "--output", label + ".png"],
                       cwd=root, check=True)
        return (root / (label + ".png")).read_bytes()

    embedded = render("embedded")
    graph["output"] = source.id
    assert embedded != render("unprocessed")
    graph["output"] = out.id
    for node in graph["nodes"]:
        shader = node["kind"].get("Shader")
        if shader and shader["path"].startswith("preset:"):
            name = shader["path"].removeprefix("preset:")
            shader["path"] = name + ".wgsl"
            (root / shader["path"]).write_bytes(subprocess.check_output([cli, "presets", name]))
    assert embedded == render("exported")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(sys.argv[1]).resolve(), Path(directory))
        check_switch(Path(sys.argv[1]).resolve(), Path(directory))
        check_ribbons(Path(sys.argv[1]).resolve(), Path(directory))
        check_presets(Path(sys.argv[1]).resolve(), Path(directory))
