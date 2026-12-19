struct CinemaGradeParams {
    resolution: vec2<f32>,
    // @default(0.0020)
    // @range(0.0, 0.01)
    chroma: f32,
    // @default(0.28)
    // @range(0.0, 1.0)
    vignette: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: CinemaGradeParams;

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let delta = uv - vec2<f32>(0.5);
    let r2 = dot(delta, delta);
    let ca_shift = delta * (params.chroma * r2 * 2.2);

    let r = textureSampleLevel(src, samp, clamp(uv + ca_shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
    let g = textureSampleLevel(src, samp, uv, 0.0).g;
    let b = textureSampleLevel(src, samp, clamp(uv - ca_shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).b;

    var col = vec3<f32>(r, g, b);

    // Gentle optical vignette preserving pure obsidian darks.
    let vig = clamp(1.0 - params.vignette * smoothstep(0.18, 0.72, r2), 0.25, 1.0);
    col *= vig;

    // Shadow-only blue-noise-like dither avoids banding in faint corona falloff.
    let peak = max(col.r, max(col.g, col.b));
    if peak > 0.0002 && peak < 0.06 {
        let px = uv * params.resolution;
        let dither = (hash12(px) - 0.5) / 255.0;
        col = max(col + vec3<f32>(dither), vec3<f32>(0.0));
    }

    return vec4<f32>(col, 1.0);
}
