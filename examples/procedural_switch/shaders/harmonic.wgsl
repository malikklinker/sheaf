struct HarmonicParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.5)
    // @range(-3.2, 3.2)
    phase: f32,
    // @default(0.7)
    // @range(0.0, 2.5)
    energy: f32,
    // @default(5.0)
    // @range(2.0, 14.0)
    lobes: f32,
}

@group(0) @binding(0) var<uniform> params: HarmonicParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let p = (uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(aspect, 1.0) * 2.4;

    let r = length(p);
    let theta = atan2(p.y, p.x);

    // Chladni / spherical harmonic nodal contours modulated by the Python ODE pendulum angle.
    let spin = theta - params.phase * 0.65;
    let m = floor(params.lobes);
    let field = cos(m * spin) * sin(r * 4.8 - params.time * 1.4)
        + 0.45 * sin((m - 2.0) * spin + r * 2.9);

    let crest = exp(-abs(field) * (5.5 - 1.8 * clamp(params.energy, 0.0, 1.5)));
    let core = exp(-r * r * 1.6) * (0.35 + 0.65 * params.energy);

    let bg = vec3<f32>(0.010, 0.012, 0.024);
    let cyan = vec3<f32>(0.22, 0.88, 1.75) * crest * (0.55 + 0.75 * params.energy);
    let indigo = vec3<f32>(0.42, 0.25, 1.20) * core;
    let rim = vec3<f32>(0.95, 0.55, 0.28) * pow(max(field, 0.0), 3.0) * 0.45;

    return vec4<f32>(bg + cyan + indigo + rim, 1.0);
}
