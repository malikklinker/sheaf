struct PrismParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.0)
    // @range(-3.2, 3.2)
    twist: f32,
    // @default(0.8)
    // @range(0.0, 2.5)
    energy: f32,
}

@group(0) @binding(0) var<uniform> params: PrismParams;

fn rot2(a: f32) -> mat2x2<f32> {
    let c = cos(a);
    let s = sin(a);
    return mat2x2<f32>(vec2<f32>(c, s), vec2<f32>(-s, c));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let q0 = (uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(aspect, 1.0) * 2.2;
    let q = rot2(params.twist * 0.45 + params.time * 0.22) * q0;

    // Hyperbolic caustics / prism lattice branch for high-energy beat.
    var z = q * 1.15;
    var orbit = 0.0;
    for (var i = 0; i < 4; i += 1) {
        z = abs(z) / max(dot(z, z), 0.18) - vec2<f32>(0.85 + 0.18 * sin(params.twist), 0.72);
        z = rot2(0.45 + 0.12 * params.energy) * z;
        orbit += exp(-4.5 * abs(length(z) - 0.68));
    }

    let bg = vec3<f32>(0.008, 0.006, 0.016);
    let e = clamp(params.energy, 0.2, 1.6);
    let magenta = vec3<f32>(0.92, 0.16, 0.56) * orbit * 0.11 * (0.45 + 0.45 * e);
    let cyan = vec3<f32>(0.14, 0.62, 1.15) * pow(max(orbit - 0.8, 0.0), 1.4) * 0.09;
    let gold = vec3<f32>(1.15, 0.72, 0.22) * pow(orbit * 0.12, 2.2);

    return vec4<f32>(bg + magenta + cyan + gold, 1.0);
}
