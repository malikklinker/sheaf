struct HamiltonParams {
    resolution: vec2<f32>,
    time: f32,
    // @default(0.0)
    // @range(-2.2, 2.2)
    osc_q: f32,
    // @default(0.0)
    // @range(-2.2, 2.2)
    osc_p: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    bass: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    highs: f32,
    // @default(0.3)
    // @range(0.0, 2.0)
    onset: f32,
}

@group(0) @binding(0) var audio_fft: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: HamiltonParams;

fn hamiltonian(q: f32, p: f32) -> f32 {
    return 0.5 * p * p - 0.5 * q * q + 0.25 * q * q * q * q;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let center = vec2<f32>(0.5, 0.56);
    let zoom = 3.15;
    let qp = vec2<f32>((uv.x - center.x) * aspect, -(uv.y - center.y)) * zoom;

    let q = qp.x;
    let p = qp.y;
    let h = hamiltonian(q, p);

    // Analytic gradient for smooth, alias-free iso-energy Hamiltonian contours
    let dh = max(length(vec2<f32>(dpdx(h), dpdy(h))), 1e-4);
    let iso_dist = abs(fract(h * 2.25 + 0.5) - 0.5) / max(dh * 2.25, 1e-3);
    let iso_line = exp(-iso_dist * 0.55) * smoothstep(2.0, 0.25, abs(h));
    let separatrix = exp(-abs(h) * 34.0);

    // Subtle background spectral glow sampled from audio_fft across q
    let spec_u = clamp(abs(q) / 2.2, 0.02, 0.96);
    let spec_energy = textureSampleLevel(audio_fft, samp, vec2<f32>(spec_u, 0.25), 0.0).r;

    // Symplectic phase flow dashes (dq/dt = p, dp/dt = q - q^3)
    let cell = fract(qp * 2.2) - 0.5;
    let base_pt = (floor(qp * 2.2) + 0.5) / 2.2;
    let vel = normalize(vec2<f32>(base_pt.y, base_pt.x - base_pt.x * base_pt.x * base_pt.x) + vec2<f32>(1e-5, 0.0));
    let proj = clamp(dot(cell, vel), -0.20, 0.20);
    let d_arrow = length(cell - vel * proj);
    let arrow = exp(-d_arrow * 38.0) * (0.20 + 0.60 * spec_energy);

    // Aperture mask keeping top Typst header and bottom HUD clean
    let vert_mask = smoothstep(0.24, 0.34, uv.y) * smoothstep(0.87, 0.78, uv.y);
    let horiz_mask = smoothstep(2.35, 1.45, abs(q));
    let aperture = vert_mask * horiz_mask;

    let indigo = vec3<f32>(0.18, 0.28, 0.76);
    let cyan = vec3<f32>(0.20, 0.80, 1.00);
    let amethyst = vec3<f32>(0.76, 0.45, 1.00);
    let ember = vec3<f32>(1.00, 0.58, 0.20);

    var col = vec3<f32>(0.007, 0.008, 0.018);
    let well_col = mix(indigo, cyan, smoothstep(-0.25, 0.45, h));
    col += (well_col * iso_line * (0.26 + 0.28 * spec_energy)
        + cyan * arrow * 0.22
        + amethyst * separatrix * (0.62 + 0.45 * params.bass)) * aperture;

    // Dual-well equilibrium centers (+/-1, 0) + saddle beacon (0, 0)
    let eq_l = exp(-length(qp - vec2<f32>(-1.0, 0.0)) * 22.0);
    let eq_r = exp(-length(qp - vec2<f32>(1.0, 0.0)) * 22.0);
    col += vec3<f32>(0.35, 0.85, 1.0) * (eq_l + eq_r) * 0.50;

    // Incandescent RK4 oscillator comet + trailing aura
    let state = vec2<f32>(params.osc_q, params.osc_p);
    let d_comet = length(qp - state);
    let comet_core = exp(-d_comet * 22.0);
    let comet_halo = exp(-d_comet * 5.2);
    let comet_col = mix(ember, vec3<f32>(1.0, 0.96, 0.88), comet_core) * (1.85 + 0.95 * params.onset + 0.45 * params.highs);
    col += comet_col * (comet_core * 1.65 + comet_halo * 0.45);

    return vec4<f32>(col, 1.0);
}
