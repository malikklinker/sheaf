struct HelmholtzParams {
    resolution: vec2<f32>,
    time: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    bass: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    mids: f32,
    // @default(0.3)
    // @range(0.0, 2.0)
    onset: f32,
    // @default(3.0)
    // @range(1.5, 6.0)
    mode_n: f32,
    // @default(0.0)
    // @range(-2.0, 2.0)
    osc_q: f32,
}

@group(0) @binding(0) var<uniform> params: HelmholtzParams;

fn eigenmode(p: vec2<f32>, m: f32, n: f32) -> f32 {
    let pi = 3.14159265;
    return cos(m * pi * p.x) * cos(n * pi * p.y) - cos(n * pi * p.x) * cos(m * pi * p.y);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let center = vec2<f32>(0.5, 0.555);
    let scale = 2.90;
    let p = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y) * scale;

    let n_base = floor(params.mode_n);
    let n_frac = fract(params.mode_n);
    let m0 = n_base + 1.0;
    let m1 = n_base + 2.0;

    // Coupled 2D Chladni standing-wave basis smoothly morphed by mode_n and RK4 osc_q
    let u0 = eigenmode(p, n_base, m0);
    let u1 = eigenmode(p, n_base + 1.0, m1 + 1.0);
    let u_twist = eigenmode(vec2<f32>(p.x + 0.14 * params.osc_q, p.y - 0.12 * sin(params.time * 1.4)), n_base + 2.0, n_base);
    let field = mix(u0, u1, smoothstep(0.1, 0.9, n_frac)) + 0.24 * params.osc_q * u_twist;

    // Analytic screen-space gradient magnitude for anti-aliased nodal curve thickness
    let df_dx = dpdx(field);
    let df_dy = dpdy(field);
    let grad = max(length(vec2<f32>(df_dx, df_dy)), 1e-4);
    let dist_px = abs(field) / grad;

    // Resonant membrane boundary mask comfortably clear of top Typst header and bottom HUD
    let r = length(p);
    let sq = max(abs(p.x), abs(p.y));
    let shape_r = mix(r, sq, 0.35);
    let dome = smoothstep(0.92, 0.68, shape_r);

    // Luminous zero-set nodal filaments + soft antinode electric plasma
    let line_core = exp(-dist_px * 0.65);
    let line_halo = exp(-dist_px * 0.15);
    let antinode = smoothstep(0.0, 1.5, abs(field));

    let gold = vec3<f32>(1.00, 0.84, 0.48);
    let amethyst = vec3<f32>(0.68, 0.45, 1.00);
    let cyan = vec3<f32>(0.22, 0.82, 1.00);
    let anti_col = mix(vec3<f32>(0.03, 0.02, 0.07), mix(amethyst, cyan, 0.5 + 0.5 * sin(params.time + field)), 0.16 + 0.18 * params.mids);

    var col = vec3<f32>(0.007, 0.008, 0.017);
    let nodal_col = mix(gold, vec3<f32>(1.0, 0.98, 0.94), line_core) * (1.05 + 0.50 * params.bass + 0.40 * params.onset);
    let membrane = anti_col * antinode + mix(amethyst, cyan, 0.4) * line_halo * 0.36 + nodal_col * line_core * 1.35;
    col += membrane * dome;

    // Fine boundary ring around the vibrating plate
    let border = exp(-abs(shape_r - 0.80) * 85.0);
    col += mix(amethyst, gold, 0.35) * border * (0.30 + 0.35 * params.bass);

    return vec4<f32>(col, 1.0);
}
