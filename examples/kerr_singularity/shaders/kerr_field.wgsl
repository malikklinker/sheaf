struct KerrParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.45)
    // @range(0.0, 6.2832)
    cam_orbit: f32,
    // @default(0.14)
    // @range(-0.45, 0.75)
    cam_incl: f32,
    // @default(15.0)
    // @range(8.0, 22.0)
    cam_dist: f32,
    // @default(0.85)
    // @range(0.0, 2.5)
    flare: f32,
    // @default(0.86)
    // @range(0.0, 1.0)
    spin: f32,
    // @default(1.0)
    // @range(0.3, 2.5)
    exposure: f32,
}

@group(0) @binding(0) var<uniform> params: KerrParams;

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn ign(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 4; i += 1) {
        sum += amp * noise3(p);
        p = p * 2.13 + vec3<f32>(13.1, 7.7, 19.3);
        amp *= 0.5;
    }
    return sum;
}

fn plasma_palette(temp: f32, doppler: f32) -> vec3<f32> {
    let deep_red = vec3<f32>(0.34, 0.03, 0.14);
    let copper = vec3<f32>(0.92, 0.19, 0.05);
    let gold = vec3<f32>(1.45, 0.68, 0.20);
    let white_hot = vec3<f32>(2.15, 2.05, 2.40);

    var c = mix(deep_red, copper, smoothstep(0.06, 0.36, temp));
    c = mix(c, gold, smoothstep(0.32, 0.72, temp));
    c = mix(c, white_hot, smoothstep(0.70, 1.15, temp));

    // Relativistic Doppler frequency shift: blueshifted approaching edge vs redshifted receding tail.
    let blue_shift = vec3<f32>(0.68, 0.96, 1.55);
    let red_shift = vec3<f32>(1.28, 0.52, 0.56);
    let shift = clamp((doppler - 1.0) * 0.85, -1.0, 1.0);
    let tint = select(
        mix(vec3<f32>(1.0), red_shift, -shift),
        mix(vec3<f32>(1.0), blue_shift, shift),
        shift >= 0.0,
    );
    return c * tint;
}

fn background_sky(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let plane = exp(-abs(d.y * 0.92 + d.x * 0.22) * 5.8);
    let mw = fbm(d * 6.0 + vec3<f32>(2.1, -1.3, 4.7));
    let neb = vec3<f32>(0.012, 0.016, 0.048) * plane * smoothstep(0.35, 0.90, mw);
    let neb_warm = vec3<f32>(0.028, 0.008, 0.036) * plane * pow(mw, 2.8);

    let cell = floor(d * 210.0);
    let h = hash31(cell);
    var stars = vec3<f32>(0.0);
    if h > 0.9942 {
        let local = fract(d * 210.0) - vec3<f32>(0.5);
        let dist2 = dot(local, local);
        let sparkle = exp(-dist2 * 44.0) * smoothstep(0.9942, 0.9999, h);
        let hue = fract(h * 173.3);
        let tint = mix(vec3<f32>(0.65, 0.84, 1.40), vec3<f32>(1.35, 0.92, 0.68), hue);
        stars = tint * sparkle * 1.85;
    }
    return neb + neb_warm + stars;
}

fn trace_ray(ro: vec3<f32>, rd_in: vec3<f32>, jitter: f32) -> vec3<f32> {
    var p = ro;
    var v = normalize(rd_in);
    let h_vec = cross(p, v);
    let h2 = dot(h_vec, h_vec);

    var accum = vec3<f32>(0.0);
    var trans = 1.0;
    var min_r = 100.0;
    var escaped = false;
    var captured = false;

    for (var step = 0; step < 165; step += 1) {
        let r2 = dot(p, p);
        let r = sqrt(max(r2, 1e-6));
        min_r = min(min_r, r);

        if r < 1.04 {
            captured = true;
            break;
        }
        if r > 28.0 && step > 10 {
            escaped = true;
            break;
        }

        // Null geodesic gravitational deflection + subtle Kerr frame-dragging curl.
        let r5 = r2 * r2 * r;
        let drag_axis = vec3<f32>(0.0, 1.0, 0.0);
        let grav = -1.52 * h2 * p / max(r5, 1e-4);
        let frame_drag = params.spin * 0.44 * cross(drag_axis, p) / max(r2 * r2, 1e-3);

        var dt = clamp(r * 0.052, 0.022, 0.36);
        if abs(p.y) < 0.65 && r < 12.0 {
            dt = min(dt, clamp(abs(p.y) * 0.36 + 0.020, 0.020, 0.14));
        }
        if step == 0 {
            dt *= (0.45 + 0.55 * jitter);
        }

        v = normalize(v + (grav + frame_drag) * dt);
        let p_mid = p + v * (0.5 * dt);
        p += v * dt;

        // Volumetric relativistic accretion disk in equatorial xz plane (r in [2.05, 11.2]).
        let rho = length(p_mid.xz);
        if rho > 1.98 && rho < 11.4 {
            let half_h = 0.042 + 0.022 * pow(max(rho - 1.98, 0.0), 0.72);
            let ay = abs(p_mid.y);
            if ay < half_h * 2.6 {
                let vert = exp(-pow(ay / half_h, 2.0));
                let inner_fade = smoothstep(1.98, 2.42, rho);
                let outer_fade = 1.0 - smoothstep(6.8, 11.2, rho);
                let radial_env = inner_fade * outer_fade;

                if radial_env * vert > 0.004 {
                    let phi = atan2(p_mid.z, p_mid.x);
                    let omega = 2.35 / pow(max(rho, 1.5), 1.35);
                    let spiral = phi + omega * params.time + 3.35 * log(max(rho, 1.0));

                    // High-contrast spiral plasma striations + sheared magnetic arcs.
                    let coord = vec3<f32>(rho * 2.1, cos(spiral) * 2.8, sin(spiral) * 2.8)
                        + vec3<f32>(0.0, p_mid.y * 5.0, params.time * 0.14);
                    let n1 = fbm(coord);
                    let ring_wave = 0.5 + 0.5 * sin(rho * 4.4 - spiral * 2.0 + n1 * 4.2);
                    let ridge = 1.0 - abs(noise3(coord * 2.6 + vec3<f32>(n1 * 2.2)) * 2.0 - 1.0);
                    let filament = pow(clamp(n1 * 0.52 + ridge * 0.42 + ring_wave * 0.28, 0.0, 1.25), 2.15);

                    // Coronal hotspot wave modulated by Python RK4 `flare_pulse` track.
                    let wave_front = pow(0.5 + 0.5 * cos(spiral * 2.0 - params.time * 1.3), 2.0);
                    let flare_gain = 0.72 + params.flare * (0.28 + 0.65 * wave_front * inner_fade);

                    // Relativistic Doppler beaming along orbital velocity.
                    let orb_dir = vec3<f32>(-p_mid.z, 0.0, p_mid.x) / max(rho, 1e-4);
                    let beta = sqrt(0.58 / max(rho, 1.45));
                    let cos_a = dot(v, orb_dir);
                    let doppler = clamp(1.0 / max(1.0 - cos_a * beta, 0.28), 0.36, 2.30);
                    let beam = pow(doppler, 2.45);

                    let radial_heat = pow(clamp(1.0 - (rho - 2.0) / 8.8, 0.0, 1.0), 1.55);
                    let temp = radial_heat * (0.42 + 0.82 * filament) * (0.62 + 0.42 * doppler);
                    let plasma_col = plasma_palette(temp, doppler);

                    let density = radial_env * vert * (0.14 + 1.45 * filament);
                    let emit = plasma_col * density * beam * flare_gain * 0.92;

                    let alpha = 1.0 - exp(-density * dt * 2.4);
                    accum += trans * emit * dt * 1.35;
                    trans *= (1.0 - alpha);
                    if trans < 0.015 {
                        break;
                    }
                }
            }
        }
    }

    // Only rays that escape (or graze outside the shadow) receive the thin photon-sphere ring & sky;
    // rays captured inside r < 1.04 stay pure obsidian black behind foreground plasma!
    var color = accum;
    if escaped && trans > 0.005 {
        // Razor-sharp critical Einstein / photon ring around grazing minimum radius ~ 1.48 - 1.65
        let photon_ring = exp(-pow(max(min_r - 1.48, 0.0) / 0.14, 2.0));
        let outer_halo = exp(-max(min_r - 1.48, 0.0) * 3.8) * 0.35;
        let p_tang = normalize(vec3<f32>(-p.z, 0.0, p.x) + vec3<f32>(1e-5, 0.0, 0.0));
        let dop = clamp(1.0 / max(1.0 - dot(v, p_tang) * 0.52, 0.35), 0.45, 2.15);
        let ring_tint = mix(vec3<f32>(0.95, 0.28, 0.62), vec3<f32>(0.78, 1.18, 2.35), clamp((dop - 0.6) * 0.75, 0.0, 1.0));
        let ring_emit = ring_tint * (photon_ring * 2.6 + outer_halo) * (0.65 + 0.65 * params.flare) * pow(dop, 1.6);

        color += trans * (background_sky(v) + ring_emit);
    } else if captured {
        // Tiny razor rim right at the grazing shadow boundary so silhouette edge stays velvety black.
        color += vec3<f32>(0.0);
    }

    return color * params.exposure;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let px = uv * params.resolution;
    let jitter = ign(px);

    let ca = cos(params.cam_orbit);
    let sa = sin(params.cam_orbit);
    let ci = cos(params.cam_incl);
    let si = sin(params.cam_incl);
    let ro = vec3<f32>(sa * ci, si, ca * ci) * params.cam_dist;

    let look = normalize(-ro);
    let right = normalize(cross(look, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, look);
    let fov_scale = 0.44;

    let rgss = array<vec2<f32>, 4>(
        vec2<f32>(-0.375, -0.125),
        vec2<f32>( 0.125, -0.375),
        vec2<f32>( 0.375,  0.125),
        vec2<f32>(-0.125,  0.375),
    );

    let inv_res = vec2<f32>(1.0) / max(params.resolution, vec2<f32>(1.0));
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < 4; i += 1) {
        let suv = uv + rgss[i] * inv_res;
        let ndc = (suv - vec2<f32>(0.5, 0.5)) * vec2<f32>(aspect, -1.0) * 2.0;
        let rd = normalize(look + (right * ndc.x + up * ndc.y) * fov_scale);
        sum += trace_ray(ro, rd, fract(jitter + f32(i) * 0.25));
    }

    return vec4<f32>(sum * 0.25, 1.0);
}
