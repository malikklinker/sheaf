struct HopfParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.0)
    // @range(0.0, 6.2831853)
    iso_angle: f32,
    // @default(0.0)
    // @range(0.0, 6.2831853)
    cam_orbit: f32,
    // @default(0.020)
    // @range(0.006, 0.045)
    filament_width: f32,
    // @default(0.36)
    // @range(0.0, 1.5)
    membrane_glow: f32,
    // @default(1.38)
    // @range(0.4, 3.0)
    exposure: f32,
}

@group(0) @binding(0) var<uniform> params: HopfParams;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn rot2(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

/// Inverse stereographic projection R³ -> S³ ⊂ C²:
/// sigma^-1(x) = (2x, |x|^2 - 1) / (1 + |x|^2).
fn inv_stereo(x: vec3<f32>) -> vec4<f32> {
    let r2 = dot(x, x);
    let inv_d = 1.0 / (1.0 + r2);
    return vec4<f32>(2.0 * x * inv_d, (r2 - 1.0) * inv_d);
}

/// Periodic 2π SO(4) isometry on S³ creating bounded stereographic turning-inside-out.
fn rotate_s3(q_in: vec4<f32>, alpha: f32) -> vec4<f32> {
    var q = q_in;
    let yw0 = rot2(vec2<f32>(q.y, q.w), 0.30);
    q.y = yw0.x;
    q.w = yw0.y;

    let zw0 = rot2(vec2<f32>(q.z, q.w), 0.18);
    q.z = zw0.x;
    q.w = zw0.y;

    let xw = rot2(vec2<f32>(q.x, q.w), 0.28 * sin(alpha));
    q.x = xw.x;
    q.w = xw.y;

    let yz = rot2(vec2<f32>(q.y, q.z), 0.28 * cos(alpha));
    q.y = yz.x;
    q.z = yz.y;

    return q;
}

/// Hopf projection S³ -> S²:
/// pi(z1, z2) = (2 Re(z1 z2*), 2 Im(z1 z2*), |z1|^2 - |z2|^2).
fn hopf_map(q: vec4<f32>) -> vec3<f32> {
    let px = 2.0 * (q.x * q.z + q.y * q.w);
    let py = 2.0 * (q.y * q.z - q.x * q.w);
    let pz = (q.x * q.x + q.y * q.y) - (q.z * q.z + q.w * q.w);
    return normalize(vec3<f32>(px, py, pz));
}

fn s2_geodesic_angle(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return 2.0 * asin(clamp(0.5 * length(a - b), 0.0, 1.0));
}

/// Returns (world_dist_to_fiber, snapped_phi) for one Hopf torus latitude shell.
fn shell_dist(
    p: vec3<f32>,
    phi: f32,
    theta: f32,
    count: f32,
    offset: f32,
    scale: f32,
) -> vec2<f32> {
    let step_a = TAU / count;
    let idx = round((phi - offset) / step_a);
    let target_phi = offset + idx * step_a;
    let st = sin(theta);
    let target_p = vec3<f32>(st * cos(target_phi), st * sin(target_phi), cos(theta));
    let ang = s2_geodesic_angle(p, target_p);
    return vec2<f32>(ang * scale, target_phi);
}

struct VolSample {
    emit: vec3<f32>,
    density: f32,
    min_d: f32,
}

fn eval_volume(x: vec3<f32>, ray_t: f32, px_cone: f32, approx_dt: f32) -> VolSample {
    let r2 = dot(x, x);
    let r_len = sqrt(r2);
    let env = exp(-0.088 * r2) * smoothstep(5.75, 3.85, r_len);

    let q = rotate_s3(inv_stereo(x), params.iso_angle);
    let p = hopf_map(q);
    let phi = atan2(p.y, p.x);

    // Stereographic + Hopf conformal factor |d(pi o sigma^-1)|^-1 = (1 + |x|^2)/4.
    let scale = 0.25 * (1.0 + r2);
    let iso = params.iso_angle;

    let d0 = shell_dist(p, phi, 0.50, 12.0, iso, scale);
    let d1 = shell_dist(p, phi, 0.96, 18.0, -iso * 0.5, scale);
    let d2 = shell_dist(p, phi, 1.44, 22.0, iso * 0.5 + 0.1428, scale);
    let d3 = shell_dist(p, phi, 1.88, 16.0, -iso + 0.1963, scale);

    let min_d = min(min(d0.x, d1.x), min(d2.x, d3.x));

    // Strictly 2π-periodic U(1) fiber phase so trig(fiber_phase) is C^∞ along every circle.
    let fiber_phase = atan2(q.y, q.x) + atan2(q.w, q.z);
    let w_base = params.filament_width * (1.0 + 0.08 * r2);
    // Analytic cone-tracing footprint (world radius of a pixel at depth `ray_t`).
    let px_world = px_cone * ray_t;
    let cone2 = (1.25 * px_world) * (1.25 * px_world);

    var emit = vec3<f32>(0.0);
    var density = 0.0;

    // Shell 0: Inner molten champagne-gold torus
    {
        let w = w_base * 1.05;
        let w_eff = sqrt(w * w + cone2);
        let energy = w / w_eff;
        let core = exp(-pow(d0.x / w_eff, 2.0)) * energy;
        let halo = 0.14 / (1.0 + pow(d0.x / (w_eff * 3.1), 2.0));
        let pulse = 0.52 + 0.48 * pow(0.5 + 0.5 * cos(fiber_phase - 2.0 * iso), 4.0);
        let col = mix(vec3<f32>(1.45, 0.66, 0.14), vec3<f32>(1.85, 1.08, 0.34), 0.5 + 0.5 * sin(2.0 * d0.y + fiber_phase));
        emit += col * (core * 2.15 + halo * 0.65) * pulse;
        density += core * 1.10 + halo * 0.22;
    }

    // Shell 1: Mid electric glacial-cyan Clifford torus
    {
        let w = w_base * 0.96;
        let w_eff = sqrt(w * w + cone2);
        let energy = w / w_eff;
        let core = exp(-pow(d1.x / w_eff, 2.0)) * energy;
        let halo = 0.14 / (1.0 + pow(d1.x / (w_eff * 3.1), 2.0));
        let pulse = 0.52 + 0.48 * pow(0.5 + 0.5 * cos(fiber_phase - 2.0 * iso + 1.2), 4.0);
        let col = mix(vec3<f32>(0.06, 0.84, 1.48), vec3<f32>(0.22, 1.24, 1.68), 0.5 + 0.5 * sin(2.0 * d1.y + fiber_phase));
        emit += col * (core * 1.90 + halo * 0.60) * pulse;
        density += core * 0.95 + halo * 0.20;
    }

    // Shell 2: Outer sweeping violet-magenta torus
    {
        let w = w_base * 0.88;
        let w_eff = sqrt(w * w + cone2);
        let energy = w / w_eff;
        let core = exp(-pow(d2.x / w_eff, 2.0)) * energy;
        let halo = 0.13 / (1.0 + pow(d2.x / (w_eff * 3.1), 2.0));
        let pulse = 0.52 + 0.48 * pow(0.5 + 0.5 * cos(fiber_phase - 2.0 * iso + 2.4), 4.0);
        let col = mix(vec3<f32>(0.72, 0.18, 1.42), vec3<f32>(1.42, 0.16, 0.62), 0.5 + 0.5 * sin(2.0 * d2.y + fiber_phase));
        emit += col * (core * 1.75 + halo * 0.56) * pulse;
        density += core * 0.85 + halo * 0.18;
    }

    // Shell 3: Outer sapphire-indigo veil arches
    {
        let w = w_base * 0.72;
        let w_eff = sqrt(w * w + cone2);
        let energy = w / w_eff;
        let core = exp(-pow(d3.x / w_eff, 2.0)) * energy;
        let halo = 0.11 / (1.0 + pow(d3.x / (w_eff * 3.2), 2.0));
        let pulse = 0.50 + 0.50 * pow(0.5 + 0.5 * cos(fiber_phase - 2.0 * iso + 3.6), 4.0);
        let col = mix(vec3<f32>(0.16, 0.34, 1.22), vec3<f32>(0.48, 0.24, 1.32), 0.5 + 0.5 * sin(2.0 * d3.y + fiber_phase));
        emit += col * (core * 1.35 + halo * 0.46) * pulse;
        density += core * 0.65 + halo * 0.15;
    }

    // Iridescent volumetric Clifford torus membrane bridging the shells.
    if params.membrane_glow > 0.001 {
        let theta_p = acos(clamp(p.z, -1.0, 1.0));
        let theta_mem = 1.22 + 0.16 * sin(3.0 * phi - iso);
        let d_mem = abs(theta_p - theta_mem) * scale;
        let px_sig = 1.4 * px_world;
        let dt_sig = 0.65 * approx_dt;
        let sigma = sqrt(0.055 * 0.055 + px_sig * px_sig + dt_sig * dt_sig);
        let sheet = exp(-pow(d_mem / sigma, 2.0));
        let iri = 0.5 + 0.5 * cos(3.0 * phi + fiber_phase - iso + vec3<f32>(0.0, 2.094, 4.188));
        let mem_col = mix(vec3<f32>(0.08, 0.55, 1.05), vec3<f32>(0.80, 0.28, 1.05), iri.x);
        emit += mem_col * sheet * (0.26 * params.membrane_glow);
        density += sheet * (0.14 * params.membrane_glow);
    }

    return VolSample(emit * env, density * env, min_d);
}

fn trace_hopf(
    uv_sample: vec2<f32>,
    aspect: f32,
    ro: vec3<f32>,
    forward: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    focal: f32,
    px_cone: f32,
) -> vec3<f32> {
    let ndc = vec2<f32>((uv_sample.x - 0.545) * aspect, 0.468 - uv_sample.y) * 2.0;
    let rd = normalize(forward * focal + right * ndc.x + up * ndc.y);

    let bound_r = 5.8;
    let b = dot(ro, rd);
    let c = dot(ro, ro) - bound_r * bound_r;
    let disc = b * b - c;
    if disc <= 0.0 {
        return vec3<f32>(0.0);
    }

    let sqrt_d = sqrt(disc);
    var t = max(-b - sqrt_d, 0.05);
    let t_max = min(-b + sqrt_d, 13.5);

    var dt = 0.03;
    var accum = vec3<f32>(0.0);
    var trans = 1.0;

    for (var i = 0; i < 155; i += 1) {
        if t >= t_max || trans < 0.012 {
            break;
        }
        let pos = ro + rd * t;
        let sample = eval_volume(pos, t, px_cone, dt);
        dt = clamp(0.010 + 0.28 * sample.min_d, 0.010, 0.16);

        accum += trans * sample.emit * dt;
        trans *= exp(-0.32 * sample.density * dt);
        t += dt;
    }

    return accum;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let inv_res = vec2<f32>(1.0) / max(params.resolution, vec2<f32>(1.0));
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);

    let az = params.cam_orbit + 0.55;
    let elev = 0.34 + 0.22 * sin(params.cam_orbit);
    let radius = 6.70;
    let ro = vec3<f32>(
        radius * cos(elev) * cos(az),
        radius * sin(elev),
        radius * cos(elev) * sin(az),
    );
    let look_at = vec3<f32>(0.0, 0.0, 0.0);
    let forward = normalize(look_at - ro);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    let focal = 2.04;
    let px_cone = 1.0 / (max(params.resolution.y, 1.0) * focal);

    // 2x2 Rotated-Grid Supersampling (4x RGSS) eliminates sub-pixel filament stair-stepping.
    let s0 = trace_hopf(uv + vec2<f32>(-0.375, -0.125) * inv_res, aspect, ro, forward, right, up, focal, px_cone);
    let s1 = trace_hopf(uv + vec2<f32>(0.125, -0.375) * inv_res, aspect, ro, forward, right, up, focal, px_cone);
    let s2 = trace_hopf(uv + vec2<f32>(0.375, 0.125) * inv_res, aspect, ro, forward, right, up, focal, px_cone);
    let s3 = trace_hopf(uv + vec2<f32>(-0.125, 0.375) * inv_res, aspect, ro, forward, right, up, focal, px_cone);

    let hdr = 0.25 * (s0 + s1 + s2 + s3) * params.exposure;
    return vec4<f32>(hdr, 1.0);
}
