struct TopoParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0u)
    chapter: u32,
    // @default(0.0)
    progress: f32,
    // @default(1.0)
    fade: f32,
}

@group(0) @binding(0) var<uniform> u: TopoParams;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// Palette (linear HDR space; crests > 1.0 trigger downstream bloom)
const COL_BG_INNER: vec3<f32> = vec3<f32>(0.022, 0.032, 0.068);
const COL_BG_OUTER: vec3<f32> = vec3<f32>(0.007, 0.011, 0.024);
const COL_GRID: vec3<f32> = vec3<f32>(0.045, 0.068, 0.130);
const COL_CYAN: vec3<f32> = vec3<f32>(0.22, 1.15, 1.75);
const COL_MAGENTA: vec3<f32> = vec3<f32>(1.65, 0.28, 1.05);
const COL_GOLD: vec3<f32> = vec3<f32>(1.85, 1.35, 0.25);
const COL_EMERALD: vec3<f32> = vec3<f32>(0.25, 1.45, 0.85);
const COL_SLATE: vec3<f32> = vec3<f32>(0.28, 0.36, 0.54);
const COL_WHITE: vec3<f32> = vec3<f32>(0.90, 0.94, 1.00);

fn aa_stroke(d: f32, half_w: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(half_w - px, half_w + px, abs(d));
}

fn aa_fill(d: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(-px, px, d);
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_arrow(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, head_len: f32, px: f32, half_w: f32) -> f32 {
    let dir = b - a;
    let len = length(dir);
    if len < 1e-5 {
        return 0.0;
    }
    let n = dir / len;
    let perp = vec2<f32>(-n.y, n.x);
    let tip = b;
    let shaft_end = b - n * (head_len * 0.65);
    let d_shaft = sd_segment(p, a, shaft_end);
    let wing1 = sd_segment(p, tip, tip - n * head_len + perp * (head_len * 0.55));
    let wing2 = sd_segment(p, tip, tip - n * head_len - perp * (head_len * 0.55));
    let d = min(d_shaft, min(wing1, wing2));
    return aa_stroke(d, half_w, px);
}

fn sd_triangle(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    let e0 = b - a;
    let e1 = c - b;
    let e2 = a - c;
    let v0 = p - a;
    let v1 = p - b;
    let v2 = p - c;
    let pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-6), 0.0, 1.0);
    let pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-6), 0.0, 1.0);
    let pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-6), 0.0, 1.0);
    let s = sign(e0.x * e2.y - e0.y * e2.x);
    let d0 = vec2<f32>(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x));
    let d1 = vec2<f32>(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x));
    let d2 = vec2<f32>(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x));
    let d = min(min(d0, d1), d2);
    return -sqrt(d.x) * sign(d.y);
}

fn angle_diff(a: f32, b: f32) -> f32 {
    var d = (a - b + PI) % TAU;
    if d < 0.0 {
        d += TAU;
    }
    return d - PI;
}

fn draw_hole(col: vec3<f32>, p: vec2<f32>, center: vec2<f32>, radius: f32, px: f32) -> vec3<f32> {
    let d = length(p - center) - radius;
    let inside = aa_fill(d, px);
    let rim = aa_stroke(d, 0.010, px);
    let halo = exp(-max(d, 0.0) * 14.0) * 0.45;
    var out = mix(col, vec3<f32>(0.004, 0.006, 0.012), inside);
    out += COL_GOLD * (rim * 0.95 + halo);
    return out;
}

fn draw_plus(col: vec3<f32>, p: vec2<f32>, c: vec2<f32>, r: f32, tint: vec3<f32>, alpha: f32, px: f32) -> vec3<f32> {
    let d1 = sd_segment(p, c - vec2<f32>(r, 0.0), c + vec2<f32>(r, 0.0));
    let d2 = sd_segment(p, c - vec2<f32>(0.0, r), c + vec2<f32>(0.0, r));
    let m = aa_stroke(min(d1, d2), 0.008, px) * alpha;
    return mix(col, tint, clamp(m, 0.0, 1.0));
}

fn draw_minus(col: vec3<f32>, p: vec2<f32>, c: vec2<f32>, r: f32, tint: vec3<f32>, alpha: f32, px: f32) -> vec3<f32> {
    let d = sd_segment(p, c - vec2<f32>(r, 0.0), c + vec2<f32>(r, 0.0));
    let m = aa_stroke(d, 0.008, px) * alpha;
    return mix(col, tint, clamp(m, 0.0, 1.0));
}

// Chapter 0: Punctured plane — contractible cyan loop shrinks to basepoint; magenta loop catches on hole.
fn render_ch0_homotopy(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;
    let hole = vec2<f32>(0.0, 0.02);
    col = draw_hole(col, p, hole, 0.14, px);

    // Basepoint on left
    let base = vec2<f32>(-0.92, -0.10);

    // Null-homotopic loop on the right-upper region shrinking smoothly to a point
    let shrink = 0.5 + 0.5 * cos(prog * TAU * 1.5);
    let null_center = mix(vec2<f32>(0.98, 0.24), vec2<f32>(0.92, 0.08), 1.0 - shrink);
    let null_r = mix(0.03, 0.24, shrink);
    let d_null = length(p - null_center) - null_r;
    col += COL_CYAN * aa_stroke(d_null, 0.011, px) * 1.1;

    // Non-contractible magenta loop anchored at basepoint, tightening around the hole
    let taut = smoothstep(0.15, 0.85, prog);
    let cx = mix(-0.24, -0.18, taut);
    let rx = mix(0.70, 0.76, taut);
    let ry = mix(0.42, 0.22, taut);
    let q = p - vec2<f32>(cx, 0.02);
    let ell_d = (length(q / vec2<f32>(rx, ry)) - 1.0) * min(rx, ry);
    col += COL_MAGENTA * aa_stroke(ell_d, 0.012, px) * 1.15;

    // Animated tracer dot moving around the non-contractible loop
    let ang = t * 1.9;
    let dot_pos = vec2<f32>(cx + rx * cos(ang), 0.02 + ry * sin(ang));
    col += COL_MAGENTA * aa_fill(length(p - dot_pos) - 0.028, px) * 1.4;

    // Basepoint marker
    col = mix(col, COL_WHITE, aa_fill(length(p - base) - 0.026, px));
    return col;
}

// Chapter 1: Figure-eight S^1 v S^1 showing non-abelian ab vs ba traversal.
fn render_ch1_figure_eight(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;
    let r = 0.42;
    let c_left = vec2<f32>(-r, 0.0);
    let c_right = vec2<f32>(r, 0.0);

    // Two inner holes inside the figure-eight petals
    col = draw_hole(col, p, c_left, 0.11, px);
    col = draw_hole(col, p, c_right, 0.11, px);

    let d_a = length(p - c_left) - r;
    let d_b = length(p - c_right) - r;
    col += COL_CYAN * aa_stroke(d_a, 0.013, px);
    col += COL_MAGENTA * aa_stroke(d_b, 0.013, px);

    // Two orbiting tracers showing order difference:
    // Upper phase: a-then-b; Lower/shifted phase: b-then-a
    let cycle = fract(t * 0.35 + prog * 0.2);
    var tracer_pos = vec2<f32>(0.0);
    var tracer_col = COL_CYAN;
    if cycle < 0.5 {
        let a = cycle * 2.0 * TAU;
        tracer_pos = c_left + vec2<f32>(r * cos(a), r * sin(a));
        tracer_col = COL_CYAN;
    } else {
        let a = (cycle - 0.5) * 2.0 * TAU + PI;
        tracer_pos = c_right + vec2<f32>(r * cos(a), r * sin(a));
        tracer_col = COL_MAGENTA;
    }
    let glow_d = length(p - tracer_pos);
    col += tracer_col * (aa_fill(glow_d - 0.036, px) * 1.5 + exp(-glow_d * 10.0) * 0.7);

    // Second tracer (reversed order ba) offset half a period
    let cycle2 = fract(cycle + 0.35);
    var t2_pos = vec2<f32>(0.0);
    var t2_col = COL_GOLD;
    if cycle2 < 0.5 {
        let a = (cycle2 * 2.0) * TAU + PI;
        t2_pos = c_right + vec2<f32>(r * cos(a), r * sin(a));
    } else {
        let a = (cycle2 - 0.5) * 2.0 * TAU;
        t2_pos = c_left + vec2<f32>(r * cos(a), r * sin(a));
    }
    let g2 = length(p - t2_pos);
    col += t2_col * (aa_fill(g2 - 0.030, px) * 1.4 + exp(-g2 * 11.0) * 0.55);

    // Wedge junction vertex at origin
    col = mix(col, COL_WHITE, aa_fill(length(p) - 0.035, px));
    return col;
}

// Chapter 2: Simplicial complex assembling C_0 (vertices) -> C_1 (oriented edges) -> C_2 (triangles).
fn render_ch2_simplices(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;

    let v0 = vec2<f32>(-0.78, -0.34);
    let v1 = vec2<f32>( 0.00,  0.48);
    let v2 = vec2<f32>( 0.78, -0.34);
    let v3 = vec2<f32>( 0.00, -0.44);
    let v4 = vec2<f32>(-0.82,  0.34);
    let v5 = vec2<f32>( 0.82,  0.34);

    let face_alpha = smoothstep(0.55, 0.88, prog);
    let edge_alpha = smoothstep(0.22, 0.52, prog);
    let vert_alpha = smoothstep(0.00, 0.20, prog);

    // C_2: 2-simplices (triangles)
    if face_alpha > 0.001 {
        let f0 = aa_fill(sd_triangle(p, v0, v1, v3), px);
        let f1 = aa_fill(sd_triangle(p, v1, v2, v3), px);
        let f2 = aa_fill(sd_triangle(p, v4, v1, v0), px);
        let f3 = aa_fill(sd_triangle(p, v1, v5, v2), px);
        let fill_mask = max(max(f0, f1), max(f2, f3));
        col = mix(col, vec3<f32>(0.08, 0.24, 0.42), fill_mask * face_alpha * 0.75);
    }

    // C_1: oriented 1-simplices (edges + directional arrow pulses)
    if edge_alpha > 0.001 {
        let edges = array<vec4<f32>, 9>(
            vec4<f32>(v0, v1), vec4<f32>(v1, v3), vec4<f32>(v3, v0),
            vec4<f32>(v1, v2), vec4<f32>(v2, v3),
            vec4<f32>(v4, v1), vec4<f32>(v0, v4),
            vec4<f32>(v1, v5), vec4<f32>(v5, v2)
        );
        for (var i: i32 = 0; i < 9; i += 1) {
            let a = edges[i].xy;
            let b = edges[i].zw;
            let d = sd_segment(p, a, b);
            col += COL_CYAN * aa_stroke(d, 0.009, px) * edge_alpha * 0.9;
            // Moving orientation pulse along edge
            let u_pulse = fract(t * 0.45 + f32(i) * 0.17);
            let q = mix(a, b, u_pulse);
            col += COL_CYAN * aa_fill(length(p - q) - 0.018, px) * edge_alpha * 1.1;
        }
    }

    // C_0: 0-simplices (vertices)
    let verts = array<vec2<f32>, 6>(v0, v1, v2, v3, v4, v5);
    for (var i: i32 = 0; i < 6; i += 1) {
        let d = length(p - verts[i]);
        col = mix(col, COL_GOLD * 1.2, aa_fill(d - 0.032, px) * vert_alpha);
    }
    return col;
}

// Chapter 3: Boundary of a boundary = 0 (partial_1 o partial_2 = 0).
fn render_ch3_boundary_zero(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;
    let a = vec2<f32>(-0.58, -0.38);
    let b = vec2<f32>( 0.58, -0.38);
    let c = vec2<f32>( 0.00,  0.48);

    // Phase 1: shaded 2-simplex fades into its 3 oriented boundary edges (partial_2)
    let tri_fade = 1.0 - smoothstep(0.15, 0.45, prog) * 0.65;
    let f = aa_fill(sd_triangle(p, a, b, c), px);
    col = mix(col, vec3<f32>(0.09, 0.28, 0.48), f * 0.65 * tri_fade);

    // Oriented edges a->b, b->c, c->a
    let edge_glow = smoothstep(0.10, 0.40, prog);
    let m_ab = sd_arrow(p, a, b, 0.075, px, 0.011);
    let m_bc = sd_arrow(p, b, c, 0.075, px, 0.011);
    let m_ca = sd_arrow(p, c, a, 0.075, px, 0.011);
    col += COL_CYAN * max(m_ab, max(m_bc, m_ca)) * (0.45 + 0.85 * edge_glow);

    // Phase 2: partial_1 sends +1 (head) and -1 (tail) traveling to each vertex and canceling!
    let cancel_t = smoothstep(0.42, 0.86, prog);
    let flash = exp(-pow((prog - 0.86) * 14.0, 2.0));

    // At each edge, tail (-, magenta) moves toward start, head (+, cyan) moves toward end
    let gap = mix(0.28, 0.045, cancel_t);
    let pulse_alpha = (1.0 - smoothstep(0.84, 0.96, prog)) * smoothstep(0.35, 0.45, prog);

    // Edge a->b
    col = draw_minus(col, p, mix(a, b, gap), 0.030, COL_MAGENTA, pulse_alpha, px);
    col = draw_plus(col, p, mix(a, b, 1.0 - gap), 0.030, COL_CYAN, pulse_alpha, px);
    // Edge b->c
    col = draw_minus(col, p, mix(b, c, gap), 0.030, COL_MAGENTA, pulse_alpha, px);
    col = draw_plus(col, p, mix(b, c, 1.0 - gap), 0.030, COL_CYAN, pulse_alpha, px);
    // Edge c->a
    col = draw_minus(col, p, mix(c, a, gap), 0.030, COL_MAGENTA, pulse_alpha, px);
    col = draw_plus(col, p, mix(c, a, 1.0 - gap), 0.030, COL_CYAN, pulse_alpha, px);

    // Vertices + annihilation flash when (+) meets (-) at every vertex
    let verts = array<vec2<f32>, 3>(a, b, c);
    for (var i: i32 = 0; i < 3; i += 1) {
        let d = length(p - verts[i]);
        col = mix(col, COL_WHITE, aa_fill(d - 0.032, px));
        let ring = aa_stroke(d - (0.04 + 0.14 * (1.0 - flash)), 0.008, px);
        col += COL_EMERALD * (exp(-d * 10.0) * flash * 1.4 + ring * flash);
    }
    return col + vec3<f32>(0.0) * (t * 0.0);
}

// Chapter 4: Homology H_1 = ker(d_1) / im(d_2) — Filled Disk (H_1 = 0) vs Annulus (H_1 = Z).
fn render_ch4_homology_split(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;

    // Subtle vertical divider clipped to the diagram band
    let div_mask = 1.0 - smoothstep(0.64, 0.74, abs(p.y));
    col = mix(col, COL_SLATE, aa_stroke(p.x, 0.003, px) * 0.45 * div_mask);

    // LEFT: Filled Disk D^2 — cycle bounds interior triangles, shrinks to 0
    let c_left = vec2<f32>(-0.76, 0.0);
    let disk_d = length(p - c_left) - 0.48;
    col = mix(col, vec3<f32>(0.07, 0.19, 0.34), aa_fill(disk_d, px) * 0.75);
    col += COL_SLATE * aa_stroke(disk_d, 0.007, px);

    let shrink = 0.5 + 0.5 * cos(prog * TAU * 1.2 + 0.3);
    let cyc_l = length(p - c_left) - mix(0.05, 0.42, shrink);
    col += COL_CYAN * aa_stroke(cyc_l, 0.013, px) * (0.35 + 0.85 * shrink);

    // RIGHT: Punctured Annulus — cycle wraps around hole, cannot fill in -> H_1 = Z
    let c_right = vec2<f32>(0.76, 0.0);
    let ann_outer = length(p - c_right) - 0.48;
    let ann_inner = length(p - c_right) - 0.15;
    let ann_fill = aa_fill(ann_outer, px) * (1.0 - aa_fill(ann_inner, px));
    col = mix(col, vec3<f32>(0.10, 0.16, 0.30), ann_fill * 0.75);
    col = draw_hole(col, p, c_right, 0.15, px);
    col += COL_SLATE * aa_stroke(ann_outer, 0.007, px);

    let r_right = mix(0.42, 0.21, smoothstep(0.15, 0.85, prog));
    col += COL_MAGENTA * aa_stroke(length(p - c_right) - r_right, 0.014, px) * 1.2;

    let ang = t * 2.1;
    let dot_r = c_right + vec2<f32>(r_right * cos(ang), r_right * sin(ang));
    col += COL_MAGENTA * aa_fill(length(p - dot_r) - 0.028, px) * 1.4;

    return col;
}

// Chapter 5: Cohomology — Vector field cocycle detector (exact gradient = 0 vs vortex = 2*pi).
fn render_ch5_cohomology_field(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;
    let hole = vec2<f32>(0.0, 0.02);
    col = draw_hole(col, p, hole, 0.14, px);

    // Morph smoothly from exact gradient field (prog < 0.45) to closed vortex cocycle (prog > 0.55)
    let vortex_mix = smoothstep(0.40, 0.58, prog);

    // Draw grid of crisp field arrows around the hole
    for (var gx: i32 = -4; gx <= 4; gx += 1) {
        for (var gy: i32 = -2; gy <= 2; gy += 1) {
            let gp = vec2<f32>(f32(gx) * 0.28, f32(gy) * 0.25 + 0.02);
            if gp.x > 0.66 && gp.y < -0.34 {
                continue;
            }
            let r_vec = gp - hole;
            let dist = length(r_vec);
            if dist < 0.20 {
                continue;
            }
            let radial = r_vec / dist;
            let tangent = vec2<f32>(-radial.y, radial.x);
            let field_dir = normalize(mix(radial, tangent, vortex_mix));
            let arrow_len = clamp(0.13 / max(dist, 0.45), 0.06, 0.14);
            let m = sd_arrow(p, gp - field_dir * (arrow_len * 0.5), gp + field_dir * (arrow_len * 0.5), 0.032, px, 0.005);
            let arrow_col = mix(COL_CYAN * 0.85, COL_EMERALD * 1.15, vortex_mix);
            col += arrow_col * m * 0.75;
        }
    }

    // Closed test loop c around the hole
    let loop_r = 0.42;
    col += COL_WHITE * aa_stroke(length(p - hole) - loop_r, 0.008, px) * 0.75;

    // Probe traversing loop c; in exact mode integral oscillates to 0, in vortex mode climbs smoothly to 1
    let theta = (t * 1.35) % TAU;
    let probe = hole + vec2<f32>(loop_r * cos(theta), loop_r * sin(theta));
    col += COL_GOLD * (aa_fill(length(p - probe) - 0.032, px) * 1.5 + exp(-length(p - probe) * 10.0) * 0.6);

    // Bottom-right loop-integral meter bar showing <alpha, c> = 0 vs 2*pi
    let meter_a = vec2<f32>(0.86, -0.52);
    let meter_b = vec2<f32>(1.42, -0.52);
    col = mix(col, COL_SLATE, aa_stroke(sd_segment(p, meter_a, meter_b), 0.016, px));
    let exact_level = 0.14 * max(0.0, sin(theta));
    let vortex_level = theta / TAU;
    let level = mix(exact_level, vortex_level, vortex_mix);
    let fill_end = mix(meter_a, meter_b, clamp(level, 0.02, 1.0));
    let bar_col = mix(COL_CYAN, COL_GOLD * 1.2, vortex_mix);
    col += bar_col * aa_stroke(sd_segment(p, meter_a, fill_end), 0.014, px) * 1.25;

    return col;
}

// Chapter 6: 3D Raymarched Torus T^2 showing alpha U beta != 0 vs S^2 v S^1 v S^1.
fn torus_map(pos: vec3<f32>) -> f32 {
    let q = vec2<f32>(length(pos.xz) - 0.72, pos.y);
    return length(q) - 0.27;
}

fn torus_normal(pos: vec3<f32>) -> vec3<f32> {
    let e = 0.0015;
    let k = vec2<f32>(1.0, -1.0);
    return normalize(
        k.xyy * torus_map(pos + k.xyy * e) +
        k.yyx * torus_map(pos + k.yyx * e) +
        k.yxy * torus_map(pos + k.yxy * e) +
        k.xxx * torus_map(pos + k.xxx * e)
    );
}

fn render_ch6_torus_cup(bg: vec3<f32>, p: vec2<f32>, prog: f32, t: f32, px: f32) -> vec3<f32> {
    var col = bg;

    // Left/center 3D Torus T^2
    let tp = p - vec2<f32>(-0.34, 0.04);
    if length(tp) < 1.25 {
        let yaw = 0.22 + 0.28 * sin(t * 0.45);
        let pitch = -0.64;
        let cy = cos(yaw);
        let sy = sin(yaw);
        let cp = cos(pitch);
        let sp = sin(pitch);

        let ro_local = vec3<f32>(0.0, 0.0, 2.55);
        let rd_local = normalize(vec3<f32>(tp.x * 0.78, tp.y * 0.78, -1.0));

        // Pitch then yaw (negative pitch raises camera above XZ plane looking down)
        let ro_p = vec3<f32>(ro_local.x, ro_local.y * cp - ro_local.z * sp, ro_local.y * sp + ro_local.z * cp);
        let rd_p = vec3<f32>(rd_local.x, rd_local.y * cp - rd_local.z * sp, rd_local.y * sp + rd_local.z * cp);

        let ro = vec3<f32>(ro_p.x * cy + ro_p.z * sy, ro_p.y, -ro_p.x * sy + ro_p.z * cy);
        let rd = vec3<f32>(rd_p.x * cy + rd_p.z * sy, rd_p.y, -rd_p.x * sy + rd_p.z * cy);

        var dist = 0.0;
        var hit = false;
        for (var i: i32 = 0; i < 64; i += 1) {
            let pos = ro + rd * dist;
            let h = torus_map(pos);
            if h < 0.0015 {
                hit = true;
                break;
            }
            if dist > 5.0 {
                break;
            }
            dist += h;
        }

        if hit {
            let pos = ro + rd * dist;
            let n = torus_normal(pos);
            let light = normalize(vec3<f32>(0.6, 0.9, 0.5));
            let diff = max(dot(n, light), 0.0) * 0.75 + 0.25;
            let rim = pow(1.0 - max(dot(n, -rd), 0.0), 2.5);

            var surf = vec3<f32>(0.09, 0.16, 0.30) * diff + vec3<f32>(0.15, 0.35, 0.65) * rim * 0.55;

            // Torus coordinates: longitude theta, meridian phi
            let theta = atan2(pos.z, pos.x);
            let phi = atan2(pos.y, length(pos.xz) - 0.72);

            let theta0 = 1.75;
            let phi0 = 0.72;
            let d_alpha = abs(angle_diff(theta, theta0));
            let d_beta = abs(angle_diff(phi, phi0));
            let m_alpha = 1.0 - smoothstep(0.04, 0.08, d_alpha);
            let m_beta = 1.0 - smoothstep(0.06, 0.12, d_beta);

            let appear_a = smoothstep(0.05, 0.25, prog);
            let appear_b = smoothstep(0.25, 0.45, prog);
            surf += COL_CYAN * m_alpha * appear_a * 1.15;
            surf += COL_MAGENTA * m_beta * appear_b * 1.15;

            // Transverse cup-product intersection point (alpha U beta != 0)
            let inter_d = length(vec2<f32>(angle_diff(theta, theta0), angle_diff(phi, phi0) * 0.55));
            let pulse = 0.85 + 0.35 * sin(t * 5.0);
            let cup_glow = (1.0 - smoothstep(0.06, 0.15, inter_d)) * smoothstep(0.45, 0.65, prog);
            surf += COL_GOLD * (cup_glow * 2.2 * pulse);

            col = surf;
        }
    }

    // Right schematic: S^2 v S^1 v S^1 (same Betti numbers, loops meet ONLY at wedge basepoint -> cup = 0)
    let sc = vec2<f32>(0.96, 0.14);
    let d_s2 = length(p - sc) - 0.24;
    let s2_n = (p - sc) / 0.24;
    let s2_shade = max(0.25, 0.75 * (0.5 + 0.5 * dot(s2_n, normalize(vec2<f32>(0.6, 0.8)))));
    col = mix(col, vec3<f32>(0.14, 0.24, 0.44) * s2_shade, aa_fill(d_s2, px));
    col += COL_SLATE * aa_stroke(d_s2, 0.007, px);

    let wedge_pt = sc + vec2<f32>(0.0, -0.24);
    let l1_d = length(p - (wedge_pt + vec2<f32>(-0.20, 0.0))) - 0.20;
    let l2_d = length(p - (wedge_pt + vec2<f32>( 0.20, 0.0))) - 0.20;
    col += COL_CYAN * aa_stroke(l1_d, 0.010, px) * 0.95;
    col += COL_MAGENTA * aa_stroke(l2_d, 0.010, px) * 0.95;
    col = mix(col, COL_WHITE, aa_fill(length(p - wedge_pt) - 0.028, px));

    return col;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / max(u.resolution.y, 1.0);
    // Mathematical Y-up coordinates: y in [-1, 1], x in [-aspect, aspect]
    let p = vec2<f32>(uv.x - 0.5, 0.5 - uv.y) * vec2<f32>(aspect, 1.0) * 2.0;
    let px = 2.0 / max(u.resolution.y, 1.0);

    // Subtle dark navy backdrop + faint math grid in the middle band
    let vig = clamp(length(p * vec2<f32>(0.55, 0.85)), 0.0, 1.0);
    var bg = mix(COL_BG_INNER, COL_BG_OUTER, vig * vig);
    let grid_uv = abs(fract(p * 3.0 + 0.5) - 0.5) / 3.0;
    let grid_d = min(grid_uv.x, grid_uv.y);
    let mid_band = 1.0 - smoothstep(0.68, 0.78, abs(p.y));
    bg = mix(bg, COL_GRID, aa_stroke(grid_d, 0.0022, px) * 0.45 * mid_band);

    var scene = bg;
    if u.chapter == 0u {
        scene = render_ch0_homotopy(bg, p, u.progress, u.time, px);
    } else if u.chapter == 1u {
        scene = render_ch1_figure_eight(bg, p, u.progress, u.time, px);
    } else if u.chapter == 2u {
        scene = render_ch2_simplices(bg, p, u.progress, u.time, px);
    } else if u.chapter == 3u {
        scene = render_ch3_boundary_zero(bg, p, u.progress, u.time, px);
    } else if u.chapter == 4u {
        scene = render_ch4_homology_split(bg, p, u.progress, u.time, px);
    } else if u.chapter == 5u {
        scene = render_ch5_cohomology_field(bg, p, u.progress, u.time, px);
    } else {
        scene = render_ch6_torus_cup(bg, p, u.progress, u.time, px);
    }

    // Keep top/bottom text bands calm and apply smooth chapter crossfade
    let final_rgb = mix(bg, scene, clamp(u.fade, 0.0, 1.0));
    return vec4<f32>(final_rgb, 1.0);
}
