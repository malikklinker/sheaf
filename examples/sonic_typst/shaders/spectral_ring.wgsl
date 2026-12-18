struct SonicParams {
    time: f32,
    resolution: vec2<f32>,
    // @default(0.45)
    // @range(0.0, 2.0)
    bass: f32,
    // @default(0.35)
    // @range(0.0, 2.0)
    highs: f32,
    // @default(0.25)
    // @range(0.0, 2.0)
    onset: f32,
    // @default(0.33)
    // @range(0.18, 0.72)
    ring_radius: f32,
    // @default(1.30)
    // @range(0.2, 3.0)
    glow_gain: f32,
}

@group(0) @binding(0) var audio_fft: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: SonicParams;

fn palette(t: f32) -> vec3<f32> {
    let deep_violet = vec3<f32>(0.44, 0.14, 1.18);
    let electric_cyan = vec3<f32>(0.16, 0.86, 1.72);
    let magenta = vec3<f32>(1.38, 0.26, 0.88);
    let c0 = mix(deep_violet, electric_cyan, smoothstep(0.0, 0.55, t));
    return mix(c0, magenta, smoothstep(0.48, 1.0, t));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let center = vec2<f32>(0.5, 0.53);
    let p = (uv - center) * vec2<f32>(aspect, 1.0) * 2.0;
    let r = length(p);
    let angle = atan2(p.y, p.x);

    // Continuous bilateral frequency symmetry around the vertical axis (top = bass, sides = mids, bottom = highs).
    let a_rot = angle + 1.5707963;
    let a_wrap = atan2(sin(a_rot), cos(a_rot));
    let freq_u = clamp(abs(a_wrap) / 3.14159265, 0.0, 1.0);

    // Smooth FFT lookup + gentle neighboring blend + fine radial harmonic ribs (zero seam).
    let u0 = freq_u * 0.86;
    let f0 = textureSampleLevel(audio_fft, samp, vec2<f32>(u0, 0.25), 0.0).r;
    let f1 = textureSampleLevel(audio_fft, samp, vec2<f32>(clamp(u0 + 0.04, 0.0, 0.98), 0.25), 0.0).r;
    let f2 = textureSampleLevel(audio_fft, samp, vec2<f32>(max(u0 - 0.04, 0.0), 0.25), 0.0).r;
    let fft_smooth = f0 * 0.5 + (f1 + f2) * 0.25;
    let ribs = 0.86 + 0.14 * cos(angle * 72.0);

    let base_r = params.ring_radius * (1.0 + 0.12 * params.bass + 0.04 * params.onset);
    let amp = fft_smooth * ribs * (0.16 + 0.10 * params.bass + 0.06 * params.onset);
    let spike_r = base_r + amp;
    let inner_dip = base_r - amp * 0.35;

    let d_ring = abs(r - base_r);
    let d_outer = abs(r - spike_r);
    let core_ring = exp(-d_ring * d_ring * 3200.0);
    let spec_arc = exp(-d_outer * d_outer * 1800.0);
    let band_fill = smoothstep(inner_dip - 0.012, base_r + 0.008, r)
        * (1.0 - smoothstep(spike_r - 0.008, spike_r + 0.032, r));

    // Delicate outer hairline gauge & onset shockwave ripple.
    let hair_r = params.ring_radius * 1.48;
    let hair_tick = 0.35 + 0.65 * pow(max(cos(angle * 48.0), 0.0), 6.0);
    let hair_ring = exp(-pow((r - hair_r) * 160.0, 2.0)) * hair_tick * (0.28 + 0.35 * params.highs);

    let ripple_phase = fract(params.time * 2.0);
    let ripple_r = base_r + ripple_phase * 0.42;
    let ripple = exp(-pow((r - ripple_r) * 44.0, 2.0)) * (1.0 - ripple_phase) * (0.12 + 0.72 * params.onset);

    // Smooth inner oscilloscope trace (neighbor-averaged PCM to tame noisy snare fuzz).
    let scope_half = base_r * 0.74;
    let scope_x = clamp((p.x / scope_half) * 0.5 + 0.5, 0.0, 1.0);
    let dx = 1.0 / 256.0;
    let w0 = textureSampleLevel(audio_fft, samp, vec2<f32>(scope_x, 0.75), 0.0).r;
    let w1 = textureSampleLevel(audio_fft, samp, vec2<f32>(min(scope_x + dx, 1.0), 0.75), 0.0).r;
    let w2 = textureSampleLevel(audio_fft, samp, vec2<f32>(max(scope_x - dx, 0.0), 0.75), 0.0).r;
    let wave = w0 * 0.5 + (w1 + w2) * 0.25;
    let env_x = 1.0 - smoothstep(scope_half * 0.76, scope_half, abs(p.x));
    let scope_y = wave * env_x * (0.11 + 0.09 * params.bass + 0.05 * params.highs);
    let scope_line = exp(-pow((p.y - scope_y) * 115.0, 2.0)) * env_x;

    let col_ring = palette(freq_u * 0.8 + 0.12 * params.highs);
    let col_wave = mix(vec3<f32>(0.24, 0.92, 1.85), vec3<f32>(1.55, 1.18, 2.05), min(abs(wave) * 1.4, 1.0));

    let bg = vec3<f32>(0.004, 0.005, 0.013) + palette(0.25) * exp(-r * r * 3.1) * (0.035 + 0.05 * params.bass);
    let hdr = bg
        + col_ring * (band_fill * (0.32 + 0.75 * fft_smooth) + spec_arc * 1.35 + core_ring * 1.55) * params.glow_gain
        + vec3<f32>(0.55, 0.75, 1.45) * hair_ring
        + vec3<f32>(0.68, 0.84, 1.85) * ripple
        + col_wave * scope_line * (1.25 + 0.55 * params.onset);

    return vec4<f32>(hdr, 1.0);
}
