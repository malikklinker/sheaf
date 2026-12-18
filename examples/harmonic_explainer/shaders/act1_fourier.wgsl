struct FourierParams {
    resolution: vec2<f32>,
    time: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    bass: f32,
    // @default(0.4)
    // @range(0.0, 2.0)
    highs: f32,
    // @default(0.3)
    // @range(0.0, 2.0)
    onset: f32,
    // @default(1.25)
    // @range(0.3, 3.0)
    gain: f32,
}

@group(0) @binding(0) var audio_fft: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: FourierParams;

fn sample_fft(u: f32) -> f32 {
    let uc = clamp(u, 0.004, 0.996);
    let c = textureSampleLevel(audio_fft, samp, vec2<f32>(uc, 0.25), 0.0).r;
    let l = textureSampleLevel(audio_fft, samp, vec2<f32>(max(0.004, uc - 0.008), 0.25), 0.0).r;
    let r = textureSampleLevel(audio_fft, samp, vec2<f32>(min(0.996, uc + 0.008), 0.25), 0.0).r;
    return 0.55 * c + 0.225 * (l + r);
}

fn sample_wave(u: f32) -> f32 {
    let uc = clamp(u, 0.004, 0.996);
    let w = textureSampleLevel(audio_fft, samp, vec2<f32>(uc, 0.75), 0.0).r;
    let wl = textureSampleLevel(audio_fft, samp, vec2<f32>(max(0.004, uc - 0.005), 0.75), 0.0).r;
    let wr = textureSampleLevel(audio_fft, samp, vec2<f32>(min(0.996, uc + 0.005), 0.75), 0.0).r;
    return 0.5 * w + 0.25 * (wl + wr);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    // Quiet deep-obsidian backdrop with faint subtle vignette & frequency guide lines
    let center = vec2<f32>(0.5, 0.54);
    let p_aspect = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y);
    var col = vec3<f32>(0.008, 0.010, 0.020) * (1.0 - 0.45 * dot(p_aspect, p_aspect));

    // Reserve top & bottom bands neatly for Typst theorem & HUD text
    let y_mid = 0.565;
    let x_band = smoothstep(0.06, 0.14, uv.x) * smoothstep(0.94, 0.86, uv.x);
    let x_norm = clamp((uv.x - 0.10) / 0.80, 0.0, 1.0);

    // Subtle frequency/amplitude axis lines
    let grid_x = pow(max(0.0, 1.0 - abs(fract(x_norm * 8.0) - 0.5) * 28.0), 2.0);
    let band_mask = smoothstep(0.28, 0.34, uv.y) * smoothstep(0.84, 0.78, uv.y);
    col += vec3<f32>(0.04, 0.06, 0.11) * grid_x * band_mask * x_band * 0.45;
    let axis_glow = exp(-abs(uv.y - y_mid) * 210.0) * x_band;
    col += vec3<f32>(0.10, 0.14, 0.24) * axis_glow * 0.65;

    // Symmetrical log-frequency FFT aurora comb around `y_mid`
    let freq_u = 0.015 + 0.92 * pow(x_norm, 1.15);
    let mag = clamp(sample_fft(freq_u) * (1.05 + 0.35 * params.bass), 0.0, 1.25);
    let bar_h = 0.010 + 0.145 * mag;
    let dy = abs(uv.y - y_mid);

    let comb = 0.78 + 0.22 * cos(x_norm * 190.0);
    let bar_body = smoothstep(bar_h + 0.008, max(0.0, bar_h - 0.010), dy) * comb;
    let crest = exp(-abs(dy - bar_h) * 165.0) * (0.4 + 0.9 * mag);

    let cyan = vec3<f32>(0.14, 0.78, 1.00);
    let violet = vec3<f32>(0.68, 0.42, 1.00);
    let amber = vec3<f32>(1.00, 0.72, 0.34);
    let spec_col = mix(cyan, violet, smoothstep(0.15, 0.85, x_norm));
    let hot_col = mix(spec_col, amber, smoothstep(0.55, 1.25, mag) * 0.45);

    col += hot_col * bar_body * x_band * (0.38 + 0.75 * mag) * params.gain;
    col += (hot_col + vec3<f32>(0.25)) * crest * x_band * params.gain * 0.95;

    // Crisp time-domain PCM oscilloscope trace floating directly across center
    let w_sample = sample_wave(x_norm);
    let wave_y = y_mid + w_sample * (0.095 + 0.045 * params.onset);
    let d_wave = abs(uv.y - wave_y);
    let wave_core = exp(-d_wave * 240.0);
    let wave_halo = exp(-d_wave * 42.0);
    let wave_col = mix(vec3<f32>(0.65, 0.92, 1.0), vec3<f32>(1.0, 0.94, 0.85), params.highs * 0.5);
    col += wave_col * (wave_core * 1.45 + wave_halo * 0.35) * x_band * params.gain;

    // Onset pulse flash ring around origin
    let r_center = length(p_aspect);
    let pulse_r = 0.06 + 0.28 * fract(params.time * 2.0);
    let ring = exp(-abs(r_center - pulse_r) * 70.0) * params.onset * 0.35;
    col += vec3<f32>(0.45, 0.75, 1.0) * ring;

    return vec4<f32>(col, 1.0);
}
