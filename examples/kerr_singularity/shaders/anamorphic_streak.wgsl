struct StreakParams {
    resolution: vec2<f32>,
    // @default(1.75)
    // @range(0.0, 5.0)
    threshold: f32,
    // @default(0.6)
    // @range(0.05, 2.0)
    knee: f32,
    // @default(3.8)
    // @range(0.5, 24.0)
    spread: f32,
    // @default(1.0)
    // @range(0.0, 2.0)
    cool_tint: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: StreakParams;

fn extract_peak(color: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(soft * soft / (4.0 * knee + 1e-4), max(lum - threshold, 0.0));
    return color * (contrib / max(lum, 1e-4));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel_x = params.spread / max(params.resolution.x, 1.0);
    var accum = vec3<f32>(0.0);
    var w_sum = 0.0;

    // Dense 25-tap horizontal anamorphic streak with vertical softening (zero tap stepping).
    let dy = 1.25 / max(params.resolution.y, 1.0);
    for (var i = -12; i <= 12; i += 1) {
        let f = f32(i);
        let w = exp(-0.045 * f * f);
        let x = clamp(uv.x + f * texel_x, 0.0, 1.0);
        let c0 = textureSampleLevel(src, samp, vec2<f32>(x, uv.y), 0.0).rgb;
        let c1 = textureSampleLevel(src, samp, vec2<f32>(x, clamp(uv.y + dy, 0.0, 1.0)), 0.0).rgb;
        let c2 = textureSampleLevel(src, samp, vec2<f32>(x, clamp(uv.y - dy, 0.0, 1.0)), 0.0).rgb;
        let c = c0 * 0.5 + (c1 + c2) * 0.25;
        let val = select(extract_peak(c, params.threshold, params.knee), c, params.threshold <= 0.0);
        accum += val * w;
        w_sum += w;
    }

    let tint = mix(vec3<f32>(1.0), vec3<f32>(0.58, 0.84, 1.48), clamp(0.45 * params.cool_tint, 0.0, 1.0));
    return vec4<f32>((accum / max(w_sum, 1e-4)) * tint, 1.0);
}
