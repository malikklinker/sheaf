struct BloomHParams {
    resolution: vec2<f32>,
    // @default(0.72)
    // @range(0.0, 3.0)
    threshold: f32,
    // @default(0.45)
    // @range(0.05, 1.5)
    knee: f32,
    // @default(1.0)
    // @range(0.5, 8.0)
    spread: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: BloomHParams;

fn soft_extract(color: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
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

    // 19-tap dense horizontal Gaussian; threshold <= 0.0 bypasses extraction on cascaded stages.
    for (var i = -9; i <= 9; i += 1) {
        let f = f32(i);
        let w = exp(-0.048 * f * f);
        let sample_uv = clamp(vec2<f32>(uv.x + f * texel_x, uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
        let c = textureSampleLevel(src, samp, sample_uv, 0.0).rgb;
        let val = select(soft_extract(c, params.threshold, params.knee), c, params.threshold <= 0.0);
        accum += val * w;
        w_sum += w;
    }

    return vec4<f32>(accum / max(w_sum, 1e-4), 1.0);
}
