struct BloomVParams {
    resolution: vec2<f32>,
    // @default(1.0)
    // @range(0.5, 8.0)
    spread: f32,
    // @default(1.0)
    // @range(0.0, 2.5)
    intensity: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: BloomVParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel_y = params.spread / max(params.resolution.y, 1.0);
    var accum = vec3<f32>(0.0);
    var w_sum = 0.0;

    // 19-tap dense vertical Gaussian finishing silky optical bloom.
    for (var i = -9; i <= 9; i += 1) {
        let f = f32(i);
        let w = exp(-0.048 * f * f);
        let sample_uv = clamp(vec2<f32>(uv.x, uv.y + f * texel_y), vec2<f32>(0.0), vec2<f32>(1.0));
        let c = textureSampleLevel(src, samp, sample_uv, 0.0).rgb;
        accum += c * w;
        w_sum += w;
    }

    return vec4<f32>((accum / max(w_sum, 1e-4)) * params.intensity, 1.0);
}
