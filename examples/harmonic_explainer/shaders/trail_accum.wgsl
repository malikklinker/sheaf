struct TrailParams {
    resolution: vec2<f32>,
    // @default(0.84)
    // @range(0.0, 0.97)
    decay: f32,
    // @default(0.004)
    // @range(0.0, 0.03)
    drift: f32,
    // @default(0.3)
    // @range(0.0, 2.0)
    onset: f32,
}

@group(0) @binding(0) var cur: texture_2d<f32>;
@group(0) @binding(1) var prev: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> params: TrailParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let now_col = textureSampleLevel(cur, samp, uv, 0.0).rgb;
    let center = vec2<f32>(0.5, 0.55);
    let uv_prev = clamp((uv - center) * (1.0 - params.drift) + center, vec2<f32>(0.0), vec2<f32>(1.0));
    let old_col = textureSampleLevel(prev, samp, uv_prev, 0.0).rgb;

    // Gentle cool-violet chromatic shift as trails fade so fresh HDR signals stay distinct
    let tail_tint = vec3<f32>(0.88, 0.92, 1.04) * params.decay;
    let decayed = max(old_col * tail_tint - vec3<f32>(0.0015), vec3<f32>(0.0));
    let combined = max(now_col, decayed) + 0.14 * min(now_col, decayed);
    return vec4<f32>(min(combined, vec3<f32>(6.0)), 1.0);
}
