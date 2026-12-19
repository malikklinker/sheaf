struct GlowParams {
    resolution: vec2<f32>,
    // @default(0.85)
    // @range(0.0, 2.0)
    threshold: f32,
    // @default(6.0)
    // @range(1.0, 20.0)
    radius: f32,
    // @default(0.9)
    // @range(0.0, 2.5)
    intensity: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: GlowParams;

fn bright(c: vec3<f32>, threshold: f32) -> vec3<f32> {
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return c * (max(lum - threshold, 0.0) / max(lum, 1e-4));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<f32>(1.0) / max(params.resolution, vec2<f32>(1.0));
    var accum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var ring = 0; ring <= 2; ring += 1) {
        let r = f32(ring) * 0.55 * params.radius;
        if ring == 0 {
            accum += bright(textureSampleLevel(src, samp, uv, 0.0).rgb, params.threshold);
            weight_sum += 1.0;
        } else {
            let w = exp(-0.75 * f32(ring * ring));
            for (var i = 0; i < 6; i += 1) {
                let a = (f32(i) / 6.0) * 6.2831853 + f32(ring) * 0.5235987;
                let off = vec2<f32>(cos(a), sin(a)) * r * texel;
                let sample_uv = clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0));
                accum += bright(textureSampleLevel(src, samp, sample_uv, 0.0).rgb, params.threshold) * w;
                weight_sum += w;
            }
        }
    }
    return vec4<f32>((accum / max(weight_sum, 1e-4)) * params.intensity, 1.0);
}
