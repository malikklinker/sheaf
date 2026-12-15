struct BloomParams {
    resolution: vec2<f32>,
    // @default(0.85)
    // @range(0.0, 2.0)
    threshold: f32,
    // @default(6.0)
    // @range(1.0, 24.0)
    radius: f32,
    // @default(1.0)
    // @range(0.0, 3.0)
    intensity: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: BloomParams;

fn extract_bright(color: vec3<f32>, threshold: f32) -> vec3<f32> {
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let factor = max(lum - threshold, 0.0) / max(lum, 1e-4);
    return color * factor;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<f32>(1.0) / max(params.resolution, vec2<f32>(1.0));
    var accum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    // 13-tap concentric Gaussian kernel in linear HDR space
    for (var ring = 0; ring <= 2; ring += 1) {
        let r = f32(ring) * 0.5 * params.radius;
        if ring == 0 {
            let c = textureSampleLevel(src, samp, uv, 0.0).rgb;
            accum += extract_bright(c, params.threshold);
            weight_sum += 1.0;
        } else {
            let taps = 6;
            let w = exp(-0.8 * f32(ring * ring));
            for (var i = 0; i < taps; i += 1) {
                let angle = (f32(i) / f32(taps)) * 6.28318530718 + f32(ring) * 0.5235987;
                let offset = vec2<f32>(cos(angle), sin(angle)) * r * texel;
                let c = textureSampleLevel(src, samp, clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
                accum += extract_bright(c, params.threshold) * w;
                weight_sum += w;
            }
        }
    }

    let glow = (accum / max(weight_sum, 1e-4)) * params.intensity;
    return vec4<f32>(glow, 1.0);
}
