struct Params {
    time: f32,
    resolution: vec2<f32>,
    // @default(18.0)
    // @range(2.0, 40.0)
    freq: f32,
    // @default(0.35)
    // @range(0.05, 0.8)
    separation: f32,
    // @default(2.4)
    // @range(0.0, 8.0)
    speed: f32,
}

@group(0) @binding(0) var<uniform> params: Params;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let aspect = params.resolution.x / max(params.resolution.y, 1.0);
    let p = (uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(aspect, 1.0) * 2.0;

    let s1 = vec2<f32>(-params.separation, 0.0);
    let s2 = vec2<f32>( params.separation, 0.0);

    let d1 = length(p - s1);
    let d2 = length(p - s2);

    let phase = params.time * params.speed;
    let w1 = sin(d1 * params.freq - phase) / (1.0 + d1 * 1.8);
    let w2 = sin(d2 * params.freq - phase) / (1.0 + d2 * 1.8);
    let amp = w1 + w2;

    // Constructive interference crests exceed 1.0 in linear HDR space so downstream
    // bloom reacts naturally without clipping before final tonemapping.
    let positive = pow(max(amp, 0.0), 1.6);
    let negative = pow(max(-amp, 0.0), 1.6);

    let crest_color = vec3<f32>(0.25, 0.95, 1.85) * positive;
    let trough_color = vec3<f32>(0.90, 0.22, 0.65) * negative;
    let bg = vec3<f32>(0.012, 0.016, 0.032);

    let rgb = bg + crest_color + trough_color;
    return vec4<f32>(rgb, 1.0);
}
