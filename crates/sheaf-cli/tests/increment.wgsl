@group(0) @binding(0) var prev: texture_2d<f32>;
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let old = textureLoad(prev, vec2<i32>(0, 0), 0);
    return vec4<f32>(old.r + 0.1, uv, 1.);
}
