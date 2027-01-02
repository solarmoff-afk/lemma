struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;

    var out: VertexOut;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

fn bright_sample(uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(scene_tex, linear_sampler, clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mask = smoothstep(0.55, 0.85, luma);
    return c * mask;
}

@fragment
fn fs_occ(in: VertexOut) -> @location(0) vec4<f32> {
    let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(scene_tex));
    let o = texel * 2.0;

    var col = bright_sample(in.uv) * 0.4;
    col = col + bright_sample(in.uv + vec2<f32>( o.x, 0.0)) * 0.15;
    col = col + bright_sample(in.uv + vec2<f32>(-o.x, 0.0)) * 0.15;
    col = col + bright_sample(in.uv + vec2<f32>(0.0,  o.y)) * 0.15;
    col = col + bright_sample(in.uv + vec2<f32>(0.0, -o.y)) * 0.15;
    return vec4<f32>(col, 1.0);
}
