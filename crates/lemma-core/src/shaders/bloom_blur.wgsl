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

struct BlurUniform {
    direction: vec2<f32>,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> blur: BlurUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

@fragment
fn fs_blur(in: VertexOut) -> @location(0) vec4<f32> {
    var sum = textureSampleLevel(src_tex, linear_sampler, in.uv, 0.0).rgb * 0.227027;
    let o1 = blur.direction * 1.384615;
    let o2 = blur.direction * 3.230769;

    sum = sum + textureSampleLevel(src_tex, linear_sampler, clamp(in.uv + o1, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.316216;
    sum = sum + textureSampleLevel(src_tex, linear_sampler, clamp(in.uv - o1, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.316216;
    sum = sum + textureSampleLevel(src_tex, linear_sampler, clamp(in.uv + o2, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.070270;
    sum = sum + textureSampleLevel(src_tex, linear_sampler, clamp(in.uv - o2, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.070270;

    return vec4<f32>(sum, 1.0);
}
