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
@group(0) @binding(1) var ssao_blur_tex: texture_2d<f32>;
@group(0) @binding(2) var g_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var point_sampler: sampler;

@fragment
fn fs_composite(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(scene_tex, linear_sampler, in.uv, 0.0);
    let d = textureSampleLevel(g_depth_tex, point_sampler, in.uv, 0.0);
    if (d.b < 0.5) {
        return color;
    }
    let ao = textureSampleLevel(ssao_blur_tex, linear_sampler, in.uv, 0.0).r;
    return vec4<f32>(color.rgb * ao, color.a);
}
