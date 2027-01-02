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

struct MotionBlurUniform {
    strength: f32,
    sample_count: u32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: MotionBlurUniform;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_sampler: sampler;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var velocity_sampler: sampler;

fn unpack_unorm16(rg: vec2<f32>) -> f32 {
    return rg.x + rg.y / 255.0;
}

@fragment
fn fs_motion_blur(in: VertexOut) -> @location(0) vec4<f32> {
    let packed = textureSampleLevel(velocity_tex, velocity_sampler, in.uv, 0.0);
    let vx = (unpack_unorm16(packed.xy) - 0.5) * 2.0 * 0.08;
    let vy = (unpack_unorm16(packed.zw) - 0.5) * 2.0 * 0.08;

    var velocity = vec2<f32>(vx, vy) * params.strength;
    let max_blur = 0.06;
    let vel_len = length(velocity);
    if (vel_len > max_blur) {
        velocity = velocity * (max_blur / vel_len);
    }
    if (vel_len < 0.0002 || params.sample_count <= 1u) {
        return textureSampleLevel(scene_tex, scene_sampler, in.uv, 0.0);
    }

    var accum = vec4<f32>(0.0);
    let count_f = f32(params.sample_count);
    for (var i: u32 = 0u; i < params.sample_count; i = i + 1u) {
        let t = (f32(i) / (count_f - 1.0)) - 0.5;
        let sample_uv = clamp(in.uv + velocity * t, vec2<f32>(0.001), vec2<f32>(0.999));
        accum = accum + textureSampleLevel(scene_tex, scene_sampler, sample_uv, 0.0);
    }
    return accum / count_f;
}
