struct VelocityUniform {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    skybox_view_proj: mat4x4<f32>,
    prev_skybox_view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> vel: VelocityUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct InstanceInput {
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

struct VelocityOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) curr_clip: vec4<f32>,
    @location(1) prev_clip: vec4<f32>,
};

@vertex
fn vs_velocity(vert: VertexInput, inst: InstanceInput) -> VelocityOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);

    var out: VelocityOut;
    out.clip_position = vel.view_proj * world_pos;
    out.curr_clip = out.clip_position;
    out.prev_clip = vel.prev_view_proj * world_pos;
    return out;
}

@vertex
fn vs_velocity_skybox(vert: VertexInput, inst: InstanceInput) -> VelocityOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);

    var curr_clip = vel.skybox_view_proj * world_pos;
    curr_clip.z = curr_clip.w * 0.99999;

    var out: VelocityOut;
    out.clip_position = curr_clip;
    out.curr_clip = curr_clip;
    out.prev_clip = vel.prev_skybox_view_proj * world_pos;
    return out;
}

fn pack_unorm16(v: f32) -> vec2<f32> {
    let c = clamp(v, 0.0, 1.0) * 255.0;
    return vec2<f32>(floor(c) / 255.0, fract(c));
}

@fragment
fn fs_velocity(in: VelocityOut) -> @location(0) vec4<f32> {
    if (in.curr_clip.w <= 0.0001 || in.prev_clip.w <= 0.0001) {
        return vec4<f32>(pack_unorm16(0.5), pack_unorm16(0.5));
    }
    let curr_ndc = in.curr_clip.xy / in.curr_clip.w;
    let prev_ndc = in.prev_clip.xy / in.prev_clip.w;
    let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

    let encoded = clamp((curr_uv - prev_uv) / 0.08 * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(pack_unorm16(encoded.x), pack_unorm16(encoded.y));
}
