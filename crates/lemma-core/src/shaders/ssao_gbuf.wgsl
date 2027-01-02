struct GbufUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> gbuf: GbufUniform;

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

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) view_depth: f32,
};

struct FragOut {
    @location(0) normal: vec4<f32>,
    @location(1) depth: vec4<f32>,
};

fn pack_unorm16(v: f32) -> vec2<f32> {
    let c = clamp(v, 0.0, 1.0) * 255.0;
    return vec2<f32>(floor(c) / 255.0, fract(c));
}

@vertex
fn vs_gbuf(vert: VertexInput, inst: InstanceInput) -> VertexOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);
    let view_pos = gbuf.view * world_pos;
    let view_normal = (gbuf.view * (model * vec4<f32>(vert.normal, 0.0))).xyz;

    var out: VertexOut;
    out.clip_position = gbuf.view_proj * world_pos;
    out.view_normal = view_normal;
    out.view_depth = -view_pos.z;
    return out;
}

@fragment
fn fs_gbuf(in: VertexOut) -> FragOut {
    let n = normalize(in.view_normal) * 0.5 + vec3<f32>(0.5);
    let lin_d = clamp(in.view_depth / 64.0, 0.0, 1.0);

    var out: FragOut;
    out.normal = vec4<f32>(n, 1.0);
    out.depth = vec4<f32>(pack_unorm16(lin_d), 1.0, 1.0);
    return out;
}
