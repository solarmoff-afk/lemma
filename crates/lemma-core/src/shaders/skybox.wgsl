struct FrameUniform {
    view_proj: mat4x4<f32>,
    skybox_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    light_count: u32,
    ambient_color: vec3<f32>,
    ambient_intensity: f32,
};

struct SkyUniform {
    has_cubemap: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;

@group(1) @binding(0) var<uniform> sky: SkyUniform;
@group(1) @binding(1) var sky_cube: texture_cube<f32>;
@group(1) @binding(2) var sky_sampler: sampler;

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

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_dir: vec3<f32>,
};

@vertex
fn vs_skybox(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);

    var out: VertexOutput;
    var clip = frame.skybox_view_proj * world_pos;
    clip.z = clip.w * 0.99999;
    out.clip_position = clip;
    out.world_dir = world_pos.xyz;
    return out;
}

@fragment
fn fs_skybox(in: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.world_dir);
    if (sky.has_cubemap != 0u) {
        // Конвертируем правую СК камеры в cubemap-порядок (right/left/top/bottom/front/back)
        return textureSampleLevel(sky_cube, sky_sampler, vec3<f32>(dir.x, dir.y, -dir.z), 0.0);
    }
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3<f32>(0.05, 0.07, 0.11);
    let zenith = vec3<f32>(0.10, 0.24, 0.48);
    return vec4<f32>(mix(horizon, zenith, t), 1.0);
}
