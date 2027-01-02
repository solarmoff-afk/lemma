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

fn unpack_unorm16(rg: vec2<f32>) -> f32 {
    return rg.x + rg.y / 255.0;
}

struct SsaoUniform {
    proj: mat4x4<f32>,
    inv_proj_xy: vec2<f32>,
    radius: f32,
    bias: f32,
    intensity: f32,
    power: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: SsaoUniform;
@group(0) @binding(1) var g_normal_tex: texture_2d<f32>;
@group(0) @binding(2) var g_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var point_sampler: sampler;

const KERNEL: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>( 0.04,  0.04, 0.12), vec3<f32>(-0.08,  0.03, 0.14),
    vec3<f32>( 0.05, -0.10, 0.16), vec3<f32>(-0.06, -0.09, 0.22),
    vec3<f32>( 0.20,  0.05, 0.18), vec3<f32>(-0.22,  0.08, 0.20),
    vec3<f32>( 0.08,  0.24, 0.25), vec3<f32>(-0.10, -0.26, 0.28),
    vec3<f32>( 0.34, -0.14, 0.30), vec3<f32>(-0.36, -0.12, 0.34),
    vec3<f32>( 0.16,  0.38, 0.42), vec3<f32>(-0.18,  0.40, 0.48),
    vec3<f32>( 0.52,  0.18, 0.36), vec3<f32>(-0.54,  0.22, 0.40),
    vec3<f32>( 0.28, -0.50, 0.52), vec3<f32>(-0.26, -0.48, 0.58),
);

@fragment
fn fs_ssao(in: VertexOut) -> @location(0) vec4<f32> {
    let d_sample = textureSampleLevel(g_depth_tex, point_sampler, in.uv, 0.0);
    if (d_sample.b < 0.5) {
        return vec4<f32>(1.0);
    }

    let lin_dist = unpack_unorm16(d_sample.xy) * 64.0;
    let ndc_xy = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let view_pos = vec3<f32>(
        ndc_xy.x * params.inv_proj_xy.x * lin_dist,
        ndc_xy.y * params.inv_proj_xy.y * lin_dist,
        -lin_dist,
    );

    let n = normalize(textureSampleLevel(g_normal_tex, point_sampler, in.uv, 0.0).xyz * 2.0 - 1.0);
    let noise = fract(52.9829189 * fract(dot(in.clip_position.xy, vec2<f32>(0.06711056, 0.00583715))));
    let angle = noise * 6.2831853;
    let rand_vec = vec3<f32>(cos(angle), sin(angle), 0.0);
    let tangent = normalize(rand_vec - n * dot(rand_vec, n));
    let bitangent = cross(n, tangent);

    var occlusion = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let k = KERNEL[i];
        let sample_pos = view_pos + (tangent * k.x + bitangent * k.y + n * k.z) * params.radius;
        let clip = params.proj * vec4<f32>(sample_pos, 1.0);
        if (clip.w <= 0.0001) {
            continue;
        }
        let s_ndc = clip.xy / clip.w;
        let s_uv = vec2<f32>(s_ndc.x * 0.5 + 0.5, 0.5 - s_ndc.y * 0.5);
        if (s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0) {
            continue;
        }
        let sd = textureSampleLevel(g_depth_tex, point_sampler, s_uv, 0.0);
        if (sd.b < 0.5) {
            continue;
        }
        let scene_z = -unpack_unorm16(sd.xy) * 64.0;
        let range_check = smoothstep(0.0, 1.0, params.radius / max(abs(view_pos.z - scene_z), 0.001));
        if (scene_z >= sample_pos.z + params.bias) {
            occlusion = occlusion + range_check;
        }
    }

    let raw_ao = clamp(1.0 - (occlusion / 16.0) * params.intensity, 0.0, 1.0);
    let ao = pow(raw_ao, params.power);
    return vec4<f32>(ao, ao, ao, 1.0);
}
