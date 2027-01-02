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

struct RaysUniform {
    light_uv: vec2<f32>,
    density: f32,
    weight: f32,
    light_color: vec3<f32>,
    decay: f32,
    exposure: f32,
    fade: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: RaysUniform;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var occ_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

@fragment
fn fs_rays(in: VertexOut) -> @location(0) vec4<f32> {
    let base = textureSampleLevel(scene_tex, linear_sampler, in.uv, 0.0);
    if (params.fade <= 0.001) {
        return base;
    }

    let to_light = in.uv - params.light_uv;
    let radial_falloff = exp(-length(to_light) * 2.8);
    if (radial_falloff < 0.01) {
        return base;
    }

    let step_uv = to_light * (params.density / 64.0);
    let jitter = fract(52.9829189 * fract(dot(in.clip_position.xy, vec2<f32>(0.06711056, 0.00583715))));
    var uv = in.uv - step_uv * jitter;

    var illumination_decay = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i: i32 = 0; i < 64; i = i + 1) {
        uv = uv - step_uv;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            break;
        }
        let s = textureSampleLevel(occ_tex, linear_sampler, uv, 0.0).rgb;
        accum = accum + s * illumination_decay * params.weight;
        illumination_decay = illumination_decay * params.decay;
    }

    let rays = accum * params.light_color * params.exposure * params.fade * radial_falloff;
    return vec4<f32>(min(base.rgb + rays, vec3<f32>(1.0)), base.a);
}
