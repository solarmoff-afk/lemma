const PI: f32 = 3.14159265359;
const FLAG_HAS_NORMAL_MAP: u32 = 1u;

const LIGHT_DIRECTIONAL: u32 = 0u;
const LIGHT_POINT: u32 = 1u;
const LIGHT_SPOT: u32 = 2u;

struct FrameUniform {
    view_proj: mat4x4<f32>,
    skybox_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    light_count: u32,
    ambient_color: vec3<f32>,
    ambient_intensity: f32,
};

struct GpuLight {
    position: vec3<f32>,
    kind: u32,
    direction: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    intensity: f32,
    inner_cos: f32,
    outer_cos: f32,
    shadow_index: i32,
    _pad: i32,
};

struct GpuShadowEntry {
    view_proj: mat4x4<f32>,
    uv_rect: vec4<f32>,
    normal_bias: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    emissive: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ao: f32,
    normal_scale: f32,
    shininess: f32,
    uv_scale: vec2<f32>,
    flags: u32,
    _pad: u32,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniform;
@group(0) @binding(1)
var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2)
var shadow_atlas: texture_depth_2d;
@group(0) @binding(3)
var shadow_sampler: sampler_comparison;
@group(0) @binding(4)
var<storage, read> shadow_entries: array<GpuShadowEntry>;

@group(1) @binding(0)
var<uniform> mat: MaterialUniform;
@group(1) @binding(1)
var mat_sampler: sampler;
@group(1) @binding(2)
var albedo_tex: texture_2d<f32>;
@group(1) @binding(3)
var normal_tex: texture_2d<f32>;
@group(1) @binding(4)
var roughness_tex: texture_2d<f32>;
@group(1) @binding(5)
var metallic_tex: texture_2d<f32>;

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
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);
    let world_normal = (model * vec4<f32>(vert.normal, 0.0)).xyz;

    var out: VertexOutput;
    out.clip_position = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_normal;
    out.uv = vert.uv;
    return out;
}

@vertex
fn vs_skybox(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);

    var out: VertexOutput;
    var clip = frame.skybox_view_proj * world_pos;
    clip.z = clip.w * 0.99999;
    out.clip_position = clip;
    out.world_pos = world_pos.xyz;
    out.world_normal = vert.normal;
    out.uv = vert.uv;
    return out;
}

@fragment
fn fs_skybox(in: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.world_pos);
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3<f32>(0.05, 0.07, 0.11);
    let zenith = vec3<f32>(0.10, 0.24, 0.48);
    return vec4<f32>(mix(horizon, zenith, t), 1.0);
}

fn perturb_normal(
    n: vec3<f32>,
    world_pos: vec3<f32>,
    uv: vec2<f32>,
    tex_normal: vec3<f32>,
    scale: f32,
) -> vec3<f32> {
    var tn = tex_normal * 2.0 - vec3<f32>(1.0);
    tn.x = tn.x * scale;
    tn.y = tn.y * scale;
    tn = normalize(tn);

    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);

    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;

    let max_len = max(dot(t, t), dot(b, b));
    if (max_len < 1e-10) {
        return n;
    }

    let inv_max = inverseSqrt(max_len);
    return normalize(t * (inv_max * tn.x) + b * (inv_max * tn.y) + n * tn.z);
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.00001);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 0.00001);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_shadow_entry(entry: GpuShadowEntry, world_pos: vec3<f32>, n: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    let n_dot_l = max(dot(n, light_dir), 0.0);
    let offset_amount = entry.normal_bias * (1.0 - n_dot_l * 0.75);
    let biased_pos = world_pos + n * offset_amount;

    let clip = entry.view_proj * vec4<f32>(biased_pos, 1.0);
    if (clip.w <= 0.0001) {
        return 1.0;
    }

    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let atlas_uv = entry.uv_rect.xy + local_uv * entry.uv_rect.zw;
    let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(shadow_atlas));
    let uv_min = entry.uv_rect.xy + texel;
    let uv_max = entry.uv_rect.xy + entry.uv_rect.zw - texel;

    var shadow = 0.0;
    for (var x = -1; x <= 1; x = x + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            let uv = clamp(atlas_uv + vec2<f32>(f32(x), f32(y)) * texel, uv_min, uv_max);
            shadow = shadow + textureSampleCompareLevel(
                shadow_atlas,
                shadow_sampler,
                uv,
                ndc.z - 0.0003,
            );
        }
    }
    return shadow / 9.0;
}

fn compute_light_shadow(light: GpuLight, world_pos: vec3<f32>, geom_n: vec3<f32>, light_dir: vec3<f32>) -> f32 {
    if (light.shadow_index < 0) {
        return 1.0;
    }

    if (light.kind == LIGHT_POINT) {
        let d = world_pos - light.position;
        let ad = abs(d);
        var face: i32 = 0;
        if (ad.x >= ad.y && ad.x >= ad.z) {
            face = select(1, 0, d.x >= 0.0);
        } else if (ad.y >= ad.x && ad.y >= ad.z) {
            face = select(3, 2, d.y >= 0.0);
        } else {
            face = select(5, 4, d.z >= 0.0);
        }
        let entry = shadow_entries[light.shadow_index + face];
        return sample_shadow_entry(entry, world_pos, geom_n, light_dir);
    }

    let entry = shadow_entries[light.shadow_index];
    return sample_shadow_entry(entry, world_pos, geom_n, light_dir);
}

struct LightEval {
    dir: vec3<f32>,
    radiance: vec3<f32>,
};

fn evaluate_light(light: GpuLight, world_pos: vec3<f32>) -> LightEval {
    var out: LightEval;

    if (light.kind == LIGHT_DIRECTIONAL) {
        out.dir = normalize(-light.direction);
        out.radiance = light.color * light.intensity;
        return out;
    }

    let to_light = light.position - world_pos;
    let dist_sq = dot(to_light, to_light);
    let dist = sqrt(max(dist_sq, 0.0001));
    out.dir = to_light / dist;

    let range_ratio = dist / max(light.range, 0.001);
    let window = clamp(1.0 - pow(range_ratio, 4.0), 0.0, 1.0);
    var attenuation = (window * window) / max(dist_sq, 0.01);

    if (light.kind == LIGHT_SPOT) {
        let spot_cos = dot(out.dir, normalize(-light.direction));
        let spot = clamp(
            (spot_cos - light.outer_cos) / max(light.inner_cos - light.outer_cos, 0.0001),
            0.0,
            1.0,
        );
        attenuation = attenuation * (spot * spot);
    }

    out.radiance = light.color * light.intensity * attenuation;
    return out;
}

@fragment
fn fs_pbr(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv * mat.uv_scale;

    let albedo_sample = textureSample(albedo_tex, mat_sampler, uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, uv).xyz;
    let roughness_sample = textureSample(roughness_tex, mat_sampler, uv).r;
    let metallic_sample = textureSample(metallic_tex, mat_sampler, uv).r;

    let albedo = albedo_sample.rgb * mat.base_color.rgb;
    let roughness = clamp(roughness_sample * mat.roughness, 0.04, 1.0);
    let metallic = clamp(metallic_sample * mat.metallic, 0.0, 1.0);

    let geom_n = normalize(in.world_normal);
    var n = geom_n;
    if ((mat.flags & FLAG_HAS_NORMAL_MAP) != 0u) {
        n = perturb_normal(geom_n, in.world_pos, uv, normal_sample, mat.normal_scale);
    }

    let v = normalize(frame.camera_pos - in.world_pos);
    let n_dot_v = max(dot(n, v), 0.0001);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    var lo = vec3<f32>(0.0);

    for (var i: u32 = 0u; i < frame.light_count; i = i + 1u) {
        let eval = evaluate_light(lights[i], in.world_pos);
        let n_dot_l = max(dot(n, eval.dir), 0.0);
        if (n_dot_l <= 0.0 || dot(eval.radiance, eval.radiance) < 1e-8) {
            continue;
        }

        let shadow_factor = compute_light_shadow(lights[i], in.world_pos, geom_n, eval.dir);

        let h = normalize(v + eval.dir);
        let n_dot_h = max(dot(n, h), 0.0);
        let h_dot_v = max(dot(h, v), 0.0);

        let ndf = distribution_ggx(n_dot_h, roughness);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness);
        let f = fresnel_schlick(h_dot_v, f0);

        let numerator = ndf * g * f;
        let denominator = max(4.0 * n_dot_v * n_dot_l, 0.0001);
        let specular = numerator / denominator;

        let k_s = f;
        let k_d = (vec3<f32>(1.0) - k_s) * (1.0 - metallic);
        let diffuse = k_d * albedo / PI;

        lo = lo + (diffuse + specular) * eval.radiance * n_dot_l * shadow_factor;
    }

    let ambient = frame.ambient_color * frame.ambient_intensity * albedo * mat.ao * (1.0 - metallic * 0.5);
    let linear_color = ambient + lo + mat.emissive;
    let mapped = aces_tonemap(linear_color);

    return vec4<f32>(mapped, albedo_sample.a * mat.base_color.a);
}

@fragment
fn fs_phong(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv * mat.uv_scale;

    let albedo_sample = textureSample(albedo_tex, mat_sampler, uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, uv).xyz;
    let roughness_sample = textureSample(roughness_tex, mat_sampler, uv).r;
    let metallic_sample = textureSample(metallic_tex, mat_sampler, uv).r;

    let albedo = albedo_sample.rgb * mat.base_color.rgb;
    let roughness = clamp(roughness_sample * mat.roughness, 0.04, 1.0);
    let metallic = clamp(metallic_sample * mat.metallic, 0.0, 1.0);

    let geom_n = normalize(in.world_normal);
    var n = geom_n;
    if ((mat.flags & FLAG_HAS_NORMAL_MAP) != 0u) {
        n = perturb_normal(geom_n, in.world_pos, uv, normal_sample, mat.normal_scale);
    }

    let v = normalize(frame.camera_pos - in.world_pos);
    let eff_shininess = max(mat.shininess * (1.1 - roughness), 2.0);
    let spec_color = mix(vec3<f32>(0.04), albedo, metallic);
    let norm_spec = (eff_shininess + 8.0) / (8.0 * PI);

    var total = frame.ambient_color * frame.ambient_intensity * albedo * mat.ao;

    for (var i: u32 = 0u; i < frame.light_count; i = i + 1u) {
        let eval = evaluate_light(lights[i], in.world_pos);
        let n_dot_l = max(dot(n, eval.dir), 0.0);
        if (n_dot_l <= 0.0) {
            continue;
        }

        let shadow_factor = compute_light_shadow(lights[i], in.world_pos, geom_n, eval.dir);

        let h = normalize(eval.dir + v);
        let spec = pow(max(dot(n, h), 0.0), eff_shininess);

        let diffuse = (albedo * (1.0 - metallic * 0.5)) / PI;
        let specular = spec_color * spec * norm_spec * (1.0 - roughness * 0.7);
        total = total + (diffuse + specular) * eval.radiance * n_dot_l * shadow_factor;
    }

    let mapped = aces_tonemap(total + mat.emissive);
    return vec4<f32>(mapped, albedo_sample.a * mat.base_color.a);
}

