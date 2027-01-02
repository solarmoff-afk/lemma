const PI: f32 = 3.14159265359;

struct OceanUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    shallow_color: vec3<f32>,
    water_level: f32,
    deep_color: vec3<f32>,
    wave_height: f32,
    sun_dir: vec3<f32>,
    wave_speed: f32,
    grid_origin: vec2<f32>,
    grid_scale: f32,
    foam_amount: f32,
    quality: u32,
    is_infinite: u32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u_ocean: OceanUniform;
@group(0) @binding(1) var bg_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) crest: f32,
    @location(3) wave_damp: f32,
};

fn gerstner_wave(
    p: vec2<f32>,
    dir: vec2<f32>,
    amp: f32,
    freq: f32,
    steep: f32,
    speed: f32,
    t: f32,
    tangent: ptr<function, vec3<f32>>,
    binormal: ptr<function, vec3<f32>>,
    steep_acc: ptr<function, f32>,
) -> vec3<f32> {
    let d = normalize(dir);
    let phase = dot(d, p) * freq + t * speed;
    let c = cos(phase);
    let s = sin(phase);
    let q = steep / max(freq * amp, 0.001);

    *tangent = *tangent + vec3<f32>(
        -d.x * d.x * (steep * s),
        d.x * (freq * amp * c),
        -d.x * d.y * (steep * s),
    );
    *binormal = *binormal + vec3<f32>(
        -d.x * d.y * (steep * s),
        d.y * (freq * amp * c),
        -d.y * d.y * (steep * s),
    );
    *steep_acc = *steep_acc + max(s, 0.0) * steep;

    return vec3<f32>(d.x * (q * amp * c), amp * s, d.y * (q * amp * c));
}

struct WaveEval {
    disp: vec3<f32>,
    normal: vec3<f32>,
    crest: f32,
};

fn eval_waves(wxz: vec2<f32>, h: f32, t: f32, quality: u32) -> WaveEval {
    var disp = vec3<f32>(0.0);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var binormal = vec3<f32>(0.0, 0.0, 1.0);
    var steep_acc = 0.0;

    if (quality == 0u) {
        let p1 = dot(wxz, vec2<f32>(0.83, 0.56)) * 0.21 + t * 1.1;
        let p2 = dot(wxz, vec2<f32>(-0.48, 0.88)) * 0.36 + t * 1.45;
        let a1 = h * 0.55;
        let a2 = h * 0.25;
        disp.y = sin(p1) * a1 + sin(p2) * a2;
        tangent.y = cos(p1) * a1 * 0.21 * 0.83 + cos(p2) * a2 * 0.36 * (-0.48);
        binormal.y = cos(p1) * a1 * 0.21 * 0.56 + cos(p2) * a2 * 0.36 * 0.88;
        steep_acc = max(sin(p1), 0.0) * 0.5;
    } else {
        disp = disp + gerstner_wave(wxz, vec2<f32>( 0.89,  0.46), h * 0.40, 0.16, 0.22, 1.02, t, &tangent, &binormal, &steep_acc);
        disp = disp + gerstner_wave(wxz, vec2<f32>(-0.57,  0.82), h * 0.27, 0.27, 0.20, 1.34, t, &tangent, &binormal, &steep_acc);
        disp = disp + gerstner_wave(wxz, vec2<f32>( 0.19, -0.98), h * 0.17, 0.47, 0.16, 1.69, t, &tangent, &binormal, &steep_acc);
        disp = disp + gerstner_wave(wxz, vec2<f32>(-0.94, -0.34), h * 0.11, 0.79, 0.14, 2.18, t, &tangent, &binormal, &steep_acc);
        if (quality >= 2u) {
            disp = disp + gerstner_wave(wxz, vec2<f32>( 0.67, -0.74), h * 0.065, 1.31, 0.11, 2.71, t, &tangent, &binormal, &steep_acc);
            disp = disp + gerstner_wave(wxz, vec2<f32>(-0.31,  0.95), h * 0.04, 2.09, 0.09, 3.25, t, &tangent, &binormal, &steep_acc);
        }
    }

    var res: WaveEval;
    res.disp = disp;
    res.normal = normalize(cross(binormal, tangent));
    res.crest = clamp(steep_acc, 0.0, 1.0);
    return res;
}

@vertex
fn vs_ocean(vert: VertexIn) -> VertexOut {
    let wxz = vert.pos.xz * u_ocean.grid_scale + u_ocean.grid_origin;
    let dist_grid = length(vert.pos.xz * u_ocean.grid_scale);
    // За пределами 22..72м вершины плавно ложатся на плоскую поверхность,
    // чтобы дальняя геометрия не дёргалась при движении камеры
    let wave_damp = select(1.0, 1.0 - smoothstep(22.0, 72.0, dist_grid), u_ocean.is_infinite != 0u);
    let t = u_ocean.time * u_ocean.wave_speed;

    let w = eval_waves(wxz, u_ocean.wave_height * wave_damp, t, u_ocean.quality);
    let world_pos = vec3<f32>(wxz.x + w.disp.x, u_ocean.water_level + w.disp.y, wxz.y + w.disp.z);

    var out: VertexOut;
    out.clip_position = u_ocean.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = w.normal;
    out.crest = w.crest;
    out.wave_damp = wave_damp;
    return out;
}

fn capillary_grad(wxz: vec2<f32>, t: f32, layers: i32, dist: f32) -> vec2<f32> {
    var grad = vec2<f32>(0.0);
    var angle = 0.37;
    var freq = 1.65;
    var amp = 0.052;
    var speed = 1.35;

    for (var i = 0; i < layers; i = i + 1) {
        let dir = vec2<f32>(cos(angle), sin(angle));
        let perp = vec2<f32>(-dir.y, dir.x);
        let warp = sin(dot(wxz, perp) * freq * 0.43 + t * 0.7) * 0.85;
        let phase = dot(wxz, dir) * freq + t * speed + warp;
        let s = sin(phase);
        let c = cos(phase);
        let sharpen = exp(s - 0.6);

        let lod = clamp(1.0 - dist / (180.0 / (1.0 + f32(i) * 0.75)), 0.0, 1.0);
        grad = grad + dir * (sharpen * c * freq * amp * lod);

        angle = angle + 2.3999632;
        freq = freq * 1.56;
        amp = amp * 0.56;
        speed = speed * 1.18;
    }
    return grad;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let r = q + dot(q, q + 34.23);
    return fract(r.x * r.y);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn lacy_foam(wxz: vec2<f32>, t: f32) -> f32 {
    let p0 = wxz * 1.35 + vec2<f32>(t * 0.14, -t * 0.11);
    let warp = vec2<f32>(noise2(p0), noise2(p0 + vec2<f32>(5.2, 1.3))) * 0.7;
    let r1 = 1.0 - abs(noise2(wxz * 3.1 + warp + vec2<f32>(t * 0.18, 0.0)) * 2.0 - 1.0);
    let r2 = 1.0 - abs(noise2(wxz * 7.8 - warp * 0.8 + vec2<f32>(-t * 0.12, t * 0.21)) * 2.0 - 1.0);
    let r3 = noise2(wxz * 18.0 + vec2<f32>(t * 0.25, -t * 0.2));
    return smoothstep(0.62, 0.96, r1 * r2 * 1.15 + r3 * 0.28);
}

fn sky_color(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let h = clamp(d.y, 0.0, 1.0);
    let horizon = vec3<f32>(0.16, 0.27, 0.42);
    let zenith = vec3<f32>(0.03, 0.09, 0.24);
    let sky = mix(horizon, zenith, pow(h, 0.55));
    let sun_dot = max(dot(d, sun_dir), 0.0);
    let halo = pow(sun_dot, 32.0) * 0.22;
    let disc = pow(sun_dot, 600.0) * 4.0;
    return sky + vec3<f32>(1.0, 0.86, 0.62) * (halo + disc);
}

fn ggx_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let ndl = max(dot(n, l), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / max(PI * denom * denom, 0.00001);
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let gv = ndv / (ndv * (1.0 - k) + k);
    let gl = ndl / (ndl * (1.0 - k) + k);
    return (d * gv * gl) / max(4.0 * ndv * ndl, 0.001) * ndl;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_ocean(in: VertexOut) -> @location(0) vec4<f32> {
    let to_cam = u_ocean.camera_pos - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.0001);
    let sun_dir = normalize(u_ocean.sun_dir);
    let t = u_ocean.time * u_ocean.wave_speed;

    // Для дальней плоской зоны считаем нормали волн попиксельно
    var base_n = normalize(in.normal);
    var crest = in.crest;
    if (in.wave_damp < 0.999) {
        let px_w = eval_waves(in.world_pos.xz, u_ocean.wave_height, t, u_ocean.quality);
        base_n = normalize(mix(px_w.normal, base_n, in.wave_damp));
        crest = mix(px_w.crest, crest, in.wave_damp);
    }

    let horizon_fog = vec3<f32>(0.075, 0.155, 0.295);
    let fog_factor = select(0.0, smoothstep(85.0, 390.0, dist), u_ocean.is_infinite != 0u);

    if (u_ocean.quality == 0u) {
        let ndv = max(dot(base_n, v), 0.0);
        let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 4.0);
        let base = mix(u_ocean.deep_color * 0.65, u_ocean.shallow_color * 0.55, crest * 0.5);
        let refl = sky_color(reflect(-v, base_n), sun_dir);
        let spec = ggx_spec(base_n, v, sun_dir, 0.11) * 1.4;
        let col = aces_tonemap(mix(base, refl, fresnel * 0.85) + vec3<f32>(1.0, 0.91, 0.72) * spec);
        return vec4<f32>(mix(col, horizon_fog, fog_factor), 1.0);
    }

    let layers = select(3, 6, u_ocean.quality >= 2u);
    let g = capillary_grad(in.world_pos.xz, t, layers, dist);
    let n = normalize(base_n + vec3<f32>(-g.x, 0.0, -g.y));

    let ndv = max(dot(n, v), 0.001);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
    let refl = sky_color(reflect(-v, n), sun_dir);

    let deep = u_ocean.deep_color * 0.45;
    let shallow = u_ocean.shallow_color * 0.75;
    var under_col = mix(deep, shallow, pow(crest, 2.0) * 0.65);

    if (u_ocean.quality >= 2u) {
        let screen_size = vec2<f32>(textureDimensions(bg_tex));
        let uv = in.clip_position.xy / screen_size;
        let refr_uv = clamp(uv + n.xz * 0.024, vec2<f32>(0.002), vec2<f32>(0.998));
        let bg = textureSampleLevel(bg_tex, linear_sampler, refr_uv, 0.0).rgb;
        let absorption = exp(-vec3<f32>(1.6, 0.65, 0.35) * (0.9 + (1.0 - ndv) * 1.4));
        under_col = mix(under_col, bg * absorption, 0.32);
    }

    let sss_wrap = max(dot(v, normalize(-sun_dir + n * 0.6)), 0.0);
    let sss = pow(sss_wrap, 5.0) * pow(crest, 1.8) * vec3<f32>(0.04, 0.42, 0.40) * 1.4;

    let rough_sharp = select(0.085, 0.048, u_ocean.quality >= 2u);
    let spec_sharp = ggx_spec(n, v, sun_dir, rough_sharp) * 1.9;
    let spec_broad = ggx_spec(n, v, sun_dir, 0.24) * 0.32;
    let sun_col = vec3<f32>(1.0, 0.90, 0.70) * (spec_sharp + spec_broad);

    let foam_fade = clamp(1.0 - dist / 140.0, 0.0, 1.0);
    let foam_web = lacy_foam(in.world_pos.xz, t);
    let crest_mask = smoothstep(0.60, 0.96, crest);
    let foam = crest_mask * foam_web * u_ocean.foam_amount * foam_fade;
    let foam_col = vec3<f32>(0.88, 0.93, 0.98) * (0.45 + 0.55 * max(dot(n, sun_dir), 0.0));

    var linear = mix(under_col + sss, refl, clamp(fresnel * 0.92, 0.0, 0.96)) + sun_col;
    linear = mix(linear, foam_col, clamp(foam * 0.85, 0.0, 0.88));

    let mapped = aces_tonemap(linear);
    return vec4<f32>(mix(mapped, horizon_fog, fog_factor), 1.0);
}

struct FsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_copy(@builtin(vertex_index) vid: u32) -> FsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;

    var out: FsOut;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_copy(in: FsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(bg_tex, linear_sampler, in.uv, 0.0);
}
