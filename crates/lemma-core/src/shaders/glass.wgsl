struct GlassUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u_glass: GlassUniform;
@group(0) @binding(1) var bg_sharp: texture_2d<f32>;
@group(0) @binding(2) var bg_blur: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct GlassInstance {
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
    @location(7) params: vec4<f32>, // opacity, dirt, frost, refraction
    @location(8) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) view_normal: vec3<f32>,
    @location(3) metric_pos: vec3<f32>,
    @location(4) params: vec4<f32>,
    @location(5) color: vec4<f32>,
};

@vertex
fn vs_glass(vert: VertexInput, inst: GlassInstance) -> VertexOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(vert.position, 1.0);
    let world_normal = (model * vec4<f32>(vert.normal, 0.0)).xyz;
    let view_normal = (u_glass.view * vec4<f32>(world_normal, 0.0)).xyz;

    let scale_vec = vec3<f32>(
        length(inst.model_0.xyz),
        length(inst.model_1.xyz),
        length(inst.model_2.xyz),
    );

    var out: VertexOut;
    out.clip_position = u_glass.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_normal;
    out.view_normal = view_normal;
    out.metric_pos = vert.position * scale_vec;
    out.params = inst.params;
    out.color = inst.color;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    let q = fract(p * 0.1031);
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn fbm4(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v = v + a * noise3(q);
        q = q * 2.17 + vec3<f32>(11.3, 5.7, 17.1);
        a = a * 0.5;
    }
    return v;
}

fn sample_frosted(uv: vec2<f32>, frost: f32, disp: f32, screen_px: vec2<f32>) -> vec3<f32> {
    let min_uv = vec2<f32>(0.002);
    let max_uv = vec2<f32>(0.998);

    let uv_r = clamp(uv + vec2<f32>( disp, 0.0), min_uv, max_uv);
    let uv_g = clamp(uv, min_uv, max_uv);
    let uv_b = clamp(uv - vec2<f32>( disp, 0.0), min_uv, max_uv);

    let sharp = vec3<f32>(
        textureSampleLevel(bg_sharp, linear_sampler, uv_r, 0.0).r,
        textureSampleLevel(bg_sharp, linear_sampler, uv_g, 0.0).g,
        textureSampleLevel(bg_sharp, linear_sampler, uv_b, 0.0).b,
    );

    if (frost <= 0.005) {
        return sharp;
    }

    // Пескоструйное микрозерно + расширенное рассеяние по bg_blur
    let rnd = fract(52.9829189 * fract(dot(screen_px, vec2<f32>(0.06711056, 0.00583715))));
    let ang = rnd * 6.2831853;
    let spread = frost * 0.0085;

    var blur_acc = vec3<f32>(0.0);
    for (var i = 0; i < 6; i = i + 1) {
        let a = ang + f32(i) * 1.0471975;
        let off = vec2<f32>(cos(a), sin(a)) * spread;
        blur_acc = blur_acc + textureSampleLevel(
            bg_blur,
            linear_sampler,
            clamp(uv + off, min_uv, max_uv),
            0.0,
        ).rgb;
    }
    let blurred = blur_acc / 6.0;
    return mix(sharp, blurred, frost);
}

@fragment
fn fs_glass(in: VertexOut) -> @location(0) vec4<f32> {
    let opacity = in.params.x;
    let dirt = in.params.y;
    let frost = in.params.z;
    let refraction = in.params.w;

    let screen_size = vec2<f32>(textureDimensions(bg_sharp));
    let screen_uv = in.clip_position.xy / screen_size;

    let w_n = normalize(in.world_normal);
    let v_n = normalize(in.view_normal);
    let view_dir = normalize(u_glass.camera_pos - in.world_pos);
    let n_dot_v = max(abs(dot(w_n, view_dir)), 0.0);

    // 1. Органические разводы (усиливают матовость и слегка приглушают свет без волн)
    let m = in.metric_pos;
    let smudge_raw = fbm4(m * 1.9 + vec3<f32>(2.4, 1.1, 0.7));
    let smudge = smoothstep(0.42, 0.76, smudge_raw);

    // 2. Тончайшие разнонаправленные микроцарапины (в метрическом масштабе)
    let rot1 = vec3<f32>(m.x * 0.8 + m.y * 0.6, m.y * 0.8 - m.x * 0.6, m.z);
    let rot2 = vec3<f32>(m.x * 0.6 - m.y * 0.8, m.y * 0.6 + m.x * 0.8, m.z);
    let s1 = abs(noise3(vec3<f32>(rot1.x * 2.5, rot1.y * 42.0, rot1.z * 6.0)) - 0.5);
    let s2 = abs(noise3(vec3<f32>(rot2.x * 3.0, rot2.y * 55.0, rot2.z * 8.0)) - 0.5);
    let scratch_mask = smoothstep(0.44, 0.495, max(s1, s2)) * smoothstep(0.48, 0.72, smudge_raw);

    // 3. Микроскопические пылинки / включения (без крупных «пузырей»)
    let dust = smoothstep(0.91, 0.985, noise3(m * 36.0 + vec3<f32>(4.1, 7.3, 2.9)));

    let dirt_frost = smudge * dirt * 0.52;
    let dirt_absorb = (smudge * 0.35 + dust * 0.55) * dirt;
    let scratch_scatter = scratch_mask * dirt * 0.14;

    // 4. Физически корректное преломление от нормали поверхности (без желейной ряби)
    let edge_curve = 0.6 + 0.7 * pow(1.0 - n_dot_v, 1.5);
    let bend = v_n.xy * (refraction * 0.11 * edge_curve);
    let refr_uv = clamp(screen_uv - bend, vec2<f32>(0.002), vec2<f32>(0.998));

    let eff_frost = clamp(frost + dirt_frost, 0.0, 1.0);
    let dispersion = refraction * 0.0045 * (1.0 - eff_frost * 0.8);
    let bg = sample_frosted(refr_uv, eff_frost, dispersion, in.clip_position.xy);

    // 5. Закон Бугера — Ламберта: естественное окрашивание и затемнение без белёсого тумана
    let tint = clamp(in.color.rgb, vec3<f32>(0.02), vec3<f32>(1.0));
    let thickness = 1.0 + (1.0 - n_dot_v) * 1.4;
    let absorb_rgb = (vec3<f32>(1.0) - tint) * (opacity * 3.8 + 0.28) * thickness;
    var transmitted = bg * exp(-absorb_rgb) * (1.0 - opacity * 0.38);

    // Поглощение на разводах/пыли + лёгкое рассеяние на царапинах и матовом стекле
    transmitted = transmitted * (1.0 - clamp(dirt_absorb * 0.45, 0.0, 0.6));
    let frost_scatter = tint * (eff_frost * 0.08 + scratch_scatter);

    // Реалистичный затемнённый кант Френеля по краям стекла
    let rim = pow(1.0 - n_dot_v, 3.5) * 0.35;
    let final_col = transmitted * (1.0 - rim) + frost_scatter;

    return vec4<f32>(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
