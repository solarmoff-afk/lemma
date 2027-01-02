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

struct BlurUniform {
    texel_size: vec2<f32>,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> blur: BlurUniform;
@group(0) @binding(1) var ssao_raw_tex: texture_2d<f32>;
@group(0) @binding(2) var g_depth_tex: texture_2d<f32>;
@group(0) @binding(3) var point_sampler: sampler;

fn unpack_unorm16(rg: vec2<f32>) -> f32 {
    return rg.x + rg.y / 255.0;
}

@fragment
fn fs_blur(in: VertexOut) -> @location(0) vec4<f32> {
    let center_d = textureSampleLevel(g_depth_tex, point_sampler, in.uv, 0.0);
    if (center_d.b < 0.5) {
        return vec4<f32>(1.0);
    }
    let cz = unpack_unorm16(center_d.xy) * 64.0;

    var sum = 0.0;
    var wsum = 0.0;
    for (var x = -2; x <= 2; x = x + 1) {
        for (var y = -2; y <= 2; y = y + 1) {
            let suv = clamp(
                in.uv + vec2<f32>(f32(x), f32(y)) * blur.texel_size,
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
            let sd = textureSampleLevel(g_depth_tex, point_sampler, suv, 0.0);
            if (sd.b < 0.5) {
                continue;
            }
            let dz = abs(unpack_unorm16(sd.xy) * 64.0 - cz);
            let w = exp(-dz * dz * 12.0);
            sum = sum + textureSampleLevel(ssao_raw_tex, point_sampler, suv, 0.0).r * w;
            wsum = wsum + w;
        }
    }
    let ao = sum / max(wsum, 0.0001);
    return vec4<f32>(ao, ao, ao, 1.0);
}
