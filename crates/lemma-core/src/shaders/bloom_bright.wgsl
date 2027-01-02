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

struct ThresholdUniform {
    threshold: f32,
    knee: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> thresh: ThresholdUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

@fragment
fn fs_bright(in: VertexOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(src_tex, linear_sampler, in.uv, 0.0).rgb;
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = clamp(luma - thresh.threshold + thresh.knee, 0.0, 2.0 * thresh.knee);
    let soft_contrib = (soft * soft) / max(4.0 * thresh.knee, 0.0001);
    let contrib = max(soft_contrib, luma - thresh.threshold) / max(luma, 0.0001);
    return vec4<f32>(c * clamp(contrib, 0.0, 1.0), 1.0);
}
