use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4Swizzles};

use crate::scene::LightGpuData;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RaysUniform {
    light_uv: [f32; 2],
    density: f32,
    weight: f32,
    light_color: [f32; 3],
    decay: f32,
    exposure: f32,
    fade: f32,
    _pad: [f32; 2],
}

pub(super) struct GodRaysPass {
    _input_tex: wgpu::Texture,
    pub input_view: wgpu::TextureView,
    _occ_tex: wgpu::Texture,
    occ_view: wgpu::TextureView,

    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,

    occ_bgl: wgpu::BindGroupLayout,
    occ_bg: wgpu::BindGroup,
    occ_pipe: wgpu::RenderPipeline,

    rays_bgl: wgpu::BindGroupLayout,
    rays_bg: wgpu::BindGroup,
    rays_pipe: wgpu::RenderPipeline,
}

impl GodRaysPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let rgba = wgpu::TextureFormat::Rgba8Unorm;

        let (_input_tex, input_view) =
            create_tex(device, "lemma-godrays-input", width, height, color_format);
        let (_occ_tex, occ_view) = create_tex(device, "lemma-godrays-occ", half_w, half_h, rgba);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lemma-godrays-uniform"),
            size: std::mem::size_of::<RaysUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let occ_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-godrays-occ-bgl"),
            entries: &[tex_entry(0), sampler_entry(1)],
        });
        let rays_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-godrays-rays-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3),
            ],
        });

        let occ_bg = make_occ_bg(device, &occ_bgl, &input_view, &sampler);
        let rays_bg = make_rays_bg(
            device,
            &rays_bgl,
            &uniform_buf,
            &input_view,
            &occ_view,
            &sampler,
        );

        let occ_pipe = make_pipe(device, &occ_bgl, include_str!("../shaders/god_rays_occ.wgsl"), "fs_occ", rgba, "godrays-occ");
        let rays_pipe = make_pipe(
            device,
            &rays_bgl,
            include_str!("../shaders/god_rays_rays.wgsl"),
            "fs_rays",
            color_format,
            "godrays-rays",
        );

        Self {
            _input_tex,
            input_view,
            _occ_tex,
            occ_view,
            sampler,
            uniform_buf,
            occ_bgl,
            occ_bg,
            occ_pipe,
            rays_bgl,
            rays_bg,
            rays_pipe,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let rgba = wgpu::TextureFormat::Rgba8Unorm;

        let (it, iv) = create_tex(device, "lemma-godrays-input", width, height, color_format);
        let (ot, ov) = create_tex(device, "lemma-godrays-occ", half_w, half_h, rgba);

        self._input_tex = it;
        self.input_view = iv;
        self._occ_tex = ot;
        self.occ_view = ov;

        self.occ_bg = make_occ_bg(device, &self.occ_bgl, &self.input_view, &self.sampler);
        self.rays_bg = make_rays_bg(
            device,
            &self.rays_bgl,
            &self.uniform_buf,
            &self.input_view,
            &self.occ_view,
            &self.sampler,
        );
    }

    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        lights: &[LightGpuData],
        view_proj: Mat4,
        camera_pos: Vec3,
    ) {
        let (light_uv, light_color, fade) = find_ray_light(lights, view_proj, camera_pos);
        let uniform = RaysUniform {
            light_uv: light_uv.to_array(),
            density: 0.72,
            weight: 0.022,
            light_color,
            decay: 0.955,
            exposure: 0.75,
            fade,
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        run_fs(encoder, &self.occ_view, &self.occ_pipe, &self.occ_bg, "godrays-occ");
        run_fs(encoder, target_view, &self.rays_pipe, &self.rays_bg, "godrays-rays");
    }
}

fn find_ray_light(
    lights: &[LightGpuData],
    view_proj: Mat4,
    camera_pos: Vec3,
) -> (Vec2, [f32; 3], f32) {
    let (world_pos, color) = if let Some(pt) = lights.iter().find(|l| l.kind == 1 || l.kind == 2) {
        (Vec3::from_array(pt.position), pt.color)
    } else if let Some(dir) = lights.iter().find(|l| l.kind == 0) {
        (
            camera_pos - Vec3::from_array(dir.direction).normalize_or_zero() * 100.0,
            dir.color,
        )
    } else {
        return (Vec2::new(0.5, 0.5), [1.0, 1.0, 1.0], 0.0);
    };

    let clip = view_proj * world_pos.extend(1.0);
    if clip.w <= 0.001 {
        return (Vec2::new(0.5, 0.5), color, 0.0);
    }

    let ndc = clip.xy() / clip.w;
    let uv = Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let dist_from_center = (uv - Vec2::splat(0.5)).length();
    let fade = (1.0 - ((dist_from_center - 0.5) / 0.85).clamp(0.0, 1.0)).max(0.0);
    (uv, color, fade)
}

fn run_fs(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    label: &str,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}

fn create_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn make_occ_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-godrays-occ-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_rays_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    scene: &wgpu::TextureView,
    occ: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-godrays-rays-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(occ),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_pipe(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    wgsl: &str,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl)),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
