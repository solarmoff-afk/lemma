use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::scene::{GlassBatch, GlassInstanceData};

use super::buffers::DynamicBuffer;
use super::gpu_types::{vertex_layout, DEPTH_FORMAT};
use super::resources::ResourceCache;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlassUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    _pad: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuGlassInstance {
    model: [[f32; 4]; 4],
    params: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlurUniform {
    direction: [f32; 2],
    _pad: [f32; 2],
}

const GLASS_INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 16,
        shader_location: 4,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 32,
        shader_location: 5,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 48,
        shader_location: 6,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 64,
        shader_location: 7,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 80,
        shader_location: 8,
        format: wgpu::VertexFormat::Float32x4,
    },
];

pub(super) struct GlassPass {
    half_w: u32,
    half_h: u32,

    _scene_tex: wgpu::Texture,
    pub scene_view: wgpu::TextureView,
    _blur_ping_tex: wgpu::Texture,
    blur_ping_view: wgpu::TextureView,
    _blur_pong_tex: wgpu::Texture,
    blur_pong_view: wgpu::TextureView,

    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    instance_buf: DynamicBuffer,
    instance_staging: Vec<GpuGlassInstance>,

    copy_buf: wgpu::Buffer,
    blur_h_buf: wgpu::Buffer,
    blur_v_buf: wgpu::Buffer,

    blur_bgl: wgpu::BindGroupLayout,
    copy_bg: wgpu::BindGroup,
    blur_h0_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_pipe: wgpu::RenderPipeline,
    copy_pipe: wgpu::RenderPipeline,

    glass_bgl: wgpu::BindGroupLayout,
    glass_bg: wgpu::BindGroup,
    glass_pipe: wgpu::RenderPipeline,
}

impl GlassPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);

        let (_scene_tex, scene_view) =
            create_tex(device, "lemma-glass-scene", width, height, color_format);
        let (_blur_ping_tex, blur_ping_view) =
            create_tex(device, "lemma-glass-blur-ping", half_w, half_h, color_format);
        let (_blur_pong_tex, blur_pong_view) =
            create_tex(device, "lemma-glass-blur-pong", half_w, half_h, color_format);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buf = make_buf::<GlassUniform>(device, "lemma-glass-uniform");
        let copy_buf = make_buf::<BlurUniform>(device, "lemma-glass-copy-u");
        let blur_h_buf = make_buf::<BlurUniform>(device, "lemma-glass-blur-h");
        let blur_v_buf = make_buf::<BlurUniform>(device, "lemma-glass-blur-v");

        let instance_buf = DynamicBuffer::new(
            device,
            "lemma-glass-instances",
            64,
            std::mem::size_of::<GpuGlassInstance>(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-glass-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_entry(1),
                sampler_entry(2),
            ],
        });

        let copy_bg = make_blur_bg(device, &blur_bgl, &copy_buf, &scene_view, &sampler);
        let blur_h0_bg = make_blur_bg(device, &blur_bgl, &blur_h_buf, &scene_view, &sampler);
        let blur_v_bg = make_blur_bg(device, &blur_bgl, &blur_v_buf, &blur_pong_view, &sampler);
        let blur_h_bg = make_blur_bg(device, &blur_bgl, &blur_h_buf, &blur_ping_view, &sampler);

        let blur_pipe = make_blur_pipe(device, &blur_bgl, color_format, "lemma-glass-blur-pipe");
        let copy_pipe = make_blur_pipe(device, &blur_bgl, color_format, "lemma-glass-copy-pipe");

        let glass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-glass-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3),
            ],
        });
        let glass_bg = make_glass_bg(
            device,
            &glass_bgl,
            &uniform_buf,
            &scene_view,
            &blur_ping_view,
            &sampler,
        );
        let glass_pipe = make_glass_pipe(device, &glass_bgl, color_format);

        Self {
            half_w,
            half_h,
            _scene_tex,
            scene_view,
            _blur_ping_tex,
            blur_ping_view,
            _blur_pong_tex,
            blur_pong_view,
            sampler,
            uniform_buf,
            instance_buf,
            instance_staging: Vec::new(),
            copy_buf,
            blur_h_buf,
            blur_v_buf,
            blur_bgl,
            copy_bg,
            blur_h0_bg,
            blur_v_bg,
            blur_h_bg,
            blur_pipe,
            copy_pipe,
            glass_bgl,
            glass_bg,
            glass_pipe,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        self.half_w = (width / 2).max(1);
        self.half_h = (height / 2).max(1);

        let (st, sv) = create_tex(device, "lemma-glass-scene", width, height, color_format);
        let (pt, pv) = create_tex(
            device,
            "lemma-glass-blur-ping",
            self.half_w,
            self.half_h,
            color_format,
        );
        let (qt, qv) = create_tex(
            device,
            "lemma-glass-blur-pong",
            self.half_w,
            self.half_h,
            color_format,
        );

        self._scene_tex = st;
        self.scene_view = sv;
        self._blur_ping_tex = pt;
        self.blur_ping_view = pv;
        self._blur_pong_tex = qt;
        self.blur_pong_view = qv;

        self.copy_bg = make_blur_bg(
            device,
            &self.blur_bgl,
            &self.copy_buf,
            &self.scene_view,
            &self.sampler,
        );
        self.blur_h0_bg = make_blur_bg(
            device,
            &self.blur_bgl,
            &self.blur_h_buf,
            &self.scene_view,
            &self.sampler,
        );
        self.blur_v_bg = make_blur_bg(
            device,
            &self.blur_bgl,
            &self.blur_v_buf,
            &self.blur_pong_view,
            &self.sampler,
        );
        self.blur_h_bg = make_blur_bg(
            device,
            &self.blur_bgl,
            &self.blur_h_buf,
            &self.blur_ping_view,
            &self.sampler,
        );
        self.glass_bg = make_glass_bg(
            device,
            &self.glass_bgl,
            &self.uniform_buf,
            &self.scene_view,
            &self.blur_ping_view,
            &self.sampler,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        view: Mat4,
        view_proj: Mat4,
        camera_pos: Vec3,
        resources: &ResourceCache,
        glass_batches: &[GlassBatch],
        glass_instances: &[GlassInstanceData],
    ) {
        if glass_batches.is_empty() || glass_instances.is_empty() {
            return;
        }

        // 1. Размытый фон для матового стекла (используем bloom_blur.wgsl)
        let copy_u = BlurUniform {
            direction: [0.0, 0.0],
            _pad: [0.0, 0.0],
        };
        let inv_w = 1.0 / self.half_w as f32;
        let inv_h = 1.0 / self.half_h as f32;
        let blur_h = BlurUniform {
            direction: [inv_w * 2.2, 0.0],
            _pad: [0.0, 0.0],
        };
        let blur_v = BlurUniform {
            direction: [0.0, inv_h * 2.2],
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.copy_buf, 0, bytemuck::bytes_of(&copy_u));
        queue.write_buffer(&self.blur_h_buf, 0, bytemuck::bytes_of(&blur_h));
        queue.write_buffer(&self.blur_v_buf, 0, bytemuck::bytes_of(&blur_v));

        // Копия чистого фона в target_view
        run_fs(encoder, target_view, &self.copy_pipe, &self.copy_bg, "glass-copy");

        // 3 итерации blur для густой матовости при frost = 1.0
        run_fs(encoder, &self.blur_pong_view, &self.blur_pipe, &self.blur_h0_bg, "glass-bh0");
        run_fs(encoder, &self.blur_ping_view, &self.blur_pipe, &self.blur_v_bg, "glass-bv0");
        for _ in 0..2 {
            run_fs(encoder, &self.blur_pong_view, &self.blur_pipe, &self.blur_h_bg, "glass-bh");
            run_fs(encoder, &self.blur_ping_view, &self.blur_pipe, &self.blur_v_bg, "glass-bv");
        }

        // 2. Загрузка инстансов стекла
        self.instance_buf.ensure_capacity(device, glass_instances.len());
        self.instance_staging.clear();
        self.instance_staging
            .extend(glass_instances.iter().map(|g| GpuGlassInstance {
                model: g.model,
                params: g.params,
                color: g.color,
            }));
        self.instance_buf.write(queue, &self.instance_staging);

        let uniform = GlassUniform {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            camera_pos: camera_pos.to_array(),
            _pad: 0.0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        // 3. Отрисовка стёкол поверх target_view (с read-only depth test)
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lemma-glass-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_pipeline(&self.glass_pipe);
        pass.set_bind_group(0, &self.glass_bg, &[]);
        pass.set_vertex_buffer(1, self.instance_buf.slice());

        for batch in glass_batches {
            if let Some(mesh) = resources.mesh(batch.mesh_id.index) {
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
            }
        }
    }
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

fn make_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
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

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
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

fn make_blur_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    tex: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-glass-blur-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(tex),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_glass_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    sharp: &wgpu::TextureView,
    blur: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-glass-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(sharp),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(blur),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_blur_pipe(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
            "../shaders/bloom_blur.wgsl"
        ))),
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
            entry_point: Some("fs_blur"),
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

fn make_glass_pipe(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lemma-glass-shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/glass.wgsl"))),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lemma-glass-layout"),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    let inst_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<GpuGlassInstance>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &GLASS_INSTANCE_ATTRS,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lemma-glass-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_glass"),
            buffers: &[vertex_layout(), inst_layout],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_glass"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
