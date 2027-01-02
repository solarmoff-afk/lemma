use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::scene::RenderBatch;

use super::gpu_types::{instance_layout, vertex_layout, DEPTH_FORMAT};
use super::resources::ResourceCache;

const SSAO_MAX_DIST: f32 = 64.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GbufUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SsaoUniform {
    proj: [[f32; 4]; 4],
    inv_proj_xy: [f32; 2],
    radius: f32,
    bias: f32,
    intensity: f32,
    power: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlurUniform {
    texel_size: [f32; 2],
    _pad: [f32; 2],
}

pub(super) struct SsaoPass {
    width: u32,
    height: u32,

    _scene_tex: wgpu::Texture,
    pub scene_view: wgpu::TextureView,
    _g_normal_tex: wgpu::Texture,
    g_normal_view: wgpu::TextureView,
    _g_depth_tex: wgpu::Texture,
    g_depth_view: wgpu::TextureView,
    _ssao_raw_tex: wgpu::Texture,
    ssao_raw_view: wgpu::TextureView,
    _ssao_blur_tex: wgpu::Texture,
    ssao_blur_view: wgpu::TextureView,

    linear_sampler: wgpu::Sampler,
    point_sampler: wgpu::Sampler,

    gbuf_uniform: wgpu::Buffer,
    gbuf_bg: wgpu::BindGroup,
    gbuf_pipeline: wgpu::RenderPipeline,

    ssao_uniform: wgpu::Buffer,
    ssao_bgl: wgpu::BindGroupLayout,
    ssao_bg: wgpu::BindGroup,
    ssao_pipeline: wgpu::RenderPipeline,

    blur_uniform: wgpu::Buffer,
    blur_bgl: wgpu::BindGroupLayout,
    blur_bg: wgpu::BindGroup,
    blur_pipeline: wgpu::RenderPipeline,

    comp_bgl: wgpu::BindGroupLayout,
    comp_bg: wgpu::BindGroup,
    comp_pipeline: wgpu::RenderPipeline,
}

impl SsaoPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let (_scene_tex, scene_view) =
            create_tex(device, "lemma-ssao-scene", width, height, color_format);
        let rgba = wgpu::TextureFormat::Rgba8Unorm;
        let (_g_normal_tex, g_normal_view) =
            create_tex(device, "lemma-g-normal", width, height, rgba);
        let (_g_depth_tex, g_depth_view) = create_tex(device, "lemma-g-depth", width, height, rgba);
        let (_ssao_raw_tex, ssao_raw_view) =
            create_tex(device, "lemma-ssao-raw", width, height, rgba);
        let (_ssao_blur_tex, ssao_blur_view) =
            create_tex(device, "lemma-ssao-blur", width, height, rgba);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let point_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let gbuf_uniform = create_uniform_buf::<GbufUniform>(device, "lemma-gbuf-uniform");
        let gbuf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-gbuf-bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let gbuf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lemma-gbuf-bg"),
            layout: &gbuf_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: gbuf_uniform.as_entire_binding(),
            }],
        });
        let gbuf_pipeline = build_gbuf_pipeline(device, &gbuf_bgl);

        let ssao_uniform = create_uniform_buf::<SsaoUniform>(device, "lemma-ssao-uniform");
        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-ssao-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3, wgpu::SamplerBindingType::NonFiltering),
            ],
        });
        let ssao_bg = make_ssao_bg(
            device,
            &ssao_bgl,
            &ssao_uniform,
            &g_normal_view,
            &g_depth_view,
            &point_sampler,
        );
        let ssao_pipeline = build_fs_pipeline(
            device,
            &ssao_bgl,
            include_str!("../shaders/ssao_raw.wgsl"),
            "fs_ssao",
            rgba,
            "lemma-ssao-pipeline",
        );

        let blur_uniform = create_uniform_buf::<BlurUniform>(device, "lemma-ssao-blur-uniform");
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-ssao-blur-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3, wgpu::SamplerBindingType::NonFiltering),
            ],
        });
        let blur_bg = make_ssao_bg(
            device,
            &blur_bgl,
            &blur_uniform,
            &ssao_raw_view,
            &g_depth_view,
            &point_sampler,
        );
        let blur_pipeline = build_fs_pipeline(
            device,
            &blur_bgl,
            include_str!("../shaders/ssao_blur.wgsl"),
            "fs_blur",
            rgba,
            "lemma-ssao-blur-pipeline",
        );

        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-ssao-comp-bgl"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3, wgpu::SamplerBindingType::Filtering),
                sampler_entry(4, wgpu::SamplerBindingType::NonFiltering),
            ],
        });
        let comp_bg = make_comp_bg(
            device,
            &comp_bgl,
            &scene_view,
            &ssao_blur_view,
            &g_depth_view,
            &linear_sampler,
            &point_sampler,
        );
        let comp_pipeline = build_fs_pipeline(
            device,
            &comp_bgl,
            include_str!("../shaders/ssao_comp.wgsl"),
            "fs_composite",
            color_format,
            "lemma-ssao-comp-pipeline",
        );

        Self {
            width,
            height,
            _scene_tex,
            scene_view,
            _g_normal_tex,
            g_normal_view,
            _g_depth_tex,
            g_depth_view,
            _ssao_raw_tex,
            ssao_raw_view,
            _ssao_blur_tex,
            ssao_blur_view,
            linear_sampler,
            point_sampler,
            gbuf_uniform,
            gbuf_bg,
            gbuf_pipeline,
            ssao_uniform,
            ssao_bgl,
            ssao_bg,
            ssao_pipeline,
            blur_uniform,
            blur_bgl,
            blur_bg,
            blur_pipeline,
            comp_bgl,
            comp_bg,
            comp_pipeline,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        self.width = width;
        self.height = height;
        let rgba = wgpu::TextureFormat::Rgba8Unorm;
        let (st, sv) = create_tex(device, "lemma-ssao-scene", width, height, color_format);
        let (nt, nv) = create_tex(device, "lemma-g-normal", width, height, rgba);
        let (dt, dv) = create_tex(device, "lemma-g-depth", width, height, rgba);
        let (rt, rv) = create_tex(device, "lemma-ssao-raw", width, height, rgba);
        let (bt, bv) = create_tex(device, "lemma-ssao-blur", width, height, rgba);

        self._scene_tex = st;
        self.scene_view = sv;
        self._g_normal_tex = nt;
        self.g_normal_view = nv;
        self._g_depth_tex = dt;
        self.g_depth_view = dv;
        self._ssao_raw_tex = rt;
        self.ssao_raw_view = rv;
        self._ssao_blur_tex = bt;
        self.ssao_blur_view = bv;

        self.ssao_bg = make_ssao_bg(
            device,
            &self.ssao_bgl,
            &self.ssao_uniform,
            &self.g_normal_view,
            &self.g_depth_view,
            &self.point_sampler,
        );
        self.blur_bg = make_ssao_bg(
            device,
            &self.blur_bgl,
            &self.blur_uniform,
            &self.ssao_raw_view,
            &self.g_depth_view,
            &self.point_sampler,
        );
        self.comp_bg = make_comp_bg(
            device,
            &self.comp_bgl,
            &self.scene_view,
            &self.ssao_blur_view,
            &self.g_depth_view,
            &self.linear_sampler,
            &self.point_sampler,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        view: Mat4,
        proj: Mat4,
        instances: wgpu::BufferSlice<'_>,
        resources: &ResourceCache,
        opaque_batches: &[RenderBatch],
    ) {
        let gbuf_u = GbufUniform {
            view_proj: (proj * view).to_cols_array_2d(),
            view: view.to_cols_array_2d(),
        };
        queue.write_buffer(&self.gbuf_uniform, 0, bytemuck::bytes_of(&gbuf_u));

        // 1. G-Buffer (normal + 16-bit linear depth)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lemma-gbuf-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.g_normal_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.5,
                                g: 0.5,
                                b: 1.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.g_depth_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 1.0,
                                g: 1.0,
                                b: 0.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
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
            pass.set_pipeline(&self.gbuf_pipeline);
            pass.set_bind_group(0, &self.gbuf_bg, &[]);
            pass.set_vertex_buffer(1, instances);
            for batch in opaque_batches {
                if batch.is_emissive {
                    continue;
                }
                if let Some(mesh) = resources.mesh(batch.mesh_id.index) {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                }
            }
        }

        // 2. SSAO Raw
        let ssao_u = SsaoUniform {
            proj: proj.to_cols_array_2d(),
            inv_proj_xy: [1.0 / proj.x_axis.x.max(1e-5), 1.0 / proj.y_axis.y.max(1e-5)],
            radius: 0.65,
            bias: 0.025,
            intensity: 1.5,
            power: 1.6,
            _pad: [0.0, SSAO_MAX_DIST],
        };
        queue.write_buffer(&self.ssao_uniform, 0, bytemuck::bytes_of(&ssao_u));
        run_fs(
            encoder,
            &self.ssao_raw_view,
            &self.ssao_pipeline,
            &self.ssao_bg,
            "lemma-ssao-raw-pass",
        );

        // 3. Bilateral Blur
        let blur_u = BlurUniform {
            texel_size: [1.0 / self.width.max(1) as f32, 1.0 / self.height.max(1) as f32],
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.blur_uniform, 0, bytemuck::bytes_of(&blur_u));
        run_fs(
            encoder,
            &self.ssao_blur_view,
            &self.blur_pipeline,
            &self.blur_bg,
            "lemma-ssao-blur-pass",
        );

        // 4. Composite scene * AO
        run_fs(
            encoder,
            target_view,
            &self.comp_pipeline,
            &self.comp_bg,
            "lemma-ssao-comp-pass",
        );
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
                load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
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

fn create_uniform_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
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

fn sampler_entry(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(kind),
        count: None,
    }
}

fn make_ssao_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    tex_a: &wgpu::TextureView,
    tex_b: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-ssao-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(tex_a),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(tex_b),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_comp_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::TextureView,
    ao: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    point_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-ssao-comp-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(ao),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(point_sampler),
            },
        ],
    })
}

fn build_gbuf_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lemma-gbuf-shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/ssao_gbuf.wgsl"))),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lemma-gbuf-layout"),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    let target = wgpu::ColorTargetState {
        format: wgpu::TextureFormat::Rgba8Unorm,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lemma-gbuf-pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_gbuf"),
            buffers: &[vertex_layout(), instance_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_gbuf"),
            targets: &[Some(target.clone()), Some(target)],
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
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_fs_pipeline(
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
