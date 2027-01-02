use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::scene::RenderBatch;

use super::gpu_types::{instance_layout, vertex_layout, DEPTH_FORMAT};
use super::resources::ResourceCache;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VelocityUniform {
    view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    skybox_view_proj: [[f32; 4]; 4],
    prev_skybox_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MotionBlurUniform {
    strength: f32,
    sample_count: u32,
    _pad: [f32; 2],
}

pub(super) struct MotionBlurPass {
    _scene_texture: wgpu::Texture,
    pub scene_view: wgpu::TextureView,
    _velocity_texture: wgpu::Texture,
    velocity_view: wgpu::TextureView,

    linear_sampler: wgpu::Sampler,
    point_sampler: wgpu::Sampler,

    vel_uniform_buffer: wgpu::Buffer,
    vel_bind_group: wgpu::BindGroup,
    vel_skybox_pipeline: wgpu::RenderPipeline,
    vel_opaque_pipeline: wgpu::RenderPipeline,

    blur_uniform_buffer: wgpu::Buffer,
    blur_bgl: wgpu::BindGroupLayout,
    blur_bind_group: wgpu::BindGroup,
    blur_pipeline: wgpu::RenderPipeline,

    prev_view_proj: Option<Mat4>,
    prev_skybox_vp: Option<Mat4>,
}

impl MotionBlurPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let (scene_texture, scene_view) =
            create_color_target(device, "lemma-scene-color", width, height, color_format);
        let (velocity_texture, velocity_view) = create_color_target(
            device,
            "lemma-velocity-buffer",
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lemma-mb-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let point_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lemma-mb-point-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let vel_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lemma-velocity-uniform"),
            size: std::mem::size_of::<VelocityUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-velocity-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let vel_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lemma-velocity-bg"),
            layout: &vel_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: vel_uniform_buffer.as_entire_binding(),
            }],
        });

        let vel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lemma-velocity-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/velocity.wgsl")
)),
        });
        let vel_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lemma-velocity-pipeline-layout"),
            bind_group_layouts: &[&vel_bgl],
            push_constant_ranges: &[],
        });

        let vel_skybox_pipeline = build_velocity_pipeline(
            device,
            &vel_layout,
            &vel_shader,
            "vs_velocity_skybox",
            None,
            "lemma-vel-skybox-pipeline",
        );
        let vel_opaque_pipeline = build_velocity_pipeline(
            device,
            &vel_layout,
            &vel_shader,
            "vs_velocity",
            Some(wgpu::Face::Back),
            "lemma-vel-opaque-pipeline",
        );

        let blur_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lemma-motion-blur-uniform"),
            size: std::mem::size_of::<MotionBlurUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-motion-blur-bgl"),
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
                tex_bgl_entry(1),
                sampler_bgl_entry(2, wgpu::SamplerBindingType::Filtering),
                tex_bgl_entry(3),
                sampler_bgl_entry(4, wgpu::SamplerBindingType::NonFiltering),
            ],
        });

        let blur_bind_group = create_blur_bind_group(
            device,
            &blur_bgl,
            &blur_uniform_buffer,
            &scene_view,
            &linear_sampler,
            &velocity_view,
            &point_sampler,
        );

        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lemma-motion-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/motion_blur.wgsl"))),
        });
        let blur_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lemma-motion-blur-pipeline-layout"),
            bind_group_layouts: &[&blur_bgl],
            push_constant_ranges: &[],
        });

        let blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lemma-motion-blur-pipeline"),
            layout: Some(&blur_layout),
            vertex: wgpu::VertexState {
                module: &blur_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blur_shader,
                entry_point: Some("fs_motion_blur"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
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
        });

        Self {
            _scene_texture: scene_texture,
            scene_view,
            _velocity_texture: velocity_texture,
            velocity_view,
            linear_sampler,
            point_sampler,
            vel_uniform_buffer,
            vel_bind_group,
            vel_skybox_pipeline,
            vel_opaque_pipeline,
            blur_uniform_buffer,
            blur_bgl,
            blur_bind_group,
            blur_pipeline,
            prev_view_proj: None,
            prev_skybox_vp: None,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        let (scene_tex, scene_view) =
            create_color_target(device, "lemma-scene-color", width, height, color_format);
        let (vel_tex, vel_view) = create_color_target(
            device,
            "lemma-velocity-buffer",
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        self._scene_texture = scene_tex;
        self.scene_view = scene_view;
        self._velocity_texture = vel_tex;
        self.velocity_view = vel_view;

        self.blur_bind_group = create_blur_bind_group(
            device,
            &self.blur_bgl,
            &self.blur_uniform_buffer,
            &self.scene_view,
            &self.linear_sampler,
            &self.velocity_view,
            &self.point_sampler,
        );
    }

    pub(super) fn update_prev_matrices(&mut self, view_proj: Mat4, skybox_vp: Mat4) {
        self.prev_view_proj = Some(view_proj);
        self.prev_skybox_vp = Some(skybox_vp);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        current_view_proj: Mat4,
        current_skybox_vp: Mat4,
        instances: wgpu::BufferSlice<'_>,
        resources: &ResourceCache,
        skybox_batches: &[RenderBatch],
        opaque_batches: &[RenderBatch],
        level: u32,
    ) {
        let vel_uniform = VelocityUniform {
            view_proj: current_view_proj.to_cols_array_2d(),
            prev_view_proj: self
                .prev_view_proj
                .unwrap_or(current_view_proj)
                .to_cols_array_2d(),
            skybox_view_proj: current_skybox_vp.to_cols_array_2d(),
            prev_skybox_view_proj: self
                .prev_skybox_vp
                .unwrap_or(current_skybox_vp)
                .to_cols_array_2d(),
        };
        queue.write_buffer(&self.vel_uniform_buffer, 0, bytemuck::bytes_of(&vel_uniform));

        // Pass A: Velocity buffer (переиспользует depth_view без записи в глубину)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lemma-velocity-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.velocity_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 127.0 / 255.0,
                            g: 128.0 / 255.0,
                            b: 127.0 / 255.0,
                            a: 128.0 / 255.0,
                        }),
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

            pass.set_bind_group(0, &self.vel_bind_group, &[]);
            pass.set_vertex_buffer(1, instances);

            if !skybox_batches.is_empty() {
                pass.set_pipeline(&self.vel_skybox_pipeline);
                draw_geometry(&mut pass, resources, skybox_batches);
            }
            if !opaque_batches.is_empty() {
                pass.set_pipeline(&self.vel_opaque_pipeline);
                draw_geometry(&mut pass, resources, opaque_batches);
            }
        }

        // Pass B: Fullscreen Motion Blur
        let sample_count = (level * 6).clamp(6, 24);
        let strength = match level {
            1 => 0.65,
            2 => 1.15,
            n => (0.45 + n as f32 * 0.35).min(1.8),
        };
        let blur_uniform = MotionBlurUniform {
            strength,
            sample_count,
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(
            &self.blur_uniform_buffer,
            0,
            bytemuck::bytes_of(&blur_uniform),
        );

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lemma-motion-blur-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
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

        pass.set_pipeline(&self.blur_pipeline);
        pass.set_bind_group(0, &self.blur_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn draw_geometry<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    resources: &'a ResourceCache,
    batches: &[RenderBatch],
) {
    for batch in batches {
        if let Some(mesh) = resources.mesh(batch.mesh_id.index) {
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
        }
    }
}

fn build_velocity_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs_entry: &str,
    cull_mode: Option<wgpu::Face>,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            buffers: &[vertex_layout(), instance_layout()],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_velocity"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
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

fn tex_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn sampler_bgl_entry(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(kind),
        count: None,
    }
}

fn create_color_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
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
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_blur_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    scene_view: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    velocity_view: &wgpu::TextureView,
    point_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-motion-blur-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(velocity_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(point_sampler),
            },
        ],
    })
}
