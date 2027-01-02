use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::ocean::{OceanQuality, OceanSettings};
use crate::scene::LightGpuData;

use super::gpu_types::DEPTH_FORMAT;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OceanVertex {
    pos: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OceanUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time: f32,
    shallow_color: [f32; 3],
    water_level: f32,
    deep_color: [f32; 3],
    wave_height: f32,
    sun_dir: [f32; 3],
    wave_speed: f32,
    grid_origin: [f32; 2],
    grid_scale: f32,
    foam_amount: f32,
    quality: u32,
    is_infinite: u32,
    _pad: [f32; 2],
}

struct GridMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

pub(super) struct OceanPass {
    _scene_tex: wgpu::Texture,
    pub scene_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,

    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    ocean_pipe: wgpu::RenderPipeline,
    copy_pipe: wgpu::RenderPipeline,

    infinite_grid: GridMesh,
    finite_grid: GridMesh,
}

impl OceanPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let (_scene_tex, scene_view) = create_tex(device, width, height, color_format);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lemma-ocean-uniform"),
            size: std::mem::size_of::<OceanUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-ocean-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bg = make_bg(device, &bgl, &uniform_buf, &scene_view, &sampler);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lemma-ocean-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/ocean.wgsl"))),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lemma-ocean-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<OceanVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        };

        let ocean_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lemma-ocean-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ocean"),
                buffers: &[vbuf_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ocean"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let copy_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lemma-ocean-copy-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_copy"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_copy"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let infinite_grid = build_grid(device, 112, true);
        let finite_grid = build_grid(device, 64, false);

        Self {
            _scene_tex,
            scene_view,
            sampler,
            uniform_buf,
            bgl,
            bg,
            ocean_pipe,
            copy_pipe,
            infinite_grid,
            finite_grid,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        let (tex, view) = create_tex(device, width, height, color_format);
        self._scene_tex = tex;
        self.scene_view = view;
        self.bg = make_bg(device, &self.bgl, &self.uniform_buf, &self.scene_view, &self.sampler);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        settings: &OceanSettings,
        lights: &[LightGpuData],
        view_proj: Mat4,
        camera_pos: Vec3,
        time: f32,
        needs_copy: bool,
    ) {
        let sun_dir = lights
            .iter()
            .find(|l| l.kind == 0)
            .map(|l| -Vec3::from_array(l.direction).normalize_or_zero())
            .filter(|d| d.length_squared() > 1e-5)
            .unwrap_or_else(|| settings.sun_direction.normalize_or_zero());

        let (grid, grid_origin, grid_scale, is_infinite) = match settings.size {
            None => {
                // Привязка к сетке, чтобы при движении камеры волны не «плыли»
                let snap = 0.75_f32;
                let gx = (camera_pos.x / snap).floor() * snap;
                let gz = (camera_pos.z / snap).floor() * snap;
                (&self.infinite_grid, [gx, gz], 1.0, 1u32)
            }
            Some(size) => (&self.finite_grid, [0.0, 0.0], size.max(1.0), 0u32),
        };

        let uniform = OceanUniform {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: camera_pos.to_array(),
            time,
            shallow_color: settings.shallow_color,
            water_level: settings.water_level,
            deep_color: settings.deep_color,
            wave_height: settings.wave_height.max(0.0),
            sun_dir: sun_dir.to_array(),
            wave_speed: settings.wave_speed,
            grid_origin,
            grid_scale,
            foam_amount: settings.foam_amount.clamp(0.0, 1.0),
            quality: settings.quality as u32,
            is_infinite,
            _pad: [0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        if needs_copy {
            let mut copy_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lemma-ocean-copy"),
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
            copy_pass.set_pipeline(&self.copy_pipe);
            copy_pass.set_bind_group(0, &self.bg, &[]);
            copy_pass.draw(0..3, 0..1);
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lemma-ocean-pass"),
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

        pass.set_pipeline(&self.ocean_pipe);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.set_vertex_buffer(0, grid.vb.slice(..));
        pass.set_index_buffer(grid.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..grid.index_count, 0, 0..1);
    }
}

fn build_grid(device: &wgpu::Device, n: usize, exponential: bool) -> GridMesh {
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    let half = (n as f32) * 0.5;
    let inner_cells = 32.0_f32;
    let inner_step = 0.75_f32;

    let map_axis = |idx: usize| -> f32 {
        let d = idx as f32 - half;
        if !exponential {
            return d / n as f32;
        }
        let ad = d.abs();
        if ad <= inner_cells {
            // Строго равномерная сетка вблизи камеры (совпадает с snap = 0.75)
            d * inner_step
        } else {
            let outer = ((n as f32) * 0.5 - inner_cells).max(1.0);
            let t = (ad - inner_cells) / outer;
            let dist = inner_cells * inner_step + t * (outer * inner_step) + t.powf(3.0) * 410.0;
            d.signum() * dist
        }
    };

    for z in 0..=n {
        let pz = map_axis(z);
        for x in 0..=n {
            let px = map_axis(x);
            verts.push(OceanVertex { pos: [px, 0.0, pz] });
        }
    }

    let stride = (n + 1) as u32;
    let mut indices = Vec::with_capacity(n * n * 6);
    for z in 0..n as u32 {
        for x in 0..n as u32 {
            let a = z * stride + x;
            let b = (z + 1) * stride + x;
            let c = a + 1;
            let d = b + 1;
            indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }

    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lemma-ocean-vb"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lemma-ocean-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GridMesh {
        vb,
        ib,
        index_count: indices.len() as u32,
    }
}

fn create_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lemma-ocean-scene"),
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

fn make_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    tex: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-ocean-bg"),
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

pub(super) fn recommended_quality(
    device_type: wgpu::DeviceType,
) -> OceanQuality {
    match device_type {
        wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu => OceanQuality::Low,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Other => OceanQuality::Medium,
        wgpu::DeviceType::DiscreteGpu => OceanQuality::Ultra,
    }
}
