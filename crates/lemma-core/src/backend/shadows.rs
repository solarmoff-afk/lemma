use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::light::ShadowLevel;
use crate::scene::{InstanceData, LightGpuData, RenderBatch};

use super::buffers::DynamicBuffer;
use super::gpu_types::{instance_layout, vertex_layout, GpuShadowEntry, DEPTH_FORMAT};
use super::resources::ResourceCache;

pub(super) const SHADOW_ATLAS_SIZE: u32 = 2048;

const POINT_DIRS: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::NEG_Z),
    (Vec3::NEG_Y, Vec3::Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShadowUniform {
    light_view_proj: [[f32; 4]; 4],
}

pub(super) struct ShadowViewJob {
    pub x: u32,
    pub y: u32,
    pub size: u32,
    pub view_proj: Mat4,
}

pub(super) struct ShadowPlan {
    pub jobs: Vec<ShadowViewJob>,
    pub entries: Vec<GpuShadowEntry>,
    pub light_shadow_indices: Vec<i32>,
}

pub(super) struct ShadowPass {
    _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,

    uniform_stride: usize,
    uniform_buffer: DynamicBuffer,
    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    uniform_staging: Vec<u8>,

    last_cache_hash: Option<u64>,
}

impl ShadowPass {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lemma-shadow-atlas"),
            size: wgpu::Extent3d {
                width: SHADOW_ATLAS_SIZE,
                height: SHADOW_ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lemma-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let align = device.limits().min_uniform_buffer_offset_alignment.max(64) as usize;
        let uniform_stride = align.max(std::mem::size_of::<ShadowUniform>());
        let uniform_buffer = DynamicBuffer::new(
            device,
            "lemma-shadow-uniforms",
            64,
            uniform_stride,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-shadow-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ShadowUniform>() as u64),
                },
                count: None,
            }],
        });

        let bind_group = make_shadow_bg(device, &bgl, uniform_buffer.buffer());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lemma-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/shadow.wgsl"
            ))),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lemma-shadow-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lemma-shadow-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[vertex_layout(), instance_layout()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            _texture: texture,
            view,
            sampler,
            uniform_stride,
            uniform_buffer,
            bgl,
            bind_group,
            pipeline,
            uniform_staging: Vec::new(),
            last_cache_hash: None,
        }
    }

    pub(super) fn build_plan(lights: &[LightGpuData], level: ShadowLevel) -> ShadowPlan {
        let mut light_shadow_indices = vec![-1i32; lights.len()];
        let mut jobs = Vec::new();
        let mut entries = Vec::new();

        if level == ShadowLevel::None || lights.is_empty() {
            return ShadowPlan {
                jobs,
                entries,
                light_shadow_indices,
            };
        }

        let dir_idx = lights.iter().position(|l| l.kind == 0);
        let local_tiles_needed: usize = if level == ShadowLevel::All {
            lights
                .iter()
                .map(|l| match l.kind {
                    1 => 6,
                    2 => 1,
                    _ => 0,
                })
                .sum()
        } else {
            0
        };

        if let Some(idx) = dir_idx {
            let dir = Vec3::from_array(lights[idx].direction).normalize_or_zero();
            if dir.length_squared() > 1e-6 {
                let sun_size = if local_tiles_needed == 0 { 2048 } else { 1024 };
                let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
                let view = Mat4::look_at_rh(-dir * 20.0, Vec3::ZERO, up);
                let proj = Mat4::orthographic_rh(-11.0, 11.0, -11.0, 11.0, 1.0, 50.0);
                light_shadow_indices[idx] = entries.len() as i32;
                push_tile(&mut jobs, &mut entries, 0, 0, sun_size, proj * view, 0.03);
            }
        }

        if level != ShadowLevel::All || local_tiles_needed == 0 {
            return ShadowPlan {
                jobs,
                entries,
                light_shadow_indices,
            };
        }

        let tile_size: u32 = if local_tiles_needed <= 12 { 512 } else { 256 };
        let max_slots = if tile_size == 512 { 12 } else { 48 };
        let mut next_slot = 0usize;

        for (idx, light) in lights.iter().enumerate() {
            match light.kind {
                1 => {
                    if next_slot + 6 > max_slots {
                        continue;
                    }
                    let pos = Vec3::from_array(light.position);
                    let far = light.range.max(0.5);
                    let proj = Mat4::perspective_rh(92.0_f32.to_radians(), 1.0, 0.1, far);
                    light_shadow_indices[idx] = entries.len() as i32;

                    for (dir, up) in POINT_DIRS {
                        let (tx, ty) = local_tile_coords(next_slot, tile_size);
                        next_slot += 1;
                        let view = Mat4::look_at_rh(pos, pos + dir, up);
                        push_tile(&mut jobs, &mut entries, tx, ty, tile_size, proj * view, 0.04);
                    }
                }
                2 => {
                    if next_slot + 1 > max_slots {
                        continue;
                    }
                    let pos = Vec3::from_array(light.position);
                    let dir = Vec3::from_array(light.direction).normalize_or_zero();
                    if dir.length_squared() < 1e-6 {
                        continue;
                    }
                    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
                    let fov = (light.outer_cos.clamp(-0.99, 0.99).acos() * 2.0).clamp(0.15, 2.8);
                    let proj = Mat4::perspective_rh(fov, 1.0, 0.1, light.range.max(0.5));
                    let view = Mat4::look_at_rh(pos, pos + dir, up);
                    let (tx, ty) = local_tile_coords(next_slot, tile_size);
                    next_slot += 1;

                    light_shadow_indices[idx] = entries.len() as i32;
                    push_tile(&mut jobs, &mut entries, tx, ty, tile_size, proj * view, 0.035);
                }
                _ => {}
            }
        }

        ShadowPlan {
            jobs,
            entries,
            light_shadow_indices,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        level: ShadowLevel,
        jobs: &[ShadowViewJob],
        raw_instances: &[InstanceData],
        gpu_instances: wgpu::BufferSlice<'_>,
        resources: &ResourceCache,
        opaque_batches: &[RenderBatch],
    ) {
        if jobs.is_empty() || opaque_batches.is_empty() {
            self.last_cache_hash = None;
            return;
        }

        // Кэш теней: если свет, уровень теней и матрицы всех shadow-объектов не менялись —
        // пропускаем перерисовку атласа полностью.
        let hash = compute_shadow_hash(level, jobs, opaque_batches, raw_instances);
        if self.last_cache_hash == Some(hash) {
            return;
        }
        self.last_cache_hash = Some(hash);

        if self.uniform_buffer.ensure_capacity(device, jobs.len()) {
            self.bind_group = make_shadow_bg(device, &self.bgl, self.uniform_buffer.buffer());
        }

        self.uniform_staging
            .resize(jobs.len() * self.uniform_stride, 0);
        for (i, job) in jobs.iter().enumerate() {
            let u = ShadowUniform {
                light_view_proj: job.view_proj.to_cols_array_2d(),
            };
            let start = i * self.uniform_stride;
            let bytes = bytemuck::bytes_of(&u);
            self.uniform_staging[start..start + bytes.len()].copy_from_slice(bytes);
        }
        queue.write_buffer(self.uniform_buffer.buffer(), 0, &self.uniform_staging);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lemma-shadow-atlas-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(1, gpu_instances);

        for (i, job) in jobs.iter().enumerate() {
            let dyn_offset = (i * self.uniform_stride) as u32;
            pass.set_viewport(
                job.x as f32,
                job.y as f32,
                job.size as f32,
                job.size as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(job.x, job.y, job.size, job.size);
            pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);

            for batch in opaque_batches {
                if !batch.cast_shadows {
                    continue;
                }
                if let Some(mesh) = resources.mesh(batch.mesh_id.index) {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                }
            }
        }
    }
}

fn compute_shadow_hash(
    level: ShadowLevel,
    jobs: &[ShadowViewJob],
    opaque_batches: &[RenderBatch],
    instances: &[InstanceData],
) -> u64 {
    let mut h = DefaultHasher::new();
    (level as u8).hash(&mut h);
    jobs.len().hash(&mut h);
    for job in jobs {
        job.x.hash(&mut h);
        job.y.hash(&mut h);
        job.size.hash(&mut h);
        for v in job.view_proj.to_cols_array() {
            v.to_bits().hash(&mut h);
        }
    }
    for batch in opaque_batches {
        if !batch.cast_shadows {
            continue;
        }
        batch.mesh_id.index.hash(&mut h);
        batch.mesh_id.generation.hash(&mut h);
        batch.instance_range.start.hash(&mut h);
        batch.instance_range.end.hash(&mut h);
        let range = batch.instance_range.start as usize..batch.instance_range.end as usize;
        if let Some(slice) = instances.get(range) {
            for inst in slice {
                for col in &inst.model {
                    for &v in col {
                        v.to_bits().hash(&mut h);
                    }
                }
            }
        }
    }
    h.finish()
}

fn push_tile(
    jobs: &mut Vec<ShadowViewJob>,
    entries: &mut Vec<GpuShadowEntry>,
    x: u32,
    y: u32,
    size: u32,
    view_proj: Mat4,
    normal_bias: f32,
) {
    let inv = 1.0 / SHADOW_ATLAS_SIZE as f32;
    jobs.push(ShadowViewJob {
        x,
        y,
        size,
        view_proj,
    });
    entries.push(GpuShadowEntry {
        view_proj: view_proj.to_cols_array_2d(),
        uv_rect: [
            x as f32 * inv,
            y as f32 * inv,
            size as f32 * inv,
            size as f32 * inv,
        ],
        normal_bias,
        _pad: [0.0; 3],
    });
}

fn local_tile_coords(slot: usize, tile_size: u32) -> (u32, u32) {
    let cols = 1024 / tile_size;
    let per_quad = (cols * cols) as usize;
    let quad = slot / per_quad;
    let idx = (slot % per_quad) as u32;
    let (qx, qy) = match quad {
        0 => (1024, 0),
        1 => (0, 1024),
        _ => (1024, 1024),
    };
    (qx + (idx % cols) * tile_size, qy + (idx / cols) * tile_size)
}

fn make_shadow_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-shadow-bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<ShadowUniform>() as u64),
            }),
        }],
    })
}
