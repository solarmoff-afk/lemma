use std::collections::HashMap;

use wgpu::util::DeviceExt;

use crate::material::MaterialId;
use crate::mesh::{MeshData, MeshId};
use crate::scene::Scene;
use crate::texture::{TextureData, TextureFormat, TextureId};

use super::gpu_types::{GpuMaterialUniform, GpuVertex, FLAG_HAS_NORMAL_MAP};

pub(super) struct GpuMesh {
    generation: u32,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

struct GpuTexture {
    generation: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

pub(super) struct GpuMaterial {
    generation: u32,
    version: u64,
    _uniform_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

pub(super) struct ResourceCache {
    sampler: wgpu::Sampler,
    default_white_srgb: wgpu::TextureView,
    default_white_linear: wgpu::TextureView,
    default_normal_view: wgpu::TextureView,

    meshes: HashMap<u32, GpuMesh>,
    textures: HashMap<u32, GpuTexture>,
    materials: HashMap<u32, GpuMaterial>,
    vertex_staging: Vec<GpuVertex>,
}

impl ResourceCache {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lemma-material-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let (_, default_white_srgb) = upload_texture(
            device,
            queue,
            &TextureData::solid_color([255, 255, 255, 255], TextureFormat::Rgba8Srgb),
        );
        let (_, default_white_linear) = upload_texture(
            device,
            queue,
            &TextureData::solid_color([255, 255, 255, 255], TextureFormat::Rgba8Unorm),
        );
        let (_, default_normal_view) = upload_texture(
            device,
            queue,
            &TextureData::solid_color([128, 128, 255, 255], TextureFormat::Rgba8Unorm),
        );

        Self {
            sampler,
            default_white_srgb,
            default_white_linear,
            default_normal_view,
            meshes: HashMap::new(),
            textures: HashMap::new(),
            materials: HashMap::new(),
            vertex_staging: Vec::new(),
        }
    }

    pub(super) fn mesh(&self, index: u32) -> Option<&GpuMesh> {
        self.meshes.get(&index)
    }

    pub(super) fn material(&self, index: u32) -> Option<&GpuMaterial> {
        self.materials.get(&index)
    }

    pub(super) fn ensure_mesh(&mut self, device: &wgpu::Device, scene: &Scene, mesh_id: MeshId) {
        let needs_upload = self
            .meshes
            .get(&mesh_id.index)
            .is_none_or(|entry| entry.generation != mesh_id.generation);
        if !needs_upload {
            return;
        }

        let Some(data) = scene.mesh_data(mesh_id) else {
            return;
        };

        let gpu_mesh = self.upload_mesh(device, mesh_id.generation, data);
        self.meshes.insert(mesh_id.index, gpu_mesh);
    }

    fn upload_mesh(&mut self, device: &wgpu::Device, generation: u32, data: &MeshData) -> GpuMesh {
        self.vertex_staging.clear();
        let positions = data.positions();
        let normals = data.normals();
        let uvs = data.uvs();

        for i in 0..data.vertex_count() {
            self.vertex_staging.push(GpuVertex {
                position: positions[i],
                normal: normals[i],
                uv: uvs[i],
            });
        }

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lemma-mesh-vb"),
            contents: bytemuck::cast_slice(&self.vertex_staging),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lemma-mesh-ib"),
            contents: bytemuck::cast_slice(data.indices()),
            usage: wgpu::BufferUsages::INDEX,
        });

        GpuMesh {
            generation,
            vertex_buffer,
            index_buffer,
            index_count: data.index_count() as u32,
        }
    }

    fn ensure_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        tex_id: TextureId,
    ) {
        let needs_upload = self
            .textures
            .get(&tex_id.index)
            .is_none_or(|entry| entry.generation != tex_id.generation);
        if !needs_upload {
            return;
        }

        let Some(data) = scene.texture_data(tex_id) else {
            return;
        };

        let (texture, view) = upload_texture(device, queue, data);
        self.textures.insert(
            tex_id.index,
            GpuTexture {
                generation: tex_id.generation,
                _texture: texture,
                view,
            },
        );
    }

    pub(super) fn ensure_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_bgl: &wgpu::BindGroupLayout,
        scene: &Scene,
        mat_id: MaterialId,
    ) {
        let Some(entry) = scene.material_entry(mat_id) else {
            return;
        };

        let needs_upload = self
            .materials
            .get(&mat_id.index)
            .is_none_or(|gpu| gpu.generation != entry.generation || gpu.version != entry.version);
        if !needs_upload {
            return;
        }

        let mat = &entry.data;
        for tex_id in [
            mat.albedo_texture,
            mat.normal_texture,
            mat.roughness_texture,
            mat.metallic_texture,
        ]
        .into_iter()
        .flatten()
        {
            self.ensure_texture(device, queue, scene, tex_id);
        }

        let uniform = GpuMaterialUniform {
            base_color: mat.base_color,
            emissive: mat.emissive,
            metallic: mat.metallic,
            roughness: mat.roughness,
            ao: mat.ao,
            normal_scale: mat.normal_scale,
            shininess: mat.shininess,
            uv_scale: mat.uv_scale,
            flags: u32::from(mat.normal_texture.is_some()) * FLAG_HAS_NORMAL_MAP,
            _pad: 0,
        };

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lemma-material-uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let albedo_view = mat
            .albedo_texture
            .and_then(|id| self.textures.get(&id.index))
            .map_or(&self.default_white_srgb, |t| &t.view);
        let normal_view = mat
            .normal_texture
            .and_then(|id| self.textures.get(&id.index))
            .map_or(&self.default_normal_view, |t| &t.view);
        let roughness_view = mat
            .roughness_texture
            .and_then(|id| self.textures.get(&id.index))
            .map_or(&self.default_white_linear, |t| &t.view);
        let metallic_view = mat
            .metallic_texture
            .and_then(|id| self.textures.get(&id.index))
            .map_or(&self.default_white_linear, |t| &t.view);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lemma-material-bg"),
            layout: material_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(roughness_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(metallic_view),
                },
            ],
        });

        self.materials.insert(
            mat_id.index,
            GpuMaterial {
                generation: entry.generation,
                version: entry.version,
                _uniform_buffer: uniform_buffer,
                bind_group,
            },
        );
    }
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &TextureData,
) -> (wgpu::Texture, wgpu::TextureView) {
    let format = match data.format() {
        TextureFormat::Rgba8Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
    };

    let size = wgpu::Extent3d {
        width: data.width(),
        height: data.height(),
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lemma-material-texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data.pixels(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * data.width()),
            rows_per_image: Some(data.height()),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}
