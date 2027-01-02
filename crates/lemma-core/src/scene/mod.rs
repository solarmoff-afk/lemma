mod assets;
mod lights;
mod objects;

use std::ops::Range;

use glam::{Mat4, Quat, Vec3};

use crate::camera::Camera;
use crate::culling::{Frustum, OcclusionBuffer};
use crate::glass::GlassSettings;
use crate::light::LightKind;
use crate::material::{Material, MaterialId};
use crate::mesh::MeshId;
use crate::ocean::OceanSettings;
use crate::texture::SkyBoxCubemap;

use self::assets::{MeshEntry, TextureEntry};

pub use self::objects::ChildrenIter;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectId {
    index: u32,
    generation: u32,
}

impl ObjectId {
    pub(super) fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    pub(super) fn index(self) -> usize {
        self.index as usize
    }

    pub(super) fn raw_index(self) -> u32 {
        self.index
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct InstanceData {
    pub model: [[f32; 4]; 4],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GlassInstanceData {
    pub model: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub color: [f32; 4],
}

#[derive(Debug, Clone)]
pub(crate) struct RenderBatch {
    pub material_id: MaterialId,
    pub mesh_id: MeshId,
    pub cast_shadows: bool,
    pub is_emissive: bool,
    pub instance_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct GlassBatch {
    pub mesh_id: MeshId,
    pub instance_range: Range<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LightGpuData {
    pub position: [f32; 3],
    pub kind: u32,
    pub direction: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub inner_cos: f32,
    pub outer_cos: f32,
}

#[derive(Debug)]
struct CandidateObject {
    dist_sq: f32,
    world: Mat4,
    world_aabb: crate::culling::Aabb,
    material_id: MaterialId,
    mesh_id: MeshId,
    cast_shadows: bool,
    is_emissive: bool,
    glass: Option<GlassSettings>,
}

#[derive(Default)]
pub(crate) struct RenderQueue {
    pub skybox_batches: Vec<RenderBatch>,
    pub opaque_batches: Vec<RenderBatch>,
    pub shadow_batches: Vec<RenderBatch>,
    pub glass_batches: Vec<GlassBatch>,
    pub instances: Vec<InstanceData>,
    pub shadow_instances: Vec<InstanceData>,
    pub glass_instances: Vec<GlassInstanceData>,
    pub lights: Vec<LightGpuData>,
    pub ocean: Option<OceanSettings>,
    pub ambient_color: [f32; 3],
    pub ambient_intensity: f32,

    skybox_staging: Vec<(MaterialId, MeshId, bool, bool, InstanceData)>,
    opaque_staging: Vec<(MaterialId, MeshId, bool, bool, InstanceData)>,
    shadow_staging: Vec<(MaterialId, MeshId, bool, bool, InstanceData)>,
    glass_staging: Vec<(MeshId, GlassInstanceData)>,
    candidates: Vec<CandidateObject>,
    occlusion: OcclusionBuffer,
}

impl RenderQueue {
    fn clear(&mut self) {
        self.skybox_batches.clear();
        self.opaque_batches.clear();
        self.shadow_batches.clear();
        self.glass_batches.clear();
        self.instances.clear();
        self.shadow_instances.clear();
        self.glass_instances.clear();
        self.lights.clear();
        self.ocean = None;
        self.skybox_staging.clear();
        self.opaque_staging.clear();
        self.shadow_staging.clear();
        self.glass_staging.clear();
        self.candidates.clear();
        self.occlusion.clear();
    }
}

pub(crate) struct MaterialEntry {
    pub generation: u32,
    pub version: u64,
    pub alive: bool,
    pub data: Material,
}

pub struct Scene {
    pub(super) meshes_store: Vec<MeshEntry>,
    pub(super) free_mesh_slots: Vec<u32>,

    pub(super) textures_store: Vec<TextureEntry>,
    pub(super) free_texture_slots: Vec<u32>,

    pub(super) materials_store: Vec<MaterialEntry>,
    pub(super) free_material_slots: Vec<u32>,
    pub(super) default_material_id: MaterialId,

    pub(super) generations: Vec<u32>,
    pub(super) alive: Vec<bool>,
    pub(super) free_object_slots: Vec<u32>,

    pub(super) object_meshes: Vec<Option<MeshId>>,
    pub(super) object_materials: Vec<MaterialId>,
    pub(super) positions: Vec<Vec3>,
    pub(super) rotations: Vec<Quat>,
    pub(super) scales: Vec<Vec3>,
    pub(super) world_matrices: Vec<Mat4>,
    pub(super) dirty_transforms: Vec<bool>,

    pub(super) visible: Vec<bool>,
    pub(super) world_visible: Vec<bool>,
    pub(super) skybox: Vec<bool>,
    pub(super) cast_shadows: Vec<bool>,
    pub(super) glass: Vec<Option<GlassSettings>>,

    pub(super) parents: Vec<Option<ObjectId>>,
    pub(super) first_child: Vec<Option<ObjectId>>,
    pub(super) next_sibling: Vec<Option<ObjectId>>,
    pub(super) prev_sibling: Vec<Option<ObjectId>>,

    pub(super) light_generations: Vec<u32>,
    pub(super) light_alive: Vec<bool>,
    pub(super) free_light_slots: Vec<u32>,
    pub(super) light_kinds: Vec<LightKind>,
    pub(super) light_positions: Vec<Vec3>,
    pub(super) light_directions: Vec<Vec3>,
    pub(super) light_colors: Vec<[f32; 3]>,
    pub(super) light_intensities: Vec<f32>,
    pub(super) light_ranges: Vec<f32>,
    pub(super) light_inner_cos: Vec<f32>,
    pub(super) light_outer_cos: Vec<f32>,
    pub(super) light_enabled: Vec<bool>,

    ocean: Option<OceanSettings>,
    skybox_cubemap: Option<SkyBoxCubemap>,
    skybox_version: u64,

    pub(super) ambient_color: [f32; 3],
    pub(super) ambient_intensity: f32,

    pub(super) traversal_stack: Vec<(ObjectId, Mat4, bool, bool)>,
    pub(super) destroy_stack: Vec<ObjectId>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        let default_material_id = MaterialId {
            index: 0,
            generation: 0,
        };
        let materials_store = vec![MaterialEntry {
            generation: 0,
            version: 1,
            alive: true,
            data: Material::default(),
        }];

        Self {
            meshes_store: Vec::new(),
            free_mesh_slots: Vec::new(),
            textures_store: Vec::new(),
            free_texture_slots: Vec::new(),
            materials_store,
            free_material_slots: Vec::new(),
            default_material_id,
            generations: Vec::new(),
            alive: Vec::new(),
            free_object_slots: Vec::new(),
            object_meshes: Vec::new(),
            object_materials: Vec::new(),
            positions: Vec::new(),
            rotations: Vec::new(),
            scales: Vec::new(),
            world_matrices: Vec::new(),
            dirty_transforms: Vec::new(),
            visible: Vec::new(),
            world_visible: Vec::new(),
            skybox: Vec::new(),
            cast_shadows: Vec::new(),
            glass: Vec::new(),
            parents: Vec::new(),
            first_child: Vec::new(),
            next_sibling: Vec::new(),
            prev_sibling: Vec::new(),
            light_generations: Vec::new(),
            light_alive: Vec::new(),
            free_light_slots: Vec::new(),
            light_kinds: Vec::new(),
            light_positions: Vec::new(),
            light_directions: Vec::new(),
            light_colors: Vec::new(),
            light_intensities: Vec::new(),
            light_ranges: Vec::new(),
            light_inner_cos: Vec::new(),
            light_outer_cos: Vec::new(),
            light_enabled: Vec::new(),
            ocean: None,
            skybox_cubemap: None,
            skybox_version: 0,
            ambient_color: [0.16, 0.20, 0.28],
            ambient_intensity: 0.25,
            traversal_stack: Vec::new(),
            destroy_stack: Vec::new(),
        }
    }

    pub fn set_ocean(&mut self, settings: Option<OceanSettings>) {
        self.ocean = settings;
    }

    pub fn ocean(&self) -> Option<OceanSettings> {
        self.ocean
    }

    pub fn set_skybox_cubemap(&mut self, cubemap: Option<SkyBoxCubemap>) {
        self.skybox_cubemap = cubemap;
        self.skybox_version = self.skybox_version.wrapping_add(1);
    }

    pub(crate) fn skybox_cubemap(&self) -> Option<&SkyBoxCubemap> {
        self.skybox_cubemap.as_ref()
    }

    pub(crate) fn skybox_version(&self) -> u64 {
        self.skybox_version
    }

    pub(crate) fn extract_render_batches(
        &mut self,
        queue: &mut RenderQueue,
        camera: &Camera,
        aspect: f32,
    ) {
        self.update_hierarchy();
        queue.clear();

        queue.ocean = self.ocean;
        queue.ambient_color = self.ambient_color;
        queue.ambient_intensity = self.ambient_intensity;

        let view_proj = camera.projection_matrix(aspect) * camera.view_matrix();
        let frustum = Frustum::from_view_proj(view_proj);

        for idx in 0..self.light_alive.len() {
            if !self.light_alive[idx] || !self.light_enabled[idx] {
                continue;
            }
            queue.lights.push(LightGpuData {
                position: self.light_positions[idx].to_array(),
                kind: self.light_kinds[idx] as u32,
                direction: self.light_directions[idx].to_array(),
                range: self.light_ranges[idx],
                color: self.light_colors[idx],
                intensity: self.light_intensities[idx],
                inner_cos: self.light_inner_cos[idx],
                outer_cos: self.light_outer_cos[idx],
            });
        }

        for idx in 0..self.alive.len() {
            if !self.alive[idx] || !self.world_visible[idx] {
                continue;
            }
            let Some(mesh_id) = self.object_meshes[idx] else {
                continue;
            };
            let Some(mesh_data) = self.mesh_data(mesh_id) else {
                continue;
            };

            let world = self.world_matrices[idx];
            let instance = InstanceData {
                model: world.to_cols_array_2d(),
            };

            if self.skybox[idx] {
                let material_id = self.resolve_material(self.object_materials[idx]);
                queue
                    .skybox_staging
                    .push((material_id, mesh_id, false, false, instance));
                continue;
            }

            let glass = self.glass[idx];
            let material_id = self.resolve_material(self.object_materials[idx]);
            let is_emissive = self.material_entry(material_id).is_some_and(|e| {
                e.data.emissive[0] + e.data.emissive[1] + e.data.emissive[2] > 0.001
            });
            let cast_shadows = self.cast_shadows[idx] && glass.is_none();

            if cast_shadows {
                queue.shadow_staging.push((
                    material_id,
                    mesh_id,
                    true,
                    is_emissive,
                    instance,
                ));
            }

            let world_aabb = mesh_data.local_aabb().transform(&world);
            if !frustum.intersects_aabb(&world_aabb) {
                continue;
            }

            let center = (world_aabb.min + world_aabb.max) * 0.5;
            queue.candidates.push(CandidateObject {
                dist_sq: center.distance_squared(camera.position),
                world,
                world_aabb,
                material_id,
                mesh_id,
                cast_shadows,
                is_emissive,
                glass,
            });
        }

        queue
            .candidates
            .sort_unstable_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));

        for cand in &queue.candidates {
            if !queue.occlusion.is_aabb_visible(&cand.world_aabb, view_proj) {
                continue;
            }

            if let Some(g) = cand.glass {
                queue.glass_staging.push((
                    cand.mesh_id,
                    GlassInstanceData {
                        model: cand.world.to_cols_array_2d(),
                        params: [
                            g.opacity.clamp(0.0, 1.0),
                            g.dirt.clamp(0.0, 1.0),
                            g.frost.clamp(0.0, 1.0),
                            g.refraction.clamp(0.0, 1.0),
                        ],
                        color: [g.color[0], g.color[1], g.color[2], 1.0],
                    },
                ));
                continue;
            }

            if let Some(mesh_data) = self.mesh_data(cand.mesh_id) {
                if mesh_data.is_occluder() && !cand.is_emissive {
                    let mvp = view_proj * cand.world;
                    queue.occlusion.rasterize_occluder(
                        mesh_data.positions(),
                        mesh_data.indices(),
                        mvp,
                    );
                }
            }

            queue.opaque_staging.push((
                cand.material_id,
                cand.mesh_id,
                cand.cast_shadows,
                cand.is_emissive,
                InstanceData {
                    model: cand.world.to_cols_array_2d(),
                },
            ));
        }

        queue
            .skybox_staging
            .sort_unstable_by_key(|(m, g, c, e, _)| (*m, *g, *c, *e));
        queue
            .opaque_staging
            .sort_unstable_by_key(|(m, g, c, e, _)| (*m, *g, *c, *e));
        queue
            .shadow_staging
            .sort_unstable_by_key(|(m, g, c, e, _)| (*m, *g, *c, *e));

        Self::build_batches(
            &queue.skybox_staging,
            &mut queue.instances,
            &mut queue.skybox_batches,
        );
        Self::build_batches(
            &queue.opaque_staging,
            &mut queue.instances,
            &mut queue.opaque_batches,
        );
        Self::build_batches(
            &queue.shadow_staging,
            &mut queue.shadow_instances,
            &mut queue.shadow_batches,
        );

        queue.glass_staging.sort_unstable_by_key(|(m, _)| *m);
        let mut gi = 0;
        while gi < queue.glass_staging.len() {
            let mesh_id = queue.glass_staging[gi].0;
            let start = queue.glass_instances.len() as u32;
            while gi < queue.glass_staging.len() && queue.glass_staging[gi].0 == mesh_id {
                queue.glass_instances.push(queue.glass_staging[gi].1);
                gi += 1;
            }
            let end = queue.glass_instances.len() as u32;
            queue.glass_batches.push(GlassBatch {
                mesh_id,
                instance_range: start..end,
            });
        }
    }

    fn resolve_material(&self, id: MaterialId) -> MaterialId {
        if self.is_material_alive(id) {
            id
        } else {
            self.default_material_id
        }
    }

    fn build_batches(
        staging: &[(MaterialId, MeshId, bool, bool, InstanceData)],
        instances_out: &mut Vec<InstanceData>,
        batches_out: &mut Vec<RenderBatch>,
    ) {
        let mut i = 0;
        while i < staging.len() {
            let (material_id, mesh_id, cast_shadows, is_emissive, _) = staging[i];
            let start = instances_out.len() as u32;
            while i < staging.len()
                && staging[i].0 == material_id
                && staging[i].1 == mesh_id
                && staging[i].2 == cast_shadows
                && staging[i].3 == is_emissive
            {
                instances_out.push(staging[i].4);
                i += 1;
            }
            let end = instances_out.len() as u32;
            batches_out.push(RenderBatch {
                material_id,
                mesh_id,
                cast_shadows,
                is_emissive,
                instance_range: start..end,
            });
        }
    }
}
