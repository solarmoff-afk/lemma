use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::error::CoreError;
use crate::glass::GlassSettings;
use crate::material::{Material, MaterialId};
use crate::mesh::MeshId;
use crate::terrain::TerrainStyle;

use super::{ObjectId, Scene};

impl Scene {
    pub fn create_object(&mut self, mesh: MeshId) -> Result<ObjectId, CoreError> {
        if !self.is_mesh_alive(mesh) {
            return Err(CoreError::InvalidMeshHandle);
        }
        Ok(self.alloc_object(Some(mesh), self.default_material_id))
    }

    /// Создаёт объект террейна либо с одним цветом, либо с готовым материалом/текстурой.
    pub fn create_terrain(
        &mut self,
        mesh: MeshId,
        style: TerrainStyle,
    ) -> Result<ObjectId, CoreError> {
        let mat_id = match style {
            TerrainStyle::Color(rgb) => self.create_material(Material {
                base_color: [rgb[0], rgb[1], rgb[2], 1.0],
                metallic: 0.0,
                roughness: 0.88,
                ..Default::default()
            })?,
            TerrainStyle::Material(id) => {
                if !self.is_material_alive(id) {
                    return Err(CoreError::InvalidMaterialHandle);
                }
                id
            }
        };

        let obj = self.create_object(mesh)?;
        self.set_object_material(obj, mat_id)?;
        Ok(obj)
    }

    pub fn create_empty(&mut self) -> ObjectId {
        self.alloc_object(None, self.default_material_id)
    }

    fn alloc_object(&mut self, mesh: Option<MeshId>, material: MaterialId) -> ObjectId {
        if let Some(slot) = self.free_object_slots.pop() {
            let idx = slot as usize;
            self.alive[idx] = true;
            self.object_meshes[idx] = mesh;
            self.object_materials[idx] = material;
            self.positions[idx] = Vec3::ZERO;
            self.rotations[idx] = Quat::IDENTITY;
            self.scales[idx] = Vec3::ONE;
            self.world_matrices[idx] = Mat4::IDENTITY;
            self.dirty_transforms[idx] = true;
            self.visible[idx] = true;
            self.world_visible[idx] = true;
            self.skybox[idx] = false;
            self.cast_shadows[idx] = true;
            self.glass[idx] = None;
            self.parents[idx] = None;
            self.first_child[idx] = None;
            self.next_sibling[idx] = None;
            self.prev_sibling[idx] = None;
            ObjectId::new(slot, self.generations[idx])
        } else {
            let index = self.alive.len() as u32;
            self.generations.push(0);
            self.alive.push(true);
            self.object_meshes.push(mesh);
            self.object_materials.push(material);
            self.positions.push(Vec3::ZERO);
            self.rotations.push(Quat::IDENTITY);
            self.scales.push(Vec3::ONE);
            self.world_matrices.push(Mat4::IDENTITY);
            self.dirty_transforms.push(true);
            self.visible.push(true);
            self.world_visible.push(true);
            self.skybox.push(false);
            self.cast_shadows.push(true);
            self.glass.push(None);
            self.parents.push(None);
            self.first_child.push(None);
            self.next_sibling.push(None);
            self.prev_sibling.push(None);
            ObjectId::new(index, 0)
        }
    }

    pub fn destroy_object(&mut self, id: ObjectId) -> Result<(), CoreError> {
        self.validate_object(id)?;
        self.detach_from_parent(id);
        self.destroy_stack.clear();
        self.destroy_stack.push(id);

        while let Some(curr) = self.destroy_stack.pop() {
            let idx = curr.index();
            let mut child = self.first_child[idx];
            while let Some(c_id) = child {
                let next = self.next_sibling[c_id.index()];
                self.destroy_stack.push(c_id);
                child = next;
            }
            self.alive[idx] = false;
            self.generations[idx] = self.generations[idx].wrapping_add(1);
            self.object_meshes[idx] = None;
            self.object_materials[idx] = self.default_material_id;
            self.glass[idx] = None;
            self.parents[idx] = None;
            self.first_child[idx] = None;
            self.next_sibling[idx] = None;
            self.prev_sibling[idx] = None;
            self.free_object_slots.push(curr.raw_index());
        }
        Ok(())
    }

    pub fn is_alive(&self, id: ObjectId) -> bool {
        let idx = id.index();
        idx < self.alive.len() && self.alive[idx] && self.generations[idx] == id.generation
    }

    fn validate_object(&self, id: ObjectId) -> Result<(), CoreError> {
        if self.is_alive(id) {
            Ok(())
        } else {
            Err(CoreError::InvalidObject)
        }
    }

    pub fn set_position(&mut self, id: ObjectId, position: Vec3) -> Result<(), CoreError> {
        self.validate_object(id)?;
        let idx = id.index();
        self.positions[idx] = position;
        self.dirty_transforms[idx] = true;
        Ok(())
    }

    pub fn translate(&mut self, id: ObjectId, delta: Vec3) -> Result<(), CoreError> {
        self.validate_object(id)?;
        let idx = id.index();
        self.positions[idx] += delta;
        self.dirty_transforms[idx] = true;
        Ok(())
    }

    pub fn position(&self, id: ObjectId) -> Option<Vec3> {
        self.is_alive(id).then(|| self.positions[id.index()])
    }

    pub fn set_rotation(&mut self, id: ObjectId, rotation: Quat) -> Result<(), CoreError> {
        self.validate_object(id)?;
        let idx = id.index();
        self.rotations[idx] = rotation.normalize();
        self.dirty_transforms[idx] = true;
        Ok(())
    }

    pub fn set_rotation_euler(
        &mut self,
        id: ObjectId,
        yaw: f32,
        pitch: f32,
        roll: f32,
    ) -> Result<(), CoreError> {
        self.set_rotation(id, Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll))
    }

    pub fn rotate(&mut self, id: ObjectId, delta: Quat) -> Result<(), CoreError> {
        self.validate_object(id)?;
        let idx = id.index();
        self.rotations[idx] = (delta * self.rotations[idx]).normalize();
        self.dirty_transforms[idx] = true;
        Ok(())
    }

    pub fn rotation(&self, id: ObjectId) -> Option<Quat> {
        self.is_alive(id).then(|| self.rotations[id.index()])
    }

    pub fn set_scale(&mut self, id: ObjectId, scale: Vec3) -> Result<(), CoreError> {
        self.validate_object(id)?;
        let idx = id.index();
        self.scales[idx] = scale;
        self.dirty_transforms[idx] = true;
        Ok(())
    }

    pub fn scale(&self, id: ObjectId) -> Option<Vec3> {
        self.is_alive(id).then(|| self.scales[id.index()])
    }

    pub fn world_matrix(&self, id: ObjectId) -> Option<Mat4> {
        self.is_alive(id).then(|| self.world_matrices[id.index()])
    }

    pub fn set_parent(
        &mut self,
        child: ObjectId,
        new_parent: Option<ObjectId>,
    ) -> Result<(), CoreError> {
        self.validate_object(child)?;
        if let Some(p) = new_parent {
            self.validate_object(p)?;
            if p == child {
                return Err(CoreError::HierarchyCycle);
            }
            let mut cursor = self.parents[p.index()];
            while let Some(anc) = cursor {
                if anc == child {
                    return Err(CoreError::HierarchyCycle);
                }
                cursor = self.parents[anc.index()];
            }
        }
        if self.parents[child.index()] == new_parent {
            return Ok(());
        }

        self.detach_from_parent(child);

        if let Some(p) = new_parent {
            let c_idx = child.index();
            let p_idx = p.index();
            let old_first = self.first_child[p_idx];
            self.next_sibling[c_idx] = old_first;
            self.prev_sibling[c_idx] = None;
            if let Some(first_id) = old_first {
                self.prev_sibling[first_id.index()] = Some(child);
            }
            self.first_child[p_idx] = Some(child);
            self.parents[c_idx] = Some(p);
        }

        self.dirty_transforms[child.index()] = true;
        Ok(())
    }

    fn detach_from_parent(&mut self, child: ObjectId) {
        let c_idx = child.index();
        let Some(old_parent) = self.parents[c_idx] else {
            return;
        };
        let prev = self.prev_sibling[c_idx];
        let next = self.next_sibling[c_idx];
        if let Some(prev_id) = prev {
            self.next_sibling[prev_id.index()] = next;
        } else {
            self.first_child[old_parent.index()] = next;
        }
        if let Some(next_id) = next {
            self.prev_sibling[next_id.index()] = prev;
        }
        self.parents[c_idx] = None;
        self.prev_sibling[c_idx] = None;
        self.next_sibling[c_idx] = None;
    }

    pub fn parent(&self, id: ObjectId) -> Option<ObjectId> {
        self.is_alive(id).then(|| self.parents[id.index()]).flatten()
    }

    pub fn children(&self, id: ObjectId) -> ChildrenIter<'_> {
        let current = self
            .is_alive(id)
            .then(|| self.first_child[id.index()])
            .flatten();
        ChildrenIter {
            scene: self,
            current,
        }
    }

    pub fn set_visible(&mut self, id: ObjectId, visible: bool) -> Result<(), CoreError> {
        self.validate_object(id)?;
        self.visible[id.index()] = visible;
        Ok(())
    }

    pub fn is_visible(&self, id: ObjectId) -> Option<bool> {
        self.is_alive(id).then(|| self.visible[id.index()])
    }

    pub fn set_skybox(&mut self, id: ObjectId, is_skybox: bool) -> Result<(), CoreError> {
        self.validate_object(id)?;
        self.skybox[id.index()] = is_skybox;
        Ok(())
    }

    pub fn is_skybox(&self, id: ObjectId) -> Option<bool> {
        self.is_alive(id).then(|| self.skybox[id.index()])
    }

    pub fn set_cast_shadows(&mut self, id: ObjectId, cast: bool) -> Result<(), CoreError> {
        self.validate_object(id)?;
        self.cast_shadows[id.index()] = cast;
        Ok(())
    }

    pub fn cast_shadows(&self, id: ObjectId) -> Option<bool> {
        self.is_alive(id).then(|| self.cast_shadows[id.index()])
    }

    pub fn set_glass(
        &mut self,
        id: ObjectId,
        settings: Option<GlassSettings>,
    ) -> Result<(), CoreError> {
        self.validate_object(id)?;
        self.glass[id.index()] = settings;
        Ok(())
    }

    pub fn glass(&self, id: ObjectId) -> Option<GlassSettings> {
        self.is_alive(id).then(|| self.glass[id.index()]).flatten()
    }

    pub fn set_mesh(&mut self, id: ObjectId, mesh: Option<MeshId>) -> Result<(), CoreError> {
        self.validate_object(id)?;
        if let Some(m) = mesh {
            if !self.is_mesh_alive(m) {
                return Err(CoreError::InvalidMeshHandle);
            }
        }
        self.object_meshes[id.index()] = mesh;
        Ok(())
    }

    pub fn set_object_material(
        &mut self,
        id: ObjectId,
        material: MaterialId,
    ) -> Result<(), CoreError> {
        self.validate_object(id)?;
        if !self.is_material_alive(material) {
            return Err(CoreError::InvalidMaterialHandle);
        }
        self.object_materials[id.index()] = material;
        Ok(())
    }

    pub fn object_material(&self, id: ObjectId) -> Option<MaterialId> {
        self.is_alive(id).then(|| self.object_materials[id.index()])
    }

    pub fn update_hierarchy(&mut self) {
        self.traversal_stack.clear();
        for idx in 0..self.alive.len() {
            if self.alive[idx] && self.parents[idx].is_none() {
                let id = ObjectId::new(idx as u32, self.generations[idx]);
                self.traversal_stack.push((id, Mat4::IDENTITY, false, true));
            }
        }

        while let Some((id, parent_world, parent_dirty, parent_visible)) =
            self.traversal_stack.pop()
        {
            let idx = id.index();
            let is_dirty = parent_dirty || self.dirty_transforms[idx];
            if is_dirty {
                let local = Mat4::from_scale_rotation_translation(
                    self.scales[idx],
                    self.rotations[idx],
                    self.positions[idx],
                );
                self.world_matrices[idx] = parent_world * local;
                self.dirty_transforms[idx] = false;
            }
            let eff_visible = parent_visible && self.visible[idx];
            self.world_visible[idx] = eff_visible;

            let world = self.world_matrices[idx];
            let mut child = self.first_child[idx];
            while let Some(c_id) = child {
                self.traversal_stack
                    .push((c_id, world, is_dirty, eff_visible));
                child = self.next_sibling[c_id.index()];
            }
        }
    }
}

pub struct ChildrenIter<'a> {
    scene: &'a Scene,
    current: Option<ObjectId>,
}

impl<'a> Iterator for ChildrenIter<'a> {
    type Item = ObjectId;

    fn next(&mut self) -> Option<Self::Item> {
        let id = self.current?;
        self.current = self.scene.next_sibling[id.index()];
        Some(id)
    }
}
