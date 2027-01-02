use crate::error::CoreError;
use crate::material::{Material, MaterialId};
use crate::mesh::{MeshData, MeshId};
use crate::texture::{TextureData, TextureId};

use super::{MaterialEntry, Scene};

pub(super) struct MeshEntry {
    pub generation: u32,
    pub alive: bool,
    pub data: Option<MeshData>,
}

pub(super) struct TextureEntry {
    pub generation: u32,
    pub alive: bool,
    pub data: Option<TextureData>,
}

impl Scene {
    pub fn create_mesh(&mut self, data: MeshData) -> MeshId {
        if let Some(slot) = self.free_mesh_slots.pop() {
            let entry = &mut self.meshes_store[slot as usize];
            entry.alive = true;
            entry.data = Some(data);
            MeshId {
                index: slot,
                generation: entry.generation,
            }
        } else {
            let index = self.meshes_store.len() as u32;
            self.meshes_store.push(MeshEntry {
                generation: 0,
                alive: true,
                data: Some(data),
            });
            MeshId {
                index,
                generation: 0,
            }
        }
    }

    pub fn destroy_mesh(&mut self, id: MeshId) -> Result<(), CoreError> {
        let entry = self
            .meshes_store
            .get_mut(id.index())
            .ok_or(CoreError::InvalidMeshHandle)?;
        if !entry.alive || entry.generation != id.generation {
            return Err(CoreError::InvalidMeshHandle);
        }
        entry.alive = false;
        entry.generation = entry.generation.wrapping_add(1);
        entry.data = None;
        self.free_mesh_slots.push(id.index);
        Ok(())
    }

    pub fn mesh_data(&self, id: MeshId) -> Option<&MeshData> {
        let entry = self.meshes_store.get(id.index())?;
        (entry.alive && entry.generation == id.generation)
            .then_some(entry.data.as_ref())
            .flatten()
    }

    pub(crate) fn is_mesh_alive(&self, id: MeshId) -> bool {
        self.meshes_store
            .get(id.index())
            .is_some_and(|e| e.alive && e.generation == id.generation)
    }

    pub fn create_texture(&mut self, data: TextureData) -> TextureId {
        if let Some(slot) = self.free_texture_slots.pop() {
            let entry = &mut self.textures_store[slot as usize];
            entry.alive = true;
            entry.data = Some(data);
            TextureId {
                index: slot,
                generation: entry.generation,
            }
        } else {
            let index = self.textures_store.len() as u32;
            self.textures_store.push(TextureEntry {
                generation: 0,
                alive: true,
                data: Some(data),
            });
            TextureId {
                index,
                generation: 0,
            }
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> Result<(), CoreError> {
        let entry = self
            .textures_store
            .get_mut(id.index())
            .ok_or(CoreError::InvalidTextureHandle)?;
        if !entry.alive || entry.generation != id.generation {
            return Err(CoreError::InvalidTextureHandle);
        }
        entry.alive = false;
        entry.generation = entry.generation.wrapping_add(1);
        entry.data = None;
        self.free_texture_slots.push(id.index);
        Ok(())
    }

    pub fn texture_data(&self, id: TextureId) -> Option<&TextureData> {
        let entry = self.textures_store.get(id.index())?;
        (entry.alive && entry.generation == id.generation)
            .then_some(entry.data.as_ref())
            .flatten()
    }

    pub(crate) fn is_texture_alive(&self, id: TextureId) -> bool {
        self.textures_store
            .get(id.index())
            .is_some_and(|e| e.alive && e.generation == id.generation)
    }

    pub fn default_material(&self) -> MaterialId {
        self.default_material_id
    }

    pub fn create_material(&mut self, material: Material) -> Result<MaterialId, CoreError> {
        self.validate_material_textures(&material)?;
        if let Some(slot) = self.free_material_slots.pop() {
            let entry = &mut self.materials_store[slot as usize];
            entry.alive = true;
            entry.version = entry.version.wrapping_add(1);
            entry.data = material;
            Ok(MaterialId {
                index: slot,
                generation: entry.generation,
            })
        } else {
            let index = self.materials_store.len() as u32;
            self.materials_store.push(MaterialEntry {
                generation: 0,
                version: 1,
                alive: true,
                data: material,
            });
            Ok(MaterialId {
                index,
                generation: 0,
            })
        }
    }

    pub fn update_material(
        &mut self,
        id: MaterialId,
        material: Material,
    ) -> Result<(), CoreError> {
        self.validate_material_textures(&material)?;
        let entry = self
            .materials_store
            .get_mut(id.index())
            .ok_or(CoreError::InvalidMaterialHandle)?;
        if !entry.alive || entry.generation != id.generation {
            return Err(CoreError::InvalidMaterialHandle);
        }
        entry.data = material;
        entry.version = entry.version.wrapping_add(1);
        Ok(())
    }

    pub fn destroy_material(&mut self, id: MaterialId) -> Result<(), CoreError> {
        if id == self.default_material_id {
            return Err(CoreError::InvalidMaterialHandle);
        }
        let entry = self
            .materials_store
            .get_mut(id.index())
            .ok_or(CoreError::InvalidMaterialHandle)?;
        if !entry.alive || entry.generation != id.generation {
            return Err(CoreError::InvalidMaterialHandle);
        }
        entry.alive = false;
        entry.generation = entry.generation.wrapping_add(1);
        entry.version = entry.version.wrapping_add(1);
        entry.data = Material::default();
        self.free_material_slots.push(id.index);
        Ok(())
    }

    pub fn material(&self, id: MaterialId) -> Option<&Material> {
        let entry = self.materials_store.get(id.index())?;
        (entry.alive && entry.generation == id.generation).then_some(&entry.data)
    }

    pub(crate) fn material_entry(&self, id: MaterialId) -> Option<&MaterialEntry> {
        let entry = self.materials_store.get(id.index())?;
        (entry.alive && entry.generation == id.generation).then_some(entry)
    }

    pub(crate) fn is_material_alive(&self, id: MaterialId) -> bool {
        self.materials_store
            .get(id.index())
            .is_some_and(|e| e.alive && e.generation == id.generation)
    }

    fn validate_material_textures(&self, material: &Material) -> Result<(), CoreError> {
        for tex in [
            material.albedo_texture,
            material.normal_texture,
            material.roughness_texture,
            material.metallic_texture,
        ]
        .into_iter()
        .flatten()
        {
            if !self.is_texture_alive(tex) {
                return Err(CoreError::InvalidTextureHandle);
            }
        }
        Ok(())
    }
}
