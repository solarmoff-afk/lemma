use crate::texture::TextureId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl MaterialId {
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
}

#[derive(Debug, Clone)]
pub struct Material {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub ao: f32,
    pub emissive: [f32; 3],
    pub normal_scale: f32,
    pub uv_scale: [f32; 2],
    pub shininess: f32,

    pub albedo_texture: Option<TextureId>,
    pub normal_texture: Option<TextureId>,
    pub roughness_texture: Option<TextureId>,
    pub metallic_texture: Option<TextureId>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: [0.82, 0.82, 0.85, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            ao: 1.0,
            emissive: [0.0, 0.0, 0.0],
            normal_scale: 1.0,
            uv_scale: [1.0, 1.0],
            shininess: 32.0,
            albedo_texture: None,
            normal_texture: None,
            roughness_texture: None,
            metallic_texture: None,
        }
    }
}
