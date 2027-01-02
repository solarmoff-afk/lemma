#![forbid(unsafe_code)]

mod backend;
pub mod camera;
pub mod culling;
pub mod error;
pub mod glass;
pub mod light;
pub mod material;
pub mod mesh;
pub mod ocean;
pub mod renderer;
pub mod scene;
pub mod terrain;
pub mod texture;

pub use glam::{Mat4, Quat, Vec2, Vec3};
pub use lemma_macro::import_obj;

pub use camera::Camera;
pub use culling::Aabb;
pub use error::CoreError;
pub use glass::GlassSettings;
pub use light::{LightDesc, LightId, LightKind, LightModel, ShadowLevel};
pub use material::{Material, MaterialId};
pub use mesh::{MeshData, MeshId, MeshRaw};
pub use ocean::{OceanQuality, OceanSettings};
pub use renderer::Renderer;
pub use scene::{ChildrenIter, ObjectId, Scene};
pub use terrain::{Heightmap, Terrain, TerrainParams, TerrainStyle};
pub use texture::{SkyBoxCubemap, TextureData, TextureFormat, TextureId};
