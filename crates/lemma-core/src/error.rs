use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid mesh data: {0}")]
    InvalidMesh(String),

    #[error("invalid texture data: {0}")]
    InvalidTexture(String),

    #[error("invalid object handle")]
    InvalidObject,

    #[error("invalid mesh handle")]
    InvalidMeshHandle,

    #[error("invalid texture handle")]
    InvalidTextureHandle,

    #[error("invalid material handle")]
    InvalidMaterialHandle,

    #[error("invalid light handle")]
    InvalidLightHandle,

    #[error("hierarchy cycle detected while setting parent")]
    HierarchyCycle,

    #[error("failed to find suitable GPU adapter")]
    NoGpuAdapter,

    #[error("GPU initialization error: {0}")]
    GpuInit(String),

    #[error("render surface error: {0}")]
    Surface(String),
}
