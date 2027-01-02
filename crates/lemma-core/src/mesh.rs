use crate::culling::Aabb;
use crate::error::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl MeshId {
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
}

#[derive(Debug, Clone)]
pub struct MeshRaw {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
}

#[derive(Debug, Clone)]
pub struct MeshData {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    local_aabb: Aabb,
    is_occluder: bool,
}

impl MeshData {
    pub fn cube() -> Self {
        #[rustfmt::skip]
        let positions = vec![
            [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
            [ 0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5],
            [ 0.5, -0.5,  0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [ 0.5,  0.5,  0.5],
            [-0.5, -0.5, -0.5], [-0.5, -0.5,  0.5], [-0.5,  0.5,  0.5], [-0.5,  0.5, -0.5],
            [-0.5,  0.5,  0.5], [ 0.5,  0.5,  0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
            [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5, -0.5,  0.5], [-0.5, -0.5,  0.5],
        ];

        #[rustfmt::skip]
        let normals = vec![
            [ 0.0,  0.0,  1.0], [ 0.0,  0.0,  1.0], [ 0.0,  0.0,  1.0], [ 0.0,  0.0,  1.0],
            [ 0.0,  0.0, -1.0], [ 0.0,  0.0, -1.0], [ 0.0,  0.0, -1.0], [ 0.0,  0.0, -1.0],
            [ 1.0,  0.0,  0.0], [ 1.0,  0.0,  0.0], [ 1.0,  0.0,  0.0], [ 1.0,  0.0,  0.0],
            [-1.0,  0.0,  0.0], [-1.0,  0.0,  0.0], [-1.0,  0.0,  0.0], [-1.0,  0.0,  0.0],
            [ 0.0,  1.0,  0.0], [ 0.0,  1.0,  0.0], [ 0.0,  1.0,  0.0], [ 0.0,  1.0,  0.0],
            [ 0.0, -1.0,  0.0], [ 0.0, -1.0,  0.0], [ 0.0, -1.0,  0.0], [ 0.0, -1.0,  0.0],
        ];

        let mut uvs = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);

        for face in 0..6u32 {
            uvs.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
            let base = face * 4;
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let local_aabb = Aabb::from_positions(&positions);
        Self {
            positions,
            normals,
            uvs,
            indices,
            local_aabb,
            is_occluder: true,
        }
    }

    pub fn raw(raw: MeshRaw) -> Result<Self, CoreError> {
        let vertex_count = raw.positions.len();
        if vertex_count == 0 {
            return Err(CoreError::InvalidMesh("mesh has zero vertices".into()));
        }
        if raw.normals.len() != vertex_count {
            return Err(CoreError::InvalidMesh(format!(
                "normals count ({}) does not match positions count ({vertex_count})",
                raw.normals.len()
            )));
        }
        if raw.uvs.len() != vertex_count {
            return Err(CoreError::InvalidMesh(format!(
                "uvs count ({}) does not match positions count ({vertex_count})",
                raw.uvs.len()
            )));
        }
        if raw.indices.is_empty() || raw.indices.len() % 3 != 0 {
            return Err(CoreError::InvalidMesh(
                "indices count must be non-empty and divisible by 3".into(),
            ));
        }
        if let Some(&bad) = raw.indices.iter().find(|&&idx| idx as usize >= vertex_count) {
            return Err(CoreError::InvalidMesh(format!(
                "index {bad} is out of bounds for {vertex_count} vertices"
            )));
        }

        let local_aabb = Aabb::from_positions(&raw.positions);
        Ok(Self {
            positions: raw.positions,
            normals: raw.normals,
            uvs: raw.uvs,
            indices: raw.indices,
            local_aabb,
            is_occluder: false,
        })
    }

    pub fn with_occluder(mut self, is_occluder: bool) -> Self {
        self.is_occluder = is_occluder;
        self
    }

    pub fn local_aabb(&self) -> Aabb {
        self.local_aabb
    }

    pub fn is_occluder(&self) -> bool {
        self.is_occluder
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    pub fn uvs(&self) -> &[[f32; 2]] {
        &self.uvs
    }

    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn index_count(&self) -> usize {
        self.indices.len()
    }
}
