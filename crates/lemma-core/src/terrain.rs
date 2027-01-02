use glam::Vec3;

use crate::error::CoreError;
use crate::material::MaterialId;
use crate::mesh::{MeshData, MeshRaw};

/// Внешний вид террейна: просто цвет или полноценный материал с текстурами.
#[derive(Debug, Clone, Copy)]
pub enum TerrainStyle {
    Color([f32; 3]),
    Material(MaterialId),
}

#[derive(Debug, Clone, Copy)]
pub struct TerrainParams {
    /// Размер террейна по X и Z в метрах.
    pub size: f32,
    /// Разрешение сетки при генерации по сиду (вершин на сторону).
    pub resolution: u32,
    /// Максимальная высота рельефа.
    pub height_scale: f32,
    /// Глубина погружения краёв под воду при `sink = true`.
    pub sink_depth: f32,
    /// Масштаб UV-координат по всей поверхности.
    pub uv_scale: f32,
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            size: 26.0,
            resolution: 96,
            height_scale: 3.4,
            sink_depth: 2.6,
            uv_scale: 6.0,
        }
    }
}

/// Двумерная карта высот.
#[derive(Debug, Clone)]
pub struct Heightmap {
    width: u32,
    depth: u32,
    heights: Vec<f32>,
}

impl Heightmap {
    pub fn new(width: u32, depth: u32, heights: Vec<f32>) -> Result<Self, CoreError> {
        if width < 2 || depth < 2 {
            return Err(CoreError::InvalidMesh(
                "heightmap dimensions must be at least 2x2".into(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(depth as usize)
            .ok_or_else(|| CoreError::InvalidMesh("heightmap size overflow".into()))?;
        if heights.len() != expected {
            return Err(CoreError::InvalidMesh(format!(
                "expected {expected} height samples, got {}",
                heights.len()
            )));
        }
        Ok(Self {
            width,
            depth,
            heights,
        })
    }

    /// Загружает карту высот из PNG/JPG изображения (яркость 0..255 -> `min_height..max_height`).
    pub fn from_bytes(
        bytes: &[u8],
        min_height: f32,
        max_height: f32,
    ) -> Result<Self, CoreError> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| CoreError::InvalidTexture(format!("failed to decode heightmap: {e}")))?
            .to_luma8();
        let (width, depth) = img.dimensions();
        let span = max_height - min_height;
        let heights = img
            .into_raw()
            .into_iter()
            .map(|v| min_height + (v as f32 / 255.0) * span)
            .collect();
        Self::new(width, depth, heights)
    }

    pub fn from_seed(width: u32, depth: u32, seed: u64, height_scale: f32) -> Self {
        let w = width.max(2);
        let d = depth.max(2);
        let mut heights = Vec::with_capacity((w * d) as usize);

        for z in 0..d {
            let nz = z as f32 / (d - 1) as f32;
            for x in 0..w {
                let nx = x as f32 / (w - 1) as f32;
                let h = sample_procedural_height(nx, nz, seed) * height_scale;
                heights.push(h);
            }
        }

        Self {
            width: w,
            depth: d,
            heights,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn depth(&self) -> u32 {
        self.depth
    }

    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    fn get_clamped(&self, x: usize, z: usize) -> f32 {
        let cx = x.min(self.width as usize - 1);
        let cz = z.min(self.depth as usize - 1);
        self.heights[cz * self.width as usize + cx]
    }
}

pub struct Terrain;

impl Terrain {
    /// Вариант 1: построение террейна по готовой карте высот.
    pub fn from_heightmap(heightmap: &Heightmap, sink: bool) -> Result<MeshData, CoreError> {
        Self::from_heightmap_with(heightmap, sink, &TerrainParams::default())
    }

    pub fn from_heightmap_with(
        heightmap: &Heightmap,
        sink: bool,
        params: &TerrainParams,
    ) -> Result<MeshData, CoreError> {
        let w = heightmap.width as usize;
        let d = heightmap.depth as usize;
        let size = params.size.max(0.1);
        let dx = size / (w - 1) as f32;
        let dz = size / (d - 1) as f32;

        let mut final_h = Vec::with_capacity(w * d);
        for z in 0..d {
            let v = z as f32 / (d - 1) as f32;
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let raw = heightmap.get_clamped(x, z);
                let h = apply_sink(raw, u, v, sink, params.sink_depth);
                final_h.push(h);
            }
        }

        let mut positions = Vec::with_capacity(w * d);
        let mut normals = Vec::with_capacity(w * d);
        let mut uvs = Vec::with_capacity(w * d);

        for z in 0..d {
            let v = z as f32 / (d - 1) as f32;
            let wz = (v - 0.5) * size;
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let wx = (u - 0.5) * size;
                let y = final_h[z * w + x];

                let h_l = final_h[z * w + x.saturating_sub(1)];
                let h_r = final_h[z * w + (x + 1).min(w - 1)];
                let h_d = final_h[z.saturating_sub(1) * w + x];
                let h_u = final_h[(z + 1).min(d - 1) * w + x];

                let n = Vec3::new((h_l - h_r) / (2.0 * dx), 1.0, (h_d - h_u) / (2.0 * dz))
                    .normalize();

                positions.push([wx, y, wz]);
                normals.push(n.to_array());
                uvs.push([u * params.uv_scale, v * params.uv_scale]);
            }
        }

        let mut indices = Vec::with_capacity((w - 1) * (d - 1) * 6);
        let stride = w as u32;
        for z in 0..(d - 1) as u32 {
            for x in 0..(w - 1) as u32 {
                let a = z * stride + x;
                let b = (z + 1) * stride + x;
                let c = a + 1;
                let d_idx = b + 1;
                indices.extend_from_slice(&[a, b, c, c, b, d_idx]);
            }
        }

        MeshData::raw(MeshRaw {
            positions,
            indices,
            normals,
            uvs,
        })
    }

    /// Вариант 2: процедурная генерация террейна по сиду.
    pub fn from_seed(seed: u64, sink: bool) -> MeshData {
        Self::from_seed_with(seed, sink, &TerrainParams::default())
    }

    pub fn from_seed_with(seed: u64, sink: bool, params: &TerrainParams) -> MeshData {
        let res = params.resolution.max(8);
        let hmap = Heightmap::from_seed(res, res, seed, params.height_scale);
        match Self::from_heightmap_with(&hmap, sink, params) {
            Ok(mesh) => mesh,
            Err(_) => MeshData::cube(),
        }
    }

    /// Возвращает точную высоту сгенерированного террейна в мировых координатах `(wx, wz)`.
    pub fn sample_height(
        heightmap: &Heightmap,
        sink: bool,
        params: &TerrainParams,
        wx: f32,
        wz: f32,
    ) -> f32 {
        let size = params.size.max(0.1);
        let u = (wx / size + 0.5).clamp(0.0, 1.0);
        let v = (wz / size + 0.5).clamp(0.0, 1.0);

        let fx = u * (heightmap.width - 1) as f32;
        let fz = v * (heightmap.depth - 1) as f32;
        let x0 = (fx.floor() as usize).min(heightmap.width as usize - 1);
        let z0 = (fz.floor() as usize).min(heightmap.depth as usize - 1);
        let x1 = (x0 + 1).min(heightmap.width as usize - 1);
        let z1 = (z0 + 1).min(heightmap.depth as usize - 1);
        let tx = fx - fx.floor();
        let tz = fz - fz.floor();

        let h00 = heightmap.get_clamped(x0, z0);
        let h10 = heightmap.get_clamped(x1, z0);
        let h01 = heightmap.get_clamped(x0, z1);
        let h11 = heightmap.get_clamped(x1, z1);

        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        let raw = hx0 + (hx1 - hx0) * tz;

        apply_sink(raw, u, v, sink, params.sink_depth)
    }
}

fn apply_sink(raw_height: f32, u: f32, v: f32, sink: bool, sink_depth: f32) -> f32 {
    if !sink {
        return raw_height;
    }

    let cx = u * 2.0 - 1.0;
    let cz = v * 2.0 - 1.0;
    // Лёгкое искажение берега делает форму острова органичной (заливы/мысы)
    let angle = cz.atan2(cx);
    let coast_warp = (angle * 3.0).sin() * 0.06 + (angle * 5.0 + 1.3).cos() * 0.04;
    let r = (cx * cx + cz * cz).sqrt() + coast_warp;

    let t = ((r - 0.34) / (0.92 - 0.34)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    let mask = 1.0 - smooth;

    raw_height * mask - (1.0 - mask) * sink_depth
}

fn hash2(ix: i32, iz: i32, seed: u64) -> f32 {
    let mut h = (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn value_noise(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);

    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

fn fbm(x: f32, z: f32, seed: u64) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    for oct in 0..5 {
        sum += amp * value_noise(x * freq, z * freq, seed.wrapping_add(oct * 101));
        freq *= 2.05;
        amp *= 0.48;
    }
    sum
}

fn sample_procedural_height(nx: f32, nz: f32, seed: u64) -> f32 {
    let wx = nx * 3.4 + (fbm(nx * 2.1, nz * 2.1, seed ^ 0x55AA) - 0.5) * 0.7;
    let wz = nz * 3.4 + (fbm(nx * 2.1 + 4.3, nz * 2.1 + 1.9, seed ^ 0xAA55) - 0.5) * 0.7;
    let base = fbm(wx, wz, seed);
    let ridge = 1.0 - (fbm(wx * 1.4 + 2.7, wz * 1.4 - 1.3, seed ^ 0x1234) * 2.0 - 1.0).abs();
    (base * 0.65 + ridge * ridge * 0.45).clamp(0.0, 1.0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn seed_island_sinks_edges() {
        let params = TerrainParams::default();
        let hmap = Heightmap::from_seed(32, 32, 42, params.height_scale);
        let center_h = Terrain::sample_height(&hmap, true, &params, 0.0, 0.0);
        let edge_h = Terrain::sample_height(&hmap, true, &params, params.size * 0.5, params.size * 0.5);
        assert!(center_h > 0.0);
        assert!(edge_h < -1.0);
    }

    #[test]
    fn custom_heightmap_builds() {
        let hm = Heightmap::new(3, 3, vec![0.0, 0.5, 0.0, 0.5, 2.0, 0.5, 0.0, 0.5, 0.0]).unwrap();
        let mesh = Terrain::from_heightmap(&hm, false).unwrap();
        assert_eq!(mesh.vertex_count(), 9);
        assert_eq!(mesh.index_count(), 24);
    }
}
