use glam::{Mat4, Vec3, Vec4};

const OCC_W: usize = 64;
const OCC_H: usize = 36;

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_positions(positions: &[[f32; 3]]) -> Self {
        let Some(&first) = positions.first() else {
            return Self {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            };
        };
        let mut min = Vec3::from_array(first);
        let mut max = min;
        for &p in &positions[1..] {
            let v = Vec3::from_array(p);
            min = min.min(v);
            max = max.max(v);
        }
        Self { min, max }
    }

    /// Преобразование локального AABB в плотный мировой AABB (метод Arvo).
    pub fn transform(&self, model: &Mat4) -> Self {
        let center = (self.min + self.max) * 0.5;
        let extent = (self.max - self.min) * 0.5;

        let world_center = model.transform_point3(center);
        let abs_x = model.x_axis.truncate().abs();
        let abs_y = model.y_axis.truncate().abs();
        let abs_z = model.z_axis.truncate().abs();

        let world_extent = Vec3::new(
            abs_x.x * extent.x + abs_y.x * extent.y + abs_z.x * extent.z,
            abs_x.y * extent.x + abs_y.y * extent.y + abs_z.y * extent.z,
            abs_x.z * extent.x + abs_y.z * extent.y + abs_z.z * extent.z,
        );

        Self {
            min: world_center - world_extent,
            max: world_center + world_extent,
        }
    }

    pub fn corners(&self) -> [Vec3; 8] {
        let (mn, mx) = (self.min, self.max);
        [
            Vec3::new(mn.x, mn.y, mn.z),
            Vec3::new(mx.x, mn.y, mn.z),
            Vec3::new(mn.x, mx.y, mn.z),
            Vec3::new(mx.x, mx.y, mn.z),
            Vec3::new(mn.x, mn.y, mx.z),
            Vec3::new(mx.x, mn.y, mx.z),
            Vec3::new(mn.x, mx.y, mx.z),
            Vec3::new(mx.x, mx.y, mx.z),
        ]
    }
}

#[derive(Debug, Clone, Copy)]
struct Plane {
    normal: Vec3,
    d: f32,
}

impl Plane {
    fn from_vec4(v: Vec4) -> Self {
        let n = Vec3::new(v.x, v.y, v.z);
        let len = n.length();
        if len > 1e-6 {
            Self {
                normal: n / len,
                d: v.w / len,
            }
        } else {
            Self {
                normal: Vec3::Y,
                d: 0.0,
            }
        }
    }
}

/// Пирамида видимости камеры (диапазон глубины WGPU `[0, 1]`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frustum {
    planes: [Plane; 6],
}

impl Frustum {
    pub(crate) fn from_view_proj(m: Mat4) -> Self {
        let row = |r: usize| Vec4::new(m.x_axis[r], m.y_axis[r], m.z_axis[r], m.w_axis[r]);
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);

        Self {
            planes: [
                Plane::from_vec4(r3 + r0), // Left
                Plane::from_vec4(r3 - r0), // Right
                Plane::from_vec4(r3 + r1), // Bottom
                Plane::from_vec4(r3 - r1), // Top
                Plane::from_vec4(r2),      // Near (WGPU z >= 0)
                Plane::from_vec4(r3 - r2), // Far
            ],
        }
    }

    pub(crate) fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        for plane in &self.planes {
            let p = Vec3::new(
                if plane.normal.x >= 0.0 {
                    aabb.max.x
                } else {
                    aabb.min.x
                },
                if plane.normal.y >= 0.0 {
                    aabb.max.y
                } else {
                    aabb.min.y
                },
                if plane.normal.z >= 0.0 {
                    aabb.max.z
                } else {
                    aabb.min.z
                },
            );
            if plane.normal.dot(p) + plane.d < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Программный консервативный depth-буфер `64×36` для occlusion culling на CPU.
pub(crate) struct OcclusionBuffer {
    depth: Vec<f32>,
}

impl Default for OcclusionBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl OcclusionBuffer {
    pub(crate) fn new() -> Self {
        Self {
            depth: vec![1.0; OCC_W * OCC_H],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.depth.fill(1.0);
    }

    /// Проверяет, видим ли мировой `Aabb` (консервативно: при пересечении near plane — всегда видим).
    pub(crate) fn is_aabb_visible(&self, aabb: &Aabb, view_proj: Mat4) -> bool {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;

        for corner in aabb.corners() {
            let clip = view_proj * corner.extend(1.0);
            if clip.w <= 0.05 {
                return true;
            }
            let inv_w = 1.0 / clip.w;
            let sx = (clip.x * inv_w * 0.5 + 0.5) * OCC_W as f32;
            let sy = (0.5 - clip.y * inv_w * 0.5) * OCC_H as f32;
            let sz = clip.z * inv_w;

            min_x = min_x.min(sx);
            max_x = max_x.max(sx);
            min_y = min_y.min(sy);
            max_y = max_y.max(sy);
            min_z = min_z.min(sz);
        }

        if min_z <= 0.0 {
            return true;
        }

        let x0 = (min_x.floor() as i32).clamp(0, OCC_W as i32 - 1) as usize;
        let x1 = (max_x.ceil() as i32).clamp(0, OCC_W as i32 - 1) as usize;
        let y0 = (min_y.floor() as i32).clamp(0, OCC_H as i32 - 1) as usize;
        let y1 = (max_y.ceil() as i32).clamp(0, OCC_H as i32 - 1) as usize;

        // Мелкие или выходящие за границы буфера объекты оставляем видимыми (страховка от ложного отсечения)
        if x1 < x0 || y1 < y0 {
            return true;
        }

        let test_z = min_z - 0.0025;
        for y in y0..=y1 {
            let row = y * OCC_W;
            for x in x0..=x1 {
                if self.depth[row + x] >= test_z {
                    return true;
                }
            }
        }
        false
    }

    /// Консервативно растеризует треугольники сплошного меша-окклюдера в `64×36` z-буфер.
    pub(crate) fn rasterize_occluder(
        &mut self,
        positions: &[[f32; 3]],
        indices: &[u32],
        mvp: Mat4,
    ) {
        if indices.len() > 192 {
            return;
        }

        for tri in indices.chunks_exact(3) {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                positions.get(tri[0] as usize),
                positions.get(tri[1] as usize),
                positions.get(tri[2] as usize),
            ) else {
                continue;
            };

            let c0 = mvp * Vec3::from_array(p0).extend(1.0);
            let c1 = mvp * Vec3::from_array(p1).extend(1.0);
            let c2 = mvp * Vec3::from_array(p2).extend(1.0);
            if c0.w <= 0.1 || c1.w <= 0.1 || c2.w <= 0.1 {
                continue;
            }

            let to_screen = |c: Vec4| -> Vec3 {
                let iw = 1.0 / c.w;
                Vec3::new(
                    (c.x * iw * 0.5 + 0.5) * OCC_W as f32,
                    (0.5 - c.y * iw * 0.5) * OCC_H as f32,
                    (c.z * iw).clamp(0.0, 1.0),
                )
            };
            let s0 = to_screen(c0);
            let s1 = to_screen(c1);
            let s2 = to_screen(c2);

            let area = edge_fn(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y);
            // Отбрасываем back-facing и слишком узкие треугольники
            if area >= -0.5 {
                continue;
            }

            // Консервативная глубина (берём самую дальнюю вершину треугольника)
            let tri_far_z = s0.z.max(s1.z).max(s2.z);

            let min_x = (s0.x.min(s1.x).min(s2.x).floor() as i32).clamp(0, OCC_W as i32 - 1) as usize;
            let max_x = (s0.x.max(s1.x).max(s2.x).ceil() as i32).clamp(0, OCC_W as i32 - 1) as usize;
            let min_y = (s0.y.min(s1.y).min(s2.y).floor() as i32).clamp(0, OCC_H as i32 - 1) as usize;
            let max_y = (s0.y.max(s1.y).max(s2.y).ceil() as i32).clamp(0, OCC_H as i32 - 1) as usize;

            // Небольшой запас внутрь треугольника (в пикселях), чтобы края не давали ложных перекрытий
            let margin = area.abs() * 0.04;

            for y in min_y..=max_y {
                let py = y as f32 + 0.5;
                let row = y * OCC_W;
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let e0 = edge_fn(s1.x, s1.y, s2.x, s2.y, px, py);
                    let e1 = edge_fn(s2.x, s2.y, s0.x, s0.y, px, py);
                    let e2 = edge_fn(s0.x, s0.y, s1.x, s1.y, px, py);
                    if e0 <= -margin && e1 <= -margin && e2 <= -margin && tri_far_z < self.depth[row + x] {
                        self.depth[row + x] = tri_far_z;
                    }
                }
            }
        }
    }
}

fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}
