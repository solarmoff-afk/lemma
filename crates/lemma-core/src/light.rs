use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightModel {
    #[default]
    Pbr,
    Phong,
}

/// Уровень детализации теней.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadowLevel {
    /// 0 — тени отключены.
    None = 0,
    /// 1 — тень только от основного направленного света (солнца).
    DirectionalOnly = 1,
    /// 2 — тени от всех источников (Directional + Point + Spot).
    #[default]
    All = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LightId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl LightId {
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightKind {
    Directional = 0,
    Point = 1,
    Spot = 2,
}

#[derive(Debug, Clone)]
pub struct LightDesc {
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_radians: f32,
    pub outer_cone_radians: f32,
    pub enabled: bool,
}

impl LightDesc {
    pub fn directional(direction: Vec3, color: [f32; 3], intensity: f32) -> Self {
        Self {
            kind: LightKind::Directional,
            position: Vec3::ZERO,
            direction: direction.normalize_or_zero(),
            color,
            intensity,
            range: 0.0,
            inner_cone_radians: 0.0,
            outer_cone_radians: 0.0,
            enabled: true,
        }
    }

    pub fn point(position: Vec3, color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            kind: LightKind::Point,
            position,
            direction: Vec3::NEG_Y,
            color,
            intensity,
            range: range.max(0.01),
            inner_cone_radians: 0.0,
            outer_cone_radians: 0.0,
            enabled: true,
        }
    }

    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_radians: f32,
        outer_cone_radians: f32,
    ) -> Self {
        Self {
            kind: LightKind::Spot,
            position,
            direction: direction.normalize_or_zero(),
            color,
            intensity,
            range: range.max(0.01),
            inner_cone_radians,
            outer_cone_radians: outer_cone_radians.max(inner_cone_radians),
            enabled: true,
        }
    }
}
