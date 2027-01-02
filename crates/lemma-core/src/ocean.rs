use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OceanQuality {
    /// Максимальная производительность для самого слабого железа.
    Low = 0,
    /// Сбалансированный вариант: волны Герстнера, Френель, SSS и пена.
    #[default]
    Medium = 1,
    /// Максимум качества: 6 волн Герстнера, микрорябь, преломление, GGX-блики.
    Ultra = 2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OceanSettings {
    /// Высота поверхности воды по оси Y.
    pub water_level: f32,
    /// `None` — бесконечный океан (адаптивная сетка за камерой), `Some(size)` — конечный квадрат.
    pub size: Option<f32>,
    pub quality: OceanQuality,
    pub shallow_color: [f32; 3],
    pub deep_color: [f32; 3],
    pub wave_height: f32,
    pub wave_speed: f32,
    pub foam_amount: f32,
    /// Направление к солнцу (если в сцене есть DirectionalLight — берётся автоматически).
    pub sun_direction: Vec3,
}

impl Default for OceanSettings {
    fn default() -> Self {
        Self {
            water_level: -0.35,
            size: None,
            quality: OceanQuality::Medium,
            shallow_color: [0.06, 0.36, 0.44],
            deep_color: [0.015, 0.08, 0.20],
            wave_height: 0.45,
            wave_speed: 1.0,
            foam_amount: 0.65,
            sun_direction: Vec3::new(0.65, 1.0, 0.5).normalize(),
        }
    }
}
