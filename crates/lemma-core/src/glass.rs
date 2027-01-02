/// Настройки материала стекла для объекта сцены.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassSettings {
    /// Плотность / прозрачность [0.0..1.0].
    pub opacity: f32,
    /// Цвет оттенка стекла (RGB).
    pub color: [f32; 3],
    /// Загрязнение (разводы, потёртости, включения) [0.0..1.0].
    pub dirt: f32,
    /// Матовость (размытие всего за стеклом) [0.0..1.0].
    pub frost: f32,
    /// Сила преломления (0.0 — обычное, 0.1 — умеренное, 1.0 — линза) [0.0..1.0].
    pub refraction: f32,
}

impl Default for GlassSettings {
    fn default() -> Self {
        Self {
            opacity: 0.15,
            color: [0.85, 0.94, 1.0],
            dirt: 0.25,
            frost: 0.0,
            refraction: 0.12,
        }
    }
}
