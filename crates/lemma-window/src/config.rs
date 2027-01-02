#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub min_size: Option<(u32, u32)>,
    pub resizable: bool,
    pub decorations: bool,
    pub maximized: bool,
    pub visible: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("lemma-gfx"),
            width: 1280,
            height: 720,
            min_size: Some((320, 240)),
            resizable: true,
            decorations: true,
            maximized: false,
            visible: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoopMode {
    /// Непрерывный цикл рендеринга (типично для 3D-игр и реалтайм-вьюпортов).
    #[default]
    Poll,
    /// Сон до прихода событий ОС (полезно для редакторов/UI в простое).
    Wait,
}
