#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyState {
    Pressed,
    Released,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Other(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    W,
    A,
    S,
    D,
    Q,
    E,
    Space,
    ShiftLeft,
    ControlLeft,
    Escape,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowEvent {
    Resized { width: u32, height: u32 },
    ScaleFactorChanged { scale_factor: f64 },
    Focused(bool),
    KeyboardInput {
        key: KeyCode,
        state: KeyState,
        repeat: bool,
    },
    MouseButton {
        button: MouseButton,
        state: KeyState,
    },
    CursorMoved { x: f64, y: f64 },
    RedrawRequested,
    CloseRequested,
    Destroyed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeviceEvent {
    MouseMotion { dx: f64, dy: f64 },
}
