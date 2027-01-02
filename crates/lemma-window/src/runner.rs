use std::collections::HashMap;
use std::sync::Arc;

use winit::application::ApplicationHandler;
use winit::event::{
    DeviceEvent as WinitDeviceEvent, DeviceId, ElementState, MouseButton as WinitMouseButton,
    WindowEvent as WinitWindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode as WinitKeyCode, PhysicalKey};

use crate::config::{LoopMode, WindowConfig};
use crate::error::WindowError;
use crate::event::{DeviceEvent, KeyCode, KeyState, MouseButton, WindowEvent};
use crate::window::{Window, WindowId};

pub struct AppContext<'a> {
    event_loop: &'a ActiveEventLoop,
    windows: &'a mut HashMap<WindowId, Arc<Window>>,
    loop_mode: &'a mut LoopMode,
}

impl<'a> AppContext<'a> {
    pub fn create_window(&mut self, config: &WindowConfig) -> Result<WindowId, WindowError> {
        let window = Arc::new(Window::create(self.event_loop, config)?);
        let id = window.id();
        self.windows.insert(id, window);
        Ok(id)
    }

    pub fn destroy_window(&mut self, id: WindowId) -> bool {
        self.windows.remove(&id).is_some()
    }

    pub fn window(&self, id: WindowId) -> Option<&Arc<Window>> {
        self.windows.get(&id)
    }

    pub fn windows(&self) -> impl Iterator<Item = (WindowId, &Arc<Window>)> {
        self.windows.iter().map(|(&id, window)| (id, window))
    }

    pub fn loop_mode(&self) -> LoopMode {
        *self.loop_mode
    }

    pub fn set_loop_mode(&mut self, mode: LoopMode) {
        *self.loop_mode = mode;
    }

    pub fn exit(&self) {
        self.event_loop.exit();
    }
}

#[allow(unused_variables)]
pub trait AppHandler {
    fn on_init(&mut self, ctx: &mut AppContext<'_>) {}

    fn on_window_event(
        &mut self,
        ctx: &mut AppContext<'_>,
        window_id: WindowId,
        event: WindowEvent,
    ) {
    }

    fn on_device_event(&mut self, ctx: &mut AppContext<'_>, event: DeviceEvent) {}

    fn on_update(&mut self, ctx: &mut AppContext<'_>) {}

    fn on_exit(&mut self) {}
}

pub struct WindowLoop;

impl WindowLoop {
    pub fn run<A: AppHandler>(app: A, loop_mode: LoopMode) -> Result<(), WindowError> {
        let event_loop = EventLoop::new()?;
        let mut runner = WinitRunner {
            app,
            windows: HashMap::new(),
            loop_mode,
            initialized: false,
        };

        event_loop.run_app(&mut runner)?;
        Ok(())
    }
}

struct WinitRunner<A: AppHandler> {
    app: A,
    windows: HashMap<WindowId, Arc<Window>>,
    loop_mode: LoopMode,
    initialized: bool,
}

impl<A: AppHandler> WinitRunner<A> {
    fn sync_control_flow(&self, event_loop: &ActiveEventLoop) {
        let flow = match self.loop_mode {
            LoopMode::Poll => ControlFlow::Poll,
            LoopMode::Wait => ControlFlow::Wait,
        };
        event_loop.set_control_flow(flow);
    }
}

impl<A: AppHandler> ApplicationHandler for WinitRunner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.sync_control_flow(event_loop);

        if !self.initialized {
            self.initialized = true;
            let mut ctx = AppContext {
                event_loop,
                windows: &mut self.windows,
                loop_mode: &mut self.loop_mode,
            };
            self.app.on_init(&mut ctx);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        raw_id: winit::window::WindowId,
        event: WinitWindowEvent,
    ) {
        let window_id = WindowId(raw_id);

        let mapped = match event {
            WinitWindowEvent::Resized(size) => Some(WindowEvent::Resized {
                width: size.width,
                height: size.height,
            }),
            WinitWindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                Some(WindowEvent::ScaleFactorChanged { scale_factor })
            }
            WinitWindowEvent::Focused(focused) => Some(WindowEvent::Focused(focused)),
            WinitWindowEvent::KeyboardInput { event, .. } => {
                let key = match event.physical_key {
                    PhysicalKey::Code(code) => map_keycode(code),
                    PhysicalKey::Unidentified(_) => KeyCode::Other,
                };
                Some(WindowEvent::KeyboardInput {
                    key,
                    state: map_state(event.state),
                    repeat: event.repeat,
                })
            }
            WinitWindowEvent::MouseInput { state, button, .. } => Some(WindowEvent::MouseButton {
                button: map_mouse_button(button),
                state: map_state(state),
            }),
            WinitWindowEvent::CursorMoved { position, .. } => Some(WindowEvent::CursorMoved {
                x: position.x,
                y: position.y,
            }),
            WinitWindowEvent::RedrawRequested => Some(WindowEvent::RedrawRequested),
            WinitWindowEvent::CloseRequested => Some(WindowEvent::CloseRequested),
            WinitWindowEvent::Destroyed => Some(WindowEvent::Destroyed),
            _ => None,
        };

        if let Some(window_event) = mapped {
            let is_destroyed = matches!(window_event, WindowEvent::Destroyed);
            let mut ctx = AppContext {
                event_loop,
                windows: &mut self.windows,
                loop_mode: &mut self.loop_mode,
            };
            self.app.on_window_event(&mut ctx, window_id, window_event);

            if is_destroyed {
                self.windows.remove(&window_id);
            }
        }
    }

    fn device_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: WinitDeviceEvent,
    ) {
        if let WinitDeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let mut ctx = AppContext {
                event_loop,
                windows: &mut self.windows,
                loop_mode: &mut self.loop_mode,
            };
            self.app
                .on_device_event(&mut ctx, DeviceEvent::MouseMotion { dx, dy });
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let mut ctx = AppContext {
            event_loop,
            windows: &mut self.windows,
            loop_mode: &mut self.loop_mode,
        };
        self.app.on_update(&mut ctx);

        self.sync_control_flow(event_loop);

        if self.loop_mode == LoopMode::Poll {
            for window in self.windows.values() {
                window.request_redraw();
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.app.on_exit();
    }
}

fn map_state(state: ElementState) -> KeyState {
    match state {
        ElementState::Pressed => KeyState::Pressed,
        ElementState::Released => KeyState::Released,
    }
}

fn map_mouse_button(button: WinitMouseButton) -> MouseButton {
    match button {
        WinitMouseButton::Left => MouseButton::Left,
        WinitMouseButton::Right => MouseButton::Right,
        WinitMouseButton::Middle => MouseButton::Middle,
        WinitMouseButton::Back => MouseButton::Other(4),
        WinitMouseButton::Forward => MouseButton::Other(5),
        WinitMouseButton::Other(id) => MouseButton::Other(id),
    }
}

fn map_keycode(code: WinitKeyCode) -> KeyCode {
    match code {
        WinitKeyCode::KeyW => KeyCode::W,
        WinitKeyCode::KeyA => KeyCode::A,
        WinitKeyCode::KeyS => KeyCode::S,
        WinitKeyCode::KeyD => KeyCode::D,
        WinitKeyCode::KeyQ => KeyCode::Q,
        WinitKeyCode::KeyE => KeyCode::E,
        WinitKeyCode::Space => KeyCode::Space,
        WinitKeyCode::ShiftLeft => KeyCode::ShiftLeft,
        WinitKeyCode::ControlLeft => KeyCode::ControlLeft,
        WinitKeyCode::Escape => KeyCode::Escape,
        WinitKeyCode::ArrowUp => KeyCode::ArrowUp,
        WinitKeyCode::ArrowDown => KeyCode::ArrowDown,
        WinitKeyCode::ArrowLeft => KeyCode::ArrowLeft,
        WinitKeyCode::ArrowRight => KeyCode::ArrowRight,
        WinitKeyCode::Digit1 => KeyCode::Digit1,
        WinitKeyCode::Digit2 => KeyCode::Digit2,
        WinitKeyCode::Digit3 => KeyCode::Digit3,
        WinitKeyCode::Digit4 => KeyCode::Digit4,
        WinitKeyCode::Digit5 => KeyCode::Digit5,
        WinitKeyCode::Digit6 => KeyCode::Digit6,
        WinitKeyCode::Digit7 => KeyCode::Digit7,
        WinitKeyCode::Digit8 => KeyCode::Digit8,
        _ => KeyCode::Other,
    }
}
