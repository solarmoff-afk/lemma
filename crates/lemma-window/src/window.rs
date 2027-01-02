use std::sync::Arc;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event_loop::ActiveEventLoop;

use crate::config::WindowConfig;
use crate::error::WindowError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowId(pub(crate) winit::window::WindowId);

#[derive(Debug)]
pub struct Window {
    inner: Arc<winit::window::Window>,
}

impl Window {
    pub(crate) fn create(
        event_loop: &ActiveEventLoop,
        config: &WindowConfig,
    ) -> Result<Self, WindowError> {
        let mut attrs = winit::window::Window::default_attributes()
            .with_title(config.title.clone())
            .with_inner_size(LogicalSize::new(config.width, config.height))
            .with_resizable(config.resizable)
            .with_decorations(config.decorations)
            .with_maximized(config.maximized)
            .with_visible(config.visible);

        if let Some((min_w, min_h)) = config.min_size {
            attrs = attrs.with_min_inner_size(LogicalSize::new(min_w, min_h));
        }

        let inner = event_loop.create_window(attrs)?;
        tracing::info!(
            title = %config.title,
            logical_width = config.width,
            logical_height = config.height,
            "window created"
        );

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub fn id(&self) -> WindowId {
        WindowId(self.inner.id())
    }

    /// Физический размер клиентской области в пикселях (используется для WGPU surface).
    pub fn physical_size(&self) -> (u32, u32) {
        let size: PhysicalSize<u32> = self.inner.inner_size();
        (size.width, size.height)
    }

    pub fn scale_factor(&self) -> f64 {
        self.inner.scale_factor()
    }

    pub fn set_title(&self, title: &str) {
        self.inner.set_title(title);
    }

    pub fn request_redraw(&self) {
        self.inner.request_redraw();
    }

    pub fn set_cursor_visible(&self, visible: bool) {
        self.inner.set_cursor_visible(visible);
    }

    /// Блокирует и скрывает курсор (с откатом на `Confined`, если ОС не поддерживает `Locked`).
    pub fn set_cursor_locked(&self, locked: bool) -> Result<(), WindowError> {
        use winit::window::CursorGrabMode;

        if locked {
            if self.inner.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                self.inner.set_cursor_grab(CursorGrabMode::Confined)?;
            }
            self.inner.set_cursor_visible(false);
        } else {
            self.inner.set_cursor_grab(CursorGrabMode::None)?;
            self.inner.set_cursor_visible(true);
        }
        Ok(())
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        self.inner.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        self.inner.display_handle()
    }
}
