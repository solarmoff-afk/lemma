#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod event;
pub mod runner;
pub mod window;

pub use config::{LoopMode, WindowConfig};
pub use error::WindowError;
pub use event::{DeviceEvent, KeyCode, KeyState, MouseButton, WindowEvent};
pub use runner::{AppContext, AppHandler, WindowLoop};
pub use window::{Window, WindowId};
