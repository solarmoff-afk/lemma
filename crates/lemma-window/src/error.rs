use thiserror::Error;

#[derive(Debug, Error)]
pub enum WindowError {
    #[error("event loop error: {0}")]
    EventLoop(#[from] winit::error::EventLoopError),

    #[error("failed to create OS window: {0}")]
    Creation(#[from] winit::error::OsError),

    #[error("window operation error: {0}")]
    External(#[from] winit::error::ExternalError),
}
