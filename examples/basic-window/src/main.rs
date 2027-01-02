use lemma_window::{AppContext, AppHandler, LoopMode, WindowConfig, WindowEvent, WindowId, WindowLoop};
use tracing_subscriber::EnvFilter;

#[derive(Default)]
struct BasicApp {
    main_window: Option<WindowId>,
}

impl AppHandler for BasicApp {
    fn on_init(&mut self, ctx: &mut AppContext<'_>) {
        let config = WindowConfig {
            title: String::from("lemma-gfx | Basic Window"),
            width: 1280,
            height: 720,
            ..Default::default()
        };

        match ctx.create_window(&config) {
            Ok(id) => {
                self.main_window = Some(id);
                if let Some(window) = ctx.window(id) {
                    let (w, h) = window.physical_size();
                    tracing::info!(width = w, height = h, scale = window.scale_factor(), "initialized primary window");
                }
            }
            Err(err) => {
                tracing::error!(%err, "failed to create primary window");
                ctx.exit();
            }
        }
    }

    fn on_window_event(
        &mut self,
        ctx: &mut AppContext<'_>,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::Resized { width, height } => {
                tracing::debug!(?window_id, width, height, "window resized");
            }
            WindowEvent::CloseRequested => {
                tracing::info!(?window_id, "close requested, shutting down");
                ctx.exit();
            }
            WindowEvent::RedrawRequested => {
                // Точка вызова рендера кадра в будущем.
            }
            _ => {}
        }
    }

    fn on_exit(&mut self) {
        tracing::info!("application exited cleanly");
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    if let Err(err) = WindowLoop::run(BasicApp::default(), LoopMode::Wait) {
        tracing::error!(%err, "fatal window loop error");
        std::process::exit(1);
    }
}
