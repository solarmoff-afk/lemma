use std::sync::Arc;

use lemma_window::Window;

use crate::backend::WgpuBackend;
use crate::camera::Camera;
use crate::error::CoreError;
use crate::light::{LightModel, ShadowLevel};
use crate::ocean::OceanQuality;
use crate::scene::{RenderQueue, Scene};

pub struct Renderer {
    backend: WgpuBackend,
    queue: RenderQueue,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Result<Self, CoreError> {
        let backend = WgpuBackend::new(window)?;
        Ok(Self {
            backend,
            queue: RenderQueue::default(),
        })
    }

    pub fn set_halfscreen(&mut self, enabled: bool) {
        self.backend.set_halfscreen(enabled);
    }

    pub fn halfscreen(&self) -> bool {
        self.backend.halfscreen()
    }

    pub fn set_light(&mut self, mode: LightModel) {
        self.backend.set_light(mode);
    }

    pub fn light_model(&self) -> LightModel {
        self.backend.light_model()
    }

    pub fn check_auto_light(&self) -> LightModel {
        self.backend.check_auto_light()
    }

    pub fn set_shadows(&mut self, level: ShadowLevel) {
        self.backend.set_shadows(level);
    }

    pub fn shadows(&self) -> ShadowLevel {
        self.backend.shadows()
    }

    pub fn check_auto_shadows(&self) -> ShadowLevel {
        self.backend.check_auto_shadows()
    }

    pub fn check_auto_ocean(&self) -> OceanQuality {
        self.backend.check_auto_ocean()
    }

    pub fn set_ssao(&mut self, enabled: bool) {
        self.backend.set_ssao(enabled);
    }

    pub fn ssao_enabled(&self) -> bool {
        self.backend.ssao_enabled()
    }

    pub fn check_auto_ssao(&self) -> bool {
        self.backend.check_auto_ssao()
    }

    pub fn set_bloom(&mut self, enabled: bool) {
        self.backend.set_bloom(enabled);
    }

    pub fn bloom_enabled(&self) -> bool {
        self.backend.bloom_enabled()
    }

    pub fn set_god_rays(&mut self, enabled: bool) {
        self.backend.set_god_rays(enabled);
    }

    pub fn god_rays_enabled(&self) -> bool {
        self.backend.god_rays_enabled()
    }

    pub fn set_motion_blur(&mut self, level: Option<u32>) {
        self.backend.set_motion_blur(level);
    }

    pub fn motion_blur(&self) -> Option<u32> {
        self.backend.motion_blur()
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.backend.resize(width, height);
    }

    pub fn render(&mut self, scene: &mut Scene, camera: &Camera) -> Result<(), CoreError> {
        scene.extract_render_batches(&mut self.queue, camera, self.backend.aspect_ratio());
        self.backend.render(scene, camera, &self.queue)
    }
}
