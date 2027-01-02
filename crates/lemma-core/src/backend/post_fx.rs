use glam::{Mat4, Vec3};

use crate::scene::RenderQueue;

use super::bloom::BloomPass;
use super::glass::GlassPass;
use super::god_rays::GodRaysPass;
use super::motion_blur::MotionBlurPass;
use super::resources::ResourceCache;
use super::ssao::SsaoPass;

pub(super) struct PostFxPipeline {
    ssao: SsaoPass,
    pub ssao_enabled: bool,

    glass: GlassPass,

    god_rays: GodRaysPass,
    pub god_rays_enabled: bool,

    bloom: BloomPass,
    pub bloom_enabled: bool,

    motion_blur: MotionBlurPass,
    pub motion_blur_level: Option<u32>,
}

impl PostFxPipeline {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            ssao: SsaoPass::new(device, width, height, format),
            ssao_enabled: false,
            glass: GlassPass::new(device, width, height, format),
            god_rays: GodRaysPass::new(device, width, height, format),
            god_rays_enabled: false,
            bloom: BloomPass::new(device, width, height, format),
            bloom_enabled: false,
            motion_blur: MotionBlurPass::new(device, width, height, format),
            motion_blur_level: None,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) {
        self.ssao.resize(device, width, height, format);
        self.glass.resize(device, width, height, format);
        self.god_rays.resize(device, width, height, format);
        self.bloom.resize(device, width, height, format);
        self.motion_blur.resize(device, width, height, format);
    }

    pub(super) fn main_target<'a>(
        &'a self,
        surface_view: &'a wgpu::TextureView,
        has_glass: bool,
    ) -> &'a wgpu::TextureView {
        if self.ssao_enabled {
            &self.ssao.scene_view
        } else if has_glass {
            &self.glass.scene_view
        } else if self.god_rays_enabled {
            &self.god_rays.input_view
        } else if self.bloom_enabled {
            &self.bloom.input_view
        } else if self.motion_blur_level.is_some() {
            &self.motion_blur.scene_view
        } else {
            surface_view
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        view: Mat4,
        proj: Mat4,
        current_view_proj: Mat4,
        current_skybox_vp: Mat4,
        camera_pos: Vec3,
        instances: wgpu::BufferSlice<'_>,
        resources: &ResourceCache,
        render_queue: &RenderQueue,
    ) {
        let has_glass = !render_queue.glass_batches.is_empty();
        let has_gr = self.god_rays_enabled;
        let has_bloom = self.bloom_enabled;
        let has_mb = self.motion_blur_level.is_some();

        if self.ssao_enabled {
            let target = if has_glass {
                &self.glass.scene_view
            } else if has_gr {
                &self.god_rays.input_view
            } else if has_bloom {
                &self.bloom.input_view
            } else if has_mb {
                &self.motion_blur.scene_view
            } else {
                surface_view
            };
            self.ssao.record(
                queue,
                encoder,
                target,
                depth_view,
                view,
                proj,
                instances,
                resources,
                &render_queue.opaque_batches,
            );
        }

        if has_glass {
            let target = if has_gr {
                &self.god_rays.input_view
            } else if has_bloom {
                &self.bloom.input_view
            } else if has_mb {
                &self.motion_blur.scene_view
            } else {
                surface_view
            };
            self.glass.record(
                device,
                queue,
                encoder,
                target,
                depth_view,
                view,
                current_view_proj,
                camera_pos,
                resources,
                &render_queue.glass_batches,
                &render_queue.glass_instances,
            );
        }

        if has_gr {
            let target = if has_bloom {
                &self.bloom.input_view
            } else if has_mb {
                &self.motion_blur.scene_view
            } else {
                surface_view
            };
            self.god_rays.record(
                queue,
                encoder,
                target,
                &render_queue.lights,
                current_view_proj,
                camera_pos,
            );
        }

        if has_bloom {
            let target = if has_mb {
                &self.motion_blur.scene_view
            } else {
                surface_view
            };
            self.bloom.record(queue, encoder, target);
        }

        if let Some(level) = self.motion_blur_level {
            self.motion_blur.record(
                queue,
                encoder,
                surface_view,
                depth_view,
                current_view_proj,
                current_skybox_vp,
                instances,
                resources,
                &render_queue.skybox_batches,
                &render_queue.opaque_batches,
                level,
            );
        }

        self.motion_blur
            .update_prev_matrices(current_view_proj, current_skybox_vp);
    }
}
