mod bloom;
mod buffers;
mod glass;
mod god_rays;
mod gpu_types;
mod motion_blur;
mod ocean;
mod pipelines;
mod post_fx;
mod resources;
mod shadows;
mod skybox;
mod ssao;
mod upscale;

use std::sync::Arc;
use std::time::Instant;

use lemma_window::Window;

use crate::camera::Camera;
use crate::error::CoreError;
use crate::light::{LightModel, ShadowLevel};
use crate::ocean::OceanQuality;
use crate::scene::{RenderBatch, RenderQueue, Scene};

use self::buffers::DynamicBuffer;
use self::gpu_types::{FrameUniform, GpuInstance, GpuLight, GpuShadowEntry};
use self::ocean::OceanPass;
use self::pipelines::{
    create_depth_view, create_frame_bgl, create_frame_bind_group, create_material_bgl,
    create_pipelines, Pipelines,
};
use self::post_fx::PostFxPipeline;
use self::resources::ResourceCache;
use self::shadows::{ShadowPass, SHADOW_ATLAS_SIZE};
use self::skybox::SkyBoxPass;
use self::upscale::UpscalePass;

pub(crate) struct WgpuBackend {
    adapter_info: wgpu::AdapterInfo,
    adapter_limits: wgpu::Limits,
    start_time: Instant,

    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,

    frame_buffer: wgpu::Buffer,
    frame_bgl: wgpu::BindGroupLayout,
    frame_bind_group: wgpu::BindGroup,
    material_bgl: wgpu::BindGroupLayout,

    lights_buffer: DynamicBuffer,
    shadow_entries_buffer: DynamicBuffer,
    instance_buffer: DynamicBuffer,
    shadow_instance_buffer: DynamicBuffer,

    skybox_pass: SkyBoxPass,
    shadow_pass: ShadowPass,
    shadow_level: ShadowLevel,
    ocean_pass: OceanPass,
    post_fx: PostFxPipeline,
    upscale_pass: UpscalePass,
    halfscreen: bool,

    pipelines: Pipelines,
    light_model: LightModel,
    resources: ResourceCache,

    instance_staging: Vec<GpuInstance>,
    light_staging: Vec<GpuLight>,
}

impl WgpuBackend {
    pub(crate) fn new(window: Arc<Window>) -> Result<Self, CoreError> {
        let (width, height) = window.physical_size();
        let (width, height) = (width.max(1), height.max(1));

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window)
            .map_err(|e| CoreError::GpuInit(e.to_string()))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or(CoreError::NoGpuAdapter)?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("lemma-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| CoreError::GpuInit(e.to_string()))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| CoreError::GpuInit("surface has no supported formats".into()))?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = create_depth_view(&device, width, height);
        let shadow_pass = ShadowPass::new(&device);
        let ocean_pass = OceanPass::new(&device, width, height, format);
        let post_fx = PostFxPipeline::new(&device, width, height, format);
        let upscale_pass = UpscalePass::new(&device, width, height, format);

        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lemma-frame-uniform"),
            size: std::mem::size_of::<FrameUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lights_buffer = DynamicBuffer::new(
            &device,
            "lemma-lights-storage",
            64,
            std::mem::size_of::<GpuLight>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_entries_buffer = DynamicBuffer::new(
            &device,
            "lemma-shadow-entries",
            64,
            std::mem::size_of::<GpuShadowEntry>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let instance_buffer = DynamicBuffer::new(
            &device,
            "lemma-instance-buffer",
            256,
            std::mem::size_of::<GpuInstance>(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_instance_buffer = DynamicBuffer::new(
            &device,
            "lemma-shadow-instance-buffer",
            256,
            std::mem::size_of::<GpuInstance>(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let frame_bgl = create_frame_bgl(&device);
        let frame_bind_group = create_frame_bind_group(
            &device,
            &frame_bgl,
            &frame_buffer,
            lights_buffer.buffer(),
            &shadow_pass.view,
            &shadow_pass.sampler,
            shadow_entries_buffer.buffer(),
        );
        let material_bgl = create_material_bgl(&device);

        let skybox_pass = SkyBoxPass::new(&device, &queue, format, &frame_bgl);
        let pipelines = create_pipelines(&device, format, &frame_bgl, &material_bgl);
        let resources = ResourceCache::new(&device, &queue);

        Ok(Self {
            adapter_info,
            adapter_limits,
            start_time: Instant::now(),
            surface,
            device,
            queue,
            config,
            depth_view,
            frame_buffer,
            frame_bgl,
            frame_bind_group,
            material_bgl,
            lights_buffer,
            shadow_entries_buffer,
            instance_buffer,
            shadow_instance_buffer,
            skybox_pass,
            shadow_pass,
            shadow_level: ShadowLevel::All,
            ocean_pass,
            post_fx,
            upscale_pass,
            halfscreen: false,
            pipelines,
            light_model: LightModel::Pbr,
            resources,
            instance_staging: Vec::new(),
            light_staging: Vec::new(),
        })
    }

    pub(crate) fn aspect_ratio(&self) -> f32 {
        self.config.width.max(1) as f32 / self.config.height.max(1) as f32
    }

    fn render_size(&self) -> (u32, u32) {
        if self.halfscreen {
            ((self.config.width / 2).max(1), (self.config.height / 2).max(1))
        } else {
            (self.config.width.max(1), self.config.height.max(1))
        }
    }

    fn recreate_render_targets(&mut self) {
        let (rw, rh) = self.render_size();
        self.depth_view = create_depth_view(&self.device, rw, rh);
        self.ocean_pass.resize(&self.device, rw, rh, self.config.format);
        self.post_fx.resize(&self.device, rw, rh, self.config.format);
        self.upscale_pass.resize(&self.device, rw, rh, self.config.format);
    }

    pub(crate) fn set_halfscreen(&mut self, enabled: bool) {
        if self.halfscreen != enabled {
            tracing::info!(enabled, "switching halfscreen mode");
            self.halfscreen = enabled;
            self.recreate_render_targets();
        }
    }

    pub(crate) fn halfscreen(&self) -> bool {
        self.halfscreen
    }

    pub(crate) fn set_light(&mut self, mode: LightModel) {
        if self.light_model != mode {
            self.light_model = mode;
        }
    }

    pub(crate) fn light_model(&self) -> LightModel {
        self.light_model
    }

    pub(crate) fn check_auto_light(&self) -> LightModel {
        let is_sw = matches!(
            self.adapter_info.device_type,
            wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu
        );
        let low_limits = self.adapter_limits.max_storage_buffers_per_shader_stage < 2
            || self.adapter_limits.max_storage_buffer_binding_size < 16 * 1024 * 1024;
        if is_sw || low_limits {
            LightModel::Phong
        } else {
            LightModel::Pbr
        }
    }

    pub(crate) fn set_shadows(&mut self, level: ShadowLevel) {
        self.shadow_level = level;
    }

    pub(crate) fn shadows(&self) -> ShadowLevel {
        self.shadow_level
    }

    pub(crate) fn check_auto_shadows(&self) -> ShadowLevel {
        if self.adapter_limits.max_texture_dimension_2d < SHADOW_ATLAS_SIZE {
            return ShadowLevel::None;
        }
        match self.adapter_info.device_type {
            wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu => ShadowLevel::None,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Other => ShadowLevel::DirectionalOnly,
            wgpu::DeviceType::DiscreteGpu => ShadowLevel::All,
        }
    }

    pub(crate) fn check_auto_ocean(&self) -> OceanQuality {
        ocean::recommended_quality(self.adapter_info.device_type)
    }

    pub(crate) fn set_ssao(&mut self, enabled: bool) {
        self.post_fx.ssao_enabled = enabled;
    }

    pub(crate) fn ssao_enabled(&self) -> bool {
        self.post_fx.ssao_enabled
    }

    pub(crate) fn check_auto_ssao(&self) -> bool {
        !matches!(
            self.adapter_info.device_type,
            wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu
        )
    }

    pub(crate) fn set_bloom(&mut self, enabled: bool) {
        self.post_fx.bloom_enabled = enabled;
    }

    pub(crate) fn bloom_enabled(&self) -> bool {
        self.post_fx.bloom_enabled
    }

    pub(crate) fn set_god_rays(&mut self, enabled: bool) {
        self.post_fx.god_rays_enabled = enabled;
    }

    pub(crate) fn god_rays_enabled(&self) -> bool {
        self.post_fx.god_rays_enabled
    }

    pub(crate) fn set_motion_blur(&mut self, level: Option<u32>) {
        self.post_fx.motion_blur_level = level.filter(|&v| v > 0);
    }

    pub(crate) fn motion_blur(&self) -> Option<u32> {
        self.post_fx.motion_blur_level
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.recreate_render_targets();
    }

    pub(crate) fn render(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        render_queue: &RenderQueue,
    ) -> Result<(), CoreError> {
        if self.config.width == 0 || self.config.height == 0 {
            return Ok(());
        }

        self.skybox_pass.sync(&self.device, &self.queue, scene);

        for batch in render_queue
            .skybox_batches
            .iter()
            .chain(render_queue.opaque_batches.iter())
        {
            self.resources.ensure_mesh(&self.device, scene, batch.mesh_id);
            self.resources.ensure_material(
                &self.device,
                &self.queue,
                &self.material_bgl,
                scene,
                batch.material_id,
            );
        }
        for batch in &render_queue.shadow_batches {
            self.resources.ensure_mesh(&self.device, scene, batch.mesh_id);
        }
        for batch in &render_queue.glass_batches {
            self.resources.ensure_mesh(&self.device, scene, batch.mesh_id);
        }

        let shadow_plan = ShadowPass::build_plan(&render_queue.lights, self.shadow_level);
        let lights_resized = self
            .lights_buffer
            .ensure_capacity(&self.device, render_queue.lights.len());
        let shadows_resized = self
            .shadow_entries_buffer
            .ensure_capacity(&self.device, shadow_plan.entries.len());

        if lights_resized || shadows_resized {
            self.frame_bind_group = create_frame_bind_group(
                &self.device,
                &self.frame_bgl,
                &self.frame_buffer,
                self.lights_buffer.buffer(),
                &self.shadow_pass.view,
                &self.shadow_pass.sampler,
                self.shadow_entries_buffer.buffer(),
            );
        }

        self.light_staging.clear();
        self.light_staging.extend(
            render_queue
                .lights
                .iter()
                .zip(shadow_plan.light_shadow_indices.iter())
                .map(|(l, &shadow_index)| GpuLight {
                    position: l.position,
                    kind: l.kind,
                    direction: l.direction,
                    range: l.range,
                    color: l.color,
                    intensity: l.intensity,
                    inner_cos: l.inner_cos,
                    outer_cos: l.outer_cos,
                    shadow_index,
                    _pad: 0,
                }),
        );
        self.lights_buffer.write(&self.queue, &self.light_staging);
        self.shadow_entries_buffer
            .write(&self.queue, &shadow_plan.entries);

        self.instance_buffer
            .ensure_capacity(&self.device, render_queue.instances.len());
        self.instance_staging.clear();
        self.instance_staging
            .extend(render_queue.instances.iter().map(|i| GpuInstance { model: i.model }));
        self.instance_buffer
            .write(&self.queue, &self.instance_staging);

        self.shadow_instance_buffer
            .ensure_capacity(&self.device, render_queue.shadow_instances.len());
        self.instance_staging.clear();
        self.instance_staging.extend(
            render_queue
                .shadow_instances
                .iter()
                .map(|i| GpuInstance { model: i.model }),
        );
        self.shadow_instance_buffer
            .write(&self.queue, &self.instance_staging);

        let aspect = self.aspect_ratio();
        let view = camera.view_matrix();
        let proj = camera.projection_matrix(aspect);
        let current_view_proj = proj * view;
        let current_skybox_vp = proj * camera.skybox_view_matrix();

        let frame_uniform = FrameUniform {
            view_proj: current_view_proj.to_cols_array_2d(),
            skybox_view_proj: current_skybox_vp.to_cols_array_2d(),
            camera_pos: camera.position.to_array(),
            light_count: render_queue.lights.len() as u32,
            ambient_color: render_queue.ambient_color,
            ambient_intensity: render_queue.ambient_intensity,
        };
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame_uniform));

        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(err) => return Err(CoreError::Surface(err.to_string())),
        };

        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lemma-frame-encoder"),
            });

        self.shadow_pass.record(
            &self.device,
            &self.queue,
            &mut encoder,
            self.shadow_level,
            &shadow_plan.jobs,
            &render_queue.shadow_instances,
            self.shadow_instance_buffer.slice(),
            &self.resources,
            &render_queue.shadow_batches,
        );

        let final_render_target = if self.halfscreen {
            &self.upscale_pass.input_view
        } else {
            &surface_view
        };

        let has_glass = !render_queue.glass_batches.is_empty();
        let ocean_ultra = render_queue
            .ocean
            .is_some_and(|o| o.quality == OceanQuality::Ultra);
        let main_target = if ocean_ultra {
            &self.ocean_pass.scene_view
        } else {
            self.post_fx.main_target(final_render_target, has_glass)
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lemma-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: main_target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.04,
                            g: 0.05,
                            b: 0.08,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            pass.set_bind_group(0, &self.frame_bind_group, &[]);

            self.skybox_pass.record(
                &mut pass,
                self.instance_buffer.slice(),
                &self.resources,
                &render_queue.skybox_batches,
            );

            let opaque_pipeline = match self.light_model {
                LightModel::Pbr => &self.pipelines.pbr,
                LightModel::Phong => &self.pipelines.phong,
            };
            draw_batches(
                &mut pass,
                opaque_pipeline,
                self.instance_buffer.slice(),
                &self.resources,
                &render_queue.opaque_batches,
            );
        }

        if let Some(ocean_cfg) = &render_queue.ocean {
            let ocean_target = self.post_fx.main_target(final_render_target, has_glass);
            self.ocean_pass.record(
                &self.queue,
                &mut encoder,
                ocean_target,
                &self.depth_view,
                ocean_cfg,
                &render_queue.lights,
                current_view_proj,
                camera.position,
                self.start_time.elapsed().as_secs_f32(),
                ocean_ultra,
            );
        }

        self.post_fx.record(
            &self.device,
            &self.queue,
            &mut encoder,
            final_render_target,
            &self.depth_view,
            view,
            proj,
            current_view_proj,
            current_skybox_vp,
            camera.position,
            self.instance_buffer.slice(),
            &self.resources,
            render_queue,
        );

        if self.halfscreen {
            self.upscale_pass.record(&mut encoder, &surface_view);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }
}

fn draw_batches<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    pipeline: &'a wgpu::RenderPipeline,
    instances: wgpu::BufferSlice<'a>,
    resources: &'a ResourceCache,
    batches: &[RenderBatch],
) {
    if batches.is_empty() {
        return;
    }

    pass.set_pipeline(pipeline);
    pass.set_vertex_buffer(1, instances);

    let mut current_mat: Option<u32> = None;
    for batch in batches {
        if current_mat != Some(batch.material_id.index) {
            let Some(mat) = resources.material(batch.material_id.index) else {
                continue;
            };
            pass.set_bind_group(1, &mat.bind_group, &[]);
            current_mat = Some(batch.material_id.index);
        }

        if let Some(mesh) = resources.mesh(batch.mesh_id.index) {
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
        }
    }
}
