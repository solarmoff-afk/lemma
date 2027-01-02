use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use lemma_core::{
    Camera, LightDesc, LightModel, Material, MeshData, MeshRaw, ObjectId, OceanQuality,
    OceanSettings, Quat, Renderer, Scene, ShadowLevel, SkyBoxCubemap, TextureData, TextureFormat,
    Vec3,
};
use lemma_window::{
    AppContext, AppHandler, DeviceEvent, KeyCode, KeyState, LoopMode, MouseButton, WindowConfig,
    WindowEvent, WindowId, WindowLoop,
};
use rapier3d::prelude::*;
use tracing_subscriber::EnvFilter;

const FIXED_DT: f32 = 1.0 / 60.0;

struct CameraController {
    yaw: f32,
    pitch: f32,
    speed: f32,
    sensitivity: f32,
    pressed_keys: HashSet<KeyCode>,
    cursor_locked: bool,
    rmb_held: bool,
}

impl CameraController {
    fn from_camera(camera: &Camera) -> Self {
        let (yaw, pitch) = camera.yaw_pitch();
        Self {
            yaw,
            pitch,
            speed: 5.5,
            sensitivity: 0.0025,
            pressed_keys: HashSet::new(),
            cursor_locked: false,
            rmb_held: false,
        }
    }

    fn is_pressed(&self, key: KeyCode) -> bool {
        self.pressed_keys.contains(&key)
    }

    fn apply_mouse_delta(&mut self, dx: f64, dy: f64, camera: &mut Camera) {
        if !self.cursor_locked && !self.rmb_held {
            return;
        }
        self.yaw -= dx as f32 * self.sensitivity;
        self.pitch -= dy as f32 * self.sensitivity;
        camera.set_yaw_pitch(self.yaw, self.pitch);
    }

    fn update_movement(&self, dt: f32, camera: &mut Camera) {
        let mut forward = camera.forward();
        forward.y = 0.0;
        let forward = forward.normalize_or_zero();

        let mut right = camera.right();
        right.y = 0.0;
        let right = right.normalize_or_zero();

        let mut move_dir = Vec3::ZERO;
        if self.is_pressed(KeyCode::W) || self.is_pressed(KeyCode::ArrowUp) {
            move_dir += forward;
        }
        if self.is_pressed(KeyCode::S) || self.is_pressed(KeyCode::ArrowDown) {
            move_dir -= forward;
        }
        if self.is_pressed(KeyCode::D) || self.is_pressed(KeyCode::ArrowRight) {
            move_dir += right;
        }
        if self.is_pressed(KeyCode::A) || self.is_pressed(KeyCode::ArrowLeft) {
            move_dir -= right;
        }
        if self.is_pressed(KeyCode::Space) || self.is_pressed(KeyCode::E) {
            move_dir += Vec3::Y;
        }
        if self.is_pressed(KeyCode::ControlLeft) || self.is_pressed(KeyCode::Q) {
            move_dir -= Vec3::Y;
        }

        if move_dir.length_squared() > 0.0 {
            let speed = if self.is_pressed(KeyCode::ShiftLeft) {
                self.speed * 2.4
            } else {
                self.speed
            };
            camera.position += move_dir.normalize() * speed * dt;
        }
    }
}

struct SceneApp {
    window_id: Option<WindowId>,
    renderer: Option<Renderer>,
    scene: Scene,
    camera: Camera,
    controller: CameraController,

    rotating_cube: Option<ObjectId>,
    red_cube: Option<ObjectId>,
    red_cube_body: Option<RigidBodyHandle>,

    start_time: Instant,
    last_frame: Instant,

    // Физика
    world: PhysicsWorld,
    physics_acc: f32,
}

impl Default for SceneApp {
    fn default() -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -9.81, 0.0);

        let camera = Camera::look_at(Vec3::new(0.0, 4.2, 10.0), Vec3::new(0.0, 1.5, 0.0), Vec3::Y);
        let controller = CameraController::from_camera(&camera);
        let now = Instant::now();

        Self {
            window_id: None,
            renderer: None,
            scene: Scene::new(),
            camera,
            controller,
            rotating_cube: None,
            red_cube: None,
            red_cube_body: None,
            start_time: now,
            last_frame: now,
            world,
            physics_acc: 0.0,
        }
    }
}

impl SceneApp {
    fn build_scene(&mut self, ocean_quality: OceanQuality) {
        let plane_raw = MeshRaw {
            positions: vec![
                [-10.0, 0.0, 10.0],
                [10.0, 0.0, 10.0],
                [10.0, 0.0, -10.0],
                [-10.0, 0.0, -10.0],
            ],
            normals: vec![
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let plane_mesh = match MeshData::raw(plane_raw) {
            Ok(data) => self.scene.create_mesh(data),
            Err(err) => {
                tracing::error!(%err, "failed to create ground plane");
                return;
            }
        };
        let cube_mesh = self.scene.create_mesh(MeshData::cube());

        let floor_tex = self.scene.create_texture(TextureData::checkerboard(
            256,
            256,
            32,
            [205, 208, 214, 255],
            [170, 175, 184, 255],
            TextureFormat::Rgba8Srgb,
        ));
        let floor_mat = self
            .scene
            .create_material(Material {
                base_color: [1.0, 1.0, 1.0, 1.0],
                metallic: 0.0,
                roughness: 0.85,
                uv_scale: [4.0, 4.0],
                albedo_texture: Some(floor_tex),
                ..Default::default()
            })
            .unwrap_or_else(|_| self.scene.default_material());

        let cube_a_mat = self
            .scene
            .create_material(Material {
                base_color: [0.85, 0.34, 0.24, 1.0],
                metallic: 0.0,
                roughness: 0.55,
                ..Default::default()
            })
            .unwrap_or_else(|_| self.scene.default_material());

        let cube_b_mat = self
            .scene
            .create_material(Material {
                base_color: [0.28, 0.54, 0.88, 1.0],
                metallic: 0.25,
                roughness: 0.35,
                ..Default::default()
            })
            .unwrap_or_else(|_| self.scene.default_material());

        let bulb_mat = self
            .scene
            .create_material(Material {
                base_color: [1.0, 0.78, 0.32, 1.0],
                metallic: 0.0,
                roughness: 0.2,
                emissive: [3.2, 1.8, 0.35],
                ..Default::default()
            })
            .unwrap_or_else(|_| self.scene.default_material());

        if let Ok(sky) = self.scene.create_object(cube_mesh) {
            let _ = self.scene.set_skybox(sky, true);
        }

        if let Some(cubemap) = load_skybox_cubemap() {
            self.scene.set_skybox_cubemap(Some(cubemap));
        }

        // Визуальный пол (20x20, верхняя поверхность на y = 0.0)
        if let Ok(ground) = self.scene.create_object(plane_mesh) {
            let _ = self.scene.set_object_material(ground, floor_mat);
        }
        // Физический коллайдер пола: half-extents (10, 0.1, 10), опущен на -0.1 -> верх ровно на y = 0.0
        self.world.insert_collider(
            ColliderBuilder::cuboid(10.0, 0.1, 10.0).translation(Vector::new(0.0, -0.1, 0.0)),
            None,
        );

        // Красный динамический куб (scale = 1.5 -> half-extents = 0.75)
        let red_pos = Vec3::new(-1.3, 6.0, -0.3);
        let red_scale = Vec3::splat(1.5);
        if let Ok(cube_a) = self.scene.create_object(cube_mesh) {
            let _ = self.scene.set_object_material(cube_a, cube_a_mat);
            let _ = self.scene.set_position(cube_a, red_pos);
            let _ = self.scene.set_scale(cube_a, red_scale);
            self.red_cube = Some(cube_a);

            let (body_handle, _) = self.world.insert(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(red_pos.x, red_pos.y, red_pos.z))
                    .rotation(Vector::new(0.25, 0.55, 0.15)),
                ColliderBuilder::cuboid(
                    red_scale.x * 0.5,
                    red_scale.y * 0.5,
                    red_scale.z * 0.5,
                )
                .restitution(0.7),
            );
            self.red_cube_body = Some(body_handle);
        }

        if let Ok(cube_b) = self.scene.create_object(cube_mesh) {
            let _ = self.scene.set_object_material(cube_b, cube_b_mat);
            let _ = self.scene.set_position(cube_b, Vec3::new(1.5, 0.5, 0.6));
            let _ = self.scene.set_scale(cube_b, Vec3::splat(1.0));
            self.rotating_cube = Some(cube_b);
        }

        let bulb_pos = Vec3::new(-1.6, 1.15, -2.2);
        if let Ok(bulb) = self.scene.create_object(cube_mesh) {
            let _ = self.scene.set_object_material(bulb, bulb_mat);
            let _ = self.scene.set_position(bulb, bulb_pos);
            let _ = self.scene.set_scale(bulb, Vec3::splat(0.95));
            let _ = self.scene.set_cast_shadows(bulb, false);
        }

        self.scene.set_ocean(Some(OceanSettings {
            water_level: -0.65,
            size: None,
            quality: ocean_quality,
            ..Default::default()
        }));

        self.scene.set_ambient([0.24, 0.30, 0.44], 0.30);
        self.scene.create_light(LightDesc::directional(
            Vec3::new(-0.65, -1.0, -0.5),
            [1.0, 0.96, 0.90],
            2.6,
        ));
        self.scene
            .create_light(LightDesc::point(bulb_pos, [1.0, 0.74, 0.28], 8.0, 12.0));
    }

    fn set_cursor_lock(&mut self, ctx: &AppContext<'_>, locked: bool) {
        if let Some(id) = self.window_id {
            if let Some(window) = ctx.window(id) {
                if let Err(err) = window.set_cursor_locked(locked) {
                    tracing::warn!(%err, "failed to change cursor lock");
                } else {
                    self.controller.cursor_locked = locked;
                }
            }
        }
    }
}

fn load_skybox_cubemap() -> Option<SkyBoxCubemap> {
    let dir = [
        "assets/skybox",
        "examples/scene-basic/assets/skybox",
        "examples/scene_basic/assets/skybox",
    ]
    .into_iter()
    .map(Path::new)
    .find(|p| p.join("right.jpg").exists());

    let Some(dir) = dir else {
        tracing::warn!("skybox images not found, using gradient sky");
        return None;
    };

    let read = |name: &str| std::fs::read(dir.join(name));
    let (Ok(r), Ok(l), Ok(t), Ok(b), Ok(f), Ok(bk)) = (
        read("right.jpg"),
        read("left.jpg"),
        read("top.jpg"),
        read("bottom.jpg"),
        read("front.jpg"),
        read("back.jpg"),
    ) else {
        tracing::warn!(?dir, "failed to read all 6 skybox jpg files");
        return None;
    };

    match SkyBoxCubemap::from_bytes(&r, &l, &t, &b, &f, &bk) {
        Ok(cube) => {
            tracing::info!(?dir, "loaded 6-face skybox cubemap");
            Some(cube)
        }
        Err(err) => {
            tracing::error!(%err, "invalid skybox cubemap");
            None
        }
    }
}

impl AppHandler for SceneApp {
    fn on_init(&mut self, ctx: &mut AppContext<'_>) {
        let config = WindowConfig {
            title: String::from(
                "lemma-gfx | Physics | 1: PBR/Phong | 2: Shadows | 3: MB | 4: SSAO | 5: Bloom | 6: Rays | 7: Ocean | 8: Half",
            ),
            width: 1280,
            height: 720,
            ..Default::default()
        };

        let window_id = match ctx.create_window(&config) {
            Ok(id) => id,
            Err(err) => {
                tracing::error!(%err, "failed to create window");
                ctx.exit();
                return;
            }
        };

        let Some(window) = ctx.window(window_id).cloned() else {
            ctx.exit();
            return;
        };

        match Renderer::new(window) {
            Ok(mut renderer) => {
                renderer.set_halfscreen(true);

                let light_mode = renderer.check_auto_light();
                renderer.set_light(light_mode);

                let _auto = renderer.check_auto_shadows();
                renderer.set_shadows(ShadowLevel::All);

                let ssao_ok = renderer.check_auto_ssao();
                renderer.set_ssao(ssao_ok);

                renderer.set_bloom(true);
                renderer.set_god_rays(true);

                let ocean_quality = renderer.check_auto_ocean();
                tracing::info!(?ocean_quality, "auto ocean quality selected");

                self.window_id = Some(window_id);
                self.renderer = Some(renderer);
                self.build_scene(ocean_quality);
            }
            Err(err) => {
                tracing::error!(%err, "failed to initialize renderer");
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
        if Some(window_id) != self.window_id {
            return;
        }

        match event {
            WindowEvent::Resized { width, height } => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(width, height);
                }
            }
            WindowEvent::Focused(false) => {
                self.controller.pressed_keys.clear();
                self.controller.rmb_held = false;
                self.set_cursor_lock(ctx, false);
            }
            WindowEvent::KeyboardInput { key, state, repeat } => match state {
                KeyState::Pressed => {
                    self.controller.pressed_keys.insert(key);
                    if !repeat {
                        match key {
                            KeyCode::Escape => self.set_cursor_lock(ctx, false),
                            KeyCode::Digit1 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = match renderer.light_model() {
                                        LightModel::Pbr => LightModel::Phong,
                                        LightModel::Phong => LightModel::Pbr,
                                    };
                                    renderer.set_light(next);
                                }
                            }
                            KeyCode::Digit2 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = match renderer.shadows() {
                                        ShadowLevel::None => ShadowLevel::DirectionalOnly,
                                        ShadowLevel::DirectionalOnly => ShadowLevel::All,
                                        ShadowLevel::All => ShadowLevel::None,
                                    };
                                    renderer.set_shadows(next);
                                }
                            }
                            KeyCode::Digit3 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = match renderer.motion_blur() {
                                        None => Some(1),
                                        Some(1) => Some(2),
                                        Some(_) => None,
                                    };
                                    renderer.set_motion_blur(next);
                                }
                            }
                            KeyCode::Digit4 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = !renderer.ssao_enabled();
                                    renderer.set_ssao(next);
                                }
                            }
                            KeyCode::Digit5 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = !renderer.bloom_enabled();
                                    renderer.set_bloom(next);
                                }
                            }
                            KeyCode::Digit6 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = !renderer.god_rays_enabled();
                                    renderer.set_god_rays(next);
                                }
                            }
                            KeyCode::Digit7 => {
                                if let Some(mut cfg) = self.scene.ocean() {
                                    cfg.quality = match cfg.quality {
                                        OceanQuality::Low => OceanQuality::Medium,
                                        OceanQuality::Medium => OceanQuality::Ultra,
                                        OceanQuality::Ultra => OceanQuality::Low,
                                    };
                                    tracing::info!(quality = ?cfg.quality, "switching ocean quality");
                                    self.scene.set_ocean(Some(cfg));
                                }
                            }
                            KeyCode::Digit8 => {
                                if let Some(renderer) = &mut self.renderer {
                                    let next = !renderer.halfscreen();
                                    renderer.set_halfscreen(next);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                KeyState::Released => {
                    self.controller.pressed_keys.remove(&key);
                }
            },
            WindowEvent::MouseButton { button, state } => match button {
                MouseButton::Left if state == KeyState::Pressed => {
                    self.set_cursor_lock(ctx, true);
                }
                MouseButton::Right => {
                    self.controller.rmb_held = state == KeyState::Pressed;
                }
                _ => {}
            },
            WindowEvent::CloseRequested => {
                ctx.exit();
            }
            WindowEvent::RedrawRequested => {
                if let Some(renderer) = &mut self.renderer {
                    if let Err(err) = renderer.render(&mut self.scene, &self.camera) {
                        tracing::error!(%err, "render error");
                    }
                }
            }
            _ => {}
        }
    }

    fn on_device_event(&mut self, _ctx: &mut AppContext<'_>, event: DeviceEvent) {
        let DeviceEvent::MouseMotion { dx, dy } = event;
        self.controller
            .apply_mouse_delta(dx, dy, &mut self.camera);
    }

    fn on_update(&mut self, _ctx: &mut AppContext<'_>) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame = now;

        self.controller.update_movement(dt, &mut self.camera);

        // Шаг физики с фиксированным dt = 1/60 сек
        self.physics_acc += dt;
        while self.physics_acc >= FIXED_DT {
            self.world.step();
            self.physics_acc -= FIXED_DT;
        }

        // Синхронизация красного куба Rapier -> lemma-core
        if let (Some(obj_id), Some(body_handle)) = (self.red_cube, self.red_cube_body) {
            let body = &self.world.bodies[body_handle];
            let t = body.translation();
            let r = body.rotation();
            let _ = self.scene.set_position(obj_id, Vec3::new(t.x, t.y, t.z));
            // Если твоя версия rapier3d на nalgebra вместо glam — замени r.x, r.y, r.z на r.i, r.j, r.k
            let _ = self.scene.set_rotation(obj_id, Quat::from_xyzw(r.x, r.y, r.z, r.w));
        }

        let t = (now - self.start_time).as_secs_f32();
        if let Some(cube) = self.rotating_cube {
            let _ = self.scene.set_rotation_euler(cube, t * 0.6, 0.0, 0.0);
        }
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    if let Err(err) = WindowLoop::run(SceneApp::default(), LoopMode::Poll) {
        tracing::error!(%err, "fatal error");
        std::process::exit(1);
    }
}
