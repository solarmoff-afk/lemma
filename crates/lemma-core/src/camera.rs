use glam::{EulerRot, Mat4, Quat, Vec3};

#[derive(Debug, Clone)]
pub struct Camera {
    pub position: Vec3,
    pub rotation: Quat,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.0, 6.0),
            rotation: Quat::IDENTITY,
            fov_y_radians: 60.0_f32.to_radians(),
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl Camera {
    pub fn look_at(position: Vec3, target: Vec3, up: Vec3) -> Self {
        let view = Mat4::look_at_rh(position, target, up);
        let (_, rotation, _) = view.inverse().to_scale_rotation_translation();
        Self {
            position,
            rotation,
            ..Default::default()
        }
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    pub fn yaw_pitch(&self) -> (f32, f32) {
        let (yaw, pitch, _) = self.rotation.to_euler(EulerRot::YXZ);
        (yaw, pitch)
    }

    pub fn set_yaw_pitch(&mut self, yaw: f32, pitch: f32) {
        const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2 - 0.01;
        let clamped_pitch = pitch.clamp(-MAX_PITCH, MAX_PITCH);
        self.rotation = Quat::from_euler(EulerRot::YXZ, yaw, clamped_pitch, 0.0);
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.position).inverse()
    }

    /// Матрица вида без переноса камеры (для SkyBox).
    pub fn skybox_view_matrix(&self) -> Mat4 {
        Mat4::from_quat(self.rotation).inverse()
    }

    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_radians, aspect.max(0.001), self.near, self.far)
    }
}
