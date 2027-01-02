use glam::Vec3;

use crate::error::CoreError;
use crate::light::{LightDesc, LightId};

use super::Scene;

impl Scene {
    pub fn set_ambient(&mut self, color: [f32; 3], intensity: f32) {
        self.ambient_color = color;
        self.ambient_intensity = intensity.max(0.0);
    }

    pub fn create_light(&mut self, desc: LightDesc) -> LightId {
        let dir = desc.direction.normalize_or_zero();
        let dir = if dir.length_squared() < 1e-6 {
            Vec3::NEG_Y
        } else {
            dir
        };
        let inner_cos = desc.inner_cone_radians.cos();
        let outer_cos = desc.outer_cone_radians.max(desc.inner_cone_radians).cos();

        if let Some(slot) = self.free_light_slots.pop() {
            let idx = slot as usize;
            self.light_alive[idx] = true;
            self.light_kinds[idx] = desc.kind;
            self.light_positions[idx] = desc.position;
            self.light_directions[idx] = dir;
            self.light_colors[idx] = desc.color;
            self.light_intensities[idx] = desc.intensity.max(0.0);
            self.light_ranges[idx] = desc.range.max(0.0);
            self.light_inner_cos[idx] = inner_cos;
            self.light_outer_cos[idx] = outer_cos;
            self.light_enabled[idx] = desc.enabled;
            LightId {
                index: slot,
                generation: self.light_generations[idx],
            }
        } else {
            let index = self.light_alive.len() as u32;
            self.light_generations.push(0);
            self.light_alive.push(true);
            self.light_kinds.push(desc.kind);
            self.light_positions.push(desc.position);
            self.light_directions.push(dir);
            self.light_colors.push(desc.color);
            self.light_intensities.push(desc.intensity.max(0.0));
            self.light_ranges.push(desc.range.max(0.0));
            self.light_inner_cos.push(inner_cos);
            self.light_outer_cos.push(outer_cos);
            self.light_enabled.push(desc.enabled);
            LightId {
                index,
                generation: 0,
            }
        }
    }

    pub fn destroy_light(&mut self, id: LightId) -> Result<(), CoreError> {
        self.validate_light(id)?;
        let idx = id.index();
        self.light_alive[idx] = false;
        self.light_generations[idx] = self.light_generations[idx].wrapping_add(1);
        self.free_light_slots.push(id.index);
        Ok(())
    }

    pub fn set_light_position(&mut self, id: LightId, position: Vec3) -> Result<(), CoreError> {
        self.validate_light(id)?;
        self.light_positions[id.index()] = position;
        Ok(())
    }

    pub fn set_light_direction(&mut self, id: LightId, direction: Vec3) -> Result<(), CoreError> {
        self.validate_light(id)?;
        let dir = direction.normalize_or_zero();
        if dir.length_squared() > 1e-6 {
            self.light_directions[id.index()] = dir;
        }
        Ok(())
    }

    pub fn set_light_color(&mut self, id: LightId, color: [f32; 3]) -> Result<(), CoreError> {
        self.validate_light(id)?;
        self.light_colors[id.index()] = color;
        Ok(())
    }

    pub fn set_light_intensity(&mut self, id: LightId, intensity: f32) -> Result<(), CoreError> {
        self.validate_light(id)?;
        self.light_intensities[id.index()] = intensity.max(0.0);
        Ok(())
    }

    pub fn set_light_range(&mut self, id: LightId, range: f32) -> Result<(), CoreError> {
        self.validate_light(id)?;
        self.light_ranges[id.index()] = range.max(0.0);
        Ok(())
    }

    pub fn set_light_enabled(&mut self, id: LightId, enabled: bool) -> Result<(), CoreError> {
        self.validate_light(id)?;
        self.light_enabled[id.index()] = enabled;
        Ok(())
    }

    pub fn light_count(&self) -> usize {
        self.light_alive.iter().filter(|&&alive| alive).count()
    }

    pub fn is_light_alive(&self, id: LightId) -> bool {
        let idx = id.index();
        idx < self.light_alive.len()
            && self.light_alive[idx]
            && self.light_generations[idx] == id.generation
    }

    fn validate_light(&self, id: LightId) -> Result<(), CoreError> {
        if self.is_light_alive(id) {
            Ok(())
        } else {
            Err(CoreError::InvalidLightHandle)
        }
    }
}
