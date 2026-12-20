//! The scene's local (point and spot) lights.

use engine_core::LocalLight;

use super::Scene;
use crate::error::SceneError;
use crate::handle::LightHandle;

impl Scene {
    /// Adds a point or spot light. Any number may be added; each frame
    /// shades with at most [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS) of
    /// them (see [`RenderStats::local_lights`](crate::RenderStats)). Lights
    /// with a non-finite field are ignored when rendering.
    pub fn add_light(&mut self, light: LocalLight) -> LightHandle {
        self.bump();
        let (index, generation) = self.lights.insert(light);
        LightHandle::from_raw_parts(index, generation)
    }

    /// The light.
    pub fn light(&self, handle: LightHandle) -> Option<&LocalLight> {
        self.lights.get(handle.index(), handle.generation())
    }

    /// Replaces a light. Returns whether it changed: an equal light leaves
    /// the scene revision alone.
    pub fn set_light(
        &mut self,
        handle: LightHandle,
        light: LocalLight,
    ) -> Result<bool, SceneError> {
        let slot = self
            .lights
            .get_mut(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        if *slot == light {
            return Ok(false);
        }
        *slot = light;
        self.bump();
        Ok(true)
    }

    /// Removes a light.
    pub fn remove_light(&mut self, handle: LightHandle) -> Result<(), SceneError> {
        self.lights
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump();
        Ok(())
    }

    /// Iterates over all local lights.
    pub fn lights(&self) -> impl Iterator<Item = (LightHandle, &LocalLight)> + '_ {
        self.lights
            .iter()
            .map(|(i, g, l)| (LightHandle::from_raw_parts(i, g), l))
    }

    /// Number of local lights.
    pub fn light_count(&self) -> usize {
        self.lights.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Color;
    use engine_core::glam::Vec3;

    #[test]
    fn lights_are_added_changed_and_removed() {
        let mut scene = Scene::new();
        let r0 = scene.revision();
        let light = LocalLight::point(Vec3::Y, Color::WHITE, 1.0);
        let h = scene.add_light(light);
        assert!(scene.revision() > r0);
        assert_eq!(scene.light(h), Some(&light));
        assert_eq!(scene.light_count(), 1);
        let r1 = scene.revision();
        assert_eq!(scene.set_light(h, light), Ok(false));
        assert_eq!(scene.revision(), r1);
        let brighter = LocalLight {
            intensity: 2.0,
            ..light
        };
        assert_eq!(scene.set_light(h, brighter), Ok(true));
        assert_eq!(scene.revision(), r1 + 1);
        assert_eq!(scene.lights().map(|(h, _)| h).collect::<Vec<_>>(), vec![h]);
        scene.remove_light(h).unwrap();
        assert_eq!(scene.light(h), None);
        assert_eq!(scene.remove_light(h), Err(SceneError::StaleHandle));
        assert_eq!(scene.set_light(h, light), Err(SceneError::StaleHandle));
        assert_eq!(scene.light_count(), 0);
    }
}
