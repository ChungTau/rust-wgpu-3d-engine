//! Shadows of point and spot lights.
//!
//! Each shadowed light of the frame gets layers of one depth-texture array:
//! a spot light up to 60° from its axis gets one perspective layer around
//! its cone; a point light, or a wider spot, gets six layers facing +X, −X,
//! +Y, −Y, +Z and −Z (a cube map without cube-array support). The faces
//! are rendered slightly wider than 90°, so the 3×3 filter of the prelude's
//! `local_light_shadow` never reads past an edge.

use engine_core::glam::camera::rh::proj::directx as rh_zo;
use engine_core::glam::camera::rh::view::look_to_mat4;
use engine_core::glam::{Mat4, Vec3};
use engine_core::{Frustum, LocalLight};

use super::shadow_reuse::{Assignment, FrameStamp};
use super::shadows::{ShadowMap, collect_casters, map_size};
use crate::scene::Scene;
use crate::uniforms::{LocalShadowGlobals, MAX_LOCAL_LIGHTS, MAX_LOCAL_SHADOW_LAYERS};

/// Spot lights up to this half-angle get one layer; wider ones six.
const SINGLE_LAYER_MAX_ANGLE: f32 = std::f32::consts::FRAC_PI_3;

/// Far plane of lights without a range.
const UNBOUNDED_FAR: f32 = 1000.0;

/// Near plane of every layer (clamped to a hundredth of the far plane).
const NEAR: f32 = 0.05;

/// Directions of the six cube faces, in layer order, with their up vectors.
const FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

/// The frame's local shadow layers.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LocalShadowPlan {
    pub globals: LocalShadowGlobals,
    layers: usize,
    size: u32,
    /// Lights that got layers.
    pub lights: u32,
}

impl LocalShadowPlan {
    pub(super) fn size(&self) -> u32 {
        self.size
    }

    fn assignments(
        &self,
        selection: &super::lights::Selection,
        scene: &Scene,
    ) -> [Option<Assignment>; MAX_LOCAL_SHADOW_LAYERS] {
        let mut assignments = [None; MAX_LOCAL_SHADOW_LAYERS];
        for (index, start, faces) in self.layer_ranges() {
            if let Some(slot) = selection.selected_slot(index)
                && let Some(generation) = scene.lights.live_generation(slot)
            {
                for (face, assignment) in assignments[start..start + faces].iter_mut().enumerate() {
                    *assignment = Some(Assignment::Local {
                        slot,
                        generation,
                        face: face as u8,
                        faces: faces as u8,
                    });
                }
            }
        }
        assignments
    }

    fn layer_ranges(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.globals
            .lights
            .iter()
            .enumerate()
            .filter_map(|(index, light)| {
                (light[0] >= 0.0).then_some((
                    index,
                    light[0] as usize,
                    if light[1] == 1.0 { 6 } else { 1 },
                ))
            })
    }

    /// Clip-from-world of each layer in use.
    pub(super) fn view_proj(&self) -> &[Mat4] {
        &self.globals.view_proj[..self.layers]
    }
}

/// The field of view that makes a 3×3 filter stay inside a layer of `size`
/// texels whose useful part spans `half_angle` from its axis: the useful
/// part is padded by two texels on each side.
fn padded_fov(half_angle: f32, size: u32) -> f32 {
    let size = size as f32;
    let pad = size / (size - 4.0).max(1.0);
    2.0 * (half_angle.tan() * pad).atan()
}

fn up_for(direction: Vec3) -> Vec3 {
    if direction.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    }
}

/// Assigns layers to the shadowed lights of `lights` (the frame's selection,
/// nearest first) in order, while they fit in [`MAX_LOCAL_SHADOW_LAYERS`];
/// a light whose layers no longer fit stays unshadowed. `None` when no
/// light gets a layer.
pub(super) fn plan(
    lights: &[LocalLight],
    size: u32,
    depth_bias: f32,
    normal_bias: f32,
) -> Option<LocalShadowPlan> {
    let mut globals = LocalShadowGlobals {
        lights: [[-1.0, 0.0, 0.0, 0.0]; MAX_LOCAL_LIGHTS],
        view_proj: [Mat4::IDENTITY; MAX_LOCAL_SHADOW_LAYERS],
        params: [0.0; 4],
    };
    let mut used_layers = 0;
    let mut shadowed = 0;
    for (i, light) in lights.iter().take(MAX_LOCAL_LIGHTS).enumerate() {
        if !light.shadows || !light.is_finite() {
            continue;
        }
        let far = if light.range > 0.0 {
            light.range
        } else {
            UNBOUNDED_FAR
        };
        let near = NEAR.min(far * 0.01);
        let single = light
            .spot
            .filter(|cone| cone.outer_angle <= SINGLE_LAYER_MAX_ANGLE);
        let (layers, fov) = match single {
            Some(cone) => (1, padded_fov(cone.outer_angle, size)),
            None => (6, padded_fov(std::f32::consts::FRAC_PI_4, size)),
        };
        if used_layers + layers > MAX_LOCAL_SHADOW_LAYERS {
            continue;
        }
        let projection = rh_zo::perspective(fov, 1.0, near, far);
        globals.lights[i] = [
            used_layers as f32,
            if layers == 6 { 1.0 } else { 0.0 },
            2.0 * (fov * 0.5).tan() / size as f32,
            0.0,
        ];
        match single {
            Some(cone) => {
                let view = look_to_mat4(light.position, cone.direction, up_for(cone.direction));
                globals.view_proj[used_layers] = projection * view;
            }
            None => {
                for (matrix, (direction, up)) in globals.view_proj
                    [used_layers..used_layers + layers]
                    .iter_mut()
                    .zip(FACES)
                {
                    *matrix = projection * look_to_mat4(light.position, direction, up);
                }
            }
        }
        used_layers += layers;
        shadowed += 1;
    }
    if used_layers == 0 {
        return None;
    }
    globals.params = [
        1.0 / size as f32,
        depth_bias,
        normal_bias,
        used_layers as f32,
    ];
    Some(LocalShadowPlan {
        globals,
        layers: used_layers,
        size,
        lights: shadowed,
    })
}

impl super::Renderer {
    /// Prepares a shadow map for the frame's nearest local lights.
    /// Plans the layers, (re)creates the map, collects the casters into
    /// `local_shadow_draws` (each node once, with the layers it casts into)
    /// and plans the map's draw calls. `None` (and no local shadows)
    /// when the map size is 0 or no light casts.
    pub(super) fn prepare_local_shadows(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        cut: Option<&crate::streaming::geometry::ResidentCut>,
        reuse: Option<FrameStamp>,
        stats: &mut super::RenderStats,
    ) -> Result<Option<LocalShadowPlan>, crate::RenderError> {
        self.local_shadow_draws.clear();
        let requested = self.settings.local_shadow_map_size;
        if requested == 0 {
            self.local_shadow_map = None;
            return Ok(None);
        }
        let limits = device.limits();
        let size = map_size(requested, &limits);
        let settings = scene.shadows();
        let Some(plan) = plan(
            &self.light_selection.lights,
            size,
            settings.depth_bias,
            settings.normal_bias,
        ) else {
            return Ok(None);
        };
        let Some(core) = self.core.as_ref() else {
            return Ok(None);
        };
        // Whole powers of two, so the map is not re-created for every change
        // in the number of layers.
        let layers = plan
            .layers
            .next_power_of_two()
            .min(MAX_LOCAL_SHADOW_LAYERS)
            .min(limits.max_texture_array_layers as usize);
        if plan.layers > layers {
            return Ok(None);
        }
        if self
            .local_shadow_map
            .as_ref()
            .is_none_or(|m| !m.is(size, layers))
        {
            self.next_group3_id += 1;
            self.local_shadow_map = Some(ShadowMap::new(
                device,
                size,
                layers as u32,
                self.next_group3_id,
            ));
        }
        let Some(map) = self.local_shadow_map.as_mut() else {
            return Ok(None);
        };
        let assignments = reuse
            .map(|_| plan.assignments(&self.light_selection, scene))
            .unwrap_or_default();
        map.begin_reuse(reuse, plan.view_proj().iter().copied(), assignments);
        self.local_shadow_frusta.clear();
        self.local_shadow_frusta
            .extend(plan.view_proj().iter().map(Frustum::from_view_projection));
        stats.local_shadow_casters = collect_casters(
            device,
            scene,
            &self.mirrors,
            &self.pipelines,
            core,
            &self.lod_levels,
            cut,
            map,
            &self.local_shadow_frusta,
            &mut self.local_shadow_draws,
        )?;
        let reused = map.reused_layers();
        stats.local_shadow_lights = if reused == 0 {
            plan.lights
        } else {
            plan.layer_ranges()
                .filter(|&(_, start, faces)| {
                    let mask = ((1 << faces) - 1) << start;
                    mask & !reused != 0
                })
                .count() as u32
        };
        stats.local_shadow_layers = plan.layers as u32 - reused.count_ones();
        Ok(Some(plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Color;

    fn point(x: f32) -> LocalLight {
        LocalLight::point(Vec3::new(x, 0.0, 0.0), Color::WHITE, 1.0).with_shadows(true)
    }

    fn spot(outer: f32) -> LocalLight {
        LocalLight::spot(Vec3::ZERO, Vec3::NEG_Y, Color::WHITE, 1.0, 0.0, outer).with_shadows(true)
    }

    #[test]
    fn only_shadowed_lights_get_layers_in_order_while_they_fit() {
        assert!(plan(&[point(0.0).with_shadows(false)], 512, 1.0, 1.0).is_none());
        // 6 + 1 + 6 = 13; the third point no longer fits, the last spot does.
        let lights = [
            point(0.0),
            spot(0.5),
            point(1.0).with_shadows(false),
            point(2.0),
            point(3.0),
            spot(0.3),
        ];
        let p = plan(&lights, 512, 1.0, 1.5).expect("plan");
        let first: Vec<f32> = p.globals.lights[..6].iter().map(|l| l[0]).collect();
        assert_eq!(first, [0.0, 6.0, -1.0, 7.0, -1.0, 13.0]);
        let cube: Vec<f32> = p.globals.lights[..6].iter().map(|l| l[1]).collect();
        assert_eq!(cube, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(p.view_proj().len(), 14);
        assert_eq!(p.lights, 4);
        assert_eq!(p.globals.params, [1.0 / 512.0, 1.0, 1.5, 14.0]);
        assert!(p.globals.lights[6..].iter().all(|l| l[0] == -1.0));
    }

    #[test]
    fn only_the_nearest_sixteen_selected_lights_can_cast() {
        use crate::handle::Slots;
        use crate::uniforms::MAX_TILED_LIGHTS;

        let mut lights = Slots::default();
        for i in (0..4096).rev() {
            let light = if [0, 15, 16, 4080, 4095].contains(&i) {
                let mut light = spot(0.5);
                light.position.x = i as f32;
                light
            } else {
                point(i as f32).with_shadows(false)
            };
            lights.insert(light);
        }
        let mut selection = super::super::lights::Selection::default();
        for camera in [Vec3::ZERO, Vec3::X * 4095.0] {
            selection.select(&lights, None, camera, MAX_TILED_LIGHTS);
            let plan = plan(&selection.lights, 64, 1.0, 1.0).expect("shadow plan");
            assert_eq!(plan.lights, 2);
            assert_eq!(plan.view_proj().len(), 2);
            assert_eq!(plan.globals.lights[0][0], 0.0);
            assert!(
                plan.globals.lights[1..15]
                    .iter()
                    .all(|light| light[0] == -1.0)
            );
            assert_eq!(plan.globals.lights[15][0], 1.0);
        }
    }

    #[test]
    fn the_budget_can_be_filled_exactly() {
        let lights = [
            point(0.0),
            point(1.0),
            spot(0.5),
            spot(0.5),
            spot(0.5),
            spot(0.5),
        ];
        let p = plan(&lights, 64, 1.0, 1.0).expect("plan");
        assert_eq!(p.view_proj().len(), MAX_LOCAL_SHADOW_LAYERS);
        assert_eq!(p.lights, 6);
        assert_eq!(p.globals.lights[5][0], 15.0);
    }

    #[test]
    fn wide_spots_use_six_faces() {
        let p = plan(&[spot(1.2)], 256, 1.0, 1.0).expect("plan");
        assert_eq!(p.view_proj().len(), 6);
        assert_eq!(p.globals.lights[0][1], 1.0);
    }

    #[test]
    fn every_direction_lands_inside_its_face_with_room_for_the_filter() {
        let size = 64;
        let light = point(0.0).with_range(10.0);
        let p = plan(&[light], size, 1.0, 1.0).expect("plan");
        // Two texels of margin in NDC.
        let margin = 1.0 - 2.0 * 2.0 / size as f32;
        for i in 0..2000 {
            // A spread of directions, including the cube's edges and corners.
            let t = i as f32 * 0.618_034;
            let d = Vec3::new(t.sin() * 3.0, (t * 1.7).cos() * 2.0, (t * 2.3).sin()).normalize();
            for d in [
                d,
                Vec3::new(1.0, 1.0, 1.0).normalize(),
                Vec3::new(1.0, -1.0, 0.0).normalize(),
            ] {
                let a = d.abs();
                let face = if a.x >= a.y && a.x >= a.z {
                    if d.x > 0.0 { 0 } else { 1 }
                } else if a.y >= a.z {
                    if d.y > 0.0 { 2 } else { 3 }
                } else if d.z > 0.0 {
                    4
                } else {
                    5
                };
                let c = p.view_proj()[face].project_point3(light.position + d * 5.0);
                assert!(
                    c.x.abs() <= margin + 1e-4 && c.y.abs() <= margin + 1e-4,
                    "{d}: face {face}, {c}"
                );
                assert!((0.0..=1.0).contains(&c.z), "{d}: {c}");
            }
        }
    }

    #[test]
    fn a_spot_layer_covers_its_cone() {
        let size = 128;
        let outer = 0.6;
        let light = spot(outer).with_range(20.0);
        let p = plan(&[light], size, 1.0, 1.0).expect("plan");
        let margin = 1.0 - 2.0 * 2.0 / size as f32;
        // Points on the cone's edge, all around.
        for k in 0..36 {
            let a = k as f32 * std::f32::consts::TAU / 36.0;
            let d = Vec3::new(outer.sin() * a.cos(), -outer.cos(), outer.sin() * a.sin());
            let c = p.view_proj()[0].project_point3(d * 3.0);
            assert!(
                c.x.abs() <= margin + 1e-4 && c.y.abs() <= margin + 1e-4,
                "{c}"
            );
        }
        // The texel size at distance 1 matches the padded field of view.
        let fov = padded_fov(outer, size);
        assert!((p.globals.lights[0][2] - 2.0 * (fov / 2.0).tan() / size as f32).abs() < 1e-6);
    }
}
