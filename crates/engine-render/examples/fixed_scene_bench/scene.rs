//! Fixed geometry, light placement and two-state edits driven by frame ordinal.

use engine_core::{
    AmbientLight, Camera, DirectionalLight, Indices, LocalLight, MeshData, StandardVertex,
    primitives,
};
use engine_render::ShadowSettings;
use engine_render::prelude::*;

use crate::{
    BenchResult, Config, OcclusionBatches, OcclusionVisibility, SceneKind, ShadowReceiver,
};

pub(crate) struct Workload {
    pub(crate) scene: Scene,
    config: Config,
    nodes: Vec<(NodeHandle, Mat4, Mat4)>,
    materials: Vec<MaterialSlot>,
    staggered_colors: Vec<bool>,
    reveal_mesh: Option<MeshHandle>,
    instance_node: Option<NodeHandle>,
    cameras: [Camera; 2],
}

struct MaterialSlot {
    handle: MaterialHandle,
    node: Option<NodeHandle>,
    colors: [Color; 2],
}

impl Workload {
    pub(crate) fn new(config: Config) -> BenchResult<Self> {
        let mut scene = Scene::new();
        let height = 10.0 * (config.height as f32 / config.width as f32).max(1.0);
        let camera = if config.perspective_lights {
            // Match the orthographic camera's height at the receiver plane.
            Camera::perspective(2.0 * (height / 24.0).atan(), 0.1, 64.0)
        } else {
            Camera::orthographic(height, 0.1, 64.0)
        };
        let cameras = [
            camera.looking_at(Vec3::new(-0.45, 0.0, 12.0), Vec3::ZERO, Vec3::Y),
            camera.looking_at(Vec3::new(0.45, 0.0, 12.0), Vec3::ZERO, Vec3::Y),
        ];
        scene.set_camera(cameras[0]);
        scene.set_clear_color(Color::rgb(0.025, 0.05, 0.075));
        scene.set_directional(DirectionalLight::new(
            Vec3::new(0.6, -0.7, -1.0),
            Color::WHITE,
            0.6,
        ));
        scene.set_ambient(AmbientLight::new(Color::WHITE, 0.18));
        scene.set_shadows(ShadowSettings {
            distance: 28.0,
            ..ShadowSettings::default()
        });

        let mut workload = Self {
            scene,
            config,
            nodes: Vec::new(),
            materials: Vec::new(),
            staggered_colors: if config.staggered {
                vec![false; config.count as usize]
            } else {
                Vec::new()
            },
            reveal_mesh: None,
            instance_node: None,
            cameras,
        };
        match config.scene {
            SceneKind::Empty => {}
            SceneKind::Occlusion if config.occlusion_layout().is_some() => {
                let (visibility, batches) = config.occlusion_layout().unwrap();
                workload.occlusion_grid(visibility, batches)?;
            }
            SceneKind::Nodes | SceneKind::Materials | SceneKind::Batches | SceneKind::Occlusion => {
                workload.grid()?;
            }
            SceneKind::Instances => workload.instanced_grid()?,
            SceneKind::Shadows if config.shadow_receiver.is_some() => {
                workload.shadow_stress(config.shadow_receiver.unwrap())?;
            }
            SceneKind::Lights | SceneKind::Shadows => workload.lit_geometry()?,
        }
        Ok(workload)
    }

    fn grid(&mut self) -> BenchResult<()> {
        let visible = self.config.visible_count();
        let layout = if self.config.reveal {
            self.config.count
        } else {
            visible
        };
        let (columns, pitch) = grid_layout(layout.max(1));
        let mesh = self
            .scene
            .add_mesh(primitives::quad(Vec2::splat(pitch * 0.72)))?;
        if self.config.reveal {
            self.reveal_mesh = Some(mesh);
        }
        let shared = match self.config.scene {
            SceneKind::Nodes | SceneKind::Occlusion => Some(
                self.scene
                    .add_material(Material::unlit(Color::rgb(0.75, 0.28, 0.15)))?,
            ),
            _ => None,
        };

        for index in 0..self.config.count {
            let color = grid_color(index, false);
            let material = match shared {
                Some(material) => material,
                None => self.scene.add_material(Material::unlit(color))?,
            };
            let mut position = grid_position(index, columns, pitch);
            let node = match self.config.scene {
                SceneKind::Materials if index >= visible => None,
                _ => {
                    if index >= visible {
                        // Outside either camera's frustum even at the widest accepted aspect.
                        position.x += 1_000_000.0;
                    }
                    let transform = if self.config.reveal && index == 0 {
                        // Anchor one edited slot in the image even on a subpixel grid.
                        Mat4::from_translation(position + Vec3::new(0.0, 0.0, 0.25))
                            * Mat4::from_scale(Vec3::new(3.0, 3.0, 1.0))
                    } else {
                        Mat4::from_translation(position)
                    };
                    Some(
                        self.scene
                            .add_node(Node::new(mesh, material).with_transform(transform)),
                    )
                }
            };
            if self.config.scene == SceneKind::Materials {
                self.materials.push(MaterialSlot {
                    handle: material,
                    node,
                    colors: [color, grid_color(index, true)],
                });
            }
            if self.config.scene != SceneKind::Nodes {
                continue;
            }
            let before = Mat4::from_translation(position);
            // The 100×100 grid is subpixel at 96×96. Scale moved quads as well
            // as translating them so sparse edits reach the sampled image.
            let after = Mat4::from_translation(position + Vec3::new(pitch * 0.35, 0.0, 0.0))
                * Mat4::from_scale(Vec3::new(2.2, 2.2, 1.0));
            self.nodes
                .push((node.expect("all grid nodes are present"), before, after));
        }

        if self.config.scene == SceneKind::Occlusion {
            let occluder = self.scene.add_mesh(primitives::quad(Vec2::splat(7.0)))?;
            let material = self
                .scene
                .add_material(Material::unlit(Color::rgb(0.14, 0.20, 0.34)))?;
            self.scene.add_node(
                Node::new(occluder, material)
                    .with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0))),
            );
        }
        Ok(())
    }

    fn instanced_grid(&mut self) -> BenchResult<()> {
        let (columns, pitch) = grid_layout(self.config.count);
        let mesh = self
            .scene
            .add_mesh(primitives::quad(Vec2::splat(pitch * 0.72)))?;
        let material = self.scene.add_material(Material::unlit(Color::WHITE))?;
        let instances = (0..self.config.count)
            .map(|index| {
                let mut position = grid_position(index, columns, pitch);
                let mut transform = Mat4::from_translation(position);
                if index == 0 {
                    // Make the first edited instance cover a pixel even when the grid
                    // is subpixel at the default target size.
                    position.z += 0.25;
                    transform = Mat4::from_translation(position)
                        * Mat4::from_scale(Vec3::new(3.0, 3.0, 1.0));
                }
                InstanceTransform::new(transform).with_tint(grid_color(index, false))
            })
            .collect();
        self.instance_node = Some(
            self.scene
                .add_node(Node::new(mesh, material).with_instances(instances)),
        );
        Ok(())
    }

    fn occlusion_grid(
        &mut self,
        visibility: OcclusionVisibility,
        batches: OcclusionBatches,
    ) -> BenchResult<()> {
        let count = self.config.count;
        let (columns, pitch) = grid_layout(count);
        let mesh = self
            .scene
            .add_mesh(primitives::quad(Vec2::splat(pitch * 0.72)))?;
        let batch_size = batches.batch_size(count);
        let heavily_hidden = visibility == OcclusionVisibility::HeavilyHidden;
        for first in (0..count).step_by(batch_size as usize) {
            // Distinct materials keep adjacent batches separate even after
            // opaque draw sorting. Their identical parameters keep pixels fixed.
            let material = self
                .scene
                .add_material(Material::unlit(Color::rgb(0.75, 0.28, 0.15)))?;
            let instances = (first..(first + batch_size).min(count))
                .map(|index| {
                    let mut position = grid_position(index, columns, pitch);
                    if heavily_hidden && index % 20 == 0 {
                        position.z = 3.5;
                    }
                    InstanceTransform::new(Mat4::from_translation(position))
                })
                .collect();
            self.scene
                .add_node(Node::new(mesh, material).with_instances(instances));
        }
        let wall = self
            .scene
            .add_mesh(primitives::quad(Vec2::splat(if heavily_hidden {
                9.5
            } else {
                1.5
            })))?;
        let material = self
            .scene
            .add_material(Material::unlit(Color::rgb(0.14, 0.20, 0.34)))?;
        self.scene.add_node(
            Node::new(wall, material)
                .with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0))),
        );
        Ok(())
    }

    fn shadow_stress(&mut self, receiver: ShadowReceiver) -> BenchResult<()> {
        let mesh = self.scene.add_mesh(shadow_receiver_mesh(receiver)?)?;
        let cube = self.scene.add_mesh(primitives::cube(0.55))?;
        let new_material = if self.config.pbr {
            Material::pbr
        } else {
            Material::lit
        };
        let surface = self
            .scene
            .add_material(new_material(Color::rgb(0.52, 0.43, 0.31)))?;
        let objects = self
            .scene
            .add_material(new_material(Color::rgb(0.24, 0.45, 0.65)))?;
        self.scene
            .add_node(Node::new(mesh, surface).with_cast_shadows(false));
        for x in [-2.0, 2.0] {
            for y in [-2.0, 2.0] {
                let transform = Mat4::from_translation(Vec3::new(x, y, 1.6));
                self.scene
                    .add_node(Node::new(cube, objects).with_transform(transform));
            }
        }
        for index in 0..self.config.count {
            // The full receiver sits within the bright inner cone of each
            // spot and inside its shadow projection, including its corners.
            let x = (index % 4) as f32 * 0.4 - 0.6;
            let y = (index / 4) as f32 * 0.4 - 0.6;
            let position = Vec3::new(x, y, 8.0);
            let color = Color::rgb(0.78, 0.65, 0.52);
            let light = LocalLight::spot(position, Vec3::NEG_Z, color, 14.0, 0.8, 0.9)
                .with_shadows(self.config.local_shadows);
            self.scene.add_light(light.with_range(16.0));
        }
        Ok(())
    }

    fn lit_geometry(&mut self) -> BenchResult<()> {
        let receiver = self.scene.add_mesh(primitives::quad(Vec2::splat(8.0)))?;
        let cube = self.scene.add_mesh(primitives::cube(0.40))?;
        let new_material = if self.config.pbr {
            Material::pbr
        } else {
            Material::lit
        };
        let surface = self
            .scene
            .add_material(new_material(Color::rgb(0.52, 0.43, 0.31)))?;
        let objects = self
            .scene
            .add_material(new_material(Color::rgb(0.24, 0.45, 0.65)))?;
        self.scene
            .add_node(Node::new(receiver, surface).with_cast_shadows(false));
        for row in 0..10 {
            for column in 0..10 {
                let angle = ((row + column) % 3) as f32 * 0.55;
                let center = Vec3::new(column as f32 * 0.72 - 3.24, row as f32 * 0.72 - 3.24, 0.3);
                let transform = Mat4::from_translation(center) * Mat4::from_rotation_y(angle);
                self.scene
                    .add_node(Node::new(cube, objects).with_transform(transform));
            }
        }
        for index in 0..self.config.count {
            // Odd multiplier permutes the 64×64 lattice. Prefixes spread over the
            // receiver, and the two camera positions exercise different distance orders.
            let cell = (index * 1543) % 4096;
            let x = (cell % 64) as f32 * 0.112 - 3.528;
            let y = (cell / 64) as f32 * 0.112 - 3.528;
            let z = 0.60 + (index % 5) as f32 * 0.066;
            let position = Vec3::new(x, y, z);
            let tint = Color::rgb(0.72, 0.45 + (index % 3) as f32 * 0.15, 0.62);
            let light = if self.config.local_shadows && index % 5 == 0 {
                LocalLight::spot(position, Vec3::NEG_Z, tint, 0.11, 0.48, 0.72).with_shadows(true)
            } else {
                LocalLight::point(position, tint, 0.11)
            };
            let range = if self.config.wide_lights { 4.0 } else { 1.18 };
            self.scene.add_light(light.with_range(range));
        }
        Ok(())
    }

    pub(crate) fn edit(&mut self, frame: u32) -> BenchResult<()> {
        let changed = (frame & 1) == 0;
        if self.config.moving_camera && !self.scene.set_camera(self.cameras[usize::from(changed)]) {
            return Err("camera replay unexpectedly left the pose unchanged".into());
        }
        if self.config.reveal && frame < self.config.warmup {
            if frame >= self.config.warmup - 2 {
                // Both seeds differ from each other and from the bootstrap colour.
                // A stale uniform on the first reveal cannot match the latest seed.
                let blue = if frame == self.config.warmup - 2 {
                    0.51
                } else {
                    0.82
                };
                for material in &self.materials {
                    let [red, green, _, _] = material.colors[0].to_array();
                    set_color(
                        &mut self.scene,
                        material.handle,
                        Color::rgb(red, green, blue),
                    )?;
                }
            }
            return Ok(());
        }
        let dirty = self.config.edits_per_frame();
        if dirty == 0 {
            return Ok(());
        }
        if self.config.staggered {
            for slot in staggered_slots(self.config, frame) {
                let material = &self.materials[slot];
                let changed = &mut self.staggered_colors[slot];
                *changed = !*changed;
                set_color(
                    &mut self.scene,
                    material.handle,
                    material.colors[usize::from(*changed)],
                )?;
            }
            return Ok(());
        }
        let range = self.config.edited_range();
        // With explicit visibility, span both the drawn and undrawn populations
        // for sparse edits of at least two slots. Keep the original replay layout
        // for the legacy workloads.
        let include_last = self.config.churn.is_none()
            && self.config.visible.is_some()
            && self.config.visible_count() < self.config.count
            && dirty > 1;
        let end = range.end - range.start - u32::from(include_last);
        let steps = dirty - u32::from(include_last);
        let slots = (0..dirty).map(|index| {
            (u64::from(range.start) + u64::from(index) * u64::from(end) / u64::from(steps)) as usize
        });
        match self.config.scene {
            SceneKind::Nodes => {
                for slot in slots {
                    let (handle, before, after) = self.nodes[slot];
                    if !self
                        .scene
                        .set_node_transform(handle, if changed { after } else { before })?
                    {
                        return Err("node edit unexpectedly left the transform unchanged".into());
                    }
                }
            }
            SceneKind::Materials if self.config.churn.is_some() => {
                for slot in slots {
                    let material = &mut self.materials[slot];
                    self.scene.remove_material(material.handle)?;
                    material.handle = self
                        .scene
                        .add_material(Material::unlit(material.colors[usize::from(changed)]))?;
                    if let Some(node) = material.node {
                        self.scene.set_node_material(node, material.handle)?;
                    }
                }
            }
            SceneKind::Materials => {
                for slot in slots {
                    let material = &self.materials[slot];
                    set_color(
                        &mut self.scene,
                        material.handle,
                        material.colors[usize::from(changed)],
                    )?;
                }
            }
            SceneKind::Instances => {
                let instances = self
                    .instance_node
                    .and_then(|handle| self.scene.node_mut(handle))
                    .and_then(|node| node.instances.as_mut())
                    .ok_or("instanced grid node missing instances")?;
                for slot in slots {
                    let tint = grid_color(slot as u32, changed);
                    if instances[slot].tint == tint {
                        return Err("instance edit unexpectedly left the tint unchanged".into());
                    }
                    instances[slot].tint = tint;
                }
            }
            _ => {
                unreachable!("dirty edits are only valid for node, material and instance workloads")
            }
        }
        Ok(())
    }

    pub(crate) fn reveal(&mut self) -> BenchResult<()> {
        let mesh = self
            .reveal_mesh
            .take()
            .ok_or("missing material reveal mesh")?;
        let (columns, pitch) = grid_layout(self.config.count);
        for index in self.config.visible_count()..self.config.count {
            let material = &mut self.materials[index as usize];
            let transform = Mat4::from_translation(grid_position(index, columns, pitch));
            material.node = Some(
                self.scene
                    .add_node(Node::new(mesh, material.handle).with_transform(transform)),
            );
        }
        Ok(())
    }
}

fn shadow_receiver_mesh(receiver: ShadowReceiver) -> BenchResult<MeshData> {
    let mut vertices = Vec::with_capacity(8 * 8 * 4);
    let mut indices = Vec::with_capacity(8 * 8 * 6);
    for row in 0..8 {
        for column in 0..8 {
            let normal_faces_light = match receiver {
                ShadowReceiver::AllLit => true,
                ShadowReceiver::Half => (row + column) % 2 == 0,
                ShadowReceiver::BackFacing => false,
            };
            // Keep vertex positions and front-face winding fixed. Lit material
            // sidedness, rasterization and caster coverage stay the same.
            let normal = if normal_faces_light {
                Vec3::Z
            } else {
                Vec3::NEG_Z
            };
            let x = column as f32 - 4.0;
            let y = row as f32 - 4.0;
            let first = vertices.len() as u16;
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                vertices.push(StandardVertex::new(
                    [x + dx, y + dy, 0.0],
                    normal.to_array(),
                    [dx, 1.0 - dy],
                    [1.0; 4],
                ));
            }
            indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
        }
    }
    Ok(MeshData::from_standard_vertices(
        vertices,
        Some(Indices::U16(indices)),
    )?)
}

fn set_color(scene: &mut Scene, material: MaterialHandle, color: Color) -> BenchResult<()> {
    if !scene.set_material_color(material, color)? {
        return Err("material edit unexpectedly left the color unchanged".into());
    }
    Ok(())
}

fn staggered_slots(config: Config, frame: u32) -> impl Iterator<Item = usize> {
    let visible = u64::from(config.visible_count());
    let unused = u64::from(config.count) - visible;
    let edits = u64::from(config.edits_per_frame() - 1);
    // Always toggle one visible probe. Rotate the evenly spaced unused slots
    // through the entire unused arena and wrap while keeping exactly K edits.
    std::iter::once(0).chain((0..edits).map(move |index| {
        (visible + (index * unused / edits + u64::from(frame)) % unused) as usize
    }))
}

fn grid_layout(count: u32) -> (u32, f32) {
    let columns = count.isqrt() + u32::from(count.isqrt().pow(2) != count);
    (columns, 8.0 / columns as f32)
}

fn grid_position(index: u32, columns: u32, pitch: f32) -> Vec3 {
    let x = (index % columns) as f32 + 0.5;
    let y = (index / columns) as f32 + 0.5;
    Vec3::new(x * pitch - 4.0, y * pitch - 4.0, -0.5)
}

fn grid_color(index: u32, changed: bool) -> Color {
    let red = 0.18 + ((index % 103) as f32) * 0.004;
    let green = 0.26 + ((index / 103 % 103) as f32) * 0.004;
    let blue = if changed { 0.72 } else { 0.29 };
    Color::rgb(red, green, blue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Frustum;

    fn workload(options: &str) -> Workload {
        let config = Config::parse(options.split_whitespace().map(str::to_owned))
            .unwrap()
            .unwrap();
        Workload::new(config).unwrap()
    }

    fn color(scene: &Scene, material: MaterialHandle) -> [f32; 4] {
        scene
            .material(material)
            .unwrap()
            .standard_params()
            .unwrap()
            .base_color
    }

    #[test]
    fn sparse_material_edits_include_drawn_and_unused_residents_in_both_phases() {
        let mut workload = workload("--scene materials --visible 24 --dirty 1");
        assert_eq!(workload.scene.material_count(), 10_000);
        assert_eq!(workload.scene.node_count(), 24);
        for phase in 0..=2 {
            workload.edit(phase).unwrap();
            let mut changed = 0;
            for material in &workload.materials {
                let actual = color(&workload.scene, material.handle);
                if actual == material.colors[1].to_array() {
                    changed += 1;
                } else {
                    assert_eq!(actual, material.colors[0].to_array());
                }
            }
            assert_eq!(changed, if phase % 2 == 0 { 100 } else { 0 });
            for slot in [0, 9_999] {
                let material = &workload.materials[slot];
                assert_eq!(material.node.is_some(), slot == 0);
                assert_eq!(
                    color(&workload.scene, material.handle),
                    material.colors[usize::from(phase % 2 == 0)].to_array()
                );
            }
        }
    }

    #[test]
    fn staggered_slots_repeat_and_rotate_across_the_unused_arena_without_noops() {
        for (dirty, expected) in [(1, 100), (10, 1_000)] {
            let args = format!("--scene materials --visible 24 --dirty {dirty} --staggered");
            let mut first = workload(&args);
            let mut second = workload(&args);
            let mut previous = Vec::new();
            let mut seen = [false; 10_000];
            for frame in 0..128 {
                let revision = first.scene.revision();
                first.edit(frame).unwrap();
                second.edit(frame).unwrap();
                assert_eq!(first.scene.revision() - revision, expected);
                let mut slots: Vec<_> = staggered_slots(first.config, frame).collect();
                slots.sort_unstable();
                slots.dedup();
                assert_ne!(slots, previous);
                assert_eq!(slots.len() as u64, expected);
                assert_eq!(slots[0], 0);
                assert!(slots[1..].iter().all(|slot| *slot >= 24));
                for &slot in &slots {
                    seen[slot] = true;
                    let material = &first.materials[slot];
                    assert_eq!(
                        color(&first.scene, material.handle),
                        color(&second.scene, second.materials[slot].handle),
                    );
                }
                previous = slots;
            }
            assert!(seen[24..].iter().all(|visited| *visited));
        }
    }

    #[test]
    fn reveal_seeds_every_resident_and_only_then_adds_unused_nodes() {
        for dirty in [0_u32, 1, 10, 100] {
            let args = format!(
                "--scene materials --count 1000 --visible 24 --reveal --warmup 3 --dirty {dirty}"
            );
            let mut workload = workload(&args);
            let revision = workload.scene.revision();
            workload.edit(0).unwrap();
            assert_eq!(workload.scene.revision(), revision);
            for (frame, blue) in [(1, 0.51), (2, 0.82)] {
                workload.edit(frame).unwrap();
                assert_eq!(
                    workload.scene.revision() - revision,
                    u64::from(frame) * 1000
                );
                assert_eq!(workload.scene.node_count(), 24);
                for material in &workload.materials {
                    assert_eq!(color(&workload.scene, material.handle)[2], blue);
                }
            }
            workload.reveal().unwrap();
            assert_eq!(workload.scene.material_count(), 1000);
            assert_eq!(workload.scene.node_count(), 1000);
            for material in &workload.materials {
                assert_eq!(
                    workload
                        .scene
                        .node(material.node.unwrap())
                        .unwrap()
                        .material,
                    material.handle
                );
                assert_eq!(color(&workload.scene, material.handle)[2], 0.82);
            }
            assert!(workload.reveal().is_err());
            let revision = workload.scene.revision();
            for frame in 4..=5 {
                workload.edit(frame).unwrap();
                assert_eq!(
                    workload.scene.revision() - revision,
                    u64::from(frame - 3) * u64::from(dirty) * 10
                );
            }
        }
    }

    #[test]
    fn material_churn_reuses_slots_and_rebinds_drawn_nodes() {
        for (group, changed_slots) in [("drawn", 0..3), ("unused", 3..12)] {
            let mut workload = workload(&format!(
                "--scene materials --count 12 --visible 3 --dirty 100 --churn {group}"
            ));
            for frame in 0..130 {
                let previous: Vec<_> = workload.materials.iter().map(|slot| slot.handle).collect();
                workload.edit(frame).unwrap();
                assert_eq!(workload.scene.material_count(), 12);
                assert_eq!(workload.scene.node_count(), 3);
                for (slot, (material, before)) in
                    workload.materials.iter().zip(previous).enumerate()
                {
                    assert_eq!(material.handle.index(), before.index());
                    if changed_slots.contains(&slot) {
                        assert_eq!(material.handle.generation(), before.generation() + 1);
                        assert!(workload.scene.material(before).is_none());
                        assert_eq!(
                            color(&workload.scene, material.handle),
                            material.colors[usize::from(frame % 2 == 0)].to_array()
                        );
                    } else {
                        assert_eq!(material.handle, before);
                    }
                    if let Some(node) = material.node {
                        assert_eq!(workload.scene.node(node).unwrap().material, material.handle);
                    }
                }
            }
        }
    }

    #[test]
    fn mostly_offscreen_nodes_keep_the_visible_subset_in_either_camera_pose() {
        for (width, height) in [(96, 96), (4096, 1), (1, 4096)] {
            let mut workload = workload(&format!(
                "--scene nodes --visible 24 --moving-camera --size {width}x{height}"
            ));
            assert_eq!(workload.scene.node_count(), 10_000);
            for frame in 0..2 {
                workload.edit(frame).unwrap();
                let projection = workload
                    .scene
                    .camera()
                    .view_projection(width as f32 / height as f32);
                let frustum = Frustum::from_view_projection(&projection);
                let visible = workload.scene.nodes().filter(|(_, node)| {
                    let bounds = workload.scene.mesh_info(node.mesh).unwrap().bounds;
                    frustum.intersects_aabb(&bounds.transformed(&node.transform))
                });
                assert_eq!(visible.count(), 24);
            }
        }
    }

    #[test]
    fn instance_replay_mutates_only_dirty_tints_and_static_edits_preserve_revision() {
        for (options, changed) in [("", 0), ("--moving-camera", 0), ("--dirty 1", 100)] {
            let mut workload = workload(&format!("--scene instances {options}"));
            assert_eq!(workload.scene.node_count(), 1);
            let handle = workload.instance_node.unwrap();
            let before = workload
                .scene
                .node(handle)
                .unwrap()
                .instances
                .clone()
                .unwrap();
            assert_eq!(before.len(), 10_000);
            let revision = workload.scene.revision();
            for frame in 0..=2 {
                workload.edit(frame).unwrap();
                let instances = workload
                    .scene
                    .node(handle)
                    .unwrap()
                    .instances
                    .as_ref()
                    .unwrap();
                assert!(
                    instances
                        .iter()
                        .zip(&before)
                        .all(|(next, prior)| next.transform == prior.transform)
                );
                let changed = if frame % 2 == 0 { changed } else { 0 };
                assert_eq!(
                    instances
                        .iter()
                        .zip(&before)
                        .filter(|(next, prior)| next.tint != prior.tint)
                        .count(),
                    changed,
                );
                let bumps = if options.is_empty() {
                    0
                } else {
                    u64::from(frame) + 1
                };
                assert_eq!(workload.scene.revision(), revision + bumps);
            }
        }
    }
    #[test]
    fn targeted_occlusion_partitions_instances_without_changing_geometry() {
        for count in [1_000_usize, 10_000, 100_000] {
            let for_batch = |batches| {
                workload(&format!(
                    "--scene occlusion --occlusion --count {count} \
                    --occlusion-visibility heavily-hidden --occlusion-batches {batches}"
                ))
            };
            let single = for_batch("single");
            let short = for_batch("short");
            let single_group = single
                .scene
                .nodes()
                .find_map(|(_, node)| node.instances.as_ref())
                .unwrap();
            let short_groups: Vec<_> = short
                .scene
                .nodes()
                .filter_map(|(_, node)| node.instances.as_ref())
                .collect();
            assert_eq!(single.scene.node_count(), 2);
            assert_eq!(single_group.len(), count);
            assert_eq!(short_groups.len(), count.div_ceil(32));
            assert!(
                short_groups
                    .iter()
                    .all(|group| !group.is_empty() && group.len() <= 32)
            );
            assert!(
                short_groups
                    .into_iter()
                    .flatten()
                    .map(|instance| instance.transform)
                    .eq(single_group.iter().map(|instance| instance.transform))
            );
            assert_eq!(
                single_group
                    .iter()
                    .filter(|instance| instance.transform.w_axis.z > 1.0)
                    .count(),
                count / 20,
            );
        }
    }

    #[test]
    fn shadow_receiver_changes_only_normals() {
        let lit = shadow_receiver_mesh(ShadowReceiver::AllLit).unwrap();
        for (mode, facing) in [(ShadowReceiver::Half, 128), (ShadowReceiver::BackFacing, 0)] {
            let mesh = shadow_receiver_mesh(mode).unwrap();
            assert!(mesh.positions().eq(lit.positions()));
            assert_eq!(mesh.indices, lit.indices);
            let mut count = 0;
            for (expected, actual) in lit
                .vertex_data
                .chunks_exact(lit.layout.stride as usize)
                .zip(mesh.vertex_data.chunks_exact(mesh.layout.stride as usize))
            {
                let mut actual: StandardVertex = bytemuck::pod_read_unaligned(actual);
                count += usize::from(actual.normal == Vec3::Z.to_array());
                assert_eq!(actual.normal[2].abs(), 1.0);
                actual.normal = Vec3::Z.to_array();
                assert_eq!(actual, bytemuck::pod_read_unaligned(expected));
            }
            assert_eq!(count, facing);
        }
    }
}
