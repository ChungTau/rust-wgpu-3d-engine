//! The mesh-viewer scene: procedural meshes (and, with the `gltf` feature,
//! a model file) on a ground plane, viewed with an orbit camera, rendered
//! on demand.

use std::collections::{hash_map::Entry, HashMap};
use std::sync::Arc;

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{primitives, Aabb, Camera, MeshData, OrbitController, Projection};
use engine_render::{Engine, Material, Node, NodeHandle, Scene};
use examples_common::{style, Example, ExampleError, ExampleInfo, Key, Setup};

/// Vertical field of view of the perspective camera.
const FOV_Y: f32 = 40.0 * std::f32::consts::PI / 180.0;

/// Something that can be shown: one or more nodes and their world bounds.
pub struct Item {
    /// Display name.
    pub name: String,
    /// Nodes shown together.
    pub nodes: Vec<NodeHandle>,
    /// World-space bounds of all nodes.
    pub bounds: Aabb,
}

/// Example state.
pub struct MeshViewer {
    /// The selectable items: 0..5 are the procedural shapes, a loaded
    /// model (if any) comes last.
    pub items: Vec<Item>,
    /// Index of the visible item.
    pub current: usize,
    /// The ground plane.
    pub ground: NodeHandle,
    /// Mouse-driven camera.
    pub orbit: OrbitController,
}

/// The procedural shapes, in key order 1–5, with their placement.
pub fn shapes() -> Vec<(&'static str, MeshData, Mat4)> {
    vec![
        ("sphere", primitives::uv_sphere(1.0, 64, 32), Mat4::IDENTITY),
        (
            "torus",
            primitives::torus(1.0, 0.36, 96, 48),
            Mat4::from_rotation_x(0.55),
        ),
        (
            "cylinder",
            primitives::cylinder(0.75, 1.9, 64),
            Mat4::IDENTITY,
        ),
        ("cube", primitives::cube(1.5), Mat4::from_rotation_y(0.6)),
        (
            "plane",
            primitives::plane(Vec2::new(2.2, 1.6), 8),
            Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ),
    ]
}

/// Rests `bounds` on the ground (y = 0): the translation to apply.
fn rest_on_ground(bounds: &Aabb) -> Mat4 {
    Mat4::from_translation(Vec3::new(0.0, -bounds.min.y, 0.0))
}

impl MeshViewer {
    /// Shows item `index` (hiding the others) and moves the ground under
    /// it. Out-of-range indices are ignored.
    pub fn select(&mut self, scene: &mut Scene, index: usize) {
        if index >= self.items.len() || index == self.current {
            return;
        }
        for (i, item) in self.items.iter().enumerate() {
            for &node in &item.nodes {
                let _ = scene.set_node_visible(node, i == index);
            }
        }
        self.current = index;
        let bounds = self.items[index].bounds;
        let extent = (bounds.size().max_element() * 4.0).max(8.0);
        let _ = scene.set_node_transform(
            self.ground,
            Mat4::from_translation(Vec3::new(
                bounds.center().x,
                bounds.min.y,
                bounds.center().z,
            )) * Mat4::from_scale(Vec3::splat(extent)),
        );
    }

    /// Frames the current item's bounds (the `F` key).
    pub fn frame(&mut self, camera: &mut Camera, aspect: f32) {
        let bounds = self.items[self.current].bounds;
        self.orbit
            .frame_aabb(&bounds, &mut camera.projection, aspect);
        // A little breathing room around the bounding sphere.
        self.orbit.distance *= 1.08;
        if let Projection::Orthographic { height, .. } = &mut camera.projection {
            *height *= 1.08;
        }
        self.orbit.clamp();
        self.orbit.apply(camera);
    }

    /// Toggles between perspective and orthographic projection (the `O`
    /// key), keeping the apparent size at the target.
    pub fn toggle_projection(&mut self, camera: &mut Camera) {
        camera.projection = match camera.projection {
            Projection::Perspective { .. } => Projection::Orthographic {
                height: camera.projection.visible_height_at(self.orbit.distance),
                near: -100.0,
                far: 1000.0,
            },
            Projection::Orthographic { height, .. } => {
                self.orbit.distance = height / (2.0 * (FOV_Y * 0.5).tan());
                self.orbit.clamp();
                Projection::Perspective {
                    fov_y: FOV_Y,
                    near: 0.05,
                    far: 1000.0,
                }
            }
        };
        self.orbit.apply(camera);
    }

    fn add_item(
        scene: &mut Scene,
        name: &str,
        parts: Vec<(Arc<MeshData>, Mat4, Material)>,
    ) -> Result<Item, ExampleError> {
        // Exact world bounds of the placed meshes (a transformed bounding
        // box would be conservative under rotation and the shape would
        // float above the ground).
        let bounds = parts
            .iter()
            .filter_map(|(mesh, transform, _)| mesh.bounds_transformed(transform))
            .reduce(|a, b| a.union(&b))
            .ok_or("an item needs at least one mesh with positions")?;
        let rest = rest_on_ground(&bounds);
        let mut nodes = Vec::new();
        let mut meshes = HashMap::new();
        for (mesh, transform, material) in parts {
            let key = Arc::as_ptr(&mesh);
            let mesh = match meshes.entry(key) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => *entry.insert(scene.add_shared_mesh(mesh)?),
            };
            let material = scene.add_material(material)?;
            nodes.push(
                scene.add_node(
                    Node::new(mesh, material)
                        .with_transform(rest * transform)
                        .with_visible(false),
                ),
            );
        }
        Ok(Item {
            name: name.to_owned(),
            nodes,
            bounds: bounds.transformed(&rest),
        })
    }

    #[cfg(feature = "gltf")]
    fn load_model(scene: &mut Scene, path: &std::path::Path) -> Result<Item, ExampleError> {
        use engine_core::{GltfLoader, ModelLoader};
        let bytes =
            std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let model = GltfLoader::new().load(&bytes)?;
        let name = path
            .file_name()
            .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned());
        Self::add_model(scene, &name, model)
    }

    #[cfg(feature = "gltf")]
    fn add_model(
        scene: &mut Scene,
        name: &str,
        model: engine_core::ModelData,
    ) -> Result<Item, ExampleError> {
        use engine_render::TextureOptions;

        let mut textures = Vec::new();
        for image in model.images {
            textures.push(scene.add_texture(image, TextureOptions::default())?);
        }
        let parts = model
            .primitives
            .into_iter()
            .map(|primitive| {
                let desc = primitive
                    .material
                    .and_then(|i| model.materials.get(i))
                    .cloned()
                    .unwrap_or_default();
                let texture = |index: Option<usize>| index.and_then(|i| textures.get(i).copied());
                let material = Material::from_desc_with_textures(
                    &desc,
                    [
                        texture(desc.base_color_texture),
                        texture(desc.metallic_roughness_texture),
                        texture(desc.normal_texture),
                        texture(desc.occlusion_texture),
                    ],
                );
                (primitive.mesh, primitive.transform, material)
            })
            .collect();
        Self::add_item(scene, name, parts)
    }

    #[cfg(not(feature = "gltf"))]
    fn load_model(_scene: &mut Scene, path: &std::path::Path) -> Result<Item, ExampleError> {
        Err(format!(
            "cannot load {}: rebuild with `--features gltf` to view model files",
            path.display()
        )
        .into())
    }
}

impl Example for MeshViewer {
    fn info() -> ExampleInfo {
        ExampleInfo {
            controls: "1-5 sphere/torus/cylinder/cube/plane, 0 model (--model), F frame, \
                       O ortho/perspective, left-drag orbit, right/shift-drag pan, scroll \
                       zoom, Esc quits",
            ..ExampleInfo::new("mesh-viewer", "mesh viewer — engine example")
        }
    }

    fn build(scene: &mut Scene, setup: &Setup<'_>) -> Result<Self, ExampleError> {
        style::apply(scene);
        let mut items = Vec::new();
        for (i, (name, mesh, transform)) in shapes().into_iter().enumerate() {
            let mut material = Material::lit(style::palette(i));
            if name == "plane" {
                material = material.double_sided();
            }
            items.push(Self::add_item(
                scene,
                name,
                vec![(mesh.into(), transform, material)],
            )?);
        }
        if let Some(path) = &setup.options.model {
            items.push(Self::load_model(scene, path)?);
        }
        // A unit plane, scaled under the current item by `select`.
        let ground = style::add_ground(scene, 1.0, 0.0)?;
        let mut viewer = Self {
            items,
            current: usize::MAX,
            ground,
            orbit: OrbitController::new(Vec3::ZERO, 5.0),
        };
        let first = if setup.options.model.is_some() {
            viewer.items.len() - 1
        } else {
            1 // the torus
        };
        viewer.select(scene, first);
        viewer.orbit.yaw = 0.65;
        viewer.orbit.pitch = 0.5;
        let mut camera = Camera::perspective(FOV_Y, 0.05, 1000.0);
        viewer.frame(&mut camera, setup.aspect());
        // Start a bit further out so the ground is visible.
        viewer.orbit.distance *= 1.2;
        viewer.orbit.apply(&mut camera);
        scene.set_camera(camera);
        Ok(viewer)
    }

    fn orbit(&mut self) -> Option<&mut OrbitController> {
        Some(&mut self.orbit)
    }

    fn key(&mut self, key: Key, engine: &mut Engine) -> bool {
        let (w, h) = engine.size();
        let aspect = w.max(1) as f32 / h.max(1) as f32;
        match key {
            Key::Char(c @ '1'..='5') => {
                self.select(engine.scene_mut(), c as usize - '1' as usize);
            }
            Key::Char('0') => {
                let last = self.items.len() - 1;
                if last >= 5 {
                    self.select(engine.scene_mut(), last);
                    let mut camera = *engine.scene().camera();
                    self.frame(&mut camera, aspect);
                    engine.scene_mut().set_camera(camera);
                }
            }
            Key::Char('f') => {
                let mut camera = *engine.scene().camera();
                self.frame(&mut camera, aspect);
                engine.scene_mut().set_camera(camera);
            }
            Key::Char('o') => {
                let mut camera = *engine.scene().camera();
                self.toggle_projection(&mut camera);
                engine.scene_mut().set_camera(camera);
            }
            _ => return false,
        }
        println!(
            "[mesh-viewer] showing {} ({})",
            self.items[self.current].name,
            if engine.scene().camera().projection.is_orthographic() {
                "orthographic"
            } else {
                "perspective"
            }
        );
        true
    }
}

#[cfg(all(test, feature = "gltf"))]
mod tests {
    use super::*;
    use engine_core::{GltfLoader, ModelLoader};
    use engine_render::{EngineConfig, GpuConfig, GpuError, RenderError};

    #[test]
    fn gltf_instances_upload_one_mesh() {
        const MODEL: &[u8] = br#"{
            "asset": {"version": "2.0"},
            "nodes": [{"mesh": 0}, {"mesh": 0, "translation": [1, 0, 0]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
            "bufferViews": [{"buffer": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "type": "VEC3", "componentType": 5126,
                           "count": 3, "min": [0, 0, 0], "max": [1, 1, 0]}]
        }"#;
        let mut engine = match Engine::new_headless(&GpuConfig::default(), EngineConfig::default())
        {
            Ok(engine) => engine,
            Err(error @ RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
            Err(error) => panic!("headless engine: {error}"),
        };

        let model = GltfLoader.load(MODEL).unwrap();
        let scene = engine.scene_mut();
        let item = MeshViewer::add_model(scene, "shared triangle", model).unwrap();
        let [first, second] = item.nodes.as_slice() else {
            panic!("expected two nodes");
        };
        let first_node = scene.node(*first).unwrap();
        let second_node = scene.node(*second).unwrap();
        assert_eq!(first_node.mesh, second_node.mesh);
        assert_ne!(first_node.transform, second_node.transform);
        assert_eq!(scene.mesh_count(), 1);
        for &node in &item.nodes {
            scene.set_node_visible(node, true).unwrap();
        }

        engine.render_to_image(64, 64).unwrap();
        assert!(engine.take_errors().is_empty());
        let counts = engine.renderer().resource_counts();
        eprintln!("mesh-viewer: {} realised GPU mesh", counts.meshes);
        assert_eq!(counts.meshes, 1);
    }
}
