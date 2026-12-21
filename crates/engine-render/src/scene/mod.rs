//! The CPU-only scene description.
//!
//! A [`Scene`] is plain data: it never touches a device, is `Send`, and can
//! be built or mutated on any thread. A [`Renderer`](crate::Renderer)
//! realises it lazily on a device, keeping GPU mirrors keyed by handle, and
//! re-uploads only what changed (tracked through per-resource revisions and
//! dirty byte ranges). Because the scene owns the CPU copies, it can be
//! re-realised on a new device after device loss, unless
//! [`ResourceRetention::ReleaseAfterUpload`] is used.

pub(crate) mod baked;
mod buffers;
pub(crate) mod cooked;
pub(crate) mod decals;
mod environment;
mod immediates;
mod lights;
mod lod;
mod materials;
mod meshes;
mod nodes;
mod placements;
mod shaders;
pub(crate) mod surface_effects;
mod textures;

use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::{AmbientLight, Camera, Color, DirectionalLight, LocalLight};

use crate::error::SceneError;
use crate::handle::{Scoped, ShaderHandle, Slots};
use crate::renderer::spatial::cells::CityPlan;
use crate::{CityCellError, CityCellGrid, CityCellWall};
use shaders::builtin_entry;

pub(crate) use buffers::BufferEntry;
pub use decals::{DecalProjector, MeshDecalError, MeshDecalHandle, MeshDecalStatus};
pub use environment::{AmbientOcclusion, Bloom, Environment, EnvironmentSource, ShadowSettings};
pub use immediates::ImmediateData;
pub use lod::{DEFAULT_LOD_HYSTERESIS, Lod, LodLevel};
pub(crate) use materials::MaterialEntry;
pub(crate) use meshes::MeshEntry;
pub use meshes::{MeshInfo, MeshUsage};
pub use nodes::{InstanceTransform, Node};
pub(crate) use placements::PlacementSample;
pub(crate) use shaders::ShaderEntry;
pub(crate) use textures::TextureEntry;
pub use textures::TextureInfo;

/// Whether the scene keeps CPU copies of mesh and texture data after they
/// have been uploaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ResourceRetention {
    /// Keep CPU copies (the default). Resources can be re-uploaded
    /// automatically after device loss
    /// ([`Renderer::invalidate_device`](crate::Renderer::invalidate_device)).
    #[default]
    KeepCpuCopies,
    /// Free mesh and texture bytes after their first upload (less memory),
    /// except the texture of an equirectangular environment: each bake
    /// computes the irradiance from its CPU image.
    /// Such resources **cannot** be re-realised after device loss: they
    /// are skipped (and reported) until the application replaces them
    /// with [`Scene::replace_mesh`] / [`Scene::update_texture`]. Partial
    /// vertex updates of released meshes are still possible with the
    /// renderer that holds the matching GPU copy.
    ReleaseAfterUpload,
}

/// A CPU-only, device-free scene: resources (meshes, textures, shaders,
/// storage buffers, materials), nodes, a camera and lights.
///
/// All handles are generational: a handle to a removed resource is stale
/// and every operation on it fails with [`SceneError::StaleHandle`] (or
/// returns `None`), never panics.
///
/// # Revision and change detection
///
/// Every change bumps [`Scene::revision`], which drives on-demand
/// rendering: an [`Engine`](crate::Engine) renders a frame only when the
/// revision moved (or a frame was requested). Value setters (`set_camera`,
/// `set_node_transform`, `set_material_color`, `update_buffer`, …) compare
/// the new value with the current one and leave the revision alone when
/// they are equal, so calling them every tick with unchanged values costs
/// no frame; they return whether anything changed. The `*_mut` accessors
/// ([`Scene::camera_mut`], [`Scene::node_mut`], [`Scene::material_mut`])
/// cannot know what the caller will do and *always* mark the scene changed;
/// prefer the setters in code that runs every tick. Additions, removals
/// and wholesale replacements always count as changes.
pub struct Scene {
    pub(crate) city_cells: Option<Box<CityPlan>>,
    pub(crate) cooked: Option<Box<cooked::CookedLedger>>,
    pub(crate) baked: Option<Box<baked::SceneBaked>>,
    pub(crate) surface_effects: Option<Box<surface_effects::SurfaceRequests>>,
    pub(crate) decals: Vec<decals::DecalRecord>,
    pub(crate) meshes: Slots<MeshEntry>,
    pub(crate) textures: Slots<TextureEntry>,
    pub(crate) materials: Slots<MaterialEntry>,
    pub(crate) nodes: Slots<Node>,
    pub(crate) shaders: Slots<ShaderEntry>,
    pub(crate) buffers: Slots<BufferEntry>,
    camera: Camera,
    ambient: AmbientLight,
    directional: DirectionalLight,
    pub(crate) lights: Slots<LocalLight>,
    clear_color: Color,
    exposure: f32,
    pub(crate) color_grade: Option<crate::renderer::grade::GradeBinding>,
    lod_bias: f32,
    shadows: ShadowSettings,
    environment: Option<Environment>,
    bloom: Option<Bloom>,
    ambient_occlusion: Option<AmbientOcclusion>,
    retention: ResourceRetention,
    revision: u64,
    /// Changes affecting the node stream. Saturation disables reuse.
    node_revision: u64,
    placement_population: Option<u64>,
    keyed_placements: Option<placements::KeyedPlacements>,
    /// Revision of the last resource (non-node) mutation.
    pub(crate) resource_revision: u64,
    pub(crate) resource_changes: ResourceChanges,
    /// Bumped whenever any resource is removed.
    pub(crate) removal_epoch: u64,
    /// Process-wide identity of this scene, so that a renderer can tell it
    /// from another scene with equal revisions and handles.
    id: u64,
}

/// Stamps use the scene's revision clock, so each renderer can compare
/// them with its own last synced revision. Structural changes use the full
/// path. The other stamps track edits whose effects stay within one arena.
#[derive(Default)]
pub(crate) struct ResourceChanges {
    pub(crate) full: u64,
    pub(crate) buffer_writes: u64,
    pub(crate) mesh_vertices: u64,
    pub(crate) material_params: u64,
}

enum ResourceChange {
    Full,
    BufferWrite,
    MeshVertices,
    MaterialParams,
}

/// The id of the next [`Scene`]; 0 is never used.
static NEXT_SCENE_ID: AtomicU64 = AtomicU64::new(1);

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene")
            .field("revision", &self.revision)
            .field("meshes", &self.meshes.len())
            .field("textures", &self.textures.len())
            .field("materials", &self.materials.len())
            .field("nodes", &self.nodes.len())
            .field("shaders", &self.shaders.len())
            .field("buffers", &self.buffers.len())
            .finish_non_exhaustive()
    }
}

/// The changed byte range and the resource revision it can be applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirtySpan {
    base_revision: u64,
    start: u64,
    end: u64,
}

impl DirtySpan {
    fn union(span: &mut Option<Self>, base_revision: u64, start: u64, end: u64) {
        let span = span.get_or_insert(Self {
            base_revision,
            start,
            end,
        });
        span.start = span.start.min(start);
        span.end = span.end.max(end);
    }

    pub(crate) fn upload_range(span: Option<Self>, mirror_revision: u64, size: u64) -> (u64, u64) {
        match span {
            Some(span) if span.base_revision == mirror_revision => (span.start, span.end),
            _ => (0, size),
        }
    }
}

impl Scene {
    /// An empty scene with the built-in shaders, a default camera at the
    /// origin, default lights and a dark grey clear colour.
    pub fn new() -> Self {
        let mut shaders = Slots::default();
        let builtins = crate::shader::Builtin::ALL.map(|b| shaders.insert(builtin_entry(b)));
        debug_assert_eq!(
            builtins,
            [
                ShaderHandle::UNLIT,
                ShaderHandle::STANDARD,
                ShaderHandle::PBR
            ]
            .map(|h| (h.index(), h.generation()))
        );
        Self {
            city_cells: None,
            cooked: None,
            baked: None,
            surface_effects: None,
            decals: Vec::new(),
            meshes: Slots::default(),
            textures: Slots::default(),
            materials: Slots::default(),
            nodes: Slots::default(),
            shaders,
            buffers: Slots::default(),
            camera: Camera::default(),
            ambient: AmbientLight::default(),
            directional: DirectionalLight::default(),
            lights: Slots::default(),
            clear_color: Color::rgb(0.02, 0.02, 0.025),
            exposure: 1.0,
            color_grade: None,
            lod_bias: 1.0,
            shadows: ShadowSettings::default(),
            environment: None,
            bloom: None,
            ambient_occlusion: None,
            retention: ResourceRetention::default(),
            revision: 1,
            node_revision: 0,
            placement_population: Some(1),
            keyed_placements: None,
            resource_revision: 1,
            resource_changes: ResourceChanges::default(),
            removal_epoch: 0,
            id: NEXT_SCENE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// The scene's process-wide identity: revisions, slots and generations
    /// are per scene, so a renderer compares this before them.
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// `handle`, marked as this scene's (see [`Scoped`]). Any handle can be
    /// scoped; whether it is live is checked where it is used.
    pub fn scoped<H: Copy>(&self, handle: H) -> Scoped<H> {
        Scoped::new(self.id, handle)
    }

    /// The handle of `scoped` if this scene scoped it, else
    /// [`SceneError::ForeignHandle`]. Whether the handle is still live is
    /// checked where it is used ([`SceneError::StaleHandle`]).
    pub fn resolve<H: Copy>(&self, scoped: Scoped<H>) -> Result<H, SceneError> {
        if scoped.scene() == self.id {
            Ok(scoped.handle())
        } else {
            Err(SceneError::ForeignHandle)
        }
    }

    /// A monotonically increasing counter bumped by every change (see
    /// [Revision and change detection](Scene#revision-and-change-detection)):
    /// setters given an equal value leave it unchanged, `*_mut` accessors
    /// always bump it.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Marks the scene changed (bumps [`Scene::revision`]) without changing
    /// anything, so an [`Engine`](crate::Engine) in on-demand mode renders
    /// a frame.
    pub fn mark_changed(&mut self) {
        self.bump();
    }

    fn bump(&mut self) -> u64 {
        self.revision += 1;
        self.revision
    }

    fn bump_resource(&mut self) -> u64 {
        self.bump_resource_change(ResourceChange::Full)
    }

    fn bump_resource_change(&mut self, change: ResourceChange) -> u64 {
        let revision = self.bump();
        self.resource_revision = revision;
        let stamp = match change {
            ResourceChange::Full => &mut self.resource_changes.full,
            ResourceChange::BufferWrite => &mut self.resource_changes.buffer_writes,
            ResourceChange::MeshVertices => &mut self.resource_changes.mesh_vertices,
            ResourceChange::MaterialParams => &mut self.resource_changes.material_params,
        };
        *stamp = revision;
        revision
    }

    fn bump_removal(&mut self) {
        self.bump_resource();
        self.removal_epoch += 1;
    }

    /// The CPU-copy retention policy.
    #[inline]
    pub fn retention(&self) -> ResourceRetention {
        self.retention
    }

    /// Changes the retention policy for resources uploaded from now on.
    /// Returns whether it changed.
    pub fn set_retention(&mut self, retention: ResourceRetention) -> bool {
        if self.retention == retention {
            return false;
        }
        self.retention = retention;
        self.bump();
        true
    }
}

impl Scene {
    /// Compiles and installs an opt-in city cell plan from ordinary scene geometry.
    ///
    /// Compile after adding the scene's geometry and before releasing CPU mesh
    /// data. Camera and light motion can reuse the plan. Node and resource
    /// edits disable the proof until a replacement is compiled. An uncovered
    /// face, including exterior boundaries, remains open. Keep doors, windows,
    /// alpha cutouts, and moving geometry out of the list of wall proofs.
    ///
    /// Use the built-in forward pass with the depth prepass and a Depth32Float
    /// attachment. Individual culling is deliberately limited to plain static
    /// opaque draws. A node overlapping a grid seam uses normal frustum
    /// culling. Set a wall's [`Node::cull`](crate::Node::cull) to false when it should stay eligible
    /// even if the ordinary frustum test would omit it.
    pub fn set_city_cells(
        &mut self,
        grid: CityCellGrid,
        walls: &[CityCellWall],
    ) -> Result<(), CityCellError> {
        self.city_cells = Some(Box::new(CityPlan::compile(self, grid, walls)?));
        self.bump();
        Ok(())
    }

    /// Removes the optional cell plan.
    pub fn clear_city_cells(&mut self) {
        if self.city_cells.take().is_some() {
            self.bump();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SceneError;
    use crate::handle::{MaterialHandle, NodeHandle};
    use crate::material::Material;
    use crate::texture::TextureOptions;
    use engine_core::glam::Mat4;
    use engine_core::{ImageData, PixelFormat, primitives};

    fn assert_send<T: Send>() {}

    #[test]
    fn scene_is_send() {
        assert_send::<Scene>();
    }

    #[test]
    fn ambient_occlusion_is_validated() {
        let mut scene = Scene::new();
        assert_eq!(scene.ambient_occlusion(), None);
        let revision = scene.revision();
        let good = AmbientOcclusion::default();
        assert!(scene.set_ambient_occlusion(Some(good)));
        assert!(scene.revision() > revision);
        assert!(!scene.set_ambient_occlusion(Some(good)), "unchanged");
        for bad in [
            AmbientOcclusion {
                radius: 0.0,
                ..good
            },
            AmbientOcclusion {
                radius: f32::INFINITY,
                ..good
            },
            AmbientOcclusion {
                intensity: -0.1,
                ..good
            },
            AmbientOcclusion {
                intensity: 4.5,
                ..good
            },
            AmbientOcclusion {
                intensity: f32::NAN,
                ..good
            },
            AmbientOcclusion {
                bias: -0.01,
                ..good
            },
            AmbientOcclusion {
                bias: f32::NAN,
                ..good
            },
        ] {
            assert!(!scene.set_ambient_occlusion(Some(bad)), "{bad:?}");
        }
        assert_eq!(scene.ambient_occlusion(), Some(&good));
        assert!(scene.set_ambient_occlusion(Some(AmbientOcclusion {
            intensity: 0.0,
            ..good
        })));
        assert!(scene.set_ambient_occlusion(None));
        assert_eq!(scene.ambient_occlusion(), None);
    }

    #[test]
    fn handles_are_generational() {
        let mut scene = Scene::new();
        let a = scene.add_mesh(primitives::cube(1.0)).unwrap();
        scene.remove_mesh(a).unwrap();
        assert_eq!(scene.remove_mesh(a), Err(SceneError::StaleHandle));
        let b = scene.add_mesh(primitives::cube(2.0)).unwrap();
        assert_eq!(a.index(), b.index(), "slot reused");
        assert_ne!(a, b);
        assert!(scene.mesh(a).is_none());
        assert!(scene.mesh(b).is_some());
        assert_eq!(
            scene.update_mesh_vertices(a, 0, &[]),
            Err(SceneError::StaleHandle)
        );
        assert!(scene.node_mut(NodeHandle::from_raw_parts(5, 1)).is_none());
        assert!(
            scene
                .material_mut(MaterialHandle::from_raw_parts(0, 9))
                .is_none()
        );
    }

    #[test]
    fn revisions_track_every_mutation() {
        let mut scene = Scene::new();
        let r0 = scene.revision();
        let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
        let r1 = scene.revision();
        assert!(r1 > r0);
        assert_eq!(scene.resource_revision, r1);
        let mat = scene.add_material(Material::lit(Color::RED)).unwrap();
        let node = scene.add_node(Node::new(mesh, mat));
        let r2 = scene.revision();
        assert!(r2 > r1);
        assert!(scene.resource_revision < r2, "nodes are not resources");
        scene
            .set_node_transform(node, Mat4::from_scale(engine_core::glam::Vec3::splat(2.0)))
            .unwrap();
        scene.camera_mut();
        scene.set_clear_color(Color::BLACK);
        assert_eq!(scene.revision(), r2 + 3);
        // Exposure: changes bump, equal or invalid values do not.
        assert!(scene.set_exposure(2.0));
        assert!(!scene.set_exposure(2.0));
        assert_eq!(scene.lod_bias(), 1.0);
        assert!(scene.set_lod_bias(2.0));
        assert!(!scene.set_lod_bias(2.0));
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(!scene.set_lod_bias(bad));
        }
        assert_eq!(scene.lod_bias(), 2.0);
        assert!(!scene.set_exposure(-1.0));
        assert!(!scene.set_exposure(f32::NAN));
        assert_eq!(scene.exposure(), 2.0);
        // Exposure and LOD bias: one bump each.
        assert_eq!(scene.revision(), r2 + 5);
        // Shadow settings: the same rule, and out-of-range values rejected.
        let shadows = ShadowSettings {
            cascades: 4,
            ..ShadowSettings::default()
        };
        assert!(scene.set_shadows(shadows));
        assert!(!scene.set_shadows(shadows));
        for bad in [
            ShadowSettings {
                cascades: 0,
                ..shadows
            },
            ShadowSettings {
                cascades: 5,
                ..shadows
            },
            ShadowSettings {
                split_lambda: 1.5,
                ..shadows
            },
            ShadowSettings {
                cascade_blend: 0.6,
                ..shadows
            },
            ShadowSettings {
                distance: 0.0,
                ..shadows
            },
            ShadowSettings {
                depth_bias: f32::NAN,
                ..shadows
            },
        ] {
            assert!(!scene.set_shadows(bad), "{bad:?}");
        }
        assert_eq!(scene.shadows(), &shadows);
        assert_eq!(scene.revision(), r2 + 6);
        // Failed mutations do not bump.
        let r3 = scene.revision();
        assert!(scene.remove_node(NodeHandle::from_raw_parts(9, 9)).is_err());
        assert_eq!(scene.revision(), r3);
        let epoch = scene.removal_epoch;
        scene.remove_material(mat).unwrap();
        assert_eq!(scene.removal_epoch, epoch + 1);
    }

    #[test]
    fn setters_skip_equal_values() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
        let other_mesh = scene.add_mesh(primitives::cube(2.0)).unwrap();
        let mat = scene.add_material(Material::lit(Color::RED)).unwrap();
        let other_mat = scene.add_material(Material::unlit(Color::RED)).unwrap();
        let node = scene.add_node(Node::new(mesh, mat));
        let buffer = scene.add_buffer(vec![3; 16]);
        let dynamic = scene
            .add_mesh_with(
                primitives::quad(engine_core::glam::Vec2::ONE),
                MeshUsage::Dynamic,
            )
            .unwrap();
        let stride = scene.mesh_info(dynamic).unwrap().layout.stride as usize;
        let vertex = scene.mesh(dynamic).unwrap().vertex_data[..stride].to_vec();

        // Each setter: an equal value changes nothing, a new one bumps once.
        fn check(scene: &mut Scene, name: &str, set: &mut dyn FnMut(&mut Scene, bool) -> bool) {
            let before = scene.revision();
            assert!(!set(scene, false), "{name}: equal value reported a change");
            assert_eq!(scene.revision(), before, "{name}: equal value bumped");
            assert!(set(scene, true), "{name}: new value not reported");
            assert_eq!(scene.revision(), before + 1, "{name}: one bump");
        }
        let camera = *scene.camera();
        let moved = Camera::default().looking_at(
            engine_core::glam::Vec3::ONE,
            engine_core::glam::Vec3::ZERO,
            engine_core::glam::Vec3::Y,
        );
        check(&mut scene, "camera", &mut |s, new| {
            s.set_camera(if new { moved } else { camera })
        });
        let ambient = *scene.ambient();
        check(&mut scene, "ambient", &mut |s, new| {
            let mut a = ambient;
            if new {
                a.intensity = 0.7;
            }
            s.set_ambient(a)
        });
        let light = *scene.directional();
        check(&mut scene, "directional", &mut |s, new| {
            let mut l = light;
            if new {
                l.intensity = 0.3;
            }
            s.set_directional(l)
        });
        let clear = scene.clear_color();
        check(&mut scene, "clear colour", &mut |s, new| {
            s.set_clear_color(if new { Color::WHITE } else { clear })
        });
        check(&mut scene, "retention", &mut |s, new| {
            s.set_retention(if new {
                ResourceRetention::ReleaseAfterUpload
            } else {
                ResourceRetention::KeepCpuCopies
            })
        });
        let scale = Mat4::from_scale(engine_core::glam::Vec3::splat(2.0));
        check(&mut scene, "node transform", &mut |s, new| {
            s.set_node_transform(node, if new { scale } else { Mat4::IDENTITY })
                .unwrap()
        });
        check(&mut scene, "node tint", &mut |s, new| {
            s.set_node_tint(node, if new { Color::BLUE } else { Color::WHITE })
                .unwrap()
        });
        check(&mut scene, "node visibility", &mut |s, new| {
            s.set_node_visible(node, !new).unwrap()
        });
        check(&mut scene, "node mesh", &mut |s, new| {
            s.set_node_mesh(node, if new { other_mesh } else { mesh })
                .unwrap()
        });
        check(&mut scene, "node material", &mut |s, new| {
            s.set_node_material(node, if new { other_mat } else { mat })
                .unwrap()
        });
        let instances = Some(vec![InstanceTransform::new(Mat4::IDENTITY)]);
        check(&mut scene, "node instances", &mut |s, new| {
            s.set_node_instances(node, if new { instances.clone() } else { None })
                .unwrap()
        });
        check(&mut scene, "whole node", &mut |s, new| {
            let current = s.node(node).unwrap().clone();
            let visible = current.visible;
            s.set_node(node, current.with_visible(new ^ visible))
                .unwrap()
        });
        check(&mut scene, "material colour", &mut |s, new| {
            s.set_material_color(mat, if new { Color::GREEN } else { Color::RED })
                .unwrap()
        });
        let params = scene.material(mat).unwrap().params.clone();
        check(&mut scene, "material params", &mut |s, new| {
            let mut p = params.clone();
            if new {
                p[0] ^= 1;
            }
            s.set_material_params(mat, p).unwrap()
        });
        let texture = scene
            .add_texture(
                ImageData::solid(Color::RED, 1, 1).unwrap(),
                TextureOptions::default(),
            )
            .unwrap();
        check(&mut scene, "material texture", &mut |s, new| {
            s.set_material_texture(mat, 1, new.then_some(texture))
                .unwrap()
        });
        check(&mut scene, "material render state", &mut |s, new| {
            let mut state = s.material(mat).unwrap().render_state;
            if new {
                state.depth_write = !state.depth_write;
            }
            s.set_material_render_state(mat, state).unwrap()
        });
        check(&mut scene, "whole material", &mut |s, new| {
            let mut m = s.material(mat).unwrap().clone();
            if new {
                m.textures[2] = Some(texture);
            }
            s.set_material(mat, m).unwrap()
        });
        check(&mut scene, "buffer bytes", &mut |s, new| {
            s.update_buffer(buffer, 4, &[if new { 9 } else { 3 }; 8])
                .unwrap()
        });
        check(&mut scene, "mesh vertices", &mut |s, new| {
            let mut bytes = vertex.clone();
            if new {
                bytes[0] ^= 1;
            }
            s.update_mesh_vertices(dynamic, 0, &bytes).unwrap()
        });

        // A material setter that would make the material invalid is an
        // error and changes nothing.
        let before = scene.revision();
        assert!(scene.set_material_params(mat, vec![0; 3]).is_err());
        assert!(scene.set_material_texture(mat, 4, None).is_err());
        assert_eq!(scene.revision(), before);
        // A custom material has no base colour: nothing to change.
        let custom = scene
            .add_material(Material::custom(ShaderHandle::UNLIT))
            .unwrap();
        let before = scene.revision();
        assert!(!scene.set_material_color(custom, Color::BLUE).unwrap());
        assert_eq!(scene.revision(), before);
        // Stale handles are errors.
        assert_eq!(
            scene.set_node_tint(NodeHandle::from_raw_parts(9, 9), Color::RED),
            Err(SceneError::StaleHandle)
        );
        // The `_mut` accessors and `mark_changed` always bump.
        let before = scene.revision();
        scene.camera_mut();
        scene.node_mut(node).unwrap();
        scene.material_mut(mat).unwrap();
        scene.mark_changed();
        assert_eq!(scene.revision(), before + 4);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let mut scene = Scene::new();
        let bad_image = ImageData {
            width: 2,
            height: 2,
            format: PixelFormat::Rgba8Unorm,
            pixels: vec![0; 3],
        };
        assert!(matches!(
            scene.add_texture(bad_image, TextureOptions::default()),
            Err(SceneError::InvalidImage(_))
        ));
        let mut mesh = primitives::cube(1.0);
        mesh.vertex_count += 1;
        assert!(matches!(
            scene.add_mesh(mesh),
            Err(SceneError::InvalidMesh(_))
        ));
        assert!(matches!(
            scene.add_material(Material::custom(ShaderHandle::UNLIT).with_params(vec![0; 3])),
            Err(SceneError::InvalidMaterial(_))
        ));
        assert!(scene.add_shader("bad", "not wgsl").is_err());
    }

    #[test]
    fn environments_are_validated() {
        use engine_core::{Color, SkyGradient};
        let mut scene = Scene::new();
        let sky = SkyGradient::uniform(Color::WHITE);
        let gradient = Environment::new(EnvironmentSource::Gradient(sky));
        assert!(scene.environment().is_none());
        let r = scene.revision();
        assert!(scene.set_environment(Some(gradient)));
        assert!(!scene.set_environment(Some(gradient)));
        assert_eq!(scene.revision(), r + 1);
        for bad in [
            Environment {
                intensity: -1.0,
                ..gradient
            },
            Environment {
                intensity: f32::INFINITY,
                ..gradient
            },
            Environment {
                cube_size: 8,
                ..gradient
            },
            Environment {
                cube_size: 4096,
                ..gradient
            },
            Environment::new(EnvironmentSource::Gradient(SkyGradient::uniform(
                Color::rgb(f32::NAN, 0.0, 0.0),
            ))),
        ] {
            assert!(!scene.set_environment(Some(bad)), "{bad:?}");
        }
        assert_eq!(scene.environment(), Some(&gradient));
        // Textures must be the scene's own.
        let image = ImageData::new(2, 1, PixelFormat::Rgba8Unorm, vec![0; 8]).expect("image");
        let texture = scene
            .add_texture(image, TextureOptions::default())
            .expect("texture");
        let equirect = Environment::new(EnvironmentSource::Equirect(texture));
        assert!(scene.set_environment(Some(equirect)));
        scene.remove_texture(texture).expect("remove");
        assert!(!scene.set_environment(Some(Environment {
            intensity: 2.0,
            ..equirect
        })));
        assert!(scene.set_environment(None));
        assert!(scene.environment().is_none());
    }

    /// Locks in (and documents) that plain handles carry no scene: the
    /// first mesh of two scenes has the same handle, and each scene takes
    /// the other's.
    #[test]
    fn plain_handles_are_scene_local() {
        let (mut a, mut b) = (Scene::new(), Scene::new());
        let in_a = a.add_mesh(primitives::triangle()).unwrap();
        let in_b = b
            .add_mesh(primitives::quad(engine_core::glam::Vec2::ONE))
            .unwrap();
        assert_eq!(in_a, in_b);
        assert_eq!(b.mesh(in_a).map(|m| m.positions().count()), Some(4));
        assert_eq!(b.remove_mesh(in_a), Ok(()), "not detected");
        assert!(a.mesh(in_a).is_some());
    }

    #[test]
    fn a_scoped_handle_of_another_scene_is_refused() {
        let (mut a, mut b) = (Scene::new(), Scene::new());
        let in_a = a.add_mesh(primitives::triangle()).unwrap();
        b.add_mesh(primitives::triangle()).unwrap();
        let scoped = a.scoped(in_a);
        assert_eq!(b.resolve(scoped), Err(SceneError::ForeignHandle));
        assert_eq!(scoped.handle(), in_a);
        // Built-in shaders exist in every scene, and are still scene-scoped.
        let unlit = a.scoped(ShaderHandle::UNLIT);
        assert_eq!(b.resolve(unlit), Err(SceneError::ForeignHandle));
        assert_eq!(
            SceneError::ForeignHandle.to_string(),
            "the handle belongs to another scene"
        );
    }

    #[test]
    fn a_scoped_handle_resolves_in_its_own_scene() {
        let mut a = Scene::new();
        let mesh = a.add_mesh(primitives::triangle()).unwrap();
        let material = a
            .add_material(Material::unlit(engine_core::Color::RED))
            .unwrap();
        assert_eq!(a.resolve(a.scoped(mesh)), Ok(mesh));
        assert_eq!(a.resolve(a.scoped(material)), Ok(material));
        // Resolving says nothing about liveness: a removed resource's handle
        // resolves, and is then stale where it is used.
        a.remove_mesh(mesh).unwrap();
        let stale = a.resolve(a.scoped(mesh)).unwrap();
        assert_eq!(a.remove_mesh(stale), Err(SceneError::StaleHandle));
    }
}
