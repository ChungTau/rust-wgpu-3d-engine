//! The extensible asset-loading interface.
//!
//! The core crate defines *what* a loaded model looks like ([`ModelData`]:
//! static meshes, simple materials and images) and *how* loaders plug in
//! ([`ModelLoader`]), but contains no file formats itself. Applications
//! implement [`ModelLoader`] for their own formats; an optional glTF loader
//! is provided behind the `gltf` cargo feature.
//!
//! ```
//! use engine_core::asset::{AssetError, ModelData, ModelLoader, ModelPrimitive};
//! use engine_core::primitives;
//!
//! /// A toy "format": the byte count selects a cube size.
//! struct CubeLoader;
//!
//! impl ModelLoader for CubeLoader {
//!     fn load(&self, bytes: &[u8]) -> Result<ModelData, AssetError> {
//!         if bytes.is_empty() {
//!             return Err(AssetError::Parse("empty input".into()));
//!         }
//!         Ok(ModelData {
//!             primitives: vec![ModelPrimitive::new(primitives::cube(bytes.len() as f32))],
//!             ..ModelData::default()
//!         })
//!     }
//!
//!     fn extensions(&self) -> &[&str] {
//!         &["cube"]
//!     }
//! }
//!
//! let model = CubeLoader.load(&[0; 2]).unwrap();
//! assert_eq!(model.bounds().size().x, 2.0);
//! assert!(CubeLoader.supports_extension(".CUBE"));
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use glam::Mat4;

use crate::bounds::Aabb;
use crate::color::Color;
use crate::image::{ImageData, ImageError};
use crate::mesh::{MeshData, MeshError};

/// How a material's alpha is interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum AlphaMode {
    /// Alpha is ignored; the surface is fully opaque.
    #[default]
    Opaque,
    /// Fragments with alpha below the cutoff are discarded, others are
    /// opaque.
    Mask(f32),
    /// Alpha blending ("over" compositing).
    Blend,
}

/// A simple, renderer-agnostic material description.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialDesc {
    /// Optional name from the source asset.
    pub name: Option<String>,
    /// Linear base colour factor (multiplied with the texture and vertex
    /// colour).
    pub base_color: Color,
    /// Index into [`ModelData::images`] of the base colour texture
    /// (sRGB-encoded colour).
    pub base_color_texture: Option<usize>,
    /// Render both faces (disables back-face culling).
    pub double_sided: bool,
    /// Alpha interpretation.
    pub alpha_mode: AlphaMode,
    /// Metalness factor, 0 (dielectric) to 1 (metal), multiplied with the
    /// blue channel of `metallic_roughness_texture`.
    pub metallic: f32,
    /// Perceptual roughness factor, 0 (mirror) to 1 (fully rough),
    /// multiplied with the green channel of `metallic_roughness_texture`.
    pub roughness: f32,
    /// Index into [`ModelData::images`] of the metallic-roughness texture
    /// (linear data: green = roughness, blue = metalness).
    pub metallic_roughness_texture: Option<usize>,
    /// Index into [`ModelData::images`] of the tangent-space normal map
    /// (linear data).
    pub normal_texture: Option<usize>,
    /// Scale of the normal map's X and Y.
    pub normal_scale: f32,
    /// Index into [`ModelData::images`] of the ambient occlusion texture
    /// (linear data, red channel).
    pub occlusion_texture: Option<usize>,
    /// How much the occlusion texture darkens ambient light, 0 to 1.
    pub occlusion_strength: f32,
    /// Linear emitted colour (alpha ignored).
    pub emissive: Color,
}

impl Default for MaterialDesc {
    /// Opaque, single-sided, untextured white; a fully rough dielectric
    /// without emission.
    fn default() -> Self {
        Self {
            name: None,
            base_color: Color::WHITE,
            base_color_texture: None,
            double_sided: false,
            alpha_mode: AlphaMode::Opaque,
            metallic: 0.0,
            roughness: 1.0,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive: Color::BLACK,
        }
    }
}

/// One drawable piece of a model: a mesh, its material and its placement.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelPrimitive {
    /// The geometry, which may be shared with other primitives.
    pub mesh: Arc<MeshData>,
    /// Index into [`ModelData::materials`], or `None` for the default
    /// material.
    pub material: Option<usize>,
    /// Model-space placement of the mesh. A full matrix (rather than a
    /// [`Transform`](crate::Transform)) because flattened hierarchies may
    /// contain shear.
    pub transform: Mat4,
    /// Optional name from the source asset.
    pub name: Option<String>,
}

impl ModelPrimitive {
    /// Wraps a mesh with the identity transform and the default material.
    pub fn new(mesh: impl Into<Arc<MeshData>>) -> Self {
        Self {
            mesh: mesh.into(),
            material: None,
            transform: Mat4::IDENTITY,
            name: None,
        }
    }

    /// The mesh bounds after applying [`ModelPrimitive::transform`].
    pub fn bounds(&self) -> Aabb {
        self.mesh.bounds().transformed(&self.transform)
    }
}

/// A loaded model: static primitives plus the materials and images they
/// reference by index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelData {
    /// The drawable primitives.
    pub primitives: Vec<ModelPrimitive>,
    /// Materials referenced by [`ModelPrimitive::material`].
    pub materials: Vec<MaterialDesc>,
    /// Images referenced by the materials' texture indices
    /// ([`MaterialDesc::base_color_texture`] and the others).
    pub images: Vec<ImageData>,
}

impl ModelData {
    /// The union of all primitive bounds in model space
    /// ([`Aabb::EMPTY`] if there are no primitives).
    pub fn bounds(&self) -> Aabb {
        self.bounds_with(MeshData::bounds)
    }

    fn bounds_with(&self, mut local_bounds: impl FnMut(&MeshData) -> Aabb) -> Aabb {
        let mut bounds = HashMap::new();
        self.primitives.iter().fold(Aabb::EMPTY, |acc, primitive| {
            let mesh = &primitive.mesh;
            let local = if self.primitives.len() == 1 || Arc::strong_count(mesh) == 1 {
                local_bounds(mesh)
            } else {
                *bounds
                    .entry(Arc::as_ptr(mesh))
                    .or_insert_with(|| local_bounds(mesh))
            };
            acc.union(&local.transformed(&primitive.transform))
        })
    }

    /// Checks every mesh and image, and that every material and texture
    /// index is in range.
    pub fn validate(&self) -> Result<(), AssetError> {
        self.validate_with(MeshData::validate)
    }

    fn validate_with(
        &self,
        mut validate_mesh: impl FnMut(&MeshData) -> Result<(), MeshError>,
    ) -> Result<(), AssetError> {
        let mut validated = HashSet::new();
        for (index, primitive) in self.primitives.iter().enumerate() {
            let mesh = &primitive.mesh;
            // Each instance retains its own Arc throughout this borrow.
            if self.primitives.len() == 1
                || Arc::strong_count(mesh) == 1
                || validated.insert(Arc::as_ptr(mesh))
            {
                validate_mesh(mesh)?;
            }
            if let Some(material) = primitive.material
                && material >= self.materials.len()
            {
                return Err(AssetError::InvalidMaterialIndex {
                    primitive: index,
                    material,
                    material_count: self.materials.len(),
                });
            }
        }
        for (index, material) in self.materials.iter().enumerate() {
            let textures = [
                material.base_color_texture,
                material.metallic_roughness_texture,
                material.normal_texture,
                material.occlusion_texture,
            ];
            for image in textures.into_iter().flatten() {
                if image >= self.images.len() {
                    return Err(AssetError::InvalidImageIndex {
                        material: index,
                        image,
                        image_count: self.images.len(),
                    });
                }
            }
        }
        for image in &self.images {
            image.validate()?;
        }
        Ok(())
    }
}

/// Errors produced by [`ModelLoader`]s.
#[derive(Debug)]
pub enum AssetError {
    /// The input could not be parsed or decoded.
    Parse(String),
    /// The input is valid but uses a feature the loader does not support.
    Unsupported(String),
    /// The input references an external resource (e.g. a separate file by
    /// URI) that cannot be resolved from an in-memory byte slice.
    ExternalReference(String),
    /// A primitive references a material that does not exist.
    InvalidMaterialIndex {
        /// Index of the primitive.
        primitive: usize,
        /// The material index it references.
        material: usize,
        /// Number of materials.
        material_count: usize,
    },
    /// A material references an image that does not exist.
    InvalidImageIndex {
        /// Index of the material.
        material: usize,
        /// The image index it references.
        image: usize,
        /// Number of images.
        image_count: usize,
    },
    /// Building or validating a mesh failed.
    Mesh(MeshError),
    /// Building or validating an image failed.
    Image(ImageError),
    /// An error from an application-defined loader.
    Custom(Box<dyn std::error::Error + Send + Sync + 'static>),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AssetError::Parse(msg) => write!(f, "failed to parse asset: {msg}"),
            AssetError::Unsupported(msg) => write!(f, "unsupported asset feature: {msg}"),
            AssetError::ExternalReference(uri) => write!(
                f,
                "asset references external resource {uri:?}, which cannot be loaded from bytes"
            ),
            AssetError::InvalidMaterialIndex {
                primitive,
                material,
                material_count,
            } => write!(
                f,
                "primitive {primitive} references material {material}, but there are {material_count} materials"
            ),
            AssetError::InvalidImageIndex {
                material,
                image,
                image_count,
            } => write!(
                f,
                "material {material} references image {image}, but there are {image_count} images"
            ),
            AssetError::Mesh(e) => write!(f, "invalid mesh: {e}"),
            AssetError::Image(e) => write!(f, "invalid image: {e}"),
            AssetError::Custom(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AssetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AssetError::Mesh(e) => Some(e),
            AssetError::Image(e) => Some(e),
            AssetError::Custom(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<MeshError> for AssetError {
    fn from(e: MeshError) -> Self {
        AssetError::Mesh(e)
    }
}

impl From<ImageError> for AssetError {
    fn from(e: ImageError) -> Self {
        AssetError::Image(e)
    }
}

/// A loader turning encoded bytes into [`ModelData`].
///
/// Implement this trait to support your own model formats. Loaders work on
/// in-memory bytes so the core never touches the file system; resolving
/// files, bundles or network resources is up to the application.
pub trait ModelLoader {
    /// Decodes a model from `bytes`.
    fn load(&self, bytes: &[u8]) -> Result<ModelData, AssetError>;

    /// The file extensions (lower case, without the dot) this loader
    /// handles, e.g. `&["glb", "gltf"]`.
    fn extensions(&self) -> &[&str];

    /// Returns `true` if `extension` (case-insensitive, with or without a
    /// leading dot) is one of [`ModelLoader::extensions`].
    fn supports_extension(&self, extension: &str) -> bool {
        let extension = extension.strip_prefix('.').unwrap_or(extension);
        self.extensions()
            .iter()
            .any(|e| e.eq_ignore_ascii_case(extension))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::test_util::*;
    use glam::Vec3;
    use std::error::Error;

    struct Fixed;

    impl ModelLoader for Fixed {
        fn load(&self, bytes: &[u8]) -> Result<ModelData, AssetError> {
            if bytes == b"bad" {
                return Err(AssetError::Custom("custom failure".into()));
            }
            let mut model = ModelData::default();
            let mut primitive = ModelPrimitive::new(primitives::cube(2.0));
            primitive.transform = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
            primitive.material = Some(0);
            model.primitives.push(primitive);
            model
                .primitives
                .push(ModelPrimitive::new(primitives::cube(1.0)));
            model.materials.push(MaterialDesc {
                base_color_texture: Some(0),
                ..MaterialDesc::default()
            });
            model.images.push(ImageData::solid(Color::RED, 1, 1)?);
            Ok(model)
        }

        fn extensions(&self) -> &[&str] {
            &["fix", "fixed"]
        }
    }

    #[test]
    fn loader_trait_and_extensions() {
        let model = Fixed.load(b"ok").unwrap();
        assert!(model.validate().is_ok());
        assert!(Fixed.supports_extension("FIX"));
        assert!(Fixed.supports_extension(".fixed"));
        assert!(!Fixed.supports_extension("glb"));
        let err = Fixed.load(b"bad").unwrap_err();
        assert_eq!(err.to_string(), "custom failure");
        assert!(err.source().is_some());
    }

    #[test]
    fn model_bounds_include_transforms() {
        let model = Fixed.load(b"ok").unwrap();
        let b = model.bounds();
        assert_vec3(b.min, Vec3::new(-0.5, -1.0, -1.0), EPS);
        assert_vec3(b.max, Vec3::new(11.0, 1.0, 1.0), EPS);
        assert!(ModelData::default().bounds().is_empty());
    }

    #[test]
    fn shared_geometry_is_scanned_once_per_borrow() {
        let shared = Arc::new(primitives::cube(2.0));
        let mut model = ModelData::default();
        for count in [1, 100] {
            model.primitives = (0..count)
                .map(|i| {
                    let mut primitive = ModelPrimitive::new(Arc::clone(&shared));
                    primitive.transform = Mat4::from_translation(Vec3::X * i as f32);
                    primitive
                })
                .collect();
            let mut validations = 0;
            model
                .validate_with(|mesh| {
                    validations += 1;
                    mesh.validate()
                })
                .unwrap();
            assert_eq!(validations, 1);
            let mut bound_scans = 0;
            let bounds = model.bounds_with(|mesh| {
                bound_scans += 1;
                mesh.bounds()
            });
            assert_eq!(bound_scans, 1);
            assert_eq!(
                bounds,
                Aabb::new(-Vec3::ONE, Vec3::new(count as f32, 1.0, 1.0))
            );
        }

        // Byte-identical geometry in a different allocation is independent.
        model
            .primitives
            .push(ModelPrimitive::new((*shared).clone()));
        let mut validations = 0;
        model
            .validate_with(|mesh| {
                validations += 1;
                mesh.validate()
            })
            .unwrap();
        assert_eq!(validations, 2);
        let mut bound_scans = 0;
        model.bounds_with(|mesh| {
            bound_scans += 1;
            mesh.bounds()
        });
        assert_eq!(bound_scans, 2);

        // A later call observes changes made through the public data.
        let mut changed = primitives::cube(4.0);
        changed.vertex_count = 0;
        *Arc::get_mut(&mut model.primitives[100].mesh).unwrap() = changed;
        assert_eq!(model.bounds().min, Vec3::splat(-2.0));
        assert!(matches!(
            model.validate(),
            Err(AssetError::Mesh(MeshError::EmptyMesh))
        ));
    }

    #[test]
    fn shared_mesh_does_not_skip_instance_material_or_reorder_errors() {
        let shared = Arc::new(primitives::triangle());
        let mut first = ModelPrimitive::new(Arc::clone(&shared));
        let mut second = ModelPrimitive::new(Arc::clone(&shared));
        second.material = Some(1);
        let mut invalid = primitives::triangle();
        invalid.vertex_count = 0;
        let later = ModelPrimitive::new(invalid);
        let mut model = ModelData {
            primitives: vec![first.clone(), second, later],
            materials: vec![MaterialDesc::default()],
            ..ModelData::default()
        };
        assert!(matches!(
            model.validate(),
            Err(AssetError::InvalidMaterialIndex {
                primitive: 1,
                material: 1,
                material_count: 1
            })
        ));
        first.material = Some(1);
        Arc::make_mut(&mut first.mesh).vertex_count = 0;
        model.primitives[0] = first;
        assert!(matches!(
            model.validate(),
            Err(AssetError::Mesh(MeshError::EmptyMesh))
        ));
    }

    #[test]
    fn validate_catches_bad_indices() {
        let mut model = Fixed.load(b"ok").unwrap();
        model.primitives[1].material = Some(3);
        assert!(matches!(
            model.validate(),
            Err(AssetError::InvalidMaterialIndex {
                primitive: 1,
                material: 3,
                material_count: 1
            })
        ));
        model.primitives[1].material = None;
        model.materials[0].base_color_texture = Some(5);
        assert!(matches!(
            model.validate(),
            Err(AssetError::InvalidImageIndex {
                material: 0,
                image: 5,
                image_count: 1
            })
        ));
        model.materials[0].base_color_texture = None;
        Arc::make_mut(&mut model.primitives[0].mesh).vertex_count = 0;
        let err = model.validate().unwrap_err();
        assert!(matches!(err, AssetError::Mesh(MeshError::EmptyMesh)));
        assert!(err.source().is_some());
        assert!(err.to_string().contains("invalid mesh"));
    }

    #[test]
    fn primitive_from_owned_or_shared_mesh() {
        let shared = Arc::new(primitives::triangle());
        let primitive = ModelPrimitive::new(Arc::clone(&shared));
        assert!(Arc::ptr_eq(&primitive.mesh, &shared));

        let owned = ModelPrimitive::new(primitives::triangle());
        assert!(!Arc::ptr_eq(&primitive.mesh, &owned.mesh));
        assert_eq!(primitive, owned);
    }

    #[test]
    fn defaults() {
        let m = MaterialDesc::default();
        assert_eq!(m.base_color, Color::WHITE);
        assert_eq!(m.alpha_mode, AlphaMode::Opaque);
        assert!(!m.double_sided);
        assert_eq!(AlphaMode::default(), AlphaMode::Opaque);
        let p = ModelPrimitive::new(primitives::triangle());
        assert_eq!(p.transform, Mat4::IDENTITY);
        assert_eq!(p.material, None);
        let e: AssetError = ImageError::ZeroSize {
            width: 0,
            height: 0,
        }
        .into();
        assert!(e.to_string().contains("invalid image"));
        assert!(
            AssetError::ExternalReference("a.bin".into())
                .to_string()
                .contains("a.bin")
        );
    }
}
