//! # engine-core
//!
//! The platform-independent, GPU-free foundation of a lightweight, modular,
//! rendering-only 3D engine built on [wgpu](https://wgpu.rs).
//!
//! This crate contains everything a renderer needs that does *not* touch the
//! GPU or any platform API:
//!
//! * **Math** — [`Transform`], bounding volumes ([`Aabb`], [`BoundingSphere`]),
//!   [`Ray`] intersection tests and the engine's coordinate conventions
//!   ([`coords`]). Vector and matrix types come from [`glam`], which is
//!   re-exported.
//! * **Camera** — [`Camera`] with perspective / orthographic [`Projection`],
//!   projection and unprojection helpers, and a platform-neutral
//!   [`OrbitController`] driven by plain deltas (never touches or gestures).
//! * **Geometry data** — CPU-side [`MeshData`] with arbitrary
//!   [`VertexLayout`]s, a [`MeshBuilder`] for separate attribute streams,
//!   procedural [`primitives`] and procedural [`ImageData`] textures.
//! * **Assets** — the [`ModelLoader`] extension trait and its plain-data output
//!   ([`ModelData`]). An optional glTF loader is available behind the `gltf`
//!   cargo feature.
//! * **Frame scheduling** — [`FrameScheduler`], pure logic deciding whether a
//!   frame should be rendered (continuous vs. on-demand rendering, pacing,
//!   pausing), so a static scene stops submitting GPU work entirely.
//!
//! ## Scope
//!
//! The engine is deliberately *rendering only*. This crate contains no
//! animation, skeleton, scene-graph-behaviour, physics or game concepts; it
//! models generic math, cameras, geometry data and frame scheduling only.
//! Applications attach their own meaning to geometry (for example through
//! [`VertexSemantic::Custom`] attributes, to which the engine assigns no
//! meaning).
//!
//! ## Conventions
//!
//! Right-handed, +Y up, camera looking down −Z, column-vector matrices,
//! clip-space depth 0..1, counter-clockwise front faces, radians, linear
//! colours. See [`coords`] for the complete list.
//!
//! ## Cargo features
//!
//! * `gltf` (off by default) — enables `GltfLoader` in the `gltf_loader`
//!   module, a [`ModelLoader`] for binary and embedded glTF 2.0 files.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use glam;

pub mod asset;
pub mod bounds;
pub mod camera;
pub mod color;
pub mod coords;
pub mod environment;
pub mod frame;
pub mod frustum;
#[cfg(feature = "gltf")]
pub mod gltf_loader;
pub mod half;
pub mod image;
pub mod light;
pub mod mesh;
pub mod orbit;
pub mod primitives;
pub mod ray;
mod source_fingerprint;
pub mod transform;

/// Re-exports of the [`glam`] math types used throughout the engine.
pub mod math {
    pub use glam::{Affine3A, EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
}

pub use asset::{AlphaMode, AssetError, MaterialDesc, ModelData, ModelLoader, ModelPrimitive};
pub use bounds::{Aabb, BoundingSphere};
pub use camera::{Camera, Projection};
pub use color::Color;
pub use coords::{CoordinateSystem, Handedness, UpAxis, Viewport};
pub use environment::{ShIrradiance, SkyGradient};
pub use frame::{FrameDecision, FramePacing, FrameScheduler, FrameStats, RenderMode};
pub use frustum::Frustum;
#[cfg(feature = "gltf")]
pub use gltf_loader::{GltfLimits, GltfLoader, GltfResourceLimits};
pub use image::{GradientDirection, ImageData, ImageError, PixelFormat};
pub use light::{AmbientLight, DirectionalLight, LocalLight, SpotCone, LOCAL_LIGHT_MIN_DISTANCE};
pub use mesh::{
    IndexFormat, Indices, MeshBuilder, MeshData, MeshError, PrimitiveTopology, StandardVertex,
    VertexAttribute, VertexFormat, VertexLayout, VertexLayoutBuilder, VertexSemantic,
};
pub use orbit::OrbitController;
pub use ray::Ray;
pub use transform::Transform;

/// Convenient glob import of the most commonly used types.
///
/// ```
/// use engine_core::prelude::*;
///
/// let camera = Camera::perspective(60f32.to_radians(), 0.1, 100.0);
/// let cube = primitives::cube(1.0);
/// assert!(cube.validate().is_ok());
/// assert_eq!(camera.position(), Vec3::ZERO);
/// ```
pub mod prelude {
    pub use crate::asset::{
        AlphaMode, AssetError, MaterialDesc, ModelData, ModelLoader, ModelPrimitive,
    };
    pub use crate::bounds::{Aabb, BoundingSphere};
    pub use crate::camera::{Camera, Projection};
    pub use crate::color::Color;
    pub use crate::coords::{CoordinateSystem, Handedness, UpAxis, Viewport};
    pub use crate::frame::{FrameDecision, FramePacing, FrameScheduler, FrameStats, RenderMode};
    #[cfg(feature = "gltf")]
    pub use crate::gltf_loader::{GltfLimits, GltfLoader, GltfResourceLimits};
    pub use crate::image::{GradientDirection, ImageData, ImageError, PixelFormat};
    pub use crate::light::{AmbientLight, DirectionalLight, LocalLight};
    pub use crate::math::*;
    pub use crate::mesh::{
        IndexFormat, Indices, MeshBuilder, MeshData, MeshError, PrimitiveTopology, StandardVertex,
        VertexAttribute, VertexFormat, VertexLayout, VertexLayoutBuilder, VertexSemantic,
    };
    pub use crate::orbit::OrbitController;
    pub use crate::primitives;
    pub use crate::ray::Ray;
    pub use crate::transform::Transform;
}

/// Shared floating-point helpers for unit tests.
#[cfg(test)]
pub(crate) mod test_util {
    use glam::{Mat4, Vec2, Vec3};

    /// Default tolerance for float comparisons in tests.
    pub const EPS: f32 = 1e-5;

    #[track_caller]
    pub fn assert_f32(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() <= eps, "expected {b}, got {a} (eps {eps})");
    }

    #[track_caller]
    pub fn assert_vec2(a: Vec2, b: Vec2, eps: f32) {
        assert!(
            a.abs_diff_eq(b, eps),
            "expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    #[track_caller]
    pub fn assert_vec3(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            a.abs_diff_eq(b, eps),
            "expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    #[track_caller]
    pub fn assert_mat4(a: Mat4, b: Mat4, eps: f32) {
        assert!(
            a.abs_diff_eq(b, eps),
            "expected {b:?}, got {a:?} (eps {eps})"
        );
    }
}
