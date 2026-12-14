//! Generic CPU-side geometry.
//!
//! [`MeshData`] stores interleaved vertex bytes described by a
//! [`VertexLayout`], optional [`Indices`] and a [`PrimitiveTopology`]. The
//! layout is data, not a type: any combination of attributes is possible,
//! including application-defined [`VertexSemantic::Custom`] attributes to
//! which the engine attaches no meaning. A renderer maps the layout 1:1 onto
//! a GPU vertex buffer layout ([`VertexFormat`] names match
//! `wgpu::VertexFormat`).
//!
//! # Standard layout and shader locations
//!
//! [`VertexLayout::standard`] (and the matching [`StandardVertex`] struct)
//! is the layout used by [`primitives`](crate::primitives), the glTF loader
//! and [`MeshBuilder::build_standard`]:
//!
//! | Attribute | Format | Offset | Shader location |
//! |---|---|---|---|
//! | `Position` | `Float32x3` | 0 | [`LOCATION_POSITION`] = 0 |
//! | `Normal` | `Float32x3` | 12 | [`LOCATION_NORMAL`] = 1 |
//! | `TexCoord(0)` | `Float32x2` | 24 | [`LOCATION_TEXCOORD0`] = 2 |
//! | `Color(0)` | `Float32x4` | 32 | [`LOCATION_COLOR0`] = 3 |
//!
//! Stride: 48 bytes. `Tangent` uses [`LOCATION_TANGENT`] = 4 when present.
//! All other semantics must be given an explicit location.

mod access;
mod builder;
mod data;
mod error;
mod format;
mod geometry;
mod indices;
mod layout;
mod standard;

pub use builder::MeshBuilder;
pub use data::MeshData;
pub use error::MeshError;
pub use format::VertexFormat;
pub use indices::{IndexFormat, Indices, PrimitiveTopology};
pub use layout::{
    VertexAttribute, VertexLayout, VertexLayoutBuilder, VertexSemantic, LOCATION_COLOR0,
    LOCATION_NORMAL, LOCATION_POSITION, LOCATION_TANGENT, LOCATION_TEXCOORD0, VERTEX_ALIGNMENT,
};
pub use standard::StandardVertex;

#[cfg(test)]
mod test_support;
