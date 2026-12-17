//! Scene resources: shaders, meshes, textures, buffers, materials, nodes and local lights. UI
//! thread.
//!
//! Every function copies what it is given, validates it on the calling thread (so data errors
//! are reported synchronously) and queues the change for the render thread.
//!
//! One file per kind of resource: `shader`, `mesh` (and `primitive`, the procedural meshes),
//! `texture`, `buffer`, `material`, `node` and `light`. The limits and the checks every kind
//! shares are here.
use engine_core::Color;

use crate::guard::{bad_handle, Outcome};
use crate::types::W3DEngine;

mod buffer;
mod light;
mod material;
mod mesh;
mod node;
mod primitive;
mod shader;
mod texture;

pub use buffer::*;
pub use light::*;
pub use material::*;
pub use mesh::*;
pub use node::*;
pub use primitive::*;
pub use shader::*;
pub use texture::*;

#[cfg(test)]
pub(crate) use mesh::tests::counted;

/// The most vertex or index bytes one mesh may have.
pub const MAX_MESH_BYTES: usize = 256 << 20;
/// The most attributes of one vertex layout.
pub const MAX_ATTRIBUTES: u32 = 16;
/// The most bytes of WGSL source.
pub const MAX_SHADER_SOURCE: usize = 4 << 20;
/// The most bytes of a material's uniform block.
pub const MAX_PARAMS: usize = 256;
/// The most instances of one node.
pub const MAX_INSTANCES: u32 = 1 << 20;

/// The most levels of detail `w3d_node_set_lod` takes for one node.
pub const MAX_LOD_LEVELS: u32 = 64;

pub(crate) fn engine_handle(engine: W3DEngine) -> Outcome {
    if engine == 0 {
        Err(bad_handle("engine"))
    } else {
        Ok(())
    }
}

fn nonzero(handle: u64, what: &str) -> Outcome {
    if handle == 0 {
        Err(bad_handle(what))
    } else {
        Ok(())
    }
}

/// A linear colour from four floats.
fn rgba([r, g, b, a]: [f32; 4]) -> Color {
    Color::new(r, g, b, a)
}
