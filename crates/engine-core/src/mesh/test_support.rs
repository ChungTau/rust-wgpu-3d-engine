//! Fixtures shared by the mesh unit tests.

use super::MeshBuilder;

pub(super) fn triangle_builder() -> MeshBuilder {
    MeshBuilder::new().positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
}

pub(super) fn quad_positions() -> [[f32; 3]; 4] {
    [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ]
}
