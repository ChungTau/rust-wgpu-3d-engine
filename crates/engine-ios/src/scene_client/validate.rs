//! [`ClientError`], and the checks that the client makes on the CPU before it sends anything.
use std::fmt;

use engine_core::glam::Mat4;
use engine_core::{Camera, Color, Projection};
use engine_render::ShaderError;

/// Why the client refused a change. Nothing was sent.
#[derive(Clone, Debug, PartialEq)]
pub enum ClientError {
    /// The id is not one of this client's live resources of that kind.
    InvalidHandle(&'static str),
    /// A value is out of range or inconsistent.
    InvalidArgument(String),
    /// Mesh, image or material data failed validation.
    InvalidData(String),
    /// The WGSL source failed validation.
    Shader(ShaderError),
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle(kind) => write!(f, "not a live {kind} of this scene"),
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::InvalidData(message) => write!(f, "invalid data: {message}"),
            Self::Shader(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ClientError {}

pub(super) fn argument(message: impl Into<String>) -> ClientError {
    ClientError::InvalidArgument(message.into())
}

pub(super) fn data(message: impl fmt::Display) -> ClientError {
    ClientError::InvalidData(message.to_string())
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

pub(super) fn finite_color(color: Color) -> bool {
    finite(&[color.r, color.g, color.b, color.a])
}

pub(super) fn finite_matrix(matrix: &Mat4) -> bool {
    finite(&matrix.to_cols_array())
}

/// Checks what a camera's projection needs to be usable.
pub(super) fn check_camera(camera: &Camera) -> Result<(), ClientError> {
    let t = &camera.transform;
    let placed = t.translation.is_finite() && t.rotation.is_finite() && t.scale.is_finite();
    if !placed {
        return Err(argument("the camera transform is not finite"));
    }
    match camera.projection {
        Projection::Perspective { fov_y, near, far } => {
            let ok = finite(&[fov_y, near, far])
                && fov_y > 0.0
                && fov_y < std::f32::consts::PI
                && near > 0.0
                && far > near;
            ok.then_some(())
                .ok_or_else(|| argument("perspective: 0 < fov_y < pi and 0 < near < far"))
        }
        Projection::Orthographic { height, near, far } => {
            let ok = finite(&[height, near, far]) && height > 0.0 && far > near;
            ok.then_some(())
                .ok_or_else(|| argument("orthographic: height > 0 and near < far"))
        }
    }
}
