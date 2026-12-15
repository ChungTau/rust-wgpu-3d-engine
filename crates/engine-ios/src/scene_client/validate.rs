//! [`ClientError`], and the checks that the client makes on the CPU before it sends anything.
use std::fmt;

use engine_core::glam::Mat4;
use engine_core::{Camera, Color, LocalLight, Projection};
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
    /// The commands waiting for the render thread already take up `queued` bytes, and this one
    /// would go beyond the client's queue limit, `limit` bytes
    /// ([`SceneClient::set_queue_limit`](super::SceneClient::set_queue_limit)). Nothing was
    /// sent and nothing changed: try again once the render thread has applied what waits (a
    /// frame, or any pass of the render thread, applies commands).
    Busy {
        /// Bytes of commands waiting when the change was refused.
        queued: u64,
        /// The client's queue limit.
        limit: u64,
    },
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle(kind) => write!(f, "not a live {kind} of this scene"),
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::InvalidData(message) => write!(f, "invalid data: {message}"),
            Self::Shader(error) => error.fmt(f),
            Self::Busy { queued, limit } => write!(
                f,
                "busy: {queued} bytes of commands wait for the render thread and the limit is \
                 {limit}; try again once they are applied"
            ),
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

/// Checks a local light and returns it with its spot direction normalised: a finite position, a
/// finite, non-negative colour and intensity, a finite positive range, and for a spot light a
/// finite non-zero direction and finite angles with `0 <= inner <= outer <= pi/2`.
pub(super) fn check_light(light: &LocalLight) -> Result<LocalLight, ClientError> {
    let rgb = [light.color.r, light.color.g, light.color.b];
    if !light.position.is_finite() {
        return Err(argument("the light's position is not finite"));
    }
    if !finite(&rgb) || rgb.iter().any(|c| *c < 0.0) {
        return Err(argument(
            "the light's colour must be finite and not negative",
        ));
    }
    if !light.intensity.is_finite() || light.intensity < 0.0 {
        return Err(argument(
            "the light's intensity must be finite and not negative",
        ));
    }
    if !light.range.is_finite() || light.range <= 0.0 {
        return Err(argument("the light's range must be positive and finite"));
    }
    let mut checked = *light;
    if let Some(cone) = &mut checked.spot {
        let Some(direction) = cone
            .direction
            .is_finite()
            .then(|| cone.direction.try_normalize())
            .flatten()
        else {
            return Err(argument(
                "the spot light's direction must be finite and not zero",
            ));
        };
        let (inner, outer) = (cone.inner_angle, cone.outer_angle);
        let angles = finite(&[inner, outer])
            && inner >= 0.0
            && inner <= outer
            && outer <= std::f32::consts::FRAC_PI_2;
        if !angles {
            return Err(argument(
                "the spot light's angles must satisfy 0 <= inner <= outer <= pi/2",
            ));
        }
        cone.direction = direction;
    }
    Ok(checked)
}
