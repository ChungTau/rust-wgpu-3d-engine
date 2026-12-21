//! Opt-in offline lighting for static placements.
//!
//! The sidecar contains only immutable CPU assets. Its three layers are
//! ordered day, dusk and night. Colour samples are linear RGB; diffuse
//! samples store irradiance divided by π (white Lambert outgoing radiance).
//! UV1 is normalized across the whole atlas, with (0, 0) at the top left.
//! No scene handles or GPU objects are serialized.

mod asset;
mod bake;
mod lighting;
mod mesh;
mod sidecar;

use std::fmt;

pub use crate::scene::baked::{
    BakedFallback, BakedInstallation, BakedLightingStatus, BakedReceiver,
};
pub use asset::{AtlasChart, BakedAsset, BakedAssetData, BakedPlacement, Uv1Corner, Uv1Triangle};
pub use bake::{BakeConfig, BakeGrid, BakePlacement, BakeProbe, BakeState, BakeTriangle, bake};
pub use lighting::{ProbeBox, ProbeSample, ReflectionProbe, ShGrid, TimeBlend, TimeOfDay};
pub use mesh::{MeshSource, UV1_LOCATION};

/// A sidecar or reference bake was rejected without publishing an asset.
#[derive(Debug)]
pub enum BakedError {
    /// A structural or numeric invariant failed.
    Invalid(&'static str),
    /// Input or worst-case work exceeds an independent safety cap.
    Limit(&'static str),
    /// The live mesh, revision, or world transform differs from the association.
    StaleSource,
    /// An I/O operation failed.
    Io(std::io::Error),
}

impl fmt::Display for BakedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid baked lighting: {reason}"),
            Self::Limit(resource) => write!(f, "baked lighting limit exceeded: {resource}"),
            Self::StaleSource => f.write_str("stale baked mesh or placement"),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BakedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for BakedError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

const MAX_ATLAS_TEXELS: usize = 1 << 20;
pub(crate) const MAX_PLACEMENTS: usize = 512;
const MAX_CHARTS: usize = 2048;
const MAX_TRIANGLES: usize = 8192;
const MAX_ATLAS_WORK: u64 = 16_000_000;
const MAX_SH_CELLS: usize = 4096;
const MAX_PROBES: usize = 32;
const MAX_CUBE_SIDE: u32 = 128;
const MAX_PROBE_TEXELS: usize = 1 << 20;
const MAX_RADIANCE: f32 = 65_504.0;

fn valid_rgb(value: engine_core::glam::Vec3) -> bool {
    use engine_core::glam::Vec3;
    value.is_finite()
        && value.cmpge(Vec3::ZERO).all()
        && value.cmple(Vec3::splat(MAX_RADIANCE)).all()
}
