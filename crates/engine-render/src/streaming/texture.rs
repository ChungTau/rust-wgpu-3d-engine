//! Asynchronous loading and scene installation of assets from cooked packs.

mod asset;
mod demand;
mod load;
mod selection;
mod stats;

pub(crate) use asset::{AssetCharge, CookedInstall, placeholder_format};
pub use asset::{CookedAsset, CookedInstance};
pub(crate) use demand::{Coverage, ReadyChain};
pub(crate) use load::TextureRuntime;
#[cfg(test)]
pub(crate) use load::tests::test_mesh_asset;
pub use stats::{
    Rejection, ResidentImage, ResidentInfo, TextureFailure, TextureState, TextureStats,
};

use std::fmt;

use super::{
    SourceId, StreamError, geometry::GeometryLimits, manifest, session::OwnerId,
    session::SessionError,
};
use crate::SceneError;

/// Identity of one load on one renderer and scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssetTicket {
    owner: OwnerId,
    scene: u64,
    device_generation: u64,
    serial: u64,
    slot: u32,
}

impl AssetTicket {
    /// Renderer which submitted this load.
    pub fn owner(self) -> OwnerId {
        self.owner
    }

    /// Identity of the Scene supplied at request time.
    pub fn scene_id(self) -> u64 {
        self.scene
    }

    /// Renderer device generation targeted by this load.
    pub fn device_generation(self) -> u64 {
        self.device_generation
    }

    /// Serial number of the load within this renderer generation.
    pub fn serial(self) -> u64 {
        self.serial
    }
}

/// Policy for staging native compressed mip promotions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum MipReuse {
    /// Upload every level using the existing complete-chain path.
    #[default]
    FullUpload,
    /// Copy verified compressed suffixes when device capabilities and residency permit.
    CompressedSuffix,
}

/// Bounds for cooked assets, detached CPU data and GPU streaming.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TextureLimits {
    /// Structural bounds for typed asset pages.
    pub manifest: manifest::Limits,
    /// Additional limits for paged geometry, intersected with the host limits.
    pub geometry: GeometryLimits,
    /// Maximum outstanding asset loads per renderer and installs per Scene.
    pub max_assets: u32,
    /// Maximum logical texture count.
    pub max_textures: u32,
    /// Maximum authored material count.
    pub max_materials: u32,
    /// Detached CPU bytes, including asset decode and installation.
    pub max_retained_bytes: u64,
    /// Maximum tight bytes in an indivisible physical texture chain.
    pub max_chain_bytes: u64,
    /// Maximum body bytes of any cooked pack page.
    pub max_page_bytes: u64,
    /// Maximum bytes admitted for one texture upload or cooked scene install.
    pub max_upload_bytes: u64,
    /// Optional GPU reuse for native compressed mip promotions.
    pub mip_reuse: MipReuse,
    /// Maximum texture replacement candidates per frame.
    pub max_candidates_per_frame: u32,
    /// Maximum draw traversal and placement observations per cooked view service step.
    pub max_view_samples: u32,
    /// Maximum concurrent view demand histories.
    pub max_views: u32,
}

impl Default for TextureLimits {
    fn default() -> Self {
        Self {
            manifest: manifest::Limits {
                max_manifest_bytes: 1 << 20,
                max_geometry_bytes: 8 << 20,
                max_meshes: 1024,
                max_primitives: 4096,
                max_textures: 128,
                max_materials: 512,
                ..manifest::Limits::default()
            },
            geometry: GeometryLimits::default(),
            max_assets: 8,
            max_textures: 128,
            max_materials: 512,
            max_retained_bytes: 64 << 20,
            max_chain_bytes: 16 << 20,
            max_page_bytes: 16 << 20,
            max_upload_bytes: 16 << 20,
            mip_reuse: MipReuse::default(),
            max_candidates_per_frame: 4,
            max_view_samples: 4096,
            max_views: 4,
        }
    }
}

impl TextureLimits {
    pub(crate) fn checked(mut self, ceiling: u64) -> Result<Self, CookedError> {
        const MAX_ASSETS: u32 = 1024;
        if ceiling == 0
            || !(1..=MAX_ASSETS).contains(&self.max_assets)
            || self.max_textures == 0
            || self.max_materials == 0
            || self.max_retained_bytes == 0
            || self.max_chain_bytes == 0
            || self.max_page_bytes == 0
            || self.max_upload_bytes == 0
            || self.max_candidates_per_frame == 0
            || self.max_view_samples == 0
            || self.max_views == 0
            || self.manifest.max_manifest_bytes == 0
            || self.manifest.max_geometry_bytes == 0
        {
            return Err(CookedError::InvalidLimits);
        }
        self.max_page_bytes = self.max_page_bytes.min(ceiling);
        self.max_upload_bytes = self.max_upload_bytes.min(ceiling);
        self.max_chain_bytes = self.max_chain_bytes.min(self.max_upload_bytes);
        self.manifest.max_textures = self.manifest.max_textures.min(self.max_textures);
        self.manifest.max_materials = self.manifest.max_materials.min(self.max_materials);
        let embedded = self.geometry.manifest;
        let host = self.manifest;
        self.geometry.manifest.max_geometry_bytes =
            embedded.max_geometry_bytes.min(host.max_geometry_bytes);
        self.geometry.manifest.max_meshes = embedded.max_meshes.min(host.max_meshes);
        self.geometry.manifest.max_primitives = embedded.max_primitives.min(host.max_primitives);
        self.geometry.manifest.max_label_bytes = embedded.max_label_bytes.min(host.max_label_bytes);
        self.geometry.max_index_bytes = self.geometry.max_index_bytes.min(self.max_page_bytes);
        self.geometry.max_page_bytes = self.geometry.max_page_bytes.min(self.max_page_bytes);
        Ok(self)
    }
}

/// Rejection of an asset load, installation or streamed texture operation.
#[derive(Debug)]
#[non_exhaustive]
pub enum CookedError {
    /// Streaming session rejected an operation.
    Session(SessionError),
    /// Worker or source failure.
    Scheduler(StreamError),
    /// Manifest or geometry failed typed validation.
    Manifest(manifest::Error),
    /// Scene rejected a resource.
    Scene(SceneError),
    /// The configured bounds cannot support cooked streaming.
    InvalidLimits,
    /// The ticket belongs to another renderer.
    WrongOwner,
    /// The ticket was cancelled, consumed, or invalidated.
    StaleTicket,
    /// The target Scene, generation or authored data changed.
    StaleTarget,
    /// The source is absent, closed or belongs to a different registration.
    UnavailableSource(SourceId),
    /// An indivisible page, allocation or upload cannot fit the configured bound.
    TooLarge(&'static str),
    /// The device and sampling path cannot use any of the available variants.
    NoUsableVariant,
}

impl fmt::Display for CookedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(error) => error.fmt(f),
            Self::Scheduler(error) => error.fmt(f),
            Self::Manifest(error) => error.fmt(f),
            Self::Scene(error) => error.fmt(f),
            Self::InvalidLimits => f.write_str("invalid cooked streaming limits"),
            Self::WrongOwner => f.write_str("cooked ticket belongs to another renderer"),
            Self::StaleTicket => f.write_str("cooked ticket is stale"),
            Self::StaleTarget => f.write_str("cooked target changed"),
            Self::UnavailableSource(source) => write!(f, "unavailable cooked source {source:?}"),
            Self::TooLarge(what) => write!(f, "cooked {what} exceeds the permanent limit"),
            Self::NoUsableVariant => f.write_str("no usable cooked texture variant"),
        }
    }
}

impl std::error::Error for CookedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Session(error) => Some(error),
            Self::Scheduler(error) => Some(error),
            Self::Manifest(error) => Some(error),
            Self::Scene(error) => Some(error),
            _ => None,
        }
    }
}

macro_rules! cooked_error_from {
    ($from:ty, $variant:ident) => {
        impl From<$from> for CookedError {
            fn from(error: $from) -> Self {
                Self::$variant(error)
            }
        }
    };
}

cooked_error_from!(SessionError, Session);
cooked_error_from!(StreamError, Scheduler);
cooked_error_from!(manifest::Error, Manifest);
cooked_error_from!(SceneError, Scene);
