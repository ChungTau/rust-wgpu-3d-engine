use std::fmt;
use std::sync::Arc;

use engine_core::PixelFormat;

use crate::streaming::geometry::GeometryIndex;
use crate::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Geometry, GeometryPrimitive, SourcePrecision,
    TextureRole, Transfer,
};
use crate::streaming::{Budget, Consumer, Cost, Reservation, SourceId, StreamError};
use crate::{MaterialHandle, MeshHandle, NodeHandle, Scoped, TextureHandle};

use super::{CookedError, TextureLimits};

pub(crate) fn placeholder_format(texture: &CookedTexture) -> PixelFormat {
    match texture.role {
        TextureRole::EnvironmentHdr => PixelFormat::Rgba16Float,
        TextureRole::AlphaMask | TextureRole::Roughness | TextureRole::Metallic => {
            PixelFormat::R8Unorm
        }
        TextureRole::Height | TextureRole::Displacement => match texture.source_precision {
            SourcePrecision::Unorm(1..=8) => PixelFormat::R8Unorm,
            SourcePrecision::Float(_) => PixelFormat::Rgba16Float,
            SourcePrecision::Unorm(_) => PixelFormat::Rgba8Unorm,
        },
        _ if texture.transfer == Transfer::Srgb => PixelFormat::Rgba8UnormSrgb,
        _ => PixelFormat::Rgba8Unorm,
    }
}

pub(crate) fn cpu(bytes: u64) -> Cost {
    Cost {
        cpu: bytes,
        ..Cost::default()
    }
}

#[derive(Debug)]
pub(crate) struct AssetCharge {
    global: Reservation,
    retained: Reservation,
}

impl AssetCharge {
    pub(crate) fn capture(
        consumer: &Consumer,
        retained: &Budget,
        bytes: u64,
        page_bytes: u64,
        root: bool,
    ) -> Result<Self, StreamError> {
        let local = retained.reserve(cpu(bytes))?;
        let global = consumer.reserve_capture(bytes, page_bytes, root)?;
        Ok(Self {
            global,
            retained: local,
        })
    }

    pub(crate) fn shrink(mut self, bytes: u64) -> Result<Self, CookedError> {
        self.split(bytes)
    }

    pub(crate) fn split(&mut self, bytes: u64) -> Result<Self, CookedError> {
        let cost = cpu(bytes);
        if self.global.cost().checked_sub(cost).is_none()
            || self.retained.cost().checked_sub(cost).is_none()
        {
            return Err(CookedError::TooLarge("decoded allocation"));
        }
        Ok(Self {
            global: self.global.split(cost).map_err(StreamError::from)?,
            retained: self.retained.split(cost).map_err(StreamError::from)?,
        })
    }

    pub(crate) fn into_tokens(self) -> (Reservation, Reservation) {
        (self.global, self.retained)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.global.cost().cpu
    }

    fn reserve(
        global: &Budget,
        retained: &Budget,
        bytes: u64,
        headroom: Cost,
    ) -> Result<Self, CookedError> {
        if global
            .cap()
            .checked_sub(headroom)
            .and_then(|room| room.checked_sub(cpu(bytes)))
            .is_none()
            || bytes > retained.cap().cpu
        {
            return Err(CookedError::TooLarge("scene CPU allocation"));
        }
        Ok(Self {
            retained: retained.reserve(cpu(bytes)).map_err(StreamError::from)?,
            global: global
                .reserve_mandatory(cpu(bytes), headroom)
                .map_err(StreamError::from)?,
        })
    }
}

/// Immutable manifest and geometry metadata or legacy meshes from a registered cooked pack.
#[derive(Clone)]
pub struct CookedAsset(pub(super) Arc<AssetData>);

impl fmt::Debug for CookedAsset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CookedAsset")
            .field("source", &self.source())
            .field("key", &self.key())
            .field("textures", &self.manifest().textures.len())
            .field("materials", &self.manifest().materials.len())
            .finish_non_exhaustive()
    }
}

pub(super) enum AssetGeometry {
    Legacy(Geometry),
    Paged(Box<GeometryIndex>),
}

impl AssetGeometry {
    pub(super) fn primitives(&self) -> &[GeometryPrimitive] {
        match self {
            Self::Legacy(geometry) => geometry.primitives(),
            Self::Paged(index) => index.primitives(),
        }
    }

    pub(super) fn legacy(&self) -> Option<&Geometry> {
        match self {
            Self::Legacy(geometry) => Some(geometry),
            Self::Paged(_) => None,
        }
    }
}

pub(super) struct AssetData {
    pub(super) source: SourceId,
    pub(super) pin: Arc<()>,
    pub(super) manifest: AssetManifest,
    pub(super) geometry: Option<AssetGeometry>,
    pub(super) uv_spans: Vec<Option<[f32; 2]>>,
    pub(super) geometry_upload_bytes: u64,
    pub(super) geometry_charge: Option<Arc<AssetCharge>>,
    pub(super) _manifest_charge: AssetCharge,
    pub(super) global: Budget,
    pub(super) retained: Budget,
    pub(super) scene_headroom: Cost,
    pub(super) limits: TextureLimits,
}

impl CookedAsset {
    /// Immutable source revision used to load this asset.
    pub fn source(&self) -> SourceId {
        self.0.source
    }

    /// Named asset identity inside the source.
    pub fn key(&self) -> AssetKey {
        self.manifest().key
    }

    /// Validated manifest. It does not hold texture page leases.
    pub fn manifest(&self) -> &AssetManifest {
        &self.0.manifest
    }

    /// Original shared mesh table and primitive placements, for scene assets.
    pub(crate) fn geometry(&self) -> Option<&Geometry> {
        self.0.geometry.as_ref()?.legacy()
    }

    /// Metadata for the independently readable geometry pages, when present.
    pub fn geometry_index(&self) -> Option<&GeometryIndex> {
        match self.0.geometry.as_ref()? {
            AssetGeometry::Paged(index) => Some(index),
            AssetGeometry::Legacy(_) => None,
        }
    }

    /// Whether the asset contains index-backed geometry.
    pub fn is_paged(&self) -> bool {
        self.geometry_index().is_some()
    }

    pub(crate) fn primitives(&self) -> &[GeometryPrimitive] {
        self.0
            .geometry
            .as_ref()
            .map_or(&[], AssetGeometry::primitives)
    }

    pub(crate) fn mesh_uv_spans(&self, index: usize) -> Option<[f32; 2]> {
        match self.geometry_index() {
            Some(geometry) => geometry.meshes().get(index)?.uv_span,
            None => self.0.uv_spans.get(index).copied().flatten(),
        }
    }

    /// Bytes of the initial ordinary Scene uploads, including material uniforms
    /// and placeholder textures. Geometry shared by multiple nodes counts once.
    pub fn geometry_upload_bytes(&self) -> u64 {
        self.0.geometry_upload_bytes
    }

    pub(crate) fn check_source(&self, consumer: &Consumer) -> Result<(), CookedError> {
        let pin = consumer
            .pin_source(self.source())
            .map_err(|_| CookedError::UnavailableSource(self.source()))?;
        if !Arc::ptr_eq(&self.0.pin, &pin) {
            return Err(CookedError::UnavailableSource(self.source()));
        }
        Ok(())
    }

    pub(crate) fn limits(&self) -> &TextureLimits {
        &self.0.limits
    }

    pub(crate) fn geometry_charge(&self) -> Option<&Arc<AssetCharge>> {
        self.0.geometry_charge.as_ref()
    }

    pub(crate) fn reserve_scene_cpu(&self, bytes: u64) -> Result<AssetCharge, CookedError> {
        AssetCharge::reserve(
            &self.0.global,
            &self.0.retained,
            bytes,
            self.0.scene_headroom,
        )
    }
}

/// Exact handles issued when an asset was installed into one Scene.
#[derive(Clone, Debug)]
pub struct CookedInstance(pub(crate) Arc<CookedInstall>);

#[derive(Debug)]
pub(crate) struct CookedInstall {
    pub(crate) scene: u64,
    pub(crate) textures: Vec<Scoped<TextureHandle>>,
    pub(crate) materials: Vec<Scoped<MaterialHandle>>,
    pub(crate) meshes: Vec<Scoped<MeshHandle>>,
    pub(crate) nodes: Vec<Scoped<NodeHandle>>,
    pub(crate) _charge: AssetCharge,
}

impl CookedInstance {
    /// Logical textures in manifest order.
    pub fn textures(&self) -> &[Scoped<TextureHandle>] {
        &self.0.textures
    }

    /// Authored materials in manifest order.
    pub fn materials(&self) -> &[Scoped<MaterialHandle>] {
        &self.0.materials
    }

    /// Shared meshes in geometry table order.
    pub fn meshes(&self) -> &[Scoped<MeshHandle>] {
        &self.0.meshes
    }

    /// Primitive nodes in geometry placement order. A preview node is returned
    /// separately by the Scene method that adds it.
    pub fn nodes(&self) -> &[Scoped<NodeHandle>] {
        &self.0.nodes
    }
}
