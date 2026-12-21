//! The ids of a scene's resources: one type per kind, allocated on the UI thread from one
//! process-wide counter, with the kind in the top byte.
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(doc)]
use super::SceneClient;

/// Bits of an id that hold its kind.
pub(super) const KIND_SHIFT: u32 = 56;
/// The counter behind every id of the process: ids are never reused, and ids of different
/// clients never collide.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// What an id names, kept in its top byte so that an id of one kind is never taken for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(super) enum Kind {
    Mesh = 1,
    Texture = 2,
    Buffer = 3,
    Shader = 4,
    Material = 5,
    Node = 6,
    Light = 7,
}

pub(super) fn allocate(kind: Kind) -> u64 {
    let counter = NEXT_ID.fetch_add(1, Ordering::Relaxed) & ((1 << KIND_SHIFT) - 1);
    ((kind as u64) << KIND_SHIFT) | counter
}

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        ///
        /// Allocated by a [`SceneClient`], never 0 and never reused within the process. Only the
        /// client that allocated it accepts it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub(super) u64);

        impl $name {
            /// The raw value, for foreign interfaces.
            pub const fn get(self) -> u64 {
                self.0
            }

            /// An id from a raw value. One that no client allocated is simply unknown.
            pub const fn from_raw(raw: u64) -> Self {
                Self(raw)
            }
        }
    };
}

define_id!(
    /// Names a mesh of a scene.
    MeshId
);
define_id!(
    /// Names a texture of a scene.
    TextureId
);
define_id!(
    /// Names an application storage buffer of a scene.
    BufferId
);
define_id!(
    /// Names a shader of a scene.
    ShaderId
);
define_id!(
    /// Names a material of a scene.
    MaterialId
);
define_id!(
    /// Names a node of a scene.
    NodeId
);
define_id!(
    /// Names a local (point or spot) light of a scene.
    LightId
);

impl ShaderId {
    /// The built-in unlit shader, in every scene.
    pub const UNLIT: Self = Self(0xFFFF_FFFF_0000_0001);
    /// The built-in lit shader, in every scene.
    pub const STANDARD: Self = Self(0xFFFF_FFFF_0000_0002);

    /// The built-in metallic-roughness shader, in every scene.
    pub const PBR: Self = Self(0xFFFF_FFFF_0000_0003);

    /// Whether this is one of the built-in shaders.
    pub const fn is_builtin(self) -> bool {
        self.0 == Self::UNLIT.0 || self.0 == Self::STANDARD.0 || self.0 == Self::PBR.0
    }
}
