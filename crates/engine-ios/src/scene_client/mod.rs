//! The UI thread's side of a scene drawn through the host: ids, commands, the client that sends
//! them and the inbox that applies them.
//!
//! A [`SceneClient`] lives on the UI thread. It allocates the id of every resource it creates
//! itself, so a creation returns at once, without waiting for the render thread; it validates
//! everything that can be validated on the CPU (mesh layouts and data, image sizes, material
//! limits, WGSL) before it sends anything, so that such errors reach the caller synchronously;
//! and it sends one [`SceneCommand`] per change over a channel, which never blocks and shares no
//! lock with the render thread. The bytes waiting in the channel are counted, and a change that
//! carries data is refused with [`ClientError::Busy`] instead of going beyond the client's
//! queue limit ([`DEFAULT_QUEUE_LIMIT`] unless set).
//!
//! A [`SceneInbox`] owns the [`Scene`] and the receiving end. It applies the commands in the
//! order they were sent and maps the client's ids to the scene's handles. What can only fail
//! there is queued for the UI thread ([`SceneClient::poll_error`]): a mutex-guarded queue that
//! the render thread only ever `try_lock`s, keeping what it could not hand over for later.
//!
//! On Apple platforms [`ScenePainter`](crate::ScenePainter) wraps an inbox and draws it. The
//! client and the inbox themselves are platform independent and tested everywhere.
//!
//! The parts, one file each:
//!
//! * `ids`: the typed ids and the process-wide counter that allocates them.
//! * `spec`: [`MaterialSpec`], [`LodSpec`] and [`ScenePainterConfig`], what a caller describes.
//! * `command`: [`SceneCommand`], one change as it crosses the channel.
//! * `validate`: [`ClientError`] and the CPU-side checks behind it.
//! * `shared`: [`SceneStats`] and the counters and error queue that the two ends share.
//! * `client`: [`SceneClient`], the UI thread's end, and [`scene_channel`].
//! * `inbox`: [`SceneInbox`], the render thread's end: it applies commands and maps ids to
//!   handles.

/// The largest texture side accepted on the UI thread. A device may support less; the render
/// thread reports that through the error queue.
pub const MAX_TEXTURE_SIZE: u32 = 16_384;
/// The largest application storage buffer accepted, in bytes (the guaranteed binding size).
pub const MAX_BUFFER_SIZE: usize = 128 << 20;
/// How many errors wait for the UI thread at most; later ones are counted as dropped.
pub const MAX_QUEUED_ERRORS: usize = 64;
/// Bytes of commands that may wait for the render thread, by default, before a change that
/// carries data is refused with [`ClientError::Busy`]
/// ([`SceneClient::set_queue_limit`] changes it).
pub const DEFAULT_QUEUE_LIMIT: u64 = 512 << 20;

mod client;
mod command;
mod ids;
mod inbox;
mod materials;
mod profile;
mod shared;
mod spec;
mod unlit;
mod validate;

pub use client::{SceneClient, scene_channel};
pub use command::{SceneCommand, SceneHooks};
pub use ids::{BufferId, LightId, MaterialId, MeshId, NodeId, ShaderId, TextureId};
pub use inbox::SceneInbox;
pub use materials::{MaskMaterialSpec, PbrMaterialSpec, TypedMaterialSpec};
#[cfg(target_vendor = "apple")]
pub(crate) use profile::ProfileUpdate;
pub use shared::{SceneQueuePressure, SceneStats};
pub use spec::{LodLevelSpec, LodSpec, MaterialSpec, ScenePainterConfig};
pub use unlit::{StaticUnlitError, StaticUnlitMesh};
pub use validate::ClientError;

#[cfg(doc)]
use engine_render::Scene;

#[cfg(test)]
#[path = "scene_client_tests.rs"]
mod tests;
