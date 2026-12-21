//! Bounded random-access asset packs and the interfaces used to stream them.

pub mod budget;
pub mod cluster;
pub mod codec;
pub mod geometry;
pub mod ktx2;
pub mod manifest;
mod pack;
pub mod scheduler;
pub mod session;
mod source;
pub mod texture;

pub use budget::{Budget, Cost, LedgerAccounting, LimitError, Reservation};
pub use pack::{
    Entry, Pack, PackError, PackLimits, PackPayload, PackWriter, PageSpec, PayloadMeta,
    write_pack_atomic,
};
pub use scheduler::{
    Consumer, ConsumerId, DrainReport, Event, PageLease, Priority, PriorityClass, ReadAheadStats,
    ReadRange, RequestId, SourceStatus, StreamError, StreamHub, StreamLimits, StreamStats,
    TargetStamp,
};
pub use session::SessionAccounting;
pub use source::{FileSource, MemorySource, Source};

/// The content address of one immutable resource part within a pack.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Key {
    /// Asset identifier within the source namespace.
    pub asset: u64,
    /// Logical revision of the asset.
    pub revision: u64,
    /// Encoding or platform variant of the resource.
    pub variant: u32,
    /// Application-defined payload kind.
    pub kind: u16,
    /// Mip level, geometry page, or other part within the variant.
    pub part: u32,
}

/// Identity of one immutable view of a random-access source.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SourceId {
    /// Caller-assigned namespace that distinguishes independent sources.
    pub namespace: u64,
    /// Version that changes whenever bytes in the namespace change.
    pub version: u64,
}

/// A content address that can be compared across sources.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResourceKey {
    /// Versioned identity of the source that owns the content.
    pub source: SourceId,
    /// Address inside that source.
    pub key: Key,
}
