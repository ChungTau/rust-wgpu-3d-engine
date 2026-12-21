//! Observe positional I/O at the backing source boundary.

use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use engine_render::streaming::{Source, SourceId};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Read {
    pub source: SourceId,
    pub range: Range<u64>,
    pub result: Result<(), io::ErrorKind>,
}

#[derive(Clone, Default)]
pub struct ReadLog(Arc<Mutex<Vec<Read>>>);

impl ReadLog {
    pub fn snapshot(&self) -> Vec<Read> {
        self.0.lock().unwrap().clone()
    }
}

pub struct ObservedSource<S> {
    source: S,
    log: ReadLog,
}

impl<S: Source> ObservedSource<S> {
    pub fn new(source: S) -> (Self, ReadLog) {
        let log = ReadLog::default();
        (
            Self {
                source,
                log: log.clone(),
            },
            log,
        )
    }
}

impl<S: Source> Source for ObservedSource<S> {
    fn id(&self) -> SourceId {
        self.source.id()
    }

    fn len(&self) -> u64 {
        self.source.len()
    }

    fn external_bytes(&self) -> u64 {
        self.source.external_bytes()
    }

    fn supports_read_ahead(&self) -> bool {
        self.source.supports_read_ahead()
    }

    fn validate_read_ahead(&self) -> io::Result<()> {
        self.source.validate_read_ahead()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let result = self.source.read_exact_at(offset, dst);
        self.log.0.lock().unwrap().push(Read {
            source: self.source.id(),
            range: offset..offset.saturating_add(dst.len() as u64),
            result: result.as_ref().map(|_| ()).map_err(io::Error::kind),
        });
        result
    }
}
