use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use engine_render::streaming::manifest::{AssetManifest, Limits};
use engine_render::streaming::{FileSource, Pack, PackLimits, Source, SourceId};

use super::{fixture, ASSET, BOUND, SOURCE};

pub(super) struct FixtureFile(PathBuf);

impl FixtureFile {
    pub(super) fn new() -> Self {
        let path = std::env::temp_dir().join(format!("w3d-r7-apple-{}.pack", std::process::id()));
        fixture::write_pack(&path).unwrap();
        Self(path)
    }

    pub(super) fn directory(&self) -> (Pack, AssetManifest) {
        let pack = Pack::open(Arc::new(self.source(SOURCE)), PackLimits::default()).unwrap();
        let manifest = AssetManifest::read(&pack, ASSET, Limits::default()).unwrap();
        (pack, manifest)
    }

    pub(super) fn source(&self, id: SourceId) -> FileSource {
        FileSource::open(id, &self.0).unwrap()
    }
}

impl Drop for FixtureFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Read {
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) supplied: u64,
}

impl Read {
    pub(super) fn complete(offset: u64, bytes: u64) -> Self {
        Self {
            offset,
            bytes,
            supplied: bytes,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct ReadLog(Arc<Mutex<Vec<Read>>>);

impl ReadLog {
    pub(super) fn snapshot(&self) -> Vec<Read> {
        self.0.lock().unwrap().clone()
    }
}

pub(super) struct ReadGate {
    pub(super) entered: Receiver<(u64, u64)>,
    pub(super) release: Sender<()>,
}

struct Gate {
    offsets: Vec<u64>,
    entered: Sender<(u64, u64)>,
    release: Mutex<Receiver<()>>,
    entered_once: AtomicBool,
}

pub(super) struct ObservedSource {
    file: FileSource,
    log: ReadLog,
    gate: Option<Gate>,
    short_at: Option<u64>,
}

impl ObservedSource {
    pub(super) fn new(file: FileSource) -> (Self, ReadLog) {
        let log = ReadLog::default();
        (
            Self {
                file,
                log: log.clone(),
                gate: None,
                short_at: None,
            },
            log,
        )
    }

    pub(super) fn gate(&mut self, offsets: Vec<u64>) -> ReadGate {
        let (entered, reached) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        self.gate = Some(Gate {
            offsets,
            entered,
            release: Mutex::new(proceed),
            entered_once: AtomicBool::new(false),
        });
        ReadGate {
            entered: reached,
            release,
        }
    }

    pub(super) fn short_at(&mut self, offset: u64) {
        self.short_at = Some(offset);
    }
}

impl Source for ObservedSource {
    fn id(&self) -> SourceId {
        self.file.id()
    }

    fn len(&self) -> u64 {
        self.file.len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let bytes = dst.len() as u64;
        if let Some(gate) = self
            .gate
            .as_ref()
            .filter(|gate| gate.offsets.contains(&offset))
        {
            if !gate.entered_once.swap(true, Ordering::Relaxed) {
                let _ = gate.entered.send((offset, bytes));
                gate.release
                    .lock()
                    .unwrap()
                    .recv_timeout(BOUND)
                    .map_err(io::Error::other)?;
            }
        }
        let mut supplied = bytes;
        let result = if Some(offset) == self.short_at {
            let short_len = dst.len() - 1;
            self.file.read_exact_at(offset, &mut dst[..short_len])?;
            supplied -= 1;
            Err(io::ErrorKind::UnexpectedEof.into())
        } else {
            let result = self.file.read_exact_at(offset, dst);
            if result.is_err() {
                supplied = 0;
            }
            result
        };
        self.log.0.lock().unwrap().push(Read {
            offset,
            bytes,
            supplied,
        });
        result
    }
}
