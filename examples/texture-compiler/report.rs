use std::{fmt::Write as _, fs::File, io::Write as _, path::Path};

use crate::{
    contract::{Audit, Fault, Outcome},
    fail,
};

const REPORT_BYTES: usize = 8 << 20;
const ROW_BYTES: usize = 32 << 10;

pub(crate) const DIGEST_ALGORITHM: &str = "fnv1-64+fnv1a-64-framed-v1";
pub(crate) const POLICY_VERSION: &str = "r7-t3-policy-v1";
pub(crate) const DECODER_VERSION: &str = "engine-core-gltf-v1/image-0.25.9";

pub(crate) struct Digest([u64; 2]);

impl Digest {
    pub fn new() -> Self {
        Self([0xcbf2_9ce4_8422_2325; 2])
    }

    pub fn field(&mut self, tag: &[u8], bytes: &[u8]) {
        self.update(&(tag.len() as u64).to_le_bytes());
        self.update(tag);
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    pub fn values(&self) -> [u64; 2] {
        self.0
    }

    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            let byte = u64::from(byte);
            self.0[0] = self.0[0].wrapping_mul(0x0100_0000_01b3) ^ byte;
            self.0[1] = (self.0[1] ^ byte).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

pub(crate) struct Report {
    file: File,
    row: String,
    written: usize,
    texture: Option<u32>,
    pub digest: Digest,
}

impl Report {
    pub fn create(path: &Path) -> Outcome<Self> {
        let file = File::create_new(path).map_err(|err| fail(Fault::Io, err))?;
        let mut row = String::new();
        row.try_reserve_exact(ROW_BYTES)
            .map_err(|err| fail(Fault::Limit, err))?;
        let mut digest = Digest::new();
        digest.field(b"algorithm", DIGEST_ALGORITHM.as_bytes());
        digest.field(b"policy", POLICY_VERSION.as_bytes());
        digest.field(b"decoder", DECODER_VERSION.as_bytes());
        Ok(Self {
            file,
            row,
            written: 0,
            texture: None,
            digest,
        })
    }

    pub fn set_texture(&mut self, id: Option<u32>) {
        self.texture = id;
    }

    pub fn sync(self) -> Outcome<()> {
        self.file.sync_all().map_err(|err| fail(Fault::Io, err))
    }
}

impl Audit for Report {
    fn record(&mut self, event: &'static str, fields: &[(&str, &str)]) -> Outcome<()> {
        self.row.clear();
        if let Some(texture) = self.texture {
            write!(self.row, "{texture}").expect("writes to String cannot fail");
        } else {
            self.row.push('-');
        }
        self.row.push('\t');
        escaped(&mut self.row, event)?;
        for &(key, value) in fields {
            room(&self.row, 2)?;
            self.row.push('\t');
            escaped(&mut self.row, key)?;
            self.row.push('=');
            escaped(&mut self.row, value)?;
        }
        self.row.push('\n');
        let written = self
            .written
            .checked_add(self.row.len())
            .filter(|&len| len <= REPORT_BYTES)
            .ok_or_else(|| fail(Fault::Limit, "report exceeds 8 MiB"))?;
        self.file
            .write_all(self.row.as_bytes())
            .map_err(|err| fail(Fault::Io, err))?;
        self.written = written;
        if matches!(event, "tool" | "invocation") {
            for &(_, value) in fields.iter().filter(|(key, _)| *key == "version") {
                self.digest.field(b"converter-version", value.as_bytes());
            }
        }
        Ok(())
    }
}

fn room(row: &str, size: usize) -> Outcome<()> {
    // Keep space for a field separator or line ending after escaped text.
    if row.len() + size >= ROW_BYTES - 1 {
        return Err(fail(Fault::Limit, "report row exceeds 32 KiB"));
    }
    Ok(())
}

fn escaped(row: &mut String, value: &str) -> Outcome<()> {
    for ch in value.chars() {
        match ch {
            '\t' | '\n' | '\r' | '\\' | '=' => {
                room(row, 2)?;
                row.push('\\');
                row.push(match ch {
                    '\t' => 't',
                    '\n' => 'n',
                    '\r' => 'r',
                    _ => ch,
                });
            }
            ch if ch.is_control() => {
                room(row, 10)?;
                write!(row, "\\u{{{:x}}}", u32::from(ch)).expect("writes to String cannot fail");
            }
            ch => {
                room(row, ch.len_utf8())?;
                row.push(ch);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsv_escaping_and_limits_keep_complete_rows() {
        let dir = crate::test_dir();
        let path = dir.path().join("report.tsv");
        let mut report = Report::create(&path).unwrap();
        report.set_texture(Some(7));
        report.record("test", &[("a=b", "é\n\t\r\\=\x7f")]).unwrap();
        let huge = "x".repeat(ROW_BYTES);
        assert_eq!(
            report.record("huge", &[("text", &huge)]).unwrap_err().kind,
            Fault::Limit
        );
        report.written = REPORT_BYTES;
        assert_eq!(report.record("full", &[]).unwrap_err().kind, Fault::Limit);
        report.sync().unwrap();
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            "7\ttest\ta\\=b=é\\n\\t\\r\\\\\\=\\u{7f}\n"
        );
    }

    #[test]
    fn digest_frames_label_and_payload_boundaries() {
        let mut a = Digest::new();
        a.field(b"a", b"bc");
        let mut b = Digest::new();
        b.field(b"ab", b"c");
        assert_ne!(a.values(), b.values());
        let mut c = Digest::new();
        c.field(b"a", b"bc");
        assert_eq!(a.values(), c.values());
    }
}
