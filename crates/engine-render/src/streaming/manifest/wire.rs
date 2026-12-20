use super::Error;

const VERSION: u16 = 1;

pub(in crate::streaming) fn reserve<T>(count: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation)?;
    Ok(values)
}

pub(in crate::streaming) fn count(
    len: usize,
    limit: u32,
    name: &'static str,
) -> Result<u32, Error> {
    let len = u32::try_from(len).map_err(|_| Error::Limit(name))?;
    if len > limit {
        return Err(Error::Limit(name));
    }
    Ok(len)
}

pub(in crate::streaming) fn check_label(value: Option<&str>, limit: u32) -> Result<(), Error> {
    if let Some(value) = value {
        count(value.len(), limit.min(u32::MAX - 1), "label bytes")?;
    }
    Ok(())
}

pub(in crate::streaming) struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(in crate::streaming) fn raw(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    pub(in crate::streaming) fn new(
        bytes: &'a [u8],
        magic: &[u8; 8],
        max_bytes: u64,
    ) -> Result<Self, Error> {
        if bytes.len() as u64 > max_bytes {
            return Err(Error::Limit("page bytes"));
        }
        let mut reader = Self { bytes };
        if &reader.array::<8>()? != magic {
            return Err(Error::Invalid("page signature"));
        }
        let version = reader.u16()?;
        if version != VERSION {
            return Err(Error::Version(version));
        }
        if reader.u16()? != 0 {
            return Err(Error::Invalid("reserved page flags"));
        }
        Ok(reader)
    }

    pub(in crate::streaming) fn finish(self) -> Result<(), Error> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err(Error::Invalid("trailing page bytes"))
        }
    }

    pub(in crate::streaming) fn take(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let (head, rest) = self
            .bytes
            .split_at_checked(len)
            .ok_or(Error::Invalid("truncated page"))?;
        self.bytes = rest;
        Ok(head)
    }

    pub(in crate::streaming) fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        self.take(N)?
            .try_into()
            .map_err(|_| Error::Invalid("wire field length"))
    }

    pub(in crate::streaming) fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.array::<1>()?[0])
    }

    pub(in crate::streaming) fn flag(&mut self) -> Result<bool, Error> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::Invalid("presence flag")),
        }
    }

    pub(in crate::streaming) fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub(in crate::streaming) fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(in crate::streaming) fn maybe_u32(&mut self) -> Result<Option<u32>, Error> {
        self.flag()?.then(|| self.u32()).transpose()
    }

    pub(in crate::streaming) fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub(in crate::streaming) fn f32(&mut self) -> Result<f32, Error> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    pub(in crate::streaming) fn floats<const N: usize>(&mut self) -> Result<[f32; N], Error> {
        let mut values = [0.0; N];
        for value in &mut values {
            *value = self.f32()?;
        }
        Ok(values)
    }

    pub(in crate::streaming) fn count(
        &mut self,
        limit: u32,
        min_size: usize,
        field: &'static str,
    ) -> Result<usize, Error> {
        let value = self.u32()?;
        if value > limit {
            return Err(Error::Limit(field));
        }
        let len = value as usize;
        if len > self.bytes.len() / min_size {
            return Err(Error::Invalid("record count exceeds page bytes"));
        }
        Ok(len)
    }

    pub(in crate::streaming) fn label(&mut self, max_bytes: u32) -> Result<Option<String>, Error> {
        let len = self.u32()?;
        if len == u32::MAX {
            return Ok(None);
        }
        if len > max_bytes {
            return Err(Error::Limit("label bytes"));
        }
        let bytes = self.take(len as usize)?;
        let value = std::str::from_utf8(bytes).map_err(|_| Error::Invalid("label UTF-8"))?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(value.len())
            .map_err(|_| Error::Allocation)?;
        owned.push_str(value);
        Ok(Some(owned))
    }
}

pub(in crate::streaming) struct Writer {
    pub(in crate::streaming) bytes: Vec<u8>,
    max_bytes: u64,
}

impl Writer {
    pub(in crate::streaming) fn exact(capacity: usize) -> Result<Self, Error> {
        Ok(Self {
            bytes: reserve(capacity)?,
            max_bytes: capacity as u64,
        })
    }

    pub(in crate::streaming) fn new(magic: &[u8; 8], max_bytes: u64) -> Result<Self, Error> {
        let mut writer = Self {
            bytes: Vec::new(),
            max_bytes,
        };
        writer.put(magic)?;
        writer.u16(VERSION)?;
        writer.u16(0)?;
        Ok(writer)
    }

    pub(in crate::streaming) fn put(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if (self.bytes.len() as u64)
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.max_bytes)
        {
            return Err(Error::Limit("page bytes"));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| Error::Allocation)?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    pub(in crate::streaming) fn u8(&mut self, value: u8) -> Result<(), Error> {
        self.put(&[value])
    }

    pub(in crate::streaming) fn flag(&mut self, value: bool) -> Result<(), Error> {
        self.u8(u8::from(value))
    }

    pub(in crate::streaming) fn u16(&mut self, value: u16) -> Result<(), Error> {
        self.put(&value.to_le_bytes())
    }

    pub(in crate::streaming) fn u32(&mut self, value: u32) -> Result<(), Error> {
        self.put(&value.to_le_bytes())
    }

    pub(in crate::streaming) fn maybe_u32(&mut self, value: Option<u32>) -> Result<(), Error> {
        self.flag(value.is_some())?;
        if let Some(value) = value {
            self.u32(value)?;
        }
        Ok(())
    }

    pub(in crate::streaming) fn u64(&mut self, value: u64) -> Result<(), Error> {
        self.put(&value.to_le_bytes())
    }

    pub(in crate::streaming) fn f32(&mut self, value: f32) -> Result<(), Error> {
        self.put(&value.to_le_bytes())
    }

    pub(in crate::streaming) fn floats(
        &mut self,
        values: impl IntoIterator<Item = f32>,
    ) -> Result<(), Error> {
        for value in values {
            self.f32(value)?;
        }
        Ok(())
    }

    pub(in crate::streaming) fn label(
        &mut self,
        value: Option<&str>,
        max_bytes: u32,
    ) -> Result<(), Error> {
        check_label(value, max_bytes)?;
        if let Some(value) = value {
            self.u32(value.len() as u32)?;
            self.put(value.as_bytes())?;
        } else {
            self.u32(u32::MAX)?;
        }
        Ok(())
    }
}
