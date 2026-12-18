//! Scene storage buffers: the buffer entry and the [`Scene`] methods that
//! add, write, replace and remove opaque application buffers.

use std::sync::Arc;

use super::{DirtySpan, ResourceChange, Scene};
use crate::error::SceneError;
use crate::handle::BufferHandle;
#[cfg(doc)]
use crate::material::Material;

pub(crate) struct BufferEntry {
    pub data: Arc<Vec<u8>>,
    /// GPU buffer size (≥ 16, multiple of 4).
    pub size: u64,
    /// Scene revision of the last wholesale replacement.
    pub revision: u64,
    /// Scene revision of the last write.
    pub write_revision: u64,
    pub dirty: Option<DirtySpan>,
}

impl Scene {
    /// Returns the latest CPU write revision of this exact storage buffer.
    ///
    /// The revision changes on a successful partial write or wholesale replacement. Combine it
    /// with a scoped handle to validate an asynchronously queued binding.
    pub fn buffer_write_revision(&self, handle: BufferHandle) -> Option<u64> {
        self.buffers
            .get(handle.index(), handle.generation())
            .map(|entry| entry.write_revision)
    }

    fn padded_buffer(mut bytes: Vec<u8>) -> (Vec<u8>, u64) {
        let size = (bytes.len() as u64).max(16).next_multiple_of(4);
        bytes.resize(size as usize, 0);
        (bytes, size)
    }

    /// Adds an opaque application storage buffer, bound read-only in
    /// `@group(2)` of materials listing it in
    /// [`Material::buffers`]. The engine never interprets the bytes. The
    /// buffer is zero-padded to a multiple of 4 bytes (minimum 16).
    pub fn add_buffer(&mut self, bytes: Vec<u8>) -> BufferHandle {
        let (data, size) = Self::padded_buffer(bytes);
        let revision = self.bump_resource();
        let (index, generation) = self.buffers.insert(BufferEntry {
            data: Arc::new(data),
            size,
            revision,
            write_revision: revision,
            dirty: None,
        });
        BufferHandle::from_raw_parts(index, generation)
    }

    /// Overwrites part of a storage buffer. `offset` and the length must be
    /// multiples of 4. Returns whether anything changed: bytes equal to the
    /// buffer's current contents change nothing (no upload, no frame).
    pub fn update_buffer(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        bytes: &[u8],
    ) -> Result<bool, SceneError> {
        let len = bytes.len() as u64;
        let entry = self
            .buffers
            .get(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        let size = entry.size;
        if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return Err(SceneError::Unaligned { offset, len });
        }
        if offset.checked_add(len).is_none_or(|end| end > size) {
            return Err(SceneError::OutOfRange { offset, len, size });
        }
        let start = offset as usize;
        if len == 0 || entry.data.get(start..start + bytes.len()) == Some(bytes) {
            return Ok(false);
        }
        let revision = self.bump_resource_change(ResourceChange::BufferWrite);
        let Some(entry) = self.buffers.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        Arc::make_mut(&mut entry.data)[start..start + bytes.len()].copy_from_slice(bytes);
        DirtySpan::union(&mut entry.dirty, entry.write_revision, offset, offset + len);
        entry.write_revision = revision;
        Ok(true)
    }

    /// Replaces a storage buffer's contents (the size may change).
    pub fn replace_buffer(
        &mut self,
        handle: BufferHandle,
        bytes: Vec<u8>,
    ) -> Result<(), SceneError> {
        if self
            .buffers
            .get(handle.index(), handle.generation())
            .is_none()
        {
            return Err(SceneError::StaleHandle);
        }
        let (data, size) = Self::padded_buffer(bytes);
        let revision = self.bump_resource();
        let Some(entry) = self.buffers.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.data = Arc::new(data);
        entry.size = size;
        entry.revision = revision;
        entry.write_revision = revision;
        entry.dirty = None;
        Ok(())
    }

    /// Removes a storage buffer.
    pub fn remove_buffer(&mut self, handle: BufferHandle) -> Result<(), SceneError> {
        self.buffers
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// The storage buffer's bytes (including padding).
    pub fn buffer_data(&self, handle: BufferHandle) -> Option<&[u8]> {
        Some(
            self.buffers
                .get(handle.index(), handle.generation())?
                .data
                .as_slice(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_pad_and_check_alignment() {
        let mut scene = Scene::new();
        let b = scene.add_buffer(vec![1, 2, 3]);
        assert_eq!(scene.buffer_data(b).unwrap().len(), 16);
        assert_eq!(
            scene.update_buffer(b, 2, &[0; 4]),
            Err(SceneError::Unaligned { offset: 2, len: 4 })
        );
        assert!(matches!(
            scene.update_buffer(b, 16, &[0; 4]),
            Err(SceneError::OutOfRange { .. })
        ));
        scene.update_buffer(b, 4, &[5; 8]).unwrap();
        assert_eq!(
            &scene.buffer_data(b).unwrap()[..12],
            &[1, 2, 3, 0, 5, 5, 5, 5, 5, 5, 5, 5]
        );
        scene.replace_buffer(b, vec![0; 64]).unwrap();
        assert_eq!(scene.buffer_data(b).unwrap().len(), 64);
    }
}
