//! Offscreen render targets and pixel readback.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use engine_core::{ImageData, PixelFormat};

use crate::error::RenderError;
use crate::streaming::session::{PendingResource, ResidentLease};
use crate::target::FrameTarget;

/// Bytes per row of a texture-to-buffer copy: `width * bytes_per_pixel`
/// rounded up to wgpu's 256-byte row alignment.
pub fn padded_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    (width * bytes_per_pixel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

/// Removes the row padding of a readback buffer.
pub(crate) fn unpad_rows(
    padded: &[u8],
    height: u32,
    unpadded_row: usize,
    padded_row: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(unpadded_row * height as usize);
    for row in padded.chunks(padded_row).take(height as usize) {
        out.extend_from_slice(&row[..unpadded_row.min(row.len())]);
    }
    out
}

/// The image format and channel order a texture format reads back as.
fn readback_format(format: wgpu::TextureFormat) -> Option<(PixelFormat, bool)> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm => Some((PixelFormat::Rgba8Unorm, false)),
        wgpu::TextureFormat::Rgba8UnormSrgb => Some((PixelFormat::Rgba8UnormSrgb, false)),
        wgpu::TextureFormat::Bgra8Unorm => Some((PixelFormat::Rgba8Unorm, true)),
        wgpu::TextureFormat::Bgra8UnormSrgb => Some((PixelFormat::Rgba8UnormSrgb, true)),
        _ => None,
    }
}

/// A texture to render into without a window, readable back to the CPU.
#[derive(Debug)]
pub struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
}

impl OffscreenTarget {
    /// Creates a `width`×`height` target. [`OffscreenTarget::read_pixels`]
    /// supports `Rgba8Unorm[Srgb]` and `Bgra8Unorm[Srgb]`; any renderable
    /// format can be rendered into and sampled.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let max = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max || height > max {
            return Err(RenderError::InvalidTarget(format!(
                "offscreen size {width}x{height} (allowed 1..={max})"
            )));
        }
        let (texture, error) = crate::scope::capture(device, || {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        if let Some(message) = error {
            return Err(RenderError::InvalidTarget(message));
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            texture,
            view,
            format,
            width,
            height,
        })
    }

    /// Re-creates the texture at a new size (no-op if unchanged).
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), RenderError> {
        if (width, height) != (self.width, self.height) {
            *self = Self::new(device, width, height, self.format)?;
        }
        Ok(())
    }

    /// The target as a [`FrameTarget`].
    pub fn frame_target(&self) -> FrameTarget<'_> {
        FrameTarget {
            color_view: &self.view,
            format: self.format,
            width: self.width,
            height: self.height,
        }
    }

    /// The texture.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// The texture view.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// The size in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Submits a texture-to-buffer copy after the submitted frame and returns
    /// a ticket without waiting for the GPU. Supports the formats listed in
    /// [`OffscreenTarget::new`].
    pub fn begin_read_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<PixelReadback, RenderError> {
        let layout = self.readback_layout(device)?;
        let ReadbackCopy { commands, mapping } = self.prepare_readback(device, layout, None)?;
        let submission = queue
            .submit([commands])
            .ok_or_else(|| RenderError::Readback("copy submission failed".to_owned()))?;
        Ok(mapping.start(device, submission))
    }

    pub(crate) fn readback_layout(
        &self,
        device: &wgpu::Device,
    ) -> Result<ReadbackLayout, RenderError> {
        let (format, swizzle) = readback_format(self.format)
            .ok_or_else(|| RenderError::Readback(format!("cannot read back {:?}", self.format)))?;
        let padded_row = self
            .width
            .checked_mul(4)
            .and_then(|row| row.checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
            .ok_or_else(|| RenderError::Readback("copy row size overflow".to_owned()))?;
        let layout = ReadbackLayout {
            width: self.width,
            height: self.height,
            padded_row,
            format,
            swizzle,
        };
        if layout.byte_size() > device.limits().max_buffer_size {
            return Err(RenderError::Readback(
                "padded copy exceeds the device buffer limit".to_owned(),
            ));
        }
        Ok(layout)
    }

    pub(crate) fn prepare_readback(
        &self,
        device: &wgpu::Device,
        layout: ReadbackLayout,
        reserved: Option<PendingResource>,
    ) -> Result<ReadbackCopy, RenderError> {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen readback"),
            size: layout.byte_size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let lease = reserved
            .map(|reservation| reservation.retain_unstaged(buffer.clone()))
            .transpose()
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen readback"),
        });
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(layout.padded_row),
                    rows_per_image: Some(layout.height),
                },
            },
            wgpu::Extent3d {
                width: layout.width,
                height: layout.height,
                depth_or_array_layers: 1,
            },
        );
        Ok(ReadbackCopy {
            commands: encoder.finish(),
            mapping: ReadbackMapping {
                buffer,
                layout,
                lease,
            },
        })
    }

    /// Copies the texture to the CPU, blocking until the GPU is done.
    /// Submits its own copy command; call after submitting the frame.
    pub fn read_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<ImageData, RenderError> {
        self.begin_read_pixels(device, queue)?
            .wait_without_deadline(device)
    }
}

#[derive(Debug)]
pub(crate) struct ReadbackLayout {
    width: u32,
    height: u32,
    padded_row: u32,
    format: PixelFormat,
    swizzle: bool,
}

impl ReadbackLayout {
    pub(crate) fn byte_size(&self) -> u64 {
        u64::from(self.padded_row) * u64::from(self.height)
    }
}

/// One recorded copy and the ownership needed to map its destination after submission.
pub(crate) struct ReadbackCopy {
    pub(crate) commands: wgpu::CommandBuffer,
    pub(crate) mapping: ReadbackMapping,
}

pub(crate) struct ReadbackMapping {
    buffer: wgpu::Buffer,
    layout: ReadbackLayout,
    lease: Option<ResidentLease>,
}

impl ReadbackMapping {
    pub(crate) fn lease(&self) -> Option<&ResidentLease> {
        self.lease.as_ref()
    }

    pub(crate) fn start(
        self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
    ) -> PixelReadback {
        let Self {
            buffer,
            layout,
            lease,
        } = self;
        let (sender, receiver) = mpsc::channel();
        let mapping_lease = lease.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            // The callback is independent of the ticket, including after unmap/cancellation.
            let _mapping_lease = mapping_lease;
            let _ = sender.send(result);
        });
        PixelReadback {
            pending: Some(PendingReadback {
                device: device.clone(),
                buffer,
                receiver,
                submission,
                layout,
                _map_lease: lease,
            }),
        }
    }
}

/// A pixel readback in flight. Dropping the ticket cancels its mapping.
/// Each ticket owns a staging buffer. An image or error completes the ticket;
/// later calls return [`RenderError::Readback`].
#[derive(Debug)]
#[must_use]
pub struct PixelReadback {
    pending: Option<PendingReadback>,
}

impl PixelReadback {
    /// Polls the originating device without waiting for the GPU.
    /// Returns `Ok(None)` while the readback is pending.
    pub fn poll(&mut self, device: &wgpu::Device) -> Result<Option<ImageData>, RenderError> {
        self.complete(device, Some(Duration::ZERO))
    }

    /// Waits up to `timeout` for the readback on the originating device.
    /// Returns `Ok(None)` if it is still pending, and the ticket can be used
    /// again. A zero timeout is equivalent to [`Self::poll`].
    pub fn wait(
        &mut self,
        device: &wgpu::Device,
        timeout: Duration,
    ) -> Result<Option<ImageData>, RenderError> {
        self.complete(device, Some(timeout))
    }

    pub(crate) fn wait_without_deadline(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<ImageData, RenderError> {
        self.complete(device, None)?
            .ok_or_else(|| RenderError::Readback("mapping did not complete".to_owned()))
    }

    fn complete(
        &mut self,
        device: &wgpu::Device,
        timeout: Option<Duration>,
    ) -> Result<Option<ImageData>, RenderError> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| RenderError::Readback("already finished".to_owned()))?;
        if device != &pending.device {
            return Err(RenderError::Readback(
                "readback belongs to a different device".to_owned(),
            ));
        }
        let image = pending.read(timeout)?;
        if image.is_none() {
            self.pending = Some(pending);
        }
        Ok(image)
    }
}

#[derive(Debug)]
struct PendingReadback {
    device: wgpu::Device,
    buffer: wgpu::Buffer,
    receiver: Receiver<Result<(), wgpu::BufferAsyncError>>,
    submission: wgpu::SubmissionIndex,
    layout: ReadbackLayout,
    _map_lease: Option<ResidentLease>,
}

impl PendingReadback {
    fn read(&self, timeout: Option<Duration>) -> Result<Option<ImageData>, RenderError> {
        let started = Instant::now();
        let poll_type = if timeout == Some(Duration::ZERO) {
            wgpu::PollType::Poll
        } else {
            wgpu::PollType::Wait {
                submission_index: Some(self.submission.clone()),
                timeout,
            }
        };
        let mapping = match self.device.poll(poll_type) {
            // Another thread may be dispatching the callback after polling
            // the same device. Give the callback only the time left to wait.
            Ok(_) => match timeout {
                Some(timeout) => self
                    .receiver
                    .recv_timeout(timeout.saturating_sub(started.elapsed())),
                None => self
                    .receiver
                    .recv()
                    .map_err(|_| RecvTimeoutError::Disconnected),
            },
            Err(wgpu::PollError::Timeout) => self.receiver.recv_timeout(Duration::ZERO),
            Err(e) => return Err(RenderError::Readback(e.to_string())),
        };
        match mapping {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(RenderError::Readback(e.to_string())),
            Err(RecvTimeoutError::Timeout) => return Ok(None),
            Err(e) => return Err(RenderError::Readback(e.to_string())),
        }
        let mapped = self
            .buffer
            .get_mapped_range(..)
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        let mut pixels = unpad_rows(
            &mapped,
            self.layout.height,
            self.layout.width as usize * 4,
            self.layout.padded_row as usize,
        );
        if self.layout.swizzle {
            for texel in pixels.as_chunks_mut::<4>().0.iter_mut() {
                texel.swap(0, 2);
            }
        }
        ImageData::new(
            self.layout.width,
            self.layout.height,
            self.layout.format,
            pixels,
        )
        .map(Some)
        .map_err(|e| RenderError::Readback(e.to_string()))
    }
}

impl Drop for PendingReadback {
    fn drop(&mut self) {
        // Also cancels a mapping whose copy is still in flight.
        self.buffer.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_padded_to_256_bytes() {
        assert_eq!(padded_bytes_per_row(1, 4), 256);
        assert_eq!(padded_bytes_per_row(64, 4), 256);
        assert_eq!(padded_bytes_per_row(65, 4), 512);
        assert_eq!(padded_bytes_per_row(100, 4), 512);
        assert_eq!(padded_bytes_per_row(256, 4), 1024);
    }

    #[test]
    fn unpadding_keeps_only_image_bytes() {
        let (width, height) = (3u32, 2u32);
        let padded_row = padded_bytes_per_row(width, 4) as usize;
        let mut padded = vec![0xEEu8; padded_row * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize * 4 {
                padded[y * padded_row + x] = (y * 100 + x) as u8;
            }
        }
        let out = unpad_rows(&padded, height, width as usize * 4, padded_row);
        assert_eq!(out.len(), 24);
        assert_eq!(&out[..3], &[0, 1, 2]);
        assert_eq!(out[12], 100);
        assert!(!out.contains(&0xEE));
    }

    #[test]
    fn readback_formats() {
        assert_eq!(
            readback_format(wgpu::TextureFormat::Bgra8UnormSrgb),
            Some((PixelFormat::Rgba8UnormSrgb, true))
        );
        assert_eq!(
            readback_format(wgpu::TextureFormat::Rgba8Unorm),
            Some((PixelFormat::Rgba8Unorm, false))
        );
        assert_eq!(readback_format(wgpu::TextureFormat::Rgba16Float), None);
    }
}
