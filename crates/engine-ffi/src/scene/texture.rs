//! Textures: an RGBA8 image and its sampling from a `W3DTextureDesc`, and removing a texture.
use engine_core::{ImageData, PixelFormat};
use engine_ios::{MAX_TEXTURE_SIZE, TextureId};
use engine_render::{AddressMode, FilterMode, SamplerDesc, TextureOptions};

use super::{engine_handle, nonzero};
use crate::guard::{fail, guard, invalid, ui_thread};
use crate::read::{bytes, flag, out_ptr, value, write};
use crate::registry::with_engine;
use crate::types::*;

/// Creates a texture from an RGBA8 image.
///
/// # Safety
///
/// `desc` is null or a `W3DTextureDesc` whose `pixels` holds `width * height * 4` bytes;
/// `out_texture` is null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_texture_create(
    engine: W3DEngine,
    desc: *const W3DTextureDesc,
    out_texture: *mut W3DTexture,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_texture, "out_texture")?;
        // SAFETY: null or a W3DTextureDesc by the caller's contract.
        let desc = unsafe { value(desc, "desc") }?;
        let filter = match desc.filter {
            W3D_FILTER_LINEAR => FilterMode::Linear,
            W3D_FILTER_NEAREST => FilterMode::Nearest,
            other => return Err(invalid(format!("{other} is not a W3DFilter"))),
        };
        let address = match desc.address_mode {
            W3D_ADDRESS_MODE_REPEAT => AddressMode::Repeat,
            W3D_ADDRESS_MODE_CLAMP_TO_EDGE => AddressMode::ClampToEdge,
            W3D_ADDRESS_MODE_MIRROR_REPEAT => AddressMode::MirrorRepeat,
            other => return Err(invalid(format!("{other} is not a W3DAddressMode"))),
        };
        let (width, height) = (desc.width, desc.height);
        if width == 0 || height == 0 || width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE {
            return Err(fail(
                W3D_STATUS_INVALID_DATA,
                format!("{width}x{height}: 1..={MAX_TEXTURE_SIZE} pixels per side"),
            ));
        }
        let len = width as usize * height as usize * 4;
        // Answer a wrong thread, a wrong engine or a full queue before copying the payload: a
        // refused call allocates nothing and never reads `pixels`.
        ui_thread()?;
        with_engine(engine, |engine| Ok(engine.client.admits(len)?))?;
        // SAFETY: null or `len` bytes by the caller's contract.
        let pixels = unsafe { bytes(desc.pixels.cast(), len, "pixels") }?;
        let format = if flag(desc.srgb) {
            PixelFormat::Rgba8UnormSrgb
        } else {
            PixelFormat::Rgba8Unorm
        };
        let image = ImageData::new(width, height, format, pixels)
            .map_err(|error| fail(W3D_STATUS_INVALID_DATA, error.to_string()))?;
        let options = TextureOptions {
            mipmaps: flag(desc.mipmaps),
            sampler: SamplerDesc {
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: filter,
                address_u: address,
                address_v: address,
                ..SamplerDesc::default()
            },
        };
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_texture(image, options)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_texture, id.get()) };
        Ok(())
    })
}

/// Removes a texture.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_texture_destroy(engine: W3DEngine, texture: W3DTexture) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(texture, "texture")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .destroy_texture(TextureId::from_raw(texture))?;
            engine.changed();
            Ok(())
        })
    })
}
