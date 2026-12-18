//! Scene textures: [`TextureInfo`], the texture entry and the [`Scene`]
//! methods that add, update and remove textures.

use std::sync::Arc;

use engine_core::{ImageData, PixelFormat};

use super::Scene;
use crate::error::SceneError;
use crate::handle::TextureHandle;
use crate::texture::{TextureLevels, TextureOptions};

/// Metadata of a scene texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureInfo {
    /// Width of level 0 in pixels.
    pub width: u32,
    /// Height of level 0 in pixels.
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
    /// Number of mip levels.
    pub mip_level_count: u32,
    /// Creation options.
    pub options: TextureOptions,
}

pub(crate) struct TextureEntry {
    pub levels: Option<Arc<TextureLevels>>,
    pub info: TextureInfo,
    pub revision: u64,
}

impl Scene {
    /// Adds a texture. Mipmaps (if requested) are generated here, on the
    /// calling thread.
    pub fn add_texture(
        &mut self,
        image: ImageData,
        options: TextureOptions,
    ) -> Result<TextureHandle, SceneError> {
        image.validate()?;
        let levels = TextureLevels::new(image, options.mipmaps);
        let info = Self::make_texture_info(&levels, options);
        let revision = self.bump_resource();
        let (index, generation) = self.textures.insert(TextureEntry {
            levels: Some(Arc::new(levels)),
            info,
            revision,
        });
        Ok(TextureHandle::from_raw_parts(index, generation))
    }

    fn make_texture_info(levels: &TextureLevels, options: TextureOptions) -> TextureInfo {
        let base = &levels.levels[0];
        TextureInfo {
            width: base.width,
            height: base.height,
            format: base.format,
            mip_level_count: levels.levels.len() as u32,
            options,
        }
    }

    /// Replaces a texture's pixels (the size and format may change).
    pub fn update_texture(
        &mut self,
        handle: TextureHandle,
        image: ImageData,
    ) -> Result<(), SceneError> {
        image.validate()?;
        let options = self
            .textures
            .get(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?
            .info
            .options;
        let levels = TextureLevels::new(image, options.mipmaps);
        let info = Self::make_texture_info(&levels, options);
        let revision = self.bump_resource();
        let Some(entry) = self.textures.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.levels = Some(Arc::new(levels));
        entry.info = info;
        entry.revision = revision;
        self.forget_cooked_texture(handle);
        Ok(())
    }

    /// Removes a texture. Materials still referring to it bind the default
    /// white texture instead.
    pub fn remove_texture(&mut self, handle: TextureHandle) -> Result<(), SceneError> {
        self.textures
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.forget_cooked_texture(handle);
        self.bump_removal();
        Ok(())
    }

    /// The texture's level-0 image (`None` if stale or released).
    pub fn texture(&self, handle: TextureHandle) -> Option<&ImageData> {
        self.textures
            .get(handle.index(), handle.generation())?
            .levels
            .as_deref()
            .and_then(|l| l.levels.first())
    }

    /// The texture's metadata.
    pub fn texture_info(&self, handle: TextureHandle) -> Option<TextureInfo> {
        Some(self.textures.get(handle.index(), handle.generation())?.info)
    }

    /// Number of live textures.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Color;

    #[test]
    fn textures_generate_mips_and_update() {
        let mut scene = Scene::new();
        let img = ImageData::solid(Color::RED, 16, 8).unwrap();
        let t = scene.add_texture(img, TextureOptions::default()).unwrap();
        assert_eq!(scene.texture_info(t).unwrap().mip_level_count, 5);
        let small = ImageData::solid(Color::BLUE, 2, 2).unwrap();
        scene.update_texture(t, small).unwrap();
        let info = scene.texture_info(t).unwrap();
        assert_eq!((info.width, info.height, info.mip_level_count), (2, 2, 2));
        scene.remove_texture(t).unwrap();
        assert!(scene.texture(t).is_none());
    }
}
