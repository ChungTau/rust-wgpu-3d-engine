use engine_render::streaming::{
    codec::TextureCapabilities,
    manifest::AssetKey,
    session::SessionError,
    texture::{
        AssetTicket, CookedAsset, CookedError, CookedInstance, ResidentInfo, TextureLimits,
        TextureStats,
    },
    Cost, SourceId,
};
use engine_render::Renderer;

use super::ScenePainter;
use crate::scene_client::SceneInbox;

pub(super) const COOKED_BYTES: u64 = 16 << 20;

#[derive(Debug)]
pub(super) struct Cooked {
    limits: TextureLimits,
    entries: Vec<Entry>,
    attempt: Option<(u64, u64)>,
    active: bool,
    ceiling: u64,
    dirty: bool,
    published_stats: Option<TextureStats>,
}

#[derive(Debug)]
struct Entry {
    source: SourceId,
    key: AssetKey,
    state: Load,
}

#[derive(Debug)]
enum Load {
    Queued,
    Loading(AssetTicket),
    Ready(CookedAsset),
    Installed(CookedInstance),
}

impl ScenePainter {
    /// Opts into cooked asset loading on the next real frame. Attach streaming first.
    pub fn enable_cooked(&mut self, limits: TextureLimits) -> Result<(), CookedError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if streaming.cooked.is_some() {
            return Err(SessionError::HostAlreadyAttached.into());
        }
        if !(1..=1024).contains(&limits.max_assets) {
            return Err(CookedError::InvalidLimits);
        }
        self.inbox
            .shared()
            .enable_cooked_diagnostics(streaming.waker.clone());
        streaming.cooked = Some(Cooked {
            limits,
            entries: Vec::new(),
            attempt: None,
            active: false,
            ceiling: self.upload_budget.unwrap_or(COOKED_BYTES),
            dirty: true,
            published_stats: None,
        });
        self.redraw = true;
        Ok(())
    }

    /// Configures the fresh ledger to create on the render thread after physical device loss.
    /// With no policy configured, call [Self::replace_streaming_device] explicitly.
    pub fn set_cooked_rebuild_budget(&mut self, cap: Cost) {
        self.cooked_rebuild_budget = Some(cap);
    }

    /// Queues one pack-only asset for this painter. The exact source and asset pair is
    /// idempotent while queued or installed. Asynchronous failures reach [SceneClient::poll_error](crate::SceneClient::poll_error).
    pub fn load_cooked(&mut self, source: SourceId, key: AssetKey) -> Result<(), CookedError> {
        self.apply();
        let cooked = self
            .streaming
            .as_mut()
            .and_then(|s| s.cooked.as_mut())
            .ok_or(SessionError::HostNotAttached)?;
        if cooked
            .entries
            .iter()
            .any(|entry| entry.source == source && entry.key == key)
        {
            return Ok(());
        }
        if cooked.entries.len() >= cooked.limits.max_assets as usize {
            return Err(SessionError::Capacity.into());
        }
        cooked.entries.push(Entry {
            source,
            key,
            state: Load::Queued,
        });
        if !cooked.active {
            self.redraw = true;
            crate::streaming::note_change();
        }
        Ok(())
    }

    /// Cancels a queued asset or removes its installed resources.
    pub fn unload_cooked(&mut self, source: SourceId, key: AssetKey) -> bool {
        self.apply();
        let Some(cooked) = self.streaming.as_mut().and_then(|s| s.cooked.as_mut()) else {
            return false;
        };
        let Some(index) = cooked
            .entries
            .iter()
            .position(|entry| entry.source == source && entry.key == key)
        else {
            return false;
        };
        match cooked.entries.swap_remove(index).state {
            Load::Installed(instance) => {
                let _ = self.inbox.scene_mut().remove_cooked(&instance);
                if let Some(renderer) = &mut self.renderer {
                    renderer.unbind_cooked(self.inbox.scene(), &instance);
                }
                self.redraw = true;
                crate::streaming::note_change();
            }
            Load::Loading(ticket) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.cancel_cooked(ticket);
                }
            }
            Load::Queued | Load::Ready(_) => {}
        }
        self.inbox.shared().invalidate_cooked_diagnostics();
        cooked.dirty = true;
        cooked.publish(self.renderer.as_ref(), &self.inbox, false);
        true
    }

    /// Reports the same logical texture and published image as the renderer.
    pub fn cooked_texture_info(
        &self,
        source: SourceId,
        key: AssetKey,
        index: u32,
    ) -> Option<ResidentInfo> {
        let cooked = self.streaming.as_ref()?.cooked.as_ref()?;
        let entry = cooked
            .entries
            .iter()
            .find(|entry| entry.source == source && entry.key == key)?;
        let Load::Installed(instance) = &entry.state else {
            return None;
        };
        self.renderer.as_ref()?.resident_info(
            self.inbox.scene(),
            *instance.textures().get(index as usize)?,
        )
    }

    /// Effective cooked feature, residency and accounting diagnostics.
    pub fn texture_stats(&self) -> Option<TextureStats> {
        self.renderer.as_ref()?.texture_stats()
    }
}

#[derive(Default)]
pub(super) struct Installs {
    pub(super) bytes: u64,
    pub(super) changed: bool,
    pub(super) more: bool,
}

impl Cooked {
    pub(super) fn activate(
        &mut self,
        renderer: &mut Renderer,
        inbox: &mut SceneInbox,
        device: &wgpu::Device,
        physical_generation: u64,
        caps: Option<TextureCapabilities>,
        ceiling: u64,
    ) {
        let generation = (physical_generation, renderer.device_generation());
        if self.attempt == Some(generation) {
            return;
        }
        self.attempt = Some(generation);
        self.ceiling = ceiling;
        let result = caps
            .ok_or(CookedError::from(SessionError::WrongDevice))
            .and_then(|caps| {
                renderer.enable_cooked_for_device(device, caps, self.limits.clone())?;
                renderer.set_cooked_service_ceiling(ceiling)
            });
        match result {
            Ok(()) => self.active = true,
            Err(error) => inbox.report(format!("enabling cooked assets: {error}")),
        }
        self.dirty = true;
    }

    pub(super) fn set_ceiling(
        &mut self,
        renderer: &mut Renderer,
        inbox: &mut SceneInbox,
        ceiling: u64,
    ) {
        if !self.active || ceiling == self.ceiling {
            return;
        }
        match renderer.set_cooked_service_ceiling(ceiling) {
            Ok(()) => {
                self.ceiling = ceiling;
                self.dirty = true;
            }
            Err(error) => inbox.report(format!("changing cooked upload ceiling: {error}")),
        }
    }

    pub(super) fn install(
        &mut self,
        renderer: &mut Renderer,
        inbox: &mut SceneInbox,
        allowance: u64,
        ceiling: u64,
    ) -> Installs {
        let mut installed = Installs::default();
        if !self.active {
            return installed;
        }
        let mut cursor = 0;
        while let Some(entry) = self.entries.get_mut(cursor) {
            match entry.advance(renderer, inbox, allowance, ceiling, &mut installed) {
                Ok(()) => cursor += 1,
                Err(error) => {
                    inbox.report(format!(
                        "loading cooked asset {:?} / {:?}: {error}",
                        entry.source, entry.key
                    ));
                    self.entries.swap_remove(cursor);
                }
            }
        }
        installed
    }

    pub(super) fn invalidate(&mut self, inbox: &SceneInbox) {
        self.active = false;
        self.attempt = None;
        for entry in &mut self.entries {
            if !matches!(entry.state, Load::Installed(_)) {
                entry.state = Load::Queued;
            }
        }
        inbox.shared().invalidate_cooked_diagnostics();
        self.dirty = true;
        self.publish(None, inbox, false);
    }

    pub(super) fn publish(
        &mut self,
        renderer: Option<&Renderer>,
        inbox: &SceneInbox,
        changed: bool,
    ) {
        let stats = renderer.and_then(Renderer::texture_stats);
        self.dirty |= changed || stats != self.published_stats;
        if !self.dirty {
            return;
        }
        let done = inbox.shared().publish_cooked_diagnostics(|| {
            let renderer = renderer?;
            let stats = stats.clone()?;
            let mut textures = Vec::new();
            for entry in &self.entries {
                if let Load::Installed(instance) = &entry.state {
                    textures.extend(
                        instance
                            .textures()
                            .iter()
                            .filter_map(|texture| renderer.resident_info(inbox.scene(), *texture)),
                    );
                }
            }
            textures.sort_unstable_by_key(|info| {
                (
                    info.source,
                    info.asset.asset,
                    info.asset.revision,
                    info.logical_index,
                )
            });
            Some((stats, textures))
        });
        if done {
            self.published_stats = stats;
            self.dirty = false;
        }
    }
}

impl Entry {
    fn advance(
        &mut self,
        renderer: &mut Renderer,
        inbox: &mut SceneInbox,
        allowance: u64,
        ceiling: u64,
        installed: &mut Installs,
    ) -> Result<(), CookedError> {
        if matches!(self.state, Load::Queued) {
            self.state =
                Load::Loading(renderer.request_cooked(inbox.scene(), self.source, self.key)?);
            installed.more = true;
        }
        if let Load::Loading(ticket) = self.state {
            if let Some(asset) = renderer.take_cooked(ticket)? {
                self.state = Load::Ready(asset);
            }
        }
        let Load::Ready(asset) = &self.state else {
            return Ok(());
        };
        let bytes = asset.geometry_upload_bytes();
        if bytes > ceiling {
            return Err(CookedError::TooLarge("geometry upload"));
        }
        if bytes > allowance.saturating_sub(installed.bytes) {
            return Ok(());
        }
        if installed.changed {
            installed.more = true;
            return Ok(());
        }
        let instance = inbox.scene_mut().add_cooked(asset)?;
        if let Err(error) = renderer.bind_cooked(inbox.scene(), &instance) {
            inbox.scene_mut().remove_cooked(&instance)?;
            return Err(error);
        }
        installed.bytes = bytes;
        installed.changed = true;
        self.state = Load::Installed(instance);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Painter, ScenePainterConfig};
    use engine_render::streaming::{session::SessionLimits, Budget, StreamHub, StreamLimits};

    #[test]
    fn pre_device_intents_are_bounded_fifo_aware_and_survive_loss() {
        let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
        let mut limits = TextureLimits::default();
        limits.max_assets = 1;
        assert!(matches!(
            painter.enable_cooked(limits.clone()),
            Err(CookedError::Session(SessionError::HostNotAttached))
        ));
        let cap = Cost {
            cpu: 32 << 20,
            staging: 1 << 20,
            gpu: 1 << 20,
            slots: 128,
        };
        let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
        painter
            .attach_streaming(&hub, Budget::new(cap), SessionLimits::default())
            .unwrap();
        painter.enable_cooked(limits).unwrap();
        painter.set_cooked_rebuild_budget(cap);
        painter.set_upload_budget(Some(8));
        client.create_buffer(vec![0; 16]).unwrap();
        client.create_buffer(vec![1; 16]).unwrap();

        let source = SourceId {
            namespace: 1,
            version: 1,
        };
        let first = AssetKey {
            asset: 1,
            revision: 1,
        };
        let second = AssetKey {
            asset: 2,
            revision: 1,
        };
        painter.load_cooked(source, first).unwrap();
        painter.load_cooked(source, first).unwrap();
        assert!(matches!(
            painter.load_cooked(source, second),
            Err(CookedError::Session(SessionError::Capacity))
        ));
        assert_eq!(
            client.stats().commands_applied,
            1,
            "the upload-limited FIFO prefix"
        );
        assert_eq!(
            client.stats().requested,
            2,
            "no cooked intent creates a client ID or command"
        );
        assert_eq!(client.stats().satisfied, 0);
        assert!(!painter.service(), "no device or runnable worker work");
        assert_eq!(painter.cooked_rebuild_budget, Some(cap));
        painter.device_lost();
        assert!(client.texture_stats().is_none());
        assert!(painter.cooked_texture_info(source, first, 0).is_none());
        assert!(
            painter.unload_cooked(source, first),
            "logical intent survived loss"
        );
        assert!(!painter.unload_cooked(source, first));
        painter.load_cooked(source, second).unwrap();
        assert_eq!(client.stats().requested, 2);
    }
}
