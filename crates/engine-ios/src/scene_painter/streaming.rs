use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::thread::Thread;

use engine_render::streaming::session::{
    Retirement, SessionError, SessionLimits, SessionStats, StreamSession,
};
use engine_render::streaming::{Budget, ResourceKey, StreamHub};
use engine_render::{BufferHandle, Renderer, Scene};

use crate::scene_client::{BufferId, SceneInbox};
use crate::streaming::{self, StreamPublication, StreamUpload};

use super::cooked::{COOKED_BYTES, Cooked};

const EVENTS_PER_SERVICE: u32 = 8;

pub(super) struct Streaming {
    session: Option<StreamSession>,
    retirement: Option<Retirement>,
    pub(super) budget: Budget,
    limits: SessionLimits,
    pub(super) waker: Arc<OnceLock<Thread>>,
    pub(super) cooked: Option<Cooked>,
    restore_cooked_view: bool,
    publication: StreamPublication,
    pending: BTreeMap<BufferId, Binding>,
    pub(super) active: bool,
    pub(super) changed: bool,
}

pub(super) struct ServiceBudget<'a> {
    pub(super) ceiling: Option<u64>,
    pub(super) applied: &'a mut u64,
    pub(super) deferred: u64,
}

impl ServiceBudget<'_> {
    fn remaining(&self, ceiling: Option<u64>) -> Option<u64> {
        ceiling.map(|bytes| {
            bytes
                .saturating_sub(*self.applied)
                .saturating_sub(self.deferred)
        })
    }
}

struct Binding {
    handle: BufferHandle,
    revision: u64,
    key: ResourceKey,
}

impl fmt::Debug for Streaming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Streaming")
            .field("pending", &self.pending.len())
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl Streaming {
    pub(super) fn new(
        hub: &StreamHub,
        budget: Budget,
        limits: SessionLimits,
    ) -> Result<Self, SessionError> {
        let waker: Arc<OnceLock<Thread>> = Arc::new(OnceLock::new());
        let worker_waker = Arc::downgrade(&waker);
        let consumer = hub.subscribe(Arc::new(move || {
            if let Some(waker) = worker_waker.upgrade()
                && let Some(render_thread) = waker.get()
            {
                render_thread.unpark();
            }
        }))?;
        let session = StreamSession::new(consumer, budget.clone(), limits)?;
        Ok(Self {
            session: Some(session),
            retirement: None,
            budget,
            limits,
            waker,
            cooked: None,
            restore_cooked_view: false,
            publication: StreamPublication::default(),
            pending: BTreeMap::new(),
            active: false,
            changed: false,
        })
    }

    pub(super) fn attach(
        &mut self,
        renderer: &mut Renderer,
        inbox: &mut SceneInbox,
        ceiling: Option<u64>,
    ) -> Result<(), SessionError> {
        if let Some(session) = self.session.take() {
            self.retirement = Some(renderer.attach_streaming(session)?);
            self.active = true;
            for (id, binding) in std::mem::take(&mut self.pending) {
                let result = if inbox.buffer_handle(id) == Some(binding.handle)
                    && inbox.scene().buffer_write_revision(binding.handle) == Some(binding.revision)
                {
                    self.bind(inbox, Some(renderer), id, binding.key, ceiling)
                } else {
                    Err(SessionError::StaleTarget)
                };
                if let Err(error) = result {
                    inbox.report(format!("binding streamed storage buffer {id:?}: {error}"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn bind(
        &mut self,
        inbox: &SceneInbox,
        renderer: Option<&mut Renderer>,
        id: BufferId,
        key: ResourceKey,
        ceiling: Option<u64>,
    ) -> Result<(), SessionError> {
        let scene = inbox.scene();
        let handle = inbox.buffer_handle(id).ok_or(SessionError::StaleTarget)?;
        let size = scene
            .buffer_data(handle)
            .ok_or(SessionError::StaleTarget)?
            .len() as u64;
        if size > self.limits.max_buffer_bytes || ceiling.is_some_and(|cap| size > cap) {
            return Err(SessionError::TooLarge);
        }
        if key.key.kind != 1 {
            return Err(SessionError::InvalidBufferPage);
        }
        if let Some(renderer) = renderer {
            if !self.active {
                return Err(SessionError::WrongDevice);
            }
            return renderer.bind_stream_buffer(scene, scene.scoped(handle), key);
        }
        let revision = scene
            .buffer_write_revision(handle)
            .ok_or(SessionError::StaleTarget)?;
        if self.pending.len() >= self.limits.max_bindings && !self.pending.contains_key(&id) {
            return Err(SessionError::Capacity);
        }
        self.pending.insert(
            id,
            Binding {
                handle,
                revision,
                key,
            },
        );
        Ok(())
    }

    pub(super) fn service(
        &mut self,
        renderer: Option<&mut Renderer>,
        inbox: &mut SceneInbox,
        budget: ServiceBudget<'_>,
    ) -> bool {
        streaming::register_waker(&self.waker);
        let Some(renderer) = renderer else {
            return false;
        };
        if let Some(mut frame) = self.publication.take()
            && self.active
            && let Err(error) = renderer.publish_stream_frame(inbox.scene(), &mut frame)
        {
            inbox.report(format!("publishing a streamed frame: {error}"));
        }
        if !self.active {
            if let Some(cooked) = &mut self.cooked {
                cooked.publish(None, inbox, false);
            }
            return false;
        }

        let cooked_ceiling = budget.ceiling.unwrap_or(COOKED_BYTES);
        let drawable = streaming::service_drawable();
        let mut resumed = false;
        let initial_stats = if let Some(cooked) = &mut self.cooked {
            cooked.set_ceiling(renderer, inbox, cooked_ceiling);
            match drawable {
                Some(false) => self.restore_cooked_view |= renderer.clear_cooked_view(0),
                Some(true) => resumed = std::mem::take(&mut self.restore_cooked_view),
                None => {}
            }
            renderer.texture_stats()
        } else {
            None
        };
        let ceiling = budget
            .ceiling
            .or(initial_stats.as_ref().map(|_| cooked_ceiling));
        renderer.set_stream_upload_allowance(budget.remaining(ceiling));
        let page_ceiling = initial_stats
            .as_ref()
            .map_or(0, |stats| stats.max_page_bytes.max(cooked_ceiling));
        let report = renderer.service_streaming(
            inbox.scene(),
            EVENTS_PER_SERVICE,
            self.limits.max_buffer_bytes.max(page_ceiling),
        );

        let mut changed = report.changed || resumed;
        let mut more = report.more;
        if let Some(cooked) = &mut self.cooked {
            if let Some(stats) = initial_stats {
                let installed = cooked.install(
                    renderer,
                    inbox,
                    budget.remaining(ceiling).unwrap_or(cooked_ceiling),
                    stats.max_upload_bytes,
                );
                *budget.applied += installed.bytes;
                renderer.set_stream_upload_allowance(budget.remaining(ceiling));
                changed |= installed.changed;
                more |= installed.more;
            }
            cooked.publish(
                Some(renderer),
                inbox,
                (changed && !self.changed) || report.count != 0 || report.more,
            );
        }
        if self.cooked.is_some() {
            self.changed |= changed;
            // Keep the redraw owed across a full timeline, then tell the host on the actual
            // capacity wake. CPU service can continue while a painter cannot draw.
            if self.changed && drawable == Some(true) && renderer.cooked_frame_available() {
                streaming::note_change();
            }
        } else {
            self.changed = changed;
            if changed {
                streaming::note_change();
            }
        }
        more
    }

    pub(super) fn stats(&self, renderer: Option<&Renderer>) -> Option<SessionStats> {
        renderer
            .and_then(Renderer::streaming_stats)
            .or_else(|| self.session.as_ref().map(StreamSession::stats))
    }

    pub(super) fn preflight(
        &self,
        renderer: &mut Renderer,
        scene: &Scene,
    ) -> Result<Option<StreamUpload>, engine_render::RenderError> {
        let Some(receipt) = renderer.take_stream_receipt(scene)? else {
            return Ok(None);
        };
        let retirement = self.retirement.as_ref().ok_or_else(|| {
            engine_render::RenderError::ResourceUnavailable(
                "missing Apple stream retirement authority".to_owned(),
            )
        })?;
        let publish = self
            .publication
            .reserve()
            .map_err(|error| engine_render::RenderError::ResourceUnavailable(error.to_string()))?;
        let timing = renderer.frame_observer(receipt.id());
        Ok(Some(StreamUpload {
            receipt,
            retirement: retirement.clone(),
            publish,
            timing,
        }))
    }

    pub(super) fn invalidate(&mut self, inbox: &SceneInbox) {
        self.active = false;
        self.changed = false;
        self.pending.clear();
        self.restore_cooked_view = false;
        if let Some(cooked) = &mut self.cooked {
            cooked.invalidate(inbox);
        }
    }
}
