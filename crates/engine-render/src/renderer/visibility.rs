//! The opt-in visibility recording and its exact accepted view state.

pub(in crate::renderer) mod render;
mod shader;

use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::glam::Mat4;

use crate::handle::TextureHandle;
use crate::scene::Scene;
use crate::streaming::cluster::{ClusterCapabilities, ClusterMode, FrameStamp};
use crate::streaming::session::{AllocationId, FrameId, SessionError, SubmittedFrame};
use crate::visibility::{
    DepthConvention, FrameClock, FrameObserver, FramePlan, FrameTime, FrameTiming, FrameTransfer,
    HistoryReset, ProductDescriptions, VisibilityMode, VisibilityReason, VisibilityStats,
};

use super::Renderer;
use super::streaming::ReceiptView;

static NEXT_OUTPUT: AtomicU64 = AtomicU64::new(1);

// Visibility uses one shared base-color image. Forward may read more, including
// shadow masks. Keep a small exact bound and do not retain physical leases.
const MAX_HISTORY_TEXTURES: usize = 8;
type TextureUse = (TextureHandle, AllocationId, u64);
type TextureHistory = [Option<TextureUse>; MAX_HISTORY_TEXTURES];

struct Frame {
    stamp: FrameStamp,
    plan: FramePlan,
    stats: VisibilityStats,
    observer: Option<FrameObserver>,
    textures: Option<TextureHistory>,
}

pub(super) struct State {
    mode: VisibilityMode,
    caps: Option<ClusterCapabilities>,
    pending: Option<Frame>,
    accepted: Option<Frame>,
    view_generation: Option<u64>,
    reset: HistoryReset,
    surface_generation: u64,
    host_sample: Option<FrameTime>,
    pub(in crate::renderer) pipelines: Option<Box<render::Pipelines>>,
    #[cfg(test)]
    pub(in crate::renderer) capture: bool,
    #[cfg(test)]
    pub(in crate::renderer) diagnostic:
        Option<(FrameId, u64, crate::streaming::session::ResidentLease)>,
}

impl State {
    fn new(mode: VisibilityMode, caps: Option<ClusterCapabilities>) -> Self {
        Self {
            mode,
            caps,
            pending: None,
            accepted: None,
            view_generation: Some(1),
            reset: HistoryReset::Initial,
            surface_generation: 0,
            host_sample: None,
            pipelines: None,
            #[cfg(test)]
            capture: false,
            #[cfg(test)]
            diagnostic: None,
        }
    }

    pub(super) fn mode(&self) -> VisibilityMode {
        self.mode
    }

    pub(super) fn caps(&self) -> Option<&ClusterCapabilities> {
        self.caps.as_ref()
    }

    pub(super) fn finish_recording(
        &mut self,
        stats: VisibilityStats,
        products: ProductDescriptions,
    ) {
        if let Some(pending) = &mut self.pending
            && (pending.plan.frame, pending.plan.attempt) == (stats.frame, stats.attempt)
            && stats.requested == self.mode
        {
            pending.stats = stats;
            pending.plan.products = products;
            // Visibility's verified built-in resolve calls the normal output
            // transfer function and cannot be replaced by a frame hook.
            if stats.effective == VisibilityMode::Visibility
                && super::needs_manual_srgb(pending.plan.format)
            {
                pending.plan.transfer = Some(FrameTransfer::Srgb);
            }
        }
    }

    pub(super) fn finish_texture_history(
        &mut self,
        frame: FrameId,
        attempt: u64,
        used: Option<impl ExactSizeIterator<Item = TextureUse>>,
    ) {
        let Some(pending) = &mut self.pending else {
            return;
        };
        if (pending.plan.frame, pending.plan.attempt) != (frame, attempt) {
            return;
        }
        pending.plan.previous_view_projection = None;
        pending.textures = used
            .filter(|used| used.len() <= MAX_HISTORY_TEXTURES)
            .map(|used| {
                let mut entries = [None; MAX_HISTORY_TEXTURES];
                for (slot, identity) in entries.iter_mut().zip(used) {
                    *slot = Some(identity);
                }
                entries
            });
        if pending.plan.reset != HistoryReset::None {
            return;
        }
        let previous = self
            .accepted
            .as_ref()
            .and_then(|old| old.textures.as_ref().map(|textures| (old, textures)));
        match (previous, pending.textures.as_ref()) {
            (Some((old, previous)), Some(current)) if previous == current => {
                pending.plan.previous_view_projection = Some(old.plan.view_projection);
            }
            (Some(_), Some(_)) => pending.plan.reset = HistoryReset::Scene,
            _ => pending.plan.reset = HistoryReset::Unavailable,
        }
    }

    fn invalidate(&mut self, reason: HistoryReset) {
        if self.pending.is_none() && self.reset == reason {
            return;
        }
        self.pending = None;
        self.reset = reason;
        #[cfg(test)]
        {
            self.capture = false;
            self.diagnostic = None;
        }
        self.view_generation = self.view_generation.and_then(|n| n.checked_add(1));
    }

    pub(super) fn invalidate_device(&mut self) {
        self.invalidate(HistoryReset::Device);
        self.caps = None;
        self.pipelines = None;
        self.accepted = None;
        self.host_sample = None;
    }

    fn transition(&self, stamp: FrameStamp, timing: FrameTiming) -> HistoryReset {
        if self.reset != HistoryReset::None {
            return self.reset;
        }
        let Some(previous) = self.accepted.as_ref() else {
            return HistoryReset::Initial;
        };
        let old = previous.stamp;
        if old.frame.owner != stamp.frame.owner
            || old.frame.device_generation != stamp.frame.device_generation
        {
            HistoryReset::Device
        } else if previous.plan.surface_generation != self.surface_generation {
            HistoryReset::Surface
        } else if old.view != stamp.view || old.view_generation != stamp.view_generation {
            HistoryReset::View
        } else if old.extent != stamp.extent
            || old.format != stamp.format
            || old.intermediate != stamp.intermediate
            || old.sample_count != stamp.sample_count
            || old.settings != stamp.settings
        {
            HistoryReset::Output
        } else if old.view_projection_bits != stamp.view_projection_bits {
            HistoryReset::Camera
        } else if old.scene != stamp.scene
            || old.revision != stamp.revision
            || old.binding_revision != stamp.binding_revision
            || old.cut != stamp.cut
            || old.population_revision != stamp.population_revision
        {
            HistoryReset::Scene
        } else if let (Some(old), Some(now)) = (previous.plan.timing.sampled, timing.sampled) {
            if now.clock != old.clock || now.nanos < old.nanos {
                HistoryReset::Timeline
            } else if now.nanos - old.nanos > 1_000_000_000 {
                HistoryReset::Idle
            } else {
                HistoryReset::None
            }
        } else {
            HistoryReset::None
        }
    }

    fn begin(&mut self, stamp: FrameStamp, output: ReceiptView) -> Option<FramePlan> {
        let timing = FrameTiming {
            sampled: self.host_sample.take(),
            ..FrameTiming::default()
        };
        let output_id = NEXT_OUTPUT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .ok()?;
        let reset = self.transition(stamp, timing);
        let [width, height] = output.size;
        let transfer = output
            .format
            .has_srgb_suffix()
            .then_some(FrameTransfer::Srgb);
        let plan = FramePlan {
            frame: stamp.frame,
            attempt: stamp.attempt,
            output_id,
            scene: stamp.scene,
            scene_revision: stamp.revision,
            view: stamp.view,
            view_generation: stamp.view_generation,
            surface_generation: self.surface_generation,
            cut_epoch: stamp.cut,
            allocation: output.size,
            content: [0, 0, width, height],
            output: output.size,
            format: output.format,
            intermediate_format: output.intermediate,
            transfer,
            exposure: None,
            samples: stamp.sample_count,
            depth: DepthConvention::ZeroToOneLessEqual,
            view_projection: stamp.view_projection_bits.map(f32::from_bits),
            // Actual sampled identities are known only after the passes are recorded.
            previous_view_projection: None,
            jitter_pixels: [0.0; 2],
            reset,
            timing,
            products: ProductDescriptions::default(),
        };
        let stats = VisibilityStats {
            frame: stamp.frame,
            attempt: stamp.attempt,
            requested: self.mode,
            effective: VisibilityMode::Forward,
            reason: if self.mode == VisibilityMode::Forward {
                VisibilityReason::Reference
            } else {
                VisibilityReason::UnsupportedFrame
            },
            input: ClusterMode::Direct,
            slots: 0,
            draws: 0,
            pages: 0,
            triangles: 0,
            attachment_bytes: 0,
            table_bytes: 0,
            index_bytes: 0,
            upload_bytes: 0,
            readback_bytes: 0,
        };
        let observer = timing
            .sampled
            .map(|sample| FrameObserver::new(stamp.frame, stamp.attempt, sample));
        self.pending = Some(Frame {
            stamp,
            plan,
            stats,
            observer,
            textures: None,
        });
        Some(plan)
    }

    fn publish(&mut self, frame: FrameId, attempt: u64, scene: &Scene) {
        if !self
            .pending
            .as_ref()
            .is_some_and(|pending| (pending.plan.frame, pending.plan.attempt) == (frame, attempt))
        {
            return;
        }
        let Some(mut pending) = self.pending.take() else {
            return;
        };
        if pending.plan.reset == HistoryReset::None && pending.textures.is_none() {
            pending.plan.reset = HistoryReset::Unavailable;
        }
        if pending.plan.scene == scene.id() && pending.plan.scene_revision == scene.revision() {
            self.accepted = Some(pending);
            self.reset = HistoryReset::None;
        } else {
            self.invalidate(HistoryReset::Scene);
        }
    }
}

impl Renderer {
    /// Selects the optional color path for cooked frames. A matching capability
    /// snapshot is required for the visibility path.
    pub fn set_visibility_mode(
        &mut self,
        mode: VisibilityMode,
        caps: Option<ClusterCapabilities>,
    ) -> Result<(), SessionError> {
        self.check_cluster_options_change()?;
        if mode == VisibilityMode::Disabled {
            self.visibility = None;
        } else if let Some(state) = &mut self.visibility
            && state.mode() == mode
        {
            state.caps = caps;
        } else {
            self.visibility = Some(Box::new(State::new(mode, caps)));
        }
        if let Some(streaming) = &mut self.streaming {
            streaming.set_visibility_proof(mode == VisibilityMode::Visibility);
        }
        Ok(())
    }

    /// Configured color path.
    pub fn visibility_mode(&self) -> VisibilityMode {
        self.visibility
            .as_ref()
            .map_or(VisibilityMode::Disabled, |state| state.mode())
    }

    /// Work from the latest accepted visibility or forward-reference frame.
    pub fn visibility_stats(&self) -> Option<VisibilityStats> {
        Some(self.visibility.as_ref()?.accepted.as_ref()?.stats)
    }

    /// View state and observations from the latest accepted recording.
    pub fn frame_plan(&self) -> Option<FramePlan> {
        let accepted = self.visibility.as_ref()?.accepted.as_ref()?;
        let mut plan = accepted.plan;
        if let Some(observer) = &accepted.observer {
            observer.merge(&mut plan.timing);
        }
        Some(plan)
    }

    /// Supplies the Apple host's frame-entry timestamp and the actual drawable generation.
    #[doc(hidden)]
    pub fn note_apple_frame(&mut self, surface_generation: u64, nanos: u64) {
        if let Some(state) = &mut self.visibility {
            state.surface_generation = surface_generation;
            state.host_sample = Some(FrameTime::sample(nanos, FrameClock::AppleMonotonic));
        }
    }

    pub(crate) fn note_engine_frame(&mut self, nanos: u64) {
        if let Some(state) = &mut self.visibility {
            state.host_sample = Some(FrameTime::sample(nanos, FrameClock::EngineMonotonic));
        }
    }

    pub(crate) fn advance_frame_surface(&mut self) {
        self.attachments
            .evict_idle(crate::target::AttachmentIdleStatus::Empty);
        self.refresh_resource_lifetime();
        if let Some(state) = &mut self.visibility {
            if let Some(generation) = state.surface_generation.checked_add(1) {
                state.surface_generation = generation;
                state.invalidate(HistoryReset::Surface);
            } else {
                state.view_generation = None;
                state.invalidate(HistoryReset::Surface);
            }
        }
    }

    /// Returns the optional observation sink for the host's current stream receipt.
    #[doc(hidden)]
    pub fn frame_observer(&self, frame: FrameId) -> Option<FrameObserver> {
        let pending = self.visibility.as_ref()?.pending.as_ref()?;
        if pending.plan.frame != frame {
            return None;
        }
        pending.observer.clone()
    }

    /// Invalidate temporal continuity after a camera cut or an explicit application reset.
    pub fn reset_frame_history(&mut self) {
        self.invalidate_visibility_view(HistoryReset::Explicit);
    }

    pub(crate) fn reject_visibility_submission(&mut self, submitted: &SubmittedFrame) {
        if let Some(state) = &mut self.visibility
            && state.pending.as_ref().is_some_and(|pending| {
                (pending.plan.frame, pending.plan.attempt) == (submitted.id(), submitted.attempt())
            })
        {
            state.invalidate(HistoryReset::Dropped);
        }
    }

    pub(crate) fn invalidate_visibility_view(&mut self, reason: HistoryReset) {
        if let Some(state) = &mut self.visibility {
            state.invalidate(reason);
        }
    }

    pub(super) fn begin_visibility_frame(
        &mut self,
        scene: &Scene,
        output: ReceiptView,
        vp: Mat4,
        samples: u32,
        cut_epoch: u64,
    ) -> Option<FramePlan> {
        let (Some(state), Some(streaming)) = (&mut self.visibility, &self.streaming) else {
            return None;
        };
        if state.pending.is_some() {
            state.invalidate(HistoryReset::Dropped);
        }
        let stamp = streaming
            .visibility_stamp(
                scene,
                output,
                vp,
                state.view_generation?,
                samples,
                cut_epoch,
            )
            .ok()?;
        state.begin(stamp, output)
    }

    pub(super) fn publish_visibility_frame(&mut self, scene: &Scene, submitted: &SubmittedFrame) {
        let frame = submitted.id();
        if frame.device_generation == self.device_generation
            && let Some(state) = &mut self.visibility
        {
            state.publish(frame, submitted.attempt(), scene);
        }
    }

    #[cfg(test)]
    pub(crate) fn request_visibility_capture(&mut self) {
        if let Some(state) = &mut self.visibility {
            state.capture = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn take_visibility_capture(
        &mut self,
        submitted: &SubmittedFrame,
    ) -> Option<crate::streaming::session::ResidentLease> {
        let state = self.visibility.as_mut()?;
        let accepted = state.accepted.as_ref()?;
        let identity = (submitted.id(), submitted.attempt());
        if (accepted.plan.frame, accepted.plan.attempt) != identity
            || !state
                .diagnostic
                .as_ref()
                .is_some_and(|(frame, attempt, _)| (*frame, *attempt) == identity)
        {
            return None;
        }
        state.diagnostic.take().map(|(_, _, lease)| lease)
    }
}

#[cfg(test)]
#[path = "visibility/state_tests.rs"]
mod state_tests;
