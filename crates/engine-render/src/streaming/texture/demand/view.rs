use std::collections::BTreeMap;
use std::mem::size_of;

use super::{selection, Build, CookedError, Demand, Logical, Phase};
use crate::streaming::session::{SessionError, TextureIntent};
use crate::streaming::{Consumer, ResourceKey, TargetStamp};
use crate::TextureHandle;

#[derive(Clone, Copy)]
pub(crate) struct Coverage {
    pub(crate) texture: TextureHandle,
    pub(crate) pixels: [f32; 2],
    pub(crate) uv: [f32; 2],
}

const VIEW_LIFETIME: u64 = 8;
pub(super) const VIEW_BINDING_BYTES: u64 = 128;

#[derive(Default)]
struct ViewBase {
    retained: Option<u32>,
    exact: Option<u32>,
    sweep: u64,
}

const _: () = assert!(4 * size_of::<(TextureHandle, ViewBase)>() as u64 <= VIEW_BINDING_BYTES);

#[derive(Default)]
struct View {
    bases: BTreeMap<TextureHandle, ViewBase>,
    observed: u64,
    sweep: u64,
    incomplete: bool,
}

#[derive(Default)]
pub(super) struct CoverageState {
    clock: u64,
    views: BTreeMap<u32, View>,
    active: Option<u32>,
    samples: u32,
    new_minimum: bool,
    pub(super) incomplete: bool,
}

impl CoverageState {
    pub(super) fn remove_binding(&mut self, handle: TextureHandle) {
        for view in self.views.values_mut() {
            view.bases.remove(&handle);
        }
    }

    // Fence automatic detail before another scheduler action can use a checked
    // variant whose dimensions differ from the preceding coverage sweep.
    pub(super) fn invalidate(&mut self) {
        self.incomplete |= !self.views.is_empty();
        for view in self.views.values_mut() {
            view.incomplete = true;
        }
    }

    fn expire(&mut self) -> bool {
        let horizon = self.clock.saturating_sub(VIEW_LIFETIME);
        let previous = self.views.len();
        self.views.retain(|_, view| view.observed >= horizon);
        previous != self.views.len()
    }
}

impl Demand {
    pub(in crate::streaming::texture) fn begin_view_step(
        &mut self,
        slot: u32,
        restart: bool,
        new_frame: bool,
    ) -> Result<(), CookedError> {
        let coverage = &mut self.coverage;
        if slot >= self.limits.max_views || coverage.active.is_some() {
            return Err(CookedError::InvalidLimits);
        }
        if new_frame {
            coverage.clock = coverage
                .clock
                .checked_add(1)
                .ok_or(SessionError::IdentityExhausted)?;
        }
        let view = coverage.views.entry(slot).or_default();
        if restart {
            view.sweep = view
                .sweep
                .checked_add(1)
                .ok_or(SessionError::IdentityExhausted)?;
        }
        view.observed = coverage.clock;
        coverage.active = Some(slot);
        coverage.samples = 0;
        coverage.new_minimum = false;
        Ok(())
    }

    /// All bindings of one placement share one coverage sample.
    pub(in crate::streaming::texture) fn observe_placement(
        &mut self,
        samples: [Option<Coverage>; 5],
    ) {
        let coverage = &mut self.coverage;
        if coverage.samples >= self.limits.max_view_samples {
            return;
        }
        let Some(view) = coverage
            .active
            .and_then(|slot| coverage.views.get_mut(&slot))
        else {
            return;
        };
        coverage.samples += 1;
        for sample in samples.into_iter().flatten() {
            let Some(logical) = self.bindings.get(&sample.texture) else {
                continue;
            };
            let base =
                selection::coverage_base(logical.coverage_dimensions(), sample.pixels, sample.uv);
            let bases = view.bases.entry(sample.texture).or_default();
            if bases.sweep != view.sweep {
                bases.sweep = view.sweep;
                bases.exact = None;
            }
            bases.exact = Some(bases.exact.map_or(base, |current| current.min(base)));
            if bases.retained.is_none_or(|prior| base < prior) {
                bases.retained = Some(base);
                coverage.new_minimum = true;
            }
        }
    }

    pub(in crate::streaming::texture) fn finish_view_step(
        &mut self,
        consumer: &Consumer,
        complete: bool,
    ) -> bool {
        let coverage = &mut self.coverage;
        let Some(view) = coverage
            .active
            .take()
            .and_then(|slot| coverage.views.get_mut(&slot))
        else {
            return false;
        };
        view.incomplete = !complete;
        if complete {
            let sweep = view.sweep;
            view.bases.retain(|_, bases| {
                if bases.sweep == sweep {
                    bases.retained = bases.exact;
                    true
                } else {
                    false
                }
            });
        }
        let needs_refresh = coverage.expire() || coverage.new_minimum;
        self.finish_coverage_change(consumer, complete, needs_refresh)
    }

    pub(in crate::streaming::texture) fn touch_view(&mut self, consumer: &Consumer, slot: u32) {
        if let Some(view) = self.coverage.views.get_mut(&slot) {
            self.coverage.clock = self.coverage.clock.saturating_add(1);
            view.observed = self.coverage.clock;
            if self.coverage.expire() {
                self.finish_coverage_change(consumer, false, true);
            }
        }
    }

    pub(in crate::streaming::texture) fn has_view(&self, slot: u32) -> bool {
        self.coverage.views.contains_key(&slot)
    }

    pub(in crate::streaming::texture) fn has_coverage_binding(
        &self,
        texture: TextureHandle,
    ) -> bool {
        self.bindings.contains_key(&texture)
    }

    pub(in crate::streaming::texture) fn clear_view(
        &mut self,
        consumer: &Consumer,
        slot: u32,
    ) -> bool {
        let changed = self.coverage.views.remove(&slot).is_some()
            && self.finish_coverage_change(consumer, false, true);
        if changed {
            consumer.service_notifier()();
        }
        changed
    }

    pub(in crate::streaming::texture) fn mark_view_incomplete(
        &mut self,
        consumer: &Consumer,
        slot: u32,
    ) {
        if let Some(view) = self.coverage.views.get_mut(&slot) {
            view.incomplete = true;
            self.finish_coverage_change(consumer, false, false);
        }
    }

    pub(in crate::streaming::texture) fn confirm_view(&mut self, consumer: &Consumer) {
        self.finish_coverage_change(consumer, true, false);
    }

    fn finish_coverage_change(
        &mut self,
        consumer: &Consumer,
        complete: bool,
        refresh: bool,
    ) -> bool {
        let incomplete = self.coverage.views.values().any(|view| view.incomplete);
        let changed = (complete || refresh) && self.refresh_demand(consumer, complete);
        if incomplete != self.coverage.incomplete {
            self.coverage.incomplete = incomplete;
            self.groups_dirty = true;
            return true;
        }
        changed
    }

    fn refresh_demand(&mut self, consumer: &Consumer, count_stable: bool) -> bool {
        let mut changed = false;
        let mut cancel = None;
        for (&handle, logical) in &mut self.bindings {
            let proposed = self
                .coverage
                .views
                .values()
                .filter_map(|view| view.bases.get(&handle)?.retained)
                .min();
            if proposed != logical.observed {
                let old = logical.desired();
                logical.observed = proposed;
                logical.stable = u8::from(proposed.is_some());
                let new = logical.desired();
                let build = self.build.as_ref().filter(|build| build.handle == handle);
                if old != new
                    && !(self.consumer_id == Some(consumer.id())
                        && logical.target.device_generation == self.generation
                        && keeps_initial_tail(consumer, logical, build, old.zip(new)))
                {
                    logical.cancel_ready();
                    logical.wait = None;
                    if build.is_some() {
                        cancel = Some(handle);
                    }
                }
                logical.suspended = false;
                changed = true;
            } else if count_stable && proposed.is_some() && logical.stable < 3 {
                logical.stable += 1;
                changed = true;
            }
        }
        if let Some(handle) = cancel {
            self.cancel_build(consumer, handle);
        }
        if changed {
            self.groups_dirty = true;
        }
        changed
    }
}

fn keeps_initial_tail(
    consumer: &Consumer,
    logical: &Logical,
    build: Option<&Build>,
    goals: Option<(u32, u32)>,
) -> bool {
    let Some((old, new)) = goals else {
        return false;
    };
    if logical.manual.is_some()
        || logical.environment.is_some()
        || logical.resident.is_some()
        || logical.tail.is_some()
        || logical.suspended
        || logical.terminal
        || logical.blocked_goal.is_some()
        || (build.is_none() && logical.ready.is_none() && logical.wait.is_none())
        || logical.asset.check_source(consumer).is_err()
    {
        return false;
    }
    let Some(variant) = logical.definition().candidates().nth(logical.variant_index) else {
        return false;
    };
    let source = logical.asset.source();
    let tail = if let Some(choice) = &logical.checked {
        let base = variant.tail_base;
        let key = ResourceKey {
            source,
            key: variant.key.mip_key(base),
        };
        if choice.variant != *variant
            || selection::source_base(&choice.packed, *variant, None, old) != Some(base)
            || selection::source_base(&choice.packed, *variant, None, new) != Some(base)
            || choice.packed.mip_address(base as usize) != Some(key)
        {
            return false;
        }
        Some((choice, key))
    } else {
        None
    };

    let same_intent = |intent: &TextureIntent, key| {
        intent.current()
            && intent.target() == logical.target
            && intent.key() == key
            && intent.encoding() == variant.encoding
    };
    match (build, &logical.ready, &logical.wait, tail) {
        (Some(build), None, None, tail)
            if build.target == logical.target && build.variant == *variant =>
        {
            match (&build.phase, tail) {
                (Phase::Prefix { .. }, None) => build.request.is_some_and(|request| {
                    request_matches(
                        build,
                        request,
                        Some(ResourceKey {
                            source,
                            key: variant.key.prefix_key(),
                        }),
                    )
                }),
                (Phase::Levels(capture), Some((choice, key))) => {
                    same_intent(&capture.intent, key)
                        && build.request.is_none_or(|request| {
                            request_matches(
                                build,
                                request,
                                build
                                    .missing()
                                    .and_then(|level| choice.packed.mip_address(level)),
                            )
                        })
                }
                _ => false,
            }
        }
        (None, Some(ready), None, Some((_, key))) => same_intent(&ready.intent, key),
        // Changing a view goal does not change what this original admission
        // was waiting for. Source, variant and binding changes clear the wait.
        (None, None, Some(_), _) => true,
        _ => false,
    }
}

fn request_matches(build: &Build, request: super::Request, key: Option<ResourceKey>) -> bool {
    Some(request.key) == key
        && request.stamp
            == (TargetStamp {
                scene_id: build.target.scene_id,
                slot: build.target.slot,
                generation: build.target.generation,
                logical_revision: build.target.logical_revision,
                device_generation: build.target.device_generation,
                request_epoch: request.stamp.request_epoch,
            })
}

#[cfg(test)]
impl Demand {
    pub(in crate::streaming::texture) fn probe_view_build(&self) -> Option<ViewBuildProbe> {
        let build = self.build.as_ref()?;
        let (intent, accepted) = match &build.phase {
            Phase::Prefix { .. } => (None, 0),
            Phase::Levels(capture) => (
                Some(capture.intent.clone()),
                capture.levels.iter().flatten().count(),
            ),
        };
        Some(ViewBuildProbe {
            ticket: build.request.map(|req| (req.id, req.stamp, req.key)),
            intent,
            accepted,
        })
    }
}

#[cfg(test)]
pub(in crate::streaming::texture) struct ViewBuildProbe {
    pub(in crate::streaming::texture) ticket:
        Option<(crate::streaming::RequestId, TargetStamp, ResourceKey)>,
    pub(in crate::streaming::texture) intent: Option<std::sync::Arc<TextureIntent>>,
    pub(in crate::streaming::texture) accepted: usize,
}
