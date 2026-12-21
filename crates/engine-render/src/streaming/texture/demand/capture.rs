use super::*;

#[derive(Clone, Copy)]
pub(super) struct Admission {
    bytes: u64,
    global: Cost,
    device: Cost,
}

impl Admission {
    pub(super) fn new(bytes: u64, (global, device): (Cost, Cost)) -> Self {
        Self {
            bytes,
            global,
            device,
        }
    }

    fn room(self, demand: &Demand) -> bool {
        fits(&demand.global, self.global) && fits(&demand.device, self.device)
    }
}

#[derive(Clone, Copy)]
pub(super) struct CaptureRoom {
    global: Cost,
    device: Cost,
    retained: u64,
}

impl CaptureRoom {
    fn after_prefix(self, prefix: Self) -> Result<Self, BuildError> {
        let body_cpu = self
            .global
            .cpu
            .checked_add(prefix.retained)
            .ok_or(BuildError::Fault(Rejection::TooLarge(
                "prefix and texture peak",
            )))?;
        let retained = self
            .retained
            .checked_add(prefix.retained)
            .ok_or(BuildError::Fault(Rejection::TooLarge(
                "prefix and texture retention",
            )))?;
        Ok(Self {
            global: Cost {
                cpu: body_cpu.max(prefix.global.cpu),
                slots: self.global.slots.max(prefix.global.slots),
                ..self.global
            },
            retained,
            ..self
        })
    }

    fn discounted(self, cache: u64, detached: u64) -> Self {
        Self {
            global: Cost {
                cpu: self
                    .global
                    .cpu
                    .saturating_sub(cache)
                    .saturating_sub(detached),
                ..self.global
            },
            retained: self.retained.saturating_sub(detached),
            ..self
        }
    }

    fn covers(self, need: Self) -> bool {
        self.global.checked_sub(need.global).is_some()
            && self.device.checked_sub(need.device).is_some()
            && self.retained >= need.retained
    }
}

#[derive(Clone, Copy)]
struct Reclaim {
    admission: Admission,
    room: CaptureRoom,
}

#[derive(Clone, Copy)]
pub(super) struct CaptureWait {
    room: CaptureRoom,
    reclaim: Option<Reclaim>,
}

#[derive(Clone, Copy)]
struct CaptureRequest {
    bytes: u64,
    largest: u64,
    root: bool,
    room: CaptureRoom,
}

impl CaptureRequest {
    fn new(
        consumer: &Consumer,
        bytes: u64,
        largest: u64,
        root: bool,
        (global, device): (Cost, Cost),
    ) -> Result<Self, BuildError> {
        let capture = consumer
            .capture_headroom(largest, root)?
            .checked_add(cpu(bytes))
            .ok_or(BuildError::Fault(Rejection::TooLarge("capture peak")))?;
        let room = CaptureRoom {
            global: Cost {
                cpu: capture.cpu,
                slots: capture.slots.max(global.slots),
                ..global
            },
            device,
            retained: bytes,
        };
        Ok(Self {
            bytes,
            largest,
            root,
            room,
        })
    }
}

struct ChainPlan {
    intent: TextureIntent,
    table_bytes: u64,
    admission: Admission,
    capture: CaptureRequest,
    copy_source: Option<ResidentLease>,
}

impl Demand {
    pub(super) fn start_prefix(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        logical: &Logical,
        variant: TextureVariant,
    ) -> Result<Build, BuildError> {
        let key = ResourceKey {
            source: logical.asset.source(),
            key: variant.key.prefix_key(),
        };
        let entry = consumer.entry(key).ok_or(ktx2::Error::Directory(key.key))?;
        variant
            .key
            .check_prefix_entry(&entry, variant.blob_len, self.limits.manifest.ktx2)?;
        self.check_page(consumer, entry, Priority::ROOT)?;
        let bytes = (size_of::<CheckedVariant>()
            + 256
            + u32::BITS as usize * size_of::<(Entry, ktx2::Level)>()) as u64;
        let request = Self::prefix_request(consumer, bytes, entry.decoded)?;
        let charge = self.reserve_capture(consumer, request, |demand| {
            demand.reclaim_prefix(consumer, logical, variant, request.room)
        })?;
        let wait = CaptureWait {
            room: request.room,
            reclaim: None,
        };
        Ok(Build {
            handle,
            target: logical.target,
            variant,
            request: None,
            phase: Phase::Prefix { charge, wait },
        })
    }

    fn reclaim_prefix(
        &self,
        consumer: &Consumer,
        logical: &Logical,
        variant: TextureVariant,
        prefix: CaptureRoom,
    ) -> Option<Reclaim> {
        // The native directory was preflighted. This estimate can only plan
        // room. Mip reads still require the authenticated prefix.
        let body = self
            .plan_chain(consumer, logical, variant, variant.tail_base, |key| {
                consumer.entry(key)
            })
            .ok()?;
        Some(Reclaim {
            admission: body.admission,
            room: body.capture.room.after_prefix(prefix).ok()?,
        })
    }

    pub(super) fn late_capture_wait(&self, consumer: &Consumer, build: &Build) -> CaptureWait {
        match &build.phase {
            Phase::Prefix { wait, .. } => CaptureWait {
                reclaim: self.bindings.get(&build.handle).and_then(|logical| {
                    self.reclaim_prefix(consumer, logical, build.variant, wait.room)
                }),
                ..*wait
            },
            Phase::Levels(capture) => capture.retry_peak,
        }
    }

    fn prefix_request(
        consumer: &Consumer,
        bytes: u64,
        largest: u64,
    ) -> Result<CaptureRequest, BuildError> {
        CaptureRequest::new(
            consumer,
            bytes,
            largest,
            true,
            (Cost::default(), Cost::default()),
        )
    }

    pub(super) fn start_chain(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        logical: &Logical,
        choice: &CheckedVariant,
        base: u32,
    ) -> Result<Build, BuildError> {
        let plan = self.plan_chain(consumer, logical, choice.variant, base, |key| {
            choice.packed.mip_entry(key.key.part as usize).copied()
        })?;
        if self.ready().count() >= self.ready_capacity()
            && !self.admission_available(plan.admission)
        {
            return Err(BuildError::Wait(Wait::Admission(plan.admission)));
        }
        let reclaim = Reclaim {
            admission: plan.admission,
            room: plan.capture.room,
        };
        let charge = self.reserve_capture(consumer, plan.capture, |_| Some(reclaim))?;
        let retry_peak = CaptureWait {
            room: plan.capture.room,
            reclaim: Some(reclaim),
        };
        let mut levels = Vec::new();
        levels
            .try_reserve_exact(plan.intent.mips() as usize)
            .map_err(|_| StreamError::Allocation)?;
        for level in base as usize..choice.packed.metadata().levels().len() {
            let replay = logical.replay(choice.variant, level);
            if let Some(mip) = &replay {
                self.stats.reused_mip_bytes = self
                    .stats
                    .reused_mip_bytes
                    .saturating_add(mip.bytes().len() as u64);
            }
            levels.push(replay);
        }
        self.intent_epoch = plan.intent.epoch();
        Ok(Build {
            handle,
            target: logical.target,
            variant: choice.variant,
            request: None,
            phase: Phase::Levels(Capture {
                intent: Arc::new(plan.intent),
                levels,
                charge,
                table_bytes: plan.table_bytes,
                retry_peak,
                copy_source: plan.copy_source,
            }),
        })
    }

    pub(in crate::streaming::texture) fn geometry_obligations(
        &self,
        consumer: &Consumer,
    ) -> (Cost, Cost) {
        let mut pinned = Cost::default();
        let mut future = Cost::default();
        for logical in self.bindings.values() {
            if let Some(tail) = logical.tail.as_ref().or(logical.resident.as_ref()) {
                add_tail(&mut pinned, tail.lease.bytes());
                continue;
            }
            if logical.terminal || logical.suspended {
                continue;
            }
            let variant = logical
                .checked
                .as_ref()
                .map(|choice| choice.variant)
                .or_else(|| {
                    selection::select(
                        logical.definition(),
                        logical.variant_index,
                        logical.pbr,
                        &self.formats,
                        consumer,
                        logical.asset.source(),
                        self.limits.manifest.ktx2,
                    )
                    .ok()
                    .flatten()
                });
            let Some(variant) = variant else {
                continue;
            };
            let Ok(plan) = self.plan_chain(consumer, logical, variant, variant.tail_base, |key| {
                consumer.entry(key)
            }) else {
                continue;
            };
            add_tail(&mut pinned, plan.intent.bytes());
            add_tail(&mut future, plan.intent.bytes());
        }
        (pinned, future)
    }

    fn plan_chain(
        &self,
        consumer: &Consumer,
        logical: &Logical,
        variant: TextureVariant,
        base: u32,
        mut entry: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<ChainPlan, BuildError> {
        let epoch =
            self.intent_epoch
                .checked_add(1)
                .ok_or(BuildError::Fault(Rejection::TooLarge(
                    "texture proposal serial",
                )))?;
        let dimensions = variant.base_dimensions;
        let end = u32::BITS - dimensions[0].max(dimensions[1]).leading_zeros();
        let address = |level| ResourceKey {
            source: logical.asset.source(),
            key: variant.key.mip_key(level),
        };
        let (mut tight, mut payload, mut largest, mut root) = (0u64, 0u64, 0u64, true);
        for level in base..end {
            let key = address(level);
            let entry = entry(key).ok_or(ktx2::Error::Directory(key.key))?;
            tight = tight
                .checked_add(entry.decoded)
                .ok_or(BuildError::Fault(Rejection::TooLarge("texture bytes")))?;
            if logical.replay(variant, level as usize).is_some() {
                continue;
            }
            let priority = mip_priority(consumer, logical.resident.is_none(), entry);
            self.check_page(consumer, entry, priority)?;
            payload = payload
                .checked_add(mip_charge(entry.decoded)?)
                .ok_or(BuildError::Fault(Rejection::TooLarge(
                    "detached texture chain",
                )))?;
            largest = largest.max(entry.decoded);
            root &= priority == Priority::ROOT;
        }
        let mut intent = TextureIntent::from_chain(
            logical.target,
            epoch,
            address(base),
            variant.encoding,
            dimensions,
            end.saturating_sub(base),
            tight,
        )
        .map_err(CookedError::from)?;
        let mut copy_source = None;
        let format = variant
            .encoding
            .validate_native()
            .map_err(|_| BuildError::Fault(Rejection::UploadRejected))?
            .format;
        if self.limits.mip_reuse == MipReuse::CompressedSuffix && format.is_compressed() {
            let copy_src = !logical.mip_reuse_disabled
                && format.wgpu_format().is_some_and(|format| {
                    self.formats
                        .features(format)
                        .allowed_usages
                        .contains(wgpu::TextureUsages::COPY_SRC)
                });
            let source = logical
                .resident
                .as_ref()
                .filter(|resident| copy_src && intent.suffix_offset(&resident.intent).is_some());
            intent = intent
                .with_mip_reuse(copy_src, source.map(|resident| resident.intent.as_ref()))
                .map_err(CookedError::from)?;
            copy_source = source.map(|resident| resident.lease.clone());
        }
        if !self.fits_limits(&intent) {
            return Err(BuildError::Fault(Rejection::TooLarge("texture chain")));
        }
        let peak = intent
            .admission_peak(consumer, true)
            .ok_or(BuildError::Fault(Rejection::TooLarge("texture peak")))?;
        let retained_gpu = logical
            .resident
            .iter()
            .chain(&logical.tail)
            .try_fold(Cost::default(), |cost, resident| {
                cost.checked_add(Cost {
                    gpu: resident.lease.bytes(),
                    slots: 1,
                    ..Cost::default()
                })
            })
            .ok_or(BuildError::Fault(Rejection::TooLarge("retained GPU peak")))?;
        for (ledger, need) in [(&self.global, peak.0), (&self.device, peak.1)] {
            if ledger
                .cap()
                .checked_sub(need)
                .and_then(|rest| rest.checked_sub(retained_gpu))
                .is_none()
            {
                return Err(BuildError::Fault(Rejection::TooLarge(
                    "texture peak with resident",
                )));
            }
        }
        let table_bytes = (size_of::<Capture>()
            + size_of::<ResidentChain>()
            + intent.mips() as usize * size_of::<Option<Arc<MipBytes>>>() * 2
            + 128) as u64;
        let bytes = payload
            .checked_add(table_bytes)
            .ok_or(BuildError::Fault(Rejection::TooLarge("texture chain")))?;
        let capture = CaptureRequest::new(consumer, bytes, largest, root, peak)?;
        Ok(ChainPlan {
            admission: Admission::new(intent.frame_upload_bytes(), peak),
            intent,
            table_bytes,
            capture,
            copy_source,
        })
    }

    pub(super) fn admission_available(&self, admission: Admission) -> bool {
        admission.bytes <= self.upload_allowance
            && self.frame_available(false)
            && admission.room(self)
    }

    pub(super) fn capture_sweep(
        &self,
        consumer: Option<&Consumer>,
        arm_frame: bool,
    ) -> CaptureSweep {
        self.capture_state(consumer, arm_frame).with_detached(
            self.bindings
                .iter()
                .map(|(&handle, logical)| (handle, logical)),
        )
    }

    fn capture_state(&self, consumer: Option<&Consumer>, arm_frame: bool) -> CaptureSweep {
        let free = |budget: &Budget| budget.cap().checked_sub(budget.used()).unwrap_or_default();
        let room = CaptureRoom {
            global: free(&self.global),
            device: free(&self.device),
            retained: free(&self.retained).cpu,
        };
        let frame = self.frame_available(arm_frame);
        CaptureSweep {
            room,
            cache: consumer.map_or(0, Consumer::capture_cpu_credit),
            detached: 0,
            allowance: self.upload_allowance,
            frame,
        }
    }

    fn reserve_capture(
        &mut self,
        consumer: &Consumer,
        request: CaptureRequest,
        body: impl FnOnce(&Self) -> Option<Reclaim>,
    ) -> Result<AssetCharge, BuildError> {
        let room = request.room;
        if room.retained > self.retained.cap().cpu {
            return Err(BuildError::Fault(Rejection::TooLarge(
                "detached texture budget",
            )));
        }
        let reserve = |retained: &Budget| {
            AssetCharge::capture(
                consumer,
                retained,
                request.bytes,
                request.largest,
                request.root,
            )
        };
        // Allow the broker to evict its own unpinned cache before dropping
        // owner-local data. Preserve every non-CPU admission cost.
        if self.capture_non_cpu_available(room) {
            match reserve(&self.retained) {
                Ok(charge) => return Ok(charge),
                Err(StreamError::Backpressure) => {}
                Err(StreamError::TooLarge) => {
                    return Err(BuildError::Fault(Rejection::TooLarge(
                        "detached texture peak",
                    )));
                }
                Err(error) => return Err(error.into()),
            }
        }
        let reclaim = body(self);
        if let Some(reclaim) = reclaim {
            let sweep = self.capture_sweep(Some(consumer), false);
            if let Some(plan) = self.victim_plan(&sweep, reclaim) {
                // Eligibility may have changed while choosing victims, including
                // a newly unpinned cache page or another owner's ledger use.
                let current = self.capture_sweep(Some(consumer), false);
                if self.plan_still_fits(&current, reclaim, plan) {
                    self.demote(&current, plan);
                    let current = self.capture_sweep(Some(consumer), false);
                    if current.can_admit(reclaim.admission)
                        && current
                            .room
                            .covers(reclaim.room.discounted(current.cache, 0))
                    {
                        match reserve(&self.retained) {
                            Ok(charge) => return Ok(charge),
                            Err(StreamError::Backpressure) => {}
                            Err(error) => return Err(error.into()),
                        }
                    }
                }
            }
        }
        Err(BuildError::Wait(Wait::Capture(Box::new(CaptureWait {
            room,
            reclaim,
        }))))
    }

    fn capture_non_cpu_available(&self, room: CaptureRoom) -> bool {
        fits(
            &self.global,
            Cost {
                cpu: 0,
                ..room.global
            },
        ) && fits(&self.device, room.device)
    }

    pub(in crate::streaming::texture) fn arm_capture_waits(&mut self, consumer: &Consumer) {
        let clear = consumer.set_texture_retention_wait(&self.retained, None);
        let queue_full = self.build.is_none() && self.ready().count() >= self.ready_capacity();
        let mut waiting = false;
        let mut has_frame_wait = queue_full;
        for logical in self.bindings.values() {
            match logical.wait.as_ref() {
                Some(Wait::Capture(wait)) => {
                    waiting = true;
                    has_frame_wait |= wait
                        .reclaim
                        .is_some_and(|reclaim| reclaim.admission.bytes <= self.upload_allowance);
                }
                Some(Wait::Admission(admission)) => {
                    waiting = true;
                    has_frame_wait |= admission.bytes <= self.upload_allowance;
                }
                _ => {}
            }
        }
        if !waiting {
            if queue_full {
                self.frame_available(true);
            }
            return;
        }
        let sweep = self.capture_sweep(Some(consumer), has_frame_wait);
        let mut dimensions_changed = false;
        for (&handle, logical) in &mut self.bindings {
            let registration = match logical.wait.as_ref() {
                Some(Wait::Capture(wait)) => {
                    let (ordinary, recovery) = sweep.opportunities(handle, logical, **wait);
                    if sweep.room.covers(ordinary)
                        || recovery.is_some_and(|room| sweep.room.covers(room))
                    {
                        continue;
                    }
                    clear.clone().and_then(|()| {
                        sweep.arm(consumer, &self.device, &self.retained, ordinary)?;
                        if let Some(recovery) = recovery {
                            match sweep.arm(consumer, &self.device, &self.retained, recovery) {
                                // The more conservative recovery option can be permanently
                                // unavailable while ordinary prefix capture remains valid.
                                Ok(()) | Err(StreamError::TooLarge) => {}
                                Err(error) => return Err(error),
                            }
                        }
                        Ok(())
                    })
                }
                Some(Wait::Admission(admission)) if sweep.allow_admission(*admission) => sweep.arm(
                    consumer,
                    &self.device,
                    &self.retained,
                    CaptureRoom::from_admission(*admission),
                ),
                _ => continue,
            };
            if let Err(error) = registration {
                let reason = match error {
                    StreamError::TooLarge => Rejection::TooLarge("texture retry peak"),
                    _ => Rejection::Page(error),
                };
                let variant = logical
                    .definition()
                    .candidates()
                    .nth(logical.variant_index)
                    .map(|variant| variant.key);
                logical.set_failure(variant, None, reason);
                dimensions_changed |= logical.reject_variant();
                self.stats.faults = self.stats.faults.saturating_add(1);
                self.groups_dirty = true;
                consumer.service_notifier()();
            }
        }
        if dimensions_changed {
            self.invalidate_coverage();
        }
    }
}

pub(super) struct CaptureSweep {
    room: CaptureRoom,
    cache: u64,
    detached: u64,
    allowance: u64,
    frame: bool,
}

impl CaptureRoom {
    fn from_admission(admission: Admission) -> Self {
        Self {
            global: admission.global,
            device: admission.device,
            retained: 0,
        }
    }
}

impl CaptureSweep {
    fn with_detached<'a>(
        mut self,
        bindings: impl Iterator<Item = (TextureHandle, &'a Logical)>,
    ) -> Self {
        if self.frame {
            // Count eligible releases once for the sweep. Each request later
            // excludes only its own contribution, keeping scans linear.
            self.detached = bindings
                .filter_map(|(handle, logical)| self.victim(handle, logical))
                .fold(0u64, |total, victim| {
                    total.saturating_add(victim.bytes(true))
                });
        }
        self
    }

    fn allow_admission(&self, admission: Admission) -> bool {
        self.frame && admission.bytes <= self.allowance
    }

    fn can_admit(&self, admission: Admission) -> bool {
        self.allow_admission(admission) && self.room.covers(CaptureRoom::from_admission(admission))
    }

    fn opportunities(
        &self,
        handle: TextureHandle,
        logical: &Logical,
        wait: CaptureWait,
    ) -> (CaptureRoom, Option<CaptureRoom>) {
        let ordinary = wait.room.discounted(self.cache, 0);
        let recovery = wait
            .reclaim
            .filter(|reclaim| self.allow_admission(reclaim.admission))
            .and_then(|reclaim| {
                let own = self
                    .victim(handle, logical)
                    .map_or(0, |victim| victim.bytes(true));
                let credit = self.detached.saturating_sub(own);
                (credit > 0).then(|| reclaim.room.discounted(self.cache, credit))
            });
        (ordinary, recovery)
    }

    pub(super) fn available(
        &self,
        handle: TextureHandle,
        logical: &Logical,
        wait: CaptureWait,
    ) -> bool {
        let (ordinary, recovery) = self.opportunities(handle, logical, wait);
        self.room.covers(ordinary) || recovery.is_some_and(|room| self.room.covers(room))
    }

    fn arm(
        &self,
        consumer: &Consumer,
        device: &Budget,
        retained: &Budget,
        room: CaptureRoom,
    ) -> Result<(), StreamError> {
        let unsatisfied = |free: Cost, need: Cost| Cost {
            cpu: if need.cpu > free.cpu { need.cpu } else { 0 },
            gpu: if need.gpu > free.gpu { need.gpu } else { 0 },
            staging: if need.staging > free.staging {
                need.staging
            } else {
                0
            },
            slots: if need.slots > free.slots {
                need.slots
            } else {
                0
            },
        };
        let global = unsatisfied(self.room.global, room.global);
        let device_cost = unsatisfied(self.room.device, room.device);
        if global != Cost::default() || device_cost != Cost::default() {
            consumer.set_texture_budget_wait(
                device,
                Some(TextureWait::Capture),
                Some((global, device_cost)),
            )?;
        }
        if self.room.retained < room.retained {
            consumer.set_texture_retention_wait(
                retained,
                Some((Cost::default(), cpu(room.retained))),
            )?;
        }
        Ok(())
    }

    fn victim(&self, handle: TextureHandle, logical: &Logical) -> Option<Victim> {
        let (serial, admission, payload) = if let Some(ready) = &logical.ready {
            let admission = Admission::new(ready.intent.frame_upload_bytes(), ready.peak);
            if !ready.intent.current() || ready.intent.pinned() || self.can_admit(admission) {
                return None;
            }
            let mut payload = ready.tables.bytes();
            for mip in &ready.levels {
                if Arc::strong_count(mip) == 1 {
                    payload = payload.checked_add(mip_charge(mip.bytes().len() as u64).ok()?)?;
                }
            }
            (ready.intent.epoch(), admission, payload)
        } else {
            let admission = match logical.wait.as_ref()? {
                Wait::Admission(admission) => *admission,
                Wait::Capture(wait) => wait.reclaim?.admission,
                Wait::Scheduler(_) => return None,
            };
            if self.can_admit(admission) {
                return None;
            }
            (u64::MAX, admission, 0)
        };
        let prefix = if logical.resident.is_none() && logical.tail.is_none() {
            logical
                .checked
                .as_ref()
                .map_or(0, |choice| choice._charge.bytes())
        } else {
            0
        };
        (payload > 0 || prefix > 0).then_some(Victim {
            order: (logical.resident.is_none(), serial, handle),
            admission,
            payload,
            prefix,
        })
    }
}

type VictimOrder = (bool, u64, TextureHandle);

#[derive(Clone, Copy)]
struct VictimPlan {
    last: VictimOrder,
    prefixes: bool,
}

struct Victim {
    order: VictimOrder,
    admission: Admission,
    payload: u64,
    prefix: u64,
}

impl Victim {
    fn bytes(&self, prefixes: bool) -> u64 {
        if prefixes {
            self.payload.saturating_add(self.prefix)
        } else {
            self.payload
        }
    }
}

impl Demand {
    fn victim_plan(&self, sweep: &CaptureSweep, reclaim: Reclaim) -> Option<VictimPlan> {
        if !sweep.can_admit(reclaim.admission)
            || !sweep
                .room
                .covers(reclaim.room.discounted(sweep.cache, sweep.detached))
        {
            return None;
        }
        let room = reclaim.room.discounted(sweep.cache, 0);
        let needed = room
            .global
            .cpu
            .saturating_sub(sweep.room.global.cpu)
            .max(room.retained.saturating_sub(sweep.room.retained));
        if needed == 0 {
            return None;
        }
        // Only the selected operation finds an ordered set of victims. Keep
        // authenticated metadata whenever payload releases alone suffice.
        for prefixes in [false, true] {
            let mut remaining = needed;
            let mut after = None;
            while let Some(victim) = self.next_victim(sweep, prefixes, after, None) {
                remaining = remaining.saturating_sub(victim.bytes(prefixes));
                if remaining == 0 {
                    return Some(VictimPlan {
                        last: victim.order,
                        prefixes,
                    });
                }
                after = Some(victim.order);
            }
        }
        None
    }

    fn next_victim(
        &self,
        sweep: &CaptureSweep,
        prefixes: bool,
        after: Option<VictimOrder>,
        last: Option<VictimOrder>,
    ) -> Option<Victim> {
        self.bindings
            .iter()
            .filter_map(|(&handle, logical)| {
                sweep.victim(handle, logical).filter(|victim| {
                    victim.bytes(prefixes) > 0
                        && after.is_none_or(|after| victim.order > after)
                        && last.is_none_or(|last| victim.order <= last)
                })
            })
            .min_by_key(|victim| victim.order)
    }

    fn plan_still_fits(&self, sweep: &CaptureSweep, reclaim: Reclaim, plan: VictimPlan) -> bool {
        if !sweep.can_admit(reclaim.admission)
            || sweep.room.covers(reclaim.room.discounted(sweep.cache, 0))
        {
            return false;
        }
        let credit = self
            .bindings
            .iter()
            .filter_map(|(&handle, logical)| {
                sweep
                    .victim(handle, logical)
                    .filter(|victim| victim.order <= plan.last)
            })
            .fold(0u64, |total, victim| {
                total.saturating_add(victim.bytes(plan.prefixes))
            });
        sweep
            .room
            .covers(reclaim.room.discounted(sweep.cache, credit))
    }

    fn demote(&mut self, sweep: &CaptureSweep, plan: VictimPlan) {
        let mut dimensions_changed = false;
        let mut after = None;
        while let Some(victim) = self.next_victim(sweep, plan.prefixes, after, Some(plan.last)) {
            let Some(logical) = self.bindings.get_mut(&victim.order.2) else {
                break;
            };
            let dimensions = logical.coverage_dimensions();
            logical.cancel_ready();
            if plan.prefixes && victim.prefix > 0 {
                logical.checked = None;
            }
            logical.wait = Some(Wait::Admission(victim.admission));
            dimensions_changed |= dimensions != logical.coverage_dimensions();
            after = Some(victim.order);
        }
        if dimensions_changed {
            self.invalidate_coverage();
        }
    }
}

#[cfg(test)]
impl Demand {
    pub(in crate::streaming::texture) fn recovery_scan_visits(
        &self,
        consumer: &Consumer,
    ) -> (usize, usize) {
        let mut aggregate_visits = 0;
        let mut request_visits = 0;
        let sweep = self.capture_state(Some(consumer), false).with_detached(
            self.bindings
                .iter()
                .map(|(&handle, logical)| (handle, logical))
                .inspect(|_| aggregate_visits += 1),
        );
        for (&handle, logical) in &self.bindings {
            if let Some(Wait::Capture(wait)) = logical.wait.as_ref() {
                request_visits += 1;
                assert!(!sweep.available(handle, logical, **wait));
            }
        }
        (aggregate_visits, request_visits)
    }
}

fn add_tail(cost: &mut Cost, bytes: u64) {
    cost.gpu = cost.gpu.saturating_add(bytes);
    cost.slots = cost.slots.saturating_add(1);
}
