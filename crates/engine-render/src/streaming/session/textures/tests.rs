#![cfg(test)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use super::*;
use crate::streaming::codec::{Decode, Sampling, TextureFormat};
use crate::streaming::session::{
    BufferStatus, BufferTarget, CompletionSource, CompletionToken, ExecutionLane, FrameUses,
    PassId, Phase, Receipt, ResourceUse, Retirement, SessionLimits, SubmittedFrame,
};
use crate::streaming::{
    Key, MemorySource, PackLimits, PackWriter, PageSpec, SourceId, StreamHub, StreamLimits,
};

const TARGET: TextureTarget = TextureTarget {
    scene_id: 2,
    slot: 3,
    generation: 4,
    logical_revision: 5,
    device_generation: 1,
    binding_epoch: 6,
};
const KEY: ResourceKey = ResourceKey {
    source: SourceId {
        namespace: 7,
        version: 8,
    },
    key: Key {
        asset: 9,
        revision: 10,
        variant: 11,
        kind: KTX2_MIP_KIND,
        part: 0,
    },
};
const ENCODING: TextureEncoding = TextureEncoding::native(
    TextureFormat::Rgba8Unorm,
    Decode::Direct,
    Sampling::Filtering,
);
const TEXTURE_BYTES: u64 = 72;
const STAGING_BYTES: u64 = 2048;
const WAIT: Duration = Duration::from_secs(5);

fn intent(epoch: u64) -> Arc<TextureIntent> {
    TextureIntent::new(TARGET, epoch, KEY, ENCODING, [3, 5], 3, TEXTURE_BYTES).unwrap()
}

const CAP: Cost = Cost {
    cpu: 16 << 20,
    gpu: 1024,
    staging: 1 << 16,
    slots: 64,
};

struct Setup {
    hub: StreamHub,
    session: StreamSession,
    retirement: Retirement,
    global: Budget,
    device: Budget,
    wake: Receiver<()>,
}

fn setup(max_frames: usize, device_cap: Cost) -> Setup {
    let global = Budget::new(CAP);
    let device = Budget::new(device_cap);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (send, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = send.send(());
        }))
        .unwrap();
    let limits = SessionLimits {
        max_frames,
        ..SessionLimits::default()
    };
    let mut session = StreamSession::new(consumer, device.clone(), limits).unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(TARGET.device_generation).unwrap();
    Setup {
        hub,
        session,
        retirement,
        global,
        device,
        wake,
    }
}

fn start(session: &mut StreamSession) -> (FrameUses, PassId) {
    let mut frame = session.begin_frame(TARGET.device_generation).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    (frame, upload)
}

fn pending(session: &mut StreamSession, intent: &Arc<TextureIntent>) -> PendingTexture {
    session
        .prepare_texture(Arc::clone(intent))
        .unwrap()
        .unwrap()
}

fn stage(
    session: &mut StreamSession,
    frame: &mut FrameUses,
    upload: PassId,
    intent: &Arc<TextureIntent>,
) -> TextureCandidate {
    let prepared = pending(session, intent);
    frame.stage_texture(upload, prepared, ()).unwrap()
}

fn sample(range: ResourceRange) -> ResourceUse {
    ResourceUse {
        range,
        usage: Usage::SAMPLED,
        access: super::super::Access::Read,
    }
}

fn submit(frame: FrameUses) -> (SubmittedFrame, CompletionToken) {
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    (receipt.mark_submitted(&[token]).unwrap(), token)
}

fn no_wake(wake: &Receiver<()>) {
    assert_eq!(
        wake.recv_timeout(Duration::from_millis(40)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
}

#[test]
fn validates_variant_base_format_and_total_block_bytes() {
    let mut key = KEY;
    key.key.part = 1;
    let encoding = TextureEncoding::native(
        TextureFormat::Bc5RgUnorm,
        Decode::NormalXyUnorm,
        Sampling::Filtering,
    );
    let compressed = TextureIntent::new(TARGET, 1, key, encoding, [16, 16], 4, 112).unwrap();
    assert_eq!(compressed.dimensions(), [8, 8]);
    assert_eq!(compressed.key(), key);
    assert_eq!(compressed.encoding(), encoding);
    assert_eq!(compressed.staging_bytes(), 1280);
    assert_eq!(intent(1).staging_bytes(), STAGING_BYTES);
    let unknown = TextureEncoding {
        codec: 99,
        ..encoding
    };
    let mut invalid_key = key;
    invalid_key.key.kind = 1;
    for (candidate, format, dimensions, mips, bytes) in [
        (key, unknown, [16, 16], 4, 112),
        (invalid_key, encoding, [16, 16], 4, 112),
        (key, encoding, [15, 16], 4, 112),
        (key, encoding, [0, 16], 4, 112),
        (key, encoding, [1, 1], 1, 16),
        (key, encoding, [16, 16], 3, 112),
        (key, encoding, [16, 16], 4, 113),
    ] {
        assert!(matches!(
            TextureIntent::new(TARGET, 1, candidate, format, dimensions, mips, bytes),
            Err(SessionError::InvalidResource)
        ));
    }
}

#[test]
fn compressed_suffix_requires_exact_content_binding_and_extent() {
    let encoding = TextureEncoding::native(
        TextureFormat::Bc5RgUnorm,
        Decode::Direct,
        Sampling::Filtering,
    );
    let destination = TextureIntent::from_chain(TARGET, 2, KEY, encoding, [16, 8], 5, 208).unwrap();
    let mut key = KEY;
    key.key.part = 1;
    let source = |target, key, encoding, dimensions, bytes| {
        TextureIntent::from_chain(target, 1, key, encoding, dimensions, 4, bytes)
            .unwrap()
            .with_mip_reuse(true, None)
            .unwrap()
    };
    let matching = source(TARGET, key, encoding, [16, 8], 80);
    assert_eq!(destination.suffix_offset(&matching), Some(1));
    let mut stale = key;
    stale.source.version += 1;
    let mut wrong_revision = key;
    wrong_revision.key.revision += 1;
    let mut variant = key;
    variant.key.variant += 1;
    for different_key in [stale, wrong_revision, variant] {
        assert_eq!(
            destination.suffix_offset(&source(TARGET, different_key, encoding, [16, 8], 80)),
            None
        );
    }
    for target in [
        TextureTarget {
            binding_epoch: 2,
            ..TARGET
        },
        TextureTarget {
            logical_revision: 2,
            ..TARGET
        },
        TextureTarget {
            device_generation: 2,
            ..TARGET
        },
    ] {
        assert_eq!(
            destination.suffix_offset(&source(target, key, encoding, [16, 8], 80)),
            None
        );
    }
    let old_encoding = TextureEncoding::native(
        TextureFormat::Bc5RgUnorm,
        Decode::NormalXyUnorm,
        Sampling::Filtering,
    );
    assert_eq!(
        destination.suffix_offset(&source(TARGET, key, old_encoding, [16, 8], 80)),
        None
    );
    assert_eq!(
        destination.suffix_offset(&source(TARGET, key, encoding, [24, 8], 112)),
        None
    );
    assert_eq!(
        destination.suffix_offset(
            &TextureIntent::from_chain(TARGET, 1, key, encoding, [16, 8], 4, 80).unwrap()
        ),
        None
    );

    let promotion = destination.with_mip_reuse(true, Some(&matching)).unwrap();
    assert_eq!(promotion.bytes(), 208);
    assert_eq!(promotion.upload_mips(), 1);
    assert_eq!(promotion.upload_bytes(), 128);
    assert_eq!(promotion.frame_upload_bytes(), 512);
    assert_eq!(promotion.staging_bytes(), 512);
}

#[test]
fn acquisition_and_recording_share_exact_texture_peak() {
    let setup = setup(1, CAP);
    let intent = intent(1);
    for needs_frame in [false, true] {
        let peak = intent
            .admission_peak(setup.session.texture_consumer(), needs_frame)
            .unwrap();
        assert_eq!(Some(peak), setup.session.texture_peak(&intent, needs_frame));
        assert_eq!(peak.0.slots, 3 + u32::from(needs_frame));
        assert_eq!(peak.1.slots, 1 + u32::from(needs_frame));
        assert_eq!(peak.0.gpu, TEXTURE_BYTES);
        assert_eq!(peak.1.staging, STAGING_BYTES);
    }
}

#[test]
fn one_frame_fits_exact_gpu_and_staging_with_delivery_slots_preserved() {
    let mut setup = setup(
        1,
        Cost {
            slots: 2,
            gpu: TEXTURE_BYTES,
            staging: STAGING_BYTES,
            ..CAP
        },
    );
    let intent = intent(1);
    let global_base = setup.global.used();
    let mut pressure = setup
        .global
        .reserve(Cost {
            slots: setup.global.cap().slots - global_base.slots - 3,
            ..Cost::default()
        })
        .unwrap();
    assert!(setup.session.texture_cost_fits(&intent));
    assert!(!setup.session.texture_may_prepare(&intent));
    no_wake(&setup.wake);
    drop(pressure.split(FRAME_SLOT).unwrap());
    setup.wake.recv_timeout(WAIT).unwrap();
    assert!(setup.session.texture_may_prepare(&intent));

    let (mut frame, upload) = start(&mut setup.session);
    let candidate = stage(&mut setup.session, &mut frame, upload, &intent);
    assert_eq!(
        setup.device.used(),
        intent.charge().checked_add(FRAME_SLOT).unwrap()
    );
    assert_eq!(setup.global.cap().slots - setup.global.used().slots, 2);
    assert!(
        !setup
            .session
            .texture_frame_available(TARGET.device_generation)
    );
    let (mut submitted, token) = submit(frame);
    let mut residents = submitted.take_textures(setup.session.owner()).unwrap();
    assert_eq!(residents.len(), 1);
    assert_eq!(residents[0].lease().id(), candidate.lease().id());
    assert!(setup.retirement.complete(token));
    assert!(
        setup
            .session
            .texture_frame_available(TARGET.device_generation)
    );
    setup.wake.recv_timeout(WAIT).unwrap();

    assert_eq!(setup.device.used().staging, 0);
    assert_eq!(setup.device.used().slots, 1);
    assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
    let second_frame = setup.session.begin_frame(TARGET.device_generation).unwrap();
    drop(second_frame);
    residents.clear();
    drop(candidate);
    drop(pressure);
    assert_eq!(setup.global.used(), global_base);
    assert_eq!(setup.device.used(), Cost::default());
}

#[test]
fn readback_recording_can_stage_texture_without_a_second_frame_slot() {
    let mut setup = setup(1, Cost { slots: 3, ..CAP });
    let (mut frame, readback) = setup
        .session
        .begin_readback(TARGET.device_generation, 16)
        .unwrap();
    let proposal = intent(1);
    assert!(!setup.session.texture_may_prepare(&proposal));
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let candidate = stage(&mut setup.session, &mut frame, upload, &proposal);
    assert_eq!(setup.device.used().slots, 3);
    assert_eq!(setup.session.stats().held_frames, 1);

    let (mut submitted, token) = submit(frame);
    assert_eq!(
        submitted
            .take_textures(setup.session.owner())
            .unwrap()
            .len(),
        1
    );
    drop(candidate);
    assert!(setup.retirement.complete(token));
    assert_eq!(setup.device.used().gpu, 16);
    drop(readback);
    assert_eq!(setup.device.used(), Cost::default());
}

#[test]
fn later_larger_texture_does_not_replace_the_earlier_feasible_wait() {
    let setup = setup(1, CAP);
    let small = TextureIntent::new(TARGET, 1, KEY, ENCODING, [1, 1], 1, 4).unwrap();
    let large = intent(2);
    for wait in [TextureWait::Frame, TextureWait::Upload] {
        let mut staging = setup
            .device
            .reserve(Cost {
                staging: CAP.staging,
                ..Cost::default()
            })
            .unwrap();
        for proposal in [&small, &large] {
            if matches!(wait, TextureWait::Frame) {
                assert!(!setup.session.texture_may_prepare(proposal));
            } else {
                // Recording predicates apply the same ordering, with the frame already paid.
                let peak = setup.session.texture_peak(proposal, false).unwrap();
                setup.session.texture_wait(wait, Some(peak)).unwrap();
            }
        }
        no_wake(&setup.wake);
        drop(
            staging
                .split(Cost {
                    staging: small.staging_bytes(),
                    ..Cost::default()
                })
                .unwrap(),
        );
        setup.wake.recv_timeout(WAIT).unwrap();
        assert!(setup.session.texture_may_prepare(&small));
        no_wake(&setup.wake);
        drop(staging);
    }
}

#[test]
fn incomparable_texture_waits_wake_once_on_blocking_pressure_relief_and_clear() {
    let mut setup = setup(1, CAP);
    let wide = TextureIntent::new(TARGET, 1, KEY, ENCODING, [128, 1], 8, 1020).unwrap();
    let tall = TextureIntent::new(TARGET, 2, KEY, ENCODING, [1, 32], 6, 252).unwrap();
    assert!(wide.bytes() > tall.bytes());
    assert!(wide.staging_bytes() < tall.staging_bytes());

    let gpu = setup
        .device
        .reserve(Cost {
            gpu: CAP.gpu - 512,
            ..Cost::default()
        })
        .unwrap();
    let mut staging = setup
        .device
        .reserve(Cost {
            staging: CAP.staging,
            ..Cost::default()
        })
        .unwrap();
    let cpu = setup
        .global
        .reserve(Cost {
            cpu: 16,
            ..Cost::default()
        })
        .unwrap();
    assert!(!setup.session.texture_may_prepare(&wide));
    assert!(!setup.session.texture_may_prepare(&tall));
    drop(cpu);
    no_wake(&setup.wake);

    drop(
        staging
            .split(Cost {
                staging: 256,
                ..Cost::default()
            })
            .unwrap(),
    );
    setup.wake.recv_timeout(WAIT).unwrap();
    assert!(!setup.session.texture_may_prepare(&wide));
    assert!(!setup.session.texture_may_prepare(&tall));
    no_wake(&setup.wake);
    drop(
        staging
            .split(Cost {
                staging: tall.staging_bytes() - 256,
                ..Cost::default()
            })
            .unwrap(),
    );
    setup.wake.recv_timeout(WAIT).unwrap();
    assert!(setup.session.texture_may_prepare(&tall));
    assert!(!setup.session.texture_may_prepare(&wide));

    setup
        .session
        .texture_wait(TextureWait::Frame, None)
        .unwrap();
    drop(gpu);
    no_wake(&setup.wake);
    let gpu = setup
        .device
        .reserve(Cost {
            gpu: CAP.gpu,
            ..Cost::default()
        })
        .unwrap();
    assert!(!setup.session.texture_may_prepare(&wide));
    assert!(!setup.session.texture_may_prepare(&tall));
    setup.session.replace_device(2, Budget::new(CAP)).unwrap();
    drop(gpu);
    drop(staging);
    no_wake(&setup.wake);
}

#[test]
fn rejects_permanently_short_device_and_wakes_active_frame_upload_separately() {
    let proposal = intent(1);
    let mut impossible = setup(1, Cost { slots: 1, ..CAP });
    assert!(!impossible.session.texture_cost_fits(&proposal));
    assert!(!impossible.session.texture_may_prepare(&proposal));
    let (frame, _) = start(&mut impossible.session);
    assert!(matches!(
        impossible.session.prepare_texture(proposal.clone()),
        Err(SessionError::TooLarge)
    ));
    drop(frame);
    no_wake(&impossible.wake);

    let mut pressured = setup(1, Cost { slots: 2, ..CAP });
    let (mut frame, upload) = start(&mut pressured.session);
    let blocker = pressured.device.reserve(FRAME_SLOT).unwrap();
    assert!(matches!(
        pressured.session.prepare_texture(proposal.clone()),
        Err(SessionError::Budget(LimitError::Exceeded))
    ));
    assert_eq!(pressured.device.used().gpu, 0);
    no_wake(&pressured.wake);
    drop(blocker);
    pressured.wake.recv_timeout(WAIT).unwrap();
    let candidate = stage(&mut pressured.session, &mut frame, upload, &proposal);
    drop(candidate);
    drop(frame);
    assert_eq!(pressured.device.used(), Cost::default());
}

#[test]
fn only_ordered_sampled_main_draws_create_one_shot_visible_evidence() {
    let mut setup = setup(1, CAP);
    let other = self::setup(1, CAP);
    let proposal = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let candidate = stage(&mut setup.session, &mut frame, upload, &proposal);
    let lease = candidate.lease();
    let requested = sample(proposal.range());
    let wrong = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        frame.record_use(wrong, lease, requested),
        Err(SessionError::UnorderedUse)
    ));
    assert!(matches!(
        frame.mark_visible(wrong, lease),
        Err(SessionError::InvalidUse)
    ));
    let depth = frame
        .add_pass(Phase::Depth, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame.record_use(depth, lease, requested).unwrap();
    assert!(matches!(
        frame.mark_visible(depth, lease),
        Err(SessionError::InvalidUse)
    ));
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[depth])
        .unwrap();
    frame.record_use(draw, lease, requested).unwrap();
    frame.record_use(draw, lease, requested).unwrap();
    frame.mark_visible(draw, lease).unwrap();
    frame.mark_visible(draw, lease).unwrap();
    let copied = frame
        .add_pass(Phase::Readback, ExecutionLane::WGPU, &[draw])
        .unwrap();
    assert!(matches!(
        frame.mark_visible(copied, lease),
        Err(SessionError::InvalidUse)
    ));

    let (mut submitted, token) = submit(frame);
    assert!(setup.retirement.complete(token));
    assert!(!setup.session.texture_in_use(lease.id()));
    let owner = setup.session.owner();
    assert!(matches!(
        submitted.take_textures(other.session.owner()),
        Err(SessionError::WrongOwner)
    ));
    assert!(matches!(
        submitted.take_visible_textures(other.session.owner()),
        Err(SessionError::WrongOwner)
    ));
    assert_eq!(
        submitted.take_visible_textures(owner).unwrap(),
        [lease.id()]
    );
    assert!(submitted.take_visible_textures(owner).unwrap().is_empty());
    assert!(Arc::ptr_eq(
        submitted.take_textures(owner).unwrap()[0].intent(),
        &proposal
    ));
    assert!(submitted.take_textures(owner).unwrap().is_empty());
}

#[test]
fn duplicate_proposals_are_atomic_and_replacements_may_share_the_content_key() {
    let mut setup = setup(3, CAP);
    let old = intent(1);
    let equal_but_independent = intent(1);
    let new = intent(2);
    let (mut first, first_pass) = start(&mut setup.session);
    let (mut second, second_pass) = start(&mut setup.session);
    let pending_first = pending(&mut setup.session, &old);
    let pending_second = pending(&mut setup.session, &equal_but_independent);
    let first_candidate = first.stage_texture(first_pass, pending_first, ()).unwrap();
    assert!(first.texture_candidate(&equal_but_independent).is_none());
    assert!(matches!(
        second.stage_texture(second_pass, pending_second, ()),
        Err(SessionError::FrameState)
    ));
    assert!(
        setup
            .session
            .prepare_texture(old.clone())
            .unwrap()
            .is_none()
    );
    let second_candidate = stage(&mut setup.session, &mut second, second_pass, &new);
    assert_ne!(first_candidate.lease().id(), second_candidate.lease().id());
    assert_eq!(
        first_candidate.lease().key(),
        second_candidate.lease().key()
    );
    old.revoke();
    assert!(first.texture_candidate(&old).is_none());
    assert!(second.texture_candidate(&new).is_some());
    assert!(matches!(
        first.seal().unwrap().mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    let (mut submitted, token) = submit(second);
    assert!(
        submitted
            .take_visible_textures(setup.session.owner())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        submitted
            .take_textures(setup.session.owner())
            .unwrap()
            .len(),
        1
    );
    assert!(setup.retirement.complete(token));
}

#[test]
fn defer_reissues_upload_only_with_a_new_pass_incarnation() {
    let mut setup = setup(1, CAP);
    let intent = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let candidate = stage(&mut setup.session, &mut frame, upload, &intent);
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame
        .record_use(draw, candidate.lease(), sample(intent.range()))
        .unwrap();
    frame.mark_visible(draw, candidate.lease()).unwrap();

    let deferred = frame.seal().unwrap().defer().unwrap();
    let mut reopened = deferred.reopen().unwrap();
    let fresh = reopened.deferred_passes();
    assert_eq!(fresh.len(), 1);
    assert_ne!(fresh[0], upload);
    assert!(matches!(
        reopened.add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload]),
        Err(SessionError::InvalidUse)
    ));
    assert_eq!(
        reopened.texture_candidate(&intent).unwrap().lease().id(),
        candidate.lease().id()
    );
    let (mut submitted, token) = submit(reopened);
    assert!(
        submitted
            .take_visible_textures(setup.session.owner())
            .unwrap()
            .is_empty()
    );
    assert!(setup.retirement.complete(token));
}

#[test]
fn a_revoked_deferred_candidate_cannot_reopen_or_block_its_replacement() {
    let mut setup = setup(1, CAP);
    let old = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let prepared = pending(&mut setup.session, &old);
    old.revoke();
    assert!(matches!(
        frame.stage_texture(upload, prepared, ()),
        Err(SessionError::StaleTarget)
    ));
    assert_eq!(setup.device.used(), FRAME_SLOT);
    let second = intent(2);
    let staged = stage(&mut setup.session, &mut frame, upload, &second);
    let deferred = frame.seal().unwrap().defer().unwrap();
    drop(staged);
    second.revoke();
    assert!(matches!(deferred.reopen(), Err(SessionError::StaleTarget)));
    assert_eq!(setup.device.used(), Cost::default());
    assert!(setup.session.texture_may_prepare(&intent(3)));
}

#[test]
fn dropping_unpublished_proof_wakes_after_last_token_even_below_frame_capacity() {
    let mut setup = setup(2, CAP);
    let proposal = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let staged = stage(&mut setup.session, &mut frame, upload, &proposal);
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let first = receipt.id().completion(CompletionSource::WGPU, 1);
    let last = receipt.id().completion(CompletionSource::METAL, 3);
    drop(receipt.mark_submitted(&[first, last]).unwrap());
    drop(staged);
    assert!(!setup.session.texture_may_prepare(&proposal));
    no_wake(&setup.wake);
    assert!(!setup.retirement.complete(last));
    assert!(!setup.retirement.complete(last));
    assert_eq!(setup.device.used().staging, STAGING_BYTES);
    no_wake(&setup.wake);
    assert!(setup.retirement.complete(first));
    setup.wake.recv_timeout(WAIT).unwrap();
    assert!(setup.session.texture_may_prepare(&proposal));
    assert_eq!(setup.device.used(), Cost::default());
}

#[test]
fn later_sampled_frames_keep_the_allocation_across_out_of_order_completion() {
    let mut setup = setup(3, CAP);
    let proposal = intent(1);
    let (mut first, pass) = start(&mut setup.session);
    let staged = stage(&mut setup.session, &mut first, pass, &proposal);
    let lease = staged.lease().clone();
    let (_, first_token) = submit(first);

    let mut second = setup.session.begin_frame(TARGET.device_generation).unwrap();
    let foreign_lane = second
        .add_pass(Phase::Draw, ExecutionLane::new(1), &[])
        .unwrap();
    assert!(matches!(
        second.record_use(foreign_lane, &lease, sample(proposal.range())),
        Err(SessionError::UnorderedUse)
    ));
    let draw = second
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    second
        .record_use(draw, &lease, sample(proposal.range()))
        .unwrap();
    second.mark_visible(draw, &lease).unwrap();
    let (mut shown, second_token) = submit(second);

    let mut third = setup.session.begin_frame(TARGET.device_generation).unwrap();
    let draw = third
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    third
        .record_use(draw, &lease, sample(proposal.range()))
        .unwrap();
    let (_, third_token) = submit(third);
    let allocation = lease.id();
    drop(staged);
    drop(lease);

    assert!(setup.retirement.complete(third_token));
    assert!(setup.retirement.complete(first_token));
    assert_eq!(setup.device.used().staging, 0);
    assert!(setup.session.texture_in_use(allocation));
    assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
    assert!(setup.retirement.complete(second_token));
    assert_eq!(setup.device.used(), Cost::default());
    assert_eq!(
        shown.take_visible_textures(setup.session.owner()).unwrap(),
        [allocation]
    );
}

#[test]
fn stale_after_flush_cannot_publish_or_release_before_completion() {
    let mut setup = setup(2, CAP);
    let proposal = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let candidate = stage(&mut setup.session, &mut frame, upload, &proposal);
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    proposal.revoke();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    assert!(matches!(
        receipt.mark_submitted(&[]),
        Err(SessionError::InvalidCompletion)
    ));
    assert_eq!(setup.session.stats().quarantined_frames, 1);
    assert_eq!(setup.device.used().staging, STAGING_BYTES);
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    drop(candidate);
    assert!(
        submitted
            .take_textures(setup.session.owner())
            .unwrap()
            .is_empty()
    );
    assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
    assert!(setup.retirement.complete(token));
    assert_eq!(setup.device.used(), Cost::default());
}

#[test]
fn wrong_generation_suppresses_proof_while_teardown_releases_only_the_right_device() {
    let mut setup = setup(2, CAP);
    let proposal = intent(1);
    let (mut frame, upload) = start(&mut setup.session);
    let candidate = stage(&mut setup.session, &mut frame, upload, &proposal);
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame
        .record_use(draw, candidate.lease(), sample(proposal.range()))
        .unwrap();
    frame.mark_visible(draw, candidate.lease()).unwrap();
    let (mut submitted, old_token) = submit(frame);
    drop(candidate);

    let next = Budget::new(CAP);
    setup.session.replace_device(2, next.clone()).unwrap();
    assert!(
        submitted
            .take_textures(setup.session.owner())
            .unwrap()
            .is_empty()
    );
    assert!(
        submitted
            .take_visible_textures(setup.session.owner())
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        setup.session.prepare_texture(proposal),
        Err(SessionError::WrongDevice)
    ));
    assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
    let new_frame = setup.session.begin_frame(2).unwrap();
    assert_eq!(setup.retirement.retire_device(1), 1);
    assert_eq!(setup.device.used(), Cost::default());
    assert_eq!(next.used(), FRAME_SLOT);
    assert!(!setup.retirement.complete(old_token));
    drop(new_frame);
    assert_eq!(next.used(), Cost::default());
}
#[test]
fn buffer_and_texture_candidates_with_colliding_slots_publish_independently() {
    let mut setup = setup(1, CAP);
    let mut key = KEY;
    key.key.kind = 1;
    let path = std::env::temp_dir().join(format!("w3d-r7-mixed-{}.pack", std::process::id()));
    let limits = PackLimits {
        max_entries: 2,
        max_dependencies: 0,
        max_directory_bytes: 128,
        max_page_bytes: 64,
        max_decoded_bytes: 64,
        max_dependency_depth: 1,
    };
    let mut writer = PackWriter::new(limits);
    let pages = [PageSpec::whole(key.key, 16)];
    writer.push_blob(&[3; 16], &pages).unwrap();
    writer.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    setup
        .hub
        .open(
            Arc::new(MemorySource::new(key.source, bytes.into())),
            limits,
        )
        .unwrap();

    let target = BufferTarget {
        scene_id: TARGET.scene_id,
        slot: TARGET.slot,
        generation: TARGET.generation,
        logical_revision: TARGET.logical_revision,
        device_generation: TARGET.device_generation,
        size: 16,
    };
    setup.session.bind_buffer(target, key).unwrap();
    for _ in 0..8 {
        let report = setup.session.service(4, 128);
        if setup.session.buffer_status(target) == Some(BufferStatus::Ready) {
            break;
        }
        if !report.more {
            setup.wake.recv_timeout(WAIT).unwrap();
        }
    }
    assert_eq!(
        setup.session.buffer_status(target),
        Some(BufferStatus::Ready)
    );
    assert!(setup.session.texture_consumer().entry(key).is_some());

    let (mut frame, upload) = start(&mut setup.session);
    let buffer = setup.session.prepare_buffer(target).unwrap().unwrap();
    let buffer = frame.stage_buffer(upload, buffer, ()).unwrap();
    let proposal = intent(buffer.epoch());
    let texture = stage(&mut setup.session, &mut frame, upload, &proposal);
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame
        .record_use(
            draw,
            buffer.lease(),
            ResourceUse::buffer(0, 16, Usage::STORAGE, super::super::Access::Read),
        )
        .unwrap();
    frame
        .record_use(draw, texture.lease(), sample(proposal.range()))
        .unwrap();
    frame.mark_visible(draw, texture.lease()).unwrap();
    assert!(matches!(
        frame.mark_visible(draw, buffer.lease()),
        Err(SessionError::InvalidUse)
    ));

    let (mut submitted, token) = submit(frame);
    let owner = setup.session.owner();
    assert_eq!(
        submitted.take_textures(owner).unwrap()[0].lease().id(),
        texture.lease().id()
    );
    assert_eq!(
        setup
            .session
            .publish_buffers(&mut submitted, |_| true)
            .unwrap(),
        1
    );
    assert_eq!(
        setup
            .session
            .publish_buffers(&mut submitted, |_| true)
            .unwrap(),
        0
    );
    assert_eq!(
        submitted.take_visible_textures(owner).unwrap(),
        [texture.lease().id()]
    );
    assert!(setup.retirement.complete(token));
    assert_eq!(setup.device.used().staging, 0);
}

#[test]
fn tracked_texture_overlap_and_cross_owner_uses_are_rejected() {
    let mut setup = setup(1, CAP);
    let (mut frame, upload) = start(&mut setup.session);
    let proposal = intent(1);
    let prepared = setup
        .session
        .reserve_resource(
            proposal.key(),
            TARGET.logical_revision,
            TARGET.device_generation,
            proposal.descriptor(),
            0,
        )
        .unwrap();
    let subrange = |mip| ResourceRange::Texture {
        base_mip: mip,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        aspects: AspectMask::COLOR,
    };
    let lease = frame
        .stage_resource(upload, prepared, (), subrange(0))
        .unwrap();
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    frame.record_use(draw, &lease, sample(subrange(1))).unwrap();
    assert!(matches!(
        frame.record_use(draw, &lease, sample(subrange(0))),
        Err(SessionError::UnorderedUse)
    ));
    assert!(matches!(
        frame.record_use(draw, &lease, sample(subrange(3))),
        Err(SessionError::InvalidUse)
    ));

    let mut other = self::setup(1, CAP);
    let (mut foreign, _) = start(&mut other.session);
    let draw = foreign
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        foreign.record_use(draw, &lease, sample(subrange(1))),
        Err(SessionError::WrongOwner)
    ));
}

#[test]
fn detached_quarantine_keeps_native_resource_and_charges_until_teardown() {
    struct Opaque(Arc<AtomicUsize>);

    impl Drop for Opaque {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    let mut setup = setup(1, CAP);
    let (mut frame, upload) = start(&mut setup.session);
    let proposal = intent(1);
    let prepared = pending(&mut setup.session, &proposal);
    let drops = Arc::new(AtomicUsize::new(0));
    let staged = frame
        .stage_texture(upload, prepared, Opaque(drops.clone()))
        .unwrap();
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    receipt.quarantine();
    drop(staged);
    let owner = setup.retirement.owner();
    let recovery = setup.retirement.recovery_domain();
    drop(setup.session);
    drop(setup.retirement);
    assert_eq!(recovery.orphaned_stats().frames, 1);
    assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
    assert_eq!(setup.device.used().staging, STAGING_BYTES);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    assert_eq!(
        recovery.retire_orphaned_device(owner, TARGET.device_generation),
        1
    );
    assert_eq!(recovery.orphaned_stats().frames, 0);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert_eq!(setup.device.used(), Cost::default());
}

fn gpu() -> Option<crate::GpuContext> {
    let mut config = crate::GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    match crate::GpuContext::new_headless(&config) {
        Ok(context) => Some(context),
        Err(error @ (crate::GpuError::NoAdapter(_) | crate::GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("SKIPPED (no GPU adapter): {error}");
            None
        }
        Err(error) => panic!("GPU test context creation failed: {error}"),
    }
}

fn gpu_texture(context: &crate::GpuContext, proposal: &TextureIntent) -> wgpu::Texture {
    let [width, height] = proposal.dimensions();
    context.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("receipt mip chain"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: proposal.mips(),
        texture_binding_view_dimension: None,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: proposal
            .encoding()
            .validate_native()
            .unwrap()
            .format
            .wgpu_format()
            .unwrap(),
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn levels(budget: &Budget) -> Vec<Arc<crate::upload::MipBytes>> {
    let retained = Budget::new(Cost {
        cpu: TEXTURE_BYTES,
        ..Cost::default()
    });
    [60, 8, 4]
        .into_iter()
        .enumerate()
        .map(|(mip, len)| {
            let storage = budget
                .reserve(Cost {
                    cpu: len,
                    ..Cost::default()
                })
                .unwrap();
            let local = retained
                .reserve(Cost {
                    cpu: len,
                    ..Cost::default()
                })
                .unwrap();
            crate::upload::MipBytes::copy_from_retained(
                &vec![mip as u8 + 1; len as usize],
                storage,
                local,
            )
            .unwrap()
        })
        .collect()
}

fn guarded_stage(
    frame: &mut FrameUses,
    pass: PassId,
    prepared: PendingTexture,
    texture: wgpu::Texture,
    uploads: &mut crate::upload::UploadQueue,
    levels: Vec<Arc<crate::upload::MipBytes>>,
) -> (TextureCandidate, Arc<crate::upload::StreamUpload>) {
    let hold = prepared.staging_hold();
    let candidate = frame.stage_texture(pass, prepared, texture).unwrap();
    let lease = candidate.lease();
    let texture = lease.downcast_resource::<wgpu::Texture>().unwrap();
    let guard = uploads
        .stage_stream_texture(texture, levels, None, lease.clone(), hold)
        .unwrap();
    (candidate, guard)
}

fn submit_gpu(
    context: &crate::GpuContext,
    receipt: &mut Receipt,
) -> (SubmittedFrame, CompletionToken, wgpu::SubmissionIndex) {
    let index = context
        .queue()
        .submit([])
        .expect("upload submission was accepted");
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    (receipt.mark_submitted(&[token]).unwrap(), token, index)
}

#[test]
fn gpu_reopened_upload_flushes_once_and_cpu_and_device_holds_retire_independently() {
    let Some(context) = gpu() else { return };
    for (retain_cpu, revoke_after_flush) in [(false, false), (true, true)] {
        let mut setup = setup(1, CAP);
        let starting_cpu = setup.global.used().cpu;
        let proposal = intent(1);
        let (mut frame, pass) = start(&mut setup.session);
        let mut uploads = crate::upload::UploadQueue::new();
        let mut deferred_uploads = crate::upload::UploadQueue::new();
        let payloads = levels(&setup.global);
        let replay = retain_cpu.then(|| payloads.clone());
        let (candidate, guard) = guarded_stage(
            &mut frame,
            pass,
            pending(&mut setup.session, &proposal),
            gpu_texture(&context, &proposal),
            &mut uploads,
            payloads,
        );
        assert_eq!(setup.global.used().cpu, starting_cpu + TEXTURE_BYTES);
        assert_eq!(uploads.pending_bytes(), TEXTURE_BYTES);
        assert!(!guard.consumed());
        let deferred = frame.seal().unwrap().defer().unwrap();
        uploads.defer_into(&mut deferred_uploads);
        assert_eq!(uploads.pending_bytes(), 0);
        let frame = deferred.reopen().unwrap();
        assert_eq!(frame.deferred_passes().len(), 1);
        assert_eq!(
            frame.texture_candidate(&proposal).unwrap().lease().id(),
            candidate.lease().id()
        );

        let mut receipt = frame.seal().unwrap();
        receipt.mark_flushed().unwrap();
        guard.arm();
        let flush = deferred_uploads.flush(context.queue());
        assert_eq!((flush.texture_writes, flush.bytes), (3, TEXTURE_BYTES));
        assert!(guard.consumed());
        assert_eq!(deferred_uploads.flush(context.queue()).bytes, 0);
        assert_eq!(
            setup.global.used().cpu,
            starting_cpu + u64::from(retain_cpu) * TEXTURE_BYTES
        );
        assert_eq!(setup.device.used().staging, STAGING_BYTES);

        if revoke_after_flush {
            proposal.revoke();
        }
        let (mut submitted, token, index) = submit_gpu(&context, &mut receipt);
        let publication = submitted.take_textures(setup.session.owner()).unwrap();
        assert_eq!(publication.len(), usize::from(!revoke_after_flush));
        drop(publication);
        drop(candidate);
        assert_eq!(setup.device.used().gpu, TEXTURE_BYTES);
        assert_eq!(setup.device.used().staging, STAGING_BYTES);
        context
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(WAIT),
            })
            .unwrap();
        assert!(context.errors().take().is_empty());
        assert!(setup.retirement.complete(token));
        assert_eq!(setup.device.used(), Cost::default());
        drop(replay);
        assert_eq!(setup.global.used().cpu, starting_cpu);
    }
}

#[test]
fn gpu_unarmed_flush_and_dropped_deferred_guards_cannot_write() {
    let Some(context) = gpu() else { return };
    let mut setup = setup(1, CAP);
    let starting_cpu = setup.global.used().cpu;
    for defer in [false, true] {
        let proposal = intent(1);
        let (mut frame, pass) = start(&mut setup.session);
        let mut uploads = crate::upload::UploadQueue::new();
        let (candidate, guard) = guarded_stage(
            &mut frame,
            pass,
            pending(&mut setup.session, &proposal),
            gpu_texture(&context, &proposal),
            &mut uploads,
            levels(&setup.global),
        );
        let receipt = frame.seal().unwrap();
        if defer {
            let mut later = crate::upload::UploadQueue::new();
            let deferred = receipt.defer().unwrap();
            uploads.defer_into(&mut later);
            assert_eq!(later.pending_bytes(), TEXTURE_BYTES);
            drop(guard);
            assert_eq!(later.pending_bytes(), 0);
            assert_eq!(setup.global.used().cpu, starting_cpu);
            assert_eq!(later.flush(context.queue()).texture_writes, 0);
            deferred.discard();
        } else {
            assert_eq!(uploads.flush(context.queue()).texture_writes, 0);
            assert!(!guard.consumed());
            assert_eq!(setup.global.used().cpu, starting_cpu + TEXTURE_BYTES);
            drop(guard);
            assert!(receipt.discard());
        }
        drop(candidate);
        assert_eq!(setup.global.used().cpu, starting_cpu);
        assert_eq!(setup.device.used(), Cost::default());
    }
    assert!(context.errors().take().is_empty());
}

#[test]
fn gpu_bad_second_member_and_revoked_deferred_member_require_atomic_discard() {
    let Some(context) = gpu() else { return };
    let mut setup = setup(1, CAP);
    let starting_cpu = setup.global.used().cpu;
    let first = intent(1);
    let second = intent(2);
    let (mut frame, pass) = start(&mut setup.session);
    let mut uploads = crate::upload::UploadQueue::new();
    let (first_candidate, first_guard) = guarded_stage(
        &mut frame,
        pass,
        pending(&mut setup.session, &first),
        gpu_texture(&context, &first),
        &mut uploads,
        levels(&setup.global),
    );
    let second_pending = pending(&mut setup.session, &second);
    let second_hold = second_pending.staging_hold();
    let second_candidate = frame
        .stage_texture(pass, second_pending, gpu_texture(&context, &second))
        .unwrap();
    let second_texture = second_candidate
        .lease()
        .downcast_resource::<wgpu::Texture>()
        .unwrap();
    let mut incomplete = levels(&setup.global);
    incomplete.pop();
    assert!(matches!(
        uploads.stage_stream_texture(
            second_texture,
            incomplete,
            None,
            second_candidate.lease().clone(),
            second_hold
        ),
        Err(SessionError::InvalidResource)
    ));
    // Host rollback drops every write from the partially staged recording before the receipt.
    uploads.discard();
    drop(first_guard);
    drop(first_candidate);
    drop(second_candidate);
    assert!(frame.seal().unwrap().discard());
    assert_eq!(uploads.flush(context.queue()).bytes, 0);
    assert_eq!(setup.device.used(), Cost::default());
    assert_eq!(setup.global.used().cpu, starting_cpu);

    let (mut frame, pass) = start(&mut setup.session);
    let (candidate, guard) = guarded_stage(
        &mut frame,
        pass,
        pending(&mut setup.session, &first),
        gpu_texture(&context, &first),
        &mut uploads,
        levels(&setup.global),
    );
    let mut later = crate::upload::UploadQueue::new();
    let deferred = frame.seal().unwrap().defer().unwrap();
    uploads.defer_into(&mut later);
    first.revoke();
    assert!(matches!(deferred.reopen(), Err(SessionError::StaleTarget)));
    assert!(!guard.consumed());
    assert_eq!(setup.device.used().staging, STAGING_BYTES);
    drop(guard);
    drop(candidate);
    assert_eq!(later.flush(context.queue()).bytes, 0);
    assert!(setup.session.texture_may_prepare(&second));
    assert_eq!(setup.device.used(), Cost::default());
    assert_eq!(setup.global.used().cpu, starting_cpu);
    assert!(context.errors().take().is_empty());
}
