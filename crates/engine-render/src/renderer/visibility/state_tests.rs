#![cfg(test)]

use std::sync::Arc;

use super::*;
use crate::streaming::session::{
    AspectMask, CompletionSource, FrameUses, ResourceDescriptor, ResourceShape, Retirement,
    SessionLimits, StreamSession, Usage,
};
use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};
use crate::visibility::{FrameProductKind, FrameProducts};

const GENERATION: u64 = 17;
const EXTENT: [u32; 2] = [16, 8];

fn session(generation: u64) -> (StreamHub, StreamSession, Retirement) {
    let budget = || {
        Budget::new(Cost {
            cpu: 16 << 20,
            gpu: 2 << 20,
            staging: 1024,
            slots: 16,
        })
    };
    let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
    let mut session = StreamSession::new(
        hub.subscribe(Arc::new(|| {})).unwrap(),
        budget(),
        SessionLimits::default(),
    )
    .unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(generation).unwrap();
    (hub, session, retirement)
}

fn plan(state: &mut State, scene: &Scene, frame: &FrameUses) -> FramePlan {
    plan_at_broker_revision(state, scene, frame, 1)
}

fn plan_at_broker_revision(
    state: &mut State,
    scene: &Scene,
    frame: &FrameUses,
    texture_revision: u64,
) -> FramePlan {
    let output = ReceiptView {
        scene: scene.id(),
        revision: scene.revision(),
        generation: frame.id().device_generation,
        settings: crate::RenderSettings::default(),
        size: EXTENT,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        intermediate: None,
        readback: false,
    };
    let stamp = FrameStamp {
        frame: frame.id(),
        attempt: frame.attempt().unwrap(),
        scene: output.scene,
        revision: output.revision,
        view: 0,
        view_generation: state.view_generation.unwrap(),
        cut: 1,
        binding_revision: 1,
        texture_revision,
        extent: EXTENT,
        format: output.format,
        intermediate: None,
        settings: output.settings,
        sample_count: 1,
        view_projection_bits: Mat4::IDENTITY.to_cols_array().map(f32::to_bits),
        population_revision: 1,
    };
    state.begin(stamp, output).unwrap()
}

#[test]
fn reopened_attempt_and_late_timing_cannot_replace_the_accepted_identity() {
    let (_hub, mut session, retirement) = session(GENERATION);
    let scene = Scene::default();
    let mut state = State::new(VisibilityMode::Forward, None);
    let first = session.begin_frame(GENERATION).unwrap();
    state.host_sample = Some(FrameTime::sample(1, FrameClock::AppleMonotonic));
    let dropped = plan(&mut state, &scene, &first);
    let dropped_observer = state.pending.as_ref().unwrap().observer.clone().unwrap();
    let reopened = first.seal().unwrap().defer().unwrap().reopen().unwrap();
    state.invalidate(HistoryReset::Dropped);
    state.host_sample = Some(FrameTime::sample(2, FrameClock::AppleMonotonic));
    let current = plan(&mut state, &scene, &reopened);
    assert_eq!(dropped.frame, current.frame);
    assert_ne!(dropped.attempt, current.attempt);
    assert_ne!(dropped.output_id, current.output_id);
    state.finish_texture_history(
        dropped.frame,
        dropped.attempt,
        Some(std::iter::empty::<TextureUse>()),
    );
    assert!(state.pending.as_ref().unwrap().textures.is_none());
    state.finish_texture_history(
        current.frame,
        current.attempt,
        Some(std::iter::empty::<TextureUse>()),
    );
    state.publish(dropped.frame, dropped.attempt, &scene);
    assert!(state.accepted.is_none());
    let mut receipt = reopened.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let evidence = current.frame.completion(CompletionSource::WGPU, 1);
    let submitted = receipt.mark_submitted(&[evidence]).unwrap();
    let current_observer = state.pending.as_ref().unwrap().observer.clone().unwrap();
    dropped_observer.observe_submission(&submitted, 3);
    dropped_observer.observe_completion(4);
    current_observer.observe_submission(&submitted, 5);
    state.publish(current.frame, current.attempt, &scene);
    current_observer.observe_completion(7);
    let accepted = state.accepted.as_ref().unwrap();
    assert_eq!(accepted.plan, current);
    let mut timing = accepted.plan.timing;
    accepted.observer.as_ref().unwrap().merge(&mut timing);
    assert_eq!(timing.submitted.unwrap().nanos, 5);
    assert_eq!(timing.completed.unwrap().nanos, 7);
    let mut rejected_times = FrameTiming::default();
    dropped_observer.merge(&mut rejected_times);
    assert_eq!(rejected_times, FrameTiming::default());
    assert!(retirement.complete(evidence));
}

#[test]
fn products_reject_wrong_usage_generation_owner_and_source_view() {
    let config = crate::GpuConfig {
        backends: if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        },
        ..Default::default()
    };
    let engine = match crate::Engine::new_headless(&config, crate::EngineConfig::default()) {
        Ok(engine) => engine,
        Err(crate::RenderError::Gpu(
            crate::GpuError::NoAdapter(_) | crate::GpuError::RequestDevice(_),
        )) if std::env::var_os("W3D_REQUIRE_GPU").is_none() => return,
        Err(error) => panic!("required real device: {error}"),
    };
    let (_hub, mut session, _retirement) = session(GENERATION);
    let mut state = State::new(VisibilityMode::Visibility, None);
    let frame = session.begin_frame(GENERATION).unwrap();
    let plan = plan(&mut state, &Scene::default(), &frame);
    let kind = FrameProductKind::Id;
    let format = wgpu::TextureFormat::Rg32Uint;
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let make_texture = || {
        engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("verify ID resource"),
            size: wgpu::Extent3d {
                width: EXTENT[0],
                height: EXTENT[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let descriptor = ResourceDescriptor {
        shape: ResourceShape::Texture {
            mips: 1,
            layers: 1,
            aspects: AspectMask::COLOR,
        },
        gpu_bytes: (u64::from(EXTENT[0]) * u64::from(EXTENT[1])) * 8,
        usages: Usage::ATTACHMENT | Usage::SAMPLED,
    };
    let key = ResourceKey {
        source: SourceId {
            namespace: 4,
            version: 1,
        },
        key: Key {
            asset: 1,
            revision: 1,
            kind: 1,
            variant: 0,
            part: 0,
        },
    };
    let texture = make_texture();
    let view = texture.create_view(&Default::default());
    let lease = session
        .reserve_resource(key, 1, GENERATION, descriptor, 0)
        .unwrap()
        .retain_unstaged(texture)
        .unwrap();
    let mut products = FrameProducts::new(&plan);
    let unrelated = make_texture().create_view(&Default::default());
    assert!(matches!(
        products.insert(kind, &unrelated, &lease, format, EXTENT, usage),
        Err(SessionError::InvalidResource)
    ));
    assert!(matches!(
        products.insert(
            kind,
            &view,
            &lease,
            format,
            EXTENT,
            usage | wgpu::TextureUsages::COPY_SRC
        ),
        Err(SessionError::InvalidResource)
    ));
    assert!(matches!(
        FrameProducts::new(&FramePlan {
            frame: FrameId {
                device_generation: GENERATION + 1,
                ..plan.frame
            },
            ..plan
        })
        .insert(kind, &view, &lease, format, EXTENT, usage),
        Err(SessionError::WrongDevice)
    ));
    let (_other_hub, other, _other_retirement) = self::session(GENERATION);
    assert!(matches!(
        FrameProducts::new(&FramePlan {
            frame: FrameId {
                owner: other.owner(),
                ..plan.frame
            },
            ..plan
        })
        .insert(kind, &view, &lease, format, EXTENT, usage),
        Err(SessionError::WrongOwner)
    ));
    products
        .insert(kind, &view, &lease, format, EXTENT, usage)
        .unwrap();
    assert!(
        products
            .require(kind, wgpu::TextureUsages::TEXTURE_BINDING)
            .is_ok()
    );
    assert!(matches!(
        products.require(kind, wgpu::TextureUsages::COPY_SRC),
        Err(SessionError::InvalidResource)
    ));
    let accepted = FramePlan {
        products: products.descriptions(),
        ..plan
    };
    let id = accepted.product(kind).unwrap();
    assert_eq!(
        (id.frame, id.attempt, id.version),
        (plan.frame, plan.attempt, plan.output_id)
    );
    assert_eq!(id.allocation, Some(lease.id()));
    assert_eq!(accepted.product(FrameProductKind::Depth), None);
}

#[test]
fn texture_history_uses_exact_accepted_allocations_and_fails_closed_at_its_bound() {
    let (_hub, mut session, _retirement) = session(GENERATION);
    let scene = Scene::default();
    let mut state = State::new(VisibilityMode::Forward, None);
    let owner = session.owner();
    let choice = |slot: u32, serial, epoch| {
        (
            TextureHandle::from_raw_parts(slot, 1),
            AllocationId {
                owner,
                device_generation: GENERATION,
                serial,
            },
            epoch,
        )
    };
    let original = choice(0, 1, 1);
    let upgraded = choice(0, 2, 2);
    let overflow: Vec<_> = (0..=MAX_HISTORY_TEXTURES as u32)
        .map(|index| choice(index, u64::from(index) + 10, 1))
        .collect();
    for (index, (choices, reset)) in [
        (Some(&[original][..]), HistoryReset::Initial),
        (Some(&[original][..]), HistoryReset::None),
        (Some(&[upgraded][..]), HistoryReset::Scene),
        (Some(&[upgraded][..]), HistoryReset::None),
        (Some(overflow.as_slice()), HistoryReset::Unavailable),
        (Some(&[upgraded][..]), HistoryReset::Unavailable),
        (Some(&[upgraded][..]), HistoryReset::None),
        (None, HistoryReset::Unavailable),
        (Some(&[upgraded][..]), HistoryReset::Unavailable),
        (Some(&[upgraded][..]), HistoryReset::None),
    ]
    .into_iter()
    .enumerate()
    {
        let recording = session.begin_frame(GENERATION).unwrap();
        let current = plan_at_broker_revision(&mut state, &scene, &recording, index as u64);
        assert_eq!(current.previous_view_projection, None);
        state.finish_texture_history(
            current.frame,
            current.attempt,
            choices.map(|choices| choices.iter().copied()),
        );
        state.publish(current.frame, current.attempt, &scene);
        let accepted = &state.accepted.as_ref().unwrap().plan;
        assert_eq!(accepted.reset, reset);
        assert_eq!(
            accepted.previous_view_projection,
            (reset == HistoryReset::None).then_some(accepted.view_projection)
        );
    }
}
