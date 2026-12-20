#![cfg(test)]
use super::*;

#[test]
fn limits_are_positive_and_bounded_without_changing_direct_defaults() {
    let options = ClusterOptions::default();
    assert_eq!(options.mode(), ClusterMode::Direct);
    assert_eq!(options.feedback(), ClusterFeedback::Cpu);
    assert_eq!(options.min_slots(), 256);
    assert_eq!(
        options.with_limits(65_536, 4_096, 16 << 20).unwrap(),
        options
    );
    for (slots, requests, bytes) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (65_537, 1, 1),
        (1, 4_097, 1),
        (1, 1, (16 << 20) + 1),
    ] {
        assert!(matches!(
            options.with_limits(slots, requests, bytes),
            Err(SessionError::InvalidLimits)
        ));
    }
    let custom = ClusterOptions::new(ClusterMode::Auto)
        .with_limits(4, 2, 128)
        .unwrap()
        .with_min_slots(5)
        .with_feedback(ClusterFeedback::Desktop);
    assert_eq!(custom.mode(), ClusterMode::Auto);
    assert_eq!(custom.feedback(), ClusterFeedback::Desktop);
    assert_eq!(
        (
            custom.max_slots(),
            custom.max_requests(),
            custom.max_bytes()
        ),
        (4, 2, 128)
    );
    assert_eq!(custom.min_slots(), 5);
}

#[test]
fn placement_identity_includes_scene_node_and_member_birth() {
    let node = NodeHandle::from_raw_parts(2, 1);
    let key = PlacementKey::keyed(3, node, 0, 1);
    assert_eq!(key.scene_id(), 3);
    assert_eq!(key.node(), node);
    assert_eq!(key.instance_id(), Some(0));
    assert_ne!(key, PlacementKey::keyed(3, node, 0, 2));
    assert_ne!(key, PlacementKey::keyed(4, node, 0, 1));
    assert_ne!(
        key,
        PlacementKey::keyed(3, NodeHandle::from_raw_parts(2, 2), 0, 1)
    );
    let anonymous = PlacementKey::anonymous(3, node, 0, 1);
    assert_ne!(key, anonymous);
    assert_eq!(anonymous.instance_id(), None);
    assert_ne!(anonymous, PlacementKey::anonymous(3, node, 0, 2));
}
