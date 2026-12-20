#![cfg(test)]

use engine_core::math::{Mat4, Vec3};

use super::{Family, Fixture, Rig, exact};
use crate::streaming::cluster::{ClusterMode, ClusterOptions, ClusterReason};
use crate::{InstanceTransform, Renderer};

struct ReferenceStream;

impl ReferenceStream {
    fn enter() -> Self {
        Renderer::set_reference_draw_streams(true);
        Self
    }
}

impl Drop for ReferenceStream {
    fn drop(&mut self) {
        Renderer::set_reference_draw_streams(false);
    }
}

// Independent homogeneous half-space check from the source bounds. The visible
// test fixtures are well clear of rounding margins except the split near box.
fn source_visible(transform: Mat4, view_projection: Mat4) -> bool {
    fn mul(matrix: Mat4, point: [f64; 4]) -> [f64; 4] {
        let m = matrix.to_cols_array_2d();
        std::array::from_fn(|row| {
            (0..4)
                .map(|axis| f64::from(m[axis][row]) * point[axis])
                .sum()
        })
    }
    let mut outside = [true; 6];
    let mut positive_w = false;
    let mut negative_w = false;
    for x in [-0.8, 0.8] {
        for y in [-0.7, 0.9] {
            let [x, y, z, w] = mul(view_projection, mul(transform, [x, y, 0.0, 1.0]));
            positive_w |= w > 0.0;
            negative_w |= w <= 0.0;
            for (reject, side) in outside
                .iter_mut()
                .zip([w + x, w - x, w + y, w - y, z, w - z])
            {
                *reject &= side < -0.001;
            }
        }
    }
    (positive_w && negative_w) || !outside.into_iter().any(|reject| reject)
}

#[test]
fn live_cluster_words_cover_clip_planes_workgroup_edges_and_empty_visible_batch() {
    let fixture = Fixture::new(Family::Geometry);
    let Some(mut rig) = Rig::new(&fixture) else {
        return;
    };
    let node = rig.instance.nodes()[0].handle();
    for (count, extent, perspective) in [
        (63, (1_u32, 1_u32), false),
        (64, (643, 359), false),
        (65, (643, 359), true),
    ] {
        rig.engine.resize(extent.0, extent.1).unwrap();
        let camera = if perspective {
            engine_core::Camera::perspective(1.1, 0.1, 10.0)
        } else {
            engine_core::Camera::orthographic(2.5, 0.1, 10.0)
        }
        .looking_at(Vec3::Z * 3.0, Vec3::ZERO, Vec3::Y);
        rig.engine.scene_mut().set_camera(camera);
        let projection = camera.projection_matrix(extent.0 as f32 / extent.1 as f32);
        let vp = projection * camera.view_matrix();
        let w = if perspective { 3.0 } else { 1.0 };
        let half_x = w / projection.x_axis.x;
        let half_y = w / projection.y_axis.y;
        let offsets = [
            Vec3::ZERO,
            Vec3::new(-half_x - 0.92, 0.0, 0.0),
            Vec3::new(-half_x - 0.66, 0.0, 0.0),
            Vec3::new(half_x + 0.92, 0.0, 0.0),
            Vec3::new(half_x + 0.66, 0.0, 0.0),
            Vec3::new(0.0, -half_y - 1.04, 0.0),
            Vec3::new(0.0, -half_y - 0.75, 0.0),
            Vec3::new(0.0, half_y + 0.84, 0.0),
            Vec3::new(0.0, half_y + 0.56, 0.0),
            Vec3::new(0.0, 0.0, 2.94),
            Vec3::new(0.0, 0.0, 2.86),
            Vec3::new(0.0, 0.0, -7.3),
            Vec3::new(0.0, 0.0, -6.7),
        ];
        let placements = (0..count)
            .map(|i| {
                if i == offsets.len() && perspective {
                    // A triangle actually intersects the perspective near plane.
                    Mat4::from_translation(Vec3::new(0.0, 0.0, 2.83)) * Mat4::from_rotation_y(0.20)
                } else if i == offsets.len() + 1 && perspective {
                    Mat4::from_translation(Vec3::new(0.0, 0.0, 3.3))
                } else if i == offsets.len() + 2 && perspective {
                    // Both positive and negative w occur inside this box.
                    Mat4::from_translation(Vec3::Z * 3.0) * Mat4::from_rotation_y(0.6)
                } else {
                    Mat4::from_translation(offsets[i % offsets.len()])
                }
            })
            .collect::<Vec<_>>();

        let set = |rig: &mut Rig, matrices: &[Mat4]| {
            rig.engine
                .scene_mut()
                .set_node_keyed_instances(
                    node,
                    matrices
                        .iter()
                        .enumerate()
                        .map(|(i, transform)| (i as u64 + 1, InstanceTransform::new(*transform)))
                        .collect(),
                )
                .unwrap();
        };
        for all_rejected in [false, true] {
            if all_rejected && count != 65 {
                continue;
            }
            let rejected = vec![Mat4::from_translation(Vec3::X * 7.0); count];
            let transforms = if all_rejected { &rejected } else { &placements };
            set(&mut rig, transforms);
            rig.engine
                .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
                .unwrap();
            rig.draw();
            let direct = rig.image();
            {
                let _reference = ReferenceStream::enter();
                rig.draw();
                exact(&rig.image(), &direct);
            }

            let cap = ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(count as u32 - 1, 4096, 16 << 20)
                .unwrap();
            rig.engine.set_cluster_options(cap).unwrap();
            rig.draw();
            let refused = rig.engine.cluster_stats().unwrap();
            assert_eq!(
                (refused.effective, refused.reason),
                (ClusterMode::Direct, ClusterReason::Limit)
            );
            assert_eq!(
                (
                    refused.workgroups,
                    refused.indirect_calls,
                    refused.readback_gpu_bytes
                ),
                (0, 0, 0)
            );
            exact(&rig.image(), &direct);

            let fitting = ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(count as u32, 4096, 16 << 20)
                .unwrap();
            rig.engine.set_cluster_options(fitting).unwrap();
            rig.engine.renderer_mut().request_cluster_arguments();
            rig.draw();
            let accepted = rig.engine.cluster_stats().unwrap();
            let (stamp, words, scalar) = super::super::arguments::take(rig.engine.device());
            assert_eq!(Some(stamp.frame), accepted.frame);
            assert_eq!(stamp.extent, [extent.0, extent.1]);
            assert_eq!(
                (accepted.effective, accepted.reason),
                (ClusterMode::Indirect, ClusterReason::None)
            );
            assert_eq!(
                (
                    accepted.resident_slots,
                    accepted.indirect_calls,
                    accepted.workgroups
                ),
                (count as u32, count as u32, count.div_ceil(64) as u32)
            );
            let independent = transforms
                .iter()
                .map(|&model| [3, u32::from(source_visible(model, vp)), 0, 0, 0])
                .collect::<Vec<_>>();
            let retained = independent.iter().filter(|args| args[1] == 1).count();
            assert!(retained < count);
            assert_eq!(retained == 0, all_rejected);
            assert_eq!(
                words, independent,
                "exact live 5-word slots, count={count}, extent={extent:?}"
            );
            if perspective && !all_rejected {
                let behind = offsets.len() + 1;
                let eye_crossing = behind + 1;
                assert_eq!(words[behind], [3, 0, 0, 0, 0]);
                assert_eq!(words[eye_crossing], [3, 1, 0, 0, 0]);
                println!(
                    "behind_eye\tslot={behind}\tmetal={:?}\tcpu={:?}\tindependent={:?}",
                    words[behind], scalar[behind], independent[behind]
                );
            }
            assert_eq!(words, scalar);
            exact(&rig.image(), &direct);
            println!(
                "live_clip\tslots={count}\textent={extent:?}\tperspective={perspective}\tretained={retained}\trejected={}\tworkgroups={}",
                count - retained,
                accepted.workgroups
            );
        }
    }
    rig.idle();
    rig.finish();
}
