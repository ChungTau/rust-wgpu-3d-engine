use engine_core::math::{Mat4, Vec3};
use engine_render::{InstanceTransform, NodeHandle};

use crate::Result;
use crate::cli::{Options, Trace};
use crate::playback::Player;

pub struct Workload {
    center: Vec3,
    near: f32,
    far: f32,
    nodes: Vec<NodeHandle>,
    placements: u32,
    rejected: u32,
    interleaved: bool,
}

impl Workload {
    pub fn new(player: &Player, opt: &Options) -> Result<Self> {
        let bounds = player.bounds.size();
        let aspect = opt.size.0 as f32 / opt.size.1 as f32;
        let near = opt
            .height
            .unwrap_or(bounds.y.max(bounds.x / aspect).max(0.01) * 1.08);
        let far = opt.far_height.unwrap_or(near * 64.0);
        if !near.is_finite() || !far.is_finite() {
            return Err("computed framing is unbounded; specify finite heights".into());
        }
        let nodes = if opt.placements.is_some() {
            player
                .instance
                .nodes()
                .iter()
                .map(|&node| player.engine.scene().resolve(node))
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let placements = opt.placements.unwrap_or(0);
        if (nodes.len() as u64) * u64::from(placements) > 65536 {
            return Err("keyed workload exceeds 65536 total placements".into());
        }
        let rejected = placements
            .saturating_mul(opt.reject)
            .div_ceil(100)
            .min(placements.saturating_sub(1));
        println!(
            "workload\ttrace={:?}\tnodes={}\tplacements_per_node={placements}\toffscreen_per_node={rejected}\tinterleaved={}",
            opt.trace,
            player.instance.nodes().len(),
            opt.interleaved
        );
        Ok(Self {
            center: opt.center.unwrap_or_else(|| player.bounds.center()),
            near,
            far,
            nodes,
            placements,
            rejected,
            interleaved: opt.interleaved,
        })
    }

    pub fn phases(&self, trace: Trace) -> Vec<(&'static str, f32, i32)> {
        match trace {
            Trace::FixedFar => vec![("fixed-far", self.far, 0)],
            Trace::NearFar => vec![
                ("first-far", self.far, 0),
                ("first-near", self.near, 0),
                ("return-far", self.far, 0),
                ("return-near", self.near, 0),
            ],
            Trace::Move => vec![
                ("fixed-near", self.near, 0),
                ("move-left", self.near, -8),
                ("move-right", self.near, 8),
                ("return-center", self.near, 0),
            ],
            Trace::Churn => vec![
                ("fixed-near", self.near, 0),
                ("churn-one", self.near, 0),
                ("churn-two", self.near, 0),
            ],
            Trace::FixedNear => vec![("fixed-near", self.near, 0)],
        }
    }

    pub fn view(&self, player: &mut Player, height: f32, offset: i32) {
        let center = self.center + Vec3::X * (offset as f32 * self.near / 128.0);
        player.set_camera(player.camera(height, center));
    }

    pub fn sample(&mut self, player: &mut Player, trace: Trace, sample: u32) -> Result<()> {
        if trace == Trace::Move {
            let offset = 8 - ((sample % 32) as i32 - 16).abs();
            self.view(player, self.near, offset);
        } else if trace == Trace::Churn {
            self.populate(player, sample + 1)?;
        }
        Ok(())
    }

    pub fn populate(&self, player: &mut Player, change: u32) -> Result<()> {
        for &node in &self.nodes {
            let model = player
                .engine
                .scene()
                .node(node)
                .ok_or("cooked node disappeared")?
                .transform;
            let offset =
                model.inverse().transform_vector3(Vec3::X) * (self.far.max(self.near) * 8.0);
            if !offset.is_finite() {
                return Err("cannot construct offscreen instances for this transform".into());
            }
            let rows = (0..self.placements)
                .map(|slot| {
                    let offscreen = if self.interleaved {
                        slot * self.rejected / self.placements
                            != (slot + 1) * self.rejected / self.placements
                    } else {
                        slot >= self.placements - self.rejected
                    };
                    let ordinal = u64::from(slot);
                    let id = if slot == self.placements - 1 {
                        ordinal + (u64::from(change) << 32)
                    } else {
                        ordinal
                    };
                    let transform = if offscreen {
                        Mat4::from_translation(offset)
                    } else {
                        Mat4::IDENTITY
                    };
                    (id, InstanceTransform::new(transform))
                })
                .collect();
            player
                .engine
                .scene_mut()
                .set_node_keyed_instances(node, rows)?;
        }
        Ok(())
    }
}
