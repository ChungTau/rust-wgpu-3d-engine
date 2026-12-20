//! Checked placement identities for instanced and ordinary nodes.

use std::collections::HashMap;

use engine_core::Color;
use engine_core::glam::Mat4;

use super::{InstanceTransform, Scene};
use crate::NodeHandle;
use crate::streaming::cluster::{PlacementError, PlacementKey};

#[derive(Clone, Copy)]
struct KeyedMember {
    id: u64,
    birth: u64,
}

#[derive(Default)]
pub(super) struct KeyedPlacements(HashMap<NodeHandle, Vec<KeyedMember>>);

#[derive(Clone, Copy)]
pub(crate) struct PlacementSample {
    pub(crate) key: Option<PlacementKey>,
    pub(crate) population_revision: Option<u64>,
    pub(crate) model: Mat4,
    pub(crate) tint: Color,
}

impl Scene {
    /// Sets an ordered list of instances with application-assigned IDs.
    ///
    /// IDs are unique within this node, and preserve placement identity across
    /// reorder and transform changes while the ID stays present. Removing an
    /// ID and adding it again later creates a new placement. An empty list
    /// draws nothing. Equal IDs in the same order with equal values are a no-op.
    ///
    /// The scene retains an ID and birth stamp per keyed member separately
    /// from renderer streaming budgets.
    pub fn set_node_keyed_instances(
        &mut self,
        node: NodeHandle,
        values: Vec<(u64, InstanceTransform)>,
    ) -> Result<bool, PlacementError> {
        let current = self
            .nodes
            .get_mut(node.index(), node.generation())
            .ok_or(PlacementError::StaleNode)?;
        u32::try_from(values.len()).map_err(|_| PlacementError::TooManyInstances)?;
        let previous = self
            .keyed_placements
            .as_ref()
            .and_then(|keys| keys.0.get(&node));
        let same_order = previous.is_some_and(|keys| {
            keys.len() == values.len()
                && keys.iter().zip(&values).all(|(key, (id, _))| key.id == *id)
        });
        if same_order
            && current.instances.as_ref().is_some_and(|instances| {
                instances.len() == values.len()
                    && instances
                        .iter()
                        .zip(&values)
                        .all(|(old, (_, new))| old == new)
            })
        {
            return Ok(false);
        }
        if self.revision == u64::MAX || self.node_revision == u64::MAX {
            return Err(PlacementError::IdentityExhausted);
        }
        if same_order {
            let instances = current
                .instances
                .as_mut()
                .filter(|instances| instances.len() == values.len())
                .ok_or(PlacementError::StaleNode)?;
            for (instance, (_, value)) in instances.iter_mut().zip(values) {
                *instance = value;
            }
        } else {
            let birth = self
                .placement_population
                .and_then(|stamp| stamp.checked_add(1))
                .ok_or(PlacementError::IdentityExhausted)?;
            let mut ordered = Vec::new();
            let mut by_id = Vec::new();
            let mut instances = Vec::new();
            ordered
                .try_reserve_exact(values.len())
                .map_err(|_| PlacementError::Capacity)?;
            by_id
                .try_reserve_exact(values.len())
                .map_err(|_| PlacementError::Capacity)?;
            instances
                .try_reserve_exact(values.len())
                .map_err(|_| PlacementError::Capacity)?;
            for (ordinal, (id, value)) in values.into_iter().enumerate() {
                by_id.push((id, ordinal));
                ordered.push(KeyedMember { id, birth });
                instances.push(value);
            }
            by_id.sort_unstable_by_key(|(id, _)| *id);
            if let Some(pair) = by_id.windows(2).find(|pair| pair[0].0 == pair[1].0) {
                return Err(PlacementError::DuplicateId(pair[0].0));
            }
            if let Some(previous) = previous {
                for key in previous {
                    if let Ok(index) = by_id.binary_search_by_key(&key.id, |(id, _)| *id) {
                        ordered[by_id[index].1].birth = key.birth;
                    }
                }
            }

            let keys = match &mut self.keyed_placements {
                Some(keys) => {
                    if !keys.0.contains_key(&node) {
                        keys.0
                            .try_reserve(1)
                            .map_err(|_| PlacementError::Capacity)?;
                    }
                    keys
                }
                absent => {
                    let mut keys = KeyedPlacements::default();
                    keys.0
                        .try_reserve(1)
                        .map_err(|_| PlacementError::Capacity)?;
                    absent.insert(keys)
                }
            };
            keys.0.insert(node, ordered);
            current.instances = Some(instances);
            self.placement_population = Some(birth);
        }
        self.forget_cooked_node(node);
        self.bump_nodes();
        Ok(true)
    }

    /// Identity of the placement at the current ordinal. Unkeyed ordinals
    /// have conservative identity and may change when the scene's population
    /// changes. A removed placement key never identifies a later placement.
    pub fn placement_key(&self, node: NodeHandle, ordinal: u32) -> Option<PlacementKey> {
        let placement = self.node(node)?;
        ((ordinal as usize) < placement.instance_count()).then_some(())?;
        self.key_at(node, ordinal, self.population_revision()?)
    }

    pub(crate) fn population_revision(&self) -> Option<u64> {
        self.placement_population
    }

    pub(crate) fn placement(&self, handle: NodeHandle, ordinal: u32) -> Option<PlacementSample> {
        let node = self.node(handle)?;
        let (model, tint) = match &node.instances {
            Some(instances) => {
                let instance = instances.get(ordinal as usize)?;
                let a = node.tint;
                let b = instance.tint;
                (
                    node.transform * instance.transform,
                    Color::new(a.r * b.r, a.g * b.g, a.b * b.b, a.a * b.a),
                )
            }
            None if ordinal == 0 => (node.transform, node.tint),
            None => return None,
        };
        let population_revision = self.population_revision();
        Some(PlacementSample {
            key: population_revision.and_then(|stamp| self.key_at(handle, ordinal, stamp)),
            population_revision,
            model,
            tint,
        })
    }

    fn key_at(&self, node: NodeHandle, ordinal: u32, population: u64) -> Option<PlacementKey> {
        let keys = self
            .keyed_placements
            .as_ref()
            .and_then(|keys| keys.0.get(&node));
        match keys {
            Some(keys) => {
                let key = keys.get(ordinal as usize)?;
                Some(PlacementKey::keyed(self.id(), node, key.id, key.birth))
            }
            None => Some(PlacementKey::anonymous(
                self.id(),
                node,
                ordinal,
                population,
            )),
        }
    }

    pub(super) fn advance_placement_population(&mut self, clear: Option<NodeHandle>) {
        self.placement_population = self
            .placement_population
            .and_then(|stamp| stamp.checked_add(1));
        if let Some(node) = clear
            && let Some(keys) = &mut self.keyed_placements
        {
            keys.0.remove(&node);
            if keys.0.is_empty() {
                self.keyed_placements = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::glam::Vec3;

    use super::*;
    use crate::{MaterialHandle, MeshHandle, Node};

    fn add_node(scene: &mut Scene) -> NodeHandle {
        scene.add_node(Node::new(
            MeshHandle::from_raw_parts(0, 1),
            MaterialHandle::from_raw_parts(0, 1),
        ))
    }

    #[test]
    fn keyed_reorder_changes_population_even_with_equal_transforms() {
        let mut scene = Scene::new();
        let node = add_node(&mut scene);
        let value = InstanceTransform::new(Mat4::IDENTITY);
        let ordered = vec![(10, value), (20, value)];
        assert!(
            scene
                .set_node_keyed_instances(node, ordered.clone())
                .unwrap()
        );
        let a = scene.placement_key(node, 0).unwrap();
        let b = scene.placement_key(node, 1).unwrap();
        let stamp = (
            scene.revision(),
            scene.instance_data_revision(),
            scene.population_revision(),
        );
        assert!(!scene.set_node_keyed_instances(node, ordered).unwrap());
        assert_eq!(
            stamp,
            (
                scene.revision(),
                scene.instance_data_revision(),
                scene.population_revision()
            )
        );
        assert!(
            scene
                .set_node_keyed_instances(node, vec![(20, value), (10, value)])
                .unwrap()
        );
        assert_eq!(scene.placement_key(node, 0), Some(b));
        assert_eq!(scene.placement_key(node, 1), Some(a));
        assert_eq!(a.instance_id(), Some(10));
        assert_eq!(a.node(), node);
        assert_eq!(a.scene_id(), scene.id());
        assert_eq!(scene.revision(), stamp.0 + 1);
        assert_eq!(
            scene.instance_data_revision(),
            stamp.1.map(|value| value + 1)
        );
        assert_eq!(scene.population_revision(), stamp.2.map(|value| value + 1));

        let changed = InstanceTransform::new(Mat4::from_translation(Vec3::X));
        let population = scene.population_revision();
        assert!(
            scene
                .set_node_keyed_instances(node, vec![(20, changed), (10, value)])
                .unwrap()
        );
        assert_eq!(scene.placement_key(node, 0), Some(b));
        assert_eq!(scene.population_revision(), population);
        assert_eq!(scene.placement(node, 0).unwrap().model, changed.transform);
    }

    #[test]
    fn removal_reintroduction_scene_swap_and_slot_reuse_have_distinct_keys() {
        let mut scene = Scene::new();
        let node = add_node(&mut scene);
        let value = InstanceTransform::new(Mat4::IDENTITY);
        scene
            .set_node_keyed_instances(node, vec![(0, value)])
            .unwrap();
        let first = scene.placement_key(node, 0).unwrap();
        scene.set_node_keyed_instances(node, vec![]).unwrap();
        assert!(scene.placement_key(node, 0).is_none());
        scene
            .set_node_keyed_instances(node, vec![(0, value)])
            .unwrap();
        let second = scene.placement_key(node, 0).unwrap();
        assert_ne!(first, second);

        let mut other = Scene::new();
        let foreign = add_node(&mut other);
        assert_eq!(node, foreign);
        other
            .set_node_keyed_instances(foreign, vec![(0, value)])
            .unwrap();
        assert_ne!(other.placement_key(foreign, 0), Some(second));

        scene.remove_node(node).unwrap();
        assert!(scene.keyed_placements.is_none());
        assert!(scene.placement_key(node, 0).is_none());
        let reused = add_node(&mut scene);
        assert_eq!(reused.index(), node.index());
        assert_ne!(reused.generation(), node.generation());
        scene
            .set_node_keyed_instances(reused, vec![(0, value)])
            .unwrap();
        assert_ne!(scene.placement_key(reused, 0), Some(second));
    }

    #[test]
    fn legacy_setters_invalidate_only_on_effective_replacement_or_unrestricted_borrow() {
        let mut scene = Scene::new();
        let node = add_node(&mut scene);
        let initial = scene.placement_key(node, 0);
        assert!(!scene.set_node_instances(node, None).unwrap());
        assert_eq!(scene.placement_key(node, 0), initial);
        let value = InstanceTransform::new(Mat4::IDENTITY);
        scene.set_node_instances(node, Some(vec![value])).unwrap();
        assert_ne!(scene.placement_key(node, 0), initial);

        scene
            .set_node_keyed_instances(node, vec![(7, value)])
            .unwrap();
        let keyed = scene.placement_key(node, 0).unwrap();
        assert!(!scene.set_node_instances(node, Some(vec![value])).unwrap());
        assert_eq!(scene.placement_key(node, 0), Some(keyed));
        scene
            .set_node_transform(node, Mat4::from_translation(Vec3::Y))
            .unwrap();
        assert_eq!(scene.placement_key(node, 0), Some(keyed));
        scene.node_mut(node).unwrap();
        assert!(scene.keyed_placements.is_none());
        let anonymous = scene.placement_key(node, 0).unwrap();
        assert_ne!(anonymous, keyed);
        assert_eq!(anonymous.instance_id(), None);
        let replacement = scene.node(node).unwrap().clone().with_tint(Color::RED);
        scene.set_node(node, replacement).unwrap();
        assert_ne!(scene.placement_key(node, 0), Some(anonymous));
        let sample = scene.placement(node, 0).unwrap();
        assert_eq!(sample.tint, Color::RED);
        assert_eq!(sample.key, scene.placement_key(node, 0));
        assert_eq!(sample.population_revision, scene.population_revision());
    }

    #[test]
    fn invalid_keyed_edits_are_atomic_and_stamp_exhaustion_is_fail_closed() {
        let mut scene = Scene::new();
        let node = add_node(&mut scene);
        let value = InstanceTransform::new(Mat4::IDENTITY);
        scene
            .set_node_keyed_instances(node, vec![(1, value)])
            .unwrap();
        let stamp = scene.population_revision();
        let revision = scene.revision();
        let key = scene.placement_key(node, 0);
        assert!(matches!(
            scene.set_node_keyed_instances(node, vec![(5, value), (5, value)]),
            Err(PlacementError::DuplicateId(5))
        ));
        assert_eq!(scene.revision(), revision);
        assert_eq!(scene.population_revision(), stamp);
        assert_eq!(scene.placement_key(node, 0), key);

        scene.placement_population = Some(u64::MAX);
        assert!(matches!(
            scene.set_node_keyed_instances(node, vec![(2, value)]),
            Err(PlacementError::IdentityExhausted)
        ));
        assert_eq!(scene.revision(), revision);
        scene.node_mut(node).unwrap();
        assert!(scene.population_revision().is_none());
        assert!(scene.placement_key(node, 0).is_none());
        assert_eq!(scene.placement(node, 0).unwrap().model, Mat4::IDENTITY);
    }
}
