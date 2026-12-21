//! Generational resource handles and the slot storage behind them.
//!
//! A handle is an `(index, generation)` pair. Removing a resource bumps the
//! generation of its slot, so every outstanding handle to it becomes stale
//! and is rejected by all lookups (never a panic, never a different
//! resource). Generations start at 1, so [`to_bits`](MeshHandle::to_bits)
//! never returns 0 and 0 can serve as an "invalid id" in foreign APIs.
//!
//! # Handles are scene-local
//!
//! A handle names a slot of the [`Scene`](crate::Scene) that issued it and
//! nothing else: every scene numbers its slots from the same start, so a
//! handle of one scene used with another is not detected — it can refer to
//! a different, live resource of that scene. Applications with several
//! scenes keep each handle with its scene, or carry it as a [`Scoped`]
//! handle ([`Scene::scoped`](crate::Scene::scoped)), which
//! [`Scene::resolve`](crate::Scene::resolve) refuses in any other scene.

macro_rules! define_handle {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name {
            index: u32,
            generation: u32,
        }

        impl $name {
            /// Builds a handle from its raw parts. A handle that was never
            /// returned by the scene is simply stale. The parts say nothing
            /// about the scene: see [Handles are scene-local](crate::Scoped#handles-are-scene-local).
            #[inline]
            pub const fn from_raw_parts(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            /// The slot index.
            #[inline]
            pub const fn index(self) -> u32 {
                self.index
            }

            /// The slot generation (≥ 1 for handles issued by a scene).
            #[inline]
            pub const fn generation(self) -> u32 {
                self.generation
            }

            /// Packs the handle into a `u64` (`generation << 32 | index`).
            /// Never 0 for handles issued by a scene.
            #[inline]
            pub const fn to_bits(self) -> u64 {
                ((self.generation as u64) << 32) | self.index as u64
            }

            /// Unpacks a handle produced by [`Self::to_bits`] (of the same
            /// scene: the bits do not say which).
            #[inline]
            pub const fn from_bits(bits: u64) -> Self {
                Self {
                    index: bits as u32,
                    generation: (bits >> 32) as u32,
                }
            }
        }
    };
}

define_handle!(
    /// Refers to a mesh in a [`Scene`](crate::Scene).
    MeshHandle
);
define_handle!(
    /// Refers to a texture in a [`Scene`](crate::Scene).
    TextureHandle
);
define_handle!(
    /// Refers to a material in a [`Scene`](crate::Scene).
    MaterialHandle
);
define_handle!(
    /// Refers to a node in a [`Scene`](crate::Scene).
    NodeHandle
);
define_handle!(
    /// Refers to an application storage buffer in a [`Scene`](crate::Scene).
    BufferHandle
);
define_handle!(
    /// Refers to a local (point or spot) light in a [`Scene`](crate::Scene).
    LightHandle
);
define_handle!(
    /// Refers to a shader in a [`Scene`](crate::Scene). The built-in shaders
    /// [`ShaderHandle::UNLIT`], [`ShaderHandle::STANDARD`] and
    /// [`ShaderHandle::PBR`] exist in every scene.
    ShaderHandle
);

impl ShaderHandle {
    /// The built-in unlit shader (`shaders/unlit.wgsl`).
    pub const UNLIT: ShaderHandle = ShaderHandle::from_raw_parts(0, 1);
    /// The built-in Lambert-lit shader (`shaders/standard.wgsl`).
    pub const STANDARD: ShaderHandle = ShaderHandle::from_raw_parts(1, 1);
    /// The built-in metallic-roughness PBR shader (`shaders/pbr.wgsl`).
    pub const PBR: ShaderHandle = ShaderHandle::from_raw_parts(2, 1);

    /// Returns `true` for the built-in shaders.
    #[inline]
    pub const fn is_builtin(self) -> bool {
        self.index <= 2 && self.generation == 1
    }
}

/// A handle together with the identity of the [`Scene`](crate::Scene) that
/// issued it, made by [`Scene::scoped`](crate::Scene::scoped).
/// [`Scene::resolve`](crate::Scene::resolve) gives the handle back only in
/// that scene, and [`SceneError::ForeignHandle`](crate::SceneError::ForeignHandle)
/// in any other (a plain handle cannot tell; see
/// [Handles are scene-local](crate::Scoped#handles-are-scene-local)).
///
/// The scene identity is process-wide and never reused; it is not part of
/// a handle's [`to_bits`](MeshHandle::to_bits) form.
///
/// # Handles are scene-local
///
/// A plain handle ([`MeshHandle`], [`MaterialHandle`], …) names a slot of
/// the scene that issued it and nothing else: every scene numbers its slots
/// from the same start, so a handle of one scene used with another is not
/// detected — it can refer to a different, live resource of that scene
/// rather than fail with [`SceneError::StaleHandle`](crate::SceneError::StaleHandle).
/// Applications with several scenes keep each handle with its scene, or
/// carry it as a `Scoped` handle.
///
/// ```
/// use engine_render::{Material, Scene, SceneError};
/// use engine_render::engine_core::Color;
///
/// let (mut a, b) = (Scene::new(), Scene::new());
/// let red = a.add_material(Material::unlit(Color::RED)).unwrap();
/// let scoped = a.scoped(red);
/// assert_eq!(a.resolve(scoped), Ok(red));
/// assert_eq!(b.resolve(scoped), Err(SceneError::ForeignHandle));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Scoped<H> {
    scene: u64,
    handle: H,
}

impl<H: Copy> Scoped<H> {
    pub(crate) fn new(scene: u64, handle: H) -> Self {
        Self { scene, handle }
    }

    pub(crate) fn scene(&self) -> u64 {
        self.scene
    }

    /// The handle, without the check of
    /// [`Scene::resolve`](crate::Scene::resolve).
    pub fn handle(&self) -> H {
        self.handle
    }
}

/// Generational slot storage with LIFO index reuse, so a workload that
/// keeps a bounded number of live resources keeps a bounded number of
/// slots (and so do the renderer's GPU mirror tables, which are indexed by
/// slot).
#[derive(Clone, Debug)]
pub(crate) struct Slots<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    len: usize,
}

#[derive(Clone, Debug)]
struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
        }
    }
}

impl<T> Slots<T> {
    pub(crate) fn backing_bytes(&self) -> u64 {
        (self.slots.capacity() as u64 * size_of::<Slot<T>>() as u64)
            .saturating_add(self.free.capacity() as u64 * size_of::<u32>() as u64)
    }

    /// Inserts a value, returning `(index, generation)`.
    pub(crate) fn insert(&mut self, value: T) -> (u32, u32) {
        self.len += 1;
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            return (index, slot.generation);
        }
        let index = self.slots.len() as u32;
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        (index, 1)
    }

    pub(crate) fn get(&self, index: u32, generation: u32) -> Option<&T> {
        let slot = self.slots.get(index as usize)?;
        if slot.generation == generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    pub(crate) fn get_mut(&mut self, index: u32, generation: u32) -> Option<&mut T> {
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation == generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    pub(crate) fn remove(&mut self, index: u32, generation: u32) -> Option<T> {
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation != generation {
            return None;
        }
        let value = slot.value.take()?;
        self.len -= 1;
        // Generation 0 is never issued; a slot whose generation wraps is
        // retired forever instead of being reused.
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation != 0 {
            self.free.push(index);
        }
        Some(value)
    }

    /// The value in slot `index`, whatever its generation.
    pub(crate) fn get_by_index(&self, index: u32) -> Option<&T> {
        self.slots.get(index as usize)?.value.as_ref()
    }

    /// The live generation of slot `index`, if it holds a value.
    pub(crate) fn live_generation(&self, index: u32) -> Option<u32> {
        let slot = self.slots.get(index as usize)?;
        slot.value.as_ref().map(|_| slot.generation)
    }

    /// Number of live values.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Number of slots (live or free); the high-water mark of live values.
    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, u32, &T)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.value.as_ref().map(|v| (i as u32, s.generation, v)))
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (u32, u32, &mut T)> + '_ {
        self.slots.iter_mut().enumerate().filter_map(|(i, s)| {
            let generation = s.generation;
            s.value.as_mut().map(|v| (i as u32, generation, v))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove_and_stale_rejection() {
        let mut slots = Slots::default();
        let (a, ga) = slots.insert("a");
        let (b, gb) = slots.insert("b");
        assert_eq!((a, ga, b, gb), (0, 1, 1, 1));
        assert_eq!(slots.get(a, ga), Some(&"a"));
        assert_eq!(slots.remove(a, ga), Some("a"));
        assert_eq!(slots.get(a, ga), None, "stale handle rejected");
        assert_eq!(slots.remove(a, ga), None, "double remove rejected");
        let (c, gc) = slots.insert("c");
        assert_eq!((c, gc), (0, 2), "slot reused with a new generation");
        assert_eq!(slots.get(a, ga), None, "old handle still stale");
        assert_eq!(slots.get(c, gc), Some(&"c"));
        assert_eq!(slots.len(), 2);
        assert_eq!(slots.slot_count(), 2);
        assert_eq!(slots.live_generation(0), Some(2));
        assert_eq!(slots.get(99, 1), None, "out-of-range index rejected");
    }

    #[test]
    fn churn_keeps_slot_count_bounded() {
        let mut slots = Slots::default();
        for round in 0..1000 {
            let handles: Vec<_> = (0..5).map(|i| slots.insert(round * 5 + i)).collect();
            for (i, g) in handles {
                assert!(slots.remove(i, g).is_some());
            }
        }
        assert_eq!(slots.len(), 0);
        assert_eq!(slots.slot_count(), 5);
    }

    #[test]
    fn wrapped_generation_retires_slot() {
        let mut slots = Slots::default();
        let (i, _) = slots.insert(1);
        slots.slots[0].generation = u32::MAX;
        assert!(slots.remove(i, u32::MAX).is_some());
        assert!(slots.free.is_empty(), "slot retired, not reused");
        let (j, gj) = slots.insert(2);
        assert_eq!((j, gj), (1, 1));
    }

    #[test]
    fn handle_bits_roundtrip_and_nonzero() {
        let h = MeshHandle::from_raw_parts(7, 3);
        assert_eq!(MeshHandle::from_bits(h.to_bits()), h);
        assert_ne!(ShaderHandle::UNLIT.to_bits(), 0);
        assert!(ShaderHandle::STANDARD.is_builtin());
        assert!(ShaderHandle::PBR.is_builtin());
        assert!(!ShaderHandle::from_raw_parts(3, 1).is_builtin());
        assert!(!ShaderHandle::from_raw_parts(1, 2).is_builtin());
    }
}
