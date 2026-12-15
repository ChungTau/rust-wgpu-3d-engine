//! Requested versus effective render features: what the settings and the
//! scene ask for, what a frame was encoded with, and why they differ.
//!
//! [`resolve`] is the single place that decides which of the optional passes
//! a frame runs; [`Renderer::encode_frame`](super::Renderer::encode_frame)
//! acts on its result, and [`Renderer::effective_features`] reports the
//! same value, so the report cannot disagree with what was drawn.

use super::{RenderSettings, ToneMapping};
#[cfg(doc)]
use super::{RenderStats, Renderer};

/// A set of the four optional passes of [`RenderSettings`]. The bit values
/// are those of the C `W3DRenderFeature` constants (1, 2, 4 and 8) and are
/// stable across releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RenderFeatures(u32);

impl RenderFeatures {
    /// No feature.
    pub const NONE: Self = Self(0);
    /// [`RenderSettings::depth_prepass`].
    pub const DEPTH_PREPASS: Self = Self(1);
    /// [`RenderSettings::occlusion_culling`].
    pub const OCCLUSION_CULLING: Self = Self(2);
    /// [`RenderSettings::tiled_lighting`].
    pub const TILED_LIGHTING: Self = Self(4);
    /// [`RenderSettings::order_independent_transparency`].
    pub const ORDER_INDEPENDENT_TRANSPARENCY: Self = Self(8);
    /// All four.
    pub const ALL: Self = Self(15);

    /// The features of `bits`; bits beyond [`RenderFeatures::ALL`] are
    /// dropped.
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// The bits of the set.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The union of `self` and `other`.
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every feature of `other` is in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// The features `settings` request.
    pub fn of(settings: &RenderSettings) -> Self {
        let bit = |on: bool, feature: Self| if on { feature } else { Self::NONE };
        bit(settings.depth_prepass, Self::DEPTH_PREPASS)
            .with(bit(settings.occlusion_culling, Self::OCCLUSION_CULLING))
            .with(bit(settings.tiled_lighting, Self::TILED_LIGHTING))
            .with(bit(
                settings.order_independent_transparency,
                Self::ORDER_INDEPENDENT_TRANSPARENCY,
            ))
    }
}

/// Whether a feature was in effect in a frame, and if not although it was
/// requested, why. The values are stable across releases (the C
/// `W3DFeatureStatus` constants have the same ones); new reasons may be
/// added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum FeatureStatus {
    /// Not requested, not in effect.
    #[default]
    Off = 0,
    /// Requested and in effect.
    On = 1,
    /// Not requested, but in effect because another feature in effect needs
    /// it (ambient occlusion, occlusion culling and tiled lighting run the
    /// depth prepass).
    Implied = 2,
    /// Requested; this build does not include it (order-independent
    /// transparency without the `experimental-metal` feature, or on the iOS
    /// simulator).
    UnsupportedBuild = 3,
    /// Requested; the device cannot run it (its limits, features or GPU), or
    /// its pipeline could not be created.
    UnsupportedDevice = 4,
    /// Requested; the settings have no depth buffer
    /// ([`RenderSettings::depth_format`] is `None`).
    NoDepthBuffer = 5,
    /// Requested; frame hooks with an intermediate format own the output
    /// ([`FrameHooks::intermediate_format`](crate::FrameHooks::intermediate_format)),
    /// so the renderer does not tone map (nor bloom) for them.
    Overridden = 6,
    /// Requested; a feature it needs is not in effect (bloom without tone
    /// mapping).
    MissingPrerequisite = 7,
}

impl FeatureStatus {
    /// Whether the feature was in effect: [`On`](Self::On) or
    /// [`Implied`](Self::Implied).
    pub const fn is_effective(self) -> bool {
        matches!(self, Self::On | Self::Implied)
    }

    /// Whether the feature was requested: every status but
    /// [`Off`](Self::Off) and [`Implied`](Self::Implied).
    pub const fn is_requested(self) -> bool {
        !matches!(self, Self::Off | Self::Implied)
    }

    /// The status of value `v`, or `None` for a value this version does not
    /// know.
    pub const fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Off,
            1 => Self::On,
            2 => Self::Implied,
            3 => Self::UnsupportedBuild,
            4 => Self::UnsupportedDevice,
            5 => Self::NoDepthBuffer,
            6 => Self::Overridden,
            7 => Self::MissingPrerequisite,
            _ => return None,
        })
    }
}

/// What a frame was encoded with: each optional feature's
/// [`FeatureStatus`] and the MSAA sample count, requested and in use.
///
/// "Effective" is the result of the settings, the scene and what the build
/// and the device support. It does not say that the frame had work for a
/// feature (order-independent transparency is [`FeatureStatus::On`] in a
/// frame without blended surfaces): the counters of [`RenderStats`] tell
/// what each pass did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EffectiveFeatures {
    /// [`RenderSettings::depth_prepass`].
    pub depth_prepass: FeatureStatus,
    /// [`RenderSettings::occlusion_culling`].
    pub occlusion_culling: FeatureStatus,
    /// [`RenderSettings::tiled_lighting`].
    pub tiled_lighting: FeatureStatus,
    /// [`RenderSettings::order_independent_transparency`].
    pub order_independent_transparency: FeatureStatus,
    /// The scene's ambient occlusion
    /// ([`Scene::set_ambient_occlusion`](crate::Scene::set_ambient_occlusion)):
    /// requested while its intensity is above 0.
    pub ambient_occlusion: FeatureStatus,
    /// The scene's bloom ([`Scene::set_bloom`](crate::Scene::set_bloom)):
    /// requested while its intensity is above 0.
    pub bloom: FeatureStatus,
    /// [`RenderSettings::tone_mapping`]: requested unless
    /// [`ToneMapping::None`].
    pub tone_mapping: FeatureStatus,
    /// [`RenderSettings::sample_count`] as requested.
    pub requested_sample_count: u32,
    /// The MSAA sample count of the frame's attachments (the same as
    /// [`RenderStats::sample_count`]); below the requested count when the
    /// device did not support that.
    pub sample_count: u32,
}

/// Bit 63 of [`EffectiveFeatures::pack`]: a value, not "none".
const VALID: u64 = 1 << 63;
/// Bit offset of the sample count in [`EffectiveFeatures::pack`].
const SAMPLES_SHIFT: u32 = 28;
/// Bit offset of the requested sample count in [`EffectiveFeatures::pack`].
const REQUESTED_SHIFT: u32 = 36;
/// The largest requested sample count [`EffectiveFeatures::pack`] keeps
/// (27 bits).
const MAX_PACKED_REQUEST: u32 = (1 << 27) - 1;

impl EffectiveFeatures {
    /// The four statuses in [`RenderFeatures`] bit order.
    fn settings_statuses(&self) -> [(RenderFeatures, FeatureStatus); 4] {
        [
            (RenderFeatures::DEPTH_PREPASS, self.depth_prepass),
            (RenderFeatures::OCCLUSION_CULLING, self.occlusion_culling),
            (RenderFeatures::TILED_LIGHTING, self.tiled_lighting),
            (
                RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY,
                self.order_independent_transparency,
            ),
        ]
    }

    /// Every status, in the order [`EffectiveFeatures::pack`] stores them.
    fn statuses(&self) -> [FeatureStatus; 7] {
        [
            self.depth_prepass,
            self.occlusion_culling,
            self.tiled_lighting,
            self.order_independent_transparency,
            self.ambient_occlusion,
            self.bloom,
            self.tone_mapping,
        ]
    }

    fn mask(&self, pick: fn(FeatureStatus) -> bool) -> RenderFeatures {
        self.settings_statuses()
            .into_iter()
            .filter(|(_, status)| pick(*status))
            .fold(RenderFeatures::NONE, |mask, (feature, _)| {
                mask.with(feature)
            })
    }

    /// The [`RenderFeatures`] the frame's settings requested (equal to
    /// [`RenderFeatures::of`] those settings).
    pub fn requested(&self) -> RenderFeatures {
        self.mask(FeatureStatus::is_requested)
    }

    /// The [`RenderFeatures`] in effect in the frame, requested or implied.
    pub fn effective(&self) -> RenderFeatures {
        self.mask(FeatureStatus::is_effective)
    }

    /// The status of one of the four [`RenderFeatures`];
    /// [`FeatureStatus::Off`] for a set of none or several.
    pub fn status(&self, feature: RenderFeatures) -> FeatureStatus {
        self.settings_statuses()
            .into_iter()
            .find(|(f, _)| *f == feature)
            .map_or(FeatureStatus::Off, |(_, status)| status)
    }

    /// Whether the frame used fewer MSAA samples than requested (after
    /// rounding the request down to a power of two in 1..=16).
    pub fn sample_count_lowered(&self) -> bool {
        self.sample_count < crate::target::normalize_sample_count(self.requested_sample_count)
    }

    /// The value as one `u64`, never 0, for publishing it atomically: bit 63
    /// is set, bits 0..28 hold the seven statuses (4 bits each, in field
    /// order), bits 28..36 the sample count and bits 36..63 the requested
    /// sample count. Sample counts beyond the bits (above 255, and above
    /// 2²⁷ − 1 requested) are saturated.
    pub fn pack(&self) -> u64 {
        let statuses = self
            .statuses()
            .iter()
            .enumerate()
            .fold(0u64, |bits, (i, status)| {
                bits | (u64::from(*status as u32 & 0xF) << (4 * i))
            });
        VALID
            | statuses
            | (u64::from(self.sample_count.min(0xFF)) << SAMPLES_SHIFT)
            | (u64::from(self.requested_sample_count.min(MAX_PACKED_REQUEST)) << REQUESTED_SHIFT)
    }

    /// The value [`EffectiveFeatures::pack`] made `bits` of; `None` for 0
    /// (or any value without bit 63) and for a status this version does not
    /// know.
    pub fn unpack(bits: u64) -> Option<Self> {
        if bits & VALID == 0 {
            return None;
        }
        let status = |i: u32| FeatureStatus::from_u32(((bits >> (4 * i)) & 0xF) as u32);
        Some(Self {
            depth_prepass: status(0)?,
            occlusion_culling: status(1)?,
            tiled_lighting: status(2)?,
            order_independent_transparency: status(3)?,
            ambient_occlusion: status(4)?,
            bloom: status(5)?,
            tone_mapping: status(6)?,
            sample_count: ((bits >> SAMPLES_SHIFT) & 0xFF) as u32,
            requested_sample_count: ((bits >> REQUESTED_SHIFT) & u64::from(MAX_PACKED_REQUEST))
                as u32,
        })
    }
}

/// Everything [`resolve`] decides from: plain data, no GPU.
#[derive(Clone, Copy, Debug)]
pub(super) struct FeatureInputs {
    pub settings: RenderSettings,
    /// The scene's ambient occlusion has an intensity above 0.
    pub ambient_occlusion_wanted: bool,
    /// The scene's bloom has an intensity above 0.
    pub bloom_wanted: bool,
    /// The frame hooks request an intermediate format.
    pub hook_intermediate: bool,
    /// The device can run occlusion culling's compute passes.
    pub occlusion_supported: bool,
    /// The device can run tiled light culling.
    pub tiles_supported: bool,
    /// The build includes order-independent transparency.
    pub oit_in_build: bool,
    /// The device can run order-independent transparency.
    pub oit_on_device: bool,
}

/// What a frame with `inputs` runs. The sample count in use is not known
/// yet: it is 0 until the encode fills it in from the attachments.
pub(super) fn resolve(inputs: &FeatureInputs) -> EffectiveFeatures {
    use FeatureStatus::{
        Implied, MissingPrerequisite, NoDepthBuffer, Off, On, Overridden, UnsupportedBuild,
        UnsupportedDevice,
    };
    let settings = &inputs.settings;
    let depth = settings.depth_format.is_some();
    // Occlusion culling and tiled lighting read the prepass's depth.
    let needs_depth = |requested: bool, supported: bool| {
        if !requested {
            Off
        } else if !depth {
            NoDepthBuffer
        } else if !supported {
            UnsupportedDevice
        } else {
            On
        }
    };
    let occlusion_culling = needs_depth(settings.occlusion_culling, inputs.occlusion_supported);
    let tiled_lighting = needs_depth(settings.tiled_lighting, inputs.tiles_supported);
    // Ambient occlusion reads the prepass's depth buffer.
    let ambient_occlusion = needs_depth(inputs.ambient_occlusion_wanted, true);
    let depth_prepass = if !depth {
        if settings.depth_prepass {
            NoDepthBuffer
        } else {
            Off
        }
    } else if settings.depth_prepass {
        On
    } else if ambient_occlusion.is_effective()
        || occlusion_culling.is_effective()
        || tiled_lighting.is_effective()
    {
        Implied
    } else {
        Off
    };
    let order_independent_transparency = if !settings.order_independent_transparency {
        Off
    } else if !inputs.oit_in_build {
        UnsupportedBuild
    } else if !inputs.oit_on_device {
        UnsupportedDevice
    } else {
        On
    };
    // Tone mapping is the renderer's only when the hooks leave the output
    // to it.
    let tone_mapping = if settings.tone_mapping == ToneMapping::None {
        Off
    } else if inputs.hook_intermediate {
        Overridden
    } else {
        On
    };
    // Bloom needs the floating-point scene colour of tone mapping.
    let bloom = if !inputs.bloom_wanted {
        Off
    } else {
        match tone_mapping {
            Overridden => Overridden,
            On => On,
            _ => MissingPrerequisite,
        }
    };
    EffectiveFeatures {
        depth_prepass,
        occlusion_culling,
        tiled_lighting,
        order_independent_transparency,
        ambient_occlusion,
        bloom,
        tone_mapping,
        requested_sample_count: settings.sample_count,
        sample_count: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::FeatureStatus::*;
    use super::*;

    const ALL_STATUSES: [FeatureStatus; 8] = [
        Off,
        On,
        Implied,
        UnsupportedBuild,
        UnsupportedDevice,
        NoDepthBuffer,
        Overridden,
        MissingPrerequisite,
    ];

    /// Inputs with nothing requested and everything supported.
    fn base() -> FeatureInputs {
        FeatureInputs {
            settings: RenderSettings::default(),
            ambient_occlusion_wanted: false,
            bloom_wanted: false,
            hook_intermediate: false,
            occlusion_supported: true,
            tiles_supported: true,
            oit_in_build: true,
            oit_on_device: true,
        }
    }

    fn with(change: impl FnOnce(&mut FeatureInputs)) -> EffectiveFeatures {
        let mut inputs = base();
        change(&mut inputs);
        let features = resolve(&inputs);
        assert_eq!(
            features.requested(),
            RenderFeatures::of(&inputs.settings),
            "requested() is the settings' mask: {inputs:?}"
        );
        features
    }

    #[test]
    fn render_feature_bits_match_the_c_constants() {
        assert_eq!(RenderFeatures::DEPTH_PREPASS.bits(), 1);
        assert_eq!(RenderFeatures::OCCLUSION_CULLING.bits(), 2);
        assert_eq!(RenderFeatures::TILED_LIGHTING.bits(), 4);
        assert_eq!(RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY.bits(), 8);
        assert_eq!(RenderFeatures::ALL.bits(), 15);
        assert_eq!(RenderFeatures::NONE.bits(), 0);
        assert_eq!(RenderFeatures::from_bits(0xFF), RenderFeatures::ALL);
        let two = RenderFeatures::DEPTH_PREPASS.with(RenderFeatures::TILED_LIGHTING);
        assert_eq!(two.bits(), 5);
        assert!(two.contains(RenderFeatures::TILED_LIGHTING));
        assert!(!two.contains(RenderFeatures::OCCLUSION_CULLING));
        assert!(two.contains(RenderFeatures::NONE));
        let all = RenderSettings {
            depth_prepass: true,
            occlusion_culling: true,
            tiled_lighting: true,
            order_independent_transparency: true,
            ..RenderSettings::default()
        };
        assert_eq!(RenderFeatures::of(&all), RenderFeatures::ALL);
        assert_eq!(
            RenderFeatures::of(&RenderSettings::default()),
            RenderFeatures::NONE
        );
    }

    #[test]
    fn status_values_are_stable() {
        for (value, status) in ALL_STATUSES.iter().enumerate() {
            assert_eq!(*status as u32, value as u32);
            assert_eq!(FeatureStatus::from_u32(value as u32), Some(*status));
            assert_eq!(status.is_effective(), matches!(status, On | Implied));
            assert_eq!(status.is_requested(), !matches!(status, Off | Implied));
        }
        assert_eq!(FeatureStatus::from_u32(8), None);
        assert_eq!(FeatureStatus::default(), Off);
    }

    #[test]
    fn nothing_requested_is_all_off() {
        let f = with(|_| {});
        assert_eq!(f.statuses(), [Off; 7]);
        assert_eq!(f.effective(), RenderFeatures::NONE);
        assert_eq!(f.requested_sample_count, 4);
    }

    #[test]
    fn culling_and_tiles_need_depth_and_support() {
        type Rule = (bool, bool, FeatureStatus);
        // (depth buffer, supported, expected)
        let rules: [Rule; 4] = [
            (true, true, On),
            (true, false, UnsupportedDevice),
            (false, true, NoDepthBuffer),
            (false, false, NoDepthBuffer),
        ];
        for (depth, supported, expected) in rules {
            let depth_format = depth.then_some(wgpu::TextureFormat::Depth32Float);
            let culling = with(|i| {
                i.settings.depth_format = depth_format;
                i.settings.occlusion_culling = true;
                i.occlusion_supported = supported;
            });
            assert_eq!(culling.occlusion_culling, expected);
            assert_eq!(culling.tiled_lighting, Off);
            let tiles = with(|i| {
                i.settings.depth_format = depth_format;
                i.settings.tiled_lighting = true;
                i.tiles_supported = supported;
            });
            assert_eq!(tiles.tiled_lighting, expected);
            assert_eq!(tiles.occlusion_culling, Off);
            // Either one in effect runs the prepass.
            let prepass = if expected == On { Implied } else { Off };
            assert_eq!(culling.depth_prepass, prepass);
            assert_eq!(tiles.depth_prepass, prepass);
        }
    }

    #[test]
    fn ambient_occlusion_needs_depth_and_implies_the_prepass() {
        let f = with(|i| i.ambient_occlusion_wanted = true);
        assert_eq!((f.ambient_occlusion, f.depth_prepass), (On, Implied));
        assert!(f.effective().contains(RenderFeatures::DEPTH_PREPASS));
        assert!(!f.requested().contains(RenderFeatures::DEPTH_PREPASS));
        let f = with(|i| {
            i.ambient_occlusion_wanted = true;
            i.settings.depth_format = None;
        });
        assert_eq!((f.ambient_occlusion, f.depth_prepass), (NoDepthBuffer, Off));
    }

    #[test]
    fn the_prepass_rules() {
        let f = with(|i| i.settings.depth_prepass = true);
        assert_eq!(f.depth_prepass, On);
        // Requested wins over implied.
        let f = with(|i| {
            i.settings.depth_prepass = true;
            i.ambient_occlusion_wanted = true;
        });
        assert_eq!(f.depth_prepass, On);
        let f = with(|i| {
            i.settings.depth_prepass = true;
            i.settings.depth_format = None;
        });
        assert_eq!(f.depth_prepass, NoDepthBuffer);
        assert_eq!(f.effective(), RenderFeatures::NONE);
        // Implied only by a feature in effect.
        let f = with(|i| {
            i.settings.occlusion_culling = true;
            i.occlusion_supported = false;
        });
        assert_eq!(f.depth_prepass, Off);
    }

    #[test]
    fn order_independent_transparency_rules() {
        let oit = |in_build: bool, on_device: bool| {
            with(|i| {
                i.settings.order_independent_transparency = true;
                i.oit_in_build = in_build;
                i.oit_on_device = on_device;
            })
            .order_independent_transparency
        };
        assert_eq!(oit(true, true), On);
        assert_eq!(oit(true, false), UnsupportedDevice);
        assert_eq!(oit(false, true), UnsupportedBuild);
        assert_eq!(oit(false, false), UnsupportedBuild);
        // No depth buffer needed.
        let f = with(|i| {
            i.settings.order_independent_transparency = true;
            i.settings.depth_format = None;
        });
        assert_eq!(f.order_independent_transparency, On);
    }

    #[test]
    fn tone_mapping_and_bloom_rules() {
        type Rule = (ToneMapping, bool, bool, FeatureStatus, FeatureStatus);
        // (tone mapping, hook intermediate, bloom wanted, tone mapping, bloom)
        let rules: [Rule; 7] = [
            (ToneMapping::None, false, false, Off, Off),
            (ToneMapping::None, false, true, Off, MissingPrerequisite),
            (ToneMapping::None, true, true, Off, MissingPrerequisite),
            (ToneMapping::Aces, false, false, On, Off),
            (ToneMapping::Aces, false, true, On, On),
            (ToneMapping::Aces, true, false, Overridden, Off),
            (ToneMapping::Aces, true, true, Overridden, Overridden),
        ];
        for (mapping, hooks, bloom, tone_status, bloom_status) in rules {
            let f = with(|i| {
                i.settings.tone_mapping = mapping;
                i.hook_intermediate = hooks;
                i.bloom_wanted = bloom;
            });
            assert_eq!(
                (f.tone_mapping, f.bloom),
                (tone_status, bloom_status),
                "{mapping:?} hooks {hooks} bloom {bloom}"
            );
        }
    }

    #[test]
    fn masks_and_single_statuses_agree() {
        let f = with(|i| {
            i.settings.depth_format = None;
            i.settings.depth_prepass = true;
            i.settings.order_independent_transparency = true;
        });
        assert_eq!(
            f.requested(),
            RenderFeatures::DEPTH_PREPASS.with(RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY)
        );
        assert_eq!(
            f.effective(),
            RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY
        );
        assert_eq!(f.status(RenderFeatures::DEPTH_PREPASS), NoDepthBuffer);
        assert_eq!(f.status(RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY), On);
        assert_eq!(f.status(RenderFeatures::TILED_LIGHTING), Off);
        assert_eq!(f.status(RenderFeatures::NONE), Off);
        assert_eq!(f.status(RenderFeatures::ALL), Off);
    }

    #[test]
    fn sample_count_lowering() {
        let mut f = with(|i| i.settings.sample_count = 8);
        f.sample_count = 8;
        assert!(!f.sample_count_lowered());
        f.sample_count = 4;
        assert!(f.sample_count_lowered());
        // A request is rounded down first: 6 is 4.
        f.requested_sample_count = 6;
        assert!(!f.sample_count_lowered());
        f.requested_sample_count = 0;
        f.sample_count = 1;
        assert!(!f.sample_count_lowered());
    }

    #[test]
    fn pack_round_trips_every_value() {
        assert_eq!(EffectiveFeatures::unpack(0), None);
        let mut f = resolve(&base());
        for (field, status) in (0..7).flat_map(|i| ALL_STATUSES.map(|s| (i, s))) {
            match field {
                0 => f.depth_prepass = status,
                1 => f.occlusion_culling = status,
                2 => f.tiled_lighting = status,
                3 => f.order_independent_transparency = status,
                4 => f.ambient_occlusion = status,
                5 => f.bloom = status,
                _ => f.tone_mapping = status,
            }
            for (requested, used) in [(0, 0), (1, 1), (4, 4), (8, 4), (16, 16), (255, 255)] {
                f.requested_sample_count = requested;
                f.sample_count = used;
                let bits = f.pack();
                assert_ne!(bits, 0);
                assert_eq!(EffectiveFeatures::unpack(bits), Some(f));
            }
        }
        // Large requests are kept; out-of-range counts saturate.
        f.requested_sample_count = 1000;
        f.sample_count = 300;
        let back = EffectiveFeatures::unpack(f.pack()).unwrap();
        assert_eq!(
            (back.requested_sample_count, back.sample_count),
            (1000, 255)
        );
        f.requested_sample_count = u32::MAX;
        let back = EffectiveFeatures::unpack(f.pack()).unwrap();
        assert_eq!(back.requested_sample_count, MAX_PACKED_REQUEST);
        // A status this version does not know is not a value.
        let unknown = (f.pack() & !0xF) | 0xF;
        assert_eq!(EffectiveFeatures::unpack(unknown), None);
        assert_eq!(EffectiveFeatures::unpack(f.pack() & !VALID), None);
    }
}
