use engine_core::{
    AlphaMode,
    gltf_loader::{GltfDecodedImage, GltfImageInfo},
};
use engine_render::streaming::{
    codec::TextureFormat,
    ktx2,
    manifest::{AssetKey, CookedTexture, SourcePrecision, TextureRole, WrapMode},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    Usage,
    Source,
    Profile,
    Limit,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    ChildFootprint(ChildFootprint),
    Io,
    MissingTool,
    Unsupported,
    Timeout,
    Process,
    InvalidOutput,
    Quality,
    RequiredFormat,
    Verify,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum ChildStage {
    Encode,
    Decode,
}

impl ChildStage {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Decode => "decode",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChildFootprint {
    pub(crate) stage: ChildStage,
    pub(crate) size: [u32; 2],
    pub(crate) sampled: u64,
    pub(crate) allowance: u64,
}

#[derive(Debug)]
pub(crate) struct Failure {
    pub(crate) kind: Fault,
    pub(crate) detail: String,
}
pub(crate) type Outcome<T> = Result<T, Failure>;
pub(crate) trait Audit {
    fn record(&mut self, event: &'static str, fields: &[(&str, &str)]) -> Outcome<()>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    Apple,
    Bc,
    Etc2,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quality {
    Preview,
    Balanced,
    High,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColorSpace {
    Auto,
    Srgb,
    DisplayP3,
    Linear,
}
#[derive(Debug, Clone)]
pub(crate) struct Options {
    pub(crate) targets: Vec<Target>, // ordered, no duplicates, empty = raw only
    pub(crate) quality: Quality,
    pub(crate) allowed: Option<Vec<TextureFormat>>, // optional device whitelist for compressed candidates
    pub(crate) force: Option<TextureFormat>,        // one compressed format, standalone only
    pub(crate) max_edge: u32,                       // device or user ceiling, never zero
    pub(crate) projected_edge: Option<u32>,         // maximum demanded texels across views
    pub(crate) far: bool,
    pub(crate) resident_bytes: u64,
    pub(crate) tail_bytes: u64, // per variant, actual logical blocks
    pub(crate) height_scale: f32,
    pub(crate) height_error: f32, // world units, zero error = exact
    pub(crate) ktx: ktx2::Limits,
    pub(crate) work_bytes: u64, // B+C transient allowance, after A's reservations
    pub(crate) output_bytes: u64, // remaining retained KTX2 budget
}
#[derive(Debug)]
pub(crate) struct FloatImage {
    pub(crate) size: [u32; 2],
    pub(crate) precision: SourcePrecision,
    pub(crate) channels: u8,
    pub(crate) pixels: Vec<[f32; 4]>,
}
#[derive(Debug, Clone, Copy)]
pub(crate) enum Input<'a> {
    Ldr {
        bytes: &'a [u8],
        info: GltfImageInfo,
        decoded: &'a GltfDecodedImage,
    },
    Float(&'a FloatImage),
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request<'a> {
    pub(crate) key: AssetKey,
    pub(crate) first_variant: u32,
    pub(crate) name: Option<&'a str>,
    pub(crate) input: Input<'a>,
    pub(crate) role: TextureRole,
    pub(crate) color: ColorSpace,
    pub(crate) alpha: AlphaMode,
    pub(crate) alpha_factor: f32,
    pub(crate) normal_scale: f32,
    pub(crate) wrap: [WrapMode; 2],
}
#[derive(Debug)]
pub(crate) struct Product {
    pub(crate) texture: CookedTexture,
    pub(crate) blobs: Vec<Vec<u8>>, // exactly texture.candidates() order, fallback last
}
#[derive(Debug, Clone, Copy)]
pub(crate) enum Pixels<'a> {
    Rgba8(&'a [u8]),
    Float(&'a [[f32; 4]]),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixelKind {
    Rgba8,
    Float,
}

#[cfg(target_os = "macos")]
impl Pixels<'_> {
    pub(crate) fn kind(self) -> PixelKind {
        match self {
            Self::Rgba8(_) => PixelKind::Rgba8,
            Self::Float(_) => PixelKind::Float,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Level<'a> {
    pub(crate) size: [u32; 2],
    pub(crate) pixels: Pixels<'a>,
    pub(crate) format: TextureFormat,
    pub(crate) quality: Quality,
    pub(crate) wrap: [WrapMode; 2],
    pub(crate) ktx: ktx2::Limits,
    pub(crate) work_bytes: u64,
}
#[derive(Debug)]
pub(crate) struct Encoded {
    pub(crate) blocks: Vec<u8>,
    pub(crate) reference: Vec<[f32; 4]>,
}
pub(crate) trait Encoder {
    /// Minimum per-level work without allocating pixels or discovering a tool.
    fn required_work(
        &self,
        format: TextureFormat,
        [width, height]: [u32; 2],
        _input: PixelKind,
        _ktx: ktx2::Limits,
    ) -> Outcome<u64> {
        u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|count| count.checked_mul(16))
            .and_then(|reference| reference.checked_add(format.block_layout(width, height)?.bytes))
            .ok_or_else(|| Failure {
                kind: Fault::Limit,
                detail: "encoder block and diagnostic bytes".into(),
            })
    }

    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded>;
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}

impl std::error::Error for Failure {}
