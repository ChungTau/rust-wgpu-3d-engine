//! Khronos basic DFD for the admitted profiles. These templates follow the
//! checked native encoder files and the VkFormat data format requirements.

use super::TextureFormat;
use super::layout::put_u32;

const BASIC_BYTES: usize = 28;
const SAMPLE_BYTES: usize = 16;
const FLOAT: u8 = 0x80;
const SIGNED: u8 = 0x40;
const LINEAR: u8 = 0x10;
const ALPHA: u8 = 15;

#[derive(Clone, Copy)]
struct Sample {
    bit_offset: u16,
    bits: u8,
    channel: u8,
    lower: u32,
    upper: u32,
}

impl Sample {
    fn block(offset: u16, bits: u8, channel: u8) -> Self {
        Self {
            bit_offset: offset,
            bits,
            channel,
            lower: 0,
            upper: u32::MAX,
        }
    }

    fn float(offset: u16, bits: u8, channel: u8, signed: bool) -> Self {
        let (qualifiers, lower) = if signed {
            (FLOAT | SIGNED, (-1.0f32).to_bits())
        } else {
            (FLOAT, 0)
        };
        Self {
            bit_offset: offset,
            bits,
            channel: channel | qualifiers,
            lower,
            upper: 1.0f32.to_bits(),
        }
    }

    fn put(self, dest: &mut [u8]) {
        dest[..2].copy_from_slice(&self.bit_offset.to_le_bytes());
        dest[2] = self.bits - 1;
        dest[3] = self.channel;
        put_u32(dest, 8, self.lower);
        put_u32(dest, 12, self.upper);
    }
}

pub(super) struct Descriptor {
    bytes: [u8; BASIC_BYTES + 4 * SAMPLE_BYTES],
    len: usize,
}

impl Descriptor {
    fn new(format: TextureFormat, model: u8, samples: &[Sample]) -> Self {
        let len = BASIC_BYTES + samples.len() * SAMPLE_BYTES;
        let mut bytes = [0; BASIC_BYTES + 4 * SAMPLE_BYTES];
        put_u32(&mut bytes, 0, len as u32);
        bytes[8..10].copy_from_slice(&2u16.to_le_bytes());
        bytes[10..12].copy_from_slice(&((len - 4) as u16).to_le_bytes());
        bytes[12] = model;
        bytes[13] = 1; // BT.709/sRGB primaries.
        bytes[14] = if format.is_srgb() { 2 } else { 1 };
        let (width, height) = format.block_dimensions();
        bytes[16] = (width - 1) as u8;
        bytes[17] = (height - 1) as u8;
        bytes[20] = format.block_bytes() as u8;
        for (sample, destination) in samples.iter().zip(
            bytes[BASIC_BYTES..]
                .as_chunks_mut::<SAMPLE_BYTES>()
                .0
                .iter_mut(),
        ) {
            sample.put(destination);
        }
        Self { bytes, len }
    }

    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

fn raw(format: TextureFormat, components: usize, bits: u8) -> Descriptor {
    let channels = [
        0,
        1,
        2,
        if format.is_srgb() {
            ALPHA | LINEAR
        } else {
            ALPHA
        },
    ];
    let samples = std::array::from_fn::<_, 4, _>(|index| {
        let offset = index as u16 * u16::from(bits);
        if bits == 8 {
            Sample {
                bit_offset: offset,
                bits,
                channel: channels[index],
                lower: 0,
                upper: 255,
            }
        } else {
            Sample::float(offset, bits, channels[index], true)
        }
    });
    Descriptor::new(format, 1, &samples[..components])
}

pub(super) fn describe(format: TextureFormat) -> Descriptor {
    use TextureFormat::*;
    let color64 = Sample::block(0, 64, 0);
    let color128 = Sample::block(0, 128, 0);
    let green64 = Sample::block(64, 64, 1);
    match format {
        R8Unorm => raw(format, 1, 8),
        Rg8Unorm => raw(format, 2, 8),
        Rgb8Unorm => raw(format, 3, 8),
        Rgba8Unorm | Rgba8UnormSrgb => raw(format, 4, 8),
        R16Float => raw(format, 1, 16),
        Rg16Float => raw(format, 2, 16),
        Rgba16Float => raw(format, 4, 16),
        R32Float => raw(format, 1, 32),
        Rgb32Float => raw(format, 3, 32),
        Rgba32Float => raw(format, 4, 32),
        Bc4RUnorm => Descriptor::new(format, 131, &[color64]),
        Bc5RgUnorm => Descriptor::new(format, 132, &[color64, green64]),
        Bc6hRgbUfloat | Bc6hRgbFloat => Descriptor::new(
            format,
            133,
            &[Sample::float(0, 128, 0, format == Bc6hRgbFloat)],
        ),
        Bc7RgbaUnorm | Bc7RgbaUnormSrgb => Descriptor::new(format, 134, &[color128]),
        Etc2Rgb8Unorm | Etc2Rgb8UnormSrgb => {
            Descriptor::new(format, 161, &[Sample::block(0, 64, 2)])
        }
        Etc2Rgba8Unorm | Etc2Rgba8UnormSrgb => {
            let alpha = if format.is_srgb() {
                ALPHA | LINEAR
            } else {
                ALPHA
            };
            Descriptor::new(
                format,
                161,
                &[Sample::block(0, 64, alpha), Sample::block(64, 64, 2)],
            )
        }
        EacR11Unorm => Descriptor::new(format, 161, &[color64]),
        EacRg11Unorm => Descriptor::new(format, 161, &[color64, green64]),
        Astc4x4Unorm | Astc4x4UnormSrgb | Astc5x5Unorm | Astc5x5UnormSrgb | Astc6x6Unorm
        | Astc6x6UnormSrgb | Astc8x8Unorm | Astc8x8UnormSrgb => {
            Descriptor::new(format, 162, &[color128])
        }
        Astc4x4Hdr | Astc5x5Hdr | Astc6x6Hdr | Astc8x8Hdr => {
            Descriptor::new(format, 162, &[Sample::float(0, 128, 0, true)])
        }
    }
}
