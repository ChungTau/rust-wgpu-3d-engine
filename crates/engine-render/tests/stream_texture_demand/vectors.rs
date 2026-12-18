use engine_render::streaming::codec::TextureFormat as F;

pub struct Vector {
    pub bytes: Vec<u8>,
    pub rgba: [f32; 4],
    pub tolerance: f32,
}

const RGBA: [[u8; 4]; 4] = [
    [19, 53, 121, 255],
    [53, 189, 223, 17],
    [155, 121, 19, 201],
    [223, 87, 155, 99],
];

// BC7 mode 6, equal endpoints, exact 8-bit values, selector zero.
const BC7: [[u8; 16]; 4] = [
    [192, 68, 66, 163, 225, 241, 254, 255, 1, 0, 0, 0, 0, 0, 0, 0],
    [64, 141, 198, 235, 125, 191, 17, 136, 1, 0, 0, 0, 0, 0, 0, 0],
    [192, 102, 147, 199, 75, 36, 200, 228, 1, 0, 0, 0, 0, 0, 0, 0],
    [192, 247, 123, 181, 106, 54, 99, 177, 1, 0, 0, 0, 0, 0, 0, 0],
];

// First block of level zero and the 1×1 tail of the audited forced BC6H
// packs. The reference values are the separate decoder's storage witnesses
// in forced-bc6{u,s}/report.tsv. The first block uses a midpoint tolerance
// enclosing all the witness samples at that level. The signed tail uses
// index zero in the first texel; the unused tail indices are set to zero
// so the same endpoint is checked across a full physical block.
const BC6_UNSIGNED: [([u8; 16], [f32; 4], f32); 2] = [
    (
        [
            171, 20, 223, 33, 2, 8, 64, 128, 18, 17, 17, 17, 17, 17, 17, 17,
        ],
        [3.5264, 1.0181, 6.246_094, 1.0],
        0.027,
    ),
    (
        [
            111, 77, 1, 16, 138, 8, 252, 72, 90, 85, 85, 85, 85, 85, 85, 85,
        ],
        [3.521_484_4, 1.015625, 6.246_094, 1.0],
        0.010,
    ),
];
const BC6_SIGNED: [([u8; 16], [f32; 4], f32); 2] = [
    (
        [
            79, 37, 8, 11, 25, 17, 6, 144, 48, 216, 48, 216, 48, 216, 48, 216,
        ],
        [3.523_437_5, -1.0, 6.25, 1.0],
        0.026,
    ),
    (
        [131, 162, 132, 69, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [3.482_421_9, -0.992_675_8, 6.355_468_8, 1.0],
        0.010,
    ),
];

pub fn srgb(code: u8) -> f32 {
    let unorm = f32::from(code) / 255.0;
    if unorm <= 0.04045 {
        unorm / 12.92
    } else {
        ((unorm + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_rgba(codes: [u8; 4], srgb_rgb: bool) -> [f32; 4] {
    std::array::from_fn(|channel| {
        if channel < 3 && srgb_rgb {
            srgb(codes[channel])
        } else {
            f32::from(codes[channel]) / 255.0
        }
    })
}

pub fn vector(format: F, index: usize) -> Vector {
    let [r, g, b, a] = RGBA[index];
    let mut rgba = linear_rgba([r, g, b, a], format.is_srgb());
    let mut tolerance = 0.006;
    let bytes = match format {
        F::Astc4x4Unorm
        | F::Astc4x4UnormSrgb
        | F::Astc5x5Unorm
        | F::Astc5x5UnormSrgb
        | F::Astc6x6Unorm
        | F::Astc6x6UnormSrgb
        | F::Astc8x8Unorm
        | F::Astc8x8UnormSrgb => {
            // LDR void-extent with all extent bits set, channels UNORM16.
            let mut bytes = vec![0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
            for channel in [r, g, b, a] {
                bytes.extend([channel; 2]);
            }
            bytes
        }
        F::Astc4x4Hdr | F::Astc5x5Hdr | F::Astc6x6Hdr | F::Astc8x8Hdr => {
            // HDR void-extent, IEEE-754 half values checked independently.
            let (words, witness) = [
                ([0x4200_u16, 0x3800, 0x4480, 0x3c00], [3.0, 0.5, 4.5, 1.0]),
                ([0x3c00, 0x4000, 0x3400, 0x3800], [1.0, 2.0, 0.25, 0.5]),
                ([0x4800, 0x3000, 0x4400, 0x3a00], [8.0, 0.125, 4.0, 0.75]),
                ([0x3400, 0x4500, 0x3800, 0x3400], [0.25, 5.0, 0.5, 0.25]),
            ][index];
            rgba = witness;
            tolerance = 0.002;
            let mut bytes = vec![0xfc, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
            bytes.extend(words.into_iter().flat_map(u16::to_le_bytes));
            bytes
        }
        F::Bc4RUnorm | F::Bc5RgUnorm => {
            // BC4 selector 0 chooses the first endpoint. BC5 is two BC4 blocks.
            let mut bytes = vec![r, 0, 0, 0, 0, 0, 0, 0];
            if format == F::Bc5RgUnorm {
                bytes.extend([g, 0, 0, 0, 0, 0, 0, 0]);
            } else {
                rgba[1] = 0.0;
            }
            rgba[2] = 0.0;
            rgba[3] = 1.0;
            bytes
        }
        F::Bc7RgbaUnorm | F::Bc7RgbaUnormSrgb => BC7[index].to_vec(),
        F::Bc6hRgbUfloat | F::Bc6hRgbFloat => {
            let (bytes, expected, tolerance) = if format == F::Bc6hRgbFloat {
                BC6_SIGNED[index % 2]
            } else {
                BC6_UNSIGNED[index % 2]
            };
            return Vector {
                bytes: bytes.to_vec(),
                rgba: expected,
                tolerance,
            };
        }
        F::Etc2Rgb8Unorm | F::Etc2Rgb8UnormSrgb | F::Etc2Rgba8Unorm | F::Etc2Rgba8UnormSrgb => {
            // Individual mode, both endpoints equal, table 0 adds +2.
            let mut bytes = Vec::new();
            if matches!(format, F::Etc2Rgba8Unorm | F::Etc2Rgba8UnormSrgb) {
                bytes.extend([a, 0, 0, 0, 0, 0, 0, 0]);
            } else {
                rgba[3] = 1.0;
            }
            bytes.extend([r - 2, g - 2, b - 2, 0, 0, 0, 0, 0]);
            bytes
        }
        F::EacR11Unorm | F::EacRg11Unorm => {
            // EAC 11-bit UNORM: base*8+4 with the -3 modifier from table 0
            // at selector 0 and the special unit multiplier for stored zero.
            let channel = |code| f32::from(u16::from(code) * 8 + 1) / 2047.0;
            let mut bytes = vec![r, 0, 0, 0, 0, 0, 0, 0];
            rgba = [channel(r), 0.0, 0.0, 1.0];
            if format == F::EacRg11Unorm {
                bytes.extend([g, 0, 0, 0, 0, 0, 0, 0]);
                rgba[1] = channel(g);
            }
            bytes
        }
        F::R32Float | F::Rgba32Float => {
            rgba = [
                [3.0_f32, 0.5, 4.5, 1.0],
                [-1.0, 2.0, 0.25, 0.5],
                [8.0, 0.125, 4.0, 0.75],
                [0.25, 5.0, 0.5, 0.25],
            ][index];
            tolerance = 0.0001;
            if format == F::R32Float {
                rgba = [rgba[0], 0.0, 0.0, 1.0];
                rgba[0].to_le_bytes().to_vec()
            } else {
                rgba.into_iter().flat_map(f32::to_le_bytes).collect()
            }
        }
        _ => unreachable!(),
    };
    Vector {
        bytes,
        rgba,
        tolerance,
    }
}
