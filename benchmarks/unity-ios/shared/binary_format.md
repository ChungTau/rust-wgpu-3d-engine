# Shared Binary Payload Specification (`.w3dbin` v1)

To guarantee that neither `rust-wgpu-3d-engine` nor Unity performs runtime procedural generation, JSON/text mesh parsing, or inconsistent PRNG sequences during benchmark execution or timed windows, all heavy geometry, texture, and instance payloads are pre-generated offline into `.w3dbin` binary files with verified SHA-256 checksums.

## Endianness and Header

All values are **little-endian** (native on Apple Silicon ARM64).

Every `.w3dbin` file begins with a 16-byte header:

| Offset | Size | Type | Description |
|---|---:|---|---|
| 0 | 4 | `[u8; 4]` | Magic bytes: `W3DB` (`0x57, 0x33, 0x44, 0x42`) |
| 4 | 4 | `u32` | Format version: `1` |
| 8 | 4 | `u32` | Payload kind: `1` = Mesh, `2` = Texture RGBA8, `3` = Instances |
| 12 | 4 | `u32` | Reserved (`0`) |

## Kind 1: Mesh (`payload_kind = 1`)

Follows the 16-byte header:

| Offset | Size | Type | Description |
|---|---:|---|---|
| 16 | 4 | `u32` | `vertex_count` |
| 20 | 4 | `u32` | `index_count` |
| 24 | 4 | `u32` | `vertex_stride` (`48` bytes, matching `StandardVertex`) |
| 28 | 4 | `u32` | Reserved (`0`) |
| 32 | `48 * vertex_count` | `Vertex[vertex_count]` | Interleaved vertex buffer |
| `32 + 48 * vertex_count` | `4 * index_count` | `u32[index_count]` | Triangle list indices (CCW in RH space) |

Each 48-byte `Vertex` record matches `W3DStandardVertex`:

- `position`: `f32[3]` (12 bytes, RH +Y up, -Z forward)
- `normal`: `f32[3]` (12 bytes)
- `uv`: `f32[2]` (8 bytes, top-left origin: `v=0` top, `v=1` bottom)
- `color`: `f32[4]` (16 bytes, linear RGBA)

For Unity (LH +Y up, +Z forward, CW front faces, bottom-left UV):
- Negate Z on `position.z` and `normal.z`
- Flip V (`uv.y = 1.0 - uv.y`)
- Swap triangle indices `(i1, i2)` in each `(i0, i1, i2)` triplet to convert CCW -> CW.

## Kind 2: Texture RGBA8 (`payload_kind = 2`)

Follows the 16-byte header:

| Offset | Size | Type | Description |
|---|---:|---|---|
| 16 | 4 | `u32` | `width` |
| 20 | 4 | `u32` | `height` |
| 24 | 4 | `u32` | `flags` (`bit 0`: `srgb = 1`, `0 = linear`) |
| 28 | 4 | `u32` | `byte_count` (`width * height * 4`) |
| 32 | `byte_count` | `u8[byte_count]` | Row-major RGBA8 pixels, top row first |

For Unity (`Texture2D.LoadRawTextureData` expects bottom row first): reverse row order at scene load time (outside timed windows).

## Kind 3: Instances (`payload_kind = 3`)

Follows the 16-byte header:

| Offset | Size | Type | Description |
|---|---:|---|---|
| 16 | 4 | `u32` | `instance_count` |
| 20 | 4 | `u32` | `record_stride` (`80` bytes) |
| 24 | 8 | `u64` | Reserved (`0`) |
| 32 | `80 * instance_count` | `Instance[instance_count]` | Instance records |

Each 80-byte `Instance` record matches `W3DInstance`:

- `transform`: `f32[16]` (64 bytes, column-major world/node-local transform matrix in RH space)
- `tint`: `f32[4]` (16 bytes, linear RGBA multiplier)

For Unity, convert each column-major RH matrix `M_rh` via `S * M_rh * S` where `S = diag(1, 1, -1, 1)`.
