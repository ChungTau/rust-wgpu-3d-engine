"""Capture binding and linear-light validation for the opt-in U03 geometry protocol."""

from array import array
from functools import lru_cache
import hashlib
import json
import math
import re
import struct
import zlib

from evidence import image_compare, require

PROTOCOL = "geometry-v2"
MANIFEST_SHA = "04a052f5a2b5746bd85672803673e690c25eaf4108b97df826460aa7bdbdde8c"
REPLAY_SHA = "8a248f21e183294a6df10ab7ded0603f98921906a31d80463c0924f8aa85d66e"
ROLES = ("viewport", "black", "white", "restored")
CHECKPOINTS = tuple(f"CP{index:02d}" for index in range(1, 13))
SHA256 = re.compile(r"[0-9a-f]{64}")
COMPARE = "native_viewport_geometry_v2"
TIMING = "unavailable_without_matched_instruments_traces"
SSIM = 0.99
TILE_SSIM = 0.95
MAX_DELTA = 0.05
QUANTIZATION_CODES = 1.5
SKY_BLOCK = 8
np = image_compare.np


def strict_json(path):
    def object_from_pairs(pairs):
        out = dict(pairs)
        require(len(out) == len(pairs), f"{path.name}: duplicate JSON key")
        return out

    def finite_float(value):
        result = float(value)
        require(math.isfinite(result), f"{path.name}: non-finite JSON number")
        return result

    def invalid_constant(value):
        raise ValueError(f"{path.name}: invalid JSON constant {value}")

    require(path.stat().st_size <= 32 * 1024**2, f"{path.name}: excessive JSON")
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=object_from_pairs,
                        parse_float=finite_float, parse_constant=invalid_constant)
    require(isinstance(result, dict), f"{path.name}: expected a JSON object")
    return result


def checked_path(root, *parts, directory=False):
    """Require exact local names even on a case-insensitive filesystem."""
    require(root.is_dir() and not root.is_symlink(), "Invalid evidence root")
    path = root
    for index, part in enumerate(parts):
        require(part not in ("", ".", "..") and "/" not in part and "\\" not in part,
                "Invalid evidence path component")
        require(any(item.name == part for item in path.iterdir()), f"Missing evidence {'/'.join(parts)}")
        path = path / part
        require(not path.is_symlink(), f"Symlink in evidence {'/'.join(parts)}")
        if directory or index + 1 < len(parts):
            require(path.is_dir(), f"Expected evidence directory {'/'.join(parts)}")
        else:
            require(path.is_file() and path.stat().st_nlink == 1,
                    f"Expected independent regular file {'/'.join(parts)}")
    return path


def require_workload(pack, profile):
    entry, manifest = pack
    config = manifest["render_config"]
    addon = manifest["unreal_ios"]
    require((profile, entry["scene"], entry["density"], addon.get("pixel_protocol"),
             config["reference_width_px"], config["reference_height_px"],
             entry["manifest_sha256"], entry["replay_sha256"])
            == ("forward", "U03", "1x", "ios4_1208x2624_v1", 1208, 2624, MANIFEST_SHA, REPLAY_SHA)
            and tuple(row["id"] for row in manifest["checkpoints"]) == CHECKPOINTS
            and config["clear_color"] == [0.045, 0.05, 0.065, 1.0]
            and addon["msaa_by_profile"]["forward"] == 4
            and addon["minimum_checkpoint_foreground"] == 0.02,
            "Geometry v2 requires the pinned U03/1x aligned Forward 4x fixture")


def frame_rows(mask, engine, checkpoint, size, clear, previous=0, viewport=None):
    require(isinstance(mask, dict) and mask.get("protocol") == PROTOCOL
            and mask.get("checkpoint") == checkpoint, f"{engine} {checkpoint}: missing geometry-v2 report")
    rows = mask.get("frames")
    require(isinstance(rows, list) and len(rows) == len(ROLES),
            f"{engine} {checkpoint}: expected four geometry frames")
    for role, row, rgb in zip(ROLES, rows, (clear, (0, 0, 0), (1, 1, 1), clear), strict=True):
        if engine == "rust":
            suffix = "" if role == "viewport" else f"_{role}"
            basename = f"U03_1x_{checkpoint}{suffix}.png"
        else:
            basename = f"{role}.png"
        require(isinstance(row, dict) and row.get("role") == role and row.get("file") == basename
                and isinstance(row.get("sha256"), str) and SHA256.fullmatch(row["sha256"])
                and type(row.get("width")) is int and type(row.get("height")) is int
                and [row["width"], row["height"]] == size
                and type(row.get("frame_index")) is int and row["frame_index"] > previous
                and row.get("applied") is True,
                f"{engine} {checkpoint}: invalid {role} frame evidence")
        observed = row.get("clear_rgb")
        require(isinstance(observed, list) and len(observed) == 3
                and all(type(actual) in (int, float) and 0 <= actual <= 1
                        and abs(actual - expected) <= (1e-6 if role in ("viewport", "restored") else 0)
                        for actual, expected in zip(observed, rgb, strict=True)),
                f"{engine} {checkpoint}: incorrect {role} clear color")
        previous = row["frame_index"]
    if viewport is not None:
        first = rows[0]
        require(all(type(viewport[field]) is type(first[field]) and viewport[field] == first[field]
                    for field in ("file", "sha256", "width", "height"))
                and type(viewport["encoded_frame_index"]) is int
                and first["frame_index"] == viewport["encoded_frame_index"],
                f"{engine} {checkpoint}: geometry viewport differs from checkpoint row")
    return rows


def _filtered_png(path, size):
    """Validate the container and inflate with a bound derived from native dimensions."""
    raw = path.read_bytes()
    require(32 < len(raw) < 32 * 1024**2 and raw.startswith(image_compare.PNG_SIG),
            f"{path.name}: invalid PNG size or signature")
    width, height = size
    bpp = 0
    offset = 8
    compressed = bytearray()
    idat_finished = False
    while offset + 12 <= len(raw):
        length, kind = struct.unpack_from(">I4s", raw, offset)
        data_at = offset + 8
        end = data_at + length
        require(end + 4 <= len(raw), f"{path.name}: truncated PNG chunk")
        chunk = memoryview(raw)[offset + 4:end]
        require(zlib.crc32(chunk) == struct.unpack_from(">I", raw, end)[0],
                f"{path.name}: incorrect PNG CRC")
        if kind == b"IHDR":
            require(offset == 8 and length == 13, f"{path.name}: invalid PNG IHDR")
            w, h, depth, color, comp, filt, interlace = struct.unpack_from(">IIBBBBB", raw, data_at)
            require((w, h, depth, comp, filt, interlace) == (width, height, 8, 0, 0, 0)
                    and color in (2, 6), f"{path.name}: unsupported native PNG")
            bpp = 3 if color == 2 else 4
        else:
            require(bpp != 0, f"{path.name}: missing initial PNG IHDR")
            if kind == b"IDAT":
                require(not idat_finished, f"{path.name}: non-consecutive PNG IDAT")
                compressed.extend(chunk[4:])
            elif kind == b"IEND":
                require(length == 0 and end + 4 == len(raw) and compressed,
                        f"{path.name}: missing PNG image data or trailing bytes")
                expected = height * (width * bpp + 1)
                decoder = zlib.decompressobj()
                try:
                    decoded = decoder.decompress(compressed, expected + 1)
                except zlib.error as error:
                    raise ValueError(f"{path.name}: invalid PNG IDAT") from error
                require(len(decoded) == expected and decoder.eof and not decoder.unused_data
                        and not decoder.unconsumed_tail, f"{path.name}: invalid PNG IDAT length")
                return decoded, bpp
            else:
                # Ancillary chunks are covered by the file hash and CRC. Pixels
                # must be opaque, so reject a separate transparency key.
                require((kind[0] & 0x20 or kind == b"PLTE") and kind != b"tRNS"
                        and all(65 <= value <= 90 or 97 <= value <= 122 for value in kind)
                        and not (kind[2] & 0x20), f"{path.name}: unsupported PNG chunk")
                idat_finished = bool(compressed) or idat_finished
        offset = end + 4
    raise ValueError(f"{path.name}: missing PNG IEND")


def _unfilter(src, previous, bpp, method):
    if method == 0:
        return src
    if method == 1 and np is not None:
        pixels = np.frombuffer(src, dtype=np.uint8).reshape(-1, bpp)
        return np.cumsum(pixels, axis=0, dtype=np.uint8).tobytes()
    if method == 2:
        if np is not None:
            return (np.frombuffer(src, dtype=np.uint8) + np.frombuffer(previous, dtype=np.uint8)).tobytes()
        return bytes((a + b) & 255 for a, b in zip(src, previous, strict=True))
    recon = bytearray(len(src))
    if method == 1:
        recon[:bpp] = src[:bpp]
        for index in range(bpp, len(src)):
            recon[index] = (src[index] + recon[index - bpp]) & 255
    elif method == 3:
        for index, up in enumerate(previous):
            left = recon[index - bpp] if index >= bpp else 0
            recon[index] = (src[index] + ((left + up) >> 1)) & 255
    elif method == 4:
        paeth = image_compare._paeth
        recon[:bpp] = ((a + b) & 255 for a, b in zip(src[:bpp], previous[:bpp], strict=True))
        for index in range(bpp, len(src)):
            recon[index] = (src[index] + paeth(recon[index - bpp], previous[index],
                                              previous[index - bpp])) & 255
    else:
        raise ValueError("Unsupported PNG scanline filter")
    return bytes(recon)


def decode_rgb(path, size):
    width, height = size
    raw, bpp = _filtered_png(path, size)
    stride = width * bpp
    previous = bytes(stride)
    rgb = bytearray(width * height * 3)
    for y in range(height):
        offset = y * (stride + 1)
        previous = _unfilter(raw[offset + 1:offset + 1 + stride], previous, bpp, raw[offset])
        start = y * width * 3
        end = start + width * 3
        if bpp == 3:
            rgb[start:end] = previous
        else:
            require(previous[3::4].count(255) == width, f"{path.name}: non-opaque PNG alpha")
            for channel in range(3):
                rgb[start + channel:end:3] = previous[channel::4]
    return rgb


def linear(code):
    s = code / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


LINEAR = tuple(linear(code) for code in range(256))
LOW = tuple(linear(max(0, code - QUANTIZATION_CODES)) for code in range(256))
HIGH = tuple(linear(min(255, code + QUANTIZATION_CODES)) for code in range(256))


class PhysicalMismatch(ValueError):
    def __init__(self, reason, **diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


def _issue(issues, name, count, coordinates):
    issue = issues.setdefault(name, {"pixels": 0, "first_xy": []})
    issue["pixels"] += count
    issue["first_xy"].extend(coordinates[:8 - len(issue["first_xy"])])


def _require_physics(issues):
    if issues:
        raise PhysicalMismatch("Geometry controls violate the linear-light model",
                               restore_matched=True, physical_mismatches=issues)


@lru_cache(maxsize=8192)
def _pixel_model(v, b, w, clear):
    low, high = 0.0, 1.0
    decreasing, viewport_mismatch = False, False
    for vcode, bcode, wcode, color in zip(v, b, w, clear, strict=True):
        decreasing |= wcode < bcode
        low = max(low, LOW[wcode] - HIGH[bcode])
        high = min(high, HIGH[wcode] - LOW[bcode])
        viewport_mismatch |= (LOW[vcode] > (1 - color) * HIGH[bcode] + color * HIGH[wcode]
                              or HIGH[vcode] < (1 - color) * LOW[bcode] + color * LOW[wcode])
    coverage = 1 - sum(LINEAR[white] - LINEAR[black] for black, white in zip(b, w, strict=True)) / 3
    return coverage, (decreasing, low > high, viewport_mismatch)


PHYSICAL_CHECKS = ("white_decreased", "inconsistent_channel_transmission", "viewport_not_linear_interpolation")


def _numpy_rows(viewport, black, white, size, clear, calibrate):
    width, height = size
    v, b, w = (np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3)
               for buffer in (viewport, black, white))
    low, high, srgb = (np.array(values) for values in (LOW, HIGH, LINEAR))
    clear = np.array(clear)
    block = SKY_BLOCK
    foreground = False
    sky = False
    sums = []
    issues = {}
    for y in range(0, height, 32):
        vr, br, wr = v[y:y + 32], b[y:y + 32], w[y:y + 32]
        low_b, low_w = low[br], low[wr]
        high_b, high_w = high[br], high[wr]
        lower = np.maximum(np.max(low_w - high_b, axis=2), 0)
        upper = np.minimum(np.min(high_w - low_b, axis=2), 1)
        checks = (np.any(wr < br, axis=2), lower > upper,
                  np.any((low[vr] > (1 - clear) * high_b + clear * high_w)
                         | (high[vr] < (1 - clear) * low_b + clear * low_w), axis=2))
        for name, failed in zip(PHYSICAL_CHECKS, checks, strict=True):
            count = int(np.count_nonzero(failed))
            if count:
                locations = np.flatnonzero(failed)[:8]
                _issue(issues, name, count, [[int(i % width), y + int(i // width)] for i in locations])
        sums.append(float(np.sum(1 - np.mean(srgb[wr] - srgb[br], axis=2))))
        if calibrate:
            foreground |= bool(np.any(np.all((br == wr) & (br == vr), axis=2)))
            sky_pixels = np.all((br == 0) & (wr == 255) & (low[vr] <= clear) & (clear <= high[vr]), axis=2)
            block_h, block_w = len(vr) // block, width // block
            tiles = sky_pixels[:block_h * block, :block_w * block].reshape(block_h, block, block_w, block)
            sky |= bool(np.any(np.all(tiles, axis=(1, 3))))
    _require_physics(issues)
    return math.fsum(sums), sky, foreground


def _scalar_rows(viewport, black, white, size, clear, calibrate):
    width, height = size
    block = SKY_BLOCK
    sky_pixels = bytearray(width * height) if calibrate else None
    foreground = False
    coverage = array("d")
    issues = {}
    for pixel, offset in enumerate(range(0, len(viewport), 3)):
        v, b, w = (bytes(buf[offset:offset + 3]) for buf in (viewport, black, white))
        if v == b == w:
            coverage.append(1.0)
            foreground = True
        else:
            value, failures = _pixel_model(v, b, w, clear)
            coverage.append(value)
            for name, failed in zip(PHYSICAL_CHECKS, failures, strict=True):
                if failed:
                    _issue(issues, name, 1, [[pixel % width, pixel // width]])
        if sky_pixels is not None:
            sky_pixels[pixel] = (b == b"\0\0\0" and w == b"\xff\xff\xff"
                                 and all(LOW[value] <= color <= HIGH[value]
                                         for value, color in zip(v, clear, strict=True)))
    sky = sky_pixels is not None and any(
        all(sky_pixels[(y + dy) * width + x:(y + dy) * width + x + block].count(1) == block
            for dy in range(block))
        for y in range(0, height - block + 1, block) for x in range(0, width - block + 1, block)
    )
    _require_physics(issues)
    return math.fsum(coverage), sky, foreground


def require_restoration(viewport, restored, size):
    if viewport != restored:
        issues = {}
        width, _ = size
        for pixel, offset in enumerate(range(0, len(viewport), 3)):
            if viewport[offset:offset + 3] != restored[offset:offset + 3]:
                _issue(issues, "restored_rgb_changed", 1, [[pixel % width, pixel // width]])
        raise PhysicalMismatch("Restored viewport pixels differ from the original", restore_matched=False,
                               physical_mismatches=issues)


def measure(buffers, size, clear, *, calibrate=False, calibrated=False):
    viewport, black, white, restored = (buffers[role] for role in ROLES)
    require_restoration(viewport, restored, size)
    if black == white:
        if calibrate or not calibrated or viewport != black:
            raise PhysicalMismatch("Identical controls require a calibrated engine and four identical RGB readbacks",
                                   restore_matched=True, calibration="unavailable", identical_controls=True)
        return {"mean_coverage": 1.0, "restore_matched": True,
                "calibration": "established_at_CP01", "fully_occluded": True}
    if np is not None:
        total, sky, foreground = _numpy_rows(viewport, black, white, size, tuple(clear), calibrate)
    else:
        total, sky, foreground = _scalar_rows(viewport, black, white, size, tuple(clear), calibrate)
    if calibrate:
        if not (sky and foreground):
            raise PhysicalMismatch("CP01 lacks calibrated 8x8 sky response or static foreground",
                                   restore_matched=True, calibration="unavailable",
                                   pure_sky_block_found=sky, static_foreground_found=foreground)
    else:
        require(calibrated, "Geometry controls require a valid CP01 calibration")
    width, height = size
    return {"mean_coverage": total / (width * height), "restore_matched": True,
            "calibration": "independently_confirmed" if calibrate else "established_at_CP01",
            "fully_occluded": False}


def pixel_hash(rgb):
    return hashlib.sha256(rgb).hexdigest()


def decision(structure, rust, unreal, minimum):
    delta = abs(rust - unreal)
    checks = {"structure_pass": structure["status"] == "PASS",
              "rust_minimum_coverage_pass": rust >= minimum, "unreal_minimum_coverage_pass": unreal >= minimum,
              "maximum_coverage_delta_pass": delta <= MAX_DELTA}
    return {"status": "PASS" if all(checks.values()) else "FAIL", "coverage_delta": delta,
            "ssim": structure["ssim"], "min_tile_ssim": structure["min_tile_ssim"], **checks,
            "failed_checks": [key for key, passed in checks.items() if not passed]}
