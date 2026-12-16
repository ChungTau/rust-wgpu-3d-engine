"""PNG codec, structural similarity (SSIM), MAE, tile and coverage image comparison, and the
cross-engine visual-equivalence gate (`benchmark validate-images`).

numpy is optional. With numpy the comparison is vectorised; without it a pure-Python fallback
computes the same quantities but is very slow on full-resolution (1206x2622) screenshots, and the
two paths can differ in the last digits. The PNG decoder ignores colour profiles (iCCP, sRGB,
gAMA chunks) and does not check CRCs. "Luminance" is Rec.709 weights applied to the gamma-encoded
sRGB values (luma), not linear luminance. The background colour used for foreground coverage is
the suite's clear colour (59, 62, 72).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import zlib
from datetime import datetime, timezone
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import is_valid_record_baseline  # noqa: E402
import unity_variants  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgba(path: Path) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGB or RGBA non-interlaced PNG into top-down RGBA bytes."""
    raw = path.read_bytes()
    if raw[:8] != PNG_SIG:
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(f"Unsupported PNG format in {path}: depth={bit_depth}, interlace={interlace}")
            if color_type not in (2, 6):
                raise ValueError(f"Unsupported PNG color type {color_type} in {path}; expected RGB(2) or RGBA(6)")
        elif ctype == b"IDAT":
            idat.extend(chunk_data)
        elif ctype == b"IEND":
            break

    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    decomp = zlib.decompress(bytes(idat))
    expected_len = height * (stride + 1)
    if len(decomp) != expected_len:
        raise ValueError(f"Decompressed length {len(decomp)} != {expected_len}")

    out = bytearray(width * height * 4)
    prev_row = bytearray(stride)
    for y in range(height):
        row_start = y * (stride + 1)
        ftype = decomp[row_start]
        src = decomp[row_start + 1 : row_start + 1 + stride]
        recon = bytearray(stride)
        if ftype == 0:
            recon[:] = src
        elif ftype == 1:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (src[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                recon[i] = (src[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                recon[i] = (src[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                recon[i] = (src[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {ftype}")
        prev_row = recon
        out_row = y * width * 4
        if bpp == 4:
            out[out_row : out_row + width * 4] = recon
        else:
            for x in range(width):
                si = x * 3
                di = out_row + x * 4
                out[di] = recon[si]
                out[di + 1] = recon[si + 1]
                out[di + 2] = recon[si + 2]
                out[di + 3] = 255
    return width, height, bytes(out)


def encode_png_rgba(path: Path, width: int, height: int, rgba: bytes) -> None:
    """Encode top-down RGBA8 bytes to a PNG file using standard zlib compression."""
    if len(rgba) != width * height * 4:
        raise ValueError("RGBA buffer length mismatch")

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    stride = width * 4
    raw_rows = bytearray((stride + 1) * height)
    for y in range(height):
        raw_rows[y * (stride + 1)] = 0
        raw_rows[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgba[y * stride : (y + 1) * stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_SIG + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def _ssim_block(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n == 0:
        return 1.0
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = sum(a) / n
    mu_b = sum(b) / n
    var_a = sum((x - mu_a) ** 2 for x in a) / n
    var_b = sum((x - mu_b) ** 2 for x in b) / n
    cov = sum((x - mu_a) * (y - mu_b) for x, y in zip(a, b)) / n
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return num / den if den > 0.0 else 1.0


def compare_images(
    ref_path: Path,
    cand_path: Path,
    diff_out_path: Path | None = None,
    ssim_threshold: float = 0.99,
    min_tile_ssim: float = 0.95,
    max_coverage_delta: float = 0.05,
    bg_rgb: tuple[int, int, int] = (59, 62, 72),
) -> dict[str, Any]:
    """Compare two PNG screenshots using SSIM, MAE, regional 4x4 tile SSIM, and foreground coverage."""
    w1, h1, buf1 = decode_png_rgba(ref_path)
    w2, h2, buf2 = decode_png_rgba(cand_path)
    if (w1, h1) != (w2, h2):
        return {
            "status": "FAIL",
            "reason": f"dimension_mismatch: ref={w1}x{h1}, cand={w2}x{h2}",
            "ssim": None,
            "mae": None,
            "min_tile_ssim": None,
        }

    w, h = w1, h1
    if np is not None:
        arr1 = np.frombuffer(buf1, dtype=np.uint8).reshape((h, w, 4)).astype(np.float64)
        arr2 = np.frombuffer(buf2, dtype=np.uint8).reshape((h, w, 4)).astype(np.float64)
        diff_rgb = np.abs(arr1[:, :, :3] - arr2[:, :, :3])
        mae = float(np.mean(diff_rgb) / 255.0)
        max_abs_err = float(np.max(diff_rgb) / 255.0)
        lum1 = 0.2126 * arr1[:, :, 0] + 0.7152 * arr1[:, :, 1] + 0.0722 * arr1[:, :, 2]
        lum2 = 0.2126 * arr2[:, :, 0] + 0.7152 * arr2[:, :, 1] + 0.0722 * arr2[:, :, 2]

        bg = np.array(bg_rgb, dtype=np.float64)
        fg1 = float(np.mean(np.max(np.abs(arr1[:, :, :3] - bg), axis=2) > 12.0))
        fg2 = float(np.mean(np.max(np.abs(arr2[:, :, :3] - bg), axis=2) > 12.0))

        # 8x8 block SSIM
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        bh = max(1, h // 8)
        bw = max(1, w // 8)
        l1_blocks = lum1[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        l2_blocks = lum2[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        mu1 = np.mean(l1_blocks, axis=1)
        mu2 = np.mean(l2_blocks, axis=1)
        v1 = np.var(l1_blocks, axis=1)
        v2 = np.var(l2_blocks, axis=1)
        cov = np.mean((l1_blocks - mu1[:, None]) * (l2_blocks - mu2[:, None]), axis=1)
        ssim_blocks = ((2 * mu1 * mu2 + c1) * (2 * cov + c2)) / ((mu1**2 + mu2**2 + c1) * (v1 + v2 + c2))
        ssim = float(np.mean(ssim_blocks))

        # 4x4 regional tile SSIMs to prevent local defects hiding behind global mean
        tile_ssims: list[float] = []
        th = max(1, h // 4)
        tw = max(1, w // 4)
        for ty in range(4):
            for tx in range(4):
                t1 = lum1[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw].ravel()
                t2 = lum2[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw].ravel()
                m1 = float(np.mean(t1))
                m2 = float(np.mean(t2))
                vv1 = float(np.var(t1))
                vv2 = float(np.var(t2))
                cc = float(np.mean((t1 - m1) * (t2 - m2)))
                tile_ssims.append(((2 * m1 * m2 + c1) * (2 * cc + c2)) / ((m1**2 + m2**2 + c1) * (vv1 + vv2 + c2)))

        if diff_out_path is not None:
            amp = np.clip(diff_rgb * 4.0, 0, 255).astype(np.uint8)
            alpha = np.full((h, w, 1), 255, dtype=np.uint8)
            rgba_diff = np.concatenate([amp, alpha], axis=2).tobytes()
            encode_png_rgba(diff_out_path, w, h, rgba_diff)
    else:  # pragma: no cover
        total_err = 0.0
        max_abs_err = 0.0
        lum1_flat = [0.0] * (w * h)
        lum2_flat = [0.0] * (w * h)
        fg1_cnt = fg2_cnt = 0
        diff_buf = bytearray(w * h * 4)
        for i in range(w * h):
            o = i * 4
            r1, g1, b1 = buf1[o], buf1[o + 1], buf1[o + 2]
            r2, g2, b2 = buf2[o], buf2[o + 1], buf2[o + 2]
            dr, dg, db = abs(r1 - r2), abs(g1 - g2), abs(b1 - b2)
            total_err += (dr + dg + db)
            max_abs_err = max(max_abs_err, max(dr, dg, db) / 255.0)
            lum1_flat[i] = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1
            lum2_flat[i] = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2
            if max(abs(r1 - bg_rgb[0]), abs(g1 - bg_rgb[1]), abs(b1 - bg_rgb[2])) > 12:
                fg1_cnt += 1
            if max(abs(r2 - bg_rgb[0]), abs(g2 - bg_rgb[1]), abs(b2 - bg_rgb[2])) > 12:
                fg2_cnt += 1
            diff_buf[o] = min(255, dr * 4)
            diff_buf[o + 1] = min(255, dg * 4)
            diff_buf[o + 2] = min(255, db * 4)
            diff_buf[o + 3] = 255
        mae = total_err / (w * h * 3.0 * 255.0)
        fg1 = fg1_cnt / (w * h)
        fg2 = fg2_cnt / (w * h)
        block_scores = []
        for by in range(0, h - 7, 8):
            for bx in range(0, w - 7, 8):
                a_blk = [lum1_flat[(by + dy) * w + (bx + dx)] for dy in range(8) for dx in range(8)]
                b_blk = [lum2_flat[(by + dy) * w + (bx + dx)] for dy in range(8) for dx in range(8)]
                block_scores.append(_ssim_block(a_blk, b_blk))
        ssim = sum(block_scores) / max(1, len(block_scores))
        tile_ssims = []
        th, tw = max(1, h // 4), max(1, w // 4)
        for ty in range(4):
            for tx in range(4):
                a_t = [lum1_flat[y * w + x] for y in range(ty * th, (ty + 1) * th) for x in range(tx * tw, (tx + 1) * tw)]
                b_t = [lum2_flat[y * w + x] for y in range(ty * th, (ty + 1) * th) for x in range(tx * tw, (tx + 1) * tw)]
                tile_ssims.append(_ssim_block(a_t, b_t))
        if diff_out_path is not None:
            encode_png_rgba(diff_out_path, w, h, bytes(diff_buf))

    worst_tile = min(tile_ssims) if tile_ssims else ssim
    cov_delta = abs(fg1 - fg2)
    passed = (ssim >= ssim_threshold) and (worst_tile >= min_tile_ssim) and (cov_delta <= max_coverage_delta)
    reasons = []
    if ssim < ssim_threshold:
        reasons.append(f"ssim {ssim:.4f} < {ssim_threshold}")
    if worst_tile < min_tile_ssim:
        reasons.append(f"min_tile_ssim {worst_tile:.4f} < {min_tile_ssim}")
    if cov_delta > max_coverage_delta:
        reasons.append(f"coverage_delta {cov_delta:.4f} > {max_coverage_delta}")

    return {
        "status": "PASS" if passed else "FAIL",
        "reason": "; ".join(reasons) if reasons else "equivalent",
        "width": w,
        "height": h,
        "ssim": round(ssim, 6),
        "min_tile_ssim": round(worst_tile, 6),
        "mae": round(mae, 6),
        "max_abs_error": round(max_abs_err, 6),
        "ref_foreground_ratio": round(fg1, 6),
        "cand_foreground_ratio": round(fg2, 6),
        "coverage_delta": round(cov_delta, 6),
        "diff_image": str(diff_out_path) if diff_out_path else None,
    }


# ---------------------------------------------------------------------------------------------
# Visual-equivalence gate: one schema, one producer (`validate_images`), one reader
# (`load_visual_gate`). Every consumer (compare, report) goes through `load_visual_gate`.

EQUIVALENCE_SCHEMA = "w3d-unity-ios/visual-equivalence"
# 3.0.0 binds the gate to the builds and scene bytes it was made from (`provenance`, each scene's
# `scene_manifest_hash`). 3.1.0 also binds the Rust screenshots to the app that captured them
# (`provenance.rust_capture`, `rust_build.app_fingerprint`): the Release app the build made and the
# runs measure. 2.x and 3.0.x files are rejected (re-capture and re-run validate-images). 3.2.0
# records how each engine's screenshots were taken (`provenance.rust_capture.method_kind`,
# `provenance.unity_capture`): a gate whose two capture methods differ in kind (the app's own
# back buffer vs a screenshot of the screen) is not evidence. 3.1.x files are read with the kinds
# derived from their methods (their UI-test screenshots are `screen`, so they no longer bind).
EQUIVALENCE_SCHEMA_VERSION = "3.2.0"
# Rust checkpoint captures must come from the measured configuration.
CAPTURE_CONFIGURATION = "Release"
GATE_PASS = "PASS"
# Statuses of a scene's gate as `load_visual_gate` reports it. Only PASS lets a comparison pass.
GATE_STATUSES = {"PASS", "FAIL", "MISSING", "UNREADABLE", "SCHEMA_ERROR", "MISMATCH", "NOT_DEFINED"}

_CHECKPOINT_RE = re.compile(r"^(?P<scene>S\d\d)_(?P<density>[A-Za-z0-9]+)_CP(?P<cp>\d\d)(?:_.*)?\.png$")


def equivalence_file_name(rust_baseline: str) -> str:
    """The gate file of one Rust baseline, in `<out>/comparisons/`."""
    return f"visual-equivalence-{rust_baseline.lower()}.json"


def checkpoint_key(file_name: str) -> tuple[str, str, int] | None:
    """(scene, density, checkpoint number) of a checkpoint screenshot name such as
    `S09_1x_CP03.png` or an xcresult attachment name `S09_1x_CP03_0_<uuid>.png`."""
    m = _CHECKPOINT_RE.match(file_name)
    if not m:
        return None
    return m.group("scene"), m.group("density"), int(m.group("cp"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return str(path.resolve().relative_to(root.resolve()))
        except ValueError:
            pass
    return path.name


# ---------------------------------------------------------------------------------------------
# Build binding. A gate is evidence only for the builds and scene bytes whose screenshots it
# compared: `validate_images` records their identities, `gate_binding_problems` checks every run
# of a comparison against them.

VERIFIED_XCFRAMEWORK = ("built", "stamp-verified")
UNKNOWN = "unknown"


def rust_build_identity(build: dict[str, Any] | None) -> dict[str, Any]:
    """Identity of a Rust build from a run's `build` block (`deploy_ios.rust_build_info`): full
    SHA, XCFramework profile, engine dirtiness and whether the XCFramework is tied to the SHA. A
    dirty engine tree or an unverified XCFramework is not identified by its SHA, so the identity
    then also names the build itself (`build_instance` = its build time)."""
    b = build or {}
    sha = str(b.get("git_sha") or UNKNOWN)
    dirty = b.get("git_dirty")
    verified = b.get("xcframework_provenance") in VERIFIED_XCFRAMEWORK
    exact = dirty is False and verified
    fingerprint = str(b.get("app_fingerprint") or UNKNOWN)
    return {
        "git_sha": sha if re.fullmatch(r"[0-9a-f]{40}", sha) else UNKNOWN,
        "xcframework_profile": str(b.get("xcframework_profile") or UNKNOWN),
        "engine_dirty": dirty if isinstance(dirty, bool) else UNKNOWN,
        "xcframework_verified": verified,
        "build_instance": None if exact else str(b.get("built_utc") or UNKNOWN),
        # The Release app itself (`build_rust_ios.app_fingerprint`): the same source can build to
        # different apps (another configuration, the UI-test build), which the SHA cannot tell.
        "app_fingerprint": fingerprint if re.fullmatch(r"[0-9a-f]{64}", fingerprint) else UNKNOWN,
    }


# How checkpoint screenshots are taken, by kind. Only screenshots of the same kind are compared:
# a screenshot of the screen also shows what the system draws over the app (status bar, home
# indicator, edge tabs, picture-in-picture), the app's own back buffer never does.
CAPTURE_KIND_IN_APP = "in_app_back_buffer"
CAPTURE_KIND_SCREEN = "screen"
# Rust: the app reads back the drawable the engine rendered the checkpoint frame into
# (`benchmark capture-checkpoints`, default), or the UI tests' XCUIScreen screenshot (fallback,
# `--method xcuitest`). Unity: the app's `ReadPixels` of its back buffer at the end of the frame.
RUST_CAPTURE_IN_APP = "in-app-drawable-readback"
RUST_CAPTURE_XCUITEST = "xcuitest-test-without-building"
UNITY_CAPTURE_READPIXELS = "unity-readpixels-back-buffer"
CAPTURE_METHOD_KINDS = {
    RUST_CAPTURE_IN_APP: CAPTURE_KIND_IN_APP,
    RUST_CAPTURE_XCUITEST: CAPTURE_KIND_SCREEN,
    UNITY_CAPTURE_READPIXELS: CAPTURE_KIND_IN_APP,
}


def capture_method_kind(method: Any) -> str:
    """`in_app_back_buffer`, `screen` or `unknown` for a capture method name."""
    return CAPTURE_METHOD_KINDS.get(str(method), UNKNOWN)


def rust_capture_identity(capture: dict[str, Any] | None) -> dict[str, Any]:
    """Identity of the app that captured the Rust checkpoint screenshots, from the capture record
    `benchmark capture-checkpoints` writes next to them (`capture.json`): how it captured (method
    and its kind), the build configuration and the fingerprint of the app under test. Unknown
    values bind nothing."""
    c = capture or {}
    fingerprint = str(c.get("app_fingerprint") or UNKNOWN)
    method = str(c.get("method") or UNKNOWN)
    return {
        "method": method,
        "method_kind": capture_method_kind(method),
        "configuration": str(c.get("configuration") or UNKNOWN),
        "app_fingerprint": fingerprint if re.fullmatch(r"[0-9a-f]{64}", fingerprint) else UNKNOWN,
    }


def unity_capture_identity(method: str = UNITY_CAPTURE_READPIXELS) -> dict[str, Any]:
    """How the Unity checkpoint screenshots were taken: the app's `--mode checkpoints`, which
    reads its back buffer (`ReadPixels`) at the end of the third frame of each pose."""
    return {"method": method, "method_kind": capture_method_kind(method)}


def capture_kind_problems(rust_capture: dict[str, Any] | None, unity_capture: dict[str, Any] | None) -> list[str]:
    """Why the two engines' screenshots were not taken the same way; empty if they were (both
    in-app back buffers, or both screen captures)."""
    rust_kind = (rust_capture or {}).get("method_kind") or capture_method_kind((rust_capture or {}).get("method"))
    unity_kind = (unity_capture or unity_capture_identity()).get("method_kind") or UNKNOWN
    if UNKNOWN in (rust_kind, unity_kind):
        return [f"the capture method is unknown (Rust {rust_kind}, Unity {unity_kind}); capture with `benchmark capture-checkpoints`"]
    if rust_kind != unity_kind:
        return [
            f"the capture methods differ in kind: Rust {(rust_capture or {}).get('method')} ({rust_kind}), "
            f"Unity {(unity_capture or unity_capture_identity()).get('method')} ({unity_kind}); a screen capture also shows system overlays. "
            "Re-capture with `benchmark capture-checkpoints` (in-app, the default)"
        ]
    return []


def unity_build_identity(run_or_info: dict[str, Any] | None) -> dict[str, Any]:
    """Identity of a Unity build from a run record (or `deploy_ios.unity_build_info`): engine
    version, build configuration and the fingerprint of the built app (`build.build_id`)."""
    r = run_or_info or {}
    return {
        "engine_version": str(r.get("engine_version") or UNKNOWN),
        "build_configuration": str(r.get("build_configuration") or UNKNOWN),
        "build_id": str((r.get("build") or {}).get("build_id") or UNKNOWN),
    }


def _unidentified(identity: dict[str, Any]) -> list[str]:
    return sorted(k for k, v in identity.items() if v == UNKNOWN)


def _describe(identity: dict[str, Any]) -> str:
    parts = []
    for k, v in identity.items():
        if v is None:
            continue
        text = str(v)
        parts.append(f"{k}={text[:12] if len(text) >= 40 else text}")
    return ", ".join(parts)


def scene_manifest_hash(manifests_dir: Path, scene: str, density: str) -> str:
    """`asset_hashes.manifest_content_sha256` of a generated scene, as the runs record it."""
    try:
        manifest = json.loads((manifests_dir / f"{scene}_{density}" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return UNKNOWN
    return str((manifest.get("asset_hashes") or {}).get("manifest_content_sha256") or UNKNOWN)


def gate_binding_problems(
    gate: dict[str, Any] | None,
    rust_runs: list[dict[str, Any]],
    unity_runs: list[dict[str, Any]],
) -> list[str]:
    """Why a PASS (or NOT_DEFINED-by-density) gate is not evidence for these runs; empty if it is.

    Every Rust run must be the gate's Rust build (`rust_build_identity`), every Unity run its Unity
    build (`unity_build_identity`), and every run of the gated density its scene manifest hash. A
    gate whose own identities are unknown binds nothing and is rejected. Gates of other statuses
    already make the comparison INVALID and are not checked here.
    """
    status = (gate or {}).get("status")
    if status not in {GATE_PASS, "NOT_DEFINED"}:
        return []
    binding = (gate or {}).get("binding")
    if binding is None:
        # NOT_DEFINED for a scene without a gate has nothing to bind; a PASS must be bound.
        return [] if status == "NOT_DEFINED" else ["the gate records no build binding; re-run `benchmark validate-images`"]
    problems: list[str] = []
    if status == GATE_PASS:
        problems.extend(capture_binding_problems(binding))
    # Unity: each run against the gate's build of its renderer variant (a gate records every
    # variant's app, `unity_builds`; an older one only `unity_build`, the Forward app's).
    unity_builds = binding.get("unity_builds")
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for r in unity_runs:
        by_variant.setdefault(unity_variants.run_variant(r) or unity_variants.FORWARD, []).append(r)
    unity_checks = (
        [(f"Unity {v}", (unity_builds or {}).get(v), runs, unity_build_identity) for v, runs in sorted(by_variant.items())]
        if isinstance(unity_builds, dict)
        else [("Unity", binding.get("unity_build"), unity_runs, unity_build_identity)]
    )
    for label, expected, runs, identity_of in [
        ("Rust", binding.get("rust_build"), rust_runs, lambda r: rust_build_identity(r.get("build"))),
        *unity_checks,
    ]:
        if not isinstance(expected, dict):
            problems.append(f"the gate records no {label} build")
            continue
        unknown = _unidentified(expected)
        if unknown:
            problems.append(f"the gate's {label} build is not identified ({', '.join(unknown)} unknown)")
            continue
        others = {_describe(identity_of(r)) for r in runs if identity_of(r) != expected}
        if others:
            problems.append(
                f"{label} runs are not the build the gate's screenshots came from (gate: {_describe(expected)}; runs: {'; '.join(sorted(others))})"
            )
    expected_hash = binding.get("scene_manifest_hash")
    density = binding.get("density")
    if not expected_hash or expected_hash == UNKNOWN:
        problems.append("the gate records no scene manifest hash")
    else:
        bad = sorted(
            {str(r.get("scene_manifest_hash"))[:12] for r in rust_runs + unity_runs if r.get("scene_density") == density and r.get("scene_manifest_hash") != expected_hash}
        )
        if bad:
            problems.append(f"scene manifest hash of runs ({', '.join(bad)}) is not the gate's ({str(expected_hash)[:12]})")
    return problems


def capture_binding_problems(binding: dict[str, Any]) -> list[str]:
    """Why the gate's Rust screenshots are not evidence for its Rust build; empty if they are: the
    app that captured them must be identified, be a Release build and be the build's app, and the
    two engines' screenshots must have been taken the same way (`capture_kind_problems`; a gate
    without `unity_capture`, schema 3.1, had Unity's in-app back buffer)."""
    capture = binding.get("rust_capture")
    if not isinstance(capture, dict):
        return ["the gate does not record which app captured the Rust screenshots; capture them with `benchmark capture-checkpoints`"]
    if capture.get("app_fingerprint", UNKNOWN) == UNKNOWN:
        return ["the app that captured the Rust screenshots is not identified; capture them with `benchmark capture-checkpoints`"]
    problems: list[str] = list(capture_kind_problems(capture, binding.get("unity_capture")))
    if capture.get("configuration") != CAPTURE_CONFIGURATION:
        problems.append(f"the Rust screenshots were captured by a {capture.get('configuration')} app, not {CAPTURE_CONFIGURATION}")
    build_fp = (binding.get("rust_build") or {}).get("app_fingerprint", UNKNOWN)
    if build_fp != UNKNOWN and capture["app_fingerprint"] != build_fp:
        problems.append(
            f"the Rust screenshots were captured by app {str(capture['app_fingerprint'])[:12]}, not the gated build's app {str(build_fp)[:12]}"
        )
    return problems


def validate_images(
    rust_dir: Path,
    unity_dir: Path,
    gate_spec: dict[str, Any],
    rust_baseline: str,
    diffs_dir: Path | None = None,
    path_root: Path | None = None,
    rust_build: dict[str, Any] | None = None,
    unity_build: dict[str, Any] | None = None,
    manifest_hashes: dict[str, str] | None = None,
    rust_capture: dict[str, Any] | None = None,
    unity_capture: dict[str, Any] | None = None,
    unity_builds: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pair Rust and Unity checkpoint screenshots by (scene, density, checkpoint) and compare them.

    `gate_spec` is `visual_equivalence` of `shared/manifests/suite-spec.json`. Unity (U0) is the
    reference image, Rust the candidate. A scene passes only if every expected checkpoint exists in
    both directories and every pair passes; the document passes only if every scene does.

    `rust_build` / `unity_build` are the identities (`rust_build_identity`, `unity_build_identity`)
    of the builds that took the screenshots, `manifest_hashes` the scene manifest hash per gated
    scene. They are recorded so that the gate can only unlock comparisons of runs of those builds
    and scenes; a missing one is recorded as unknown, which binds nothing. `rust_capture`
    (`rust_capture_identity`) names the app that captured the Rust screenshots; it must be the
    Rust build's own Release app (`capture_binding_problems`). `unity_builds` are the identities
    of every Unity renderer variant's app (suite spec `unity_renderer`); each scene's Unity
    screenshots come from the app of its variant (`unity_renderer_variant` of the scene entry).
    """
    unity_builds = dict(unity_builds or {})
    if unity_build is not None:
        unity_builds.setdefault(unity_variants.FORWARD, unity_build)
    thresholds = {
        "min_ssim": float(gate_spec["min_ssim"]),
        "min_tile_ssim": float(gate_spec["min_tile_ssim"]),
        "max_coverage_delta": float(gate_spec["max_coverage_delta"]),
    }
    scenes_out: dict[str, Any] = {}
    for scene, spec in sorted(gate_spec["scenes"].items()):
        density = str(spec["density"])
        expected = int(spec["checkpoints"])
        pairs: list[dict[str, Any]] = []
        missing: list[str] = []
        for cp in range(1, expected + 1):
            name = f"{scene}_{density}_CP{cp:02d}.png"
            rust_png = rust_dir / name
            unity_png = unity_dir / name
            absent = [label for label, path in (("rust", rust_png), ("unity", unity_png)) if not path.is_file()]
            if absent:
                missing.append(f"{name} ({', '.join(absent)})")
                continue
            diff = (diffs_dir / f"{scene}_{density}_CP{cp:02d}_diff.png") if diffs_dir is not None else None
            try:
                res = compare_images(
                    unity_png,
                    rust_png,
                    diff_out_path=diff,
                    ssim_threshold=thresholds["min_ssim"],
                    min_tile_ssim=thresholds["min_tile_ssim"],
                    max_coverage_delta=thresholds["max_coverage_delta"],
                )
            except (OSError, ValueError, zlib.error) as exc:
                res = {"status": "FAIL", "reason": f"unreadable image: {exc}"}
            res["checkpoint"] = cp
            res["file"] = name
            res["reference"] = {"engine": "unity", "path": _rel(unity_png, path_root), "sha256": _sha256(unity_png)}
            res["candidate"] = {"engine": "rust", "path": _rel(rust_png, path_root), "sha256": _sha256(rust_png)}
            if diff is not None:
                res["diff_image"] = _rel(diff, path_root)
            pairs.append(res)
        failed = [p["file"] for p in pairs if p.get("status") != GATE_PASS]
        ssims = [p["ssim"] for p in pairs if p.get("ssim") is not None]
        tiles = [p["min_tile_ssim"] for p in pairs if p.get("min_tile_ssim") is not None]
        maes = [p["mae"] for p in pairs if p.get("mae") is not None]
        covs = [p["coverage_delta"] for p in pairs if p.get("coverage_delta") is not None]
        status = GATE_PASS if (not missing and not failed and len(pairs) == expected) else "FAIL"
        reasons = []
        if missing:
            reasons.append(f"{len(missing)} of {expected} checkpoints missing")
        if failed:
            reasons.append(f"{len(failed)} of {len(pairs)} pairs fail")
        scenes_out[scene] = {
            "status": status,
            "reason": "; ".join(reasons) if reasons else "equivalent",
            "density": density,
            "scene_manifest_hash": str((manifest_hashes or {}).get(scene) or UNKNOWN),
            "unity_renderer_variant": unity_variants.required_variant(scene, density),
            "expected_checkpoints": expected,
            "count": len(pairs),
            "passed": len(pairs) - len(failed),
            "missing": missing,
            "failed": failed,
            "min_ssim": min(ssims) if ssims else None,
            "min_tile_ssim": min(tiles) if tiles else None,
            "max_mae": max(maes) if maes else None,
            "max_coverage_delta": max(covs) if covs else None,
            "pairs": pairs,
        }
    overall = GATE_PASS if scenes_out and all(v["status"] == GATE_PASS for v in scenes_out.values()) else "FAIL"
    return {
        "schema": EQUIVALENCE_SCHEMA,
        "schema_version": EQUIVALENCE_SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall,
        "rust_baseline": rust_baseline,
        "unity_baseline": "U0",
        "reference_engine": "unity",
        "candidate_engine": "rust",
        "rust_source": _rel(rust_dir, path_root),
        "unity_source": _rel(unity_dir, path_root),
        "provenance": {
            "rust_build": rust_build if rust_build is not None else rust_build_identity(None),
            "unity_build": unity_build if unity_build is not None else unity_build_identity(None),
            "unity_builds": {
                v: unity_builds.get(v) or unity_build_identity(None)
                for v in sorted(set(unity_builds) | {unity_variants.required_variant(s, str(e["density"])) for s, e in gate_spec["scenes"].items()})
            },
            "rust_capture": rust_capture if rust_capture is not None else rust_capture_identity(None),
            "unity_capture": unity_capture if unity_capture is not None else unity_capture_identity(),
        },
        "thresholds": thresholds,
        "scenes": scenes_out,
    }


def validate_equivalence_document(doc: Any) -> list[str]:
    """Schema errors of a visual-equivalence document; empty if it is well formed.

    The earlier `{"pairs": [...]}` format (no scene grouping, no thresholds, no provenance) is
    rejected explicitly: re-run `benchmark validate-images`.
    """
    if not isinstance(doc, dict):
        return ["document is not a JSON object"]
    if "scenes" not in doc and "pairs" in doc:
        return ["legacy pairs-only format (no scene grouping, thresholds or provenance); re-run `benchmark validate-images`"]
    errors: list[str] = []
    if doc.get("schema") != EQUIVALENCE_SCHEMA:
        errors.append(f"schema is {doc.get('schema')!r}, expected {EQUIVALENCE_SCHEMA!r}")
    version = str(doc.get("schema_version", ""))
    major = EQUIVALENCE_SCHEMA_VERSION.split(".")[0]
    if version.split(".")[0] == "2":
        errors.append(
            f"schema_version {version} predates build binding (no Rust/Unity build identity or scene manifest hash) "
            "and cannot be migrated; re-run `benchmark validate-images`"
        )
        return errors
    if version.split(".")[0] != major:
        errors.append(f"schema_version {version!r} is not {major}.x")
    elif version.split(".")[:2] == ["3", "0"]:
        errors.append(
            f"schema_version {version} predates capture binding (the Rust screenshots are not tied to the measured app) "
            "and cannot be migrated; capture with `benchmark capture-checkpoints` and re-run `benchmark validate-images`"
        )
        return errors
    provenance = doc.get("provenance")
    if not isinstance(provenance, dict) or not all(isinstance(provenance.get(k), dict) for k in ("rust_build", "unity_build", "rust_capture")):
        errors.append("provenance.rust_build / provenance.unity_build / provenance.rust_capture missing")
    elif version.split(".")[:2] != ["3", "1"] and not isinstance(provenance.get("unity_capture"), dict):
        errors.append("provenance.unity_capture missing")
    if doc.get("status") not in {"PASS", "FAIL"}:
        errors.append(f"status {doc.get('status')!r} is not PASS or FAIL")
    if not isinstance(doc.get("rust_baseline"), str):
        errors.append("rust_baseline missing")
    elif not is_valid_record_baseline(doc["rust_baseline"]):
        errors.append(f"rust_baseline {doc['rust_baseline']!r} is not a baseline id")
    scenes = doc.get("scenes")
    if not isinstance(scenes, dict) or not scenes:
        errors.append("scenes missing or empty")
        return errors
    for scene, entry in scenes.items():
        if not isinstance(entry, dict):
            errors.append(f"scenes.{scene} is not an object")
            continue
        if entry.get("status") not in {"PASS", "FAIL"}:
            errors.append(f"scenes.{scene}.status {entry.get('status')!r} is not PASS or FAIL")
        pairs = entry.get("pairs")
        if not isinstance(pairs, list):
            errors.append(f"scenes.{scene}.pairs missing")
            continue
        if not isinstance(entry.get("density"), str):
            errors.append(f"scenes.{scene}.density missing")
        if not isinstance(entry.get("scene_manifest_hash"), str):
            errors.append(f"scenes.{scene}.scene_manifest_hash missing")
        expected = entry.get("expected_checkpoints")
        if not isinstance(expected, int) or expected <= 0:
            errors.append(f"scenes.{scene}.expected_checkpoints missing")
        elif entry.get("status") == GATE_PASS and (
            len(pairs) != expected or any(not isinstance(p, dict) or p.get("status") != GATE_PASS for p in pairs)
        ):
            errors.append(f"scenes.{scene} says PASS but not all {expected} pairs pass")
    if doc.get("status") == GATE_PASS and any(isinstance(e, dict) and e.get("status") != GATE_PASS for e in scenes.values()):
        errors.append("document says PASS but a scene fails")
    return errors


def load_visual_gate(
    path: Path,
    scene: str,
    density: str | None,
    rust_baseline: str,
    gate_spec: dict[str, Any],
) -> dict[str, Any]:
    """The visual-equivalence gate of one scene, failing closed.

    Returns `{"status", "reason", "file", ...}` with status:
    PASS (the scene's checkpoints all pass for this baseline), FAIL, MISSING (no file),
    UNREADABLE (not JSON), SCHEMA_ERROR (wrong or legacy schema, including every 2.x file), MISMATCH
    (another baseline, or the scene is absent from the file), NOT_DEFINED (the suite defines no gate
    for this scenario). A gate read from a file carries `binding`: a PASS is evidence only for runs
    of the builds and scene bytes it names (`gate_binding_problems`).
    A density other than the gated one is reported as NOT_DEFINED when the gated density passes:
    those comparisons have no image evidence of their own.
    """
    spec = (gate_spec.get("scenes") or {}).get(scene)
    base: dict[str, Any] = {"file": path.name, "scene": scene}
    if spec is None:
        return {**base, "status": "NOT_DEFINED", "reason": f"no visual-equivalence gate is defined for {scene}"}
    if not path.is_file():
        return {**base, "status": "MISSING", "reason": f"{path.name} not found; run `benchmark validate-images`"}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {**base, "status": "UNREADABLE", "reason": f"{path.name}: {exc}"}
    errors = validate_equivalence_document(doc)
    if errors:
        return {**base, "status": "SCHEMA_ERROR", "reason": f"{path.name}: " + "; ".join(errors)}
    if doc["rust_baseline"] != rust_baseline:
        return {**base, "status": "MISMATCH", "reason": f"{path.name} is for Rust {doc['rust_baseline']}, not {rust_baseline}"}
    entry = doc["scenes"].get(scene)
    if entry is None:
        return {**base, "status": "MISMATCH", "reason": f"{path.name} has no entry for {scene}"}
    gated_density = entry["density"]
    out = {
        **base,
        "status": entry["status"],
        "reason": entry.get("reason", ""),
        "density": gated_density,
        "count": len(entry["pairs"]),
        "expected_checkpoints": entry["expected_checkpoints"],
        "generated_utc": doc.get("generated_utc"),
        # What the gate is evidence for; compare and report check it with gate_binding_problems.
        "binding": {
            "rust_build": doc["provenance"]["rust_build"],
            # The Unity app of the scene's renderer variant, and every variant's (schema 3.2).
            "unity_build": (doc["provenance"].get("unity_builds") or {}).get(entry.get("unity_renderer_variant") or unity_variants.FORWARD)
            or doc["provenance"]["unity_build"],
            **({"unity_builds": doc["provenance"]["unity_builds"]} if isinstance(doc["provenance"].get("unity_builds"), dict) else {}),
            "unity_renderer_variant": entry.get("unity_renderer_variant") or unity_variants.FORWARD,
            "rust_capture": doc["provenance"]["rust_capture"],
            # 3.1.x files predate it; their Unity screenshots were the in-app back buffer.
            "unity_capture": doc["provenance"].get("unity_capture") or unity_capture_identity(),
            "scene_manifest_hash": entry["scene_manifest_hash"],
            "density": gated_density,
        },
    }
    if entry["status"] == GATE_PASS and density is not None and density != gated_density:
        out["status"] = "NOT_DEFINED"
        out["reason"] = f"the gate covers {scene} {gated_density} only; {density} has no image evidence"
    return out


def export_xcresult_checkpoints(xcresult: Path, out_dir: Path, work_dir: Path) -> list[str]:
    """Export the checkpoint screenshots of a `CheckpointCaptureUITests` result bundle into
    `out_dir` as `<scene>_<density>_CPnn.png` (xcresulttool export attachments)."""
    return export_xcresult_capture(xcresult, out_dir, work_dir)[0]


# The UI test's record of the checkpoint indices the app reported, one JSON attachment per scene
# (`<scene>_<density>_checkpoints`, CheckpointCaptureUITests).
_INDEX_ATTACHMENT_RE = re.compile(r"^(?P<scene>S\d\d)_(?P<density>[A-Za-z0-9]+)_checkpoints(?:_.*)?(?:\.json)?$")


def export_xcresult_capture(xcresult: Path, out_dir: Path, work_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Export a `CheckpointCaptureUITests` result bundle: the screenshots into `out_dir` as
    `<scene>_<density>_CPnn.png`, and the checkpoint indices the app reported per scene
    (`{"S09_1x": {"scene", "density", "count", "shots": [{"expected", "reported_before",
    "reported_after", ...}]}}`; empty for a runner that predates them). A screenshot name exported
    twice is an error, not an overwrite."""
    import shutil
    import subprocess

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    proc = subprocess.run(
        ["xcrun", "xcresulttool", "export", "attachments", "--path", str(xcresult), "--output-path", str(work_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"xcresulttool cannot export {xcresult.name}: {(proc.stderr or proc.stdout).strip()[:400]}")
    try:
        return collect_exported_attachments(work_dir, out_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def collect_exported_attachments(work_dir: Path, out_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """The screenshots and checkpoint-index records of an `xcresulttool export attachments`
    directory (its `manifest.json`); see `export_xcresult_capture`."""
    import shutil

    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    indices: dict[str, Any] = {}
    for test in manifest:
        for att in test.get("attachments", []):
            human = str(att.get("suggestedHumanReadableName", ""))
            key = checkpoint_key(human)
            if key is not None:
                scene, density, cp = key
                name = f"{scene}_{density}_CP{cp:02d}.png"
                if name in written:
                    raise RuntimeError(f"the result bundle has two screenshots named {name}")
                shutil.copyfile(work_dir / att["exportedFileName"], out_dir / name)
                written.append(name)
                continue
            m = _INDEX_ATTACHMENT_RE.match(human)
            if m:
                try:
                    record = json.loads((work_dir / att["exportedFileName"]).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"unreadable checkpoint-index attachment {human}: {exc}") from exc
                indices[f"{m.group('scene')}_{m.group('density')}"] = record
    return sorted(written), indices


def checkpoint_index_problems(gate_scenes: dict[str, Any], names: list[str], indices: dict[str, Any]) -> list[str]:
    """Why a Rust capture does not hold exactly one screenshot of every gated checkpoint, each
    taken while the app reported that checkpoint held; empty if it does.

    `gate_scenes` is `visual_equivalence.scenes` of the suite spec, `names` the exported PNG names
    and `indices` the UI test's records (`export_xcresult_capture`). Per scene, the app must have
    reported every index 1..n held before and after its screenshot, none missing or repeated, and
    the PNGs must be exactly CP01..CPnn."""
    problems: list[str] = []
    for scene, entry in sorted(gate_scenes.items()):
        density = str(entry["density"])
        n = int(entry["checkpoints"])
        key = f"{scene}_{density}"
        shots_seen = sorted(cp for s, d, cp in (checkpoint_key(nm) or ("", "", 0) for nm in names) if (s, d) == (scene, density))
        record = indices.get(key)
        if not isinstance(record, dict) or not isinstance(record.get("shots"), list):
            problems.append(f"{scene} {density}: the UI test reported no checkpoint indices (a runner that predates the checkpoint signal)")
            continue
        reported: list[int] = []
        for shot in record["shots"]:
            exp, before, after = shot.get("expected"), shot.get("reported_before"), shot.get("reported_after")
            if not (exp == before == after):
                problems.append(f"{scene} {density}: shot {exp} was taken while the app reported {before} before and {after} after")
            if isinstance(before, int):
                reported.append(before)
        missing = sorted(set(range(1, n + 1)) - set(reported))
        repeated = sorted({i for i in reported if reported.count(i) > 1})
        extra = sorted({i for i in reported if not 1 <= i <= n})
        if missing:
            problems.append(f"{scene} {density}: checkpoint(s) {', '.join(map(str, missing))} not reported held by the app")
        if repeated:
            problems.append(f"{scene} {density}: checkpoint(s) {', '.join(map(str, repeated))} reported more than once")
        if extra:
            problems.append(f"{scene} {density}: checkpoint(s) {', '.join(map(str, extra))} outside 1..{n}")
        if shots_seen != list(range(1, n + 1)):
            got = ", ".join(f"CP{cp:02d}" for cp in shots_seen) or "none"
            problems.append(f"{scene} {density}: screenshots {got} exported, expected CP01..CP{n:02d}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two PNG screenshots for rendering equivalence.")
    parser.add_argument("ref", type=Path)
    parser.add_argument("cand", type=Path)
    parser.add_argument("--diff-out", type=Path, default=None)
    parser.add_argument("--ssim-threshold", type=float, default=0.99)
    args = parser.parse_args()
    res = compare_images(args.ref, args.cand, diff_out_path=args.diff_out, ssim_threshold=args.ssim_threshold)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
