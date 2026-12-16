"""Deterministic shared workload & binary payload generator for rust-wgpu-3d-engine vs Unity URP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from math_coords import (
    Vec3,
    mat4_identity,
    mat4_mul,
    mat4_rotation_y,
    mat4_scale,
    mat4_translation,
    srgb_to_linear_channel,
    vec3_norm,
    vec3_sub,
)
from prng import Xoshiro128PlusPlus

MAGIC = b"W3DB"
BIN_VERSION = 1
KIND_MESH = 1
KIND_TEXTURE = 2
KIND_INSTANCES = 3

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
DEFAULT_OUT_MANIFESTS = REPO_ROOT / "out" / "unity-ios-phase0" / "manifests"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_mesh_w3dbin(
    vertices: list[tuple[Vec3, Vec3, tuple[float, float], tuple[float, float, float, float]]],
    indices: list[int],
) -> bytes:
    """Pack vertices (48 bytes each) + uint32 indices into .w3dbin kind=1."""
    vcount = len(vertices)
    icount = len(indices)
    buf = bytearray(32 + vcount * 48 + icount * 4)
    struct.pack_into("<4sIIIIIII", buf, 0, MAGIC, BIN_VERSION, KIND_MESH, 0, vcount, icount, 48, 0)
    offset = 32
    for pos, norm, uv, col in vertices:
        struct.pack_into(
            "<12f",
            buf,
            offset,
            pos[0],
            pos[1],
            pos[2],
            norm[0],
            norm[1],
            norm[2],
            uv[0],
            uv[1],
            col[0],
            col[1],
            col[2],
            col[3],
        )
        offset += 48
    if icount:
        struct.pack_into(f"<{icount}I", buf, offset, *indices)
    return bytes(buf)


def pack_texture_w3dbin(width: int, height: int, rgba_bytes: bytes, srgb: bool = True) -> bytes:
    """Pack RGBA8 top-row-first pixels into .w3dbin kind=2."""
    expected = width * height * 4
    if len(rgba_bytes) != expected:
        raise ValueError(f"Expected {expected} bytes, got {len(rgba_bytes)}")
    flags = 1 if srgb else 0
    header = struct.pack("<4sIIIIIII", MAGIC, BIN_VERSION, KIND_TEXTURE, 0, width, height, flags, expected)
    return header + rgba_bytes


def pack_instances_w3dbin(instances: list[tuple[list[float], tuple[float, float, float, float]]]) -> bytes:
    """Pack 80-byte instance records (16f column-major matrix + 4f linear tint) into .w3dbin kind=3."""
    count = len(instances)
    buf = bytearray(32 + count * 80)
    struct.pack_into("<4sIIIIIQ", buf, 0, MAGIC, BIN_VERSION, KIND_INSTANCES, 0, count, 80, 0)
    offset = 32
    for mat, tint in instances:
        struct.pack_into("<20f", buf, offset, *mat, tint[0], tint[1], tint[2], tint[3])
        offset += 80
    return bytes(buf)


def compute_bounds(
    vertices: list[tuple[Vec3, Vec3, tuple[float, float], tuple[float, float, float, float]]],
) -> tuple[list[float], list[float]]:
    if not vertices:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xs = [v[0][0] for v in vertices]
    ys = [v[0][1] for v in vertices]
    zs = [v[0][2] for v in vertices]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


# ---------------------------------------------------------------------------
# Procedural mesh builders (CCW in RH +Y up, -Z forward, top-left UV)
# ---------------------------------------------------------------------------

def make_box_mesh(width: float = 1.0, height: float = 1.0, depth: float = 1.0) -> tuple[list, list[int]]:
    hx, hy, hz = width * 0.5, height * 0.5, depth * 0.5
    # Each face: 4 corners in CCW order when viewed from outside along normal.
    faces = [
        # +Z front
        ((0.0, 0.0, 1.0), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        # -Z back
        ((0.0, 0.0, -1.0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        # +X right
        ((1.0, 0.0, 0.0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        # -X left
        ((-1.0, 0.0, 0.0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        # +Y top
        ((0.0, 1.0, 0.0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        # -Y bottom
        ((0.0, -1.0, 0.0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    vertices = []
    indices: list[int] = []
    for normal, corners in faces:
        base = len(vertices)
        for corner, uv in zip(corners, uvs):
            vertices.append((corner, normal, uv, (1.0, 1.0, 1.0, 1.0)))
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return vertices, indices


def make_plane_mesh(width: float, depth: float, subdivisions: int = 1, uv_repeat: float = 1.0) -> tuple[list, list[int]]:
    n = max(1, subdivisions)
    hw, hd = width * 0.5, depth * 0.5
    vertices = []
    indices: list[int] = []
    for r in range(n + 1):
        v = (r / n) * uv_repeat
        z = -hd + (r / n) * depth
        for c in range(n + 1):
            u = (c / n) * uv_repeat
            x = -hw + (c / n) * width
            vertices.append(((x, 0.0, z), (0.0, 1.0, 0.0), (u, v), (1.0, 1.0, 1.0, 1.0)))
    stride = n + 1
    for r in range(n):
        for c in range(n):
            a = r * stride + c
            b = a + 1
            d = a + stride
            e = d + 1
            # Viewed from +Y: (x, z) -> a=(left,nearZ-), d=(left,farZ+), b=(right,nearZ-) -> CCW is a, d, b
            indices.extend([a, d, b, b, d, e])
    return vertices, indices


def make_quad_mesh(width: float = 1.0, height: float = 1.0) -> tuple[list, list[int]]:
    hw, hh = width * 0.5, height * 0.5
    n = (0.0, 0.0, 1.0)
    col = (1.0, 1.0, 1.0, 1.0)
    vertices = [
        ((-hw, -hh, 0.0), n, (0.0, 1.0), col),
        ((hw, -hh, 0.0), n, (1.0, 1.0), col),
        ((hw, hh, 0.0), n, (1.0, 0.0), col),
        ((-hw, hh, 0.0), n, (0.0, 0.0), col),
    ]
    indices = [0, 1, 2, 0, 2, 3]
    return vertices, indices


def make_uv_sphere_mesh(radius: float, segments: int, rings: int) -> tuple[list, list[int]]:
    segs = max(6, segments)
    rgs = max(4, rings)
    vertices = []
    indices: list[int] = []
    for ring in range(rgs + 1):
        v = ring / rgs
        phi = v * math.pi
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        for seg in range(segs + 1):
            u = seg / segs
            theta = u * 2.0 * math.pi
            nx = sin_phi * math.cos(theta)
            ny = cos_phi
            nz = sin_phi * math.sin(theta)
            pos = (nx * radius, ny * radius, nz * radius)
            vertices.append((pos, (nx, ny, nz), (u, v), (1.0, 1.0, 1.0, 1.0)))
    stride = segs + 1
    for ring in range(rgs):
        for seg in range(segs):
            a = ring * stride + seg
            b = a + 1
            c = a + stride
            d = c + 1
            if ring != 0:
                indices.extend([a, b, c])
            if ring != rgs - 1:
                indices.extend([b, d, c])
    return vertices, indices


# ---------------------------------------------------------------------------
# Procedural textures (RGBA8, top row first, sRGB encoded)
# ---------------------------------------------------------------------------

def make_checker_rgba8(size: int = 256, squares: int = 8, c0=(40, 44, 60, 255), c1=(235, 225, 200, 255)) -> bytes:
    cell = max(1, size // squares)
    buf = bytearray(size * size * 4)
    idx = 0
    for y in range(size):
        cy = y // cell
        for x in range(size):
            col = c0 if ((x // cell) + cy) % 2 == 0 else c1
            buf[idx : idx + 4] = bytes(col)
            idx += 4
    return bytes(buf)


def make_facade_rgba8(size: int = 256, seed: int = 101) -> bytes:
    """Deterministic architectural window facade texture."""
    rng = Xoshiro128PlusPlus(seed)
    buf = bytearray(size * size * 4)
    cols = 8
    rows = 8
    cw = size // cols
    rh = size // rows
    # Precompute lit/unlit window states
    lit_grid = [[rng.next_f32() > 0.65 for _ in range(cols)] for _ in range(rows)]
    idx = 0
    for y in range(size):
        ry = min(rows - 1, y // rh)
        ly = y % rh
        for x in range(size):
            cx = min(cols - 1, x // cw)
            lx = x % cw
            is_frame = lx < 4 or lx >= cw - 4 or ly < 5 or ly >= rh - 5
            if is_frame:
                r, g, b = 158, 162, 168
            elif lit_grid[ry][cx]:
                r, g, b = 228, 210, 155
            else:
                r, g, b = 52, 70, 92
            buf[idx : idx + 4] = bytes((r, g, b, 255))
            idx += 4
    return bytes(buf)


def make_asphalt_rgba8(size: int = 256, seed: int = 202) -> bytes:
    """Deterministic asphalt/road grid texture with subtle grain and lane dashes."""
    rng = Xoshiro128PlusPlus(seed)
    buf = bytearray(size * size * 4)
    idx = 0
    for y in range(size):
        for x in range(size):
            grain = int((rng.next_f32() - 0.5) * 14.0)
            is_border = x < 6 or x >= size - 6 or y < 6 or y >= size - 6
            is_center_dash = (abs(x - size // 2) < 3) and ((y // 24) % 2 == 0)
            if is_border:
                base = (135, 138, 142)
            elif is_center_dash:
                base = (212, 196, 120)
            else:
                base = (58, 61, 68)
            r = max(0, min(255, base[0] + grain))
            g = max(0, min(255, base[1] + grain))
            b = max(0, min(255, base[2] + grain))
            buf[idx : idx + 4] = bytes((r, g, b, 255))
            idx += 4
    return bytes(buf)


def hue_linear(h: float) -> tuple[float, float, float, float]:
    h = h - math.floor(h)
    r = 0.5 + 0.5 * math.cos(2.0 * math.pi * (h + 0.0))
    g = 0.5 + 0.5 * math.cos(2.0 * math.pi * (h + 2.0 / 3.0))
    b = 0.5 + 0.5 * math.cos(2.0 * math.pi * (h + 1.0 / 3.0))
    return (r * r, g * g, b * b, 1.0)


def _base_manifest(
    scene_id: str,
    density_label: str,
    seed: int,
    initialize_renderer: bool,
    msaa: int = 4,
    duration_s: float = 10.0,
    depth_prepass: bool = False,
    occlusion_culling: bool = False,
    tiled_lighting: bool = False,
    oit: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "scene_id": scene_id,
        "scene_version": "1.0.0",
        "density_label": density_label,
        "seed": seed,
        "coordinate_system": {
            "handedness": "right",
            "up": "+Y",
            "forward": "-Z",
            "depth_range": "0..1",
            "winding": "CCW",
            "uv_origin": "top_left",
            "color_space": "linear",
        },
        "render_config": {
            "initialize_renderer": initialize_renderer,
            "orientation": "portrait",
            "reference_width_px": 1206,
            "reference_height_px": 2622,
            "render_scale": 1.0,
            "msaa": msaa,
            "color_space": "srgb_target_linear_math",
            "hdr": False,
            "dynamic_resolution": False,
            "depth_precision": "depth32_or_24_unorm" if initialize_renderer else "none",
            "target_fps": 60,
            "clear_color": [0.045, 0.05, 0.065, 1.0],
            "duration_s": duration_s,
            "depth_prepass": depth_prepass,
            "occlusion_culling": occlusion_culling,
            "tiled_lighting": tiled_lighting,
            "order_independent_transparency": oit,
        },
        "lighting": {
            "directional": {
                "direction": list(vec3_norm((-0.4, -1.0, -0.35))),
                "color": [1.0, 0.96, 0.9],
                "intensity": 2.2,
            },
            "ambient": {
                "color": [0.35, 0.4, 0.5],
                "intensity": 0.35,
            },
            "local_lights": [],
        },
        "textures": [],
        "materials": [],
        "meshes": [],
        "nodes": [],
        "instances": [],
        "camera_path": {
            "fov_y_deg": 50.0,
            "near": 0.1,
            "far": 400.0,
            "loop_duration_s": duration_s,
            "keyframes": [{"t": 0.0, "eye": [0.0, 3.0, 10.0], "target": [0.0, 0.5, 0.0], "up": [0.0, 1.0, 0.0]}],
        },
        "checkpoints": [],
        "lod_config": [],
        "visibility_expectations": {
            "total_nodes": 0,
            "total_instances": 0,
            "total_triangles": 0,
            "expected_non_bg_min_ratio": 0.0,
            "notes": "",
        },
        "asset_hashes": {
            "manifest_content_sha256": "0" * 64,
            "payloads": {},
        },
    }


def _write_mesh(
    out_dir: Path,
    manifest: dict[str, Any],
    mesh_id: str,
    vertices: list,
    indices: list[int],
    usage: str = "static",
) -> None:
    rel = f"{mesh_id}.mesh.w3dbin"
    payload = pack_mesh_w3dbin(vertices, indices)
    (out_dir / rel).write_bytes(payload)
    digest = sha256_bytes(payload)
    bmin, bmax = compute_bounds(vertices)
    manifest["meshes"].append(
        {
            "id": mesh_id,
            "vertex_count": len(vertices),
            "index_count": len(indices),
            "triangle_count": len(indices) // 3,
            "usage": usage,
            "bounds_min": bmin,
            "bounds_max": bmax,
            "binary_file": rel,
            "sha256": digest,
        }
    )
    manifest["asset_hashes"]["payloads"][rel] = digest


def _write_texture(
    out_dir: Path,
    manifest: dict[str, Any],
    tex_id: str,
    width: int,
    height: int,
    rgba: bytes,
    srgb: bool = True,
    mipmaps: bool = True,
    filter_mode: str = "linear",
    address_mode: str = "repeat",
) -> None:
    rel = f"{tex_id}.tex.w3dbin"
    payload = pack_texture_w3dbin(width, height, rgba, srgb=srgb)
    (out_dir / rel).write_bytes(payload)
    digest = sha256_bytes(payload)
    manifest["textures"].append(
        {
            "id": tex_id,
            "width": width,
            "height": height,
            "srgb": srgb,
            "mipmaps": mipmaps,
            "filter": filter_mode,
            "address_mode": address_mode,
            "binary_file": rel,
            "sha256": digest,
        }
    )
    manifest["asset_hashes"]["payloads"][rel] = digest


def _write_instances(
    out_dir: Path,
    manifest: dict[str, Any],
    group_id: str,
    records: list[tuple[list[float], tuple[float, float, float, float]]],
    dynamic: bool = False,
    update_fraction: float = 0.0,
) -> None:
    rel = f"{group_id}.inst.w3dbin"
    payload = pack_instances_w3dbin(records)
    (out_dir / rel).write_bytes(payload)
    digest = sha256_bytes(payload)
    manifest["instances"].append(
        {
            "id": group_id,
            "count": len(records),
            "dynamic": dynamic,
            "update_fraction": update_fraction,
            "binary_file": rel,
            "sha256": digest,
        }
    )
    manifest["asset_hashes"]["payloads"][rel] = digest


def _finalize_manifest(out_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    # Compute visibility totals deterministically
    mesh_tris = {m["id"]: m["triangle_count"] for m in manifest["meshes"]}
    inst_counts = {ig["id"]: ig["count"] for ig in manifest["instances"]}
    total_nodes = len(manifest["nodes"])
    total_instances = 0
    total_triangles = 0
    for node in manifest["nodes"]:
        if not node["visible"]:
            continue
        ig = node.get("instance_group_id")
        count = inst_counts[ig] if ig else 1
        total_instances += count
        total_triangles += mesh_tris[node["mesh_id"]] * count
    manifest["visibility_expectations"]["total_nodes"] = total_nodes
    manifest["visibility_expectations"]["total_instances"] = total_instances
    manifest["visibility_expectations"]["total_triangles"] = total_triangles

    manifest["asset_hashes"]["manifest_content_sha256"] = "0" * 64
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["asset_hashes"]["manifest_content_sha256"] = sha256_bytes(canonical)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _grid_instances(count: int, seed: int) -> list[tuple[list[float], tuple[float, float, float, float]]]:
    rng = Xoshiro128PlusPlus(seed)
    side = max(1, math.ceil(count ** (1.0 / 3.0)))
    spacing = 1.65
    half = (side - 1) * spacing * 0.5
    records = []
    for i in range(count):
        ix = i % side
        iy = (i // side) % side
        iz = i // (side * side)
        x = ix * spacing - half + (rng.next_f32() - 0.5) * 0.15
        y = iy * spacing + 0.5
        z = iz * spacing - half + (rng.next_f32() - 0.5) * 0.15
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        m = mat4_mul(mat4_translation(x, y, z), mat4_rotation_y(yaw))
        tint = hue_linear(i / max(1, count))
        records.append((m, tint))
    return records


def build_s00(out_dir: Path, density: str) -> dict[str, Any]:
    m = _base_manifest("S00", density, seed=1000, initialize_renderer=False, msaa=1, duration_s=5.0)
    m["visibility_expectations"]["notes"] = "Empty shell without renderer initialization."
    return _finalize_manifest(out_dir, m)


def build_s01(out_dir: Path, density: str) -> dict[str, Any]:
    m = _base_manifest("S01", density, seed=1001, initialize_renderer=True, msaa=4, duration_s=10.0)
    m["visibility_expectations"]["notes"] = "Initialized empty renderer presenting clear color only."
    return _finalize_manifest(out_dir, m)


def build_s02(out_dir: Path, density: str) -> dict[str, Any]:
    m = _base_manifest("S02", density, seed=1002, initialize_renderer=True, msaa=4, duration_s=10.0)
    _write_texture(out_dir, m, "checker_256", 256, 256, make_checker_rgba8(256, 8), srgb=True)
    verts_box, idx_box = make_box_mesh(1.4, 1.4, 1.4)
    verts_plane, idx_plane = make_plane_mesh(6.0, 6.0, subdivisions=1, uv_repeat=2.0)
    _write_mesh(out_dir, m, "cube", verts_box, idx_box)
    _write_mesh(out_dir, m, "ground_plane", verts_plane, idx_plane)
    m["materials"].append(
        {
            "id": "unlit_checker",
            "shader_model": "unlit",
            "base_color": [1.0, 1.0, 1.0, 1.0],
            "texture_id": "checker_256",
            "blend": "opaque",
            "cull": "back",
            "depth_test": True,
            "depth_write": True,
        }
    )
    m["materials"].append(
        {
            "id": "unlit_slate",
            "shader_model": "unlit",
            "base_color": [0.22, 0.25, 0.30, 1.0],
            "texture_id": None,
            "blend": "opaque",
            "cull": "back",
            "depth_test": True,
            "depth_write": True,
        }
    )
    m["nodes"].append(
        {
            "id": "ground",
            "mesh_id": "ground_plane",
            "material_id": "unlit_slate",
            "transform_cols": mat4_identity(),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": None,
            "lod_group_id": None,
        }
    )
    m["nodes"].append(
        {
            "id": "hero_cube",
            "mesh_id": "cube",
            "material_id": "unlit_checker",
            "transform_cols": mat4_translation(0.0, 0.85, 0.0),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": None,
            "lod_group_id": None,
        }
    )
    kfs = [
        {"t": 0.0, "eye": [3.2, 2.4, 4.2], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 5.0, "eye": [-3.6, 2.8, 3.8], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 10.0, "eye": [3.2, 2.4, 4.2], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["camera_path"]["keyframes"] = kfs
    m["checkpoints"] = [
        {"id": "CP01", "label": "front_three_quarter", "t": 0.0, "eye": [3.2, 2.4, 4.2], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "center_cube"},
        {"id": "CP02", "label": "left_three_quarter", "t": 3.0, "eye": [-3.4, 2.2, 3.6], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "center_cube"},
        {"id": "CP03", "label": "top_down_angle", "t": 6.0, "eye": [0.0, 5.2, 2.2], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "top_face"},
        {"id": "CP04", "label": "back_view", "t": 9.0, "eye": [2.2, 1.8, -4.2], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "back_face"},
    ]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.08
    m["visibility_expectations"]["notes"] = "Textured cube + unlit ground plane equivalence check."
    return _finalize_manifest(out_dir, m)


def build_s03_or_s04(out_dir: Path, scene_id: str, density: str, count: int, dynamic: bool, update_fraction: float) -> dict[str, Any]:
    m = _base_manifest(scene_id, density, seed=1003 if scene_id == "S03" else 1004, initialize_renderer=True, msaa=4, duration_s=15.0)
    verts, idx = make_box_mesh(0.65, 0.65, 0.65)
    _write_mesh(out_dir, m, "unit_box", verts, idx)
    m["materials"].append(
        {
            "id": "lambert_white",
            "shader_model": "lambert",
            "base_color": [1.0, 1.0, 1.0, 1.0],
            "texture_id": None,
            "blend": "opaque",
            "cull": "back",
            "depth_test": True,
            "depth_write": True,
        }
    )
    records = _grid_instances(count, seed=3000 + count)
    _write_instances(out_dir, m, "inst_grid", records, dynamic=dynamic, update_fraction=update_fraction)
    m["nodes"].append(
        {
            "id": "instanced_boxes",
            "mesh_id": "unit_box",
            "material_id": "lambert_white",
            "transform_cols": mat4_identity(),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": "inst_grid",
            "lod_group_id": None,
        }
    )
    side = max(1, math.ceil(count ** (1.0 / 3.0)))
    radius = max(12.0, side * 1.35)
    height = side * 0.8 + 6.0
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, height * 0.9, radius * 1.45], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 5.0, "eye": [radius * 1.35, height * 0.7, 0.0], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 10.0, "eye": [0.0, height * 1.2, -radius * 1.35], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 15.0, "eye": [0.0, height * 0.9, radius * 1.45], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["checkpoints"] = [
        {"id": f"CP0{i+1}", "label": f"angle_{i}", "t": i * 2.5, "eye": kf["eye"], "target": kf["target"], "up": kf["up"], "region_focus": "grid"}
        for i, kf in enumerate(
            [
                {"eye": [0.0, height * 0.9, radius * 1.45], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
                {"eye": [radius * 1.1, height * 0.8, radius * 0.9], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
                {"eye": [radius * 1.35, height * 0.7, 0.0], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
                {"eye": [-radius * 1.1, height * 0.9, -radius * 0.8], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
                {"eye": [0.0, height * 1.8, 0.1], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
                {"eye": [0.0, height * 0.5, radius * 0.75], "target": [0.0, height * 0.4, 0.0], "up": [0.0, 1.0, 0.0]},
            ]
        )
    ]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.10
    m["visibility_expectations"]["notes"] = f"{count} instanced boxes (dynamic={dynamic}, update_fraction={update_fraction})."
    return _finalize_manifest(out_dir, m)


def build_s05(out_dir: Path, density: str, target_tris: int) -> dict[str, Any]:
    m = _base_manifest("S05", density, seed=1005, initialize_renderer=True, msaa=4, duration_s=10.0)
    # Use a 25k-tri sphere (128x100 -> ~25,344 tris) and instance N times so total matches target_tris cleanly
    segs, rgs = 128, 100
    verts, idx = make_uv_sphere_mesh(0.85, segs, rgs)
    tris_per_sphere = len(idx) // 3
    instance_count = max(1, round(target_tris / tris_per_sphere))
    _write_mesh(out_dir, m, "dense_sphere", verts, idx)
    m["materials"].append(
        {
            "id": "lambert_silver",
            "shader_model": "lambert",
            "base_color": [0.78, 0.80, 0.85, 1.0],
            "texture_id": None,
            "blend": "opaque",
            "cull": "back",
            "depth_test": True,
            "depth_write": True,
        }
    )
    cols = max(1, math.ceil(math.sqrt(instance_count)))
    rows = max(1, math.ceil(instance_count / cols))
    records = []
    for i in range(instance_count):
        c = i % cols
        r = i // cols
        x = (c - (cols - 1) * 0.5) * 2.1
        z = (r - (rows - 1) * 0.5) * 2.1
        records.append((mat4_translation(x, 1.0, z), hue_linear(i / max(1, instance_count))))
    _write_instances(out_dir, m, "sphere_array", records)
    m["nodes"].append(
        {
            "id": "dense_spheres",
            "mesh_id": "dense_sphere",
            "material_id": "lambert_silver",
            "transform_cols": mat4_identity(),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": "sphere_array",
            "lod_group_id": None,
        }
    )
    span = max(cols, rows) * 2.1
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, span * 0.55 + 4.0, span * 0.85 + 6.0], "target": [0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 5.0, "eye": [span * 0.4, span * 0.45 + 3.0, span * 0.8 + 5.0], "target": [0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 10.0, "eye": [0.0, span * 0.55 + 4.0, span * 0.85 + 6.0], "target": [0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["checkpoints"] = [
        {"id": "CP01", "label": "front", "t": 0.0, "eye": m["camera_path"]["keyframes"][0]["eye"], "target": [0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "spheres"}
    ]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.08
    m["visibility_expectations"]["notes"] = f"Target ~{target_tris} tris ({instance_count} x {tris_per_sphere})."
    return _finalize_manifest(out_dir, m)


def build_s06(out_dir: Path, density: str) -> dict[str, Any]:
    wall_count = {"low": 1, "medium": 3, "high": 6}[density]
    m = _base_manifest("S06", density, seed=1006, initialize_renderer=True, msaa=4, duration_s=15.0, occlusion_culling=(density == "high"))
    vb, ib = make_box_mesh(1.0, 1.0, 1.0)
    vs, is_ = make_uv_sphere_mesh(0.5, 24, 16)
    _write_mesh(out_dir, m, "wall_box", vb, ib)
    _write_mesh(out_dir, m, "occluded_sphere", vs, is_)
    m["materials"].append({"id": "wall_mat", "shader_model": "lambert", "base_color": [0.35, 0.37, 0.40, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True})
    m["materials"].append({"id": "sphere_mat", "shader_model": "lambert", "base_color": [0.85, 0.35, 0.25, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True})
    for w in range(wall_count):
        z = -2.0 - w * 3.0
        m["nodes"].append(
            {
                "id": f"occluder_{w}",
                "mesh_id": "wall_box",
                "material_id": "wall_mat",
                "transform_cols": mat4_mul(mat4_translation(0.0, 3.0, z), mat4_scale(18.0, 6.0, 0.8)),
                "tint": [1.0, 1.0, 1.0, 1.0],
                "visible": True,
                "instance_group_id": None,
                "lod_group_id": None,
            }
        )
    # Place 2000 spheres behind the walls
    records = []
    for i in range(2000):
        x = ((i % 40) - 19.5) * 0.4
        y = ((i // 40) % 10) * 0.5 + 0.5
        z = -4.0 - (i // 400) * 2.5
        records.append((mat4_translation(x, y, z), (1.0, 1.0, 1.0, 1.0)))
    _write_instances(out_dir, m, "hidden_spheres", records)
    m["nodes"].append(
        {
            "id": "hidden_cluster",
            "mesh_id": "occluded_sphere",
            "material_id": "sphere_mat",
            "transform_cols": mat4_identity(),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": "hidden_spheres",
            "lod_group_id": None,
        }
    )
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, 2.5, 8.0], "target": [0.0, 2.5, -6.0], "up": [0.0, 1.0, 0.0]},
        {"t": 7.5, "eye": [14.0, 5.0, -6.0], "target": [0.0, 2.5, -6.0], "up": [0.0, 1.0, 0.0]},
        {"t": 15.0, "eye": [0.0, 2.5, 8.0], "target": [0.0, 2.5, -6.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["checkpoints"] = [
        {"id": "CP01", "label": "occluded_front", "t": 0.0, "eye": [0.0, 2.5, 8.0], "target": [0.0, 2.5, -6.0], "up": [0.0, 1.0, 0.0], "region_focus": "wall"},
        {"id": "CP02", "label": "open_side", "t": 7.5, "eye": [14.0, 5.0, -6.0], "target": [0.0, 2.5, -6.0], "up": [0.0, 1.0, 0.0], "region_focus": "spheres"},
    ]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.15
    return _finalize_manifest(out_dir, m)


def build_s07(out_dir: Path, density: str, light_count: int) -> dict[str, Any]:
    m = _base_manifest("S07", density, seed=1007, initialize_renderer=True, msaa=4, duration_s=10.0, tiled_lighting=(light_count > 16))
    vp, ip = make_plane_mesh(24.0, 24.0, subdivisions=24, uv_repeat=4.0)
    vb, ib = make_box_mesh(0.9, 1.4, 0.9)
    _write_mesh(out_dir, m, "lit_ground", vp, ip)
    _write_mesh(out_dir, m, "pillar", vb, ib)
    m["materials"].append({"id": "ground_mat", "shader_model": "lambert", "base_color": [0.65, 0.65, 0.68, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True})
    m["materials"].append({"id": "pillar_mat", "shader_model": "lambert", "base_color": [0.85, 0.85, 0.88, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True})
    m["lighting"]["directional"]["intensity"] = 0.35
    m["lighting"]["ambient"]["intensity"] = 0.15
    rng = Xoshiro128PlusPlus(7000 + light_count)
    for i in range(light_count):
        angle = (i / max(1, light_count)) * 2.0 * math.pi
        rad = 2.0 + (i % 4) * 2.1
        pos = [math.cos(angle) * rad, 1.6 + (i % 3) * 0.4, math.sin(angle) * rad]
        # Local-light colours are sRGB-encoded (Unity Light.color; METHODOLOGY.md "Light colour"):
        # the Rust app decodes them, so these values are not used as linear despite the name.
        col = list(hue_linear(i / max(1, light_count))[:3])
        m["lighting"]["local_lights"].append(
            {
                "id": f"pt_{i}",
                "kind": "point",
                "position": pos,
                "color": col,
                "intensity": 3.5,
                "range": 6.5,
            }
        )
    m["nodes"].append({"id": "ground", "mesh_id": "lit_ground", "material_id": "ground_mat", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": None, "lod_group_id": None})
    pillars = []
    for gx in range(-4, 5, 2):
        for gz in range(-4, 5, 2):
            pillars.append((mat4_translation(float(gx) * 2.0, 0.7, float(gz) * 2.0), (1.0, 1.0, 1.0, 1.0)))
    _write_instances(out_dir, m, "pillars", pillars)
    m["nodes"].append({"id": "pillar_grid", "mesh_id": "pillar", "material_id": "pillar_mat", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "pillars", "lod_group_id": None})
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, 11.0, 15.0], "target": [0.0, 0.6, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 10.0, "eye": [12.0, 10.0, 11.0], "target": [0.0, 0.6, 0.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["checkpoints"] = [{"id": "CP01", "label": "lights_overview", "t": 0.0, "eye": [0.0, 11.0, 15.0], "target": [0.0, 0.6, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "pillars"}]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.25
    return _finalize_manifest(out_dir, m)


def build_s08(out_dir: Path, density: str) -> dict[str, Any]:
    layers = {"low": 2, "moderate": 8, "high": 24}[density]
    m = _base_manifest("S08", density, seed=1008, initialize_renderer=True, msaa=4, duration_s=10.0)
    vq, iq = make_quad_mesh(4.5, 4.5)
    _write_mesh(out_dir, m, "glass_quad", vq, iq)
    m["materials"].append({"id": "opaque_back", "shader_model": "unlit", "base_color": [0.18, 0.22, 0.28, 1.0], "texture_id": None, "blend": "opaque", "cull": "none", "depth_test": True, "depth_write": True})
    m["nodes"].append({"id": "backdrop", "mesh_id": "glass_quad", "material_id": "opaque_back", "transform_cols": mat4_translation(0.0, 0.0, -4.0), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": None, "lod_group_id": None})
    for i in range(layers):
        c = hue_linear(i / max(1, layers))
        mat_id = f"glass_{i}"
        m["materials"].append({"id": mat_id, "shader_model": "unlit", "base_color": [c[0], c[1], c[2], 0.16], "texture_id": None, "blend": "alpha", "cull": "none", "depth_test": True, "depth_write": False})
        m["nodes"].append({"id": f"layer_{i}", "mesh_id": "glass_quad", "material_id": mat_id, "transform_cols": mat4_translation(0.0, 0.0, -3.0 + i * 0.14), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": None, "lod_group_id": None})
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, 0.0, 6.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 10.0, "eye": [1.5, 0.4, 6.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
    ]
    m["checkpoints"] = [{"id": "CP01", "label": "overdraw_front", "t": 0.0, "eye": [0.0, 0.0, 6.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "quads"}]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.25
    return _finalize_manifest(out_dir, m)


def build_s09(out_dir: Path, density: str, multiplier: int) -> dict[str, Any]:
    """Representative 3D architectural city scene with 12 deterministic checkpoints."""
    m = _base_manifest("S09", density, seed=1009 + multiplier, initialize_renderer=True, msaa=4, duration_s=60.0)
    rng = Xoshiro128PlusPlus(9000 + multiplier)

    # Textures
    _write_texture(out_dir, m, "asphalt", 256, 256, make_asphalt_rgba8(256, 202), srgb=True)
    _write_texture(out_dir, m, "facade_a", 256, 256, make_facade_rgba8(256, 101), srgb=True)
    _write_texture(out_dir, m, "facade_b", 256, 256, make_facade_rgba8(256, 303), srgb=True)

    # Meshes
    v_ground, i_ground = make_plane_mesh(160.0, 160.0, subdivisions=16, uv_repeat=16.0)
    v_bldg, i_bldg = make_box_mesh(1.0, 1.0, 1.0)
    v_canopy_hi, i_canopy_hi = make_uv_sphere_mesh(0.9, 24, 16)
    v_canopy_lo, i_canopy_lo = make_uv_sphere_mesh(0.9, 10, 6)
    v_post, i_post = make_box_mesh(0.22, 3.2, 0.22)
    v_glass, i_glass = make_quad_mesh(4.0, 2.4)

    _write_mesh(out_dir, m, "city_ground", v_ground, i_ground)
    _write_mesh(out_dir, m, "building_box", v_bldg, i_bldg)
    _write_mesh(out_dir, m, "canopy_hi", v_canopy_hi, i_canopy_hi)
    _write_mesh(out_dir, m, "canopy_lo", v_canopy_lo, i_canopy_lo)
    _write_mesh(out_dir, m, "lamp_post", v_post, i_post)
    _write_mesh(out_dir, m, "plaza_glass", v_glass, i_glass)

    # Materials
    m["materials"].extend(
        [
            {"id": "mat_asphalt", "shader_model": "lambert", "base_color": [1.0, 1.0, 1.0, 1.0], "texture_id": "asphalt", "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_facade_a", "shader_model": "lambert", "base_color": [0.95, 0.95, 0.98, 1.0], "texture_id": "facade_a", "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_facade_b", "shader_model": "lambert", "base_color": [0.90, 0.88, 0.84, 1.0], "texture_id": "facade_b", "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_concrete", "shader_model": "lambert", "base_color": [0.68, 0.67, 0.65, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_foliage", "shader_model": "lambert", "base_color": [0.24, 0.56, 0.26, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_metal_dark", "shader_model": "lambert", "base_color": [0.22, 0.24, 0.27, 1.0], "texture_id": None, "blend": "opaque", "cull": "back", "depth_test": True, "depth_write": True},
            {"id": "mat_glass_pavilion", "shader_model": "lambert", "base_color": [0.45, 0.72, 0.95, 0.42], "texture_id": None, "blend": "alpha", "cull": "none", "depth_test": True, "depth_write": False},
        ]
    )

    # Local street lights along central avenue (within 16-light Forward budget); colour sRGB-encoded
    for k, z_pos in enumerate([-24.0, -8.0, 8.0, 24.0]):
        m["lighting"]["local_lights"].append(
            {
                "id": f"street_lamp_{k}",
                "kind": "point",
                "position": [-4.5 if k % 2 == 0 else 4.5, 4.2, z_pos],
                "color": [1.0, 0.84, 0.62],
                "intensity": 6.0,
                "range": 14.0,
            }
        )

    # Ground node
    m["nodes"].append(
        {
            "id": "city_ground_node",
            "mesh_id": "city_ground",
            "material_id": "mat_asphalt",
            "transform_cols": mat4_identity(),
            "tint": [1.0, 1.0, 1.0, 1.0],
            "visible": True,
            "instance_group_id": None,
            "lod_group_id": None,
        }
    )

    # City blocks: 4x4 grid around a central cross-avenue, scaled by multiplier
    grid_radius = 2 if multiplier == 1 else (3 if multiplier == 2 else 4)
    block_step = 15.0
    bldg_facade_a = []
    bldg_facade_b = []
    roof_caps = []
    posts = []
    canopies = []

    for gx in range(-grid_radius, grid_radius + 1):
        for gz in range(-grid_radius, grid_radius + 1):
            # Leave central north-south avenue (gx == 0) and central plaza (gz == 0 and abs(gx) <= 1) open
            if gx == 0 or (gz == 0 and abs(gx) <= 1):
                continue
            cx = gx * block_step
            cz = gz * block_step
            sub_count = 1 if multiplier == 1 else (2 if multiplier == 2 else 4)
            for s in range(sub_count):
                ox = ((s % 2) - 0.5) * 4.5 if sub_count > 1 else 0.0
                oz = ((s // 2) - 0.5) * 4.5 if sub_count > 1 else 0.0
                w = rng.uniform(5.2, 8.2) / (1.0 if sub_count == 1 else 1.5)
                d = rng.uniform(5.2, 8.2) / (1.0 if sub_count == 1 else 1.5)
                h = rng.uniform(6.0, 26.0)
                t_bldg = mat4_mul(mat4_translation(cx + ox, h * 0.5, cz + oz), mat4_scale(w, h, d))
                tint_val = rng.uniform(0.82, 1.0)
                tint = (tint_val, tint_val, tint_val, 1.0)
                if (gx + gz + s) % 2 == 0:
                    bldg_facade_a.append((t_bldg, tint))
                else:
                    bldg_facade_b.append((t_bldg, tint))
                # Roof mechanical box
                t_roof = mat4_mul(mat4_translation(cx + ox, h + 0.6, cz + oz), mat4_scale(w * 0.45, 1.2, d * 0.45))
                roof_caps.append((t_roof, (0.9, 0.9, 0.9, 1.0)))

    # Avenue street furniture (lamp posts + trees)
    avenue_z_steps = 12 * multiplier
    for i in range(avenue_z_steps):
        z = -48.0 + (i / max(1, avenue_z_steps - 1)) * 96.0
        for side in (-1.0, 1.0):
            posts.append((mat4_translation(side * 4.8, 1.6, z), (1.0, 1.0, 1.0, 1.0)))
            canopies.append((mat4_translation(side * 6.5, 2.2, z), (0.95, 1.0, 0.92, 1.0)))

    _write_instances(out_dir, m, "buildings_a", bldg_facade_a)
    _write_instances(out_dir, m, "buildings_b", bldg_facade_b)
    _write_instances(out_dir, m, "roof_caps", roof_caps)
    _write_instances(out_dir, m, "street_posts", posts)
    _write_instances(out_dir, m, "street_canopies", canopies)

    m["lod_config"].append(
        {
            "id": "canopy_lod",
            "hysteresis": 0.05,
            "cull_distance": 120.0,
            "levels": [{"mesh_id": "canopy_lo", "distance": 28.0}],
        }
    )

    m["nodes"].extend(
        [
            {"id": "city_buildings_a", "mesh_id": "building_box", "material_id": "mat_facade_a", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "buildings_a", "lod_group_id": None},
            {"id": "city_buildings_b", "mesh_id": "building_box", "material_id": "mat_facade_b", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "buildings_b", "lod_group_id": None},
            {"id": "city_roofs", "mesh_id": "building_box", "material_id": "mat_concrete", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "roof_caps", "lod_group_id": None},
            {"id": "city_posts", "mesh_id": "lamp_post", "material_id": "mat_metal_dark", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "street_posts", "lod_group_id": None},
            {"id": "city_canopies", "mesh_id": "canopy_hi", "material_id": "mat_foliage", "transform_cols": mat4_identity(), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": "street_canopies", "lod_group_id": "canopy_lod"},
            # Hero plaza landmark + translucent glass pavilion
            {"id": "plaza_monument", "mesh_id": "building_box", "material_id": "mat_concrete", "transform_cols": mat4_mul(mat4_translation(0.0, 2.5, 0.0), mat4_scale(2.4, 5.0, 2.4)), "tint": [0.95, 0.92, 0.86, 1.0], "visible": True, "instance_group_id": None, "lod_group_id": None},
            {"id": "plaza_glass_front", "mesh_id": "plaza_glass", "material_id": "mat_glass_pavilion", "transform_cols": mat4_translation(0.0, 1.6, 3.2), "tint": [1.0, 1.0, 1.0, 1.0], "visible": True, "instance_group_id": None, "lod_group_id": None},
        ]
    )

    # 60-second loop: avenue walk -> occluded turn -> plaza close-up -> elevated overview -> 10s stationary inspection
    m["camera_path"]["keyframes"] = [
        {"t": 0.0, "eye": [0.0, 3.2, 42.0], "target": [0.0, 4.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 12.0, "eye": [0.0, 2.8, 12.0], "target": [0.0, 3.0, -18.0], "up": [0.0, 1.0, 0.0]},
        {"t": 22.0, "eye": [8.5, 2.6, 4.5], "target": [-14.0, 5.0, -14.0], "up": [0.0, 1.0, 0.0]},
        {"t": 34.0, "eye": [24.0, 26.0, 32.0], "target": [0.0, 4.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 46.0, "eye": [-20.0, 18.0, -28.0], "target": [0.0, 3.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 50.0, "eye": [3.5, 2.5, 9.5], "target": [0.0, 2.2, 0.0], "up": [0.0, 1.0, 0.0]},
        {"t": 60.0, "eye": [3.5, 2.5, 9.5], "target": [0.0, 2.2, 0.0], "up": [0.0, 1.0, 0.0]},
    ]

    # 12 deterministic camera checkpoints for image equivalence validation
    m["checkpoints"] = [
        {"id": "CP01", "label": "avenue_entry", "t": 0.0, "eye": [0.0, 3.2, 42.0], "target": [0.0, 4.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "central_avenue"},
        {"id": "CP02", "label": "avenue_mid", "t": 6.0, "eye": [0.0, 3.0, 24.0], "target": [0.0, 3.5, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "plaza_glass"},
        {"id": "CP03", "label": "plaza_close_glass", "t": 10.0, "eye": [2.2, 2.1, 8.5], "target": [0.0, 2.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "glass_and_monument"},
        {"id": "CP04", "label": "facade_detail_a", "t": 14.0, "eye": [4.0, 6.0, 14.0], "target": [15.0, 8.0, 15.0], "up": [0.0, 1.0, 0.0], "region_focus": "window_facade"},
        {"id": "CP05", "label": "facade_detail_b", "t": 18.0, "eye": [-4.0, 7.0, -10.0], "target": [-15.0, 9.0, -15.0], "up": [0.0, 1.0, 0.0], "region_focus": "window_facade"},
        {"id": "CP06", "label": "alley_occluded", "t": 22.0, "eye": [8.5, 2.6, 4.5], "target": [-14.0, 5.0, -14.0], "up": [0.0, 1.0, 0.0], "region_focus": "occluding_buildings"},
        {"id": "CP07", "label": "street_trees_lod_near", "t": 26.0, "eye": [-2.0, 2.3, 18.0], "target": [-6.5, 2.2, 8.0], "up": [0.0, 1.0, 0.0], "region_focus": "trees_and_lamps"},
        {"id": "CP08", "label": "street_trees_lod_far", "t": 30.0, "eye": [-2.0, 2.3, 45.0], "target": [-6.5, 2.2, 8.0], "up": [0.0, 1.0, 0.0], "region_focus": "lod_transition"},
        {"id": "CP09", "label": "elevated_se", "t": 34.0, "eye": [24.0, 26.0, 32.0], "target": [0.0, 4.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "skyline_se"},
        {"id": "CP10", "label": "elevated_nw", "t": 44.0, "eye": [-20.0, 18.0, -28.0], "target": [0.0, 3.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "skyline_nw"},
        {"id": "CP11", "label": "top_overview", "t": 48.0, "eye": [0.1, 62.0, 18.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "full_grid"},
        {"id": "CP12", "label": "stationary_inspection", "t": 55.0, "eye": [3.5, 2.5, 9.5], "target": [0.0, 2.2, 0.0], "up": [0.0, 1.0, 0.0], "region_focus": "plaza_inspection"},
    ]
    m["visibility_expectations"]["expected_non_bg_min_ratio"] = 0.20
    m["visibility_expectations"]["notes"] = f"Representative city block workload ({density}, multiplier={multiplier})."
    return _finalize_manifest(out_dir, m)


def build_s10(out_dir: Path, density: str) -> dict[str, Any]:
    m = _base_manifest("S10", density, seed=1010, initialize_renderer=True, msaa=4, duration_s=10.0)
    m["visibility_expectations"]["notes"] = "Capability matrix & methodology specification only for Phase 0 (PBR, shadows, SSAO, HDR, bloom, OIT)."
    return _finalize_manifest(out_dir, m)


def generate_all(output_root: Path, only_mvb: bool = False) -> list[dict[str, Any]]:
    output_root.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, Any]] = [
        ("S00", "default", lambda d: build_s00(d, "default")),
        ("S01", "default", lambda d: build_s01(d, "default")),
        ("S02", "default", lambda d: build_s02(d, "default")),
        ("S03", "1000", lambda d: build_s03_or_s04(d, "S03", "1000", 1000, False, 0.0)),
        ("S03", "10000", lambda d: build_s03_or_s04(d, "S03", "10000", 10000, False, 0.0)),
        ("S03", "50000", lambda d: build_s03_or_s04(d, "S03", "50000", 50000, False, 0.0)),
        ("S03", "100000", lambda d: build_s03_or_s04(d, "S03", "100000", 100000, False, 0.0)),
        ("S09", "1x", lambda d: build_s09(d, "1x", 1)),
    ]
    if not only_mvb:
        specs.extend(
            [
                ("S04", "10000_0pct", lambda d: build_s03_or_s04(d, "S04", "10000_0pct", 10000, True, 0.0)),
                ("S04", "10000_1pct", lambda d: build_s03_or_s04(d, "S04", "10000_1pct", 10000, True, 0.01)),
                ("S04", "10000_10pct", lambda d: build_s03_or_s04(d, "S04", "10000_10pct", 10000, True, 0.10)),
                ("S04", "10000_100pct", lambda d: build_s03_or_s04(d, "S04", "10000_100pct", 10000, True, 1.0)),
                ("S05", "100k", lambda d: build_s05(d, "100k", 100_000)),
                ("S05", "500k", lambda d: build_s05(d, "500k", 500_000)),
                ("S05", "1m", lambda d: build_s05(d, "1m", 1_000_000)),
                ("S05", "5m", lambda d: build_s05(d, "5m", 5_000_000)),
                ("S06", "low", lambda d: build_s06(d, "low")),
                ("S06", "medium", lambda d: build_s06(d, "medium")),
                ("S06", "high", lambda d: build_s06(d, "high")),
                ("S07", "0", lambda d: build_s07(d, "0", 0)),
                ("S07", "1", lambda d: build_s07(d, "1", 1)),
                ("S07", "5", lambda d: build_s07(d, "5", 5)),
                ("S07", "16", lambda d: build_s07(d, "16", 16)),
                ("S07", "64", lambda d: build_s07(d, "64", 64)),
                ("S08", "low", lambda d: build_s08(d, "low")),
                ("S08", "moderate", lambda d: build_s08(d, "moderate")),
                ("S08", "high", lambda d: build_s08(d, "high")),
                ("S09", "2x", lambda d: build_s09(d, "2x", 2)),
                ("S09", "4x", lambda d: build_s09(d, "4x", 4)),
                ("S10", "capability_matrix_only", lambda d: build_s10(d, "capability_matrix_only")),
            ]
        )

    index_entries = []
    for scene_id, density, builder in specs:
        key = f"{scene_id}_{density}"
        scene_dir = output_root / key
        scene_dir.mkdir(parents=True, exist_ok=True)
        manifest = builder(scene_dir)
        index_entries.append(
            {
                "key": key,
                "scene_id": scene_id,
                "density": density,
                "manifest_path": f"{key}/manifest.json",
                "manifest_content_sha256": manifest["asset_hashes"]["manifest_content_sha256"],
                "total_nodes": manifest["visibility_expectations"]["total_nodes"],
                "total_instances": manifest["visibility_expectations"]["total_instances"],
                "total_triangles": manifest["visibility_expectations"]["total_triangles"],
            }
        )

    index_payload = {"schema_version": "1.0.0", "scenes": index_entries}
    (output_root / "index.json").write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    return index_entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic shared benchmark scenes.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_MANIFESTS)
    parser.add_argument("--mvb-only", action="store_true", help="Generate only Phase 0 MVB scenes (S00, S01, S02, S03, S09-1x)")
    args = parser.parse_args()
    entries = generate_all(args.out, only_mvb=args.mvb_only)
    print(f"Generated {len(entries)} scene manifests in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
