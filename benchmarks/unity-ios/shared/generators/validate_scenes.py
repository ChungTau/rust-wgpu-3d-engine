"""Validate generated shared scene manifests and .w3dbin binary payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

from generate_scenes import BIN_VERSION, DEFAULT_OUT_MANIFESTS, KIND_INSTANCES, KIND_MESH, KIND_TEXTURE, MAGIC


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_manifest_dir(scene_dir: Path) -> list[str]:
    """Validate one generated scene directory; return a list of errors (empty = valid)."""
    errors: list[str] = []
    manifest_path = scene_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"Missing manifest.json in {scene_dir}"]

    try:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON in {manifest_path}: {exc}"]

    required_keys = [
        "schema_version",
        "scene_id",
        "scene_version",
        "seed",
        "coordinate_system",
        "render_config",
        "lighting",
        "materials",
        "textures",
        "meshes",
        "nodes",
        "instances",
        "camera_path",
        "checkpoints",
        "lod_config",
        "visibility_expectations",
        "asset_hashes",
    ]
    for key in required_keys:
        if key not in manifest:
            errors.append(f"Missing required field '{key}'")
    if errors:
        return errors

    if manifest.get("schema_version") != "1.0.0":
        errors.append(f"Unsupported schema_version: {manifest.get('schema_version')}")

    cs = manifest["coordinate_system"]
    expected_cs = {
        "handedness": "right",
        "up": "+Y",
        "forward": "-Z",
        "depth_range": "0..1",
        "winding": "CCW",
        "uv_origin": "top_left",
        "color_space": "linear",
    }
    if cs != expected_cs:
        errors.append(f"Coordinate system mismatch: {cs} != {expected_cs}")

    rc = manifest["render_config"]
    if rc.get("dynamic_resolution") is not False:
        errors.append("dynamic_resolution must be false")
    if rc.get("render_scale") != 1.0:
        errors.append(f"render_scale must be 1.0, got {rc.get('render_scale')}")

    # Verify manifest content hash
    recorded_content_hash = manifest["asset_hashes"].get("manifest_content_sha256", "")
    copy = json.loads(json.dumps(manifest))
    copy["asset_hashes"]["manifest_content_sha256"] = "0" * 64
    canonical = json.dumps(copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_content_hash = hashlib.sha256(canonical).hexdigest()
    if recorded_content_hash != actual_content_hash:
        errors.append(f"manifest_content_sha256 mismatch: expected {actual_content_hash}, got {recorded_content_hash}")

    # Verify meshes + binary payloads
    mesh_ids = set()
    for mesh in manifest["meshes"]:
        mesh_ids.add(mesh["id"])
        bin_path = scene_dir / mesh["binary_file"]
        if not bin_path.is_file():
            errors.append(f"Missing mesh payload {bin_path}")
            continue
        data = bin_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != mesh["sha256"]:
            errors.append(f"SHA-256 mismatch for {mesh['binary_file']}")
        if len(data) < 32:
            errors.append(f"Truncated mesh binary {mesh['binary_file']}")
            continue
        magic, ver, kind, _, vcount, icount, stride, _ = struct.unpack_from("<4sIIIIIII", data, 0)
        if magic != MAGIC or ver != BIN_VERSION or kind != KIND_MESH or stride != 48:
            errors.append(f"Invalid mesh header in {mesh['binary_file']}")
        if vcount != mesh["vertex_count"] or icount != mesh["index_count"]:
            errors.append(f"Mesh counts mismatch in {mesh['binary_file']}")
        expected_size = 32 + vcount * 48 + icount * 4
        if len(data) != expected_size:
            errors.append(f"Mesh payload size mismatch in {mesh['binary_file']}: {len(data)} != {expected_size}")
        elif icount:
            indices = struct.unpack_from(f"<{icount}I", data, 32 + vcount * 48)
            if max(indices) >= vcount:
                errors.append(f"Out-of-range vertex index in {mesh['binary_file']}")

    # Verify textures
    tex_ids = set()
    for tex in manifest["textures"]:
        tex_ids.add(tex["id"])
        bin_path = scene_dir / tex["binary_file"]
        if not bin_path.is_file():
            errors.append(f"Missing texture payload {bin_path}")
            continue
        data = bin_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != tex["sha256"]:
            errors.append(f"SHA-256 mismatch for {tex['binary_file']}")
        if len(data) < 32:
            errors.append(f"Truncated texture binary {tex['binary_file']}")
            continue
        magic, ver, kind, _, w, h, _, bcount = struct.unpack_from("<4sIIIIIII", data, 0)
        if magic != MAGIC or ver != BIN_VERSION or kind != KIND_TEXTURE:
            errors.append(f"Invalid texture header in {tex['binary_file']}")
        if w != tex["width"] or h != tex["height"] or bcount != w * h * 4 or len(data) != 32 + bcount:
            errors.append(f"Texture byte size mismatch in {tex['binary_file']}")

    # Verify instances
    inst_ids = set()
    for inst in manifest["instances"]:
        inst_ids.add(inst["id"])
        bin_path = scene_dir / inst["binary_file"]
        if not bin_path.is_file():
            errors.append(f"Missing instance payload {bin_path}")
            continue
        data = bin_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != inst["sha256"]:
            errors.append(f"SHA-256 mismatch for {inst['binary_file']}")
        if len(data) < 32:
            errors.append(f"Truncated instance binary {inst['binary_file']}")
            continue
        magic, ver, kind, _, count, stride, _ = struct.unpack_from("<4sIIIIIQ", data, 0)
        if magic != MAGIC or ver != BIN_VERSION or kind != KIND_INSTANCES or stride != 80:
            errors.append(f"Invalid instance header in {inst['binary_file']}")
        if count != inst["count"] or len(data) != 32 + count * 80:
            errors.append(f"Instance byte size mismatch in {inst['binary_file']}")

    mat_ids = {mat["id"] for mat in manifest["materials"]}
    for mat in manifest["materials"]:
        if mat.get("texture_id") is not None and mat["texture_id"] not in tex_ids:
            errors.append(f"Material {mat['id']} references missing texture {mat['texture_id']}")

    for node in manifest["nodes"]:
        if node["mesh_id"] not in mesh_ids:
            errors.append(f"Node {node['id']} references missing mesh {node['mesh_id']}")
        if node["material_id"] not in mat_ids:
            errors.append(f"Node {node['id']} references missing material {node['material_id']}")
        if node.get("instance_group_id") and node["instance_group_id"] not in inst_ids:
            errors.append(f"Node {node['id']} references missing instance group {node['instance_group_id']}")

    # S09 requires at least 12 checkpoints
    if manifest["scene_id"] == "S09" and len(manifest["checkpoints"]) < 12:
        errors.append(f"S09 must define at least 12 checkpoints, found {len(manifest['checkpoints'])}")

    return errors


def validate_all(manifest_root: Path) -> tuple[int, list[str]]:
    index_path = manifest_root / "index.json"
    if not index_path.is_file():
        return 0, [f"Missing index.json in {manifest_root}"]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    all_errors: list[str] = []
    count = 0
    for entry in index.get("scenes", []):
        count += 1
        scene_dir = manifest_root / entry["key"]
        errs = validate_manifest_dir(scene_dir)
        all_errors.extend(f"[{entry['key']}] {e}" for e in errs)
    return count, all_errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate generated benchmark scene manifests.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT_MANIFESTS)
    args = parser.parse_args()
    count, errors = validate_all(args.root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1
    print(f"Validated {count} scene manifests in {args.root}: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
