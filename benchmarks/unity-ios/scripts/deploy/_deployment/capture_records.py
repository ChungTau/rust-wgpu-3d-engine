"""Manage checkpoint screenshot artifacts and validate capture records."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from ._compat import facade


CAPTURE_RECORD_SCHEMA = "w3d-unity-ios/rust-checkpoint-capture"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clear_capture_dir(out_dir: Path) -> None:
    """Remove a previous capture's screenshots, result bundle, record and staging leftovers."""
    for name in ("screenshots", "BenchUITests.xcresult", "capture.json"):
        path = out_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    for leftover in out_dir.glob(".staging-*"):
        shutil.rmtree(leftover, ignore_errors=True)


def publish_screenshots(
    staged_shots: Path, shots_dir: Path, names: list[str], indices: dict[str, Any]
) -> list[dict[str, Any]]:
    api = facade()
    os.replace(staged_shots, shots_dir)
    reported = {
        (key, int(shot.get("expected", 0))): shot.get("reported_before")
        for key, record in indices.items()
        for shot in (record.get("shots") or [])
        if isinstance(shot, dict)
    }
    shots = []
    for name in names:
        scene, density, _ = name[:-4].rsplit("_", 2)
        cp = int(name[-6:-4])
        shots.append({
            "file": name,
            "scene": scene,
            "density": density,
            "checkpoint": cp,
            "reported_checkpoint": reported.get((f"{scene}_{density}", cp)),
            "sha256": api._sha256_file(shots_dir / name),
        })
    return shots


def in_app_shot_problems(scene: str, density: str, capture: Any, shots_dir: Path) -> list[str]:
    """Why one scene's in-app capture record (`checkpoint_capture` of the app's DONE payload) does
    not match the PNGs it wrote; empty if it does: the in-app method, one record per PNG with the
    PNG's SHA-256, and one frame size for all."""
    api = facade()
    if not isinstance(capture, dict) or not isinstance(capture.get("shots"), list):
        return [f"{scene} {density}: the app reported no in-app capture (an app that predates --capture-frames?)"]
    problems: list[str] = []
    if capture.get("method") != api.IN_APP_CAPTURE_METHOD:
        problems.append(f"{scene} {density}: the app captured with {capture.get('method')!r}, not {api.IN_APP_CAPTURE_METHOD}")
    on_disk = {p.name: p for p in shots_dir.glob(f"{scene}_{density}_CP*.png")} if shots_dir.is_dir() else {}
    listed = {str(s.get("file")): s for s in capture["shots"] if isinstance(s, dict)}
    for name in sorted(set(on_disk) ^ set(listed)):
        problems.append(f"{scene} {density}: {name} is {'not in the app record' if name in on_disk else 'missing'}")
    for name in sorted(set(on_disk) & set(listed)):
        if api._sha256_file(on_disk[name]) != listed[name].get("sha256"):
            problems.append(f"{scene} {density}: {name} differs from the file the app wrote (SHA-256)")
    sizes = sorted({(s.get("width"), s.get("height")) for s in listed.values()})
    if len(sizes) > 1:
        problems.append(f"{scene} {density}: shots of different sizes {sizes}")
    return problems


def capture_record_problems(record: dict[str, Any], shots_dir: Path) -> list[str]:
    """Why a capture record and the screenshots next to it are not a valid Rust capture; empty if
    they are. A failed capture (status FAIL, or a non-zero exit of the UI tests) is refused. A
    record that lists its screenshots must match the PNGs in `shots_dir` exactly (no stale or
    missing files, same bytes). Records that predate the status are accepted as they are."""
    api = facade()
    problems: list[str] = []
    status = record.get("status")
    if status is not None and status != "PASS":
        why = "; ".join(record.get("problems") or []) or "no reason recorded"
        problems.append(f"the Rust capture failed ({why}); re-run `benchmark capture-checkpoints`")
    elif record.get("returncode") not in (0, None):
        problems.append(f"the Rust capture's UI tests exited {record.get('returncode')}")
    listed = record.get("screenshots")
    if status is not None and isinstance(listed, list) and not problems:
        on_disk = {p.name: p for p in shots_dir.glob("*.png")} if shots_dir.is_dir() else {}
        want = {str(s.get("file")): s.get("sha256") for s in listed if isinstance(s, dict)}
        extra = sorted(set(on_disk) - set(want))
        missing = sorted(set(want) - set(on_disk))
        changed = sorted(n for n in set(want) & set(on_disk) if api._sha256_file(on_disk[n]) != want[n])
        if extra:
            problems.append(f"screenshots not from this capture: {', '.join(extra)}")
        if missing:
            problems.append(f"screenshots of this capture missing: {', '.join(missing)}")
        if changed:
            problems.append(f"screenshots changed since the capture: {', '.join(changed)}")
    return problems


def load_capture_record(path: Path) -> dict[str, Any] | None:
    """A capture record written by `capture_rust_checkpoints`, or None if there is none."""
    api = facade()
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) and record.get("schema") == api.CAPTURE_RECORD_SCHEMA else None
