"""Unity renderer variants: which URP renderer (and so which Unity app) a scene is measured with.

URP Forward shades at most 8 local lights per object, chosen by importance; a scene with more
local lights would make Unity do less work than the engine, which shades every light. Such scenes
run on the Forward+ app instead. The mapping is data, in the suite spec (`unity_renderer`):
a default variant, per-scene/density overrides, and each variant's bundle id. Build summaries and
run records carry the variant (`build.renderer_variant`); compare refuses a Unity run of another
variant than its scene requires (`variant_problems`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUITE_SPEC = Path(__file__).resolve().parents[2] / "shared" / "manifests" / "suite-spec.json"

FORWARD = "forward"
FORWARD_PLUS = "forward_plus"
# Used only when the suite spec has no `unity_renderer` section (old checkouts, test specs).
FALLBACK = {
    "default": FORWARD,
    "forward_max_local_lights_per_object": 8,
    "variants": {
        FORWARD: {"bundle_id": "com.wgpu3d.bench.phase0.unity"},
        FORWARD_PLUS: {"bundle_id": "com.wgpu3d.bench.phase0.unity.fplus"},
    },
    "scenes": {},
}
# Where each variant's Xcode export and DerivedData go (under builds/).
VARIANT_DIRS = {
    FORWARD: ("unity-xcode", "DerivedData-unity"),
    FORWARD_PLUS: ("unity-xcode-fplus", "DerivedData-unity-fplus"),
}


def renderer_spec(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """The suite spec's `unity_renderer` section (FALLBACK without one)."""
    if spec is None:
        try:
            spec = json.loads(SUITE_SPEC.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            spec = {}
    section = spec.get("unity_renderer") if isinstance(spec, dict) else None
    return section if isinstance(section, dict) and section.get("variants") else FALLBACK


def variants(spec: dict[str, Any] | None = None) -> list[str]:
    return sorted(renderer_spec(spec)["variants"])


def required_variant(scene: str, density: str | None, spec: dict[str, Any] | None = None) -> str:
    """The renderer variant the Unity reference of `scene` at `density` uses."""
    section = renderer_spec(spec)
    per_scene = (section.get("scenes") or {}).get(str(scene)) or {}
    if isinstance(per_scene, str):
        return per_scene
    return str(per_scene.get(str(density), section.get("default", FORWARD)))


def bundle_id(variant: str, spec: dict[str, Any] | None = None) -> str:
    """The bundle id of the variant's benchmark app; ValueError for an unknown variant."""
    entry = renderer_spec(spec)["variants"].get(variant)
    if not isinstance(entry, dict) or not entry.get("bundle_id"):
        raise ValueError(f"unknown Unity renderer variant {variant!r} (suite spec unity_renderer.variants: {variants(spec)})")
    return str(entry["bundle_id"])


def all_bundle_ids(spec: dict[str, Any] | None = None) -> set[str]:
    return {bundle_id(v, spec) for v in variants(spec)} | {bundle_id(v, FALLBACK) for v in FALLBACK["variants"]}


def run_variant(run: dict[str, Any]) -> str | None:
    """The renderer variant a Unity run record was measured with (None if it does not say)."""
    value = (run.get("build") or {}).get("renderer_variant")
    return str(value) if value else None


def variant_problems(unity_runs: list[dict[str, Any]], spec: dict[str, Any] | None = None) -> list[str]:
    """Why Unity runs are not of the renderer variant their scene requires; empty if they are."""
    problems: list[str] = []
    for run in unity_runs:
        want = required_variant(run.get("scenario"), run.get("scene_density"), spec)  # type: ignore[arg-type]
        have = run_variant(run)
        if have != want:
            problems.append(
                f"Unity run {run.get('run_id')} used the {have or 'unrecorded'} renderer, {run.get('scenario')} "
                f"{run.get('scene_density')} requires {want} (suite spec unity_renderer)"
            )
    if len(problems) > 1:
        return [problems[0] + f" (and {len(problems) - 1} more)"]
    return problems


def lights_problems(local_lights: dict[tuple[str, str], int], spec: dict[str, Any] | None = None) -> list[str]:
    """Scenes whose local light count exceeds Forward's per-object limit but are not mapped to a
    variant other than forward (`local_lights`: (scene, density) -> count of the manifest)."""
    section = renderer_spec(spec)
    limit = int(section.get("forward_max_local_lights_per_object", 8))
    return [
        f"{scene} {density}: {n} local lights > {limit} but the Unity renderer is forward"
        for (scene, density), n in sorted(local_lights.items())
        if n > limit and required_variant(scene, density, spec) == FORWARD
    ]
