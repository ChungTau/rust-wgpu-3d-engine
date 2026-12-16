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
# The additional-light loop each variant's app must run (the Unity app reports it in
# `render_features.light_loop`, BenchRunner.LightLoop; the build checks the kept shader variants,
# `shader_variant_problems`). Forward+ that runs the per-object loop shades only 8 lights.
LIGHT_LOOPS = {FORWARD: "per_object", FORWARD_PLUS: "cluster"}
# The keyword whose kept fragment variants of WGPU3DBench/Lambert run each loop.
LIGHT_LOOP_KEYWORDS = {FORWARD: "_ADDITIONAL_LIGHTS", FORWARD_PLUS: "_CLUSTER_LIGHT_LOOP"}
VARIANT_LOG_PREFIX = "W3D-SHADER-VARIANT "
DEPRECATED_KEYWORD_WARNING = "_FORWARD_PLUS shader keyword has been deprecated"


def renderer_spec(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """The suite spec's `unity_renderer` section (FALLBACK without one)."""
    if spec is None:
        try:
            spec = json.loads(SUITE_SPEC.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            spec = {}
    section = spec.get("unity_renderer") if isinstance(spec, dict) else None
    return section if isinstance(section, dict) and section.get("variants") else FALLBACK


def entry_variant(entry: dict[str, Any]) -> str:
    """The renderer variant of a Unity build summary entry. An entry without one is a Forward build
    (summaries from before variants). Never the summary's `frozen_config.renderer_variant`: that is
    the variant of the last build only, and taking it for an entry without a variant made the old
    Forward app pass for the Forward+ one (same bundle id, 8 lights)."""
    return str(entry.get("renderer_variant") or FORWARD)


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


def light_loop_problem(variant: str | None, render_features: Any) -> str | None:
    """Why a Unity app of `variant` did not run that variant's light loop (`render_features` of
    its record); None if it did. A Forward+ record must report the cluster loop: one that does not
    (or predates the report) may have shaded only the per-object limit of lights. A Forward record
    without a report is accepted (older records; Forward cannot shade more than its limit)."""
    want = LIGHT_LOOPS.get(str(variant or FORWARD))
    have = render_features.get("light_loop") if isinstance(render_features, dict) else None
    if want is None or have == want or (have is None and variant in (None, FORWARD)):
        return None
    return (
        f"the Unity {variant or FORWARD} app ran the {have or 'unreported'} light loop, not {want}"
        f"{' (it shades at most the per-object limit of lights)' if want == 'cluster' else ''}"
    )


def shader_variant_problems(variant: str, log_text: str) -> tuple[list[str], list[list[str]]]:
    """Check a Unity export log (BenchShaderVariantLog lines) for the variant's light loop: at least
    one kept fragment variant of the bench lit shader with the variant's keyword, and no
    deprecated _FORWARD_PLUS warning. Returns (problems, the kept variants' keyword lists)."""
    kept: list[list[str]] = []
    for line in log_text.splitlines():
        if not line.startswith(VARIANT_LOG_PREFIX) or "keywords=[" not in line:
            continue
        kept.append(line.split("keywords=[", 1)[1].rsplit("]", 1)[0].split())
    problems: list[str] = []
    keyword = LIGHT_LOOP_KEYWORDS.get(variant)
    if not kept:
        problems.append(f"the export log has no {VARIANT_LOG_PREFIX.strip()} lines: the kept variants of the bench lit shader are unknown")
    elif keyword and not any(keyword in k for k in kept):
        problems.append(f"the {variant} build kept no fragment variant of the bench lit shader with {keyword}: {kept}")
    if DEPRECATED_KEYWORD_WARNING in log_text:
        problems.append("a shader still uses the deprecated _FORWARD_PLUS keyword (use _CLUSTER_LIGHT_LOOP)")
    return problems, kept


def variant_problems(unity_runs: list[dict[str, Any]], spec: dict[str, Any] | None = None) -> list[str]:
    """Why Unity runs are not of the renderer variant their scene requires, or did not run its
    light loop; empty if they are and did."""
    problems: list[str] = []
    for run in unity_runs:
        want = required_variant(run.get("scenario"), run.get("scene_density"), spec)  # type: ignore[arg-type]
        have = run_variant(run)
        if have != want:
            problems.append(
                f"Unity run {run.get('run_id')} used the {have or 'unrecorded'} renderer, {run.get('scenario')} "
                f"{run.get('scene_density')} requires {want} (suite spec unity_renderer)"
            )
            continue
        loop = light_loop_problem(have, run.get("render_features"))
        if loop:
            problems.append(f"Unity run {run.get('run_id')}: {loop}")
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
