"""Resolve the app variant, build labels and provenance."""

from __future__ import annotations

import json
import plistlib
from pathlib import Path
from typing import Any

from ._compat import facade
from .paths import BUILDS_DIR


VERIFIED_XCFRAMEWORK = ("built", "stamp-verified")


RUST_BENCH_APP = "WGPU3DBench"
RUST_SHELL_APP = "WGPU3DBenchShell"


UNITY_SUMMARY_PATH = BUILDS_DIR / "unity-build-summary.json"
UNITY_DEFAULT_ENGINE_VERSION = "6000.7.0f1-urp17.7.0"
UNITY_BUILD_CONFIGURATION = "Release-IL2CPP-ARM64"


def unity_summary_entry(
    shell: bool, variant: str | None = None, summary_path: Path | None = None
) -> dict[str, Any] | None:
    """The Unity build summary's entry of the shell, or of the benchmark app of `variant` (default
    forward); an entry without a variant is a Forward build (older summaries). None if not built."""
    api = facade()
    try:
        summary = json.loads((summary_path or api.UNITY_SUMMARY_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    name = "UnityBenchShell" if shell else "UnityBench"
    want = variant or api.unity_variants.FORWARD
    for entry in summary.get("builds") or []:
        if not isinstance(entry, dict) or entry.get("name") != name:
            continue
        if shell or api.unity_variants.entry_variant(entry) == want:
            return entry
    return None


def unity_bench_bundle_id(variant: str | None = None, summary_path: Path | None = None) -> str:
    """The bundle id of the Unity benchmark app of `variant`: the build summary's, else the spec's."""
    api = facade()
    entry = api.unity_summary_entry(False, variant, summary_path)
    return str((entry or {}).get("bundle_id") or api.unity_variants.bundle_id(variant or api.unity_variants.FORWARD))


def built_unity_variants(summary_path: Path | None = None) -> list[str]:
    """The renderer variants whose Unity benchmark app the build summary records."""
    api = facade()
    return [v for v in api.unity_variants.variants() if api.unity_summary_entry(False, v, summary_path)]


def discover_unity_app(shell: bool = False, variant: str | None = None) -> Path | None:
    """The built Unity app: the shell, or the benchmark app of `variant` (default forward)."""
    api = facade()
    if not shell and variant not in (None, api.unity_variants.FORWARD):
        entry = api.unity_summary_entry(False, variant)
        if entry and entry.get("app_path") and Path(entry["app_path"]).is_dir():
            return Path(entry["app_path"])
        derived_name = api.unity_variants.VARIANT_DIRS[variant][1]
    else:
        derived_name = "DerivedData-unity-shell" if shell else "DerivedData-unity"
    products_dir = api.BUILDS_DIR / derived_name / "Build" / "Products" / "Release-iphoneos"
    if not products_dir.is_dir():
        return None
    apps = sorted(products_dir.glob("*.app"))
    return apps[0] if apps else None


def app_bundle_identifier(app_path: Path | None) -> str | None:
    """CFBundleIdentifier of a built .app (None if it has no readable Info.plist)."""
    try:
        with (Path(app_path) / "Info.plist").open("rb") as fh:  # type: ignore[arg-type]
            value = plistlib.load(fh).get("CFBundleIdentifier")
    except (OSError, TypeError, ValueError, plistlib.InvalidFileException):
        return None
    return str(value) if value else None


def bundle_id_mismatch(app_path: Path | None, bundle_id: str) -> str | None:
    """Why the app at `app_path` is not the one with `bundle_id`; None if it is (or cannot tell)."""
    api = facade()
    have = api.app_bundle_identifier(app_path)
    if have is None or have == bundle_id:
        return None
    return f"{app_path} is {have}, not {bundle_id}: it is another renderer variant's app (rebuild that variant)"


def _bundle_process_name(app_path: Path | None, default_name: str) -> str:
    if app_path and (app_path / "Info.plist").is_file():
        try:
            with (app_path / "Info.plist").open("rb") as fh:
                plist = plistlib.load(fh)
            exe = plist.get("CFBundleExecutable") or plist.get("CFBundleName")
            if exe:
                return str(exe)
        except Exception:
            pass
    return default_name


def load_rust_build_info(summary_path: Path | None = None) -> dict[str, Any]:
    """What `benchmark build rust-ios` recorded about the installed apps: baseline, full SHA,
    dirtiness and XCFramework profile. Runs take their labels from here, not from the current HEAD,
    which may have moved since the build. `summary_path` defaults to BUILD_SUMMARY_PATH as it is
    when called."""
    api = facade()
    summary_path = summary_path or api.BUILD_SUMMARY_PATH
    if not summary_path.is_file():
        raise RuntimeError(f"{summary_path} not found: build the Rust apps with `benchmark build rust-ios` first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("baseline_id", "git", "xcframework"):
        if key not in summary:
            raise RuntimeError(f"{summary_path} has no '{key}': it predates provenance recording; rebuild the Rust apps.")
    if summary["baseline_id"] is None:
        raise RuntimeError(f"{summary_path}: the build's HEAD is not a registered baseline; rebuild with --baseline-id or --candidate.")
    return summary


def rust_app_fingerprint(summary: dict[str, Any], app: str = RUST_BENCH_APP) -> str | None:
    """`app_fingerprint` of one Release app of a Rust build summary (`build_rust_ios`), or None for
    a summary that predates app fingerprints."""
    for entry in summary.get("builds") or []:
        if isinstance(entry, dict) and entry.get("scheme") == app:
            return entry.get("app_fingerprint")
    return None


def rust_app_mismatch(summary: dict[str, Any], app: str, app_path: Path) -> str | None:
    """Why the app at `app_path` is not the one the build summary records; None if it is."""
    api = facade()
    expected = api.rust_app_fingerprint(summary, app)
    if expected is None:
        return f"the Rust build summary records no app fingerprint for {app}: it predates app fingerprints; rebuild with `benchmark build rust-ios`"
    actual = api.app_fingerprint(app_path)
    if actual is None:
        return f"{app_path.name} not found; build with `benchmark build rust-ios`"
    if actual != expected:
        return (
            f"{app_path.name} is not the app the build summary records (fingerprint {actual[:12]}, summary {expected[:12]}): "
            "it was rebuilt outside `benchmark build rust-ios`; rebuild with it"
        )
    return None


def rust_build_info(summary: dict[str, Any], app: str = RUST_BENCH_APP) -> dict[str, Any]:
    """The `build` block of a Rust run record, from the build summary. `provisional` (with reasons)
    when the XCFramework is not tied to the SHA or the baseline label was not verified; compare
    then caps the comparison at PROVISIONAL. Also the source of the gate's Rust build identity.
    `app_fingerprint` identifies the Release app that ran (and, for the gate, the one whose
    screenshots were captured)."""
    api = facade()
    git = summary["git"]
    xcf = summary["xcframework"]
    provenance = xcf.get("provenance", "unrecorded")
    reasons = list(summary.get("provisional_reasons") or [])
    if provenance == "unrecorded":
        reasons.append("XCFramework provenance not recorded (build summary predates XCFramework stamps)")
    if not summary.get("baseline_registered") and not summary.get("engine_inputs_identical_to_baseline"):
        reasons.append("HEAD is not the registered baseline commit and its engine inputs were not checked against it")
    return {
        "git_sha": git["sha"],
        "git_dirty": git["engine_dirty"],
        "dirty_paths": git["engine_dirty_paths"],
        "suite_dirty": git["suite_dirty"],
        "baseline_registered": summary["baseline_registered"],
        "baseline_sha": summary.get("baseline_sha"),
        # suite-spec (official), local (gitignored registry) or candidate; absent in older summaries.
        "baseline_source": summary.get("baseline_source"),
        "xcframework_profile": xcf["profile"],
        "xcframework_profile_source": xcf["profile_source"],
        "xcframework_provenance": provenance,
        "xcframework_built_from_sha": xcf.get("built_from_sha"),
        "lto_check": xcf["lto_check"],
        "built_utc": summary.get("built_utc"),
        "app": app,
        "app_fingerprint": api.rust_app_fingerprint(summary, app),
        "provisional": bool(reasons),
        "provisional_reasons": reasons,
        **({"candidate": summary["candidate"]} if summary.get("candidate") else {}),
    }


def rust_engine_version(summary: dict[str, Any]) -> str:
    api = facade()
    git = summary["git"]
    provenance = summary["xcframework"].get("provenance", "unrecorded")
    suffix = ("-dirty" if git["engine_dirty"] else "") + ("" if provenance in api.VERIFIED_XCFRAMEWORK else "-unverified")
    candidate = summary.get("candidate") or {}
    if candidate.get("engine_diff_sha256"):
        # Two candidates on one base differ by their engine diff.
        suffix += f"-candidate-{str(candidate['engine_diff_sha256'])[:12]}"
    return f"{summary.get('engine_crate_version', 'unknown')}-{git['sha'][:12]}{suffix}"


def unity_build_info(shell: bool, summary_path: Path | None = None, variant: str | None = None) -> dict[str, Any]:
    """Engine version, build configuration and `build` block of a Unity run, from the Unity build
    summary. `build.build_id` is the fingerprint of the built app (`build_unity_ios.app_fingerprint`),
    "unknown" for a summary that predates it; the visual-equivalence gate binds to it.
    `build.renderer_variant` is that of the app (`variant`, default forward); compare refuses a
    run whose variant is not its scene's (unity_variants.variant_problems)."""
    api = facade()
    try:
        summary = json.loads((summary_path or api.UNITY_SUMMARY_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        summary = {}
    frozen = summary.get("frozen_config") or {}
    version = (
        f"{frozen['unity_version']}-urp{frozen['urp_version']}"
        if frozen.get("unity_version") and frozen.get("urp_version")
        else api.UNITY_DEFAULT_ENGINE_VERSION
    )
    name = "UnityBenchShell" if shell else "UnityBench"
    want = variant or api.unity_variants.FORWARD
    entry = next(
        (
            b
            for b in summary.get("builds") or []
            if isinstance(b, dict)
            and b.get("name") == name
            and (shell or api.unity_variants.entry_variant(b) == want)
        ),
        {},
    )
    return {
        "engine_version": version,
        "build_configuration": api.UNITY_BUILD_CONFIGURATION,
        "build": {
            "build_id": entry.get("app_fingerprint") or "unknown",
            "app": name,
            "built_utc": entry.get("built_utc") or summary.get("built_utc"),
            "renderer_variant": api.unity_variants.entry_variant(entry) if entry else want,
            "bundle_id": entry.get("bundle_id") or (api.UNITY_SHELL_BUNDLE_ID if shell else api.unity_variants.bundle_id(want)),
        },
    }
