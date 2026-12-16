"""Build and export the Unity 6.7 LTS (6000.7.0f1) URP iOS reference apps (`UnityBenchShell` and `UnityBench`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR / "environment") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "environment"))
if str(SCRIPTS_DIR / "build") not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR / "build"))

from build_rust_ios import discover_available_device_udid, discover_team_id  # noqa: E402
from doctor import discover_unity  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
UNITY_DIR = BENCH_ROOT / "unity"
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
UNITY_XCODE_OUT = BUILDS_DIR / "unity-xcode"
UNITY_SHELL_XCODE_OUT = BUILDS_DIR / "unity-xcode-shell"

UNITY_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity"
UNITY_SHELL_BUNDLE_ID = "com.wgpu3d.bench.phase0.unity.shell"


def stage_unity_assets(include_assets: bool = True) -> None:
    dest = UNITY_DIR / "Assets" / "StreamingAssets" / "Generated"
    meta = UNITY_DIR / "Assets" / "StreamingAssets" / "Generated.meta"
    if dest.exists():
        shutil.rmtree(dest)
    if meta.is_file():
        meta.unlink()
    if include_assets:
        if not (MANIFESTS_DIR / "index.json").is_file():
            raise RuntimeError(f"Generated manifests missing in {MANIFESTS_DIR}. Run `benchmark generate-scenes` first.")
        shutil.copytree(MANIFESTS_DIR, dest)


def app_fingerprint(app_path: Path) -> str | None:
    """SHA-256 over every file of a built .app (relative path and contents, in path order): the
    identity of one Unity build. Runs record it (`build.build_id`) and the visual-equivalence gate
    binds to it, so a gate made from another Unity build's screenshots is rejected."""
    if not app_path.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(p for p in app_path.rglob("*") if p.is_file() and not p.is_symlink()):
        h.update(str(f.relative_to(app_path)).encode("utf-8") + b"\0")
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def _write_summary(payload: dict[str, Any]) -> None:
    out_path = BUILDS_DIR / "unity-build-summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _run_unity_export(editor_path: str, method: str, xcode_out: Path, log_path: Path, prepare_only: bool = False) -> int:
    if not prepare_only:
        xcode_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        editor_path,
        "-batchmode",
        "-nographics",
        "-quit",
        "-projectPath",
        str(UNITY_DIR),
    ]
    if not prepare_only:
        cmd.extend(["-buildTarget", "iOS"])
    cmd.extend(["-executeMethod", method, "-logFile", str(log_path)])
    env = dict(os.environ, BENCH_UNITY_XCODE_OUT=str(xcode_out))
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def _patch_unity_info_plist(xcode_dir: Path) -> None:
    info_plist = xcode_dir / "Info.plist"
    if not info_plist.is_file():
        return
    with info_plist.open("rb") as fh:
        plist = plistlib.load(fh)
    plist["CADisableMinimumFrameDurationOnPhone"] = True
    plist["CADisableMinimumFrameDuration"] = True
    plist["UIStatusBarHidden"] = True
    plist["UIViewControllerBasedStatusBarAppearance"] = False
    with info_plist.open("wb") as fh:
        plistlib.dump(plist, fh)


def _build_and_archive_unity_xcode(
    name: str,
    bundle_id: str,
    xcode_dir: Path,
    derived_dir: Path,
    team_id: str | None,
    device_udid: str | None,
    archive: bool = True,
) -> dict[str, Any]:
    proj = xcode_dir / "Unity-iPhone.xcodeproj"
    if not proj.exists():
        raise FileNotFoundError(f"Exported Unity Xcode project not found: {proj}")
    _patch_unity_info_plist(xcode_dir)
    derived_dir.mkdir(parents=True, exist_ok=True)
    dest = f"platform=iOS,id={device_udid}" if device_udid else "generic/platform=iOS"
    common = [
        "xcodebuild",
        "-project",
        str(proj),
        "-scheme",
        "Unity-iPhone",
        "-configuration",
        "Release",
        "-destination",
        dest,
        "-derivedDataPath",
        str(derived_dir),
    ]
    if team_id:
        common.extend([f"DEVELOPMENT_TEAM={team_id}", "CODE_SIGN_STYLE=Automatic"])
    else:
        common.append("CODE_SIGNING_ALLOWED=NO")

    subprocess.run(common + ["build"], cwd=xcode_dir, check=True)
    products_dir = derived_dir / "Build" / "Products" / "Release-iphoneos"
    apps = sorted(products_dir.glob("*.app"))
    app_path = apps[0] if apps else (products_dir / "Unity-iPhone.app")

    info: dict[str, Any] = {
        "name": name,
        "bundle_id": bundle_id,
        "configuration": "Release",
        "xcode_dir": str(xcode_dir),
        "derived_dir": str(derived_dir),
        "app_path": str(app_path),
        "app_exists": app_path.exists(),
        "app_fingerprint": app_fingerprint(app_path),
    }

    if archive and team_id:
        archive_path = BUILDS_DIR / "archives" / f"{name}.xcarchive"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if archive_path.exists():
            shutil.rmtree(archive_path)
        subprocess.run(
            [
                "xcodebuild",
                "-project",
                str(proj),
                "-scheme",
                "Unity-iPhone",
                "-configuration",
                "Release",
                "-destination",
                "generic/platform=iOS",
                "-derivedDataPath",
                str(derived_dir),
                "-archivePath",
                str(archive_path),
                f"DEVELOPMENT_TEAM={team_id}",
                "CODE_SIGN_STYLE=Automatic",
                "archive",
            ],
            cwd=xcode_dir,
            check=True,
        )
        info["archive_path"] = str(archive_path)

        export_dir = BUILDS_DIR / "exports" / name
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        opts_plist = export_dir / "ExportOptions.plist"
        auto_opts = {
            "method": "debugging",
            "signingStyle": "automatic",
            "teamID": team_id,
            "thinning": "<thin-for-all-variants>",
            "compileBitcode": False,
        }
        with opts_plist.open("wb") as fh:
            plistlib.dump(auto_opts, fh)
        exp_proc = subprocess.run(
            [
                "xcodebuild",
                "-exportArchive",
                "-archivePath",
                str(archive_path),
                "-exportPath",
                str(export_dir),
                "-exportOptionsPlist",
                str(opts_plist),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if exp_proc.returncode != 0:
            manual_opts = {
                "method": "debugging",
                "signingStyle": "manual",
                "teamID": team_id,
                "provisioningProfiles": {bundle_id: "iOS Team Provisioning Profile: *"},
                "thinning": "<thin-for-all-variants>",
                "compileBitcode": False,
            }
            with opts_plist.open("wb") as fh:
                plistlib.dump(manual_opts, fh)
            exp_proc = subprocess.run(
                [
                    "xcodebuild",
                    "-exportArchive",
                    "-archivePath",
                    str(archive_path),
                    "-exportPath",
                    str(export_dir),
                    "-exportOptionsPlist",
                    str(opts_plist),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        thinning_report = export_dir / "App Thinning Size Report.txt"
        info["export_exit_code"] = exp_proc.returncode
        info["thinning_report_path"] = str(thinning_report) if thinning_report.is_file() else None
        if exp_proc.returncode != 0:
            info["export_error"] = (exp_proc.stdout + "\n" + exp_proc.stderr)[-1200:]
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Unity 6.7 LTS iOS reference apps.")
    parser.add_argument("--renderer-variant", choices=["forward", "forward_plus"], default="forward")
    parser.add_argument("--allow-any-unity-version", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-unity-export", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args()

    unity = discover_unity()
    if not unity["installed_editors"]:
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": "Unity Hub / Unity 6000.7.0f1 is not installed on this host.",
                "required_version": "6000.7.0f1",
                "required_modules": ["iOS Build Support", "IL2CPP"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    preferred = next((u for u in unity["installed_editors"] if u["version"] == "6000.7.0f1"), None)
    selected = preferred or (unity["installed_editors"][0] if args.allow_any_unity_version else None)
    if selected is None:
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": "Required Unity 6000.7.0f1 not found. Pass --allow-any-unity-version to label another version separately.",
                "installed_editors": unity["installed_editors"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    if not args.prepare_only and not args.skip_unity_export and (not selected["ios_build_support"] or not selected["il2cpp_support"]):
        missing = []
        if not selected["ios_build_support"]:
            missing.append("iOS Build Support (PlaybackEngines/iOSSupport)")
        if not selected["il2cpp_support"]:
            missing.append("IL2CPP")
        _write_summary(
            {
                "status": "BLOCKED",
                "reason": f"Unity {selected['version']} is installed at {selected['path']}, but missing: {', '.join(missing)}.",
                "editor": selected,
                "required_modules": ["iOS Build Support", "IL2CPP"],
                "project_path": str(UNITY_DIR),
            }
        )
        return 3

    BUILDS_DIR.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        stage_unity_assets(include_assets=True)
        log_path = BUILDS_DIR / "unity-prepare.log"
        rc = _run_unity_export(selected["path"], "WGPU3DBench.Editor.BenchmarkBuild.PrepareProjectAssets", UNITY_XCODE_OUT, log_path, prepare_only=True)
        _write_summary({"status": "PASS" if rc == 0 else "FAIL", "mode": "prepare_only", "returncode": rc, "editor": selected, "log_path": str(log_path)})
        return rc

    if not args.skip_unity_export:
        # 1. Export S00 minimal shell without StreamingAssets/Generated
        stage_unity_assets(include_assets=False)
        rc_shell = _run_unity_export(selected["path"], "WGPU3DBench.Editor.BenchmarkBuild.BuildShellS00", UNITY_SHELL_XCODE_OUT, BUILDS_DIR / "unity-shell-export.log")
        if rc_shell != 0:
            _write_summary({"status": "FAIL", "stage": "unity_shell_export", "returncode": rc_shell, "log_path": str(BUILDS_DIR / "unity-shell-export.log")})
            return rc_shell

        # 2. Export full benchmark app with all StreamingAssets/Generated
        stage_unity_assets(include_assets=True)
        method = (
            "WGPU3DBench.Editor.BenchmarkBuild.BuildForwardPlusVariant"
            if args.renderer_variant == "forward_plus"
            else "WGPU3DBench.Editor.BenchmarkBuild.BuildBenchmarkIOS"
        )
        rc_full = _run_unity_export(selected["path"], method, UNITY_XCODE_OUT, BUILDS_DIR / "unity-batch-export.log")
        if rc_full != 0:
            _write_summary({"status": "FAIL", "stage": "unity_bench_export", "returncode": rc_full, "log_path": str(BUILDS_DIR / "unity-batch-export.log")})
            return rc_full

    team_id = discover_team_id()
    device_udid = discover_available_device_udid()
    builds = [
        _build_and_archive_unity_xcode(
            name="UnityBenchShell",
            bundle_id=UNITY_SHELL_BUNDLE_ID,
            xcode_dir=UNITY_SHELL_XCODE_OUT,
            derived_dir=BUILDS_DIR / "DerivedData-unity-shell",
            team_id=team_id,
            device_udid=device_udid,
            archive=not args.no_archive,
        ),
        _build_and_archive_unity_xcode(
            name="UnityBench",
            bundle_id=UNITY_BUNDLE_ID,
            xcode_dir=UNITY_XCODE_OUT,
            derived_dir=BUILDS_DIR / "DerivedData-unity",
            team_id=team_id,
            device_udid=device_udid,
            archive=not args.no_archive,
        ),
    ]

    frozen = {
        "baseline_id": "U0",
        "unity_version": selected["version"],
        "urp_version": "17.7.0",
        "renderer_variant": args.renderer_variant,
        "graphics_api": "Metal",
        "scripting_backend": "IL2CPP",
        "architecture": "ARM64",
        "configuration": "Release-NonDevelopment",
        "color_space": "Linear",
        "msaa": 4,
        "render_scale": 1.0,
        "hdr": False,
        "srp_batcher": True,
        "managed_stripping": "High",
        "strip_engine_code": True,
        "on_demand_rendering_idle_interval": 60,
    }
    (BUILDS_DIR / "unity-u0-frozen-config.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    _write_summary(
        {
            "status": "PASS",
            "built_utc": datetime.now(timezone.utc).isoformat(),
            "editor": selected,
            "frozen_config": frozen,
            "builds": builds,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
