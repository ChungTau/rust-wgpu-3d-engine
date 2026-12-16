"""Analyze Release .app, .xcarchive, App Thinning Size Report, and linker maps."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def parse_linkmap(map_path: Path) -> dict[str, Any]:
    """Parse ld64 `-Wl,-map` file and aggregate section bytes by object archive / library."""
    if not map_path.is_file():
        return {"available": False, "path": str(map_path)}

    files: dict[str, str] = {}
    in_obj = False
    in_sec = False
    totals_by_lib: dict[str, int] = defaultdict(int)
    text_by_lib: dict[str, int] = defaultdict(int)

    with map_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("# Object files:"):
                in_obj = True
                in_sec = False
                continue
            if line.startswith("# Sections:"):
                in_obj = False
                continue
            if line.startswith("# Symbols:"):
                in_obj = False
                in_sec = True
                continue
            if in_obj:
                m = re.match(r"^\[\s*(\d+)\]\s+(.+)$", line)
                if m:
                    files[m.group(1)] = m.group(2).strip()
            elif in_sec:
                # Format: 0x100004000 0x00000120 [ 12] _symbol
                m = re.match(r"^0x[0-9A-Fa-f]+\s+0x([0-9A-Fa-f]+)\s+\[\s*(\d+)\]\s+(.+)$", line)
                if m:
                    sz = int(m.group(1), 16)
                    fid = m.group(2)
                    sym = m.group(3)
                    obj_name = files.get(fid, "unknown")
                    lib_key = _classify_object(obj_name, sym)
                    totals_by_lib[lib_key] += sz
                    if not sym.startswith("literal") and not sym.startswith("cstring"):
                        text_by_lib[lib_key] += sz

    sorted_libs = sorted(totals_by_lib.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "available": True,
        "path": str(map_path),
        "total_mapped_bytes": sum(totals_by_lib.values()),
        "top_contributors": [
            {"bucket": k, "bytes": v, "mib": round(v / (1024 * 1024), 4)} for k, v in sorted_libs[:20]
        ],
    }


def _classify_object(obj_name: str, sym: str) -> str:
    if "libWGPU3DEngineFFI.a(" in obj_name:
        inner = obj_name.split("(", 1)[1].rstrip(")")
        crate = inner.split("-", 1)[0]
        return f"rust:{crate}"
    if "WGPU3DEngine" in obj_name:
        return "swift:WGPU3DEngine"
    if "WGPU3DBench" in obj_name:
        return "app:WGPU3DBench"
    if "/usr/lib/swift" in obj_name or "libswift" in obj_name:
        return "apple:swift_runtime"
    if obj_name == "linker synthesized":
        return "linker_synthesized"
    return Path(obj_name).name.split("(")[0]


def parse_thinning_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": str(path)}
    text = path.read_text(encoding="utf-8", errors="replace")
    variants: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Variant:"):
            if current:
                variants.append(current)
            current = {"variant": s.split(":", 1)[1].strip()}
        elif current is not None and s.startswith("App size:"):
            current["raw_app_size"] = s.split(":", 1)[1].strip()
        elif current is not None and s.startswith("App + On Demand Resources size:"):
            current["raw_total_size"] = s.split(":", 1)[1].strip()
    if current:
        variants.append(current)
    return {"available": True, "path": str(path), "raw_text": text, "variants": variants}


def inspect_app(app_path: Path, exe_name: str) -> dict[str, Any]:
    if not app_path.is_dir():
        return {"exists": False, "path": str(app_path)}
    exe_path = app_path / exe_name
    assets_dir = app_path / "GeneratedAssets"
    total_bytes = dir_size_bytes(app_path)
    exe_bytes = exe_path.stat().st_size if exe_path.is_file() else 0
    assets_bytes = dir_size_bytes(assets_dir)
    # Zip compressed estimate (clearly labeled as local zip, NOT App Store thinning)
    return {
        "exists": True,
        "path": str(app_path),
        "total_bundle_bytes": total_bytes,
        "total_bundle_mib": round(total_bytes / (1024 * 1024), 3),
        "executable_bytes": exe_bytes,
        "executable_mib": round(exe_bytes / (1024 * 1024), 3),
        "generated_assets_bytes": assets_bytes,
        "generated_assets_mib": round(assets_bytes / (1024 * 1024), 3),
        "app_without_assets_bytes": total_bytes - assets_bytes,
        "app_without_assets_mib": round((total_bytes - assets_bytes) / (1024 * 1024), 3),
    }


def inspect_archive_crates(archive_path: Path) -> dict[str, Any]:
    """Summarize static archive object sizes grouped by crate name (before dead-code stripping)."""
    if not archive_path.is_file():
        return {"available": False}
    proc = subprocess.run(["ar", "-tv", str(archive_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"available": False}
    crates: dict[str, int] = defaultdict(int)
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 8:
            try:
                sz = int(parts[2])
            except ValueError:
                continue
            obj = parts[-1]
            if obj.startswith("__.SYMDEF"):
                continue
            crate = obj.split("-", 1)[0].split(".", 1)[0]
            crates[crate] += sz
    top = sorted(crates.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "available": True,
        "archive_bytes": archive_path.stat().st_size,
        "total_member_bytes": sum(crates.values()),
        "top_crates": [{"crate": k, "bytes": v, "mib": round(v / (1024 * 1024), 4)} for k, v in top[:25]],
    }


def inspect_macho_segments(exe_path: Path) -> dict[str, Any]:
    if not exe_path.is_file():
        return {"available": False}
    proc = subprocess.run(["size", "-m", str(exe_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"available": False}
    segments: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"^Segment\s+(__[A-Z_]+):\s+(\d+)", line.strip())
        if m:
            segments[m.group(1)] = int(m.group(2))
    return {"available": True, "segments_bytes": segments}


def inspect_unity_app(app_path: Path | None) -> dict[str, Any]:
    if app_path is None or not app_path.is_dir():
        return {"exists": False, "path": str(app_path) if app_path else None}
    info_plist = app_path / "Info.plist"
    exe_name = app_path.stem
    if info_plist.is_file():
        import plistlib

        try:
            with info_plist.open("rb") as fh:
                plist = plistlib.load(fh)
            exe_name = str(plist.get("CFBundleExecutable") or exe_name)
        except Exception:
            pass
    exe_path = app_path / exe_name
    fw_path = app_path / "Frameworks" / "UnityFramework.framework" / "UnityFramework"
    assets_dir = app_path / "Data" / "Raw" / "Generated"
    total_bytes = dir_size_bytes(app_path)
    exe_bytes = exe_path.stat().st_size if exe_path.is_file() else 0
    fw_bytes = fw_path.stat().st_size if fw_path.is_file() else 0
    assets_bytes = dir_size_bytes(assets_dir)
    return {
        "exists": True,
        "path": str(app_path),
        "total_bundle_bytes": total_bytes,
        "total_bundle_mib": round(total_bytes / (1024 * 1024), 3),
        "executable_bytes": exe_bytes,
        "executable_mib": round(exe_bytes / (1024 * 1024), 3),
        "unity_framework_bytes": fw_bytes,
        "unity_framework_mib": round(fw_bytes / (1024 * 1024), 3),
        "code_binaries_bytes": exe_bytes + fw_bytes,
        "code_binaries_mib": round((exe_bytes + fw_bytes) / (1024 * 1024), 3),
        "generated_assets_bytes": assets_bytes,
        "generated_assets_mib": round(assets_bytes / (1024 * 1024), 3),
        "app_without_assets_bytes": total_bytes - assets_bytes,
        "app_without_assets_mib": round((total_bytes - assets_bytes) / (1024 * 1024), 3),
        "macho_segments_unity_framework": inspect_macho_segments(fw_path),
    }


def collect_size_report(out_root: Path = OUT_ROOT) -> dict[str, Any]:
    builds = out_root / "builds"
    products = builds / "DerivedData" / "Build" / "Products" / "Release-iphoneos"
    shell_info = inspect_app(products / "WGPU3DBenchShell.app", "WGPU3DBenchShell")
    bench_info = inspect_app(products / "WGPU3DBench.app", "WGPU3DBench")

    # Link map discovery
    linkmap_candidates = list((builds / "DerivedData").rglob("WGPU3DBench-LinkMap*.txt"))
    linkmap_info = parse_linkmap(linkmap_candidates[0]) if linkmap_candidates else {"available": False}

    # App Thinning reports
    shell_thin = parse_thinning_report(builds / "exports" / "WGPU3DBenchShell" / "App Thinning Size Report.txt")
    bench_thin = parse_thinning_report(builds / "exports" / "WGPU3DBench" / "App Thinning Size Report.txt")

    # XCFramework slice sizes + crate breakdown + Mach-O segments
    xc_path = REPO_ROOT / "build" / "WGPU3DEngineFFI.xcframework" / "ios-arm64" / "libWGPU3DEngineFFI.a"
    xc_bytes = xc_path.stat().st_size if xc_path.is_file() else None
    archive_crates = inspect_archive_crates(xc_path)
    shell_segments = inspect_macho_segments(products / "WGPU3DBenchShell.app" / "WGPU3DBenchShell")
    bench_segments = inspect_macho_segments(products / "WGPU3DBench.app" / "WGPU3DBench")

    # Unity U0 inspection
    u_shell_apps = sorted((builds / "DerivedData-unity-shell" / "Build" / "Products" / "Release-iphoneos").glob("*.app"))
    u_full_apps = sorted((builds / "DerivedData-unity" / "Build" / "Products" / "Release-iphoneos").glob("*.app"))
    u_shell_info = inspect_unity_app(u_shell_apps[0] if u_shell_apps else None)
    u_full_info = inspect_unity_app(u_full_apps[0] if u_full_apps else None)
    u_shell_thin = parse_thinning_report(builds / "exports" / "UnityBenchShell" / "App Thinning Size Report.txt")
    u_full_thin = parse_thinning_report(builds / "exports" / "UnityBench" / "App Thinning Size Report.txt")

    if u_full_info.get("exists") or u_shell_info.get("exists"):
        unity_u0: dict[str, Any] = {
            "status": "PASS",
            "unity_shell_s00": u_shell_info,
            "unity_bench_full": u_full_info,
            "thinning_shell_s00": u_shell_thin,
            "thinning_bench_full": u_full_thin,
        }
    else:
        unity_u0 = {"status": "BLOCKED", "reason": "Unity iOS Xcode archive/app not built yet."}

    report = {
        "rust_shell_s00": shell_info,
        "rust_bench_full": bench_info,
        "macho_segments_s00": shell_segments,
        "macho_segments_full": bench_segments,
        "xcframework_ios_arm64_static_lib_bytes": xc_bytes,
        "xcframework_ios_arm64_static_lib_mib": round(xc_bytes / (1024 * 1024), 3) if xc_bytes else None,
        "archive_crate_breakdown_unstripped_pre_deadstrip": archive_crates,
        "linkmap": linkmap_info,
        "thinning_shell_s00": shell_thin,
        "thinning_bench_full": bench_thin,
        "unity_u0": unity_u0,
    }
    (builds / "size-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Release app size and linker maps.")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    rep = collect_size_report(args.out_root)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
