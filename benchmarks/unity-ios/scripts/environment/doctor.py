"""Environment and toolchain discovery for the iOS vs Unity benchmark suite."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ENV = REPO_ROOT / "out" / "unity-ios-phase0" / "environment"


def _run(cmd: list[str], timeout: int = 15) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return proc.returncode, out
    except Exception as exc:
        return -1, str(exc)


def _redact_secrets(text: str) -> str:
    text = re.sub(r"\b[0-9A-F]{40}\b", "<CERT_HASH_REDACTED>", text)
    text = re.sub(r"\([A-Z0-9]{10}\)", "(<TEAM_REDACTED>)", text)
    return text


def discover_unity() -> dict[str, Any]:
    candidates: list[Path] = []
    env_path = os.environ.get("UNITY_EDITOR_PATH")
    if env_path:
        candidates.append(Path(env_path))
    hub_root = Path("/Applications/Unity/Hub/Editor")
    if hub_root.is_dir():
        for child in sorted(hub_root.iterdir()):
            exe = child / "Unity.app" / "Contents" / "MacOS" / "Unity"
            if exe.is_file():
                candidates.append(exe)
    direct = Path("/Applications/Unity/Unity.app/Contents/MacOS/Unity")
    if direct.is_file():
        candidates.append(direct)

    installed: list[dict[str, Any]] = []
    for exe in candidates:
        version_guess = exe.parents[3].name if "Hub/Editor" in str(exe) else "unknown"
        ios_support = (
            (exe.parents[3] / "PlaybackEngines" / "iOSSupport").is_dir()
            or (exe.parents[2] / "PlaybackEngines" / "iOSSupport").is_dir()
        )
        il2cpp_dir = (
            (exe.parents[1] / "Resources" / "Scripting" / "il2cpp").is_dir()
            or (exe.parents[1] / "il2cpp").is_dir()
            or (exe.parents[2] / "il2cpp").is_dir()
        )
        installed.append(
            {
                "path": str(exe),
                "version": version_guess,
                "ios_build_support": ios_support,
                "il2cpp_support": il2cpp_dir,
            }
        )

    preferred = next((u for u in installed if u["version"] == "6000.7.0f1"), None)
    return {
        "unity_hub_installed": Path("/Applications/Unity Hub.app").exists(),
        "installed_editors": installed,
        "preferred_version": "6000.7.0f1",
        "preferred_available": preferred is not None,
        "ready_for_ios_build": preferred is not None and preferred["ios_build_support"] and preferred["il2cpp_support"],
    }


def discover_devices() -> dict[str, Any]:
    rc, raw = _run(["xcrun", "devicectl", "list", "devices"], timeout=15)
    physical: list[dict[str, str]] = []
    simulated_count = 0
    if rc == 0:
        for line in raw.splitlines():
            if "physical" in line:
                parts = re.split(r"\s{2,}", line.strip())
                if len(parts) >= 4:
                    # Do not record raw UDID in tracked files; store sanitized summary + detail lookup
                    name = parts[0]
                    udid_col = next((p for p in parts if "(UDID)" in p), "")
                    udid = udid_col.replace("(UDID)", "").strip()
                    state = next((p for p in parts[1:] if any(k in p for k in ("available", "unavailable", "connected"))), "unknown")
                    model = next((p for p in parts[1:] if "iPhone" in p or "iPad" in p), "unknown")
                    entry: dict[str, str] = {"name": name, "state": state, "model": model}
                    if udid and (state.startswith("available") or state.startswith("connected")):
                        d_rc, d_out = _run(["xcrun", "devicectl", "device", "info", "details", "--device", udid], timeout=15)
                        if d_rc == 0:
                            for field, key in [
                                ("osVersionNumber", "os_version"),
                                ("osBuildUpdate", "os_build"),
                                ("productType", "product_type"),
                                ("cpuArchitecture", "arch"),
                                ("hardwareModel", "hardware_model"),
                                ("developerModeStatus", "developer_mode"),
                                ("tunnelState", "tunnel_state"),
                            ]:
                                m = re.search(rf"{field}:\s*(.+)", d_out)
                                if m:
                                    entry[key] = m.group(1).strip()
                    physical.append(entry)
            elif "simulated" in line:
                simulated_count += 1
    return {
        "devicectl_available": shutil.which("devicectl") is not None,
        "physical_devices": physical,
        "simulated_device_count": simulated_count,
        "available_physical_count": sum(1 for d in physical if d.get("state", "").startswith(("available", "connected"))),
    }


def collect_audit() -> dict[str, Any]:
    _, macos_ver = _run(["sw_vers", "-productVersion"])
    _, macos_build = _run(["sw_vers", "-buildVersion"])
    _, mem_bytes_str = _run(["sysctl", "-n", "hw.memsize"])
    _, disk_line = _run(["df", "-h", str(REPO_ROOT)])
    _, xcode_ver = _run(["xcodebuild", "-version"])
    _, xcode_sel = _run(["xcode-select", "-p"])
    _, ios_sdk = _run(["xcrun", "--sdk", "iphoneos", "--show-sdk-version"])
    _, rustc_ver = _run(["rustc", "--version"])
    _, cargo_ver = _run(["cargo", "--version"])
    _, rust_targets = _run(["rustup", "target", "list", "--installed"])
    _, swift_ver = _run(["swift", "--version"])
    _, xctrace_templates = _run(["xcrun", "xctrace", "list", "templates"])
    _, signing_raw = _run(["security", "find-identity", "-v", "-p", "codesigning"])
    _, sim_runtimes = _run(["xcrun", "simctl", "list", "runtimes"])

    unity = discover_unity()
    devices = discover_devices()

    identities = []
    for line in signing_raw.splitlines():
        if '"' in line and "Apple Development" in line:
            identities.append(_redact_secrets(line.strip()))

    blockers: list[str] = []
    if not unity["preferred_available"]:
        blockers.append(
            "Unity 6.7 LTS (6000.7.0f1) with iOS Build Support & IL2CPP is not installed; Unity U0 builds and measurements are BLOCKED."
        )
    elif not unity["ready_for_ios_build"]:
        pref = next(u for u in unity["installed_editors"] if u["version"] == "6000.7.0f1")
        missing_mods = []
        if not pref["ios_build_support"]:
            missing_mods.append("iOS Build Support (PlaybackEngines/iOSSupport)")
        if not pref["il2cpp_support"]:
            missing_mods.append("IL2CPP")
        blockers.append(
            f"Unity 6.7 LTS (6000.7.0f1) is installed, but missing {' and '.join(missing_mods)}; Unity U0 iOS export is BLOCKED."
        )
    if devices["available_physical_count"] == 0:
        blockers.append("No paired available physical iOS device detected.")

    audit: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "macos_version": macos_ver,
            "macos_build": macos_build,
            "architecture": platform.machine(),
            "memory_bytes": int(mem_bytes_str) if mem_bytes_str.isdigit() else None,
            "disk_df": disk_line.splitlines()[-1] if disk_line else "",
        },
        "apple_toolchain": {
            "xcode": xcode_ver.replace("\n", " "),
            "xcode_select": xcode_sel,
            "ios_sdk_version": ios_sdk,
            "swift_version": swift_ver.splitlines()[0] if swift_ver else "",
            "xcodegen": shutil.which("xcodegen"),
            "xctrace": shutil.which("xctrace"),
            "xctrace_templates": [
                line.strip()
                for line in xctrace_templates.splitlines()
                if line.strip() and not line.startswith("==")
            ],
            "simulator_runtimes": [line.strip() for line in sim_runtimes.splitlines() if "iOS" in line],
        },
        "rust_toolchain": {
            "rustc": rustc_ver,
            "cargo": cargo_ver,
            "installed_targets": [t.strip() for t in rust_targets.splitlines() if t.strip()],
        },
        "signing": {
            "codesign_identities_count": len(identities),
            "identities_redacted": identities,
        },
        "devices": devices,
        "unity": unity,
        "python": {
            "version": platform.python_version(),
            "modules": {
                m: (__import__("importlib.util").util.find_spec(m) is not None)
                for m in ("numpy", "PIL", "scipy", "pytest")
            },
        },
        "blockers": blockers,
    }
    return audit


def run_doctor(save: bool = True) -> dict[str, Any]:
    audit = collect_audit()
    if save:
        OUT_ENV.mkdir(parents=True, exist_ok=True)
        out_file = OUT_ENV / "doctor.json"
        out_file.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = run_doctor(save=True)
    print(json.dumps(result, indent=2))
