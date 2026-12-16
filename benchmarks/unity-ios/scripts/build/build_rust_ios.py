"""Build and archive the Rust iOS benchmark apps (`WGPU3DBenchShell` and `WGPU3DBench`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import plistlib
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
if str(BENCH_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT / "scripts" / "analysis"))

import baselines  # noqa: E402

RUST_IOS_DIR = BENCH_ROOT / "rust-ios"
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
BUILD_SUMMARY_PATH = BUILDS_DIR / "rust-build-summary.json"
XCFRAMEWORK_SCRIPT = REPO_ROOT / "tools" / "build" / "build-xcframework.sh"
XCFRAMEWORK_DIR = REPO_ROOT / "build" / "WGPU3DEngineFFI.xcframework"
XCFRAMEWORK_DEVICE_ARCHIVE = XCFRAMEWORK_DIR / "ios-arm64" / "libWGPU3DEngineFFI.a"
# Written by this script next to the build summary each time it builds the XCFramework; read by
# --skip-xcframework to tie a reused XCFramework to the commit it was built from.
XCFRAMEWORK_STAMP_PATH = BUILDS_DIR / "xcframework-stamp.json"
XCFRAMEWORK_STAMP_SCHEMA = "w3d-unity-ios/xcframework-stamp"
SUITE_SPEC = BENCH_ROOT / "shared" / "manifests" / "suite-spec.json"
# The suite itself (its changes never reach the engine binary).
SUITE_PATHSPEC = "benchmarks"
# Engine inputs: a change here can change the XCFramework or the Swift package the apps link, so it
# makes a build `engine_dirty` and separates two commits' engines. Everything else (docs/,
# CHANGELOG.md, README.md, benchmarks/, examples/, other tools/) does not. Untracked files count.
ENGINE_INPUT_DIRS = ("crates/", "include/", "swift/", "vendor/", "shaders/", "tools/build/", ".cargo/")
ENGINE_INPUT_FILES = ("Cargo.toml", "Cargo.lock", "Package.swift")
ENGINE_INPUT_PREFIXES = ("rust-toolchain",)  # rust-toolchain, rust-toolchain.toml


def discover_team_id() -> str | None:
    """Discover Apple Development Team ID dynamically from certificate OU or installed wildcard profile."""
    # First inspect installed wildcard provisioning profiles for TeamIdentifier matching our signing identity
    for base in (
        Path.home() / "Library/Developer/Xcode/UserData/Provisioning Profiles",
        Path.home() / "Library/MobileDevice/Provisioning Profiles",
    ):
        if not base.is_dir():
            continue
        for prof in sorted(base.glob("*.mobileprovision")):
            proc = subprocess.run(["security", "cms", "-D", "-i", str(prof)], capture_output=True, check=False)
            if proc.returncode != 0:
                continue
            try:
                data = plistlib.loads(proc.stdout)
                app_id = data.get("Entitlements", {}).get("application-identifier", "")
                teams = data.get("TeamIdentifier", [])
                if app_id.endswith(".*") and teams:
                    return str(teams[0])
            except Exception:
                continue

    # Fallback: read OU from the Apple Development certificate in Keychain
    cert_proc = subprocess.run(
        ["security", "find-certificate", "-c", "Apple Development", "-p"],
        capture_output=True,
        check=False,
    )
    if cert_proc.returncode == 0 and cert_proc.stdout:
        x509 = subprocess.run(
            ["openssl", "x509", "-noout", "-subject"],
            input=cert_proc.stdout,
            capture_output=True,
            text=True,
            check=False,
        )
        m = re.search(r"OU=([A-Z0-9]{10})", x509.stdout)
        if m:
            return m.group(1)
    return None


def discover_available_device_udid() -> str | None:
    proc = subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if "physical" in line and "unavailable" not in line and ("available" in line or "connected" in line):
            m = re.search(r"([0-9A-Fa-f-]{20,})\s+\(UDID\)", line)
            if m:
                return m.group(1)
    return None


def stage_assets() -> None:
    if not (MANIFESTS_DIR / "index.json").is_file():
        raise RuntimeError(f"Generated manifests not found in {MANIFESTS_DIR}. Run `benchmark generate-scenes` first.")
    dest = RUST_IOS_DIR / "GeneratedAssets"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(MANIFESTS_DIR, dest)


def _git(*args: str, repo: Path = REPO_ROOT) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return proc.stdout


def _git_ok(*args: str, repo: Path = REPO_ROOT) -> tuple[bool, str]:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return proc.returncode == 0, proc.stdout


def parse_porcelain(text: str) -> list[str]:
    """Paths of `git status --porcelain` output (v1), renames as their new path."""
    paths = []
    for line in text.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        paths.append(path.strip('"'))
    return paths


def is_engine_input(path: str) -> bool:
    """Whether a repository-relative path is an engine input (see ENGINE_INPUT_DIRS)."""
    p = path.strip('"')
    if p.startswith("./"):
        p = p[2:]
    return p.startswith(ENGINE_INPUT_DIRS) or p in ENGINE_INPUT_FILES or (
        "/" not in p and p.startswith(ENGINE_INPUT_PREFIXES)
    )


def git_provenance(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Full HEAD SHA and dirtiness. `engine_dirty`: a modified or untracked engine input
    (`is_engine_input`); `suite_dirty`: any change under benchmarks/, untracked included. Changes
    elsewhere (docs, CHANGELOG.md) are neither."""
    sha = _git("rev-parse", "HEAD", repo=repo).strip() or "unknown"
    changed = parse_porcelain(_git("status", "--porcelain", "--untracked-files=all", repo=repo))
    engine_paths = [p for p in changed if is_engine_input(p)]
    suite_paths = [p for p in changed if p == SUITE_PATHSPEC or p.startswith(SUITE_PATHSPEC + "/")]
    return {
        "sha": sha,
        "engine_dirty": bool(engine_paths),
        "engine_dirty_paths": engine_paths[:50],
        "engine_input_rule": "crates/ include/ swift/ vendor/ shaders/ tools/build/ .cargo/ Cargo.toml Cargo.lock Package.swift rust-toolchain*",
        "suite_dirty": bool(suite_paths),
    }


def engine_input_changes(base_sha: str, head: str = "HEAD", repo: Path = REPO_ROOT) -> list[str] | None:
    """Engine inputs that differ between two commits (`git diff --name-only`), or None if git cannot
    compare them (for example, the base commit is not in this clone)."""
    ok, out = _git_ok("diff", "--name-only", "--no-renames", base_sha, head, repo=repo)
    if not ok:
        return None
    return [p for p in out.splitlines() if p and is_engine_input(p)]


def registered_baselines(spec_path: Path = SUITE_SPEC) -> dict[str, str]:
    """`{id: full sha}` of the registry (`baselines.py`: the suite spec's official entries and the
    local registry next to it)."""
    return baselines.registered_baselines(spec_path)


def resolve_baseline(sha: str, explicit: str | None, spec_path: Path = SUITE_SPEC) -> tuple[str | None, bool]:
    """(baseline id, registered) of a full SHA: the registered baseline whose SHA it is. An
    unregistered SHA has no baseline id unless one is given explicitly."""
    for baseline, full_sha in registered_baselines(spec_path).items():
        if full_sha == sha:
            if explicit is not None and explicit != baseline:
                raise RuntimeError(f"HEAD {sha} is registered as {baseline}, not {explicit}")
            return baseline, True
    return explicit, False


def check_unregistered_baseline(
    baseline_id: str,
    spec_path: Path = SUITE_SPEC,
    changes: Any = engine_input_changes,
) -> dict[str, Any]:
    """An explicit --baseline-id for a HEAD that is not the registered commit (for example `main`
    after the suite was merged on top of B1) is accepted only if HEAD's engine inputs are identical
    to the registered commit's. Returns the record for the build summary; raises otherwise, so a
    build is never labelled with a baseline whose engine it is not."""
    registry = registered_baselines(spec_path)
    base_sha = registry.get(baseline_id)
    if not base_sha:
        known = ", ".join(sorted(registry)) or "none"
        raise RuntimeError(
            f"{baseline_id} is not a registered baseline (registered: {known}); "
            "register a commit with `benchmark register-baseline`, or measure an uncommitted change with --candidate"
        )
    changed = changes(base_sha)
    if changed is None:
        raise RuntimeError(f"cannot compare HEAD with {baseline_id} ({base_sha[:12]}): is that commit in this clone?")
    if changed:
        shown = ", ".join(changed[:10]) + (" ..." if len(changed) > 10 else "")
        raise RuntimeError(
            f"HEAD is not {baseline_id}: its engine inputs differ from {base_sha[:12]} ({shown}). "
            "Register HEAD as a new baseline (`benchmark register-baseline --id <id> --sha HEAD`), or measure it with --candidate <label>."
        )
    return {"baseline_sha": base_sha, "engine_inputs_identical_to_baseline": True}


def suggest_baseline(spec_path: Path = SUITE_SPEC, changes: Any = engine_input_changes) -> str | None:
    """The registered baseline whose engine inputs HEAD has unchanged, if any (for error messages)."""
    for baseline, sha in registered_baselines(spec_path).items():
        if changes(sha) == []:
            return baseline
    return None


# Pathspecs of the engine inputs (`is_engine_input`), for `git diff` and `git ls-files`.
ENGINE_INPUT_PATHSPECS = (*(d.rstrip("/") for d in ENGINE_INPUT_DIRS), *ENGINE_INPUT_FILES, ":(glob)rust-toolchain*")


def engine_diff_sha256(repo: Path = REPO_ROOT) -> str:
    """SHA-256 of the uncommitted engine change: `git diff --binary HEAD` of the engine inputs
    (staged and unstaged) plus every untracked, not ignored engine input (path and bytes). Two
    candidate builds with the same base SHA and this hash were built from the same engine source."""
    h = hashlib.sha256()
    diff = subprocess.run(
        ["git", "diff", "--binary", "--no-ext-diff", "--no-color", "HEAD", "--", *ENGINE_INPUT_PATHSPECS],
        cwd=repo, capture_output=True, check=False,
    ).stdout
    h.update(b"diff\0" + diff)
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z", "--", *ENGINE_INPUT_PATHSPECS, repo=repo)
    for rel in sorted(p for p in untracked.split("\0") if p and is_engine_input(p)):
        path = repo / rel
        h.update(b"untracked\0" + rel.encode("utf-8") + b"\0")
        if path.is_file():
            h.update(path.read_bytes())
    return h.hexdigest()


def candidate_record(
    label: str,
    git: dict[str, Any],
    spec_path: Path = SUITE_SPEC,
    changes: Any = engine_input_changes,
    diff_hash: Any = engine_diff_sha256,
) -> dict[str, Any]:
    """The baseline fields of a candidate build (`--candidate <label>`): an engine that is not a
    registered baseline, typically an uncommitted change on top of HEAD. It is labelled
    `candidate-<label>` and records its base commit, the registered baseline whose engine inputs
    that commit has (if any) and the hash of the uncommitted engine diff; its runs are
    PROVISIONAL (`provisional_reasons`), never headline. No tracked file is touched."""
    try:
        cid = baselines.candidate_id(label)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    base = suggest_baseline(spec_path, changes)
    diff = diff_hash()
    record = {
        "label": label,
        "base_sha": git["sha"],
        "base_baseline": base,
        "engine_dirty": git["engine_dirty"],
        "engine_dirty_paths": git["engine_dirty_paths"],
        "engine_diff_sha256": diff,
    }
    what = f"uncommitted engine change on {git['sha'][:12]}" if git["engine_dirty"] else f"commit {git['sha'][:12]}, not a registered baseline"
    return {
        "baseline_id": cid,
        "baseline_registered": False,
        "baseline_source": "candidate",
        "baseline_sha": None,
        "engine_inputs_identical_to_baseline": False,
        "candidate": record,
        "candidate_reason": f"candidate build {cid}: {what} (engine diff {diff[:12]}); never a headline result",
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def xcframework_archive_hashes(root: Path = XCFRAMEWORK_DIR) -> dict[str, str]:
    """SHA-256 of every static library slice of the XCFramework, by path relative to it."""
    if not root.is_dir():
        return {}
    return {str(a.relative_to(root)): file_sha256(a) for a in sorted(root.rglob("*.a"))}


def make_xcframework_stamp(git: dict[str, Any], profile: str, archives: dict[str, str]) -> dict[str, Any]:
    return {
        "schema": XCFRAMEWORK_STAMP_SCHEMA,
        "schema_version": "1.0.0",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git["sha"],
        "engine_dirty": git["engine_dirty"],
        "engine_dirty_paths": git["engine_dirty_paths"],
        "profile": profile,
        "archives": archives,
    }


def read_xcframework_stamp(path: Path = XCFRAMEWORK_STAMP_PATH) -> dict[str, Any] | None:
    try:
        stamp = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return stamp if isinstance(stamp, dict) and stamp.get("schema") == XCFRAMEWORK_STAMP_SCHEMA else None


def verify_xcframework_stamp(stamp: dict[str, Any] | None, head_sha: str, archives: dict[str, str]) -> list[str]:
    """Why a reused XCFramework (--skip-xcframework) cannot be tied to HEAD; empty if it can: the
    stamp of the build that made it exists, its archives are byte-identical to the ones on disk,
    and it was built from HEAD with an unmodified engine tree."""
    if stamp is None:
        return ["no XCFramework stamp: the XCFramework on disk was not built by `benchmark build rust-ios`"]
    problems = []
    if not archives:
        problems.append("no XCFramework archives on disk")
    elif stamp.get("archives") != archives:
        problems.append("the XCFramework archives differ from the stamped build (rebuilt or modified since)")
    if stamp.get("git_sha") != head_sha:
        problems.append(f"the XCFramework was built from {str(stamp.get('git_sha'))[:12]}, HEAD is {head_sha[:12]}")
    if stamp.get("engine_dirty") is not False:
        problems.append("the XCFramework was built from a modified engine tree")
    return problems


def read_default_profile(script: Path = XCFRAMEWORK_SCRIPT) -> str:
    """The Cargo profile build-xcframework.sh builds with --release (its `default_profile`)."""
    m = re.search(r'^default_profile="([A-Za-z0-9_-]+)"', script.read_text(encoding="utf-8"), re.MULTILINE)
    if not m:
        raise RuntimeError(f"cannot find default_profile in {script}")
    return m.group(1)


def profile_from_build_output(text: str) -> str | None:
    """The profile build-xcframework.sh says it builds (`==> Building engine-ffi (profile NAME; ...`)."""
    m = re.search(r"==> Building engine-ffi \(profile ([A-Za-z0-9_-]+);", text)
    return m.group(1) if m else None


def engine_crate_version() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else "unknown"


def check_lto(archive: Path = XCFRAMEWORK_DEVICE_ARCHIVE) -> dict[str, Any]:
    """build-xcframework.sh --check-lto on the device slice: passes only for a fat-LTO dist-* build."""
    if not archive.is_file():
        return {"status": "not_run", "reason": "no XCFramework device archive"}
    proc = subprocess.run([str(XCFRAMEWORK_SCRIPT), "--check-lto", str(archive)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    output = (proc.stdout + proc.stderr).replace(f"{REPO_ROOT}/", "").strip()[-400:]
    return {"status": "passed" if proc.returncode == 0 else "failed", "output": output}


def build_xcframework(profile: str | None = None, ios_only: bool = False) -> dict[str, Any]:
    """Build the XCFramework (unstripped, the script's default) and say which profile it was."""
    cargo_target = BUILDS_DIR / "cargo-target"
    cargo_target.mkdir(parents=True, exist_ok=True)
    cmd = [str(XCFRAMEWORK_SCRIPT)]
    if profile:
        cmd.extend(["--profile", profile])
        resolved, source = profile, "--profile flag"
    else:
        cmd.append("--release")
        resolved, source = read_default_profile(), "--release (default_profile of build-xcframework.sh)"
    if ios_only:
        cmd.append("--ios-only")
    env = dict(**__import__("os").environ, CARGO_TARGET_DIR=str(cargo_target))
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, text=True)
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    # The script prints the profile it built; trust that over our own resolution.
    printed = profile_from_build_output("".join(lines))
    if printed:
        resolved, source = printed, source + "; confirmed by the script's output"
    return {"profile": resolved, "profile_source": source}


def run_xcodegen() -> None:
    subprocess.run(["xcodegen", "generate"], cwd=RUST_IOS_DIR, check=True)


def app_fingerprint(app_path: Path) -> str | None:
    """SHA-256 over every file of a built .app (relative path and contents, in path order): the
    identity of one app build. Runs record it (`build.app_fingerprint` for Rust, `build.build_id`
    for Unity) and the visual-equivalence gate binds to it, so screenshots from another app (the
    UI-test Debug build, an older build) are rejected."""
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


# The scheme whose UI tests capture the Rust checkpoint screenshots. It is built for testing in the
# same Release configuration, so `benchmark capture-checkpoints` runs the UI tests
# (test-without-building) against exactly the app that `deploy` installs and the runs measure.
UI_TEST_SCHEME = "WGPU3DBench"


def build_and_archive(
    scheme: str,
    configuration: str = "Release",
    team_id: str | None = None,
    device_udid: str | None = None,
    archive: bool = True,
    allow_provisioning_updates: bool = False,
) -> dict[str, Any]:
    derived = BUILDS_DIR / "DerivedData"
    derived.mkdir(parents=True, exist_ok=True)
    proj = RUST_IOS_DIR / "WGPU3DBench.xcodeproj"
    dest = f"platform=iOS,id={device_udid}" if device_udid else "generic/platform=iOS"
    common = [
        "xcodebuild",
        "-project",
        str(proj),
        "-scheme",
        scheme,
        "-configuration",
        configuration,
        "-destination",
        dest,
        "-derivedDataPath",
        str(derived),
    ]
    if team_id:
        common.extend([f"DEVELOPMENT_TEAM={team_id}"])
    else:
        common.extend(["CODE_SIGNING_ALLOWED=NO"])
    if allow_provisioning_updates:
        common.append("-allowProvisioningUpdates")

    # Build .app for direct devicectl install. The UI-test scheme is built for testing: the same
    # Release app plus the UI-test runner and an .xctestrun, so the checkpoint screenshots are
    # captured by this app (not a separate Debug build).
    action = "build-for-testing" if scheme == UI_TEST_SCHEME else "build"
    subprocess.run(common + [action], cwd=RUST_IOS_DIR, check=True)
    products = derived / "Build" / "Products"
    app_path = products / f"{configuration}-iphoneos" / f"{scheme}.app"

    info: dict[str, Any] = {
        "scheme": scheme,
        "configuration": configuration,
        "action": action,
        "app_path": str(app_path),
        "app_exists": app_path.exists(),
    }
    if action == "build-for-testing":
        runs = sorted(products.glob(f"{scheme}_iphoneos*.xctestrun"), key=lambda q: q.stat().st_mtime)
        info["xctestrun"] = str(runs[-1]) if runs else None

    if archive and team_id:
        archive_path = BUILDS_DIR / "archives" / f"{scheme}.xcarchive"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if archive_path.exists():
            shutil.rmtree(archive_path)
        subprocess.run(
            [
                "xcodebuild",
                "-project",
                str(proj),
                "-scheme",
                scheme,
                "-configuration",
                configuration,
                "-destination",
                "generic/platform=iOS",
                "-derivedDataPath",
                str(derived),
                "-archivePath",
                str(archive_path),
                f"DEVELOPMENT_TEAM={team_id}",
                "archive",
            ],
            cwd=RUST_IOS_DIR,
            check=True,
        )
        info["archive_path"] = str(archive_path)

        # Attempt App Thinning Size Report export (development method with thinning)
        export_dir = BUILDS_DIR / "exports" / scheme
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        export_opts = {
            "method": "development",
            "signingStyle": "automatic",
            "teamID": team_id,
            "thinning": "<thin-for-all-variants>",
            "compileBitcode": False,
        }
        opts_plist = export_dir / "ExportOptions.plist"
        with opts_plist.open("wb") as fh:
            plistlib.dump(export_opts, fh)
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
        if exp_proc.returncode != 0:
            # Retry with manual signing using installed wildcard profile (`iOS Team Provisioning Profile: *`)
            manual_opts = {
                "method": "development",
                "signingStyle": "manual",
                "teamID": team_id,
                "provisioningProfiles": {
                    "com.wgpu3d.bench.phase0.shell" if scheme == "WGPU3DBenchShell" else "com.wgpu3d.bench.phase0.rust": "iOS Team Provisioning Profile: *",
                },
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
        info["export_exit_code"] = exp_proc.returncode
        info["thinning_report_path"] = str(thinning_report) if thinning_report.is_file() else None
        if exp_proc.returncode != 0:
            info["export_error"] = (exp_proc.stdout + "\n" + exp_proc.stderr)[-1200:]
    # After every step (the archive builds elsewhere, but must not have touched this app): the
    # identity of the app that deploy installs, the runs record and the gate binds to.
    info["app_fingerprint"] = app_fingerprint(app_path)
    return info


def resolve_build_baseline(
    sha: str,
    explicit: str | None,
    spec_path: Path = SUITE_SPEC,
    changes: Any = engine_input_changes,
    engine_dirty: bool = False,
    dirty_paths: list[str] | None = None,
) -> dict[str, Any]:
    """The baseline a build of HEAD is labelled with, or RuntimeError.

    - HEAD is a registered SHA: that baseline (an explicit id must agree).
    - HEAD is not registered: refused unless --baseline-id is given AND HEAD's engine inputs are
      identical to that baseline's commit (`check_unregistered_baseline`); recorded as
      `baseline_registered: false` with the registered `baseline_sha`.
    - The engine tree has uncommitted changes (`engine_dirty`): refused. A baseline is a commit;
      an uncommitted change is measured with --candidate (`candidate_record`).
    """
    if engine_dirty:
        shown = ", ".join((dirty_paths or [])[:10]) or "engine inputs"
        raise RuntimeError(
            f"the engine tree has uncommitted changes ({shown}): a baseline is a committed, engine-clean build. "
            "Measure the change as a candidate (--candidate <label>), or commit it and register the commit (`benchmark register-baseline`)."
        )
    baseline_id, registered = resolve_baseline(sha, explicit, spec_path)
    if baseline_id is None:
        hint = suggest_baseline(spec_path, changes)
        msg = f"HEAD {sha} is not a registered Rust baseline"
        if hint:
            msg += f"; its engine inputs are identical to {hint}'s commit: pass --baseline-id {hint} to label the build {hint}"
        else:
            msg += "; its engine differs from every registered baseline: register it (`benchmark register-baseline --id <id> --sha HEAD`) or measure it with --candidate <label>"
        raise RuntimeError(msg)
    out: dict[str, Any] = {
        "baseline_id": baseline_id,
        "baseline_registered": registered,
        "baseline_source": baselines.baseline_source(baseline_id, spec_path),
    }
    if registered:
        out.update({"baseline_sha": sha, "engine_inputs_identical_to_baseline": True})
    else:
        out.update(check_unregistered_baseline(baseline_id, spec_path, changes))
    return out


def reused_xcframework(
    git: dict[str, Any],
    stamp: dict[str, Any] | None,
    archives: dict[str, str],
    allow_unverified: bool,
) -> dict[str, Any]:
    """The provenance of an XCFramework reused with --skip-xcframework. It is labelled from the stamp
    of the build that made it, never from HEAD. If the stamp does not tie it to HEAD
    (`verify_xcframework_stamp`), the build is refused, or with `allow_unverified` recorded as
    `unverified` with the reasons, which make every run of it PROVISIONAL."""
    problems = verify_xcframework_stamp(stamp, git["sha"], archives)
    if problems and not allow_unverified:
        raise RuntimeError(
            "--skip-xcframework: cannot tie the existing XCFramework to HEAD: " + "; ".join(problems)
            + ". Build it (drop --skip-xcframework) or pass --allow-unverified-xcframework for a PROVISIONAL build."
        )
    same_bytes = stamp is not None and bool(archives) and stamp.get("archives") == archives
    return {
        "profile": str(stamp.get("profile")) if same_bytes and stamp else "unknown",
        "profile_source": "not built (--skip-xcframework): " + ("profile of its stamp" if same_bytes else "no matching stamp"),
        "provenance": "unverified" if problems else "stamp-verified",
        "built_from_sha": stamp.get("git_sha") if same_bytes and stamp else None,
        "archives": archives,
        "stamp": stamp,
        "problems": problems,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Rust iOS benchmark apps.")
    parser.add_argument("--skip-xcframework", action="store_true", help="Reuse the XCFramework on disk; refused unless its stamp ties it to HEAD")
    parser.add_argument(
        "--allow-unverified-xcframework",
        action="store_true",
        help="With --skip-xcframework: accept an XCFramework that cannot be tied to HEAD; the build and its runs are PROVISIONAL",
    )
    parser.add_argument("--ios-only", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    parser.add_argument("--profile", default=None, help="Cargo profile for build-xcframework.sh (default: --release)")
    parser.add_argument(
        "--allow-provisioning-updates",
        action="store_true",
        help="Pass -allowProvisioningUpdates to xcodebuild (lets Xcode create the UI-test runner's profile)",
    )
    label = parser.add_mutually_exclusive_group()
    label.add_argument(
        "--baseline-id",
        default=None,
        help="Label a HEAD that is not the registered commit (any registered id); accepted only if its engine inputs are identical to that commit's",
    )
    label.add_argument(
        "--candidate",
        default=None,
        metavar="LABEL",
        help="Build an engine that is not a registered baseline (e.g. an uncommitted change) as candidate-LABEL: base SHA and engine-diff hash recorded, every comparison PROVISIONAL",
    )
    args = parser.parse_args()

    git = git_provenance()
    try:
        if args.candidate is not None:
            baseline = candidate_record(args.candidate, git)
        else:
            baseline = resolve_build_baseline(git["sha"], args.baseline_id, engine_dirty=git["engine_dirty"], dirty_paths=git["engine_dirty_paths"])
        if args.skip_xcframework:
            xcf = reused_xcframework(git, read_xcframework_stamp(), xcframework_archive_hashes(), args.allow_unverified_xcframework)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    stage_assets()
    if not args.skip_xcframework:
        xcf = build_xcframework(profile=args.profile, ios_only=args.ios_only)
        archives = xcframework_archive_hashes()
        stamp = make_xcframework_stamp(git, xcf["profile"], archives)
        XCFRAMEWORK_STAMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        XCFRAMEWORK_STAMP_PATH.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
        xcf.update({"provenance": "built", "built_from_sha": git["sha"], "archives": archives, "stamp": stamp, "problems": []})
    xcf["lto_check"] = check_lto()
    if xcf["profile"] == "unknown" and xcf["lto_check"]["status"] == "passed":
        xcf["profile"] = "dist-unknown"
        xcf["profile_source"] += "; LTO check passed, so a dist-* profile"
    xcf["stripped"] = False
    if xcf["problems"]:
        print("warning: PROVISIONAL build, XCFramework not tied to HEAD: " + "; ".join(xcf["problems"]), file=sys.stderr)
    run_xcodegen()
    team_id = discover_team_id()
    device_udid = discover_available_device_udid()

    results = []
    for scheme in ("WGPU3DBenchShell", "WGPU3DBench"):
        results.append(
            build_and_archive(
                scheme=scheme,
                configuration="Release",
                team_id=team_id,
                device_udid=device_udid,
                archive=not args.no_archive,
                allow_provisioning_updates=args.allow_provisioning_updates,
            )
        )
    candidate_reason = baseline.pop("candidate_reason", None)
    summary_payload = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        **baseline,
        "engine_crate_version": engine_crate_version(),
        "git": git,
        "xcframework": xcf,
        # Non-empty: the runs of this build are PROVISIONAL (compare reads build.provisional).
        "provisional_reasons": list(xcf["problems"]) + ([candidate_reason] if candidate_reason else []),
        "builds": results,
    }
    BUILD_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUILD_SUMMARY_PATH.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
