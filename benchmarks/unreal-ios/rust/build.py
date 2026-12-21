#!/usr/bin/env python3
"""Validate packs, generate the project, and build the Rust iOS adapter offline."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[2]
WORK = ROOT / "out" / "unreal-ios" / "rust"
SCHEME = "W3DUnrealRustBench"
BUNDLE = "com.wgpu3d.bench.unreal.rust"


def command(*args, **kwargs):
    return subprocess.run([str(arg) for arg in args], cwd=PROJECT, check=True, **kwargs)


def preflight(benchmark, packs):
    for executable in ("xcodebuild", "xcodegen"):
        if not shutil.which(executable):
            raise ValueError(f"{executable} must already be installed")
    command(ROOT / "tools/build/check-xcframework.sh")
    command(benchmark.resolve(), "validate", "--packs", packs.resolve())


def stage_assets(packs):
    inventory = json.loads((packs / "index.json").read_text(encoding="utf-8"))
    destination = PROJECT / "GeneratedAssets"
    if destination.is_symlink():
        raise ValueError(f"Refusing a symlink at {destination}")
    with TemporaryDirectory(prefix=".stage-assets-", dir=PROJECT) as stage:
        scratch = Path(stage)
        staged = scratch / "assets"
        staged.mkdir()
        shutil.copyfile(packs / "index.json", staged / "index.json")
        for entry in inventory["scenes"]:
            source = packs / entry["manifest"]
            manifest = json.loads(source.read_text(encoding="utf-8"))
            target = staged / f'{entry["scene"]}_{entry["density"]}'
            target.mkdir()
            shutil.copyfile(source, target / "manifest.json")
            for name in manifest["asset_hashes"]["payloads"]:
                shutil.copyfile(source.parent / name, target / name)
        backup = scratch / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            staged.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise


def build(action, team=None):
    env = dict(os.environ)
    env["CARGO_NET_OFFLINE"] = "true"
    env["CARGO_TARGET_DIR"] = str(ROOT / "target")
    WORK.mkdir(parents=True, exist_ok=True)
    command("xcodegen", "generate", "--spec", PROJECT / "project.yml")
    common = [
        "xcodebuild", "-quiet", "-project", PROJECT / f"{SCHEME}.xcodeproj", "-scheme", SCHEME,
        "-configuration", "Release", "-derivedDataPath", WORK / "DerivedData",
        "-clonedSourcePackagesDirPath", WORK / "SourcePackages", "-disableAutomaticPackageResolution",
    ]
    if action == "simulator":
        architecture = platform.machine()
        if architecture not in {"arm64", "x86_64"}:
            raise ValueError(f"Unsupported simulator build architecture {architecture}")
        command(*common, "-sdk", "iphonesimulator", "-destination", "generic/platform=iOS Simulator",
                "CODE_SIGNING_ALLOWED=NO", f"ARCHS={architecture}", "build", env=env)
        return WORK / "DerivedData" / "Build" / "Products" / "Release-iphonesimulator" / f"{SCHEME}.app"
    if not team:
        raise ValueError("A local signing team is required to archive a device build")
    archive = WORK / f"{SCHEME}.xcarchive"
    command(*common, "-sdk", "iphoneos", "-destination", "generic/platform=iOS", "-archivePath", archive,
            f"DEVELOPMENT_TEAM={team}", "archive", env=env)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=PROJECT.parent / "benchmark")
    parser.add_argument("--packs", type=Path, default=ROOT / "out/unreal-ios/packs")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preflight", help="Verify the existing XCFramework and fixed packs")
    sub.add_parser("simulator", help="Build the Release simulator app without signing or installing")
    archive = sub.add_parser("archive", help="Archive a Release device app with local signing")
    archive.add_argument("--team", required=True)
    args = parser.parse_args()
    try:
        packs = args.packs.resolve()
        preflight(args.benchmark, packs)
        if args.action != "preflight":
            stage_assets(packs)
            print(build(args.action, getattr(args, "team", None)))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Rust iOS build: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
