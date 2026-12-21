#!/usr/bin/env python3
"""Package the previously installed Rust benchmark app as local post-install evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import device
from build import SCHEME


SCHEMA = "w3d-unreal-ios/post-install-archive/1"
PURPOSE = "Post-install byte-preserving local evidence archive. The install used the signed .app via devicectl."
MAX_INPUT = 8 * 1024**3
MAX_METADATA = 1024**2
MAX_ENTRIES = 10_000
SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,199}")


def directory(path):
    device.require(stat.S_ISDIR(path.lstat().st_mode), f"Expected a local directory: {path}")


def regular_file(path, maximum=MAX_METADATA):
    info = path.lstat()
    device.require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum,
                   f"Expected a nonempty regular file within the size limit: {path}")
    return info


def inventory(root, *, hash_files=True):
    """Return a bounded, portable inventory of modes, sizes and hashes without following links."""
    entries = {}
    names = set()
    pending = [root]
    total = 0
    while pending:
        parent = pending.pop()
        directory(parent)
        with os.scandir(parent) as children:
            for child in children:
                path = Path(child.path)
                name = path.relative_to(root).as_posix()
                device.require(len(entries) < MAX_ENTRIES and len(name) <= 1024
                               and SAFE_NAME.fullmatch(path.name) and not path.name.endswith((".", " "))
                               and name.lower() not in names, f"Unsafe bundle entry: {name}")
                names.add(name.lower())
                info = child.stat(follow_symlinks=False)
                mode = info.st_mode
                device.require(not mode & 0o7000 and (stat.S_ISDIR(mode) or stat.S_ISREG(mode)),
                               f"Expected a regular file or directory: {name}")
                if stat.S_ISDIR(mode):
                    pending.append(path)
                    entries[name + "/"] = (mode, 0, None)
                else:
                    total += info.st_size
                    device.require(total <= MAX_INPUT, "Input bundle exceeds the maximum byte size")
                    entries[name] = (mode, info.st_size, device.file_hash(path) if hash_files else None)
    return entries


def verify_zip(path, prefix, entries):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        expected = {prefix + name: record for name, record in entries.items()}
        device.require(len(members) == len(expected) and {item.filename for item in members} == set(expected),
                       "IPA entries differ from the signed app")
        for item in members:
            mode, size, sha = expected[item.filename]
            device.require(item.create_system == 3 and item.external_attr >> 16 == mode and item.file_size == size,
                           f"IPA entry metadata differs: {item.filename}")
            if sha is not None:
                with archive.open(item) as stream:
                    device.require(hashlib.file_digest(stream, "sha256").hexdigest() == sha,
                                   f"IPA entry bytes differ: {item.filename}")


def package(app, installed, packs, output, *, density, fps):
    device.require(density in device.DENSITIES and type(fps) is int and fps in device.FPS_CHOICES,
                   "Invalid Rust benchmark workload or target FPS")
    device.require(len(app.parents) >= 3 and app.name == SCHEME + ".app",
                   "Specify the Rust benchmark .app in its XCArchive")
    archive = app.parents[2]
    device.require(archive.suffix == ".xcarchive" and app.parent == archive / "Products/Applications",
                   "Use the XCArchive app under Products/Applications")
    for path in (archive, archive / "Products", app.parent, app, packs):
        directory(path)
    app = app.resolve(strict=True)
    archive = app.parents[2]
    archive_info = archive / "Info.plist"

    device.require(installed.name == "installed.json", "Supply the original installed.json receipt")
    regular_file(installed)
    installed_sha = device.file_hash(installed)
    receipt = device.json_read(installed)
    team = receipt.get("team") if isinstance(receipt, dict) else None
    device.require(isinstance(team, str) and re.fullmatch(r"[A-Z0-9]{10}", team)
                   and receipt.get("app") == str(app), "Install receipt does not identify the explicit Rust app")

    packs = packs.resolve(strict=True)
    output = output.parent.resolve(strict=True) / output.name
    sidecar = output.with_suffix(".ipa.json")
    device.require(output.suffix == ".ipa" and SAFE_NAME.fullmatch(output.name)
                   and not any(output.is_relative_to(source) for source in (archive, packs))
                   and not any(os.path.lexists(path) for path in (output, sidecar)),
                   "Choose a new .ipa and sidecar outside the input archive and pack")

    regular_file(archive_info)
    props = plistlib.loads(archive_info.read_bytes())["ApplicationProperties"]
    device.require(props.get("ApplicationPath") == f"Applications/{app.name}", "XCArchive app path mismatch")
    regular_file(app / "Info.plist")
    info = plistlib.loads((app / "Info.plist").read_bytes())
    device.require(info["CFBundleExecutable"] == SCHEME, "Unexpected Rust benchmark executable")
    exe_info = regular_file(app / SCHEME, MAX_INPUT)
    device.require(exe_info.st_mode & stat.S_IXUSR, "Rust benchmark executable is missing its executable bit")
    entries = inventory(app)
    for name in ("_CodeSignature/CodeResources", "embedded.mobileprovision"):
        regular_file(app / name)

    regular_file(packs / "index.json")
    directory(packs / device.SCENE)
    selected = packs / device.SCENE / density
    inventory(selected, hash_files=False)
    regular_file(selected / "manifest.json", 32 * MAX_METADATA)
    pack = device.pack_data(packs, density)
    expected, _ = device.preflight("rust", app, None, team, pack, fps=fps)
    device.require(json.dumps(receipt, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True),
                   "Installed receipt differs from the validated Rust app, XCArchive or pack")

    prefix = f"Payload/{app.name}/"
    with TemporaryDirectory(prefix=".rust-archive-evidence-", dir=output.parent) as scratch:
        ipa = Path(scratch) / output.name
        record = Path(scratch) / sidecar.name
        with zipfile.ZipFile(ipa, "x", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as zipped:
            for name in sorted(entries):
                zipped.write(app / name, prefix + name)
        regular_file(ipa, MAX_INPUT)
        verify_zip(ipa, prefix, entries)
        device.require(inventory(app) == entries and device.file_hash(installed) == installed_sha
                       and device.file_hash(archive_info) == expected["build_receipt_sha256"],
                       "Sources changed during packaging")
        device.write_json(record, {
            "schema": SCHEMA, "purpose": PURPOSE,
            "artifact": {"file": output.name, "sha256": device.file_hash(ipa)},
            "xcarchive": {"directory": archive.name, "app": app.relative_to(archive).as_posix(),
                          "info_plist_sha256": expected["build_receipt_sha256"]},
            "installed_receipt": {"file": installed.name, "sha256": installed_sha},
            "bundle_id": expected["bundle_id"], "executable_sha256": expected["executable_sha256"],
            "codesign_resources_sha256": expected["codesign_resources_sha256"],
            "provision_sha256": expected["provision_sha256"],
            "pack": {**device.capture_binding(pack, fps), "target_fps": fps, "variant": device.pack_variant(*pack)},
        })
        ipa.chmod(0o600)
        record.chmod(0o600)
        os.link(ipa, output)
        try:
            os.link(record, sidecar)
        except OSError:
            if output.samefile(ipa):
                output.unlink()
            raise
    return output, sidecar


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=PURPOSE)
    parser.add_argument("--app", type=Path, required=True, help="Explicit signed app under its iOS XCArchive")
    parser.add_argument("--installed", type=Path, required=True, help="Original installed.json from the device session")
    parser.add_argument("--packs", type=Path, required=True, help="Original workload pack root")
    parser.add_argument("--density", choices=device.DENSITIES, required=True)
    parser.add_argument("--fps", type=int, choices=device.FPS_CHOICES, default=device.FPS)
    parser.add_argument("--output", type=Path, required=True, help="New .ipa path with an existing parent directory")
    args = parser.parse_args(argv)
    try:
        for path in package(args.app, args.installed, args.packs, args.output, density=args.density, fps=args.fps):
            print(path)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError,
            zipfile.BadZipFile) as error:
        print(f"Rust iOS archive evidence: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
