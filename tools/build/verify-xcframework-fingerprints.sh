#!/usr/bin/env bash
#
# Usage: tools/build/verify-xcframework-fingerprints.sh XCFRAMEWORK FINGERPRINT IOS_ONLY
# Checks the expected slice inventory and the source fingerprint of every architecture.
# IOS_ONLY is 1 for iOS only or 0 to require the macOS slice as well.

set -euo pipefail

if [[ $# -ne 3 || ( "$3" != "0" && "$3" != "1" ) ]]; then
    echo "usage: $0 XCFRAMEWORK FINGERPRINT IOS_ONLY" >&2
    exit 2
fi

dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -I - "$1" "$2" "$3" "$dir/verify-slice-fingerprint.sh" <<'PYTHON'
from pathlib import Path
import plistlib
import subprocess
import sys
from xml.parsers.expat import ExpatError

bundle, fingerprint, ios_only, verifier = sys.argv[1:]
bundle = Path(bundle)
archive = "libWGPU3DEngineFFI.a"
expected = {
    "ios-arm64": ("ios", None, ["arm64"]),
    "ios-arm64_x86_64-simulator": ("ios", "simulator", ["arm64", "x86_64"]),
}
if ios_only == "0":
    expected["macos-arm64"] = ("macos", None, ["arm64"])

try:
    with (bundle / "Info.plist").open("rb") as handle:
        info = plistlib.load(handle)
except (OSError, ValueError, ExpatError) as error:
    sys.exit(f"cannot read XCFramework Info.plist: {error}")
if not isinstance(info, dict) or not isinstance(info.get("AvailableLibraries"), list):
    sys.exit("XCFramework Info.plist has no AvailableLibraries list")

seen = set()
for entry in info["AvailableLibraries"]:
    if not isinstance(entry, dict):
        sys.exit("XCFramework Info.plist has an invalid AvailableLibraries entry")
    identifier = entry.get("LibraryIdentifier")
    if not isinstance(identifier, str) or identifier not in expected:
        sys.exit(f"unexpected XCFramework slice in Info.plist: {identifier!r}")
    if identifier in seen:
        sys.exit(f"duplicate XCFramework slice in Info.plist: {identifier}")
    seen.add(identifier)
    platform, variant, archs = expected[identifier]
    if (entry.get("SupportedPlatform") != platform
            or entry.get("SupportedPlatformVariant") != variant):
        sys.exit(f"{identifier} has the wrong platform or variant in Info.plist")
    if entry.get("LibraryPath") != archive or entry.get("BinaryPath", archive) != archive:
        sys.exit(f"{identifier} has the wrong library path in Info.plist (expected {archive})")
    declared = entry.get("SupportedArchitectures")
    if (not isinstance(declared, list)
            or not all(isinstance(arch, str) for arch in declared)
            or sorted(declared) != archs):
        sys.exit(f"{identifier} has the wrong architectures in Info.plist (expected {' '.join(archs)})")

missing = expected.keys() - seen
if missing:
    sys.exit(f"missing XCFramework slices in Info.plist: {', '.join(sorted(missing))}")
for path in sorted(bundle.glob("*/*.a")):
    if path.parent.name not in expected or path.name != archive:
        sys.exit(f"unexpected XCFramework archive: {path.relative_to(bundle)}")

for identifier, (_, _, archs) in expected.items():
    path = bundle / identifier / archive
    if not path.is_file():
        sys.exit(f"{identifier} was not built from these sources ({' '.join(archs)} missing {archive})")
    result = subprocess.run(
        [verifier, str(path), fingerprint, *archs], capture_output=True, text=True, errors="replace"
    )
    if result.returncode:
        details = "; ".join(result.stderr.splitlines())
        sys.exit(f"{identifier} was not built from these sources ({details})")
PYTHON
