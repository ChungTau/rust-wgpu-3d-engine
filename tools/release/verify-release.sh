#!/usr/bin/env bash
#
# Checks a published release the way a consumer uses it: a throw-away Swift package that
# depends on the repository by URL at exactly VERSION, run on macOS and built for the iOS
# simulator. See --help.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/release/verify-release.sh VERSION [options]

Creates a Swift package in a temporary directory that depends on the repository by URL at
exactly VERSION (the tag vVERSION), with an executable that imports WGPU3DEngine, checks
that the library's ABI matches the header's and that its version is VERSION, creates an
Engine with a primitive mesh, a lit material and a node, and prints `OK <library version>`.
Then:

  1. swift package resolve, which downloads the release's XCFramework and checks its
     checksum, and tools/build/link-matrix.sh on that downloaded XCFramework: every slice
     carries the header of the tag and links into a minimal C, C++ and Swift client with
     default flags;
  2. swift run (macOS; needs a Metal device), and
  3. xcodebuild -scheme ReleaseCheck -destination 'generic/platform=iOS Simulator' build.

SwiftPM's caches, configuration, security fingerprints, scratch and derived data are kept
inside the temporary directory, so nothing cached on this machine can stand in for the
published release. Run it after the tag is pushed and the release asset is uploaded.

Options:
  --repo-url URL   Repository URL (default: [workspace.package] repository in Cargo.toml).
  --keep           Keep the temporary directory and print its path.
  -h, --help       Show this help.

Exit status is zero only if every step succeeds.
EOF
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

version=""
repo_url=""
keep=0
local_xcframework=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-url)
            [[ $# -ge 2 ]] || { echo "error: --repo-url needs a value" >&2; exit 2; }
            repo_url="$2"
            shift
            ;;
        --repo-url=*) repo_url="${1#*=}" ;;
        --keep) keep=1 ;;
        # TEST HOOK, not for releases: build the same consumer against a local copy of the
        # package whose binary target is the XCFramework at PATH (for example an unzipped
        # release archive), instead of the repository at the tag. Lets the consumer side be
        # tested before a release exists. Deliberately left out of --help.
        --local-xcframework)
            [[ $# -ge 2 ]] || { echo "error: --local-xcframework needs a value" >&2; exit 2; }
            local_xcframework="$2"
            shift
            ;;
        -h | --help) usage; exit 0 ;;
        -*) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)
            [[ -z "$version" ]] || { echo "error: more than one VERSION given" >&2; exit 2; }
            version="$1"
            ;;
    esac
    shift
done

if [[ -z "$version" ]]; then
    echo "error: VERSION is required" >&2
    usage >&2
    exit 2
fi
if ! [[ "$version" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    echo "error: VERSION must be MAJOR.MINOR.PATCH, for example 0.1.0 (got: $version)" >&2
    exit 2
fi

for tool in swift xcodebuild xcrun; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool is required" >&2; exit 1; }
done

if [[ -z "$repo_url" ]]; then
    repo_url="$(awk '
        /^[[:space:]]*\[/ { section = $0; gsub(/[[:space:]]/, "", section); next }
        section == "[workspace.package]" && /^[[:space:]]*repository[[:space:]]*=/ {
            sub(/^[^=]*=[[:space:]]*"/, ""); sub(/".*$/, ""); print; exit
        }
    ' "$root/Cargo.toml")"
fi
repo_url="${repo_url%/}"
repo_url="${repo_url%.git}"
if [[ -z "$repo_url" ]]; then
    echo "error: no repository URL; set [workspace.package] repository or pass --repo-url" >&2
    exit 1
fi
# SwiftPM's identity of a URL dependency is the last path component.
package_identity="$(basename "$repo_url")"

if [[ -n "$local_xcframework" ]]; then
    if [[ ! -f "$local_xcframework/Info.plist" ]]; then
        echo "error: $local_xcframework is not an XCFramework (no Info.plist)" >&2
        exit 2
    fi
    local_xcframework="$(cd "$local_xcframework" && pwd)"
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/w3d-verify-release.XXXXXX")"
cleanup() {
    if [[ $keep -eq 1 ]]; then
        echo "==> Kept $tmp"
    else
        rm -rf "$tmp"
    fi
}
trap cleanup EXIT

consumer="$tmp/ReleaseCheck"
mkdir -p "$consumer/Sources/ReleaseCheck"

# ---------------------------------------------------------------------------------------------
# The dependency

if [[ -z "$local_xcframework" ]]; then
    dependency=".package(url: \"$repo_url\", exact: \"$version\")"
    echo "==> Consumer of $repo_url at exactly $version"
else
    # Test hook: a copy of this checkout's package, its binary target pointing at the given
    # XCFramework. The directory has the URL's last component as its name, so the package
    # identity, and with it the consumer's manifest, are the same as with the URL.
    command -v python3 >/dev/null 2>&1 || { echo "error: python3 is required" >&2; exit 1; }
    engine="$tmp/$package_identity"
    mkdir -p "$engine"
    cp -R "$root/swift" "$engine/swift"
    cp -R "$local_xcframework" "$engine/WGPU3DEngineFFI.xcframework"
    python3 -I - "$root/Package.swift" "$engine/Package.swift" <<'PYTHON'
import re
import sys

source, target = sys.argv[1:]
with open(source, encoding="utf-8") as handle:
    lines = handle.read().split("\n")
begin = [i for i, line in enumerate(lines) if re.match(r"\s*// BEGIN binary-target\b", line)]
end = [i for i, line in enumerate(lines) if re.match(r"\s*// END binary-target\b", line)]
if len(begin) != 1 or len(end) != 1 or begin[0] > end[0]:
    sys.exit("error: Package.swift has no BEGIN/END binary-target block")
lines[begin[0]:end[0] + 1] = [
    '        .binaryTarget(name: "WGPU3DEngineFFI", path: "WGPU3DEngineFFI.xcframework"),'
]
with open(target, "w", encoding="utf-8") as handle:
    handle.write("\n".join(lines))
PYTHON
    dependency=".package(path: \"../$package_identity\")"
    echo "==> TEST HOOK: consumer of a local copy of the package with $local_xcframework"
fi

cat >"$consumer/Package.swift" <<EOF
// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ReleaseCheck",
    platforms: [.iOS(.v15), .macOS(.v12)],
    dependencies: [
        $dependency,
    ],
    targets: [
        .executableTarget(
            name: "ReleaseCheck",
            dependencies: [.product(name: "WGPU3DEngine", package: "$package_identity")]
        ),
    ]
)
EOF

cat >"$consumer/Sources/ReleaseCheck/ReleaseCheck.swift" <<EOF
import Foundation
import WGPU3DEngine

@main
struct ReleaseCheck {
    @MainActor
    static func main() {
        do {
            guard EngineHost.abiVersion == EngineHost.headerABIVersion else {
                fail("ABI mismatch: library \(EngineHost.abiVersion), header \(EngineHost.headerABIVersion)")
            }
            guard EngineHost.version == "$version" else {
                fail("library version \(EngineHost.version), expected $version")
            }
            let engine = try Engine()
            let mesh = try engine.makeMesh(.box())
            let material = try engine.makeMaterial(.lit(color: [0.8, 0.3, 0.2, 1]))
            _ = try engine.makeNode(mesh: mesh, material: material)
            print("OK \(EngineHost.version)")
        } catch {
            fail("\(error)")
        }
    }

    static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data("FAILED: \(message)\n".utf8))
        exit(1)
    }
}
EOF

# ---------------------------------------------------------------------------------------------
# SwiftPM, with everything inside the temporary directory

swiftpm_args=(
    --package-path "$consumer"
    --scratch-path "$tmp/scratch"
    --cache-path "$tmp/swiftpm-cache"
    --config-path "$tmp/swiftpm-config"
    --security-path "$tmp/swiftpm-security"
    --manifest-cache none
)

# ---------------------------------------------------------------------------------------------
# The downloaded XCFramework: the link matrix

echo "==> swift package resolve"
swift package "${swiftpm_args[@]}" resolve

if [[ -z "$local_xcframework" ]]; then
    # SwiftPM extracts the binary target under <scratch>/artifacts and checks out the tag
    # under <scratch>/checkouts; the layout below those directories differs between versions.
    downloaded=()
    while IFS= read -r path; do
        downloaded+=("$path")
    done < <(find "$tmp/scratch/artifacts" -type d -name "WGPU3DEngineFFI.xcframework" -prune)
    tag_headers=()
    while IFS= read -r path; do
        tag_headers+=("$path")
    done < <(find "$tmp/scratch/checkouts" -maxdepth 3 -type f -path "*/include/w3d_engine.h")
    if [[ ${#downloaded[@]} -ne 1 || ${#tag_headers[@]} -ne 1 ]]; then
        echo "error: expected one downloaded WGPU3DEngineFFI.xcframework and one checked-out" \
            "include/w3d_engine.h under $tmp/scratch (found ${#downloaded[@]} and" \
            "${#tag_headers[@]})" >&2
        exit 1
    fi
    matrix_xcframework="${downloaded[0]}"
    matrix_header="${tag_headers[0]}"
else
    matrix_xcframework="$local_xcframework"
    matrix_header="$root/include/w3d_engine.h"
fi
"$root/tools/build/link-matrix.sh" --xcframework "$matrix_xcframework" --header "$matrix_header"

# ---------------------------------------------------------------------------------------------
# macOS: swift run

echo "==> swift run (macOS)"
output="$(swift run "${swiftpm_args[@]}" ReleaseCheck)"
printf '    %s\n' "${output//$'\n'/$'\n    '}"
if [[ "$(echo "$output" | tail -1)" != "OK $version" ]]; then
    echo "error: expected the last line to be \"OK $version\"" >&2
    exit 1
fi

# ---------------------------------------------------------------------------------------------
# iOS simulator: xcodebuild

echo "==> xcodebuild (generic/platform=iOS Simulator)"
(
    cd "$consumer"
    xcodebuild \
        -scheme ReleaseCheck \
        -destination 'generic/platform=iOS Simulator' \
        -derivedDataPath "$tmp/DerivedData" \
        -clonedSourcePackagesDirPath "$tmp/SourcePackages" \
        -packageCachePath "$tmp/xcode-package-cache" \
        -quiet \
        build
)
echo "    BUILD SUCCEEDED"

echo "==> Release $version works from a clean consumer"
