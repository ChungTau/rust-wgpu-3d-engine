#!/usr/bin/env bash
#
# Builds build/WGPU3DEngineFFI.xcframework: the engine-ffi static library for iOS devices, the
# iOS simulator (arm64 + x86_64) and, unless --ios-only, macOS (arm64), with the C header and
# its module map. The Swift package (Package.swift) uses it as a binary target.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/build/build-xcframework.sh [options]

Options:
  --release                 Optimised build (default).
  --debug                   Debug build (no stripping).
  --ios-only                Skip the macOS slice. Without it, `swift build` and `swift test`
                            cannot run on the Mac.
  --deployment-target X.Y   Minimum iOS version of the Rust code (default 15.0, or the value of
                            IPHONEOS_DEPLOYMENT_TARGET).
  --no-strip                Keep debug symbols in release builds.
  --zip                     Also write build/WGPU3DEngineFFI.xcframework.zip and print its
                            SwiftPM checksum.
  -h, --help                Show this help.

Environment:
  CARGO_TARGET_DIR          Cargo's target directory (default: <repo>/target).
  MACOSX_DEPLOYMENT_TARGET  Minimum macOS version of the macOS slice (default 12.0).

The macOS slice is arm64 only: it exists so that `swift build` / `swift test` work on Apple
silicon Macs, not for shipping macOS apps.
EOF
}

profile="release"
ios_only=0
zip=0
strip_symbols=1
ios_deployment="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
macos_deployment="${MACOSX_DEPLOYMENT_TARGET:-12.0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) profile="release" ;;
        --debug) profile="debug" ;;
        --ios-only) ios_only=1 ;;
        --zip) zip=1 ;;
        --no-strip) strip_symbols=0 ;;
        --deployment-target)
            [[ $# -ge 2 ]] || { echo "error: --deployment-target needs a value" >&2; exit 2; }
            ios_deployment="$2"
            shift
            ;;
        --deployment-target=*) ios_deployment="${1#*=}" ;;
        -h | --help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! [[ "$ios_deployment" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
    echo "error: invalid deployment target: $ios_deployment" >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

name="WGPU3DEngineFFI"
library="lib${name}.a"
target_dir="${CARGO_TARGET_DIR:-$root/target}"
out_dir="$root/build"
stage="$out_dir/xcframework-staging"
xcframework="$out_dir/${name}.xcframework"

ios_device="aarch64-apple-ios"
ios_sim_arm="aarch64-apple-ios-sim"
ios_sim_x86="x86_64-apple-ios"
macos="aarch64-apple-darwin"

targets=("$ios_device" "$ios_sim_arm" "$ios_sim_x86")
if [[ $ios_only -eq 0 ]]; then
    targets+=("$macos")
fi

# ---------------------------------------------------------------------------------------------
# Tools

missing_tools=()
for tool in cargo rustup xcodebuild xcrun lipo strip; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
if [[ ${#missing_tools[@]} -gt 0 ]]; then
    echo "error: missing tools: ${missing_tools[*]}" >&2
    echo "Install Xcode (with its command line tools) and rustup (https://rustup.rs)." >&2
    exit 1
fi

installed_targets="$(rustup target list --installed)"
missing_targets=()
for target in "${targets[@]}"; do
    grep -qx "$target" <<<"$installed_targets" || missing_targets+=("$target")
done
if [[ ${#missing_targets[@]} -gt 0 ]]; then
    echo "error: missing Rust targets: ${missing_targets[*]}" >&2
    echo "Install them with:" >&2
    echo "  rustup target add ${missing_targets[*]}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------------------------
# Build

cargo_profile_args=()
profile_dir="debug"
if [[ "$profile" == "release" ]]; then
    cargo_profile_args=(--release)
    profile_dir="release"
fi

echo "==> Building engine-ffi ($profile; iOS $ios_deployment; macOS $macos_deployment)"
for target in "${targets[@]}"; do
    echo "--> $target"
    if [[ "$target" == "$macos" ]]; then
        MACOSX_DEPLOYMENT_TARGET="$macos_deployment" \
            cargo build -p engine-ffi --locked --target "$target" ${cargo_profile_args[@]+"${cargo_profile_args[@]}"}
    else
        IPHONEOS_DEPLOYMENT_TARGET="$ios_deployment" \
            cargo build -p engine-ffi --locked --target "$target" ${cargo_profile_args[@]+"${cargo_profile_args[@]}"}
    fi
    built="$target_dir/$target/$profile_dir/libengine_ffi.a"
    if [[ ! -f "$built" ]]; then
        echo "error: cargo did not produce $built" >&2
        exit 1
    fi
    # Not `nm | grep -q`: with pipefail, grep's early exit would fail the pipeline.
    exported="$(nm -gU "$built" 2>/dev/null || true)"
    if ! grep -q " _w3d_abi_version$" <<<"$exported"; then
        echo "error: $built does not export w3d_abi_version" >&2
        exit 1
    fi
done

lib_of() {
    echo "$target_dir/$1/$profile_dir/libengine_ffi.a"
}

# ---------------------------------------------------------------------------------------------
# Stage
#
# The header and the module map go into a subdirectory named after the module. Every static
# XCFramework's headers are copied into the same include directory of an app's build; a
# module.modulemap at the top of that directory would collide with another package's. Clang
# finds `<include dir>/WGPU3DEngineFFI/module.modulemap` when Swift imports WGPU3DEngineFFI.

rm -rf "$stage"
mkdir -p "$stage/headers/$name" "$stage/ios" "$stage/ios-simulator"
cp "$root/include/w3d_engine.h" "$root/include/module.modulemap" "$stage/headers/$name/"

cp "$(lib_of "$ios_device")" "$stage/ios/$library"
lipo -create "$(lib_of "$ios_sim_arm")" "$(lib_of "$ios_sim_x86")" \
    -output "$stage/ios-simulator/$library"
staged=("$stage/ios/$library" "$stage/ios-simulator/$library")
if [[ $ios_only -eq 0 ]]; then
    mkdir -p "$stage/macos"
    cp "$(lib_of "$macos")" "$stage/macos/$library"
    staged+=("$stage/macos/$library")
fi

size_of() {
    # Bytes, portable between BSD and GNU stat.
    stat -f %z "$1" 2>/dev/null || stat -c %s "$1"
}

human() {
    awk -v b="$1" 'BEGIN { split("B KiB MiB GiB", u); i = 1; while (b >= 1024 && i < 4) { b /= 1024; i++ } printf "%.1f %s", b, u[i] }'
}

if [[ "$profile" == "release" && $strip_symbols -eq 1 ]]; then
    echo "==> Stripping debug symbols (copies only; cargo's outputs are untouched)"
    for lib in "${staged[@]}"; do
        before="$(size_of "$lib")"
        strip -S "$lib" 2>/dev/null || xcrun strip -S "$lib"
        after="$(size_of "$lib")"
        printf "    %-40s %12s -> %12s\n" "${lib#"$stage/"}" "$(human "$before")" "$(human "$after")"
    done
fi

# ---------------------------------------------------------------------------------------------
# XCFramework

echo "==> Creating $name.xcframework"
rm -rf "$xcframework"
create_args=()
for lib in "${staged[@]}"; do
    create_args+=(-library "$lib" -headers "$stage/headers")
done
xcodebuild -create-xcframework "${create_args[@]}" -output "$xcframework" >/dev/null

echo "==> Slices"
for slice in "$xcframework"/*/; do
    slice_lib="$slice$library"
    [[ -f "$slice_lib" ]] || continue
    archs="$(lipo -archs "$slice_lib")"
    # The highest minimum OS version among the objects: the library's effective minimum.
    minos="$(otool -l "$slice_lib" 2>/dev/null | awk '/LC_BUILD_VERSION/ { getline; getline; getline; if ($1 == "minos") print $2 }' | sort -V | tail -1)"
    printf "    %-32s %-14s %12s  minimum OS %s\n" "$(basename "$slice")" "$archs" \
        "$(human "$(size_of "$slice_lib")")" "${minos:-?}"
done
echo "    total: $(du -sh "$xcframework" | awk '{ print $1 }')"

if [[ $zip -eq 1 ]]; then
    archive="$out_dir/${name}.xcframework.zip"
    rm -f "$archive"
    (cd "$out_dir" && ditto -c -k --keepParent "${name}.xcframework" "${name}.xcframework.zip")
    echo "==> $archive ($(human "$(size_of "$archive")"))"
    echo "    checksum: $(swift package compute-checksum "$archive")"
fi

echo "==> Done: ${xcframework#"$root/"}"
