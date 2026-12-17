#!/usr/bin/env bash
#
# Builds build/WGPU3DEngineFFI.xcframework: the engine-ffi static library for iOS devices, the
# iOS simulator (arm64 + x86_64) and, unless --ios-only, macOS (arm64), with the C header and
# its module map. The Swift package (Package.swift) uses it as a binary target. The licences
# of the library and of every crate it links go into its LICENSES/ directory. The finished
# XCFramework is checked by tools/build/link-matrix.sh: every slice must link into a minimal C,
# C++ and Swift client with default flags.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/build/build-xcframework.sh [options]

Options:
  --release                 Optimised build with the shipping profile (default; currently
                            `dist-naga-z`, see Profiles below).
  --profile NAME            Optimised build with the Cargo profile NAME instead: one of the
                            `dist-*` profiles of the root Cargo.toml, or `release` (no LTO,
                            the profile tests and benchmarks use; for comparisons only).
  --debug                   Debug build (the `dev` profile).
  --ios-only                Skip the macOS slice. Without it, `swift build` and `swift test`
                            cannot run on the Mac.
  --deployment-target X.Y   Minimum iOS version of the Rust code (default 15.0, or the value of
                            IPHONEOS_DEPLOYMENT_TARGET).
  --strip                   Strip debug symbols from the archives of an optimised build
                            (strip -S). Opt-in: with Xcode 27.2 a stripped archive of the
                            non-LTO `release` profile no longer links into an app (duplicate
                            symbols); stripped `dist-*` archives have passed. The link matrix
                            decides; it cannot be skipped with --strip.
  --no-strip                Keep debug symbols (the default; kept for compatibility).
  --skip-link-check         Do not run tools/build/link-matrix.sh on the result. For quick
                            local iterations only; not with --strip or --zip.
  --zip                     Also write build/WGPU3DEngineFFI.xcframework.zip and print its
                            SwiftPM checksum. The archive holds the one .xcframework
                            directory, with fixed file order, times and permissions.
  --check-lto ARCHIVE       Only run the LTO check of `dist-*` builds (see Profiles) on
                            ARCHIVE and exit: 0 if it passes, 1 if not. Builds nothing; for
                            testing the check itself (a `--profile release` archive must fail).
  -h, --help                Show this help.

Output:
  build/WGPU3DEngineFFI.xcframework           The XCFramework. Its LICENSES/ directory holds
                                              LICENSE-MIT, LICENSE-APACHE and
                                              THIRD-PARTY-LICENSES.txt.
  build/THIRD-PARTY-LICENSES.txt              The same third-party notices, written by
                                              tools/release/third-party-licenses.sh.
  build/WGPU3DEngineFFI.xcframework.zip       With --zip.
  build/WGPU3DEngineFFI.stamp                 key=value lines: the fingerprint of the sources
                                              it was built from (tools/build/
                                              source-fingerprint.sh), the profile, the commit
                                              whether it is iOS only, and markers=1 (every
                                              slice carries the fingerprint). Written last, when
                                              the build has succeeded;
                                              tools/build/check-xcframework.sh compares it with
                                              the sources. Not part of the XCFramework or its
                                              archive.

Source fingerprint in the library:
  The script exports W3D_SOURCE_FINGERPRINT (the fingerprint above) to Cargo. Each workspace
  crate (engine-core, engine-render, engine-ios, engine-ffi) embeds it as the private marker
  `w3d-source-fingerprint:<crate>=<fingerprint>;` (crates/*/src/source_fingerprint.rs; not a
  C symbol, no function), and Cargo rebuilds the four crates when it changes. The script checks
  each target's library and every architecture of the finished XCFramework. A target that
  fails its fingerprint check is cleaned (the four crates and vendor/wgpu-hal) and rebuilt
  once; a second failure is an error.

  Each target and profile directory records the checkout that last verified its library in
  <target dir>/<target>/<profile dir>/.w3d-xcframework-owner (dev uses debug). When the
  directory exists and has a different or missing owner, the script prints a notice and
  cleans the five crates for that target and profile. Cargo checks those path crates by
  modification time, so another checkout's output can look up to date. Shared target directories
  support serial builds only. Use one target directory per checkout to avoid the rebuild.

Environment:
  CARGO_TARGET_DIR          Cargo's target directory (default: <repo>/target). Shared with
                            another checkout, it costs a rebuild of the engine's crates (see
                            Source fingerprint in the library).
  MACOSX_DEPLOYMENT_TARGET  Minimum macOS version of the macOS slice (default 12.0).
  RUSTFLAGS, CARGO_ENCODED_RUSTFLAGS
                            Kept. Optimised builds add --remap-path-prefix options so that no
                            absolute path of this machine (the repository, the target
                            directory, Cargo's home) is embedded in the library.

Profiles:
  Optimised builds compile the static library alone (`cargo rustc --crate-type staticlib`):
  with engine-ffi's second crate type (rlib) Cargo would silently drop the profile's LTO. A
  `dist-*` build checks that LTO took effect and fails otherwise: `ar t` must list the archive,
  no per-crate object of naga or wgpu may be left, and exactly one Rust object besides
  compiler_builtins' must remain, engine_ffi's (fat LTO merges every crate into it). All `dist-*` profiles use fat LTO, one codegen unit and
  panic = unwind; they differ in opt-level:
    dist-o3       3 everywhere (speed; LTO only)
    dist-s        "s" everywhere
    dist-z        "z" everywhere (smallest)
    dist-hybrid   "z" for the dependencies (naga, wgpu-core, ...), 3 for the engine crates
                  and glam
    dist-naga-z   3 everywhere except naga (shader translation) at "z"
  The archives are not stripped: an app links them with -dead_strip (Xcode's default for
  Release, DEAD_CODE_STRIPPING = YES) and strips its own executable.

The macOS slice is arm64 only: it exists so that `swift build` / `swift test` work on Apple
silicon Macs, not for shipping macOS apps.
EOF
}

# The profile --release selects, the shipping profile: dist-naga-z, the smallest dist-* profile
# whose encode + submit CPU time stays within 5% of the `release` profile (no LTO). Measured on
# an M5 Pro (docs/performance.md): worst row +3.6 to +4.8%, -30% app size against `release`.
# dist-o3 is the alternative if a warm first frame matters more than 0.5 MB: same CPU time
# (+4.1 to +4.4%), about 2 to 3 ms less on the warm first frame, about 0.5 MB larger.
default_profile="dist-naga-z"
profile="$default_profile"
ios_only=0
zip=0
strip_symbols=0
link_check=1
ios_deployment="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
macos_deployment="${MACOSX_DEPLOYMENT_TARGET:-12.0}"
check_lto_only=""

# LTO check of a `dist-*` archive; fails closed. Without LTO the archive holds one object per
# crate and codegen unit (`naga-<hash>.naga.<cgu>.rcgu.o`, ...); fat LTO merges them into one,
# engine_ffi's. Prints the reason and returns 1 unless `ar t` lists the archive, no per-crate
# object of the big dependencies is left, and exactly one Rust object besides compiler_builtins'
# (kept apart by rustc) remains, engine_ffi's.
check_lto() {
    local archive="$1" members rust_objects count
    if ! members="$(ar t "$archive")" || [[ -z "$members" ]]; then
        echo "error: cannot list the members of $archive (ar t); the LTO check fails closed" >&2
        return 1
    fi
    if grep -Eq "^(naga|wgpu_core|wgpu_hal|wgpu)-" <<<"$members"; then
        echo "error: $archive was not built with LTO (it still holds per-crate objects of" \
            "naga / wgpu); the profile must set lto and be built as a staticlib alone" >&2
        return 1
    fi
    rust_objects="$(grep -E '\.rcgu\.o$' <<<"$members" | grep -Ev '^compiler_builtins-' || true)"
    count="$(grep -c . <<<"$rust_objects" || true)"
    if [[ "$count" -ne 1 ]] || ! grep -Eq '^engine_ffi-[0-9a-f]+\.engine_ffi\.' <<<"$rust_objects"; then
        echo "error: $archive does not look like a fat-LTO build: expected one Rust object" \
            "(engine_ffi's) besides compiler_builtins', found $count" >&2
        return 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) profile="$default_profile" ;;
        --debug) profile="dev" ;;
        --profile)
            [[ $# -ge 2 ]] || { echo "error: --profile needs a value" >&2; exit 2; }
            profile="$2"
            shift
            ;;
        --profile=*) profile="${1#*=}" ;;
        --ios-only) ios_only=1 ;;
        --zip) zip=1 ;;
        --strip) strip_symbols=1 ;;
        --no-strip) strip_symbols=0 ;;
        --skip-link-check) link_check=0 ;;
        --check-lto)
            [[ $# -ge 2 ]] || { echo "error: --check-lto needs an archive" >&2; exit 2; }
            check_lto_only="$2"
            shift
            ;;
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

if [[ -n "$check_lto_only" ]]; then
    check_lto "$check_lto_only" || exit 1
    echo "LTO check passed: $check_lto_only"
    exit 0
fi

if ! [[ "$ios_deployment" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
    echo "error: invalid deployment target: $ios_deployment" >&2
    exit 2
fi
if [[ "$profile" == "debug" ]]; then
    profile="dev"
fi
if ! [[ "$profile" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "error: invalid profile name: $profile" >&2
    exit 2
fi
if [[ "$profile" == "test" || "$profile" == "bench" ]]; then
    echo "error: --profile $profile is not a profile to ship" >&2
    exit 2
fi
# Every profile but `dev` is an optimised build.
optimised=1
[[ "$profile" == "dev" ]] && optimised=0
if [[ $strip_symbols -eq 1 && $optimised -eq 0 ]]; then
    echo "error: --strip applies to optimised builds only" >&2
    exit 2
fi
if [[ $link_check -eq 0 && ($strip_symbols -eq 1 || $zip -eq 1) ]]; then
    echo "error: --skip-link-check cannot be combined with --strip or --zip: a stripped or" \
        "archived XCFramework must pass the link matrix" >&2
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
stamp="$out_dir/${name}.stamp"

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
required_tools=(cargo rustup xcodebuild xcrun lipo strip python3 grep sort)
if [[ $zip -eq 1 ]]; then
    required_tools+=(zip swift)
fi
for tool in "${required_tools[@]}"; do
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

# The fingerprint of the sources, taken before anything is compiled: a source edited during the
# build then makes the result read as stale. The old stamp goes first, so a build that fails
# never leaves one that matches.
rm -f "$stamp"
fingerprint="$("$root/tools/build/source-fingerprint.sh")"
commit="$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
verify="$root/tools/build/verify-slice-fingerprint.sh"
# Each workspace crate embeds this value (crates/*/src/source_fingerprint.rs). Cargo records the
# variable in the crates' dep-info, so a new fingerprint rebuilds them even when the modification
# times say they are up to date (another checkout's output in a shared target directory).
export W3D_SOURCE_FINGERPRINT="$fingerprint"

# Cargo's output directory of the profile.
profile_dir="$profile"
[[ "$profile" == "dev" ]] && profile_dir="debug"
if [[ $optimised -eq 1 ]]; then

    # Panic locations and similar strings carry the absolute paths of the sources: those of
    # the dependencies point into Cargo's home, which names the user. Remap them, appending to
    # the caller's flags (CARGO_ENCODED_RUSTFLAGS takes precedence over RUSTFLAGS in Cargo).
    # When several prefixes match, rustc applies the last one given. Debug builds keep the
    # real paths, which debuggers need to find the sources.
    sep=$'\x1f'
    cargo_home="${CARGO_HOME:-$HOME/.cargo}"
    remap="--remap-path-prefix=$root=.${sep}--remap-path-prefix=$target_dir=target"
    remap+="${sep}--remap-path-prefix=$cargo_home=cargo-home"
    if [[ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]]; then
        CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}${sep}${remap}"
    elif [[ -n "${RUSTFLAGS:-}" ]]; then
        read -r -a rustflags_words <<<"$RUSTFLAGS"
        joined="$(IFS="$sep"; echo "${rustflags_words[*]}")"
        CARGO_ENCODED_RUSTFLAGS="${joined}${sep}${remap}"
    else
        CARGO_ENCODED_RUSTFLAGS="$remap"
    fi
    export CARGO_ENCODED_RUSTFLAGS
fi

# Optimised builds: the static library alone. engine-ffi's crate types are staticlib and rlib
# (the rlib is for its tests and Rust users); with both, Cargo passes no `-C lto`, so the
# profile's LTO would silently not happen. `cargo rustc --crate-type` overrides the crate types
# of this one build (Rust 1.64+) without changing the manifest. Debug builds stay as they were.
if [[ $optimised -eq 1 ]]; then
    cargo_build=(cargo rustc -p engine-ffi --lib --locked --profile "$profile" --crate-type staticlib)
else
    cargo_build=(cargo build -p engine-ffi --locked)
fi

# The crates whose outputs Cargo checks by modification time only: the workspace crates and the
# path dependency vendor/wgpu-hal. Registry crates are immutable per version.
engine_crates=(engine-core engine-render engine-ios engine-ffi wgpu-hal)

# clean_engine_crates TARGET: removes the five crates' outputs of this profile for TARGET.
clean_engine_crates() {
    local args=() crate
    for crate in "${engine_crates[@]}"; do
        args+=(-p "$crate")
    done
    cargo clean --locked "${args[@]}" --target "$1" --profile "$profile" 2>&1 | sed 's/^/    /'
}

# indent: standard input, each line indented by four spaces.
indent() {
    local line
    while IFS= read -r line; do
        printf '    %s\n' "$line"
    done
}

# build_target TARGET: one target's library.
build_target() {
    if [[ "$1" == "$macos" ]]; then
        MACOSX_DEPLOYMENT_TARGET="$macos_deployment" "${cargo_build[@]}" --target "$1"
    else
        IPHONEOS_DEPLOYMENT_TARGET="$ios_deployment" "${cargo_build[@]}" --target "$1"
    fi
}

echo "==> Building engine-ffi (profile $profile; iOS $ios_deployment; macOS $macos_deployment;" \
    "source fingerprint ${fingerprint:0:12})"
for target in "${targets[@]}"; do
    echo "--> $target"
    # Cargo can reuse another checkout's path crates on modification time alone. The
    # fingerprint catches stale workspace crates, and this guard also covers vendor/wgpu-hal.
    slot_dir="$target_dir/$target/$profile_dir"
    owner_file="$slot_dir/.w3d-xcframework-owner"
    owner=""
    [[ -f "$owner_file" ]] && owner="$(head -n 1 "$owner_file")"
    # Invalidate ownership before Cargo can change anything. A failed build or clean must
    # leave the slot unowned, even if this checkout previously owned it.
    rm -f "$owner_file"
    if [[ -d "$slot_dir" && "$owner" != "$root" ]]; then
        echo "notice: the target directory $slot_dir was last used by" \
            "${owner:-a checkout that left no record}, not by $root; cleaning" \
            "${engine_crates[*]} (target $target, profile $profile)." \
            "Use one Cargo target directory per checkout to avoid this rebuild."
        clean_engine_crates "$target"
    fi
    build_target "$target"
    built="$slot_dir/libengine_ffi.a"
    if [[ ! -f "$built" ]]; then
        echo "error: cargo did not produce $built" >&2
        exit 1
    fi
    # The library must carry this build's fingerprint in all four crates. If not, Cargo reused
    # stale output: clean the engine's crates for this target and build it once more.
    if ! problems="$("$verify" "$built" "$fingerprint" 2>&1)"; then
        echo "notice: $target: the library was not built from these sources" \
            "(${problems//$'\n'/; }); cleaning" \
            "${engine_crates[*]} for $target and building it again"
        clean_engine_crates "$target"
        build_target "$target"
        if ! problems="$("$verify" "$built" "$fingerprint" 2>&1)"; then
            echo "error: $target: $built was not built from these sources, even after" \
                "cleaning the engine's crates:" >&2
            indent <<<"$problems" >&2
            echo "Use one Cargo target directory (CARGO_TARGET_DIR) per checkout, or remove" \
                "$target_dir/$target/$profile_dir." >&2
            exit 1
        fi
    fi
    # LTO guard (see check_lto): LTO can be silently skipped, for example when the library is
    # built together with its rlib again.
    if [[ "$profile" == dist* ]]; then
        check_lto "$built" || exit 1
    fi
    # Not `nm | grep -q`: with pipefail, grep's early exit would fail the pipeline.
    exported="$(nm -gU "$built" 2>/dev/null || true)"
    if ! grep -q " _w3d_abi_version$" <<<"$exported"; then
        echo "error: $built does not export w3d_abi_version" >&2
        exit 1
    fi
    # Publish only a verified target, in a single rename within its profile directory.
    owner_tmp="$(mktemp "$owner_file.XXXXXX")"
    if ! printf '%s\n' "$root" >"$owner_tmp" || ! mv -f "$owner_tmp" "$owner_file"; then
        rm -f "$owner_tmp"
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

# Archive tools (strip, lipo, libtool) write the current time and the user's ids into the
# archives' symbol table headers unless ZERO_AR_DATE is set; with it the output depends only on
# the input.
export ZERO_AR_DATE=1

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

if [[ $optimised -eq 1 && $strip_symbols -eq 1 ]]; then
    echo "==> Stripping debug symbols (--strip; copies only; cargo's outputs are untouched)"
    for lib in "${staged[@]}"; do
        before="$(size_of "$lib")"
        strip -S "$lib" 2>/dev/null || xcrun strip -S "$lib"
        after="$(size_of "$lib")"
        printf "    %-40s %12s -> %12s\n" "${lib#"$stage/"}" "$(human "$before")" "$(human "$after")"
    done
fi

# Optimised archives keep their symbols, so they must not name this machine: the
# --remap-path-prefix options above replace these prefixes. (The Rust toolchain's own
# prebuilt objects carry paths of the machines that built it; those are not checked.)
if [[ $optimised -eq 1 ]]; then
    local_prefixes=("$root" "$target_dir" "$cargo_home")
    if [[ -n "${HOME:-}" && "$HOME" != "/" ]]; then
        local_prefixes+=("$HOME")
    fi
    for lib in "${staged[@]}"; do
        for prefix in "${local_prefixes[@]}"; do
            if LC_ALL=C grep -q -a -F "$prefix" "$lib"; then
                echo "error: ${lib#"$stage/"} contains the local path $prefix" >&2
                exit 1
            fi
        done
    done
fi

# ---------------------------------------------------------------------------------------------
# XCFramework

echo "==> Creating $name.xcframework"
rm -rf "$xcframework"
# An archive of an earlier build no longer matches what is built now.
rm -f "$out_dir/${name}.xcframework.zip"
create_args=()
for lib in "${staged[@]}"; do
    create_args+=(-library "$lib" -headers "$stage/headers")
done
xcodebuild -create-xcframework "${create_args[@]}" -output "$xcframework" >/dev/null
"$root/tools/build/verify-xcframework-fingerprints.sh" "$xcframework" "$fingerprint" "$ios_only"
# xcodebuild lists the libraries in no fixed order; sort them so the file is reproducible.
python3 -I - "$xcframework/Info.plist" <<'PYTHON'
import plistlib
import sys

path = sys.argv[1]
with open(path, "rb") as handle:
    info = plistlib.load(handle)
info["AvailableLibraries"].sort(key=lambda library: library["LibraryIdentifier"])
with open(path, "wb") as handle:
    plistlib.dump(info, handle, fmt=plistlib.FMT_XML, sort_keys=True)
PYTHON

# The licences travel with the binary: the project's own and those of every linked crate.
echo "==> Licences"
"$root/tools/release/third-party-licenses.sh" --output "$out_dir/THIRD-PARTY-LICENSES.txt" 2>&1 |
    sed 's/^==> /    /'
mkdir -p "$xcframework/LICENSES"
cp "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$out_dir/THIRD-PARTY-LICENSES.txt" \
    "$xcframework/LICENSES/"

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

# The finished XCFramework, as an app links it: before anything is archived or published.
if [[ $link_check -eq 1 ]]; then
    matrix_args=(--xcframework "$xcframework" --deployment-target "$ios_deployment"
        --macos-deployment-target "$macos_deployment")
    if [[ $ios_only -eq 1 ]]; then
        matrix_args+=(--ios-only)
    fi
    if ! "$root/tools/build/link-matrix.sh" "${matrix_args[@]}"; then
        echo "error: ${xcframework#"$root/"} failed the link matrix; do not use or publish it" >&2
        if [[ $strip_symbols -eq 1 ]]; then
            echo "       It was built with --strip; build without it." >&2
        fi
        exit 1
    fi
else
    echo "warning: --skip-link-check: ${xcframework#"$root/"} was not link-checked" >&2
fi

# The stamp, once the XCFramework is complete and has passed the link matrix (if it ran).
# markers=1: every slice carries the fingerprint (checked above, and by check-xcframework.sh).
printf 'fingerprint=%s\nprofile=%s\ncommit=%s\nios_only=%s\nmarkers=1\n' \
    "$fingerprint" "$profile" "$commit" "$ios_only" >"$stamp.tmp"
mv -f "$stamp.tmp" "$stamp"
echo "==> Stamp: ${stamp#"$root/"} (fingerprint ${fingerprint:0:12})"

if [[ $zip -eq 1 ]]; then
    archive="$out_dir/${name}.xcframework.zip"
    rm -f "$archive"
    # A copy with fixed permissions and times, archived in a fixed order and without extra
    # attributes (zip -X: no owner ids or extended timestamps), so the archive depends only on
    # the contents. The zip root holds exactly the .xcframework directory, as SwiftPM requires.
    zip_stage="$out_dir/zip-staging"
    rm -rf "$zip_stage"
    mkdir -p "$zip_stage"
    cp -R "$xcframework" "$zip_stage/"
    find "$zip_stage" -type d -exec chmod 755 {} +
    find "$zip_stage" -type f -exec chmod 644 {} +
    find "$zip_stage" -exec touch -h -t 200001010000.00 {} +
    (cd "$zip_stage" && find "${name}.xcframework" -print | LC_ALL=C sort |
        zip -X -q "$archive" -@)
    rm -rf "$zip_stage"
    echo "==> $archive ($(human "$(size_of "$archive")"))"
    echo "    checksum: $(swift package compute-checksum "$archive")"
fi

echo "==> Done: ${xcframework#"$root/"}"
