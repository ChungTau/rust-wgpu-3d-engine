#!/usr/bin/env bash
#
# Checks a built WGPU3DEngineFFI.xcframework the way a C or C++ app consumes it: every final
# slice, every architecture, linked with default compiler and linker flags. See --help.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/build/link-matrix.sh [options]

Checks the final XCFramework, after packaging, before anything is published. For each
architecture of each slice (arm64 macOS, arm64 iOS, arm64 and x86_64 iOS simulator):

  header   the slice's w3d_engine.h and module.modulemap are byte-identical to the header
           and module map given (by default include/w3d_engine.h and include/module.modulemap);
  exports  `nm -gU` of the slice's archive lists every function the header declares, and no
           other w3d_* function;
  c, c++   tools/build/fixtures/min.c, compiled as C (clang) and as C++ (clang++), links
           against the slice's archive with default flags and the frameworks the Swift
           package links (Foundation, QuartzCore, Metal, CoreGraphics). A generated file that
           takes the address of every function the header declares is linked with it, so
           every export reaches the linker. A link that prints a duplicate-symbol or
           deployment-target warning also fails.

Every slice in the XCFramework must be covered, and every architecture above must be present
(the macOS one unless --ios-only). Nothing is run, only linked. Products and logs go to a fresh
temporary directory, never into the repository.

Options:
  --xcframework PATH               The XCFramework (default: build/WGPU3DEngineFFI.xcframework).
  --header PATH                    The reference header (default: include/w3d_engine.h). Its
                                   directory must also hold module.modulemap.
  --ios-only                       There is no macOS slice: do not require one.
  --deployment-target X.Y          Minimum iOS version to link for (default 15.0, or the value
                                   of IPHONEOS_DEPLOYMENT_TARGET), as in build-xcframework.sh.
  --macos-deployment-target X.Y    Minimum macOS version to link for (default 12.0, or the
                                   value of MACOSX_DEPLOYMENT_TARGET).
  --keep                           Keep the temporary directory and print its path (it is
                                   always kept when a check fails).
  -h, --help                       Show this help.

Exit status is zero only if every check of every cell succeeds.
EOF
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
name="WGPU3DEngineFFI"

xcframework="$root/build/$name.xcframework"
header="$root/include/w3d_engine.h"
ios_only=0
keep=0
ios_deployment="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
macos_deployment="${MACOSX_DEPLOYMENT_TARGET:-12.0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --xcframework)
            [[ $# -ge 2 ]] || { echo "error: --xcframework needs a value" >&2; exit 2; }
            xcframework="$2"
            shift
            ;;
        --xcframework=*) xcframework="${1#*=}" ;;
        --header)
            [[ $# -ge 2 ]] || { echo "error: --header needs a value" >&2; exit 2; }
            header="$2"
            shift
            ;;
        --header=*) header="${1#*=}" ;;
        --ios-only) ios_only=1 ;;
        --deployment-target)
            [[ $# -ge 2 ]] || { echo "error: --deployment-target needs a value" >&2; exit 2; }
            ios_deployment="$2"
            shift
            ;;
        --deployment-target=*) ios_deployment="${1#*=}" ;;
        --macos-deployment-target)
            [[ $# -ge 2 ]] || { echo "error: --macos-deployment-target needs a value" >&2; exit 2; }
            macos_deployment="$2"
            shift
            ;;
        --macos-deployment-target=*) macos_deployment="${1#*=}" ;;
        --keep) keep=1 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

for version in "$ios_deployment" "$macos_deployment"; do
    if ! [[ "$version" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
        echo "error: invalid deployment target: $version" >&2
        exit 2
    fi
done

missing_tools=()
for tool in xcrun xcodebuild python3 cmp comm; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
if [[ ${#missing_tools[@]} -gt 0 ]]; then
    echo "error: missing tools: ${missing_tools[*]} (install Xcode and its command line tools)" >&2
    exit 1
fi

if [[ ! -f "$xcframework/Info.plist" ]]; then
    echo "error: $xcframework is not an XCFramework (no Info.plist);" \
        "build it with tools/build/build-xcframework.sh" >&2
    exit 1
fi
xcframework="$(cd "$xcframework" && pwd)"
if [[ ! -f "$header" ]]; then
    echo "error: no header at $header" >&2
    exit 1
fi
header="$(cd "$(dirname "$header")" && pwd)/$(basename "$header")"
modulemap="$(dirname "$header")/module.modulemap"
if [[ ! -f "$modulemap" ]]; then
    echo "error: no module.modulemap next to $header" >&2
    exit 1
fi
fixture="$root/tools/build/fixtures/min.c"
swift_fixture="$root/tools/build/fixtures/min.swift"

tmp_root="${TMPDIR:-/tmp}"
scratch="$(mktemp -d "${tmp_root%/}/w3d-link-matrix.XXXXXX")"
failures=0
finish() {
    if [[ $keep -eq 1 || $failures -ne 0 ]]; then
        echo "    logs: $scratch"
    else
        rm -rf "$scratch"
    fi
}
trap finish EXIT

# ---------------------------------------------------------------------------------------------
# What the header declares

# Every function the header declares: the w3d_* names followed by `(` once comments and macros
# are gone (the preprocessed header, without line markers). Python's regular expressions rather
# than grep's `\b`, whose meaning as a word boundary differs between greps (BSD, GNU, others).
functions_file="$scratch/header-functions.txt"
xcrun clang -E -P -x c "$header" 2>"$scratch/header-preprocess.log" |
    python3 -I -c '
import re
import sys

names = re.findall(r"(?<![A-Za-z0-9_])(w3d_[A-Za-z0-9_]+)\s*\(", sys.stdin.read())
sys.stdout.write("".join(name + "\n" for name in set(names)))
' | LC_ALL=C sort -u >"$functions_file" || true
function_count="$(wc -l <"$functions_file" | tr -d ' ')"
if [[ "$function_count" -eq 0 ]]; then
    echo "error: found no w3d_* function in $header (see $scratch/header-preprocess.log)" >&2
    failures=1
    exit 1
fi

# A translation unit that takes the address of every declared function. Valid C and C++.
exports_source="$scratch/exports.c"
{
    echo '#include "w3d_engine.h"'
    echo 'typedef void (*w3d_link_matrix_fn)(void);'
    echo '__attribute__((used)) w3d_link_matrix_fn w3d_link_matrix_exports[] = {'
    while read -r function; do
        echo "    (w3d_link_matrix_fn)&$function,"
    done <"$functions_file"
    echo '};'
} >"$exports_source"

# ---------------------------------------------------------------------------------------------
# The slices

# One line per (slice, architecture): identifier, platform, variant ("-" if none),
# architecture, library path and headers path, relative to the XCFramework.
python3 -I - "$xcframework/Info.plist" >"$scratch/slices.txt" <<'PYTHON'
import plistlib
import sys

with open(sys.argv[1], "rb") as handle:
    info = plistlib.load(handle)
for library in info.get("AvailableLibraries", []):
    for arch in library.get("SupportedArchitectures", []):
        print("\t".join([
            library["LibraryIdentifier"],
            library["SupportedPlatform"],
            library.get("SupportedPlatformVariant", "-"),
            arch,
            library["LibraryPath"],
            library.get("HeadersPath", "-"),
        ]))
PYTHON

# The cells: platform, variant, architecture, clang target, SDK.
cells=(
    "ios - arm64 arm64-apple-ios$ios_deployment iphoneos"
    "ios simulator arm64 arm64-apple-ios$ios_deployment-simulator iphonesimulator"
    "ios simulator x86_64 x86_64-apple-ios$ios_deployment-simulator iphonesimulator"
)
if [[ $ios_only -eq 0 ]]; then
    cells=("macos - arm64 arm64-apple-macos$macos_deployment macosx" "${cells[@]}")
fi

echo "==> Link matrix: ${xcframework#"$root/"}"
echo "    $(xcodebuild -version | tr '\n' ' ' | sed 's/ *$//'); $function_count functions in ${header#"$root/"}"

# "ios simulator arm64", "macos arm64": a slice's platform, variant and architecture, for messages.
describe() {
    if [[ "$2" == "-" ]]; then echo "$1 $3"; else echo "$1 $2 $3"; fi
}

# Every (slice, architecture) of the XCFramework must be one of the cells: nothing ships
# untested.
while IFS=$'\t' read -r identifier platform variant arch _ _; do
    covered=0
    for cell in "${cells[@]}"; do
        read -r c_platform c_variant c_arch _ _ <<<"$cell"
        if [[ "$platform" == "$c_platform" && "$variant" == "$c_variant" && "$arch" == "$c_arch" ]]; then
            covered=1
        fi
    done
    if [[ $covered -eq 0 ]]; then
        echo "error: $identifier ($(describe "$platform" "$variant" "$arch")) is not covered by the link matrix" >&2
        failures=$((failures + 1))
    fi
done <"$scratch/slices.txt"

frameworks=(-framework Foundation -framework QuartzCore -framework Metal -framework CoreGraphics)

report() {
    # cell, check, result
    printf "    %-36s %-8s %s\n" "$1" "$2" "$3"
}

links=0
links_ok=0
for cell in "${cells[@]}"; do
    read -r platform variant arch target sdk <<<"$cell"
    slice_line="$(awk -F'\t' -v p="$platform" -v v="$variant" -v a="$arch" \
        '$2 == p && $3 == v && $4 == a { print; exit }' "$scratch/slices.txt")"
    if [[ -z "$slice_line" ]]; then
        report "$target" "slice" "FAIL no slice for $(describe "$platform" "$variant" "$arch")"
        failures=$((failures + 1))
        links=$((links + 3))
        continue
    fi
    IFS=$'\t' read -r identifier _ _ _ library_path headers_path <<<"$slice_line"
    slice="$xcframework/$identifier"
    archive="$slice/$library_path"
    cell_dir="$scratch/$identifier-$arch"
    mkdir -p "$cell_dir"

    # header: the slice carries exactly the reference header and module map.
    slice_headers="$slice/$headers_path/$name"
    if [[ "$headers_path" == "-" ]]; then
        report "$target" "header" "FAIL the slice has no headers"
        failures=$((failures + 1))
    elif ! cmp -s "$header" "$slice_headers/w3d_engine.h"; then
        report "$target" "header" "FAIL $identifier/$headers_path/$name/w3d_engine.h differs"
        failures=$((failures + 1))
    elif ! cmp -s "$modulemap" "$slice_headers/module.modulemap"; then
        report "$target" "header" "FAIL $identifier/$headers_path/$name/module.modulemap differs"
        failures=$((failures + 1))
    else
        report "$target" "header" "OK"
    fi

    # exports: the archive defines every declared function, and no undeclared w3d_* one.
    if [[ ! -f "$archive" ]]; then
        report "$target" "exports" "FAIL no archive at $identifier/$library_path"
        failures=$((failures + 1))
        links=$((links + 3))
        continue
    fi
    # --no-llvm-bc: the symbol tables only. The Rust standard library's objects embed LLVM
    # bitcode that Xcode's nm cannot read when it is newer than Xcode's LLVM.
    if ! xcrun nm -gU --no-llvm-bc -arch "$arch" "$archive" >"$cell_dir/nm.txt" 2>"$cell_dir/nm.log"; then
        report "$target" "exports" "FAIL nm: $(head -1 "$cell_dir/nm.log")"
        failures=$((failures + 1))
    else
        awk '$NF ~ /^_w3d_/ && $(NF - 1) ~ /^[Tt]$/ { print substr($NF, 2) }' "$cell_dir/nm.txt" |
            LC_ALL=C sort -u >"$cell_dir/exports.txt"
        missing="$(LC_ALL=C comm -23 "$functions_file" "$cell_dir/exports.txt")"
        extra="$(LC_ALL=C comm -13 "$functions_file" "$cell_dir/exports.txt")"
        if [[ -n "$missing" ]]; then
            report "$target" "exports" "FAIL missing: $(echo "$missing" | tr '\n' ' ')"
            failures=$((failures + 1))
        elif [[ -n "$extra" ]]; then
            report "$target" "exports" "FAIL not in the header: $(echo "$extra" | tr '\n' ' ')"
            failures=$((failures + 1))
        else
            report "$target" "exports" "OK"
        fi
    fi

    # c, c++, swift: link the minimal client with default flags.
    sysroot="$(xcrun --sdk "$sdk" --show-sdk-path)"
    for language in c c++ swift; do
        links=$((links + 1))
        log="$cell_dir/$language.log"
        case "$language" in
            c | c++)
                if [[ "$language" == "c" ]]; then compiler=clang; else compiler=clang++; fi
                link=(xcrun "$compiler" -isysroot "$sysroot" -target "$target"
                    -I "$slice_headers" -x "$language" "$fixture" "$exports_source"
                    -x none "$archive")
                ;;
            swift)
                # The module map is found in the slice's headers directory, as Xcode does.
                link=(xcrun -sdk "$sdk" swiftc -target "$target"
                    -I "$slice/$headers_path" "$swift_fixture" "$archive")
                ;;
        esac
        if "${link[@]}" "${frameworks[@]}" -o "$cell_dir/min-$language" >"$log" 2>&1; then
            if grep -qiE 'duplicate symbol|built for newer' "$log"; then
                report "$target" "$language" "FAIL linked, but: $(grep -m1 -iE 'duplicate symbol|built for newer' "$log")"
                failures=$((failures + 1))
            else
                warnings="$(grep -ciE '(^|: )warning:' "$log" || true)"
                if [[ "$warnings" -gt 0 ]]; then
                    report "$target" "$language" "OK ($warnings warnings, see $log)"
                    keep=1
                else
                    report "$target" "$language" "OK"
                fi
                links_ok=$((links_ok + 1))
            fi
        else
            reason="$(grep -m1 -E '^ld: [0-9]' "$log" || grep -m1 'error:' "$log" || tail -1 "$log")"
            report "$target" "$language" "FAIL $reason"
            failures=$((failures + 1))
        fi
    done
done

if [[ $failures -ne 0 ]]; then
    echo "error: link matrix: $failures checks failed; $links_ok of $links links succeeded" >&2
    exit 1
fi
echo "==> Link matrix: $links_ok of $links links (C, C++, Swift) OK; headers and exports match"
