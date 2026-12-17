#!/usr/bin/env bash
#
# Tests source-fingerprint verification against printf archives, a lipo stub and XCFramework
# plists. Runs on macOS or Linux with bash and Python 3.
#
# Exit status: 0 when every case behaves as expected, 1 otherwise.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
verify="$root/tools/build/verify-slice-fingerprint.sh"
work="$(mktemp -d "${TMPDIR:-/tmp}/w3d-verify-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

good="$(printf 'a%.0s' {1..64})"
other="$(printf 'b%.0s' {1..64})"
crates=(engine-core engine-render engine-ios engine-ffi)
failures=0

# marker CRATE VALUE: one marker, between binary noise as in an object file.
marker() {
    printf '\0\1\2w3d-source-fingerprint:%s=%s;\0\377' "$1" "$2"
}

# all VALUE [SKIP]: the markers of every crate but SKIP, with VALUE.
all() {
    local crate
    for crate in "${crates[@]}"; do
        [[ "$crate" == "${2:-}" ]] || marker "$crate" "$1"
    done
}

# lib NAME: the fake library NAME, from standard input.
lib() {
    cat >"$work/$1.a"
}

# expect STATUS NAME MESSAGE COMMAND ...: check status and an optional diagnostic substring.
expect() {
    local want="$1" name="$2" message="$3" got=0 output
    shift 3
    output="$("$@" 2>&1)" || got=$?
    if [[ "$got" -ne "$want" ]]; then
        echo "FAIL $name: exit $got, expected $want: $output"
        failures=$((failures + 1))
    elif [[ -n "$message" && "$output" != *"$message"* ]]; then
        echo "FAIL $name: message '$output' does not contain '$message'"
        failures=$((failures + 1))
    else
        echo "ok   $name"
    fi
}

expect_slice() {
    local want="$1" name="$2" message="${3:-}"
    expect "$want" "$name" "$message" "$verify" "$work/$name.a" "$good"
}

all "$good" | lib four-correct-markers
expect_slice 0 four-correct-markers

{ all "$good"; all "$good"; } | lib fat-library-two-architectures
expect_slice 0 fat-library-two-architectures

all "$good" engine-ios | lib one-crate-missing
expect_slice 1 one-crate-missing "engine-ios carries no marker"

{ all "$good" engine-render; marker engine-render unset; } | lib one-unset
expect_slice 1 one-unset "engine-render carries unset"

# The mixed-slice case: one architecture of a fat library is stale.
{ all "$good"; marker engine-render "$other"; } | lib mixed-slice
expect_slice 1 mixed-slice "engine-render carries bbbbbbbbbbbb, expected aaaaaaaaaaaa"

{ all "$good" engine-core; marker engine-core "$other"; } | lib one-wrong-value
expect_slice 1 one-wrong-value "engine-core carries bbbbbbbbbbbb"

printf '\0\1binary\0' | lib no-markers-at-all
expect_slice 1 no-markers-at-all "engine-core carries no marker"

# A marker split by a binary NUL is not a marker: neither counted as present ...
{ all "$good" engine-ffi; printf 'w3d-source-fingerprint:engine-ffi=\0%s;' "$good"; } |
    lib split-marker-not-counted
expect_slice 1 split-marker-not-counted "engine-ffi carries no marker"

# ... nor as a second value next to the right one.
{ all "$good"; printf 'w3d-source-fingerprint:engine-ffi=%s\0%s;' "${other:0:8}" "$other"; } |
    lib split-wrong-marker-ignored
expect_slice 0 split-wrong-marker-ignored

{ all "$good"; marker engine-extra "$good"; } | lib unexpected-crate
expect_slice 1 unexpected-crate "unexpected marker of 'engine-extra'"

# Usage errors.
check_usage() {
    local name="$1" got=0
    shift
    "$verify" "$@" >/dev/null 2>&1 || got=$?
    if [[ "$got" -ne 2 ]]; then
        echo "FAIL $name: exit $got, expected 2"
        failures=$((failures + 1))
    else
        echo "ok   $name"
    fi
}
all "$good" >"$work/lib.a"
check_usage usage-no-arguments
check_usage usage-missing-library "$work/does-not-exist.a" "$good"
check_usage usage-unset-fingerprint "$work/lib.a" unset
check_usage usage-bad-fingerprint "$work/lib.a" "ABC;"

# The stub reports the supplied architectures and extracts the associated component. The fat
# fixture also contains the concatenated bytes so a whole-file marker scan would pass.
mkdir "$work/bin"
cat >"$work/bin/lipo" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 2 && "$1" == "-archs" ]]; then
    cat "$2.archs"
elif [[ $# -eq 5 && "$2" == "-thin" && "$4" == "-output" ]]; then
    cp "$1.$3" "$5"
else
    exit 2
fi
STUB
chmod +x "$work/bin/lipo"
export PATH="$work/bin:$PATH"

arm="$work/arm64.a"
intel="$work/x86_64.a"
legacy="$work/legacy.a"
all "$good" >"$arm"
cp "$arm" "$intel"
printf 'older binary without source metadata' >"$legacy"

fat() {
    local output="$1"
    cp "$2" "$output.arm64"
    cp "$3" "$output.x86_64"
    { printf '\312\376\272\276'; cat "$2" "$3"; } >"$output"
    printf 'x86_64 arm64\n' >"$output.archs"
}

fat "$work/actual-fat.a" "$arm" "$intel"
expect_slice 0 actual-fat
fat "$work/legacy-component.a" "$arm" "$legacy"
expect_slice 1 legacy-component "x86_64 engine-core carries no marker"
{ marker engine-core "$good"; marker engine-render "$good"; } | lib partial-arm
{ marker engine-ios "$good"; marker engine-ffi "$good"; } | lib partial-intel
fat "$work/complementary-components.a" "$work/partial-arm.a" "$work/partial-intel.a"
expect_slice 1 complementary-components "x86_64 engine-core carries no marker"

checkout="$work/checkout"
fixture_scripts="$checkout/tools/build"
mkdir -p "$fixture_scripts"
cp "$root"/tools/build/{check-xcframework,verify-slice-fingerprint,verify-xcframework-fingerprints}.sh "$fixture_scripts/"
printf '#!/usr/bin/env bash\necho %s\n' "$good" >"$fixture_scripts/source-fingerprint.sh"
chmod +x "$fixture_scripts/source-fingerprint.sh"
check="$fixture_scripts/check-xcframework.sh"
verify_bundle="$fixture_scripts/verify-xcframework-fingerprints.sh"
expect 2 no-xcframework "missing:" "$check"

bundle="$checkout/build/WGPU3DEngineFFI.xcframework"
device="$bundle/ios-arm64/libWGPU3DEngineFFI.a"
simulator="$bundle/ios-arm64_x86_64-simulator/libWGPU3DEngineFFI.a"
macos="$bundle/macos-arm64/libWGPU3DEngineFFI.a"
mkdir -p "${device%/*}" "${simulator%/*}" "${macos%/*}"
cp "$arm" "$device"
cp "$arm" "$macos"
printf 'arm64\n' >"$device.archs"
printf 'arm64\n' >"$macos.archs"
fat "$simulator" "$arm" "$intel"

write_plist() {
    python3 -I - "$bundle/Info.plist" "$1" <<'PYTHON'
import plistlib
import sys

path, case = sys.argv[1:]
device = dict(
    LibraryIdentifier="ios-arm64", LibraryPath="libWGPU3DEngineFFI.a",
    SupportedArchitectures=["arm64"], SupportedPlatform="ios",
)
simulator = dict(
    LibraryIdentifier="ios-arm64_x86_64-simulator", LibraryPath="libWGPU3DEngineFFI.a",
    SupportedArchitectures=["x86_64", "arm64"], SupportedPlatform="ios",
    SupportedPlatformVariant="simulator",
)
macos = dict(
    LibraryIdentifier="macos-arm64", LibraryPath="libWGPU3DEngineFFI.a",
    SupportedArchitectures=["arm64"], SupportedPlatform="macos",
)
entries = [simulator, device]
if case != "ios-only":
    entries.append(macos)
if case == "duplicate-slice":
    entries.append(device)
elif case == "duplicate-arch":
    simulator["SupportedArchitectures"].append("arm64")
elif case == "wrong-path":
    device["LibraryPath"] = "wrong.a"
elif case == "wrong-variant":
    simulator["SupportedPlatformVariant"] = "maccatalyst"
elif case == "extra-slice":
    entries.append(dict(device, LibraryIdentifier="ios-arm64-extra"))

with open(path, "wb") as handle:
    plistlib.dump({"AvailableLibraries": entries}, handle)
PYTHON
}

stamp="$checkout/build/WGPU3DEngineFFI.stamp"
write_stamp() {
    printf 'fingerprint=%s\nprofile=debug\nios_only=%s\n' "${3:-$good}" "$1" >"$stamp"
    if [[ -n "$2" ]]; then
        printf 'markers=%s\n' "$2" >>"$stamp"
    fi
}

write_plist full
expect 1 no-stamp "has no build stamp" "$check"
write_stamp 0 ''
expect 1 no-markers-in-stamp "has no markers=1" "$check"
write_stamp 0 0
expect 1 wrong-markers-in-stamp "has no markers=1" "$check"
write_stamp '' 1
expect 1 no-ios-only-in-stamp "has no valid ios_only" "$check"
write_stamp 2 1
expect 1 wrong-ios-only-in-stamp "has no valid ios_only" "$check"
write_stamp 0 1 "$other"
expect 1 changed-source-fingerprint "Rust sources changed" "$check"
write_stamp 0 1
expect 0 full-bundle "fresh:" "$check"

fat "$simulator" "$arm" "$legacy"
expect 1 legacy-simulator-component 'stale: ios-arm64_x86_64-simulator was not built from these sources (x86_64 ' "$check"
fat "$simulator" "$arm" "$intel"
printf 'arm64\n' >"$simulator.archs"
expect 1 missing-architecture "expected archive architectures, found arm64" "$check"
printf 'x86_64 arm64 arm64e\n' >"$simulator.archs"
expect 1 extra-architecture "expected archive architectures, found x86_64 arm64 arm64e" "$check"
printf 'x86_64 arm64e\n' >"$simulator.archs"
expect 1 wrong-architecture "expected archive architectures, found x86_64 arm64e" "$check"
printf 'arm64 arm64\n' >"$simulator.archs"
expect 1 duplicate-archive-architecture "expected archive architectures, found arm64 arm64" "$check"
printf 'x86_64 arm64\n' >"$simulator.archs"
mv "$simulator.x86_64" "$work/moved-intel"
expect 1 missing-fat-component "x86_64 cannot extract archive" "$check"
mv "$work/moved-intel" "$simulator.x86_64"

for invalid in duplicate-slice duplicate-arch wrong-path wrong-variant extra-slice; do
    write_plist "$invalid"
    expect 1 "plist-$invalid" "Info.plist" "$verify_bundle" "$bundle" "$good" 0
done
write_plist full

mv "$device" "$work/moved-device"
expect 1 missing-device-archive 'stale: ios-arm64 was not built from these sources (arm64 missing' "$check"
mv "$work/moved-device" "$device"
cp "$legacy" "$device"
expect 1 stale-device-archive 'stale: ios-arm64 was not built from these sources (arm64 engine-core' "$check"
cp "$arm" "$device"

write_plist ios-only
expect 1 undeclared-macos-archive "unexpected XCFramework archive" "$verify_bundle" "$bundle" "$good" 1
mv "${macos%/*}" "$work/moved-macos"
expect 1 removed-archive-and-entry "missing XCFramework slices in Info.plist: macos-arm64" "$check"
write_stamp 1 1
expect 0 ios-only-bundle "fresh:" "$check"
mv "$work/moved-macos" "${macos%/*}"
write_plist full
expect 1 ios-only-stamp-with-full-bundle "unexpected XCFramework slice in Info.plist" "$check"
write_stamp 0 1
expect 0 restored-full-bundle "fresh:" "$check"

if [[ $failures -gt 0 ]]; then
    echo "verify-slice-fingerprint-test: $failures failed"
    exit 1
fi
echo "verify-slice-fingerprint-test: all passed"
