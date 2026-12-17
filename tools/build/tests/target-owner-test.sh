#!/usr/bin/env bash
#
# Exercises build-xcframework.sh with two fixture checkouts and mocked Cargo and Xcode.
# The fixture libraries still go through the real per-target fingerprint verifier.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
work="$(cd "$(mktemp -d "${TMPDIR:-/tmp}/w3d-target-owner.XXXXXX")" && pwd -P)"
trap 'rm -rf "$work"' EXIT

bin="$work/bin"
a="$work/checkout A"
b="$work/checkout B"
device=aarch64-apple-ios
sim_arm=aarch64-apple-ios-sim
sim_x86=x86_64-apple-ios
mac=aarch64-apple-darwin
ios_targets=("$device" "$sim_arm" "$sim_x86")
targets=("${ios_targets[@]}" "$mac")
owner_name=.w3d-xcframework-owner
export MOCK_CARGO_LOG="$work/cargo.log"
export MOCK_BUNDLE_LOG="$work/bundle.log"
export MOCK_FINGERPRINT=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
mkdir -p "$bin"
export PATH="$bin:$PATH"

cat >"$bin/cargo" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' "$*" >>"$MOCK_CARGO_LOG"
operation="$1"
target=
profile=dev
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) target="$2"; shift ;;
        --profile) profile="$2"; shift ;;
    esac
    shift
done
[[ -n "$target" ]]
profile_dir="$profile"
[[ "$profile" == dev ]] && profile_dir=debug
slot="$CARGO_TARGET_DIR/$target/$profile_dir"
archive="$slot/libengine_ffi.a"
if [[ -e "$slot/.w3d-xcframework-owner" ]]; then
    echo "error: Cargo ran while the slot still had an owner" >&2
    exit 1
fi

case "$operation" in
    clean) rm -f "$archive" ;;
    build | rustc)
        mkdir -p "$slot"
        if [[ "$target" == "${MOCK_FAIL_TARGET:-}" ]]; then
            printf 'partial output\n' >"$archive"
            exit 31
        fi
        fingerprint="$W3D_SOURCE_FINGERPRINT"
        if [[ "$target" == "${MOCK_RETRY_TARGET:-}" && ! -f "$CARGO_TARGET_DIR/retry-used" ]]; then
            touch "$CARGO_TARGET_DIR/retry-used"
            fingerprint=unset
        fi
        for crate in engine-core engine-render engine-ios engine-ffi; do
            printf '\0w3d-source-fingerprint:%s=%s;\0' "$crate" "$fingerprint"
        done >"$archive"
        ;;
    *) exit 1 ;;
esac
MOCK

cat >"$bin/mock-tool" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail

case "${0##*/}" in
    rustup) printf '%s\n' aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios aarch64-apple-darwin ;;
    nm) printf '00000000 T _w3d_abi_version\n' ;;
    lipo)
        [[ $# -eq 5 && "$1" == -create && "$4" == -output ]]
        cat "$2" "$3" >"$5"
        ;;
    xcodebuild)
        [[ "$1" == -create-xcframework ]]
        while [[ "$1" != -output ]]; do shift; done
        mkdir -p "$2"
        python3 -I -c 'import plistlib, sys; sys.stdout.buffer.write(plistlib.dumps({"AvailableLibraries": []}))' \
            >"$2/Info.plist"
        ;;
    *) exit 1 ;;
esac
MOCK

chmod +x "$bin/cargo" "$bin/mock-tool"
for tool in rustup xcodebuild xcrun lipo nm strip; do
    ln -s mock-tool "$bin/$tool"
done

for checkout in "$a" "$b"; do
    mkdir -p "$checkout/tools/build" "$checkout/tools/release" "$checkout/include"
    cp "$root/tools/build/build-xcframework.sh" "$root/tools/build/verify-slice-fingerprint.sh" \
        "$checkout/tools/build/"
    touch "$checkout/LICENSE-MIT" "$checkout/LICENSE-APACHE" \
        "$checkout/include/w3d_engine.h" "$checkout/include/module.modulemap"

    cat >"$checkout/tools/build/source-fingerprint.sh" <<'MOCK'
#!/usr/bin/env bash
printf '%s\n' "$MOCK_FINGERPRINT"
MOCK
    cat >"$checkout/tools/build/verify-xcframework-fingerprints.sh" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 3 && "$1" == "$PWD/build/WGPU3DEngineFFI.xcframework" && -f "$1/Info.plist" ]]
[[ "$2" == "$MOCK_FINGERPRINT" && ( "$3" == 0 || "$3" == 1 ) ]]
printf '%s\n' "$3" >>"$MOCK_BUNDLE_LOG"
exit "${MOCK_BUNDLE_STATUS:-0}"
MOCK
    cat >"$checkout/tools/release/third-party-licenses.sh" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 && "$1" == --output ]]
touch "$2"
MOCK
    chmod +x "$checkout/tools/build/"*.sh "$checkout/tools/release/third-party-licenses.sh"
done

# run EXPECTED_STATUS CHECKOUT [BUILD_FLAGS...]
run() {
    local expected_status="$1" checkout="$2" status=0
    shift 2
    : >"$MOCK_CARGO_LOG"
    : >"$MOCK_BUNDLE_LOG"
    "$checkout/tools/build/build-xcframework.sh" --skip-link-check "$@" >"$work/build.log" 2>&1 || status=$?
    if [[ "$status" -ne "$expected_status" ]]; then
        cat "$work/build.log" >&2
        echo "error: build $* for $checkout returned $status, expected $expected_status" >&2
        exit 1
    fi
}

# expect_cleans PROFILE [TARGET...]: assert the full argument order and target order.
expect_cleans() {
    local profile="$1" target
    shift
    for target in "$@"; do
        printf 'clean --locked -p engine-core -p engine-render -p engine-ios -p engine-ffi -p wgpu-hal --target %s --profile %s\n' \
            "$target" "$profile"
    done >"$work/expected.log"
    sed -n '/^clean /p' "$MOCK_CARGO_LOG" >"$work/actual.log"
    diff -u "$work/expected.log" "$work/actual.log"
}

# expect_owners CHECKOUT PROFILE_DIR TARGET...
expect_owners() {
    local checkout="$1" profile_dir="$2" target
    shift 2
    for target in "$@"; do
        printf '%s\n' "$checkout" | diff -u - "$CARGO_TARGET_DIR/$target/$profile_dir/$owner_name"
    done
}

export CARGO_TARGET_DIR="$work/profile-switch"
run 0 "$a" --debug
expect_cleans dev
run 0 "$b" --profile release
expect_cleans release
expect_owners "$a" debug "${targets[@]}"
expect_owners "$b" release "${targets[@]}"
run 0 "$b" --debug
expect_cleans dev "${targets[@]}"
expect_owners "$b" debug "${targets[@]}"
grep -Fq "was last used by $a, not by $b;" "$work/build.log"
run 0 "$b" --profile debug
expect_cleans dev
run 0 "$b" --profile release
expect_cleans release
echo "ok   profile switches preserve ownership of other profiles"

export CARGO_TARGET_DIR="$work/target-switch"
run 0 "$a" --debug
run 0 "$b" --debug --ios-only
expect_cleans dev "${ios_targets[@]}"
expect_owners "$b" debug "${ios_targets[@]}"
expect_owners "$a" debug "$mac"
printf '1\n' | diff -u - "$MOCK_BUNDLE_LOG"
run 0 "$b" --debug
expect_cleans dev "$mac"
expect_owners "$b" debug "${targets[@]}"
printf '0\n' | diff -u - "$MOCK_BUNDLE_LOG"
echo "ok   iOS-only builds leave macOS ownership untouched"

export CARGO_TARGET_DIR="$work/no-owner"
mkdir -p "$CARGO_TARGET_DIR/$sim_arm/debug"
printf '%s\n' "$a" >"$CARGO_TARGET_DIR/$owner_name"
run 0 "$a" --debug
expect_cleans dev "$sim_arm"
expect_owners "$a" debug "${targets[@]}"
grep -Fq "was last used by a checkout that left no record, not by $a;" "$work/build.log"
echo "ok   an existing slot without an owner is cleaned despite the old global record"

export CARGO_TARGET_DIR="$work/failed-rebuild"
run 0 "$a" --debug
MOCK_FAIL_TARGET="$device" run 31 "$b" --debug
expect_cleans dev "$device"
[[ ! -e "$CARGO_TARGET_DIR/$device/debug/$owner_name" ]]
expect_owners "$a" debug "$sim_arm" "$sim_x86" "$mac"
run 0 "$a" --debug
expect_cleans dev "$device"
expect_owners "$a" debug "${targets[@]}"
echo "ok   a failed rebuild leaves its slot unowned and the next build cleans it"

MOCK_RETRY_TARGET="$sim_arm" run 0 "$a" --debug
expect_cleans dev "$sim_arm"
expect_owners "$a" debug "${targets[@]}"
grep -Fq "$sim_arm: the library was not built from these sources" "$work/build.log"
echo "ok   a stale target is cleaned and retried before its owner is recorded"

MOCK_BUNDLE_STATUS=32 run 32 "$a" --debug --ios-only
printf '1\n' | diff -u - "$MOCK_BUNDLE_LOG"
[[ ! -e "$a/build/WGPU3DEngineFFI.stamp" ]]
echo "ok   the bundle verifier runs without the link matrix and failure removes the stamp"

echo "target-owner-test: all passed"
