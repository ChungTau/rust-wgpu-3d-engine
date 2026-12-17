#!/usr/bin/env bash
#
# Usage: tools/build/tests/shared-target-dir-test.sh [--keep]
#
# Two checkouts that share one Cargo target directory must not get each other's code in their
# XCFramework (the reproduction of out/review-876bb70/investigate-stamp.md):
#
#   1. two copies of this checkout, A and B (the files git knows of, without .git); B gets one
#      extra line in crates/engine-ffi/src/library.rs, a marker string;
#   2. every file of both copies gets the same old modification time, after both edits, so
#      Cargo's modification-time check cannot tell B's sources from A's output;
#   3. one shared CARGO_TARGET_DIR;
#   4. build-xcframework.sh --debug --ios-only --skip-link-check in A, then in B;
#   5. every slice of B carries B's fingerprint in all four crates and none of A's;
#      check-xcframework.sh in B says fresh; B's library holds B's marker string, A's does not;
#   6. A's device slice copied into B's XCFramework: check-xcframework.sh in B exits 1 and names
#      the slice;
#   7. B's build printed the target-directory notice.
#
# With W3D_SHARED_TARGET_TEST_WITHOUT_CURE=1 the test builds A and B as the script did before
# the fix (plain `cargo build -p engine-ffi` per target, no fingerprint, no owner guard, no
# check) and makes the same assertions on B's libraries: it must then fail, which shows that it
# reproduces the problem.
#
# Environment:
#   CARGO_TARGET_DIR   The shared target directory. Default: a new one in the test's temporary
#                      directory (a full debug build of three iOS targets). Given, A's build
#                      reuses its dependencies; afterwards it names B (a removed copy) as its
#                      owner, so the next build-xcframework.sh there cleans the engine's crates
#                      once.
#
# Options:
#   --keep   Keep the temporary directory (copies, logs, and the default target directory).
#
# Needs git, python3, Xcode and the Rust iOS targets (as build-xcframework.sh). Exit status 0
# when every assertion holds, 1 otherwise.

set -euo pipefail

keep=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --keep) keep=1 ;;
        -h | --help) sed -n '3,37p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
without_cure="${W3D_SHARED_TARGET_TEST_WITHOUT_CURE:-0}"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
tmp="${TMPDIR:-/tmp}"
work="$(cd "$(mktemp -d "${tmp%/}/w3d-shared-target.XXXXXX")" && pwd -P)"
if [[ $keep -eq 0 ]]; then
    trap 'rm -rf "$work"' EXIT
else
    echo "Keeping $work"
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}"
a="$work/A"
b="$work/B"
marker_b="w3d-shared-target-test-B"
ios_targets=(aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios)
failures=0

pass() { echo "ok   $1"; }
fail() {
    echo "FAIL $1"
    failures=$((failures + 1))
}

# 1. The copies: every file git knows of, tracked or untracked, without ignored ones.
echo "==> Copying the checkout to A and B ($work)"
python3 -I - "$root" "$a" "$b" <<'PYTHON'
import os
import shutil
import subprocess
import sys

root, *destinations = sys.argv[1:]
listed = subprocess.run(
    ["git", "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    capture_output=True, check=True,
).stdout
for entry in listed.split(b"\0"):
    if not entry:
        continue
    path = entry.decode("utf-8", "surrogateescape")
    source = os.path.join(root, path)
    if not os.path.lexists(source):
        continue
    for destination in destinations:
        target = os.path.join(destination, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)
PYTHON
library_rs="crates/engine-ffi/src/library.rs"
printf '\n#[used]\nstatic W3D_SHARED_TARGET_TEST_B: [u8; %d] = *b"%s";\n' \
    "${#marker_b}" "$marker_b" >>"$b/$library_rs"

# 2. One old modification time for every file and directory of both copies.
find "$a" "$b" -exec touch -h -t 202001010000.00 {} +

fingerprint_a="$("$a/tools/build/source-fingerprint.sh")"
fingerprint_b="$("$b/tools/build/source-fingerprint.sh")"
if [[ "$fingerprint_a" == "$fingerprint_b" ]]; then
    echo "error: A and B have the same fingerprint; the edit of B did not take" >&2
    exit 1
fi
echo "    A ${fingerprint_a:0:12}, B ${fingerprint_b:0:12}, target directory $CARGO_TARGET_DIR"

# contains FILE TEXT: whether FILE holds TEXT.
contains() {
    LC_ALL=C grep -q -a -F "$2" "$1"
}

# 3 and 4. The builds, A first.
if [[ "$without_cure" == "1" ]]; then
    echo "==> W3D_SHARED_TARGET_TEST_WITHOUT_CURE=1: building as before the fix"
    for copy in "$a" "$b"; do
        for target in "${ios_targets[@]}"; do
            echo "--> $(basename "$copy") $target"
            (cd "$copy" && env -u W3D_SOURCE_FINGERPRINT IPHONEOS_DEPLOYMENT_TARGET=15.0 \
                cargo build -p engine-ffi --locked --target "$target") >>"$work/build-$(basename "$copy").log" 2>&1
        done
    done
    for target in "${ios_targets[@]}"; do
        built="$CARGO_TARGET_DIR/$target/debug/libengine_ffi.a"
        if contains "$built" "$marker_b"; then
            pass "B's $target library holds B's marker string"
        else
            fail "B's $target library lacks B's marker string: Cargo linked A's code"
        fi
    done
else
    for copy in "$a" "$b"; do
        name="$(basename "$copy")"
        echo "==> Building $name's XCFramework (log: $work/build-$name.log)"
        if ! "$copy/tools/build/build-xcframework.sh" --debug --ios-only --skip-link-check \
            >"$work/build-$name.log" 2>&1; then
            tail -n 30 "$work/build-$name.log" >&2
            echo "error: the build of $name failed" >&2
            exit 1
        fi
        # The staged copies are not needed; they are as large as the XCFramework.
        rm -rf "$copy/build/xcframework-staging"
    done

    xcframework_a="$a/build/WGPU3DEngineFFI.xcframework"
    xcframework_b="$b/build/WGPU3DEngineFFI.xcframework"
    verify="$root/tools/build/verify-slice-fingerprint.sh"

    # 5. Every slice of B: B's fingerprint, none of A's, B's marker string. A's: no B string.
    slices=0
    for slice_lib in "$xcframework_b"/*/libWGPU3DEngineFFI.a; do
        [[ -f "$slice_lib" ]] || continue
        slices=$((slices + 1))
        slice="$(basename "$(dirname "$slice_lib")")"
        if problems="$("$verify" "$slice_lib" "$fingerprint_b" 2>&1)"; then
            pass "B's $slice carries B's fingerprint in all four crates"
        else
            fail "B's $slice: ${problems//$'\n'/; }"
        fi
        if contains "$slice_lib" "=$fingerprint_a;"; then
            fail "B's $slice carries A's fingerprint"
        else
            pass "B's $slice carries none of A's fingerprint"
        fi
        if contains "$slice_lib" "$marker_b"; then
            pass "B's $slice holds B's marker string"
        else
            fail "B's $slice lacks B's marker string: it holds A's code"
        fi
    done
    [[ $slices -eq 2 ]] || fail "B's XCFramework has $slices slices, expected 2"
    for slice_lib in "$xcframework_a"/*/libWGPU3DEngineFFI.a; do
        slice="$(basename "$(dirname "$slice_lib")")"
        if contains "$slice_lib" "$marker_b"; then
            fail "A's $slice holds B's marker string"
        else
            pass "A's $slice does not hold B's marker string"
        fi
    done
    if output="$("$b/tools/build/check-xcframework.sh" 2>&1)"; then
        pass "check-xcframework.sh in B: $output"
    else
        fail "check-xcframework.sh in B: $output"
    fi

    # 7. The owner guard's notice.
    if grep -q -F "was last used by $a, not by $b;" "$work/build-B.log"; then
        pass "B's build printed the target-directory notice"
    else
        fail "B's build did not print the target-directory notice"
    fi

    # 6. A's device slice in B's XCFramework.
    device="ios-arm64/libWGPU3DEngineFFI.a"
    cp "$xcframework_a/$device" "$xcframework_b/$device"
    status=0
    output="$("$b/tools/build/check-xcframework.sh" 2>&1)" || status=$?
    if [[ $status -eq 1 && "$output" == "stale: ios-arm64 was not built from these sources"* ]]; then
        pass "with A's device slice, check-xcframework.sh in B: $output"
    else
        fail "with A's device slice, check-xcframework.sh in B exited $status: $output"
    fi
fi

if [[ $failures -gt 0 ]]; then
    echo "shared-target-dir-test: $failures failed"
    exit 1
fi
echo "shared-target-dir-test: all passed"
