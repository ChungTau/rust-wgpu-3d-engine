#!/usr/bin/env bash
#
# Usage: tools/build/verify-slice-fingerprint.sh LIBRARY FINGERPRINT [ARCH ...]
#
# Each thin archive must contain the same FINGERPRINT in markers from all four workspace crates
# (engine-core, engine-render, engine-ios, engine-ffi). A universal Mach-O archive is split with
# lipo and each architecture is checked independently. If ARCH arguments are given, lipo must
# also report exactly those architectures.
#
# Exit status:
#   0  every crate in every architecture carries FINGERPRINT.
#   1  a marker or architecture does not match. Details are printed on standard error.
#   2  usage error, or LIBRARY cannot be read or split.

set -euo pipefail

if [[ $# -eq 1 && ("$1" == "-h" || "$1" == "--help") ]]; then
    sed -n '3,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi
if [[ $# -lt 2 ]]; then
    echo "usage: $0 LIBRARY FINGERPRINT [ARCH ...]" >&2
    exit 2
fi
library="$1"
fingerprint="$2"
shift 2
if ! [[ "$fingerprint" =~ ^[0-9a-z]+$ ]] || [[ "$fingerprint" == "unset" ]]; then
    echo "error: invalid fingerprint: '$fingerprint'" >&2
    exit 2
fi
[[ "$library" == /* ]] || library="$PWD/$library"
if [[ ! -f "$library" || ! -r "$library" ]]; then
    echo "error: cannot read $library" >&2
    exit 2
fi

# The first 12 characters, as in the build script's output.
short() {
    printf '%s' "${1:0:12}"
}

check_markers() {
    local library="$1" markers status values crate value line expected known
    local crates=(engine-core engine-render engine-ios engine-ffi)
    # Every marker once. grep exits 1 when there is none; that is a result, not an error.
    markers="$(LC_ALL=C grep -a -o 'w3d-source-fingerprint:[a-z-]*=[0-9a-z]*;' "$library" |
        LC_ALL=C sort -u)" || {
        status=$?
        # grep: 1 = no match; sort cannot fail on its input. Anything else is a read error.
        if [[ $status -ne 1 ]]; then
            echo "error: cannot read $library" >&2
            return 2
        fi
        markers=""
    }

    local problems=()
    for crate in "${crates[@]}"; do
        values="$(sed -n "s/^w3d-source-fingerprint:$crate=\\([0-9a-z]*\\);\$/\\1/p" <<<"$markers")"
        if [[ -z "$values" ]]; then
            problems+=("$crate carries no marker")
            continue
        fi
        while IFS= read -r value; do
            if [[ "$value" == "$fingerprint" ]]; then
                continue
            elif [[ "$value" == "unset" ]]; then
                problems+=("$crate carries unset (built without W3D_SOURCE_FINGERPRINT)")
            else
                problems+=("$crate carries $(short "$value"), expected $(short "$fingerprint")")
            fi
        done <<<"$values"
    done
    # Markers of crates that are not expected: a renamed crate, or a marker of another library.
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        crate="${line#w3d-source-fingerprint:}"
        crate="${crate%%=*}"
        known=0
        for expected in "${crates[@]}"; do
            [[ "$crate" == "$expected" ]] && known=1
        done
        if [[ $known -eq 0 ]]; then
            problems+=("unexpected marker of '$crate'")
        fi
    done <<<"$markers"

    if [[ ${#problems[@]} -gt 0 ]]; then
        printf '%s\n' "${problems[@]}" >&2
        return 1
    fi
}

check_arch_markers() {
    local arch="$1" archive="$2" problems status
    if problems="$(check_markers "$archive" 2>&1)"; then
        return 0
    else
        status=$?
        printf '%s %s\n' "$arch" "${problems//$'\n'/; }" >&2
        return "$status"
    fi
}

# Thin archives (including the printf fixtures) do not require lipo unless an architecture
# list is supplied. Recognize the four 32-bit and 64-bit universal Mach-O magic values.
if ! magic="$(LC_ALL=C od -An -N4 -tx1 <"$library")"; then
    echo "error: cannot read $library" >&2
    exit 2
fi
universal=0
case "${magic//[[:space:]]/}" in
    cafebabe | bebafeca | cafebabf | bfbafeca) universal=1 ;;
esac

if [[ $universal -eq 0 && $# -eq 0 ]]; then
    check_markers "$library"
    exit 0
fi

if ! arch_output="$(lipo -archs "$library" 2>&1)"; then
    echo "${*:-(universal)} cannot list archive architectures: $arch_output" >&2
    exit 2
fi
read -r -a archs <<<"${arch_output//$'\n'/ }"
if [[ -z "${archs[0]:-}" ]]; then
    echo "${*:-(universal)} archive has no architectures" >&2
    exit 2
fi
if [[ $# -gt 0 ]]; then
    actual="$(printf '%s\n' "${archs[@]}" | LC_ALL=C sort)"
    expected="$(printf '%s\n' "$@" | LC_ALL=C sort)"
    if [[ "$actual" != "$expected" ]]; then
        echo "$* expected archive architectures, found ${archs[*]}" >&2
        exit 1
    fi
fi

if [[ $universal -eq 0 ]]; then
    if [[ ${#archs[@]} -ne 1 ]]; then
        echo "${archs[*]} archive reports multiple architectures without universal Mach-O magic" >&2
        exit 1
    fi
    check_arch_markers "${archs[0]}" "$library"
    exit 0
fi

scratch="$(mktemp -d "${TMPDIR:-/tmp}/w3d-verify-slice.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
for arch in "${archs[@]}"; do
    thin="$scratch/$arch.a"
    if ! problems="$(lipo "$library" -thin "$arch" -output "$thin" 2>&1)"; then
        printf '%s cannot extract archive: %s\n' "$arch" "${problems//$'\n'/; }" >&2
        exit 2
    fi
    check_arch_markers "$arch" "$thin"
done
