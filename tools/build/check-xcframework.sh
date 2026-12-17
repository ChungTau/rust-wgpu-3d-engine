#!/usr/bin/env bash
#
# Says whether build/WGPU3DEngineFFI.xcframework was built from the sources of this checkout.
# tools/build/build-xcframework.sh writes build/WGPU3DEngineFFI.stamp beside it, with the
# fingerprint of the sources it built (tools/build/source-fingerprint.sh); this script compares
# that fingerprint with the current one.
#
# Exit status:
#   0  fresh: the stamp matches the sources.
#   1  stale: the sources changed since the build, or there is no stamp (a build by an older
#      script, or a build that failed).
#   2  there is no XCFramework.
#
# The Swift test XCFrameworkFreshnessTests runs this script. Run from anywhere; paths are
# resolved from this script's location.

set -euo pipefail

if [[ $# -gt 0 ]]; then
    case "$1" in
        -h | --help)
            sed -n '3,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
xcframework="build/WGPU3DEngineFFI.xcframework"
stamp="build/WGPU3DEngineFFI.stamp"
rebuild="Run tools/build/build-xcframework.sh"

if [[ ! -d "$root/$xcframework" ]]; then
    echo "missing: there is no $xcframework. $rebuild"
    exit 2
fi

# The value of KEY in the stamp, or empty.
stamp_value() {
    sed -n "s/^$1=//p" "$root/$stamp" | head -n 1
}

if [[ ! -f "$root/$stamp" ]]; then
    echo "stale: $xcframework has no build stamp ($stamp), so it may predate the sources" \
        "(it was built by an older script, or its build failed). $rebuild"
    exit 1
fi

built="$(stamp_value fingerprint)"
profile="$(stamp_value profile)"
commit="$(stamp_value commit)"
ios_only="$(stamp_value ios_only)"
current="$("$root/tools/build/source-fingerprint.sh")"

if [[ -z "$built" || "$built" != "$current" ]]; then
    echo "stale: Rust sources changed since $xcframework was built" \
        "(profile ${profile:-?}, commit ${commit:-?}). $rebuild"
    exit 1
fi

note=""
if [[ "$ios_only" == "1" ]]; then
    note="; iOS only, so swift build and swift test cannot run on the Mac"
fi
echo "fresh: $xcframework matches the sources (profile ${profile:-?}, commit ${commit:-?}$note)"
