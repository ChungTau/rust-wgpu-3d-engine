#!/usr/bin/env bash
#
# Prepares a release: builds the XCFramework archive, points Package.swift's binary target at
# the release download and prints the commands that publish it. Publishes nothing. See --help.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/release/prepare-release.sh VERSION [options]
       tools/release/prepare-release.sh --restore

Prepares release VERSION (MAJOR.MINOR.PATCH, equal to [workspace.package] version in
Cargo.toml):

  1. builds build/WGPU3DEngineFFI.xcframework.zip and build/THIRD-PARTY-LICENSES.txt
     (tools/build/build-xcframework.sh --release --zip: unstripped archives, checked by
     tools/build/link-matrix.sh before they are zipped);
  2. unzips the archive into a temporary directory and runs tools/build/link-matrix.sh on
     that copy, the bytes that will be published;
  3. computes the archive's checksum (swift package compute-checksum);
  4. rewrites the block between `// BEGIN binary-target` and `// END binary-target` in
     Package.swift to download the archive from the GitHub release vVERSION;
  5. checks that the rewritten manifest parses and has exactly that URL and checksum;
  6. writes release notes to build/release-notes-vVERSION.md and prints the git and gh
     commands that publish the release, for the maintainer to review and run.

It never commits, tags, pushes or calls gh. The release commit is meant to live only on the
tag: it is made on a detached HEAD, and `git checkout main` afterwards brings back the
local-path manifest.

Options:
  --repo-url URL   Repository URL (default: [workspace.package] repository in Cargo.toml).
  --allow-dirty    Run even if tracked files have uncommitted changes (for testing; the
                   printed `git commit -am` would include them).
  --restore        Put the local-path binary target back in Package.swift (to abort a
                   prepared release) and exit.
  -h, --help       Show this help.

Requires git, swift, python3, unzip and what tools/build/build-xcframework.sh requires.
EOF
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
manifest="$root/Package.swift"
name="WGPU3DEngineFFI"

# The block as it is on `main`; keep the two identical. --restore writes it back verbatim.
# shellcheck disable=SC2016
local_block='        // BEGIN binary-target: on `main` this is the locally built XCFramework; tagged
        // releases replace this block with the release download (tools/release/prepare-release.sh).
        .binaryTarget(name: "WGPU3DEngineFFI", path: "build/WGPU3DEngineFFI.xcframework"),
        // END binary-target'

version=""
repo_url=""
allow_dirty=0
restore=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-url)
            [[ $# -ge 2 ]] || { echo "error: --repo-url needs a value" >&2; exit 2; }
            repo_url="$2"
            shift
            ;;
        --repo-url=*) repo_url="${1#*=}" ;;
        --allow-dirty) allow_dirty=1 ;;
        --restore) restore=1 ;;
        -h | --help) usage; exit 0 ;;
        -*) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)
            [[ -z "$version" ]] || { echo "error: more than one VERSION given" >&2; exit 2; }
            version="$1"
            ;;
    esac
    shift
done

for tool in git python3 unzip; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool is required" >&2; exit 1; }
done

# Replaces the delimited block of Package.swift with the contents of the file $1.
replace_block() {
    python3 -I - "$manifest" "$1" <<'PYTHON'
import re
import sys

manifest, block_file = sys.argv[1], sys.argv[2]
with open(manifest, encoding="utf-8") as handle:
    lines = handle.read().split("\n")
with open(block_file, encoding="utf-8") as handle:
    block = handle.read().rstrip("\n").split("\n")
begin = [i for i, line in enumerate(lines) if re.match(r"\s*// BEGIN binary-target\b", line)]
end = [i for i, line in enumerate(lines) if re.match(r"\s*// END binary-target\b", line)]
if len(begin) != 1 or len(end) != 1 or begin[0] > end[0]:
    sys.exit("error: Package.swift must contain exactly one `// BEGIN binary-target` line "
             "followed by one `// END binary-target` line")
lines[begin[0]:end[0] + 1] = block
with open(manifest, "w", encoding="utf-8", newline="\n") as handle:
    handle.write("\n".join(lines))
PYTHON
}

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

if [[ $restore -eq 1 ]]; then
    [[ -z "$version" ]] || { echo "error: --restore takes no VERSION" >&2; exit 2; }
    printf '%s\n' "$local_block" >"$work/block"
    replace_block "$work/block"
    echo "==> Package.swift uses the local build again (build/$name.xcframework)"
    exit 0
fi

# ---------------------------------------------------------------------------------------------
# Checks

if [[ -z "$version" ]]; then
    echo "error: VERSION is required" >&2
    usage >&2
    exit 2
fi
if ! [[ "$version" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    echo "error: VERSION must be MAJOR.MINOR.PATCH, for example 0.1.0 (got: $version)" >&2
    exit 2
fi
tag="v$version"

# A value of the [workspace.package] table of the root Cargo.toml (a plain "string").
workspace_package_value() {
    awk -v key="$1" '
        /^[[:space:]]*\[/ { section = $0; gsub(/[[:space:]]/, "", section); next }
        section == "[workspace.package]" && $0 ~ "^[[:space:]]*" key "[[:space:]]*=" {
            value = $0
            sub(/^[^=]*=[[:space:]]*"/, "", value)
            sub(/".*$/, "", value)
            print value
            exit
        }
    ' "$root/Cargo.toml"
}

cargo_version="$(workspace_package_value version)"
if [[ "$cargo_version" != "$version" ]]; then
    echo "error: VERSION $version differs from [workspace.package] version in Cargo.toml" \
        "(${cargo_version:-none})" >&2
    exit 1
fi

if [[ -z "$repo_url" ]]; then
    repo_url="$(workspace_package_value repository)"
fi
repo_url="${repo_url%/}"
repo_url="${repo_url%.git}"
if ! [[ "$repo_url" =~ ^https://[^[:space:]\"]+$ ]]; then
    echo "error: the repository URL must be https:// (got: ${repo_url:-none});" \
        "set [workspace.package] repository or pass --repo-url" >&2
    exit 1
fi

cd "$root"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    if [[ $allow_dirty -eq 0 ]]; then
        echo "error: tracked files have uncommitted changes (see git status);" \
            "commit or stash them first, or pass --allow-dirty for a test run" >&2
        exit 1
    fi
    echo "warning: tracked files have uncommitted changes (--allow-dirty)" >&2
fi
if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    echo "error: tag $tag already exists" >&2
    exit 1
fi
branch="$(git symbolic-ref --quiet --short HEAD || echo "(detached)")"
if [[ "$branch" != "main" ]]; then
    echo "warning: HEAD is $branch, not main; the release commit will be made on top of it" >&2
fi

# ---------------------------------------------------------------------------------------------
# Build, link matrix and checksum

# Unstripped: the default. A stripped archive fails to link into C and C++ apps (see
# tools/build/link-matrix.sh); the build runs the link matrix before it zips.
"$root/tools/build/build-xcframework.sh" --release --zip

archive="build/$name.xcframework.zip"
licenses="build/THIRD-PARTY-LICENSES.txt"
for file in "$archive" "$licenses"; do
    [[ -f "$root/$file" ]] || { echo "error: the build did not produce $file" >&2; exit 1; }
done

# Once more on what is published: the XCFramework as it comes out of the archive.
mkdir "$work/unzipped"
unzip -q "$root/$archive" -d "$work/unzipped"
"$root/tools/build/link-matrix.sh" --xcframework "$work/unzipped/$name.xcframework"

checksum="$(swift package compute-checksum "$root/$archive")"
if ! [[ "$checksum" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: unexpected checksum: $checksum" >&2
    exit 1
fi
download_url="$repo_url/releases/download/$tag/$name.xcframework.zip"

# ---------------------------------------------------------------------------------------------
# Package.swift

cat >"$work/block" <<EOF
        // BEGIN binary-target: release $tag, the XCFramework attached to the GitHub release.
        // Written by tools/release/prepare-release.sh; on \`main\` this block is the local build.
        .binaryTarget(
            name: "$name",
            url: "$download_url",
            checksum: "$checksum"
        ),
        // END binary-target
EOF
replace_block "$work/block"
echo "==> Package.swift now downloads $download_url"

# The manifest cache is off: a cached evaluation of the previous manifest must not answer.
if ! swift package --package-path "$root" --manifest-cache none dump-package >"$work/dump.json"; then
    echo "error: the rewritten Package.swift does not parse; restoring the local block" >&2
    printf '%s\n' "$local_block" >"$work/block"
    replace_block "$work/block"
    exit 1
fi
if ! python3 -I - "$work/dump.json" "$name" "$download_url" "$checksum" <<'PYTHON'
import json
import sys

path, name, url, checksum = sys.argv[1:]
with open(path) as handle:
    package = json.load(handle)
targets = [t for t in package["targets"] if t["name"] == name]
if len(targets) != 1:
    sys.exit(f"error: the manifest has {len(targets)} targets named {name}")
target = targets[0]
problems = []
if target.get("type") != "binary":
    problems.append(f"type is {target.get('type')!r}, not 'binary'")
if target.get("url") != url:
    problems.append(f"url is {target.get('url')!r}")
if target.get("checksum") != checksum:
    problems.append(f"checksum is {target.get('checksum')!r}")
if target.get("path") is not None:
    problems.append(f"path is {target.get('path')!r}")
if problems:
    sys.exit("error: binary target " + name + ": " + "; ".join(problems))
PYTHON
then
    printf '%s\n' "$local_block" >"$work/block"
    replace_block "$work/block"
    echo "error: Package.swift was restored to the local block" >&2
    exit 1
fi
echo "==> swift package dump-package: $name is url + checksum, as written"

# ---------------------------------------------------------------------------------------------
# Release notes

notes="build/release-notes-$tag.md"
# The CHANGELOG section of this version, if there is one ("## 0.1.0 - date" or "## [0.1.0]").
changes="$(awk -v v="$version" '
    BEGIN { gsub(/\./, "\\.", v); pattern = "^## \\[?" v "\\]?([^0-9.].*)?$" }
    /^## / { if (inside) exit; if ($0 ~ pattern) { inside = 1; next } }
    inside { print }
' "$root/CHANGELOG.md" 2>/dev/null | sed -e '/./,$!d' || true)"
if [[ -z "$changes" ]]; then
    echo "warning: CHANGELOG.md has no section for $version; edit $notes before publishing" >&2
fi
{
    if [[ -n "$changes" ]]; then
        printf '%s\n\n' "$changes"
    fi
    cat <<EOF
## Swift Package Manager

\`\`\`swift
.package(url: "$repo_url", from: "$version")
\`\`\`

The package downloads \`$name.xcframework.zip\` from this release (iOS 15+ devices and
simulators; an arm64 macOS slice for \`swift build\` and \`swift test\`).

- Checksum (SwiftPM, SHA-256): \`$checksum\`
- Licences: \`$name.xcframework/LICENSES/\` in the archive; the third-party notices are
  also attached as \`THIRD-PARTY-LICENSES.txt\`.
EOF
} >"$root/$notes"

# ---------------------------------------------------------------------------------------------
# What the maintainer runs

cat <<EOF

==> Release $tag is prepared. Nothing has been committed, tagged or published.

    archive:   $archive
    checksum:  $checksum
    licences:  $licenses
    notes:     $notes (review and edit before publishing)

Upload the archive exactly as built: rebuilding it may change its checksum. Then run:

    git diff Package.swift
    git checkout --detach
    git commit -am "release: $tag"
    git tag -a $tag -m "rust-wgpu-3d-engine $version"
    git push origin $tag
    gh release create $tag $archive $licenses --verify-tag --title "$tag" --notes-file $notes
    git checkout main

Afterwards, check the published release from a clean consumer package:

    tools/release/verify-release.sh $version

To abort instead: tools/release/prepare-release.sh --restore
EOF
