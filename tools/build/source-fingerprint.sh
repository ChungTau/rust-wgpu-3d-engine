#!/usr/bin/env bash
#
# Prints one SHA-256 over the sources that go into build/WGPU3DEngineFFI.xcframework: every file
# under crates/, shaders/, include/ and vendor/, plus Cargo.toml, Cargo.lock, rust-toolchain.toml
# and tools/build/build-xcframework.sh. Integration tests and benchmarks (crates/*/tests/,
# crates/*/benches/) are left out: they are not part of the library.
#
# tools/build/build-xcframework.sh writes the value into build/WGPU3DEngineFFI.stamp, and
# tools/build/check-xcframework.sh compares it with the sources of the checkout.
#
# In a git checkout the files are those git knows of, tracked or untracked, without ignored
# ones (so a new source file counts and target/ does not). A tracked file that is missing is
# hashed as deleted. Outside git every regular file under the paths is used.
#
# The hash covers, for each file in byte order of its path: the path, a NUL byte, the SHA-256 of
# its content in hex (or `deleted`; for a symbolic link, of its target) and a newline. Only
# content and paths count: timestamps and permissions do not.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

if [[ $# -gt 0 ]]; then
    case "$1" in
        -h | --help)
            sed -n '3,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "error: unknown option: $1" >&2; exit 2 ;;
    esac
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

python3 -I - "$root" <<'PYTHON'
import hashlib
import os
import subprocess
import sys

root = sys.argv[1]
directories = ["crates", "shaders", "include", "vendor"]
files = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "tools/build/build-xcframework.sh"]


def excluded(path):
    parts = path.split("/")
    return len(parts) > 3 and parts[0] == "crates" and parts[2] in ("tests", "benches")


def from_git():
    try:
        inside = subprocess.run(
            ["git", "-C", root, "rev-parse", "--show-toplevel"],
            capture_output=True, check=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if os.path.realpath(inside) != os.path.realpath(root):
        return None
    listed = subprocess.run(
        ["git", "-C", root, "-c", "core.quotepath=off", "ls-files", "-z", "--cached",
         "--others", "--exclude-standard", "--"] + directories + files,
        capture_output=True, check=True,
    ).stdout
    return {entry.decode("utf-8", "surrogateescape") for entry in listed.split(b"\0") if entry}


def from_find():
    found = set()
    for directory in directories:
        for base, _, names in os.walk(os.path.join(root, directory)):
            for name in names:
                found.add(os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/"))
    for name in files:
        if os.path.lexists(os.path.join(root, name)):
            found.add(name)
    return found


paths = from_git()
if paths is None:
    paths = from_find()

total = hashlib.sha256()
count = 0
for path in sorted(paths, key=lambda p: p.encode("utf-8", "surrogateescape")):
    if excluded(path):
        continue
    full = os.path.join(root, path)
    if os.path.islink(full):
        digest = hashlib.sha256(os.readlink(full).encode("utf-8", "surrogateescape")).hexdigest()
    elif os.path.isfile(full):
        content = hashlib.sha256()
        with open(full, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                content.update(block)
        digest = content.hexdigest()
    elif not os.path.lexists(full):
        digest = "deleted"
    else:
        # A submodule or another non-file entry: its path only.
        digest = "other"
    total.update(path.encode("utf-8", "surrogateescape") + b"\0" + digest.encode() + b"\n")
    count += 1

if count == 0:
    sys.exit("error: no source files found under " + root)
print(total.hexdigest())
PYTHON
