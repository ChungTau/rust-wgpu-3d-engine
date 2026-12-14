#!/usr/bin/env bash
#
# Writes the licence notices of every crate statically linked into the engine-ffi library of
# the XCFramework (build/THIRD-PARTY-LICENSES.txt by default). See --help.
#
# Run from anywhere; paths are resolved from this script's location.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/release/third-party-licenses.sh [options]

Writes a THIRD-PARTY-LICENSES.txt covering every crate linked into the engine-ffi static
library for the targets the XCFramework ships: aarch64-apple-ios, aarch64-apple-ios-sim,
x86_64-apple-ios and aarch64-apple-darwin.

The crates are the normal (non-dev, non-build) dependency closure of engine-ffi, taken from
`cargo metadata --locked --filter-platform <triple>` for each triple and united. Procedural
macro crates, and dependencies reached only through them, are left out: they run inside the
compiler and are not linked into the library. Build scripts and build-dependencies are left
out for the same reason. Cargo's resolved graph unites the features of the whole workspace,
so the list errs on the side of a few crates that are compiled out on these targets.

For each crate the file gives its name, version, SPDX licence expression, repository and the
verbatim text of every licence or notice file in its package (LICENSE*, LICENCE*, COPYING*,
NOTICE*, UNLICENSE*, any case, and the files of a LICENSES/ or license/ directory). Crates
that ship no such file are listed in their own section, and the standard text of each licence
they use is appended once, copied from a crate of the dependency tree that ships it. The
workspace's own crates come first, under the root LICENSE-MIT and LICENSE-APACHE.

The output is deterministic: sorted by crate name and version, no timestamps, no absolute
paths.

Options:
  --output PATH   Where to write (default: build/THIRD-PARTY-LICENSES.txt in the repository).
  -h, --help      Show this help.

Requires cargo (with the crates downloaded or downloadable) and python3.

Exit status is non-zero if a crate has no `license` field, or if no verbatim source of a
licence text needed by a crate without licence files can be found in the tree.
EOF
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output="$root/build/THIRD-PARTY-LICENSES.txt"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output)
            [[ $# -ge 2 ]] || { echo "error: --output needs a value" >&2; exit 2; }
            output="$2"
            shift
            ;;
        --output=*) output="${1#*=}" ;;
        -h | --help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

for tool in cargo python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is required" >&2
        exit 1
    fi
done

# Make the output path absolute before leaving the caller's directory.
case "$output" in
    /*) ;;
    *) output="$PWD/$output" ;;
esac
mkdir -p "$(dirname "$output")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

triples=(aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios aarch64-apple-darwin)
metadata_args=()
for triple in "${triples[@]}"; do
    (cd "$root" && cargo metadata --locked --format-version 1 --filter-platform "$triple") \
        >"$work/$triple.json"
    metadata_args+=("$triple=$work/$triple.json")
done

# -I: isolated mode, so nothing from the current directory or the environment is imported.
python3 -I - "$root" "$work/out.txt" "${metadata_args[@]}" <<'PYTHON'
import collections
import json
import os
import re
import sys

root, output = sys.argv[1], sys.argv[2]
metadata_files = [arg.split("=", 1) for arg in sys.argv[3:]]

ROOT_CRATE = "engine-ffi"
ROOT_LICENSE_FILES = ["LICENSE-MIT", "LICENSE-APACHE"]
WIDTH = 78

# Licence and notice files: matched on the start of the name, in any case. A matching
# directory (LICENSES/, license/, ...) contributes every file under it.
LICENSE_NAME = re.compile(r"^(licen[cs]e|copying|notice|unlicense)", re.IGNORECASE)

# How a file is recognised as the text of a licence when a standard text is needed. Only
# short identifying phrases: the texts themselves are always copied from files in the tree.
# (file-name hint, phrases that must occur, phrases that must not occur)
SIGNATURES = {
    "MIT": ("mit", ["Permission is hereby granted, free of charge",
                    'THE SOFTWARE IS PROVIDED "AS IS"'], []),
    "Apache-2.0": ("apache", ["Apache License", "Version 2.0, January 2004",
                              "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION"], []),
    "BSD-2-Clause": ("bsd", ["Redistribution and use in source and binary forms"],
                     ["Neither the name"]),
    "BSD-3-Clause": ("bsd", ["Redistribution and use in source and binary forms",
                             "Neither the name"], []),
    "ISC": ("isc", ["Permission to use, copy, modify, and/or distribute this software"], []),
    "Zlib": ("zlib", ["This software is provided 'as-is'",
                      "Altered source versions must be plainly marked"], []),
    "Unicode-3.0": ("unicode", ["UNICODE LICENSE V3"], []),
    "Unlicense": ("unlicense", ["This is free and unencumbered software released into the "
                                "public domain"], []),
    "BSL-1.0": ("boost", ["Boost Software License - Version 1.0"], []),
    "0BSD": ("0bsd", ["Permission to use, copy, modify, and/or distribute this software"], []),
}

PLACEHOLDER = re.compile(r"\[yyyy\]|\[year\]|<year>|\{yyyy\}|\[name of copyright owner\]|"
                         r"<copyright holders>|\[fullname\]", re.IGNORECASE)
HOLDER_LINE = re.compile(r"^\s*(copyright\b|\(c\)|©)", re.IGNORECASE)


def version_key(version):
    parts = re.split(r"[.+-]", version)
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in parts]


def package_key(package):
    return (package["name"], version_key(package["version"]), package["version"])


def is_proc_macro(package):
    return any("proc-macro" in target["kind"] for target in package["targets"])


def read_text(path):
    with open(path, "rb") as handle:
        data = handle.read()
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")


def license_files(package):
    """(relative name, text) of every licence or notice file of a package, sorted."""
    directory = os.path.dirname(package["manifest_path"])
    found = {}
    for entry in sorted(os.listdir(directory)):
        if not LICENSE_NAME.match(entry):
            continue
        path = os.path.join(directory, entry)
        if os.path.isfile(path):
            found[entry] = path
        elif os.path.isdir(path):
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames.sort()
                for name in sorted(filenames):
                    full = os.path.join(dirpath, name)
                    found[os.path.relpath(full, directory)] = full
    declared = package.get("license_file")
    if declared:
        path = os.path.normpath(os.path.join(directory, declared))
        relative = os.path.relpath(path, directory)
        if os.path.isfile(path) and relative not in found and not relative.startswith(".."):
            found[relative] = path
    return [(name, read_text(found[name])) for name in sorted(found)]


def licence_ids(expression):
    """The licence and exception identifiers of an SPDX expression (or a legacy `A/B`)."""
    tokens = re.findall(r"[A-Za-z0-9.+-]+", expression.replace("/", " OR "))
    return sorted({token for token in tokens if token not in ("OR", "AND", "WITH")})


# ---------------------------------------------------------------------------------------------
# The dependency closure, united over the targets.

packages = {}
closure = set()
proc_macros = set()
workspace = set()
for triple, path in metadata_files:
    with open(path) as handle:
        metadata = json.load(handle)
    by_id = {package["id"]: package for package in metadata["packages"]}
    packages.update(by_id)
    workspace.update(metadata["workspace_members"])
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    start = [pid for pid in metadata["workspace_members"] if by_id[pid]["name"] == ROOT_CRATE]
    if len(start) != 1:
        sys.exit(f"error: {ROOT_CRATE} is not a workspace member")
    stack = list(start)
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes[pid]["deps"]:
            # kind null is a normal dependency; "dev" and "build" are not linked.
            if not any(kind["kind"] is None for kind in dep["dep_kinds"]):
                continue
            if is_proc_macro(by_id[dep["pkg"]]):
                proc_macros.add(dep["pkg"])
                continue
            stack.append(dep["pkg"])
    closure |= seen

linked = sorted((packages[pid] for pid in closure), key=package_key)
own = [package for package in linked if package["id"] in workspace]
third_party = [package for package in linked if package["id"] not in workspace]

unlicensed = [package for package in linked if not package.get("license")]
if unlicensed:
    for package in unlicensed:
        print(f"error: {package['name']} {package['version']} has no `license` field",
              file=sys.stderr)
    sys.exit(1)

files_of = {package["id"]: license_files(package) for package in third_party}
without_files = [package for package in third_party if not files_of[package["id"]]]

# ---------------------------------------------------------------------------------------------
# Standard texts for the crates that ship no licence file.

needed = collections.defaultdict(list)
for package in without_files:
    for licence in licence_ids(package["license"]):
        needed[licence].append(package)

# Candidates: the linked crates first, then the rest of the resolved tree.
candidates = sorted(third_party, key=package_key) + sorted(
    (p for pid, p in packages.items() if pid not in closure and pid not in workspace),
    key=package_key)


def has_holder(text):
    return any(HOLDER_LINE.match(line) and not PLACEHOLDER.search(line)
               for line in text.split("\n"))


def normalise(text):
    return " ".join(text.split())


standard = {}
missing = {}
for licence in sorted(needed):
    signature = SIGNATURES.get(licence)
    matches = []
    for package in candidates:
        ids = licence_ids(package.get("license") or "")
        if licence not in ids:
            continue
        files = files_of.get(package["id"])
        if files is None:
            files = license_files(package)
        for name, text in files:
            if signature:
                hint, required, excluded = signature
                if not all(phrase in text for phrase in required):
                    continue
                if any(phrase in text for phrase in excluded):
                    continue
                if hint not in name.lower() and len(ids) != 1:
                    continue
            elif len(ids) != 1 or len(files) != 1:
                continue
            matches.append((package, name, text))
    if not matches:
        missing[licence] = needed[licence]
        continue
    frequency = collections.Counter(normalise(text) for _, _, text in matches)
    # Prefer a text without a copyright holder of its own, then the most commonly shipped
    # wording, then a linked crate, then the shortest, then the first by name.
    matches.sort(key=lambda m: (has_holder(m[2]), -frequency[normalise(m[2])],
                                m[0]["id"] not in closure, len(m[2]), package_key(m[0]), m[1]))
    standard[licence] = matches[0]

if missing:
    for licence, users in sorted(missing.items()):
        names = ", ".join(f"{p['name']} {p['version']}" for p in users)
        print(f"error: no verbatim text of {licence} found in the dependency tree "
              f"(needed by {names})", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------------------------
# Output.

lines = []


def emit(text=""):
    lines.append(text)


def rule(char="="):
    emit(char * WIDTH)


def heading(title):
    emit()
    rule("=")
    emit(title)
    rule("=")


def crate_header(package):
    emit()
    rule("-")
    emit(f"{package['name']} {package['version']}")
    emit(f"License: {package['license']}")
    emit(f"Repository: {package.get('repository') or '(none given)'}")


version = next(p["version"] for p in own if p["name"] == ROOT_CRATE)
expressions = collections.Counter(package["license"] for package in third_party)

emit("THIRD-PARTY LICENSES of WGPU3DEngineFFI.xcframework")
emit(f"rust-wgpu-3d-engine {version}")
emit()
emit("The static library in this XCFramework is the engine-ffi crate of rust-wgpu-3d-engine")
emit("with every crate it links, built for aarch64-apple-ios, aarch64-apple-ios-sim,")
emit("x86_64-apple-ios and aarch64-apple-darwin. This file lists those crates and reproduces")
emit("their licence and notice files. Procedural macros, build scripts and build-dependencies")
emit("run at compile time and are not linked; they are not listed. The Rust standard library")
emit("is not listed either: see https://github.com/rust-lang/rust for its licences.")
emit("The list comes from Cargo's resolved dependency graph, which unites the features of the")
emit("whole workspace, so it can name a few crates that are compiled out on these targets.")
emit()
emit("Generated by tools/release/third-party-licenses.sh from Cargo.lock.")
emit()
emit(f"Crates: {len(linked)} ({len(own)} of this project, {len(third_party)} third-party)")
emit("Licence expressions of the third-party crates:")
for expression, count in sorted(expressions.items()):
    emit(f"  {count:4d}  {expression}")

heading("Part 1. rust-wgpu-3d-engine")
emit()
for package in own:
    emit(f"{package['name']} {package['version']}  License: {package['license']}")
for name in ROOT_LICENSE_FILES:
    emit()
    rule("-")
    emit(f"[{name}]")
    emit()
    emit(read_text(os.path.join(root, name)))

heading("Part 2. Third-party crates")
for package in third_party:
    files = files_of[package["id"]]
    if not files:
        continue
    crate_header(package)
    for name, text in files:
        emit()
        emit(f"[{name}]")
        emit()
        emit(text)

heading("Part 3. Third-party crates that ship no licence file")
emit()
emit("These crates are distributed under the licences named by their SPDX expressions; the")
emit("standard text of each of those licences is reproduced in Part 4. Their copyright")
emit("holders are their authors.")
if not without_files:
    emit()
    emit("(none)")
for package in without_files:
    crate_header(package)
    authors = [re.sub(r"\s*<[^>]*>", "", author).strip() for author in package["authors"]]
    if authors:
        emit(f"Authors: {', '.join(authors)}")

heading("Part 4. Standard licence texts")
emit()
emit("Each text is copied verbatim from a crate of the dependency tree that ships it. A")
emit("copyright line in a text belongs to the crate it was copied from, not to the crates")
emit("of Part 3.")
if not standard:
    emit()
    emit("(none needed)")
for licence in sorted(standard):
    package, name, text = standard[licence]
    emit()
    rule("-")
    emit(f"{licence} (from {package['name']} {package['version']}, file {name})")
    emit()
    emit(text)

content = "\n".join(lines) + "\n"
if root in content:
    sys.exit("error: the output would contain an absolute path of the repository")
with open(output, "w", encoding="utf-8", newline="\n") as handle:
    handle.write(content)

# Summary for the caller (standard error, so it never mixes with piped output).
print(f"    {len(linked)} crates: {len(own)} of this project, {len(third_party)} third-party; "
      f"{len(proc_macros)} procedural macro crates left out", file=sys.stderr)
print("    licence expressions: " + "; ".join(
    f"{expression} ({count})" for expression, count in sorted(expressions.items())),
    file=sys.stderr)
print("    no licence file: " + (", ".join(
    f"{p['name']} {p['version']} ({p['license']})" for p in without_files) or "none"),
    file=sys.stderr)
for licence in sorted(standard):
    package, name, _ = standard[licence]
    print(f"    standard {licence} text: {package['name']} {package['version']} {name}",
          file=sys.stderr)
PYTHON

mv "$work/out.txt" "$output"
case "$output" in
    "$root"/*) shown="${output#"$root/"}" ;;
    *) shown="$output" ;;
esac
echo "==> Wrote $shown"
