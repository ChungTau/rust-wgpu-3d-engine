#!/usr/bin/env python3
"""Synchronize the engine interface in the four standalone WGSL shaders."""

import argparse
import re
import stat
import sys
import tempfile
from pathlib import Path


SHADERS = Path(__file__).resolve().parents[2] / "shaders"
CANONICAL = "shared/interface.wgsl"
RELEASE_SHADERS = ("pbr.wgsl", "prelude.wgsl", "standard.wgsl", "unlit.wgsl")
BEGIN = b"// ---- begin engine interface (keep identical in every built-in shader) ----"
END = b"// ---- end engine interface ----"
# Find marker-like lines as well so a malformed or embedded marker cannot be
# mistaken for private source or silently ignored when a valid pair also exists.
MARKER = re.compile(
    rb"^[^\n]*//[ \t]*-+[ \t]*(?:begin|end)[ \t]+engine[ \t]+interface\b[^\n]*",
    re.IGNORECASE | re.MULTILINE,
)


def marker_offsets(path, source):
    offsets = []
    for match in MARKER.finditer(source):
        line_bytes = match.group()
        marker = line_bytes[:-1] if line_bytes.endswith(b"\r") else line_bytes
        if marker not in (BEGIN, END):
            line = source.count(b"\n", 0, match.start()) + 1
            raise ValueError(f"{path}:{line}: malformed engine interface marker")
        offsets.append((marker, match.start()))
    return offsets


def interface_span(path, source):
    markers = marker_offsets(path, source)
    if [marker for marker, _ in markers] != [BEGIN, END]:
        raise ValueError(f"{path}: expected exactly one opening marker followed by one closing marker")
    (_, begin), (_, end) = markers
    return begin, end


def read_canonical(path):
    source = path.read_bytes()
    begin, end = interface_span(path, source)
    if begin != 0 or source[end:] not in (END + b"\n", END + b"\r\n"):
        raise ValueError(f"{path}: expected only the marked interface and a final newline")
    # This is the verbatim span the renderer compares. Each release shader
    # keeps its original closing marker and all private bytes around the span.
    return source[begin:end]


def replace_shader(path, source):
    # A write failure cannot leave half a shader or truncate its private code.
    mode = stat.S_IMODE(path.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(source)
            temporary.close()
            temporary_path.chmod(mode)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report drift without writing files")
    args = parser.parse_args()

    try:
        interface = read_canonical(SHADERS / CANONICAL)
        changed = {}
        for name in RELEASE_SHADERS:
            path = SHADERS / name
            current = path.read_bytes()
            begin, end = interface_span(path, current)
            updated = current[:begin] + interface + current[end:]
            if current != updated:
                changed[path] = updated

        if args.check:
            for path in changed:
                print(
                    f"shaders/{path.name}: shared interface differs from shaders/{CANONICAL}",
                    file=sys.stderr,
                )
            if changed:
                print("Run python3 tools/build/sync-shaders.py to synchronize the shaders.", file=sys.stderr)
            return int(bool(changed))

        # Validate every input before replacing any file.
        for path, updated in changed.items():
            replace_shader(path, updated)
            print(f"Updated shaders/{path.name}")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
