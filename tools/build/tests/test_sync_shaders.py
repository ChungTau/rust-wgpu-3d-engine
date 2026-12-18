"""Offline tests for the standalone WGSL synchronization command."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TOOL = Path("tools/build/sync-shaders.py")
FINGERPRINT = Path("tools/build/source-fingerprint.sh")
CANONICAL = Path("shaders/shared/interface.wgsl")
RELEASE_SHADERS = (
    Path("shaders/pbr.wgsl"),
    Path("shaders/prelude.wgsl"),
    Path("shaders/standard.wgsl"),
    Path("shaders/unlit.wgsl"),
)
BEGIN = b"// ---- begin engine interface (keep identical in every built-in shader) ----"
END = b"// ---- end engine interface ----"
EDIT = b"// Temporary interface edit.\n"


class SyncShadersTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        for path in (TOOL, FINGERPRINT, CANONICAL, *RELEASE_SHADERS):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)

    def run_tool(self, *args):
        return subprocess.run(
            [sys.executable, str(self.root / TOOL), *args],
            cwd=self.root.parent,
            capture_output=True,
            text=True,
        )

    def snapshot(self):
        return {
            name: ((self.root / name).read_bytes(), (self.root / name).stat().st_mtime_ns)
            for name in RELEASE_SHADERS
        }

    def test_standalone_shaders_match_and_sync_is_a_no_op(self):
        canonical = (self.root / CANONICAL).read_bytes()
        expected = canonical[:canonical.index(END)]
        before = self.snapshot()
        for name, (source, _) in before.items():
            with self.subTest(name=name):
                self.assertEqual(source[source.index(BEGIN):source.index(END)], expected)
        for args in (("--check",), (), ()):
            result = self.run_tool(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.snapshot(), before)

    def test_drift_is_reported_and_sync_preserves_private_bytes(self):
        # Private bytes need no normalization, including mixed line endings
        # and a closing marker at EOF in the custom shader prelude.
        private_prefix = b"// private prefix\r\n"
        private_suffix = b"// private suffix \xc3\xa9\r\n"
        for name in RELEASE_SHADERS:
            target = self.root / name
            source = private_prefix + target.read_bytes()
            source = (
                source.rstrip(b"\n") if name.name == "prelude.wgsl" else source + private_suffix
            )
            target.write_bytes(source)
        original = self.snapshot()
        canonical = self.root / CANONICAL
        canonical.write_bytes(canonical.read_bytes().replace(END, EDIT + END, 1))

        result = self.run_tool("--check")
        self.assertEqual(result.returncode, 1, result.stderr)
        for name in RELEASE_SHADERS:
            self.assertIn(f"{name.as_posix()}: shared interface differs", result.stderr)
        self.assertEqual(self.snapshot(), original)

        result = self.run_tool()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, (source, _) in original.items():
            self.assertEqual((self.root / name).read_bytes(), source.replace(END, EDIT + END, 1))
        synchronized = self.snapshot()
        for args in (("--check",), ()):
            result = self.run_tool(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.snapshot(), synchronized)

        # Editing a generated copy also causes drift. The repair should leave
        # the three already synchronized files untouched.
        edited = RELEASE_SHADERS[0]
        (self.root / edited).write_bytes(original[edited][0])
        result = self.run_tool("--check")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stderr.count("shared interface differs"), 1)
        self.assertIn(edited.as_posix(), result.stderr)
        result = self.run_tool()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, snapshot in self.snapshot().items():
            self.assertEqual(snapshot[0], synchronized[name][0])
            if name != edited:
                self.assertEqual(snapshot, synchronized[name])

    def test_missing_reordered_or_duplicate_markers_prevent_all_writes(self):
        # This is the last shader visited. The other three have repairable
        # drift, which must stay untouched on any marker error.
        canonical = self.root / CANONICAL
        canonical.write_bytes(canonical.read_bytes().replace(END, EDIT + END, 1))
        shader = self.root / RELEASE_SHADERS[-1]
        source = shader.read_bytes()
        cases = {
            "missing opening": source.replace(BEGIN, b"", 1),
            "missing closing": source.replace(END, b"", 1),
            "reordered": source.replace(BEGIN, b"<begin>", 1).replace(END, BEGIN, 1).replace(
                b"<begin>", END, 1
            ),
            "duplicate opening": source.replace(BEGIN, BEGIN + b"\n" + BEGIN, 1),
            "duplicate closing": source.replace(END, END + b"\n" + END, 1),
        }
        for label, invalid in cases.items():
            with self.subTest(label=label):
                shader.write_bytes(invalid)
                before = self.snapshot()
                for args in (("--check",), ()):
                    result = self.run_tool(*args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(
                        "expected exactly one opening marker followed by one closing marker",
                        result.stderr,
                    )
                    self.assertEqual(self.snapshot(), before)

    def test_malformed_marker_lines_are_rejected_even_with_a_valid_pair(self):
        shader = self.root / RELEASE_SHADERS[-1]
        source = shader.read_bytes()
        cases = {
            "indentation": b"  " + BEGIN,
            "extra text": END + b" extra",
            "incomplete decoration": b"// --- end engine interface",
            "extra carriage return": END + b"\r\r",
            "embedded": b"// quotation " + END,
        }
        for label, marker in cases.items():
            with self.subTest(label=label):
                shader.write_bytes(source + b"\n" + marker + b"\n")
                before = self.snapshot()
                result = self.run_tool()
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("malformed engine interface marker", result.stderr)
                self.assertEqual(self.snapshot(), before)

    def test_invalid_canonical_interface_is_rejected(self):
        canonical = self.root / CANONICAL
        source = canonical.read_bytes()
        invalid_markers = "expected exactly one opening marker followed by one closing marker"
        outside_region = "expected only the marked interface and a final newline"
        cases = {
            "missing opening": (source.replace(BEGIN, b"", 1), invalid_markers),
            "prefixed source": (b"// extra\n" + source, outside_region),
            "duplicate opening": (BEGIN + b"\n" + source, invalid_markers),
            "duplicate closing": (source + END + b"\n", invalid_markers),
            "trailing source": (source + b"// extra\n", outside_region),
            "missing final newline": (source.rstrip(b"\n"), outside_region),
        }
        before = self.snapshot()
        for label, (invalid, diagnostic) in cases.items():
            with self.subTest(label=label):
                canonical.write_bytes(invalid)
                result = self.run_tool()
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(self.snapshot(), before)

    def test_source_fingerprint_changes_when_only_canonical_interface_changes(self):
        cmd = ["bash", str(self.root / FINGERPRINT)]
        before = subprocess.check_output(cmd, cwd=self.root.parent)
        canonical = self.root / CANONICAL
        before_release = self.snapshot()
        canonical.write_bytes(canonical.read_bytes().replace(END, EDIT + END, 1))
        after = subprocess.check_output(cmd, cwd=self.root.parent)
        self.assertRegex(before, rb"^[0-9a-f]{64}\n$")
        self.assertRegex(after, rb"^[0-9a-f]{64}\n$")
        self.assertNotEqual(before, after)
        self.assertEqual(self.snapshot(), before_release)


if __name__ == "__main__":
    unittest.main()
