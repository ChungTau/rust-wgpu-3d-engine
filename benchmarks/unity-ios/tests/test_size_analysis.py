"""Tests for linker-map and App Thinning Size Report parsing."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "capture"))

import run_size  # noqa: E402


class TestSizeAnalysis(unittest.TestCase):
    def test_parse_linkmap_and_thinning_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            lmap = p / "LinkMap.txt"
            lmap.write_text(
                "# Path: WGPU3DBench\n"
                "# Object files:\n"
                "[  1] /tmp/libWGPU3DEngineFFI.a(wgpu_core-abc.o)\n"
                "[  2] /tmp/WGPU3DEngine.o\n"
                "# Sections:\n"
                "0x100000000 0x00100000 __TEXT __text\n"
                "# Symbols:\n"
                "0x100000000 0x00080000 [  1] _wgpu_fn\n"
                "0x100080000 0x00010000 [  2] _swift_fn\n",
                encoding="utf-8",
            )
            parsed = run_size.parse_linkmap(lmap)
            self.assertTrue(parsed["available"])
            self.assertEqual(parsed["total_mapped_bytes"], 0x90000)
            self.assertEqual(parsed["top_contributors"][0]["bucket"], "rust:wgpu_core")

            thin = p / "App Thinning Size Report.txt"
            thin.write_text(
                "Variant: iPhone19,2\n"
                "Supported variant descriptors: [device: iPhone19,2]\n"
                "App size: 12 MB compressed, 24 MB uncompressed\n"
                "App + On Demand Resources size: 12 MB compressed, 24 MB uncompressed\n",
                encoding="utf-8",
            )
            trep = run_size.parse_thinning_report(thin)
            self.assertTrue(trep["available"])
            self.assertEqual(trep["variants"][0]["variant"], "iPhone19,2")


if __name__ == "__main__":
    unittest.main()
