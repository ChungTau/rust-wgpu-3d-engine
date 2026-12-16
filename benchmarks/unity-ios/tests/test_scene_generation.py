"""Tests for deterministic scene generation, binary payloads, and negative validation checks."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "shared" / "generators"))

import generate_scenes  # noqa: E402
import prng  # noqa: E402
import validate_scenes  # noqa: E402


class TestSceneGeneration(unittest.TestCase):
    def test_prng_known_vectors(self) -> None:
        rng = prng.Xoshiro128PlusPlus(12345)
        seq = [rng.next_u32() for _ in range(5)]
        rng2 = prng.Xoshiro128PlusPlus(12345)
        self.assertEqual(seq, [rng2.next_u32() for _ in range(5)])
        self.assertEqual(len(set(seq)), 5)

    def test_deterministic_mvb_generation_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            e1 = generate_scenes.generate_all(p1, only_mvb=True)
            e2 = generate_scenes.generate_all(p2, only_mvb=True)
            self.assertEqual(e1, e2)
            count, errs = validate_scenes.validate_all(p1)
            self.assertEqual(errs, [])
            self.assertGreaterEqual(count, 8)
            # Check S09 has 12 checkpoints
            s09 = json.loads((p1 / "S09_1x" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(s09["checkpoints"]), 12)

    def test_negative_corrupted_payload_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d1:
            p1 = Path(d1)
            generate_scenes.generate_all(p1, only_mvb=True)
            cube_bin = p1 / "S02_default" / "cube.mesh.w3dbin"
            raw = bytearray(cube_bin.read_bytes())
            raw[-1] ^= 0xFF
            cube_bin.write_bytes(bytes(raw))
            _, errs = validate_scenes.validate_all(p1)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs))

    def test_negative_missing_field_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d1:
            p1 = Path(d1)
            generate_scenes.generate_all(p1, only_mvb=True)
            mpath = p1 / "S01_default" / "manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            del data["coordinate_system"]
            mpath.write_text(json.dumps(data), encoding="utf-8")
            errs = validate_scenes.validate_manifest_dir(p1 / "S01_default")
            self.assertTrue(any("coordinate_system" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
