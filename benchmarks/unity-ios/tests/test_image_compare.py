"""Tests for PNG encoding/decoding and SSIM/MAE/tile image equivalence validation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "scripts" / "analysis"))

import image_compare  # noqa: E402


def _make_pattern(w: int, h: int, square_color: tuple[int, int, int] | None) -> bytes:
    buf = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            o = (y * w + x) * 4
            if square_color and (16 <= x < 48 and 16 <= y < 48):
                buf[o : o + 4] = bytes((*square_color, 255))
            else:
                buf[o : o + 4] = bytes((59, 62, 72, 255))
    return bytes(buf)


class TestImageCompare(unittest.TestCase):
    def test_identical_images_pass_with_ssim_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = p / "a.png"
            b = p / "b.png"
            data = _make_pattern(64, 64, (220, 120, 60))
            image_compare.encode_png_rgba(a, 64, 64, data)
            image_compare.encode_png_rgba(b, 64, 64, data)
            res = image_compare.compare_images(a, b, diff_out_path=p / "diff.png")
            self.assertEqual(res["status"], "PASS")
            self.assertAlmostEqual(res["ssim"], 1.0, places=5)
            self.assertEqual(res["mae"], 0.0)
            self.assertTrue((p / "diff.png").is_file())

    def test_missing_object_fails_tile_and_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ref = p / "ref.png"
            cand = p / "cand.png"
            image_compare.encode_png_rgba(ref, 64, 64, _make_pattern(64, 64, (220, 120, 60)))
            image_compare.encode_png_rgba(cand, 64, 64, _make_pattern(64, 64, None))
            res = image_compare.compare_images(ref, cand)
            self.assertEqual(res["status"], "FAIL")
            self.assertGreater(res["coverage_delta"], 0.2)

    def test_dimension_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = p / "a.png"
            b = p / "b.png"
            image_compare.encode_png_rgba(a, 32, 32, _make_pattern(32, 32, None))
            image_compare.encode_png_rgba(b, 64, 64, _make_pattern(64, 64, None))
            res = image_compare.compare_images(a, b)
            self.assertEqual(res["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
