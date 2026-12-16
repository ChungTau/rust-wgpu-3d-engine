"""Tests for coordinate conversion, projection equivalence, and camera trajectory replay."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "shared" / "generators"))

import math_coords  # noqa: E402


class TestMathAndCoords(unittest.TestCase):
    def test_rh_to_lh_point_and_round_trip(self) -> None:
        p = (3.5, -2.0, -7.25)
        lh = math_coords.rh_to_lh_point(p)
        self.assertEqual(lh, (3.5, -2.0, 7.25))
        self.assertEqual(math_coords.rh_to_lh_point(lh), p)

    def test_rh_to_lh_matrix_preserves_transformed_point(self) -> None:
        m_rh = math_coords.mat4_mul(math_coords.mat4_translation(2.0, 3.0, -5.0), math_coords.mat4_rotation_y(0.75))
        m_lh = math_coords.rh_to_lh_matrix(m_rh)
        p_rh = (1.0, 2.0, -3.0, 1.0)
        out_rh = math_coords.mat4_mul_vec4(m_rh, p_rh)
        p_lh = (p_rh[0], p_rh[1], -p_rh[2], 1.0)
        out_lh = math_coords.mat4_mul_vec4(m_lh, p_lh)
        self.assertAlmostEqual(out_rh[0], out_lh[0], places=6)
        self.assertAlmostEqual(out_rh[1], out_lh[1], places=6)
        self.assertAlmostEqual(-out_rh[2], out_lh[2], places=6)

    def test_winding_flip_round_trip(self) -> None:
        idx = [0, 1, 2, 2, 1, 3]
        cw = math_coords.flip_triangle_winding(idx)
        self.assertEqual(cw, [0, 2, 1, 2, 3, 1])
        self.assertEqual(math_coords.flip_triangle_winding(cw), idx)
        with self.assertRaises(ValueError):
            math_coords.flip_triangle_winding([0, 1])

    def test_perspective_rh_zero_to_one_depth(self) -> None:
        near, far = 0.1, 100.0
        proj = math_coords.perspective_rh_zo(math.radians(60.0), 1.5, near, far)
        view = math_coords.look_at_rh((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
        vp = math_coords.mat4_mul(proj, view)
        clip_near = math_coords.mat4_mul_vec4(vp, (0.0, 0.0, -near, 1.0))
        clip_far = math_coords.mat4_mul_vec4(vp, (0.0, 0.0, -far, 1.0))
        self.assertAlmostEqual(clip_near[2] / clip_near[3], 0.0, places=5)
        self.assertAlmostEqual(clip_far[2] / clip_far[3], 1.0, places=5)

    def test_camera_trajectory_deterministic(self) -> None:
        kfs = [
            {"t": 0.0, "eye": [0.0, 2.0, 10.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
            {"t": 10.0, "eye": [10.0, 2.0, 0.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
        ]
        p1 = math_coords.evaluate_camera_path(kfs, 5.0, 10.0)
        p2 = math_coords.evaluate_camera_path(kfs, 15.0, 10.0)
        self.assertEqual(p1, p2)
        self.assertAlmostEqual(p1[0][0], 5.0, places=5)


if __name__ == "__main__":
    unittest.main()
