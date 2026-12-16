"""Tests for coordinate conversion, projection equivalence, and camera trajectory replay."""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "shared" / "generators"))

import generate_scenes  # noqa: E402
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


class TestLightColourConvention(unittest.TestCase):
    """Local-light colours are sRGB-encoded (METHODOLOGY.md section 2, "Light colour"): Unity decodes
    `Light.color`, so the Rust app must decode exactly the local lights and nothing else."""

    SWIFT = BENCH_ROOT / "rust-ios" / "Sources" / "BenchApp" / "BenchSceneBuilder.swift"
    UNITY = BENCH_ROOT / "unity" / "Assets" / "Scripts" / "BenchSceneLoader.cs"

    def test_srgb_decode_is_the_iec_curve(self) -> None:
        # Values from out/unity-ios-phase0/s07-falloff-design.md (Unity's effective light colour).
        for encoded, linear in [(0.0, 0.0), (0.0625, 0.0052), (0.25, 0.051), (0.5, 0.214), (0.62, 0.342),
                                (0.84, 0.674), (0.925, 0.838), (1.0, 1.0)]:
            self.assertAlmostEqual(math_coords.srgb_to_linear_channel(encoded), linear, places=3)
        # The two pieces meet at the threshold (IEC 61966-2-1).
        self.assertAlmostEqual(0.04045 / 12.92, ((0.04045 + 0.055) / 1.055) ** 2.4, places=6)
        self.assertAlmostEqual(math_coords.linear_to_srgb_channel(math_coords.srgb_to_linear_channel(0.73)), 0.73, places=6)

    def test_rust_app_decodes_local_lights_only(self) -> None:
        swift = self.SWIFT.read_text(encoding="utf-8")
        # The Swift helper is the same piecewise curve as math_coords.srgb_to_linear_channel.
        self.assertIn("c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4)", swift)
        self.assertIn("let color = ManifestColor.srgbToLinear(light.color)", swift)
        self.assertEqual(swift.count("ManifestColor.srgbToLinear("), 1)
        self.assertIn("color: CameraReplay.vec3(dir.color)", swift)
        self.assertIn("setAmbientLight(color: CameraReplay.vec3(amb.color)", swift)

    def test_unity_decodes_exactly_the_local_lights(self) -> None:
        cs = self.UNITY.read_text(encoding="utf-8")
        # Light.color in a linear project is sRGB; URP shades with color.linear.
        self.assertIn("light.color = new Color(l.color[0], l.color[1], l.color[2], 1f);", cs)
        # Directional and ambient colours reach the shaders as raw vectors, not decoded.
        self.assertRegex(cs, r'SetGlobalVector\("_BenchDirLightColor", new Vector4\(\s*dirSpec\.color\[0\] \* dirSpec\.intensity')
        self.assertRegex(cs, r'SetGlobalVector\("_BenchAmbientColor", new Vector4\(\s*ambSpec\.color\[0\] \* ambSpec\.intensity')
        self.assertNotRegex(cs, r"SetGlobalColor|\.linear\b")

    def test_generated_local_light_colours_are_in_range(self) -> None:
        # The decode mirrors Unity only in [0, 1] (the schema's range for these colours).
        with tempfile.TemporaryDirectory() as tmp:
            for build in (lambda d: generate_scenes.build_s07(d, "16", 16), lambda d: generate_scenes.build_s09(d, "1x", 1)):
                out = Path(tmp) / str(id(build))
                out.mkdir()
                lights = build(out)["lighting"]["local_lights"]
                self.assertTrue(lights)
                for light in lights:
                    self.assertTrue(all(0.0 <= c <= 1.0 for c in light["color"]), light)
        schema = json.loads((BENCH_ROOT / "shared" / "schemas" / "scene-manifest.schema.json").read_text(encoding="utf-8"))
        colour = schema["properties"]["lighting"]["properties"]["local_lights"]["items"]["properties"]["color"]
        self.assertTrue(colour["description"].startswith("sRGB-encoded"))
        self.assertEqual((colour["items"]["minimum"], colour["items"]["maximum"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
