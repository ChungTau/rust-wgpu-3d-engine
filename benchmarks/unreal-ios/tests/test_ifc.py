"""Exercise CEV1 conversion and opt-in scene registration with synthetic geometry."""

import hashlib
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ifc
import scenes


RED = (0.5, 0.125, 0.25, 0.75)
GREEN = (0.25, 0.5, 0.125, 0.125)


def fixture_vertex(point, color):
    return (*point, 0, 0, 1, *color)


def fixture():
    # Adjacent metre f32 values that quantize to one centimetre f32 value.
    x = 163.8400115966797
    next_x = 163.84002685546875
    vertices = [
        fixture_vertex(point, RED) for point in (
            (1, 2, 3), (2, 2, 3), (1, 3, 3),
            (x, 5, 6), (next_x, 5, 6), (x, 6, 6),
        )
    ] + [
        fixture_vertex(point, GREEN) for point in (
            (4, 3, 2), (3, 4, 2), (3, 3, 2), (0, 0, 0), (1, 0, 0), (0, 1, 0),
        )
    ]
    names = b"Ground", b"Upper"
    first_faces = (6, 8, 7, 1, 2, 0, 0, 0, 1, 3, 4, 5, 0, 1, 2)
    second_faces = (2, 0, 1)
    table = [
        struct.pack("<I", len(name)) + name + struct.pack("<4I", *ranges)
        for name, ranges in zip(names, ((0, 9, 0, len(first_faces)), (9, 3, len(first_faces), 3)))
    ]
    return (struct.pack("<4sII6f", b"CEV1", 1, 2, 0, 0, 0, 200, 10, 10)
            + b"".join(table) + b"".join(struct.pack("<10f", *value) for value in vertices)
            + struct.pack("<18I", *first_faces, *second_faces))


class IFC(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.city = self.root / "city"
        self.path = self.city / ifc.SOURCE
        self.origin = self.city / ifc.ORIGIN
        self.path.parent.mkdir(parents=True)
        self.origin.parent.mkdir(parents=True)
        self.raw = fixture()
        self.path.write_bytes(self.raw)
        scenes.json_write(self.origin, {
            "tile": "11-SW-8B", "crs": "EPSG:2326", "vertical_datum": "EPSG:5738",
            "local_origin": [833750, 816200, 0], "LOCAL_ORIGIN_X": 833750,
            "LOCAL_ORIGIN_Y": 816200, "LOCAL_ORIGIN_Z": 0,
        })
        self.enterContext(patch.multiple(
            ifc, SOURCE_BYTES=len(self.raw), SOURCE_SHA256=scenes.digest(self.path),
            ORIGIN_SHA256=scenes.digest(self.origin), RECIPE_COUNTS=(2, 3, 12, 9, 6, 4, 1, 1),
        ))
        self.enterContext(patch.dict(os.environ, {"W3D_IFC_ROOT": str(self.city)}))

    def generate(self, name="generated", *, aligned=False):
        packs = self.root / name
        scenes.generate_ifc(packs, self.city, aligned=aligned)
        return packs

    def test_group_buckets_and_face_order(self):
        packs = self.generate()
        entry, manifest = scenes.validate(packs, ("U03", "ifc_v1"))
        addon = manifest["unreal_ios"]
        self.assertEqual(addon["required_features"], ["camera_cut"])
        self.assertEqual(addon["camera_cuts_s"], [10.0, 20.0, 30.0])
        self.assertEqual([point["t"] for point in manifest["checkpoints"]], [0.0, 10.0, 20.0])
        self.assertEqual(manifest["camera_path"]["far"], 4500.0)
        self.assertEqual(manifest["checkpoints"][2]["eye"], [151.0, 5.502433, -208.0])
        self.assertEqual(manifest["materials"][0]["cull"], "none")
        self.assertEqual(len(manifest["materials"]), 1)
        self.assertEqual(manifest["textures"], [])
        self.assertEqual([node["tint"] for node in manifest["nodes"]],
                         [[*GREEN[:3], 1.0], [*RED[:3], 1.0], [*GREEN[:3], 1.0]])

        groups = addon["ifc"]["groups"]
        self.assertEqual([group["name"] for group in groups], ["Ground", "Upper"])
        self.assertEqual(groups[0]["source_degenerate_count"], 1)
        self.assertEqual(groups[0]["ue_cm_degenerate_count"], 1)
        self.assertEqual(groups[0]["buckets"][0]["roughness"], GREEN[3])
        self.assertEqual(groups[0]["buckets"][1]["source_faces_le_u32_sha256"],
                         hashlib.sha256(struct.pack("<2I", 1, 4)).hexdigest())
        self.assertEqual(groups[1]["buckets"][0]["source_faces_le_u32_sha256"],
                         hashlib.sha256(struct.pack("<I", 5)).hexdigest())
        base = (packs / entry["manifest"]).parent
        mesh = (base / manifest["meshes"][1]["binary_file"]).read_bytes()
        self.assertEqual(struct.unpack_from("<4s7I", mesh), (b"W3DB", 1, 1, 0, 3, 6, 48, 0))
        self.assertEqual(struct.unpack_from("<12f", mesh, 32),
                         (2, 3, -2, 0, 1, 0, 0, 0, 1, 1, 1, 1))
        self.assertEqual(struct.unpack_from("<6I", mesh, 32 + 3 * 48), (0, 1, 2, 2, 0, 1))

    def test_source_corruption(self):
        source = ifc.layout(self.raw)
        cases = (
            ("unexpected bytes", self.raw + b"extra", "payload byte length"),
            ("truncated name length", self.raw[:38], "group name length"),
            ("overlapping group", self.replaced(source.vertex_start - 16, "<I", 8),
             "contiguous and disjoint"),
            ("local index out of bounds", self.replaced(source.index_start + 15 * 4, "<I", 9),
             "out-of-range local index"),
            ("nonfinite roughness", self.replaced(source.vertex_start + 36, "<f", float("nan")),
             "non-finite CEV1 vertex"),
            ("mixed face color", self.replaced(source.vertex_start + 6 * 40 + 24, "<f", 0.75),
             "material varies"),
        )
        for name, data, error in cases:
            with self.subTest(name=name):
                self.path.write_bytes(data)
                with patch.multiple(ifc, SOURCE_BYTES=len(data), SOURCE_SHA256=scenes.digest(self.path)):
                    with self.assertRaisesRegex(ValueError, error):
                        self.generate()
                self.assertFalse((self.root / "generated").exists())

    def replaced(self, offset, fmt, value):
        changed = bytearray(self.raw)
        struct.pack_into(fmt, changed, offset, value)
        return bytes(changed)

    def test_external_provenance(self):
        packs = self.generate()
        with patch.dict(os.environ, {"W3D_IFC_ROOT": ""}):
            with self.assertRaisesRegex(ValueError, "Set W3D_IFC_ROOT"):
                scenes.validate(packs)
        with self.assertRaisesRegex(ValueError, "outside the read-only"):
            scenes.generate_ifc(self.city / "output", self.city)
        self.path.write_bytes(self.replaced(0, "<I", 0))
        with self.assertRaisesRegex(ValueError, "CEV1 SHA-256"):
            scenes.validate(packs)
        self.origin.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "origin does not match"):
            scenes.validate(packs)

    def test_rehashed_material_tamper_is_rejected(self):
        packs = self.generate()
        index = scenes.json_read(packs / "index.json")
        entry = index["scenes"][0]
        path = packs / entry["manifest"]
        manifest = scenes.json_read(path)
        manifest["nodes"][0]["tint"][0] = 0.8
        scenes.shared._finalize_manifest(path.parent, manifest)
        entry["manifest_sha256"] = scenes.digest(path)
        scenes.json_write(packs / "index.json", index)
        with self.assertRaisesRegex(ValueError, "differs from the fixed offline fixture"):
            scenes.validate(packs)

    def test_rehashed_mesh_tamper_is_rejected(self):
        packs = self.generate()
        index = scenes.json_read(packs / "index.json")
        entry = index["scenes"][0]
        path = packs / entry["manifest"]
        manifest = scenes.json_read(path)
        mesh = manifest["meshes"][0]
        payload = path.parent / mesh["binary_file"]
        data = bytearray(payload.read_bytes())
        first_index = 32 + mesh["vertex_count"] * 48
        struct.pack_into("<3I", data, first_index, 0, 2, 1)
        payload.write_bytes(data)
        mesh["sha256"] = scenes.digest(payload)
        manifest["asset_hashes"]["payloads"][mesh["binary_file"]] = mesh["sha256"]
        scenes.shared._finalize_manifest(path.parent, manifest)
        entry["manifest_sha256"] = scenes.digest(path)
        scenes.json_write(packs / "index.json", index)
        with self.assertRaisesRegex(ValueError, "differs from the fixed offline fixture"):
            scenes.validate(packs)

    def test_ios4_variants_share_geometry_and_replay(self):
        native = self.generate()
        aligned = self.generate("aligned", aligned=True)
        native_entry, native_manifest = scenes.validate(native, ifc.SELECTION)
        aligned_entry, aligned_manifest = scenes.validate(aligned, ifc.SELECTION)
        self.assertEqual(scenes.json_read(aligned / "index.json")["variant"], "ifc_ios4_v1")
        self.assertEqual(native_entry["replay_sha256"], aligned_entry["replay_sha256"])
        self.assertNotEqual(native_entry["manifest_sha256"], aligned_entry["manifest_sha256"])
        self.assertEqual(native_manifest["asset_hashes"]["payloads"], aligned_manifest["asset_hashes"]["payloads"])
        self.assertNotIn("pixel_protocol", native_manifest["unreal_ios"])
        self.assertEqual((native_manifest["render_config"]["reference_width_px"],
                          native_manifest["render_config"]["reference_height_px"]), (1206, 2622))

        control = self.root / "control"
        scenes.generate_variant(control, scenes.IOS4_CONTROL)
        self.assertEqual(scenes.json_read(control / "index.json")["variant"], "u03_ios4_v1")
        _, control_manifest = scenes.validate(control, ("U03", "1x"))
        for manifest in (aligned_manifest, control_manifest):
            self.assertEqual(manifest["unreal_ios"]["pixel_protocol"], "ios4_1208x2624_v1")
            self.assertEqual((manifest["render_config"]["reference_width_px"],
                              manifest["render_config"]["reference_height_px"]), (1208, 2624))
        with self.assertRaisesRegex(ValueError, "Unsupported workload"):
            scenes.validate(aligned, ("U03", "1x"))
        with self.assertRaisesRegex(ValueError, "Unsupported workload"):
            scenes.validate(control, ifc.SELECTION)

        index = scenes.json_read(aligned / "index.json")
        index["variant"] = ifc.VARIANT
        scenes.json_write(aligned / "index.json", index)
        with self.assertRaisesRegex(ValueError, "differs from the fixed offline fixture"):
            scenes.validate(aligned)
