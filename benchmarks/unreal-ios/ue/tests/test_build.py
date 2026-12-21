"""Offline checks for staged Unreal profiles and packaged benchmark identity."""

import configparser
import hashlib
import importlib.util
import json
from pathlib import Path
import plistlib
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile


DRIVER = Path(__file__).resolve().parents[1] / "build.py"
spec = importlib.util.spec_from_file_location("unreal_ios_build", DRIVER)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class BuildTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_fps_and_shading_profiles_stage_separately(self):
        manifest = {
            "scene_id": "U03",
            "density_label": "1x",
            "unreal_ios": {"local_light_count": 64},
            "asset_hashes": {"manifest_content_sha256": "0" * 64, "payloads": {}},
            "instances": [],
        }
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        for profile, shading, method, samples in (("forward", 0, 3, 4), ("deferred", 1, 0, 1)):
            for fps in (30, 60):
                args = SimpleNamespace(
                    manifest=path, profile=profile, fps=fps, checkpoint="", team=None,
                    bundle_prefix="org.wgpu3d.mobilebench", output=self.root / f"{profile}-{fps}",
                )
                staged, _, run = build.stage_project(args, manifest)
                config = configparser.ConfigParser()
                config.read(staged / "Config" / "DefaultEngine.ini")
                renderer = config["/Script/Engine.RendererSettings"]
                ios = config["/Script/IOSRuntimeSettings.IOSRuntimeSettings"]
                xcode = config["/Script/MacTargetPlatform.XcodeProjectSettings"]
                self.assertEqual(renderer.getint("r.Mobile.ShadingPath"), shading)
                self.assertEqual(renderer.getint("r.Mobile.AntiAliasing"), method)
                self.assertEqual(renderer.getint("r.MSAACount"), samples)
                self.assertEqual(renderer.getint("r.Forward.MaxCulledLightsPerCell"), 64)
                self.assertEqual(ios["FrameRateLock"], f"PUFRL_{fps}")
                self.assertEqual(ios["BundleIdentifier"], f"org.wgpu3d.mobilebench.{profile}.fps{fps}")
                self.assertEqual(xcode["BundleIdentifier"], ios["BundleIdentifier"])
                self.assertFalse(xcode.getboolean("bUseAutomaticCodeSigning"))
                self.assertEqual(run["manifest_sha256"], build.sha256(path))

    def write_manifest(self, scene, density, extent, pixel_protocol=None):
        width, height = extent
        manifest = {
            "schema_version": "1.0.0", "scene_id": scene, "density_label": density,
            "coordinate_system": {"handedness": "right", "up": "+Y", "forward": "-Z",
                                  "winding": "CCW", "uv_origin": "top_left", "color_space": "linear"},
            "unreal_ios": {"suite": "w3d-unreal-ios/1", "required_features": [], "warmup_s": 1,
                          "msaa_by_profile": {"forward": 4, "deferred": 1}, "local_light_count": 0,
                          "camera_cuts_s": []},
            "render_config": {"initialize_renderer": True, "hdr": False, "dynamic_resolution": False,
                              "render_scale": 1, "orientation": "portrait",
                              "color_space": "srgb_target_linear_math", "reference_width_px": width,
                              "reference_height_px": height, "duration_s": 1},
            "lighting": {"local_lights": []},
            "camera_path": {"keyframes": [{"t": 0}], "fov_y_deg": 46, "near": 0.3, "far": 4500,
                            "loop_duration_s": 1},
            "asset_hashes": {"manifest_content_sha256": "0" * 64, "payloads": {}},
            "meshes": [], "textures": [], "instances": [], "materials": [], "lod_config": [], "nodes": [],
        }
        if pixel_protocol is not None:
            manifest["unreal_ios"]["pixel_protocol"] = pixel_protocol
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        manifest["asset_hashes"]["manifest_content_sha256"] = hashlib.sha256(canonical).hexdigest()
        path = self.root / scene / density / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest))
        return path

    def test_aligned_pixels_require_exact_protocol_and_indexed_u03(self):
        protocol = build.ALIGNED_PIXEL_PROTOCOL
        valid = self.write_manifest("U03", "1x", (1208, 2624), protocol)
        validator = Mock(return_value=({"manifest_sha256": build.sha256(valid)}, None))
        with patch.dict(sys.modules, {"scenes": SimpleNamespace(validate=validator)}):
            self.assertEqual(build.validate_manifest(valid, "")["unreal_ios"]["pixel_protocol"], protocol)
            validator.assert_called_once_with(self.root, ("U03", "1x"))
            validator.return_value = ({"manifest_sha256": "0" * 64}, None)
            with self.assertRaisesRegex(ValueError, "Indexed Unreal manifest SHA-256 mismatch"):
                build.validate_manifest(valid, "")

        cases = (
            ("U03", "1x", (1206, 2622), protocol, "fixed native portrait"),
            ("U03", "1x", (1208, 2624), None, "fixed native portrait"),
            ("U03", "dense", (1208, 2624), protocol, "Unsupported pixel protocol"),
            ("U04", "default", (1208, 2624), protocol, "Unsupported pixel protocol"),
        )
        for scene, density, extent, marker, error in cases:
            with self.subTest(scene=scene, density=density, extent=extent, marker=marker):
                path = self.write_manifest(scene, density, extent, marker)
                with self.assertRaisesRegex(ValueError, error):
                    build.validate_manifest(path, "")
        native = self.write_manifest("U03", "1x", (1206, 2622))
        self.assertNotIn("pixel_protocol", build.validate_manifest(native, "")["unreal_ios"])

    def cook_fixture(self):
        project_name = build.PROJECT_NAME
        staged = self.root / "project"
        receipt = staged / "Binaries" / "IOS" / f"{project_name}-IOS-Shipping.target"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({
            "TargetName": project_name, "Platform": "IOS", "Configuration": "Shipping",
        }))
        manifest = staged / "Content" / "BenchInput" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "materials": [{"id": "stone"}],
            "nodes": [{"material_id": "stone", "instance_group_id": "columns"}],
            "textures": [{"id": "albedo"}],
            "meshes": [{"id": "column"}],
        }))
        content = staged / "Saved" / "Cooked" / "IOS" / project_name / "Content"
        generated = content / "BenchGenerated"
        generated.mkdir(parents=True)
        for name in ("BenchMain.umap", "BenchMain.uexp", "M_stone.uasset", "M_stone.uexp",
                     "MI_stone.uasset", "MI_stone.uexp", "T_albedo.uasset", "T_albedo.uexp",
                     "SM_column.uasset", "SM_column.uexp"):
            (generated / name).write_bytes(name.encode())
        return staged, content

    def test_ue59_bytecode_cook_checks_both_libraries_and_material_links(self):
        staged, content = self.cook_fixture()
        shader_format = "SF_METAL_ES3_1_IOS-METAL_ES3_1_IOS"
        assets = ["/Game/BenchGenerated/M_stone", "/Game/BenchGenerated/MI_stone"]
        for role in ("Global", build.PROJECT_NAME):
            (content / f"ShaderArchive-{role}-{shader_format}.ushaderbytecode").write_bytes(b"fixture")
            (content / f"ShaderAssetInfo-{role}-{shader_format}.assetinfo.json").write_text(json.dumps({
                "ShaderCodeToAssets": [{"Assets": assets if role == build.PROJECT_NAME else []}],
            }))

        evidence = build.inspect_cook(staged)
        self.assertEqual(len(evidence["cooked_mobile_metal_shader_libraries"]), 2)
        self.assertEqual(len(evidence["cooked_mobile_metal_shader_asset_info"]), 2)
        self.assertEqual(len(evidence["cooked_asset_sha256"]), 10)

        info = content / f"ShaderAssetInfo-{build.PROJECT_NAME}-{shader_format}.assetinfo.json"
        info.write_text(json.dumps({"ShaderCodeToAssets": [{"Assets": assets[:1]}]}))
        with self.assertRaisesRegex(ValueError, "missing material links.*MI_stone"):
            build.inspect_cook(staged)

    def test_native_cook_requires_nonempty_es31_libraries_for_both_roles(self):
        staged, content = self.cook_fixture()
        (content / "global_sf_metal_es3_1_ios-metal_es3_1_ios.0.metallib").write_bytes(b"fixture")
        project_library = content / "unrealmobilebench_sf_metal_es3_1_ios-metal_es3_1_ios.0.metallib"
        (content / "unrealmobilebench_sf_metal_sm5_ios-metal_sm5_ios.0.metallib").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "Missing the cooked UnrealMobileBench Metal ES3.1"):
            build.inspect_cook(staged)
        project_library.touch()
        with self.assertRaisesRegex(ValueError, "Missing or empty cooked input"):
            build.inspect_cook(staged)
        project_library.write_bytes(b"fixture")
        evidence = build.inspect_cook(staged)
        self.assertEqual(len(evidence["cooked_mobile_metal_shader_libraries"]), 2)
        self.assertEqual(evidence["cooked_mobile_metal_shader_asset_info"], {})

    def test_ifc_cook_rejects_mismatched_import_counts(self):
        staged, content = self.cook_fixture()
        manifest = staged / "Content" / "BenchInput" / "manifest.json"
        inputs = json.loads(manifest.read_text())
        inputs.update(scene_id="U03", density_label="ifc_v1")
        inputs["meshes"][0].update(triangle_count=5, index_count=15, vertex_count=8)
        manifest.write_text(json.dumps(inputs))
        for role in ("global", "unrealmobilebench"):
            (content / f"{role}_sf_metal_es3_1_ios-metal_es3_1_ios.0.metallib").write_bytes(b"fixture")
        receipt = staged / "Saved" / "BenchIfcImport.json"
        counts = {"triangles": 5, "indices": 15, "render_vertices": 8}
        for field in counts:
            with self.subTest(field=field):
                mismatched = {**counts, field: counts[field] - 1}
                receipt.write_text(json.dumps({"column": mismatched}))
                with self.assertRaisesRegex(ValueError, "IFC editor import receipt differs"):
                    build.inspect_cook(staged)
        receipt.write_text(json.dumps({"column": counts}))
        evidence = build.inspect_cook(staged)
        self.assertEqual(evidence["ifc_imported_meshes"]["column"]["triangles"], 5)
        self.assertEqual(evidence["ifc_import_receipt_sha256"], build.sha256(receipt))

    def test_ipa_rejects_wrong_bundle_and_substituted_pack(self):
        app = self.root / "UnrealMobileBench-IOS-Shipping.app"
        app.mkdir()
        executable = "UnrealMobileBench"
        (app / executable).write_bytes(b"executable fixture")
        bundle_id = "org.wgpu3d.mobilebench.forward.fps60"
        run = {"bundle_id": bundle_id}
        input_path = "cookeddata/unrealmobilebench/content/benchinput/manifest.json"
        manifest = b"manifest fixture"
        manifest_path = self.root / "manifest.json"
        manifest_path.write_bytes(manifest)
        inputs = {input_path: build.sha256(manifest_path)}
        package = self.root / "benchmark.ipa"

        def write_ipa(identifier, staged_manifest):
            prefix = f"Payload/{app.name}/"
            with zipfile.ZipFile(package, "w") as ipa:
                ipa.writestr(prefix + "Info.plist", plistlib.dumps({
                    "CFBundleIdentifier": identifier, "CFBundleExecutable": executable,
                }))
                ipa.write(app / executable, prefix + executable)
                ipa.writestr(prefix + "_CodeSignature/CodeResources", b"signature entry fixture")
                ipa.writestr(prefix + "embedded.mobileprovision", b"provisioning entry fixture")
                ipa.writestr(prefix + input_path, staged_manifest)

        write_ipa(bundle_id, manifest)
        build.verify_ipa(package, app, executable, run, inputs)
        write_ipa("org.wgpu3d.mobilebench.deferred.fps60", manifest)
        with self.assertRaisesRegex(ValueError, "bundle ID differs"):
            build.verify_ipa(package, app, executable, run, inputs)
        write_ipa(bundle_id, b"other manifest")
        with self.assertRaisesRegex(ValueError, "entry differs"):
            build.verify_ipa(package, app, executable, run, inputs)


if __name__ == "__main__":
    unittest.main()
