from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import timedelta
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import device
from scenes import build


ENTRY = {"scene": "U03", "density": "1x", "manifest_sha256": "manifest", "replay_sha256": "replay"}
POSE = {"eye": [0, 0, 0], "target": [0, 0, -1], "up": [0, 1, 0]}
MANIFEST = {
    "scene_id": "U03", "density_label": "1x",
    "render_config": {"reference_width_px": 1206, "reference_height_px": 2622},
    "checkpoints": [{"id": "CP01", **POSE}, {"id": "CP02", **POSE}],
    "unreal_ios": {"local_light_count": 4, "required_features": ["local_lights"],
                   "minimum_checkpoint_foreground": 0.02},
    "camera_path": {"fov_y_deg": 50, "near": 0.1, "far": 400, "keyframes": [POSE]},
    "lighting": {"local_lights": [{"position": [0, 0, -5], "range": 1}] * 4},
}
PACK = ENTRY, MANIFEST
UDID = "12345678-1234567890ABCDEF"
SESSION = "F" * 32
RUN = {"bundle_id": device.bundle("forward"), "profile": "forward", "fps": 60,
       "scene": "U03", "density": "1x", "status": "prepared"}
BUILD = {"executable_sha256": "build", "build_receipt_sha256": "receipt",
         "codesign_resources_sha256": "signature"}
RUST_RUN = "12345678-1234-1234-1234-123456789abc"


def valid_rust(run_id):
    def observation():
        return {"drawable_px": [1206, 2622], "msaa_samples_engine_reported": 4,
                "requested_fps": 60, "local_lights_engine_reported": 4,
                "registered_local_lights": 4, "selected_local_lights": 4, "local_light_selection_cap": 16,
                "reachable_local_lights_min": 4, "reachable_local_lights_max": 4,
                "configured_features": ["local_lights"]}

    return {
        "schema": "w3d-unreal-ios/rust-run/1", "engine": "rust", "renderer": "wgpu_metal",
        "platform": "ios_device", "scene": "U03", "density": "1x", "profile": "forward",
        "target_fps": 60, "mode": "checkpoints", "run_id": run_id,
        "status": "device_capture_pending_trace", **ENTRY, "checkpoint_kind": "resolved_drawable_srgb8",
        "initial_render_profile": observation(), "observed_render_profile": observation(),
        "checkpoints": [{"id": cp, "file": f"U03_1x_{cp}.png", "width": 1206, "height": 2622,
                         "observed_render_profile": observation()} for cp in ("CP01", "CP02")],
    }


def valid_ue():
    return {
        "schema": "unreal-ios-app-telemetry/1", "status": "checkpoint_finished", "session": SESSION,
        "checkpoint": "CP01", "run": RUN, "rhi": "Metal", "viewport_width_px": 1206,
        "viewport_height_px": 2622, "scene_view_unscaled_width_px": 1206,
        "scene_view_unscaled_height_px": 2622, "observed_frame_pace": 60, "mobile_shading_path_cvar": 0,
        "engine_mobile_shading_path": 0, "mobile_aa_cvar": 3, "msaa_configured_samples": 4,
        "engine_default_msaa_samples": 4, "msaa_cvar": 4, "primary_screen_percentage_cvar": 100,
        "secondary_screen_percentage_cvar": 100, "dynamic_resolution_cvar": 0, "placed_local_lights": 4,
        "scene_view_aa": 3, "local_light_grid_capacity_cvar": 32,
        "mobile_hdr_intermediate_cvar": 1, "mobile_forward_local_lights_mode_cvar": 1,
    }


class DeviceTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.device = device.Device(UDID, device.now() + timedelta(seconds=90), self.root)

    def test_launch_passes_remote_arguments_and_terminates_own_console(self):
        launches = [(device.bundle("forward"), ["-BenchCheckpoint=CP01"]),
                    (device.RUST_BUNDLE, device.rust_args("forward", "fresh-id", "checkpoints", ENTRY))]
        for bundle, arguments in launches:
            with self.subTest(bundle=bundle):
                proc = Mock()
                proc.poll.return_value = None
                with patch.object(device.subprocess, "Popen", return_value=proc) as popen:
                    with self.device.launch(bundle, arguments, 15):
                        pass
                cmd = popen.call_args.args[0]
                self.assertEqual(cmd[:6], ["xcrun", "devicectl", "device", "process", "launch", "--terminate-existing"])
                self.assertIn("--console", cmd)
                self.assertEqual(cmd[-len(arguments) - 1:], [bundle, *arguments])
                self.assertNotIn("--", cmd)
                self.assertEqual(cmd[cmd.index("--timeout") + 1], "14")
                proc.terminate.assert_called_once()
                proc.wait.assert_called_once_with(timeout=2)

    def test_expired_window_refuses_even_a_remote_command(self):
        self.device.deadline = device.now()
        with patch.object(device.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "deadline"):
                self.device.copy(device.RUST_BUNDLE, "Documents/unreal-ios/id/report.json", self.root / "report")
            run.assert_not_called()

    def test_copy_scopes_device_container_bundle_and_exact_file(self):
        def simulate(command, **_):
            record = Path(command[command.index("--json-output") + 1])
            device.write_json(record, {"info": {"outcome": "success"}})
            return SimpleNamespace(returncode=0)
        with patch.object(device.subprocess, "run", side_effect=simulate) as run:
            source = f"{device.UE_ROOT}/{SESSION}/session.json"
            self.device.copy(device.bundle("forward"), source, self.root / "session.json")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[4:9], ["from", "--domain-type", "appDataContainer", "--domain-identifier", device.bundle("forward")])
        self.assertEqual(cmd[cmd.index("--source") + 1], source)

    def test_ue_accepts_only_new_uuid_and_rejects_ambiguous_launch(self):
        receipt = {"result": {"files": [{"relativePath": f"{device.UE_ROOT}/{SESSION}"}, {"name": "session.json"}]}}
        self.assertEqual(device.session_ids(receipt), {SESSION})
        proc = Mock()
        proc.poll.return_value = None
        fake = Mock(deadline=device.now() + timedelta(seconds=30))
        fake.sessions.return_value = {"1" * 32, SESSION}
        self.assertEqual(device.wait_new_session(fake, device.bundle("forward"), {"1" * 32}, proc, "log"), SESSION)
        with self.assertRaisesRegex(ValueError, "Multiple new UE sessions"):
            device.wait_new_session(fake, device.bundle("forward"), {"2" * 32}, proc, "log")
        with self.assertRaisesRegex(ValueError, "Unexpected devicectl file result"):
            device.session_ids({"result": {"unrecognized": []}})

    def test_absent_benchmark_folder_uses_a_filtered_lookup_without_listing_the_child(self):
        with patch.object(self.device, "call", return_value={"result": {"files": []}}) as call:
            self.assertEqual(self.device.sessions(device.bundle("forward")), set())
        self.assertEqual(call.call_count, 1)
        args = call.call_args.args[1]
        self.assertEqual(args[-4:], ["--subdirectory", "Documents", "--search", "UnrealMobileBench"])
        self.assertIn(device.bundle("forward"), args)

    def test_missing_path_can_be_polled_but_authorization_errors_surface(self):
        receipt = self.root / "receipt.json"
        log = self.root / "command.log"
        log.write_text("(com.apple.dt.CoreDeviceError error 1009)\n")
        self.assertFalse(device.is_missing(receipt, log, "Documents/report.json"))
        receipt.write_text('{"underlying": {"domain": "NSPOSIXErrorDomain", "code": 2}}')
        self.assertTrue(device.is_missing(receipt, log, "Documents/report.json"))

    def test_known_retrieval_failure_is_missing_only_for_the_exact_source(self):
        receipt = self.root / "receipt.json"
        log = self.root / "command.log"
        log.write_text("")
        source = "Documents/unreal-ios/fresh-uuid/report.json"
        device.write_json(receipt, {"error": {"code": 7000, "domain": "com.apple.dt.CoreDeviceError",
                          "userInfo": {"NSLocalizedDescription": {
                              "string": f"Failed to retrieve the file node for {source}"}}}})
        self.assertTrue(device.is_missing(receipt, log, source))
        self.assertFalse(device.is_missing(receipt, log, "Documents/another-report.json"))

    def test_rust_waits_for_its_own_terminal_marker_before_copy(self):
        log = self.root / "launch.log"
        log.write_text("W3D-RUST-RUN different-run device_capture_pending_trace\n")
        fake = Mock(deadline=device.now() + timedelta(seconds=15))
        proc = Mock()
        proc.poll.return_value = None
        destination = self.root / "report.json"
        source = "Documents/unreal-ios/expected-run/report.json"

        def complete(_):
            fake.copy.assert_not_called()
            log.write_text("W3D-RUST-RUN expected-run device_capture_pending_trace\n")

        def saved(*_):
            device.write_json(destination, {"run_id": "expected-run"})

        fake.copy.side_effect = saved
        with patch.object(device.time, "sleep", side_effect=complete):
            report = device.wait_rust_report(fake, device.RUST_BUNDLE, "expected-run",
                                             source, destination, proc, log, 5)
        self.assertEqual(report["run_id"], "expected-run")
        fake.copy.assert_called_once_with(device.RUST_BUNDLE, source, destination)

    def test_rust_requires_native_aa_light_count_hash_and_fresh_uuid(self):
        record = valid_rust("this-run")
        device.rust_report(record, "forward", "this-run", PACK, "checkpoints")
        with self.assertRaisesRegex(ValueError, "different workload"):
            device.rust_report(record, "forward", "another-run", PACK, "checkpoints")
        record["observed_render_profile"]["selected_local_lights"] = 3
        with self.assertRaisesRegex(ValueError, "lighting mismatch"):
            device.rust_report(record, "forward", "this-run", PACK, "checkpoints")

    def test_u03_city_pack_distinguishes_the_final_frustum_cull_from_missing_lights(self):
        build(self.root, "U03", "1x")
        city = device.json_read(self.root / "manifest.json")
        first, last = city["checkpoints"][0], city["checkpoints"][-1]
        self.assertEqual(device.camera_light_bounds(city, first, device.SIZE), (4, 4))
        self.assertEqual(device.camera_light_bounds(city, last, device.SIZE), (3, 3))
        possible = {key: device.camera_light_bounds(city, pose, device.SIZE)
                    for pose in city["checkpoints"] for key in [pose["id"]]}
        self.assertEqual(set(possible), {f"CP{i:02d}" for i in range(1, 13)})
        observed = valid_rust("run")["observed_render_profile"]
        observed.update(configured_features=sorted(city["unreal_ios"]["required_features"]),
                        selected_local_lights=3, local_lights_engine_reported=3,
                        reachable_local_lights_min=3, reachable_local_lights_max=3)
        device.rust_observation(observed, "forward", city, last, "CP12")
        for changes in ({"registered_local_lights": 3}, {"selected_local_lights": 2},
                        {"selected_local_lights": 4}, {"local_light_selection_cap": 2}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "lighting mismatch"):
                device.rust_observation({**observed, **changes}, "forward", city, last, "CP12")

    def test_unreal_rejects_ignored_launch_option_and_resolution_mismatch(self):
        record = valid_ue()
        installed = {"ue_packaged_run": RUN}
        device.ue_report(record, "forward", "CP01", SESSION, installed, PACK)
        with self.assertRaisesRegex(ValueError, "launch checkpoint ignored"):
            device.ue_report(record, "forward", "CP02", SESSION, installed, PACK)
        record["viewport_width_px"] = 1200
        with self.assertRaisesRegex(ValueError, "viewport_width_px"):
            device.ue_report(record, "forward", "CP01", SESSION, installed, PACK)

    def test_png_requires_native_dimensions_and_full_container(self):
        path = self.root / "viewport.png"
        device.image_compare.encode_png_rgba(path, 2, 2, bytes([30, 99, 150, 255]) * 4)
        with self.assertRaisesRegex(ValueError, "invalid native"):
            device.png_hash(path)
        with patch.object(device, "SIZE", [2, 2]):
            self.assertEqual(device.png_hash(path), device.file_hash(path))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "invalid native"):
                device.png_hash(path)

    def test_rust_cp02_collects_previous_run_without_relaunch(self):
        args = SimpleNamespace(out=self.root, fps=60, engine="rust", profile="forward", checkpoint="CP02")
        installed = {"bundle_id": device.RUST_BUNDLE, **BUILD}
        run_id = RUST_RUN
        first = self.root / "captures/forward/rust/CP01"
        first.mkdir(parents=True)
        report = valid_rust(run_id)
        device.write_json(first / "report.json", report)
        device.write_json(first / "capture.json", {**ENTRY, "session": run_id, "executable_sha256": "build",
                          "report_sha256": device.file_hash(first / "report.json")})
        fake = Mock(deadline=device.now() + timedelta(seconds=30))
        with (patch.object(device, "installed_build", return_value=installed),
              patch.object(device, "pull_rust_checkpoint") as pull,
              patch.object(device, "png_hash", return_value="test-image"), redirect_stdout(io.StringIO())):
            device.capture(fake, args, PACK)
        fake.launch.assert_not_called()
        self.assertEqual(pull.call_args.args[2], f"Documents/unreal-ios/{run_id}")
        self.assertEqual(pull.call_args.args[4], "CP02")
        result = device.json_read(first.parent / "CP02/capture.json")
        self.assertEqual(result["session"], run_id)

    def test_gate_revalidates_both_raw_reports_and_fails_on_provenance_change(self):
        args = SimpleNamespace(out=self.root, fps=60, profile="forward", checkpoint="CP01")
        start = device.now() - timedelta(minutes=1)
        end = start + timedelta(minutes=45)
        device.write_json(self.root / "device-session.json", {"device_udid": UDID,
                          "started_utc": start.isoformat(), "deadline_utc": end.isoformat(),
                          "manifest_sha256": ENTRY["manifest_sha256"]})
        for target in ("rust", "forward"):
            path = self.root / "installs" / target / "installed.json"
            path.parent.mkdir(parents=True)
            device.write_json(path, {**BUILD, "target": target, "ue_packaged_run": RUN})
        for engine in ("rust", "unreal"):
            out = self.root / "captures/forward" / engine / "CP01"
            out.mkdir(parents=True)
            pic = out / "viewport.png"
            report = out / ("report.json" if engine == "rust" else "session.json")
            device.image_compare.encode_png_rgba(pic, 16, 16, bytes([30, 120, 180, 255]) * 256)
            sha = device.file_hash(pic)
            if engine == "rust":
                raw = valid_rust(RUST_RUN)
                for profile in (raw["initial_render_profile"], raw["observed_render_profile"],
                                *(row["observed_render_profile"] for row in raw["checkpoints"])):
                    profile["drawable_px"] = [16, 16]
                raw["checkpoints"][0].update(width=16, height=16, sha256=sha)
                session = RUST_RUN
            else:
                raw = valid_ue()
                raw.update(viewport_width_px=16, viewport_height_px=16,
                           scene_view_unscaled_width_px=16, scene_view_unscaled_height_px=16)
                session = SESSION
            device.write_json(report, raw)
            device.write_json(out / "capture.json", {**ENTRY, **BUILD, "engine": engine, "profile": "forward",
                              "session": session, "checkpoint": "CP01", "mode": "checkpoints",
                              "png_sha256": sha, "report": str(report), "report_sha256": device.file_hash(report),
                              "started_utc": start.isoformat(), "finished_utc": device.now().isoformat()})
        tiny_manifest = deepcopy(MANIFEST)
        tiny_manifest["render_config"].update(reference_width_px=16, reference_height_px=16)
        tiny_pack = ENTRY, tiny_manifest
        def open_install(out, target, pack, fps):
            return device.json_read(out / "installs" / target / "installed.json")

        with (patch.object(device, "installed_build", side_effect=open_install),
              patch.object(device, "SIZE", [16, 16]), redirect_stdout(io.StringIO())):
            self.assertEqual(device.gate(args, tiny_pack), 0)
            self.assertEqual(device.json_read(self.root / "gates/forward/CP01.json")["checkpoints"]["CP01"]["ssim"], 1)
            old = self.root / "captures/forward/unreal/CP01"
            bad_report = device.json_read(old / "session.json")
            bad_report["viewport_width_px"] = 12
            (old / "session.json").unlink()
            device.write_json(old / "session.json", bad_report)
            capture = device.json_read(old / "capture.json")
            capture["report_sha256"] = device.file_hash(old / "session.json")
            (old / "capture.json").unlink()
            device.write_json(old / "capture.json", capture)
            args.checkpoint = "all"
            self.assertEqual(device.gate(args, tiny_pack), 2)
            gate = device.json_read(self.root / "gates/forward/all.json")
            self.assertEqual(gate["checkpoints"]["CP01"]["status"], "UNAVAILABLE")
            self.assertIn("viewport_width_px", gate["checkpoints"]["CP01"]["reason"])

    def test_adoption_preserves_original_window_and_copies_only_verified_rust_artifacts(self):
        src = self.root / "old"
        dst = self.root / "new"
        (src / "installs/rust").mkdir(parents=True)
        (src / "installs/forward").mkdir(parents=True)
        device.write_json(src / "installs/rust/installed.json", BUILD)
        device.write_json(src / "installs/forward/installed.json", {"previous_ue": True})
        start = device.now() - timedelta(minutes=1)
        session = {"device_udid": UDID, "started_utc": start.isoformat(),
                   "deadline_utc": (start + timedelta(minutes=45)).isoformat(),
                   "manifest_sha256": ENTRY["manifest_sha256"]}
        device.write_json(src / "device-session.json", session)
        for profile in device.PROFILE:
            for cp in ("CP01", "CP02"):
                directory = src / "captures" / profile / "rust" / cp
                directory.mkdir(parents=True)
                (directory / "viewport.png").write_bytes(f"{profile}-{cp}-png".encode())
                device.write_json(directory / "capture.json", {"session": RUST_RUN,
                                  "started_utc": start.isoformat(), "finished_utc": device.now().isoformat()})
            device.write_json(src / "captures" / profile / "rust/CP01/report.json", {"profile": profile})
        args = SimpleNamespace(source_out=src, out=dst, fps=60)

        def validate(directory, engine, profile, cp, pack, installed, fps):
            self.assertEqual(engine, "rust")
            self.assertEqual(pack, PACK)
            self.assertEqual(installed, BUILD)
            png = directory / cp / "viewport.png"
            return png, device.file_hash(png), directory / cp / "capture.json", directory / "CP01/report.json"

        with (patch.object(device, "installed_build", return_value=BUILD),
              patch.object(device, "validate_capture_files", side_effect=validate) as validate_files,
              redirect_stdout(io.StringIO())):
            self.assertEqual(device.adopt_rust(args, PACK), 0)
            self.assertEqual(validate_files.call_count, 4)
        self.assertEqual(device.json_read(dst / "device-session.json"), session)
        self.assertFalse((dst / "installs/forward").exists())
        inventory = device.json_read(dst / "rust-reuse.json")["source_files_sha256"]
        for path, sha in inventory.items():
            self.assertEqual(device.file_hash(src / path), sha)
            self.assertEqual(device.file_hash(dst / path), sha)

    def test_explicit_pack_variant_and_density_must_match_and_default_stays_native(self):
        self.assertEqual(device.parser().parse_args(
            ["--packs", "packs", "--out", "reports", "gate", "--profile", "forward"]).density, "1x")
        for density, expected in device.ALIGNED_VARIANTS.items():
            manifest = deepcopy(MANIFEST)
            manifest["density_label"] = density
            manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
            manifest["unreal_ios"]["pixel_protocol"] = device.PIXEL_PROTOCOL
            entry = {**ENTRY, "density": density}
            index = self.root / "index.json"
            index.write_text('{"variant": "' + expected + '"}')
            with patch.object(device, "validate", return_value=(entry, manifest)) as validate:
                self.assertEqual(device.pack_data(self.root, density), (entry, manifest))
                validate.assert_called_once_with(self.root, ("U03", density))
                index.write_text('{"variant": "something_else"}')
                with self.assertRaisesRegex(ValueError, "variant"):
                    device.pack_data(self.root, density)
            with self.subTest(density=density):
                self.assertEqual(device.rust_args("forward", "run", "checkpoints", entry)[3], density)

    def test_aligned_workload_requires_own_session_and_cannot_reuse_native_capture(self):
        manifest = deepcopy(MANIFEST)
        manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
        manifest["unreal_ios"]["pixel_protocol"] = device.PIXEL_PROTOCOL
        aligned = ENTRY, manifest
        self.assertTrue(device.matches_capture_binding(ENTRY, PACK))
        self.assertFalse(device.matches_capture_binding(ENTRY, aligned))
        record = device.capture_binding(aligned)
        self.assertTrue(device.matches_capture_binding(record, aligned))
        self.assertFalse(device.matches_capture_binding(record, PACK))
        started = device.now() - timedelta(minutes=1)
        deadline = started + timedelta(minutes=45)
        device.write_json(self.root / "device-session.json", {"device_udid": UDID,
                          "started_utc": started.isoformat(), "deadline_utc": deadline.isoformat(),
                          "manifest_sha256": ENTRY["manifest_sha256"]})
        args = ["--packs", "packs", "--out", str(self.root), "--udid", UDID, "--started-at", started.isoformat(),
                "--deadline", deadline.isoformat(), "checkpoint", "--engine", "rust", "--profile", "forward"]
        with (patch.object(device, "pack_data", return_value=aligned), patch.object(device, "Device") as phone,
              redirect_stderr(io.StringIO()) as error):
            self.assertEqual(device.main(args), 1)
            self.assertIn("belongs to another device, pack or deadline", error.getvalue())
            phone.assert_not_called()

    def test_ifc_aligned_rust_requires_raw_extent_panel_delta_and_registered_geometry(self):
        manifest = deepcopy(MANIFEST)
        manifest["density_label"] = "ifc_v1"
        manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
        manifest["unreal_ios"].update(pixel_protocol=device.PIXEL_PROTOCOL,
                                      local_light_count=0, required_features=["camera_cut"])
        manifest["lighting"]["local_lights"] = []
        manifest["meshes"] = [{"triangle_count": 55}, {"triangle_count": 29}]
        manifest["nodes"] = [{}, {}]
        observed = {
            "drawable_px": [1208, 2624], "msaa_samples_engine_reported": 4, "requested_fps": 60,
            "configured_features": ["camera_cut"], "registered_local_lights": 0,
            "selected_local_lights": 0, "local_lights_engine_reported": 0, "local_light_selection_cap": 16,
            "reachable_local_lights_min": 0, "reachable_local_lights_max": 0, "physical_or_simulated_panel_px": [1206, 2622],
            "pixel_protocol": device.PIXEL_PROTOCOL, "drawable_minus_panel_px": [2, 2],
            "viewport_presentation_policy": "centered_unscaled_drawable_full_readback",
            "registered_meshes": 2, "registered_nodes": 2, "registered_mesh_triangles": 84,
            "frame_nodes_drawn": 1, "frame_triangles": 55,
        }
        device.rust_observation(observed, "forward", manifest, POSE, "CP01")
        for fields in ({"registered_nodes": 1}, {"frame_triangles": 0}, {"drawable_minus_panel_px": [0, 0]},
                       {"drawable_px": [1206, 2622]}, {"registered_mesh_triangles": 83}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                device.rust_observation({**observed, **fields}, "forward", manifest, POSE, "CP01")

    def test_unreal_aligned_checks_full_screenshot_and_unscaled_scene_extents(self):
        manifest = deepcopy(MANIFEST)
        manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
        manifest["unreal_ios"]["pixel_protocol"] = device.PIXEL_PROTOCOL
        record = valid_ue()
        record.update(viewport_width_px=1208, viewport_height_px=2624, scene_view_unscaled_width_px=1208,
                      scene_view_unscaled_height_px=2624, ios_native_screen_width_px=1206,
                      ios_native_screen_height_px=2622, mobile_content_scale_factor_cvar=0,
                      ios_cached_content_scale_request=0, checkpoint_capture_requested=True,
                      checkpoint_capture_callback_received=True, checkpoint_capture_width_px=1208,
                      checkpoint_capture_height_px=2624)
        installed = {"ue_packaged_run": RUN}
        device.ue_report(record, "forward", "CP01", SESSION, installed, (ENTRY, manifest))
        record["checkpoint_capture_width_px"] = 1206
        with self.assertRaisesRegex(ValueError, "checkpoint_capture_width_px"):
            device.ue_report(record, "forward", "CP01", SESSION, installed, (ENTRY, manifest))

    def test_new_ue_ifc_requires_exact_cooked_counts_and_submitted_background(self):
        manifest = deepcopy(MANIFEST)
        manifest["density_label"] = "ifc_v1"
        manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
        manifest["unreal_ios"].update(pixel_protocol=device.PIXEL_PROTOCOL, local_light_count=0)
        manifest["meshes"] = [{"id": "a", "vertex_count": 4, "index_count": 6, "triangle_count": 2}]
        manifest["nodes"] = [{}]
        entry = {**ENTRY, "density": "ifc_v1"}
        run = {**RUN, "density": "ifc_v1"}
        record = valid_ue()
        record.update(run=run, viewport_width_px=1208, viewport_height_px=2624,
                      scene_view_unscaled_width_px=1208, scene_view_unscaled_height_px=2624,
                      ios_native_screen_width_px=1206, ios_native_screen_height_px=2622,
                      mobile_content_scale_factor_cvar=0, ios_cached_content_scale_request=0,
                      checkpoint_capture_requested=True, checkpoint_capture_callback_received=True,
                      checkpoint_capture_width_px=1208, checkpoint_capture_height_px=2624,
                      scene_component_nodes=1, source_instances=0, placed_local_lights=0,
                      ifc_loaded_meshes={"a": {"triangles": 2, "render_vertices": 4, "indices": 6}},
                      ifc_loaded_triangles=2, ifc_loaded_render_vertices=4, ifc_loaded_indices=6,
                      aligned_background_draw_submitted=True)
        installed = {"ue_packaged_run": run, "ifc_receipt_protocol": device.IFC_RECEIPT_PROTOCOL}
        device.ue_report(record, "forward", "CP01", SESSION, installed, (entry, manifest))
        for fields in (
            {"aligned_background_draw_submitted": False},
            {"ifc_loaded_indices": 7},
            {"ifc_loaded_render_vertices": 6},
            {"ifc_loaded_meshes": {"a": {"triangles": 2, "render_vertices": 6, "indices": 6}}},
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "UE IFC|UE ifc_loaded"):
                device.ue_report({**record, **fields}, "forward", "CP01", SESSION, installed, (entry, manifest))
        legacy = {key: value for key, value in record.items() if key not in
                  ("ifc_loaded_indices", "aligned_background_draw_submitted")}
        legacy.update(ifc_loaded_meshes={"a": {"triangles": 2, "render_vertices": 6}},
                      ifc_loaded_render_vertices=6)
        device.ue_report(legacy, "forward", "CP01", SESSION, {"ue_packaged_run": run}, (entry, manifest))
        with self.assertRaisesRegex(ValueError, "exact cooked"):
            device.ue_report(legacy, "forward", "CP01", SESSION, installed, (entry, manifest))


    def test_v2_ifc_requires_exact_mode_for_both_ue_profiles(self):
        entry = {**ENTRY, "density": "ifc_v1"}
        manifest = deepcopy(MANIFEST)
        manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
        manifest["unreal_ios"]["pixel_protocol"] = device.PIXEL_PROTOCOL
        pack = entry, manifest
        device.write_json(self.root / "rust-reuse.json", {})
        for profile in device.PROFILE:
            with self.subTest(profile=profile):
                args = SimpleNamespace(out=self.root, target=profile, require_exact_ifc=False)
                fake = Mock()
                with patch.object(device, "preflight") as preflight:
                    with self.assertRaisesRegex(ValueError, "--require-exact-ifc"):
                        device.install(fake, args, pack)
                    preflight.assert_not_called()
                path = self.root / "installs" / profile / "installed.json"
                path.parent.mkdir(parents=True)
                device.write_json(path, {"target": profile, "bundle_id": device.bundle(profile),
                                        **device.capture_binding(pack)})
                with self.assertRaisesRegex(ValueError, "requires exact UE install receipts"):
                    device.installed_build(self.root, profile, pack)


    def test_30_selects_matching_ue_bundle_and_keeps_shared_rust_bundle(self):
        self.assertEqual(device.bundle("rust", 30), device.bundle("rust"))
        self.assertEqual(device.bundle("forward", 30), "org.wgpu3d.mobilebench.forward.fps30")
        self.assertEqual(device.bundle("deferred", 30), "org.wgpu3d.mobilebench.deferred.fps30")
        self.assertEqual(device.rust_args("deferred", RUST_RUN, "checkpoints", ENTRY, 30)[7], "30")
        thirty = device.capture_binding(PACK, 30)
        self.assertTrue(device.matches_capture_binding(thirty, PACK, 30))
        self.assertFalse(device.matches_capture_binding(thirty, PACK))
        self.assertFalse(device.matches_capture_binding(device.capture_binding(PACK), PACK, 30))
        self.assertEqual(device.parser().parse_args(
            ["--packs", "p", "--out", "o", "gate", "--profile", "forward"]).fps, 60)
        self.assertEqual(device.parser().parse_args(
            ["--packs", "p", "--out", "o", "--fps", "30", "gate", "--profile", "forward"]).fps, 30)

    def test_30_reports_require_observed_pacers_and_exact_ue_profile(self):
        rust = valid_rust(RUST_RUN)
        rust["target_fps"] = 30
        for observation in (rust["observed_render_profile"], rust["initial_render_profile"],
                            *(row["observed_render_profile"] for row in rust["checkpoints"])):
            observation.update(requested_fps=30, display_link_pacer={
                "minimum_fps": 30, "maximum_fps": 30, "preferred_fps": 30,
                "target_intervals_s": [1 / 30] * 8,
            })
        device.rust_report(rust, "forward", RUST_RUN, PACK, "checkpoints", 30)
        rust["checkpoints"][0]["observed_render_profile"]["display_link_pacer"]["target_intervals_s"][0] = 1 / 60
        with self.assertRaisesRegex(ValueError, "pacer did not establish 30"):
            device.rust_report(rust, "forward", RUST_RUN, PACK, "checkpoints", 30)

        report = valid_ue()
        run = {**RUN, "fps": 30, "bundle_id": device.bundle("forward", 30)}
        report.update(run=run, observed_frame_pace=30, requested_frame_pace=30,
                      requested_frame_pace_supported=True, requested_frame_pace_set=True,
                      ios_max_screen_refresh_hz=120, vsync_cvar=1, rhi_sync_interval_cvar=4)
        installed = {"ue_packaged_run": run}
        device.ue_report(report, "forward", "CP01", SESSION, installed, PACK, 30)
        for field, invalid in (("observed_frame_pace", 60), ("rhi_sync_interval_cvar", 2),
                               ("requested_frame_pace_set", False), ("requested_frame_pace_supported", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                device.ue_report({**report, field: invalid}, "forward", "CP01", SESSION, installed, PACK, 30)
        with self.assertRaisesRegex(ValueError, "workload or bundle"):
            device.ue_report(report, "deferred", "CP01", SESSION, installed, PACK, 30)

    def test_late_replay_launch_is_refused_before_spawn(self):
        self.device.start_by = device.now() - timedelta(seconds=1)
        with patch.object(device.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(ValueError, "start deadline"):
                with self.device.launch(device.RUST_BUNDLE, [], 60):
                    pass
            popen.assert_not_called()

    def test_checkpoint_evidence_must_finish_inside_the_original_deadline(self):
        start = device.now() - timedelta(minutes=1)
        end = start + timedelta(minutes=45)
        record = {"started_utc": start.isoformat(), "finished_utc": (end - timedelta(seconds=1)).isoformat()}
        device.require_capture_window(record, start, end)
        for altered in ({**record, "finished_utc": end.isoformat()},
                        {**record, "started_utc": (start - timedelta(microseconds=1)).isoformat()}):
            with self.assertRaisesRegex(ValueError, "outside the authorized device window"):
                device.require_capture_window(altered, start, end)

    def test_replay_rechecks_complete_rate_scoped_gate_and_signed_inputs(self):
        directory = self.root / "gates/forward"
        directory.mkdir(parents=True)
        path = directory / "all.json"
        seal = directory / "all.sha256.json"
        machines = {"rust": {"executable_sha256": "r"}, "unreal": {"executable_sha256": "u"}}
        evidence = {"CP01": {"rust": {"report": "r1"}, "unreal": {"report": "u1"}},
                    "CP02": {"rust": {"report": "r2"}, "unreal": {"report": "u2"}}}
        valid = {**device.capture_binding(PACK, 30), "status": "PASS", "profile": "forward",
                 "executables": {"rust": "r", "unreal": "u"},
                 "checkpoints": {"CP01": {"status": "PASS"}, "CP02": {"status": "PASS"}},
                 "evidence_sha256": evidence}

        def write_gate(value):
            path.write_text(device.json.dumps(value))
            seal.write_text(device.json.dumps({"gate_sha256": device.file_hash(path)}))

        def checkpoint_pair(out, profile, cp, pack, fps, *other):
            self.assertEqual((out, profile, pack, fps), (self.root, "forward", PACK, 30))
            return {}, evidence[cp]

        write_gate(valid)
        with (patch.object(device, "capture_window", return_value=(None, None)),
              patch.object(device, "gate_builds", return_value=(machines, None)),
              patch.object(device, "checkpoint_pair", side_effect=checkpoint_pair) as compare):
            device.require_replay_gate(self.root, "forward", PACK, 30)
            self.assertEqual(compare.call_count, 2)
            path.write_text(path.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "changed since verification"):
                device.require_replay_gate(self.root, "forward", PACK, 30)
            write_gate({**valid, "checkpoints": {"CP01": {"status": "PASS"}}})
            with self.assertRaisesRegex(ValueError, "complete passing"):
                device.require_replay_gate(self.root, "forward", PACK, 30)
            write_gate(valid)
            with patch.object(device, "checkpoint_pair", return_value=({}, {})):
                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    device.require_replay_gate(self.root, "forward", PACK, 30)
            with self.assertRaisesRegex(ValueError, "complete passing"):
                device.require_replay_gate(self.root, "forward", PACK, 60)



if __name__ == "__main__":
    unittest.main()
