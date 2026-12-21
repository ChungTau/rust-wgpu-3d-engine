from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import timedelta
import io
import math
import os
from pathlib import Path
import plistlib
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import device
import geometry_mask as mask
import geometry_resolve as resolve
from scenes import generate_variant
from test_device import BUILD, RUN, RUST_RUN, UDID, valid_rust, valid_ue


CLEAR = (0.045, 0.05, 0.065)
SIZE = [16, 16]


def encode(linear_value):
    return round(255 * (12.92 * linear_value if linear_value <= 0.0031308
                        else 1.055 * linear_value ** (1 / 2.4) - 0.055))


def frames(foreground, transmission):
    viewport = bytes(encode(foreground + transmission * channel) for channel in CLEAR)
    return {"viewport": viewport, "black": bytes([encode(foreground)]) * 3,
            "white": bytes([encode(foreground + transmission)]) * 3, "restored": viewport}


def color_rows(upper, lower):
    return {key: upper[key] * 128 + lower[key] * 128 for key in mask.ROLES}


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def small_png(filtered, extra=b"", *, color=2, interlace=0, tail=b""):
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, color, 0, 0, interlace))
    return device.image_compare.PNG_SIG + ihdr + extra + chunk(b"IDAT", zlib.compress(filtered) + tail) + chunk(b"IEND", b"")


class PhysicsTests(unittest.TestCase):
    def test_clear_wall_edge_and_glass_for_both_calculation_paths(self):
        sky = frames(0, 1)
        for backend in (mask.np, None):
            with self.subTest(vectorized=backend is not None), patch.object(mask, "np", backend):
                calibration = mask.measure(color_rows(sky, frames(.16, 0)), SIZE, CLEAR, calibrate=True)
                self.assertEqual(calibration["mean_coverage"], .5)
                self.assertEqual(calibration["calibration"], "independently_confirmed")
                for transmission, foreground in ((.75, .10), (.58, .09), (0, .25)):
                    images = {role: color * 256 for role, color in frames(foreground, transmission).items()}
                    result = mask.measure(images, SIZE, CLEAR, calibrated=True)
                    self.assertAlmostEqual(result["mean_coverage"], 1 - transmission, delta=.004)
                    self.assertTrue(result["restore_matched"])

    def test_window_codes_84_and_85_have_identical_solid_geometry(self):
        original = {role: bytes((59, 62, 84)) * 256 for role in mask.ROLES}
        other = {role: bytes((59, 62, 85)) * 256 for role in mask.ROLES}
        for images in (original, other):
            self.assertEqual(mask.measure(images, SIZE, CLEAR, calibrated=True)["mean_coverage"], 1.0)

    def test_unavailable_for_invalid_controls(self):
        sky = frames(0, 1)
        wall = frames(.1, 0)
        calibrated = color_rows(sky, wall)
        cases = {
            "ignored": {role: calibrated["viewport"] for role in mask.ROLES},
            "half_switch": {**calibrated, "black": calibrated["viewport"]},
            "reversed": {**calibrated, "black": calibrated["white"], "white": calibrated["black"]},
            "gamma_mismatch": {**calibrated, "viewport": bytes([11, 14, 17]) * 128 + wall["viewport"] * 128,
                               "restored": bytes([11, 14, 17]) * 128 + wall["restored"] * 128},
            "moved": {**calibrated, "restored": calibrated["restored"][3:] + bytes([7, 8, 9])},
            "no_foreground": {role: pixel * 256 for role, pixel in sky.items()},
        }
        for backend in (mask.np, None):
            with patch.object(mask, "np", backend):
                for label, images in cases.items():
                    with self.subTest(label=label, vectorized=backend is not None):
                        with self.assertRaises(mask.PhysicalMismatch) as result:
                            mask.measure(images, SIZE, CLEAR, calibrate=True)
                        if label == "reversed":
                            issue = result.exception.diagnostics["physical_mismatches"]["white_decreased"]
                            self.assertEqual(issue["pixels"], 128)
                            self.assertEqual(issue["first_xy"][0], [0, 0])
                        if label == "moved":
                            self.assertFalse(result.exception.diagnostics["restore_matched"])
        with self.assertRaisesRegex(ValueError, "calibrated engine"):
            mask.measure({role: pixel * 256 for role, pixel in wall.items()}, SIZE, CLEAR)

    def test_coverage_boundaries_use_unrounded_values(self):
        strength = {"status": "PASS", "ssim": .99, "min_tile_ssim": .95}
        self.assertEqual(mask.decision(strength, .05, .1, .02)["status"], "PASS")
        self.assertEqual(mask.decision(strength, .02, .02, .02)["status"], "PASS")
        less = math.nextafter(.02, 0)
        more = math.nextafter(.1, 1)
        self.assertFalse(mask.decision(strength, less, .02, .02)["rust_minimum_coverage_pass"])
        self.assertFalse(mask.decision(strength, .02, less, .02)["unreal_minimum_coverage_pass"])
        self.assertFalse(mask.decision(strength, .05, more, .02)["maximum_coverage_delta_pass"])
        for original, local in ((math.nextafter(.99, 0), .95), (.99, math.nextafter(.95, 0))):
            # The shared comparator rounds both displayed numbers onto the
            # limits. Its combined pre-rounding status remains authoritative.
            raw_status = "PASS" if original >= mask.SSIM and local >= mask.TILE_SSIM else "FAIL"
            rounded = {"status": raw_status, "ssim": round(original, 6), "min_tile_ssim": round(local, 6)}
            self.assertFalse(mask.decision(rounded, .5, .5, .02)["structure_pass"])

    def test_bounded_png_and_strict_json(self):
        with TemporaryDirectory() as temp:
            candidate = Path(temp) / "image.png"
            # RGB8, Up filter on second row.
            raw = b"\0\x01\x02\x03\x04\x05\x06\x02\xff\xff\xff\x03\x02\x01"
            valid = small_png(raw)
            candidate.write_bytes(valid)
            self.assertEqual(mask.decode_rgb(candidate, [2, 2]), bytes([1, 2, 3, 4, 5, 6, 0, 1, 2, 7, 7, 7]))
            rgba = bytes([0, 12, 13, 14, 255, 15, 16, 17, 255]) * 2
            for payload in (valid[:-13] + bytes([valid[-13] ^ 1]) + valid[-12:], valid + b"trailing",
                            small_png(raw + b"\0"), small_png(raw, tail=zlib.compress(b"")),
                            small_png(raw, interlace=1),
                            small_png(raw, extra=chunk(b"IHDR", b"\0" * 13)),
                            small_png(raw, extra=chunk(b"tRNS", b"\0" * 6)),
                            small_png(rgba[:-1] + b"\xfe", color=6)):
                with self.subTest(length=len(payload)), self.assertRaises(ValueError):
                    candidate.write_bytes(payload)
                    mask.decode_rgb(candidate, [2, 2])
            candidate.write_bytes(valid)
            with self.assertRaisesRegex(ValueError, "unsupported native PNG"):
                mask.decode_rgb(candidate, [16, 16])
            for payload in ('{"a":1,"a":1}', '{"nested":{"a":1e309}}', '{"a":NaN}', '[]'):
                candidate.write_text(payload)
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    mask.strict_json(candidate)

    def test_png_picks_exact_names_and_rejects_links(self):
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            (directory / "CP01").mkdir()
            (directory / "CP01" / "viewport.png").touch()
            self.assertEqual(mask.checked_path(directory, "CP01", "viewport.png").name, "viewport.png")
            (directory / "alias").symlink_to(directory / "CP01", target_is_directory=True)
            os.link(directory / "CP01" / "viewport.png", directory / "CP01" / "black.png")
            for parts in (("cp01", "viewport.png"), ("CP01", "VIEWPORT.png"), ("alias", "viewport.png"),
                          ("CP01", "black.png"), ("CP01", "..", "viewport.png")):
                with self.subTest(parts=parts), self.assertRaises(ValueError):
                    mask.checked_path(directory, *parts)


class MetalResolveTests(unittest.TestCase):
    def test_preregistered_native_resolve_vectors(self):
        colors = [
            (200, (118, 118, 118), (118, 118, 118), (118, 118, 118)),
            (0, (0, 0, 0), (255, 255, 255), (60, 63, 72)),
            (100, (81, 81, 81), (185, 185, 185), (93, 94, 97)),
            (50, (56, 56, 56), (218, 218, 218), (78, 80, 85)),
            (84, (63, 80, 97), (208, 212, 218), (78, 93, 111)),
            (171, (106, 109, 113), (141, 142, 144), (109, 112, 116)),
            (92, (73, 81, 90), (196, 198, 201), (86, 93, 104)),
            (63, (54, 69, 84), (219, 222, 227), (74, 86, 102)),
            (42, (43, 55, 68), (231, 233, 236), (69, 79, 93)),
            (71, (65, 69, 75), (207, 208, 210), (82, 87, 95)),
        ]
        for units, black, white, viewport in colors:
            with self.subTest(units=units):
                pixel, failure = resolve._pixel(black, white, viewport, CLEAR, True)
                self.assertIsNone(failure)
                self.assertLessEqual(pixel[0], units)
                self.assertGreaterEqual(pixel[1], units)
        # One opaque edge can have more than one possible sample composition.
        units, black, white, viewport = colors[2]
        self.assertEqual(resolve._pixel(black, white, viewport, CLEAR, True)[0][:2], (units, 113))
        self.assertIsNotNone(resolve._pixel(black, white, viewport, CLEAR, False)[1])

    def test_signed_dither_and_ambiguous_stationary_foreground(self):
        for b, w, v in ((0, 254, (59, 62, 71)), (1, 255, (61, 64, 73))):
            with self.subTest(b=b):
                sky = {"black": bytes([b]*3), "white": bytes([w]*3),
                       "viewport": bytes(v), "restored": bytes(v)}
                images = color_rows(sky, frames(.18, 0))
                calibration = resolve.measure(images, SIZE, CLEAR, unreal=True, calibrate=True)
                self.assertEqual(calibration["mean_coverage_bounds"], [.5, .5])
                self.assertEqual(calibration["potentially_clipped_pixels"], 128)
                images["black"] = bytes([2]*3)*128 + images["black"][384:]
                with self.assertRaises(mask.PhysicalMismatch):
                    resolve.measure(images, SIZE, CLEAR, unreal=True, calibrate=True)
        bright = {"black": bytes([150]*3), "white": bytes([150]*3),
                  "viewport": bytes([150]*3), "restored": bytes([150]*3)}
        images = color_rows(bright, bright)
        self.assertFalse(resolve.measure(images, SIZE, CLEAR, unreal=True, calibrated=True)["fully_occluded"])
        self.assertEqual(resolve.measure(images, SIZE, CLEAR, unreal=True, calibrated=True)
                         ["mean_coverage_bounds"], [.855, 1])
        with self.assertRaisesRegex(ValueError, "valid CP01"):
            resolve.measure(images, SIZE, CLEAR, unreal=True)

    def test_inconsistent_rgb_and_restore_are_unavailable(self):
        black, white, viewport = bytes([81]*3), bytes([185]*3), bytes([93, 94, 97])
        valid = {"black": black*256, "white": white*256, "viewport": viewport*256,
                 "restored": viewport*256}
        bad_viewport = bytes([97, 90, 105])*256
        for changes, key in (({"white": black*256}, "static_controls_viewport_changed"),
                             ({"white": bytes([80]*3)*256}, "white_decreased"),
                             ({"viewport": bad_viewport, "restored": bad_viewport},
                              "no_common_finite_rgb_witness"),
                             ({"restored": viewport*255 + bytes([93, 94, 98])}, "restored_rgb_changed")):
            with self.subTest(key=key), self.assertRaises(mask.PhysicalMismatch) as result:
                resolve.measure({**valid, **changes}, SIZE, CLEAR, unreal=True, calibrated=True)
            self.assertIn(key, result.exception.diagnostics["physical_mismatches"])

    def test_bounds_include_different_per_sample_glass_and_clipped_rgb(self):
        from random import Random
        rand = Random(46)
        clears = ((0, 0, 0), (1, 1, 1), CLEAR)
        for sample in range(750):
            n, n_glass, units = resolve.COUNTS[sample % len(resolve.COUNTS)]
            foreground = tuple(rand.random()*2 for _ in range(3))
            glass = [tuple(rand.random()*1.15 for _ in range(3)) for _ in range(n_glass)]
            dither = rand.uniform(-1, 1)
            colors = []
            for clear in clears:
                samples = [clear]*n + [foreground]*(4-n-n_glass)
                samples += [tuple(a + .58*b for a, b in zip(base, clear, strict=True)) for base in glass]
                averaged = tuple(sum(values)/4 for values in zip(*(resolve.transform(x) for x in samples),
                                                                 strict=True))
                rgb = resolve.inverse(averaged)
                codes = [255*(12.92*x if x <= .0031308 else 1.055*x**(1/2.4)-.055) for x in rgb]
                colors.append(tuple(min(255, max(0, round(min(code, 255)+dither))) for code in codes))
            domains = [resolve._p_domain(resolve.rgb_interval(c), c, clipped=True) for c in colors]
            self.assertIn((n, n_glass, units), resolve._ue_candidates(domains, resolve.luma(CLEAR)))

    def test_coverage_uses_exact_worst_and_best_bounds(self):
        strength = {"status": "PASS", "ssim": .99, "min_tile_ssim": .95}

        def coverage(lo, hi):
            return {"coverage_min_numerator": lo, "coverage_max_numerator": hi, "coverage_denominator": 1000}

        for rust, ue, status in ((coverage(20, 20), coverage(70, 70), "PASS"),
                                 (coverage(20, 20), coverage(70, 71), "UNAVAILABLE"),
                                 (coverage(20, 20), coverage(71, 75), "FAIL"),
                                 (coverage(19, 20), coverage(20, 20), "UNAVAILABLE"),
                                 (coverage(19, 19), coverage(20, 20), "FAIL")):
            with self.subTest(rust=rust, ue=ue):
                self.assertEqual(resolve.decision(strength, rust, ue)["status"], status)
        self.assertEqual(resolve.decision({**strength, "status": "FAIL"}, coverage(1, 1000),
                                          coverage(1, 1000))["status"], "FAIL")


class ProtocolTests(unittest.TestCase):
    def test_flag_is_only_available_for_an_explicit_checkpoint_and_single_use(self):
        common = ["--out", "/tmp/evidence", "--packs", "/tmp/packs"]
        args = ["checkpoint", "--profile", "forward", "--engine", "unreal", "--checkpoint", "CP01"]
        cli = device.parser()
        self.assertTrue(cli.parse_args(common + args + ["--geometry-mask-v2"]).geometry_mask_v2)
        for forged in (args + ["--geometry-mask-v2"] * 2, args + ["--geometry-mask-v2=yes"],
                       args + ["--geometry-mask"], ["replay", "--profile", "forward", "--engine", "rust",
                                                    "--run", "1", "--geometry-mask-v2"]):
            with self.subTest(argv=forged), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(common + forged)

    def test_ue_process_end_of_options_position(self):
        with TemporaryDirectory() as scratch:
            dev = device.Device(UDID, device.now() + timedelta(seconds=90), Path(scratch))
            proc = Mock()
            proc.poll.return_value = None
            with patch.object(device.subprocess, "Popen", return_value=proc) as popen:
                with dev.launch(device.bundle("forward"), ["-BenchCheckpoint=CP01", "-BenchGeometryMaskV2"], 55):
                    pass
            self.assertEqual(popen.call_args.args[0][-4:],
                             [device.bundle("forward"), "--", "-BenchCheckpoint=CP01", "-BenchGeometryMaskV2"])

    def test_geometry_wire_rejects_misordered_unapplied_duplicate_or_forged_frames(self):
        rows = [{"role": role, "file": f"U03_1x_CP01{'' if role == 'viewport' else '_' + role}.png",
                 "sha256": "1" * 64, "width": 16, "height": 16, "frame_index": index + 1,
                 "applied": True, "clear_rgb": list(clear)}
                for index, (role, clear) in enumerate(zip(mask.ROLES, (CLEAR, (0,)*3, (1,)*3, CLEAR), strict=True))]
        record = {"protocol": mask.PROTOCOL, "checkpoint": "CP01", "frames": rows}
        view = {**rows[0], "encoded_frame_index": 1}
        self.assertEqual(mask.frame_rows(record, "rust", "CP01", SIZE, CLEAR, viewport=view), rows)
        alterations = [{"frame_index": 1}, {"frame_index": 2.0}, {"frame_index": True}, {"width": 16.0},
                       {"file": "a/U03_1x_CP01_black.png"}, {"file": "U03_1x_CP02_black.png"},
                       {"sha256": "F" * 64}, {"applied": 1}, {"clear_rgb": [-1, 0, 0]},
                       {"clear_rgb": [0, 0, float("inf")]}, {"role": "white"}]
        for change in alterations:
            broken = deepcopy(record)
            broken["frames"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                mask.frame_rows(broken, "rust", "CP01", SIZE, CLEAR, viewport=view)
        with self.assertRaisesRegex(ValueError, "differs from checkpoint row"):
            mask.frame_rows(record, "rust", "CP01", SIZE, CLEAR, viewport={**view, "encoded_frame_index": 2})
        with self.assertRaisesRegex(ValueError, "invalid viewport frame"):
            mask.frame_rows(record, "rust", "CP01", SIZE, CLEAR, previous=1, viewport=view)
        with self.assertRaisesRegex(ValueError, "missing geometry-v2"):
            mask.frame_rows({**record, "protocol": "geometry-v1"}, "rust", "CP01", SIZE, CLEAR)

    def test_exclusive_utc_window(self):
        start = device.utc("2026-12-20T01:00:00Z")
        end = device.utc("2026-12-20T01:45:00Z")
        record = {"started_utc": start.isoformat(), "finished_utc": (end - timedelta(microseconds=1)).isoformat()}
        device.require_capture_window(record, start, end)
        for changes in ({"finished_utc": end.isoformat()}, {"started_utc": "2026-12-20T00:59:59Z"},
                        {"started_utc": "2026-12-20T02:00:00+01:00"}, {"finished_utc": start.isoformat(),
                                                                      "started_utc": "2026-12-20T01:00:01Z"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                device.require_capture_window({**record, **changes}, start, end)


class OfflineGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.packs = Path(scratch.name).resolve() / "packs"
        generate_variant(cls.packs, "u03_ios4_v1")
        cls.pack = device.pack_data(cls.packs)
        mask.require_workload(cls.pack, "forward")

    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name).resolve()
        self.args = ["--packs", str(self.packs), "--out", str(self.out),
                     "--density", "1x", "--fps", "60", "gate-v2", "--profile", "forward", "--checkpoint", "all"]
        for target, value in (("ALIGNED_SIZE", SIZE), ("SIZE", [14, 14])):
            patcher = patch.object(device, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(device, "render_size", return_value=SIZE)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.started = device.utc("2026-12-20T01:00:00Z")
        self.deadline = self.started + timedelta(minutes=45)
        self.captured = self.started + timedelta(seconds=3)
        self.finished = self.captured + timedelta(seconds=1)
        self.binding = device.capture_binding(self.pack)
        self.session = self.out / "device-session.json"
        device.write_json(self.session, {**self.binding, "device_udid": UDID,
                                        "started_utc": self.started.isoformat(), "deadline_utc": self.deadline.isoformat()})
        self.make_suite()

    def install(self, target):
        directory = self.out / "installs" / target
        directory.mkdir(parents=True)
        app = self.out / f"{target}.app"
        code = app / "_CodeSignature" / "CodeResources"
        code.parent.mkdir(parents=True)
        exe = app / "Bench"
        build = self.out / f"{target}.build"
        for path in (exe, build, code):
            path.write_bytes(f"{target} {path.name}".encode())
        bundle_id = device.bundle(target)
        (app / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": bundle_id,
                                                        "CFBundleExecutable": "Bench",
                                                        "CFBundleSupportedPlatforms": ["iPhoneOS"]}))
        record = {**self.binding, "target": target, "bundle_id": bundle_id, "app": str(app),
                  "executable_sha256": device.file_hash(exe), "build_receipt": str(build),
                  "build_receipt_sha256": device.file_hash(build), "codesign_resources_sha256": device.file_hash(code),
                  "ue_packaged_run": RUN if target != "rust" else None}
        for filename in ("preflight.json", "installed.json"):
            device.write_json(directory / filename, record)
        raw = directory / "001-install.json"
        argv = device.BASE + ["install", "app", str(app), "--device", UDID,
                              "--timeout", "179", "--json-output", str(raw)]
        device.write_json(directory / "001-install.command.json",
                          {"argv": argv, "started_utc": self.started.isoformat()})
        device.write_json(raw, {"info": {"outcome": "success", "commandType": "devicectl.device.install.app",
                                         "arguments": argv[1:]},
                                "result": {"installedApplications": [{"bundleID": bundle_id}]}})
        return record, device.file_hash(directory / "installed.json")

    def rust_observation(self, manifest, pose):
        lower, upper = device.camera_light_bounds(manifest, pose, SIZE)
        return {"drawable_px": SIZE, "msaa_samples_engine_reported": 4, "requested_fps": 60,
                "configured_features": sorted(manifest["unreal_ios"]["required_features"]),
                "registered_local_lights": 4, "selected_local_lights": upper, "local_light_selection_cap": 16,
                "local_lights_engine_reported": upper, "reachable_local_lights_min": lower,
                "reachable_local_lights_max": upper, "drawable_metal_pixel_format_raw": 81,
                "tone_mapping_engine_reported": False, "registered_nodes": len(manifest["nodes"]),
                "manifest_instance_group_entries": sum(row["count"] for row in manifest["instances"]),
                "pixel_protocol": device.PIXEL_PROTOCOL, "physical_or_simulated_panel_px": device.SIZE,
                "drawable_minus_panel_px": [2, 2],
                "viewport_presentation_policy": "centered_unscaled_drawable_full_readback"}

    def make_suite(self):
        manifest = self.pack[1]
        installed = {engine: self.install(target) for engine, target in (("rust", "rust"), ("unreal", "forward"))}
        report = {**valid_rust(RUST_RUN), **self.binding, "checkpoints": []}
        report["initial_render_profile"] = self.rust_observation(manifest, manifest["camera_path"]["keyframes"][0])
        report["observed_render_profile"] = self.rust_observation(manifest, manifest["checkpoints"][-1])
        receipts = []
        rust_path = self.out / "captures-v2/forward/rust/CP01/report.json"
        for index, pose in enumerate(manifest["checkpoints"], 1):
            cp = pose["id"]
            for engine, (build, install_sha) in installed.items():
                cp_parts, report_parts = device.v2_paths(self.out, engine, cp)
                directory = self.out.joinpath(*cp_parts)
                directory.mkdir(parents=True)
                buffers = color_rows(frames(0, 1), frames(.06 + .01 * index, 0))
                rows = []
                for phase, (role, clear) in enumerate(zip(mask.ROLES, (CLEAR, (0,)*3, (1,)*3, CLEAR), strict=True), 1):
                    local = directory / f"{role}.png"
                    rgba = b"".join(buffers[role][i:i+3] + b"\xff" for i in range(0, len(buffers[role]), 3))
                    device.image_compare.encode_png_rgba(local, *SIZE, rgba)
                    filename = local.name
                    if engine == "rust":
                        suffix = "" if role == "viewport" else f"_{role}"
                        filename = f"U03_1x_{cp}{suffix}.png"
                    rows.append({"role": role, "file": filename, "width": SIZE[0], "height": SIZE[1],
                                 "sha256": device.file_hash(local), "frame_index": index * 4 + phase,
                                 "clear_rgb": list(clear), "applied": True})
                geometry = {"protocol": mask.PROTOCOL, "checkpoint": cp, "frames": rows}
                report_path = self.out.joinpath(*report_parts)
                remote = RUST_RUN if engine == "rust" else f"{index:032x}"
                if engine == "rust":
                    first = rows[0]
                    report["checkpoints"].append({**first, "id": cp, "metal_pixel_format_raw": 81,
                                                  "encoded_frame_index": first["frame_index"],
                                                  "observed_render_profile": self.rust_observation(manifest, pose),
                                                  "geometry_mask": geometry})
                else:
                    for row in rows:
                        row["view_family_post_processing"] = True
                    geometry.update(output_frame_index=0, rhi_supports_float_rgba_render_target=True,
                                    rhi_supports_shader_framebuffer_fetch=True, metal_mobile_shader_platform=True)
                    document = valid_ue()
                    document.update(checkpoint=cp, session=remote, geometry_mask=geometry, scene_view_aa=3,
                                    viewport_width_px=SIZE[0], viewport_height_px=SIZE[1],
                                    scene_view_unscaled_width_px=SIZE[0], scene_view_unscaled_height_px=SIZE[1],
                                    ios_native_screen_width_px=device.SIZE[0], ios_native_screen_height_px=device.SIZE[1],
                                    mobile_content_scale_factor_cvar=0, ios_cached_content_scale_request=0,
                                    checkpoint_capture_width_px=SIZE[0], checkpoint_capture_height_px=SIZE[1],
                                    tonemapper_gamma_cvar=-1, lut_tonemapping_method_cvar=0, lut_sdr_eotf_cvar=0,
                                    pre_exposure_override_cvar=1, hdr_output_cvar=0, requested_frame_pace=60,
                                    vsync_cvar=1, screenshot_delegate_cvar=1, scene_component_nodes=8,
                                    source_instances=84, aligned_background_draw_submitted=True,
                                    checkpoint_capture_requested=True, checkpoint_capture_callback_received=True,
                                    requested_frame_pace_supported=True, requested_frame_pace_set=True)
                    device.write_json(report_path, document)
                offset = timedelta(seconds=2 * (index - 1))
                record = {**self.binding, "engine": engine, "profile": "forward", "mode": "checkpoints",
                          "checkpoint": cp, "session": remote, "coverage_protocol": mask.PROTOCOL,
                          "install_sha256": install_sha, "comparative_timing": mask.TIMING,
                          "started_utc": (self.captured + offset).isoformat(),
                          "finished_utc": (self.finished + offset).isoformat(), "report": str(report_path),
                          "png_sha256": rows[0]["sha256"], "session_sha256": device.file_hash(self.session),
                          "frames_sha256": {row["role"]: row["sha256"] for row in rows},
                          **{key: build[key] for key in BUILD}}
                receipts.append((directory, report_path, record))
        device.write_json(rust_path, report)
        for directory, path, record in receipts:
            device.write_json(directory / "capture.json", {**record, "report_sha256": device.file_hash(path)})

    def invoke(self, expected, extra=()):
        with (patch.object(device, "Device", side_effect=AssertionError("Offline gate constructed a Device")),
              patch.object(device, "pack_data", return_value=self.pack),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr):
            self.assertEqual(device.main(self.args + list(extra)), expected, stderr.getvalue())
        return mask.strict_json(self.out / "gates-v2" / "forward" / "all.json")

    def replace_json(self, path, **changes):
        document = mask.strict_json(path)
        path.unlink()
        device.write_json(path, {**document, **changes})

    def test_complete_offline_gate_pin_and_no_replay_authority(self):
        legacy = self.out / "gates" / "forward" / "all.json"
        legacy.parent.mkdir(parents=True)
        device.write_json(legacy, {"status": "FAIL"})
        legacy_digest = device.file_hash(legacy)
        passed = self.invoke(0)
        self.assertFalse(passed["replay_eligible"])
        self.assertEqual(len(passed["checkpoints"]), 12)
        self.assertEqual(len(passed["evidence_sha256"]), 142)
        self.assertEqual(self.invoke(0, ["--verify-pin"]), passed)
        self.assertEqual(device.file_hash(legacy), legacy_digest)
        with self.assertRaises((OSError, ValueError, KeyError)):
            device.require_replay_gate(self.out, "forward", self.pack, 60)
        (self.out / "captures-v2/forward/unreal/CP12/restored.png").write_bytes(b"tampered")
        self.assertEqual(self.invoke(1, ["--verify-pin"]), passed)
        self.assertEqual(self.invoke(1), passed)
        self.assertEqual(device.file_hash(legacy), legacy_digest)

    def test_ue_missing_branch_evidence_keeps_independent_ssim(self):
        root = self.out / "captures-v2/forward/unreal/CP03"
        report, receipt = root / "session.json", root / "capture.json"
        metadata = mask.strict_json(report)["geometry_mask"]
        metadata["frames"][2]["view_family_post_processing"] = False
        self.replace_json(report, geometry_mask=metadata)
        self.replace_json(receipt, report_sha256=device.file_hash(report))
        result = self.invoke(2)
        checkpoint = result["checkpoints"]["CP03"]
        self.assertEqual(checkpoint["status"], "UNAVAILABLE")
        self.assertEqual(checkpoint["ssim"], 1)
        self.assertTrue(checkpoint["structure_pass"])
        self.assertIn("resolve predicates", checkpoint["coverage"]["unreal"]["reason"])
        self.assertIn("geometry_resolve.py", result["tool_source_sha256"])
        self.assertEqual(result["checkpoints"]["CP04"]["status"], "PASS")

    def test_missing_resolve_evidence_preserves_a_definite_structure_failure(self):
        root = self.out / "captures-v2/forward/unreal/CP03"
        report, receipt = root / "session.json", root / "capture.json"
        metadata = mask.strict_json(report)["geometry_mask"]
        metadata["output_frame_index"] = 1
        self.replace_json(report, geometry_mask=metadata)
        self.replace_json(receipt, report_sha256=device.file_hash(report))
        original_compare = device.image_compare.compare_images

        def compare(reference, candidate, **kwargs):
            if reference.parent.name == "CP03":
                return {"status": "FAIL", "ssim": .988, "min_tile_ssim": .954}
            return original_compare(reference, candidate, **kwargs)

        with patch.object(device.image_compare, "compare_images", side_effect=compare):
            result = self.invoke(2)
        checkpoint = result["checkpoints"]["CP03"]
        self.assertEqual(checkpoint["status"], "FAIL")
        self.assertEqual(checkpoint["checks"], {"structure": "FAIL", "coverage": "UNAVAILABLE"})
        self.assertEqual(checkpoint["ssim"], .988)
        self.assertEqual(checkpoint["failed_checks"], ["structure"])
        self.assertEqual(checkpoint["unavailable_checks"], ["coverage"])

    def test_failed_gate_retains_partial_diagnostics_and_pin(self):
        ue = self.out / "captures-v2/forward/unreal"
        (ue / "CP02" / "white.png").unlink()
        self.replace_json(ue / "CP03" / "capture.json", codesign_resources_sha256="0" * 64)
        self.replace_json(ue / "CP04" / "capture.json", png_sha256="0" * 64)
        self.replace_json(ue / "CP05" / "capture.json", finished_utc=self.deadline.isoformat())
        self.replace_json(ue / "CP06" / "capture.json", session_sha256="0" * 64)
        sha = device.file_hash(ue / "CP01" / "viewport.png")
        duplicate = ue / "CP07" / "viewport.png"
        duplicate.write_bytes((ue / "CP01" / "viewport.png").read_bytes())
        # Update both report and capture claims to exercise cross-checkpoint reuse.
        report = ue / "CP07" / "session.json"
        record = mask.strict_json(report)
        record["geometry_mask"]["frames"][0]["sha256"] = sha
        self.replace_json(report, geometry_mask=record["geometry_mask"])
        receipt = ue / "CP07" / "capture.json"
        digests = mask.strict_json(receipt)["frames_sha256"]
        self.replace_json(receipt, report_sha256=device.file_hash(report), png_sha256=sha,
                          frames_sha256={**digests, "viewport": sha})
        forged = "1".zfill(32)
        report = ue / "CP08" / "session.json"
        self.replace_json(report, session=forged)
        self.replace_json(ue / "CP08" / "capture.json", session=forged, report_sha256=device.file_hash(report))
        result = self.invoke(2)
        self.assertEqual(result["status"], "FAIL")
        for cp in range(2, 9):
            self.assertEqual(result["checkpoints"][f"CP{cp:02d}"]["status"], "UNAVAILABLE")
        self.assertEqual(result["checkpoints"]["CP09"]["status"], "PASS")
        self.assertEqual(self.invoke(2, ["--verify-pin"]), result)


if __name__ == "__main__":
    unittest.main()
