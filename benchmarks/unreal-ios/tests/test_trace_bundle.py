"""Synthetic XML and fake xctrace exports for the controlled trace bundle."""

import html
import plistlib
import shlex
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_trace_diagnostic import (
    TOC_TABLES, display_row, export, gpu_row, label, signpost, swap_row,
)
import device
import evidence
import footprint
import trace_bundle as bundle
import trace_session as session

UDID = "12345678-1234567890ABCDEF"
NONCE = "12345678-1234-1234-1234-123456789abc"
UE_SESSION = "2" * 32
NS = 1_000_000_000
START = datetime(2026, 12, 20, tzinfo=timezone.utc)


def fake_exports(directory, engine, app_args, *, pid=42, report_session=None,
                 signpost_duration=bundle.RUN_NS, reason="exit(0)", swap=True, direct=True, gpu=True,
                 recording_start=START + timedelta(seconds=1), duration="50.1", toc_start=None, toc_end=None,
                 panel="Built-In Display 1", resolution="1206 2622", swap_panel="Built-In Display"):
    app_session = report_session or (NONCE if engine == "rust" else UE_SESSION)
    toc_start = toc_start or recording_start.isoformat()
    toc_end = toc_end or (recording_start + timedelta(seconds=float(duration))).isoformat()
    subsystem, name = bundle.SIGNPOSTS[engine]
    toc = f'''<trace-toc><run number="1"><info><target>
      <device uuid="{UDID}" platform="iOS" model="iPhone 18 Pro" os-version="synthetic-iOS"/>
      <process pid="{pid}" type="launched" name="SyntheticBench" arguments="{html.escape(shlex.join(app_args))}"
        return-exit-status="0" termination-reason="{reason}"/>
      </target><summary><duration>{duration}</duration>
      <start-date>{toc_start}</start-date><end-date>{toc_end}</end-date><template-name>Metal System Trace</template-name>
      <instruments-version>synthetic</instruments-version><time-limit>50 seconds</time-limit>
      <end-reason>Time limit reached</end-reason></summary></info>
      <data>{TOC_TABLES}</data></run></trace-toc>'''
    start = 10 * NS
    process = f"<process><pid>{pid}</pid></process>"
    display = [display_row(t * NS, 5 * NS, 7, t + 1, direct=int(direct), narrative=label(7, t + 1, process),
                           display=panel).replace("1206 2622", resolution)
               for t in range(5, 46, 5)]
    values = {
        "toc": toc,
        bundle.diagnostic.SIGNPOST: export(bundle.diagnostic.SIGNPOST, [
            signpost(start=start, duration=signpost_duration, pid=pid, end_pid=pid, name=name,
                     subsystem=subsystem, message=f"<os-log-metadata><string>{app_session}</string></os-log-metadata>"),
        ]),
        bundle.diagnostic.DISPLAY: export(bundle.diagnostic.DISPLAY, display),
        bundle.diagnostic.GPU: export(bundle.diagnostic.GPU, [
            gpu_row(8 * NS, 20 * NS, pid=process),
            gpu_row(18 * NS, 28 * NS, pid=process),
            gpu_row(21 * NS, 22 * NS, pid="<process><pid>99999</pid></process>"),
        ] if gpu else []),
        bundle.diagnostic.SWAP: export(bundle.diagnostic.SWAP, [
            swap_row(t * NS, 7, swap_panel) for t in range(10, 40, 5)
        ] if swap else []),
    }

    def invoke(argv):
        output = Path(argv[-1])
        if output.parent != directory / "xml" or argv[4] != str(directory / "recording.trace"):
            raise AssertionError("Expected fixed, single-input trace export")
        text = values[output.stem].replace("/run[2]/", "/run[1]/")
        output.write_text(text, encoding="utf-8")

    return invoke


def app_report(engine, session):
    return {
        ("run_id" if engine == "rust" else "session"): session,
        "data_origin": "synthetic", "game_thread_intervals": 1, "process_pid": 42, "thermal_window_observed": True, "thermal_states": ["nominal"],
        "observed_measure_s": 30.01,
        "process_footprint": {
            "schema": footprint.SCHEMA, "source": "task_vm_info.phys_footprint", "unit": "bytes",
            "clock": footprint.CLOCKS[engine], "schedule": "first_tick_per_second",
            "duration_s": 30, "observed_duration_s": 30.01,
            "samples": [{"slot": t, "trigger_elapsed_s": t, "read_start_s": t, "read_end_s": t,
                         "bytes": 20_000 + t, "reason": None} for t in range(30)],
        },
    }


def replace_json(path, value):
    path.unlink()
    bundle.write_json(path, value)


def synthetic_context(root, pack=None):
    pack = pack or (
        {"scene": "U03", "density": "ifc_v1", "manifest_sha256": "a" * 64, "replay_sha256": "b" * 64},
        {"render_config": {"reference_width_px": 1208, "reference_height_px": 2624, "duration_s": 30},
         "unreal_ios": {"pixel_protocol": device.PIXEL_PROTOCOL}},
    )
    api = SimpleNamespace(capture_binding=device.capture_binding, bundle=device.bundle,
                          rust_args=device.rust_args, utc=device.utc, rust_report=Mock(), ue_report=Mock(),
                          BASE=device.BASE, UE_ROOT=device.UE_ROOT, UE_ID=device.UE_ID,
                          file_basenames=device.file_basenames, session_ids=device.session_ids)
    return SimpleNamespace(
        api=api, pack=pack, out=root, maximum=3, approval_sha="a" * 64, identity={"device_udid": UDID},
        window=(START - timedelta(seconds=100), START + timedelta(seconds=2000)),
        checkpoint_end=START - timedelta(seconds=10), install_times={"rust": START - timedelta(seconds=50)},
        processes={key: ["SyntheticBench"] for key in bundle.BUNDLES},
        builds={key: {} for key in bundle.BUNDLES}, checkpoint_sessions=set(), origin=bundle.SYNTHETIC,
        proof=lambda engine: {f"{key}_sha256": "a" * 64 for key in
                              ("installed", "executable", "build_receipt", "device_session", "gate", "info_plist")},
    )


def write_device_receipts(directory, row):
    engine = row["engine"]
    app = bundle.BUNDLES[engine]
    scope = ["--domain-type", "appDataContainer", "--domain-identifier", app]
    count = 0

    def operation(name, args, at, kind, **result):
        nonlocal count
        count += 1
        receipt = directory / f"{count:03d}-{name}.json"
        argv = [*device.BASE, *args, "--device", UDID, "--timeout", "14", "--json-output", str(receipt)]
        bundle.write_json(directory / f"{count:03d}-{name}.command.json", {"argv": argv, "started_utc": at})
        bundle.write_json(receipt, {"info": {"commandType": kind, "arguments": argv[1:], "outcome": "success"},
                                    "result": {"domain": "appDataContainer", "domainIdentifier": app, **result}})

    if engine == "unreal":
        base = ["info", "files", *scope, "--no-recurse"]
        for phase, names in ((row["started_utc"], []),
                             (row["recording_finished_utc"], [{"name": "UnrealMobileBench"}])):
            operation("find-benchmark-folder", [*base, "--subdirectory", "Documents", "--search", "UnrealMobileBench"],
                      phase, "devicectl.device.info.files", files=names)
        operation("list-sessions", [*base, "--subdirectory", device.UE_ROOT], row["recording_finished_utc"],
                  "devicectl.device.info.files", files=[{"name": row["session"]}])
        remote, names = f"{device.UE_ROOT}/{row['session']}", ("session.json", "game-ticks.csv")
    else:
        remote, names = f"Documents/unreal-ios/{row['session']}", ("report.json",)
    for name in names:
        source, destination = f"{remote}/{name}", str(directory / name)
        operation("copy", ["copy", "from", *scope, "--source", source, "--destination", destination],
                  row["recording_finished_utc"], "devicectl.device.copy.from", source=source, destination=destination)


class TraceBundleTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.context = synthetic_context(self.root)

    def attempt(self, index=0, *, changes=None, app_changes=None, assess=True, raw_bytes=None):
        run, engine = bundle.ORDER[index]
        nonce = NONCE if engine == "rust" else UE_SESSION
        directory = session.slot(self.root, run, engine)
        raw = directory / "recording.trace"
        raw.mkdir(parents=True)
        (raw / "SYNTHETIC").write_text(str(index) if raw_bytes is None else raw_bytes)
        begin = START + timedelta(seconds=240 * index)
        row = {"engine": engine, "run": run, "session": nonce, "boot_id": NONCE,
               "analysis_sha256": bundle.sources(), "session_deadline_monotonic_ns": 2100 * NS,
               "start_by_utc": (begin + timedelta(seconds=30)).isoformat(),
               "start_by_monotonic_ns": (130 + index * 240) * NS}
        for key, offset in zip(session.TIMES, (0, 1, 55, 60, 61), strict=True):
            row[f"{key}_utc"] = (begin + timedelta(seconds=offset)).isoformat()
            row[f"{key}_monotonic_ns"] = (100 + index * 240 + offset) * NS
        initial = bundle.attempt_record(self.context, directory, row)
        bundle.write_json(directory / "attempt.json", initial)
        row = {**initial, **row, "state": "collected", "record_exit_code": 0}
        options = {"recording_start": begin + timedelta(seconds=1), **(changes or {})}
        export = bundle.archive_exports(directory, fake_exports(directory, engine, row["app_args"], **options),
                                        lambda: None, origin=bundle.SYNTHETIC)
        name = "report.json" if engine == "rust" else "session.json"
        bundle.write_json(directory / name, {**app_report(engine, nonce), **(app_changes or {})})
        if engine == "unreal":
            (directory / "game-ticks.csv").write_text("game_tick_interval_ms\n16.666667\n")
        report, hashes, summary = bundle.app_evidence(self.context, directory, row, lambda: None)
        bundle.write_json(directory / "capture.json", bundle.capture_record(self.context, directory, row, hashes, summary))
        write_device_receipts(directory, row)
        row.update(hashes, observed_duration_s=summary["observed_duration_s"], launch_pid=42,
                   shutdown="confirmed_clean_exit" if options.get("reason", "exit(0)") == "exit(0)" else "unknown",
                   instruments_version="synthetic", device_os="synthetic-iOS",
                   thermal_state=(app_changes or {}).get("thermal_states", ["nominal"])[0],
                   device_receipts_sha256=session.device_receipts(self.context, directory, row))
        if len((app_changes or {}).get("thermal_states", ["nominal"])) != 1:
            row["thermal_state"] = None
        for name, filename in (("export", "export.json"), ("attempt", "attempt.json"), ("capture", "capture.json")):
            row[f"{name}_sha256"] = bundle.digest(directory / filename)
        bundle.write_json(directory / "acquisition.json", row)
        if assess:
            result = bundle.corroborate(directory, row, report, origin=bundle.SYNTHETIC)
            if index % 2:
                first = bundle.read_json(session.slot(self.root, *bundle.ORDER[index - 1]) / "replay-trace.json")
                bundle.pair_result(first, result)
            bundle.write_json(directory / "replay-trace.json", bundle.diagnostic_binding(directory, row, result))
        return directory, row, export

    def verify(self, *paths):
        return bundle._verify_synthetic_for_tests(self.context, *paths)

    def test_round_trip_pair_remains_synthetic_and_classifies_no_performance(self):
        unreal, _, _ = self.attempt(0)
        rust, _, _ = self.attempt(1)
        with patch("subprocess.run", side_effect=AssertionError("offline verifier spawned")):
            result = self.verify(unreal, rust)
        self.assertEqual(result["status"], "corroborated")
        self.assertEqual(result["data_origin"], "synthetic")
        self.assertFalse(result["qualifies"])
        for row in result["attempts"]:
            self.assertFalse(row["engine_claim_eligible"])
            self.assertEqual(row["data_origin"], "synthetic")
            self.assertEqual(row["trace"]["gpu_busy"]["target_gpu_busy_ns"], 18 * NS)
            self.assertNotIn("other_pid_active_rows", row["trace"]["gpu_busy"])
        with self.assertRaises(ValueError):
            evidence.sample_metrics(result, 30, 60, "synthetic")
        with self.assertRaisesRegex(ValueError, "Pair order"):
            self.verify(rust, unreal)

    def test_raw_and_xml_substitution(self):
        root, _, _ = self.attempt()
        xml = root / "xml" / f"{bundle.diagnostic.GPU}.xml"
        old = xml.read_bytes()
        xml.write_text("<wrong/>")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.verify(root)
        xml.write_bytes(old)
        (root / "recording.trace" / "SYNTHETIC").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.verify(root)

    def test_unknown_shutdown_thermal_swap_and_gpu_remain_unavailable(self):
        root, _, _ = self.attempt(changes={"reason": "unknown", "gpu": False, "swap": False},
                                  app_changes={"thermal_states": ["fair", "nominal"], "process_pid": None})
        result = self.verify(root)
        self.assertEqual(result["shutdown"], "unknown")
        self.assertIsNone(result["thermal_state"])
        self.assertEqual(set(result["unavailable"]), {"shutdown_unknown", "stable_window_thermal_state_unavailable",
                        "gpu_busy", "swap_corroboration", "independent_app_pid_unavailable"})

    def test_pid_rejected(self):
        root, row, _ = self.attempt(app_changes={"process_pid": 99}, assess=False)
        with self.assertRaisesRegex(ValueError, "PID"):
            bundle.corroborate(root, row, bundle.read_json(root / "session.json"), origin=bundle.SYNTHETIC)

    def test_duration_just_outside_bound_suppresses_all_tracks(self):
        root, _, _ = self.attempt(changes={"signpost_duration": bundle.RUN_NS + bundle.TOLERANCE_NS + 1})
        result = self.verify(root)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("signpost_window", result["unavailable"])
        self.assertNotIn("target_gpu_busy_ns", result["trace"]["gpu_busy"])

    def test_wrong_nonce_makes_entire_window_unavailable(self):
        root, _, _ = self.attempt(changes={"report_session": "wrong"})
        self.assertIn("signpost_window", self.verify(root)["unavailable"])

    def test_non_direct_preserves_system_only(self):
        root, _, _ = self.attempt(changes={"direct": False})
        result = self.verify(root)
        self.assertEqual(result["trace"]["system_display"]["status"], "available")
        self.assertIn("direct_to_display", result["unavailable"])

    def test_duplicate_json_and_symlink_rejected(self):
        root, _, _ = self.attempt()
        symlink = root / "recording.trace" / "symlink"
        symlink.symlink_to(root / "capture.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.verify(root)
        symlink.unlink()
        (root / "acquisition.json").write_text('{"engine":"rust","engine":"unreal"}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.verify(root)

    def test_mixed_label_and_raw_synthetic_markers_fail_closed(self):
        root, row, export = self.attempt()
        replace_json(root / "acquisition.json", {**row, "data_origin": "device"})
        with self.assertRaisesRegex(ValueError, "origins"):
            self.verify(root)
        with self.assertRaisesRegex(ValueError, "data origin"):
            bundle.verify_export(root, {**export, "data_origin": "device"}, bundle.DEVICE, bundle.sources(), lambda: None)
        with self.assertRaises(TypeError):
            bundle.verify(root)

    def test_source_binding_and_scoped_command_tampering(self):
        root, row, export = self.attempt()
        original = export["analysis_sha256"]
        with patch.object(bundle, "sources", return_value={**original, "other": "a" * 64}):
            with self.assertRaisesRegex(ValueError, "source"):
                self.verify(root)
        command = root / "001-find-benchmark-folder.command.json"
        saved = bundle.read_json(command)
        saved["argv"][saved["argv"].index("--subdirectory") + 1] = "Library"
        replace_json(command, saved)
        with self.assertRaisesRegex(ValueError, "scope"):
            self.verify(root)

    def test_toc_dates_and_exact_duration_boundaries(self):
        root, row, _ = self.attempt()
        path = root / "xml/toc.xml"
        original = path.read_text()
        for duration, end, start, valid in (
            ("50", "2026-12-20T00:00:51Z", "2026-12-20T00:00:01Z", True),
            ("52", "2026-12-20T01:00:53+01:00", "2026-12-20T01:00:01+01:00", True),
            ("52.000000001", "2026-12-20T00:00:53.000000001Z", "2026-12-20T00:00:01Z", False),
            ("41", "2026-12-20T00:00:42Z", "2026-12-20T00:00:01Z", False),
            ("50", "2000-12-20T00:00:51Z", "2000-12-20T00:00:01Z", False),
            ("50", "2026-12-20T00:00:51", "2026-12-20T00:00:01", False),
        ):
            with self.subTest(duration=duration, end=end):
                changed = re.sub(r"(?<=<duration>).*?(?=</duration>)", duration, original)
                changed = re.sub(r"(?<=<start-date>).*?(?=</start-date>)", start, changed)
                path.write_text(re.sub(r"(?<=<end-date>).*?(?=</end-date>)", end, changed))
                if valid:
                    bundle.target_evidence(path, row, bundle.SYNTHETIC)
                else:
                    with self.assertRaises(ValueError):
                        bundle.target_evidence(path, row, bundle.SYNTHETIC)

    def test_device_toc_accepts_only_the_exact_names_for_its_engine_and_bundle(self):
        root, row, _ = self.attempt()
        path = root / "xml/toc.xml"
        template = path.read_text().replace('os-version="synthetic-iOS"', 'os-version="27.2.1 (24B156)"')
        template = template.replace(">synthetic</instruments-version>", ">27.2 (27B52)</instruments-version>")
        for engine, executable, display in (
            ("unreal", "UnrealMobileBench-IOS-Shipping", "Unreal Mobile Bench"),
            ("rust", "W3DUnrealRustBench", "W3D Unreal Comparison"),
        ):
            candidate = {**row, "engine": engine, "bundle_id": bundle.BUNDLES[engine],
                         "process_names": [executable, display]}
            for name in (executable, display):
                with self.subTest(engine=engine, name=name):
                    path.write_text(template.replace('name="SyntheticBench"', f'name="{name}"'))
                    self.assertEqual(bundle.target_evidence(path, candidate, bundle.DEVICE)["pid"], 42)
            for changes in ({"bundle_id": "example.other"}, {"process_names": [executable, "Mutable Display Name"]}):
                with self.subTest(engine=engine, changes=changes):
                    with self.assertRaisesRegex(ValueError, "names differ"):
                        bundle.target_evidence(path, {**candidate, **changes}, bundle.DEVICE)
            path.write_text(template.replace('name="SyntheticBench"', f'name="{display.lower()}"'))
            with self.assertRaisesRegex(ValueError, "targeted benchmark launch"):
                bundle.target_evidence(path, candidate, bundle.DEVICE)

    def test_panel_and_resolution_and_swap_label_are_independently_pinned(self):
        root, row, _ = self.attempt()
        report = bundle.read_json(root / "session.json")
        for options, missing in [
            ({"panel": "External Display", "swap_panel": "External Display"}, "system_display"),
            ({"resolution": "1920 1080"}, "direct_to_display"),
            ({"swap_panel": "Built-In Display 1"}, "swap_corroboration"),
        ]:
            with self.subTest(options=options):
                invoke = fake_exports(root, "unreal", row["app_args"], **options)
                for command in bundle.export_commands(root):
                    invoke(command)
                result = bundle.corroborate(root, row, report, origin=bundle.SYNTHETIC)
                self.assertEqual(result["status"], "partial")
                self.assertIn(missing, result["unavailable"])

    def test_slot_clock_reversal_and_start_by_expiry(self):
        root, row, _ = self.attempt()
        for changes in ({"recording_finished_utc": "2000-12-20T00:00:00+00:00"},
                        {"start_by_utc": row["recording_started_utc"]},
                        {"finished_monotonic_ns": 0}):
            replace_json(root / "acquisition.json", {**row, **changes})
            with self.assertRaises(ValueError):
                self.verify(root)

    def test_pair_thermal_mismatch_is_partial_and_blocks_continuation(self):
        first, _, _ = self.attempt()
        second, _, _ = self.attempt(1, app_changes={"thermal_states": ["fair"]})
        self.assertEqual(self.verify(first, second)["status"], "partial")
        with self.assertRaisesRegex(ValueError, "uncorroborated"):
            bundle.verify_prefix(self.context, 2, continuation=True)


    def test_reused_raw_files_across_slots_are_rejected(self):
        first, _, _ = self.attempt()
        second, _, _ = self.attempt(1, raw_bytes="0")
        with self.assertRaisesRegex(ValueError, "reused"):
            self.verify(first, second)

    def test_checked_rust_install_revalidates_embedded_pack_and_uses_only_executable(self):
        archive = self.root / "Fixture.xcarchive"
        app = archive / "Products/Applications/Fixture.app"
        signature = app / "_CodeSignature" / "CodeResources"
        signature.parent.mkdir(parents=True)
        signature.write_bytes(b"synthetic resource envelope")
        embedded = app / "embedded.mobileprovision"
        embedded.write_bytes(b"synthetic fixture")
        executable = app / "W3DUnrealRustBench"
        executable.write_bytes(b"synthetic executable")
        app_id = bundle.BUNDLES["rust"]
        info = {"CFBundleIdentifier": app_id, "CFBundleSupportedPlatforms": ["iPhoneOS"],
                "CFBundleExecutable": executable.name, "CFBundleDisplayName": "Mutable Display Name"}
        (app / "Info.plist").write_bytes(plistlib.dumps(info))
        build = archive / "Info.plist"
        build.write_bytes(plistlib.dumps({"ApplicationProperties": {"CFBundleIdentifier": app_id, "Team": "TEST"}}))

        packaged = app / "GeneratedAssets/U03_ifc_v1"
        packaged.mkdir(parents=True)
        payload = packaged / "mesh.mesh.w3dbin"
        payload.write_bytes(b"synthetic mesh")
        manifest = {**self.context.pack[1], "asset_hashes": {"payloads": {payload.name: bundle.digest(payload)}}}
        manifest_path = packaged / "manifest.json"
        bundle.write_json(manifest_path, manifest)
        entry = {**self.context.pack[0], "manifest_sha256": bundle.digest(manifest_path)}
        pack = entry, manifest
        bundle.write_json(packaged.parent / "index.json",
                          {"variant": device.pack_variant(*pack), "scenes": [entry]})
        directory = self.root / "installs/rust"
        directory.mkdir(parents=True)
        install = {
            "app": str(app), "team": "TEST", "target": "rust", "bundle_id": app_id, "ue_packaged_run": None,
            "build_receipt": str(build), "build_receipt_sha256": bundle.digest(build),
            "provision_sha256": bundle.digest(embedded), "executable_sha256": bundle.digest(executable),
            "codesign_resources_sha256": bundle.digest(signature), **device.capture_binding(pack),
        }
        bundle.write_json(directory / "installed.json", install)
        bundle.write_json(directory / "preflight.json", install)
        receipt = directory / "001-install.json"
        argv = [*device.BASE, "install", "app", str(app), "--device", UDID, "--timeout", "30",
                "--json-output", str(receipt)]
        bundle.write_json(directory / "001-install.command.json",
                          {"argv": argv, "started_utc": self.context.window[0].isoformat()})
        bundle.write_json(receipt, {"info": {"outcome": "success", "commandType": "devicectl.device.install.app",
                                           "arguments": argv[1:]},
                                    "result": {"installedApplications": [{"bundleID": app_id}]}})
        pins = {"rust_install_sha256": bundle.digest(directory / "installed.json")}

        def checked(origin=bundle.SYNTHETIC):
            return session.checked_install(device, self.root, pack, "rust", self.context.identity,
                                           self.context.window, pins, app, origin, lambda: None)

        with patch("subprocess.run", side_effect=AssertionError("local workload validation spawned")):
            self.assertEqual(checked()[1], [executable.name])
            info["CFBundleName"] = executable.name
            (app / "Info.plist").write_bytes(plistlib.dumps(info))
            with self.assertRaisesRegex(ValueError, "names differ"):
                checked(bundle.DEVICE)
            info["CFBundleDisplayName"] = "W3D Unreal Comparison"
            (app / "Info.plist").write_bytes(plistlib.dumps(info))
            self.assertEqual(checked(bundle.DEVICE)[1], [executable.name, "W3D Unreal Comparison"])
            original = payload.read_bytes()
            payload.write_bytes(b"changed mesh")
            with self.assertRaisesRegex(ValueError, "embedded payload differs"):
                checked()
            payload.write_bytes(original)
            manifest_path.unlink()
            with self.assertRaises(OSError):
                checked()

    def test_ue_workload_revalidates_run_and_embedded_manifest(self):
        relative = "cookeddata/unrealmobilebench/content/benchinput"
        packaged = self.root / relative
        packaged.mkdir(parents=True)
        run = {"status": "prepared", "profile": "forward"}
        bundle.write_json(packaged / "run.json", run)
        bundle.write_json(packaged / "manifest.json", self.context.pack[1])
        hashes = {f"{relative}/{name}": bundle.digest(packaged / name)
                  for name in ("run.json", "manifest.json")}
        receipt = {"profile": "forward", "packaged_bench_input_sha256": hashes}
        pack = {**self.context.pack[0], "manifest_sha256": hashes[f"{relative}/manifest.json"]}, self.context.pack[1]

        def checked():
            return device.verify_packaged_workload(pack, lambda *parts: session.json_file(self.root, *parts),
                                                   lambda *parts: bundle.digest(session.safe(self.root, *parts)),
                                                   receipt)

        self.assertEqual(checked(), run)
        (packaged / "run.json").write_text('{"status":"prepared","profile":"deferred"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "UE packaged input differs"):
            checked()

    def test_historical_approval_requires_independent_pin_and_original_artifacts(self):
        context = self.context
        window = context.window
        bundle.write_json(self.root / "device-session.json", {
            "device_udid": UDID, "started_utc": window[0].isoformat(), "deadline_utc": window[1].isoformat(),
            **device.capture_binding(context.pack),
        })
        proof = {}
        for key, relative in (
            ("device_session_sha256", "device-session.json"),
            ("gate_seal_sha256", "gates/forward/all.sha256.json"),
            ("rust_install_sha256", "installs/rust/installed.json"),
            ("unreal_install_sha256", "installs/forward/installed.json"),
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                bundle.write_json(path, {})
            proof[key] = bundle.digest(path)
        path = self.root / session.APPROVAL_FILE
        bundle.write_json(path, {
            "schema": session.APPROVAL_SCHEMA, "approval_id": "historical-ifc",
            "device_udid": UDID, "device_model": "iPhone 18 Pro",
            "scope": "ifc_forward_60_targeted_trace_with_shared_track_metadata",
            "bundle_ids": [bundle.BUNDLES["unreal"], bundle.BUNDLES["rust"]],
            "max_pairs": 2, "expires_utc": window[1].isoformat(), **proof,
        })
        pin = bundle.digest(path)
        with patch.object(device, "now", side_effect=AssertionError("historical verifier used live time")):
            self.assertEqual(session.approval(self.root, device, context.pack, approval_pin=pin)[:2], (2, pin))
        with self.assertRaisesRegex(ValueError, "pin differs"):
            session.approval(self.root, device, context.pack, approval_pin="f" * 64)
        (self.root / "installs" / "rust" / "installed.json").unlink()
        with self.assertRaises(OSError):
            session.approval(self.root, device, context.pack, approval_pin=pin)
