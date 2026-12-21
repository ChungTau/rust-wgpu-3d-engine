"""Archive one targeted Instruments recording and corroborate its fixed replay window offline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import plistlib
import struct
import shlex
import stat
import sys
import zipfile

import footprint
import geometry_mask
import trace_diagnostic as diagnostic


SCHEMA = "w3d-unreal-ios/replay-trace/2"
SYNTHETIC = "synthetic"
DEVICE = "device"
SHA256 = re.compile(r"[0-9a-f]{64}")
NS = 10**9
CHUNK_BYTES = 1024**2
TEMPLATE = "Metal System Trace"
RUN_NS = 30_000_000_000
TOLERANCE_NS = 50_000_000
MAX_TRACE_BYTES = 2 * 1024**3
MAX_TRACE_FILES = 4096
MAX_JSON_BYTES = 4 * 1024**2
TABLES = (diagnostic.SIGNPOST, diagnostic.GPU, diagnostic.DISPLAY, diagnostic.SWAP)
SIGNPOSTS = {
    "rust": ("com.wgpu3d.bench.unreal.rust", "W3D Replay Measure"),
    "unreal": ("org.wgpu3d.mobilebench", "render_measurement"),
}
ORDER = ((1, "unreal"), (1, "rust"), (2, "rust"), (2, "unreal"), (3, "unreal"), (3, "rust"))
BUNDLES = {"rust": "com.wgpu3d.bench.unreal.rust", "unreal": "org.wgpu3d.mobilebench.forward.fps60"}
# Fixed app identities from rust/project.yml and the UE iOS Shipping build configuration.
DEVICE_PROCESS_NAMES = {
    "rust": ("W3DUnrealRustBench", "W3D Unreal Comparison"),
    "unreal": ("UnrealMobileBench-IOS-Shipping", "Unreal Mobile Bench"),
}
require = diagnostic.require


def checked_file(path, limit):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
            f"Expected bounded regular file {path.name}")
    return info.st_size


def stream_digest(stream, check):
    hasher = sha256()
    while block := stream.read(CHUNK_BYTES):
        check()
        hasher.update(block)
    check()
    return hasher.hexdigest()


def digest(path, limit=MAX_JSON_BYTES, check=lambda: None):
    checked_file(path, limit)
    with path.open("rb") as stream:
        return stream_digest(stream, check)


def read_json(path):
    checked_file(path, MAX_JSON_BYTES)
    return geometry_mask.strict_json(path)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def inventory(raw, check=lambda: None):
    require(raw.is_dir() and not raw.is_symlink(), "Missing regular trace directory")
    files = {}
    total = 0
    pending = [raw]
    entries = 0
    while pending:
        for path in pending.pop().iterdir():
            check()
            entries += 1
            require(entries <= MAX_TRACE_FILES, "Trace exceeds its entry limit")
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
                continue
            require(stat.S_ISREG(info.st_mode), "Trace contains a symlink or special file")
            relative = path.relative_to(raw).as_posix()
            require(not any(character in relative for character in ("\\", "\n", "\r")),
                    "Trace contains an unsupported path")
            total += info.st_size
            require(total <= MAX_TRACE_BYTES, "Trace exceeds its byte limit")
            files[relative] = {"bytes": info.st_size, "sha256": digest(path, MAX_TRACE_BYTES, check)}
    require(bool(files), "Trace directory is empty")
    return dict(sorted(files.items()))


def verify_zip(path, expected, check=lambda: None):
    checked_file(path, MAX_TRACE_BYTES + 2 * 1024**2)
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()
        require(len(info) == len(expected) and {item.filename for item in info} == set(expected),
                "Trace ZIP contains unexpected, missing or duplicate entries")
        for item in info:
            entry = expected[item.filename]
            require(item.compress_type == zipfile.ZIP_STORED and item.file_size == entry["bytes"]
                    and stat.S_ISREG(item.external_attr >> 16),
                    "Trace ZIP entry has an unexpected type or size")
            with archive.open(item) as stream:
                require(stream_digest(stream, check) == entry["sha256"],
                        "Trace ZIP entry hash differs")


def export_commands(directory):
    raw = directory / "recording.trace"
    exports = directory / "xml"
    base = ["xcrun", "xctrace", "export", "--input", str(raw)]
    commands = [base + ["--toc", "--output", str(exports / "toc.xml")]]
    for table in TABLES:
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{table}"]'
        commands.append(base + ["--xpath", xpath, "--output", str(exports / f"{table}.xml")])
    return commands


def archive_exports(directory, invoke, check, *, origin=DEVICE):
    raw = directory / "recording.trace"
    before = inventory(raw, check)
    raw_origin(before, origin)
    analysis = sources()
    archive_path = directory / "recording.trace.zip"
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_STORED) as archive:
        for relative in before:
            check()
            entry = zipfile.ZipInfo.from_file(raw / relative, relative)
            require(entry.file_size == before[relative]["bytes"], "Raw trace changed during ZIP creation")
            with (raw / relative).open("rb") as src, archive.open(entry, "w") as dst:
                left = entry.file_size
                while left:
                    check()
                    block = src.read(min(CHUNK_BYTES, left))
                    require(block, "Raw trace shrank during ZIP creation")
                    dst.write(block)
                    left -= len(block)
                require(not src.read(1), "Raw trace grew during ZIP creation")

    exports = directory / "xml"
    exports.mkdir()
    commands = export_commands(directory)
    for argv in commands:
        check()
        invoke(argv)
        check()
    verify_zip(archive_path, before, check)
    require(before == inventory(raw, check), "Raw trace changed during archive or export")
    require(sources() == analysis, "Trace analysis code changed during export")
    binding = {
        "schema": SCHEMA, "data_origin": origin,
        "source": "controlled_single_trace_export",
        "files": before,
        "archive_sha256": digest(archive_path, MAX_TRACE_BYTES + 2 * 1024**2, check),
        "xml_sha256": xml_hashes(exports, check),
        "export_argv": commands,
        "analysis_sha256": analysis,
    }
    write_json(directory / "export.json", binding)
    return binding


def xml_hashes(exports, check=lambda: None):
    require(exports.is_dir() and not exports.is_symlink(), "Missing safe XML directory")
    return {table: digest(exports / f"{table}.xml", diagnostic.MAX_XML_BYTES, check)
            for table in ("toc", *TABLES)}


def sources():
    suite = Path(__file__).resolve().parent
    benchmarks = suite.parent
    unity = benchmarks / "unity-ios"
    paths = [suite / f"{stem}.py" for stem in (
        "trace_bundle", "trace_capture", "trace_session", "trace_diagnostic", "device",
        "footprint", "scenes", "ifc", "evidence", "geometry_mask", "geometry_resolve")]
    paths.extend(unity / "scripts" / relative for relative in (
        "analysis/image_compare.py", "analysis/stats.py", "capture/parse_xctrace.py"))
    paths.extend((unity / "shared" / "generators").glob("*.py"))
    return {path.relative_to(benchmarks.parent).as_posix(): digest(path) for path in sorted(paths)}


def raw_origin(files, origin):
    marked = any("synthetic" in part.lower() for name in files for part in Path(name).parts)
    require((origin == SYNTHETIC and set(files) == {"SYNTHETIC"})
            or (origin == DEVICE and not marked), "Trace raw files do not match the selected data origin")


def timestamp_ns(value):
    """Return UTC nanoseconds and the timestamp's displayed precision."""
    pattern = r"(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:?\d\d)"
    match = re.fullmatch(pattern, value or "")
    require(match is not None, "Trace timestamp requires an explicit timezone")
    second, fraction, offset = match.groups()
    whole = datetime.fromisoformat(second + offset.replace("Z", "+00:00"))
    delta = whole - datetime(1970, 1, 1, tzinfo=timezone.utc)
    fraction = fraction or ""
    return (delta.days * 86400 + delta.seconds) * NS + int(fraction.ljust(9, "0")), 10**(9 - len(fraction))


def toc_timing(root, summary, recording_started, recording_finished, deadline):
    duration, _ = diagnostic.read_toc(root, 1)
    require(50 * NS <= duration <= 52 * NS, "TOC recording duration is outside 50 to 52 seconds")
    start, start_precision = timestamp_ns(diagnostic.only_child(summary, "start-date").text)
    end, end_precision = timestamp_ns(diagnostic.only_child(summary, "end-date").text)
    launch = timestamp_ns(recording_started)[0]
    returned = timestamp_ns(recording_finished)[0]
    cutoff = timestamp_ns(deadline)[0]
    require(start < end and launch - start_precision < start <= returned
            and launch <= end < returned + end_precision
            and abs(end - start - duration) < max(start_precision, end_precision)
            and end < cutoff and start + duration < cutoff
            and launch + duration < returned + end_precision,
            "TOC time disagrees with the recorder call or approved deadline")


def target_evidence(toc, acquisition, origin):
    device_udid, process_names, app_args = (acquisition[key] for key in
                                          ("device_udid", "process_names", "app_args"))
    if origin == DEVICE:
        engine = acquisition.get("engine")
        require(engine in BUNDLES and acquisition.get("bundle_id") == BUNDLES[engine]
                and process_names == list(DEVICE_PROCESS_NAMES[engine]),
                "Trace process names differ from the approved benchmark app")
    checked_file(toc, diagnostic.MAX_XML_BYTES)
    root = diagnostic.read_xml(toc, {}, "toc")
    runs = root.findall("run") if root.tag == "trace-toc" else []
    require(len(runs) == 1 and runs[0].get("number") == "1", "TOC must contain exactly run 1")
    info = diagnostic.only_child(runs[0], "info")
    target = diagnostic.only_child(info, "target")
    device = diagnostic.only_child(target, "device")
    require(device.get("uuid", "").upper() == device_udid and device.get("platform") == "iOS"
            and device.get("model") == "iPhone 18 Pro" and bool(device.get("os-version")),
            "Trace does not identify the approved physical iPhone 18 Pro")
    process = diagnostic.only_child(target, "process")
    require(process.get("type") == "launched" and process.get("name") in process_names
            and shlex.split(process.get("arguments", "")) == app_args,
            "Trace does not identify the targeted benchmark launch and exact arguments")
    summary = diagnostic.only_child(info, "summary")
    template = diagnostic.only_child(summary, "template-name").text
    version = diagnostic.only_child(summary, "instruments-version").text
    require(template == TEMPLATE and version and len(version) <= 120,
            "Trace template or Instruments version is unavailable")
    require(diagnostic.only_child(summary, "time-limit").text == "50 seconds"
            and diagnostic.only_child(summary, "end-reason").text == "Time limit reached",
            "Trace does not show completion of the fixed recording window")
    os_version = device.get("os-version")
    if origin == SYNTHETIC:
        require(version == "synthetic" and os_version == "synthetic-iOS" and process.get("name") == "SyntheticBench",
                "TOC synthetic source markers differ")
    else:
        require(origin == DEVICE and re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+){1,3}(?: \([A-Za-z0-9.]+\))?", version)
                and re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+){1,3}(?: \([A-Za-z0-9.]+\))?", os_version)
                and "synthetic" not in process.get("name", "").lower(), "Invalid physical-device TOC versions or origin")
    toc_timing(root, summary, acquisition["recording_started_utc"], acquisition["recording_finished_utc"],
               acquisition["deadline_utc"])
    pid = diagnostic.raw_integer(process.get("pid"), "trace launch PID", 1, diagnostic.MAX_PID)
    shutdown = process.get("termination-reason") == "exit(0)" and process.get("return-exit-status") == "0"
    return {"pid": pid, "instruments_version": version, "os_version": device.get("os-version"),
            "shutdown": "confirmed_clean_exit" if shutdown else "unknown"}


def corroborate(directory, acquisition, app_report, *, origin=DEVICE, target=None):
    exports = directory / "xml"
    if target is None:
        target = target_evidence(exports / "toc.xml", acquisition, origin)
    pid = app_report.get("process_pid")
    require(pid is None or type(pid) is int and pid == target["pid"],
            "The app-reported PID does not match the trace launch PID")
    signpost = diagnostic.Signpost(*SIGNPOSTS[acquisition["engine"]], acquisition["session"], target["pid"])
    report = diagnostic.diagnose(
        exports / "toc.xml", exports / f"{diagnostic.SIGNPOST}.xml",
        exports / f"{diagnostic.DISPLAY}.xml", exports / f"{diagnostic.GPU}.xml", 1, signpost,
        swap=exports / f"{diagnostic.SWAP}.xml", expected_duration_ns=RUN_NS)
    # Keep shared-track information to display timing and explicitly attributed GPU activity.
    report["gpu_busy"].pop("other_pid_active_rows", None)
    report["gpu_busy"].pop("table_rows", None)
    states = app_report.get("thermal_states")
    thermal = states[0] if (type(states) is list and len(states) == 1 and states[0] in ("nominal", "fair")
                            and app_report.get("thermal_window_observed") is True) else None
    elapsed = acquisition["observed_duration_s"]
    require(type(elapsed) in (int, float) and 30 <= elapsed <= 30.050,
            "App replay time exceeded its fixed boundary allowance")
    window = report["window"]
    if window["status"] == "available" and abs(window["duration_difference_ns"]) > TOLERANCE_NS:
        window.update(status="unavailable", reason="Signpost duration exceeds the 50 ms allowance")
        for track in ("system_display", "direct_to_display", "gpu_busy", "swap_corroboration"):
            report[track] = diagnostic.unavailable("Signpost duration is outside the fixed allowance")
    if window["status"] == "available":
        window["app_callback_duration_ns"] = round(elapsed * 10**9)
        window["trace_minus_app_ns"] = window["duration_ns"] - window["app_callback_duration_ns"]
    system = report["system_display"]
    swap = report["swap_corroboration"]
    if system["status"] == "available" and (
            system["display_name"] != "Built-In Display 1" or system["resolutions_px"] != [[1206, 2622]]):
        for track in ("system_display", "direct_to_display", "swap_corroboration"):
            report[track] = diagnostic.unavailable("Expected continuous coverage of the built-in iPhone panel")
    elif swap["status"] == "available" and swap["display_name"] != "Built-In Display":
        report["swap_corroboration"] = diagnostic.unavailable("Expected the built-in iPhone swap track")
    missing = []
    if window["status"] != "available":
        missing.append("signpost_window")
    for track in ("system_display", "direct_to_display", "gpu_busy", "swap_corroboration"):
        if report[track]["status"] != "available":
            missing.append(track)
    if target["shutdown"] != "confirmed_clean_exit":
        missing.append("shutdown_unknown")
    if pid is None:
        missing.append("independent_app_pid_unavailable")
    if thermal is None:
        missing.append("stable_window_thermal_state_unavailable")
    reports = {field: report[field] for field in
               ("window", "system_display", "direct_to_display", "gpu_busy", "swap_corroboration")}
    return {"schema": SCHEMA, "scope": "single_workload_window", "qualifies": False,
            "engine_claim_eligible": False, "engine": acquisition["engine"], "run": acquisition["run"],
            "data_origin": origin, "template": TEMPLATE,
            "status": ("unavailable" if window["status"] != "available" else
                       "partial" if missing else "corroborated"), "unavailable": missing,
            "attribution": {"launch_pid": target["pid"], "independent_app_pid": pid},
            "shutdown": target["shutdown"], "thermal_state": thermal, "trace": reports,
            "units": {"window": "ns", "target_gpu_busy": "ns", "display_intervals": "ms",
                      "footprint": "bytes"},
            "device_os": target["os_version"], "device_id_sha256": acquisition["anonymous_device_sha256"],
            "instruments_version": target["instruments_version"]}


def verify_export(directory, export, origin, analysis, check):
    from trace_session import own_origin

    own_origin(export, origin)
    require(export["schema"] == SCHEMA and export["source"] == "controlled_single_trace_export"
            and export["analysis_sha256"] == analysis and export["export_argv"] == export_commands(directory),
            "Controlled export command, origin or analysis code binding differs")
    actual = inventory(directory / "recording.trace", check)
    raw_origin(actual, origin)
    archive = directory / "recording.trace.zip"
    require(export["files"] == actual and export["xml_sha256"] == xml_hashes(directory / "xml", check)
            and export["archive_sha256"] == digest(archive, MAX_TRACE_BYTES + 2 * 1024**2, check),
            "Raw trace, archive or XML export changed")
    verify_zip(archive, actual, check)


def app_evidence(context, directory, row, check):
    from trace_session import own_origin

    api = context.api
    engine, session = row["engine"], row["session"]
    name = "report.json" if engine == "rust" else "session.json"
    report = read_json(directory / name)
    own_origin(report, context.origin, legacy=True)
    hashes = {"report_sha256": digest(directory / name, check=check)}
    if engine == "rust":
        api.rust_report(report, "forward", session, context.pack, "replay", 60)
    else:
        api.ue_report(report, "forward", "", session, context.builds[engine], context.pack, 60)
        ticks = directory / "game-ticks.csv"
        hashes["game_ticks_sha256"] = digest(ticks, check=check)
        rows = ticks.read_text(encoding="utf-8").splitlines()
        count = report["game_thread_intervals"]
        require(type(count) is int and 0 < count <= 200_000 and len(rows) == count + 1
                and rows[0] == "game_tick_interval_ms"
                and all(re.fullmatch(r"[0-9]{1,8}\.[0-9]{6}", value) for value in rows[1:]),
                "UE game ticks do not match the raw app report")
    check()
    summary = footprint.summarize(report, engine, 30)
    require(summary["status"] == "AVAILABLE", "Raw app footprint evidence is unavailable")
    return report, hashes, summary


def capture_record(context, directory, row, hashes, summary):
    engine = row["engine"]
    report_name = "report.json" if engine == "rust" else "session.json"
    return {
        "schema": SCHEMA, "engine": engine, "profile": "forward", "mode": "replay", "checkpoint": "",
        "session": row["session"], "data_origin": context.origin, **context.api.capture_binding(context.pack, 60),
        **context.proof(engine), **hashes,
        "started_utc": row["started_utc"], "finished_utc": row["collected_utc"],
        "started_monotonic_ns": row["started_monotonic_ns"], "finished_monotonic_ns": row["collected_monotonic_ns"],
        "report": str(directory / report_name), "footprint": summary, "footprint_protocol": footprint.SCHEMA,
        "run": row["run"], "bundle_id": BUNDLES[engine], "comparative_timing": "unavailable",
    }


def attempt_record(context, directory, row):
    from trace_capture import record_argv
    from trace_session import TARGETS

    engine = row["engine"]
    app_args = (context.api.rust_args("forward", row["session"], "replay", context.pack[0], 60)
                if engine == "rust" else [])
    app_args.extend(footprint.FLAGS[engine])
    udid = context.identity["device_udid"]
    return {
        "schema": SCHEMA, "engine": engine, "run": row["run"], "state": "started",
        "data_origin": context.origin, "bundle_id": context.api.bundle(TARGETS[engine], 60),
        "session": row["session"] if engine == "rust" else None, "template": TEMPLATE,
        "argv": record_argv(udid, directory, engine, app_args), "app_args": app_args, "device_udid": udid,
        "process_names": context.processes[engine], "approval_sha256": context.approval_sha,
        "anonymous_device_sha256": sha256(f"{context.approval_sha}:{udid}".encode()).hexdigest(),
        "started_utc": row["started_utc"], "started_monotonic_ns": row["started_monotonic_ns"],
        "start_by_utc": row["start_by_utc"], "start_by_monotonic_ns": row["start_by_monotonic_ns"],
        "deadline_utc": context.window[1].isoformat(), "boot_id": row["boot_id"],
        "session_deadline_monotonic_ns": row["session_deadline_monotonic_ns"], "analysis_sha256": row["analysis_sha256"],
        **context.api.capture_binding(context.pack, 60), **context.proof(engine),
    }


def assess_slot(context, directory, engine, run, row, export, analysis, previous, check):
    from trace_session import check_timing, device_receipts, own_origin

    own_origin(row, context.origin)
    require(row["schema"] == SCHEMA and type(row["run"]) is int and (row["run"], row["engine"]) == (run, engine)
            and row["state"] == "collected" and "error" not in row and type(row["record_exit_code"]) is int
            and row["record_exit_code"] == 0 and row["analysis_sha256"] == analysis,
            "Trace attempt is incomplete or its evidence schema or analysis source differs")
    check_timing(context, row, previous)
    session = row["session"]
    pattern = r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}" if engine == "rust" else r"[0-9A-Fa-f]{32}"
    require(type(session) is str and re.fullmatch(pattern, session), "Invalid trace app session")
    initial = attempt_record(context, directory, row)
    stored = read_json(directory / "attempt.json")
    require(stored == initial and all(row[key] == value for key, value in initial.items()
                                     if key not in ("state", "session"))
            and row["attempt_sha256"] == digest(directory / "attempt.json"),
            "Initial trace attempt, approved workload or scoped launch differs")
    require(row["export_sha256"] == digest(directory / "export.json"), "Trace export binding differs")
    verify_export(directory, export, context.origin, analysis, check)
    target = target_evidence(directory / "xml" / "toc.xml", row, context.origin)
    require((type(row["launch_pid"]), row["launch_pid"], row["instruments_version"], row["device_os"], row["shutdown"])
            == (int, target["pid"], target["instruments_version"], target["os_version"], target["shutdown"]),
            "Acquisition launch PID, shutdown or recorder environment differs from TOC")
    require(row["device_receipts_sha256"] == device_receipts(context, directory, row, check),
            "Trace device command or success receipt binding differs")
    report, hashes, summary = app_evidence(context, directory, row, check)
    require(all(row[key] == value for key, value in hashes.items()), "Raw app report or UE tick binding differs")
    expected_capture = capture_record(context, directory, row, hashes, summary)
    require(read_json(directory / "capture.json") == expected_capture
            and row["capture_sha256"] == digest(directory / "capture.json")
            and row["observed_duration_s"] == summary["observed_duration_s"], "Replay capture or footprint binding differs")
    result = corroborate(directory, row, report, origin=context.origin, target=target)
    require(row["thermal_state"] == result["thermal_state"], "Acquisition thermal state differs")
    return result


def pair_result(first, second):
    same = (first["thermal_state"], first["device_os"]) == (second["thermal_state"], second["device_os"])
    stable = same and first["thermal_state"] in ("nominal", "fair")
    if not stable and second["status"] == "corroborated":
        second["status"] = "partial"
        second["unavailable"].append("pair_thermal_or_os_mismatch")
    return stable


def diagnostic_binding(directory, row, result):
    result["evidence_sha256"] = {key: row[key] for key in ("report_sha256", "capture_sha256", "export_sha256")}
    result["evidence_sha256"]["acquisition_sha256"] = digest(directory / "acquisition.json")
    return result


def verify_prefix(context, count, *, continuation=False, check=lambda: None, analysis=None):
    from trace_session import slot

    require(0 <= count <= context.maximum * 2, "Trace slots exceed the approved pair count")
    analysis = sources() if analysis is None else analysis
    records, results, exports = [], [], []
    sessions = set(context.checkpoint_sessions)
    for index, (run, engine) in enumerate(ORDER[:count]):
        check()
        directory = slot(context.out, run, engine)
        saved = read_json(directory / "replay-trace.json")
        require(saved.get("schema") == SCHEMA, "Trace diagnostic has incomplete or legacy evidence")
        row = read_json(directory / "acquisition.json")
        export = read_json(directory / "export.json")
        previous = records[-1] if records else None
        result = assess_slot(context, directory, engine, run, row, export, analysis, previous, check)
        session = row["session"].lower()
        require(session not in sessions, "Trace session reused across replay or checkpoint captures")
        require(all(old["files"] != export["files"] and old["archive_sha256"] != export["archive_sha256"]
                    for old in exports), "Raw trace or ZIP was reused across slots")
        require(not records or (row["instruments_version"], row["device_os"])
                == (records[0]["instruments_version"], records[0]["device_os"]),
                "Recorder version or device OS changed between trace slots")
        if index % 2:
            pair_result(results[-1], result)
        require(saved == diagnostic_binding(directory, row, result), "Stored replay diagnostic differs from raw evidence")
        if continuation or index + 1 < count:
            require(result["status"] == "corroborated" and result["shutdown"] == "confirmed_clean_exit",
                    "Stop after an incomplete or uncorroborated trace attempt")
        sessions.add(session)
        records.append(row)
        results.append(result)
        exports.append(export)
    require(sources() == analysis, "Trace analysis code changed during verification")
    return results, records, exports


def _offline_context(session_root, pack_root, rust_app, unreal_app, approval_sha256):
    import device
    from trace_session import load_pack, session

    pack = load_pack(device, pack_root)
    return session(device, session_root, pack, approval_pin=approval_sha256,
                   locations={"rust": rust_app, "unreal": unreal_app})


def _verify_selection(context, attempt, paired_attempt=None):
    from trace_session import slot

    def position(path):
        path = Path(path).absolute()
        for index, (run, engine) in enumerate(ORDER):
            if path == slot(context.out, run, engine):
                return index
        raise ValueError("Trace attempt does not identify a fixed slot in the specified session")

    index = position(attempt)
    if paired_attempt is None:
        return verify_prefix(context, index + 1)[0][-1]
    require(index % 2 == 0 and position(paired_attempt) == index + 1, "Pair order is invalid")
    first, second = verify_prefix(context, index + 2)[0][-2:]
    return {"schema": SCHEMA, "scope": "single_workload_window_pair", "data_origin": context.origin,
            "qualifies": False, "engine_claim_eligible": False,
            "status": "corroborated" if first["status"] == second["status"] == "corroborated" else "partial",
            "environments_match": (first["thermal_state"], first["device_os"])
            == (second["thermal_state"], second["device_os"]) and first["thermal_state"] in ("nominal", "fair"),
            "attempts": [first, second]}


def verify(attempt, *, session_root, pack_root, rust_app, unreal_app, approval_sha256):
    return _verify_selection(_offline_context(session_root, pack_root, rust_app, unreal_app, approval_sha256), attempt)


def verify_pair(first, second, *, session_root, pack_root, rust_app, unreal_app, approval_sha256):
    return _verify_selection(_offline_context(session_root, pack_root, rust_app, unreal_app, approval_sha256), first, second)


def _verify_synthetic_for_tests(context, attempt, paired_attempt=None):
    require(context.origin == SYNTHETIC, "Expected the explicit synthetic test source")
    return _verify_selection(context, attempt, paired_attempt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--session-root", type=Path, required=True)
    parser.add_argument("--pack-root", type=Path, required=True)
    parser.add_argument("--rust-app", type=Path, required=True)
    parser.add_argument("--unreal-app", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("paired_attempt", nargs="?", type=Path)
    args = parser.parse_args(argv)
    roots = vars(args).copy()
    attempt, paired_attempt = roots.pop("attempt"), roots.pop("paired_attempt")
    try:
        result = verify_pair(attempt, paired_attempt, **roots) if paired_attempt else verify(attempt, **roots)
    except (AttributeError, KeyError, IndexError, OSError, OverflowError, TypeError, ValueError, RuntimeError,
            plistlib.InvalidFileException, struct.error, zipfile.BadZipFile) as error:
        category = type(error).__name__
        print(f"Unreal iOS trace bundle unavailable ({category}). The original evidence was retained.", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] == "corroborated" else 1


if __name__ == "__main__":
    raise SystemExit(main())
