"""Opt-in capture for the separately approved IFC Forward 60 benchmark apps."""

from __future__ import annotations

import ctypes
import os
from datetime import timedelta
from pathlib import Path
import plistlib
import struct
import subprocess
import sys
import time
import uuid
from zipfile import BadZipFile

import trace_bundle as bundle
import trace_session as session


require = bundle.require
ORDER = bundle.ORDER
SLOT_S = 180
REST_S = 90
HOST_STOP_S = 5
RECORDER_TIMEOUT_S = 110


def options(args):
    require(args.action == "replay" and args.footprint and args.profile == "forward"
            and args.fps == 60 and args.density == "ifc_v1" and args.start_by,
            "Trace requires replay --footprint, IFC Forward 60 and an explicit --start-by")


def boot_id():
    if sys.platform == "darwin":
        sysctl = ctypes.CDLL(None, use_errno=True).sysctlbyname
        sysctl.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                           ctypes.c_void_p, ctypes.c_size_t)
        value = ctypes.create_string_buffer(64)
        size = ctypes.c_size_t(len(value))
        require(sysctl(b"kern.bootsessionuuid", value, ctypes.byref(size), None, 0) == 0,
                "Host boot identity is unavailable")
        return str(uuid.UUID(value.value.decode("ascii")))
    if sys.platform.startswith("linux"):
        return str(uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    raise ValueError("Host boot identity is unavailable")


class Budget:
    def __init__(self, now, clock, end, start_by):
        self.now, self.clock = now, clock
        self.utc_start, self.mono_start = now(), clock()
        self.session_end = end
        self.end = end
        self.start_by = start_by
        self.monotonic_session_end = self.mono_start + self._ns(end - self.utc_start)
        self.monotonic_end = self.monotonic_session_end
        self.monotonic_start_by = min(self.monotonic_end, self.mono_start + self._ns(start_by - self.utc_start))

    @staticmethod
    def _ns(delta):
        return (delta.days * 86400 + delta.seconds) * bundle.NS + delta.microseconds * 1000

    def align(self, previous):
        self.monotonic_session_end = min(self.monotonic_session_end, previous["session_deadline_monotonic_ns"])
        self.monotonic_end = min(self.monotonic_end, self.monotonic_session_end)
        self.monotonic_start_by = min(self.monotonic_start_by, self.monotonic_end)

    def stamp(self):
        now, mono = self.now(), self.clock()
        require(mono >= self.mono_start
                and abs(self._ns(now - self.utc_start) - (mono - self.mono_start)) <= session.CLOCK_TOLERANCE_NS,
                "Host UTC and monotonic clocks disagreed during the trace")
        return now, mono

    def check(self, minimum=HOST_STOP_S, *, at=None):
        now, monotonic = self.stamp() if at is None else at
        remaining_ns = min(self._ns(self.end - now), self.monotonic_end - monotonic)
        require(remaining_ns >= minimum * bundle.NS, "Trace slot or authorized device deadline reached")
        return remaining_ns

    def reserve(self, seconds):
        self.check(seconds)
        started, mono = self.stamp()
        require(min(self._ns(self.end - started), self.monotonic_end - mono) >= seconds * bundle.NS,
                "Trace reservation exceeds the session deadline")
        self.end = min(self.end, started + timedelta(seconds=SLOT_S))
        self.monotonic_end = min(self.monotonic_end, mono + SLOT_S * bundle.NS)
        return started, mono

    def timeout(self, cap):
        return min(cap, self.check(HOST_STOP_S + 2) // bundle.NS - HOST_STOP_S)

    def check_launch(self, at):
        now, mono = at
        require(now < self.start_by and mono < self.monotonic_start_by, "Trace launch start deadline reached")
        self.check(RECORDER_TIMEOUT_S + HOST_STOP_S, at=at)


def record_argv(udid, directory, engine, app_args):
    return ["xcrun", "xctrace", "record", "--device", udid, "--template", bundle.TEMPLATE,
            "--instrument", "os_signpost", "--time-limit", "50s", "--output", str(directory / "recording.trace"),
            "--launch", "--", bundle.BUNDLES[engine], *app_args]


def _run_capture(api, dev, args, pack, *, origin):
    options(args)
    budget = Budget(api.now, time.monotonic_ns, dev.deadline, dev.start_by)
    boot = boot_id()
    pack = session.load_pack(api, args.packs, pack, check=budget.check)
    context = session.session(api, args.out, pack, active=dev, origin=origin, check=budget.check)
    approval = context.maximum, context.approval_sha
    analysis = bundle.sources()
    engine, run = args.engine, args.run
    directory = session.slot(context.out, run, engine)
    position = ORDER.index((run, engine))
    require(position < context.maximum * 2, "Trace attempt exceeds the authorized pair count")
    for slot_run, slot_engine in ORDER[position:]:
        require(not session.slot(context.out, slot_run, slot_engine).exists(),
                "Trace attempt slot is already consumed or out of order")

    # Called from the explicit device CLI while its nonblocking session lock is held.
    # Every preceding slot is checked before touching the device or reserving a new directory.
    results, records, exports = bundle.verify_prefix(
        context, position, continuation=True, check=budget.check, analysis=analysis)
    previous = records[-1] if records else None
    if previous is not None:
        budget.align(previous)
        now, monotonic = budget.stamp()
        wall_rest = budget._ns(now - api.utc(previous["finished_utc"]))
        mono_rest = monotonic - previous["finished_monotonic_ns"]
        require(boot == previous["boot_id"] and min(wall_rest, mono_rest) >= REST_S * bundle.NS
                and abs(wall_rest - mono_rest) <= session.CLOCK_TOLERANCE_NS,
                "The approved boot or minimum 90-second cooldown does not match")
    nonce = str(uuid.uuid4()) if engine == "rust" else None
    seen_sessions = context.checkpoint_sessions | {row["session"].lower() for row in records}
    require(nonce not in seen_sessions, "Trace launch UUID was already used")

    def recheck():
        require(session.approval(context.out, api, pack, active=dev)[:2] == approval
                and bundle.sources() == analysis, "Trace approval or analysis source changed")
        budget.check()

    recheck()
    started, started_ns = budget.reserve(2 * SLOT_S + REST_S if position % 2 == 0 else SLOT_S)
    budget.check_launch(budget.stamp())
    state = bundle.attempt_record(context, directory, {
        "engine": engine, "run": run, "session": nonce, "started_utc": started.isoformat(),
        "started_monotonic_ns": started_ns, "start_by_utc": dev.start_by.isoformat(),
        "start_by_monotonic_ns": budget.monotonic_start_by, "boot_id": boot,
        "session_deadline_monotonic_ns": budget.monotonic_session_end, "analysis_sha256": analysis,
    })
    directory.mkdir(parents=True, exist_ok=False)
    dev.out, dev.trace_budget = directory, budget
    bundle.write_json(directory / "attempt.json", state)
    state.update(state="failed", shutdown="unknown", launch_pid=None, thermal_state=None)

    def stamp(name):
        utc, monotonic = budget.stamp()
        state[f"{name}_utc"], state[f"{name}_monotonic_ns"] = utc.isoformat(), monotonic
        return utc, monotonic

    app_id = bundle.BUNDLES[engine]
    receipt_path = directory / "replay-trace.json"
    acquisition_path = directory / "acquisition.json"
    try:
        before = dev.sessions(app_id, cap=budget.timeout(15)) if engine == "unreal" else set()
        recheck()
        with (directory / "recorder.log").open("xb") as log:
            recording_start = stamp("recording_started")
            budget.check_launch(recording_start)
            result = subprocess.run(state["argv"], stdout=log, stderr=subprocess.STDOUT,
                                    timeout=RECORDER_TIMEOUT_S)
            recording_end = stamp("recording_finished")
        require(timedelta(0) < recording_end[0] - recording_start[0] <= timedelta(seconds=RECORDER_TIMEOUT_S)
                and 0 < recording_end[1] - recording_start[1] <= RECORDER_TIMEOUT_S * bundle.NS,
                "Trace recorder exceeded its time limit or its clocks were unordered")
        budget.check()
        state["record_exit_code"] = result.returncode
        require(result.returncode == 0, "Targeted xctrace recorder failed")

        def invoke(command):
            with (directory / "export.log").open("ab") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=budget.timeout(20))
            require(result.returncode == 0, "Controlled xctrace export failed")

        export = bundle.archive_exports(directory, invoke, budget.check, origin=origin)
        require(all(prior["archive_sha256"] != export["archive_sha256"] and prior["files"] != export["files"]
                    for prior in exports), "Trace raw bundle was reused between attempts")
        target = bundle.target_evidence(directory / "xml" / "toc.xml", state, origin)
        state.update(shutdown=target["shutdown"], launch_pid=target["pid"],
                     instruments_version=target["instruments_version"], device_os=target["os_version"])
        require(target["shutdown"] == "confirmed_clean_exit", "Benchmark app shutdown is unknown after recording")
        require(not previous or (state["instruments_version"], state["device_os"])
                == (previous["instruments_version"], previous["device_os"]), "Recorder version or device OS changed")
        if engine == "unreal":
            fresh = dev.sessions(app_id, cap=budget.timeout(15)) - before
            require(len(fresh) == 1, "Expected exactly one new scoped UE benchmark session")
            nonce = fresh.pop()
            require(api.UE_ID.fullmatch(nonce) and nonce.lower() not in seen_sessions,
                    "Invalid or reused UE benchmark session")
            remote, names = f"{api.UE_ROOT}/{nonce}", ("session.json", "game-ticks.csv")
        else:
            remote, names = f"Documents/unreal-ios/{nonce}", ("report.json",)
        state["session"] = nonce
        for name in names:
            dev.copy(app_id, f"{remote}/{name}", directory / name, cap=budget.timeout(15))
            budget.check()
        report, hashes, summary = bundle.app_evidence(context, directory, state, budget.check)
        state.update(hashes, observed_duration_s=summary["observed_duration_s"],
                     attempt_sha256=bundle.digest(directory / "attempt.json"),
                     export_sha256=bundle.digest(directory / "export.json"))
        stamp("collected")
        state["device_receipts_sha256"] = session.device_receipts(context, directory, state, budget.check)
        capture = bundle.capture_record(context, directory, state, hashes, summary)
        bundle.write_json(directory / "capture.json", capture)
        state["capture_sha256"] = bundle.digest(directory / "capture.json")
        diagnostic = bundle.corroborate(directory, state, report, origin=origin, target=target)
        state["thermal_state"] = diagnostic["thermal_state"]
        if position % 2:
            bundle.pair_result(results[-1], diagnostic)
        recheck()
        require(bundle.digest(directory / "export.json") == state["export_sha256"]
                and bundle.digest(directory / "attempt.json") == state["attempt_sha256"]
                and all(bundle.digest(directory / name) == state[key] for name, key in
                        zip(names, hashes, strict=True)),
                "Trace originals changed during collection")
        stamp("finished")
        session.check_timing(context, state, previous)
        budget.check()
        state["state"] = "collected"
        bundle.write_json(acquisition_path, state)
        bundle.diagnostic_binding(directory, state, diagnostic)
        budget.check()
        pending = directory / ".replay-trace.pending.json"
        bundle.write_json(pending, diagnostic)
        linked = False
        try:
            try:
                budget.check()
                os.link(pending, receipt_path)
                linked = True
            finally:
                pending.unlink()
            budget.check()
        except (KeyboardInterrupt, OSError, ValueError):
            if linked:
                receipt_path.unlink()
            raise
        require(diagnostic["status"] == "corroborated", "Trace evidence is incomplete")
    except (KeyboardInterrupt, AttributeError, IndexError, KeyError, OSError, TypeError, ValueError,
            OverflowError, subprocess.SubprocessError, BadZipFile, plistlib.InvalidFileException,
            struct.error, RuntimeError) as error:
        if not acquisition_path.exists():
            state.update(state="failed", error=type(error).__name__, finished_utc=api.now().isoformat(),
                         finished_monotonic_ns=time.monotonic_ns())
            bundle.write_json(acquisition_path, state)
        if not receipt_path.exists():
            bundle.write_json(receipt_path, {
                "schema": bundle.SCHEMA, "scope": "single_workload_window", "qualifies": False,
                "engine_claim_eligible": False, "engine": engine, "run": run, "data_origin": origin,
                "status": "unavailable", "shutdown": state["shutdown"], "thermal_state": state["thermal_state"],
                "reason": state.get("error", "Attempt did not complete"),
                "evidence_sha256": {"acquisition_sha256": bundle.digest(acquisition_path)},
            })
        raise
    print(f"Trace replay {run} ({engine}): {diagnostic['status']}")


def run_capture(api, dev, args, pack):
    try:
        _run_capture(api, dev, args, pack, origin=bundle.DEVICE)
    except (KeyboardInterrupt, AttributeError, KeyError, IndexError, OSError, TypeError, ValueError, OverflowError,
            subprocess.SubprocessError, BadZipFile, plistlib.InvalidFileException, struct.error, RuntimeError) as error:
        raise ValueError(f"Trace unavailable ({type(error).__name__}). Review the local receipt before continuing.") from None
