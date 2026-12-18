"""Validate bounded, manually exported Power Profiler evidence without opening a trace."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_TRACE_BYTES = 512 * 1024 * 1024
MAX_PAIRS = 3
MAX_TRACE_MS = 24 * 60 * 60 * 1000
UNIT = "percent_battery_energy_per_hour"
CLOCK = "trace_monotonic_ms"
WINDOW_MS = 60_000
PHASES = ("settled_idle", "camera_replay", "post_replay_idle")
THERMAL_STATES = {"nominal", "fair", "serious", "critical", "unknown"}
POWER_STATES = {"battery_only", "wired", "magsafe", "unknown"}
READY = "READY"


class EvidenceError(ValueError):
    """The supplied records cannot be interpreted under the import contract."""


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _fields(value, names, label):
    _require(isinstance(value, dict), f"{label} must be an object")
    expected = set(names.split())
    missing, extra = expected - value.keys(), value.keys() - expected
    _require(not missing, f"{label} is missing {', '.join(sorted(missing))}")
    _require(not extra, f"{label} has unexpected fields: {', '.join(sorted(extra))}")
    return value


def _text(value, label):
    _require(isinstance(value, str) and 0 < len(value) <= 200 and value.strip() == value
             and all(ch.isprintable() for ch in value), f"{label} must be nonempty text")
    return value


def _number(value, low, high, label, *, integer=False):
    types = (int,) if integer else (int, float)
    _require(type(value) in types and low <= value <= high,
             f"{label} must be {'an integer' if integer else 'a number'} in {low}..{high}")
    return value


def _choice(value, choices, label):
    _require(isinstance(value, str) and value in choices, f"{label} must be one of {', '.join(sorted(choices))}")
    return value


def _sha256(value, label):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
             f"{label} must be a lowercase SHA-256 digest")
    return value


def _utc(value, label):
    _require(isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,3})?Z", value
    ), f"{label} must be an ISO 8601 UTC timestamp with at most millisecond precision")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise EvidenceError(f"{label} is not a valid UTC timestamp") from error


def _states(value, choices, label):
    _require(isinstance(value, list) and 1 <= len(value) <= 100, f"{label} must be a nonempty state list")
    for state in value:
        _choice(state, choices, label)
    return set(value)


def _json_object(items):
    obj = {}
    for key, value in items:
        _require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


@contextmanager
def _regular_file(path: Path, maximum: int):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        _require(stat.S_ISREG(info.st_mode), f"{path.name} must be a regular file")
        _require(info.st_size <= maximum, f"{path.name} exceeds {maximum} bytes")
        yield stream


def _trace_digest(path: Path, synthetic: bool) -> str:
    with _regular_file(path, MAX_TRACE_BYTES) as stream:
        if not synthetic:
            _require(stream.read(4) == b"PK\x03\x04" and zipfile.is_zipfile(stream),
                     f"{path.name} must be a ZIP archive of the source trace")
            stream.seek(0)
        digest = hashlib.sha256()
        total = 0
        while chunk := stream.read(1024 * 1024):
            total += len(chunk)
            _require(total <= MAX_TRACE_BYTES, f"{path.name} exceeds {MAX_TRACE_BYTES} bytes")
            digest.update(chunk)
        _require(total > 0, f"{path.name} is empty")
        return digest.hexdigest()


def _source(value, directory, traces, synthetic):
    source = _fields(value, "kind tool_version trace_file trace_sha256 trace_run captured_at_utc "
                     "exported_at_utc capture_environment clock channel unit track_reference window_reference", "source")
    _choice(source["kind"], {"fixture" if synthetic else "power_profiler"}, "source.kind")
    _choice(source["capture_environment"],
            {"synthetic_fixture" if synthetic else "offline_ios_device"}, "source.capture_environment")
    for key in ("tool_version", "track_reference", "window_reference"):
        _text(source[key], f"source.{key}")
    _choice(source["channel"], {"whole_device"}, "source.channel")
    _choice(source["unit"], {UNIT}, "source.unit")
    _choice(source["clock"], {CLOCK}, "source.clock")
    name = source["trace_file"]
    suffix = ".fixture" if synthetic else ".trace.zip"
    _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,180}", name)
             and name.endswith(suffix), f"source.trace_file must be a sibling {suffix} file")
    declared = _sha256(source["trace_sha256"], "source.trace_sha256")
    _number(source["trace_run"], 1, 10_000, "source.trace_run", integer=True)
    captured = _utc(source["captured_at_utc"], "source.captured_at_utc")
    exported = _utc(source["exported_at_utc"], "source.exported_at_utc")
    if name not in traces:
        traces[name] = _trace_digest(directory / name, synthetic)
    _require(traces[name] == declared, f"SHA-256 mismatch for {name}")
    return captured, exported


def _controls(value):
    controls = _fields(value, "device_id os_version scene scene_sha256 replay_sha256 quality "
                       "brightness_percent refresh_rate_hz low_power_mode posture resolution_px "
                       "background_activity network", "controls")
    for key in ("device_id", "os_version", "scene", "quality", "posture", "background_activity", "network"):
        setting = _text(controls[key], f"controls.{key}")
        _require(setting.casefold() not in {"unknown", "n/a", "not_measured"},
                 f"controls.{key} must be known")
    for key in ("scene_sha256", "replay_sha256"):
        _sha256(controls[key], f"controls.{key}")
    _number(controls["brightness_percent"], 0, 100, "controls.brightness_percent")
    _number(controls["refresh_rate_hz"], 1, 1000, "controls.refresh_rate_hz", integer=True)
    _require(type(controls["low_power_mode"]) is bool, "controls.low_power_mode must be a boolean")
    resolution = controls["resolution_px"]
    _require(isinstance(resolution, list) and len(resolution) == 2, "controls.resolution_px must give width and height")
    for dimension in resolution:
        _number(dimension, 1, 16_384, "controls.resolution_px", integer=True)


def _trial(value):
    trial = _fields(value, "pair_id order side position", "trial")
    _text(trial["pair_id"], "trial.pair_id")
    _choice(trial["order"], {"AB", "BA"}, "trial.order")
    _choice(trial["side"], {"A", "B"}, "trial.side")
    position = _number(trial["position"], 1, 2, "trial.position", integer=True)
    _require(trial["side"] == trial["order"][position - 1], "trial.side disagrees with order and position")


def _window(value, expected_kind, expected_start):
    window = _fields(value, "kind start_ms end_ms samples", "window")
    kind = _choice(window["kind"], {expected_kind}, "window.kind")
    duration = WINDOW_MS * (len(PHASES) if kind == "full" else 1)
    start = _number(window["start_ms"], 0, MAX_TRACE_MS - duration, "window.start_ms", integer=True)
    end = _number(window["end_ms"], duration, MAX_TRACE_MS, "window.end_ms", integer=True)
    _require(end - start == duration and (expected_start is None or start == expected_start),
             "measurement windows must have protocol durations and be contiguous")
    samples = window["samples"]
    _require(isinstance(samples, list) and 1 <= len(samples) <= 10_000,
             "window.samples must contain 1..10000 intervals")
    contributions, missing = [], []
    next_start = start
    for index, value in enumerate(samples):
        needs_reason = isinstance(value, dict) and "rate" in value and value["rate"] is None
        sample = _fields(value, "start_ms end_ms rate" + (" missing_reason" if needs_reason else ""), "sample")
        sample_start = _number(sample["start_ms"], start, end - 1, "sample.start_ms", integer=True)
        sample_end = _number(sample["end_ms"], sample_start + 1, end, "sample.end_ms", integer=True)
        _require(sample_start == next_start, "samples must cover each window without gaps or overlaps")
        next_start = sample_end
        if needs_reason:
            missing.append({"sample_index": index, "reason": _text(sample["missing_reason"], "sample.missing_reason")})
        else:
            rate = _number(sample["rate"], 0, 1_000_000, "sample.rate")
            contributions.append(rate * (sample_end - sample_start) / 3_600_000)
    _require(next_start == end, "samples must cover the end of each window")
    return {
        "kind": kind, "start_ms": start, "end_ms": end,
        "battery_energy_percent": None if missing else math.fsum(contributions),
        "status": "NOT_MEASURED" if missing else READY, "missing_samples": missing,
    }


def _run(value, directory, traces, synthetic):
    run = _fields(value, "run_id engine build_sha256 trial controls source power_states thermal_states windows", "run")
    _text(run["run_id"], "run.run_id")
    _choice(run["engine"], {"rust", "unity"}, "run.engine")
    _sha256(run["build_sha256"], "run.build_sha256")
    _trial(run["trial"])
    _controls(run["controls"])
    captured, exported = _source(run["source"], directory, traces, synthetic)
    power = _states(run["power_states"], POWER_STATES, "run.power_states")
    thermal = _states(run["thermal_states"], THERMAL_STATES, "run.thermal_states")
    raw_windows = run["windows"]
    _require(isinstance(raw_windows, list) and len(raw_windows) in {1, len(PHASES)},
             "run.windows must give either all three protocol phases or the full window")
    phases = ("full",) if len(raw_windows) == 1 else PHASES
    windows = []
    for value, phase in zip(raw_windows, phases):
        windows.append(_window(value, phase, windows[-1]["end_ms"] if windows else None))
    start = captured + timedelta(milliseconds=windows[0]["start_ms"])
    end = captured + timedelta(milliseconds=windows[-1]["end_ms"])
    _require(exported >= end, "source export predates the end of the measurement")
    ineligible, unknown = [], []
    if power & {"wired", "magsafe"}:
        ineligible.append("charging was observed during the measurement")
    if len(thermal - {"unknown"}) > 1:
        ineligible.append("thermal state changed during the measurement")
    if "unknown" in power:
        unknown.append("battery supply was unknown")
    if "unknown" in thermal:
        unknown.append("thermal state was unknown")
    if ineligible or unknown:
        for window in windows:
            window["battery_energy_percent"] = None
            window["status"] = "INELIGIBLE" if ineligible else "NOT_MEASURED"
    missing = any(window["status"] == "NOT_MEASURED" for window in windows)
    if any(window["missing_samples"] for window in windows):
        unknown.append("at least one whole-device interval had no measurement")
    status = "INELIGIBLE" if ineligible else "NOT_MEASURED" if missing else READY
    return {
        **run, "windows": windows, "status": status, "reasons": ineligible + unknown,
        "battery_energy_percent": math.fsum(window["battery_energy_percent"] for window in windows)
        if status == READY else None,
    }, start, end


def _pairs(runs):
    first = runs[0]
    identity = (first["engine"], first["controls"], first["source"]["tool_version"])
    window_kinds = [window["kind"] for window in first["windows"]]
    _require(all((run["engine"], run["controls"], run["source"]["tool_version"]) == identity for run in runs),
             "all paired runs must have the same engine, device, workload, controls and source tool version")
    _require(all([window["kind"] for window in run["windows"]] == window_kinds for run in runs),
             "all paired runs must use the same window layout")
    starting_states = {run["thermal_states"][0] for run in runs} - {"unknown"}
    _require(len(starting_states) <= 1, "paired runs have different starting thermal states")
    pairs, ids, builds = [], set(), {}
    previous_order = None
    for early, late in zip(runs[::2], runs[1::2]):
        trial, other = early["trial"], late["trial"]
        pair_id, order = trial["pair_id"], trial["order"]
        _require(pair_id not in ids and other["pair_id"] == pair_id
                 and other["order"] == order and (trial["position"], other["position"]) == (1, 2),
                 "each consecutive capture pair needs one A and one B with matching pair_id and recorded order")
        _require(order != previous_order, "pair order must alternate AB and BA")
        ids.add(pair_id)
        previous_order = order
        a, b = (early, late) if order == "AB" else (late, early)
        for side, run in (("A", a), ("B", b)):
            _require(builds.setdefault(side, run["build_sha256"]) == run["build_sha256"],
                     "build identity must stay fixed for each side")
        _require(builds["A"] != builds["B"], "A and B must identify distinct builds")
        statuses = {a["status"], b["status"]}
        status = "INELIGIBLE" if "INELIGIBLE" in statuses else "NOT_MEASURED" if "NOT_MEASURED" in statuses else READY
        comparable = status == READY
        pairs.append({
            "pair_id": pair_id, "order": order, "a_run_id": a["run_id"], "b_run_id": b["run_id"],
            "status": status,
            "delta_b_minus_a_battery_energy_percentage_points":
                b["battery_energy_percent"] - a["battery_energy_percent"] if comparable else None,
            "window_deltas_b_minus_a_battery_energy_percentage_points": {
                aw["kind"]: bw["battery_energy_percent"] - aw["battery_energy_percent"] if comparable else None
                for aw, bw in zip(a["windows"], b["windows"])
            },
        })
    return pairs


def import_power_profiler(path: Path, *, allow_synthetic: bool = False) -> dict:
    """Return provenance plus paired percentage-point differences for eligible inputs."""
    try:
        with _regular_file(path, MAX_MANIFEST_BYTES) as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        _require(len(raw) <= MAX_MANIFEST_BYTES, f"manifest exceeds {MAX_MANIFEST_BYTES} bytes")
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object)
        _fields(document, "schema_version evidence_kind runs", "manifest")
        _number(document["schema_version"], SCHEMA_VERSION, SCHEMA_VERSION, "schema_version", integer=True)
        evidence_kind = _choice(document["evidence_kind"], {"manual_power_profiler", "synthetic"}, "evidence_kind")
        synthetic = evidence_kind == "synthetic"
        _require(not synthetic or allow_synthetic, "synthetic evidence requires --allow-synthetic")
        entries = document["runs"]
        _require(isinstance(entries, list) and 2 <= len(entries) <= 2 * MAX_PAIRS and len(entries) % 2 == 0,
                 "manifest requires 1..3 complete pairs")
        traces = {}
        parsed = [_run(entry, path.parent, traces, synthetic) for entry in entries]
        parsed.sort(key=lambda entry: entry[1])
        runs = [run for run, _, _ in parsed]
        _require(len({run["run_id"] for run in runs}) == len(runs), "run IDs must be unique")
        _require(len({(run["source"]["trace_sha256"], run["source"]["trace_run"]) for run in runs}) == len(runs),
                 "a source trace run cannot be imported twice")
        _require(all(earlier[2] <= later[1] for earlier, later in zip(parsed, parsed[1:])),
                 "measurement windows from different runs overlap")
        pairs = _pairs(runs)
    except EvidenceError:
        raise
    except (OSError, ValueError, OverflowError, RecursionError) as error:
        raise EvidenceError(f"cannot read evidence: {error}") from error
    statuses = {pair["status"] for pair in pairs}
    if "INELIGIBLE" in statuses:
        status = "INELIGIBLE"
    elif "NOT_MEASURED" in statuses:
        status = "NOT_MEASURED"
    else:
        status = "SYNTHETIC" if synthetic else "IMPORTED"
    return {
        "schema_version": SCHEMA_VERSION, "status": status, "evidence_kind": evidence_kind,
        "provenance": "synthetic_fixture" if synthetic else "operator_declared_capture",
        "manifest_sha256": hashlib.sha256(raw).hexdigest(), "measurement_unit": "percent_battery_energy",
        "runs": runs, "pairs": pairs,
    }
