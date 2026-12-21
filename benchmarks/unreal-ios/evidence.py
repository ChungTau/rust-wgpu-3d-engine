"""Offline operator-declared physical-device evidence and paired decisions."""

import math
import plistlib
import re
import struct
import sys
import zipfile
from datetime import timedelta
from pathlib import Path
from statistics import median

from scenes import PROFILE, UNITY, digest, json_read, validate

sys.path.insert(0, str(UNITY / "scripts/analysis"))

import energy
import image_compare
import stats

SCHEMA = "w3d-unreal-ios/performance/1"
SAMPLE_SCHEMA = "w3d-unreal-ios/samples/1"
BATTERY_SCHEMA = "w3d-unreal-ios/battery/1"
MIN_PAIRS = 10
MAX_PAIRS = 30
MAX_MISS_RATE = 0.01
MAX_SLOWDOWN = 0.05
SIDES = {"A": "unreal", "B": "rust"}
OPERATOR_METHOD = "ios_instruments_app_present_v1"
SAMPLE_METRICS = ("cpu_ms", "gpu_ms", "present_interval_ms")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected.split()), f"Invalid {label} fields")
    return value


def number(value, low, high, label):
    require(type(value) in (float, int) and low <= value <= high, f"Invalid {label}")
    return value


def positive_integer(value, low, high, label):
    require(type(value) is int and low <= value <= high, f"Invalid {label}")
    return value


class Artifacts:
    def __init__(self, directory):
        self.directory = directory
        self.hashes = {}

    def read(self, record, suffix, maximum=512 * 1024 * 1024):
        keys(record, "file sha256", "artifact")
        name, expected = record["file"], record["sha256"]
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,180}", name)
                and name.endswith(suffix), f"Artifact must be a sibling {suffix} file")
        energy._sha256(expected, name)
        path = self.directory / name
        require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= maximum,
                f"Missing or invalid artifact {name}")
        if path not in self.hashes:
            self.hashes[path] = digest(path)
        require(self.hashes[path] == expected, f"SHA-256 mismatch for {name}")
        return path, expected


def valid_ipa(path):
    with zipfile.ZipFile(path) as app:
        names = app.namelist()
        entries = [name for name in names if re.fullmatch(r"Payload/[^/]+\.app/Info\.plist", name)]
        require(len(entries) == 1, f"{path.name}: expected one .app bundle in IPA")
        require(app.getinfo(entries[0]).file_size <= 1024 * 1024, f"{path.name}: oversized Info.plist")
        info = plistlib.loads(app.read(entries[0]))
        executable = info.get("CFBundleExecutable")
        name = str(Path(entries[0]).parent / executable) if isinstance(executable, str) else ""
        require(isinstance(executable, str) and "/" not in executable and name in names
                and app.getinfo(name).file_size > 0, f"{path.name}: missing app executable")
        return energy._text(info.get("CFBundleIdentifier"), "CFBundleIdentifier")


def effective_profile(profile, manifest, target_fps, engine):
    config = manifest["render_config"]
    return {
        "render_px": [config["reference_width_px"], config["reference_height_px"]],
        "output_px": [config["reference_width_px"], config["reference_height_px"]],
        "render_scale": 1.0, "msaa_samples": PROFILE[profile],
        "aa": "msaa" if PROFILE[profile] > 1 else "none",
        "target_fps": target_fps, "orientation": config["orientation"],
        "color_space": config["color_space"], "dynamic_resolution": False,
        "hdr": False, "mobile_hdr_intermediate": engine == "unreal", "tone_mapping": "disabled",
        "upscaling": "none", "frame_generation": False,
        "feature_quality": "m0_fixed_v1",
        "local_light_count": manifest["unreal_ios"]["local_light_count"],
        "active_features": sorted(manifest["unreal_ios"]["required_features"]),
    }


def effective_settings(actual, expected):
    # Python normally considers JSON booleans equal to integers 0 and 1.
    for key in expected:
        require(key in actual and type(actual[key]) is type(expected[key]),
                f"Malformed effective setting {key}")
    require(actual == expected and all(type(n) is int for key in ("render_px", "output_px") for n in actual[key]),
            "Effective dimensions, AA, quality or active features do not match the fixed profile")


def load_header(doc, artifacts, packs, *, allow_synthetic=False):
    require(doc["evidence_kind"] in ("manual_device", "synthetic"), "Unknown evidence_kind")
    synthetic = doc["evidence_kind"] == "synthetic"
    require(not synthetic or allow_synthetic, "Synthetic evidence requires explicit --allow-synthetic")
    profile = doc["profile"]
    require(type(doc["target_fps"]) is int and doc["target_fps"] in (30, 60), "Expected a 30 or 60 FPS target")
    require(profile in PROFILE, "Expected Unreal mobile forward or deferred profile")
    entry, manifest = validate(packs, (doc["scene"], doc["density"]))
    require(doc["manifest_sha256"] == entry["manifest_sha256"] and doc["replay_sha256"] == entry["replay_sha256"],
            "Evidence manifest or camera replay SHA-256 mismatch")
    device = keys(doc["device"], "model device_id os_version", "device")
    require(device["model"] == "iPhone 18 Pro", "Expected physical iPhone 18 Pro")
    for key in ("device_id", "os_version"):
        energy._text(device[key], f"device.{key}")
        require(device[key].lower() not in {"unknown", "simulator", "n/a"}, f"Unknown device {key}")
    keys(doc["builds"], "unreal rust", "build map")
    builds = {}
    for engine, build in doc["builds"].items():
        keys(build, "configuration renderer source_revision engine_version artifact", "build")
        config, renderer = ("Shipping", profile) if engine == "unreal" else ("Release", "wgpu_metal")
        require((build["configuration"], build["renderer"]) == (config, renderer),
                f"{engine} must use {config} and {renderer}")
        require(isinstance(build["source_revision"], str) and re.fullmatch(r"[0-9a-f]{40}", build["source_revision"]),
                f"{engine} needs a full source revision")
        build_version = energy._text(build["engine_version"], "engine_version")
        require(build_version.lower() != "unknown", "Expected a build engine version")
        path, build_sha = artifacts.read(build["artifact"], ".ipa", 8 * 1024**3)
        bundle = None if synthetic else valid_ipa(path)
        builds[engine] = {**build, "sha256": build_sha, "bundle_id": bundle}
    require(builds["rust"]["sha256"] != builds["unreal"]["sha256"], "Build artifacts must be distinct")
    return synthetic, manifest, builds


def capture_gate(doc, artifacts, manifest, builds, expected):
    keys(doc["captures"], "unreal rust", "capture map")
    reference_paths = {}
    checkpoint_ids = {checkpoint["id"] for checkpoint in manifest["checkpoints"]}
    for engine, capture in doc["captures"].items():
        keys(capture, "build_sha256 manifest_sha256 replay_sha256 device captured_at_utc kind effective images", "capture")
        require(capture["build_sha256"] == builds[engine]["sha256"]
                and capture["manifest_sha256"] == doc["manifest_sha256"]
                and capture["replay_sha256"] == doc["replay_sha256"]
                and capture["device"] == doc["device"], "Checkpoint capture provenance mismatch")
        require(capture["kind"] == "resolved_drawable_srgb8", "Expected an sRGB resolved drawable capture")
        energy._utc(capture["captured_at_utc"], "capture time")
        effective_settings(capture["effective"], expected[engine])
        require(isinstance(capture["images"], dict) and capture["images"].keys() == checkpoint_ids,
                "Expected each fixed checkpoint exactly once")
        paths = {}
        for cp, evid in capture["images"].items():
            path, sha = artifacts.read(evid, ".png", 32 * 1024 * 1024)
            with path.open("rb") as stream:
                prefix = stream.read(24)
            require(len(prefix) == 24 and prefix[:16] == image_compare.PNG_SIG + b"\0\0\0\rIHDR"
                    and list(struct.unpack(">II", prefix[16:24])) == expected[engine]["output_px"],
                    f"{path.name}: checkpoint dimensions do not match the measured output")
            paths[cp] = path, sha
        require(doc["scene"] == "U01" or len({sha for _, sha in paths.values()}) == len(paths),
                f"{engine} repeated an identical image for different checkpoints")
        reference_paths[engine] = paths
    metrics = {}
    minimum = manifest["unreal_ios"]["minimum_checkpoint_foreground"]
    for cp in sorted(checkpoint_ids):
        unreal, ue_sha = reference_paths["unreal"][cp]
        rust, rust_sha = reference_paths["rust"][cp]
        result = image_compare.compare_images(unreal, rust)
        coverage = (result["ref_foreground_ratio"], result["cand_foreground_ratio"])
        coverage_ok = max(coverage) <= MAX_MISS_RATE if doc["scene"] == "U01" else min(coverage) >= minimum
        if not coverage_ok:
            result.update(status="FAIL", reason="Checkpoint foreground coverage is outside the fixture bounds")
        metrics[cp] = {**result, "unreal_sha256": ue_sha, "rust_sha256": rust_sha}
    return metrics


def sample_metrics(doc, duration_s, target_fps, sha):
    keys(doc, "schema trace_sha256 trace_run run_id method frames phys_footprint_bytes", "sample export")
    require(doc["schema"] == SAMPLE_SCHEMA and doc["trace_sha256"] == sha and doc["method"] == OPERATOR_METHOD,
            "Sample export must identify the same source trace and acquisition method")
    duration_ms = duration_s * 1000
    frames = doc["frames"]
    require(isinstance(frames, list) and 2 <= len(frames) <= duration_s * target_fps + 3, "Missing or oversampled frame data")
    values = {metric: [] for metric in SAMPLE_METRICS}
    for row in frames:
        require(isinstance(row, list) and len(row) == len(SAMPLE_METRICS), "Expected complete matched frame samples")
        for metric, value in zip(SAMPLE_METRICS, row):
            values[metric].append(number(value, 0.001, duration_ms, metric))
    intervals = values["present_interval_ms"]
    actual_ms = math.fsum(intervals)
    require(duration_ms - 50 <= actual_ms <= duration_ms + 50, "Presentation intervals do not cover the timed window")
    footprints = doc["phys_footprint_bytes"]
    require(isinstance(footprints, list) and int(duration_s) <= len(footprints) <= 2 * duration_s,
            "Expected at least one physical-footprint process sample per second")
    for value in footprints:
        positive_integer(value, 1, 32 * 1024**3, "phys_footprint_bytes")
    budget = 1000.0 / target_fps
    expected_intervals = max(len(intervals), round(actual_ms / budget))
    interval_misses = sum(max(1, round(dt / budget) - 1) for dt in intervals if dt > budget + 1.0)
    # A steady cadence deficit can hide inside the per-interval jitter allowance.
    # Both counts can include the same missed slots during a stall.
    missed = max(interval_misses, expected_intervals - len(intervals))
    return {
        **{metric: stats.summarize_samples(series) for metric, series in values.items()},
        "footprint_bytes": stats.summarize_samples(footprints),
        "frames": len(intervals), "timed_seconds": actual_ms / 1000, "missed_rate": missed / expected_intervals,
        "missed_deadlines": missed, "expected_intervals": expected_intervals,
    }


def performance_run(run, doc, artifacts, manifest, builds, expected, synthetic):
    keys(run, "run_id launch_id session_id engine build_sha256 manifest_sha256 replay_sha256 trial device effective "
         "started_at_utc controls warmup_s timed_s trace trace_run samples", "performance run")
    energy._trial(run["trial"])
    engine = SIDES[run["trial"]["side"]]
    require(run["engine"] == engine and run["build_sha256"] == builds[engine]["sha256"]
            and run["device"] == doc["device"], "Run build or device mismatch")
    require(run["manifest_sha256"] == doc["manifest_sha256"] and run["replay_sha256"] == doc["replay_sha256"],
            "Run manifest or replay SHA-256 mismatch")
    effective_settings(run["effective"], expected[engine])
    for key in ("run_id", "launch_id", "session_id"):
        energy._text(run[key], key)
    start = energy._utc(run["started_at_utc"], "run start")
    warmup = manifest["unreal_ios"]["warmup_s"]
    timed = manifest["render_config"]["duration_s"]
    require(run["warmup_s"] == warmup and run["timed_s"] == timed, "Unexpected warmup or timed window duration")
    controls = keys(run["controls"], "brightness_percent refresh_rate_hz low_power_mode power "
                    "thermal_states posture background_activity network", "controls")
    require(controls["refresh_rate_hz"] == 60 and controls["low_power_mode"] is False
            and controls["power"] == "battery_only", "Expected fixed 60 Hz, battery only and Low Power Mode off")
    require(energy._states(controls["thermal_states"], {"nominal", "fair"}, "thermal state")
            in ({"nominal"}, {"fair"}), "Thermal state changed")
    number(controls["brightness_percent"], 0, 100, "brightness_percent")
    for control in ("posture", "background_activity", "network"):
        text = energy._text(controls[control], control)
        require(text.lower() not in {"unknown", "n/a"}, f"Unknown {control}")
    trace, trace_sha = artifacts.read(run["trace"], ".fixture" if synthetic else ".trace.zip")
    if not synthetic:
        require(zipfile.is_zipfile(trace), f"{trace.name} must be an archive of the source trace")
    trace_run = positive_integer(run["trace_run"], 1, 10_000, "trace_run")
    samples, sample_sha = artifacts.read(run["samples"], ".json", 32 * 1024 * 1024)
    samples_doc = json_read(samples)
    metrics = sample_metrics(samples_doc, timed, expected[engine]["target_fps"], trace_sha)
    require(samples_doc["run_id"] == run["run_id"] and samples_doc["trace_run"] == trace_run,
            "Sample identity mismatch")
    return {**run, "metrics": metrics}, start, start + timedelta(seconds=warmup + timed), (trace_sha, trace_run), sample_sha


def paired_order(parsed):
    parsed.sort(key=lambda item: item[1])
    runs = [run for run, *_ in parsed]
    require(len({run["run_id"] for run in runs}) == len(runs), "Duplicate run identifier")
    require(len({item[3] for item in parsed}) == len(runs), "Source trace run was reused")
    require(all(earlier[2] <= later[1] for earlier, later in zip(parsed, parsed[1:])),
            "Runs overlap")
    pairs, seen = [], set()
    previous = None
    for first, second in zip(runs[::2], runs[1::2]):
        trial, other = first["trial"], second["trial"]
        pair_id, order = trial["pair_id"], trial["order"]
        require((trial["position"], other["position"]) == (1, 2)
                and (other["pair_id"], other["order"]) == (pair_id, order)
                and pair_id not in seen and previous != order, "Expected independent, alternating AB/BA pairs")
        a, b = (first, second) if order == "AB" else (second, first)
        pairs.append((order, a, b))
        seen.add(pair_id)
        previous = order
    return pairs


def pair_statistics(pairs):
    results = {}
    endpoints = {
        "cpu_ms": ("cpu_ms", "p95"), "gpu_ms": ("gpu_ms", "p95"),
        "present_interval_p95_ms": ("present_interval_ms", "p95"),
        "present_interval_p99_ms": ("present_interval_ms", "p99"),
        "footprint_bytes": ("footprint_bytes", "max"),
    }
    for label, (metric, endpoint) in endpoints.items():
        rust = [b["metrics"][metric][endpoint] for _, _, b in pairs]
        unreal = [a["metrics"][metric][endpoint] for _, a, _ in pairs]
        interval = stats.paired_bootstrap_ci(rust, unreal)
        by_order = {}
        for order in ("AB", "BA"):
            selected = [(r, u) for r, u, pair in zip(rust, unreal, pairs) if pair[0] == order]
            if selected:
                by_order[order] = median(r for r, _ in selected) / median(u for _, u in selected) - 1.0
        # Shared stats reports an improvement. Lower slowdown is better throughout this suite.
        low, high = interval["ci95_low"], interval["ci95_high"]
        tolerance = 1e-12
        results[label] = {
            "endpoint": endpoint, "unreal_median": interval["unity_median"],
            "rust_median": interval["rust_median"], "slowdown": -interval["improvement_median_ratio"],
            "ci95_slowdown": None if low is None else [-high, -low],
            "reliable": interval["reliable_ci"],
            "slowdown_by_order": by_order,
            "order_sensitive": len(by_order) == 2 and abs(by_order["AB"] - by_order["BA"]) > MAX_SLOWDOWN + tolerance,
        }
    return results


def decide(pairs, intervals, images):
    if any(cp["status"] != "PASS" for cp in images.values()) or not images:
        return "IMAGE_GATE_FAILED"
    ue_misses = any(a["metrics"]["missed_rate"] > MAX_MISS_RATE for _, a, _ in pairs)
    rust_misses = any(b["metrics"]["missed_rate"] > MAX_MISS_RATE for _, _, b in pairs)
    if ue_misses and rust_misses:
        return "BOTH_MISS_GATE_FAILED"
    if ue_misses or rust_misses:
        return "MISS_GATE_FAILED"
    if len(pairs) < 3:
        return "INSUFFICIENT_PAIRS"
    if len(pairs) < MIN_PAIRS:
        return "PROVISIONAL"
    if any(metric["order_sensitive"] or not metric["reliable"] for metric in intervals.values()):
        return "INCONCLUSIVE"
    bounds = [metric["ci95_slowdown"] for metric in intervals.values()]
    tolerance = 1e-12
    if any(lower > MAX_SLOWDOWN + tolerance for lower, _ in bounds):
        return "REGRESSION"
    if any(upper > MAX_SLOWDOWN + tolerance for _, upper in bounds):
        return "INCONCLUSIVE"
    if intervals["gpu_ms"]["ci95_slowdown"][1] < -tolerance:
        return "IMPROVEMENT"
    return "PARITY"


def qualification(status):
    return {
        "scope": "single_workload",
        "workload_status": "NOT_EVALUATED" if status == "SYNTHETIC" else status,
        "workload_improvement_metric": "gpu_ms.p95" if status == "IMPROVEMENT" else None,
        "engine_claim_eligible": False,
        "engine_wide": {"performance": "NOT_EVALUATED", "energy": "NOT_EVALUATED", "startup": "NOT_EVALUATED"},
    }


def compare(path, packs, *, allow_synthetic=False):
    doc = keys(json_read(path), "schema evidence_kind profile target_fps scene density manifest_sha256 replay_sha256 "
               "device builds captures runs", "comparison")
    require(doc["schema"] == SCHEMA, "Unknown performance evidence schema")
    artifacts = Artifacts(path.parent)
    synthetic, manifest, builds = load_header(doc, artifacts, packs, allow_synthetic=allow_synthetic)
    expected = {engine: effective_profile(doc["profile"], manifest, doc["target_fps"], engine)
                for engine in SIDES.values()}
    raw_runs = doc["runs"]
    require(isinstance(raw_runs, list) and 2 <= len(raw_runs) <= 2 * MAX_PAIRS and len(raw_runs) % 2 == 0,
            "Expected 1..30 complete run pairs")
    parsed = [performance_run(run, doc, artifacts, manifest, builds, expected, synthetic) for run in raw_runs]
    require(len({run["launch_id"] for run in raw_runs}) == len(raw_runs), "Process launch was reused")
    require(len({item[4] for item in parsed}) == len(raw_runs), "Normalized sample export was reused")
    control = raw_runs[0]["controls"]
    require(all(run["controls"] == control for run in raw_runs), "Performance run controls changed")
    pairs = paired_order(parsed)
    if doc["scene"] == "U10":
        sessions = {a["session_id"] for _, a, _ in pairs}
        require(len(sessions) == len(pairs) and all(a["session_id"] == b["session_id"] for _, a, b in pairs),
                "U10 requires a separate device session for each pair")
    images = capture_gate(doc, artifacts, manifest, builds, expected)
    intervals = pair_statistics(pairs)
    status = "SYNTHETIC" if synthetic else decide(pairs, intervals, images)
    return {
        "schema": SCHEMA, "status": status, "qualification": qualification(status),
        "provenance": "synthetic_fixture" if synthetic else "operator_declared_capture",
        "evidence_sha256": digest(path), "profile": doc["profile"], "scene": doc["scene"], "density": doc["density"],
        "builds": builds, "device": doc["device"], "effective": expected, "controls": control,
        "target_fps": doc["target_fps"],
        "manifest_sha256": doc["manifest_sha256"], "replay_sha256": doc["replay_sha256"],
        "independent_pairs": len(pairs), "metrics": intervals, "checkpoints": images,
        "runs": [run for run, *_ in parsed], "battery_status": "NOT_MEASURED",
    }


def compare_battery(path, packs, *, allow_synthetic=False):
    """Validate separate whole-device Power Profiler evidence using Unity's run importer."""
    doc = keys(json_read(path), "schema evidence_kind profile target_fps scene density manifest_sha256 replay_sha256 "
               "device builds runs", "battery evidence")
    require(doc["schema"] == BATTERY_SCHEMA, "Unknown battery evidence schema")
    synthetic, manifest, builds = load_header(doc, Artifacts(path.parent), packs, allow_synthetic=allow_synthetic)
    raw_runs = doc["runs"]
    require(isinstance(raw_runs, list) and 2 <= len(raw_runs) <= 2 * energy.MAX_PAIRS and len(raw_runs) % 2 == 0,
            "Battery evidence requires 1..3 pairs")
    parsed, traces = [], {}
    effective = effective_profile(doc["profile"], manifest, doc["target_fps"], "unreal")
    quality = (f'{effective["feature_quality"]}/{doc["profile"]}/{effective["aa"]}{effective["msaa_samples"]}'
               f'@{effective["target_fps"]}')
    resolution = effective["output_px"]
    for run in raw_runs:
        engine = run["engine"]
        require(engine in SIDES.values(), "Unknown battery run engine")
        # The shared importer validates the trace, windows, rates, sources and conditions. Its Unity
        # enum is local to the importer; restore the operator's actual engine identity immediately.
        normalized = {**run, "engine": "unity" if engine == "unreal" else engine}
        record, start, end = energy._run(normalized, path.parent, traces, synthetic)
        record["engine"] = engine
        require(engine == SIDES[record["trial"]["side"]] and record["build_sha256"] == builds[engine]["sha256"],
                "Battery run build identity mismatch")
        controls = record["controls"]
        require(controls["device_id"] == doc["device"]["device_id"]
                and controls["os_version"] == doc["device"]["os_version"]
                and controls["scene"] == f'{doc["scene"]}/{doc["density"]}'
                and controls["scene_sha256"] == doc["manifest_sha256"]
                and controls["replay_sha256"] == doc["replay_sha256"]
                and controls["quality"] == quality and controls["resolution_px"] == resolution
                and controls["refresh_rate_hz"] == 60 and controls["low_power_mode"] is False,
                "Battery workload, device or quality controls mismatch")
        source = record["source"]
        parsed.append((record, start, end, (source["trace_sha256"], source["trace_run"])))
    first = parsed[0][0]
    require(all(record["controls"] == first["controls"] and record["source"]["tool_version"] == first["source"]["tool_version"]
                and [window["kind"] for window in record["windows"]] == [window["kind"] for window in first["windows"]]
                for record, *_ in parsed), "Battery controls, tool version or window layout changed")
    known_thermal_states = {
        state for record, *_ in parsed for state in record["thermal_states"] if state != "unknown"
    }
    require(len(known_thermal_states) <= 1, "Battery starting thermal states differ or changed")
    pairs = []
    for order, a, b in paired_order(parsed):
        statuses = {a["status"], b["status"]}
        status = "INELIGIBLE" if "INELIGIBLE" in statuses else "NOT_MEASURED" if "NOT_MEASURED" in statuses else energy.READY
        # Retain provenance and missing-data reasons in the individual run records.
        deltas = None if synthetic or status != energy.READY else {
            aw["kind"]: bw["battery_energy_percent"] - aw["battery_energy_percent"]
            for aw, bw in zip(a["windows"], b["windows"])
        }
        pairs.append({
            "pair_id": a["trial"]["pair_id"], "order": order, "unreal_run_id": a["run_id"], "rust_run_id": b["run_id"],
            "status": "SYNTHETIC" if synthetic else status, "window_deltas_percentage_points": deltas,
            "total_delta_percentage_points": None if deltas is None else math.fsum(deltas.values()),
        })
    statuses = {pair["status"] for pair in pairs}
    if synthetic:
        status = "SYNTHETIC"
    elif "INELIGIBLE" in statuses:
        status = "INELIGIBLE"
    elif "NOT_MEASURED" in statuses:
        status = "NOT_MEASURED"
    else:
        status = "PROVISIONAL"
    return {
        "schema": BATTERY_SCHEMA, "status": status, "qualification": qualification(status),
        "profile": doc["profile"], "scene": doc["scene"],
        "density": doc["density"], "device": doc["device"], "builds": builds, "target_fps": doc["target_fps"],
        "provenance": "synthetic_fixture" if synthetic else "operator_declared_capture",
        "evidence_sha256": digest(path), "manifest_sha256": doc["manifest_sha256"],
        "replay_sha256": doc["replay_sha256"], "measurement_unit": "percent_battery_energy",
        "pairs": pairs, "runs": [run for run, *_ in parsed],
    }
