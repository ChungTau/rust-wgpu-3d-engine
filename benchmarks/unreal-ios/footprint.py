"""Validate opt-in iOS process footprint samples and summarize their clocks."""

from collections import Counter
import math

from evidence import keys, require


SCHEMA = "w3d-unreal-ios/footprint/1"
PAIR_SCHEMA = "w3d-unreal-ios/footprint-pair/1"
FLAGS = {"rust": ("--footprint", "task-vm-v1"), "unreal": ("-BenchFootprintV1",)}
CLOCKS = {"rust": "CACurrentMediaTime", "unreal": "FPlatformTime::Seconds"}
REASONS = {"missing_tick", "query_failed", "short_result", "invalid_value", "crossed_boundary",
           "invalid_clock", "unavailable"}
MAX_BYTES = 32 * 1024**3


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def duration_seconds(value):
    require(finite_number(value) and 1 <= value <= 600 and value == int(value),
            "Footprint requires a whole-second manifest duration between 1 and 600")
    return int(value)


def validate_sample(row, slot):
    label = f"Footprint slot {slot}"
    keys(row, "slot trigger_elapsed_s read_start_s read_end_s bytes reason", label)
    require(type(row["slot"]) is int and row["slot"] == slot, f"{label} is missing, duplicated or out of order")
    trigger, start, end = (row[key] for key in ("trigger_elapsed_s", "read_start_s", "read_end_s"))
    byte_count, reason = row["bytes"], row["reason"]
    require(all(value is None or finite_number(value) for value in (trigger, start, end)),
            f"{label} has an invalid timestamp")
    within_slot = (trigger is not None and start is not None and end is not None
                   and slot <= trigger <= start <= end < slot + 1)
    if reason is None:
        require(within_slot and (slot != 0 or trigger == 0), f"{label} has timestamps outside its read interval")
        require(type(byte_count) is int and 1 <= byte_count <= MAX_BYTES, f"{label} has an invalid byte count")
        return

    require(type(reason) is str and reason in REASONS and byte_count is None,
            f"{label} has an invalid or contradictory failure reason")
    if reason == "missing_tick":
        require(trigger is None and start is None and end is None, f"{label} has timestamps for a missing tick")
    elif reason in ("query_failed", "short_result", "invalid_value"):
        require(within_slot and (slot != 0 or trigger == 0), f"{label} has inconsistent query timestamps")
    elif reason == "crossed_boundary":
        require(trigger is not None and start is not None and slot <= trigger < slot + 1 and trigger <= start
                and (slot != 0 or trigger == 0)
                and ((end is None and start >= slot + 1)
                     or (end is not None and start < slot + 1 <= end)),
                f"{label} did not cross a read boundary as reported")


def summarize(report, engine, manifest_duration):
    require(isinstance(report, dict) and "process_footprint" in report,
            "App report lacks the requested process_footprint protocol")
    data = keys(report["process_footprint"], "schema source unit clock schedule duration_s observed_duration_s samples",
                "process_footprint")
    require((data["schema"], data["source"], data["unit"], data["clock"], data["schedule"])
            == (SCHEMA, "task_vm_info.phys_footprint", "bytes", CLOCKS[engine], "first_tick_per_second"),
            "App footprint protocol, source, clock, unit or schedule differs")
    duration = duration_seconds(manifest_duration)
    require(type(data["duration_s"]) is int and data["duration_s"] == duration,
            "App footprint duration differs from the manifest")
    observed = data["observed_duration_s"]
    require(observed is None or finite_number(observed), "App footprint boundary timestamp is invalid")
    samples = data["samples"]
    require(isinstance(samples, list) and len(samples) == duration, "App footprint slot count differs from the manifest")
    for slot, row in enumerate(samples):
        validate_sample(row, slot)

    failures = Counter(row["reason"] for row in samples if row["reason"] is not None)
    result = {"status": "UNAVAILABLE", "duration_s": duration, "observed_duration_s": observed,
              "success_count": duration - sum(failures.values()), "failure_counts": dict(failures)}
    if observed is None or not duration <= observed <= duration + 0.050:
        return {**result, "reason": "Missing or out-of-window footprint end boundary"}
    if engine == "rust":
        reported = report.get("observed_measure_s")
        require(finite_number(reported) and reported == observed,
                "Rust footprint and replay end boundaries differ")
    if failures:
        return {**result, "reason": "Incomplete footprint sample coverage"}

    triggers = [row["trigger_elapsed_s"] for row in samples]
    starts = [row["read_start_s"] for row in samples]
    ends = [row["read_end_s"] for row in samples]
    return {**result, "status": "AVAILABLE", "sampled_peak_bytes": max(row["bytes"] for row in samples),
            "max_trigger_offset_ms": 1000 * max(trigger - slot for slot, trigger in enumerate(triggers)),
            "max_read_start_offset_ms": 1000 * max(start - slot for slot, start in enumerate(starts)),
            "max_read_end_offset_ms": 1000 * max(end - slot for slot, end in enumerate(ends)),
            "max_read_latency_ms": 1000 * max(end - start for start, end in zip(starts, ends, strict=True)),
            "max_trigger_to_read_start_ms": 1000 * max(start - trigger for trigger, start in zip(triggers, starts, strict=True)),
            "max_adjacent_read_start_gap_ms": 1000 * max((b - a for a, b in zip(starts, starts[1:])), default=0)}


def pair_skew(rust, unreal):
    left = rust["process_footprint"]["samples"]
    right = unreal["process_footprint"]["samples"]
    fields = {"trigger": "trigger_elapsed_s", "read_start": "read_start_s", "read_end": "read_end_s"}
    return {f"max_same_slot_{label}_skew_ms": 1000 * max(abs(a[key] - b[key]) for a, b in zip(left, right, strict=True))
            for label, key in fields.items()}
