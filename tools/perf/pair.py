#!/usr/bin/env python3
"""Run alternating A/B pairs of local fixed_scene_bench executables."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys


CPU_TIMES = ("setter_encode_ns", "encode_ns", "flush_submit_wait_ns")
GPU_TIME = "gpu_main_pass_ns"
COUNTS = (
    "upload_bytes", "draw_calls", "instances", "nodes_culled", "local_lights",
    "local_lights_dropped", "light_tiles", "shadow_draw_calls",
    "local_shadow_draw_calls", "occlusion_tested_instances", "pipelines_created",
)
EXTRA_COUNTS = (
    "nodes_drawn", "flushed_upload_bytes", "flushed_buffer_writes", "flushed_texture_writes",
    "occlusion_culled_draws", "shadow_casters", "local_shadow_casters", "local_shadow_lights",
)
ALLOC_SCOPE = "encode-thread Rust allocator including wgpu"
ALLOC_COUNTS = ("alloc", "realloc", "requested_bytes")
MATCH_FIELDS = (
    "scene", "scene_fingerprint", "final_rgba8_checksum", "next_rgba8_checksum", "adapter",
    "effective_features", "effective_msaa", "warmup", "samples",
    "timestamp_status", "allocation_scope",
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def scene_fingerprint(scene):
    data = json.dumps(scene, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    result = 0xCBF29CE484222325
    for byte in data:
        result = ((result ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return f"fnv1a64:{result:016x}"


def nearest_rank(values, percentage):
    ordered = sorted(values)
    index = (len(ordered) * percentage + 99) // 100 - 1
    return ordered[index]


def quantiles(values):
    return {f"p{p}": nearest_rank(values, p) for p in (50, 95)}


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def validate_checksum(checksum, field):
    if not isinstance(checksum, str) or re.fullmatch(r"fnv1a64:[a-f0-9]{16}", checksum) is None:
        raise ValueError(f"missing or invalid {field}")


def validate_targeted_workload(scene, frames):
    if "occlusion_visibility" in scene or "occlusion_batches" in scene:
        count = integer(scene["count"], "occlusion instance count")
        visibility, batches = scene.get("occlusion_visibility"), scene.get("occlusion_batches")
        if (
            scene["name"] != "occlusion" or scene["occlusion"] is not True
            or count not in (1000, 10_000, 100_000)
            or visibility not in ("almost-all-visible", "heavily-hidden")
            or batches not in ("single", "short")
            or min(scene["width"], scene["height"]) < 96
        ):
            raise ValueError("invalid targeted occlusion workload")
        draws = (1 if batches == "single" else (count + 31) // 32) + 1
        expected = {
            "occlusion_culled_draws": draws, "draw_calls": draws,
            "instances": count + 1, "occlusion_tested_instances": count + 1,
        }
        for frame in frames:
            if any(frame.get(key) != value for key, value in expected.items()):
                raise ValueError(f"targeted occlusion instancing inactive at ordinal {frame['ordinal']}")
    if "shadow_receiver" in scene:
        directional, local = scene["shadows"], scene["local_shadows"]
        count = integer(scene["count"], "shadow light count", int(local))
        if (
            scene["name"] != "shadows" or not (directional or local)
            or scene["shadow_receiver"] not in ("all-lit", "half", "back-facing")
            or scene["wide_lights"] or count > 16
        ):
            raise ValueError("invalid targeted shadow receiver workload")
        for frame in frames:
            if (
                frame["instances"] != 5
                or (frame["shadow_draw_calls"] > 0) != directional
                or (frame["local_shadow_draw_calls"] > 0) != local
                or frame.get("shadow_casters") != 4 * directional
                or frame.get("local_shadow_casters") != 4 * local
                or frame.get("local_shadow_lights") != (count if local else 0)
            ):
                raise ValueError(f"targeted shadow passes inactive at ordinal {frame['ordinal']}")


def validate_diagnostics(record):
    scene = record["scene"]
    if (
        scene["name"] != "occlusion" or scene["occlusion"] is not True
        or record["timestamp_status"] != "disabled" or record["allocation_scope"] is not None
    ):
        raise ValueError("occlusion diagnostics require a separate capture")
    counts = record["occlusion_diagnostics"]
    tested = integer(counts["tested"], "occlusion tested", 1)
    first, second, main = (integer(counts[field], f"occlusion {field}") for field in ("first", "second", "main"))
    if tested != record["frames"][-1]["occlusion_tested_instances"] or not main <= first + second <= tested:
        raise ValueError("inconsistent occlusion diagnostic counts")
    visibility = scene.get("occlusion_visibility")
    if visibility == "almost-all-visible" and not 90 * tested <= 100 * main < 100 * tested:
        raise ValueError("almost-all-visible diagnostic ratio differed")
    if visibility == "heavily-hidden" and not tested <= 100 * main <= 15 * tested:
        raise ValueError("heavily-hidden diagnostic ratio differed")


def validate(record, expected_source=None):
    """Check one completed run, then derive run-level statistics from its raw samples."""
    if record["schema"] != 1 or record["release"] is not True:
        raise ValueError("expected a release fixed_scene_bench schema-1 record")
    source = record["source_fingerprint"]
    if not isinstance(source, str) or re.fullmatch(r"[a-f0-9]{64}", source) is None:
        raise ValueError("missing source SHA-256; build with W3D_SOURCE_FINGERPRINT")
    if expected_source is not None and source != expected_source:
        raise ValueError(f"expected source {expected_source}, got {source}")
    if not isinstance(record["scene"], dict) or record["scene_fingerprint"] != scene_fingerprint(record["scene"]):
        raise ValueError("invalid scene fingerprint")
    replay_changes = record["scene"]["moving_camera"] or record["scene"]["edits_per_frame"] > 0
    fields = ["final_rgba8_checksum"]
    if replay_changes:
        fields.append("next_rgba8_checksum")
    elif record["next_rgba8_checksum"] is not None:
        raise ValueError("unexpected second pixel checksum for a static scene")
    for field in fields:
        validate_checksum(record[field], field)
    if not isinstance(record["adapter"], dict) or not record["adapter"].get("backend"):
        raise ValueError("missing adapter metadata")
    integer(record["effective_features"], "effective_features")
    integer(record["effective_msaa"], "effective_msaa", 1)
    warmup = integer(record["warmup"], "warmup", 1)
    samples = integer(record["samples"], "samples", 128)
    reveal = record.get("reveal")
    if record["scene"].get("reveal", False):
        if warmup < 3 or not isinstance(reveal, dict):
            raise ValueError("missing first reveal or its two warmup seed frames")
        validate_checksum(reveal["rgba8_checksum"], "first reveal rgba8_checksum")
        if [frame["ordinal"] for frame in reveal["seed_frames"]] != [warmup - 2, warmup - 1]:
            raise ValueError("wrong first-reveal seed frame ordinals")
        if integer(reveal["frame"]["ordinal"], "first reveal ordinal") != warmup:
            raise ValueError("wrong first reveal ordinal")
    elif reveal is not None:
        raise ValueError("unexpected first reveal")
    if len(record["frames"]) != samples:
        raise ValueError("declared sample count does not match raw frames")
    timing = record["timestamp_status"]
    if timing not in ("measured", "unsupported", "disabled"):
        raise ValueError(f"unknown timestamp status: {timing}")
    allocation_scope = record["allocation_scope"]
    if allocation_scope not in (None, ALLOC_SCOPE):
        raise ValueError(f"unknown allocation scope: {allocation_scope}")

    timings = {metric: [] for metric in (*CPU_TIMES, GPU_TIME, *COUNTS, *EXTRA_COUNTS)}
    allocation_values = {
        f"{span}_thread_{name}": [] for span in ("encode", "setter") for name in ALLOC_COUNTS
    }
    optional = (*EXTRA_COUNTS, "parity", "setter_allocations")
    present = {field for field in optional if field in record["frames"][0]}
    for ordinal, frame in enumerate(record["frames"], warmup + (reveal is not None)):
        if integer(frame["ordinal"], "frame ordinal") != ordinal:
            raise ValueError(f"missing or out-of-order frame at ordinal {ordinal}")
        for field in (*CPU_TIMES, *COUNTS):
            timings[field].append(integer(frame[field], field))
        if {field for field in optional if field in frame} != present:
            raise ValueError(f"inconsistent optional fields at ordinal {ordinal}")
        for field in EXTRA_COUNTS:
            if field in present:
                timings[field].append(integer(frame[field], field))
        if "parity" in present and integer(frame["parity"], "parity") != ordinal % 2:
            raise ValueError(f"incorrect frame parity at ordinal {ordinal}")
        if frame["encode_ns"] > frame["setter_encode_ns"]:
            raise ValueError(f"encode exceeds setter+encode at ordinal {ordinal}")
        if timing == "measured":
            timings[GPU_TIME].append(integer(frame[GPU_TIME], GPU_TIME, 1))
        elif frame[GPU_TIME] is not None:
            raise ValueError("unexpected GPU time with timestamps missing")
        allocation = frame["allocations"]
        if allocation_scope == ALLOC_SCOPE:
            for name in ALLOC_COUNTS:
                allocation_values[f"encode_thread_{name}"].append(integer(allocation[name], name))
        elif allocation is not None:
            raise ValueError("allocation values with counting disabled")
        if "setter_allocations" in present:
            allocation = frame["setter_allocations"]
            if allocation_scope == ALLOC_SCOPE:
                for name in ALLOC_COUNTS:
                    allocation_values[f"setter_thread_{name}"].append(integer(allocation[name], name))
            elif allocation is not None:
                raise ValueError("setter allocation values with counting disabled")

    aggregates = {
        field: quantiles(values) if values else None
        for field, values in {**timings, **allocation_values}.items()
    }
    for metric in (*CPU_TIMES, GPU_TIME):
        if record["summary"][metric] != aggregates[metric]:
            raise ValueError(f"{metric} run summary differs from raw frames")
    validate_targeted_workload(record["scene"], record["frames"])
    if "occlusion_diagnostics" in record:
        validate_diagnostics(record)
    return aggregates


def check_match(record, baseline):
    """Fail on a different workload, pixel output, adapter, feature or sample window."""
    for field in MATCH_FIELDS:
        if record[field] != baseline[field]:
            raise ValueError(f"{field} differs from first run: {record[field]!r} != {baseline[field]!r}")
    if ("occlusion_diagnostics" in record) != ("occlusion_diagnostics" in baseline):
        raise ValueError("occlusion diagnostics differ from first run")
    if record["scene"].get("reveal", False) and (
        record["reveal"]["rgba8_checksum"] != baseline["reveal"]["rgba8_checksum"]
    ):
        raise ValueError("first reveal rgba8_checksum differs from first run")


def paired_statistics(pairs, mode):
    """Compare B−A within each pair, then summarize across independent runs."""
    results = {}
    for field, first in pairs[0]["A"]["quantiles"].items():
        if any(pair[label]["quantiles"][field] is None for pair in pairs for label in ("A", "B")):
            results[field] = None
            continue
        results[field] = {}
        for percentile in first:
            values = [
                (pair["A"]["quantiles"][field][percentile], pair["B"]["quantiles"][field][percentile])
                for pair in pairs
            ]
            deltas = [b - a for a, b in values]
            percents = [100 * (b - a) / a if a else None for a, b in values]
            available = [value for value in percents if value is not None]
            item = {
                "paired_b_minus_a": deltas,
                "median_b_minus_a": statistics.median(deltas),
                "paired_percent_b_minus_a": percents,
                "median_percent_b_minus_a": statistics.median(available) if available else None,
                "relative_pair_count": len(available),
            }
            if mode == "A/A":
                item["absolute_paired_difference_p90"] = nearest_rank([abs(x) for x in deltas], 90)
                item["absolute_paired_percent_p90"] = (
                    nearest_rank([abs(x) for x in available], 90) if available else None
                )
            results[field][percentile] = item
    return results


def binary(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"expected a local executable file: {resolved}")
    return resolved


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def run_pairs(args, workload_args):
    if "--occlusion-counts" in workload_args:
        raise ValueError("occlusion diagnostics must run outside paired performance comparisons")
    executables = {"A": binary(args.a), "B": binary(args.b or args.a)}
    hashes = {label: digest(path) for label, path in executables.items()}
    mode = "A/A" if hashes["A"] == hashes["B"] else "A/B"
    expected = {"A": args.a_source, "B": args.b_source}
    if mode == "A/A" and all(expected.values()) and expected["A"] != expected["B"]:
        raise ValueError("identical executables cannot have different source fingerprints")
    out = args.out.resolve()
    out.mkdir()
    started = datetime.datetime.now(datetime.timezone.utc)
    write_json(out / "invocation.json", {
        "mode": mode,
        "started_utc": started.isoformat(),
        "host": {"os": platform.system(), "release": platform.release(), "arch": platform.machine()},
        "executables": {label: str(path) for label, path in executables.items()},
        "executable_sha256": hashes,
        "expected_source_fingerprints": expected,
        "workload_arguments": workload_args,
        "pairs": args.pairs,
        "process_timeout_s": args.timeout,
        "order": ["AB" if index % 2 == 0 else "BA" for index in range(args.pairs)],
    })

    baseline = None
    pairs = []
    for index in range(args.pairs):
        order = "AB" if index % 2 == 0 else "BA"
        pair = {"number": index + 1, "order": order}
        for label in order:
            if digest(executables[label]) != hashes[label]:
                raise ValueError(f"executable {label} changed during the comparison")
            stem = f"{index + 1:03d}-{label}"
            raw = out / f"{stem}.json"
            stderr = out / f"{stem}.stderr"
            print(f"pair {index + 1}/{args.pairs} {order}: {label}", file=sys.stderr, flush=True)
            try:
                with raw.open("xb") as stdout, stderr.open("xb") as err:
                    subprocess.run([str(executables[label]), *workload_args], stdout=stdout,
                                   stderr=err, stdin=subprocess.DEVNULL, timeout=args.timeout,
                                   check=True)
                record = json.loads(raw.read_text(encoding="utf-8"))
                if "occlusion_diagnostics" in record:
                    raise ValueError("unexpected occlusion diagnostics in performance comparison")
                quantile_data = validate(record, expected[label])
                if baseline is None:
                    baseline = record
                else:
                    check_match(record, baseline)
                expected[label] = record["source_fingerprint"]
                if mode == "A/A" and all(expected.values()) and expected["A"] != expected["B"]:
                    raise ValueError("identical executables reported different source fingerprints")
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid run {stem}: {exc} (raw record and stderr in {out})") from exc
            pair[label] = {"record": raw.name, "stderr": stderr.name, "quantiles": quantile_data}
        pairs.append(pair)

    for label, path in executables.items():
        if digest(path) != hashes[label]:
            raise ValueError(f"executable {label} changed during the comparison")
    summary = {
        "mode": mode,
        "wall_duration_s": (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(),
        "source_fingerprints": expected,
        "executable_sha256": hashes,
        "workload": {field: baseline[field] for field in MATCH_FIELDS},
        "pairs": pairs,
        "metrics": paired_statistics(pairs, mode),
    }
    write_json(out / "comparison.json", summary)
    return out / "comparison.json"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s --a BIN [--b BIN] --out NEW_DIR [options] -- [fixed_scene_bench arguments]",
    )
    parser.add_argument("--a", type=Path, required=True, help="baseline release executable")
    parser.add_argument("--b", type=Path, help="candidate release executable (default: repeat A)")
    parser.add_argument("--out", type=Path, required=True, help="new directory for raw runs and summary")
    parser.add_argument("--pairs", type=int, default=10, help="paired process runs (default: 10)")
    parser.add_argument("--timeout", type=int, default=300, help="process timeout in seconds (default: 300)")
    parser.add_argument("--a-source", help="expected embedded SHA-256 for A")
    parser.add_argument("--b-source", help="expected embedded SHA-256 for B")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.pairs < 1 or args.timeout < 1:
        parser.error("pairs and timeout must be positive")
    for value in (args.a_source, args.b_source):
        if value is not None and re.fullmatch(r"[a-f0-9]{64}", value) is None:
            parser.error("expected source fingerprints must be lowercase SHA-256")
    try:
        print(run_pairs(args, argv[split + 1:]))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
