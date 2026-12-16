"""Parse Xcode Instruments `.trace` archives via `xcrun xctrace export`.

Computes true interval unions for GPU busy intervals (never summing overlapping
vertex/fragment/compute/blit channels), GPU performance state distributions,
os_signpost bench windows, and Time Profiler CPU hotspot summaries.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping [start_ns, end_ns] intervals and return sorted disjoint union."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def total_union_ns(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))


def clip_intervals(intervals: list[tuple[int, int]], w_start: int, w_end: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        cs = max(s, w_start)
        ce = min(e, w_end)
        if ce > cs:
            out.append((cs, ce))
    return out


def _xctrace_export(trace_path: Path, xpath: str | None = None) -> ET.Element:
    cmd = ["xcrun", "xctrace", "export", "--input", str(trace_path)]
    if xpath is None:
        cmd.append("--toc")
    else:
        cmd.extend(["--xpath", xpath])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return ET.fromstring(proc.stdout)


def list_trace_tables(trace_path: Path) -> list[dict[str, str]]:
    toc = _xctrace_export(trace_path, None)
    tables: list[dict[str, str]] = []
    for elem in toc.iter("table"):
        tables.append(dict(elem.attrib))
    return tables


def _resolve_ref_text(elem: ET.Element | None, id_map: dict[str, ET.Element]) -> str:
    if elem is None:
        return ""
    if "ref" in elem.attrib:
        target = id_map.get(elem.attrib["ref"])
        if target is not None:
            return target.attrib.get("fmt") or (target.text or "")
    return elem.attrib.get("fmt") or (elem.text or "")


def _resolve_int(elem: ET.Element | None, id_map: dict[str, ET.Element]) -> int | None:
    if elem is None:
        return None
    target = id_map.get(elem.attrib["ref"], elem) if "ref" in elem.attrib else elem
    if target.text is not None:
        try:
            return int(target.text)
        except ValueError:
            pass
    return None


def _build_id_map(root: ET.Element) -> dict[str, ET.Element]:
    id_map: dict[str, ET.Element] = {}
    for el in root.iter():
        if "id" in el.attrib:
            id_map[el.attrib["id"]] = el
    return id_map


def parse_os_signpost_windows(trace_path: Path, signpost_name: str = "bench-window") -> list[dict[str, Any]]:
    tables = [t.get("schema", "") for t in list_trace_tables(trace_path)]
    schema = "OSSignpostIntervals" if "OSSignpostIntervals" in tables else "os-signpost-interval"
    xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    try:
        root = _xctrace_export(trace_path, xpath)
    except Exception:
        return []
    id_map = _build_id_map(root)
    windows: list[dict[str, Any]] = []
    for row in root.iter("row"):
        cols = list(row)
        start_ns: int | None = None
        dur_ns: int | None = None
        name_text = ""
        msg_text = ""
        for c in cols:
            tag = c.tag
            if tag == "start-time" and start_ns is None:
                start_ns = _resolve_int(c, id_map)
            elif tag == "duration" and dur_ns is None:
                dur_ns = _resolve_int(c, id_map)
            elif tag in ("signpost-name", "name"):
                name_text = _resolve_ref_text(c, id_map)
            elif tag in ("os-log-metadata", "message", "signpost-message"):
                txt = _resolve_ref_text(c, id_map)
                if txt and not msg_text:
                    msg_text = txt
        if signpost_name in name_text or signpost_name in msg_text:
            if start_ns is not None and dur_ns is not None and dur_ns > 0:
                windows.append(
                    {
                        "name": name_text or signpost_name,
                        "message": msg_text,
                        "start_ns": start_ns,
                        "end_ns": start_ns + dur_ns,
                        "duration_ns": dur_ns,
                    }
                )
    return windows


def estimate_frames(intervals: list[tuple[int, int]], frame_numbers: list[tuple[int, int, str]]) -> int:
    """GPU frames among `intervals`: distinct `gpu-frame-number`s when the trace has them, else
    bursts of GPU work separated by more than 1.5 ms."""
    distinct = {f for _, _, f in frame_numbers if f}
    if distinct:
        return len(distinct)
    merged = merge_intervals(intervals)
    if not merged:
        return 0
    count = 1
    for i in range(1, len(merged)):
        if merged[i][0] - merged[i - 1][1] > 1_500_000:
            count += 1
    return count


def window_gpu_summary(
    window: dict[str, Any],
    gpu_intervals: list[tuple[int, int]],
    frame_numbers: list[tuple[int, int, str]],
) -> dict[str, Any]:
    """GPU busy time (interval union) and GPU frames of the target process inside one signpost
    window. Used for idle runs, which have several windows (the Rust idle suite) or one (Unity)."""
    ws, we = window["start_ns"], window["end_ns"]
    clipped = clip_intervals(gpu_intervals, ws, we)
    frames = [(s, e, f) for s, e, f in frame_numbers if e > ws and s < we]
    return {
        "name": window.get("name"),
        "message": window.get("message"),
        "start_ns": ws,
        "end_ns": we,
        "duration_ms": (we - ws) / 1e6,
        "gpu_busy_ms": total_union_ns(clipped) / 1e6,
        "gpu_frames": estimate_frames(clipped, frames),
    }


def parse_metal_trace(trace_path: Path, process_substring: str = "WGPU3D", signpost_name: str = "bench-window") -> dict[str, Any]:
    tables = list_trace_tables(trace_path)
    schemas = [t.get("schema", "") for t in tables]
    windows = parse_os_signpost_windows(trace_path, signpost_name=signpost_name)

    gpu_intervals: list[tuple[int, int]] = []
    compute_intervals: list[tuple[int, int]] = []
    vertex_intervals: list[tuple[int, int]] = []
    fragment_intervals: list[tuple[int, int]] = []
    other_gpu_intervals: list[tuple[int, int]] = []
    frame_numbers: list[tuple[int, int, str]] = []
    gpu_states: dict[str, int] = {}

    if "metal-gpu-intervals" in schemas:
        root = _xctrace_export(trace_path, '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]')
        id_map = _build_id_map(root)
        for row in root.iter("row"):
            start_ns: int | None = None
            dur_ns: int | None = None
            proc_txt = ""
            channel_txt = ""
            frame_txt = ""
            depth_val: int | None = None
            for c in row:
                if c.tag == "start-time" and start_ns is None:
                    start_ns = _resolve_int(c, id_map)
                elif c.tag == "duration" and dur_ns is None:
                    dur_ns = _resolve_int(c, id_map)
                elif c.tag == "process" and not proc_txt:
                    proc_txt = _resolve_ref_text(c, id_map)
                elif c.tag in ("gpu-channel-name", "channel-name"):
                    channel_txt = _resolve_ref_text(c, id_map)
                elif c.tag == "gpu-frame-number":
                    frame_txt = _resolve_ref_text(c, id_map)
                elif c.tag in ("metal-nesting-level", "nesting-level"):
                    depth_val = _resolve_int(c, id_map)
            if start_ns is None or dur_ns is None or dur_ns <= 0:
                continue
            if depth_val is not None and depth_val != 0:
                continue
            iv = (start_ns, start_ns + dur_ns)
            if process_substring in proc_txt:
                gpu_intervals.append(iv)
                frame_numbers.append((start_ns, start_ns + dur_ns, frame_txt))
                cl = channel_txt.lower()
                if "compute" in cl:
                    compute_intervals.append(iv)
                elif "vertex" in cl:
                    vertex_intervals.append(iv)
                elif "fragment" in cl:
                    fragment_intervals.append(iv)
            else:
                other_gpu_intervals.append(iv)

    state_schema = "gpu-performance-state-intervals" if "gpu-performance-state-intervals" in schemas else ("metal-gpu-state" if "metal-gpu-state" in schemas else None)
    state_rows: list[tuple[int, int, str]] = []
    if state_schema is not None:
        try:
            root = _xctrace_export(trace_path, f'/trace-toc/run[@number="1"]/data/table[@schema="{state_schema}"]')
            id_map = _build_id_map(root)
            for row in root.iter("row"):
                st_ns: int | None = None
                dur_ns = 0
                state_txt = ""
                for c in row:
                    if c.tag == "start-time" and st_ns is None:
                        st_ns = _resolve_int(c, id_map)
                    elif c.tag == "duration" and dur_ns == 0:
                        dur_ns = _resolve_int(c, id_map) or 0
                    elif c.tag == "gpu-performance-state" or "state" in c.tag:
                        state_txt = _resolve_ref_text(c, id_map)
                if state_txt and dur_ns > 0:
                    if st_ns is not None:
                        state_rows.append((st_ns, st_ns + dur_ns, state_txt))
                    else:
                        gpu_states[state_txt] = gpu_states.get(state_txt, 0) + dur_ns
        except Exception:
            pass

    per_window = [window_gpu_summary(w, gpu_intervals, frame_numbers) for w in windows]
    window_used: dict[str, Any] | None = windows[-1] if windows else None
    if window_used is not None:
        ws, we = window_used["start_ns"], window_used["end_ns"]
        target_gpu = clip_intervals(gpu_intervals, ws, we)
        target_compute = clip_intervals(compute_intervals, ws, we)
        target_vertex = clip_intervals(vertex_intervals, ws, we)
        target_fragment = clip_intervals(fragment_intervals, ws, we)
        target_other = clip_intervals(other_gpu_intervals, ws, we)
        distinct_frames = {f for s, e, f in frame_numbers if f and e > ws and s < we}
        for s, e, st in state_rows:
            cs = max(s, ws)
            ce = min(e, we)
            if ce > cs:
                gpu_states[st] = gpu_states.get(st, 0) + (ce - cs)
        window_dur_ns = we - ws
    else:
        target_gpu = gpu_intervals
        target_compute = compute_intervals
        target_vertex = vertex_intervals
        target_fragment = fragment_intervals
        target_other = other_gpu_intervals
        distinct_frames = {f for _, _, f in frame_numbers if f}
        for s, e, st in state_rows:
            gpu_states[st] = gpu_states.get(st, 0) + (e - s)
        merged_all = merge_intervals(target_gpu)
        window_dur_ns = (merged_all[-1][1] - merged_all[0][0]) if merged_all else 0

    gpu_union_ns = total_union_ns(target_gpu)
    compute_union_ns = total_union_ns(target_compute)
    vertex_union_ns = total_union_ns(target_vertex)
    fragment_union_ns = total_union_ns(target_fragment)
    other_union_ns = total_union_ns(target_other)

    frame_count = len(distinct_frames)
    if frame_count == 0:
        merged_gpu = merge_intervals(target_gpu)
        if merged_gpu:
            frame_count = 1
            for i in range(1, len(merged_gpu)):
                if merged_gpu[i][0] - merged_gpu[i - 1][1] > 1_500_000:
                    frame_count += 1

    return {
        "trace_path": str(trace_path),
        "tables": schemas,
        "signpost_windows": windows,
        "per_window": per_window,
        "window_used": window_used,
        "window_duration_ms": window_dur_ns / 1e6 if window_dur_ns else None,
        "gpu_busy_total_ms": gpu_union_ns / 1e6,
        "compute_busy_total_ms": compute_union_ns / 1e6,
        "vertex_busy_total_ms": vertex_union_ns / 1e6,
        "fragment_busy_total_ms": fragment_union_ns / 1e6,
        "other_process_gpu_ms": other_union_ns / 1e6,
        "other_process_gpu_pct": (other_union_ns / window_dur_ns * 100.0) if window_dur_ns > 0 else None,
        "estimated_gpu_frames": frame_count,
        "gpu_busy_per_frame_ms": (gpu_union_ns / 1e6 / frame_count) if frame_count > 0 else None,
        "compute_per_frame_ms": (compute_union_ns / 1e6 / frame_count) if frame_count > 0 else None,
        "vertex_per_frame_ms": (vertex_union_ns / 1e6 / frame_count) if frame_count > 0 else None,
        "fragment_per_frame_ms": (fragment_union_ns / 1e6 / frame_count) if frame_count > 0 else None,
        "gpu_performance_states_ns": gpu_states,
    }


# Threads that encode and submit frames: the Rust engine's render thread (`w3d-render`,
# crates/engine-ios) and Unity's graphics worker. Informational only: the engines split rendering
# work differently (Unity also renders from the main thread and job workers), so comparisons use
# the whole process's CPU time.
RENDER_THREAD_MARKERS = ("w3d-render", "UnityGfxDeviceWorker")


def parse_time_profile(
    trace_path: Path,
    signpost_name: str = "bench-window",
    process_substring: str | None = None,
) -> dict[str, Any]:
    """Parse Instruments Time Profiler samples inside bench-window, grouped by thread and symbol
    (see `summarize_time_profile`)."""
    windows = parse_os_signpost_windows(trace_path, signpost_name=signpost_name)
    root = _xctrace_export(trace_path, '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]')
    out = summarize_time_profile(root, windows[-1] if windows else None, process_substring)
    out["trace_path"] = str(trace_path)
    return out


def summarize_time_profile(
    root: ET.Element,
    window_used: dict[str, Any] | None,
    process_substring: str | None = None,
) -> dict[str, Any]:
    """Summarize the rows of an exported `time-profile` table.

    `process_cpu_ms` is the summed sample weight of the target process inside the window (every
    thread); `render_thread_cpu_ms` the part on a RENDER_THREAD_MARKERS thread. With
    `process_substring`, a sample counts only if its process name contains it (case-insensitive); a
    sample without a process name is not attributed. A sample without a weight counts 1 ms (Time
    Profiler's default 1 kHz sampling).

    Both are None, never 0.0, when nothing was measured: no window, an empty table, or no sample of
    the target process in the window (for example a process filter that matches nothing).
    `not_measured_reason` then says which; `process_names_seen` lists what the window held.
    """
    ws = window_used["start_ns"] if window_used else 0
    we = window_used["end_ns"] if window_used else (1 << 62)
    id_map = _build_id_map(root)

    thread_ms: dict[str, float] = {}
    self_ms: dict[str, float] = {}
    incl_ms: dict[str, float] = {}
    render_thread_incl_ms: dict[str, float] = {}
    processes_seen: dict[str, int] = {}
    total_samples = 0
    in_window_samples = 0
    window_samples = 0
    process_cpu_ms = 0.0
    render_thread_cpu_ms = 0.0

    for row in root.iter("row"):
        sample_ns: int | None = None
        thread_txt = ""
        process_txt = ""
        weight_ns = 1_000_000
        frames: list[str] = []
        for c in row:
            if c.tag == "sample-time":
                sample_ns = _resolve_int(c, id_map)
            elif c.tag == "thread":
                thread_txt = _resolve_ref_text(c, id_map)
            elif c.tag == "process":
                process_txt = _resolve_ref_text(c, id_map)
            elif c.tag == "weight":
                w = _resolve_int(c, id_map)
                if w is not None and w > 0:
                    weight_ns = w
            elif c.tag == "tagged-backtrace":
                bt = id_map.get(c.attrib["ref"], c) if "ref" in c.attrib else c
                for fr in bt:
                    if fr.tag == "frame":
                        f_el = id_map.get(fr.attrib["ref"], fr) if "ref" in fr.attrib else fr
                        fname = f_el.attrib.get("name") or _resolve_ref_text(f_el, id_map)
                        if fname:
                            frames.append(fname)
        total_samples += 1
        if sample_ns is None or sample_ns < ws or sample_ns > we:
            continue
        in_window_samples += 1
        p_key = process_txt.split("(", 1)[0].strip() or "(none)"
        processes_seen[p_key] = processes_seen.get(p_key, 0) + 1
        if process_substring and process_substring.lower() not in process_txt.lower():
            continue
        window_samples += 1
        w_ms = weight_ns / 1e6
        process_cpu_ms += w_ms
        if any(marker in thread_txt for marker in RENDER_THREAD_MARKERS):
            render_thread_cpu_ms += w_ms
        t_key = thread_txt.split("(", 1)[0].strip() or thread_txt
        thread_ms[t_key] = thread_ms.get(t_key, 0.0) + w_ms
        if frames:
            self_ms[frames[0]] = self_ms.get(frames[0], 0.0) + w_ms
            seen: set[str] = set()
            is_render = "w3d-render" in thread_txt
            for fn in frames:
                if fn not in seen:
                    seen.add(fn)
                    incl_ms[fn] = incl_ms.get(fn, 0.0) + w_ms
                    if is_render:
                        render_thread_incl_ms[fn] = render_thread_incl_ms.get(fn, 0.0) + w_ms

    reason: str | None = None
    if window_used is None:
        reason = "no bench-window signpost in the trace"
    elif total_samples == 0:
        reason = "the trace has no Time Profiler samples"
    elif in_window_samples == 0:
        reason = "no Time Profiler samples inside the bench-window"
    elif window_samples == 0:
        reason = f"no sample of a process matching {process_substring!r} in the bench-window (processes seen: {sorted(processes_seen)})"
    measured = reason is None
    return {
        "window_used": window_used,
        "window_duration_ms": (we - ws) / 1e6 if window_used else None,
        "total_samples": total_samples,
        "window_samples": window_samples,
        "process_filter": process_substring,
        "process_names_seen": dict(sorted(processes_seen.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        "process_cpu_ms": process_cpu_ms if measured else None,
        "render_thread_cpu_ms": render_thread_cpu_ms if measured else None,
        "not_measured_reason": reason,
        "threads_ms": dict(sorted(thread_ms.items(), key=lambda kv: kv[1], reverse=True)[:15]),
        "top_self_ms": dict(sorted(self_ms.items(), key=lambda kv: kv[1], reverse=True)[:20]),
        "top_inclusive_ms": dict(sorted(incl_ms.items(), key=lambda kv: kv[1], reverse=True)[:25]),
        "render_thread_top_inclusive_ms": dict(sorted(render_thread_incl_ms.items(), key=lambda kv: kv[1], reverse=True)[:30]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and analyze an Instruments .trace archive.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--process", default="WGPU3D")
    parser.add_argument("--signpost", default="bench-window")
    parser.add_argument("--toc-only", action="store_true")
    parser.add_argument("--time-profile", action="store_true")
    args = parser.parse_args()
    if args.toc_only:
        print(json.dumps(list_trace_tables(args.trace), indent=2))
    elif args.time_profile:
        print(json.dumps(parse_time_profile(args.trace, signpost_name=args.signpost), indent=2))
    else:
        print(json.dumps(parse_metal_trace(args.trace, process_substring=args.process, signpost_name=args.signpost), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
