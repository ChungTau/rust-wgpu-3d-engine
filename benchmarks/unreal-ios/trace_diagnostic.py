"""Read one run of offline, single-table xctrace exports for diagnostic use."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "unity-ios" / "scripts"
sys.path[:0] = [str(SCRIPTS / "capture"), str(SCRIPTS / "analysis")]
from parse_xctrace import clip_intervals, total_union_ns
from stats import summarize_samples

SCHEMA = "w3d-unreal-ios/trace-diagnostic/1"
SIGNPOST = "OSSignpostIntervals"
DISPLAY = "displayed-surfaces-interval"
GPU = "metal-gpu-intervals"
SWAP = "display-surface-swap"
MAX_XML_BYTES = 64 * 1024 * 1024
MAX_ELEMENTS = 1_000_000
MAX_ROWS = 200_000
MAX_IDS = 500_000
MAX_XML_DEPTH = 64
MAX_TIME = 2**63 - 1
MAX_UINT64 = 2**64 - 1
MAX_PID = 2**31 - 1

TIMING_COLUMNS = {"start": "start-time", "duration": "duration"}
SIGNPOST_COLUMNS = {
    **TIMING_COLUMNS, "name": "signpost-name", "subsystem": "subsystem",
    "process": "process", "end-process": "process", "start-message": "os-log-metadata",
}
DISPLAY_COLUMNS = {
    **TIMING_COLUMNS, "display-name": "display-name", "surface-id": "uint64",
    "event-label": "narrative", "category": "display-event-name",
    "event-depth": "metal-nesting-level", "direct-to-display": "boolean",
    "resolution": "size-in-pixels",
}
GPU_COLUMNS = {
    **TIMING_COLUMNS, "event-depth": "metal-nesting-level", "state": "gpu-state",
    "process": "process",
}
SWAP_COLUMNS = {
    "timestamp": "start-time", "display-name": "display-name", "surface-id": "displayed-surface-swap",
}


class DiagnosticError(ValueError):
    """A missing or untrustworthy diagnostic input."""


def require(condition, reason):
    if not condition:
        raise DiagnosticError(reason)


def unavailable(reason, **details):
    return {"status": "unavailable", "reason": reason, **details}


def available(**details):
    return {"status": "available", **details}


def raw_integer(value, label, minimum=0, maximum=MAX_TIME):
    require(value is not None and re.fullmatch(r"[0-9]{1,20}", value),
            f"Invalid or missing integer in {label}")
    number = int(value)
    require(minimum <= number <= maximum, f"Integer outside supported range in {label}")
    return number


def read_xml(path, hashes, label):
    require(path is not None, "XML export was not supplied")
    try:
        # Nonblocking open prevents a special file from waiting for a producer.
        with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode), "XML export must be a regular file")
            require(info.st_size <= MAX_XML_BYTES, "XML export exceeds the size limit")
            data = stream.read(MAX_XML_BYTES + 1)
    except OSError as error:
        raise DiagnosticError("XML export could not be read") from error
    require(len(data) <= MAX_XML_BYTES, "XML export exceeds the size limit")
    hashes[label] = hashlib.sha256(data).hexdigest()
    try:
        content = data.decode("utf-8-sig")
        require("\0" not in content and "<!DOCTYPE" not in content and "<!ENTITY" not in content,
                "XML export must be UTF-8 without DTDs or custom entity declarations")
        parser = ET.iterparse(io.StringIO(content), events=("start", "end"))
        depth = count = 0
        for event, _ in parser:
            if event == "start":
                depth += 1
                count += 1
                require(depth <= MAX_XML_DEPTH and count <= MAX_ELEMENTS,
                        "XML export exceeds the element or nesting limit")
            else:
                depth -= 1
        return parser.root
    except (UnicodeError, ET.ParseError, LookupError) as error:
        raise DiagnosticError("XML export is malformed or has an unsupported encoding") from error


def only_child(parent, tag):
    children = parent.findall(tag)
    require(len(children) == 1, f"Expected exactly one {tag} element")
    return children[0]


def read_toc(root, run_number):
    require(root.tag == "trace-toc", "Expected an xctrace TOC")
    runs = root.findall("run")
    matches = [(index, run) for index, run in enumerate(runs, 1)
               if run.get("number") == str(run_number)]
    require(len(matches) == 1, "Specified run is unavailable or ambiguous in TOC")
    run_index, run = matches[0]
    summary = only_child(only_child(run, "info"), "summary")
    duration = only_child(summary, "duration").text
    require(duration is not None and re.fullmatch(r"[0-9]{1,10}(\.[0-9]{1,9})?", duration),
            "TOC run duration is missing or invalid")
    seconds, _, fraction = duration.partition(".")
    duration_ns = int(seconds) * 10**9 + int(fraction.ljust(9, "0"))
    require(0 < duration_ns <= MAX_TIME, "TOC run duration is outside supported range")
    table_locations = {}
    for index, element in enumerate(only_child(run, "data").findall("table"), 1):
        table_locations.setdefault(element.get("schema"), []).append(
            f"//trace-toc[1]/run[{run_index}]/data[1]/table[{index}]"
        )
    return duration_ns, table_locations


class Table:
    def __init__(self, root, locations, name, expected_columns):
        paths = locations.get(name, [])
        require(len(paths) == 1, "Table is unavailable or ambiguous for the specified TOC run")
        require(root.tag == "trace-query-result" and len(root) == 1 and root[0].tag == "node",
                "Expected a single-table xctrace export")
        node = root[0]
        require(node.get("xpath") == paths[0], "Export XPath does not match the specified TOC run and table")
        schema = only_child(node, "schema")
        require(schema.get("name") == name, "Export schema does not match the requested table")
        require(all(column.tag == "col" for column in schema), "Unexpected schema element")
        names = [only_child(column, "mnemonic").text for column in schema]
        types = [only_child(column, "engineering-type").text for column in schema]
        require(None not in names and None not in types and len(set(names)) == len(names),
                "Table has missing or duplicate column definitions")
        self.columns = {mnemonic: index for index, mnemonic in enumerate(names)}
        for mnemonic, tag in expected_columns.items():
            require(mnemonic in self.columns and types[self.columns[mnemonic]] == tag,
                    f"Unexpected or missing engineering type for {mnemonic}")

        self.rows = node.findall("row")
        require(len(self.rows) == len(node) - 1 and len(self.rows) <= MAX_ROWS,
                "Unexpected table node or row limit exceeded")
        for row in self.rows:
            require(len(row) == len(types), "Table row does not match schema width")
            for cell, tag in zip(row, types):
                require(cell.tag in (tag, "sentinel"), "Table row does not match engineering type")

        self.ids = {}
        for element in node.iter():
            ident, ref = element.get("id"), element.get("ref")
            if element.tag == "sentinel":
                require(not element.attrib and not len(element) and not element.text,
                        "Invalid sentinel placeholder")
            if ident is not None:
                raw_integer(ident, "XML id", 1, MAX_UINT64)
                require(ident not in self.ids and ref is None, "Duplicate or ambiguous XML id")
                require(len(self.ids) < MAX_IDS, "XML ID limit exceeded")
                self.ids[ident] = element
            if ref is not None:
                require(len(element.attrib) == 1 and not len(element) and not element.text,
                        "Invalid XML reference")
        self.check_references(node)

    def resolve(self, element):
        if "ref" not in element.attrib:
            return element
        target = self.ids.get(element.get("ref"))
        require(target is not None and target.tag == element.tag, "Missing or type-mismatched XML reference")
        return target

    def check_references(self, node):
        active = set()
        checked = set()

        def visit(element, depth):
            element = self.resolve(element)
            ident = element.get("id")
            if ident in checked:
                return
            require(ident not in active and depth <= MAX_XML_DEPTH, "Cyclic or excessively nested XML reference")
            if ident is not None:
                active.add(ident)
            for child in element:
                visit(child, depth + 1)
            if ident is not None:
                active.remove(ident)
                checked.add(ident)

        visit(node, 1)

    def field(self, row, mnemonic):
        return self.resolve(row[self.columns[mnemonic]])

    def text(self, element):
        require(not len(element), f"Expected a scalar {element.tag}")
        return element.text

    def number(self, row, mnemonic, minimum=0, maximum=MAX_TIME):
        return raw_integer(self.text(self.field(row, mnemonic)), mnemonic, minimum, maximum)

    def interval(self, row):
        start = self.number(row, "start")
        duration = self.number(row, "duration", minimum=1)
        require(start + duration <= MAX_TIME, "Interval exceeds supported trace time range")
        return start, start + duration

    def pid(self, process):
        if process.tag == "sentinel":
            return None
        children = process.findall("pid")
        if not children:
            return None
        require(len(children) == 1, "Ambiguous structured process PID")
        return raw_integer(self.text(self.resolve(children[0])), "process PID", 1, MAX_PID)

    def message(self, metadata):
        if metadata.tag == "sentinel":
            return None
        require(len(metadata) and not (metadata.text or "").strip(), "Invalid structured start message")
        pieces = []
        for part in metadata:
            require(part.tag in {"string", "narrative-text"}, "Unsupported structured start message")
            pieces.append(self.text(self.resolve(part)) or "")
        message = "".join(pieces)
        if not message or re.search(r"<(?:private|redacted|masked)(?:[^>]*)>", message, flags=re.I):
            return None
        return message


@dataclass(frozen=True)
class Signpost:
    subsystem: str
    name: str
    message: str
    pid: int


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    pid: int


def find_window(table, signpost, trace_duration):
    matches = []
    for row in table.rows:
        name = table.text(table.field(row, "name"))
        subsystem = table.text(table.field(row, "subsystem"))
        if name not in (signpost.name, None) or subsystem not in (signpost.subsystem, None):
            continue
        start_pid = table.pid(table.field(row, "process"))
        end_pid = table.pid(table.field(row, "end-process"))
        if start_pid is not None and end_pid is not None and signpost.pid not in (start_pid, end_pid):
            continue
        message = table.message(table.field(row, "start-message"))
        require(message is not None, "A candidate signpost has a missing or redacted start message")
        if message != signpost.message:
            continue
        require(name is not None and subsystem is not None, "Matching signpost identity is incomplete")
        require(start_pid == end_pid == signpost.pid, "Matching signpost has incomplete or mixed PIDs")
        start, end = table.interval(row)
        require(end <= trace_duration, "Matching signpost extends beyond the selected trace run")
        matches.append(Window(start, end, signpost.pid))
    require(len(matches) == 1, "Expected one complete signpost matching subsystem, name, message and PID")
    return matches[0]


def direct_evidence(table, row, surface, pid):
    label = table.field(row, "event-label")
    fields = [table.resolve(child) for child in label if child.tag != "narrative-text"]
    processes = [element for element in fields if element.tag == "process"]
    if len(processes) != 1 or table.pid(processes[0]) != pid:
        return False, None
    if [element.tag for element in fields] != ["uint64", "process", "uint64", "uint64"]:
        return True, None
    first, _, sequence, last = fields
    if any(raw_integer(table.text(part), "direct surface ID", 1, MAX_UINT64) != surface
           for part in (first, last)):
        return True, None
    return True, raw_integer(table.text(sequence), "direct display sequence", 0, MAX_UINT64)


def system_display(table, window):
    overlapping = []
    for row in table.rows:
        start, end = table.interval(row)
        if end <= window.start or start >= window.end:
            continue
        category = table.text(table.field(row, "category"))
        require(category, "Display category is missing")
        if category != "Display" or table.number(row, "event-depth") != 0:
            continue
        label = table.text(table.field(row, "display-name"))
        resolution = table.text(table.field(row, "resolution"))
        require(label and resolution and re.fullmatch(r"[1-9][0-9]{0,5} [1-9][0-9]{0,5}", resolution),
                "Display identity or resolution is missing or invalid")
        surface = table.number(row, "surface-id", 1, MAX_UINT64)
        overlapping.append((start, end, label, resolution, surface, row))

    require(overlapping and overlapping[0][0] <= window.start and overlapping[-1][1] >= window.end,
            "Display trace does not cover both window boundaries")
    labels = {entry[2] for entry in overlapping}
    require(len(labels) == 1, "Multiple displays in the signpost window")
    require(all(first[1] == second[0] for first, second in zip(overlapping, overlapping[1:])),
            "Display track has a gap, overlap, or unordered start")
    inside = [entry for entry in overlapping if entry[0] >= window.start]
    require(len(inside) >= 2, "Too few complete display surface switch intervals")
    starts = [(entry[0], entry[4]) for entry in inside]
    intervals = [second[0] - first[0] for first, second in zip(starts, starts[1:])]
    stats_ms = summarize_samples([interval / 1_000_000 for interval in intervals])
    report = available(
        table_rows=len(table.rows), display_name=next(iter(labels)),
        resolutions_px=[list(map(int, size.split())) for size in sorted({entry[3] for entry in overlapping})],
        start_count=len(starts), interval_count=len(intervals), interval_coverage_ns=sum(intervals),
        excluded_head_ns=starts[0][0] - window.start, excluded_tail_ns=window.end - starts[-1][0],
        trace_coverage_start_ns=overlapping[0][0], trace_coverage_end_ns=overlapping[-1][1],
        trace_coverage_excess_before_ns=window.start - overlapping[0][0],
        trace_coverage_excess_after_ns=overlapping[-1][1] - window.end,
        interval_ms={metric: stats_ms[metric] for metric in ("p95", "p99", "max")},
    )
    return report, inside, starts


def direct_display(table, inside, window):
    direct_rows = target_rows = 0
    sequences = []
    for *_, surface, row in inside:
        direct = table.text(table.field(row, "direct-to-display"))
        require(direct in ("0", "1", None), "Invalid direct-to-display flag")
        if direct != "1":
            continue
        direct_rows += 1
        target, sequence = direct_evidence(table, row, surface, window.pid)
        target_rows += target
        if sequence is not None:
            sequences.append(sequence)
    counts = {"direct_rows": direct_rows, "target_pid_rows": target_rows,
              "structurally_corroborated_rows": len(sequences)}
    if len(sequences) != len(inside):
        return unavailable("Not every system switch has structured direct-to-display evidence for the target PID", **counts)
    if any(first >= second for first, second in zip(sequences, sequences[1:])):
        return unavailable("Direct-to-display sequence is not strictly increasing", **counts)
    return available(**counts)


def swap_corroboration(table, window, starts, display_name):
    observed = []
    displays = set()
    for row in table.rows:
        timestamp = table.number(row, "timestamp")
        if window.start <= timestamp < window.end:
            surface = table.number(row, "surface-id", 1, MAX_UINT64)
            label = table.text(table.field(row, "display-name"))
            require(label, "Swap display identity is missing")
            displays.add(label)
            observed.append((timestamp, surface))
    require(len(displays) == 1, "Swap export does not identify one display in the window")
    swap_name = next(iter(displays))
    # Instruments 27.2 uses these two labels for the built-in display in the two exports.
    require(swap_name == display_name or (swap_name, display_name) == ("Built-In Display", "Built-In Display 1"),
            "Swap display identity does not match the system display intervals")
    require(observed == starts, "Swap timestamps and surface IDs do not match the system display intervals")
    return available(matched_switches=len(observed), display_name=swap_name)


def gpu_busy(table, window):
    target_intervals = []
    unattributed_rows = other_pid_rows = 0
    for row in table.rows:
        start, end = table.interval(row)
        if end <= window.start or start >= window.end or table.number(row, "event-depth") != 0:
            continue
        state = table.text(table.field(row, "state"))
        require(state in ("Active", "Idle"), "GPU state is missing or unrecognized")
        if state != "Active":
            continue
        pid = table.pid(table.field(row, "process"))
        if pid == window.pid:
            target_intervals.append((start, end))
        elif pid is None:
            unattributed_rows += 1
        else:
            other_pid_rows += 1
    counts = {"target_active_rows": len(target_intervals), "unattributed_active_rows": unattributed_rows,
              "other_pid_active_rows": other_pid_rows, "table_rows": len(table.rows)}
    if not target_intervals:
        return unavailable("No explicitly attributed target GPU Active intervals overlap the window", **counts)
    clipped = clip_intervals(target_intervals, window.start, window.end)
    return available(target_gpu_busy_ns=total_union_ns(clipped), **counts)


def diagnose(toc, signposts, display, gpu, run, signpost, *, swap=None, expected_duration_ns=None):
    hashes = {}
    report = {
        "schema": SCHEMA, "qualifies": False, "run": run, "requested_signpost": vars(signpost),
        "xml_sha256": hashes, "export_binding": "operator_declared",
    }
    duration_ns = None
    try:
        duration_ns, locations = read_toc(read_xml(toc, hashes, "toc"), run)
    except DiagnosticError as error:
        report["toc"] = unavailable(str(error))
        locations = None
    else:
        report["toc"] = available(trace_duration_ns=duration_ns)

    def load_table(path, name, columns):
        root = read_xml(path, hashes, name)
        require(locations is not None, "Selected TOC run is unavailable")
        return Table(root, locations, name, columns)

    try:
        window = find_window(load_table(signposts, SIGNPOST, SIGNPOST_COLUMNS), signpost, duration_ns)
    except DiagnosticError as error:
        report["window"] = unavailable(str(error))
        window = None
    else:
        duration = window.end - window.start
        report["window"] = available(start_ns=window.start, end_ns=window.end, duration_ns=duration)
        if expected_duration_ns is not None:
            report["window"].update(expected_duration_ns=expected_duration_ns,
                                    duration_difference_ns=duration - expected_duration_ns)

    display_starts = None
    try:
        table = load_table(display, DISPLAY, DISPLAY_COLUMNS)
        require(window is not None, "Matching signpost window is unavailable")
        report["system_display"], inside, display_starts = system_display(table, window)
    except DiagnosticError as error:
        report["system_display"] = unavailable(str(error))
    if display_starts is None:
        report["direct_to_display"] = unavailable("System display intervals are unavailable")
    else:
        try:
            report["direct_to_display"] = direct_display(table, inside, window)
        except DiagnosticError as error:
            report["direct_to_display"] = unavailable(str(error))

    try:
        table = load_table(gpu, GPU, GPU_COLUMNS)
        require(window is not None, "Matching signpost window is unavailable")
        report["gpu_busy"] = gpu_busy(table, window)
    except DiagnosticError as error:
        report["gpu_busy"] = unavailable(str(error))

    if swap is not None:
        try:
            table = load_table(swap, SWAP, SWAP_COLUMNS)
            require(display_starts is not None, "System display intervals are unavailable")
            report["swap_corroboration"] = swap_corroboration(
                table, window, display_starts, report["system_display"]["display_name"],
            )
        except DiagnosticError as error:
            report["swap_corroboration"] = unavailable(str(error))

    channels = ["system_display", "direct_to_display", "gpu_busy"]
    if swap is not None:
        channels.append("swap_corroboration")
    supported = sum(report[channel]["status"] == "available" for channel in channels)
    report["status"] = ("available" if supported == len(channels)
                        else "partial" if supported else "unavailable")
    return report


def positive_argument(value, maximum):
    try:
        return raw_integer(value, "argument", 1, maximum)
    except DiagnosticError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toc", required=True, type=Path)
    parser.add_argument("--signposts", required=True, type=Path)
    parser.add_argument("--displayed-surfaces", type=Path)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--swap", type=Path, help="optional independent display-surface-swap export")
    parser.add_argument("--run", required=True, type=lambda text: positive_argument(text, MAX_TIME))
    parser.add_argument("--subsystem", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--pid", required=True, type=lambda text: positive_argument(text, MAX_PID))
    parser.add_argument("--expected-duration-ns", type=lambda text: positive_argument(text, MAX_TIME),
                        help="report difference from this nominal duration without altering the window")
    args = parser.parse_args(argv)
    if not all(value.strip() for value in (args.subsystem, args.name, args.message)):
        parser.error("subsystem, name and message must be non-empty")
    signpost = Signpost(args.subsystem, args.name, args.message, args.pid)
    report = diagnose(args.toc, args.signposts, args.displayed_surfaces, args.gpu, args.run, signpost,
                      swap=args.swap, expected_duration_ns=args.expected_duration_ns)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "available" else 1


if __name__ == "__main__":
    sys.exit(main())
