"""Regression checks with tiny synthetic single-table xctrace exports."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.sax.saxutils import escape

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))

import evidence
import trace_diagnostic as diagnostic

SIGNPOSTS = "OSSignpostIntervals"
DISPLAY = "displayed-surfaces-interval"
GPU = "metal-gpu-intervals"
SWAP = "display-surface-swap"
COLUMNS = {
    SIGNPOSTS: [("start", "start-time"), ("duration", "duration"), ("name", "signpost-name"),
                ("subsystem", "subsystem"), ("process", "process"), ("end-process", "process"),
                ("start-message", "os-log-metadata")],
    DISPLAY: [("start", "start-time"), ("cpu-to-display-latency", "duration"), ("duration", "duration"),
              ("display-name", "display-name"), ("surface-id", "uint64"), ("event-label", "narrative"),
              ("category", "display-event-name"), ("event-depth", "metal-nesting-level"),
              ("direct-to-display", "boolean"), ("resolution", "size-in-pixels")],
    GPU: [("start", "start-time"), ("start-latency", "duration"), ("channel-name", "gpu-channel-name"),
          ("duration", "duration"), ("event-depth", "metal-nesting-level"), ("state", "gpu-state"),
          ("process", "process")],
    SWAP: [("timestamp", "start-time"), ("delay", "start-time"), ("display-name", "display-name"),
           ("swap-id", "displayed-surface-swap"), ("surface-id", "displayed-surface-swap")],
}
TOC_TABLES = "".join(f'<table schema="{schema}"/>' for schema in COLUMNS)
TOC_RUN_BODY = f"<info><summary><duration>0.000000250</duration></summary></info><data>{TOC_TABLES}</data>"
TOC = f'<trace-toc><run number="1">{TOC_RUN_BODY}</run><run number="7">{TOC_RUN_BODY}</run></trace-toc>'
TARGET = diagnostic.Signpost("com.example.bench", "Measure", "session", 42)
SENTINEL = "<sentinel/>"


def tagged(tag, value, attributes=""):
    return f"<{tag}{attributes}>{escape(str(value))}</{tag}>"


def record(*fields):
    return "<row>" + "".join(fields) + "</row>"


def export(schema, rows):
    index = list(COLUMNS).index(schema) + 1
    columns = "".join(f"<col><mnemonic>{key}</mnemonic><engineering-type>{tag}</engineering-type></col>"
                      for key, tag in COLUMNS[schema])
    return (f'<trace-query-result><node xpath="//trace-toc[1]/run[2]/data[1]/table[{index}]">'
            f'<schema name="{schema}">{columns}</schema>{"".join(rows)}</node></trace-query-result>')


def signpost(start=20, duration=80, pid=42, end_pid=42, message=None, identifier=1,
             name="Measure", subsystem="com.example.bench"):
    process = f'<process id="{identifier}" fmt="irrelevant"><pid>{pid}</pid></process>'
    if end_pid == pid:
        end_process = f'<process ref="{identifier}"/>'
    elif end_pid is None:
        end_process = SENTINEL
    else:
        end_process = f"<process><pid>{end_pid}</pid></process>"
    if message is None:
        message = '<os-log-metadata fmt="formatter is ignored"><string>session</string></os-log-metadata>'
    return record(tagged("start-time", start, ' fmt="wrong"'),
                  tagged("duration", duration) if duration is not None else SENTINEL,
                  tagged("signpost-name", name) if name is not None else SENTINEL,
                  tagged("subsystem", subsystem) if subsystem is not None else SENTINEL,
                  process, end_process, message)


def label(surface, sequence, pid='<process ref="17"/>'):
    return ("<narrative><narrative-text>ignored prose</narrative-text>"
            f"<uint64>{surface}</uint64>{pid}<uint64>{sequence}</uint64>"
            f"<uint64>{surface}</uint64></narrative>")


def display_row(start, duration, surface, sequence, *, direct=1, narrative=None, display="Local"):
    if narrative is None:
        narrative = label(surface, sequence)
    return record(tagged("start-time", start), tagged("duration", 999), tagged("duration", duration),
                  tagged("display-name", display), tagged("uint64", surface), narrative,
                  tagged("display-event-name", "Display"), tagged("metal-nesting-level", 0),
                  tagged("boolean", direct), tagged("size-in-pixels", "1206 2622"))


def display_rows():
    pid = '<process id="17"><pid ref="15"/><device-session>TODO</device-session></process>'
    return [
        display_row(10, 20, 7, 1, narrative=label(7, 1, pid)),
        display_row(30, 20, 7, 3, narrative=label(7, 3).replace("<narrative>", '<narrative id="25">')),
        display_row(50, 30, 8, 5),
        display_row(80, 30, 7, 6),
        # The process above contains a nested forward PID reference.
        display_row(110, 20, 7, 7, narrative=label(7, 7).replace(
            '<process ref="17"/>', '<process><pid id="15" fmt="99">42</pid></process>')),
    ]


def gpu_row(start, end, *, pid='<process ref="9"/>', depth=0, state="Active", channel="Fragment"):
    return record(tagged("start-time", start), tagged("duration", 999), tagged("gpu-channel-name", channel),
                  tagged("duration", end - start), tagged("metal-nesting-level", depth),
                  tagged("gpu-state", state) if state else SENTINEL, pid)


def gpu_rows():
    return [
        gpu_row(10, 40, pid='<process id="9"><pid>42</pid></process>', channel="Vertex"),
        gpu_row(35, 65),
        gpu_row(60, 95, pid="<process><pid>99</pid></process>"),
        gpu_row(70, 85, pid=SENTINEL),
        gpu_row(80, 90, state="Idle"),
        gpu_row(90, 115),
        gpu_row(20, 100, depth=1),
        gpu_row(0, 20),
        gpu_row(100, 120),
    ]


def swap_row(timestamp, surface, display="Local"):
    return record(tagged("start-time", timestamp), tagged("start-time", 990), tagged("display-name", display),
                  tagged("displayed-surface-swap", 999), tagged("displayed-surface-swap", surface))


class TraceDiagnosticTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.toc = self.write("toc", TOC)
        self.signposts = self.write(SIGNPOSTS, export(SIGNPOSTS, [signpost()]))
        self.display = self.write(DISPLAY, export(DISPLAY, display_rows()))
        self.gpu = self.write(GPU, export(GPU, gpu_rows()))
        self.swap = self.write(SWAP, export(SWAP, [swap_row(30, 7), swap_row(50, 8), swap_row(80, 7)]))

    def write(self, name, content):
        path = self.root / f"{name}.xml"
        path.write_text(content, encoding="utf-8")
        return path

    def report(self, **overrides):
        args = dict(toc=self.toc, signposts=self.signposts, display=self.display, gpu=self.gpu,
                    swap=self.swap, run=7, signpost=TARGET, expected_duration_ns=75)
        return diagnostic.diagnose(**(args | overrides))

    def test_full_diagnostic_preserves_window_and_complete_interval_coverage(self):
        result = self.report()
        self.assertEqual(result["status"], "available")
        self.assertFalse(result["qualifies"])
        self.assertEqual(result["schema"], "w3d-unreal-ios/trace-diagnostic/1")
        self.assertEqual(result["export_binding"], "operator_declared")
        self.assertEqual(result["run"], 7)
        self.assertEqual(result["xml_sha256"][GPU], sha256(self.gpu.read_bytes()).hexdigest())
        self.assertEqual(result["window"], {
            "status": "available", "start_ns": 20, "end_ns": 100, "duration_ns": 80,
            "expected_duration_ns": 75, "duration_difference_ns": 5,
        })
        display = result["system_display"]
        self.assertEqual((display["start_count"], display["interval_count"]), (3, 2))
        self.assertEqual(display["interval_coverage_ns"], 50)
        self.assertEqual((display["excluded_head_ns"], display["excluded_tail_ns"]), (10, 20))
        self.assertEqual((display["trace_coverage_excess_before_ns"], display["trace_coverage_excess_after_ns"]),
                         (10, 10))
        self.assertAlmostEqual(display["interval_ms"]["max"], 30 / 1_000_000)
        self.assertEqual(result["direct_to_display"]["direct_rows"], 3)
        self.assertEqual(result["direct_to_display"]["structurally_corroborated_rows"], 3)
        self.assertEqual(result["swap_corroboration"]["matched_switches"], 3)
        self.assertEqual(result["gpu_busy"], {
            "status": "available", "table_rows": 9, "target_active_rows": 3, "target_gpu_busy_ns": 55,
            "unattributed_active_rows": 1, "other_pid_active_rows": 1,
        })

    def test_same_name_other_pid_and_other_session_do_not_replace_explicit_match(self):
        alternate = '<os-log-metadata><string>other session</string></os-log-metadata>'
        lookalikes = [signpost(pid=99, end_pid=99, identifier=2), signpost(message=alternate, identifier=3),
                      signpost(name="Measure-extra", identifier=4), signpost(subsystem="com.example.bench2", identifier=5)]
        self.write(SIGNPOSTS, export(SIGNPOSTS, [signpost(), *lookalikes]))
        self.assertEqual(self.report()["window"]["start_ns"], 20)

    def test_duplicate_mixed_truncated_private_or_wrong_session_and_abnormal_windows(self):
        cases = [
            [signpost(), signpost(start=30, identifier=2)],
            [signpost(end_pid=99)], [signpost(end_pid=None)], [signpost(duration=None)],
            [signpost(duration=0)], [signpost(start="-1")], [signpost(start=200, duration=80)],
            [signpost(name=None)],
            [signpost(message='<os-log-metadata fmt="session"><string>&lt;private&gt;</string></os-log-metadata>')],
            [signpost(message='<os-log-metadata><string>session-suffix</string></os-log-metadata>')],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                self.write(SIGNPOSTS, export(SIGNPOSTS, rows))
                report = self.report()
                self.assertEqual(report["status"], "unavailable")
                self.assertNotIn("target_gpu_busy_ns", report["gpu_busy"])
                self.assertNotIn("start_ns", report["window"])
                self.assertEqual(len(report["xml_sha256"]), 5)

    def test_wrong_run_and_wrong_table_position_are_rejected(self):
        self.assertEqual(self.report(run=9)["toc"]["status"], "unavailable")
        report = self.report(run=1)
        self.assertEqual(report["toc"]["status"], "available")
        self.assertIn("XPath", report["window"]["reason"])
        self.write("toc", TOC.replace(TOC_TABLES, TOC_TABLES + '<table schema="metal-gpu-intervals"/>'))
        self.assertIn("ambiguous", self.report()["gpu_busy"]["reason"])

    def test_non_direct_or_mixed_pid_keeps_system_series_and_never_joins_subsets(self):
        rows = display_rows()
        for middle in [
            display_row(50, 30, 8, 5, direct=0, narrative="<narrative><uint64>8</uint64></narrative>"),
            display_row(50, 30, 8, 5, narrative=label(8, 5, "<process><pid>99</pid></process>")),
            display_row(50, 30, 8, 5, narrative=label(99, 5)),
            display_row(50, 30, 8, 5, narrative='<narrative fmt="Direct to Display (42)"><uint64>8</uint64></narrative>'),
        ]:
            with self.subTest(middle=middle):
                self.write(DISPLAY, export(DISPLAY, [*rows[:2], middle, *rows[3:]]))
                result = self.report()
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["system_display"]["interval_coverage_ns"], 50)
                self.assertEqual(result["system_display"]["interval_count"], 2)
                self.assertEqual(result["direct_to_display"]["status"], "unavailable")
                self.assertEqual(result["gpu_busy"]["target_gpu_busy_ns"], 55)

    def test_nested_top_level_narrative_reference_is_resolved(self):
        rows = display_rows()
        # A visible switch references a narrative defined after the measurement window.
        rows[-1] = rows[-1].replace('<narrative>', '<narrative id="26">')
        forward = '<narrative ref="26"/>'
        rows[2] = display_row(50, 30, 7, 5, narrative=forward)
        rows[3] = display_row(80, 30, 7, 9)
        self.write(DISPLAY, export(DISPLAY, rows))
        self.write(SWAP, export(SWAP, [swap_row(30, 7), swap_row(50, 7), swap_row(80, 7)]))
        self.assertEqual(self.report()["direct_to_display"]["structurally_corroborated_rows"], 3)

    def test_hole_overlap_multidisplay_or_missing_boundary_fails_display_only(self):
        rows = display_rows()
        for bad in [
            [*rows[:2], display_row(51, 29, 8, 5), *rows[3:]],
            [*rows[:2], display_row(49, 31, 8, 5), *rows[3:]],
            [*rows[:2], display_row(50, 30, 8, 5, display="Other"), *rows[3:]],
            rows[:3] + rows[4:],
        ]:
            with self.subTest(rows=bad):
                self.write(DISPLAY, export(DISPLAY, bad))
                result = self.report()
                self.assertEqual(result["system_display"]["status"], "unavailable")
                self.assertEqual(result["gpu_busy"]["target_gpu_busy_ns"], 55)

    def test_one_missing_gpu_table_or_unknown_state_never_becomes_zero(self):
        result = self.report(gpu=None)
        self.assertEqual(result["status"], "partial")
        self.assertNotIn(GPU, result["xml_sha256"])
        self.assertNotIn("target_gpu_busy_ns", result["gpu_busy"])
        rows = gpu_rows()
        for bad in [[], rows + [gpu_row(20, 21, state=None)], rows + [gpu_row(20, 21, state="Unknown")],
                    [gpu_row(20, 21, pid=SENTINEL)]]:
            with self.subTest(rows=bad):
                self.write(GPU, export(GPU, bad))
                result = self.report()
                self.assertNotIn("target_gpu_busy_ns", result["gpu_busy"])
                self.assertEqual(result["gpu_busy"]["status"], "unavailable")
                self.assertEqual(result["system_display"]["status"], "available")

    def test_invalid_table_schema_ambiguous_nodes_and_damaged_references(self):
        base = export(GPU, gpu_rows())
        node = base.removeprefix("<trace-query-result>").removesuffix("</trace-query-result>")
        cyclic = base.replace('<pid>42</pid>', '<pid>42</pid><process ref="9"/>', 1)
        damaged = [
            base.replace('ref="9"', 'ref="999"', 1),
            base.replace('<pid>42</pid>', '<pid id="9">42</pid>', 1),
            base.replace('<duration>999</duration>', '<duration ref="9"/>', 1),
            base.replace("start-latency", "duration", 1),
            base.replace('<process ref="9"/>', '<sentinel id="100"/>', 1),
            cyclic,
            f"<trace-query-result>{node}{node}</trace-query-result>",
        ]
        for bad in damaged:
            with self.subTest(bad=bad):
                self.write(GPU, bad)
                result = self.report()
                self.assertEqual(result["gpu_busy"]["status"], "unavailable")
                self.assertEqual(result["system_display"]["status"], "available")

    def test_bounded_xml_is_never_partially_sampled(self):
        for limit, maximum in (("MAX_XML_BYTES", 100), ("MAX_ELEMENTS", 50), ("MAX_ROWS", 2), ("MAX_IDS", 0)):
            with self.subTest(limit=limit), patch.object(diagnostic, limit, maximum):
                result = self.report()
                self.assertEqual(result["gpu_busy"]["status"], "unavailable")
                self.assertNotIn("target_gpu_busy_ns", result["gpu_busy"])
        self.write(GPU, '<!DOCTYPE trace-query-result [<!ENTITY x "injected">]>' + export(GPU, gpu_rows()))
        result = self.report()
        self.assertIn("DTD", result["gpu_busy"]["reason"])
        self.assertIn(GPU, result["xml_sha256"])

    def test_swap_mismatch_is_separate_and_does_not_change_system_or_direct_results(self):
        for rows, reason in [
            ([swap_row(30, 7), swap_row(50, 8), swap_row(80, 8)], "timestamps and surface IDs"),
            ([swap_row(t, s, "Different") for t, s in ((30, 7), (50, 8), (80, 7))], "display identity"),
        ]:
            with self.subTest(reason=reason):
                self.write(SWAP, export(SWAP, rows))
                result = self.report()
                self.assertIn(reason, result["swap_corroboration"]["reason"])
                self.assertEqual(result["system_display"]["status"], "available")
                self.assertEqual(result["direct_to_display"]["status"], "available")
        self.assertEqual(self.report(swap=None)["status"], "available")

    def test_known_builtin_display_labels_are_comparable_in_separate_exports(self):
        self.write(DISPLAY, export(DISPLAY, display_rows()).replace(">Local<", ">Built-In Display 1<"))
        self.write(SWAP, export(SWAP, [swap_row(t, s, "Built-In Display") for t, s in ((30, 7), (50, 8), (80, 7))]))
        self.assertEqual(self.report()["swap_corroboration"]["status"], "available")

    def test_diagnostic_cannot_be_used_as_comparator_sample_export(self):
        report = self.report()
        self.assertTrue({"frames", "phys_footprint_bytes", "method"}.isdisjoint(report))
        with self.assertRaisesRegex(ValueError, "Invalid sample export fields"):
            evidence.sample_metrics(report, 10, 60, "a" * 64)

    def test_cli_distinguishes_available_partial_and_invalid_arguments(self):
        args = [sys.executable, "-B", str(SUITE / "trace_diagnostic.py"), "--run", "7",
                "--subsystem", TARGET.subsystem, "--name", TARGET.name, "--message", TARGET.message,
                "--pid", str(TARGET.pid), "--toc", str(self.toc), "--signposts", str(self.signposts),
                "--displayed-surfaces", str(self.display)]
        complete = subprocess.run([*args, "--gpu", str(self.gpu)], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(complete.stdout)["status"], "available")
        partial = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(partial.returncode, 1)
        self.assertEqual(json.loads(partial.stdout)["status"], "partial")
        invalid = subprocess.run([*args, "--run", "0"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(invalid.stdout, "")


if __name__ == "__main__":
    unittest.main()
