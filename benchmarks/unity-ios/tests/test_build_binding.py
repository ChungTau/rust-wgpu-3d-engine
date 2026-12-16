"""Tests for binding the visual-equivalence gate to builds and scenes (schema 3), the engine-input
dirtiness rule, XCFramework stamps for --skip-xcframework, baseline labels of an unregistered HEAD,
and Time Profiler CPU time that was not measured."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "build", "deploy", "capture", "reporting"):
    sys.path.insert(0, str(BENCH_ROOT / "scripts" / sub))
sys.path.insert(0, str(BENCH_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_rust_ios  # noqa: E402
import build_unity_ios  # noqa: E402
import cli  # noqa: E402
import compare  # noqa: E402
import deploy_ios  # noqa: E402
import generate_report  # noqa: E402
import image_compare  # noqa: E402
import parse_xctrace  # noqa: E402
from test_gates_and_provenance import GATE_SPEC, _write_shots  # noqa: E402
from test_stats_and_schema import SYNTHETIC_RUST_BUILD, SYNTHETIC_RUST_CAPTURE, _synthetic_run  # noqa: E402

SHA_A = "a" * 40
SHA_B = "b" * 40


def _summary(sha: str = SHA_B, dirty: bool = False, provenance: str = "built", baseline: str = "B1", **extra: object) -> dict:
    out = {
        "built_utc": "2026-01-02T00:00:00+00:00",
        "baseline_id": baseline,
        "baseline_registered": True,
        "baseline_sha": sha,
        "engine_inputs_identical_to_baseline": True,
        "engine_crate_version": "0.1.0",
        "git": {"sha": sha, "engine_dirty": dirty, "engine_dirty_paths": ["crates/x.rs"] if dirty else [], "suite_dirty": False},
        "xcframework": {"profile": "dist-naga-z", "profile_source": "--release", "provenance": provenance, "lto_check": {"status": "passed"}},
        "provisional_reasons": [],
        "builds": [
            {"scheme": "WGPU3DBenchShell", "configuration": "Release", "app_fingerprint": "d" * 64},
            {"scheme": "WGPU3DBench", "configuration": "Release", "app_fingerprint": SYNTHETIC_RUST_CAPTURE["app_fingerprint"]},
        ],
    }
    out.update(extra)
    return out


def _pair(n: int = 1, scene: str = "S02", density: str = "default") -> tuple[list[dict], list[dict]]:
    r = [_synthetic_run(f"r{i}", "rust", pair_id=f"p{i}") for i in range(n)]
    u = [_synthetic_run(f"u{i}", "unity", pair_id=f"p{i}") for i in range(n)]
    for run in r + u:
        run["scenario"], run["scene_density"] = scene, density
    return r, u


def _bound_gate(rust_run: dict, unity_run: dict, density: str | None = None) -> dict:
    return {
        "status": "PASS",
        "reason": "equivalent",
        "binding": {
            "rust_build": image_compare.rust_build_identity(rust_run["build"]),
            "unity_build": image_compare.unity_build_identity(unity_run),
            "rust_capture": image_compare.rust_capture_identity(SYNTHETIC_RUST_CAPTURE),
            "scene_manifest_hash": rust_run["scene_manifest_hash"],
            "density": density or rust_run["scene_density"],
        },
    }


def _git(repo: Path, *args: str) -> str:
    cfg = ["-c", "user.name=bench", "-c", "user.email=bench@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    return subprocess.run(["git", *cfg, *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], msg: str) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class TestGateBinding(unittest.TestCase):
    """Issue 1: a PASS gate unlocks only comparisons of the builds and scene it was made from."""

    def _doc(self, tmp: Path, rust_build: dict | None, unity_build: dict | None, hashes: dict | None, capture: dict | None = SYNTHETIC_RUST_CAPTURE) -> dict:
        colors = {1: (200, 80, 40), 2: (40, 200, 80)}
        return image_compare.validate_images(
            _write_shots(tmp / "rust", colors),
            _write_shots(tmp / "unity", colors),
            GATE_SPEC,
            rust_baseline="B1",
            path_root=tmp,
            rust_build=rust_build,
            unity_build=unity_build,
            manifest_hashes=hashes,
            rust_capture=image_compare.rust_capture_identity(capture) if capture is not None else None,
        )

    def _load(self, tmp: Path, doc: dict, density: str = "default") -> dict:
        path = tmp / "visual-equivalence-b1.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return image_compare.load_visual_gate(path, "S02", density, "B1", GATE_SPEC)

    def test_gate_file_records_and_returns_binding(self) -> None:
        r, u = _pair()
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            rb = image_compare.rust_build_identity(r[0]["build"])
            ub = image_compare.unity_build_identity(u[0])
            doc = self._doc(tmp, rb, ub, {"S02": "abc123"})
            self.assertEqual(doc["schema_version"], "3.2.0")
            self.assertEqual(
                doc["provenance"],
                {
                    "rust_build": rb,
                    "unity_build": ub,
                    "unity_builds": {"forward": ub},
                    "rust_capture": image_compare.rust_capture_identity(SYNTHETIC_RUST_CAPTURE),
                    "unity_capture": image_compare.unity_capture_identity(),
                },
            )
            self.assertEqual(doc["scenes"]["S02"]["scene_manifest_hash"], "abc123")
            self.assertEqual(image_compare.validate_equivalence_document(doc), [])
            gate = self._load(tmp, doc)
            self.assertEqual(gate["status"], "PASS")
            self.assertEqual(gate["binding"]["rust_build"]["git_sha"], SHA_B)
            comp = compare.compare_paired_runs(r, u, visual_gate=gate)
            self.assertEqual(comp["status"], "PASS")
            self.assertTrue(comp["headline_valid"])

    def test_v2_gate_rejected_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            doc = self._doc(tmp, None, None, None)
            v2 = copy.deepcopy(doc)
            v2["schema_version"] = "2.0.0"
            del v2["provenance"]
            for entry in v2["scenes"].values():
                del entry["scene_manifest_hash"]
            gate = self._load(tmp, v2)
            self.assertEqual(gate["status"], "SCHEMA_ERROR")
            self.assertIn("predates build binding", gate["reason"])
            r, u = _pair()
            self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=gate)["status"], "INVALID")
            # A 3.x document without its provenance is malformed, not unbound.
            broken = copy.deepcopy(doc)
            del broken["provenance"]
            self.assertEqual(self._load(tmp, broken)["status"], "SCHEMA_ERROR")

    def test_unidentified_gate_unlocks_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            gate = self._load(tmp, self._doc(tmp, None, None, None))
            self.assertEqual(gate["status"], "PASS")  # the images pass ...
            r, u = _pair()
            comp = compare.compare_paired_runs(r, u, visual_gate=gate)
            self.assertEqual(comp["status"], "INVALID")  # ... but bind to no build
            self.assertIn("not identified", comp["reason"])
            self.assertIn("no scene manifest hash", comp["reason"])
            # A PASS without any binding (not read from a schema 3 file) is rejected too.
            bare = {"status": "PASS", "reason": "equivalent"}
            self.assertIn("no build binding", compare.compare_paired_runs(r, u, visual_gate=bare)["reason"])

    def test_runs_of_other_builds_or_scenes_rejected(self) -> None:
        r, u = _pair(2)
        gate = _bound_gate(r[0], u[0])
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=gate)["status"], "PASS")
        cases = {
            "rust sha": lambda rr, uu: rr[1]["build"].update(git_sha=SHA_A),
            "rust profile": lambda rr, uu: rr[1]["build"].update(xcframework_profile="release"),
            "rust dirty": lambda rr, uu: rr[1]["build"].update(git_dirty=True),
            "rust unverified xcframework": lambda rr, uu: rr[1]["build"].update(xcframework_provenance="unverified"),
            "rust no build": lambda rr, uu: rr[1].pop("build"),
            "unity build": lambda rr, uu: uu[1]["build"].update(build_id="e" * 64),
            "unity legacy": lambda rr, uu: uu[1].pop("build"),
            "unity version": lambda rr, uu: uu[1].update(engine_version="6000.8.0f1-urp17.8.0"),
        }
        for name, mutate in cases.items():
            rr, uu = copy.deepcopy(r), copy.deepcopy(u)
            mutate(rr, uu)
            comp = compare.compare_paired_runs(rr, uu, visual_gate=gate)
            self.assertEqual(comp["status"], "INVALID", name)
            self.assertIn("not bound to these runs", comp["reason"], name)
        rr, uu = copy.deepcopy(r), copy.deepcopy(u)
        for run in rr + uu:
            run["scene_manifest_hash"] = "other"
        comp = compare.compare_paired_runs(rr, uu, visual_gate=gate)
        self.assertEqual(comp["status"], "INVALID")
        self.assertIn("scene manifest hash", comp["reason"])

    def test_dirty_build_binds_to_that_build_only(self) -> None:
        r, u = _pair()
        r[0]["build"]["git_dirty"] = True
        gate = _bound_gate(r[0], u[0])
        self.assertEqual(gate["binding"]["rust_build"]["build_instance"], SYNTHETIC_RUST_BUILD["built_utc"])
        self.assertEqual(compare.compare_paired_runs(r, u, visual_gate=gate)["status"], "PROVISIONAL")
        rebuilt = copy.deepcopy(r)
        rebuilt[0]["build"]["built_utc"] = "2026-02-01T00:00:00+00:00"  # same SHA, another dirty build
        self.assertEqual(compare.compare_paired_runs(rebuilt, u, visual_gate=gate)["status"], "INVALID")

    def test_ungated_density_still_needs_the_gate_builds(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            r, u = _pair()
            doc = self._doc(tmp, image_compare.rust_build_identity(r[0]["build"]), image_compare.unity_build_identity(u[0]), {"S02": "abc123"})
            gate = self._load(tmp, doc, density="2x")
            self.assertEqual(gate["status"], "NOT_DEFINED")
            r2, u2 = _pair(density="2x")
            for run in r2 + u2:
                run["scene_manifest_hash"] = "hash-of-2x"  # another density: no manifest check
            self.assertEqual(compare.compare_paired_runs(r2, u2, visual_gate=gate)["status"], "PROVISIONAL")
            r2[0]["build"]["git_sha"] = SHA_A
            self.assertEqual(compare.compare_paired_runs(r2, u2, visual_gate=gate)["status"], "INVALID")
        # A scene with no gate at all has nothing to bind.
        r3, u3 = _pair(scene="S03", density="10000")
        nd = {"status": "NOT_DEFINED", "reason": "no gate"}
        self.assertEqual(compare.compare_paired_runs(r3, u3, visual_gate=nd)["status"], "PROVISIONAL")

    def test_report_rejects_gate_of_other_build(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            r, u = _pair()
            r[0]["baseline_id"], u[0]["baseline_id"] = "B1", "U0"
            for rec in r + u:
                d = root / "runs" / rec["run_id"]
                d.mkdir(parents=True)
                (d / "measurements.json").write_text(json.dumps(rec), encoding="utf-8")
            other = copy.deepcopy(r[0]["build"])
            other["git_sha"] = SHA_A
            doc = self._doc(root / "shots", image_compare.rust_build_identity(other), image_compare.unity_build_identity(u[0]), {"S02": "abc123"})
            (root / "comparisons").mkdir()
            gate_file = root / "comparisons" / "visual-equivalence-b1.json"
            gate_file.write_text(json.dumps(doc), encoding="utf-8")
            saved = generate_report.SUITE_SPEC
            spec_path = root / "suite-spec.json"
            spec_path.write_text(json.dumps({"visual_equivalence": GATE_SPEC}), encoding="utf-8")
            generate_report.SUITE_SPEC = spec_path
            try:
                rep = generate_report.generate_report(out_root=root)
                row = rep["paired_render_rows"][0]
                self.assertEqual(row["visual_gate"], "MISMATCH")
                self.assertIn("not bound", row["visual_gate_reason"])
                self.assertFalse(rep["headline_valid"])
                # Rebound to the runs' own build: the row is a headline row.
                doc["provenance"]["rust_build"] = image_compare.rust_build_identity(r[0]["build"])
                gate_file.write_text(json.dumps(doc), encoding="utf-8")
                rep = generate_report.generate_report(out_root=root)
                self.assertEqual(rep["paired_render_rows"][0]["visual_gate"], "PASS")
                self.assertTrue(rep["headline_valid"])
                self.assertIn("bound to Rust `bbbbbbbbbbbb`", (root / "reports" / "phase0-report.md").read_text(encoding="utf-8"))
            finally:
                generate_report.SUITE_SPEC = saved

    def test_validate_images_takes_identities_from_build_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            rust_path, unity_path = tmp / "rust-build-summary.json", tmp / "unity-build-summary.json"
            rust_path.write_text(json.dumps(_summary()), encoding="utf-8")
            unity_path.write_text(
                json.dumps(
                    {
                        "frozen_config": {"unity_version": "6000.7.0f1", "urp_version": "17.7.0"},
                        "builds": [{"name": "UnityBench", "app_fingerprint": "c" * 64}, {"name": "UnityBenchShell", "app_fingerprint": "d" * 64}],
                    }
                ),
                encoding="utf-8",
            )
            rb, ub, warnings = cli.gate_build_identities("B1", rust_path, unity_path)
            self.assertEqual(warnings, [])
            self.assertEqual((rb["git_sha"], rb["xcframework_profile"], rb["engine_dirty"], rb["xcframework_verified"]), (SHA_B, "dist-naga-z", False, True))
            self.assertEqual(ub, {"engine_version": "6000.7.0f1-urp17.7.0", "build_configuration": "Release-IL2CPP-ARM64", "build_id": "c" * 64})
            # --baseline must name the build that took the screenshots.
            with self.assertRaises(RuntimeError):
                cli.gate_build_identities("B0", rust_path, unity_path)
            # Summaries that cannot identify a build: unknown identities and warnings, no error.
            rust_path.write_text(json.dumps({"baseline_id": "B1", "git_head": "2b27ad8"}), encoding="utf-8")
            unity_path.write_text(json.dumps({"builds": [{"name": "UnityBench"}]}), encoding="utf-8")
            rb, ub, warnings = cli.gate_build_identities("B1", rust_path, unity_path)
            self.assertEqual(rb["git_sha"], "unknown")
            self.assertEqual(ub["build_id"], "unknown")
            self.assertEqual(len(warnings), 2)

    def test_scene_manifest_hash_read_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "S09_1x"
            d.mkdir()
            (d / "manifest.json").write_text(json.dumps({"asset_hashes": {"manifest_content_sha256": "9" * 64}}), encoding="utf-8")
            self.assertEqual(image_compare.scene_manifest_hash(Path(t), "S09", "1x"), "9" * 64)
            self.assertEqual(image_compare.scene_manifest_hash(Path(t), "S02", "default"), "unknown")

    def test_unity_app_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            app = Path(t) / "unity.app"
            (app / "Data").mkdir(parents=True)
            (app / "unity").write_bytes(b"exe")
            (app / "Data" / "level0").write_bytes(b"scene")
            first = build_unity_ios.app_fingerprint(app)
            self.assertEqual(first, build_unity_ios.app_fingerprint(app))
            (app / "Data" / "level0").write_bytes(b"other scene")
            self.assertNotEqual(first, build_unity_ios.app_fingerprint(app))
            self.assertIsNone(build_unity_ios.app_fingerprint(Path(t) / "missing.app"))


class TestEngineInputs(unittest.TestCase):
    """Issue 2 (dirtiness) and the post-merge baseline label."""

    def test_engine_input_rule(self) -> None:
        engine = ["crates/engine-render/src/lib.rs", "include/w3d_engine.h", "swift/Sources/WGPU3DEngine/Engine.swift", "vendor/x/y.c",
                  "shaders/pbr.wgsl", "Cargo.toml", "Cargo.lock", "Package.swift", "tools/build/build-xcframework.sh",
                  "rust-toolchain.toml", "rust-toolchain", ".cargo/config.toml", "./crates/a.rs"]
        other = ["CHANGELOG.md", "README.md", "docs/performance.md", "benchmarks/unity-ios/README.md", "tools/release/prepare-release.sh",
                 "examples/ios-demo/App.swift", "crates", "docs/rust-toolchain.md", "out/x.json"]
        for path in engine:
            self.assertTrue(build_rust_ios.is_engine_input(path), path)
        for path in other:
            self.assertFalse(build_rust_ios.is_engine_input(path), path)

    def test_git_provenance_counts_engine_inputs_only(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t)
            _git(repo, "init", "-q")
            sha = _commit(repo, {"Cargo.toml": "[workspace]\n", "CHANGELOG.md": "# c\n", "crates/a.rs": "fn a() {}\n", "benchmarks/b.py": "x = 1\n"}, "base")
            clean = build_rust_ios.git_provenance(repo)
            self.assertEqual((clean["sha"], clean["engine_dirty"], clean["suite_dirty"]), (sha, False, False))
            (repo / "CHANGELOG.md").write_text("# c\n- more\n", encoding="utf-8")
            (repo / "docs").mkdir()
            (repo / "docs" / "new.md").write_text("doc\n", encoding="utf-8")
            (repo / "benchmarks" / "b.py").write_text("x = 2\n", encoding="utf-8")
            docs_only = build_rust_ios.git_provenance(repo)
            self.assertFalse(docs_only["engine_dirty"])  # CHANGELOG/docs/benchmarks do not count
            self.assertTrue(docs_only["suite_dirty"])
            (repo / "crates" / "new.rs").write_text("fn n() {}\n", encoding="utf-8")  # untracked engine input
            dirty = build_rust_ios.git_provenance(repo)
            self.assertTrue(dirty["engine_dirty"])
            self.assertEqual(dirty["engine_dirty_paths"], ["crates/new.rs"])

    def test_post_merge_head_needs_explicit_verified_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t)
            _git(repo, "init", "-q")
            b1 = _commit(repo, {"Cargo.toml": "[workspace]\n", "crates/a.rs": "fn a() {}\n"}, "B1")
            spec = repo / "spec.json"
            spec.write_text(json.dumps({"rust_baselines": {"_comment": "x", "B0": SHA_A, "B1": b1}}), encoding="utf-8")

            def changes(base: str) -> list[str] | None:
                return build_rust_ios.engine_input_changes(base, repo=repo)

            self.assertEqual(build_rust_ios.resolve_build_baseline(b1, None, spec, changes)["baseline_id"], "B1")
            # The suite merged on top of B1: benchmarks and CHANGELOG only.
            merged = _commit(repo, {"benchmarks/unity-ios/x.py": "x = 1\n", "CHANGELOG.md": "- suite\n"}, "merge suite")
            with self.assertRaises(RuntimeError) as err:
                build_rust_ios.resolve_build_baseline(merged, None, spec, changes)
            self.assertIn("--baseline-id B1", str(err.exception))
            label = build_rust_ios.resolve_build_baseline(merged, "B1", spec, changes)
            self.assertEqual(
            label,
            {"baseline_id": "B1", "baseline_registered": False, "baseline_sha": b1, "baseline_source": "suite-spec", "engine_inputs_identical_to_baseline": True},
        )
            # B0 is not in this clone: cannot be verified, refused.
            with self.assertRaises(RuntimeError):
                build_rust_ios.resolve_build_baseline(merged, "B0", spec, changes)
            # An engine change after B1: not B1 any more, whatever the flag says.
            changed = _commit(repo, {"crates/a.rs": "fn a() { 1; }\n"}, "engine change")
            with self.assertRaises(RuntimeError) as err:
                build_rust_ios.resolve_build_baseline(changed, "B1", spec, changes)
            self.assertIn("crates/a.rs", str(err.exception))
            with self.assertRaises(RuntimeError) as err:
                build_rust_ios.resolve_build_baseline(changed, None, spec, changes)
            self.assertIn("register-baseline", str(err.exception))

    def test_unverified_baseline_label_is_provisional(self) -> None:
        info = deploy_ios.rust_build_info(_summary(baseline_registered=False, engine_inputs_identical_to_baseline=False))
        self.assertTrue(info["provisional"])
        ok = deploy_ios.rust_build_info(_summary(baseline_registered=False, engine_inputs_identical_to_baseline=True))
        self.assertFalse(ok["provisional"])


class TestXcframeworkStamp(unittest.TestCase):
    """Issue 2: --skip-xcframework is labelled from the stamp of the build that made it."""

    def _xcf(self, root: Path, device: bytes = b"device", sim: bytes = b"sim") -> Path:
        for rel, data in (("ios-arm64/libWGPU3DEngineFFI.a", device), ("ios-arm64_x86_64-simulator/libWGPU3DEngineFFI.a", sim)):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        return root

    def test_stamp_ties_archives_to_head(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            xcf = self._xcf(Path(t) / "X.xcframework")
            archives = build_rust_ios.xcframework_archive_hashes(xcf)
            self.assertEqual(sorted(archives), ["ios-arm64/libWGPU3DEngineFFI.a", "ios-arm64_x86_64-simulator/libWGPU3DEngineFFI.a"])
            git = {"sha": SHA_B, "engine_dirty": False, "engine_dirty_paths": []}
            stamp = build_rust_ios.make_xcframework_stamp(git, "dist-naga-z", archives)
            path = Path(t) / "stamp.json"
            path.write_text(json.dumps(stamp), encoding="utf-8")
            stamp = build_rust_ios.read_xcframework_stamp(path)
            self.assertEqual(build_rust_ios.verify_xcframework_stamp(stamp, SHA_B, archives), [])
            reused = build_rust_ios.reused_xcframework(git, stamp, archives, allow_unverified=False)
            self.assertEqual((reused["provenance"], reused["profile"], reused["built_from_sha"]), ("stamp-verified", "dist-naga-z", SHA_B))

            self.assertIn("not built by", build_rust_ios.verify_xcframework_stamp(None, SHA_B, archives)[0])
            self.assertIn("built from bbbbbbbbbbbb, HEAD is aaaaaaaaaaaa", " ".join(build_rust_ios.verify_xcframework_stamp(stamp, SHA_A, archives)))
            self._xcf(xcf, device=b"rebuilt by hand")
            changed = build_rust_ios.xcframework_archive_hashes(xcf)
            self.assertIn("differ from the stamped build", " ".join(build_rust_ios.verify_xcframework_stamp(stamp, SHA_B, changed)))
            dirty = dict(stamp, engine_dirty=True)
            self.assertIn("modified engine tree", " ".join(build_rust_ios.verify_xcframework_stamp(dirty, SHA_B, archives)))
            self.assertIsNone(build_rust_ios.read_xcframework_stamp(Path(t) / "missing.json"))

    def test_unverifiable_xcframework_refused_or_provisional(self) -> None:
        git = {"sha": SHA_B, "engine_dirty": False, "engine_dirty_paths": []}
        archives = {"ios-arm64/libWGPU3DEngineFFI.a": "0" * 64}
        with self.assertRaises(RuntimeError) as err:
            build_rust_ios.reused_xcframework(git, None, archives, allow_unverified=False)
        self.assertIn("--allow-unverified-xcframework", str(err.exception))
        xcf = build_rust_ios.reused_xcframework(git, None, archives, allow_unverified=True)
        self.assertEqual((xcf["provenance"], xcf["profile"], xcf["built_from_sha"]), ("unverified", "unknown", None))
        self.assertTrue(xcf["problems"])
        # Such a build is labelled unverified and its runs are PROVISIONAL, not attributed to HEAD.
        summary = _summary(provenance="unverified", provisional_reasons=xcf["problems"])
        summary["xcframework"].update(profile="dist-unknown", built_from_sha=None)
        self.assertTrue(deploy_ios.rust_engine_version(summary).endswith("-unverified"))
        info = deploy_ios.rust_build_info(summary)
        self.assertTrue(info["provisional"])
        r, u = _pair()
        r[0]["build"] = info
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        self.assertEqual(comp["status"], "PROVISIONAL")
        self.assertIn("provenance incomplete", comp["reason"])
        # A summary from before stamps is not verified either.
        legacy = _summary()
        del legacy["xcframework"]["provenance"]
        self.assertTrue(deploy_ios.rust_build_info(legacy)["provisional"])
        self.assertEqual(deploy_ios.rust_engine_version(_summary()), "0.1.0-bbbbbbbbbbbb")


def _tp_table(rows: list[tuple[int, str, str]]) -> ET.Element:
    xml = ["<trace-query-result><node>"]
    for i, (t_ns, process, thread) in enumerate(rows):
        proc = f'<process id="p{i}" fmt="{process}"/>' if process else ""
        xml.append(
            f'<row><sample-time id="s{i}">{t_ns}</sample-time><thread id="t{i}" fmt="{thread}"/>{proc}<weight id="w{i}">1000000</weight></row>'
        )
    xml.append("</node></trace-query-result>")
    return ET.fromstring("".join(xml))


class TestTimeProfilerNotMeasured(unittest.TestCase):
    """Issue 3: a Time Profiler measurement of nothing is None with a reason, never 0 ms."""

    WINDOW = {"start_ns": 1000, "end_ns": 5000}

    def test_matching_process_is_measured(self) -> None:
        root = _tp_table([(2000, "WGPU3DBench (12)", "w3d-render (0x1)"), (3000, "WGPU3DBench (12)", "main"), (3500, "backboardd (9)", "main"), (9000, "WGPU3DBench (12)", "main")])
        out = parse_xctrace.summarize_time_profile(root, self.WINDOW, "WGPU3D")
        self.assertEqual((out["window_samples"], out["process_cpu_ms"], out["render_thread_cpu_ms"]), (2, 2.0, 1.0))
        self.assertIsNone(out["not_measured_reason"])

    def test_filter_matching_nothing_is_not_zero(self) -> None:
        root = _tp_table([(2000, "unity (12)", "main"), (3000, "unity (12)", "UnityGfxDeviceWorker")])
        out = parse_xctrace.summarize_time_profile(root, self.WINDOW, "UnityBench")
        self.assertIsNone(out["process_cpu_ms"])
        self.assertIsNone(out["render_thread_cpu_ms"])
        self.assertIn("UnityBench", out["not_measured_reason"])
        self.assertIn("unity", out["process_names_seen"])

    def test_sample_without_process_name_not_attributed(self) -> None:
        root = _tp_table([(2000, "", "main")])
        self.assertIsNone(parse_xctrace.summarize_time_profile(root, self.WINDOW, "WGPU3D")["process_cpu_ms"])
        self.assertEqual(parse_xctrace.summarize_time_profile(root, self.WINDOW, None)["process_cpu_ms"], 1.0)

    def test_empty_trace_and_missing_window(self) -> None:
        empty = parse_xctrace.summarize_time_profile(_tp_table([]), self.WINDOW, "WGPU3D")
        self.assertIsNone(empty["process_cpu_ms"])
        self.assertIn("no Time Profiler samples", empty["not_measured_reason"])
        outside = parse_xctrace.summarize_time_profile(_tp_table([(9000, "WGPU3DBench (1)", "main")]), self.WINDOW, "WGPU3D")
        self.assertIn("inside the bench-window", outside["not_measured_reason"])
        no_window = parse_xctrace.summarize_time_profile(_tp_table([(2000, "WGPU3DBench (1)", "main")]), None, "WGPU3D")
        self.assertIsNone(no_window["process_cpu_ms"])
        self.assertIn("signpost", no_window["not_measured_reason"])

    def test_run_record_gets_none_and_warning(self) -> None:
        self.assertEqual(deploy_ios.cpu_time_per_frame({"window_used": self.WINDOW, "window_samples": 300, "process_cpu_ms": 300.0}, 240), (1.25, None))
        cases = [
            (None, 240),
            ({"window_used": None, "process_cpu_ms": None}, 240),
            ({"window_used": self.WINDOW, "window_samples": 0, "process_cpu_ms": None, "not_measured_reason": "no sample of 'X'"}, 240),
            ({"window_used": self.WINDOW, "window_samples": 0, "process_cpu_ms": 0.0}, 240),  # an old summary's 0.0
            ({"window_used": self.WINDOW, "window_samples": 300, "process_cpu_ms": 300.0}, 0),
            ({"window_used": self.WINDOW, "window_samples": 300, "process_cpu_ms": 300.0}, None),
        ]
        for summary, frames in cases:
            value, warning = deploy_ios.cpu_time_per_frame(summary, frames)
            self.assertIsNone(value, summary)
            self.assertIn("not measured", warning or "")
        # compare reports such a metric as NOT_MEASURED, not as a 0 ms value.
        r, u = _pair()
        r[0]["metrics"]["cpu_process_time_per_frame_ms"] = None
        comp = compare.compare_paired_runs(r, u, visual_gate=_bound_gate(r[0], u[0]))
        self.assertEqual(comp["metrics"]["cpu_process_time_per_frame_ms"]["status"], "NOT_MEASURED")


if __name__ == "__main__":
    unittest.main()
