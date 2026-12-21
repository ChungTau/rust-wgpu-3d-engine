from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import endpoint_gate as gate


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture_json(path, doc):
    data = gate.encode(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest(data)


class ArchiveFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.session = self.root / "session"
        self.source = self.root / "sources"
        self.session.mkdir()
        self.source.mkdir()
        self.historical = self.session / "gates-v2/forward/all.json"
        self.pin = self.historical.with_name("all.sha256.json")
        self.sources, self.evidence = {}, {}
        for name, path in gate.V2_SOURCES.items():
            full = self.source / path
            full.parent.mkdir(parents=True, exist_ok=True)
            data = (name + "\n").encode()
            full.write_bytes(data)
            self.sources[name] = digest(data)
        for name, parts in gate.expected_v2_files().items():
            path = self.session.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = ("synthetic:" + name).encode()
            path.write_bytes(data)
            self.evidence[name] = digest(data)
        self.old = {
            "comparison": gate.mask.COMPARE, "comparative_timing": gate.mask.TIMING,
            "coverage_protocol": gate.mask.PROTOCOL, "density": "1x", "drawable_px": gate.SIZE,
            "manifest_sha256": gate.mask.MANIFEST_SHA, "replay_sha256": gate.mask.REPLAY_SHA,
            "pixel_protocol": gate.device.PIXEL_PROTOCOL, "profile": gate.PROFILE,
            "replay_eligible": False, "scene": "U03", "target_fps": gate.PACING, "status": "FAIL",
            "tool_source_sha256": self.sources, "evidence_sha256": self.evidence,
        }
        self.anchor = self.write_pin()

    def write_pin(self):
        sha = fixture_json(self.historical, self.old)
        fixture_json(self.pin, {"gate_sha256": sha, "evidence_sha256": self.evidence})
        return sha

    def validate(self, inputs=None):
        with patch.object(gate, "V2_SHA256", self.anchor):
            return gate.validate_v2(inputs or gate.Inputs(), self.session, self.source)

    def test_exact_inventory_and_separate_original_sources(self):
        inputs = gate.Inputs()
        original, provenance = self.validate(inputs)
        self.assertEqual(original["status"], "FAIL")
        self.assertEqual(len(provenance["evidence_sha256"]), 142)
        self.assertEqual(provenance["source_sha256"],
                         {path.as_posix(): self.sources[name] for name, path in gate.V2_SOURCES.items()})
        inputs.recheck()

    def test_locally_reforged_gate_and_pin_do_not_reset_anchor(self):
        self.old["status"] = "PASS"
        self.write_pin()
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            self.validate()

    def test_unexpected_or_missing_inventory_fails_even_if_hashes_are_consistent(self):
        self.evidence["unexpected.png"] = self.evidence.pop("device-session.json")
        self.anchor = self.write_pin()
        with self.assertRaisesRegex(ValueError, "historical inventory"):
            self.validate()

    def test_wrong_historical_adapter_source_fails(self):
        path = self.source / gate.V2_SOURCES["device.py"]
        path.write_text("synthetic modified source", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            self.validate()

    def test_refuses_rust_reuse_even_if_dangling(self):
        (self.session / "rust-reuse.json").symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "adopted Rust"):
            self.validate()

    def test_rejects_case_alias_hardlink_symlink_and_missing_cp_input(self):
        file = self.session / "captures-v2/forward/rust/CP01/viewport.png"
        data = file.read_bytes()
        renamed = file.with_name("ViewPort.png")
        file.rename(renamed)
        with self.assertRaisesRegex(ValueError, "ambiguous input path"):
            self.validate()
        renamed.rename(file)
        link = self.root / "hardlink"
        link.hardlink_to(file)
        with self.assertRaisesRegex(ValueError, "one regular input file"):
            self.validate()
        link.unlink()
        file.unlink()
        link.write_bytes(data)
        file.symlink_to(link)
        with self.assertRaisesRegex(ValueError, "Linked input"):
            self.validate()
        file.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous"):
            self.validate()

    def test_input_revalidation_catches_replacement_after_binding(self):
        file = self.session / "captures-v2/forward/unreal/CP01/restored.png"
        inputs = gate.Inputs()
        self.validate(inputs)
        replaced = file.with_name("replacement")
        replaced.write_bytes(file.read_bytes())
        replaced.replace(file)
        with self.assertRaisesRegex(ValueError, "changed during evaluation"):
            inputs.recheck()

    def test_strict_json_rejects_duplicate_and_nonfinite_keys(self):
        for raw in ('{"x": 1, "x": 2}', '{"x": 1e999}', '{"x": NaN}'):
            self.pin.write_text(raw, encoding="utf-8")
            with self.assertRaises(ValueError):
                self.validate()


class CLITests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.args = SimpleNamespace(session=root / "session", packs=root / "packs",
                                    v2_source=root / "original", design=root / "design", output=root / "result")
        for path in (self.args.session, self.args.packs, self.args.v2_source):
            path.mkdir()
        self.args.design.write_text("synthetic design", encoding="utf-8")
        self.argv = [token for name, value in vars(self.args).items()
                     for token in ("--" + name.replace("_", "-"), str(value))]

    def test_duplicate_and_abbreviated_options_rejected(self):
        with redirect_stderr(StringIO()):
            for argv in (self.argv + self.argv[:2], ["--sess", *self.argv[1:]], self.argv + ["--verify", "--verify"]):
                with self.assertRaises(SystemExit) as error:
                    gate.parser().parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_external_result_pin_and_full_recompute(self):
        document = {"status": "PASS", "fixture": 42}
        sha = digest(gate.encode(document))
        with patch.object(gate, "assemble", return_value=document) as assemble, redirect_stdout(StringIO()):
            self.assertEqual(gate.main(self.argv), 0)
            self.assertEqual(gate.main([*self.argv, "--verify", "--expected-sha256", sha]), 0)
            self.assertEqual(assemble.call_count, 2)
            with redirect_stderr(StringIO()):
                self.assertEqual(gate.main(self.argv), 2)
                self.assertEqual(gate.main([*self.argv, "--verify", "--expected-sha256", "a"*64]), 2)
            self.assertEqual(assemble.call_count, 2)
        pins = gate.mask.strict_json(self.args.output / "all.sha256.json")
        self.assertEqual(pins, {"design_sha256": gate.DESIGN_SHA256, "report_sha256": sha})
        self.assertEqual(self.args.output.stat().st_mode & 0o777, 0o700)
        # The result and its local pin can be edited together. Recompute still rejects them.
        tampered = {"status": "PASS", "fixture": 43}
        (self.args.output / "all.json").write_bytes(gate.encode(tampered))
        wrong = digest(gate.encode(tampered))
        (self.args.output / "all.sha256.json").write_bytes(
            gate.encode({"design_sha256": gate.DESIGN_SHA256, "report_sha256": wrong}))
        with patch.object(gate, "assemble", return_value=document) as assemble, redirect_stderr(StringIO()):
            self.assertEqual(gate.main([*self.argv, "--verify", "--expected-sha256", wrong]), 2)
            assemble.assert_called_once()

    def test_reports_nonzero_but_preserves_signed_fail_or_unavailable_result(self):
        for status in ("FAIL", "UNAVAILABLE"):
            argv = [*self.argv[:-1], str(self.args.output.with_name(status))]
            with patch.object(gate, "assemble", return_value={"status": status}), redirect_stdout(StringIO()):
                self.assertEqual(gate.main(argv), 2)
            out = self.args.output.with_name(status)
            self.assertEqual(gate.mask.strict_json(out / "all.json")["status"], status)

    def test_output_cannot_overlap_inputs_or_alias_a_parent_directory(self):
        for path in (self.args.session, self.args.session / "new", self.args.packs / "new",
                     self.args.v2_source):
            argv = [*self.argv[:-1], str(path)]
            with patch.object(gate, "assemble") as assemble, redirect_stderr(StringIO()):
                self.assertEqual(gate.main(argv), 2)
                assemble.assert_not_called()
        link = self.args.output.with_name("alias")
        link.symlink_to(self.args.session)
        with patch.object(gate, "assemble") as assemble, redirect_stderr(StringIO()):
            self.assertEqual(gate.main([*self.argv[:-1], str(link / "sample")]), 2)
            assemble.assert_not_called()

    def test_structure_retains_unrounded_status_without_legacy_coverage(self):
        mocked = {"status": "FAIL", "ssim": 0.99, "min_tile_ssim": 0.95,
                  "reason": "min_tile_ssim 0.9500 < 0.95", "coverage_delta": 1.0}
        with patch.object(gate.image_compare, "compare_images", return_value=mocked) as compare:
            r = gate.structural_score({"rust": Path("rust"), "unreal": Path("ue")})
        compare.assert_called_once_with(Path("ue"), Path("rust"), ssim_threshold=0.99,
                                        min_tile_ssim=0.95, max_coverage_delta=1.0)
        self.assertEqual(r["status"], "FAIL")
        self.assertNotIn("coverage_delta", r)

    def test_duplicate_frame_across_checkpoints_taints_both(self):
        seen, issues = {}, {}
        for cp, role in (("CP01", "viewport"), ("CP01", "restored"), ("CP05", "white")):
            gate.note_repeat(seen, "same", cp, "rust", role, issues)
        self.assertEqual(set(issues), {("CP01", "rust"), ("CP05", "rust")})
        self.assertEqual(issues["CP01", "rust"]["other_checkpoint"], "CP05")
        self.assertTrue(issues["CP01", "rust"]["viewport_binding_invalid"])
        self.assertNotIn("viewport_binding_invalid", issues["CP05", "rust"])


if __name__ == "__main__":
    unittest.main()
