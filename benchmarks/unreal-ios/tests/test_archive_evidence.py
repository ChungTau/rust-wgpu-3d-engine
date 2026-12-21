"""Offline tests using synthetic files and stubbed local signature utilities."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import plistlib
import stat
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rust"))

import archive_evidence as evidence
import device
from scenes import digest, json_write


TEAM = "TEST000001"


class ArchiveEvidence(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.archive = self.root / "Synthetic.xcarchive"
        self.app = self.archive / "Products/Applications" / (evidence.SCHEME + ".app")
        self.app.mkdir(parents=True)
        self.exe = self.app / evidence.SCHEME
        self.exe.write_bytes(b"Synthetic executable fixture")
        self.exe.chmod(0o751)
        (self.app / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": device.RUST_BUNDLE, "CFBundleSupportedPlatforms": ["iPhoneOS"],
            "CFBundleExecutable": self.exe.name,
        }))
        (self.archive / "Info.plist").write_bytes(plistlib.dumps({"ApplicationProperties": {
            "CFBundleIdentifier": device.RUST_BUNDLE, "Team": TEAM, "ApplicationPath": f"Applications/{self.app.name}",
        }}))
        self.resources = self.app / "_CodeSignature/CodeResources"
        self.resources.parent.mkdir()
        self.resources.write_bytes(b"Synthetic CodeResources fixture")
        (self.app / "embedded.mobileprovision").write_bytes(b"Synthetic provisioning fixture")
        (self.app / "Empty").mkdir()

        self.packs = self.root / "packs"
        original = self.packs / "U03/1x"
        original.mkdir(parents=True)
        assets = self.app / "GeneratedAssets"
        embedded = assets / "U03_1x"
        embedded.mkdir(parents=True)
        payload = "geometry.mesh.w3dbin"
        (embedded / payload).write_bytes(b"Synthetic shared geometry fixture")
        (original / payload).write_bytes((embedded / payload).read_bytes())
        manifest = {"render_config": {"reference_width_px": 1208, "reference_height_px": 2624},
                    "unreal_ios": {"pixel_protocol": device.PIXEL_PROTOCOL},
                    "asset_hashes": {"payloads": {payload: digest(embedded / payload)}}}
        json_write(embedded / "manifest.json", manifest)
        json_write(original / "manifest.json", manifest)
        entry = {"scene": "U03", "density": "1x", "manifest_sha256": digest(embedded / "manifest.json"),
                 "replay_sha256": "a" * 64}
        for root in (assets, self.packs):
            json_write(root / "index.json", {"variant": device.ALIGNED_VARIANTS["1x"], "scenes": [entry]})
        self.pack = entry, manifest
        validator = patch.object(device, "validate", return_value=self.pack)
        validator.start()
        self.addCleanup(validator.stop)
        local = patch.object(device, "local", side_effect=self.synthetic_local)
        self.local = local.start()
        self.addCleanup(local.stop)
        self.installed = self.root / "installed.json"
        self.output = self.root / "Rust.ipa"
        self.sidecar = self.output.with_suffix(".ipa.json")
        self.receipt, _ = device.preflight("rust", self.app, None, TEAM, self.pack)
        json_write(self.installed, self.receipt)
        self.local.reset_mock()

    def synthetic_local(self, *args):
        if args[:3] == ("xcrun", "lipo", "-archs"):
            return b"arm64\n"
        if args[:3] == ("xcrun", "vtool", "-show-build"):
            return b"platform IOS\n"
        if args[:2] == ("codesign", "--verify"):
            return b""
        if args[:2] == ("codesign", "--display"):
            return plistlib.dumps({"com.apple.developer.team-identifier": TEAM,
                                   "application-identifier": f"{TEAM}.{device.RUST_BUNDLE}", "get-task-allow": True})
        if args[:3] == ("security", "cms", "-D"):
            valid_until = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)
            return plistlib.dumps({"TeamIdentifier": [TEAM], "ProvisionedDevices": ["fixture"],
                                   "ExpirationDate": valid_until})
        self.fail(f"Unexpected local command in synthetic test: {args[0]}")

    def package(self):
        return evidence.package(self.app, self.installed, self.packs, self.output, density="1x", fps=60)

    def test_packages_exact_app_and_receipt(self):
        self.assertEqual(self.package(), (self.output, self.sidecar))
        self.local.assert_any_call("codesign", "--verify", "--deep", "--strict", self.app)
        prefix = f"Payload/{self.app.name}/"
        with zipfile.ZipFile(self.output) as ipa:
            files = {prefix + path.relative_to(self.app).as_posix(): path
                     for path in self.app.rglob("*") if path.is_file()}
            self.assertEqual(set(name for name in ipa.namelist() if not name.endswith("/")), set(files))
            self.assertIn(prefix + "Empty/", ipa.namelist())
            for name, source in files.items():
                self.assertEqual(ipa.read(name), source.read_bytes())
            self.assertEqual(stat.S_IMODE(ipa.getinfo(prefix + self.exe.name).external_attr >> 16), 0o751)
        receipt = json.loads(self.sidecar.read_bytes())
        self.assertEqual(receipt["artifact"], {"file": self.output.name, "sha256": digest(self.output)})
        self.assertEqual(receipt["installed_receipt"]["sha256"], digest(self.installed))
        self.assertEqual(receipt["executable_sha256"], digest(self.exe))
        self.assertEqual(receipt["codesign_resources_sha256"], digest(self.resources))
        self.assertEqual(receipt["xcarchive"]["info_plist_sha256"], digest(self.archive / "Info.plist"))
        self.assertEqual(receipt["pack"]["replay_sha256"], self.pack[0]["replay_sha256"])
        self.assertIn("Post-install", receipt["purpose"])
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)

    def test_refuses_mismatched_stale_or_incomplete_receipt(self):
        for key, value in (("app", str(self.app.with_name("Another.app"))), ("replay_sha256", "b" * 64),
                           ("drawable_px", [1208.0, 2624]), ("executable_sha256", "c" * 64)):
            with self.subTest(key=key):
                json_write(self.installed, {**self.receipt, key: value})
                with self.assertRaisesRegex(ValueError, "Install"):
                    self.package()
        json_write(self.installed, {key: value for key, value in self.receipt.items() if key != "provision_sha256"})
        with self.assertRaisesRegex(ValueError, "Installed receipt differs"):
            self.package()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())

    def test_refuses_missing_signature_and_missing_executable_bit(self):
        self.exe.chmod(0o640)
        with self.assertRaisesRegex(ValueError, "executable bit"):
            self.package()
        self.exe.chmod(0o751)
        self.resources.unlink()
        with self.assertRaises(FileNotFoundError):
            self.package()
        self.assertFalse(self.output.exists())

    def test_refuses_symlink_fifo_and_unsafe_bundle_name(self):
        entry = self.app / "Invalid"
        entry.symlink_to(self.exe)
        with self.assertRaisesRegex(ValueError, "regular file or directory"):
            self.package()
        entry.unlink()
        os.mkfifo(entry)
        with self.assertRaisesRegex(ValueError, "regular file or directory"):
            self.package()
        entry.unlink()
        (self.app / "escape\\payload").touch()
        with self.assertRaisesRegex(ValueError, "Unsafe bundle entry"):
            self.package()
        self.assertFalse(self.output.exists())

    def test_refuses_overwriting_either_output(self):
        for path in (self.output, self.sidecar):
            with self.subTest(name=path.name):
                path.write_bytes(b"keep")
                with self.assertRaisesRegex(ValueError, "Choose a new"):
                    self.package()
                self.assertEqual(path.read_bytes(), b"keep")
                path.unlink()

    def test_rejects_zip_with_changed_bytes(self):
        entries = evidence.inventory(self.app)
        prefix = f"Payload/{self.app.name}/"
        with zipfile.ZipFile(self.output, "x") as ipa:
            for name in entries:
                ipa.write(self.app / name, prefix + name)
        self.exe.write_bytes(b"!" * self.exe.stat().st_size)
        with self.assertRaisesRegex(ValueError, "IPA entry bytes differ"):
            evidence.verify_zip(self.output, prefix, evidence.inventory(self.app))


if __name__ == "__main__":
    unittest.main()
