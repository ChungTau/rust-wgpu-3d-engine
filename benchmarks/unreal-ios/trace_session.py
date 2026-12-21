"""Local trust roots, session chronology and scoped device receipts for IFC traces."""

from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
import plistlib
import re
from urllib.parse import unquote, urlsplit

import ifc
import trace_bundle as bundle


require = bundle.require
APPROVAL_FILE = "trace-approval.json"
APPROVAL_SCHEMA = "w3d-unreal-ios/trace-approval/1"
TARGETS = {"rust": "rust", "unreal": "forward"}
INSTALL_KEYS = ("executable_sha256", "build_receipt_sha256", "codesign_resources_sha256")
CHECKPOINTS = ("CP01", "CP02", "CP03")
MAX_APP_FILE = 2 * 1024**3
CLOCK_TOLERANCE_NS = bundle.NS
TIMES = ("started", "recording_started", "recording_finished", "collected", "finished")


def root_path(path):
    path = Path(path).absolute()
    require(path == path.resolve(strict=True) and path.is_dir(), "Expected a canonical local evidence directory")
    return path


def safe(root, *parts):
    path = root
    for part in parts:
        require(path.is_dir() or not path.exists(), "Expected a local evidence directory")
        path /= part
        require(not path.is_symlink(), "Trace evidence path contains a symlink")
    return path


def slot(root, run, engine):
    require(type(run) is int and (run, engine) in bundle.ORDER, "Trace slot is out of range")
    return safe(root, "replays", "forward", engine, str(run))


def hash_value(value):
    require(type(value) is str and bundle.SHA256.fullmatch(value), "Malformed SHA-256 in trace evidence")
    return value


def json_file(root, *parts):
    return bundle.read_json(safe(root, *parts))


def own_origin(record, origin, *, legacy=False):
    if not legacy or "data_origin" in record:
        require(record.get("data_origin") == origin, "Mixed trace data origins")
    if origin == bundle.DEVICE:
        require(all("synthetic" not in key.lower() for key in record), "Synthetic metadata in device evidence")
        require(all(not isinstance(record.get(key), str) or "synthetic" not in record[key].lower()
                    for key in ("schema", "source", "instruments_version", "device_os")), "Synthetic device evidence")


def approval(out, api, pack, *, approval_pin=None, active=None):
    path = safe(out, APPROVAL_FILE)
    value = bundle.read_json(path)
    approval_sha = bundle.digest(path)
    if active is None:
        require(hash_value(approval_pin) == approval_sha, "Independent trace approval pin differs")
    recorded = json_file(out, "device-session.json")
    start, end = api.capture_window(out, pack, 60)
    udid = recorded["device_udid"]
    require(api.UDID.fullmatch(udid) and udid == udid.upper() and recorded == {
        "device_udid": udid, "started_utc": start.isoformat(), "deadline_utc": end.isoformat(),
        **api.capture_binding(pack, 60),
    }, "Device session does not bind the approved workload and window")
    if active is not None:
        require((active.udid, active.deadline) == (udid, end), "Trace approval differs from active device session")
    files = {
        "device_session_sha256": ("device-session.json",),
        "gate_seal_sha256": ("gates", "forward", "all.sha256.json"),
        "rust_install_sha256": ("installs", "rust", "installed.json"),
        "unreal_install_sha256": ("installs", "forward", "installed.json"),
    }
    pins = {key: bundle.digest(safe(out, *parts)) for key, parts in files.items()}
    maximum = value.get("max_pairs")
    identity = value.get("approval_id")
    require(type(maximum) is int and 1 <= maximum <= 3 and type(identity) is str
            and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identity), "Invalid trace approval identifier or pair limit")
    require(value == {
        "schema": APPROVAL_SCHEMA, "approval_id": identity, "device_udid": udid, "device_model": "iPhone 18 Pro",
        "scope": "ifc_forward_60_targeted_trace_with_shared_track_metadata",
        "bundle_ids": [bundle.BUNDLES["unreal"], bundle.BUNDLES["rust"]],
        "max_pairs": maximum, "expires_utc": end.isoformat(), **pins,
    }, "Trace approval differs from the session, gate or both installs")
    require(bundle.digest(path) == approval_sha, "Trace approval changed during verification")
    return maximum, approval_sha, recorded, (start, end), pins


def load_pack(api, root, existing=None, *, check=lambda: None):
    root = root_path(root)
    index = json_file(root, "index.json")
    require(index.get("variant") == "ifc_ios4_v1" and len(index["scenes"]) == 1,
            "Trace needs the aligned IFC pack")
    entry = index["scenes"][0]
    candidate = safe(root, "U03", "ifc_v1", "manifest.json")
    manifest = bundle.read_json(candidate)
    require(hash_value(entry["manifest_sha256"]) == bundle.digest(candidate)
            and hash_value(entry["replay_sha256"]), "Trace pack identity differs")
    payloads = manifest["asset_hashes"]["payloads"]
    require(type(payloads) is dict and len(payloads) == 23, "Trace IFC payload inventory is invalid")
    for name, value in payloads.items():
        require(re.fullmatch(r"[A-Za-z0-9_]+\.mesh\.w3dbin", name), "Unexpected IFC payload path")
        file = safe(candidate.parent, name)
        require(bundle.digest(file, MAX_APP_FILE, check) == hash_value(value), "IFC payload differs")
    check()
    pack = api.pack_data(root, "ifc_v1") if existing is None else existing
    check()
    require(pack == (entry, manifest), "Trace pack changed during verification")
    return pack


def validate_gate(api, out, pack, origin, check):
    entry, manifest = pack
    ids = api.checkpoint_ids(manifest)
    require(api.pack_variant(*pack) == api.ALIGNED_VARIANTS["ifc_v1"]
            and (entry["scene"], entry["density"]) == ("U03", "ifc_v1")
            and api.render_size(manifest) == [1208, 2624]
            and manifest["unreal_ios"]["pixel_protocol"] == api.PIXEL_PROTOCOL
            and manifest["unreal_ios"]["ifc"]["recipe"] == ifc.RECIPE
            and manifest["unreal_ios"]["msaa_by_profile"]["forward"] == 4
            and manifest["unreal_ios"]["local_light_count"] == 0
            and manifest["unreal_ios"]["warmup_s"] == 10
            and manifest["render_config"]["duration_s"] == 30
            and tuple(ids) == CHECKPOINTS and len(manifest["meshes"]) == 23,
            "Trace requires Forward 4x, 60 Hz, 10+30 seconds and the fixed IFC workload")
    require(not safe(out, "rust-reuse.json").exists(), "Trace requires fresh checkpoints on both benchmark apps")
    gate = json_file(out, "gates", "forward", "all.json")
    own_origin(gate, origin, legacy=True)
    require(gate.get("comparison") == "native_viewport_image_diagnostic" and gate.get("status") == "PASS"
            and "evidence_sha256" in gate, "Trace requires the sealed same-session PASS image gate")
    sessions = set()
    last = None
    for engine in bundle.BUNDLES:
        for checkpoint in ids:
            check()
            directory = safe(out, "captures", "forward", engine, checkpoint)
            receipt = json_file(directory, "capture.json")
            own_origin(receipt, origin, legacy=True)
            require(not receipt.get("geometry_mask_v2"), "Geometry v2 captures are ineligible for tracing")
            sessions.add(receipt["session"].lower())
            ended = api.utc(receipt["finished_utc"])
            last = ended if last is None else max(last, ended)
            bundle.checked_file(safe(directory, "viewport.png"), 64 * 1024**2)
            report_dir = safe(out, "captures", "forward", engine, "CP01") if engine == "rust" else directory
            report = json_file(report_dir, "report.json" if engine == "rust" else "session.json")
            own_origin(report, origin, legacy=True)
    api.require_replay_gate(out, "forward", pack, 60)
    for checkpoint in ids:
        check()
        paths = {engine: safe(out, "captures", "forward", engine, checkpoint, "viewport.png") for engine in bundle.BUNDLES}
        score = api.score_checkpoint(paths, pack)
        require(score.get("status") == "PASS" and score == gate["checkpoints"][checkpoint],
                "Recomputed image comparison differs from the approved PASS gate")
    return sessions, last


def checked_install(api, out, pack, engine, session, window, pins, location, origin, check):
    target = TARGETS[engine]
    directory = safe(out, "installs", target)
    install_path = safe(directory, "installed.json")
    installed_sha = bundle.digest(install_path)
    require(installed_sha == pins[f"{engine}_install_sha256"], "Trace install differs from the pinned approval")
    install = bundle.read_json(install_path)
    preflight = json_file(directory, "preflight.json")
    own_origin(install, origin, legacy=True)
    require(preflight == install and install.get("target") == target
            and install.get("bundle_id") == bundle.BUNDLES[engine]
            and api.matches_capture_binding(install, pack, 60), "Trace install preflight identity differs")
    for name in ("001-install.command.json", "001-install.json"):
        json_file(directory, name)
    app = root_path(install["app"] if location is None else location)
    require(app.suffix == ".app" and str(app) == install["app"], "Original archived benchmark app differs from approved install")
    if engine == "rust":
        archive = app.parents[2]
        require(archive.suffix == ".xcarchive" and app.parent == archive / "Products/Applications",
                "Expected the original Rust XCArchive app")
        build = safe(archive, "Info.plist")
    else:
        require(app.parent.parts[-2:] == ("archive", "Payload"), "Expected the original UE Payload app")
        build = safe(app.parents[2], "build.json")
        require(install.get("ifc_receipt_protocol") == api.IFC_RECEIPT_PROTOCOL,
                "Trace requires the exact cooked IFC UE install receipt")
    require(str(build) == install["build_receipt"], "Original build receipt differs from the approved install")
    info_path = safe(app, "Info.plist")
    info_sha = bundle.digest(info_path)
    info = plistlib.loads(info_path.read_bytes())
    executable = info["CFBundleExecutable"]
    require(info["CFBundleIdentifier"] == bundle.BUNDLES[engine] and info["CFBundleSupportedPlatforms"] == ["iPhoneOS"]
            and type(executable) is str and len(executable) <= 128 and re.fullmatch(r"[A-Za-z0-9_-]+", executable),
            "Local archived app identity or executable name differs")
    process_names = [executable]
    if origin == bundle.DEVICE:
        expected_executable, expected_display = bundle.DEVICE_PROCESS_NAMES[engine]
        require(executable == expected_executable and info.get("CFBundleName") == expected_executable
                and info.get("CFBundleDisplayName") == expected_display,
                "Local archived app process names differ from the approved benchmark app")
        process_names.append(expected_display)
    for path, key, limit in (
        (build, "build_receipt_sha256", bundle.MAX_JSON_BYTES),
        (safe(app, executable), "executable_sha256", MAX_APP_FILE),
        (safe(app, "_CodeSignature", "CodeResources"), "codesign_resources_sha256", bundle.MAX_JSON_BYTES),
        (safe(app, "embedded.mobileprovision"), "provision_sha256", bundle.MAX_JSON_BYTES),
    ):
        require(bundle.digest(path, limit, check) == hash_value(install[key]), "Original build material changed")
    receipt = None
    if engine == "unreal":
        receipt = bundle.read_json(build)
        api.matched_workload(receipt, target, pack[0], 60)
        require(receipt["bundle_id"] == install["bundle_id"] and receipt["status"] == "packaged"
                and receipt["target"] == "iOS arm64 Shipping" and receipt["signing_team"] == install["team"]
                and receipt["app"] == install["app"] and receipt["checkpoint"] == ""
                and receipt["manifest_sha256"] == pack[0]["manifest_sha256"]
                and receipt["source_payloads_sha256"] == pack[1]["asset_hashes"]["payloads"]
                and receipt["executable_sha256"] == install["executable_sha256"]
                and {key: receipt.get(key) for key in install["ue_packaged_run"] if key != "status"}
                == {key: value for key, value in install["ue_packaged_run"].items() if key != "status"},
                "UE build receipt differs from the installed workload")
    else:
        archive_info = plistlib.loads(build.read_bytes())["ApplicationProperties"]
        require(archive_info["CFBundleIdentifier"] == install["bundle_id"] and archive_info["Team"] == install["team"]
                and install["ue_packaged_run"] is None, "Rust archive identity differs from installed workload")
    packaged_run = api.verify_packaged_workload(
        pack, lambda *parts: json_file(app, *parts),
        lambda *parts: bundle.digest(safe(app, *parts), MAX_APP_FILE, check), receipt,
    )
    require(packaged_run == install["ue_packaged_run"], "Embedded workload differs from the approved install")
    check()
    verified, verified_sha, installed_at = api.v2_install(out, target, pack, 60, session, window, {})
    require((verified, verified_sha) == (install, installed_sha)
            and bundle.digest(info_path) == info_sha, "Install or app identity changed")
    command = json_file(directory, "001-install.command.json")
    require(command["argv"][-1] == str(directory / "001-install.json"), "Installation output path differs")
    return install, process_names, installed_at, info_sha


@dataclass(frozen=True)
class Session:
    api: object
    out: Path
    pack: tuple
    maximum: int
    approval_sha: str
    identity: dict
    window: tuple
    pins: dict
    builds: dict
    processes: dict
    install_times: dict
    info_sha: dict
    checkpoint_sessions: set
    checkpoint_end: object
    origin: str

    def proof(self, engine):
        proof = self.api.footprint_proof(self.out, TARGETS[engine], "forward")
        require(proof["device_session_sha256"] == self.pins["device_session_sha256"]
                and proof["installed_sha256"] == self.pins[f"{engine}_install_sha256"]
                and json_file(self.out, "gates", "forward", "all.sha256.json") == {"gate_sha256": proof["gate_sha256"]}
                and bundle.digest(safe(self.out, "gates", "forward", "all.sha256.json")) == self.pins["gate_seal_sha256"],
                "Gate, device session or installation changed")
        if self.origin == bundle.DEVICE:
            app = root_path(self.builds[engine]["app"])
            require(bundle.digest(safe(app, "Info.plist")) == self.info_sha[engine],
                    "Archived app Info.plist changed after verification")
        return {**proof, **{key: self.builds[engine][key] for key in INSTALL_KEYS},
                "info_plist_sha256": self.info_sha[engine]}


def session(api, out, pack, *, approval_pin=None, locations=None, active=None, origin=bundle.DEVICE, check=lambda: None):
    out = root_path(out)
    maximum, approval_sha, identity, window, pins = approval(out, api, pack, approval_pin=approval_pin, active=active)
    own_origin(identity, origin, legacy=True)
    builds, processes, installed_at, info_sha = {}, {}, {}, {}
    for engine in bundle.BUNDLES:
        builds[engine], processes[engine], installed_at[engine], info_sha[engine] = checked_install(
            api, out, pack, engine, identity, window, pins,
            locations[engine] if locations is not None else None, origin, check)
    require(builds["rust"]["team"] == builds["unreal"]["team"], "Build signing teams differ")
    checkpoint_sessions, checkpoint_end = validate_gate(api, out, pack, origin, check)
    for engine, installed in installed_at.items():
        for checkpoint in CHECKPOINTS:
            saved = json_file(out, "captures", "forward", engine, checkpoint, "capture.json")
            require(installed <= api.utc(saved["started_utc"]), "Image checkpoint predates its approved install")
    require(approval(out, api, pack, approval_pin=approval_pin, active=active)[1] == approval_sha,
            "Approval changed during trace verification")
    return Session(api, out, pack, maximum, approval_sha, identity, window, pins, builds, processes,
                   installed_at, info_sha, checkpoint_sessions, checkpoint_end, origin)


def check_timing(context, row, previous=None):
    api = context.api
    utc = {name: api.utc(row[f"{name}_utc"]) for name in TIMES}
    mono = {name: row[f"{name}_monotonic_ns"] for name in TIMES}
    require(all(type(value) is int and 0 <= value <= bundle.diagnostic.MAX_TIME for value in mono.values())
            and all(utc[a] <= utc[b] and mono[a] <= mono[b] for a, b in zip(TIMES, TIMES[1:]))
            and utc["recording_started"] < utc["recording_finished"]
            and mono["recording_started"] < mono["recording_finished"],
            "Trace acquisition clocks are missing, unordered or reversed")
    opened, deadline = context.window
    start_by = api.utc(row["start_by_utc"])
    mono_end = row["session_deadline_monotonic_ns"]
    mono_start_by = row["start_by_monotonic_ns"]
    duration = utc["finished"] - utc["started"]
    require(row["deadline_utc"] == deadline.isoformat() and max(opened, context.checkpoint_end, *context.install_times.values())
            <= utc["started"] <= utc["recording_started"] < start_by <= deadline
            and utc["finished"] < deadline and duration <= timedelta(seconds=180)
            and utc["recording_finished"] - utc["recording_started"] <= timedelta(seconds=110)
            and type(mono_end) is int and type(mono_start_by) is int
            and mono["recording_started"] < mono_start_by <= mono_end and mono["finished"] < mono_end
            and mono["finished"] - mono["started"] <= 180 * bundle.NS
            and mono["recording_finished"] - mono["recording_started"] <= 110 * bundle.NS
            and type(row["boot_id"]) is str and re.fullmatch(r"[a-f0-9-]{36}", row["boot_id"]),
            "Trace timing exceeds the approved start-by, recorder, slot or session window")
    utc_budget = bundle.timestamp_ns(row["deadline_utc"])[0] - bundle.timestamp_ns(row["started_utc"])[0]
    start_budget = bundle.timestamp_ns(row["start_by_utc"])[0] - bundle.timestamp_ns(row["started_utc"])[0]
    reserve = 450 if bundle.ORDER.index((row["run"], row["engine"])) % 2 == 0 else 180
    require(reserve * bundle.NS <= utc_budget and reserve * bundle.NS <= mono_end - mono["started"]
            and mono_end - mono["started"] <= utc_budget + CLOCK_TOLERANCE_NS
            and mono_start_by - mono["started"] <= start_budget + CLOCK_TOLERANCE_NS,
            "Trace reservation or stored monotonic deadline differs from approved time")
    for name in TIMES[1:]:
        wall_ns = bundle.timestamp_ns(row[f"{name}_utc"])[0] - bundle.timestamp_ns(row["started_utc"])[0]
        require(abs(wall_ns - (mono[name] - mono["started"])) <= CLOCK_TOLERANCE_NS,
                "UTC and monotonic trace acquisition timings disagree")
    if previous is not None:
        cooldown = utc["started"] - api.utc(previous["finished_utc"])
        monotonic_cooldown = mono["started"] - previous["finished_monotonic_ns"]
        require(row["boot_id"] == previous["boot_id"] and mono_end <= previous["session_deadline_monotonic_ns"]
                and cooldown >= timedelta(seconds=90) and monotonic_cooldown >= 90 * bundle.NS
                and abs(round(cooldown.total_seconds() * bundle.NS) - monotonic_cooldown) <= CLOCK_TOLERANCE_NS,
                "Trace slots cross a boot or violate the 90-second cooldown")


def device_receipts(context, directory, row, check=lambda: None):
    """Rebuild the exact listing/copy sequence from fixed app scopes and local receipts."""
    api = context.api
    engine = row["engine"]
    app = bundle.BUNDLES[engine]
    udid = context.identity["device_udid"]
    scope = ["--domain-type", "appDataContainer", "--domain-identifier", app]
    evidence = {}
    sequence = 0
    previous_time = api.utc(row["started_utc"])

    def command(operation, expected, command_type, lower, upper):
        nonlocal sequence, previous_time
        check()
        sequence += 1
        name = f"{sequence:03d}-{operation}"
        command_path = safe(directory, name + ".command.json")
        receipt_path = safe(directory, name + ".json")
        specification = bundle.read_json(command_path)
        receipt = bundle.read_json(receipt_path)
        argv = specification["argv"]
        fixed = [*api.BASE, *expected, "--device", udid]
        require(type(argv) is list and len(argv) == len(fixed) + 4 and argv[:-4] == fixed
                and argv[-4] == "--timeout" and type(argv[-3]) is str and re.fullmatch(r"[1-9][0-9]?", argv[-3])
                and int(argv[-3]) <= 14 and argv[-2:] == ["--json-output", str(receipt_path)],
                "Trace device operation uses an unexpected scope or output")
        when = api.utc(specification["started_utc"])
        require(max(previous_time, lower) <= when <= upper, "Trace device operation falls outside its allowed phase")
        previous_time = when
        info = receipt["info"]
        result = receipt["result"]
        require(info["outcome"] == "success" and info["commandType"] == command_type
                and info["arguments"] == argv[1:], "Missing successful scoped trace device receipt")
        require(result.get("domainIdentifier") == app and result.get("domain") == "appDataContainer",
                "Trace device receipt names another app data container")
        if operation == "copy":
            destination = result["destination"]
            url = urlsplit(destination)
            received_path = unquote(url.path) if url.scheme == "file" and not url.netloc else destination
            require(result["source"] == expected[-3] and received_path == expected[-1]
                    and not (url.query or url.fragment), "Trace copy receipt names another source or destination")
        for path in (command_path, receipt_path):
            evidence[path.name] = bundle.digest(path, check=check)
        return receipt

    opened = api.utc(row["started_utc"])
    recording = api.utc(row["recording_started_utc"])
    returned = api.utc(row["recording_finished_utc"])
    collected = api.utc(row["collected_utc"])

    def sessions(lower, upper):
        domain = ["info", "files", *scope, "--no-recurse"]
        folder = Path(api.UE_ROOT)
        scoped = command("find-benchmark-folder",
                         [*domain, "--subdirectory", str(folder.parent), "--search", folder.name],
                         "devicectl.device.info.files", lower, upper)
        if folder.name not in api.file_basenames(scoped):
            return set()
        listed = command("list-sessions", [*domain, "--subdirectory", api.UE_ROOT],
                         "devicectl.device.info.files", lower, upper)
        return api.session_ids(listed)

    session = row["session"]
    if engine == "unreal":
        before = sessions(opened, recording)
        after = sessions(returned, collected)
        require(after - before == {session}, "Trace listing does not establish one fresh UE session")
        remote, reports = f"{api.UE_ROOT}/{session}", ("session.json", "game-ticks.csv")
    else:
        remote, reports = f"Documents/unreal-ios/{session}", ("report.json",)
    for name in reports:
        command("copy", ["copy", "from", *scope, "--source", f"{remote}/{name}",
                         "--destination", str(directory / name)], "devicectl.device.copy.from", returned, collected)
    require({path.name for path in directory.iterdir() if re.match(r"^[0-9]+-.*\.json$", path.name)} == evidence.keys(),
            "Unexpected extra trace device commands or receipts")
    return evidence
