#!/usr/bin/env python3
"""Verify frozen U03 geometry-v2 evidence and score offline A1 endpoint bounds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import struct
import sys

# The input archives and the comparison worktree are both read-only to this tool.
sys.dont_write_bytecode = True

import device
import endpoint_bounds as bounds
import geometry_mask as mask
import geometry_resolve
from evidence import image_compare, require

ROOT = Path(__file__).resolve().parents[2]
UNREAL = Path("benchmarks/unreal-ios")
ANALYSIS = Path("benchmarks/unity-ios/scripts/analysis")
GENERATORS = Path("benchmarks/unity-ios/shared/generators")
DESIGN_SHA256 = "36ca37ea85a8ee9895151b5c8e6bcd66348b2a51a053d7d21b40929c2a8c7a3c"
V2_SHA256 = "da0c3f7ea03cdb88d5a4cee4cdf5cd691507254d0f974ad573bb0da53fceeedf"
PACING, PROFILE, SIZE = 60, "forward", [1208, 2624]
ENGINES = (("rust", "rust"), ("unreal", PROFILE))
COMPARISON = "native_viewport_bw_endpoint_bounds_a1"
V2_SOURCES = {
    **{name + ".py": UNREAL / (name + ".py")
       for name in ("device", "geometry_mask", "geometry_resolve", "scenes")},
    "image_compare.py": ANALYSIS / "image_compare.py",
}
SOURCES = {
    **{path.stem: path for path in V2_SOURCES.values()},
    **{name: UNREAL / (name + ".py") for name in ("endpoint_bounds", "evidence", "footprint", "ifc")},
    **{name: ANALYSIS / (name + ".py") for name in ("baselines", "energy", "stats", "unity_variants")},
    **{name: GENERATORS / (name + ".py")
       for name in ("generate_scenes", "math_coords", "prng", "validate_scenes")},
    "endpoint_gate": UNREAL / "endpoint_gate.py",
}
RUST_MODEL_SOURCE = UNREAL / "rust/Sources/BenchmarkRunner.swift"
RUST_MODEL_SOURCE_SHA256 = "3dc12144efe73be09fad9155aececff02a134914585a7d8047cf81b0c8add513"
UNREAL_ADAPTER = UNREAL / "ue"
UNREAL_MODEL_SOURCES = {
    "Source/UnrealMobileBench/BenchGameMode.cpp",
    "Source/UnrealMobileBenchEditor/BenchImportCommandlet.cpp",
}
ERRORS = (*device.V2_ERRORS, IndexError, UnicodeError, plistlib.InvalidFileException)


class InputError(ValueError):
    """An unavailable input group. Names are safe to include in a report."""

    def __init__(self, stage):
        self.stage = stage
        super().__init__(stage)


def canonical(raw):
    path = Path(raw)
    require(path.is_absolute() and str(path) == os.fspath(raw) and ".." not in path.parts
            and path.anchor == "/", "Expected an exact canonical absolute path")
    return path


def checked(path, *, directory=False):
    """Require exact spellings and reject linked or ambiguous evidence paths."""
    path = canonical(path)
    parent = Path(path.anchor)
    for index, name in enumerate(path.parts[1:], start=1):
        aliases = [child for child in parent.iterdir() if child.name.casefold() == name.casefold()]
        require(len(aliases) == 1 and aliases[0].name == name, "Missing or ambiguous input path")
        parent = aliases[0]
        require(not parent.is_symlink(), "Linked input path")
        if index < len(path.parts) - 1 or directory:
            require(parent.is_dir(), "Expected a regular input directory")
        else:
            require(parent.is_file() and parent.stat().st_nlink == 1, "Expected one regular input file")
    require(directory or path != Path(path.anchor), "Expected a file path")
    return path


def disjoint(output, *inputs):
    for source in inputs:
        require(not output.is_relative_to(source) and not source.is_relative_to(output),
                "Output would overlap an input")


class Inputs:
    """Hash input bytes and reject changes before, during, or after evaluation."""

    def __init__(self):
        self.files = {}

    @staticmethod
    def snapshot(path):
        checked(path)
        before = path.stat()
        digest = device.file_hash(path)
        after = path.stat()
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)
        first, last = identity(before), identity(after)
        require(first == last, "Input changed while hashing")
        return digest, first

    def bind(self, path, expected=None):
        snapshot = self.snapshot(path)
        require(self.files.setdefault(path, snapshot) == snapshot, "Input changed during evaluation")
        digest, _ = snapshot
        require(expected is None or digest == expected, "Input SHA-256 differs from its pin")
        return digest

    def recheck(self):
        for path, expected in self.files.items():
            require(self.snapshot(path) == expected, "Input changed during evaluation")


def current_sources(inputs):
    actual = {}
    for name, module in tuple(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().is_relative_to(ROOT):
            if name == "__main__" and Path(file).resolve() == ROOT / SOURCES["endpoint_gate"]:
                name = "endpoint_gate"
            # __main__ may be a repository test runner, which is not a CLI input.
            if name == "__main__" and name not in SOURCES and Path(file).resolve() != ROOT / SOURCES["endpoint_gate"]:
                continue
            path = Path(file)
            require(path.is_absolute() and name in SOURCES and path == ROOT / SOURCES[name],
                    "Unpinned project module or unexpected module location")
            actual[name] = path
    require(set(actual) == set(SOURCES), "Incomplete live A1 tool source set")
    return {SOURCES[name].as_posix(): inputs.bind(path) for name, path in sorted(actual.items())}


def expected_v2_files():
    files = {("device-session.json",)}
    for _, target in ENGINES:
        files.update(("installs", target, name) for name in
                     ("installed.json", "preflight.json", "001-install.json", "001-install.command.json"))
    for cp in mask.CHECKPOINTS:
        for engine, _ in ENGINES:
            directory, report = device.v2_paths(None, engine, cp)
            files.add(report)
            files.add(directory + ("capture.json",))
            files.update(directory + (f"{role}.png",) for role in bounds.ROLES)
    require(len(files) == 142, "Unexpected v2 evidence inventory size")
    return {"/".join(parts): parts for parts in sorted(files)}


def require_no_reuse(session):
    bad_name = "rust-reuse.json"
    require(not any(child.name.casefold() == bad_name for child in session.iterdir()),
            "Geometry endpoint analysis forbids adopted Rust captures")


def validate_v2(inputs, session, old_sources):
    require_no_reuse(session)
    legacy = session / "gates-v2/forward"
    gate_path, pin_path = legacy / "all.json", legacy / "all.sha256.json"
    digest = inputs.bind(gate_path, V2_SHA256)
    pin_digest = inputs.bind(pin_path)
    gate, pin = mask.strict_json(gate_path), mask.strict_json(pin_path)
    evidence = gate["evidence_sha256"]
    require(pin == {"gate_sha256": digest, "evidence_sha256": evidence}, "Historical pin mismatch")
    fixed = {
        "status": "FAIL", "comparison": mask.COMPARE, "comparative_timing": mask.TIMING,
        "coverage_protocol": mask.PROTOCOL, "density": "1x", "drawable_px": SIZE,
        "manifest_sha256": mask.MANIFEST_SHA, "replay_sha256": mask.REPLAY_SHA,
        "pixel_protocol": device.PIXEL_PROTOCOL, "profile": PROFILE, "replay_eligible": False,
        "scene": "U03", "target_fps": PACING,
    }
    require(all(type(gate.get(key)) is type(value) and gate[key] == value for key, value in fixed.items())
            and all(type(size) is int for size in gate["drawable_px"]), "Historical gate does not bind A1 workload")
    source_hashes = gate["tool_source_sha256"]
    require(isinstance(source_hashes, dict) and set(source_hashes) == set(V2_SOURCES),
            "Unexpected historical v2 source set")
    original_sources = {}
    for name, relative in V2_SOURCES.items():
        sha = source_hashes[name]
        require(isinstance(sha, str) and mask.SHA256.fullmatch(sha), "Invalid historical tool digest")
        original_sources[relative.as_posix()] = inputs.bind(old_sources / relative, sha)
    paths = expected_v2_files()
    require(isinstance(evidence, dict) and evidence.keys() == paths.keys(),
            "Incomplete or unrecognized historical inventory")
    for relative, parts in paths.items():
        sha = evidence[relative]
        require(isinstance(sha, str) and mask.SHA256.fullmatch(sha), "Invalid evidence digest")
        inputs.bind(session.joinpath(*parts), sha)
    return gate, {
        "comparison": mask.COMPARE, "status": "FAIL", "gate_sha256": digest, "pin_sha256": pin_digest,
        "evidence_sha256": evidence, "source_sha256": original_sources,
    }


def bind_pack(inputs, root):
    files = {}
    index = root / "index.json"
    manifest = root / "U03/1x/manifest.json"
    for path in (index, manifest):
        files[path.relative_to(root).as_posix()] = inputs.bind(path, mask.MANIFEST_SHA if path == manifest else None)
    require(mask.strict_json(index).get("variant") == "u03_ios4_v1", "Unexpected pack variant")
    data = mask.strict_json(manifest)
    payloads = data["asset_hashes"]["payloads"]
    require(isinstance(payloads, dict), "Invalid payload inventory")
    for name, sha in payloads.items():
        require(re.fullmatch(r"[A-Za-z0-9_]+\.(?:mesh|tex|inst)\.w3dbin", name)
                and isinstance(sha, str) and mask.SHA256.fullmatch(sha), "Invalid pack payload name or digest")
        path = manifest.parent / name
        files[path.relative_to(root).as_posix()] = inputs.bind(path, sha)
    pack = device.pack_data(root, "1x")
    mask.require_workload(pack, PROFILE)
    require_glass(root, pack[1])
    return pack, files


def require_glass(root, manifest):
    nonopaque = [material for material in manifest["materials"] if material["blend"] != "opaque"]
    require(len(nonopaque) == 1, "A1 requires one translucent material")
    glass = nonopaque[0]
    require(glass["id"] == "mat_glass_pavilion" and glass["blend"] == "alpha"
            and glass["base_color"][3] == 0.42 and glass["texture_id"] is None
            and glass["depth_test"] is True and glass["depth_write"] is False,
            "A1 glass material differs from the frozen single-layer model")
    nodes = [node for node in manifest["nodes"] if node["material_id"] == glass["id"]]
    require(len(nodes) == 1, "A1 requires one glass object")
    node = nodes[0]
    require(node["id"] == "plaza_glass_front" and node["mesh_id"] == "plaza_glass"
            and node["tint"] == [1.0] * 4 and node["instance_group_id"] is None
            and node["lod_group_id"] is None and node["visible"] is True,
            "A1 glass object has unexpected layers, vertex tint or LOD")
    mesh, = [item for item in manifest["meshes"] if item["id"] == node["mesh_id"]]
    require((mesh["vertex_count"], mesh["index_count"], mesh["triangle_count"]) == (4, 6, 2),
            "A1 glass mesh does not have two triangles")
    binary = checked(root / "U03/1x" / mesh["binary_file"]).read_bytes()
    header = struct.unpack_from("<4sIIIIIII", binary)
    require(header == (b"W3DB", 1, 1, 0, 4, 6, 48, 0) and len(binary) == 248
            and struct.unpack_from("<6I", binary, 224) == (0, 1, 2, 0, 2, 3),
            "A1 glass indices differ from the fixed quad")
    vertices = [struct.unpack_from("<12f", binary, 32 + 48 * index) for index in range(4)]
    require(all(vertex[2] == 0.0 and vertex[8:12] == (1.0,) * 4 for vertex in vertices),
            "A1 glass quad is not planar with unit vertex alpha")


def bind_install_files(inputs, session, target, output):
    install = mask.strict_json(session / "installs" / target / "installed.json")
    app, receipt = canonical(install["app"]), canonical(install["build_receipt"])
    disjoint(output, app, receipt)
    checked(app, directory=True)
    info_path = app / "Info.plist"
    info_sha = inputs.bind(info_path)
    info = plistlib.loads(info_path.read_bytes())
    executable = info["CFBundleExecutable"]
    require(isinstance(executable, str) and re.fullmatch(r"[A-Za-z0-9_-]+", executable),
            "Unrecognized archived executable name")
    return {
        "info_plist": info_sha,
        "executable": inputs.bind(app / executable, install["executable_sha256"]),
        "code_resources": inputs.bind(app / "_CodeSignature/CodeResources", install["codesign_resources_sha256"]),
        "build_receipt": inputs.bind(receipt, install["build_receipt_sha256"]),
    }


def bind_capture_sources(inputs, args):
    rust_hash = inputs.bind(args.v2_source / RUST_MODEL_SOURCE, RUST_MODEL_SOURCE_SHA256)
    install = mask.strict_json(args.session / "installs" / PROFILE / "installed.json")
    receipt = mask.strict_json(canonical(install["build_receipt"]))
    sources = receipt["adapter_sources_sha256"]
    require(isinstance(sources, dict) and UNREAL_MODEL_SOURCES <= sources.keys(),
            "UE build receipt is missing the capture or material adapter source")
    unreal_hashes = {}
    for name, sha in sources.items():
        relative = Path(name)
        require(not relative.is_absolute() and str(relative) == name and ".." not in relative.parts
                and re.fullmatch(r"[A-Za-z0-9_./-]+", name)
                and isinstance(sha, str) and mask.SHA256.fullmatch(sha), "Invalid UE adapter source map")
        repo_path = UNREAL_ADAPTER / relative
        unreal_hashes[repo_path.as_posix()] = inputs.bind(args.v2_source / repo_path, sha)
    return {"historical_rust_reference_sha256": {RUST_MODEL_SOURCE.as_posix(): rust_hash},
            "unreal_archived_build_receipt_source_sha256": unreal_hashes}


def archive_inputs(inputs, args):
    stage = "historical_v2_anchor_and_evidence"
    try:
        old_gate, historical = validate_v2(inputs, args.session, args.v2_source)
        stage = "fixed_u03_pack_and_glass"
        pack, pack_hashes = bind_pack(inputs, args.packs)
        require(device.matches_capture_binding(old_gate, pack, PACING), "Historical gate belongs to a different pack")
        stage = "authorized_session_and_archived_builds"
        inventory = {}
        source_session, session_sha, window = device.v2_session(args.session, pack, PACING, inventory)
        installs, external, builds = {}, {}, {}
        for engine, target in ENGINES:
            external[engine] = bind_install_files(inputs, args.session, target, args.output)
            installs[engine] = device.v2_install(args.session, target, pack, PACING, source_session, window, inventory)
            builds[engine] = device.v2_public_build(installs[engine][0])
        require(builds == old_gate["builds"], "Historical install identity mismatch")
        stage = "archived_capture_model_sources"
        capture_sources = bind_capture_sources(inputs, args)
    except ERRORS as error:
        raise InputError(stage) from error
    provenance = {"historical_v2": historical, "pack_sha256": pack_hashes,
                  "archived_app_sha256": external, "builds": builds,
                  "capture_model_sources": capture_sources}
    return pack, session_sha, window, inventory, installs, provenance


def capture_evidence(args, pack, session_sha, window, inventory, installs, historical):
    captures = {}
    problems = {}
    rust_report = None
    first_rust_finish = None
    sessions = {}
    for cp in mask.CHECKPOINTS:
        for engine, _ in ENGINES:
            key = cp, engine
            try:
                paths, record, validated = device.validate_v2_capture(
                    args.session, engine, PROFILE, cp, pack, PACING,
                    installs[engine], session_sha, window, inventory, rust_report)
                if engine == "rust":
                    if cp == "CP01":
                        first_rust_finish = device.utc(record["finished_utc"])
                        rust_report = validated
                    else:
                        require(rust_report is not None and first_rust_finish <= device.utc(record["started_utc"]),
                                "Rust controls did not follow the shared CP01 launch")
                else:
                    original = sessions.setdefault(record["session"].lower(), cp)
                    if original != cp:
                        problems[original, engine] = {"reason": "unreal_session_reused", "viewport_binding_invalid": True}
                        problems[key] = {"reason": "unreal_session_reused", "viewport_binding_invalid": True}
                captures[key] = (paths, record)
            except ERRORS:
                problems[key] = {"reason": "invalid_capture_binding"}
    if inventory != historical["evidence_sha256"]:
        # An unbound capture may leave partial inventory. Make that explicit while
        # retaining independently validated checkpoint structures.
        require(problems and all(historical["evidence_sha256"].get(name) == sha for name, sha in inventory.items()),
                "Rebuilt v2 inventory differs from the independently pinned original")
    return captures, problems, len(inventory)


def note_repeat(seen, digest, checkpoint, engine, role, problems):
    prior = seen.setdefault(digest, {})
    for original, roles in prior.items():
        if original == checkpoint:
            continue
        for cp, other, viewport in ((original, checkpoint, "viewport" in roles),
                                     (checkpoint, original, role == "viewport")):
            issue = problems.setdefault((cp, engine), {"reason": "png_frame_reused_across_checkpoints"})
            issue.setdefault("other_checkpoint", other)
            if viewport:
                issue["viewport_binding_invalid"] = True
    prior.setdefault(checkpoint, set()).add(role)


def coverage_evidence(args, cp, engine, capture, seen, problems, calibrated):
    paths, record = capture
    known_files, known_rgb = seen
    buffers, viewport = {}, None
    for role, path in paths.items():
        try:
            decoded = mask.decode_rgb(path, SIZE)
        except ERRORS:
            problems.setdefault((cp, engine), {"reason": "invalid_png_container", "role": role})
            continue
        buffers[role] = decoded
        if role == "viewport":
            viewport = path
        note_repeat(known_files, record["frames_sha256"][role], cp, engine, role, problems)
        note_repeat(known_rgb, mask.pixel_hash(decoded), cp, engine, role, problems)
    if engine == "unreal":
        _, report = device.v2_paths(args.session, engine, cp)
        try:
            metadata = mask.strict_json(args.session.joinpath(*report))
            geometry_resolve.require_ue_path(metadata)
            require(type(metadata.get("scene_view_output_format")) is int
                    and metadata["scene_view_output_format"] == 0
                    and all(type(metadata.get(field)) is int and metadata[field] == 4 for field in
                            ("msaa_configured_samples", "engine_default_msaa_samples", "msaa_cvar"))
                    and metadata["actual_scene_attachment_samples"] is None,
                    "UE path does not establish SDR and configured-only 4x MSAA")
        except ERRORS:
            problems.setdefault((cp, engine), {"reason": "unverified_unreal_resolve_predicates"})
    if (cp, engine) in problems:
        return viewport, {"status": "UNAVAILABLE"}
    coverage = bounds.measure(buffers, SIZE, calibrate=cp == "CP01", calibrated=calibrated)
    return viewport, coverage


def structural_score(viewports):
    if viewports.keys() != {"rust", "unreal"}:
        return {"status": "UNAVAILABLE", "reason": "missing_valid_native_viewport"}
    try:
        scores = image_compare.compare_images(
            viewports["unreal"], viewports["rust"], ssim_threshold=mask.SSIM,
            min_tile_ssim=mask.TILE_SSIM, max_coverage_delta=1.0,
        )
        return {key: scores[key] for key in ("status", "ssim", "min_tile_ssim", "reason")}
    except ERRORS:
        return {"status": "UNAVAILABLE", "reason": "native_viewport_comparison_unavailable"}


def checkpoint_scores(args, captures, problems):
    seen = {engine: ({}, {}) for engine, _ in ENGINES}
    measured, structure = {}, {}
    for cp in mask.CHECKPOINTS:
        viewports = {}
        for engine, _ in ENGINES:
            key = cp, engine
            capture = captures.get(key)
            if capture is None:
                measured[key] = {"status": "UNAVAILABLE"}
                continue
            cp01 = measured.get(("CP01", engine), {}).get("status") == "AVAILABLE"
            path, measured[key] = coverage_evidence(args, cp, engine, capture, seen[engine], problems, cp01)
            if path is not None:
                viewports[engine] = path
        structure[cp] = structural_score(viewports)
    for key, problem in problems.items():
        cp, engine = key
        measured[key].update({"status": "UNAVAILABLE", "binding_issue": problem})
        if problem.get("viewport_binding_invalid"):
            structure[cp] = {"status": "UNAVAILABLE", "reason": "reused_native_viewport_or_session"}
        if cp == "CP01":
            for later in mask.CHECKPOINTS[1:]:
                measured[later, engine].update({"status": "UNAVAILABLE", "cp01_binding_invalid": True})

    results = {}
    denominator = SIZE[0] * SIZE[1]
    for cp in mask.CHECKPOINTS:
        rust, unreal = measured[cp, "rust"], measured[cp, "unreal"]
        score = bounds.decide(structure[cp], rust, unreal, denominator)
        sensitivity = []
        for row in (rust, unreal):
            copy = {"status": row["status"]}
            if row["status"] == "AVAILABLE":
                copy["endpoint_observations"] = row["stress_observations"]
            sensitivity.append(copy)
        stress = bounds.decide(structure[cp], *sensitivity, denominator)
        results[cp] = {**score, "coverage": {"rust": rust, "unreal": unreal},
                       "stress_coverage_delta_bounds": stress["coverage_delta_bounds"]}
    return results


def assemble(args):
    inputs = Inputs()
    stage = "design_and_live_tool_sources"
    try:
        design = inputs.bind(args.design, DESIGN_SHA256)
        sources = current_sources(inputs)
        pack, sha, window, inventory, installs, provenance = archive_inputs(inputs, args)
        stage = "capture_inventory_and_checkpoint_bindings"
        captures, problems, count = capture_evidence(
            args, pack, sha, window, inventory, installs, provenance["historical_v2"])
        stage = "checkpoint_analysis"
        checkpoints = checkpoint_scores(args, captures, problems)
        stage = "post_analysis_input_revalidation"
        require_no_reuse(args.session)
        require(current_sources(inputs) == sources, "Changed source or unexpected runtime project module")
        inputs.recheck()
    except InputError:
        raise
    except ERRORS as error:
        raise InputError(stage) from error

    summary = {status: [cp for cp, data in checkpoints.items() if data["status"] == status]
               for status in ("PASS", "FAIL", "UNAVAILABLE")}
    status = "FAIL" if summary["FAIL"] else "UNAVAILABLE" if summary["UNAVAILABLE"] else "PASS"
    np = image_compare.np
    return {
        "schema": "w3d-unreal-ios/bw-endpoint-bounds/1", "status": status, "comparison": COMPARISON,
        "checkpoints": checkpoints, "checkpoint_status": summary, "profile": PROFILE, "target_fps": PACING,
        **device.capture_binding(pack, PACING), "coverage_protocol": "bw_endpoint_bounds_a1",
        "comparative_timing": mask.TIMING, "replay_eligible": False,
        "design_sha256": design, "tool_source_sha256": sources,
        "runtime": {"python": sys.version, "comparison_backend": "numpy" if np is not None else "pure_python",
                    "numpy_version": np.__version__ if np is not None else None},
        "analysis_scope": {
            "evidence": "post_hoc_independent_method_on_the_same_signed_u03_controls",
            "measurement": "conditional_observable_endpoint_coverage",
            "unconditional_physical_coverage": "UNAVAILABLE",
            "model": "exclude_mixtures_under_both_linear_box_and_metal_hdr_pretonemap_box_resolve",
            "unreal_attachment_samples": "configured_4_actual_unobserved",
            "minimum_box_sample_weight": [1, 4], "single_layer_transmission_range": [[1, 2], [2, 3]],
            "per_channel_srgb_error_codes": bounds.ERROR_CODES, "stress_error_codes": bounds.STRESS_CODES,
            "error_model": "fixed_assumption_actual_dither_transfer_and_attachment_unobserved",
            "classification_encoding": {"sky": 0, "blocked": 1, "unknown": 2, "order": "row_major"},
            "viewport_role": "restoration_control_consistency_and_native_structure_only",
            "reconstructed_evidence_files": count,
        },
        "thresholds": {"ssim_min": mask.SSIM, "tile_ssim_min": mask.TILE_SSIM,
                       "coverage_min": [1, 50], "maximum_coverage_delta": [1, 20]},
        "provenance": provenance,
    }


class Unique(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"duplicate flag {option_string}")
        setattr(namespace, self.dest, True if self.nargs == 0 else values)


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--session", action=Unique, required=True, help="canonical original v2 archive root")
    cli.add_argument("--packs", action=Unique, required=True, help="canonical u03_ios4_v1 pack root")
    cli.add_argument("--v2-source", action=Unique, required=True, help="canonical frozen v2 source checkout root")
    cli.add_argument("--design", action=Unique, required=True, help="canonical frozen design Markdown path")
    cli.add_argument("--output", action=Unique, required=True, help="canonical new private directory (parent exists)")
    cli.add_argument("--verify", action=Unique, nargs=0, help="recompute and verify an existing result without rewriting it")
    cli.add_argument("--expected-sha256", action=Unique, help="independently retained all.json digest for --verify")
    return cli


def validate_roots(args):
    for name in ("session", "packs", "v2_source", "design", "output"):
        setattr(args, name, canonical(getattr(args, name)))
    disjoint(args.output, args.session, args.packs, args.v2_source, args.design, ROOT / SOURCES["endpoint_gate"])
    for root in (args.session, args.packs, args.v2_source, args.output.parent):
        checked(root, directory=True)
    checked(args.design)
    if args.verify:
        checked(args.output, directory=True)
    else:
        require(not any(child.name.casefold() == args.output.name.casefold() for child in args.output.parent.iterdir()),
                "Output directory already exists")


def encode(document):
    return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def verify_output(output, expected, report_bytes=None):
    require({path.name for path in output.iterdir()} == {"all.json", "all.sha256.json"},
            "Unexpected endpoint result files")
    report = checked(output / "all.json").read_bytes()
    pin = mask.strict_json(checked(output / "all.sha256.json"))
    require(hashlib.sha256(report).hexdigest() == expected
            and pin == {"report_sha256": expected, "design_sha256": DESIGN_SHA256}
            and (report_bytes is None or report == report_bytes), "Endpoint result differs from its independent pin")
    return report


def write_output(output, report):
    # One private, exclusive new directory. No existing result can be overwritten.
    output.mkdir(mode=0o700)
    def private_file(path, flags):
        return os.open(path, flags, 0o600)

    with open(output / "all.json", "xb", opener=private_file) as stream:
        stream.write(report)
    digest = hashlib.sha256(report).hexdigest()
    with open(output / "all.sha256.json", "xb", opener=private_file) as stream:
        stream.write(encode({"report_sha256": digest, "design_sha256": DESIGN_SHA256}))
    return digest


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if bool(args.verify) != (args.expected_sha256 is not None) or (
            args.verify and not mask.SHA256.fullmatch(args.expected_sha256)):
        cli.error("--verify requires --expected-sha256 with a lowercase SHA-256 digest")
    try:
        validate_roots(args)
        if args.verify:
            verify_output(args.output, args.expected_sha256)
        report = assemble(args)
        data = encode(report)
        if args.verify:
            verify_output(args.output, args.expected_sha256, data)
            sha = args.expected_sha256
        else:
            sha = write_output(args.output, data)
    except InputError as error:
        print(f"UNAVAILABLE ({error.stage})", file=sys.stderr)
        return 2
    except ERRORS:
        print("UNAVAILABLE (endpoint result or canonical input path)", file=sys.stderr)
        return 2
    print(f"{report['status']} {sha}")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
