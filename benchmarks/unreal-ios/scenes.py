"""Generate and validate the fixed Unreal/Rust workload packs offline."""

import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
UNITY = ROOT.parent / "unity-ios"
sys.path.insert(0, str(UNITY / "shared/generators"))

import generate_scenes as shared
import ifc
from math_coords import mat4_identity, mat4_mul, mat4_rotation_y, mat4_scale, mat4_translation
from validate_scenes import validate_manifest_dir

SCENES = {
    "U01": ("default",),
    "U02": ("1000", "10000", "100000"),
    "U03": ("1x", "dense"),
    "U04": ("default",),
    "U05": ("default",),
    "U06": ("16", "64", "256"),
    "U07": ("moderate",),
    "U08": ("default",),
    "U09": ("1x",),
    "U10": ("1x",),
}
CITY = ("instancing", "instance_tint", "lambert", "textured", "local_lights", "lod", "alpha_blend")
FEATURES = {
    "U01": (),
    "U02": ("instancing", "instance_tint", "lambert"),
    "U03": CITY,
    "U04": ("lambert", "textured", "local_lights"),
    "U05": ("instancing", "lambert", "textured", "alpha_mask", "directional_shadows"),
    "U06": ("instancing", "lambert", "local_lights"),
    "U07": ("alpha_blend",),
    "U08": ("pbr", "textured"),
    "U09": (*CITY, "camera_cut"),
    "U10": (*CITY, "sustained"),
}
PROFILE = {"forward": 4, "deferred": 1}
SUITE = "w3d-unreal-ios/1"
CAMERA_POLICY = "linear_hold_before_cut_v1"
IOS4_PIXEL_PROTOCOL = "ios4_1208x2624_v1"
IOS4_IFC = "ifc_ios4_v1"
IOS4_CONTROL = "u03_ios4_v1"
PACK_VARIANTS = {
    ifc.VARIANT: ifc.SELECTION,
    IOS4_IFC: ifc.SELECTION,
    IOS4_CONTROL: ("U03", "1x"),
}
IFC_VARIANTS = (ifc.VARIANT, IOS4_IFC)
IOS4_VARIANTS = (IOS4_IFC, IOS4_CONTROL)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path):
    def object_from_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=object_from_pairs,
                      parse_constant=reject_constant)


def json_write(path, document):
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def replay_hash(manifest):
    replay = {key: manifest[key] for key in ("camera_path", "checkpoints")}
    replay.update({key: manifest["unreal_ios"][key] for key in ("camera_cuts_s", "camera_policy")})
    return hashlib.sha256(json.dumps(replay, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def transform(position, scale):
    return mat4_mul(mat4_translation(*position), mat4_scale(*scale))


def material(manifest, name, color, texture=None, *, shader_model="lambert", blend="opaque", **extra):
    manifest["materials"].append({
        "id": name, "shader_model": shader_model, "base_color": color, "texture_id": texture,
        "blend": blend, "cull": "none" if blend == "mask" else "back",
        "depth_test": True, "depth_write": True, **extra,
    })


def node(manifest, name, mesh, material_id, matrix=None, instances=None):
    manifest["nodes"].append({
        "id": name, "mesh_id": mesh, "material_id": material_id,
        "transform_cols": mat4_identity() if matrix is None else matrix,
        "tint": [1.0, 1.0, 1.0, 1.0], "visible": True,
        "instance_group_id": instances, "lod_group_id": None,
    })


def pose(t, eye, target):
    return {"t": t, "eye": eye, "target": target, "up": [0.0, 1.0, 0.0]}


def camera(manifest, poses):
    manifest["camera_path"]["keyframes"] = poses


def checkpoints(manifest, views):
    manifest["checkpoints"] = [
        {"id": f"CP{index:02}", "label": label, "region_focus": label, **view}
        for index, (label, view) in enumerate(views, 1)
    ]


def interior(out_dir, density):
    manifest = shared._base_manifest("U04", density, 1104, True, duration_s=30.0)
    shared._write_mesh(out_dir, manifest, "structure", *shared.make_box_mesh())
    shared._write_mesh(out_dir, manifest, "terrain", *shared.make_plane_mesh(48.0, 48.0, 12, 6.0))
    shared._write_texture(out_dir, manifest, "paving", 128, 128, shared.make_asphalt_rgba8(128, 66), mipmaps=False)
    shared._write_texture(out_dir, manifest, "tiles", 128, 128, shared.make_checker_rgba8(128, 8), mipmaps=False)
    material(manifest, "outdoor", [0.75, 0.76, 0.80, 1.0], "paving")
    material(manifest, "room", [0.66, 0.56, 0.42, 1.0])
    material(manifest, "floor", [0.72, 0.68, 0.63, 1.0], "tiles")
    material(manifest, "furniture", [0.38, 0.16, 0.08, 1.0])
    node(manifest, "courtyard", "terrain", "outdoor", mat4_translation(0.0, -0.15, -6.0))
    parts = [
        ("floor", "floor", (0, -0.1, 3.5), (12, 0.2, 13)),
        ("ceiling", "room", (0, 4.2, 3.5), (12, 0.3, 13)),
        ("wall_left", "room", (-6, 2, 3.5), (0.25, 4, 13)),
        ("wall_right", "room", (6, 2, 3.5), (0.25, 4, 13)),
        ("back_wall", "room", (0, 2, 10), (12, 4, 0.25)),
        ("door_left", "room", (-4.05, 2, -3.0), (3.9, 4, 0.30)),
        ("door_right", "room", (4.05, 2, -3.0), (3.9, 4, 0.30)),
        ("lintel", "room", (0, 3.75, -3.0), (4.2, 0.5, 0.30)),
        ("counter", "furniture", (-3.6, 0.5, 1.2), (2.2, 1.0, 4.2)),
    ]
    for index in range(5):
        parts.append((f"column_{index}", "room", (3.0 if index % 2 else -3.0, 1.7, -6 - 2*index),
                      (0.8, 3.4, 0.8)))
    for name, material_id, position, scale in parts:
        node(manifest, name, "structure", material_id, transform(position, scale))
    manifest["lighting"]["local_lights"] = [
        {"id": f"fixture_{index}", "kind": "point", "position": [x, 3.2, z],
         "color": [1.0, 0.77, 0.54], "intensity": 5.0, "range": 8.0}
        for index, (x, z) in enumerate(((-3.5, 6), (3.5, 6), (0, -0.5)))
    ]
    views = [pose(0.0, [2.8, 1.8, 8], [0, 1.6, -3]), pose(8.0, [0, 1.7, 1], [0, 1.6, -6]),
             pose(14.0, [0, 1.7, -4], [0, 2, -12]), pose(18.0, [-1, 1.8, -8], [7, 2, -8]),
             pose(22.0, [-2, 2, -12], [0, 2, -2]),
             pose(30.0, [-2, 2, -12], [0, 2, -2])]
    camera(manifest, views)
    checkpoints(manifest, zip(("interior", "threshold", "outside", "facade"), [views[i] for i in (0, 1, 2, 4)]))
    return manifest


def leaf_rgba(size):
    rgba = bytearray()
    for row in range(size):
        for col in range(size):
            x = (col + 0.5) / size * 2.0 - 1.0
            y = (row + 0.5) / size * 2.0 - 1.0
            outline = abs(x + y * 0.25) * (1.2 + abs(y)) + abs(y) ** 2
            mask = 255 if outline < 0.90 and (row + col * 3) % 67 > 2 else 0
            green = 92 + (col * 7 + row * 13) % 48
            rgba.extend((38, green, 27, mask))
    return bytes(rgba)


def foliage(out_dir, density):
    manifest = shared._base_manifest("U05", density, 1105, True, duration_s=30.0)
    shared._write_mesh(out_dir, manifest, "leaf_card", *shared.make_quad_mesh(1.65, 2.4))
    shared._write_mesh(out_dir, manifest, "park", *shared.make_plane_mesh(70.0, 70.0, 12))
    shared._write_texture(out_dir, manifest, "leaf_mask", 64, 64, leaf_rgba(64), mipmaps=False,
                          address_mode="clamp")
    material(manifest, "ground", [0.26, 0.37, 0.20, 1.0])
    material(manifest, "leaves", [1.0, 1.0, 1.0, 1.0], "leaf_mask",
             blend="mask", alpha_cutoff=0.5)
    node(manifest, "park_plane", "park", "ground")
    cards = []
    for x in range(-8, 9):
        for z in range(-9, 4):
            if abs(x) <= 1:
                continue
            origin = (x * 2.2 + ((x + z) % 3) * 0.27, 1.2, z * 2.2)
            for angle in (0.03 * (x + z), 1.57 + 0.03 * (x + z)):
                matrix = mat4_mul(mat4_translation(*origin), mat4_rotation_y(angle))
                cards.append((matrix, (1.0, 1.0, 1.0, 1.0)))
    shared._write_instances(out_dir, manifest, "leaf_cards", cards)
    node(manifest, "hedges", "leaf_card", "leaves", instances="leaf_cards")
    manifest["lighting"]["directional"]["casts_shadows"] = True
    views = [pose(0.0, [2, 2.4, 12], [0, 1.8, -10]), pose(12.0, [0.2, 3.0, 0], [5, 1.5, -8]),
             pose(22.0, [0, 10, -19], [-8, 0, -4]), pose(30.0, [2, 2.4, 12], [0, 1.8, -10])]
    camera(manifest, views)
    checkpoints(manifest, zip(("path", "leaf_edges", "shadow_coverage"), views))
    return manifest


def pbr(out_dir, density):
    manifest = shared._base_manifest("U08", density, 1108, True, duration_s=30.0)
    shared._write_mesh(out_dir, manifest, "sphere", *shared.make_uv_sphere_mesh(0.65, 48, 32))
    shared._write_mesh(out_dir, manifest, "floor", *shared.make_plane_mesh(16.0, 16.0, 8, 4.0))
    shared._write_texture(out_dir, manifest, "tile", 2048, 2048, shared.make_facade_rgba8(2048, 1108), mipmaps=False)
    material(manifest, "stage", [0.6, 0.6, 0.6, 1.0], "tile", shader_model="pbr", metallic=0.0, roughness=0.8)
    node(manifest, "stage", "floor", "stage")
    for row, metallic in enumerate((0.0, 0.5, 1.0)):
        for col, roughness in enumerate((0.12, 0.38, 0.64, 0.90)):
            name = f"sample_{row}_{col}"
            material(manifest, name, [0.92, 0.81, 0.72, 1.0], "tile", shader_model="pbr",
                     metallic=metallic, roughness=roughness)
            node(manifest, name, "sphere", name, mat4_translation((col - 1.5)*1.6, 0.65, -row*1.8))
    views = [pose(0.0, [0, 4, 10], [0, 0.6, -1.8]), pose(15.0, [-3.5, 2.6, 4.8], [0, 0.6, -1.8]),
             pose(30.0, [0, 4, 10], [0, 0.6, -1.8])]
    camera(manifest, views)
    checkpoints(manifest, zip(("material_grid", "grazing_specular"), views))
    return manifest


def extend_city(out_dir, manifest):
    shared._write_mesh(out_dir, manifest, "district_ground", *shared.make_plane_mesh(680.0, 680.0, 40, 68.0))
    manifest["nodes"].remove(next(node for node in manifest["nodes"] if node["id"] == "city_ground_node"))
    node(manifest, "district_ground", "district_ground", "mat_asphalt")
    rng = shared.Xoshiro128PlusPlus(3303)
    records = {"north": [], "south": []}
    for x in range(-32, 33):
        for z in range(-32, 33):
            # Retain the S09 center, with perimeter blocks separated by arterial roads.
            if max(abs(x), abs(z)) < 6 or x % 5 == 0 or z % 6 == 0:
                continue
            height = rng.uniform(7.0, 44.0)
            width, depth = rng.uniform(4.8, 7.9), rng.uniform(4.8, 7.9)
            building = transform((x * 9.5, height * 0.5, z * 9.5), (width, height, depth))
            tint = rng.uniform(0.82, 1.0)
            records["north" if (x + z) % 2 else "south"].append((building, (tint, tint, tint, 1.0)))
    for (group, buildings), facade in zip(records.items(), ("mat_facade_a", "mat_facade_b")):
        shared._write_instances(out_dir, manifest, group, buildings)
        node(manifest, f"district_{group}", "building_box", facade, instances=group)
    manifest["camera_path"]["far"] = 1200.0
    views = [pose(0.0, [9.5, 18, 144], [0, 18, 0]), pose(12.0, [24, 45, 87], [-130, 11, -40]),
             pose(24.0, [155, 82, 143], [-22, 14, -70]), pose(38.0, [-128, 105, 183], [30, 3, -107]),
             pose(50.0, [5, 230, 273], [0, 16, -30]), pose(60.0, [5, 230, 273], [0, 16, -30])]
    camera(manifest, views)
    checkpoints(manifest, zip(("approach", "district_crossing", "perimeter", "skyline", "overview"), views))
    manifest["visibility_expectations"]["notes"] = "Mixed-height perimeter buildings around the 1x city core."


def apply_ios4(manifest):
    manifest["render_config"].update(reference_width_px=1208, reference_height_px=2624)
    manifest["unreal_ios"]["pixel_protocol"] = IOS4_PIXEL_PROTOCOL


def build(out_dir, scene, density, *, aligned=False):
    cuts = []
    if scene == "U01":
        manifest = shared.build_s01(out_dir, density)
        checkpoints(manifest, [("clear", manifest["camera_path"]["keyframes"][0])])
    elif scene == "U02":
        manifest = shared.build_s03_or_s04(out_dir, "S03", density, int(density), False, 0.0)
    elif scene in ("U03", "U09", "U10"):
        manifest = shared.build_s09(out_dir, density, 1)
        if scene == "U03" and density == "dense":
            extend_city(out_dir, manifest)
        elif scene == "U09":
            city = manifest["camera_path"]["keyframes"]
            before = pose(18.0, [15, 14, 32], [0, 4, -8])
            after = pose(22.0, [-21, 18, -28], [0, 3, 0])
            camera(manifest, [city[0], city[1], before, after, *city[3:]])
            cuts = [22.0]
            checkpoints(manifest, [("flight_entry", city[0]), ("pre_teleport", before),
                                   ("post_teleport", after), ("stationary", city[-2])])
        elif scene == "U10":
            manifest["render_config"]["duration_s"] = 600.0
    elif scene == "U04":
        manifest = interior(out_dir, density)
    elif scene == "U05":
        manifest = foliage(out_dir, density)
    elif scene == "U06":
        manifest = shared.build_s07(out_dir, density, int(density))
    elif scene == "U07":
        manifest = shared.build_s08(out_dir, density)
    else:
        manifest = pbr(out_dir, density)
    manifest["scene_id"] = scene
    manifest["unreal_ios"] = {
        "suite": SUITE,
        "required_features": list(FEATURES[scene]),
        "local_light_count": len(manifest["lighting"]["local_lights"]),
        "camera_cuts_s": cuts,
        "camera_policy": CAMERA_POLICY,
        "msaa_by_profile": PROFILE,
        "warmup_s": 30.0 if scene == "U10" else 10.0,
        "minimum_checkpoint_foreground": 0.0 if scene == "U01" else 0.02,
    }
    if aligned:
        apply_ios4(manifest)
    return shared._finalize_manifest(out_dir, manifest)


def scene_entries():
    for scene, densities in SCENES.items():
        for density in densities:
            yield scene, density, f"{scene}/{density}/manifest.json"


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    index = {"suite": SUITE, "scenes": []}
    for scene, density, relative in scene_entries():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = build(path.parent, scene, density)
        index["scenes"].append({"scene": scene, "density": density, "manifest": relative,
                                "manifest_sha256": digest(path), "replay_sha256": replay_hash(manifest)})
    json_write(root / "index.json", index)
    return index


def build_variant(out_dir, variant, city_root=None):
    aligned = variant in IOS4_VARIANTS
    if variant in IFC_VARIANTS:
        if city_root is None:
            city_root = ifc.get_city_root()
        return ifc.build(out_dir, city_root, sys.modules[__name__], aligned=aligned)
    return build(out_dir, *PACK_VARIANTS[variant], aligned=aligned)


def generate_variant(root, variant, city_root=None):
    repo = ROOT.parents[1]
    root = root.resolve()
    if city_root is None and variant in IFC_VARIANTS:
        city_root = ifc.get_city_root()
    if city_root is not None:
        city_root = city_root.resolve(strict=True)
        if root.is_relative_to(city_root):
            raise ValueError("IFC output must be outside the read-only city-engine checkout")
    if root.is_relative_to(repo) and not any(root.is_relative_to(repo / path) for path in ("out", "target")):
        raise ValueError("Variant output in the checkout belongs under the ignored out/ or target/ directory")
    if root.exists():
        raise ValueError("Variant output must be a new directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    scene, density = PACK_VARIANTS[variant]
    relative = f"{scene}/{density}/manifest.json"
    with TemporaryDirectory(prefix=".w3d-unreal-variant-", dir=root.parent) as temp:
        staged = Path(temp) / "pack"
        path = staged / relative
        path.parent.mkdir(parents=True)
        manifest = build_variant(path.parent, variant, city_root)
        index = {
            "suite": SUITE, "variant": variant,
            "scenes": [{"scene": scene, "density": density, "manifest": relative,
                        "manifest_sha256": digest(path), "replay_sha256": replay_hash(manifest)}],
        }
        json_write(staged / "index.json", index)
        staged.rename(root)
    return index


def generate_ifc(root, city_root, *, aligned=False):
    return generate_variant(root, IOS4_IFC if aligned else ifc.VARIANT, city_root)


def validate(root, selection=None):
    index_path = root / "index.json"
    index = json_read(index_path)
    variant = index.get("variant")
    if variant in PACK_VARIANTS:
        if index_path.is_symlink() or set(index) != {"suite", "variant", "scenes"}:
            raise ValueError("Invalid variant pack index")
        scene, density = PACK_VARIANTS[variant]
        expected = [(scene, density, f"{scene}/{density}/manifest.json")]
    elif "variant" not in index:
        expected = list(scene_entries())
    else:
        raise ValueError(f"Unsupported pack variant {variant!r}")
    entries = index.get("scenes")
    if index.get("suite") != SUITE or not isinstance(entries, list) or len(entries) != len(expected):
        raise ValueError("Pack index must include the fixed workload matrix")
    if variant in PACK_VARIANTS and set(entries[0]) != {
            "scene", "density", "manifest", "manifest_sha256", "replay_sha256"}:
        raise ValueError("Invalid variant pack index entry")
    if [(entry["scene"], entry["density"], entry["manifest"]) for entry in entries] != expected:
        raise ValueError("Pack index workload or path mismatch")
    for entry, (scene, density, relative) in zip(entries, expected):
        if selection is not None and selection != (scene, density):
            continue
        path = root / relative
        if variant in PACK_VARIANTS and any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
            raise ValueError(f"{relative}: variant manifest path must be local to the pack")
        if digest(path) != entry["manifest_sha256"]:
            raise ValueError(f"{relative}: manifest SHA-256 mismatch")
        manifest = json_read(path)
        addon = manifest["unreal_ios"]
        if (manifest["scene_id"], manifest["density_label"], addon["suite"]) != (scene, density, SUITE):
            raise ValueError(f"{relative}: manifest identity mismatch")
        features = ifc.FEATURES if variant in IFC_VARIANTS else FEATURES[scene]
        if variant in IOS4_VARIANTS:
            config = manifest["render_config"]
            if (addon.get("pixel_protocol"), config["reference_width_px"], config["reference_height_px"]) != (
                    IOS4_PIXEL_PROTOCOL, 1208, 2624):
                raise ValueError(f"{relative}: invalid aligned iOS pixel protocol")
        if addon["required_features"] != list(features) or addon["msaa_by_profile"] != PROFILE:
            raise ValueError(f"{relative}: manifest feature or profile mismatch")
        if (addon["camera_policy"] != CAMERA_POLICY or replay_hash(manifest) != entry["replay_sha256"]
                or not manifest["checkpoints"]):
            raise ValueError(f"{relative}: missing or changed camera replay/checkpoints")
        payloads = {}
        for asset in manifest["meshes"] + manifest["textures"] + manifest["instances"]:
            name = asset["binary_file"]
            if not re.fullmatch(r"[a-zA-Z0-9_]+\.(?:mesh|tex|inst)\.w3dbin", name):
                raise ValueError(f"{relative}: payload must be a sibling W3DB file")
            if name in payloads or (path.parent / name).is_symlink():
                raise ValueError(f"{relative}: duplicate or symlink payload {name}")
            payloads[name] = asset["sha256"]
        if variant in IFC_VARIANTS:
            if (len({name.lower() for name in payloads}) != len(payloads)
                    or any(not name.endswith(".mesh.w3dbin") for name in payloads)
                    or {item.name for item in path.parent.iterdir()} != {*payloads, "manifest.json"}):
                raise ValueError(f"{relative}: invalid IFC mesh payload inventory")
        if manifest["asset_hashes"]["payloads"] != payloads:
            raise ValueError(f"{relative}: payload inventory mismatch")
        errors = validate_manifest_dir(path.parent)
        if errors:
            raise ValueError(f"{relative}: " + ", ".join(errors))
        with TemporaryDirectory(prefix="w3d-unreal-fixture-") as scratch:
            fixed = Path(scratch)
            if variant in PACK_VARIANTS:
                build_variant(fixed, variant)
            else:
                build(fixed, scene, density)
            if digest(fixed / "manifest.json") != entry["manifest_sha256"]:
                raise ValueError(f"{relative}: manifest differs from the fixed offline fixture")
        if selection is not None:
            return entry, manifest
    if selection is not None:
        raise ValueError(f"Unsupported workload {selection}")
    return len(expected)
