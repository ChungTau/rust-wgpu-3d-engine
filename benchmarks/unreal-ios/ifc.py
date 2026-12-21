"""Convert the local Central IFC CEV1 source into shared resident clay meshes."""

from array import array
from dataclasses import dataclass, field
import hashlib
from math import isfinite
import mmap
import os
from pathlib import Path
import struct
import sys

SOURCE = Path("workspace/phase2_scene.bin")
ORIGIN = Path("config/tile_origin.json")
SOURCE_SHA256 = "6c58429340b165a0d6b3e994ac9bee9b793fe53fe6c3591705ae55ea9146db52"
ORIGIN_SHA256 = "f5c38526f5f31a5a0bb9b7b9213d3435498f28418c63987fb7444744b7b6c3ca"
SOURCE_BYTES = 117449791
# Group count, bucket count, all/retained vertices and triangles, and drops in source/UE space.
RECIPE_COUNTS = (14, 23, 2415137, 2414066, 1736985, 1736385, 589, 11)
TILE = "11-SW-8B"
LOCAL_ORIGIN = (833750, 816200, 0)
RECIPE = "cev1_resident_clay_v1"
VARIANT = "ifc_v1"
SELECTION = ("U03", VARIANT)
FEATURES = ("camera_cut",)

CEV1_HEADER = struct.Struct("<4sII6f")
SOURCE_VERTEX = struct.Struct("<10f")
MESH_HEADER = struct.Struct("<4s7I")
MESH_VERTEX = struct.Struct("<12f")
GROUP = struct.Struct("<4I")
U32 = struct.Struct("<I")
TRIANGLE = struct.Struct("<3I")
XYZ = struct.Struct("<3f")
MAX_SOURCE_BYTES = 256 * 1024 * 1024
MAX_BUFFER_BYTES = 256 * 1024 * 1024
WHITE = (1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Group:
    name: str
    vertex_offset: int
    vertex_count: int
    index_offset: int
    index_count: int


@dataclass(frozen=True)
class Layout:
    groups: list
    vertex_start: int
    index_start: int
    bounds_min: tuple
    bounds_max: tuple


@dataclass
class Bounds:
    minimum: list = field(default_factory=lambda: [float("inf")] * 3)
    maximum: list = field(default_factory=lambda: [float("-inf")] * 3)

    def include(self, point):
        for axis, coordinate in enumerate(point):
            if coordinate < self.minimum[axis]:
                self.minimum[axis] = coordinate
            if coordinate > self.maximum[axis]:
                self.maximum[axis] = coordinate


@dataclass
class Bucket:
    id: str
    vertices: bytearray = field(default_factory=bytearray)
    indices: array = field(default_factory=lambda: array("I"))
    bounds: Bounds = field(default_factory=Bounds)
    source_face_order: object = field(default_factory=hashlib.sha256)


def layout(data):
    if not CEV1_HEADER.size <= len(data) <= MAX_SOURCE_BYTES:
        raise ValueError("CEV1 file is outside the accepted size")
    magic, version, count, *bounds = CEV1_HEADER.unpack_from(data)
    low, high = tuple(bounds[:3]), tuple(bounds[3:])
    if (magic, version) != (b"CEV1", 1) or not 1 <= count <= 256:
        raise ValueError("Expected a CEV1 v1 header with 1 to 256 groups")
    if not all(map(isfinite, bounds)) or any(a > b for a, b in zip(low, high)):
        raise ValueError("Invalid CEV1 bounds")

    groups = []
    names = set()
    cursor = CEV1_HEADER.size
    vertices = indices = 0
    for _ in range(count):
        if cursor + U32.size > len(data):
            raise ValueError("Truncated CEV1 group name length")
        name_size, = U32.unpack_from(data, cursor)
        cursor += U32.size
        end = cursor + name_size
        if not 1 <= name_size <= 1024 or end + GROUP.size > len(data):
            raise ValueError("Invalid CEV1 group name length or truncated group")
        name = data[cursor:end].decode("utf-8")
        if not name.isprintable() or name in names:
            raise ValueError("Invalid or duplicate CEV1 group name")
        names.add(name)
        vertex_offset, vertex_count, index_offset, index_count = GROUP.unpack_from(data, end)
        if (vertex_offset, index_offset) != (vertices, indices):
            raise ValueError(f"{name}: CEV1 group ranges must be contiguous and disjoint")
        if not vertex_count or not index_count or index_count % 3:
            raise ValueError(f"{name}: CEV1 group requires vertices and complete triangles")
        if vertex_count * MESH_VERTEX.size > MAX_BUFFER_BYTES or index_count * U32.size > MAX_BUFFER_BYTES:
            raise ValueError(f"{name}: CEV1 group exceeds the shared mesh buffer limits")
        groups.append(Group(name, vertex_offset, vertex_count, index_offset, index_count))
        vertices += vertex_count
        indices += index_count
        cursor = end + GROUP.size

    index_start = cursor + vertices * SOURCE_VERTEX.size
    if index_start + indices * U32.size != len(data):
        raise ValueError("CEV1 payload byte length does not match its group ranges")
    return Layout(groups, cursor, index_start, low, high)


def w3d_basis(point):
    east, north, height = point
    return east, height, -north


def group_vertices(data, source, group):
    start = source.vertex_start + group.vertex_offset * SOURCE_VERTEX.size
    stop = start + group.vertex_count * SOURCE_VERTEX.size
    # Round each coordinate exactly as FVector3f(Point(...)) does in Unreal.
    ue_positions = array("f")
    bounds = Bounds()
    with memoryview(data)[start:stop] as records:
        for vertex in SOURCE_VERTEX.iter_unpack(records):
            if not all(map(isfinite, vertex)):
                raise ValueError(f"{group.name}: non-finite CEV1 vertex")
            east, north, height = vertex[:3]
            bounds.include((east, north, height))
            ue_positions.extend((100 * north, 100 * east, 100 * height))
    if (any(a < b for a, b in zip(bounds.minimum, source.bounds_min))
            or any(a > b for a, b in zip(bounds.maximum, source.bounds_max))
            or any(not isfinite(value) for value in ue_positions)):
        raise ValueError(f"{group.name}: position outside finite CEV1 or Unreal bounds")
    return start, ue_positions, bounds


def degenerate(a, b, c):
    ax, ay, az = a
    ux, uy, uz = b[0] - ax, b[1] - ay, b[2] - az
    vx, vy, vz = c[0] - ax, c[1] - ay, c[2] - az
    return uy * vz == uz * vy and uz * vx == ux * vz and ux * vy == uy * vx


def write_bucket(out_dir, manifest, shared, bucket):
    vertex_count = len(bucket.vertices) // MESH_VERTEX.size
    index_count = len(bucket.indices)
    name = f"{bucket.id}.mesh.w3dbin"
    path = out_dir / name
    if bucket.indices.itemsize != U32.size:
        raise ValueError("Expected native 32-bit unsigned integer storage")
    if sys.byteorder != "little":
        bucket.indices.byteswap()
    with path.open("xb") as file:
        file.write(MESH_HEADER.pack(shared.MAGIC, shared.BIN_VERSION, shared.KIND_MESH, 0,
                                    vertex_count, index_count, MESH_VERTEX.size, 0))
        file.write(bucket.vertices)
        bucket.indices.tofile(file)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    manifest["meshes"].append({
        "id": bucket.id, "vertex_count": vertex_count, "index_count": index_count,
        "triangle_count": index_count // 3, "usage": "static",
        "bounds_min": bucket.bounds.minimum, "bounds_max": bucket.bounds.maximum,
        "binary_file": name, "sha256": digest,
    })
    manifest["asset_hashes"]["payloads"][name] = digest
    return vertex_count


def convert_group(data, source, group, group_id, out_dir, manifest, scenes):
    vertex_start, ue_positions, source_bounds = group_vertices(data, source, group)
    index_start = source.index_start + group.index_offset * U32.size
    index_stop = index_start + group.index_count * U32.size
    # One source vertex has exactly one material key, so one packed remap
    # suffices even when a group contains several materials.
    remap = array("i", [-1]) * group.vertex_count
    buckets = {}
    source_drops = ue_drops = 0
    with memoryview(data)[index_start:index_stop] as faces:
        for face, (a, b, c) in enumerate(TRIANGLE.iter_unpack(faces), group.index_offset // 3):
            if a >= group.vertex_count or b >= group.vertex_count or c >= group.vertex_count:
                raise ValueError(f"{group.name}: out-of-range local index in source face {face}")
            va = vertex_start + a * SOURCE_VERTEX.size
            vb = vertex_start + b * SOURCE_VERTEX.size
            vc = vertex_start + c * SOURCE_VERTEX.size
            key = data[va + 24:va + 40]
            if key != data[vb + 24:vb + 40] or key != data[vc + 24:vc + 40]:
                raise ValueError(f"{group.name}: material varies across source face {face}")
            if degenerate(XYZ.unpack_from(data, va), XYZ.unpack_from(data, vb), XYZ.unpack_from(data, vc)):
                source_drops += 1
                continue
            if degenerate(ue_positions[3 * a:3 * a + 3], ue_positions[3 * b:3 * b + 3],
                          ue_positions[3 * c:3 * c + 3]):
                ue_drops += 1
                continue

            bucket = buckets.get(key)
            if bucket is None:
                bucket = Bucket(f"ifc_g{group_id:02d}_b{len(buckets):02d}")
                buckets[key] = bucket
            bucket.source_face_order.update(U32.pack(face))
            for index, offset in ((a, va), (b, vb), (c, vc)):
                new_index = remap[index]
                if new_index < 0:
                    point = w3d_basis(XYZ.unpack_from(data, offset))
                    normal = w3d_basis(XYZ.unpack_from(data, offset + XYZ.size))
                    if normal == (0.0, 0.0, 0.0):
                        raise ValueError(f"{group.name}: zero normal on retained source face {face}")
                    new_index = len(bucket.vertices) // MESH_VERTEX.size
                    remap[index] = new_index
                    bucket.vertices.extend(MESH_VERTEX.pack(*point, *normal, 0.0, 0.0, *WHITE))
                    bucket.bounds.include(point)
                bucket.indices.append(new_index)

    if not buckets:
        raise ValueError(f"{group.name}: no triangles remain after degenerate removal")
    emitted = []
    for key, bucket in buckets.items():
        red, green, blue, roughness = struct.unpack("<4f", key)
        count = write_bucket(out_dir, manifest, scenes.shared, bucket)
        scenes.node(manifest, bucket.id, bucket.id, "ifc_clay")
        manifest["nodes"][-1]["tint"] = [red, green, blue, 1.0]
        emitted.append({
            "mesh_id": bucket.id, "linear_rgb": [red, green, blue], "roughness": roughness,
            "vertex_count": count, "triangle_count": len(bucket.indices) // 3,
            "source_faces_le_u32_sha256": bucket.source_face_order.hexdigest(),
        })
    faces_kept = sum(bucket["triangle_count"] for bucket in emitted)
    source_faces = group.index_count // 3
    if faces_kept + source_drops + ue_drops != source_faces:
        raise ValueError(f"{group.name}: incomplete source face coverage")
    return {
        "name": group.name, "source_bounds_min": source_bounds.minimum,
        "source_bounds_max": source_bounds.maximum, "source_vertex_offset": group.vertex_offset,
        "source_vertex_count": group.vertex_count, "source_first_face": group.index_offset // 3,
        "source_triangle_count": source_faces, "triangle_count": faces_kept,
        "source_degenerate_count": source_drops, "ue_cm_degenerate_count": ue_drops,
        "buckets": emitted,
    }


def get_city_root():
    root = os.environ.get("W3D_IFC_ROOT")
    if not root:
        raise ValueError("Set W3D_IFC_ROOT to the local city-engine checkout to verify the IFC pack")
    return Path(root)


def validate_origin(path, scenes):
    if (not path.is_file() or path.stat().st_size > 16384 or scenes.digest(path) != ORIGIN_SHA256):
        raise ValueError("Local IFC origin does not match the pinned 11-SW-8B source")
    origin = scenes.json_read(path)
    if (origin["tile"], origin["crs"], origin["vertical_datum"], tuple(origin["local_origin"])) != (
            TILE, "EPSG:2326", "EPSG:5738", LOCAL_ORIGIN):
        raise ValueError("Invalid IFC origin tile, coordinate reference systems or local origin")
    if tuple(origin[f"LOCAL_ORIGIN_{axis}"] for axis in "XYZ") != LOCAL_ORIGIN:
        raise ValueError("Conflicting IFC origin records")
    return origin


def replay(manifest, scenes):
    landmark = (704.825, 68.049, 205.0)
    district = (340.0, 220.0, 35.0)
    street = (171.0, 196.0, 3.202433)
    positions = (
        (0.0, (640.0, 620.0, 235.0), landmark),
        (9.0, (660.0, 620.0, 235.0), landmark),
        (10.0, (640.0, 620.0, 235.0), district),
        (19.0, (660.0, 620.0, 235.0), district),
        (20.0, (151.0, 208.0, 5.502433), street),
        (30.0, (640.0, 620.0, 235.0), landmark),
    )
    poses = [scenes.pose(t, w3d_basis(eye), w3d_basis(target)) for t, eye, target in positions]
    manifest["camera_path"].update(fov_y_deg=46.0, near=0.3, far=4500.0)
    scenes.camera(manifest, poses)
    scenes.checkpoints(manifest, zip(("Two IFC", "District", "Street"), (poses[0], poses[2], poses[4])))


def build(out_dir, city_root, scenes, *, aligned=False):
    origin = validate_origin(city_root / ORIGIN, scenes)
    manifest = scenes.shared._base_manifest(*SELECTION, seed=0, initialize_renderer=True, duration_s=30.0)
    scenes.material(manifest, "ifc_clay", list(WHITE), shader_model="unlit", cull="none")
    manifest["lighting"]["directional"]["intensity"] = 0.0
    manifest["lighting"]["ambient"]["intensity"] = 0.0
    replay(manifest, scenes)
    manifest["visibility_expectations"].update(
        expected_non_bg_min_ratio=0.02,
        notes="Central 11-SW-8B CEV1 resident geometry with source linear RGB.",
    )

    with (city_root / SOURCE).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != SOURCE_BYTES:
            raise ValueError("Local IFC CEV1 byte length differs from the pinned source")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
                raise ValueError("Local IFC CEV1 SHA-256 differs from the pinned source")
            source = layout(data)
            groups = [convert_group(data, source, group, i, out_dir, manifest, scenes)
                      for i, group in enumerate(source.groups)]

    totals = {
        "group_count": len(groups), "bucket_count": len(manifest["meshes"]),
        "source_vertex_count": sum(group["source_vertex_count"] for group in groups),
        "vertex_count": sum(mesh["vertex_count"] for mesh in manifest["meshes"]),
        "source_triangle_count": sum(group["source_triangle_count"] for group in groups),
        "triangle_count": sum(mesh["triangle_count"] for mesh in manifest["meshes"]),
        "source_degenerate_count": sum(group["source_degenerate_count"] for group in groups),
        "ue_cm_degenerate_count": sum(group["ue_cm_degenerate_count"] for group in groups),
    }
    if tuple(totals.values()) != RECIPE_COUNTS:
        raise ValueError("IFC geometry totals differ from the pinned conversion recipe")
    manifest["unreal_ios"] = {
        "suite": scenes.SUITE, "required_features": list(FEATURES), "local_light_count": 0,
        "camera_cuts_s": [10.0, 20.0, 30.0], "camera_policy": scenes.CAMERA_POLICY,
        "msaa_by_profile": scenes.PROFILE, "warmup_s": 10.0, "minimum_checkpoint_foreground": 0.02,
        "ifc": {
            "display_name": "IFC", "recipe": RECIPE, "tile": TILE, "source_sha256": SOURCE_SHA256,
            "origin_sha256": ORIGIN_SHA256, "source_bytes": SOURCE_BYTES,
            "horizontal_crs": origin["crs"], "vertical_datum": origin["vertical_datum"],
            "source_origin_m": origin["local_origin"], "source_space": "local east north height metres",
            "w3d_axes": ["east", "height", "-north"], "source_bounds_min": source.bounds_min,
            "source_bounds_max": source.bounds_max, "source_color": "linear RGB and metadata roughness",
            "degenerate_rule": "exact f64 cross product from source f32 or Unreal centimetre f32 points",
            "exclusions": ["viewer sidecars", "textures", "lighting", "LOD", "instancing", "streaming"],
            "totals": totals, "groups": groups,
        },
    }
    if aligned:
        scenes.apply_ios4(manifest)
    return scenes.shared._finalize_manifest(out_dir, manifest)
