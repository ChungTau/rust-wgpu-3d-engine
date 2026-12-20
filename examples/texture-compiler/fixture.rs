use std::{fmt::Write as _, fs::File, io::Write, path::Path};

use crate::{
    cli::FixtureSize,
    contract::{Fault, Outcome},
    fail,
    publish::Pending,
    reserve,
};

const NAMES: [&str; 4] = ["leaf color.png", "normal.png", "orm.png", "émissive.png"];
const URIS: [&str; 4] = [
    "leaf%20color.png",
    "normal.png",
    "orm.png",
    "%C3%A9missive.png",
];

pub(crate) fn generate(out: &Path, size: FixtureSize) -> Outcome<()> {
    let pending = Pending::new(out)?;
    let root = pending.path();
    let size = size.extent();
    let mut mesh = mesh();
    let length = mesh.len();
    save(&root.join("mesh.bin"), &mesh)?;
    let mut image_views = String::new();
    for (index, name) in NAMES.iter().enumerate() {
        let image = png(size, index)?;
        save(&root.join(name), &image)?;
        mesh.resize(mesh.len().next_multiple_of(4), 0);
        let offset = mesh.len();
        mesh.extend_from_slice(&image);
        image_views.push_str(&format!(
            r#",{{"buffer":0,"byteOffset":{offset},"byteLength":{}}}"#,
            image.len()
        ));
    }
    let external_images = URIS.map(|uri| format!(r#"{{"uri":"{uri}"}}"#)).join(",");
    let external = scene(
        &external_images,
        "",
        &format!(r#""uri":"mesh.bin","byteLength":{length}"#),
    );
    save(&root.join("scene.gltf"), external.as_bytes())?;
    let views = [7, 8, 9, 10]
        .map(|index| format!(r#"{{"bufferView":{index},"mimeType":"image/png"}}"#))
        .join(",");
    let embedded = scene(
        &views,
        &image_views,
        &format!(r#""byteLength":{}"#, mesh.len()),
    );
    let embedded = glb(embedded, mesh)?;
    save(&root.join("scene.glb"), &embedded)?;
    pending.publish()
}

pub(crate) fn generate_paged(out: &Path, size: FixtureSize) -> Outcome<()> {
    let pending = Pending::new(out)?;
    let root = pending.path();
    let side = match size {
        FixtureSize::Tiny => 1,
        FixtureSize::Medium => 8,
        FixtureSize::Large => 32,
        FixtureSize::Stress => 128,
    };
    let mut patches = [Terrain::grid(side, 0), Terrain::grid(side, 1)];
    save(&root.join("terrain-color.png"), &png(size.extent(), 0)?)?;
    save_terrain(root, "coarse", &patches)?;
    for (parent, child) in [("coarse", "middle"), ("middle", "fine")] {
        let mut mapping = String::new();
        for (mesh, patch) in patches.iter_mut().enumerate() {
            patch.refine(mesh, &mut mapping);
        }
        save(&root.join(format!("{parent}.splits")), mapping.as_bytes())?;
        save_terrain(root, child, &patches)?;
    }
    pending.publish()
}

const TERRAIN_STRIDE: usize = 64;

struct Terrain {
    vertices: Vec<[f32; TERRAIN_STRIDE / 4]>,
    triangles: Vec<[u32; 3]>,
    side: u32,
}

impl Terrain {
    fn grid(side: u32, patch: u32) -> Self {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let stride = side + 1;
        for y in 0..=side {
            for x in 0..=side {
                vertices.push([
                    (x + patch * side) as f32,
                    y as f32,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    x as f32 / side as f32,
                    y as f32 / side as f32,
                    0.45 + patch as f32 * 0.4,
                    0.75,
                    0.35,
                    1.0,
                ]);
            }
        }
        for y in 0..side {
            for x in 0..side {
                let corner = y * stride + x;
                triangles.push([corner, corner + 1, corner + stride + 1]);
                triangles.push([corner, corner + stride + 1, corner + stride]);
            }
        }
        Self {
            vertices,
            triangles,
            side,
        }
    }

    fn refine(&mut self, mesh: usize, mapping: &mut String) {
        let parents = std::mem::take(&mut self.triangles);
        self.triangles.reserve(parents.len() * 3);
        for (parent, [a, b, c]) in parents.into_iter().enumerate() {
            let mut center = self.vertices[a as usize];
            for attribute in [0, 1, 2, 10, 11] {
                center[attribute] = (center[attribute]
                    + self.vertices[b as usize][attribute]
                    + self.vertices[c as usize][attribute])
                    / 3.0;
            }
            // Lift some fan centers while preserving every boundary vertex.
            if parent % 13 == 0 {
                center[2] += 0.125;
            }
            let vertex = self.vertices.len() as u32;
            self.vertices.push(center);
            let first = self.triangles.len();
            self.triangles
                .extend([[a, b, vertex], [b, c, vertex], [c, a, vertex]]);
            writeln!(
                mapping,
                "{mesh} {parent} {first} {} {}",
                first + 1,
                first + 2
            )
            .unwrap();
        }
    }
}

fn save_terrain(root: &Path, name: &str, patches: &[Terrain; 2]) -> Outcome<()> {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes = Vec::new();
    for (mesh, patch) in patches.iter().enumerate() {
        let vertex_offset = bin.len();
        bin.extend(
            patch
                .vertices
                .iter()
                .flatten()
                .flat_map(|value| value.to_le_bytes()),
        );
        let index_offset = bin.len();
        bin.extend(
            patch
                .triangles
                .iter()
                .flatten()
                .flat_map(|value| value.to_le_bytes()),
        );
        let buffer_view = views.len();
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{vertex_offset},"byteLength":{},"byteStride":{TERRAIN_STRIDE},"target":34962}}"#,
            index_offset - vertex_offset
        ));
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{index_offset},"byteLength":{},"target":34963}}"#,
            bin.len() - index_offset
        ));
        let accessor = accessors.len();
        let count = patch.vertices.len();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for vertex in &patch.vertices {
            for axis in 0..3 {
                min[axis] = min[axis].min(vertex[axis]);
                max[axis] = max[axis].max(vertex[axis]);
            }
        }
        accessors.push(format!(
            r#"{{"bufferView":{buffer_view},"componentType":5126,"count":{count},"type":"VEC3","min":{min:?},"max":{max:?}}}"#
        ));
        for (offset, layout) in [(12, "VEC3"), (24, "VEC4"), (40, "VEC2"), (48, "VEC4")] {
            accessors.push(format!(
                r#"{{"bufferView":{buffer_view},"byteOffset":{offset},"componentType":5126,"count":{count},"type":"{layout}"}}"#
            ));
        }
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            buffer_view + 1,
            patch.triangles.len() * 3
        ));
        meshes.push(format!(
            r#"{{"name":"Terrain patch {mesh}","primitives":[{{"attributes":{{"POSITION":{accessor},"NORMAL":{},"TANGENT":{},"TEXCOORD_0":{},"COLOR_0":{}}},"indices":{},"material":{mesh}}}]}}"#,
            accessor + 1, accessor + 2, accessor + 3, accessor + 4, accessor + 5
        ));
    }
    let placement_shift = -((patches[0].side + 16).max(48) as i32);
    let document = format!(
        r#"{{
    "asset":{{"version":"2.0","generator":"texture-compiler paged fixture v1"}},
    "scene":0,"scenes":[{{"nodes":[0,1,2,3]}}],
    "nodes":[{{"mesh":0}},{{"mesh":1}},{{"mesh":0,"translation":[0,{placement_shift},0]}},{{"mesh":1,"translation":[0,{placement_shift},0]}}],
    "buffers":[{{"uri":"{name}.bin","byteLength":{}}}],
    "bufferViews":[{}],"accessors":[{}],"meshes":[{}],
    "images":[{{"uri":"terrain-color.png"}}],
    "textures":[{{"source":0}}],
    "materials":[
      {{"name":"opaque terrain","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}},
      {{"name":"masked terrain","alphaMode":"MASK","alphaCutoff":0.4,"doubleSided":true,
        "pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}
    ]
}}"#,
        bin.len(),
        views.join(","),
        accessors.join(","),
        meshes.join(",")
    );
    save(&root.join(format!("{name}.bin")), &bin)?;
    save(&root.join(format!("{name}.gltf")), document.as_bytes())
}

fn scene(images: &str, image_views: &str, buffer: &str) -> String {
    format!(
        r#"{{
  "asset":{{"version":"2.0","generator":"texture-compiler fixture v1"}},
  "scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
  "buffers":[{{{buffer}}}],
  "bufferViews":[
    {{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962}},
    {{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962}},
    {{"buffer":0,"byteOffset":96,"byteLength":32,"target":34962}},
    {{"buffer":0,"byteOffset":128,"byteLength":12,"target":34963}},
    {{"buffer":0,"byteOffset":140,"byteLength":48,"target":34962}},
    {{"buffer":0,"byteOffset":188,"byteLength":48,"target":34962}},
    {{"buffer":0,"byteOffset":236,"byteLength":32,"target":34962}}{image_views}
  ],
  "accessors":[
    {{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-0.5,0],"max":[0,0.5,0]}},
    {{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"}},
    {{"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"}},
    {{"bufferView":3,"componentType":5123,"count":6,"type":"SCALAR"}},
    {{"bufferView":4,"componentType":5126,"count":4,"type":"VEC3","min":[0,-0.5,0],"max":[1,0.5,0]}},
    {{"bufferView":5,"componentType":5126,"count":4,"type":"VEC3"}},
    {{"bufferView":6,"componentType":5126,"count":4,"type":"VEC2"}}
  ],
  "meshes":[{{"name":"paired quads","primitives":[
    {{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}},
    {{"attributes":{{"POSITION":4,"NORMAL":5,"TEXCOORD_0":6}},"indices":3,"material":1}}
  ]}}],
  "images":[{images}],
  "samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":33071}}],
  "textures":[{{"source":0,"sampler":0}},{{"source":1,"sampler":0}},{{"source":2,"sampler":0}},{{"source":3}}],
  "materials":[
    {{"name":"opaque","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},
      "metallicRoughnessTexture":{{"index":2}},"metallicFactor":0.55,"roughnessFactor":0.7}},
      "normalTexture":{{"index":1,"scale":0.9}},"occlusionTexture":{{"index":2,"strength":0.8}},
      "emissiveFactor":[0.3,0.1,0.2],"emissiveTexture":{{"index":3}}}},
    {{"name":"mask","alphaMode":"MASK","alphaCutoff":0.4,"doubleSided":true,
      "pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"baseColorFactor":[1,1,1,0.8],
      "metallicRoughnessTexture":{{"index":2}},"metallicFactor":0.9,"roughnessFactor":0.65}},
      "normalTexture":{{"index":1,"scale":0.9}},"occlusionTexture":{{"index":2,"strength":0.6}},
      "emissiveFactor":[0.2,0.4,0.1],"emissiveTexture":{{"index":3}}}}
  ]
}}
"#
    )
}

fn mesh() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(268);
    for left in [-1.0_f32, 0.0] {
        let right = left + 1.0;
        for p in [
            [left, -0.5, 0.0],
            [right, -0.5, 0.0],
            [right, 0.5, 0.0],
            [left, 0.5, 0.0],
        ] {
            bytes.extend(p.into_iter().flat_map(f32::to_le_bytes));
        }
        bytes.extend(
            [0.0, 0.0, 1.0_f32]
                .into_iter()
                .cycle()
                .take(12)
                .flat_map(f32::to_le_bytes),
        );
        bytes.extend(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        if left < 0.0 {
            bytes.extend(
                [0_u16, 1, 2, 0, 2, 3]
                    .into_iter()
                    .flat_map(u16::to_le_bytes),
            );
        }
    }
    bytes
}

fn glb(mut json: String, mut bin: Vec<u8>) -> Outcome<Vec<u8>> {
    for _ in json.len()..json.len().next_multiple_of(4) {
        json.push(' ');
    }
    bin.resize(bin.len().next_multiple_of(4), 0);
    let len = |count| u32::try_from(count).map_err(|err| fail(Fault::Limit, err));
    let total = 28 + json.len() + bin.len();
    let mut out = reserve(total)?;
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2_u32.to_le_bytes());
    out.extend_from_slice(&len(total)?.to_le_bytes());
    out.extend_from_slice(&len(json.len())?.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&len(bin.len())?.to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.append(&mut bin);
    Ok(out)
}

fn png([width, height]: [u32; 2], index: usize) -> Outcome<Vec<u8>> {
    let mut bytes = reserve((width * height * 4) as usize)?;
    for y in 0..height {
        for x in 0..width {
            let u = x * 48 / (width - 1);
            let v = y * 48 / (height - 1);
            let patch = x > width / 7 && x < width / 3 && y > height / 3 && y < height * 5 / 6;
            let detail = if patch { (x ^ y) % 2 * 12 } else { 0 };
            let sample = match index {
                0 => {
                    let edge = width / 2
                        + if y < height / 4 {
                            width / 20
                        } else if y > height * 3 / 4 {
                            0
                        } else {
                            width / 30
                        };
                    let alpha = if x < edge { 255 } else { 0 };
                    [74 + u + detail, 108 + v, 74 + (u + v) / 3, alpha]
                }
                1 => [106 + u + detail / 4, 115 + v / 2, 254, 255],
                2 => [120 + u, 78 + v + detail / 4, 60 + (u * 3 + v * 2) / 5, 255],
                _ => [26 + v, 40 + u / 2, 45 + u + detail, 255],
            };
            bytes.extend(sample.map(|v| v as u8));
        }
    }
    let mut encoded = Vec::new();
    let mut encoder = png::Encoder::new(&mut encoded, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|err| fail(Fault::Io, err))?;
    writer
        .write_image_data(&bytes)
        .map_err(|err| fail(Fault::Io, err))?;
    writer.finish().map_err(|err| fail(Fault::Io, err))?;
    Ok(encoded)
}

fn save(path: &Path, bytes: &[u8]) -> Outcome<()> {
    let mut file = File::create_new(path).map_err(|err| fail(Fault::Io, err))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|err| fail(Fault::Io, err))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;

    #[test]
    fn fixture_is_reproducible_at_every_size() {
        let root = crate::test_dir();
        for (size, want) in [
            (FixtureSize::Tiny, [30, 18]),
            (FixtureSize::Medium, [240, 120]),
            (FixtureSize::Large, [480, 240]),
        ] {
            let paths = [root.path().join("a"), root.path().join("b")];
            for path in &paths {
                generate(path, size).unwrap();
            }
            for name in NAMES
                .into_iter()
                .chain(["mesh.bin", "scene.glb", "scene.gltf"])
            {
                assert_eq!(
                    std::fs::read(paths[0].join(name)).unwrap(),
                    std::fs::read(paths[1].join(name)).unwrap()
                );
            }
            let png = std::fs::read(paths[0].join(NAMES[0])).unwrap();
            let info =
                engine_core::gltf_loader::probe_gltf_image(&png, &Default::default()).unwrap();
            assert_eq!([info.width, info.height], want);
            for path in &paths {
                std::fs::remove_dir_all(path).unwrap();
            }
        }
    }
}
