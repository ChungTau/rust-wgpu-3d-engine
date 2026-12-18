use std::error::Error;
use std::path::Path;

use engine_render::prelude::*;
use engine_render::streaming::{
    Cost, Key, PackLimits, PackWriter, PageSpec, ResourceKey, SourceId, StreamLimits,
};

pub const SOURCE: SourceId = SourceId {
    namespace: 6,
    version: 1,
};
pub const PAGE_SIZE: u64 = 16;
pub const ROOT: [u8; 4] = [0, 0, 255, 255];
pub const DETAIL: [u8; 4] = [0, 255, 0, 255];
pub const FALLBACK: [u8; 4] = [255, 0, 0, 255];

pub fn color_bytes(color: [u8; 4]) -> Vec<u8> {
    bytemuck::cast_slice(&color.map(|value| f32::from(value) / 255.0)).to_vec()
}

pub fn page(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part,
        },
    }
}

pub fn pack_limits() -> PackLimits {
    PackLimits {
        max_directory_bytes: 160,
        max_entries: 2,
        max_dependencies: 0,
        max_page_bytes: PAGE_SIZE,
        max_decoded_bytes: PAGE_SIZE * 2,
        max_dependency_depth: 2,
    }
}

pub fn stream_limits() -> StreamLimits {
    StreamLimits {
        max_page_bytes: PAGE_SIZE,
        max_root_bytes: PAGE_SIZE,
        cache_low_water_bytes: PAGE_SIZE * 2,
        ..StreamLimits::default()
    }
}

pub fn limits() -> Cost {
    Cost {
        cpu: 1 << 20,
        staging: 128,
        gpu: 64 << 10,
        slots: 64,
    }
}

pub fn write_pack(path: &Path) -> Result<(), Box<dyn Error>> {
    let mut writer = PackWriter::new(pack_limits());
    let bytes = [color_bytes(ROOT), color_bytes(DETAIL)].concat();
    let pages = [
        PageSpec::whole(page(0).key, PAGE_SIZE),
        PageSpec {
            offset: PAGE_SIZE,
            parent: Some(page(0).key),
            ..PageSpec::whole(page(1).key, PAGE_SIZE)
        },
    ];
    writer.push_blob(&bytes, &pages)?;
    writer.finish(path)?;
    Ok(())
}

pub fn install(engine: &mut Engine) -> Result<BufferHandle, Box<dyn Error>> {
    let scene = engine.scene_mut();
    scene.set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
        Vec3::Y,
    ));
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE))?;
    let buffer = scene.add_buffer(color_bytes(FALLBACK));
    let shader = scene.add_shader("streamed colour", WGSL)?;
    let material = scene.add_material(Material::custom(shader).with_buffer(buffer))?;
    scene.add_node(Node::new(mesh, material));
    Ok(buffer)
}

pub fn center(image: &ImageData) -> Result<[u8; 4], Box<dyn Error>> {
    image
        .get_pixel(image.width / 2, image.height / 2)
        .ok_or_else(|| "image center missing".into())
}

const WGSL: &str = r#"
struct Frame { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var<storage, read> color: vec4<f32>;

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    return frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return color;
}
"#;
