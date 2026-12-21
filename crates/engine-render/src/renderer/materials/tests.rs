#![cfg(test)]

use std::sync::atomic::Ordering;

use engine_core::{Camera, Color, ImageData, glam::Vec2, glam::Vec3, primitives};

use super::super::mirrors::MaterialBindings;
use super::*;
use crate::{
    GpuConfig, GpuContext, Material, MeshHandle, NoHooks, Node, OffscreenTarget, RenderSettings,
    RenderStats, ResourceRetention, SceneError, StandardParams, TextureOptions,
};

pub(super) struct TestGpu {
    pub(super) gpu: GpuContext,
    pub(super) target: OffscreenTarget,
}

impl TestGpu {
    pub(super) fn new() -> Option<Self> {
        Self::with_config(&GpuConfig::default())
    }

    fn with_config(config: &GpuConfig) -> Option<Self> {
        let gpu = match GpuContext::new_headless(config) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("W3D_REQUIRE_GPU").as_deref() == Ok("1") => panic!("{e}"),
            Err(e) => {
                eprintln!("SKIPPED (no GPU adapter): {e}");
                return None;
            }
        };
        let info = gpu.device().adapter_info();
        eprintln!("backend={:?}, adapter={}", info.backend, info.name);
        let target =
            OffscreenTarget::new(gpu.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
                .unwrap();
        Some(Self { gpu, target })
    }

    fn renderer(&self) -> Renderer {
        Renderer::new(
            self.gpu.device(),
            RenderSettings {
                sample_count: 1,
                depth_prepass: true,
                ..RenderSettings::default()
            },
        )
    }

    pub(super) fn encode(
        &self,
        renderer: &mut Renderer,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) -> crate::EncodedFrame {
        renderer
            .encode(
                self.gpu.device(),
                scene,
                &self.target.frame_target(),
                &mut NoHooks,
                uploads,
            )
            .unwrap()
    }

    fn draw(&self, renderer: &mut Renderer, scene: &mut Scene) -> (ImageData, RenderStats, u64) {
        let mut uploads = UploadQueue::new();
        let frame = self.encode(renderer, scene, &mut uploads);
        let pending = uploads.pending_bytes();
        uploads.flush(self.gpu.queue());
        self.gpu.queue().submit([frame.commands]);
        let pixels = self
            .target
            .read_pixels(self.gpu.device(), self.gpu.queue())
            .unwrap();
        assert!(self.gpu.errors().take().is_empty());
        (pixels, frame.stats, pending)
    }

    fn draw_ok(&self, renderer: &mut Renderer, scene: &mut Scene) -> (ImageData, RenderStats, u64) {
        let draw = self.draw(renderer, scene);
        let errors = renderer.take_errors();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(draw.1.draw_calls, 1);
        draw
    }
}

pub(super) fn quad_scene() -> (Scene, MeshHandle) {
    let mut scene = Scene::new();
    scene.set_retention(ResourceRetention::KeepCpuCopies);
    scene.set_clear_color(Color::BLACK);
    scene.set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
        Vec3::Y,
    ));
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
    (scene, mesh)
}

fn mirror(renderer: &Renderer, h: MaterialHandle) -> &MaterialMirror {
    lookup(
        &renderer.mirrors.materials,
        h.index(),
        h.generation(),
        |m| m.generation,
    )
    .unwrap()
}

fn bind_groups(renderer: &Renderer) -> u64 {
    renderer
        .mirrors
        .instrumentation
        .material_bind_groups_created
        .load(Ordering::Relaxed)
}

#[test]
fn only_streamed_bindings_allocate_and_keep_raw_pipeline_identity() {
    use super::super::scratch_tests::count_allocations;
    use crate::streaming::session::{ResourceDescriptor, SessionLimits, StreamSession, Usage};
    use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};

    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    let raw = Arc::new(group.clone());
    let material = Material::unlit(Color::WHITE);
    let construct = |group2, key, pins| {
        let group1 = group.clone();
        count_allocations(|| {
            MaterialGpu::new(
                material.shader,
                material.render_state,
                group1,
                (group2, key),
                MaterialPins {
                    buffers: pins,
                    cooked: None,
                },
                1,
                true,
            )
        })
    };

    let (group1, allocations) = construct(Group2Bind::None, Group2Key::None, Default::default());
    assert_eq!(allocations, 0);
    assert!(matches!(group1.bindings(), MaterialBindings::Group1(g) if *g == group));
    let (owned, allocations) = construct(
        Group2Bind::Owned(group.clone()),
        Group2Key::Buffers(1),
        Default::default(),
    );
    assert_eq!(allocations, 0);
    assert!(
        matches!(owned.bindings(), MaterialBindings::Owned(g1, g2) if *g1 == group && *g2 == group)
    );
    let (app, allocations) = construct(
        Group2Bind::Raw(raw.clone()),
        Group2Key::Raw(layout.clone()),
        Default::default(),
    );
    assert_eq!(allocations, 0);
    assert!(
        matches!(app.bindings(), MaterialBindings::Raw(g1, g2) if *g1 == group && **g2 == group)
    );
    assert_eq!(app.group2_key, Group2Key::Raw(layout.clone()));

    let budget = || {
        Budget::new(Cost {
            cpu: 32 << 20,
            gpu: 4096,
            slots: 32,
            ..Cost::default()
        })
    };
    let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
    let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
    let mut session = StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap();
    let _retirement = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let lease = session
        .reserve_resource(
            ResourceKey {
                source: SourceId {
                    namespace: 1,
                    version: 1,
                },
                key: Key {
                    asset: 1,
                    revision: 1,
                    variant: 0,
                    kind: 1,
                    part: 0,
                },
            },
            1,
            1,
            ResourceDescriptor::buffer(16, Usage::STORAGE),
            0,
        )
        .unwrap()
        .retain_unstaged(())
        .unwrap();

    let pins = |count| {
        std::array::from_fn(|i| {
            (i < count).then(|| BufferPin {
                handle: crate::BufferHandle::from_raw_parts(i as u32, 1),
                lease: lease.clone(),
            })
        })
    };
    let (streamed, allocations) = construct(
        Group2Bind::Owned(group.clone()),
        Group2Key::Buffers(4),
        pins(4),
    );
    assert_eq!(allocations, 1);
    let MaterialBindings::Streamed(groups) = streamed.bindings() else {
        panic!("missing streamed groups");
    };
    assert_eq!(groups.group1, group);
    assert!(matches!(&groups.group2, Group2Bind::Owned(g) if *g == group));
    assert_eq!(groups.pins.iter().flatten().count(), 4);

    let (streamed_raw, allocations) = construct(
        Group2Bind::Raw(raw),
        Group2Key::Raw(layout.clone()),
        pins(1),
    );
    assert_eq!(allocations, 1);
    let MaterialBindings::Streamed(groups) = streamed_raw.bindings() else {
        panic!("missing streamed groups");
    };
    assert!(matches!(&groups.group2, Group2Bind::Raw(g) if **g == group));
    assert_eq!(streamed_raw.group2_key, Group2Key::Raw(layout));

    let (streamed_group1, allocations) = construct(Group2Bind::None, Group2Key::None, pins(1));
    assert_eq!(allocations, 1);
    let MaterialBindings::Streamed(groups) = streamed_group1.bindings() else {
        panic!("missing streamed groups");
    };
    assert!(matches!(&groups.group2, Group2Bind::None));
    assert_eq!(streamed_group1.group2_key, Group2Key::None);
}

#[test]
fn equal_length_params_keep_bind_groups_uniform_and_pipeline_cache() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    let buffer = scene.add_buffer(vec![0; 16]);
    let params = StandardParams {
        alpha_cutoff: 0.5,
        ..StandardParams::new(Color::RED)
    };
    let material = scene
        .add_material(
            Material::unlit(Color::RED)
                .with_params_pod(&params)
                .with_buffer(buffer),
        )
        .unwrap();
    scene.add_node(Node::new(mesh, material));
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    let (red, warm, _) = gpu.draw_ok(&mut a, &mut scene);
    gpu.draw_ok(&mut b, &mut scene);
    let (_, _, bytes) = gpu.draw_ok(&mut a, &mut scene);
    assert_eq!(warm.prepass_draw_calls, 0);
    // An in-frame cache miss could repopulate the same index from the
    // global cache. Keep extra capacity to distinguish reuse from that.
    a.mirrors.materials[material.index() as usize]
        .as_mut()
        .unwrap()
        .gpu
        .as_mut()
        .unwrap()
        .pipelines
        .reserve(32);
    let original = mirror(&a, material);
    let uniform = original.params.clone().unwrap();
    let built = original.gpu.as_ref().unwrap();
    let MaterialBindings::Owned(group1, group2) = built.bindings() else {
        panic!("missing owned group 2")
    };
    let group1 = group1.clone();
    let group2 = group2.clone();
    let cached = built.pipelines.clone();
    let cache_capacity = built.pipelines.capacity();
    assert!(!cached.is_empty());
    assert_eq!(bind_groups(&a), 2);

    let green_below_cutoff = Color::new(0.0, 1.0, 0.0, 0.25);
    assert!(
        scene
            .set_material_color(material, green_below_cutoff)
            .unwrap()
    );
    let (green, _, updated_bytes) = gpu.draw_ok(&mut a, &mut scene);
    assert_ne!(red.pixels, green.pixels);
    assert_eq!(
        updated_bytes,
        bytes + std::mem::size_of::<StandardParams>() as u64
    );
    assert_eq!(a.mirrors.instrumentation.scans, [1, 1, 1, 1, 2]);
    assert_eq!(bind_groups(&a), 2);
    let updated = mirror(&a, material);
    assert_eq!(updated.params.as_ref(), Some(&uniform));
    let updated = updated.gpu.as_ref().unwrap();
    assert!(matches!(
        updated.bindings(),
        MaterialBindings::Owned(g1, g2) if *g1 == group1 && *g2 == group2
    ));
    assert_eq!(updated.pipelines, cached);
    assert_eq!(updated.pipelines.capacity(), cache_capacity);

    let revision = scene.revision();
    assert!(
        !scene
            .set_material_color(material, green_below_cutoff)
            .unwrap()
    );
    assert!(
        !scene
            .set_material_params(material, scene.material(material).unwrap().params.clone())
            .unwrap()
    );
    assert_eq!(scene.revision(), revision);
    let (_, _, unchanged_bytes) = gpu.draw_ok(&mut a, &mut scene);
    assert_eq!(unchanged_bytes, bytes);
    assert_eq!(a.mirrors.instrumentation.scans, [1, 1, 1, 1, 2]);

    // The other renderer missed the first edit. It can stage the complete
    // parameter block into its own valid uniform and keep its bindings.
    assert!(
        scene
            .set_material_params(
                material,
                bytemuck::bytes_of(&StandardParams::new(Color::new(0.0, 0.0, 1.0, 0.25))).to_vec()
            )
            .unwrap()
    );
    let (blue_a, stats_a, _) = gpu.draw_ok(&mut a, &mut scene);
    let (blue_b, stats_b, _) = gpu.draw_ok(&mut b, &mut scene);
    let (rebuilt, _, _) = gpu.draw_ok(&mut gpu.renderer(), &mut scene);
    assert_eq!(blue_a.pixels, rebuilt.pixels);
    assert_eq!(blue_b.pixels, rebuilt.pixels);
    assert_ne!(blue_a.pixels, green.pixels);
    assert_eq!(stats_a.prepass_draw_calls, 1);
    assert_eq!(stats_b.prepass_draw_calls, 1);
    assert_eq!(bind_groups(&a), 2);
    assert_eq!(bind_groups(&b), 2);
    assert!(cached.iter().all(|p| {
        mirror(&a, material)
            .gpu
            .as_ref()
            .unwrap()
            .pipelines
            .contains(p)
    }));
}

const TEXTURE_AND_BUFFER: &str = r#"
@group(1) @binding(0) var<uniform> params: array<vec4<f32>, 2>;
@group(1) @binding(1) var color: texture_2d<f32>;
@group(1) @binding(2) var color_sampler: sampler;
@group(2) @binding(0) var<storage, read> tint: vec4<f32>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let texel = textureSample(color, color_sampler, vec2<f32>(0.5));
    return vec4<f32>((texel * params[0] + tint * params[1]).rgb, 1.0);
}
"#;

fn params(scale: f32) -> Vec<u8> {
    bytemuck::bytes_of(&[[scale; 4], [1.0; 4]]).to_vec()
}

#[test]
fn mixed_texture_buffer_and_shader_changes_keep_full_validation() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    let shader = scene
        .add_shader("textured storage", TEXTURE_AND_BUFFER)
        .unwrap();
    let tex = |color| ImageData::solid(color, 1, 1).unwrap();
    let texture = scene
        .add_texture(tex(Color::RED), TextureOptions::default())
        .unwrap();
    let buffer = scene.add_buffer(vec![0; 16]);
    let material = scene
        .add_material(
            Material::custom(shader)
                .with_params(params(1.0))
                .with_texture(0, texture)
                .with_buffer(buffer),
        )
        .unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    let (red, _, _) = gpu.draw_ok(&mut renderer, &mut scene);

    // Change the dependency itself without changing the material's handle to it.
    scene.update_texture(texture, tex(Color::GREEN)).unwrap();
    scene.set_material_params(material, params(0.5)).unwrap();
    let (green, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    assert_ne!(green.pixels, red.pixels);
    assert_eq!(
        green.pixels,
        gpu.draw_ok(&mut gpu.renderer(), &mut scene).0.pixels
    );
    assert_eq!(bind_groups(&renderer), 4);

    scene
        .replace_buffer(buffer, bytemuck::bytes_of(&[0_f32, 0.0, 1.0, 0.0]).to_vec())
        .unwrap();
    scene.set_material_params(material, params(0.25)).unwrap();
    let (blue, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    assert_ne!(blue.pixels, green.pixels);
    assert_eq!(
        blue.pixels,
        gpu.draw_ok(&mut gpu.renderer(), &mut scene).0.pixels
    );
    assert_eq!(bind_groups(&renderer), 6);
    assert_eq!(renderer.mirrors.instrumentation.scans, [3; 5]);

    scene
        .update_buffer(buffer, 0, bytemuck::bytes_of(&1_f32))
        .unwrap();
    scene.set_material_params(material, params(0.0)).unwrap();
    let (magenta, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    assert_ne!(magenta.pixels, blue.pixels);
    assert_eq!(
        magenta.pixels,
        gpu.draw_ok(&mut gpu.renderer(), &mut scene).0.pixels
    );
    assert_eq!(bind_groups(&renderer), 6);
    assert_eq!(renderer.mirrors.instrumentation.scans, [3, 4, 3, 3, 4]);

    // Removing a dependency in the same frame as a parameter edit still
    // prunes its mirror and rebinds the material (white fallback).
    scene.remove_texture(texture).unwrap();
    scene.set_material_params(material, params(0.25)).unwrap();
    gpu.draw_ok(&mut renderer, &mut scene);
    assert!(renderer.mirrors.texture_view(texture).is_none());
    assert_eq!(bind_groups(&renderer), 8);

    scene.remove_shader(shader).unwrap();
    scene.set_material_params(material, params(1.0)).unwrap();
    let (_, missing, _) = gpu.draw(&mut renderer, &mut scene);
    assert_eq!(missing.draw_calls, 0);
    assert!(
        matches!(&renderer.take_errors()[..], [RenderError::Scene(SceneError::InvalidMaterial(m))] if m.contains("shader does not exist"))
    );
    assert_eq!(bind_groups(&renderer), 8);
}

#[test]
fn invalid_parameters_and_discarded_uniform_upload_rebuild() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    let material = scene.add_material(Material::unlit(Color::RED)).unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    let (red, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    let revision = scene.revision();
    assert!(matches!(
        scene.set_material_params(material, vec![0; 5]),
        Err(SceneError::InvalidMaterial(_))
    ));
    assert_eq!(scene.revision(), revision);

    // A CPU-valid length below the shader's minimum must still fail on sync.
    scene.set_material_params(material, vec![0; 16]).unwrap();
    let (_, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert_eq!(stats.draw_calls, 0);
    assert!(
        matches!(&renderer.take_errors()[..], [RenderError::Scene(SceneError::InvalidMaterial(m))] if m.contains("reads 32 parameter bytes"))
    );
    assert_eq!(bind_groups(&renderer), 1);

    scene
        .set_material_params(material, Material::unlit(Color::BLUE).params)
        .unwrap();
    let (blue, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    assert_ne!(blue.pixels, red.pixels);
    assert_eq!(bind_groups(&renderer), 2);

    scene.material_mut(material).unwrap().params.truncate(5);
    let (_, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert_eq!(stats.draw_calls, 0);
    assert!(
        matches!(&renderer.take_errors()[..], [RenderError::Scene(SceneError::InvalidMaterial(m))] if m.contains("multiple of 16"))
    );

    scene
        .set_material_params(material, Material::unlit(Color::BLUE).params)
        .unwrap();
    gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(bind_groups(&renderer), 3);
    scene.set_material_color(material, Color::GREEN).unwrap();
    let mut uploads = UploadQueue::new();
    let mut later = UploadQueue::new();
    drop(gpu.encode(&mut renderer, &mut scene, &mut uploads));
    assert_eq!(bind_groups(&renderer), 3);
    uploads.defer_into(&mut later);
    later.discard();

    let (retry, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    let rebuilt = gpu.draw_ok(&mut gpu.renderer(), &mut scene).0;
    assert_eq!(retry.pixels, rebuilt.pixels);
    assert_ne!(retry.pixels, blue.pixels);
    assert_eq!(bind_groups(&renderer), 4);

    renderer.invalidate_device();
    assert_eq!(
        gpu.draw_ok(&mut renderer, &mut scene).0.pixels,
        rebuilt.pixels
    );
    assert_eq!(bind_groups(&renderer), 1);
}

#[test]
fn compact_material_stamp_preserves_length_limits_and_shader_presence() {
    const SOURCE: &str = r#"
@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    let shader = scene.add_shader("param stamp", SOURCE).unwrap();
    let material = scene.add_material(Material::custom(shader)).unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    let (red, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    let state = mirror(&renderer, material);
    assert_eq!(state.params_len, 0);
    assert!(state.shader_present);

    let max = MAX_PARAMS_SIZE as usize;
    scene.set_material_params(material, vec![0; max]).unwrap();
    gpu.draw_ok(&mut renderer, &mut scene);
    let state = mirror(&renderer, material);
    assert_eq!(usize::from(state.params_len), max);
    let groups = bind_groups(&renderer);
    scene.set_material_params(material, vec![1; max]).unwrap();
    let (updated, _, _) = gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(updated.pixels, red.pixels);
    assert_eq!(bind_groups(&renderer), groups);

    assert!(
        scene
            .set_material_params(material, vec![0; max + 16])
            .is_err()
    );
    scene.material_mut(material).unwrap().params = vec![1; usize::from(u16::MAX) + 1];
    let (_, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert_eq!(stats.draw_calls, 0);
    let state = mirror(&renderer, material);
    assert_eq!(state.params_len, u16::MAX);
    assert!(state.gpu.is_none());
    assert!(matches!(
        renderer.take_errors().as_slice(),
        [RenderError::Scene(SceneError::InvalidMaterial(_))]
    ));

    scene.set_material_params(material, Vec::new()).unwrap();
    scene.remove_shader(shader).unwrap();
    let (_, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert_eq!(stats.draw_calls, 0);
    assert!(!mirror(&renderer, material).shader_present);
    assert!(matches!(
        renderer.take_errors().as_slice(),
        [RenderError::Scene(SceneError::InvalidMaterial(e))] if e.contains("shader does not exist")
    ));
    let replacement = scene.add_shader("param stamp replacement", SOURCE).unwrap();
    assert_eq!(replacement.index(), shader.index());
    assert_ne!(replacement.generation(), shader.generation());
    scene.material_mut(material).unwrap().shader = replacement;
    assert_eq!(gpu.draw_ok(&mut renderer, &mut scene).0.pixels, red.pixels);
    assert!(mirror(&renderer, material).shader_present);
}

#[test]
fn a_parameter_edit_retries_resources_restored_by_another_renderer() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    let texture = scene
        .add_texture(
            ImageData::solid(Color::GREEN, 1, 1).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let material = scene
        .add_material(Material::unlit_textured(Color::WHITE, texture))
        .unwrap();
    scene.add_node(Node::new(mesh, material));

    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    let mut uploads = UploadQueue::new();
    drop(gpu.encode(&mut a, &mut scene, &mut uploads));
    let (_, missing, _) = gpu.draw(&mut b, &mut scene);
    assert_eq!(missing.draw_calls, 0);
    assert_eq!(b.take_errors().len(), 2);

    // Resolving A's discarded batch restores the copies at the same
    // resource revision. The next edit must let B recover those mirrors.
    uploads.discard();
    scene.set_retention(ResourceRetention::KeepCpuCopies);
    gpu.draw_ok(&mut a, &mut scene);
    scene
        .set_material_color(material, Color::rgb(0.0, 0.5, 0.0))
        .unwrap();
    let rebuilt = gpu.draw_ok(&mut gpu.renderer(), &mut scene).0;
    assert_eq!(gpu.draw_ok(&mut b, &mut scene).0.pixels, rebuilt.pixels);
    assert_eq!(b.mirrors.instrumentation.scans, [2; 5]);
}
#[test]
fn mixed_texture_and_buffer_pins_use_one_box_and_prune_whole_sparse_material() {
    use crate::pipeline::CookedShaderKey;
    use crate::renderer::mirrors::CookedPins;
    use crate::renderer::scratch_tests::count_allocations;
    use crate::renderer::streaming::{CookedSlots, SampledView, TexturePin};
    use crate::streaming::codec::{Decode, NativeEncoding, Sampling, TextureFormat};
    use crate::streaming::manifest::{Sampler, WrapMode};
    use crate::streaming::session::{
        AspectMask, ResourceDescriptor, ResourceShape, SessionLimits, StreamSession, Usage,
    };
    use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};
    use crate::{BufferHandle, TextureHandle};

    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let budget = || {
        Budget::new(Cost {
            cpu: 32 << 20,
            gpu: 4096,
            slots: 32,
            ..Cost::default()
        })
    };
    let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
    let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
    let mut session = StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap();
    let _retirement = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let resource = |part| ResourceKey {
        source: SourceId {
            namespace: 7,
            version: 1,
        },
        key: Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part,
        },
    };
    let buffer = session
        .reserve_resource(
            resource(0),
            1,
            1,
            ResourceDescriptor::buffer(16, Usage::STORAGE),
            0,
        )
        .unwrap()
        .retain_unstaged(create_buffer(
            device,
            "pinned buffer",
            16,
            wgpu::BufferUsages::STORAGE,
        ))
        .unwrap();
    let mut texture = |part| {
        let allocation = session
            .reserve_resource(
                resource(part),
                1,
                1,
                ResourceDescriptor {
                    shape: ResourceShape::Texture {
                        mips: 1,
                        layers: 1,
                        aspects: AspectMask::COLOR,
                    },
                    gpu_bytes: 4,
                    usages: Usage::SAMPLED,
                },
                0,
            )
            .unwrap();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pinned texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        (allocation.retain_unstaged(texture).unwrap(), view)
    };
    let (orm, orm_view) = texture(1);
    let (emissive, emissive_view) = texture(2);
    let (replacement, replacement_view) = texture(3);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    let raw = Arc::new(group.clone());
    let buffer_handle = BufferHandle::from_raw_parts(129, 1);
    let orm_handle = TextureHandle::from_raw_parts(256, 1);
    let emissive_handle = TextureHandle::from_raw_parts(513, 1);
    let material = Material::unlit(Color::WHITE);
    let construct = |group2, key| {
        let group1 = group.clone();
        count_allocations(|| {
            MaterialGpu::new(
                material.shader,
                material.render_state,
                group1,
                (group2, key),
                MaterialPins {
                    buffers: [
                        Some(BufferPin {
                            handle: buffer_handle,
                            lease: buffer.clone(),
                        }),
                        None,
                        None,
                        None,
                    ],
                    cooked: Some(CookedPins {
                        textures: [
                            None,
                            Some(TexturePin {
                                handle: orm_handle,
                                lease: orm.clone(),
                                epoch: 3,
                            }),
                            None,
                            Some(TexturePin {
                                handle: orm_handle,
                                lease: orm.clone(),
                                epoch: 3,
                            }),
                            Some(TexturePin {
                                handle: emissive_handle,
                                lease: emissive.clone(),
                                epoch: 5,
                            }),
                        ],
                        shader: CookedShaderKey::PbrEmissive,
                        epoch: 7,
                    }),
                },
                1,
                true,
            )
        })
    };
    let mut mirrors = crate::renderer::mirrors::Mirrors::default();
    for (index, group2, key) in [
        (129, Group2Bind::Owned(group.clone()), Group2Key::Buffers(1)),
        (
            513,
            Group2Bind::Raw(raw.clone()),
            Group2Key::Raw(layout.clone()),
        ),
    ] {
        let (mut gpu, allocations) = construct(group2, key.clone());
        assert_eq!(allocations, 1);
        assert_eq!(gpu.group2_key, key);
        assert_eq!(gpu.cooked_shader(), CookedShaderKey::PbrEmissive);
        assert_eq!(gpu.cooked_epoch(), Some(7));
        let sampler = Sampler {
            mag_filter: None,
            min_filter: None,
            wrap_s: WrapMode::Repeat,
            wrap_t: WrapMode::Repeat,
        };
        let sampled = |handle, epoch, lease, view| {
            (
                handle,
                sampler,
                SampledView {
                    view,
                    lease,
                    epoch,
                    encoding: NativeEncoding {
                        format: TextureFormat::Rgba8Unorm,
                        decode: Decode::Direct,
                        sampling: Sampling::Filtering,
                    },
                    base: 0,
                    dimensions: [1, 1],
                },
            )
        };
        let mut selected = CookedSlots {
            slots: [
                None,
                Some(sampled(orm_handle, 3, &orm, &orm_view)),
                None,
                Some(sampled(orm_handle, 3, &orm, &orm_view)),
                Some(sampled(emissive_handle, 5, &emissive, &emissive_view)),
            ],
            epoch: 9,
        };
        assert!(gpu.cooked_matches(Some(&selected)));
        gpu.refresh_cooked_epoch(selected.epoch);
        assert_eq!(gpu.cooked_epoch(), Some(9));
        selected.epoch += 1;
        selected.slots[4] = None;
        assert!(!gpu.cooked_matches(Some(&selected)));
        selected.slots[4] = Some(sampled(emissive_handle, 5, &replacement, &replacement_view));
        assert!(!gpu.cooked_matches(Some(&selected)));
        assert!(!gpu.cooked_matches(None));
        *slot(&mut mirrors.materials, index) = Some(MaterialMirror {
            generation: 1,
            revision: 1,
            binding_revision: 1,
            params_len: 0,
            deps: [0; 8],
            shader_present: false,
            legacy_params_dirty: false,
            params: None,
            gpu: Some(gpu),
        });
    }
    mirrors.clear_stream_materials_with_textures(|_| true, |_| true);
    assert!(mirrors.materials[129].is_some());
    assert!(mirrors.materials[513].is_some());
    mirrors.clear_stream_materials_with_textures(
        |pin| pin.handle == buffer_handle,
        |pin| pin.handle == orm_handle && pin.epoch == 3,
    );
    assert!(mirrors.materials[129].is_none());
    assert!(mirrors.materials[513].is_none());
    assert!(gpu.gpu.errors().take().is_empty());
}

const PLAYBACK_SOURCE: crate::streaming::SourceId = crate::streaming::SourceId {
    namespace: 0x72375435,
    version: 1,
};
const EMISSIVE_ASSET: crate::streaming::manifest::AssetKey = crate::streaming::manifest::AssetKey {
    asset: 1,
    revision: 1,
};
const HEIGHT_ASSET: crate::streaming::manifest::AssetKey = crate::streaming::manifest::AssetKey {
    asset: 2,
    revision: 1,
};
const DIRECT_PREVIEW_ASSET: crate::streaming::manifest::AssetKey =
    crate::streaming::manifest::AssetKey {
        asset: 3,
        revision: 1,
    };
const PLAYBACK_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

fn material_source() -> Arc<crate::streaming::MemorySource> {
    use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
    use crate::streaming::ktx2;
    use crate::streaming::manifest::{
        AssetManifest, CookedTexture, Geometry, Limits, MagFilter, Material, MaterialBindings,
        MinFilter, Sampler, SourcePrecision, TextureBinding, TextureRole, TextureVariant, Transfer,
        WrapMode,
    };
    use crate::streaming::{MemorySource, PackLimits, PackWriter};
    use engine_core::{MaterialDesc, ModelData, ModelPrimitive, glam::Mat4};

    let mut packs = Vec::new();
    let limits = Limits::default();
    let factor = MaterialDesc {
        emissive: Color::WHITE,
        ..Default::default()
    };
    let model = ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(primitives::quad(Vec2::ONE)),
            material: Some(0),
            transform: Mat4::IDENTITY,
            name: None,
        }],
        materials: vec![factor.clone()],
        images: Vec::new(),
    };
    let (geometry, geometry_page) = Geometry::from_model(&model, limits)
        .unwrap()
        .encode_page(EMISSIVE_ASSET, limits)
        .unwrap();
    let authored = Material {
        source_index: Some(0),
        factors: factor,
        bindings: MaterialBindings {
            emissive: Some(TextureBinding {
                texture: 0,
                tex_coord: 0,
                sampler: Sampler {
                    mag_filter: Some(MagFilter::Nearest),
                    min_filter: Some(MinFilter::Nearest),
                    wrap_s: WrapMode::ClampToEdge,
                    wrap_t: WrapMode::ClampToEdge,
                },
            }),
            ..Default::default()
        },
    };
    for (asset, role, format, decode, sampling, levels) in [
        (
            EMISSIVE_ASSET,
            TextureRole::Emissive,
            TextureFormat::Rgba8UnormSrgb,
            Decode::Direct,
            Sampling::Filtering,
            vec![[128, 0, 0, 255].repeat(4), vec![0, 188, 0, 255]],
        ),
        (
            DIRECT_PREVIEW_ASSET,
            TextureRole::BaseColor,
            TextureFormat::Rgba8UnormSrgb,
            Decode::Direct,
            Sampling::Filtering,
            vec![[128, 0, 0, 255].repeat(4), vec![0, 188, 0, 255]],
        ),
        (
            HEIGHT_ASSET,
            TextureRole::Height,
            TextureFormat::Rg8Unorm,
            Decode::HeightU16Rg8,
            Sampling::TexelLoad,
            vec![[255, 127].repeat(4), vec![0, 64]],
        ),
    ] {
        let is_height = role == TextureRole::Height;
        let level_bytes = levels.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let ktx_limits = ktx2::Limits::default();
        let bytes = ktx2::write(format, 2, 2, &level_bytes, ktx_limits).unwrap();
        let key = asset.variant(1);
        let pages = ktx2::File::parse(&bytes, ktx_limits)
            .unwrap()
            .pack_pages(key)
            .unwrap();
        let manifest = AssetManifest {
            key: asset,
            geometry: (asset == EMISSIVE_ASSET).then_some(geometry),
            materials: if asset == EMISSIVE_ASSET {
                vec![authored.clone()]
            } else {
                Vec::new()
            },
            textures: vec![CookedTexture {
                name: None,
                role,
                transfer: if is_height {
                    Transfer::Linear
                } else {
                    Transfer::Srgb
                },
                source_precision: SourcePrecision::Unorm(if is_height { 16 } else { 8 }),
                source_dimensions: [2, 2],
                target_dimensions: [2, 2],
                has_alpha: false,
                alpha_cutoff: None,
                exact_height: is_height,
                signed_hdr: false,
                environment_sh: None,
                fallback: TextureVariant {
                    key,
                    encoding: TextureEncoding::native(format, decode, sampling),
                    blob_len: bytes.len() as u64,
                    base_dimensions: [2, 2],
                    tail_base: 1,
                },
                preferred: Vec::new(),
            }],
        };
        packs.push((bytes, pages, manifest.encode_page(limits).unwrap()));
    }
    let mut writer = PackWriter::new(PackLimits::default());
    geometry_page.push_to(&mut writer).unwrap();
    for (bytes, pages, manifest) in &packs {
        writer.push_blob(bytes, pages).unwrap();
        manifest.push_to(&mut writer).unwrap();
    }
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(std::env::temp_dir, std::path::PathBuf::from);
    let path = dir.join(format!(
        "r7-material-test-{}-{}.w3d",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    Arc::new(MemorySource::new(PLAYBACK_SOURCE, bytes.into()))
}

struct MaterialPlayback<'a> {
    gpu: &'a TestGpu,
    renderer: Renderer,
    retirement: crate::streaming::session::Retirement,
    hub: crate::streaming::StreamHub,
    submission: u64,
}

impl<'a> MaterialPlayback<'a> {
    fn new(gpu: &'a TestGpu) -> Self {
        use crate::streaming::session::{SessionLimits, StreamSession};
        use crate::streaming::texture::TextureLimits;
        use crate::streaming::{Budget, Cost, PackLimits, StreamHub, StreamLimits};

        let budget = || {
            Budget::new(Cost {
                cpu: 32 << 20,
                gpu: 1 << 20,
                staging: 1 << 20,
                slots: 1024,
            })
        };
        let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
        let thread = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
        hub.open(material_source(), PackLimits::default()).unwrap();
        let mut renderer = gpu.renderer();
        let retirement = renderer
            .attach_streaming(
                StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap(),
            )
            .unwrap();
        renderer
            .enable_cooked(gpu.gpu.texture_capabilities(), TextureLimits::default())
            .unwrap();
        Self {
            gpu,
            renderer,
            retirement,
            hub,
            submission: 0,
        }
    }

    fn install(
        &mut self,
        scene: &mut Scene,
        key: crate::streaming::manifest::AssetKey,
    ) -> crate::streaming::texture::CookedInstance {
        let deadline = std::time::Instant::now() + PLAYBACK_WAIT;
        while !matches!(
            self.hub.source_status(PLAYBACK_SOURCE),
            Some(crate::streaming::SourceStatus::Ready)
        ) {
            assert!(
                std::time::Instant::now() < deadline,
                "source status: {:?}",
                self.hub.source_status(PLAYBACK_SOURCE),
            );
            std::thread::park_timeout(std::time::Duration::from_millis(2));
        }
        let ticket = self
            .renderer
            .request_cooked(scene, PLAYBACK_SOURCE, key)
            .unwrap();
        let asset = loop {
            self.renderer.service_streaming(scene, 32, 1 << 20);
            if let Some(asset) = self.renderer.take_cooked(ticket).unwrap() {
                break asset;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "waiting for cooked asset"
            );
            std::thread::park_timeout(std::time::Duration::from_millis(2));
        };
        let instance = scene.add_cooked(&asset).unwrap();
        self.renderer.bind_cooked(scene, &instance).unwrap();
        instance
    }

    fn draw(&mut self, scene: &mut Scene) -> (ImageData, RenderStats) {
        use crate::streaming::session::CompletionSource;
        let mut uploads = UploadQueue::new();
        let frame = self.gpu.encode(&mut self.renderer, scene, &mut uploads);
        let mut receipt = self.renderer.take_stream_receipt(scene).unwrap();
        if let Some(receipt) = &mut receipt {
            receipt.mark_flushed().unwrap();
        }
        let gpu = &self.gpu.gpu;
        uploads.flush(gpu.queue());
        let submitted = gpu.queue().submit([frame.commands]).unwrap();
        let token = receipt.map(|mut receipt| {
            self.submission += 1;
            let token = receipt
                .id()
                .completion(CompletionSource::WGPU, self.submission);
            self.renderer
                .publish_stream_frame(scene, &mut receipt.mark_submitted(&[token]).unwrap())
                .unwrap();
            token
        });
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(PLAYBACK_WAIT),
            })
            .unwrap();
        if let Some(token) = token {
            assert!(self.retirement.complete(token));
        }
        let image = self
            .gpu
            .target
            .read_pixels(gpu.device(), gpu.queue())
            .unwrap();
        assert!(gpu.errors().take().is_empty());
        let errors = self.renderer.take_errors();
        assert!(errors.is_empty(), "{errors:?}");
        (image, frame.stats)
    }

    fn select(
        &mut self,
        scene: &mut Scene,
        texture: crate::Scoped<crate::TextureHandle>,
        base: u32,
    ) -> (ImageData, RenderStats) {
        self.renderer
            .request_texture_base(scene, texture, Some(base))
            .unwrap();
        let deadline = std::time::Instant::now() + PLAYBACK_WAIT;
        loop {
            self.renderer.service_streaming(scene, 32, 1 << 20);
            let drawn = self.draw(scene);
            let state = self.renderer.resident_info(scene, texture);
            if state
                .as_ref()
                .and_then(|state| state.image.as_ref())
                .is_some_and(|image| image.source_base == base && image.visible_use)
            {
                return drawn;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "waiting for visible mip {base}: {state:?}"
            );
            std::thread::park_timeout(std::time::Duration::from_millis(2));
        }
    }

    fn group(&self, material: MaterialHandle) -> &wgpu::BindGroup {
        let gpu = mirror(&self.renderer, material).gpu.as_ref().unwrap();
        match gpu.bindings() {
            MaterialBindings::Group1(group) => group,
            MaterialBindings::Streamed(groups) => &groups.group1,
            _ => panic!("unexpected group 2 in cooked material playback"),
        }
    }
}

fn color_at(image: &ImageData, x: usize, y: usize) -> [u8; 4] {
    image.pixels[(y * image.width as usize + x) * 4..][..4]
        .try_into()
        .unwrap()
}

#[test]
fn emissive_only_base_switch_changes_pixels_and_keeps_ordinary_draws_independent() {
    use engine_core::{AmbientLight, DirectionalLight, glam::Mat4};
    let Some(gpu) = TestGpu::new() else { return };
    assert!(pipeline::supports_cooked_emissive(
        &gpu.gpu.device().limits()
    ));
    let mut playback = MaterialPlayback::new(&gpu);
    let (mut scene, _) = quad_scene();
    scene.set_directional(DirectionalLight::new(-Vec3::Z, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    let ordinary = scene
        .add_material(Material::unlit(Color::rgb(0.0, 0.0, 1.0)))
        .unwrap();
    let ordinary_mesh = scene.add_mesh(primitives::quad(Vec2::splat(0.3))).unwrap();
    scene.add_node(
        Node::new(ordinary_mesh, ordinary).with_transform(Mat4::from_translation(Vec3::X * 0.75)),
    );
    let instance = playback.install(&mut scene, EMISSIVE_ASSET);
    let material = scene.resolve(instance.materials()[0]).unwrap();
    let texture = instance.textures()[0];

    // A second renderer on the same Scene keeps its own fallback binding.
    let mut other = gpu.renderer();
    assert_eq!(
        color_at(&gpu.draw(&mut other, &mut scene).0, 16, 16),
        [255; 4]
    );
    let (tail, stats) = playback.select(&mut scene, texture, 1);
    assert_eq!(stats.draw_calls, 2);
    assert_eq!(stats.prepass_draw_calls, 2);
    assert_eq!(color_at(&tail, 16, 16), [0, 188, 0, 255]);
    assert_eq!(color_at(&tail, 28, 16), [0, 0, 255, 255]);
    let tail_group = playback.group(material).clone();
    let ordinary_group = playback.group(ordinary).clone();
    let material_stamp = scene.resource_revision;
    let (detail, _) = playback.select(&mut scene, texture, 0);
    assert_eq!(scene.resource_revision, material_stamp);
    assert_eq!(color_at(&detail, 16, 16), [128, 0, 0, 255]);
    assert_ne!(*playback.group(material), tail_group);
    assert_eq!(*playback.group(ordinary), ordinary_group);

    let detail_group = playback.group(material).clone();
    scene.set_material_color(material, Color::BLACK).unwrap();
    let (edited, _) = playback.draw(&mut scene);
    assert_eq!(*playback.group(material), detail_group);
    assert_eq!(color_at(&edited, 16, 16), color_at(&detail, 16, 16));
    assert_eq!(
        color_at(&gpu.draw(&mut other, &mut scene).0, 16, 16),
        [255; 4]
    );
    assert!(other.take_errors().is_empty());

    let (again, _) = playback.select(&mut scene, texture, 1);
    assert_eq!(color_at(&again, 16, 16), color_at(&tail, 16, 16));
    assert_ne!(*playback.group(material), detail_group);
    assert_eq!(*playback.group(ordinary), ordinary_group);
}

#[test]
fn exact_height_preview_reassembles_bytes_at_the_selected_level() {
    let Some(gpu) = TestGpu::new() else { return };
    let mut playback = MaterialPlayback::new(&gpu);
    let (mut scene, _) = quad_scene();
    let instance = playback.install(&mut scene, HEIGHT_ASSET);
    let preview = scene.add_cooked_preview(&instance, 0).unwrap();
    let material = scene
        .node(scene.resolve(preview).unwrap())
        .unwrap()
        .material;
    let texture = instance.textures()[0];
    let (tail, _) = playback.select(&mut scene, texture, 1);
    assert_eq!(color_at(&tail, 16, 16), [137, 137, 137, 255]);
    let (detail, _) = playback.select(&mut scene, texture, 0);
    let [r, g, b, a] = color_at(&detail, 16, 16);
    // Hardware sRGB conversion can round this value to either adjacent byte.
    assert!(r.abs_diff(188) <= 1);
    assert_eq!([g, b, a], [r, r, 255]);
    let gpu = mirror(&playback.renderer, material).gpu.as_ref().unwrap();
    assert_eq!(
        gpu.cooked_shader(),
        pipeline::CookedShaderKey::PreviewHeightLoad
    );
}

#[test]
fn compact_unlit_keeps_cooked_preview_pinned_across_mip_changes() {
    let Some(gpu) = TestGpu::new() else { return };
    let mut playback = MaterialPlayback::new(&gpu);
    let (mut scene, _) = quad_scene();
    let instance = playback.install(&mut scene, DIRECT_PREVIEW_ASSET);
    let preview = scene.add_cooked_preview(&instance, 0).unwrap();
    let material = scene
        .node(scene.resolve(preview).unwrap())
        .unwrap()
        .material;
    let texture = instance.textures()[0];
    let handle = scene.resolve(texture).unwrap();
    let pinned_epoch = |renderer: &Renderer| {
        let gpu = mirror(renderer, material).gpu.as_ref().unwrap();
        assert_eq!(gpu.cooked_shader(), pipeline::CookedShaderKey::Public);
        assert_eq!(gpu.group2_key, Group2Key::None);
        let MaterialBindings::Streamed(groups) = gpu.bindings() else {
            panic!("cooked preview lost its stream pins");
        };
        let pin = groups.textures[0].as_ref().unwrap();
        assert_eq!(pin.handle, handle);
        assert!(groups.textures[1..].iter().all(Option::is_none));
        pin.epoch
    };

    let (tail, _) = playback.select(&mut scene, texture, 1);
    assert_eq!(color_at(&tail, 16, 16), [0, 188, 0, 255]);
    let tail_epoch = pinned_epoch(&playback.renderer);
    let tail_group = playback.group(material).clone();
    assert!(
        playback
            .renderer
            .pipelines
            .layouts
            .keys()
            .any(|key| { key.0 == MaterialLayout::UnlitFiltered && key.1 == Group2Key::None })
    );

    let (detail, _) = playback.select(&mut scene, texture, 0);
    assert_eq!(color_at(&detail, 16, 16), [128, 0, 0, 255]);
    assert_ne!(pinned_epoch(&playback.renderer), tail_epoch);
    assert_ne!(*playback.group(material), tail_group);
}

#[test]
fn compact_unlit_pixels_match_public_layout_with_storage_and_raw_groups() {
    let Some(mut gpu) = TestGpu::new() else {
        return;
    };
    let device = gpu.gpu.device().clone();
    let (mut scene, mesh) = quad_scene();
    let add_texture = |scene: &mut Scene, color| {
        scene
            .add_texture(
                ImageData::solid(color, 2, 2).unwrap(),
                TextureOptions::default(),
            )
            .unwrap()
    };
    let base = add_texture(&mut scene, Color::new(0.22, 0.66, 0.32, 1.0));
    let other = add_texture(&mut scene, Color::MAGENTA);
    let buffer = scene.add_buffer(vec![0; 16]);
    let raw_layout = Arc::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unlit full-layout comparison"),
            entries: &[],
        }),
    );
    let raw = Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unlit full-layout comparison"),
        layout: &raw_layout,
        entries: &[],
    }));
    let raw = crate::RawBindGroup::new(raw_layout, raw);
    let compact = Material::unlit_textured(Color::WHITE, base)
        .with_texture(1, other)
        .with_texture(2, other)
        .with_texture(3, other);
    let material = scene.add_material(compact.clone()).unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    for (format, samples, occlusion) in [
        (wgpu::TextureFormat::Rgba8UnormSrgb, 1, true),
        (wgpu::TextureFormat::Rgba8Unorm, 1, false),
        (wgpu::TextureFormat::Rgba8UnormSrgb, 4, false),
    ] {
        gpu.target = OffscreenTarget::new(&device, 32, 32, format).unwrap();
        renderer.set_settings(RenderSettings {
            sample_count: samples,
            depth_prepass: true,
            occlusion_culling: occlusion,
            ..RenderSettings::default()
        });
        let (image, stats, _) = gpu.draw_ok(&mut renderer, &mut scene);
        assert!(stats.prepass_draw_calls > 0);
        if cfg!(target_os = "macos") {
            assert_eq!(stats.sample_count, samples);
            if occlusion {
                assert_eq!(stats.occlusion_tested_instances, 1);
            }
        }
        let center = &image.pixels[(16 * 32 + 16) * 4..][..4];
        assert!(center[1] > center[0] && center[1] > center[2], "{center:?}");
        let public = renderer.material_layout().unwrap().clone();
        assert!(
            renderer
                .pipelines
                .layouts
                .keys()
                .any(|(shape, group2, _)| *shape == MaterialLayout::UnlitFiltered
                    && *group2 == Group2Key::None)
        );

        for fallback in [
            compact.clone().with_buffer(buffer),
            compact.clone().with_raw_bind_group(raw.clone()),
        ] {
            scene.set_material(material, fallback).unwrap();
            let frame = gpu.draw_ok(&mut renderer, &mut scene);
            assert_eq!(frame.0.pixels, image.pixels);
            assert_eq!(frame.1.prepass_draw_calls, stats.prepass_draw_calls);
            let gpu = mirror(&renderer, material).gpu.as_ref().unwrap();
            assert!(
                renderer
                    .pipelines
                    .layouts
                    .keys()
                    .any(|(shape, group2, _)| *shape == MaterialLayout::Public
                        && *group2 == gpu.group2_key)
            );
            assert_eq!(renderer.material_layout(), Some(&public));
        }
        scene.set_material(material, compact.clone()).unwrap();
        let restored = gpu.draw_ok(&mut renderer, &mut scene);
        assert_eq!(restored.0.pixels, image.pixels);
        assert_eq!(restored.1.pipelines_created, 0);
    }

    let alpha = add_texture(&mut scene, Color::new(1.0, 1.0, 1.0, 0.25));
    let mask = Material::unlit_textured(Color::WHITE, alpha).with_alpha_cutoff(0.5);
    scene.set_material(material, mask.clone()).unwrap();
    let compact_mask = gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(compact_mask.1.prepass_draw_calls, 0);
    assert_eq!(
        &compact_mask.0.pixels[(16 * 32 + 16) * 4..][..4],
        [0, 0, 0, 255]
    );
    scene
        .set_material(material, mask.with_raw_bind_group(raw))
        .unwrap();
    let public_mask = gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(public_mask.1.prepass_draw_calls, 0);
    assert_eq!(public_mask.0.pixels, compact_mask.0.pixels);
}

#[test]
fn unlit_and_custom_slot_four_keep_distinct_layouts_and_bindings() {
    const LAST_PAIR: &str = r#"
@group(1) @binding(7) var color: texture_2d<f32>;
@group(1) @binding(8) var color_sampler: sampler;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return textureSample(color, color_sampler, vec2<f32>(0.5));
}
"#;
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    let shader = scene
        .add_shader("last public material pair", LAST_PAIR)
        .unwrap();
    let texture = scene
        .add_texture(
            ImageData::solid(Color::GREEN, 1, 1).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let unlit = Material::unlit(Color::RED).with_texture(3, texture);
    let material = scene.add_material(unlit.clone()).unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    let before = gpu.draw_ok(&mut renderer, &mut scene);
    let groups = bind_groups(&renderer);
    assert!(scene.set_material_color(material, Color::BLUE).unwrap());
    let updated = gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(bind_groups(&renderer), groups);
    assert_eq!(updated.1.pipelines_created, 0);

    scene
        .set_material(material, Material::custom(shader).with_texture(3, texture))
        .unwrap();
    let custom = gpu.draw_ok(&mut renderer, &mut scene);
    let center = &custom.0.pixels[(16 * 32 + 16) * 4..][..4];
    assert_eq!(center, [0, 255, 0, 255]);
    assert!(
        renderer
            .pipelines
            .layouts
            .contains_key(&(MaterialLayout::Public, Group2Key::None, 0))
    );
    assert!(renderer.pipelines.layouts.contains_key(&(
        MaterialLayout::UnlitFiltered,
        Group2Key::None,
        0
    )));
    scene.set_material(material, unlit).unwrap();
    let restored = gpu.draw_ok(&mut renderer, &mut scene);
    assert_eq!(restored.0.pixels, before.0.pixels);
    assert_eq!(restored.1.pipelines_created, 0);
}

#[cfg(all(target_os = "macos", feature = "experimental-metal"))]
#[test]
fn compact_unlit_paints_both_metal_oit_entry_points() {
    let Some(gpu) = TestGpu::with_config(&GpuConfig {
        passthrough_shaders: true,
        ..Default::default()
    }) else {
        return;
    };
    let (mut scene, mesh) = quad_scene();
    let buffer = scene.add_buffer(vec![0; 16]);
    let material = scene.add_material(Material::unlit(Color::RED)).unwrap();
    scene.add_node(Node::new(mesh, material));
    let mut renderer = gpu.renderer();
    renderer.set_settings(RenderSettings {
        order_independent_transparency: true,
        ..renderer.settings()
    });
    for blend in [
        crate::BlendMode::AlphaBlend,
        crate::BlendMode::Premultiplied,
    ] {
        let compact = Material::unlit(Color::new(0.5, 0.15, 0.08, 0.5)).with_blend(blend);
        scene.set_material(material, compact.clone()).unwrap();
        let (image, stats, _) = gpu.draw(&mut renderer, &mut scene);
        assert!(renderer.take_errors().is_empty());
        assert_eq!(stats.transparency_draw_calls, 1);
        assert!(image.pixels[(16 * 32 + 16) * 4] > 0);
        scene
            .set_material(material, compact.with_buffer(buffer))
            .unwrap();
        let (reference, stats, _) = gpu.draw(&mut renderer, &mut scene);
        assert!(renderer.take_errors().is_empty());
        assert_eq!(stats.transparency_draw_calls, 1);
        assert_eq!(image.pixels, reference.pixels);
    }
}

#[test]
fn compact_unlit_and_environment_lit_pbr_draw_in_the_same_pass() {
    use engine_core::{AmbientLight, DirectionalLight, SkyGradient, glam::Mat4};

    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh) = quad_scene();
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    let red = Material::unlit(Color::RED);
    let unlit = scene.add_material(red.clone()).unwrap();
    scene.add_node(Node::new(mesh, unlit));
    let reflective = crate::PbrMaterial {
        metallic: 1.0,
        roughness: 0.35,
        ..crate::PbrMaterial::new(Color::WHITE)
    };
    let pbr = scene.add_material(reflective.into_material()).unwrap();
    scene.add_node(Node::new(mesh, pbr).with_transform(
        Mat4::from_translation(Vec3::X * 0.72) * Mat4::from_scale(Vec3::splat(0.4)),
    ));
    let storage = scene.add_buffer(vec![0; 16]);
    let mut renderer = gpu.renderer();
    let (without, _, _) = gpu.draw(&mut renderer, &mut scene);
    assert!(renderer.take_errors().is_empty());

    let radiance = Color::new(0.38, 0.71, 0.26, 1.0);
    assert!(scene.set_environment(Some(crate::Environment {
        source: crate::EnvironmentSource::Gradient(SkyGradient {
            zenith: radiance,
            horizon: radiance,
            ground: radiance,
        }),
        intensity: 1.0,
        skybox: false,
        cube_size: 16,
    })));
    let (compact, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert!(renderer.take_errors().is_empty());
    assert_eq!(stats.draw_calls, 2);
    let center = (16 * 32 + 16) * 4;
    let right = (16 * 32 + 27) * 4;
    assert_eq!(compact.pixels[center..center + 4], [255, 0, 0, 255]);
    assert_eq!(without.pixels[right..right + 4], [0, 0, 0, 255]);
    assert!(compact.pixels[right + 1] > 32);
    assert!(compact.pixels[right + 1] > compact.pixels[right]);

    scene.set_material(unlit, red.with_buffer(storage)).unwrap();
    let (reference, stats, _) = gpu.draw(&mut renderer, &mut scene);
    assert!(renderer.take_errors().is_empty());
    assert_eq!(stats.draw_calls, 2);
    assert_eq!(compact.pixels, reference.pixels);
}
