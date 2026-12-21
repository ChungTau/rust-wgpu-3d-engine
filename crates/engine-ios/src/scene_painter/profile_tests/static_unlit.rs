#![cfg(test)]

#[cfg(test)]
mod tests {
    use engine_core::glam::{Mat4, Vec3};
    use engine_core::{
        Camera, Color, ImageData, Indices, MeshData, PixelFormat, StandardVertex, VertexSemantic,
    };
    use engine_render::{
        BlendMode, InstanceTransform, MeshUsage, OffscreenTarget, RenderSettings, TextureOptions,
    };

    use super::super::metal;
    use crate::painter::PaintFrame;
    use crate::time::Nanos;
    use crate::{
        MaterialId, MaterialSpec, MeshId, NodeId, Painter, SceneClient, ScenePainter,
        ScenePainterConfig, SceneStats, StaticUnlitMesh, TextureId,
    };

    const SIZE: u32 = 96;
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    const STRIDES: [u32; 4] = [12, 20, 28, 36];
    const CLEAR: Color = Color::rgb(0.03, 0.06, 0.09);

    struct MetalTarget {
        target: OffscreenTarget,
        device: wgpu::Device,
        queue: wgpu::Queue,
        generation: u64,
        time: u64,
    }

    impl MetalTarget {
        fn new() -> Option<Self> {
            let (device, queue) = metal()?;
            let target = OffscreenTarget::new(&device, SIZE, SIZE, FORMAT).unwrap();
            Some(Self {
                target,
                device,
                queue,
                generation: engine_render::ext::next_generation(),
                time: 0,
            })
        }

        fn encode(&mut self, painter: &mut ScenePainter) -> Vec<wgpu::CommandBuffer> {
            assert!(painter.wants_frame());
            self.time += 1;
            let mut commands = Vec::new();
            let mut frame = PaintFrame::new(
                &self.device,
                self.generation,
                self.target.frame_target().color_view,
                FORMAT,
                (SIZE, SIZE),
                1.0,
                Nanos(self.time),
                &mut commands,
            );
            painter.encode(&mut frame).unwrap();
            assert!(!commands.is_empty());
            commands
        }

        fn draw(&mut self, painter: &mut ScenePainter, client: &SceneClient) -> Shot {
            let commands = self.encode(painter);
            painter.upload_with(|uploads| uploads.flush(&self.queue));
            self.queue.submit(commands).unwrap();
            let image = self.target.read_pixels(&self.device, &self.queue).unwrap();
            Shot {
                image,
                stats: client.stats(),
            }
        }
    }

    struct Shot {
        image: ImageData,
        stats: SceneStats,
    }

    impl Shot {
        fn pixel(&self, x: u32, y: u32) -> &[u8] {
            let offset = ((y * SIZE + x) * 4) as usize;
            &self.image.pixels[offset..offset + 4]
        }

        fn pixels_match(&self, other: &Self) {
            let mismatches = self
                .image
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .zip(other.image.pixels.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(mismatches, 0, "standard and packed frame differ");
        }

        fn matches(&self, other: &Self) {
            self.pixels_match(other);
            assert_eq!(self.stats.draw_calls, other.stats.draw_calls);
            assert_eq!(self.stats.instances, other.stats.instances);
            assert_eq!(self.stats.triangles, other.stats.triangles);
            assert_eq!(
                self.stats.prepass_draw_calls,
                other.stats.prepass_draw_calls
            );
            assert_eq!(self.stats.nodes_lod_reduced, other.stats.nodes_lod_reduced);
            assert_eq!(self.stats.sample_count, other.stats.sample_count);
        }
    }

    fn camera(x: f32, distance: f32) -> Camera {
        Camera::orthographic(2.0, 0.1, 20.0).looking_at(
            Vec3::new(x, 0.0, distance),
            Vec3::new(x, 0.0, 0.0),
            Vec3::Y,
        )
    }

    fn scene(config: ScenePainterConfig) -> (ScenePainter, SceneClient) {
        let (painter, mut client) = ScenePainter::new(config);
        client.set_clear_color(CLEAR).unwrap();
        client.set_camera(camera(0.0, 3.0)).unwrap();
        (painter, client)
    }

    fn quad(variant: usize, radius: f32) -> MeshData {
        let positions = [
            [-radius, -radius, 0.0],
            [radius, -radius, 0.0],
            [radius, radius, 0.0],
            [-radius, radius, 0.0],
        ];
        let uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let color = [
            [0.20, 0.75, 0.27, 0.85],
            [0.90, 0.30, 0.81, 0.60],
            [0.23, 0.81, 0.12, 0.95],
            [0.19, 0.45, 0.93, 0.35],
        ];
        let vertex = |i: usize| {
            StandardVertex::new(
                positions[i],
                [0.0, 0.0, 1.0],
                if variant & 1 == 0 { [0.0; 2] } else { uv[i] },
                if variant & 2 == 0 { [1.0; 4] } else { color[i] },
            )
        };
        let indices = [0usize, 1, 2, 0, 2, 3];
        let (vertices, indices) = match variant {
            1 => (
                (0..4).map(vertex).collect(),
                Some(Indices::U32(indices.map(|i| i as u32).to_vec())),
            ),
            2 => (indices.into_iter().map(vertex).collect(), None),
            _ => (
                (0..4).map(vertex).collect(),
                Some(Indices::U16(indices.map(|i| i as u16).to_vec())),
            ),
        };
        MeshData::from_standard_vertices(vertices, indices).unwrap()
    }

    fn upload_mesh(
        client: &mut SceneClient,
        source: MeshData,
        packed_stride: Option<u32>,
    ) -> MeshId {
        let before = client.stats();
        let (mesh, payload) = if let Some(stride) = packed_stride {
            let packed =
                StaticUnlitMesh::from_standard_bytes(&source.vertex_data, source.indices).unwrap();
            assert_eq!(packed.stride(), stride);
            let bytes = packed.vertex_bytes() + packed.index_bytes();
            (client.create_static_unlit_mesh(packed).unwrap(), bytes)
        } else {
            let bytes = source.vertex_data.len()
                + source.indices.as_ref().map_or(0, |i| i.as_bytes().len());
            (
                client.create_mesh(source, MeshUsage::Static).unwrap(),
                bytes,
            )
        };
        let after = client.stats();
        assert_eq!(after.queued_commands - before.queued_commands, 1);
        assert_eq!(
            after.queued_bytes - before.queued_bytes,
            (size_of::<crate::scene_client::SceneCommand>() + payload) as u64,
        );
        mesh
    }

    fn texture(client: &mut SceneClient) -> TextureId {
        let image = ImageData::new(
            2,
            2,
            PixelFormat::Rgba8UnormSrgb,
            vec![
                240, 25, 57, 255, 23, 243, 29, 0, 53, 74, 246, 255, 227, 188, 29, 255,
            ],
        )
        .unwrap();
        client
            .create_texture(image, TextureOptions::NEAREST)
            .unwrap()
    }

    fn unlit(color: Color, tex: Option<TextureId>, cutoff: f32, blend: BlendMode) -> MaterialSpec {
        let mut material = MaterialSpec::unlit(color);
        material.textures[0] = tex;
        material.render_state.blend = blend;
        // The built-in StandardParams prefix is four native-endian f32 colour components.
        let cutoff_offset = std::mem::offset_of!(engine_render::StandardParams, alpha_cutoff);
        material.params[cutoff_offset..cutoff_offset + 4].copy_from_slice(&cutoff.to_ne_bytes());
        material
    }

    fn at(x: f32, y: f32, z: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, y, z))
    }

    struct Variants {
        painter: ScenePainter,
        client: SceneClient,
        nodes: [NodeId; 4],
        materials: [MaterialId; 4],
    }

    impl Variants {
        fn new(settings: RenderSettings, packed: bool) -> Self {
            let (mut painter, mut client) = scene(ScenePainterConfig {
                render: settings,
                ..ScenePainterConfig::default()
            });
            let tex = texture(&mut client);
            let meshes = STRIDES.map(|stride| {
                let variant = (stride as usize - 12) / 8;
                upload_mesh(&mut client, quad(variant, 0.36), packed.then_some(stride))
            });
            let materials = [
                client
                    .create_material(MaterialSpec::unlit(Color::rgb(0.2, 0.7, 0.8)))
                    .unwrap(),
                client
                    .create_material(unlit(Color::WHITE, Some(tex), 0.0, BlendMode::Opaque))
                    .unwrap(),
                client
                    .create_material(unlit(Color::WHITE, None, 0.0, BlendMode::AlphaBlend))
                    .unwrap(),
                client
                    .create_material(unlit(Color::WHITE, Some(tex), 0.52, BlendMode::Opaque))
                    .unwrap(),
            ];
            let nodes = std::array::from_fn(|i| {
                let x = if i % 2 == 0 { -0.49 } else { 0.49 };
                let y = if i < 2 { 0.49 } else { -0.49 };
                client
                    .create_node(meshes[i], materials[i], at(x, y, 0.0))
                    .unwrap()
            });
            painter.service();
            for (i, id) in meshes.into_iter().enumerate() {
                let inbox = painter.inbox();
                let mesh = inbox.scene().mesh(inbox.mesh_handle(id).unwrap()).unwrap();
                let source = quad(i, 0.36);
                assert_eq!(mesh.layout.stride, if packed { STRIDES[i] } else { 48 });
                assert_eq!(mesh.layout.find(VertexSemantic::Normal).is_some(), !packed);
                assert_eq!(
                    mesh.layout.find(VertexSemantic::TexCoord(0)).is_some(),
                    !packed || i & 1 != 0
                );
                assert_eq!(
                    mesh.layout.find(VertexSemantic::Color(0)).is_some(),
                    !packed || i & 2 != 0
                );
                assert_eq!(mesh.indices, source.indices);
                assert_eq!(mesh.vertex_count, source.vertex_count);
                assert_eq!(mesh.bounds(), source.bounds());
            }
            Self {
                painter,
                client,
                nodes,
                materials,
            }
        }

        fn draw(&mut self, gpu: &mut MetalTarget) -> Shot {
            let shot = gpu.draw(&mut self.painter, &self.client);
            assert!(self.client.is_idle());
            assert!(self.client.poll_error().is_none());
            shot
        }
    }

    #[test]
    fn static_unlit_layouts_match_standard_uploads_and_frames_on_metal() {
        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        for sample_count in [1, 4] {
            for depth_prepass in [false, true] {
                let settings = RenderSettings {
                    sample_count,
                    depth_prepass,
                    ..RenderSettings::default()
                };
                let mut standard = Variants::new(settings, false);
                let mut packed = Variants::new(settings, true);
                let first = standard.draw(&mut gpu);
                let compact = packed.draw(&mut gpu);
                first.matches(&compact);
                assert_eq!(first.stats.sample_count, sample_count);
                assert_eq!(first.stats.draw_calls, 4);
                assert_eq!(first.stats.triangles, 8);
                assert_eq!(first.stats.gpu_meshes, 4);
                assert_eq!(
                    first.stats.prepass_draw_calls,
                    if depth_prepass { 2 } else { 0 }
                );
                let vertex_savings = 4 * (48 - 12) + 4 * (48 - 20) + 6 * (48 - 28) + 4 * (48 - 36);
                assert_eq!(
                    first.stats.upload_bytes_last_frame - compact.stats.upload_bytes_last_frame,
                    vertex_savings,
                );

                // Check both halves of the textured quad, an alpha-cut hole, and blended vertex colour.
                let background = first.pixel(0, 0);
                assert_ne!(first.pixel(24, 24), background);
                assert_ne!(first.pixel(62, 16), first.pixel(78, 16));
                assert_ne!(first.pixel(18, 65), first.pixel(32, 78));
                assert_eq!(first.pixel(80, 62), background);
                assert_ne!(first.pixel(80, 80), background);

                for variant in [&mut standard, &mut packed] {
                    variant.client.request_frame();
                }
                let steady = standard.draw(&mut gpu);
                let compact_steady = packed.draw(&mut gpu);
                first.matches(&steady);
                steady.matches(&compact_steady);
                assert_eq!(
                    steady.stats.upload_bytes_last_frame,
                    compact_steady.stats.upload_bytes_last_frame
                );
                assert!(
                    steady.stats.upload_bytes_last_frame < compact.stats.upload_bytes_last_frame
                );

                for variant in [&mut standard, &mut packed] {
                    variant.client.set_camera(camera(0.08, 3.0)).unwrap();
                    variant
                        .client
                        .set_material_color(variant.materials[0], Color::RED)
                        .unwrap();
                    variant
                        .client
                        .set_node_instances(
                            variant.nodes[2],
                            Some(vec![
                                InstanceTransform::new(at(0.11, -0.03, 0.0))
                                    .with_tint(Color::new(0.8, 0.5, 0.4, 0.65)),
                                InstanceTransform::new(at(0.09, 0.10, 0.1))
                                    .with_tint(Color::new(0.4, 0.8, 0.7, 0.35)),
                            ]),
                        )
                        .unwrap();
                }
                let moved = standard.draw(&mut gpu);
                let compact_moved = packed.draw(&mut gpu);
                moved.matches(&compact_moved);
                assert_ne!(moved.image.pixels, steady.image.pixels);
                assert_eq!(moved.stats.instances, 5);
                assert_eq!(moved.stats.triangles, 10);
            }
        }
    }

    #[test]
    fn static_unlit_material_table_and_legacy_fallback_match_on_metal() {
        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        for sample_count in [1, 4] {
            let settings = RenderSettings {
                sample_count,
                ..RenderSettings::default()
            };
            let grid = |packed: bool| {
                let (painter, mut client) = scene(ScenePainterConfig {
                    render: settings,
                    ..ScenePainterConfig::default()
                });
                let tex = texture(&mut client);
                let meshes = std::array::from_fn::<_, 4, _>(|i| {
                    upload_mesh(&mut client, quad(i, 0.044), packed.then_some(STRIDES[i]))
                });
                for row in 0..10 {
                    for column in 0..16 {
                        let i = column / 4;
                        let color = Color::new(
                            0.3 + row as f32 * 0.05,
                            0.2 + column as f32 * 0.04,
                            0.8,
                            if row % 3 == 0 { 0.72 } else { 1.0 },
                        );
                        // Four textured draws fall back while the same frame batches untextured draws.
                        let textured = (row == 0 && column % 4 == 0).then_some(tex);
                        let material = client
                            .create_material(unlit(color, textured, 0.48, BlendMode::Opaque))
                            .unwrap();
                        let x = column as f32 * 0.12 - 0.9;
                        let y = row as f32 * 0.18 - 0.81;
                        client
                            .create_node(meshes[i], material, at(x, y, 0.0))
                            .unwrap();
                    }
                }
                (painter, client)
            };
            let (mut standard, mut standard_client) = grid(false);
            let (mut packed, mut packed_client) = grid(true);
            let table = gpu.draw(&mut standard, &standard_client);
            let compact = gpu.draw(&mut packed, &packed_client);
            table.pixels_match(&compact);
            for shot in [&table, &compact] {
                assert_eq!(shot.stats.triangles, 320);
                assert_eq!(shot.stats.instances, 160);
                assert_eq!(shot.stats.sample_count, sample_count);
                // Packed and standard layouts can sort into different runs.
                assert!(
                    shot.stats.draw_calls < 80,
                    "table did not batch: {:?}",
                    shot.stats
                );
            }
            assert_ne!(table.pixel(5, 87), table.pixel(0, 0));

            // A legacy setting disables the table through the same SceneClient entry point.
            for client in [&mut standard_client, &mut packed_client] {
                client
                    .set_render_settings(RenderSettings {
                        depth_prepass: true,
                        ..settings
                    })
                    .unwrap();
            }
            let legacy = gpu.draw(&mut standard, &standard_client);
            let compact_legacy = gpu.draw(&mut packed, &packed_client);
            legacy.matches(&compact_legacy);
            assert_eq!(legacy.stats.draw_calls, 160);
            assert_eq!(legacy.stats.triangles, 320);
            assert_eq!(table.image.pixels, legacy.image.pixels);
            eprintln!(
                "{sample_count}x MSAA: table standard={}, packed={}; legacy standard={}, packed={}",
                table.stats.draw_calls,
                compact.stats.draw_calls,
                legacy.stats.draw_calls,
                compact_legacy.stats.draw_calls,
            );
            assert!(standard_client.poll_error().is_none());
            assert!(packed_client.poll_error().is_none());
        }
    }

    #[test]
    fn static_unlit_lod_and_typed_material_rejection_preserve_metal_output() {
        use crate::{ClientError, LodLevelSpec, LodSpec, MaskMaterialSpec, PbrMaterialSpec};

        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        let setup = |packed: bool| {
            let (painter, mut client) = scene(ScenePainterConfig::default());
            let base = upload_mesh(&mut client, quad(0, 0.55), packed.then_some(12));
            let coarse = upload_mesh(&mut client, quad(2, 0.22), packed.then_some(28));
            let ordinary = upload_mesh(&mut client, quad(0, 0.22), None);
            let orange = client
                .create_material(MaterialSpec::unlit(Color::rgb(0.8, 0.4, 0.1)))
                .unwrap();
            let node = client.create_node(base, orange, Mat4::IDENTITY).unwrap();
            let other = client
                .create_node(ordinary, orange, at(0.65, 0.65, 0.1))
                .unwrap();
            client
                .set_node_lod(
                    node,
                    Some(LodSpec::new(vec![
                        LodLevelSpec::new(coarse, 4.0),
                        LodLevelSpec::new(ordinary, 8.0),
                    ])),
                )
                .unwrap();
            (painter, client, base, coarse, node, other)
        };
        let (mut full, mut standard, _, _, full_node, full_other) = setup(false);
        let (mut compact, mut packed, base, coarse, compact_node, other) = setup(true);
        let near = gpu.draw(&mut full, &standard);
        near.matches(&gpu.draw(&mut compact, &packed));
        assert_eq!(near.stats.nodes_lod_reduced, 0);

        let mask = packed
            .create_mask_material(MaskMaterialSpec::new(Color::WHITE, 0.5))
            .unwrap();
        let pbr = packed
            .create_pbr_material(PbrMaterialSpec::new(Color::WHITE))
            .unwrap();
        let queued = packed.stats();
        for typed in [mask, pbr] {
            assert!(matches!(
                packed.create_node(base, typed, Mat4::IDENTITY),
                Err(ClientError::InvalidArgument(_))
            ));
            assert!(matches!(
                packed.set_node_material(compact_node, typed),
                Err(ClientError::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            packed.set_node_lod(
                other,
                Some(LodSpec::new(vec![LodLevelSpec::new(coarse, 4.0)]))
            ),
            Err(ClientError::InvalidArgument(_))
        ));
        assert_eq!(packed.stats().requested, queued.requested);
        assert_eq!(packed.stats().queued_bytes, queued.queued_bytes);

        for client in [&mut standard, &mut packed] {
            client.set_camera(camera(0.0, 5.0)).unwrap();
        }
        let coarser = gpu.draw(&mut full, &standard);
        coarser.matches(&gpu.draw(&mut compact, &packed));
        assert_eq!(coarser.stats.nodes_lod_reduced, 1);
        assert_ne!(near.image.pixels, coarser.image.pixels);

        for client in [&mut standard, &mut packed] {
            client.set_camera(camera(0.0, 9.0)).unwrap();
        }
        let fallback = gpu.draw(&mut full, &standard);
        fallback.matches(&gpu.draw(&mut compact, &packed));
        assert_eq!(fallback.stats.nodes_lod_reduced, 1);
        assert_ne!(fallback.image.pixels, coarser.image.pixels);

        for (client, node) in [(&mut standard, full_node), (&mut packed, compact_node)] {
            client.set_node_lod(node, None).unwrap();
            let replacement = client
                .create_material(MaterialSpec::unlit(Color::BLUE))
                .unwrap();
            client.set_node_material(node, replacement).unwrap();
        }
        let restored = gpu.draw(&mut full, &standard);
        restored.matches(&gpu.draw(&mut compact, &packed));
        assert_eq!(restored.stats.nodes_lod_reduced, 0);
        assert_ne!(restored.pixel(48, 48), near.pixel(48, 48));
        // With equal depth the render order only matters within the overlap.
        for (client, node) in [(&mut standard, full_other), (&mut packed, other)] {
            client
                .set_node_transform(node, at(0.65, 0.65, 0.0))
                .unwrap();
        }
        let tied = gpu.draw(&mut full, &standard);
        let packed_tied = gpu.draw(&mut compact, &packed);
        let tied_differences: Vec<_> = tied
            .image
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(packed_tied.image.pixels.as_chunks::<4>().0)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| ((i as u32) % SIZE, (i as u32) / SIZE))
            .collect();
        assert!(
            tied_differences
                .iter()
                .all(|(x, y)| (67..=75).contains(x) && (20..=29).contains(y))
        );
        if !tied_differences.is_empty() {
            eprintln!(
                "coplanar LOD fixture: {} changed pixels, x={:?}..={:?}, y={:?}..={:?}",
                tied_differences.len(),
                tied_differences.iter().map(|p| p.0).min(),
                tied_differences.iter().map(|p| p.0).max(),
                tied_differences.iter().map(|p| p.1).min(),
                tied_differences.iter().map(|p| p.1).max(),
            );
        }

        assert!(packed.poll_error().is_none());
    }

    #[test]
    fn static_unlit_dropped_uploads_trim_and_recover_on_metal() {
        use engine_render::ResourceRetention;

        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        let setup = |packed: bool, retention: ResourceRetention| {
            let (painter, mut client) = scene(ScenePainterConfig {
                retention,
                ..ScenePainterConfig::default()
            });
            let mesh = upload_mesh(&mut client, quad(3, 0.47), packed.then_some(36));
            let material = client
                .create_material(MaterialSpec::unlit(Color::WHITE))
                .unwrap();
            client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
            (painter, client, mesh)
        };
        let (mut full, full_client, _) = setup(false, ResourceRetention::KeepCpuCopies);
        let reference = gpu.draw(&mut full, &full_client);
        assert_eq!(reference.stats.draw_calls, 1);
        assert_ne!(reference.pixel(48, 48), reference.pixel(0, 0));

        let (mut keep, mut keep_client, keep_mesh) = setup(true, ResourceRetention::KeepCpuCopies);
        drop(gpu.encode(&mut keep));
        keep.frame_dropped();
        let deferred = keep.deferred_bytes();
        assert!(deferred > 0);
        assert_eq!(keep_client.stats().upload_bytes_total, 0);
        keep.trim();
        assert_eq!(keep.deferred_bytes(), deferred);
        let recovered = gpu.draw(&mut keep, &keep_client);
        reference.matches(&recovered);
        assert_eq!(recovered.stats.deferred_bytes_total, deferred);
        assert_eq!(recovered.stats.deferred_bytes, 0);

        keep.device_lost();
        let handles = keep.inbox();
        assert_eq!(
            handles
                .scene()
                .mesh(handles.mesh_handle(keep_mesh).unwrap())
                .unwrap()
                .layout
                .stride,
            36
        );
        let recreated = gpu.draw(&mut keep, &keep_client);
        reference.matches(&recreated);
        assert_eq!(
            reference.stats.upload_bytes_last_frame - recreated.stats.upload_bytes_last_frame,
            4 * (48 - 36),
        );

        // Exceed the defer limit while the CPU still owns its packed data.
        keep.device_lost();
        keep.set_deferred_limit(0);
        keep_client.request_frame();
        drop(gpu.encode(&mut keep));
        keep.frame_dropped();
        assert_eq!(keep.deferred_bytes(), 0);
        assert!(
            keep_client
                .poll_error()
                .unwrap()
                .contains("scene is uploaded again")
        );
        reference.matches(&gpu.draw(&mut keep, &keep_client));
        assert!(keep_client.poll_error().is_none());

        let (mut release, release_client, release_mesh) =
            setup(true, ResourceRetention::ReleaseAfterUpload);
        drop(gpu.encode(&mut release));
        let handle = release.inbox().mesh_handle(release_mesh).unwrap();
        assert!(release.inbox().scene().mesh(handle).is_none());
        release.frame_dropped();
        assert!(release.deferred_bytes() > 0);
        assert_eq!(release_client.stats().upload_bytes_total, 0);
        release.device_lost();
        assert_eq!(release.deferred_bytes(), 0);
        let restored = gpu.draw(&mut release, &release_client);
        reference.matches(&restored);
        assert_eq!(
            reference.stats.upload_bytes_last_frame - restored.stats.upload_bytes_last_frame,
            4 * (48 - 36),
        );
        assert!(release.inbox().scene().mesh(handle).is_none());
        assert_eq!(restored.stats.deferred_bytes_total, 0);
        assert!(release_client.poll_error().is_none());

        // Once the upload and draw really ran, the logical device loss cannot restore released bytes.
        release.device_lost();
        let unavailable = gpu.draw(&mut release, &release_client);
        assert_eq!(unavailable.stats.draw_calls, 0);
        assert_eq!(unavailable.pixel(48, 48), unavailable.pixel(0, 0));
        assert!(
            release_client
                .poll_error()
                .unwrap()
                .contains("released after upload and cannot be re-created")
        );
    }

    #[test]
    fn static_unlit_shadow_casters_keep_texture_vertex_and_instance_cutoff_on_metal() {
        use engine_core::{AmbientLight, DirectionalLight, glam::Vec2, primitives};
        use engine_render::{RendererProfile, ShadowDrawState};

        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        for sample_count in [1, 4] {
            let mut shadow_area = [0; 4];
            for (i, stride) in STRIDES.into_iter().enumerate() {
                let fixture = |packed: bool| {
                    let (painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
                    let mut profile = RendererProfile::default();
                    profile.policy.settings.sample_count = sample_count;
                    profile.policy.settings.shadow_map_size = 1024;
                    profile.policy.shadows.distance = 12.0;
                    profile.policy.shadows.cascades = 1;
                    client.set_renderer_profile(profile).unwrap();
                    client
                        .set_camera(Camera::orthographic(2.4, 0.1, 30.0).looking_at(
                            Vec3::Y * 6.0,
                            Vec3::ZERO,
                            Vec3::NEG_Z,
                        ))
                        .unwrap();
                    client
                        .set_ambient_light(AmbientLight::new(Color::WHITE, 0.08))
                        .unwrap();
                    client
                        .set_directional_light(DirectionalLight::new(
                            Vec3::new(1.0, -1.0, 0.0),
                            Color::WHITE,
                            1.2,
                        ))
                        .unwrap();
                    let receiver =
                        upload_mesh(&mut client, primitives::plane(Vec2::splat(8.0), 1), None);
                    let lit = client
                        .create_material(MaterialSpec::lit(Color::WHITE))
                        .unwrap();
                    let floor = client.create_node(receiver, lit, Mat4::IDENTITY).unwrap();
                    client.set_node_casts_shadows(floor, false).unwrap();

                    let foliage = texture(&mut client);
                    let mask = client
                        .create_material(unlit(
                            Color::WHITE,
                            Some(foliage),
                            0.55,
                            BlendMode::Opaque,
                        ))
                        .unwrap();
                    let caster = upload_mesh(&mut client, quad(i, 0.6), packed.then_some(stride));
                    let node = client.create_node(caster, mask, Mat4::IDENTITY).unwrap();
                    client
                        .set_node_instances(node, Some(shadow_instances(1.0)))
                        .unwrap();
                    (painter, client, node)
                };
                let (mut full, mut standard, full_node) = fixture(false);
                let (mut compact, mut packed, compact_node) = fixture(true);
                let cast = gpu.draw(&mut full, &standard);
                cast.matches(&gpu.draw(&mut compact, &packed));
                assert_eq!(cast.stats.draw_calls, 2);
                let report = packed.render_diagnostics().unwrap().frame.unwrap();
                assert_eq!(report.sample_count, sample_count);
                assert_eq!(report.shadows[0].state, ShadowDrawState::Recorded);
                assert_eq!(report.shadows[0].draw_calls, 1);

                for (client, node) in [(&mut standard, full_node), (&mut packed, compact_node)] {
                    client.set_node_casts_shadows(node, false).unwrap();
                }
                let unshadowed = gpu.draw(&mut full, &standard);
                unshadowed.matches(&gpu.draw(&mut compact, &packed));
                let shadowed_pixels = cast
                    .image
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(unshadowed.image.pixels.as_chunks::<4>().0)
                    .filter(|(dark, clear)| u16::from(dark[0]) + 12 < u16::from(clear[0]))
                    .count();
                assert!(
                    shadowed_pixels > 50,
                    "no visible shadow on the lit receiver"
                );
                // The masked upper instance has a shadow. The second instance's alpha is below cutoff.
                shadow_area[i] = shadowed_pixels;
                assert_eq!(cast.pixel(34, 72), unshadowed.pixel(34, 72));

                for (client, node) in [(&mut standard, full_node), (&mut packed, compact_node)] {
                    client.set_node_casts_shadows(node, true).unwrap();
                    client
                        .set_node_instances(node, Some(shadow_instances(0.2)))
                        .unwrap();
                }
                let faded = gpu.draw(&mut full, &standard);
                faded.matches(&gpu.draw(&mut compact, &packed));
                for y in 0..SIZE {
                    // Only the receiver is visible in these columns, away from the caster geometry.
                    assert_eq!(faded.pixel(42, y), unshadowed.pixel(42, y));
                }
                assert!(standard.poll_error().is_none());
                assert!(packed.poll_error().is_none());
            }
            // Defaults fill the whole footprint. A texture hole and a vertex alpha gradient
            // each remove different fragments from that footprint.
            assert!(shadow_area[0] > shadow_area[1], "{shadow_area:?}");
            assert!(shadow_area[0] > shadow_area[2], "{shadow_area:?}");
            assert!(shadow_area[1] > shadow_area[3], "{shadow_area:?}");
            assert!(shadow_area[2] > shadow_area[3], "{shadow_area:?}");
        }
    }

    fn shadow_instances(alpha: f32) -> Vec<InstanceTransform> {
        [(-0.7, alpha), (0.7, 0.2)]
            .into_iter()
            .map(|(z, alpha)| {
                InstanceTransform::new(
                    at(-2.0, 2.0, z) * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                )
                .with_tint(Color::new(1.0, 1.0, 1.0, alpha))
            })
            .collect()
    }

    #[test]
    fn static_unlit_coplanar_overlap_uses_the_renderer_opaque_order_on_metal() {
        let Some(mut gpu) = MetalTarget::new() else {
            return;
        };
        let draw = |gpu: &mut MetalTarget, layouts: [Option<u32>; 2], red_first| {
            let (mut painter, mut client) = scene(ScenePainterConfig {
                render: RenderSettings {
                    sample_count: 1,
                    ..RenderSettings::default()
                },
                ..ScenePainterConfig::default()
            });
            let [red, blue] = if red_first {
                [Color::RED, Color::BLUE]
            } else {
                [Color::BLUE, Color::RED]
            }
            .map(|color| client.create_material(MaterialSpec::unlit(color)).unwrap());
            let (red, blue) = if red_first { (red, blue) } else { (blue, red) };
            for (i, (material, x)) in [(red, -0.25), (blue, 0.25)].into_iter().enumerate() {
                let variant = usize::from(layouts[i] == Some(20));
                let mesh = upload_mesh(&mut client, quad(variant, 0.5), layouts[i]);
                client.create_node(mesh, material, at(x, 0.0, 0.0)).unwrap();
            }
            let frame = gpu.draw(&mut painter, &client);
            assert_eq!(frame.stats.draw_calls, 2);
            assert_eq!(frame.stats.triangles, 4);
            assert!(client.poll_error().is_none());
            frame
        };

        let standard_red_last = draw(&mut gpu, [None, None], false);
        let standard_blue_last = draw(&mut gpu, [None, None], true);
        let one_packed_layout = draw(&mut gpu, [Some(12), Some(12)], false);
        let mixed_packed_layouts = draw(&mut gpu, [Some(12), Some(20)], false);
        standard_red_last.matches(&one_packed_layout);
        assert_ne!(
            standard_red_last.pixel(48, 48),
            standard_blue_last.pixel(48, 48)
        );

        // LEqual gives the overlap to the last draw. Render state sorting may
        // choose a different winner when layout changes the pipeline sort key.
        // The resulting image must be one of the two already possible with 48 B.
        assert!(
            mixed_packed_layouts.image.pixels == standard_red_last.image.pixels
                || mixed_packed_layouts.image.pixels == standard_blue_last.image.pixels
        );
        eprintln!(
            "coplanar pixel (48,48): standard blue material first {:?}, standard red material first {:?}, same packed layout {:?}, mixed packed layouts {:?}",
            standard_red_last.pixel(48, 48),
            standard_blue_last.pixel(48, 48),
            one_packed_layout.pixel(48, 48),
            mixed_packed_layouts.pixel(48, 48),
        );
    }
}
