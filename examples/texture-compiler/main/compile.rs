use std::path::Path;

use engine_core::{
    AlphaMode, AssetError,
    gltf_loader::{
        GltfDiscoveryLimits, GltfExternalKind, GltfImageInfo, GltfLimits, GltfLoader,
        GltfResourceLimits, decode_gltf_image, probe_gltf_image,
    },
};
use engine_render::streaming::{
    codec::TextureFormat,
    geometry::{GeometryCompiler, GeometryLimits},
    manifest::{AssetKey, AssetManifest, Geometry, Limits, Material, TextureRole, WrapMode},
};

use crate::{
    cli::{Compile, LevelPaths, Standalone},
    contract::{Audit, Fault, Input, Options, Outcome, Product, Request},
    converter::{self, Converter},
    fail,
    local_source::LocalSource,
    policy,
    publish::{self, Blobs, PackGeometry, Pending},
    report::{DECODER_VERSION, DIGEST_ALGORITHM, Digest, POLICY_VERSION, Report},
    reserve,
};

#[path = "compile/bindings.rs"]
mod bindings;

#[path = "compile/city.rs"]
mod city;

#[path = "compile/paged.rs"]
mod paged;

pub(crate) use paged::PagedSource;

const MIB: u64 = 1 << 20;
const ENCODED_INPUT: u64 = 512 * MIB;
const GLTF_PRIMARY: u64 = 32 * MIB;
const GLTF_DOCUMENT: u64 = 256 * MIB;
const STANDALONE_PRIMARY: u64 = 128 * MIB;
const BUFFER_BYTES: u64 = 256 * MIB;
const EMBEDDED_IMAGE_BYTES: u64 = 256 * MIB;
const RETAINED_OUTPUT: u64 = 512 * MIB;
const TRANSIENT: u64 = 1024 * MIB;
const PROCESS: u64 = 2048 * MIB;
const MISC_RESERVE: u64 = 128 * MIB;

pub(crate) fn run(command: Compile) -> Outcome<()> {
    run_with_document_limit(command, GLTF_DOCUMENT)
}

fn run_with_document_limit(command: Compile, document_limit: u64) -> Outcome<()> {
    let pending = Pending::new(&command.out)?;
    let mut report = Report::create(&pending.path().join("report.tsv"))?;
    settings(&command, &mut report)?;
    let limits = Limits {
        ktx2: command.options.ktx,
        ..Limits::default()
    };
    let mut cooker = Cooker {
        converter: Converter::new(),
        pressure: policy::Pressure::default(),
        options: command.options,
        products: Vec::new(),
        next_variant: 1,
        retained: 0,
        paged_model: None,
        city: command.city_geometry,
        other_memory: MISC_RESERVE,
        limits,
    };
    let primary_limit = if command.standalone.is_some() {
        STANDALONE_PRIMARY
    } else {
        GLTF_PRIMARY
    };
    let (mut local, primary) =
        LocalSource::read_primary(&command.input, ENCODED_INPUT, primary_limit)?;
    source_event(
        &mut report,
        "primary",
        &command.input.display().to_string(),
        &primary,
    )?;
    let (geometry, materials) = if let Some(standalone) = command.standalone {
        cooker.standalone(&primary, &command.input, standalone, &mut report)?;
        (None, Vec::new())
    } else {
        if is_standalone_encoding(&primary) {
            return Err(fail(Fault::Usage, "standalone textures require --role"));
        }
        let (geometry, materials) = cooker.scene(
            &primary,
            primary.capacity() as u64,
            document_limit,
            &mut local,
            command.paged_geometry.then_some(command.levels.as_slice()),
            &mut report,
        )?;
        (geometry, materials)
    };
    let bytes = local.read_bytes(ENCODED_INPUT);
    drop((primary, local));
    let [asset, revision] = report.digest.values();
    let key = AssetKey { asset, revision };
    report.record(
        "source",
        &[
            ("total_file_bytes", &bytes.to_string()),
            ("digest", DIGEST_ALGORITHM),
            ("asset", &format!("{asset:016x}")),
            ("revision", &format!("{revision:016x}")),
        ],
    )?;
    let limits = cooker.limits;
    let geometry = match (geometry, cooker.paged_model.take()) {
        (None, Some(mut source)) => {
            let mut geometry_limits = geometry_limits(limits);
            geometry_limits.max_compile_bytes =
                geometry_limits.max_compile_bytes.min(cooker.work(0)?);
            let compiled = if command.automatic_lod {
                GeometryCompiler::compile_automatic(key, &source.model, geometry_limits).map(
                    |(compiled, levels)| {
                        source.authored = levels;
                        compiled
                    },
                )
            } else {
                GeometryCompiler::compile(key, &source.model, &source.levels()?, geometry_limits)
            }
            .map_err(|err| match err {
                engine_render::streaming::manifest::Error::Limit(_) => fail(Fault::Limit, err),
                _ => fail(
                    Fault::Source,
                    format!("{err}. Omit --geometry paged to compile legacy geometry"),
                ),
            })?;
            if command.automatic_lod {
                report.record(
                    "geometry_inference",
                    &[("coarse_levels", &source.authored.len().to_string())],
                )?;
            }
            Some(PackGeometry::Paged { compiled, source })
        }
        (legacy, _) => {
            if let Some(geometry) = &legacy
                && cooker.city
            {
                city::publish(
                    &pending,
                    geometry,
                    &materials,
                    key,
                    limits,
                    cooker.work(0)?,
                    &mut report,
                )?;
            }
            legacy.map(PackGeometry::Legacy)
        }
    };
    let (textures, blobs) = cooker.finish(key, &mut report)?;
    report.set_texture(None);
    let mut manifest = AssetManifest {
        key,
        geometry: None,
        materials,
        textures,
    };
    publish::write_pack(
        &pending,
        &mut manifest,
        geometry,
        blobs,
        limits,
        &mut report,
    )?;
    report.sync()?;
    pending.publish()
}

struct Cooker {
    converter: Converter,
    pressure: policy::Pressure,
    options: Options,
    products: Vec<Product>,
    next_variant: u32,
    retained: u64,
    other_memory: u64,
    limits: Limits,
    paged_model: Option<PagedSource>,
    city: bool,
}

impl Cooker {
    fn scene(
        &mut self,
        primary: &[u8],
        primary_capacity: u64,
        document_limit: u64,
        local: &mut LocalSource,
        authored: Option<&[LevelPaths]>,
        report: &mut Report,
    ) -> Outcome<(Option<Geometry>, Vec<Material>)> {
        let fixed_memory = scene_fixed_memory(
            primary_capacity,
            self.limits.max_geometry_bytes,
            document_limit,
        )?;
        let mut admission = GltfDiscoveryLimits::default();
        admission.resources.max_input_bytes = GLTF_PRIMARY;
        admission.resources.max_document_bytes = Some(document_limit);
        admission.resources.max_buffer_bytes = BUFFER_BYTES;
        admission.max_encoded_image_bytes = EMBEDDED_IMAGE_BYTES;
        let mut resolver_failure = None;
        let discovered = GltfLoader::new().discover(primary, &admission, |request| {
            let result = local
                .read_external(request.path, request.max_bytes)
                .and_then(|bytes| {
                    let kind = match request.kind {
                        GltfExternalKind::Buffer => "buffer",
                        GltfExternalKind::Image => "image",
                    };
                    source_event(report, kind, request.path, &bytes)?;
                    Ok(bytes)
                });
            result.map_err(|error| {
                resolver_failure = Some(error);
                AssetError::Parse("offline source admission failed".into())
            })
        });
        if let Some(error) = resolver_failure {
            return Err(error);
        }
        let source = discovered.map_err(source_error)?;
        let document_charge = source
            .document_charge_bytes()
            .ok_or_else(|| fail(Fault::Limit, "missing required glTF document charge"))?;
        self.other_memory = checked_sum("scene memory", &[fixed_memory, document_charge])?;
        let (materials, jobs) =
            bindings::collect(&source.materials, self.limits, |index, fields| {
                report.set_texture(Some(index));
                report.record("binding", fields)
            })?;
        let geometry_limits = GltfLimits::DEFAULT
            .with_max_mesh_bytes(self.limits.max_geometry_bytes)
            .with_max_primitives(
                self.limits
                    .max_primitives
                    .min(GltfLimits::DEFAULT.max_primitives as u32) as usize,
            );
        if authored.is_some() {
            paged::validate_static_geometry(&source)?;
        }
        if self.city && source.validate_static_geometry().is_err() {
            self.city = false;
            report.record(
                "city_geometry",
                &[("status", "source_requires_original_scene")],
            )?;
        }
        let model = source
            .load_geometry(&geometry_limits)
            .map_err(source_error)?;
        let geometry = if let Some(paths) = authored {
            let levels = self.load_authored_levels(paths, &source, local, report)?;
            self.paged_model = Some(PagedSource {
                model,
                authored: levels,
            });
            None
        } else {
            Some(
                Geometry::from_model(&model, self.limits)
                    .map_err(|err| fail(Fault::Source, err))?,
            )
        };

        for (index, job) in jobs.into_iter().enumerate() {
            let image = source
                .images
                .get(job.image)
                .and_then(Option::as_ref)
                .ok_or_else(|| fail(Fault::Source, "missing discovered image metadata"))?;
            let bytes = source
                .image_bytes(job.image)
                .ok_or_else(|| fail(Fault::Source, "missing discovered image bytes"))?;
            let native = native_allowance(image.info)?;
            let resources = image_admission(self.work(0)?, native, bytes.len())?;
            report.set_texture(Some(
                u32::try_from(index).map_err(|err| fail(Fault::Limit, err))?,
            ));
            source_event(
                report,
                image.info.mime_type.as_str(),
                &job.image.to_string(),
                bytes,
            )?;
            self.options.work_bytes = self.work(native)?;
            let decoded = source
                .decode_image(job.image, &resources)
                .map_err(source_error)?;
            self.cook(
                job.request(
                    image.name.as_deref(),
                    Input::Ldr {
                        bytes,
                        info: image.info,
                        decoded: &decoded,
                    },
                ),
                report,
            )?;
        }
        report.set_texture(None);
        Ok((geometry, materials))
    }

    fn standalone(
        &mut self,
        bytes: &[u8],
        path: &Path,
        standalone: Standalone,
        report: &mut Report,
    ) -> Outcome<()> {
        self.other_memory = checked_sum("standalone memory", &[MISC_RESERVE, bytes.len() as u64])?;
        report.set_texture(Some(0));
        let name = path.file_name().and_then(|value| value.to_str());
        if name.is_some_and(|name| name.len() > self.limits.max_label_bytes as usize) {
            return Err(fail(Fault::Limit, "source label exceeds manifest limit"));
        }
        let hdr = is_float_encoding(bytes);
        if hdr {
            let float = converter::read_float(bytes, self.options.ktx, self.work(0)?)?;
            let owned = checked_mul(float.pixels.capacity() as u64, 16, "float pixel allocation")?;
            self.options.work_bytes = self.work(owned)?;
            self.cook(
                standalone_request(standalone, name, Input::Float(&float), false),
                report,
            )?;
        } else {
            let mut resources = GltfDiscoveryLimits::default().resources;
            resources.max_image_transient_bytes = TRANSIENT;
            let info = probe_gltf_image(bytes, &resources).map_err(source_error)?;
            let native = native_allowance(info)?;
            let resources = image_admission(self.work(0)?, native, bytes.len())?;
            self.options.work_bytes = self.work(native)?;
            let decoded = decode_gltf_image(bytes, &resources).map_err(source_error)?;
            self.cook(
                standalone_request(
                    standalone,
                    name,
                    Input::Ldr {
                        bytes,
                        info,
                        decoded: &decoded,
                    },
                    info.has_alpha,
                ),
                report,
            )?;
        }
        report.set_texture(None);
        Ok(())
    }

    fn work(&self, pixels: u64) -> Outcome<u64> {
        let held = checked_sum(
            "live compiler allocations",
            &[self.other_memory, self.retained, pixels],
        )?;
        PROCESS
            .checked_sub(held)
            .filter(|&remaining| remaining > 0)
            .map(|remaining| remaining.min(TRANSIENT.saturating_sub(pixels)))
            .filter(|&remaining| remaining > 0)
            .ok_or_else(|| fail(Fault::Limit, "compiler process memory budget exhausted"))
    }

    fn cook(&mut self, mut request: Request<'_>, report: &mut Report) -> Outcome<()> {
        if request
            .name
            .is_some_and(|name| name.len() > self.limits.max_label_bytes as usize)
        {
            return Err(fail(Fault::Limit, "texture label exceeds manifest limit"));
        }
        request.first_variant = self.next_variant;
        self.options.output_bytes = RETAINED_OUTPUT - self.retained;
        let product = policy::cook(
            request,
            &self.options,
            &mut self.converter,
            report,
            &mut self.pressure,
        )
        .map_err(|error| fail(error.kind, format!("{:?}: {}", request.role, error.detail)))?;
        let count = u32::try_from(product.blobs.len()).map_err(|err| fail(Fault::Limit, err))?;
        let next = self
            .next_variant
            .checked_add(count)
            .ok_or_else(|| fail(Fault::Limit, "variant ID overflow"))?;
        if count == 0
            || product.texture.candidates().count() != count as usize
            || product.texture.role != request.role
        {
            return Err(fail(
                Fault::Verify,
                "policy variant counts or role disagree",
            ));
        }
        if next - 1 > self.limits.max_variants {
            return Err(fail(Fault::Limit, "manifest variant limit"));
        }
        let mut retained = self.retained;
        for ((variant, bytes), id) in product
            .texture
            .candidates()
            .zip(&product.blobs)
            .zip(self.next_variant..next)
        {
            if variant.key.variant != id || variant.blob_len != bytes.len() as u64 {
                return Err(fail(Fault::Verify, "policy variant ID or length disagrees"));
            }
            retained = checked_sum("retained KTX2 output", &[retained, bytes.capacity() as u64])?;
            report.digest.field(b"accepted-blob", bytes);
        }
        if retained > RETAINED_OUTPUT {
            return Err(fail(Fault::Limit, "retained KTX2 output exceeds 512 MiB"));
        }
        self.products
            .try_reserve(1)
            .map_err(|err| fail(Fault::Limit, err))?;
        self.products.push(product);
        self.retained = retained;
        self.next_variant = next;
        Ok(())
    }

    fn finish(
        self,
        key: AssetKey,
        report: &mut Report,
    ) -> Outcome<(
        Vec<engine_render::streaming::manifest::CookedTexture>,
        Blobs,
    )> {
        let mut textures = reserve(self.products.len())?;
        let mut blobs = reserve((self.next_variant - 1) as usize)?;
        for (
            index,
            Product {
                mut texture,
                blobs: outputs,
            },
        ) in self.products.into_iter().enumerate()
        {
            report.set_texture(Some(
                u32::try_from(index).map_err(|err| fail(Fault::Limit, err))?,
            ));
            let fallback_id = texture.fallback.key.variant;
            for (variant, bytes) in texture
                .preferred
                .iter_mut()
                .chain(std::iter::once(&mut texture.fallback))
                .zip(outputs)
            {
                variant.key = key.variant(variant.key.variant);
                let (bytes, pages) = publish::prepare_blob(variant, bytes, self.limits.ktx2)?;
                report.record(
                    "variant",
                    &[
                        ("id", &variant.key.variant.to_string()),
                        ("vk", &variant.encoding.payload.to_string()),
                        ("base", &format!("{:?}", variant.base_dimensions)),
                        ("tail", &variant.tail_base.to_string()),
                        ("blob_bytes", &variant.blob_len.to_string()),
                        (
                            "fallback",
                            if variant.key.variant == fallback_id {
                                "true"
                            } else {
                                "false"
                            },
                        ),
                    ],
                )?;
                blobs.push((bytes, pages));
            }
            textures.push(texture);
        }
        Ok((textures, blobs))
    }
}

fn standalone_request<'a>(
    standalone: Standalone,
    name: Option<&'a str>,
    input: Input<'a>,
    has_alpha: bool,
) -> Request<'a> {
    let alpha = match (standalone.role, standalone.cutoff, has_alpha) {
        (_, Some(value), _) => AlphaMode::Mask(value),
        (TextureRole::AlphaMask, None, _) => AlphaMode::Mask(0.5),
        (TextureRole::BaseColor, None, true) => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    };
    Request {
        key: AssetKey {
            asset: 0,
            revision: 0,
        },
        first_variant: 0,
        name,
        input,
        role: standalone.role,
        color: standalone.color,
        alpha,
        alpha_factor: standalone.alpha_factor,
        normal_scale: 1.0,
        wrap: [WrapMode::ClampToEdge; 2],
    }
}

fn is_float_encoding(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x76\x2f\x31\x01") || bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n")
}

fn is_standalone_encoding(bytes: &[u8]) -> bool {
    is_float_encoding(bytes)
        || bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(&[0xff, 0xd8])
}

fn native_allowance(info: GltfImageInfo) -> Outcome<u64> {
    // Four 16-bit channels cover the largest admitted native PNG and all JPEG outputs.
    checked_mul(
        u64::from(info.width) * u64::from(info.height),
        8,
        "decoded pixel allocation",
    )
}

fn image_admission(work: u64, native: u64, encoded: usize) -> Outcome<GltfResourceLimits> {
    // The image library's temporary storage is additional to glTF's admitted
    // encoded copies and native output. Keep an extra decoded-image allowance.
    let copies = checked_mul(encoded as u64, 2, "encoded image copies")?;
    let scratch = checked_sum("image decoder budget", &[native, native, copies])?;
    let mut resources = GltfDiscoveryLimits::default().resources;
    if scratch > work.min(resources.max_image_transient_bytes) {
        return Err(fail(
            Fault::Limit,
            "source image exceeds the decoder budget",
        ));
    }
    resources.max_image_bytes = native;
    resources.max_image_transient_bytes = work.min(resources.max_image_transient_bytes);
    Ok(resources)
}

fn source_error(error: AssetError) -> crate::contract::Failure {
    let detail = error.to_string();
    // T1 currently carries resource limit fields in Parse errors.
    let kind = if detail.contains("GltfResourceLimits::")
        || detail.contains("GltfLimits::")
        || detail.contains("exceeds the limit of")
        || detail.contains("remaining byte budget")
        || detail.contains("platform's pixel buffer capacity")
        || detail.contains("platform's geometry capacity")
    {
        Fault::Limit
    } else {
        Fault::Source
    };
    fail(kind, detail)
}

fn source_event(report: &mut Report, kind: &str, name: &str, bytes: &[u8]) -> Outcome<()> {
    report.digest.field(b"source-kind", kind.as_bytes());
    // An absolute invocation path is operational context, not content identity.
    if kind != "primary" {
        report.digest.field(b"source-name", name.as_bytes());
    }
    report.digest.field(b"source-bytes", bytes);
    let mut digest = Digest::new();
    digest.field(b"source-bytes", bytes);
    let [first, second] = digest.values();
    report.record(
        "source",
        &[
            ("kind", kind),
            ("name", name),
            ("bytes", &bytes.len().to_string()),
            ("digest", &format!("{first:016x}{second:016x}")),
        ],
    )
}

fn settings(command: &Compile, report: &mut Report) -> Outcome<()> {
    let options = &command.options;
    let allowed = options.allowed.as_ref().map(|formats| {
        formats
            .iter()
            .map(|format| format.vk_format().to_string())
            .collect::<Vec<_>>()
            .join(",")
    });
    let standalone = command.standalone;
    let label = command
        .input
        .file_name()
        .and_then(|path| path.to_str())
        .filter(|_| standalone.is_some());
    let fields = [
        ("digest", DIGEST_ALGORITHM),
        ("policy", POLICY_VERSION),
        ("decoder", DECODER_VERSION),
        ("targets", &format!("{:?}", options.targets)),
        ("quality", &format!("{:?}", options.quality)),
        ("allowed_vk", allowed.as_deref().unwrap_or("all")),
        (
            "force_vk",
            &format!("{:?}", options.force.map(TextureFormat::vk_format)),
        ),
        ("max_edge", &options.max_edge.to_string()),
        ("projected_edge", &format!("{:?}", options.projected_edge)),
        ("far", &options.far.to_string()),
        ("resident_bytes", &options.resident_bytes.to_string()),
        ("tail_bytes", &options.tail_bytes.to_string()),
        ("height_scale", &options.height_scale.to_string()),
        ("height_error", &options.height_error.to_string()),
        ("ktx", &format!("{:?}", options.ktx)),
        ("standalone", &format!("{standalone:?}")),
        ("standalone_name", label.unwrap_or("")),
        ("fallback", "raw"),
    ];
    for (key, value) in fields {
        report.digest.field(key.as_bytes(), value.as_bytes());
    }
    report.record("settings", &fields)?;
    if command.city_geometry {
        report.record("geometry_settings", &[("sidecar", "w3d-city-v1")])?;
    }
    if command.automatic_lod {
        report
            .digest
            .field(b"geometry-inference", b"ordered-full-record-fans-v1");
    }
    if command.paged_geometry {
        let limits = geometry_limits(Limits::default());
        let caps = format!(
            "{}:{}:{}:{}:{}:{}:{}",
            limits.max_index_bytes,
            limits.max_page_bytes,
            limits.max_pages,
            limits.max_nodes,
            limits.max_meshlets,
            limits.max_depth,
            limits.max_sibling_bytes
        );
        let geometry = [
            ("format", "w3d-paged-geometry-v1"),
            ("limits", caps.as_str()),
        ];
        for (key, value) in geometry {
            report.digest.field(key.as_bytes(), value.as_bytes());
        }
        report.record("geometry_settings", &geometry)?;
    }
    Ok(())
}

pub(crate) fn geometry_limits(manifest: Limits) -> GeometryLimits {
    let mut limits = GeometryLimits::default();
    limits.manifest = manifest;
    limits
}

fn scene_fixed_memory(
    primary_capacity: u64,
    geometry_budget: u64,
    document_limit: u64,
) -> Outcome<u64> {
    // Primary allocation includes any borrowed GLB BIN. Reserve the decoded
    // buffer and image allowances separately, and keep geometry coexistence.
    // LocalSource also applies its own cumulative file-read limit.
    let fixed = checked_sum(
        "scene memory",
        &[
            MISC_RESERVE,
            primary_capacity,
            BUFFER_BYTES,
            EMBEDDED_IMAGE_BYTES,
            checked_mul(geometry_budget, 3, "geometry memory")?,
        ],
    )?;
    let preflight = checked_sum("scene memory", &[fixed, document_limit])?;
    PROCESS.checked_sub(preflight).ok_or_else(|| {
        fail(
            Fault::Limit,
            "glTF discovery exceeds the compiler process memory budget",
        )
    })?;
    Ok(fixed)
}

fn checked_mul(value: u64, count: u64, field: &'static str) -> Outcome<u64> {
    value
        .checked_mul(count)
        .ok_or_else(|| fail(Fault::Limit, field))
}

fn checked_sum(field: &'static str, values: &[u64]) -> Outcome<u64> {
    values
        .iter()
        .try_fold(0_u64, |sum, &value| sum.checked_add(value))
        .ok_or_else(|| fail(Fault::Limit, field))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::{cli, fixture, test_dir};

    fn scene_command(input: &Path, out: &Path) -> Compile {
        let cli::Command::Compile(command) = cli::parse([
            "compile".into(),
            input.as_os_str().to_owned(),
            "--out".into(),
            out.as_os_str().to_owned(),
            "--target".into(),
            "raw".into(),
        ])
        .unwrap() else {
            panic!("expected a compile command");
        };
        *command
    }

    #[test]
    fn compiles_verified_paged_and_legacy_packs_deterministically() {
        let tmp = test_dir();
        let input_dir = tmp.path().join("fixture");
        fixture::generate(&input_dir, cli::FixtureSize::Tiny).unwrap();
        for extension in ["gltf", "glb"] {
            let input = input_dir.join(format!("scene.{extension}"));
            let before = fs::read(&input).unwrap();
            let legacy = tmp.path().join(format!("legacy-{extension}"));
            run(scene_command(&input, &legacy)).unwrap();
            let legacy =
                publish::CheckedPack::open(&legacy.join("asset.pack"), Limits::default()).unwrap();
            for mode in ["one", "two"] {
                let output = tmp.path().join(format!("{mode}-{extension}"));
                let mut command = scene_command(&input, &output);
                command.paged_geometry = true;
                run(command).unwrap();
                let paged =
                    publish::CheckedPack::open(&output.join("asset.pack"), Limits::default())
                        .unwrap();
                assert_ne!(paged.manifest.key, legacy.manifest.key);
                assert_eq!(paged.manifest.materials, legacy.manifest.materials);
                let mut inspection = Vec::new();
                paged.print(&mut inspection, true).unwrap();
                let inspection = String::from_utf8(inspection).unwrap();
                assert!(
                    inspection.contains("geometry_format=paged levels=1 meshes=2 placements=2")
                );
                assert!(inspection.contains("primitives=2"));
            }
            let pack =
                |mode| fs::read(tmp.path().join(format!("{mode}-{extension}/asset.pack"))).unwrap();
            assert_eq!(pack("one"), pack("two"));
            assert_eq!(fs::read(input).unwrap(), before);
        }
    }

    #[test]
    fn compiler_rejects_document_budget_before_resolving_or_publishing() {
        let tmp = test_dir();
        let input_dir = tmp.path().join("fixture");
        fixture::generate(&input_dir, cli::FixtureSize::Tiny).unwrap();
        let input = input_dir.join("scene.gltf");
        let out = tmp.path().join("out");
        fs::remove_file(input_dir.join("mesh.bin")).unwrap();

        let error = run_with_document_limit(scene_command(&input, &out), 64 << 10).unwrap_err();
        assert_eq!(error.kind, Fault::Limit);
        assert!(
            error
                .detail
                .contains("GltfResourceLimits::max_document_bytes")
        );
        assert!(!out.exists());
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);

        let error = run(scene_command(&input, &out)).unwrap_err();
        assert_eq!(error.kind, Fault::Source);
        assert!(error.detail.contains("mesh.bin"));
        assert!(!out.exists());
    }

    #[test]
    fn admitted_document_charge_sets_compiler_headroom() {
        let geometry = 64 * MIB;
        let fixed = scene_fixed_memory(GLTF_PRIMARY, geometry, GLTF_DOCUMENT).unwrap();
        assert_eq!(fixed, 864 * MIB);
        assert_eq!(PROCESS - fixed - GLTF_DOCUMENT, 928 * MIB);
        assert_eq!(PROCESS - fixed - GLTF_DOCUMENT - RETAINED_OUTPUT, 416 * MIB);
        for (primary, mesh, document) in [
            (GLTF_PRIMARY, geometry, PROCESS - fixed + 1),
            (u64::MAX, geometry, GLTF_DOCUMENT),
            (GLTF_PRIMARY, u64::MAX, GLTF_DOCUMENT),
            (GLTF_PRIMARY, geometry, u64::MAX),
        ] {
            assert_eq!(
                scene_fixed_memory(primary, mesh, document)
                    .unwrap_err()
                    .kind,
                Fault::Limit
            );
        }
        assert_eq!(
            scene_fixed_memory(GLTF_PRIMARY, geometry, PROCESS - fixed).unwrap(),
            fixed
        );

        let tmp = test_dir();
        let dir = tmp.path().join("fixture");
        fixture::generate(&dir, cli::FixtureSize::Tiny).unwrap();
        let input = dir.join("scene.glb");
        let (mut local, primary) =
            LocalSource::read_primary(&input, ENCODED_INPUT, GLTF_PRIMARY).unwrap();
        let mut report = Report::create(&tmp.path().join("report.tsv")).unwrap();
        let options = scene_command(&input, &tmp.path().join("out")).options;
        let mut cooker = Cooker {
            converter: Converter::new(),
            pressure: policy::Pressure::default(),
            options,
            products: Vec::new(),
            next_variant: 1,
            retained: 0,
            paged_model: None,
            city: false,
            other_memory: 0,
            limits: Limits::default(),
        };
        let source = GltfLoader::new()
            .discover(&primary, &GltfDiscoveryLimits::default(), |_| {
                panic!("GLB resolver called")
            })
            .unwrap();
        let charge = source.document_charge_bytes().unwrap();
        assert!(charge < MIB);
        cooker
            .scene(
                &primary,
                primary.capacity() as u64,
                GLTF_DOCUMENT,
                &mut local,
                None,
                &mut report,
            )
            .unwrap();
        let fixed = scene_fixed_memory(
            primary.capacity() as u64,
            cooker.limits.max_geometry_bytes,
            GLTF_DOCUMENT,
        )
        .unwrap();
        assert_eq!(cooker.other_memory, fixed + charge);
        assert_eq!(
            cooker.work(0).unwrap(),
            (PROCESS - fixed - charge - cooker.retained).min(TRANSIENT)
        );
    }
}
