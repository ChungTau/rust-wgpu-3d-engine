use super::*;
use crate::{cli::FixtureSize, run, test_dir};
use engine_render::streaming::{
    MemorySource,
    codec::{Decode, Sampling, TextureEncoding, TextureFormat},
};
use std::{
    fs::OpenOptions,
    io::{Read, Seek, SeekFrom},
    sync::Mutex,
};

#[test]
fn concurrent_destination_is_never_replaced() {
    let dir = test_dir();
    let dest = dir.path().join("dest");
    let pending = Pending::new(&dest).unwrap();
    let scratch = pending.path().to_owned();
    fs::create_dir(&dest).unwrap();
    assert_eq!(pending.publish().unwrap_err().kind, Fault::Io);
    assert!(dest.is_dir());
    assert!(!scratch.exists());
    assert!(Pending::new(&dest).is_err());
}

fn cook(source: &Path, out: &Path) -> Outcome<()> {
    run([
        "compile".into(),
        source.as_os_str().into(),
        "--out".into(),
        out.as_os_str().into(),
        "--target".into(),
        "raw".into(),
    ])
}

fn payload(pack: &Pack, key: engine_render::streaming::Key) -> Vec<u8> {
    let entry = pack.entry(key).unwrap();
    let mut bytes = vec![0; entry.stored as usize];
    pack.read_into(key, &mut bytes).unwrap();
    bytes
}

#[test]
fn gltf_and_glb_round_trip_to_identical_geometry_bindings_and_texture_payloads() {
    let root = test_dir();
    let src = root.path().join("sources");
    crate::fixture::generate(&src, FixtureSize::Tiny).unwrap();
    let originals = fs::read_dir(&src)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect::<Vec<_>>();
    let gltf = root.path().join("gltf");
    let glb = root.path().join("glb");
    let again = root.path().join("again");
    cook(&src.join("scene.gltf"), &gltf).unwrap();
    cook(&src.join("scene.glb"), &glb).unwrap();
    cook(&src.join("scene.gltf"), &again).unwrap();
    assert_eq!(
        fs::read(gltf.join("asset.pack")).unwrap(),
        fs::read(again.join("asset.pack")).unwrap()
    );
    assert_eq!(
        fs::read(gltf.join("report.tsv")).unwrap(),
        fs::read(again.join("report.tsv")).unwrap()
    );

    let limits = Limits::default();
    let lhs = CheckedPack::open(&gltf.join("asset.pack"), limits).unwrap();
    let rhs = CheckedPack::open(&glb.join("asset.pack"), limits).unwrap();
    let verified_a = lhs.verify().unwrap();
    let verified_b = rhs.verify().unwrap();
    assert_eq!(
        (
            verified_a.pages,
            verified_a.bytes,
            verified_a.primitives,
            verified_a.variants
        ),
        (verified_b.pages, verified_b.bytes, 2, 5)
    );
    assert_ne!(lhs.manifest.key, rhs.manifest.key);
    assert_eq!(lhs.manifest.materials, rhs.manifest.materials);
    let model = |checked: &CheckedPack| {
        checked
            .manifest
            .geometry
            .unwrap()
            .read(&checked.pack, checked.manifest.key, limits)
            .unwrap()
            .to_model(&checked.manifest, limits)
            .unwrap()
    };
    assert_eq!(model(&lhs), model(&rhs));
    assert_eq!(lhs.manifest.materials.len(), 3);
    assert_eq!(lhs.manifest.materials[2].source_index, None);
    let a = lhs.manifest.materials[0].bindings;
    let b = lhs.manifest.materials[1].bindings;
    assert_ne!(a.base_color.unwrap().texture, b.base_color.unwrap().texture);
    assert_eq!(a.metallic_roughness, a.occlusion);
    assert_eq!(a.normal, b.normal);
    assert_eq!(a.emissive.unwrap().sampler.min_filter, None);
    assert_eq!(lhs.manifest.textures.len(), 5);
    assert_eq!(
        lhs.manifest.textures[b.base_color.unwrap().texture as usize].alpha_cutoff,
        Some(0.4)
    );
    for (left, right) in lhs.manifest.textures.iter().zip(&rhs.manifest.textures) {
        assert!(left.preferred.is_empty());
        let mut comparable = left.clone();
        comparable.fallback.key = right.fallback.key;
        assert_eq!(&comparable, right);
        let a = lhs.native_prefix(&left.fallback, true).unwrap().unwrap();
        let b = rhs.native_prefix(&right.fallback, true).unwrap().unwrap();
        let levels = a.metadata().levels().len();
        assert_eq!(levels, b.metadata().levels().len());
        for level in 0..levels {
            let a = a.mip_entry(level).unwrap();
            let b = b.mip_entry(level).unwrap();
            assert_eq!(payload(&lhs.pack, a.key), payload(&rhs.pack, b.key));
        }
    }
    for (path, bytes) in originals {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}

#[test]
fn inspect_without_verify_skips_payload_but_verify_checks_mip_crc() {
    let root = test_dir();
    let src = root.path().join("sources");
    let dest = root.path().join("dest");
    crate::fixture::generate(&src, FixtureSize::Tiny).unwrap();
    cook(&src.join("scene.glb"), &dest).unwrap();
    let path = dest.join("asset.pack");
    let checked = CheckedPack::open(&path, Limits::default()).unwrap();
    let offset = checked
        .pack
        .entries()
        .iter()
        .find(|entry| entry.key.kind == ktx2::KTX2_MIP_KIND)
        .unwrap()
        .offset;
    drop(checked);
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut byte = [0];
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.read_exact(&mut byte).unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.write_all(&[byte[0] ^ 0xff]).unwrap();
    file.sync_all().unwrap();

    let checked = CheckedPack::open(&path, Limits::default()).unwrap();
    let mut output = Vec::new();
    checked.print(&mut output, false).unwrap();
    assert!(String::from_utf8(output).unwrap().contains("mip=0"));
    assert_eq!(
        checked.print(io::sink(), true).unwrap_err().kind,
        Fault::Verify
    );
}

#[test]
fn embedded_data_uri_matches_external_and_malformed_source_does_not_publish() {
    let root = test_dir();
    let src = root.path().join("sources");
    crate::fixture::generate(&src, FixtureSize::Tiny).unwrap();
    let text = fs::read_to_string(src.join("scene.gltf")).unwrap();
    let image = fs::read(src.join("leaf color.png")).unwrap();
    let data = format!("data:image/png;base64,{}", base64(&image));
    let valid = text.replace("leaf%20color.png", &data);
    fs::write(src.join("inline.gltf"), valid).unwrap();
    let dest = root.path().join("dest");
    cook(&src.join("inline.gltf"), &dest).unwrap();
    let checked = CheckedPack::open(&dest.join("asset.pack"), Limits::default()).unwrap();
    assert_eq!(checked.verify().unwrap().variants, 5);
    let external = root.path().join("external");
    cook(&src.join("scene.gltf"), &external).unwrap();
    let external = CheckedPack::open(&external.join("asset.pack"), Limits::default()).unwrap();
    let inline_variant = checked.manifest.textures[0].fallback.key;
    let external_variant = external.manifest.textures[0].fallback.key;
    assert_eq!(
        payload(&checked.pack, inline_variant.mip_key(0)),
        payload(&external.pack, external_variant.mip_key(0)),
    );

    let invalid = text.replace("leaf%20color.png", "%2e%2e/leaf%20color.png");
    fs::write(src.join("bad.gltf"), invalid).unwrap();
    let absent = root.path().join("absent");
    assert_eq!(
        cook(&src.join("bad.gltf"), &absent).unwrap_err().kind,
        Fault::Source
    );
    assert!(!absent.exists());

    let invalid = text.replace("leaf%20color.png", "short.png");
    fs::write(src.join("bad.gltf"), invalid).unwrap();
    fs::write(src.join("short.png"), b"\x89PNG\r\n\x1a\n").unwrap();
    assert_eq!(
        cook(&src.join("bad.gltf"), &absent).unwrap_err().kind,
        Fault::Source
    );
    assert!(!absent.exists());
    assert!(fs::read_dir(root.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".texture-compiler-")
    }));
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let a = chunk[0];
        let b = chunk.get(1).copied().unwrap_or(0);
        let c = chunk.get(2).copied().unwrap_or(0);
        out.push(char::from(DIGITS[(a >> 2) as usize]));
        out.push(char::from(DIGITS[((a & 3) << 4 | b >> 4) as usize]));
        out.push(if chunk.len() >= 2 {
            char::from(DIGITS[((b & 15) << 2 | c >> 6) as usize])
        } else {
            '='
        });
        out.push(if chunk.len() == 3 {
            char::from(DIGITS[(c & 63) as usize])
        } else {
            '='
        });
    }
    out
}

type ReadRange = (u64, usize);

#[derive(Clone, Copy)]
enum ReadFault {
    Short,
    Version,
    Length,
}

#[derive(Default)]
struct Reads {
    ranges: Vec<ReadRange>,
    fault: Option<(ReadRange, ReadFault)>,
    version_changed: bool,
    length_changed: bool,
}

struct ProbeSource {
    data: MemorySource,
    reads: Mutex<Reads>,
}

impl ProbeSource {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            data: MemorySource::new(
                SourceId {
                    namespace: 9,
                    version: 1,
                },
                bytes.into(),
            ),
            reads: Mutex::default(),
        }
    }

    fn take_reads(&self) -> Vec<ReadRange> {
        std::mem::take(&mut self.reads.lock().unwrap().ranges)
    }
}

impl Source for ProbeSource {
    fn id(&self) -> SourceId {
        let mut id = self.data.id();
        id.version += u64::from(self.reads.lock().unwrap().version_changed);
        id
    }

    fn len(&self) -> u64 {
        self.data.len() - u64::from(self.reads.lock().unwrap().length_changed)
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let mut reads = self.reads.lock().unwrap();
        let range = (offset, dst.len());
        reads.ranges.push(range);
        if let Some((_, fault)) = reads.fault.filter(|(target, _)| *target == range) {
            match fault {
                ReadFault::Short => return Err(io::ErrorKind::UnexpectedEof.into()),
                ReadFault::Version => reads.version_changed = true,
                ReadFault::Length => reads.length_changed = true,
            }
        }
        self.data.read_exact_at(offset, dst)
    }
}

fn standalone_variant_pack(
    path: &Path,
    role: engine_render::streaming::manifest::TextureRole,
    dimensions: [u32; 2],
    alternatives: &[(TextureEncoding, TextureEncoding)],
) {
    use engine_render::streaming::manifest::{
        CookedTexture, SourcePrecision, TextureRole, Transfer,
    };

    let key = AssetKey {
        asset: 27,
        revision: 3,
    };
    let limits = Limits::default();
    let mut variants = Vec::new();
    let mut blobs = Vec::new();
    for (index, &(encoding, actual)) in alternatives.iter().enumerate() {
        let format = actual.validate_native().unwrap().format;
        let [width, height] = dimensions;
        let levels = u32::BITS - width.max(height).leading_zeros();
        let payloads = (0..levels)
            .map(|level| {
                let layout = format
                    .block_layout((width >> level).max(1), (height >> level).max(1))
                    .unwrap();
                vec![0x42; layout.bytes as usize]
            })
            .collect::<Vec<_>>();
        let payloads = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let blob = ktx2::write(format, width, height, &payloads, limits.ktx2).unwrap();
        let variant = TextureVariant {
            key: key.variant(index as u32 + 1),
            encoding,
            blob_len: blob.len() as u64,
            base_dimensions: dimensions,
            tail_base: 0,
        };
        let pages = ktx2::File::parse(&blob, limits.ktx2)
            .unwrap()
            .pack_pages(variant.key)
            .unwrap();
        variants.push(variant);
        blobs.push((blob, pages));
    }
    let manifest = AssetManifest {
        key,
        geometry: None,
        materials: Vec::new(),
        textures: vec![CookedTexture {
            name: None,
            role,
            transfer: if role == TextureRole::Height {
                Transfer::Linear
            } else {
                Transfer::Srgb
            },
            source_precision: SourcePrecision::Unorm(if role == TextureRole::Height {
                16
            } else {
                8
            }),
            source_dimensions: dimensions,
            target_dimensions: dimensions,
            has_alpha: false,
            alpha_cutoff: None,
            exact_height: role == TextureRole::Height,
            signed_hdr: false,
            environment_sh: None,
            fallback: variants.pop().unwrap(),
            preferred: variants,
        }],
    };
    let page = manifest.encode_page(limits).unwrap();
    let mut writer = PackWriter::new(pack_limits());
    page.push_to(&mut writer).unwrap();
    for (blob, pages) in &blobs {
        writer.push_blob(blob, pages).unwrap();
    }
    writer.finish(path).unwrap();
}

#[test]
fn verify_rejects_height_mip_padding_while_ordinary_inspection_skips_it() {
    use engine_render::streaming::manifest::TextureRole;

    let root = test_dir();
    let path = root.path().join("height.pack");
    let encoding = TextureEncoding::native(
        TextureFormat::Rg8Unorm,
        Decode::HeightU16Rg8,
        Sampling::TexelLoad,
    );
    standalone_variant_pack(
        &path,
        TextureRole::Height,
        [25, 15],
        &[(encoding, encoding)],
    );
    let checked = CheckedPack::open(&path, Limits::default()).unwrap();
    let v = &checked.manifest.textures[0].fallback;
    let prefix = checked.pack.entry(v.key.prefix_key()).unwrap();
    let verified = checked.verify().unwrap();
    assert_eq!(
        (verified.pages, verified.bytes, verified.variants),
        (7, 1328, 1)
    );
    let mut bytes = fs::read(&path).unwrap();
    let open_probe = |bytes| {
        let source = Arc::new(ProbeSource::new(bytes));
        let checked = CheckedPack::from_source(source.clone(), Limits::default()).unwrap();
        source.take_reads();
        (checked, source)
    };
    let prefix_read = (prefix.offset, prefix.stored as usize);
    let gaps = [(prefix.offset + 262, 2), (prefix.offset + 270, 2)];
    let (probe_checked, source) = open_probe(bytes.clone());
    probe_checked.print(io::sink(), false).unwrap();
    assert_eq!(source.take_reads(), [prefix_read]);
    probe_checked.verify().unwrap();
    let pages = probe_checked
        .pack
        .entries()
        .iter()
        .map(|entry| (entry.offset, entry.stored as usize));
    let expected = [prefix_read]
        .into_iter()
        .chain(gaps)
        .chain(pages)
        .collect::<Vec<_>>();
    assert_eq!(source.take_reads(), expected);

    for fault in [ReadFault::Short, ReadFault::Version, ReadFault::Length] {
        let (probe_checked, source) = open_probe(bytes.clone());
        source.reads.lock().unwrap().fault = Some((gaps[0], fault));
        assert_eq!(probe_checked.verify().unwrap_err().kind, Fault::Verify);
        assert_eq!(source.take_reads(), [prefix_read, gaps[0]]);
    }

    for (offset, length) in gaps {
        let start = offset as usize;
        assert_eq!(&bytes[start..start + length], &[0, 0]);
        bytes[start] = 1;
        fs::write(&path, &bytes).unwrap();
        checked.print(io::sink(), false).unwrap();
        let error = checked.print(io::sink(), true).unwrap_err();
        assert_eq!(error.kind, Fault::Verify);
        assert!(error.detail.contains("nonzero inter-mip padding"));
        bytes[start] = 0;
    }

    // File verification follows the original open handle after a path replacement.
    fs::write(&path, &bytes).unwrap();
    let manifest = checked
        .pack
        .entry(checked.manifest.key.manifest_key())
        .unwrap();
    let outer_padding = (manifest.offset + manifest.stored) as usize;
    assert!(outer_padding < prefix.offset as usize);
    bytes[outer_padding] = 1;
    fs::write(&path, &bytes).unwrap();
    checked.verify().unwrap();
    let old_path = path.with_extension("old");
    fs::rename(&path, old_path).unwrap();
    bytes[gaps[0].0 as usize] = 1;
    fs::write(&path, bytes).unwrap();
    assert!(
        CheckedPack::open(&path, Limits::default())
            .unwrap()
            .verify()
            .is_err()
    );
    checked.verify().unwrap();
}

#[test]
fn inspect_skips_all_opaque_preferred_identifiers() {
    use engine_render::streaming::manifest::TextureRole;

    let root = test_dir();
    let bc = TextureEncoding::native(
        TextureFormat::Bc7RgbaUnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    );
    let raw = TextureEncoding::native(
        TextureFormat::Rgba8UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    );
    for (name, opaque) in [
        ("version", TextureEncoding { version: 87, ..bc }),
        ("codec", TextureEncoding { codec: 87, ..bc }),
        (
            "payload",
            TextureEncoding {
                payload: 4_000_000,
                ..bc
            },
        ),
        ("decode", TextureEncoding { decode: 87, ..bc }),
        ("sampling", TextureEncoding { sampling: 87, ..bc }),
    ] {
        let path = root.path().join(name);
        standalone_variant_pack(
            &path,
            TextureRole::BaseColor,
            [8, 8],
            &[(opaque, bc), (bc, bc), (raw, raw)],
        );
        let mut bytes = fs::read(&path).unwrap();
        let source = Arc::new(ProbeSource::new(bytes.clone()));
        let checked = CheckedPack::from_source(source.clone(), Limits::default()).unwrap();
        source.take_reads();
        let texture = &checked.manifest.textures[0];
        let opaque_key = texture.preferred[0].key;
        let known = [texture.preferred[1].key, texture.fallback.key];
        let known_prefixes = known.map(|key| {
            let prefix = checked.pack.entry(key.prefix_key()).unwrap();
            (prefix.offset, prefix.stored as usize)
        });
        for verify in [false, true] {
            let mut out = Vec::new();
            checked
                .print(&mut out, verify)
                .unwrap_or_else(|err| panic!("{name}: {err:?}"));
            let output = String::from_utf8(out).unwrap();
            assert_eq!(output.matches("prefix offset=").count(), 2);
            assert!(output.contains(&format!(
                "opaque version={} codec={} payload={} decode={} sampling={}",
                opaque.version, opaque.codec, opaque.payload, opaque.decode, opaque.sampling
            )));
            let mut expected = known_prefixes.to_vec();
            if verify {
                assert!(output.contains("native_variants=2"));
                expected.extend(known_prefixes);
                expected.extend(
                    checked
                        .pack
                        .entries()
                        .iter()
                        .map(|row| (row.offset, row.stored as usize)),
                );
            }
            assert_eq!(source.take_reads(), expected);
        }
        let mip = checked.pack.entry(opaque_key.mip_key(0)).unwrap();
        bytes[mip.offset as usize] ^= 0xff;
        fs::write(&path, bytes).unwrap();
        let corrupt = CheckedPack::open(&path, Limits::default()).unwrap();
        corrupt.print(io::sink(), false).unwrap();
        assert_eq!(corrupt.verify().unwrap_err().kind, Fault::Verify);
    }
}

#[test]
fn authored_terrain_roundtrips_sharing_and_defers_content_crc_until_verify() {
    let root = test_dir();
    let source = root.path().join("source");
    crate::fixture::generate_paged(&source, FixtureSize::Tiny).unwrap();
    let originals = fs::read_dir(&source)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect::<Vec<_>>();
    let compile = |target: &Path, coarse: &str| {
        run([
            "compile".into(),
            source.join("fine.gltf").into_os_string(),
            "--out".into(),
            target.as_os_str().into(),
            "--target".into(),
            "raw".into(),
            "--geometry".into(),
            "paged".into(),
            "--coarse".into(),
            coarse.into(),
            "--splits".into(),
            "coarse.splits".into(),
            "--coarse".into(),
            "middle.gltf".into(),
            "--splits".into(),
            "middle.splits".into(),
        ])
    };
    let first = root.path().join("first");
    let second = root.path().join("second");
    compile(&first, "coarse.gltf").unwrap();
    compile(&second, "coarse.gltf").unwrap();
    let path = first.join("asset.pack");
    assert_eq!(
        fs::read(&path).unwrap(),
        fs::read(second.join("asset.pack")).unwrap()
    );
    assert_eq!(
        fs::read(first.join("report.tsv")).unwrap(),
        fs::read(second.join("report.tsv")).unwrap()
    );
    for (path, bytes) in originals {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    let denied = root.path().join("denied");
    let absolute_path = source.join("coarse.gltf");
    assert_eq!(
        compile(&denied, absolute_path.to_str().unwrap())
            .unwrap_err()
            .kind,
        Fault::Source
    );
    assert!(!denied.exists());
    let checked = CheckedPack::open(&path, Limits::default()).unwrap();
    let index = checked.geometry.as_ref().unwrap();
    assert_eq!(index.levels(), 3);
    assert_eq!(index.meshes().len(), 2);
    assert_eq!(
        index
            .primitives()
            .iter()
            .map(|p| p.mesh)
            .collect::<Vec<_>>(),
        [0, 1, 0, 1]
    );
    assert_eq!(
        index
            .primitives()
            .iter()
            .map(|p| p.material)
            .collect::<Vec<_>>(),
        [Some(0), Some(1), Some(0), Some(1)]
    );
    assert!(
        index
            .nodes()
            .iter()
            .any(|node| node.children.len() >= 2 && node.error > 0.0)
    );
    assert_eq!(checked.verify().unwrap().primitives, 4);
    let page = index.pages().last().unwrap();
    let offset = checked.pack.entry(page.key.key).unwrap().offset;
    drop(checked);
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut byte = [0];
    file.read_exact(&mut byte).unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.write_all(&[byte[0] ^ 0x80]).unwrap();
    let checked = CheckedPack::open(&path, Limits::default()).unwrap();
    checked.print(Vec::new(), false).unwrap();
    assert_eq!(checked.verify().unwrap_err().kind, Fault::Verify);
}

#[test]
fn paged_inspection_reads_exactly_pack_metadata_and_native_prefixes() {
    let root = test_dir();
    let source = root.path().join("source");
    crate::fixture::generate_paged(&source, FixtureSize::Tiny).unwrap();
    let target = root.path().join("cooked");
    run([
        "compile".into(),
        source.join("middle.gltf").into_os_string(),
        "--target".into(),
        "raw".into(),
        "--geometry".into(),
        "paged".into(),
        "--coarse".into(),
        "coarse.gltf".into(),
        "--splits".into(),
        "coarse.splits".into(),
        "--out".into(),
        target.as_os_str().into(),
    ])
    .unwrap();

    let bytes = fs::read(target.join("asset.pack")).unwrap();
    let source = Arc::new(ProbeSource::new(bytes));
    let checked = CheckedPack::from_source(source.clone(), Limits::default()).unwrap();
    let entries = checked.pack.entries();
    let first_entry = entries.iter().map(|entry| entry.offset).min().unwrap();
    let range = |key| {
        let entry = checked.pack.entry(key).unwrap();
        (entry.offset, entry.stored as usize)
    };
    let index = checked
        .manifest
        .geometry
        .unwrap()
        .page_key(checked.manifest.key);
    let manifest = checked.manifest.key.manifest_key();
    let opened = source.take_reads();
    // Pack framing uses two reads into the pre-payload range. Typed preflight
    // then reads exactly the manifest and the independent geometry index.
    assert!(
        opened[..2]
            .iter()
            .all(|&(offset, size)| offset + size as u64 <= first_entry)
    );
    assert_eq!(opened[2..], [range(manifest), range(index)]);

    checked.print(io::sink(), false).unwrap();
    let prefixes = checked
        .manifest
        .textures
        .iter()
        .flat_map(|texture| {
            texture
                .candidates()
                .map(|variant| range(variant.key.prefix_key()))
        })
        .collect::<Vec<_>>();
    assert_eq!(source.take_reads(), prefixes);

    checked.print(io::sink(), true).unwrap();
    let verified = source.take_reads();
    for part in checked.geometry.as_ref().unwrap().pages() {
        assert!(verified.contains(&range(part.key.key)));
    }
}

#[test]
fn authored_geometry_rejects_lod_differences_before_publication() {
    let root = test_dir();
    let source = root.path().join("source");
    crate::fixture::generate_paged(&source, FixtureSize::Tiny).unwrap();
    let coarse = source.join("coarse.gltf");
    let original = fs::read_to_string(&coarse).unwrap();
    let target = root.path().join("cooked");
    let compile = || {
        run([
            "compile".into(),
            source.join("middle.gltf").into_os_string(),
            "--target".into(),
            "raw".into(),
            "--geometry".into(),
            "paged".into(),
            "--coarse".into(),
            "coarse.gltf".into(),
            "--splits".into(),
            "coarse.splits".into(),
            "--out".into(),
            target.as_os_str().into(),
        ])
    };
    for (before, replacement, expected) in [
        (
            r#""alphaCutoff":0.4"#,
            r#""alphaCutoff":0.5"#,
            "changes material",
        ),
        (
            r#""translation":[0,-48,0]"#,
            r#""translation":[1,-48,0]"#,
            "placement",
        ),
        (
            r#""material":0}"#,
            r#""material":0,"mode":6}"#,
            "triangle lists",
        ),
    ] {
        let changed = original.replace(before, replacement);
        assert_ne!(changed, original);
        fs::write(&coarse, changed).unwrap();
        let error = compile().unwrap_err();
        assert_eq!(error.kind, Fault::Source);
        assert!(error.detail.contains(expected), "{}", error.detail);
        assert!(!target.exists());
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    }

    // Legacy compilation still accepts a topology that its glTF importer explicitly converts.
    cook(&coarse, &target).unwrap();
}
