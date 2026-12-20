use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use engine_render::streaming::{
    FileSource, Pack, PackError, PackLimits, PackWriter, PageSpec, Source, SourceId,
    codec::EncodingError,
    geometry::{CompiledGeometry, GeometryIndex, INDEX_PAYLOAD},
    ktx2::{self, PackedTexture},
    manifest::{AssetKey, AssetManifest, Geometry, Limits, MANIFEST_KIND, TextureVariant},
};

use crate::{
    contract::{Audit, Fault, Outcome},
    fail,
    local_source::parent,
    report::Report,
    reserve,
};

pub(crate) struct Pending {
    path: PathBuf,
    destination: PathBuf,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    parent: File,
    directory: File,
    published: bool,
}

impl Pending {
    pub fn new(path: &Path) -> Outcome<Self> {
        let destination = path
            .file_name()
            .ok_or_else(|| fail(Fault::Usage, "expected an output directory name"))?;
        let parent_path = parent(path);
        let directory = fs::canonicalize(parent_path).map_err(|err| fail(Fault::Io, err))?;
        let destination = directory.join(destination);
        match fs::symlink_metadata(&destination) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(fail(Fault::Io, err)),
            Ok(_) => return Err(fail(Fault::Io, "output directory already exists")),
        }
        Self::new_directory(directory, destination)
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn new_directory(directory: PathBuf, destination: PathBuf) -> Outcome<Self> {
        use std::{
            os::unix::fs::DirBuilderExt,
            sync::atomic::{AtomicU64, Ordering},
            time::{SystemTime, UNIX_EPOCH},
        };

        let parent =
            crate::local_source::open_directory(&directory).map_err(|err| fail(Fault::Io, err))?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let instant = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| fail(Fault::Io, err))?;
        for _ in 0..16 {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = directory.join(format!(
                ".texture-compiler-{}-{:x}-{index:x}",
                std::process::id(),
                instant.as_nanos()
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(fail(Fault::Io, err)),
                Ok(()) => {}
            }
            let staged =
                crate::local_source::open_directory(&path).map_err(|err| fail(Fault::Io, err))?;
            return Ok(Self {
                path,
                destination,
                parent,
                directory: staged,
                published: false,
            });
        }
        Err(fail(Fault::Io, "could not create private output directory"))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn new_directory(_: PathBuf, _: PathBuf) -> Outcome<Self> {
        Err(fail(
            Fault::Io,
            "exclusive directory publication is unavailable on this host",
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn owns_path(&self) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;

            let Ok(named) = fs::symlink_metadata(&self.path) else {
                return false;
            };
            let Ok(open) = self.directory.metadata() else {
                return false;
            };
            named.is_dir() && named.dev() == open.dev() && named.ino() == open.ino()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn publish(mut self) -> Outcome<()> {
        self.directory
            .sync_all()
            .map_err(|err| fail(Fault::Io, err))?;
        if !self.owns_path() {
            return Err(fail(Fault::Io, "private output directory was replaced"));
        }
        self.rename().map_err(|err| {
            fail(
                Fault::Io,
                format!("could not publish {}: {err}", self.destination.display()),
            )
        })?;
        self.published = true;
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn rename(&self) -> io::Result<()> {
        use std::{
            ffi::CString,
            os::{fd::AsRawFd, unix::ffi::OsStrExt},
        };

        let from = CString::new(self.path.file_name().unwrap().as_bytes())?;
        let to = CString::new(self.destination.file_name().unwrap().as_bytes())?;
        let fd = self.parent.as_raw_fd();
        // The open parent descriptor and both NUL-terminated child names stay live
        // during the atomic rename. The exclusive flag forbids replacing any target.
        #[cfg(target_os = "macos")]
        let status =
            unsafe { libc::renameatx_np(fd, from.as_ptr(), fd, to.as_ptr(), libc::RENAME_EXCL) };
        #[cfg(target_os = "linux")]
        let status = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                fd,
                from.as_ptr(),
                fd,
                to.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn rename(&self) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.published && self.owns_path() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub(crate) type Blobs = Vec<(Vec<u8>, Vec<PageSpec<'static>>)>;

pub(crate) fn prepare_blob(
    variant: &TextureVariant,
    blob: Vec<u8>,
    limits: ktx2::Limits,
) -> Outcome<(Vec<u8>, Vec<PageSpec<'static>>)> {
    let parsed = ktx2::File::parse(&blob, limits).map_err(|err| fail(Fault::Verify, err))?;
    let metadata = parsed.metadata();
    let format = variant
        .encoding
        .validate_native()
        .map_err(|err| fail(Fault::Verify, err))?
        .format;
    let size = (variant.base_dimensions[0], variant.base_dimensions[1]);
    if metadata.format() != format
        || metadata.dimensions() != size
        || metadata.blob_len() != variant.blob_len
    {
        return Err(fail(
            Fault::Verify,
            "cooked variant disagrees with its KTX2 blob",
        ));
    }
    let pages = parsed
        .pack_pages(variant.key)
        .map_err(|err| fail(Fault::Verify, err))?;
    Ok((blob, pages))
}

pub(crate) fn pack_limits() -> PackLimits {
    PackLimits {
        max_decoded_bytes: (512 + 64 + 8) << 20,
        ..PackLimits::default()
    }
}

pub(crate) enum PackGeometry {
    Legacy(Geometry),
    Paged {
        compiled: CompiledGeometry,
        source: crate::compile::PagedSource,
    },
}

pub(crate) fn write_pack(
    pending: &Pending,
    manifest: &mut AssetManifest,
    geometry: Option<PackGeometry>,
    blobs: Blobs,
    limits: Limits,
    report: &mut Report,
) -> Outcome<()> {
    let (legacy, paged) = match geometry {
        Some(PackGeometry::Legacy(geometry)) => {
            let page = geometry
                .encode_page(manifest.key, limits)
                .map_err(|err| fail(Fault::Verify, err))?;
            (Some(page), None)
        }
        Some(PackGeometry::Paged { compiled, source }) => (None, Some((compiled, source))),
        None => (None, None),
    };
    manifest.geometry = legacy
        .as_ref()
        .map(|(reference, _)| *reference)
        .or_else(|| paged.as_ref().map(|(compiled, _)| compiled.reference()));
    let manifest_page = manifest
        .encode_page(limits)
        .map_err(|err| fail(Fault::Verify, err))?;
    let mut writer = PackWriter::new(pack_limits());
    manifest_page
        .push_to(&mut writer)
        .map_err(|err| fail(Fault::Verify, err))?;
    if let Some((_, page)) = &legacy {
        page.push_to(&mut writer)
            .map_err(|err| fail(Fault::Verify, err))?;
    }
    if let Some((compiled, _)) = &paged {
        compiled
            .append_to(&mut writer)
            .map_err(|err| fail(Fault::Verify, err))?;
    }
    for (bytes, pages) in &blobs {
        writer
            .push_blob(bytes, pages)
            .map_err(|err| fail(Fault::Verify, err))?;
    }
    let path = pending.path().join("asset.pack");
    writer.finish(&path).map_err(|err| fail(Fault::Io, err))?;
    drop((blobs, legacy, manifest_page));
    let paged_model = paged.map(|(_, model)| model);

    let checked = CheckedPack::open(&path, limits)?;
    if checked.manifest != *manifest {
        return Err(fail(
            Fault::Verify,
            "manifest content changed during pack round trip",
        ));
    }
    let stats = checked.verify_with_source(paged_model.as_ref())?;
    if let Some(fields) = checked.paged_amounts() {
        report.record(
            "geometry_paged",
            &fields
                .each_ref()
                .map(|(name, value)| (*name, value.as_str())),
        )?;
    }
    for entry in checked.pack.entries() {
        report.record(
            "page",
            &[
                ("kind", &entry.key.kind.to_string()),
                ("variant", &entry.key.variant.to_string()),
                ("part", &entry.key.part.to_string()),
                ("offset", &entry.offset.to_string()),
                ("bytes", &entry.stored.to_string()),
            ],
        )?;
    }
    report.record(
        "verified",
        &[
            ("pages", &stats.pages.to_string()),
            ("page_bytes", &stats.bytes.to_string()),
            ("primitives", &stats.primitives.to_string()),
            ("variants", &stats.variants.to_string()),
        ],
    )
}

pub(crate) struct CheckedPack {
    pack: Pack,
    source: Arc<dyn Source>,
    source_len: u64,
    pub manifest: AssetManifest,
    limits: Limits,
    geometry: Option<GeometryIndex>,
}

#[derive(Debug)]
pub(crate) struct Verified {
    pages: usize,
    bytes: u64,
    primitives: usize,
    variants: usize,
}

impl CheckedPack {
    pub fn open(path: &Path, limits: Limits) -> Outcome<Self> {
        let id = SourceId {
            namespace: 1,
            version: 1,
        };
        let file = open_pack_source(id, path)?;
        Self::from_source(Arc::new(file), limits)
    }

    fn from_source(source: Arc<dyn Source>, limits: Limits) -> Outcome<Self> {
        let source_len = source.len();
        let pack =
            Pack::open(source.clone(), pack_limits()).map_err(|err| fail(Fault::Verify, err))?;
        let mut manifests = pack
            .entries()
            .iter()
            .filter(|entry| entry.key.kind == MANIFEST_KIND);
        let row = manifests
            .next()
            .ok_or_else(|| fail(Fault::Verify, "asset pack has no manifest"))?;
        let key = AssetKey {
            asset: row.key.asset,
            revision: row.key.revision,
        };
        if row.key != key.manifest_key() || manifests.next().is_some() {
            return Err(fail(
                Fault::Verify,
                "asset pack must have exactly one canonical manifest",
            ));
        }
        let manifest =
            AssetManifest::read(&pack, key, limits).map_err(|err| fail(Fault::Verify, err))?;
        manifest
            .preflight(limits, |key| pack.entry(key).copied())
            .map_err(|err| fail(Fault::Verify, err))?;
        let geometry = manifest
            .geometry
            .filter(|reference| {
                pack.entry(reference.page_key(key))
                    .is_some_and(|entry| entry.payload == INDEX_PAYLOAD)
            })
            .map(|reference| {
                GeometryIndex::read(
                    &pack,
                    key,
                    reference,
                    crate::compile::geometry_limits(limits),
                )
            })
            .transpose()
            .map_err(|err| fail(Fault::Verify, err))?;
        if geometry.as_ref().is_some_and(|index| {
            index.primitives().iter().any(|placement| {
                placement
                    .material
                    .is_some_and(|id| id as usize >= manifest.materials.len())
            })
        }) {
            return Err(fail(
                Fault::Verify,
                "paged geometry placement references a missing material",
            ));
        }
        let checked = Self {
            pack,
            source,
            source_len,
            manifest,
            limits,
            geometry,
        };
        checked.check_source()?;
        Ok(checked)
    }

    fn native_prefix(
        &self,
        variant: &TextureVariant,
        fallback: bool,
    ) -> Outcome<Option<PackedTexture>> {
        match variant.encoding.validate_native() {
            Ok(_) => {}
            Err(
                EncodingError::Version(_)
                | EncodingError::Codec(_)
                | EncodingError::Payload(_)
                | EncodingError::Decode(_)
                | EncodingError::Sampling(_),
            ) if !fallback => return Ok(None),
            Err(err) => return Err(fail(Fault::Verify, err)),
        }
        let packed = PackedTexture::open(
            &self.pack,
            variant.key,
            variant.encoding,
            variant.blob_len,
            self.limits.ktx2,
        )
        .map_err(|err| fail(Fault::Verify, err))?;
        variant
            .check_packed(&packed)
            .map_err(|err| fail(Fault::Verify, err))?;
        Ok(Some(packed))
    }

    fn check_source(&self) -> Outcome<()> {
        if self.source.id() != self.pack.source_id() || self.source.len() != self.source_len {
            return Err(fail(Fault::Verify, PackError::SourceChanged));
        }
        Ok(())
    }

    fn verify_mip_padding(&self, variant: &TextureVariant, packed: &PackedTexture) -> Outcome<()> {
        let prefix_key = variant.key.prefix_key();
        let prefix = self
            .pack
            .entry(prefix_key)
            .ok_or_else(|| fail(Fault::Verify, ktx2::Error::Directory(prefix_key)))?;
        let metadata = packed.metadata();
        let blob_len = metadata.blob_len();
        let invalid_range = || {
            fail(
                Fault::Verify,
                ktx2::Error::Invalid("inter-mip padding range"),
            )
        };
        prefix
            .offset
            .checked_add(blob_len)
            .filter(|&end| end <= self.source_len)
            .ok_or_else(invalid_range)?;

        // The parser authenticated the prefix and checked alignment. Inter-mip
        // gaps are outside indexed pages, so read only those gaps in file order.
        let mut scratch = [0; 16];
        let mut end = metadata.prefix_len();
        let block_bytes = u64::from(metadata.format().block_bytes());
        let alignment = block_bytes * (4 >> block_bytes.trailing_zeros().min(2));
        for level in metadata.levels().iter().rev() {
            let gap = level
                .offset
                .checked_sub(end)
                .filter(|&len| len < alignment && len <= scratch.len() as u64)
                .ok_or_else(invalid_range)?;
            let next_end = level
                .offset
                .checked_add(level.layout.bytes)
                .filter(|&next_end| next_end <= blob_len)
                .ok_or_else(invalid_range)?;
            if gap != 0 {
                let offset = prefix.offset.checked_add(end).ok_or_else(invalid_range)?;
                let bytes = &mut scratch[..gap as usize];
                self.check_source()?;
                let read = self.source.read_exact_at(offset, bytes);
                self.check_source()?;
                read.map_err(|err| fail(Fault::Verify, PackError::from(err)))?;
                if bytes.iter().any(|&byte| byte != 0) {
                    return Err(fail(
                        Fault::Verify,
                        ktx2::Error::Invalid("nonzero inter-mip padding"),
                    ));
                }
            }
            end = next_end;
        }
        if end != blob_len {
            return Err(invalid_range());
        }
        Ok(())
    }

    pub fn verify(&self) -> Outcome<Verified> {
        self.verify_with_source(None)
    }

    fn verify_with_source(
        &self,
        source: Option<&crate::compile::PagedSource>,
    ) -> Outcome<Verified> {
        if source.is_some() && self.geometry.is_none() {
            return Err(fail(
                Fault::Verify,
                "published geometry is missing its paged index",
            ));
        }
        let primitives = if let Some(index) = &self.geometry {
            if let Some(source) = source {
                index.verify_against(
                    &self.pack,
                    &source.model,
                    &source.levels()?,
                    crate::compile::geometry_limits(self.limits),
                )
            } else {
                index.verify(&self.pack)
            }
            .map_err(|err| fail(Fault::Verify, err))?;
            index.primitives().len()
        } else if let Some(reference) = self.manifest.geometry {
            let geometry = reference
                .read(&self.pack, self.manifest.key, self.limits)
                .map_err(|err| fail(Fault::Verify, err))?;
            let model = geometry
                .to_model(&self.manifest, self.limits)
                .map_err(|err| fail(Fault::Verify, err))?;
            model.primitives.len()
        } else {
            0
        };
        let mut variants = 0;
        for texture in &self.manifest.textures {
            for variant in texture.candidates() {
                if let Some(packed) =
                    self.native_prefix(variant, variant.key == texture.fallback.key)?
                {
                    self.verify_mip_padding(variant, &packed)?;
                    variants += 1;
                }
            }
        }
        let pages = self.pack.entries();
        let length = pages.iter().map(|page| page.stored).max().unwrap_or(0);
        let length = usize::try_from(length).map_err(|err| fail(Fault::Limit, err))?;
        let mut buffer = reserve(length)?;
        let mut bytes = 0_u64;
        for page in pages {
            let count = usize::try_from(page.stored).map_err(|err| fail(Fault::Limit, err))?;
            buffer.resize(count, 0);
            self.pack
                .read_into(page.key, &mut buffer)
                .map_err(|err| fail(Fault::Verify, err))?;
            bytes = bytes
                .checked_add(page.stored)
                .ok_or_else(|| fail(Fault::Limit, "verified byte count overflow"))?;
        }
        Ok(Verified {
            pages: pages.len(),
            bytes,
            primitives,
            variants,
        })
    }

    fn paged_amounts(&self) -> Option<[(&'static str, String); 13]> {
        let index = self.geometry.as_ref()?;
        let index_bytes = self.manifest.geometry?.bytes;
        let (stored, upload, remap) =
            index
                .pages()
                .iter()
                .fold((0, 0, 0), |(stored, upload, remap), page| {
                    // The typed index checked each part's node, mesh, stride and lengths.
                    let mesh = index.nodes()[page.node as usize].mesh;
                    let stride = u64::from(index.meshes()[mesh as usize].info.layout.stride);
                    let indices = u64::from(page.index_count);
                    let vertices = page.vertex_bytes / stride;
                    (
                        stored + page.stored,
                        upload + page.vertex_bytes + indices * 4,
                        remap + (vertices + indices / 3) * 4,
                    )
                });
        let compressed_texture_bytes = self
            .manifest
            .textures
            .iter()
            .flat_map(|texture| texture.candidates())
            .filter(|variant| {
                variant
                    .encoding
                    .validate_native()
                    .is_ok_and(|codec| codec.format.is_compressed())
            })
            .map(|variant| variant.blob_len)
            .sum::<u64>();
        Some([
            ("levels", index.levels().to_string()),
            ("meshes", index.meshes().len().to_string()),
            ("placements", index.primitives().len().to_string()),
            ("nodes", index.nodes().len().to_string()),
            ("parts", index.pages().len().to_string()),
            ("pack_bytes", self.source_len.to_string()),
            ("geometry_disk_bytes", (index_bytes + stored).to_string()),
            ("index_bytes", index_bytes.to_string()),
            ("content_bytes", stored.to_string()),
            ("upload_bytes", upload.to_string()),
            ("source_remap_bytes", remap.to_string()),
            ("page_metadata_bytes", (stored - upload - remap).to_string()),
            (
                "compressed_texture_ktx2_bytes",
                compressed_texture_bytes.to_string(),
            ),
        ])
    }

    pub fn print(&self, mut out: impl Write, verify: bool) -> Outcome<()> {
        let key = self.manifest.key;
        output(writeln!(
            out,
            "asset={:016x} revision={:016x} materials={} textures={} geometry={} pages={}",
            key.asset,
            key.revision,
            self.manifest.materials.len(),
            self.manifest.textures.len(),
            self.manifest.geometry.is_some(),
            self.pack.entries().len()
        ))?;
        if let Some(geometry) = self.manifest.geometry {
            let entry = self
                .pack
                .entry(geometry.page_key(key))
                .ok_or_else(|| fail(Fault::Verify, "missing geometry page"))?;
            output(writeln!(
                out,
                "geometry offset={} bytes={}",
                entry.offset, entry.stored
            ))?;
        }
        if let Some(fields) = self.paged_amounts() {
            output(write!(out, "geometry_format=paged"))?;
            for (name, value) in fields {
                output(write!(out, " {name}={value}"))?;
            }
            output(writeln!(out))?;
        }
        for (index, texture) in self.manifest.textures.iter().enumerate() {
            output(writeln!(
                out,
                "texture={index} role={:?} source={:?} target={:?} transfer={:?} precision={:?}",
                texture.role,
                texture.source_dimensions,
                texture.target_dimensions,
                texture.transfer,
                texture.source_precision
            ))?;
            for variant in texture.candidates() {
                let fallback = variant.key == texture.fallback.key;
                let Some(packed) = self.native_prefix(variant, fallback)? else {
                    let encoding = variant.encoding;
                    output(writeln!(
                        out,
                        "  variant={} fallback={} opaque version={} codec={} payload={} decode={} sampling={} base={:?} tail={} blob_bytes={}",
                        variant.key.variant,
                        fallback,
                        encoding.version,
                        encoding.codec,
                        encoding.payload,
                        encoding.decode,
                        encoding.sampling,
                        variant.base_dimensions,
                        variant.tail_base,
                        variant.blob_len
                    ))?;
                    continue;
                };
                output(writeln!(
                    out,
                    "  variant={} fallback={} codec={} vk={} base={:?} tail={} blob_bytes={}",
                    variant.key.variant,
                    fallback,
                    variant.encoding.codec,
                    variant.encoding.payload,
                    variant.base_dimensions,
                    variant.tail_base,
                    variant.blob_len
                ))?;
                let prefix = self
                    .pack
                    .entry(variant.key.prefix_key())
                    .ok_or_else(|| fail(Fault::Verify, "missing prefix"))?;
                output(writeln!(
                    out,
                    "    prefix offset={} bytes={}",
                    prefix.offset, prefix.stored
                ))?;
                for (index, level) in packed.metadata().levels().iter().enumerate() {
                    let page = packed
                        .mip_entry(index)
                        .ok_or_else(|| fail(Fault::Verify, "missing mip"))?;
                    output(writeln!(
                        out,
                        "    mip={} size={}x{} offset={} bytes={}",
                        index, level.layout.width, level.layout.height, page.offset, page.stored
                    ))?;
                }
            }
        }
        if verify {
            let stats = self.verify()?;
            output(writeln!(
                out,
                "verified pages={} page_bytes={} primitives={} native_variants={}",
                stats.pages, stats.bytes, stats.primitives, stats.variants
            ))?;
        }
        output(out.flush())
    }
}

fn output(result: io::Result<()>) -> Outcome<()> {
    result.map_err(|err| fail(Fault::Io, err))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn open_pack_source(id: SourceId, path: &Path) -> Outcome<FileSource> {
    use std::{
        fs::OpenOptions,
        os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    };

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|err| fail(Fault::Io, err))?;
    if !file
        .metadata()
        .map_err(|err| fail(Fault::Io, err))?
        .is_file()
    {
        return Err(fail(Fault::Io, "asset pack must be a regular file"));
    }
    #[cfg(target_os = "macos")]
    let descriptor = format!("/dev/fd/{}", file.as_raw_fd());
    #[cfg(target_os = "linux")]
    let descriptor = format!("/proc/self/fd/{}", file.as_raw_fd());
    FileSource::open(id, descriptor).map_err(|err| fail(Fault::Io, err))
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn open_pack_source(_: SourceId, _: &Path) -> Outcome<FileSource> {
    Err(fail(
        Fault::Io,
        "safe file-handle admission is unavailable on this host",
    ))
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests;
