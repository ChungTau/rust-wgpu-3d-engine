use std::mem::size_of;
use std::sync::Arc;

use engine_core::glam::Vec2;
use engine_core::{Color, ImageData, MaterialDesc, PixelFormat, primitives};

use crate::streaming::manifest::{
    self, MagFilter, MinFilter, Sampler, TextureBinding, TextureRole, WrapMode,
};
use crate::streaming::texture::{
    AssetCharge, CookedAsset, CookedError, CookedInstall, CookedInstance, placeholder_format,
};
use crate::streaming::{StreamError, session::SessionError};
use crate::texture::{TextureLevels, TextureOptions};
use crate::uniforms::{PbrParams, StandardParams};
use crate::{Material, MaterialHandle, MeshHandle, NodeHandle, SceneError, Scoped, TextureHandle};

use super::{MaterialEntry, MeshEntry, Node, ResourceRetention, Scene, TextureEntry};

pub(crate) type CookedCharge = AssetCharge;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CookedBinding {
    pub(crate) texture: Scoped<TextureHandle>,
    pub(crate) tex_coord: u32,
    pub(crate) sampler: Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CookedMaterialKind {
    Pbr([Option<CookedBinding>; 5]),
    Preview(CookedBinding),
}

#[derive(Debug)]
pub(crate) struct CookedMaterialBinding {
    pub(crate) revision: u64,
    pub(crate) kind: CookedMaterialKind,
}

pub(crate) struct CookedTextureBinding<'a> {
    pub(crate) asset: &'a CookedAsset,
    pub(crate) index: u32,
    pub(crate) revision: u64,
}

#[derive(Clone, Copy)]
struct Owned<H> {
    handle: H,
    revision: u64,
}

struct OwnedMaterial {
    handle: MaterialHandle,
    binding: CookedMaterialBinding,
}

struct Preview {
    node: Option<NodeHandle>,
    material: Option<OwnedMaterial>,
    mesh: Option<Owned<MeshHandle>>,
    mesh_charge: Option<Arc<CookedCharge>>,
    _charge: CookedCharge,
}

impl Preview {
    fn is_empty(&self) -> bool {
        self.node.is_none() && self.material.is_none() && self.mesh.is_none()
    }
}

#[derive(Default)]
struct OwnedResources {
    textures: Vec<Option<Owned<TextureHandle>>>,
    materials: Vec<Option<OwnedMaterial>>,
    meshes: Vec<Option<Owned<MeshHandle>>>,
    nodes: Vec<Option<NodeHandle>>,
}

impl OwnedResources {
    fn new(
        textures: usize,
        materials: usize,
        meshes: usize,
        nodes: usize,
    ) -> Result<Self, CookedError> {
        Ok(Self {
            textures: reserved(textures)?,
            materials: reserved(materials)?,
            meshes: reserved(meshes)?,
            nodes: reserved(nodes)?,
        })
    }
}

#[derive(Clone, Copy)]
enum Member {
    Original(usize),
    Preview(usize),
}

struct HandleIndex<H>(Vec<(H, Member)>);

impl<H: Copy + Ord> HandleIndex<H> {
    fn new(capacity: usize) -> Result<Self, CookedError> {
        Ok(Self(reserved(capacity)?))
    }

    fn find(&self, handle: H) -> Option<Member> {
        self.0
            .binary_search_by_key(&handle, |&(key, _)| key)
            .ok()
            .map(|index| self.0[index].1)
    }

    fn remove(&mut self, handle: H) -> Option<Member> {
        self.0
            .binary_search_by_key(&handle, |&(key, _)| key)
            .ok()
            .map(|index| self.0.remove(index).1)
    }

    fn insert(&mut self, handle: H, member: Member) {
        let index = self.0.partition_point(|&(key, _)| key < handle);
        self.0.insert(index, (handle, member));
    }

    fn fill<T>(&mut self, owned: &[Option<T>], handle: impl Fn(&T) -> H) {
        self.0.extend(
            owned.iter().enumerate().filter_map(|(index, item)| {
                Some((handle(item.as_ref()?), Member::Original(index)))
            }),
        );
        self.0.sort_unstable_by_key(|&(key, _)| key);
    }
}

struct Lookup {
    textures: HandleIndex<TextureHandle>,
    materials: HandleIndex<MaterialHandle>,
    meshes: HandleIndex<MeshHandle>,
    nodes: HandleIndex<NodeHandle>,
}

impl Lookup {
    fn new(
        textures: usize,
        materials: usize,
        meshes: usize,
        nodes: usize,
    ) -> Result<Self, CookedError> {
        Ok(Self {
            textures: HandleIndex::new(textures)?,
            materials: HandleIndex::new(materials + textures)?,
            meshes: HandleIndex::new(meshes + textures)?,
            nodes: HandleIndex::new(nodes + textures)?,
        })
    }

    fn fill(&mut self, owned: &OwnedResources) {
        self.textures.fill(&owned.textures, |entry| entry.handle);
        self.materials.fill(&owned.materials, |entry| entry.handle);
        self.meshes.fill(&owned.meshes, |entry| entry.handle);
        self.nodes.fill(&owned.nodes, |node| *node);
    }
}

struct SceneInstall {
    instance: CookedInstance,
    asset: CookedAsset,
    owned: OwnedResources,
    previews: Vec<Option<Preview>>,
    lookup: Lookup,
    live: usize,
    _charge: CookedCharge,
}

#[derive(Clone, Copy)]
enum Removed {
    Texture(TextureHandle),
    Material(MaterialHandle),
    Mesh(MeshHandle),
    Node(NodeHandle),
}

impl SceneInstall {
    fn forget(&mut self, removed: Removed) -> Option<()> {
        let member = match removed {
            Removed::Texture(handle) => self.lookup.textures.remove(handle)?,
            Removed::Material(handle) => self.lookup.materials.remove(handle)?,
            Removed::Mesh(handle) => self.lookup.meshes.remove(handle)?,
            Removed::Node(handle) => self.lookup.nodes.remove(handle)?,
        };
        match member {
            Member::Original(index) => match removed {
                Removed::Texture(_) => self.owned.textures[index] = None,
                Removed::Material(_) => self.owned.materials[index] = None,
                Removed::Mesh(_) => self.owned.meshes[index] = None,
                Removed::Node(_) => self.owned.nodes[index] = None,
            },
            Member::Preview(index) => {
                let slot = &mut self.previews[index];
                if let Some(preview) = slot {
                    match removed {
                        Removed::Texture(_) => {}
                        Removed::Material(_) => preview.material = None,
                        Removed::Mesh(_) => {
                            preview.mesh = None;
                            preview.mesh_charge = None;
                        }
                        Removed::Node(_) => preview.node = None,
                    }
                    if preview.is_empty() {
                        *slot = None;
                    }
                }
            }
        }
        self.live -= 1;
        Some(())
    }
}

pub(crate) struct CookedLedger {
    installs: Vec<SceneInstall>,
}

impl CookedLedger {
    pub(crate) fn mesh_charge(&self, handle: MeshHandle) -> Option<Arc<CookedCharge>> {
        self.installs
            .iter()
            .find_map(|install| match install.lookup.meshes.find(handle)? {
                Member::Original(_) => install.asset.geometry_charge().cloned(),
                Member::Preview(index) => install.previews[index].as_ref()?.mesh_charge.clone(),
            })
    }
}

impl Scene {
    /// Installs the validated asset's CPU scene and logical texture placeholders.
    /// Pack payloads remain separate from ordinary Scene images.
    pub fn add_cooked(&mut self, asset: &CookedAsset) -> Result<CookedInstance, CookedError> {
        if self.retention() != ResourceRetention::KeepCpuCopies {
            return Err(CookedError::StaleTarget);
        }
        let max_assets = asset.limits().max_assets as usize;
        if self
            .cooked
            .as_ref()
            .is_some_and(|ledger| ledger.installs.len() >= max_assets)
        {
            return Err(SessionError::Capacity.into());
        }

        let manifest = asset.manifest();
        let meshes = cooked_mesh_count(asset);
        let primitives = asset.primitives();
        let nodes = primitives.len();
        let textures = manifest.textures.len();
        let materials = manifest.materials.len();
        let needs_default = primitives
            .iter()
            .any(|primitive| primitive.material.is_none());
        let all_materials = materials + usize::from(needs_default);

        // Account the cold metadata, temporary install lists and produced CPU
        // resources before allocating or mutating Scene arenas. The ordinary GPU
        // mirror allocation is accounted separately by the host.
        let rows = [
            (
                textures,
                size_of::<(
                    Option<Owned<TextureHandle>>,
                    Option<Preview>,
                    TextureEntry,
                    TextureLevels,
                    ImageData,
                    Scoped<TextureHandle>,
                    (TextureHandle, Member),
                    (MaterialHandle, Member),
                    (MeshHandle, Member),
                    (NodeHandle, Member),
                )>() + 64,
            ),
            (
                all_materials,
                size_of::<(
                    Option<OwnedMaterial>,
                    MaterialEntry,
                    PbrParams,
                    Scoped<MaterialHandle>,
                    (MaterialHandle, Member),
                )>() + 32,
            ),
            (
                meshes,
                size_of::<(
                    Option<Owned<MeshHandle>>,
                    MeshEntry,
                    Scoped<MeshHandle>,
                    [engine_core::VertexAttribute; 8],
                    (MeshHandle, Member),
                )>() + 32,
            ),
            (
                nodes,
                size_of::<(
                    Option<NodeHandle>,
                    Node,
                    Scoped<NodeHandle>,
                    (NodeHandle, Member),
                )>() + 32,
            ),
        ];
        let scene_bytes = rows.into_iter().try_fold(
            (size_of::<SceneInstall>() * 4 + size_of::<CookedLedger>() + 64) as u64,
            |total, (count, stride)| {
                let bytes = count
                    .checked_mul(stride)
                    .ok_or(CookedError::TooLarge("scene CPU allocation"))?;
                total
                    .checked_add(bytes as u64)
                    .ok_or(CookedError::TooLarge("scene CPU allocation"))
            },
        )?;
        let instance_bytes = size_of::<CookedInstall>() as u64
            + 32
            + (textures * size_of::<Scoped<TextureHandle>>()
                + materials * size_of::<Scoped<MaterialHandle>>()
                + meshes * size_of::<Scoped<MeshHandle>>()
                + nodes * size_of::<Scoped<NodeHandle>>()) as u64;
        let scene_charge = asset.reserve_scene_cpu(scene_bytes)?;
        let mut handles = CookedInstall {
            scene: self.id(),
            textures: reserved(textures)?,
            materials: reserved(materials)?,
            meshes: reserved(meshes)?,
            nodes: reserved(nodes)?,
            _charge: asset.reserve_scene_cpu(instance_bytes)?,
        };
        let mut owned = OwnedResources::new(textures, all_materials, meshes, nodes)?;
        let mut lookup = Lookup::new(textures, all_materials, meshes, nodes)?;
        let mut previews = reserved(textures)?;
        previews.resize_with(textures, || None);
        let mut empty = Box::new(CookedLedger {
            installs: Vec::new(),
        });
        self.cooked
            .as_mut()
            .unwrap_or(&mut empty)
            .installs
            .try_reserve_exact(1)
            .map_err(|_| StreamError::Allocation)?;

        self.validate_cooked_scene(asset)?;
        if let Err(error) = self.insert_cooked_scene(asset, needs_default, &mut handles, &mut owned)
        {
            self.remove_owned(owned);
            return Err(error);
        }
        lookup.fill(&owned);
        let instance = CookedInstance(Arc::new(handles));
        self.cooked
            .get_or_insert(empty)
            .installs
            .push(SceneInstall {
                instance: instance.clone(),
                asset: asset.clone(),
                owned,
                previews,
                lookup,
                live: textures + all_materials + meshes + nodes,
                _charge: scene_charge,
            });
        Ok(instance)
    }

    fn validate_cooked_scene(&self, asset: &CookedAsset) -> Result<(), CookedError> {
        let manifest = asset.manifest();
        for material in &manifest.materials {
            Material::from_desc(&material.factors, None)
                .validate()
                .map_err(SceneError::InvalidMaterial)?;
            for binding in material_slots(&material.bindings).into_iter().flatten() {
                if binding.tex_coord != 0 || binding.texture as usize >= manifest.textures.len() {
                    return Err(CookedError::StaleTarget);
                }
            }
        }
        if let Some(geometry) = asset.geometry() {
            for mesh in geometry.meshes() {
                Self::validate_mesh(mesh)?;
            }
        }
        let mesh_count = cooked_mesh_count(asset);
        for primitive in asset.primitives() {
            if primitive.mesh as usize >= mesh_count
                || primitive
                    .material
                    .is_some_and(|index| index as usize >= manifest.materials.len())
            {
                return Err(CookedError::StaleTarget);
            }
        }
        Ok(())
    }

    fn insert_cooked_scene(
        &mut self,
        asset: &CookedAsset,
        needs_default: bool,
        handles: &mut CookedInstall,
        owned: &mut OwnedResources,
    ) -> Result<(), CookedError> {
        let manifest = asset.manifest();
        for texture in &manifest.textures {
            let handle = self.add_texture(
                placeholder(texture),
                TextureOptions {
                    mipmaps: false,
                    ..TextureOptions::default()
                },
            )?;
            handles.textures.push(self.scoped(handle));
            owned.textures.push(Some(Owned {
                handle,
                revision: self.resource_revision,
            }));
        }
        for material in &manifest.materials {
            let bindings = material_slots(&material.bindings).map(|binding| {
                binding.map(|binding| CookedBinding {
                    texture: handles.textures[binding.texture as usize],
                    tex_coord: binding.tex_coord,
                    sampler: binding.sampler,
                })
            });
            let [base, mr, normal, occlusion, _] = bindings;
            let textures = [base, mr, normal, occlusion]
                .map(|binding| binding.map(|binding| binding.texture.handle()));
            let handle = self.add_material(Material::from_desc_with_textures(
                &material.factors,
                textures,
            ))?;
            handles.materials.push(self.scoped(handle));
            owned.materials.push(Some(OwnedMaterial {
                handle,
                binding: CookedMaterialBinding {
                    revision: self.resource_revision,
                    kind: CookedMaterialKind::Pbr(bindings),
                },
            }));
        }
        let default_material = if needs_default {
            let handle = self.add_material(Material::from_desc(&MaterialDesc::default(), None))?;
            owned.materials.push(Some(OwnedMaterial {
                handle,
                binding: CookedMaterialBinding {
                    revision: self.resource_revision,
                    kind: CookedMaterialKind::Pbr([None; 5]),
                },
            }));
            Some(handle)
        } else {
            None
        };
        let paged = asset.geometry_index();
        let legacy = asset.geometry();
        for index in 0..cooked_mesh_count(asset) {
            let handle = if let Some(geometry) = paged {
                self.insert_paged_mesh(geometry.meshes()[index].info.clone())?
            } else {
                let geometry = legacy.ok_or(CookedError::StaleTarget)?;
                self.add_shared_mesh(geometry.meshes()[index].clone())?
            };
            handles.meshes.push(self.scoped(handle));
            owned.meshes.push(Some(Owned {
                handle,
                revision: self.resource_revision,
            }));
        }
        for primitive in asset.primitives() {
            let mesh = handles.meshes[primitive.mesh as usize].handle();
            let material = match primitive.material {
                Some(index) => handles.materials[index as usize].handle(),
                None => default_material.ok_or(CookedError::StaleTarget)?,
            };
            let node = self.add_node(Node::new(mesh, material).with_transform(primitive.transform));
            handles.nodes.push(self.scoped(node));
            owned.nodes.push(Some(node));
        }
        Ok(())
    }

    /// Removes the live, unchanged resources still owned by this install.
    pub fn remove_cooked(&mut self, instance: &CookedInstance) -> Result<(), CookedError> {
        let index = self.cooked_index(instance)?;
        let ledger = self.cooked.as_mut().ok_or(CookedError::StaleTarget)?;
        let install = ledger.installs.swap_remove(index);
        if ledger.installs.is_empty() {
            self.cooked = None;
        }
        for preview in install.previews.into_iter().rev().flatten() {
            if let Some(node) = preview.node {
                let _ = self.remove_node(node);
            }
            if let Some(material) = preview.material {
                self.remove_owned_material(material);
            }
            if let Some(mesh) = preview.mesh {
                self.remove_owned_mesh(mesh);
            }
        }
        self.remove_owned(install.owned);
        Ok(())
    }

    /// Adds a unit quad for one logical texture. Its private binding identifies
    /// the texture and the preview sampler independently of ordinary materials.
    pub fn add_cooked_preview(
        &mut self,
        instance: &CookedInstance,
        index: u32,
    ) -> Result<Scoped<NodeHandle>, CookedError> {
        let slot = self.cooked_index(instance)?;
        let texture = *instance
            .textures()
            .get(index as usize)
            .ok_or(CookedError::StaleTarget)?;
        let handle = self.resolve(texture)?;
        let binding = self
            .cooked_texture(handle)
            .ok_or(CookedError::StaleTarget)?;
        let asset = binding.asset;
        if asset.manifest().geometry.is_some()
            || self.retention() != ResourceRetention::KeepCpuCopies
        {
            return Err(CookedError::StaleTarget);
        }
        if let Some(preview) = &self
            .cooked
            .as_ref()
            .ok_or(CookedError::StaleTarget)?
            .installs[slot]
            .previews[index as usize]
        {
            return preview
                .node
                .filter(|_| preview.material.is_some() && preview.mesh.is_some())
                .map(|node| self.scoped(node))
                .ok_or(CookedError::StaleTarget);
        }

        let mesh_bytes =
            4 * size_of::<engine_core::StandardVertex>() as u64 + 6 * size_of::<u16>() as u64;
        let material_bytes = size_of::<StandardParams>() as u64;
        if mesh_bytes + material_bytes > asset.limits().max_upload_bytes {
            return Err(CookedError::TooLarge("preview upload"));
        }
        let mesh_charge = Arc::new(asset.reserve_scene_cpu(
            mesh_bytes
                + size_of::<(
                    engine_core::MeshData,
                    MeshEntry,
                    [engine_core::VertexAttribute; 16],
                )>() as u64
                + 96,
        )?);
        let charge = asset
            .reserve_scene_cpu(material_bytes + size_of::<(MaterialEntry, Node)>() as u64 + 32)?;
        let mesh = self.add_mesh(primitives::quad(Vec2::ONE))?;
        let mesh_revision = self.resource_revision;
        let material = match self.add_material(Material::unlit_textured(Color::WHITE, handle)) {
            Ok(material) => material,
            Err(error) => {
                let _ = self.remove_mesh(mesh);
                return Err(error.into());
            }
        };
        let revision = self.resource_revision;
        let node = self.add_node(Node::new(mesh, material).with_cast_shadows(false));
        let ledger = self.cooked.as_mut().ok_or(CookedError::StaleTarget)?;
        let install = &mut ledger.installs[slot];
        let member = Member::Preview(index as usize);
        install.lookup.nodes.insert(node, member);
        install.lookup.materials.insert(material, member);
        install.lookup.meshes.insert(mesh, member);
        install.live += 3;
        install.previews[index as usize] = Some(Preview {
            node: Some(node),
            material: Some(OwnedMaterial {
                handle: material,
                binding: CookedMaterialBinding {
                    revision,
                    kind: CookedMaterialKind::Preview(CookedBinding {
                        texture,
                        tex_coord: 0,
                        sampler: Sampler {
                            mag_filter: Some(MagFilter::Linear),
                            min_filter: Some(MinFilter::LinearMipmapLinear),
                            wrap_s: WrapMode::ClampToEdge,
                            wrap_t: WrapMode::ClampToEdge,
                        },
                    }),
                },
            }),
            mesh: Some(Owned {
                handle: mesh,
                revision: mesh_revision,
            }),
            mesh_charge: Some(mesh_charge),
            _charge: charge,
        });
        Ok(self.scoped(node))
    }

    fn cooked_index(&self, instance: &CookedInstance) -> Result<usize, CookedError> {
        if instance.0.scene != self.id() {
            return Err(SceneError::ForeignHandle.into());
        }
        self.cooked
            .as_ref()
            .and_then(|ledger| {
                ledger
                    .installs
                    .iter()
                    .position(|install| Arc::ptr_eq(&install.instance.0, &instance.0))
            })
            .ok_or(CookedError::StaleTarget)
    }

    pub(crate) fn cooked_install(
        &self,
        instance: &CookedInstance,
    ) -> Result<&CookedAsset, CookedError> {
        if self.retention() != ResourceRetention::KeepCpuCopies {
            return Err(CookedError::StaleTarget);
        }
        let index = self.cooked_index(instance)?;
        Ok(&self
            .cooked
            .as_ref()
            .ok_or(CookedError::StaleTarget)?
            .installs[index]
            .asset)
    }

    pub(crate) fn cooked_texture(&self, handle: TextureHandle) -> Option<CookedTextureBinding<'_>> {
        let ledger = self.cooked.as_ref()?;
        let current = self.textures.get(handle.index(), handle.generation())?;
        ledger.installs.iter().find_map(|install| {
            let Member::Original(index) = install.lookup.textures.find(handle)? else {
                return None;
            };
            let owned = install.owned.textures[index].as_ref()?;
            (owned.revision == current.revision).then_some(CookedTextureBinding {
                asset: &install.asset,
                index: index as u32,
                revision: owned.revision,
            })
        })
    }

    pub(crate) fn cooked_material(&self, handle: MaterialHandle) -> Option<&CookedMaterialBinding> {
        let ledger = self.cooked.as_ref()?;
        let current = self.materials.get(handle.index(), handle.generation())?;
        ledger.installs.iter().find_map(|install| {
            let material = match install.lookup.materials.find(handle)? {
                Member::Original(index) => install.owned.materials[index].as_ref()?,
                Member::Preview(index) => install.previews[index].as_ref()?.material.as_ref()?,
            };
            (material.binding.revision == current.binding_revision).then_some(&material.binding)
        })
    }

    pub(crate) fn paged_mesh(&self, handle: MeshHandle) -> Option<(&CookedAsset, u32)> {
        let current = self.meshes.get(handle.index(), handle.generation())?;
        if current.data.is_some() {
            return None;
        }
        self.cooked.as_ref()?.installs.iter().find_map(|install| {
            if install.instance.0.scene != self.id() {
                return None;
            }
            let Member::Original(index) = install.lookup.meshes.find(handle)? else {
                return None;
            };
            let owned = install.owned.meshes.get(index)?.as_ref()?;
            install.asset.geometry_index()?.meshes().get(index)?;
            (owned.handle == handle && owned.revision == current.revision)
                .then_some((&install.asset, index as u32))
        })
    }

    /// Conservative UV0 axis spans for validated static cooked geometry.
    pub(crate) fn cooked_uv_spans(&self, mesh: MeshHandle) -> Option<[f32; 2]> {
        let ledger = self.cooked.as_ref()?;
        if let Some((asset, index)) = self.paged_mesh(mesh) {
            return asset.mesh_uv_spans(index as usize);
        }
        ledger
            .installs
            .iter()
            .find_map(|install| match install.lookup.meshes.find(mesh)? {
                Member::Original(index) if !install.asset.is_paged() => {
                    install.asset.mesh_uv_spans(index)
                }
                Member::Original(_) => None,
                Member::Preview(_) => Some([1.0; 2]),
            })
    }

    fn remove_owned_material(&mut self, owned: OwnedMaterial) {
        if self
            .materials
            .get(owned.handle.index(), owned.handle.generation())
            .is_some_and(|material| material.binding_revision == owned.binding.revision)
        {
            let _ = self.remove_material(owned.handle);
        }
    }

    fn remove_owned_mesh(&mut self, owned: Owned<MeshHandle>) {
        if self
            .meshes
            .get(owned.handle.index(), owned.handle.generation())
            .is_some_and(|mesh| mesh.revision == owned.revision)
        {
            let _ = self.remove_mesh(owned.handle);
        }
    }

    fn remove_owned(&mut self, owned: OwnedResources) {
        for handle in owned.nodes.into_iter().rev().flatten() {
            let _ = self.remove_node(handle);
        }
        for mesh in owned.meshes.into_iter().rev().flatten() {
            self.remove_owned_mesh(mesh);
        }
        for material in owned.materials.into_iter().rev().flatten() {
            self.remove_owned_material(material);
        }
        for owned in owned.textures.into_iter().rev().flatten() {
            if self
                .textures
                .get(owned.handle.index(), owned.handle.generation())
                .is_some_and(|texture| texture.revision == owned.revision)
            {
                let _ = self.remove_texture(owned.handle);
            }
        }
    }

    pub(super) fn forget_cooked_node(&mut self, handle: NodeHandle) {
        self.forget_cooked(Removed::Node(handle));
    }

    pub(super) fn forget_cooked_mesh(&mut self, handle: MeshHandle) {
        self.forget_cooked(Removed::Mesh(handle));
    }

    pub(super) fn forget_cooked_material(&mut self, handle: MaterialHandle) {
        self.forget_cooked(Removed::Material(handle));
    }

    pub(super) fn forget_cooked_texture(&mut self, handle: TextureHandle) {
        self.forget_cooked(Removed::Texture(handle));
    }

    fn forget_cooked(&mut self, removed: Removed) {
        let Some(ledger) = &mut self.cooked else {
            return;
        };
        if let Some((index, install)) =
            ledger
                .installs
                .iter_mut()
                .enumerate()
                .find_map(|(index, install)| {
                    install.forget(removed)?;
                    Some((index, install))
                })
            && install.live == 0
        {
            ledger.installs.swap_remove(index);
        }
        if ledger.installs.is_empty() {
            self.cooked = None;
        }
    }
}

fn cooked_mesh_count(asset: &CookedAsset) -> usize {
    if let Some(index) = asset.geometry_index() {
        index.meshes().len()
    } else {
        asset
            .geometry()
            .map_or(0, |geometry| geometry.meshes().len())
    }
}

fn reserved<T>(count: usize) -> Result<Vec<T>, CookedError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| StreamError::Allocation)?;
    Ok(result)
}

fn material_slots(bindings: &manifest::MaterialBindings) -> [Option<TextureBinding>; 5] {
    [
        bindings.base_color,
        bindings.metallic_roughness,
        bindings.normal,
        bindings.occlusion,
        bindings.emissive,
    ]
}

fn placeholder(texture: &manifest::CookedTexture) -> ImageData {
    let format = placeholder_format(texture);
    let numeric_zero = matches!(
        texture.role,
        TextureRole::Height | TextureRole::Displacement
    );
    let pixels = match format {
        PixelFormat::Rgba16Float => vec![0, 0, 0, 0, 0, 0, 0, 0x3c],
        PixelFormat::R8Unorm if numeric_zero => vec![0],
        PixelFormat::R8Unorm => vec![255],
        _ if texture.role == TextureRole::Normal => vec![128, 128, 255, 255],
        _ if numeric_zero => vec![0, 0, 0, 255],
        _ => vec![255; 4],
    };
    ImageData {
        width: 1,
        height: 1,
        format,
        pixels,
    }
}
