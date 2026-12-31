//! Authoring and evaluated data have different lifetimes. The original SDNA
//! document stays here, never in the BSG1 lease or on the UI wire.
mod animation;
mod camera_light;
mod closures;
mod constraints;
mod coordinates;
mod corner_uv;
pub use corner_uv::remap_modifier_uvs;
mod eval;
mod eval_plan;
mod generated;
mod geometry;
mod grease_pencil;
pub use grease_pencil::{GpCacheStats, cache_stats as gp_cache_stats};
mod groups;
mod image;
pub use geometry::smooth_by_angle;
pub use image::texture;
pub(crate) use surface::light_settings::check_links as check_light_links;
pub use surface::{add_medium, add_smoke, add_smoke_ex, material_graph};
mod modifiers;
mod operations;
pub mod osl;
pub(crate) mod pointcloud_instances;
mod ramp;
mod rigs;
mod shapes;
mod smooth;
mod surface;
pub(crate) use surface::world_settings::with_denoise_use_gpu_override;
mod textures;
mod topology;

use crate::{SceneStore, scene};
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::{
    Blend, Compression,
    scene::{Camera, Light, LightType, Object, ObjectType, SensorFit},
    writer,
};
use ba_data_abi::scene_graph::{self as graph, Entity, Id, MaterialGraph, NULL, Scene, Snapshot};
use glam::{EulerRot, Mat4, Vec3};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::File,
    io::Write,
    path::Path,
    sync::Arc,
};

pub use surface::world_settings::{SceneColorSettings, extract_color_settings};
pub use surface::world_view::{CurveHandle, ViewCurvePoint, ViewCurves, set_view_curves};

/// Evaluated polygon topology preserved alongside BSG1 triangles so wireframe
/// and workbench preview rasters ink authored polygon boundaries (quads and
/// n-gons) without internal triangulation diagonals.
#[derive(Clone, Debug)]
pub struct PreviewPolygons {
    pub vertex_count: usize,
    pub face_offsets: Vec<i32>,
    pub corner_verts: Vec<i32>,
    pub sharp_face: Vec<bool>,
    pub material_indices: Vec<i32>,
}

pub type PreviewPolygonMap = Arc<HashMap<Id, Arc<PreviewPolygons>>>;
pub(crate) type LazyPreviewPolygons = Arc<std::sync::OnceLock<PreviewPolygonMap>>;

fn empty_lazy_polygons() -> LazyPreviewPolygons {
    Arc::new(std::sync::OnceLock::new())
}

fn lower_preview_polygons(
    blend: &Blend<'_>,
    document_id: Id,
    namespace: Id,
    dir: &Path,
) -> PreviewPolygonMap {
    match lower_impl(
        blend,
        document_id,
        namespace,
        dir,
        None,
        None,
        false,
        false,
        true,
    ) {
        Ok(lowered) => Arc::new(lowered.polygons),
        Err(_) => Arc::new(HashMap::new()),
    }
}

pub struct LoadedBlend {
    pub revision: u64,
    pub sidecar: BlendSidecar,
}

pub struct BlendSidecar {
    blend: Arc<Blend<'static>>,
    namespace: Id,
    document_id: Id,
    dir: std::path::PathBuf,
    original: Arc<Snapshot>,
    warnings: Vec<String>,
    polygons: LazyPreviewPolygons,
}

impl BlendSidecar {
    pub(crate) fn unlowered(
        blend: Blend<'static>,
        namespace: Id,
        document_id: Id,
        original: Arc<Snapshot>,
    ) -> Self {
        Self::from_parts(blend, namespace, document_id, original)
    }
    /// Wrap an authored blend stream without lowering it. Used by deferred
    /// editing paths that keep the SDNA document authoritative and lower the
    /// evaluated graph only when it is observed.
    pub fn from_parts(
        blend: Blend<'static>,
        namespace: Id,
        document_id: Id,
        original: Arc<Snapshot>,
    ) -> Self {
        Self {
            blend: Arc::new(blend),
            namespace,
            document_id,
            dir: std::path::PathBuf::from("."),
            original,
            warnings: Vec::new(),
            polygons: empty_lazy_polygons(),
        }
    }
    pub(crate) fn with_dir(mut self, dir: &Path) -> Self {
        if self.dir.as_path() != dir {
            self.dir = dir.to_path_buf();
        }
        self
    }
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }
    /// Apply an incremental SDNA block delta to this sidecar without lowering.
    /// Mutates the underlying `Blend` in place when uniquely owned, avoiding
    /// copy-on-write cloning of overlay metadata across consecutive edits.
    pub(crate) fn apply_delta_unlowered(
        &mut self,
        delta: ba_data_abi::blend::BlockDelta,
        empty_graph: Arc<Snapshot>,
    ) -> ba_data_abi::blend::Result<()> {
        if let Some(blend) = Arc::get_mut(&mut self.blend) {
            blend.apply_delta_in_place(delta)?;
        } else {
            self.blend = Arc::new(self.blend.with_delta(delta)?);
        }
        self.original = empty_graph;
        self.warnings.clear();
        if self.polygons.get().is_some() || Arc::strong_count(&self.polygons) > 1 {
            self.polygons = empty_lazy_polygons();
        }
        Ok(())
    }
    /// Share the parsed SDNA stream while updating the evaluated snapshot.
    pub fn with_original(&self, original: Arc<Snapshot>, warnings: Vec<String>) -> Self {
        Self {
            blend: Arc::clone(&self.blend),
            namespace: self.namespace,
            document_id: self.document_id,
            dir: self.dir.clone(),
            original,
            warnings,
            polygons: Arc::clone(&self.polygons),
        }
    }
    /// Share the parsed SDNA stream while updating the evaluated snapshot and
    /// lazy evaluated polygon topology cell (without triggering construction).
    pub(crate) fn with_original_and_polygons(
        &self,
        original: Arc<Snapshot>,
        warnings: Vec<String>,
        polygons: LazyPreviewPolygons,
    ) -> Self {
        Self {
            blend: Arc::clone(&self.blend),
            namespace: self.namespace,
            document_id: self.document_id,
            dir: self.dir.clone(),
            original,
            warnings,
            polygons,
        }
    }
    /// Whether `PreviewPolygons` have been lazily materialized for this sidecar.
    pub fn has_polygons_loaded(&self) -> bool {
        self.polygons.get().is_some()
    }
    pub(crate) fn lazy_polygons(&self) -> LazyPreviewPolygons {
        Arc::clone(&self.polygons)
    }
    pub fn polygons(&self, id: Id) -> Option<&PreviewPolygons> {
        self.polygons
            .get_or_init(|| {
                lower_preview_polygons(&self.blend, self.document_id, self.namespace, &self.dir)
            })
            .get(&id)
            .map(Arc::as_ref)
    }
    pub(crate) fn polygons_map(&self) -> PreviewPolygonMap {
        Arc::clone(self.polygons.get_or_init(|| {
            lower_preview_polygons(&self.blend, self.document_id, self.namespace, &self.dir)
        }))
    }
    pub fn blend(&self) -> &Blend<'static> {
        &self.blend
    }
    pub fn namespace(&self) -> Id {
        self.namespace
    }
    pub fn document_id(&self) -> Id {
        self.document_id
    }
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
    pub(crate) fn original(&self) -> &Arc<Snapshot> {
        &self.original
    }
    pub fn object_id(&self, name: &str) -> Option<Id> {
        self.blend
            .ids("OB")
            .find(|v| {
                v.id_name() == name
                    && self
                        .original
                        .entity(key(self.namespace, b"OB", v.old()))
                        .is_some()
            })
            .map(|v| key(self.namespace, b"OB", v.old()))
    }
    pub fn object_id_by_old(&self, old: u64) -> Option<Id> {
        let id = key(self.namespace, b"OB", old);
        self.original.entity(id).is_some().then_some(id)
    }
    pub fn material_id(&self, name: &str) -> Option<Id> {
        self.blend
            .materials()
            .find(|m| m.name == name)
            .map(|m| key(self.namespace, b"MA", m.old))
    }
    pub fn material_names(&self) -> impl Iterator<Item = (Id, String)> + '_ {
        self.blend
            .materials()
            .map(|m| (key(self.namespace, b"MA", m.old), m.name))
    }
}

/// The standalone graph store can be initialized before it is shared. The
/// core store additionally publishes resource replacements to live readers.
pub trait BlendStore {
    fn base_revision(&self) -> u64;
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>>;
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>>;
}
impl BlendStore for graph::SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        ensure!(
            base == 0
                && self.head().revision() == 0
                && scene::entities(&self.head()).next().is_none(),
            "initialize a fresh graph store or use ba_core::SceneStore for live revisions"
        );
        *self = Self::new(snapshot);
        Ok(self.head())
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}
impl BlendStore for SceneStore {
    fn base_revision(&self) -> u64 {
        self.head().revision()
    }
    fn install(&mut self, base: u64, snapshot: Snapshot) -> Result<Arc<Snapshot>> {
        let revision = self.publish(base, "blend.load", snapshot)?.revision;
        self.pin(revision).context("missing imported revision")
    }
    fn snapshot(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.pin(revision)
    }
}

pub fn load_blend_to_store(
    path: impl AsRef<Path>,
    store: &mut impl BlendStore,
) -> Result<LoadedBlend> {
    let base = store.base_revision();
    let path = path.as_ref();
    let blend = Blend::from_reader(File::open(path)?, usize::MAX)?;
    // BHead addresses are local to a particular import. Reloading the same
    // file after deleting an object must not resurrect its tombstoned ID.
    let document_id = blake3::hash(blend.as_bytes()).as_bytes()[..16]
        .try_into()
        .unwrap();
    let namespace = key(document_id, b"import", base);
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let lowered = lower_impl(
        &blend,
        document_id,
        namespace,
        dir,
        None,
        None,
        false,
        false,
        false,
    )?;
    let warnings = lowered.warnings;
    let snapshot = lowered.scene.build()?;
    let original = store.install(base, snapshot)?;
    Ok(LoadedBlend {
        revision: original.revision(),
        sidecar: BlendSidecar {
            blend: Arc::new(blend),
            namespace,
            document_id,
            dir: dir.to_path_buf(),
            original,
            warnings,
            polygons: empty_lazy_polygons(),
        },
    })
}

fn key(namespace: Id, domain: &[u8], address: u64) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(&namespace)
        .update(domain)
        .update(&address.to_le_bytes());
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

/// Deterministic geometry ID for an unmodified mesh instance whose material
/// slots are object-linked. Keyed by `(mesh_old, slots)` rather than `ob.old`
/// so N instances sharing one `Mesh` datablock and the same resolved slot list
/// share a single lowered BSG1 mesh record and a single `ccl::Mesh` / BVH.
pub(super) fn override_geometry_key(namespace: Id, mesh_old: u64, slots: &[Id]) -> Id {
    let mut h = blake3::Hasher::new();
    h.update(&namespace)
        .update(b"override-slots")
        .update(&mesh_old.to_le_bytes())
        .update(&(slots.len() as u64).to_le_bytes());
    for slot in slots {
        h.update(slot);
    }
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

/// Read-only memory-mapped prefix of an uncompressed `.blend` file on disk.
struct MappedPrefix {
    map: memmap2::Mmap,
    len: usize,
}

impl AsRef<[u8]> for MappedPrefix {
    fn as_ref(&self) -> &[u8] {
        &self.map[..self.len]
    }
}

/// Map an uncompressed `BLENDER` file read-only so `Blend` reads directly from
/// clean OS page-cache pages instead of copying the entire file into anonymous
/// heap RAM. Returns `Ok(None)` for empty, compressed, or non-regular files so
/// the caller can fall back to `std::fs::read`.
pub(crate) fn open_mapped_blend(
    path: &Path,
    strip_len: impl FnOnce(&[u8]) -> usize,
) -> std::io::Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>> {
    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() < 7 {
        return Ok(None);
    }
    // SAFETY: Baku saves `.blend` files atomically via `NamedTempFile` +
    // `persist` (rename), never truncating an open inode in place. The mapping
    // is strictly read-only.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let len = strip_len(&map).min(map.len());
    if !map[..len].starts_with(b"BLENDER") {
        return Ok(None);
    }
    Ok(Some(Arc::new(MappedPrefix { map, len })))
}

/// Storage-tiering threshold for moving large immutable BSG1 slab payloads off
/// the anonymous heap into a private, unlinked, read-only `mmap` arena.
/// Matches the 1 MiB parallel-hash threshold in `ba-cycles-worker`; not a cap.
const SPILL_SLAB_MIN_BYTES: usize = 1 << 20;

/// Stream heap-backed BSG1 slabs `>= 1 MiB` into a single 64-byte-aligned
/// anonymous temporary file and re-back them via a read-only `mmap`, freeing
/// their anonymous heap `Vec`s immediately while keeping every slab hash,
/// descriptor, and byte identical.
pub(crate) fn spill_snapshot_to_mmap(snap: &mut Snapshot) {
    use std::io::Write;
    let _ = snap.reback_heap_slabs(SPILL_SLAB_MIN_BYTES, |slabs| {
        let mut file = tempfile::tempfile()?;
        let mut spans = Vec::with_capacity(slabs.len());
        let mut cursor = 0usize;
        {
            let mut writer = std::io::BufWriter::with_capacity(1 << 20, &mut file);
            let zeros = [0u8; 64];
            for slab in slabs {
                let bytes = slab.bytes();
                let len = bytes.len();
                writer.write_all(bytes)?;
                spans.push((slab.entry.hash, cursor, len));
                cursor += len;
                let pad = (64 - (cursor % 64)) % 64;
                if pad > 0 {
                    writer.write_all(&zeros[..pad])?;
                    cursor += pad;
                }
            }
            writer.flush()?;
        }
        if cursor == 0 {
            return Ok(None);
        }
        // SAFETY: `file` is an anonymous private temporary file with no
        // remaining writable aliases after `writer` flushed and `file` drops.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        drop(file);
        let backing: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(map);
        Ok(Some((backing, spans)))
    });
}

pub(crate) fn derive_identity(
    blend: &Blend<'_>,
    namespace: Option<Id>,
    document_id: Option<Id>,
) -> (Id, Id) {
    let document_id = document_id.unwrap_or_else(|| {
        let mut hasher = blake3::Hasher::new();
        blend
            .write_to(&mut hasher)
            .expect("hashing validated blend stream");
        hasher.finalize().as_bytes()[..16].try_into().unwrap()
    });
    let namespace = namespace.unwrap_or_else(|| key(document_id, b"import", 0));
    (namespace, document_id)
}

fn camera(
    entity: Id,
    c: &Camera,
    camera_world: Mat4,
    focus_world: Option<Mat4>,
) -> Result<graph::Camera> {
    if c.use_dof {
        ensure!(
            c.aperture_fstop.is_finite()
                && c.aperture_fstop > 0.
                && c.aperture_ratio > 0.
                && c.aperture_ratio.is_finite()
                && c.aperture_ratio.recip().is_finite()
                && c.aperture_rotation.is_finite()
                && matches!(c.aperture_blades, 0 | 3..=16)
                && (focus_world.is_some()
                    || (c.focus_distance.is_finite() && c.focus_distance >= 0.)),
            "invalid depth of field"
        );
    }
    let near = c.clip_start.max(1e-6);
    Ok(graph::Camera {
        entity,
        projection: if c.is_ortho() { 2 } else { 1 },
        fit: match c.sensor_fit {
            SensorFit::Auto => 0,
            SensorFit::Horizontal => 1,
            SensorFit::Vertical => 2,
        },
        lens_mm: c.lens.max(1e-6),
        sensor_x_mm: c.sensor_x.max(1e-6),
        sensor_y_mm: c.sensor_y.max(1e-6),
        shift_x: c.shift_x,
        shift_y: c.shift_y,
        ortho_scale: c.ortho_scale.max(1e-6),
        near,
        far: c.clip_end.max(near.next_up()),
        focus_m: camera_light::focus_distance(c, camera_world, focus_world),
        fstop: if c.use_dof { c.aperture_fstop } else { 0. },
        aperture_ratio: c.aperture_ratio.max(1e-6),
        blade_rotation: c.aperture_rotation,
        blades: c.aperture_blades.max(0) as u32,
        options: NULL,
    })
}
fn light(entity: Id, l: &Light, pose: Mat4) -> graph::Light {
    let rgb = if l.use_temperature {
        let tint = surface::spectral::blackbody_rgb(l.temperature);
        [l.rgb[0] * tint[0], l.rgb[1] * tint[1], l.rgb[2] * tint[2]]
    } else {
        l.rgb
    };
    graph::Light {
        entity,
        kind: match l.ty {
            LightType::Sun => 2,
            LightType::Spot => 3,
            LightType::Area => 4,
            _ => 1,
        },
        // Bit zero selects the alternative emitter shape for the light kind.
        flags: u32::from(match l.ty {
            LightType::Area => matches!(l.area_shape_id, 4 | 5),
            LightType::Point | LightType::Spot => l.mode & (1 << 21) != 0,
            _ => false,
        }),
        rgb,
        energy: camera_light::power(l, pose),
        size_x: l.area_size_x,
        size_y: if matches!(l.area_shape_id, 0 | 4) {
            l.area_size_x
        } else {
            l.area_size_y
        },
        radius: l.radius,
        spot_angle: l.spot_size.clamp(0., std::f32::consts::PI),
        blend: l.spot_blend.clamp(0., 1.),
        sun_angle: l.sun_angle.clamp(0., std::f32::consts::PI),
        shader: NULL,
        options: NULL,
    }
}

fn lower_light(
    blend: &Blend<'_>,
    entity: Id,
    l: &Light,
    pose: Mat4,
    scene: &mut Scene,
    dir: &Path,
) -> Result<graph::Light> {
    lower_light_with_context(blend, entity, l, pose, scene, dir, &mut Vec::new())
}

fn lower_light_with_context(
    blend: &Blend<'_>,
    entity: Id,
    l: &Light,
    pose: Mat4,
    scene: &mut Scene,
    dir: &Path,
    warnings: &mut Vec<String>,
) -> Result<graph::Light> {
    let frame = scene.frame as f32 + scene.subframe;
    let mut out = light(entity, l, pose);
    if let Some(tree_val) = blend
        .get(l.old)
        .and_then(|v| v.follow("nodetree"))
        .filter(|v| v.ty() == "bNodeTree")
    {
        let mut tree = ba_data_abi::blend::material::NodeTree::from_value(tree_val);
        animation::sample_node_tree(blend, tree_val, frame, &mut tree);
        if let Some(graph) = surface::light_graph_with_warnings(blend, &tree, scene, dir, warnings)?
        {
            out.shader = scene.resources.material(&graph)?;
        }
    }
    Ok(out)
}

fn world_transform(o: &Object) -> graph::Affine {
    std::array::from_fn(|i| o.matrix_world[i % 4][i / 4])
}

fn visibility(o: &Object) -> u32 {
    let v = o.visibility;
    if v.hide_render {
        return 0;
    }
    [
        v.hide_camera,
        v.hide_diffuse,
        v.hide_glossy,
        v.hide_transmission,
        v.hide_volume_scatter,
        v.hide_shadow,
    ]
    .into_iter()
    .enumerate()
    .fold(0, |mask, (bit, hide)| mask | (u32::from(!hide) << bit))
}

fn background(
    blend: &Blend<'_>,
    world: &ba_data_abi::blend::scene::World,
    _frame: f32,
    scene: &mut Scene,
    dir: &Path,
    warnings: &mut Vec<String>,
) -> Result<()> {
    surface::world_with_warnings(blend, world, scene, dir, warnings)
}

// File-level OB blocks include other scenes, library helpers, and unlinked
// datablocks. Traverse membership, not view-layer visibility: a hidden
// Boolean operand still belongs to the scene. Older files use Scene.base.
fn members(scene: ba_data_abi::blend::Value<'_>) -> Option<HashSet<u64>> {
    let mut out = HashSet::new();
    if scene.field("master_collection").is_none() {
        scene.field("base")?;
        for base in scene.list("base") {
            out.insert(base.ptr("object"));
        }
    } else {
        let mut pending = vec![scene.follow("master_collection")?];
        let mut visited = HashSet::new();
        while let Some(collection) = pending.pop() {
            if !visited.insert(collection.old()) {
                continue;
            }
            if collection.ty() != "Collection" {
                // A library placeholder is not an empty collection.
                return None;
            }
            for link in collection.list("gobject") {
                out.insert(link.ptr("ob"));
            }
            for child in collection.list("children") {
                pending.push(child.follow("collection")?);
            }
        }
    }
    (!out.contains(&0)).then_some(out)
}

#[cfg(test)]
#[test]
fn off_scene_light_is_preserved_only_in_source() -> Result<()> {
    let bytes = writer::Scene::default().encode(Compression::Raw)?;
    let mut file = Blend::parse(&bytes)?;
    let master = file
        .ids("SC")
        .next()
        .unwrap()
        .follow("master_collection")
        .unwrap();
    let first = master.list("gobject").next().unwrap();
    let (collection, tail, link, next) = (
        master.old(),
        master.field("gobject.last").unwrap().offset(),
        first.old(),
        first.field("next").unwrap().offset(),
    );
    file.data_mut(collection)?[tail..tail + 8].copy_from_slice(&link.to_le_bytes());
    file.data_mut(link)?[next..next + 8].fill(0);
    let scene = lower(&file, [1; 16], [2; 16], Path::new("."))?;
    assert_eq!(scene.cameras.len(), 1);
    assert!(scene.lights.is_empty());
    assert_eq!(file.lights().count(), 1);
    Ok(())
}

#[cfg(test)]
#[test]
fn sidecar_cannot_change_a_hidden_shared_user_or_child() -> Result<()> {
    let mesh = |name: &str| writer::MeshObject {
        name: name.into(),
        geometry: writer::Geometry {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2],
            face_offsets: vec![0, 3],
            ..Default::default()
        },
        ..Default::default()
    };
    let bytes = writer::Scene {
        meshes: vec![mesh("Parent"), mesh("Other")],
        ..Default::default()
    }
    .encode(Compression::Raw)?;
    let mut file = Blend::parse(&bytes)?;
    let parent = file.objects().find(|o| o.name == "Parent").unwrap();
    let child = file.objects().find(|o| o.name == "Other").unwrap();
    let master = file
        .ids("SC")
        .next()
        .unwrap()
        .follow("master_collection")
        .unwrap();
    let master_id = master.old();
    let last = master.list("gobject").nth(2).unwrap().old();
    for (block, field, value) in [
        (master_id, "gobject.last", last),
        (last, "next", 0),
        (child.old, "parent", parent.old),
        (child.old, "data", parent.data),
    ] {
        let start = file.get(block).unwrap().field(field).unwrap().offset();
        file.data_mut(block)?[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("source.blend");
    std::fs::write(&path, file.as_bytes())?;
    let mut store = SceneStore::new(Scene::default().build()?);
    let sidecar = load_blend_to_store(&path, &mut store)?.sidecar;
    let id = sidecar.object_id("Parent").unwrap();
    assert!(sidecar.object_id("Other").is_none());
    let mut moved = scene::rebuild(&store.head())?;
    moved.entities.get_mut(&id).unwrap().transform[3] += 1.;
    assert!(
        patch(&moved.build()?, &sidecar)
            .unwrap_err()
            .to_string()
            .contains("off-scene child")
    );
    let mut edited = scene::rebuild(&store.head())?;
    edited
        .meshes
        .get_mut(&edited.entities[&id].geometry)
        .unwrap()
        .positions[1][0] += 1.;
    assert!(
        patch(&edited.build()?, &sidecar)
            .unwrap_err()
            .to_string()
            .contains("shared with an off-scene")
    );
    Ok(())
}

#[derive(Default)]
pub struct EvalCache(std::sync::Mutex<EvalCacheInner>);

impl EvalCache {
    pub fn hits(&self) -> u64 {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .hits
    }
    pub fn misses(&self) -> u64 {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .misses
    }
    pub fn clear(&self) {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .last = None;
    }
    /// If the cached snapshot has the same BSG1 root as `canonical`, replace
    /// the cached `Arc<Snapshot>` with `canonical` so a no-op re-evaluation
    /// never pins two separate slab allocations of identical content.
    pub(crate) fn adopt_snapshot_if_same_root(&self, canonical: &Arc<Snapshot>) {
        let mut guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(cached) = guard.last.as_mut().and_then(Arc::get_mut)
            && cached
                .snapshot
                .as_ref()
                .is_some_and(|s| s.root() == canonical.root() && !Arc::ptr_eq(s, canonical))
        {
            cached.snapshot = Some(Arc::clone(canonical));
            cached.base_scene.resources.adopt_backing(canonical);
        }
    }
    pub(crate) fn adt_owners_for_rev(&self, authored_rev: u64) -> Option<Vec<([u8; 2], u64)>> {
        let guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let last = guard.last.as_ref()?;
        if last.authored_rev == Some(authored_rev) {
            return last.plan.as_ref().map(|p| p.adt_owners.clone());
        }
        None
    }
    pub(crate) fn actions_for_rev(
        &self,
        authored_rev: u64,
    ) -> Option<(
        Arc<Vec<ba_data_abi::blend::rig::Action>>,
        Arc<ba_anim::fmodifier::Stacks>,
    )> {
        let guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let last = guard.last.as_ref()?;
        if last.authored_rev == Some(authored_rev) {
            return last
                .plan
                .as_ref()
                .map(|p| (Arc::clone(&p.cached_actions), Arc::clone(&p.cached_stacks)));
        }
        None
    }
}

impl EvalCache {
    /// Number of retained `graph::Mesh` instances inside the cached base scene
    /// (always 0: geometry lives solely in `Snapshot` slabs) and the number of
    /// lightweight `CachedMesh` metadata entries.
    pub fn cached_mesh_counts(&self) -> (usize, usize) {
        let guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        match guard.last.as_ref() {
            Some(last) => (last.base_scene.meshes.len(), last.meshes.len()),
            None => (0, 0),
        }
    }
    /// Heap bytes of `CachedMesh` metadata entries (excluding `Snapshot` slabs).
    pub fn cached_mesh_metadata_bytes(&self) -> usize {
        let guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        guard.last.as_ref().map_or(0, |last| {
            last.meshes
                .values()
                .map(|m| {
                    std::mem::size_of::<CachedMesh>()
                        + m.slots.capacity() * std::mem::size_of::<Id>()
                })
                .sum()
        })
    }
    /// Whether `PreviewPolygons` have been materialized in the active cache entry.
    pub fn has_polygons_loaded(&self) -> bool {
        let guard = self.0.lock().unwrap_or_else(|error| error.into_inner());
        guard
            .last
            .as_ref()
            .is_some_and(|last| last.polygons.get().is_some())
    }
}

#[derive(Default)]
struct EvalCacheInner {
    hits: u64,
    misses: u64,
    last: Option<Arc<CachedLower>>,
}

/// Lightweight per-mesh metadata retained in [`CachedLower`]. Mesh geometry
/// buffers live exclusively inside `CachedLower::snapshot` BSG1 slabs and are
/// reused by hash via `Scene::build_incremental` with zero `graph::Mesh` copy.
#[derive(Clone)]
struct CachedMesh {
    input_hash: u64,
    reusable: bool,
    has_indices: bool,
    slots: Vec<Id>,
}

fn collect_cached_mesh_meta(
    new_meshes: &BTreeMap<Id, graph::Mesh>,
    mesh_meta: &HashMap<Id, (u64, bool)>,
    reused_mesh_ids: &HashSet<Id>,
    prev_meshes: Option<&HashMap<Id, CachedMesh>>,
) -> HashMap<Id, CachedMesh> {
    let mut out = HashMap::with_capacity(new_meshes.len() + reused_mesh_ids.len());
    for (&id, mesh) in new_meshes {
        let (input_hash, reusable) = mesh_meta.get(&id).copied().unwrap_or((0, false));
        out.insert(
            id,
            CachedMesh {
                input_hash,
                reusable,
                has_indices: !mesh.indices.is_empty(),
                slots: mesh.slots.clone(),
            },
        );
    }
    if let Some(prev) = prev_meshes {
        for &id in reused_mesh_ids {
            if let Some(entry) = prev.get(&id) {
                out.entry(id).or_insert_with(|| entry.clone());
            }
        }
    }
    out
}

struct CachedLower {
    authored_rev: Option<u64>,
    non_scene_hash: [u8; 32],
    geometry_assets_hash: [u8; 32],
    materials_hash: [u8; 32],
    world_hash: [u8; 32],
    scene_struct_hash: [u8; 32],
    dir: std::path::PathBuf,
    namespace: Id,
    document_id: Id,
    frame_bits: u32,
    subframe_bits: u32,
    evaluation: ba_data_abi::blend::scene::InstanceMode,
    /// Scene metadata with `meshes` always empty; `snapshot` is the sole copy
    /// of evaluated mesh geometry slabs.
    base_scene: Scene,
    snapshot: Option<Arc<Snapshot>>,
    plan: Option<eval_plan::DependencyPlan>,
    skins_hash: [u8; 32],
    worlds_hash: [u8; 32],
    pose_hashes_valid: bool,
    has_time_mods: bool,
    meshes: HashMap<Id, CachedMesh>,
    polygons: LazyPreviewPolygons,
    cages: HashMap<Id, Vec<[f32; 3]>>,
    axes: HashMap<Id, usize>,
    warnings: Vec<String>,
}

impl CachedLower {
    #[allow(clippy::too_many_arguments)]
    fn from_lowered(
        lowered: LoweredScene,
        prev_meshes: Option<&HashMap<Id, CachedMesh>>,
        authored_rev: Option<u64>,
        snapshot: Option<Arc<Snapshot>>,
        non_scene_hash: [u8; 32],
        geometry_assets_hash: [u8; 32],
        materials_hash: [u8; 32],
        world_hash: [u8; 32],
        scene_struct_hash: [u8; 32],
        dir: &Path,
        namespace: Id,
        document_id: Id,
        frame_bits: u32,
        subframe_bits: u32,
        evaluation: ba_data_abi::blend::scene::InstanceMode,
    ) -> (Self, BTreeMap<Id, graph::Mesh>) {
        let LoweredScene {
            mut scene,
            skins_hash,
            worlds_hash,
            has_time_mods,
            mesh_meta,
            polygons: _,
            cage_updates,
            axes,
            plan,
            reused_mesh_ids,
            warnings,
        } = lowered;
        let new_meshes = std::mem::take(&mut scene.meshes);
        let meshes =
            collect_cached_mesh_meta(&new_meshes, &mesh_meta, &reused_mesh_ids, prev_meshes);
        let mut cages: HashMap<Id, Vec<[f32; 3]>> = cage_updates
            .into_iter()
            .filter_map(|(id, cage)| cage.map(|cage| (id, cage)))
            .collect();
        cages.retain(|id, _| meshes.contains_key(id));
        (
            Self {
                authored_rev,
                non_scene_hash,
                geometry_assets_hash,
                materials_hash,
                world_hash,
                scene_struct_hash,
                dir: dir.to_path_buf(),
                namespace,
                document_id,
                frame_bits,
                subframe_bits,
                evaluation,
                base_scene: scene,
                snapshot,
                plan,
                skins_hash,
                worlds_hash,
                pose_hashes_valid: true,
                has_time_mods,
                meshes,
                polygons: empty_lazy_polygons(),
                cages,
                axes: axes.unwrap_or_default(),
                warnings,
            },
            new_meshes,
        )
    }
}

struct CachedReuse<'a> {
    meshes: &'a HashMap<Id, CachedMesh>,
    snapshot: Option<&'a Snapshot>,
    prev_geom: Option<&'a BTreeMap<Id, graph::H>>,
    cages: &'a HashMap<Id, Vec<[f32; 3]>>,
    axes: &'a HashMap<Id, usize>,
}

struct LoweredScene {
    scene: Scene,
    skins_hash: [u8; 32],
    worlds_hash: [u8; 32],
    has_time_mods: bool,
    mesh_meta: HashMap<Id, (u64, bool)>,
    polygons: HashMap<Id, Arc<PreviewPolygons>>,
    cage_updates: Vec<(Id, Option<Vec<[f32; 3]>>)>,
    axes: Option<HashMap<Id, usize>>,
    plan: Option<eval_plan::DependencyPlan>,
    reused_mesh_ids: HashSet<Id>,
    warnings: Vec<String>,
}

/// Assets rebuilt by `refresh_scene` (`surface::settings` + `apply_light_settings`)
/// plus motion blur (`BAMOT001`). Geometry-staged assets (`BAATTR*`, `BAHAIR*`,
/// `BACNR001`, `BALINK01`, `BALUV001`, `BAVDB002`) are NOT rebuilt by
/// `refresh_scene` and must survive frame/render-setting refreshes intact.
fn is_refresh_settings_asset(data: &[u8]) -> bool {
    [
        b"BALIT001" as &[u8],
        b"BALIT002",
        b"BACYC001",
        b"BAMOT001",
        b"BACAM001",
        b"BAVIEW01",
    ]
    .into_iter()
    .any(|magic| data.starts_with(magic))
}

fn is_settings_asset(data: &[u8]) -> bool {
    is_refresh_settings_asset(data)
        || [
            b"BAHAIR01" as &[u8],
            b"BAHAIR02",
            b"BAHAIR03",
            b"BACNR001",
            b"BALINK01",
            b"BALUV001",
            b"BAATTR01",
            b"BAATTR02",
            b"BAVDB002",
        ]
        .into_iter()
        .any(|magic| data.starts_with(magic))
}

fn is_material_asset(data: &[u8]) -> bool {
    [
        b"BASKY001",
        b"BACL0001",
        b"BACL0002",
        b"BACRV001",
        b"BAOSL001",
    ]
    .into_iter()
    .any(|magic| data.starts_with(magic))
}

fn is_rebuilt_asset(data: &[u8]) -> bool {
    is_settings_asset(data)
        || is_material_asset(data)
        || data.starts_with(b"BAPHAR01")
        || data.starts_with(b"BAPCLD01")
        || data.starts_with(b"BAPCLD02")
        || data.starts_with(b"BAINST01")
        || data.starts_with(b"BAORD001")
}

fn source_scene<'a>(blend: &'a Blend<'_>) -> Option<ba_data_abi::blend::Value<'a>> {
    blend
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| blend.ids("SC").next())
}

fn hash_block(hasher: &mut blake3::Hasher, block: &ba_data_abi::blend::Block, payload: &[u8]) {
    hasher.update(&block.code);
    hasher.update(&block.old.to_le_bytes());
    hasher.update(&(block.sdna as u64).to_le_bytes());
    hasher.update(&(block.count as u64).to_le_bytes());
    hasher.update(payload);
}

const CHANNEL_PATCHABLE: [&[u8; 4]; 6] = [
    b"OB\0\0", b"CA\0\0", b"LA\0\0", b"MA\0\0", b"WO\0\0", b"NT\0\0",
];

fn world_is_animated(blend: &Blend<'_>) -> bool {
    ["WO", "NT"]
        .into_iter()
        .any(|code| blend.ids(code).any(id_or_tree_has_adt))
}

fn apply_light_settings(blend: &Blend<'_>, scene: &mut Scene, object_id: &impl Fn(u64) -> Id) {
    scene
        .assets
        .0
        .retain(|_, data| !data.starts_with(b"BALIT001") && !data.starts_with(b"BALIT002"));
    surface::light_settings::sync_with_ids(blend, scene, object_id);
}

fn collect_idprop(value: ba_data_abi::blend::Value<'_>, out: &mut HashSet<u64>) {
    if !out.insert(value.old()) {
        return;
    }
    for child in value.list("data.group") {
        collect_idprop(child, out);
    }
    for field in ["data.pointer", "data.array"] {
        let old = value.ptr(field);
        if old != 0 {
            out.insert(old);
        }
    }
}

fn excluded_scene_data(scene: ba_data_abi::blend::Value<'_>) -> HashSet<u64> {
    let mut out = HashSet::new();
    for field in ["id.system_properties", "id.properties"] {
        let Some(root) = scene.follow(field) else {
            continue;
        };
        if root.ty() != "IDProperty" || root.int("type") != 6 {
            continue;
        }
        for item in root.list("data.group") {
            if item.ty() == "IDProperty"
                && matches!(item.string("name"), "cycles" | "cycles_curves")
            {
                collect_idprop(item, &mut out);
            }
        }
    }
    out
}

fn scene_frame(blend: &Blend<'_>) -> (i32, f32) {
    let Some(scene) = source_scene(blend) else {
        return (1, 0.);
    };
    let frame = scene
        .field("r")
        .map_or(1, |render| render.int("cfra") as i32);
    (frame, scene.float("r.subframe"))
}

fn frame_bits(blend: &Blend<'_>) -> (u32, u32) {
    let (frame, subframe) = scene_frame(blend);
    let frame_bits = (frame as f32).to_bits();
    let subframe_bits = if subframe == 0.0 {
        0
    } else {
        subframe.to_bits()
    };
    (frame_bits, subframe_bits)
}

fn time_modifier(kind: &str) -> bool {
    matches!(
        kind,
        "CLOTH"
            | "SOFT_BODY"
            | "SOFTBODY"
            | "FLUID"
            | "FLUID_SIM"
            | "DYNAMIC_PAINT"
            | "PARTICLE_SYSTEM"
            | "MESH_CACHE"
            | "MESH_SEQUENCE_CACHE"
            | "NODES"
            | "OCEAN"
            | "WAVE"
            | "BUILD"
            | "EXPLODE"
            | "GP_TIME"
            | "GP_NOISE"
    )
}

fn scene_has_time_mods(
    blend: &Blend<'_>,
    objects: &[ba_data_abi::blend::scene::Object],
    linked_nonempty: bool,
) -> bool {
    if linked_nonempty {
        return true;
    }
    if let Some(scene) = source_scene(blend)
        && scene
            .field("r")
            .is_some_and(|render| render.int("mode") & (1 << 14) != 0)
    {
        return true;
    }
    if objects
        .iter()
        .any(|object| object.modifiers.iter().any(|m| time_modifier(&m.kind)))
    {
        return true;
    }
    if scene_has_animated_shaders(blend) {
        return true;
    }
    if blend.ids("VO").any(|vol| vol.int("is_sequence") != 0) {
        return true;
    }
    if blend.ids("GP").next().is_some() {
        return true;
    }
    blend.ids("ME").any(|mesh| {
        mesh.ptr("key") != 0 && mesh.follow("key").is_some_and(|keys| keys.ptr("adt") != 0)
    })
}

fn id_or_tree_has_adt(id: ba_data_abi::blend::Value<'_>) -> bool {
    if id.field("adt").is_some() && id.ptr("adt") != 0 {
        return true;
    }
    id.follow("nodetree")
        .filter(|t| t.ty() == "bNodeTree")
        .is_some_and(|t| t.field("adt").is_some() && t.ptr("adt") != 0)
}

fn scene_has_animated_shaders(blend: &Blend<'_>) -> bool {
    ["MA", "WO", "LA", "NT", "CA"]
        .into_iter()
        .any(|code| blend.ids(code).any(id_or_tree_has_adt))
}

fn hash_mat4(hasher: &mut blake3::Hasher, matrix: Mat4) {
    for value in matrix.to_cols_array() {
        hasher.update(&value.to_bits().to_le_bytes());
    }
}

fn hash_affine(hasher: &mut blake3::Hasher, affine: graph::Affine) {
    for value in affine {
        hasher.update(&value.to_bits().to_le_bytes());
    }
}

fn hash_pose(hasher: &mut blake3::Hasher, pose: &rigs::Pose) {
    hash_mat4(hasher, pose.world);
    let mut bones: Vec<_> = pose.bones.iter().collect();
    bones.sort_unstable_by(|a, b| a.0.cmp(b.0));
    hasher.update(&(bones.len() as u64).to_le_bytes());
    for (name, value) in bones {
        let (matrix, length) = *value;
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hash_mat4(hasher, matrix);
        hasher.update(&length.to_bits().to_le_bytes());
    }
}

fn hash_worlds(
    worlds: &HashMap<u64, Mat4>,
    entities: &BTreeMap<Id, Entity>,
    objects: &[ba_data_abi::blend::scene::Object],
    namespace: Id,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut keys: Vec<_> = worlds.keys().copied().collect();
    keys.sort_unstable();
    hasher.update(&(keys.len() as u64).to_le_bytes());
    for old in keys {
        hasher.update(&old.to_le_bytes());
        hash_mat4(&mut hasher, worlds[&old]);
        if let Some(ent) = entities.get(&key(namespace, b"OB", old)) {
            hasher.update(&ent.visibility.to_le_bytes());
            hasher.update(&ent.flags.to_le_bytes());
        }
    }
    let mut raw: Vec<_> = objects
        .iter()
        .map(|o| (o.old, world_transform(o)))
        .collect();
    raw.sort_unstable_by_key(|(old, _)| *old);
    for (old, tf) in raw {
        hasher.update(&old.to_le_bytes());
        hash_affine(&mut hasher, tf);
    }
    *hasher.finalize().as_bytes()
}

fn hash_skins(skins: &HashMap<u64, Vec<[f32; 3]>>, poses: &HashMap<u64, rigs::Pose>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut keys: Vec<_> = skins.keys().copied().collect();
    keys.sort_unstable();
    hasher.update(&(keys.len() as u64).to_le_bytes());
    for key in keys {
        hasher.update(&key.to_le_bytes());
        let points = &skins[&key];
        hasher.update(&(points.len() as u64).to_le_bytes());
        for point in points {
            for value in point {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        }
    }
    let mut keys: Vec<_> = poses.keys().copied().collect();
    keys.sort_unstable();
    hasher.update(&(keys.len() as u64).to_le_bytes());
    for key in keys {
        hasher.update(&key.to_le_bytes());
        hash_pose(&mut hasher, &poses[&key]);
    }
    *hasher.finalize().as_bytes()
}

fn mesh_key_animated(blend: &Blend<'_>, mesh_old: u64) -> bool {
    blend
        .get(mesh_old)
        .filter(|value| value.ty() == "Mesh")
        .and_then(|value| value.follow("key"))
        .is_some_and(|keys| keys.ptr("adt") != 0)
}

fn object_mesh_data_old(blend: &Blend<'_>, object: &ba_data_abi::blend::scene::Object) -> u64 {
    blend
        .get(object.old)
        .map(|value| value.ptr("data"))
        .unwrap_or(object.data)
}

fn modifier_targets(blend: &Blend<'_>, object: &ba_data_abi::blend::scene::Object) -> Vec<u64> {
    const FIELDS: [&str; 12] = [
        "object",
        "target",
        "auxTarget",
        "mirror_ob",
        "offset_ob",
        "curve_ob",
        "object_from",
        "object_to",
        "map",
        "texture",
        "tar",
        "origin_ob",
    ];
    let mut targets = Vec::new();
    for modifier in &object.modifiers {
        if let Some(target) = modifier.target {
            targets.push(target);
        }
        let Some(raw) = blend.get(modifier.old) else {
            continue;
        };
        for field in FIELDS {
            let target = raw.ptr(field);
            if target != 0 {
                targets.push(target);
            }
        }
    }
    targets.sort_unstable();
    targets.dedup();
    targets
}

fn dep_time_dep(
    blend: &Blend<'_>,
    old: u64,
    objects: &HashMap<u64, &ba_data_abi::blend::scene::Object>,
    visited: &mut HashSet<u64>,
) -> bool {
    if !visited.insert(old) {
        return false;
    }
    let Some(object) = objects.get(&old) else {
        return false;
    };
    if object.modifiers.iter().any(|m| time_modifier(&m.kind)) {
        return true;
    }
    if mesh_key_animated(blend, object_mesh_data_old(blend, object)) {
        return true;
    }
    modifier_targets(blend, object)
        .into_iter()
        .any(|target| dep_time_dep(blend, target, objects, visited))
}

#[allow(clippy::too_many_arguments)]
fn dep_state_hash(
    blend: &Blend<'_>,
    old: u64,
    objects: &HashMap<u64, &ba_data_abi::blend::scene::Object>,
    worlds: &HashMap<u64, Mat4>,
    skins: &HashMap<u64, Vec<[f32; 3]>>,
    poses: &HashMap<u64, rigs::Pose>,
    visited: &mut HashSet<u64>,
    hasher: &mut blake3::Hasher,
) {
    if !visited.insert(old) {
        return;
    }
    hasher.update(&old.to_le_bytes());
    let Some(object) = objects.get(&old) else {
        return;
    };
    if let Some(world) = worlds.get(&old) {
        hash_mat4(hasher, *world);
    } else {
        hash_affine(hasher, world_transform(object));
    }
    if let Some(skin) = skins.get(&old) {
        hasher.update(&(skin.len() as u64).to_le_bytes());
        for point in skin {
            for value in point {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        }
    } else {
        hasher.update(&0u64.to_le_bytes());
    }
    if let Some(pose) = poses.get(&old) {
        hash_pose(hasher, pose);
    } else {
        hasher.update(&0u64.to_le_bytes());
    }
    for target in modifier_targets(blend, object) {
        if objects.contains_key(&target) {
            dep_state_hash(
                blend, target, objects, worlds, skins, poses, visited, hasher,
            );
        } else {
            hasher.update(&target.to_le_bytes());
        }
    }
}

/// Hash an ID block and every owned DATA block following it in the blend stream,
/// skipping only the ID list-link header (`id.next` / `id.prev`) and `runtime`
/// fields so adding unrelated IDs elsewhere in the document preserves the hash
/// while any inline-list or raw-buffer edit (modifiers, constraints, custom
/// attributes, node sockets, shape-key blocks) invalidates it deterministically.
fn hash_id_and_owned_data(
    hasher: &mut blake3::Hasher,
    blend: &Blend<'_>,
    id_old: u64,
    seen: &mut HashSet<u64>,
) {
    if id_old == 0 || !seen.insert(id_old) {
        return;
    }
    let Some(id_block) = blend.block(id_old) else {
        return;
    };
    let blocks = blend.blocks();
    let Ok(idx) = blocks.binary_search_by_key(&id_block.start, |b| b.start) else {
        return;
    };
    let id_payload = blend.payload(id_block);
    hasher.update(&id_block.code);
    hasher.update(&(id_block.sdna as u64).to_le_bytes());
    hasher.update(&(id_payload.len() as u64).to_le_bytes());
    if let Some(structure) = blend.dna().structure(id_block.sdna)
        && structure.size > 0
    {
        for field in &structure.fields {
            let name = blend.dna().field_name(field);
            if name == "id" || name == "runtime" {
                continue;
            }
            if let Some(bytes) = id_payload.get(field.offset..field.offset + field.size) {
                hasher.update(name.as_bytes());
                hasher.update(bytes);
            }
        }
    } else {
        let skip = blend
            .header()
            .pointer_size
            .saturating_mul(2)
            .min(id_payload.len());
        hasher.update(&id_payload[skip..]);
    }
    // Hash id.system_properties / id.properties pointer presence on ID header too
    if let Some(id_val) = blend.get(id_old) {
        for prop_ptr in ["id.properties", "id.system_properties", "key", "nodetree"] {
            let p = id_val.ptr(prop_ptr);
            hasher.update(&p.to_le_bytes());
            if (prop_ptr == "key" || prop_ptr == "nodetree") && p != 0 {
                hash_id_and_owned_data(hasher, blend, p, seen);
            }
        }
    }
    for data_block in &blocks[idx + 1..] {
        if data_block.code != *b"DATA" {
            break;
        }
        let data = blend.payload(data_block);
        hasher.update(&(data_block.sdna as u64).to_le_bytes());
        hasher.update(&(data_block.count as u64).to_le_bytes());
        hasher.update(&(data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
}

fn material_fingerprints(blend: &Blend<'_>, namespace: Id) -> HashMap<Id, [u8; 32]> {
    let mut out = HashMap::new();
    for material in blend.ids("MA") {
        let mut hasher = blake3::Hasher::new();
        let mut seen = HashSet::new();
        hash_id_and_owned_data(&mut hasher, blend, material.old(), &mut seen);
        out.insert(
            key(namespace, b"MA", material.old()),
            *hasher.finalize().as_bytes(),
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn simplify_subdiv_cap(blend: &Blend<'_>) -> Option<u32> {
    let scene = source_scene(blend)?;
    if scene.int("r.mode") & (1 << 24) == 0 {
        return None;
    }
    let field = if blend.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render {
        "r.simplify_subsurf_render"
    } else {
        "r.simplify_subsurf"
    };
    let cap = scene.field(field).map_or(0, |v| v.int("")).max(0);
    Some(cap.min(i64::from(u32::MAX)) as u32)
}

#[allow(clippy::too_many_arguments)]
fn mesh_input_hash(
    blend: &Blend<'_>,
    mesh_old: u64,
    id: Id,
    slots: &[Id],
    owner: Option<&ba_data_abi::blend::scene::Object>,
    objects: &HashMap<u64, &ba_data_abi::blend::scene::Object>,
    worlds: &HashMap<u64, Mat4>,
    skins: &HashMap<u64, Vec<[f32; 3]>>,
    poses: &HashMap<u64, rigs::Pose>,
    material_fps: &HashMap<Id, [u8; 32]>,
) -> (u64, bool) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&id);
    if let Some(cap) = simplify_subdiv_cap(blend) {
        hasher.update(&[1u8]);
        hasher.update(&cap.to_le_bytes());
    } else {
        hasher.update(&[0u8]);
    }
    hasher.update(&mesh_old.to_le_bytes());
    for slot in slots {
        hasher.update(slot);
        if let Some(fp) = material_fps.get(slot) {
            hasher.update(fp);
        } else {
            hasher.update(&[0u8; 32]);
        }
    }
    let mut seen = HashSet::new();
    hash_id_and_owned_data(&mut hasher, blend, mesh_old, &mut seen);
    let mut frame_sensitive = mesh_key_animated(blend, mesh_old);
    if let Some(owner) = owner {
        hash_id_and_owned_data(&mut hasher, blend, owner.old, &mut seen);
        let mut visited = HashSet::new();
        dep_state_hash(
            blend,
            owner.old,
            objects,
            worlds,
            skins,
            poses,
            &mut visited,
            &mut hasher,
        );
        // Visibility changes decide whether the evaluator runs the stack at all.
        hasher.update(
            &[
                owner.hide_viewport,
                owner.hide_render,
                owner.hide_select,
                owner.hide_camera,
                owner.holdout,
                owner.shadow_catcher,
                owner.visible,
                owner.visibility.viewport(),
                owner.visibility.render(),
            ]
            .map(u8::from),
        );
        hasher.update(&owner.duplicator_visibility_flag.to_le_bytes());
        hasher.update(&owner.transflag.to_le_bytes());
        frame_sensitive |= dep_time_dep(blend, owner.old, objects, &mut HashSet::new());
    }
    let digest = hasher.finalize();
    let hash = u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap());
    (hash, frame_sensitive)
}

fn tree_has_object_tex_coord(tree: &ba_data_abi::blend::material::NodeTree) -> bool {
    tree.nodes_of("ShaderNodeTexCoord").any(|coord| {
        coord.custom1 == 0
            && (coord.id != 0
                || coord.tex_coord().is_some_and(|c| {
                    !c.from_instancer
                        && c.object_name
                            .as_deref()
                            .is_some_and(|name| !name.is_empty())
                }))
    })
}

fn materials_frame_stable(blend: &Blend<'_>) -> bool {
    if blend.ids("VO").next().is_some() {
        return false;
    }
    if ["MA", "NT"]
        .into_iter()
        .any(|code| blend.ids(code).any(id_or_tree_has_adt))
    {
        return false;
    }
    for material in blend.materials() {
        if material.node_tree().is_some_and(tree_has_object_tex_coord) {
            return false;
        }
    }
    for group_val in blend.ids("NT").filter(|v| v.ty() == "bNodeTree") {
        let group_tree = ba_data_abi::blend::material::NodeTree::from_value(group_val);
        if tree_has_object_tex_coord(&group_tree) {
            return false;
        }
    }
    true
}

fn scene_pose(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    frame: f32,
) -> ([u8; 32], [u8; 32], bool) {
    let key = |domain: &[u8], address| key(namespace, domain, address);
    let source = source_scene(blend);
    let membership = source.and_then(members);
    let mut objects: Vec<_> = blend.objects().collect();
    let influences = animation::sample(blend, &mut objects, frame);
    let rigs::Sample {
        skins,
        poses,
        linked,
        cache_meshes,
        ..
    } = rigs::evaluate(blend, dir, &objects, frame);
    let mut probe = Scene::default();
    for object in &objects {
        if membership
            .as_ref()
            .is_some_and(|ids| !ids.contains(&object.old))
        {
            continue;
        }
        let id = key(b"OB", object.old);
        let mut entity = Entity::new(id);
        entity.visibility = visibility(object);
        entity.transform = world_transform(object);
        if matrix(entity.transform).determinant() == 0. {
            entity.visibility = 0;
            entity.transform = graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = object.matrix_world[3][i];
            }
        } else if entity.visibility == 0 {
            entity.flags |= Entity::AUTHORED_HIDDEN;
        }
        probe.entities.insert(id, entity);
    }
    constraints::solve(blend, &mut probe, &poses, &influences, &|old| {
        key(b"OB", old)
    });
    let worlds: HashMap<u64, Mat4> = objects
        .iter()
        .filter_map(|object| {
            probe
                .entities
                .get(&key(b"OB", object.old))
                .map(|entity| (object.old, matrix(entity.transform)))
        })
        .collect();
    (
        hash_worlds(&worlds, &probe.entities, &objects, namespace),
        hash_skins(&skins, &poses),
        !linked.is_empty() || !cache_meshes.is_empty(),
    )
}

#[allow(clippy::too_many_arguments)]
fn refresh_scene(
    blend: &Blend<'_>,
    base: &Scene,
    dir: &Path,
    namespace: Id,
    document_id: Id,
    frame_changed: bool,
) -> Result<Scene> {
    let mut scene = base.clone();
    let previous_fps = scene.fps;
    scene.document_id = document_id;
    scene.provenance = format!("ba-blend {}", blend.header().version);
    scene.color.ocio_digest = NULL;
    scene.color.linear_space = scene.resources.string("scene_linear")?;
    scene.color.display = scene.resources.string("sRGB")?;
    scene.color.view = scene.resources.string("AgX")?;
    scene.color.look = NULL;
    scene.color.exposure = 0.;
    scene.color.gamma = 1.;
    scene.render.width = 1920;
    scene.render.height = 1080;
    scene.render.samples = 1;
    scene.render.seed = 0;
    scene.render.shutter = [0., 0.];
    scene.frame = 1;
    scene.subframe = 0.;
    scene.fps = [24, 1];
    let previous_camera = scene.render.camera;
    scene.render.camera = [0; 16];
    let source = source_scene(blend);
    if let Some(scene_value) = source {
        scene.scene_id = key(namespace, b"SC", scene_value.old());
        if let Some(render) = scene_value.field("r") {
            scene.frame = render.int("cfra") as i32;
            let size = render.int("size").max(1);
            let dimension =
                |name| (render.int(name) * size / 100).clamp(1, i64::from(u32::MAX)) as u32;
            scene.render.width = dimension("xsch");
            scene.render.height = dimension("ysch");
            if render.int("frs_sec") > 0 {
                scene.fps = [
                    render.int("frs_sec") as u32 * 1000,
                    (render.float("frs_sec_base") * 1000.).max(1.) as u32,
                ];
            }
        }
        scene.subframe = scene_value.float("r.subframe");
        let active = scene_value.ptr("camera");
        if active != 0 {
            let candidate = key(namespace, b"OB", active);
            if scene.cameras.contains_key(&candidate) {
                scene.render.camera = candidate;
            }
        }
    }
    if scene.render.camera == [0; 16] && scene.cameras.contains_key(&previous_camera) {
        scene.render.camera = previous_camera;
    }
    let rebuild_motion = frame_changed || scene.fps != previous_fps;
    scene.assets.0.retain(|_, data| {
        if is_refresh_settings_asset(data.as_slice()) {
            !rebuild_motion && data.starts_with(b"BAMOT001")
        } else {
            true
        }
    });
    surface::settings(blend, &mut scene, dir)?;
    apply_light_settings(blend, &mut scene, &|old| key(namespace, b"OB", old));
    Ok(scene)
}

fn object_color_property(value: Option<ba_data_abi::blend::Value<'_>>) -> Option<[f32; 4]> {
    let value = value?;
    let field = value.field("color").or_else(|| value.field("col"))?;
    if field.bytes().len() != 16 {
        return None;
    }
    let color = field.floats::<4>("");
    color.iter().all(|v| v.is_finite()).then_some(color)
}

fn scalar_rgba(value: f32) -> Option<[f32; 4]> {
    value.is_finite().then_some([value, value, value, 1.0])
}

fn idprop_rgba(prop: ba_data_abi::blend::Value<'_>, endian: ba_data_abi::blend::Endian) -> Option<[f32; 4]> {
    let kind = prop.int("type");
    let scalar = |value: f32| scalar_rgba(value);
    match kind {
        1 => scalar(prop.int("data.val") as f32),
        2 => {
            let bytes: [u8; 4] = prop.field("data.val")?.bytes().get(..4)?.try_into().ok()?;
            scalar(endian.f32(bytes))
        }
        8 => {
            let first = prop.field("data.val")?.bytes();
            let second = prop.field("data.val2")?.bytes();
            let bytes: [u8; 8] = [first, second].concat().get(..8)?.try_into().ok()?;
            scalar(f64::from_bits(endian.u64(bytes)) as f32)
        }
        10 => scalar(if prop.int("data.val") != 0 { 1.0 } else { 0.0 }),
        5 => {
            let subtype = prop.int("subtype");
            let len = usize::try_from(prop.int("len")).ok()?;
            if len == 0 {
                return None;
            }
            let bytes = prop.data("data.pointer")?;
            let width = match subtype {
                1 | 2 => 4usize,
                8 => 8usize,
                10 => 1usize,
                _ => return None,
            };
            let needed = len.checked_mul(width)?;
            let slice = bytes.get(..needed)?;
            let sample = |raw: &[u8]| -> Option<f32> {
                match subtype {
                    1 => Some(endian.u32(raw.try_into().ok()?) as i32 as f32),
                    2 => Some(endian.f32(raw.try_into().ok()?)),
                    8 => Some(f64::from_bits(endian.u64(raw.try_into().ok()?)) as f32),
                    10 => Some(if raw.first().copied().unwrap_or(0) != 0 {
                        1.0
                    } else {
                        0.0
                    }),
                    _ => None,
                }
            };
            if len == 1 {
                return scalar(sample(slice)?);
            }
            let mut rgba = [0.0, 0.0, 0.0, 1.0];
            let count = len.min(4);
            for (i, slot) in rgba.iter_mut().enumerate().take(count) {
                let raw = slice.get(i * width..(i + 1) * width)?;
                let value = sample(raw)?;
                if !value.is_finite() {
                    return None;
                }
                *slot = value;
            }
            Some(rgba)
        }
        _ => None,
    }
}

fn idprop_lookup(id: ba_data_abi::blend::Value<'_>, name: &str) -> Option<[f32; 4]> {
    let endian = id.header().endian;
    for field in ["id.system_properties", "id.properties"] {
        let Some(root) = id.follow(field) else {
            continue;
        };
        if root.ty() != "IDProperty" || root.int("type") != 6 {
            continue;
        }
        for item in root.list("data.group") {
            if item.ty() == "IDProperty"
                && item.string("name") == name
                && let Some(value) = idprop_rgba(item, endian)
            {
                return Some(value);
            }
        }
    }
    None
}

fn object_property_rgba(id: ba_data_abi::blend::Value<'_>, name: &str) -> Option<[f32; 4]> {
    if id.ty() == "Object" {
        match name {
            "color" => {
                if let Some(color) = object_color_property(Some(id)) {
                    return Some(color);
                }
            }
            "pass_index" | "index" => {
                if let Some(field) = id.field("index").or_else(|| id.field("pass_index")) {
                    return scalar_rgba(field.int("") as f32);
                }
            }
            "location" => {
                if let Some(field) = id.field("loc").or_else(|| id.field("location")) {
                    let [x, y, z] = field.floats::<3>("");
                    if [x, y, z].iter().all(|v| v.is_finite()) {
                        return Some([x, y, z, 1.0]);
                    }
                    return None;
                }
            }
            "scale" => {
                if let Some(field) = id.field("scale").or_else(|| id.field("size")) {
                    let [x, y, z] = field.floats::<3>("");
                    if [x, y, z].iter().all(|v| v.is_finite()) {
                        return Some([x, y, z, 1.0]);
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    idprop_lookup(id, name)
}

fn property_from_objects(blend: &Blend<'_>, candidates: &[u64], name: &str) -> Option<[f32; 4]> {
    for &old in candidates {
        let Some(value) = blend.get(old) else {
            continue;
        };
        if let Some(rgba) = object_property_rgba(value, name) {
            return Some(rgba);
        }
    }
    None
}

fn decode_entity_attributes(scene: &Scene, hash: graph::H) -> Result<Vec<graph::Attribute>> {
    if hash == NULL {
        return Ok(Vec::new());
    }
    let bytes = scene
        .resources
        .bytes(hash)
        .context("missing entity attributes")?;
    ensure!(
        bytes.len().is_multiple_of(80),
        "entity attribute table length mismatch"
    );
    let mut attrs = Vec::with_capacity(bytes.len() / 80);
    for row in bytes.as_chunks::<80>().0 {
        attrs.push(graph::Attribute {
            name: row[0..32].try_into().expect("32 bytes"),
            domain: u16::from_le_bytes(row[32..34].try_into().expect("two bytes")),
            format: u16::from_le_bytes(row[34..36].try_into().expect("two bytes")),
            semantic: u16::from_le_bytes(row[36..38].try_into().expect("two bytes")),
            flags: u16::from_le_bytes(row[38..40].try_into().expect("two bytes")),
            count: u64::from_le_bytes(row[40..48].try_into().expect("eight bytes")),
            data: row[48..80].try_into().expect("32 bytes"),
        });
    }
    Ok(attrs)
}

fn attach_object_attributes(
    blend: &Blend<'_>,
    scene: &mut Scene,
    objects: &[ba_data_abi::blend::scene::Object],
    namespace: Id,
    dupli_order: &HashMap<u64, Vec<Id>>,
) -> Result<()> {
    let mut wanted_object = BTreeSet::new();
    let mut wanted_instancer = BTreeSet::new();
    for material in scene.materials.values() {
        for node in material.nodes.values() {
            if node.ty != "attribute" {
                continue;
            }
            let Some(ba_data_abi::scene_graph::shader::Value::Str(name)) = node.params.get("attribute")
            else {
                continue;
            };
            if let Some(prop) = name.strip_prefix(".cycles.obj.")
                && !prop.is_empty()
            {
                wanted_object.insert(name.clone());
            } else if let Some(prop) = name.strip_prefix(".cycles.inst.")
                && !prop.is_empty()
            {
                wanted_instancer.insert(name.clone());
            }
        }
    }
    if wanted_object.is_empty() && wanted_instancer.is_empty() {
        return Ok(());
    }
    let key = |domain: &[u8], old| key(namespace, domain, old);
    let mut base_object = HashMap::new();
    let mut by_name: HashMap<String, Vec<u64>> = HashMap::new();
    for o in objects {
        if !o.name.is_empty() {
            by_name.entry(o.name.clone()).or_default().push(o.old);
        }
        let entity = key(b"OB", o.old);
        if scene.entities.contains_key(&entity) {
            base_object.insert(entity, o.old);
        }
    }
    let mut instancer_of = HashMap::new();
    for (&instancer, ids) in dupli_order {
        for &id in ids {
            instancer_of.insert(id, instancer);
        }
    }
    let entity_ids: Vec<Id> = scene.entities.keys().copied().collect();
    for entity_id in entity_ids {
        let entity = scene
            .entities
            .get(&entity_id)
            .context("missing entity being attributed")?
            .clone();
        let is_instance = instancer_of.contains_key(&entity_id);
        let base = base_object.get(&entity_id).copied();
        let member = if let Some(base) = base {
            Some(base)
        } else if entity.name != NULL {
            let bytes = scene
                .resources
                .bytes(entity.name)
                .context("missing entity name")?;
            let name = crate::scene::decode_string(bytes, "entity name")?;
            by_name.get(&name).and_then(|candidates| {
                candidates
                    .iter()
                    .copied()
                    .find(|old| {
                        scene
                            .entities
                            .get(&key(b"OB", *old))
                            .is_some_and(|base| base.geometry == entity.geometry)
                    })
                    .or_else(|| candidates.first().copied())
            })
        } else {
            None
        };
        if base.is_none() && !is_instance {
            continue;
        }
        if !is_instance && entity.geometry == [0; 16] {
            let is_mesh = member
                .and_then(|old| blend.get(old))
                .is_some_and(|value| value.ty() == "Object" && value.int("type") == 1);
            if !is_mesh {
                continue;
            }
        }
        let instancer = instancer_of.get(&entity_id).copied().or(member);
        let member_data = member
            .and_then(|old| blend.get(old))
            .map(|value| value.ptr("data"))
            .filter(|&old| old != 0);
        let mut attrs = decode_entity_attributes(scene, entity.attrs)?;
        let mut changed = false;
        for wanted in &wanted_object {
            let Some(prop) = wanted.strip_prefix(".cycles.obj.") else {
                continue;
            };
            let mut candidates = Vec::new();
            if let Some(member) = member {
                candidates.push(member);
                if let Some(data) = member_data {
                    candidates.push(data);
                }
            }
            let Some(rgba) = property_from_objects(blend, &candidates, prop) else {
                continue;
            };
            let label = scene.resources.string(wanted)?;
            attrs.retain(|attr| attr.name != label);
            let data = scene.resources.raw(
                8,
                rgba.into_iter().flat_map(geometry::color_bytes).collect(),
            )?;
            attrs.push(graph::Attribute {
                name: label,
                domain: 9,
                format: 8,
                semantic: 0,
                flags: 0,
                count: 1,
                data,
            });
            changed = true;
        }
        for wanted in &wanted_instancer {
            let Some(prop) = wanted.strip_prefix(".cycles.inst.") else {
                continue;
            };
            let parent = instancer
                .and_then(|old| blend.get(old))
                .map(|value| value.ptr("parent"))
                .filter(|&old| old != 0);
            let mut objects_chain = Vec::new();
            let mut data_chain = Vec::new();
            for candidate in [instancer, parent, member].into_iter().flatten() {
                if !objects_chain.contains(&candidate) {
                    objects_chain.push(candidate);
                }
                if let Some(data) = blend
                    .get(candidate)
                    .map(|value| value.ptr("data"))
                    .filter(|&old| old != 0)
                    && !data_chain.contains(&data)
                {
                    data_chain.push(data);
                }
            }
            let mut candidates = objects_chain;
            for data in data_chain {
                if !candidates.contains(&data) {
                    candidates.push(data);
                }
            }
            let Some(rgba) = property_from_objects(blend, &candidates, prop) else {
                continue;
            };
            let label = scene.resources.string(wanted)?;
            attrs.retain(|attr| attr.name != label);
            let data = scene.resources.raw(
                8,
                rgba.into_iter().flat_map(geometry::color_bytes).collect(),
            )?;
            attrs.push(graph::Attribute {
                name: label,
                domain: 9,
                format: 8,
                semantic: 0,
                flags: 0,
                count: 1,
                data,
            });
            changed = true;
        }
        if changed {
            let attrs = scene.resources.attributes(&mut attrs)?;
            if let Some(entity) = scene.entities.get_mut(&entity_id) {
                entity.attrs = attrs;
            }
        }
    }
    Ok(())
}

fn lower(blend: &Blend<'_>, document_id: Id, namespace: Id, dir: &Path) -> Result<Scene> {
    Ok(lower_impl(
        blend,
        document_id,
        namespace,
        dir,
        None,
        None,
        false,
        false,
        false,
    )?
    .scene)
}

#[allow(clippy::too_many_arguments)]
fn lower_impl(
    blend: &Blend<'_>,
    document_id: Id,
    namespace: Id,
    dir: &Path,
    reuse: Option<&CachedReuse<'_>>,
    seed: Option<Scene>,
    preserve_materials: bool,
    collect_cache: bool,
    collect_polygons: bool,
) -> Result<LoweredScene> {
    let key = |domain: &[u8], address| key(namespace, domain, address);
    let seeded = seed.is_some();
    let mut warnings = Vec::new();
    let mut scene = match seed {
        Some(mut scene) => {
            scene.document_id = document_id;
            scene.provenance = format!("ba-blend {}", blend.header().version);
            scene.entities.clear();
            scene.meshes.clear();
            scene.cameras.clear();
            scene.lights.clear();
            scene.color.ocio_digest = NULL;
            scene.color.linear_space = scene.resources.string("scene_linear")?;
            scene.color.display = scene.resources.string("sRGB")?;
            scene.color.view = scene.resources.string("AgX")?;
            scene.color.look = NULL;
            scene.color.exposure = 0.;
            scene.color.gamma = 1.;
            scene.render.width = 1920;
            scene.render.height = 1080;
            scene.render.samples = 1;
            scene.render.seed = 0;
            scene.render.shutter = [0., 0.];
            scene.render.camera = [0; 16];
            scene.frame = 1;
            scene.subframe = 0.;
            scene.fps = [24, 1];
            scene.assets.0.retain(|_, data| {
                let data = data.as_slice();
                !is_rebuilt_asset(data) || (preserve_materials && is_material_asset(data))
            });
            scene
        }
        None => {
            let mut scene = Scene {
                document_id,
                provenance: format!("ba-blend {}", blend.header().version),
                ..Scene::default()
            };
            scene.color.view = scene.resources.string("AgX")?;
            scene
        }
    };
    if !preserve_materials {
        scene.materials.clear();
    }
    let source = source_scene(blend);
    let membership = source.and_then(members);
    let mut active = 0;
    let mut world = 0;
    if let Some(sc) = source {
        scene.scene_id = key(b"SC", sc.old());
        active = sc.ptr("camera");
        world = sc.ptr("world");
        if let Some(r) = sc.field("r") {
            scene.frame = r.int("cfra") as i32;
            let size = r.int("size").max(1);
            let dim = |k| (r.int(k) * size / 100).clamp(1, i64::from(u32::MAX)) as u32;
            scene.render.width = dim("xsch");
            scene.render.height = dim("ysch");
            if r.int("frs_sec") > 0 {
                scene.fps = [
                    r.int("frs_sec") as u32 * 1000,
                    (r.float("frs_sec_base") * 1000.).max(1.) as u32,
                ];
            }
        }
    }
    scene.subframe = source.map_or(0., |sc| sc.float("r.subframe"));
    let frame = scene.frame as f32 + scene.subframe;
    let world_animated = world_is_animated(blend);
    let mut objects: Vec<_> = blend.objects().collect();
    let influences = animation::sample(blend, &mut objects, frame);
    let rigs::Sample {
        skins,
        poses,
        linked,
        cache_meshes,
        cache_warnings,
    } = rigs::evaluate(blend, dir, &objects, frame);
    warnings.extend(cache_warnings);
    // Resolve instance bindings first. Decode one source mesh at a time,
    // sharing its polygon buffers across all object material overrides.
    let mut bindings = HashMap::<u64, BTreeMap<Id, Vec<Id>>>::new();
    let cameras: HashMap<_, _> = blend.cameras().map(|c| (c.old, c)).collect();
    let lights: HashMap<_, _> = blend.lights().map(|l| (l.old, l)).collect();
    let mut camera_objects = Vec::new();
    let mut light_objects = Vec::new();
    let mut evaluated = HashMap::new();
    for o in &objects {
        if membership.as_ref().is_some_and(|ids| !ids.contains(&o.old)) {
            continue;
        }
        let id = key(b"OB", o.old);
        let mut entity = Entity::new(id);
        if !o.name.is_empty() {
            entity.name = scene.resources.string(&o.name)?;
        }
        entity.visibility = visibility(o);
        // BSG1 transforms are evaluated world matrices. Keep parent links in
        // the authoring sidecar: Cycles consumes flattened instances.
        entity.transform = world_transform(o);
        if matrix(entity.transform).determinant() == 0. {
            // A zero-scale helper has no renderable volume. Preserve its
            // original authored transform in the sidecar.
            entity.visibility = 0;
            entity.transform = graph::IDENTITY;
            for i in 0..3 {
                entity.transform[i * 4 + 3] = o.matrix_world[3][i];
            }
        } else if entity.visibility == 0 {
            entity.flags |= Entity::AUTHORED_HIDDEN;
        }
        // BKE_object_visibility: Show Instancer off hides the emitter self,
        // not the evaluated mesh it contributes to object queries.
        let instancer_flag = if blend.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render {
            1 << 1
        } else {
            1
        };
        if o.modifiers.iter().any(|m| m.kind == "PARTICLE_SYSTEM")
            && o.duplicator_visibility_flag & instancer_flag == 0
        {
            entity.visibility = 0;
        }
        match o.ty {
            ObjectType::Mesh
                if linked.contains_key(&o.data)
                    || blend.get(o.data).is_some_and(|v| v.ty() == "Mesh") =>
            {
                let mut slots: Vec<Id> = o
                    .material_slots
                    .iter()
                    .map(|slot| key(b"MA", slot.material))
                    .collect();
                if slots.is_empty() {
                    slots.push(key(b"MA", 0));
                }
                for &slot in &slots {
                    scene
                        .materials
                        .entry(slot)
                        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
                }
                // Object-linked slots can differ for users of the same mesh.
                entity.geometry = if o.modifiers.iter().any(|m| m.show_render) {
                    let id = key(b"evaluated", o.old);
                    evaluated.insert(id, o);
                    id
                } else if o.material_slots.iter().any(|s| s.linked_to_object) {
                    override_geometry_key(namespace, o.data, &slots)
                } else {
                    key(b"ME", o.data)
                };
                bindings
                    .entry(o.data)
                    .or_default()
                    .entry(entity.geometry)
                    .or_insert(slots);
            }
            ObjectType::Camera if cameras.contains_key(&o.data) => {
                camera_objects.push((id, &cameras[&o.data]));
                if o.old == active || scene.render.camera == [0; 16] {
                    scene.render.camera = id;
                }
            }
            ObjectType::Mesh if blend.get(o.data).is_some_and(|v| v.ty() == "Curves") => {
                // `nonmesh::collect` omits empty or zero-radius Curves; surface
                // malformed or overflowing Curves data-blocks loudly instead of
                // dropping the object silently.
                ba_data_abi::blend::strands::try_render_proxy(blend, o.data)
                    .with_context(|| format!("Object '{}': invalid Curves data", o.name))?;
            }
            ObjectType::Light if entity.visibility != 0 && lights.contains_key(&o.data) => {
                light_objects.push((id, &lights[&o.data]));
            }
            ObjectType::PointCloud => {
                if let Some(geometry) = pointcloud_instances::prepare_instance_cloud(
                    blend,
                    namespace,
                    &mut scene,
                    &objects,
                    membership.as_ref(),
                    &mut bindings,
                    o,
                ) {
                    entity.geometry = geometry;
                }
            }
            _ => {}
        }
        scene.entities.insert(id, entity);
    }
    let unposed = constraints::solve(blend, &mut scene, &poses, &influences, &|old| {
        key(b"OB", old)
    });
    let worlds: HashMap<u64, Mat4> = objects
        .iter()
        .filter_map(|o| {
            scene
                .entities
                .get(&key(b"OB", o.old))
                .map(|e| (o.old, matrix(e.transform)))
        })
        .collect();
    if (!seeded || world_animated || !preserve_materials)
        && let Some(w) = blend.worlds().find(|w| w.old == world || source.is_none())
    {
        background(blend, &w, frame, &mut scene, dir, &mut warnings)?;
    }
    for (id, c) in camera_objects {
        let focus = c
            .focus_object
            .filter(|_| c.use_dof && c.focus_subtarget.is_empty())
            .and_then(|old| scene.entities.get(&key(b"OB", old)))
            .map(|e| matrix(e.transform));
        let pose = matrix(scene.entities[&id].transform);
        scene.cameras.insert(id, camera(id, c, pose, focus)?);
    }
    for (id, l_data) in light_objects {
        let pose = matrix(scene.entities[&id].transform);
        let l = lower_light_with_context(blend, id, l_data, pose, &mut scene, dir, &mut warnings)?;
        scene.lights.insert(id, l);
    }
    let nodes_context = eval::NodesContext::new(&objects, &skins, &worlds, &poses)
        .with_cache_meshes(&cache_meshes)
        .with_base_dir(dir);
    let authored_materials: Vec<_> = blend.materials().collect();
    let mut axes = HashMap::new();
    let recompute_axes = reuse.is_none() || !preserve_materials;
    if recompute_axes {
        for m in &authored_materials {
            let mut m = m.clone();
            if let Some(raw) = blend.get(m.old) {
                animation::sample_material(blend, raw, frame, &mut m);
            }
            let mut graph = surface::material_with_context(
                blend,
                &m,
                &mut scene,
                dir,
                Some(&worlds),
                true,
                &mut warnings,
            )
            .with_context(|| format!("material {}", m.name))?;
            let id = key(b"MA", m.old);
            if let Some(axis) = generated::lower(&m, &mut graph, &mut scene, &objects)? {
                axes.insert(id, axis);
            }
            scene.materials.insert(id, graph);
        }
    } else if let Some(cached) = reuse {
        axes = cached.axes.clone();
    }
    surface::settings(blend, &mut scene, dir)?;
    surface::shader_hair::stage_with_proxies(blend, &mut scene, &linked)?;
    apply_light_settings(blend, &mut scene, &|old| key(b"OB", old));
    let mut materials = std::mem::take(&mut scene.materials);
    surface::shader_attributes::stage_evaluated(
        blend,
        &mut materials,
        &authored_materials,
        &objects,
        membership.as_ref(),
        &skins,
        &nodes_context,
        &|domain, old| key(domain, old),
        &mut scene,
    );
    scene.materials = materials;
    for o in &objects {
        if o.ty != ObjectType::Mesh || membership.as_ref().is_some_and(|ids| !ids.contains(&o.old))
        {
            continue;
        }
        let slots: Vec<Id> = if o.material_slots.is_empty() {
            vec![key(b"MA", 0)]
        } else {
            o.material_slots
                .iter()
                .map(|slot| key(b"MA", slot.material))
                .collect()
        };
        let uses_object_info = slots.iter().any(|id| {
            scene
                .materials
                .get(id)
                .is_some_and(|m| m.nodes.values().any(|node| node.ty == "object_info"))
        });
        if uses_object_info
            && let Some(color) = object_color_property(blend.get(o.old))
            && color != [1.; 4]
            && color.iter().all(|v| v.is_finite())
        {
            let name = scene.resources.string("color")?;
            let data = scene.resources.raw(
                8,
                color.into_iter().flat_map(geometry::color_bytes).collect(),
            )?;
            let attrs = scene.resources.attributes(&mut [graph::Attribute {
                name,
                domain: 9,
                format: 8,
                semantic: 0,
                flags: 0,
                count: 1,
                data,
            }])?;
            if let Some(entity) = scene.entities.get_mut(&key(b"OB", o.old)) {
                entity.attrs = attrs;
            }
        }
    }
    let (worlds_hash, skins_hash, has_time_mods) = if collect_cache || reuse.is_some() {
        (
            hash_worlds(&worlds, &scene.entities, &objects, namespace),
            hash_skins(&skins, &poses),
            scene_has_time_mods(blend, &objects, !linked.is_empty()),
        )
    } else {
        ([0; 32], [0; 32], false)
    };
    let object_index: HashMap<u64, &ba_data_abi::blend::scene::Object> =
        objects.iter().map(|o| (o.old, o)).collect();
    let mut eval_cages: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
    let mut remaining = usize::MAX;
    let mut mesh_meta: HashMap<Id, (u64, bool)> = HashMap::new();
    let mut polygons: HashMap<Id, Arc<PreviewPolygons>> = HashMap::new();
    let mut cage_updates: Vec<(Id, Option<Vec<[f32; 3]>>)> = Vec::new();
    let material_fps = if collect_cache || reuse.is_some() {
        material_fingerprints(blend, namespace)
    } else {
        HashMap::new()
    };
    let mut used_meshes = HashSet::new();
    let mut reused_mesh_ids = HashSet::new();
    let mut reused_nonempty = HashSet::new();
    let mut reused_slots: HashMap<Id, &[Id]> = HashMap::new();
    let linked_meshes: Vec<_> = linked.into_values().collect();
    let mesh_sources = blend
        .ids("ME")
        .map(|id| (id.old(), None))
        .chain(linked_meshes.into_iter().map(|mesh| (mesh.old, Some(mesh))));
    for (mesh_old, predecoded) in mesh_sources {
        let Some(users) = bindings.remove(&mesh_old) else {
            if predecoded.is_none() && reuse.is_none() {
                blend
                    .mesh(mesh_old)
                    .with_context(|| format!("mesh {mesh_old}"))?;
            }
            continue;
        };
        let mut pending = Vec::new();
        for (id, slots) in users {
            let binding_id = id;
            let owner = evaluated.get(&binding_id).copied();
            let (input_hash, frame_sensitive) = if collect_cache || reuse.is_some() {
                mesh_input_hash(
                    blend,
                    mesh_old,
                    binding_id,
                    &slots,
                    owner,
                    &object_index,
                    &worlds,
                    &skins,
                    &poses,
                    &material_fps,
                )
            } else {
                (0, false)
            };
            if let Some(cached) = reuse
                && !collect_polygons
                && !frame_sensitive
                && let Some(cached_mesh) = cached.meshes.get(&binding_id)
                && cached_mesh.reusable
                && cached_mesh.input_hash == input_hash
                && cached
                    .prev_geom
                    .is_some_and(|geom| geom.contains_key(&binding_id))
            {
                if let Some(owner) = owner
                    && let Some(cage) = cached.cages.get(&binding_id)
                {
                    eval_cages.insert(owner.old, cage.clone());
                }
                if cached_mesh.has_indices {
                    reused_nonempty.insert(binding_id);
                }
                reused_slots.insert(binding_id, cached_mesh.slots.as_slice());
                if collect_cache {
                    mesh_meta.insert(binding_id, (input_hash, true));
                }
                used_meshes.insert(binding_id);
                reused_mesh_ids.insert(binding_id);
                continue;
            }
            pending.push((id, slots, owner, input_hash, frame_sensitive));
        }
        if pending.is_empty() {
            continue;
        }
        let mut mesh = match predecoded {
            Some(mesh) => mesh,
            None => blend
                .mesh(mesh_old)
                .with_context(|| format!("mesh {mesh_old}"))?,
        };
        if blend.get(mesh.old).is_some_and(|v| v.ptr("key") != 0)
            && pending
                .iter()
                .any(|(_, _, owner, _, _)| !owner.is_some_and(|o| skins.contains_key(&o.old)))
        {
            let locked_owner = pending
                .iter()
                .filter_map(|(_, _, owner, _, _)| *owner)
                .find(|o| {
                    blend
                        .get(o.old)
                        .is_some_and(|v| v.int("shapeflag") & 1 != 0)
                })
                .map_or(0, |o| o.old);
            match shapes::positions_for_object(blend, locked_owner, &mesh, frame) {
                Ok(positions) => {
                    mesh.positions = positions;
                    mesh.normals.clear();
                    mesh.custom_normals = None;
                }
                Err(error) => {
                    warnings.push(format!("Mesh '{}': shape keys failed: {error}", mesh.name))
                }
            }
        }
        for (mut id, slots, owner, input_hash, frame_sensitive) in pending {
            let binding_id = id;
            let mut eval_cage = None;
            let mut cacheable = true;
            let mut lowered_result = None;
            if let Some(owner_object) = evaluated.get(&id) {
                match eval::lower_in_with_cage_warnings(
                    blend,
                    &mut mesh,
                    owner_object,
                    &slots,
                    skins.get(&owner_object.old).cloned(),
                    &mut remaining,
                    &nodes_context,
                    Some(&mut eval_cage),
                    &mut warnings,
                ) {
                    Ok(result) => {
                        if let Some(cage) = &eval_cage {
                            eval_cages.insert(owner_object.old, cage.positions.clone());
                        }
                        if result.indices.is_empty()
                            && blend.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render
                        {
                            let particles = owner_object
                                .modifiers
                                .iter()
                                .any(|m| m.kind == "PARTICLE_SYSTEM");
                            if let Some(ent) = scene.entities.get_mut(&key(b"OB", owner_object.old))
                            {
                                ent.visibility = 0;
                                if !particles {
                                    ent.geometry = [0; 16];
                                }
                            }
                            if !particles {
                                continue;
                            }
                        }
                        lowered_result = Some(result);
                    }
                    Err(error) => warnings.push(format!(
                        "Object '{}': modifier stack failed: {error}",
                        owner_object.name
                    )),
                }
            }
            let mut lowered = if let Some(result) = lowered_result {
                result
            } else {
                // Reuse the original geometry when an unsupported stack
                // cannot produce a complete result for this instance.
                if let Some(owner_object) = evaluated.get(&id)
                    && !owner_object
                        .material_slots
                        .iter()
                        .any(|s| s.linked_to_object)
                {
                    id = key(b"ME", mesh.old);
                    cacheable = false;
                    scene
                        .entities
                        .get_mut(&key(b"OB", owner_object.old))
                        .context("missing mesh user")?
                        .geometry = id;
                }
                if used_meshes.contains(&id) {
                    continue;
                }
                geometry::lower(&mesh, slots).with_context(|| format!("mesh {}", mesh.name))?
            };
            // Cycles reads absent UV attributes as zero. The standalone
            // worker requires an explicit stream for every textured slot.
            if lowered.uv.is_empty()
                && lowered.slots.iter().any(|slot| {
                    let material = &scene.materials[slot];
                    material
                        .nodes
                        .values()
                        .any(|n| matches!(n.ty, "image_texture" | "normal_map"))
                        || material.links.iter().any(|link| link.out == "UV")
                })
            {
                lowered.uv.resize(lowered.indices.len() * 3, [0.; 2]);
            }
            generated::project(&mut lowered, &axes);
            let color_source = eval_cage.as_ref().unwrap_or(&mesh);
            if !color_source.colors.is_empty() {
                let default_color = blend.get(mesh.old).and_then(|raw| {
                    let render = raw.string("default_color_attribute");
                    if !render.is_empty() {
                        return Some(render);
                    }
                    let active = raw.string("active_color_attribute");
                    (!active.is_empty()).then_some(active)
                });
                geometry::colors_with_default(
                    color_source,
                    default_color,
                    &mut lowered,
                    &scene.materials,
                    &mut scene.resources,
                )?;
            }
            if collect_cache {
                let (hash, reusable) = if id == binding_id {
                    (input_hash, cacheable && !frame_sensitive)
                } else {
                    (0, false)
                };
                mesh_meta.insert(id, (hash, reusable));
                if reusable && owner.is_some() {
                    cage_updates.push((
                        binding_id,
                        eval_cage.as_ref().map(|cage| cage.positions.clone()),
                    ));
                }
            }
            if collect_polygons
                && color_source.positions.len() == lowered.positions.len()
                && color_source.face_offsets.len() >= 2
            {
                polygons.insert(
                    id,
                    Arc::new(PreviewPolygons {
                        vertex_count: color_source.positions.len(),
                        face_offsets: color_source.face_offsets.clone(),
                        corner_verts: color_source.corner_verts.clone(),
                        sharp_face: color_source.sharp_face.clone(),
                        material_indices: color_source.material_indices.clone(),
                    }),
                );
            }
            scene.meshes.insert(id, lowered);
            used_meshes.insert(id);
        }
    }
    ensure!(bindings.is_empty(), "unresolved mesh bindings");
    scene.meshes.retain(|id, _| used_meshes.contains(id));
    for o in &objects {
        let Some(raw) = blend.get(o.old) else {
            continue;
        };
        let partype = raw.int("partype") & 15;
        if !matches!(partype, 5 | 6) {
            continue;
        }
        let parent = raw.ptr("parent");
        let Some(verts) = eval_cages.get(&parent).or_else(|| skins.get(&parent)) else {
            continue;
        };
        let Some(&par_world) = worlds.get(&parent) else {
            continue;
        };
        let Some(parent_local) = animation::parent_local(blend, raw, frame) else {
            continue;
        };
        let get_v = |idx: i64| -> Option<Vec3> {
            usize::try_from(idx)
                .ok()
                .and_then(|i| verts.get(i))
                .copied()
                .map(Vec3::from)
        };
        let parmat = if partype == 5 {
            let Some(v1) = get_v(raw.int("par1")) else {
                continue;
            };
            Mat4::from_translation(par_world.transform_point3(v1))
        } else {
            let (Some(v1), Some(v2), Some(v3)) = (
                get_v(raw.int("par1")),
                get_v(raw.int("par2")),
                get_v(raw.int("par3")),
            ) else {
                continue;
            };
            let q = tri_to_quat(v1, v2, v3);
            let mut local_tri = Mat4::from_quat(q);
            local_tri.w_axis = ((v1 + v2 + v3) / 3.0).extend(1.0);
            par_world * local_tri
        };
        let solved = parmat * parent_local;
        if solved.is_finite()
            && solved.determinant() != 0.0
            && let Some(ent) = scene.entities.get_mut(&key(b"OB", o.old))
        {
            let cols = solved.to_cols_array_2d();
            ent.transform = std::array::from_fn(|i| cols[i % 4][i / 4]);
        }
    }
    let mut dupli_order: HashMap<u64, Vec<Id>> = HashMap::new();
    eval::particle_instances(
        blend,
        dir,
        &mut scene,
        &key,
        &objects,
        frame,
        &mut remaining,
        &nodes_context,
        &mut dupli_order,
        &reused_nonempty,
    )?;
    eval::nonmesh::render_instances_ordered(
        blend,
        dir,
        &mut scene,
        namespace,
        |old| !unposed.contains(&old),
        &mut dupli_order,
    )?;
    eval::particle_hair::stage(
        blend,
        dir,
        &mut scene,
        &objects,
        namespace,
        frame,
        &mut remaining,
        &nodes_context,
    )?;
    pointcloud_instances::stage(blend, namespace, &mut scene, &objects)?;
    grease_pencil::stage(
        blend,
        dir,
        &mut scene,
        &objects,
        membership.as_ref(),
        &worlds,
        &poses,
        document_id,
        namespace,
        frame,
        &mut used_meshes,
        &mut warnings,
    )?;
    attach_object_attributes(blend, &mut scene, &objects, namespace, &dupli_order)?;
    surface::shader_hair::stage_attributes(
        blend,
        &mut scene,
        &objects,
        &|old| key(b"OB", old),
        &reused_slots,
    )?;
    if blend.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render {
        let mut base_order = Vec::new();
        if let Some(sc) = source {
            let vl = sc
                .list("view_layers")
                .find(|vl| vl.int("flag") & 1 != 0)
                .or_else(|| sc.list("view_layers").next());
            if let Some(vl) = vl {
                for base in vl.list("object_bases") {
                    let ob = base.ptr("object");
                    if ob != 0 {
                        base_order.push(ob);
                    }
                }
            }
            if base_order.is_empty() {
                for base in sc.list("base") {
                    let ob = base.ptr("object");
                    if ob != 0 {
                        base_order.push(ob);
                    }
                }
            }
        }
        let mut seen_ob = std::collections::HashSet::new();
        let base_order_set: HashSet<u64> = base_order.iter().copied().collect();
        for o in &objects {
            if !base_order_set.contains(&o.old) {
                base_order.push(o.old);
            }
        }
        let mut ordered_ids = Vec::new();
        let mut seen_id = std::collections::HashSet::new();
        for ob_old in base_order {
            if !seen_ob.insert(ob_old) {
                continue;
            }
            let ob_id = key(b"OB", ob_old);
            if (scene.entities.contains_key(&ob_id) || scene.lights.contains_key(&ob_id))
                && seen_id.insert(ob_id)
            {
                ordered_ids.push(ob_id);
            }
            if let Some(duplis) = dupli_order.remove(&ob_old) {
                for did in duplis {
                    if seen_id.insert(did) {
                        ordered_ids.push(did);
                    }
                }
            }
        }
        if !ordered_ids.is_empty() && u32::try_from(ordered_ids.len()).is_ok() {
            let mut bytes = Vec::with_capacity(12 + ordered_ids.len() * 16);
            bytes.extend_from_slice(b"BAORD001");
            bytes.extend_from_slice(&(ordered_ids.len() as u32).to_le_bytes());
            for id in &ordered_ids {
                bytes.extend_from_slice(id);
            }
            let h = graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
            scene
                .assets
                .0
                .entry(h[..16].try_into().unwrap())
                .or_insert(bytes);
        }
    }
    polygons.retain(|id, _| used_meshes.contains(id));
    let plan = if collect_cache {
        Some(eval_plan::DependencyPlan::analyze(
            blend,
            &objects,
            &worlds,
            &scene,
            reuse.and_then(|r| r.snapshot),
            membership,
            namespace,
        ))
    } else {
        None
    };
    Ok(LoweredScene {
        scene,
        skins_hash,
        worlds_hash,
        has_time_mods,
        mesh_meta,
        polygons,
        cage_updates,
        axes: recompute_axes.then_some(axes),
        plan,
        reused_mesh_ids,
        warnings,
    })
}

fn build_snapshot_reusing(
    mut scene: Scene,
    prev_snapshot: Option<&Snapshot>,
    reused_mesh_ids: &HashSet<Id>,
) -> Result<Arc<Snapshot>> {
    if let Some(prev) = prev_snapshot
        && !reused_mesh_ids.is_empty()
        && let Ok(prev_geom) = prev.directory_hashes(prev.root_record().geometry)
    {
        let mut reused_meshes = BTreeMap::new();
        for &id in reused_mesh_ids {
            if let Some(&h) = prev_geom.get(&id) {
                reused_meshes.insert(id, h);
                scene.meshes.remove(&id);
            }
        }
        if !reused_meshes.is_empty() {
            let mut snap = scene.build_incremental(
                prev,
                &reused_meshes,
                &BTreeMap::new(),
                &BTreeMap::new(),
            )?;
            spill_snapshot_to_mmap(&mut snap);
            return Ok(Arc::new(snap));
        }
    }
    let mut snap = scene.build()?;
    spill_snapshot_to_mmap(&mut snap);
    Ok(Arc::new(snap))
}

fn lower_cached_snapshot(
    blend: &Blend<'_>,
    document_id: Id,
    namespace: Id,
    dir: &Path,
    cache: Option<&EvalCache>,
    authored_rev: Option<u64>,
) -> Result<(Arc<Snapshot>, Vec<String>, LazyPreviewPolygons)> {
    let Some(cache) = cache else {
        let lowered = lower_impl(
            blend,
            document_id,
            namespace,
            dir,
            None,
            None,
            false,
            false,
            false,
        )?;
        return Ok((
            {
                let mut snap = lowered.scene.build()?;
                spill_snapshot_to_mmap(&mut snap);
                Arc::new(snap)
            },
            lowered.warnings,
            empty_lazy_polygons(),
        ));
    };
    let evaluation = blend.evaluation();
    let (frame_bits, subframe_bits) = frame_bits(blend);
    let mut guard = cache.0.lock().unwrap_or_else(|error| error.into_inner());

    // Ultra-fast incremental frame-only path when `authored_rev` matches:
    // zero full-file hashing, zero static-object decoding, zero static-mesh cloning/hashing.
    if authored_rev.is_some()
        && let Some(cached) = guard.last.as_mut().and_then(Arc::get_mut)
        && cached.authored_rev == authored_rev
        && cached.dir.as_path() == dir
        && cached.namespace == namespace
        && cached.document_id == document_id
        && cached.evaluation == evaluation
    {
        if cached.frame_bits == frame_bits
            && cached.subframe_bits == subframe_bits
            && let Some(snap) = cached.snapshot.as_ref()
            && eval_plan::camera_and_cycles_unchanged(blend, dir, namespace, cached)
        {
            let snap = Arc::clone(snap);
            let warnings = cached.warnings.clone();
            let polygons = Arc::clone(&cached.polygons);
            guard.hits += 1;
            return Ok((snap, warnings, polygons));
        }
        if let Some((snap, warnings, polygons)) =
            eval_plan::lower_frame_incremental(blend, dir, namespace, document_id, cached)?
        {
            guard.hits += 1;
            return Ok((snap, warnings, polygons));
        }
    }

    let hashes = eval_plan::BlendHashes::compute(blend);
    let non_scene = hashes.non_scene;
    let geometry_assets = hashes.geometry_assets;
    let materials = hashes.materials;
    let world = hashes.world;
    let world_animated = world_is_animated(blend);
    let scene_struct = hashes.scene_struct;

    let identity_matches = |last: &CachedLower| {
        last.scene_struct_hash == scene_struct
            && last.dir.as_path() == dir
            && last.namespace == namespace
            && last.document_id == document_id
            && last.evaluation == evaluation
    };
    let exact = guard
        .last
        .as_ref()
        .is_some_and(|last| identity_matches(last) && last.non_scene_hash == non_scene);
    let reusable = !exact
        && guard.last.as_ref().is_some_and(|last| {
            identity_matches(last)
                && last.geometry_assets_hash == geometry_assets
                && (last.world_hash == world || world_animated)
        });
    if !exact && !reusable {
        let previous = guard.last.clone();
        let prev_snapshot = previous.as_ref().and_then(|p| p.snapshot.clone());
        let prev_geom = prev_snapshot
            .as_ref()
            .and_then(|s| s.directory_hashes(s.root_record().geometry).ok());
        let lowered = match previous.as_deref() {
            Some(last)
                if last.namespace == namespace
                    && last.document_id == document_id
                    && last.dir.as_path() == dir
                    && last.evaluation == evaluation =>
            {
                let reuse = CachedReuse {
                    meshes: &last.meshes,
                    snapshot: prev_snapshot.as_deref(),
                    prev_geom: prev_geom.as_ref(),
                    cages: &last.cages,
                    axes: &last.axes,
                };
                lower_impl(
                    blend,
                    document_id,
                    namespace,
                    dir,
                    Some(&reuse),
                    None,
                    false,
                    true,
                    false,
                )?
            }
            _ => lower_impl(
                blend,
                document_id,
                namespace,
                dir,
                None,
                None,
                false,
                true,
                false,
            )?,
        };
        let reused_mesh_ids = lowered.reused_mesh_ids.clone();
        let (mut cached, new_meshes) = CachedLower::from_lowered(
            lowered,
            previous.as_deref().map(|p| &p.meshes),
            authored_rev,
            None,
            non_scene,
            geometry_assets,
            materials,
            world,
            scene_struct,
            dir,
            namespace,
            document_id,
            frame_bits,
            subframe_bits,
            evaluation,
        );
        drop(previous);
        guard.last = None;
        let warnings = cached.warnings.clone();
        let polygons = Arc::clone(&cached.polygons);
        let mut scene_for_build = cached.base_scene.clone();
        scene_for_build.meshes = new_meshes;
        let snap =
            build_snapshot_reusing(scene_for_build, prev_snapshot.as_deref(), &reused_mesh_ids)?;
        cached.base_scene.resources.adopt_backing(&snap);
        cached.snapshot = Some(Arc::clone(&snap));
        guard.last = Some(Arc::new(cached));
        guard.misses += 1;
        return Ok((snap, warnings, polygons));
    }
    if exact
        && guard
            .last
            .as_ref()
            .is_some_and(|last| last.snapshot.is_some())
    {
        let last = Arc::clone(guard.last.as_ref().unwrap());
        let prev_snap = last.snapshot.clone();
        let all_mesh_ids: HashSet<Id> = last.meshes.keys().copied().collect();
        if last.frame_bits == frame_bits && last.subframe_bits == subframe_bits {
            let refreshed =
                refresh_scene(blend, &last.base_scene, dir, namespace, document_id, false)?;
            let warnings = last.warnings.clone();
            let polygons = Arc::clone(&last.polygons);
            let snap = build_snapshot_reusing(refreshed, prev_snap.as_deref(), &all_mesh_ids)?;
            drop(last);
            if let Some(cached) = guard.last.as_mut().and_then(Arc::get_mut) {
                cached.authored_rev = authored_rev;
                cached.snapshot = Some(Arc::clone(&snap));
            }
            guard.hits += 1;
            return Ok((snap, warnings, polygons));
        }
        if !last.has_time_mods && last.pose_hashes_valid {
            let (frame, subframe) = scene_frame(blend);
            let (worlds_hash, skins_hash, linked) =
                scene_pose(blend, dir, namespace, frame as f32 + subframe);
            if worlds_hash == last.worlds_hash && skins_hash == last.skins_hash && !linked {
                let refreshed =
                    refresh_scene(blend, &last.base_scene, dir, namespace, document_id, true)?;
                let warnings = last.warnings.clone();
                let polygons = Arc::clone(&last.polygons);
                let snap =
                    build_snapshot_reusing(refreshed.clone(), prev_snap.as_deref(), &all_mesh_ids)?;
                drop(last);
                if let Some(cached) = guard.last.as_mut().and_then(Arc::get_mut) {
                    cached.authored_rev = authored_rev;
                    cached.snapshot = Some(Arc::clone(&snap));
                    cached.frame_bits = frame_bits;
                    cached.subframe_bits = subframe_bits;
                    cached.base_scene.document_id = refreshed.document_id;
                    cached.base_scene.scene_id = refreshed.scene_id;
                    cached.base_scene.frame = refreshed.frame;
                    cached.base_scene.subframe = refreshed.subframe;
                    cached.base_scene.fps = refreshed.fps;
                    cached.base_scene.render = refreshed.render.clone();
                    cached.base_scene.color = refreshed.color.clone();
                    cached.base_scene.provenance = refreshed.provenance.clone();
                    cached
                        .base_scene
                        .assets
                        .0
                        .retain(|_, data| !is_refresh_settings_asset(data));
                    for (id, data) in &refreshed.assets.0 {
                        if is_refresh_settings_asset(data.as_slice()) {
                            cached.base_scene.assets.0.insert(*id, data.clone());
                        }
                    }
                }
                guard.hits += 1;
                return Ok((snap, warnings, polygons));
            }
        }
        drop(last);
    }
    let preserve_materials = materials_frame_stable(blend)
        && guard
            .last
            .as_ref()
            .is_some_and(|last| last.materials_hash == materials);
    let preserved_warnings = if preserve_materials {
        guard
            .last
            .as_ref()
            .map(|last| last.warnings.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let prev_snapshot = guard.last.as_ref().and_then(|l| l.snapshot.clone());
    let prev_geom = prev_snapshot
        .as_ref()
        .and_then(|s| s.directory_hashes(s.root_record().geometry).ok());
    let result = {
        let cached = guard
            .last
            .as_mut()
            .and_then(Arc::get_mut)
            .expect("unique cache entry");
        let seed = std::mem::take(&mut cached.base_scene);
        let reuse = CachedReuse {
            meshes: &cached.meshes,
            snapshot: prev_snapshot.as_deref(),
            prev_geom: prev_geom.as_ref(),
            cages: &cached.cages,
            axes: &cached.axes,
        };
        lower_impl(
            blend,
            document_id,
            namespace,
            dir,
            Some(&reuse),
            Some(seed),
            preserve_materials,
            true,
            false,
        )
    };
    let mut lowered = match result {
        Ok(lowered) => lowered,
        Err(error) => {
            guard.last = None;
            return Err(error);
        }
    };
    let mut warnings = preserved_warnings;
    for warning in &lowered.warnings {
        if !warnings.contains(warning) {
            warnings.push(warning.clone());
        }
    }
    let reused_mesh_ids = std::mem::take(&mut lowered.reused_mesh_ids);
    let cached = guard
        .last
        .as_mut()
        .and_then(Arc::get_mut)
        .expect("unique cache entry");
    let new_meshes = std::mem::take(&mut lowered.scene.meshes);
    cached.meshes = collect_cached_mesh_meta(
        &new_meshes,
        &lowered.mesh_meta,
        &reused_mesh_ids,
        Some(&cached.meshes),
    );
    cached.base_scene = lowered.scene;
    cached.base_scene.meshes.clear();
    cached.authored_rev = authored_rev;
    cached.plan = lowered.plan;
    cached.non_scene_hash = non_scene;
    cached.geometry_assets_hash = geometry_assets;
    cached.materials_hash = materials;
    cached.world_hash = world;
    cached.scene_struct_hash = scene_struct;
    cached.frame_bits = frame_bits;
    cached.subframe_bits = subframe_bits;
    cached.skins_hash = lowered.skins_hash;
    cached.worlds_hash = lowered.worlds_hash;
    cached.pose_hashes_valid = true;
    cached.has_time_mods = lowered.has_time_mods;
    cached.warnings = warnings.clone();
    for (id, cage) in lowered.cage_updates {
        match cage {
            Some(cage) => {
                cached.cages.insert(id, cage);
            }
            None => {
                cached.cages.remove(&id);
            }
        }
    }
    cached.cages.retain(|id, _| cached.meshes.contains_key(id));
    cached.polygons = empty_lazy_polygons();
    if let Some(axes) = lowered.axes {
        cached.axes = axes;
    }
    let mut scene_for_build = cached.base_scene.clone();
    scene_for_build.meshes = new_meshes;
    let snap = build_snapshot_reusing(scene_for_build, prev_snapshot.as_deref(), &reused_mesh_ids)?;
    cached.base_scene.resources.adopt_backing(&snap);
    cached.snapshot = Some(Arc::clone(&snap));
    let polygons = Arc::clone(&cached.polygons);
    guard.hits += 1;
    Ok((snap, warnings, polygons))
}

pub fn lower_existing_blend_cached(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    document_id: Id,
    cache: Option<&EvalCache>,
) -> Result<(Arc<Snapshot>, Vec<String>)> {
    let (snap, warnings, _polygons) =
        lower_cached_snapshot(blend, document_id, namespace, dir, cache, None)?;
    Ok((snap, warnings))
}

pub(crate) fn lower_existing_blend_cached_with_polygons_rev(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    document_id: Id,
    cache: Option<&EvalCache>,
    authored_rev: Option<u64>,
) -> Result<(Arc<Snapshot>, Vec<String>, LazyPreviewPolygons)> {
    lower_cached_snapshot(blend, document_id, namespace, dir, cache, authored_rev)
}

#[allow(dead_code)]
pub(crate) fn lower_existing_blend_cached_with_polygons(
    blend: &Blend<'_>,
    dir: &Path,
    namespace: Id,
    document_id: Id,
    cache: Option<&EvalCache>,
) -> Result<(Arc<Snapshot>, Vec<String>, LazyPreviewPolygons)> {
    lower_cached_snapshot(blend, document_id, namespace, dir, cache, None)
}

pub fn load_blend_bytes_cached(
    bytes: &[u8],
    dir: &Path,
    namespace: Option<Id>,
    document_id: Option<Id>,
    cache: Option<&EvalCache>,
) -> Result<LoadedBlend> {
    let blend = Blend::from_reader(bytes, usize::MAX)?;
    load_blend_cached_rev(blend, dir, namespace, document_id, cache, None)
}

pub(crate) fn load_blend_cached(
    blend: Blend<'static>,
    dir: &Path,
    namespace: Option<Id>,
    document_id: Option<Id>,
    cache: Option<&EvalCache>,
) -> Result<LoadedBlend> {
    load_blend_cached_rev(blend, dir, namespace, document_id, cache, None)
}

pub(crate) fn load_blend_cached_rev(
    blend: Blend<'static>,
    dir: &Path,
    namespace: Option<Id>,
    document_id: Option<Id>,
    cache: Option<&EvalCache>,
    authored_rev: Option<u64>,
) -> Result<LoadedBlend> {
    let (namespace, document_id) = derive_identity(&blend, namespace, document_id);
    let (original, warnings, polygons) = lower_existing_blend_cached_with_polygons_rev(
        &blend,
        dir,
        namespace,
        document_id,
        cache,
        authored_rev,
    )?;
    let revision = original.revision();
    Ok(LoadedBlend {
        revision,
        sidecar: BlendSidecar {
            blend: Arc::new(blend),
            namespace,
            document_id,
            dir: dir.to_path_buf(),
            original,
            warnings,
            polygons,
        },
    })
}

/// Pass `None` to construct a fresh 5.3 file. Edits to a supplied sidecar
/// are staged on a copy and installed by rename only after encoding succeeds.
pub fn save_store_to_blend<'a>(
    store: &impl BlendStore,
    revision: u64,
    sidecar: impl Into<Option<&'a BlendSidecar>>,
    out_path: impl AsRef<Path>,
) -> Result<()> {
    let snapshot = store.snapshot(revision).context("unknown revision")?;
    let bytes = if let Some(original) = sidecar.into() {
        patch(&snapshot, original)?
    } else {
        fresh(&snapshot)?
    };
    let path = out_path.as_ref();
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.persist(path)?;
    Ok(())
}

fn tri_to_quat(v1: Vec3, v2: Vec3, v3: Vec3) -> glam::Quat {
    let e1 = v2 - v1;
    let e2 = v3 - v1;
    let no_orig = e1.cross(e2).try_normalize().unwrap_or(Vec3::Z);
    let mut n = Vec3::new(no_orig.y, -no_orig.x, 0.0)
        .try_normalize()
        .unwrap_or(Vec3::ZERO);
    if n.x == 0.0 && n.y == 0.0 {
        n.x = 1.0;
    }
    let a1 = -0.5 * no_orig.z.clamp(-1.0, 1.0).acos();
    let q1 = glam::Quat::from_xyzw(n.x * a1.sin(), n.y * a1.sin(), 0.0, a1.cos());
    let imat = glam::Mat3::from_quat(q1).inverse();
    let mut vec = imat * (v2 - v1);
    vec.z = 0.0;
    let vec = vec.try_normalize().unwrap_or(Vec3::X);
    let a2 = 0.5 * vec.y.atan2(vec.x);
    let q2 = glam::Quat::from_xyzw(0.0, 0.0, a2.sin(), a2.cos());
    (q1 * q2).normalize()
}

fn matrix(t: graph::Affine) -> Mat4 {
    Mat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}
fn decompose(m: Mat4) -> Result<writer::Transform> {
    let (scale, q, p) = m.to_scale_rotation_translation();
    let (z, y, x) = q.to_euler(EulerRot::ZYX);
    let t = writer::Transform {
        location: p.to_array(),
        rotation: [x, y, z],
        scale: scale.to_array(),
    };
    let actual = ba_data_abi::blend::scene::mat4_from_trs(t.location, t.rotation, t.scale);
    ensure!(
        m.to_cols_array()
            .into_iter()
            .zip(actual.into_iter().flatten())
            .all(|(a, b)| (a - b).abs() <= 2e-5 * a.abs().max(1.)),
        "transform cannot be represented as Blender TRS"
    );
    Ok(t)
}

fn patch(s: &Snapshot, sidecar: &BlendSidecar) -> Result<Vec<u8>> {
    let original = &sidecar.original;
    let key = |domain: &[u8], address| key(sidecar.namespace, domain, address);
    ensure!(
        s.root_record().document_id == original.root_record().document_id,
        "wrong blend sidecar"
    );
    let mut blend = Blend::parse(sidecar.blend.as_bytes())?;
    if s.root() == original.root() {
        return Ok(blend.as_bytes().to_vec());
    }
    ensure!(
        scene::entities(s).count() == scene::entities(original).count(),
        "object list changed: realize instances or use a fresh export"
    );
    let root = s.root_record();
    let prior = original.root_record();
    ensure!(
        graph::Root {
            pages: prior.pages,
            geometry: prior.geometry,
            materials: prior.materials,
            ..root.clone()
        } == prior,
        "unsupported scene settings edit in sidecar"
    );
    ensure!(
        scene::ids(s, root.materials).eq(scene::ids(original, prior.materials)),
        "material list changed: use a fresh export"
    );
    let material_ids: HashSet<_> = sidecar
        .blend
        .ids("MA")
        .map(|m| key(b"MA", m.old()))
        .collect();
    for id in scene::ids(s, root.materials).filter(|id| !material_ids.contains(id)) {
        ensure!(
            original.material(id) == s.material(id),
            "edited synthetic material requires a fresh export"
        );
    }
    let mut meshes = BTreeMap::new();
    let mut off_scene_data = HashSet::new();
    for o in sidecar.blend.objects() {
        let id = key(b"OB", o.old);
        let Some(old) = original.entity(id) else {
            // Off-scene objects cannot be compensated with a new local
            // transform and have no independent edited mesh in this view.
            off_scene_data.insert(o.data);
            let parent = key(b"OB", o.parent_old);
            ensure!(
                original.entity(parent).map(|e| e.transform)
                    == s.entity(parent).map(|e| e.transform),
                "transform would move an off-scene child: use a fresh export"
            );
            continue;
        };
        let entity = s.entity(id).context("deleted object: use a fresh export")?;
        ensure!(
            (old.geometry == [0; 16]) == (entity.geometry == [0; 16])
                && Entity {
                    transform: old.transform,
                    geometry: old.geometry,
                    ..entity.clone()
                } == old,
            "unsupported object edit on {}",
            o.name
        );
        let parent = key(b"OB", o.parent_old);
        let parent_pose = |snapshot: &Snapshot| snapshot.entity(parent).map(|e| e.transform);
        // Never write the non-singular display proxy into an unedited
        // zero-scale child just because its authored parent moved.
        if matrix(world_transform(&o)).determinant() == 0. {
            ensure!(
                old.transform == entity.transform,
                "cannot edit a singular transform proxy"
            );
        } else if old.transform != entity.transform || parent_pose(s) != parent_pose(original) {
            ensure!(
                blend.get(o.old).unwrap().ptr("constraints.first") == 0,
                "cannot write evaluated transform to constrained object {}",
                o.name
            );
            let raw = blend.get(o.old).context("missing transform owner")?;
            ensure!(
                raw.ptr("adt") == 0 && raw.int("partype") & 15 != 7,
                "cannot write evaluated transform to animated or bone-parented object {}",
                o.name
            );
            let mut local = matrix(entity.transform);
            ensure!(
                o.parent_old == 0 || parent_pose(s).is_some(),
                "cannot reconstruct an off-scene parent transform"
            );
            if let Some(pose) = parent_pose(s) {
                let inv = blend.get(o.old).unwrap().floats::<16>("parentinv");
                let inverse = if inv == [0.; 16] {
                    Mat4::IDENTITY
                } else {
                    Mat4::from_cols_array(&inv)
                };
                local = (matrix(pose) * inverse).inverse() * local;
            }
            let t = decompose(local)?;
            blend.set_transform(o.old, t.location, t.rotation, t.scale)?;
            blend.set_rotation_mode(o.old, 1)?;
        }
        if old.geometry != [0; 16] {
            let view = s
                .mesh_view(entity.geometry)
                .context("missing replacement mesh")?;
            ensure!(
                original.mesh(old.geometry).unwrap().slots == view.record.slots,
                "material slot rebinding requires a fresh export"
            );
            // Evaluated vertices are not editable cage coordinates. A
            // transform-only save must not write them into a shared Mesh ID.
            if old.geometry == key(b"evaluated", o.old)
                || blend.get(o.data).is_some_and(|v| v.ptr("key") != 0)
            {
                ensure!(
                    original.mesh(old.geometry).as_ref() == Some(&view.record),
                    "editing evaluated geometry requires a fresh export"
                );
                continue;
            }
            if let Some(&(_, other)) = meshes.get(&o.data) {
                let a = s.mesh(other).context("missing shared mesh")?;
                ensure!(
                    graph::MeshRecord {
                        slots: view.record.slots,
                        ..a
                    } == view.record,
                    "divergent shared mesh users: use a fresh export"
                );
            } else {
                meshes.insert(o.data, (old.geometry, entity.geometry));
            }
        }
    }
    for o in blend.objects() {
        let id = key(b"OB", o.old);
        if original.entity(id).is_none() {
            continue;
        }
        let expected = s.entity(id).unwrap().transform;
        let parent = key(b"OB", o.parent_old);
        if expected == original.entity(id).unwrap().transform
            && (matrix(world_transform(&o)).determinant() == 0.
                || s.entity(parent).map(|e| e.transform)
                    == original.entity(parent).map(|e| e.transform))
        {
            continue;
        }
        ensure!(
            expected
                .iter()
                .enumerate()
                .all(|(i, x)| (o.matrix_world[i % 4][i / 4] - x).abs() <= 5e-5 * x.abs().max(1.)),
            "unsupported delta transform on {}",
            o.name
        );
    }
    for m in sidecar.blend.materials() {
        let id = key(b"MA", m.old);
        let before = original.material(id).context("unknown material")?;
        let after = s.material(id).context("removed material")?;
        if before != after {
            surface::patch(&mut blend, m.old, &before, &after)?;
        }
    }
    let mut replacements = Vec::new();
    for (address, (old, new)) in meshes {
        let before = original.mesh(old).unwrap();
        let after = s.mesh_view(new).unwrap();
        let current = &after.record;
        if before == *current {
            continue;
        }
        ensure!(
            !off_scene_data.contains(&address),
            "mesh shared with an off-scene object: use a fresh export"
        );
        ensure!(
            before.attrs == current.attrs && before.deform == current.deform,
            "unsupported mesh attribute or motion edit"
        );
        ensure!(
            before.positions != current.positions
                || before.indices != current.indices
                || before.uv != current.uv
                || before.tri_flags != current.tri_flags
                || before.tri_material != current.tri_material,
            "unsupported normals-only edit"
        );
        ensure!(
            current.tri_flags == before.tri_flags || after.tri_flags.iter().all(|f| *f <= 1),
            "unsupported triangle flag edit"
        );
        if before.positions != current.positions
            && before.normals == current.normals
            && before.flags == current.flags
            && before.vertices == current.vertices
            && before.indices == current.indices
            && before.tri_material == current.tri_material
            && before.tri_flags == current.tri_flags
            && before.uv == current.uv
        {
            ensure!(
                sidecar
                    .blend
                    .meshes()
                    .find_map(|m| match m {
                        Ok(m) if m.old == address => Some(Ok(m)),
                        Err(e) => Some(Err(e)),
                        _ => None,
                    })
                    .context("missing authored mesh")??
                    .custom_normals
                    .is_none(),
                "custom normals require explicit re-evaluation"
            );
            let positions: Vec<_> = (0..after.positions.len())
                .map(|i| after.position(i).unwrap())
                .collect();
            blend.set_positions(address, &positions)?;
        } else {
            replacements.push((address, after));
        }
    }
    let mut bytes = blend.as_bytes().to_vec();
    for (address, mesh) in replacements {
        bytes = topology::replace(bytes, address, &mesh)?;
        bytes = smooth::add_sharp_faces(bytes, address, mesh.tri_flags)?;
    }
    Ok(bytes)
}

fn fresh(s: &Snapshot) -> Result<Vec<u8>> {
    let mut out = writer::Scene::default();
    out.world_color = out.world_color.map(|c| c * s.world().strength);
    if let Some(bytes) = s.bytes(s.world().shader) {
        let strings = s
            .bytes(bytes[32..64].try_into()?)
            .context("missing background strings")?;
        let graph = MaterialGraph::decode(bytes, strings)?;
        if let Some(node) = graph.nodes.values().find(|n| n.ty == "background_shader")
            && let Some(graph::shader::Value::F3(color)) = node.params.get("color")
            && let Some(graph::shader::Value::F32(strength)) = node.params.get("strength")
        {
            out.world_color = color.map(|c| c * strength * s.world().strength);
        }
    }
    let mut slots = BTreeMap::new();
    for (index, id) in scene::ids(s, s.root_record().materials).enumerate() {
        slots.insert(id, i32::try_from(index)?);
        out.materials.push(surface::fresh(
            format!("Material.{index:03}"),
            &s.material(id).unwrap(),
        )?);
    }
    if let Some(c) = s.camera(s.render_settings().camera).or_else(|| {
        scene::ids(s, s.root_record().cameras)
            .next()
            .and_then(|id| s.camera(id))
    }) {
        out.camera = decompose(matrix(s.entity(c.entity).unwrap().transform))?;
        out.lens = c.lens_mm;
    }
    if let Some(id) = scene::ids(s, s.root_record().lights).next() {
        let light = s.light(id).unwrap();
        out.light = decompose(matrix(s.entity(light.entity).unwrap().transform))?;
        out.light_color = light.rgb;
        out.energy = light.energy;
    } else {
        out.energy = 0.;
    }
    let mut shading = Vec::new();
    let mut names = HashSet::from(["Camera".to_string(), "Light".to_string()]);
    for e in scene::entities(s).filter(|e| e.geometry != [0; 16] && e.visibility != 0) {
        shading.push(s.mesh_view(e.geometry).unwrap().tri_flags);
        let m = s.mesh_view(e.geometry).unwrap();
        let effective = s
            .bytes(e.override_slots)
            .map_or(m.slots, |b| b.as_chunks::<16>().0);
        let slot_map: Vec<_> = effective.iter().map(|id| slots[id]).collect();
        let mut name = s
            .bytes(e.name)
            .and_then(|b| std::str::from_utf8(b.get(8..)?).ok())
            .filter(|n| !n.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Mesh.{:032x}", u128::from_be_bytes(e.id)));
        name.truncate(name.floor_char_boundary(63));
        if !names.insert(name.clone()) {
            let base = format!("Mesh.{:032x}", u128::from_be_bytes(e.id));
            name = base.clone();
            let mut i = 1;
            while !names.insert(name.clone()) {
                name = format!("{base}.{i}");
                i += 1;
            }
        }
        out.meshes.push(writer::MeshObject {
            name,
            transform: decompose(matrix(e.transform))?,
            geometry: geometry::fresh(&m, &slot_map)?,
        });
    }
    let mut bytes = out.encode(Compression::Raw)?;
    let addresses = Blend::parse(&bytes)?
        .ids("ME")
        .map(|v| v.old())
        .collect::<Vec<_>>();
    for (address, flags) in addresses.into_iter().zip(shading) {
        bytes = smooth::add_sharp_faces(bytes, address, flags)?;
    }
    Ok(bytes)
}

/// Rendering overrides for the studio writer, whose template otherwise has
/// fixed resolution and frame rate. Only patch these fields on a freshly
/// generated document; arbitrary input SDNA never supplies write offsets.
pub fn studio_bytes(
    path: &Path,
    settings: &serde_json::Value,
    compressed: bool,
) -> Result<Vec<u8>> {
    let mut file = Blend::from_reader(File::open(path)?, usize::MAX)?;
    for (key, field) in [
        ("width", "r.xsch"),
        ("height", "r.ysch"),
        ("fps", "r.frs_sec"),
        ("samples", "eevee.taa_render_samples"),
    ] {
        let Some(number) = settings[key].as_u64() else {
            continue;
        };
        let (id, start, len) = {
            let scene = file.ids("SC").next().context("missing studio scene")?;
            let value = scene
                .field(field)
                .context("missing studio render setting")?;
            (scene.old(), value.offset(), value.bytes().len())
        };
        ensure!(
            matches!(len, 2 | 4) && number < (1u64 << (len * 8 - 1)),
            "invalid {key}"
        );
        file.data_mut(id)?[start..start + len].copy_from_slice(&number.to_le_bytes()[..len]);
    }
    // The schema template requires camera and light IDs. Keep absent
    // devices hidden and unselectable; importing this exact template
    // restores their absence instead of fabricating two authored objects.
    for name in settings["placeholders"].as_array().into_iter().flatten() {
        let id = file
            .objects()
            .find(|o| name == &o.name)
            .context("missing studio device")?
            .old;
        let (offset, len) = {
            let field = file
                .get(id)
                .and_then(|v| {
                    v.field("visibility_flag")
                        .or_else(|| v.field("restrictflag"))
                })
                .context("missing visibility")?;
            (field.offset(), field.bytes().len())
        };
        ensure!(matches!(len, 1 | 2 | 4), "unexpected visibility size");
        file.data_mut(id)?[offset..offset + len].copy_from_slice(&7u32.to_le_bytes()[..len]);
    }
    Ok(file.to_bytes(if compressed {
        Compression::Zstd
    } else {
        Compression::Raw
    })?)
}

/// Evaluate world matrices for `targets` at each frame in `frames` directly
/// from the parsed `.blend` document without flushing the document, lowering
/// to a BSG1 snapshot, skinning meshes, or evaluating unrelated `ba_actor`s.
///
/// Only the transitive dependency closure (parents, constraint targets, and
/// armatures referenced by bone parenting or constraint subtargets) is
/// evaluated. Returns one entry per target in `targets` order; `None` means the
/// object does not exist or is not a member of the active scene.
pub fn sample_object_world_matrices(
    blend: &Blend<'_>,
    dir: &Path,
    targets: &[u64],
    frames: &[f32],
) -> Vec<Option<Vec<Mat4>>> {
    if targets.is_empty() {
        return Vec::new();
    }
    let membership = source_scene(blend).and_then(members);
    let in_scene = |old: u64| membership.as_ref().is_none_or(|ids| ids.contains(&old));

    let mut closure = HashSet::new();
    let mut stack = Vec::with_capacity(targets.len());
    for &old in targets {
        if in_scene(old) && closure.insert(old) {
            stack.push(old);
        }
    }
    let mut needed_rigs = BTreeSet::new();
    let mut needs_constraints = false;
    let mut vertex_parents = BTreeSet::new();
    let mut any_action = false;
    while let Some(old) = stack.pop() {
        let Some(raw) = blend.get(old) else {
            continue;
        };
        if raw.ty() != "Object" {
            continue;
        }
        if !any_action
            && let Some(data) = ba_anim::action::anim_data(raw)
            && (data.action != 0 || !data.tracks.is_empty())
        {
            any_action = true;
        }
        let parent = raw.ptr("parent");
        if parent != 0 {
            let partype = raw.int("partype") & 15;
            if partype == 7 && !raw.string("parsubstr").is_empty() {
                needs_constraints = true;
                needed_rigs.insert(parent);
            } else if matches!(partype, 5 | 6) {
                vertex_parents.insert(parent);
            }
            if closure.insert(parent) {
                stack.push(parent);
            }
        }
        if raw.ptr("constraints.first") != 0 {
            needs_constraints = true;
            if let Some(list) = constraints::constraint_targets(raw) {
                for target in list {
                    if target != 0 && closure.insert(target) {
                        stack.push(target);
                    }
                }
            }
            for con in raw.list("constraints") {
                if let Some(data) = con.follow("data")
                    && !data.string("subtarget").is_empty()
                    && data.ptr("tar") != 0
                {
                    let tar = data.ptr("tar");
                    needed_rigs.insert(tar);
                    if closure.insert(tar) {
                        stack.push(tar);
                    }
                }
            }
        }
    }

    let mut base_objects = Vec::with_capacity(closure.len());
    for &old in &closure {
        if let Some(obj) = blend.object(old) {
            base_objects.push(obj);
        }
    }
    let present: HashSet<u64> = base_objects
        .iter()
        .map(|o| o.old)
        .filter(|&old| in_scene(old))
        .collect();
    let mut results: Vec<Option<Vec<Mat4>>> = targets
        .iter()
        .map(|old| {
            present
                .contains(old)
                .then(|| Vec::with_capacity(frames.len()))
        })
        .collect();
    if frames.is_empty() || present.is_empty() {
        return results;
    }

    let owned_actions = any_action.then(|| {
        let actions: Vec<_> = blend.actions().collect();
        let stacks = ba_anim::fmodifier::stacks(blend, &actions);
        (actions, stacks)
    });
    let cached_actions = owned_actions
        .as_ref()
        .map(|(actions, stacks)| (actions.as_slice(), stacks));

    let mut bone_rigs = rigs::BoneRigs::prepare(blend, dir, &base_objects, &needed_rigs);

    // Pre-fetch static or actor-driven parent vertices only when vertex parenting
    // is actually used in the target closure.
    let mut static_parent_verts: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
    let mut dynamic_parent_verts: HashSet<u64> = HashSet::new();
    let mut actor_parent_ids: Vec<u64> = Vec::new();
    for &parent in &vertex_parents {
        let Some(raw) = blend.get(parent) else {
            continue;
        };
        let is_actor = crate::dom::frame_data::binding(raw).is_some()
            || (raw.ptr("parent") != 0
                && blend
                    .get(raw.ptr("parent"))
                    .is_some_and(|p| crate::dom::frame_data::binding(p).is_some()));
        if is_actor {
            actor_parent_ids.push(parent);
            continue;
        }
        let Some(obj) = base_objects.iter().find(|o| o.old == parent) else {
            continue;
        };
        if obj.ty != ObjectType::Mesh || obj.data == 0 {
            continue;
        }
        let has_mods = obj
            .modifiers
            .iter()
            .any(|m| m.show_render && m.kind != "COLLISION" && m.kind != "PARTICLE_SYSTEM");
        let has_keys = blend
            .get(object_mesh_data_old(blend, obj))
            .is_some_and(|v| v.ptr("key") != 0);
        if has_mods || has_keys {
            dynamic_parent_verts.insert(parent);
        } else if let Ok(mesh) = blend.mesh(object_mesh_data_old(blend, obj)) {
            static_parent_verts.insert(parent, mesh.positions);
        }
    }
    let actor_samples = if actor_parent_ids.is_empty() {
        Vec::new()
    } else {
        crate::dom::frame_data::sample_targets(blend, &actor_parent_ids, frames).unwrap_or_default()
    };

    let temp_id = |old: u64| -> Id {
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&old.to_le_bytes());
        id[8] = 0x43;
        id
    };
    let normalize_affine = |object: &Object| -> graph::Affine {
        let mut t = world_transform(object);
        if matrix(t).determinant() == 0. {
            t = graph::IDENTITY;
            for i in 0..3 {
                t[i * 4 + 3] = object.matrix_world[3][i];
            }
        }
        t
    };

    let mut worlds: HashMap<u64, Mat4> = HashMap::with_capacity(base_objects.len());
    for (frame_idx, &frame) in frames.iter().enumerate() {
        let mut objects = base_objects.clone();
        let influences = animation::sample_actions(blend, &mut objects, frame, cached_actions);
        worlds.clear();
        if needs_constraints {
            let targets: Vec<u64> = needed_rigs.iter().copied().collect();
            let sampled_bones = crate::dom::frame_data::sample_bones_for(blend, &targets, frame);
            let poses = bone_rigs.evaluate(frame, &sampled_bones);
            let mut probe = Scene::default();
            let whole = frame.floor();
            probe.frame = whole as i32;
            probe.subframe = frame - whole;
            for object in &objects {
                if !in_scene(object.old) {
                    continue;
                }
                let id = temp_id(object.old);
                let mut entity = Entity::new(id);
                entity.transform = normalize_affine(object);
                probe.entities.insert(id, entity);
            }
            constraints::solve(blend, &mut probe, &poses, &influences, &temp_id);
            for object in &objects {
                if let Some(entity) = probe.entities.get(&temp_id(object.old)) {
                    worlds.insert(object.old, matrix(entity.transform));
                }
            }
        } else {
            for object in &objects {
                if in_scene(object.old) {
                    worlds.insert(object.old, matrix(normalize_affine(object)));
                }
            }
        }

        if !vertex_parents.is_empty() {
            let mut eval_verts: HashMap<u64, Vec<[f32; 3]>> = HashMap::new();
            for &parent in &dynamic_parent_verts {
                if let Ok(mesh) = evaluate_polygon_mesh_at(blend, dir, parent, Some(frame)) {
                    eval_verts.insert(parent, mesh.positions);
                }
            }
            let actor_frame = actor_samples.get(frame_idx);
            for object in &objects {
                let Some(raw) = blend.get(object.old) else {
                    continue;
                };
                let partype = raw.int("partype") & 15;
                if !matches!(partype, 5 | 6) {
                    continue;
                }
                let parent = raw.ptr("parent");
                let verts: Option<&[[f32; 3]]> = actor_frame
                    .and_then(|s| s.get(&parent))
                    .map(|v| v.as_slice())
                    .or_else(|| eval_verts.get(&parent).map(Vec::as_slice))
                    .or_else(|| static_parent_verts.get(&parent).map(Vec::as_slice));
                let (Some(verts), Some(&par_world), Some(parent_local)) = (
                    verts,
                    worlds.get(&parent),
                    animation::parent_local(blend, raw, frame),
                ) else {
                    continue;
                };
                let get_v = |idx: i64| -> Option<Vec3> {
                    usize::try_from(idx)
                        .ok()
                        .and_then(|i| verts.get(i))
                        .copied()
                        .map(Vec3::from)
                };
                let parmat = if partype == 5 {
                    let Some(v1) = get_v(raw.int("par1")) else {
                        continue;
                    };
                    Mat4::from_translation(par_world.transform_point3(v1))
                } else {
                    let (Some(v1), Some(v2), Some(v3)) = (
                        get_v(raw.int("par1")),
                        get_v(raw.int("par2")),
                        get_v(raw.int("par3")),
                    ) else {
                        continue;
                    };
                    let q = tri_to_quat(v1, v2, v3);
                    let mut local_tri = Mat4::from_quat(q);
                    local_tri.w_axis = ((v1 + v2 + v3) / 3.0).extend(1.0);
                    par_world * local_tri
                };
                let solved = parmat * parent_local;
                if solved.is_finite() && solved.determinant() != 0.0 {
                    worlds.insert(object.old, solved);
                }
            }
        }

        for (&old, slot) in targets.iter().zip(results.iter_mut()) {
            if let Some(out) = slot
                && let Some(&m) = worlds.get(&old)
            {
                out.push(m);
            }
        }
    }
    results
}

/// Evaluate a single mesh object's active modifier stack and return its
/// evaluated polygon mesh (preserving quads/ngons and attributes before BSG1
/// triangulation). Says why when the object is not a mesh or its stack cannot
/// produce a polygon mesh.
pub fn evaluate_polygon_mesh(
    blend: &Blend<'_>,
    dir: &Path,
    object_old: u64,
) -> Result<ba_data_abi::blend::mesh::Mesh> {
    evaluate_polygon_mesh_at(blend, dir, object_old, None)
}

/// Like [`evaluate_polygon_mesh`], optionally overriding the evaluated frame
/// without mutating the document.
/// Fast batch evaluation of a modifier-free mesh object's shape-key vertex
/// positions across `frames` without evaluating unrelated scene rigs or
/// re-parsing the mesh and shape-key blocks on every frame.
pub fn sample_shape_key_positions(
    blend: &Blend<'_>,
    object_old: u64,
    frames: &[f32],
) -> Result<Vec<Vec<[f32; 3]>>> {
    let owner = blend
        .objects()
        .find(|o| o.old == object_old)
        .context("missing object")?;
    if owner.ty != ObjectType::Mesh || owner.data == 0 {
        anyhow::bail!("the object has no mesh");
    }
    let mesh = blend.mesh(object_mesh_data_old(blend, &owner))?;
    shapes::positions_batch_for_object(blend, owner.old, &mesh, frames)
}

pub fn evaluate_polygon_mesh_at(
    blend: &Blend<'_>,
    dir: &Path,
    object_old: u64,
    frame_override: Option<f32>,
) -> Result<ba_data_abi::blend::mesh::Mesh> {
    let source = source_scene(blend);
    let frame = frame_override.unwrap_or_else(|| {
        source
            .and_then(|sc| sc.field("r"))
            .map_or(1.0, |r| r.int("cfra") as f32 + r.float("subframe"))
    });
    let mut objects: Vec<_> = blend.objects().collect();
    let _ = animation::sample(blend, &mut objects, frame);
    let rigs::Sample { skins, poses, .. } = rigs::evaluate(blend, dir, &objects, frame);
    let mut worlds: HashMap<u64, Mat4> = HashMap::with_capacity(objects.len());
    for o in &objects {
        worlds.insert(o.old, matrix(world_transform(o)));
    }
    let owner = (objects.iter().find(|o| o.old == object_old)).context("missing object")?;
    if owner.ty != ObjectType::Mesh || owner.data == 0 {
        anyhow::bail!("the object has no mesh");
    }
    let mut mesh = blend.mesh(object_mesh_data_old(blend, owner))?;
    let skin = skins.get(&owner.old).cloned();
    if skin.is_none()
        && blend.get(mesh.old).is_some_and(|v| v.ptr("key") != 0)
        && let Ok(positions) = shapes::positions_for_object(blend, owner.old, &mesh, frame)
    {
        mesh.positions = positions;
        mesh.normals.clear();
        mesh.custom_normals = None;
    }
    let has_active = owner
        .modifiers
        .iter()
        .any(|m| m.show_render && m.kind != "COLLISION" && m.kind != "PARTICLE_SYSTEM");
    if !has_active {
        return Ok(mesh);
    }
    let slots: Vec<Id> = vec![[0u8; 16]; owner.material_slots.len().max(1)];
    let nodes = eval::NodesContext::new(&objects, &skins, &worlds, &poses).with_base_dir(dir);
    let mut remaining = usize::MAX;
    let mut eval_cage = None;
    let mut warnings = Vec::new();
    let _ = eval::lower_in_with_cage_warnings(
        blend,
        &mut mesh,
        owner,
        &slots,
        skin,
        &mut remaining,
        &nodes,
        Some(&mut eval_cage),
        &mut warnings,
    )?;
    eval_cage.context("the modifiers leave no polygon mesh")
}

pub fn studio_settings(path: &Path) -> Result<serde_json::Value> {
    let file = Blend::from_reader(File::open(path)?, usize::MAX)?;
    let sc = file.ids("SC").next().context("no scene")?;
    let placeholders: Vec<_> = file
        .objects()
        .filter(|o| {
            matches!(o.name.as_str(), "Camera" | "Light")
                && o.hide_render
                && o.hide_viewport
                && o.hide_select
        })
        .map(|o| o.name)
        .collect();
    Ok(
        serde_json::json!({"placeholders":placeholders,"width":sc.int("r.xsch"),"height":sc.int("r.ysch"),"fps":sc.int("r.frs_sec"),"samples":sc.int("eevee.taa_render_samples")}),
    )
}
