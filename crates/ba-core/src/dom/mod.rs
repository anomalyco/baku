//! One authoring document for session, asset, mesh and script adapters.
//!
//! An edit constructs a candidate SDNA stream and evaluates it before publishing
//! either half. Handles name a block *and* its lifetime, never a byte offset.
//! A checkpoint pins the original bytes and the evaluated graph together.
#![forbid(unsafe_code)]
mod actions;
pub use actions::BoundAction;
mod authoring;
mod animation;
mod bulk;
pub use bulk::{
    MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, MeshLoopTriangle, face_triangles,
};
mod custom;
pub mod drivers;
mod edit;
mod epochs;
mod fields;
pub use fields::FieldEdits;
pub mod frame_data;
mod shader_nodes;
pub use shader_nodes::StorageField;
mod shader_slots;
mod stack;
pub use stack::StackDecline;
#[cfg(test)]
mod tests;
pub use epochs::Subscription;
mod error;
pub mod eval;
pub mod geom;
pub mod gpu_gate;
mod ids;
mod inspect;
mod library;
mod light_linking;
pub mod media;
pub mod mesh;
mod nested;
mod paths;
mod pose;
pub use light_linking::LightLink;
pub use pose::{EvaluatedBone, EvaluatedPose};
mod properties;
pub mod render;
pub use render::{RenderCancel, RenderOutput, preview_mesh, render_preview_raster_with_options};
mod reset;
mod rna;
pub use rna::{RnaRef, RnaValue};
mod types;
mod users;

use crate::{SceneStore, cycles_live::LiveRenderer};
use ba_data_abi::blend::{Blend, Compression, Value};
use ba_data_abi::scene_graph::{H, Snapshot};
use edit::{Edit, Key};
pub use error::*;
pub use reset::ResetSpec;
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};
use types::unique_name;
pub use types::{Handle, HandleTable, Kind};

static GENERATION: AtomicU64 = AtomicU64::new(1);
fn generation() -> u64 {
    GENERATION.fetch_add(1, Ordering::Relaxed)
}

fn empty_snapshot() -> Arc<Snapshot> {
    static EMPTY: OnceLock<Arc<Snapshot>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| {
        Arc::new(
            ba_data_abi::scene_graph::Scene::default()
                .build()
                .expect("empty BSG1 snapshot"),
        )
    }))
}

/// Cached direct members of one collection: (link address, object address)
/// and (link address, child collection address) in list order, plus O(1)
/// indexes by object and link for edits and membership queries.
#[derive(Clone, Debug, Default)]
pub(super) struct CollectionData {
    pub links: Vec<(u64, u64)>,
    pub children: Vec<(u64, u64)>,
    pub objects: Vec<u64>,
    object_set: HashSet<u64>,
    by_object: HashMap<u64, Vec<u64>>,
    link_pos: HashMap<u64, usize>,
}

impl CollectionData {
    pub(super) fn object_links(&self, object: u64) -> &[u64] {
        self.by_object
            .get(&object)
            .map_or(&[], |links| links.as_slice())
    }
    fn add_link(&mut self, link: u64, object: u64) {
        self.link_pos.insert(link, self.links.len());
        self.links.push((link, object));
        self.by_object.entry(object).or_default().push(link);
        if self.object_set.insert(object) {
            self.objects.push(object);
        }
    }
    fn remove_link(&mut self, link: u64, object: u64) {
        if let Some(pos) = self.link_pos.remove(&link) {
            self.links.swap_remove(pos);
            if let Some((moved_link, _)) = self.links.get(pos).copied() {
                self.link_pos.insert(moved_link, pos);
            }
        }
        let mut empty = false;
        if let Some(links) = self.by_object.get_mut(&object) {
            links.retain(|old| *old != link);
            empty = links.is_empty();
        }
        if empty {
            self.by_object.remove(&object);
            if self.object_set.remove(&object) {
                if self.objects.last() == Some(&object) {
                    self.objects.pop();
                } else if let Some(pos) = self.objects.iter().position(|o| *o == object) {
                    self.objects.remove(pos);
                }
            }
        }
    }
}

/// Cached object bases of one view layer: object address -> base addresses.
#[derive(Clone, Debug, Default)]
pub(super) struct ViewData {
    bases: HashMap<u64, Vec<u64>>,
}

impl ViewData {
    pub(super) fn contains_object(&self, object: u64) -> bool {
        self.bases.contains_key(&object)
    }
    pub(super) fn bases_for(&self, object: u64) -> &[u64] {
        self.bases.get(&object).map_or(&[], |bases| bases.as_slice())
    }
}

#[derive(Default)]
pub(super) struct DomCache {
    inner: Mutex<CacheInner>,
}

#[derive(Default)]
struct CacheInner {
    collections: HashMap<Key, Arc<CollectionData>>,
    views: HashMap<Key, Arc<ViewData>>,
    // Object address -> direct collection addresses containing it. Absent means
    // unknown and callers fall back to walking the document.
    object_collections: HashMap<u64, Arc<Vec<u64>>>,
}

fn scan_collection(value: Value<'_>) -> CollectionData {
    let mut data = CollectionData::default();
    for link in value.list("gobject") {
        let old = link.old();
        let object = link.ptr("ob");
        if object != 0 {
            data.add_link(old, object);
        } else {
            data.link_pos.insert(old, data.links.len());
            data.links.push((old, 0));
        }
    }
    data.children = value
        .list("children")
        .map(|link| (link.old(), link.ptr("collection")))
        .collect();
    data
}

fn scan_view(value: Value<'_>) -> ViewData {
    let mut data = ViewData::default();
    for base in value.list("object_bases") {
        let object = base.ptr("object");
        if object != 0 {
            data.bases.entry(object).or_default().push(base.old());
        }
    }
    data
}

fn collection_data(
    cache: Option<&DomCache>,
    key: Key,
    value: Value<'_>,
) -> Arc<CollectionData> {
    let Some(cache) = cache else {
        return Arc::new(scan_collection(value));
    };
    let mut inner = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(data) = inner.collections.get(&key) {
        return Arc::clone(data);
    }
    let data = Arc::new(scan_collection(value));
    inner.collections.insert(key, Arc::clone(&data));
    data
}

fn view_data(
    cache: Option<&DomCache>,
    key: Key,
    value: Value<'_>,
) -> Arc<ViewData> {
    let Some(cache) = cache else {
        return Arc::new(scan_view(value));
    };
    let mut inner = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(data) = inner.views.get(&key) {
        return Arc::clone(data);
    }
    let data = Arc::new(scan_view(value));
    inner.views.insert(key, Arc::clone(&data));
    data
}

impl DomCache {
    fn reset(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.collections.clear();
        inner.views.clear();
        inner.object_collections.clear();
    }

    fn object_collections(&self, old: u64) -> Option<Arc<Vec<u64>>> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .object_collections
            .get(&old)
            .cloned()
    }

    fn classify_key(file: &Blend<'_>, key: Key) -> u8 {
        let Ok(value) = key.value(file) else {
            return 0;
        };
        match value.ty() {
            "Collection" => 1,
            "ViewLayer" => 2,
            "Object" => 3,
            _ => 0,
        }
    }

    fn apply_edit(
        &self,
        ops: &[edit::CacheOp],
        changed: &[Key],
        deleted: &[Key],
        old_file: &Blend<'_>,
        _new_file: &Blend<'_>,
    ) {
        let changed_kinds: Vec<(Key, u8)> = changed
            .iter()
            .filter_map(|&k| {
                let kind = Self::classify_key(old_file, k);
                (kind == 1 || kind == 2).then_some((k, kind))
            })
            .collect();
        let deleted_kinds: Vec<(Key, u8)> = deleted
            .iter()
            .filter_map(|&k| {
                let kind = Self::classify_key(old_file, k);
                (kind != 0).then_some((k, kind))
            })
            .collect();
        self.apply_edit_classified(ops, &changed_kinds, &deleted_kinds);
    }

    fn apply_edit_classified(
        &self,
        ops: &[edit::CacheOp],
        changed: &[(Key, u8)],
        deleted: &[(Key, u8)],
    ) {
        if ops.is_empty() && changed.is_empty() && deleted.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut handled: HashSet<Key> = HashSet::new();
        for op in ops {
            match op {
                edit::CacheOp::ObjectCreated { old } => {
                    inner
                        .object_collections
                        .insert(*old, Arc::new(Vec::new()));
                }
                edit::CacheOp::ObjectDeleted { old } => {
                    inner.object_collections.remove(old);
                }
                edit::CacheOp::CollectionLinkAdded {
                    collection,
                    link,
                    object,
                } => {
                    handled.insert(*collection);
                    if let Some(entry) = inner.collections.get_mut(collection) {
                        Arc::make_mut(entry).add_link(*link, *object);
                    }
                    if let Some(entry) = inner.object_collections.get_mut(object) {
                        Arc::make_mut(entry).push(collection.old);
                    }
                }
                edit::CacheOp::CollectionLinkRemoved {
                    collection,
                    link,
                    object,
                } => {
                    handled.insert(*collection);
                    if let Some(entry) = inner.collections.get_mut(collection) {
                        Arc::make_mut(entry).remove_link(*link, *object);
                    }
                    if let Some(entry) = inner.object_collections.get_mut(object) {
                        let list = Arc::make_mut(entry);
                        if let Some(index) = list.iter().position(|c| *c == collection.old) {
                            list.remove(index);
                        }
                    }
                }
                edit::CacheOp::CollectionChildAdded {
                    collection,
                    link,
                    child,
                } => {
                    handled.insert(*collection);
                    if let Some(entry) = inner.collections.get_mut(collection) {
                        Arc::make_mut(entry).children.push((*link, *child));
                    }
                }
                edit::CacheOp::CollectionChildRemoved {
                    collection,
                    link,
                    child,
                } => {
                    handled.insert(*collection);
                    if let Some(entry) = inner.collections.get_mut(collection) {
                        Arc::make_mut(entry).children.retain(|pair| pair != &(*link, *child));
                    }
                }
                edit::CacheOp::ViewBaseAdded {
                    view_layer,
                    base,
                    object,
                } => {
                    handled.insert(*view_layer);
                    if let Some(entry) = inner.views.get_mut(view_layer) {
                        Arc::make_mut(entry)
                            .bases
                            .entry(*object)
                            .or_default()
                            .push(*base);
                    }
                }
                edit::CacheOp::ViewBaseRemoved {
                    view_layer,
                    base,
                    object,
                } => {
                    handled.insert(*view_layer);
                    if let Some(entry) = inner.views.get_mut(view_layer) {
                        let bases = Arc::make_mut(entry);
                        if let Some(list) = bases.bases.get_mut(object) {
                            list.retain(|old| old != base);
                            if list.is_empty() {
                                bases.bases.remove(object);
                            }
                        }
                    }
                }
                edit::CacheOp::CollectionDeleted { key } => {
                    inner.collections.remove(key);
                    inner.object_collections.clear();
                }
            }
        }
        for &(key, kind) in changed {
            if handled.contains(&key) {
                continue;
            }
            if kind == 1 {
                inner.collections.remove(&key);
                inner.object_collections.clear();
            } else if kind == 2 {
                inner.views.remove(&key);
            }
        }
        for &(key, kind) in deleted {
            if kind == 1 {
                inner.collections.remove(&key);
                inner.object_collections.clear();
            } else if kind == 2 {
                inner.views.remove(&key);
            } else if kind == 3 {
                inner.object_collections.remove(&key.old);
            }
        }
    }
}

#[derive(Default)]
struct LazyDoc {
    flushed: OnceLock<Arc<Document>>,
    published: AtomicU64,
}

#[derive(Clone)]
struct PendingStudioProp {
    target: Handle,
    key: String,
    value: String,
}

#[derive(Clone, Copy)]
struct PendingBindAction {
    owner: Handle,
    action: Handle,
    slot: i32,
    need_adt: bool,
}

#[derive(Clone)]
struct Document {
    file: Arc<crate::blend_bridge::BlendSidecar>,
    authored: Option<Arc<Blend<'static>>>,
    pending_frame: Option<i32>,
    pending_bind: Option<PendingBindAction>,
    pending_studio_props: Vec<PendingStudioProp>,
    evaluated: Option<Arc<crate::blend_bridge::BlendSidecar>>,
    graph: Arc<Snapshot>,
    pending_writes: Vec<drivers::PendingAnimWrite>,
    stacks: std::collections::BTreeMap<Key, eval::StackHook>,
    // A raw stream already lives in Blend; keep only the original compressed
    // representation separately, until the first actual edit.
    original: Option<Arc<[u8]>>,
    path: PathBuf,
    generation: u64,
    doc_generation: u64,
    lifetimes: Arc<HashMap<Key, u64>>,
    object_ids: Arc<std::sync::OnceLock<HashMap<String, ba_data_abi::scene_graph::Id>>>,
    users_cache: Arc<std::sync::OnceLock<HashMap<u64, i64>>>,
    dirty_images: Arc<HashSet<u64>>,
    ephemeral_packed: Arc<HashSet<u64>>,
    eval_cache: Arc<crate::blend_bridge::EvalCache>,
    authored_rev: u64,
    plan_rev: u64,
    id_table_rev: u64,
    denoise_use_gpu_override: Option<bool>,
    cache: Arc<DomCache>,
    next_addr: u64,
    dirty: bool,
    lazy: Arc<LazyDoc>,
}

fn next_authored_rev() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn keys<'a>(file: &'a Blend<'_>) -> impl Iterator<Item = Key> + 'a {
    let mut owner = 0;
    file.blocks().iter().filter_map(move |b| {
        if b.code != *b"DATA" {
            owner = b.old;
        }
        (b.old != 0 && b.sdna != 0).then_some(if b.code == *b"DATA" {
            Key::data(owner, b.old)
        } else {
            Key::id(b.old)
        })
    })
}

fn scene<'a>(file: &'a Blend<'_>) -> Option<Value<'a>> {
    file.ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
}

fn next_address(file: &Blend<'_>) -> u64 {
    let max = file.blocks().iter().map(|b| b.old).max().unwrap_or(0);
    let next = max.saturating_add(0x1000).saturating_add(7) & !7;
    next.max(max.saturating_add(8))
}

impl Document {
    fn parse(bytes: &[u8], path: PathBuf, previous: Option<&Self>) -> Result<Self> {
        Self::parse_from(bytes, path, previous, previous.is_none())
    }
    /// `on_disk` means `path` is the stream itself. A restore copy keeps the
    /// document path for `//` references but is read from another file.
    fn parse_from(
        bytes: &[u8],
        path: PathBuf,
        previous: Option<&Self>,
        on_disk: bool,
    ) -> Result<Self> {
        Self::parse_with_identity(
            bytes,
            path,
            previous,
            on_disk,
            previous.map(|doc| doc.file.namespace()),
            previous.map(|doc| doc.file.document_id()),
        )
    }
    /// A cached initial sidecar is shared by every engine built from the same
    /// reset bytes; its authored blend carries mutable name/ID indexes, so each
    /// document owns a freshly parsed blend with the cached schema and snapshot.
    fn decouple_sidecar(
        cached: &Arc<crate::blend_bridge::BlendSidecar>,
    ) -> Result<Arc<crate::blend_bridge::BlendSidecar>> {
        let source = cached.blend();
        let blend = Blend::from_bytes_with_dna(source.as_bytes().to_vec(), source.dna_arc())?;
        Ok(Arc::new(
            crate::blend_bridge::BlendSidecar::from_parts(
                blend,
                cached.namespace(),
                cached.document_id(),
                Arc::clone(cached.original()),
            )
            .with_original(Arc::clone(cached.original()), cached.warnings().to_vec())
            .with_dir(cached.dir()),
        ))
    }
    fn parse_with_identity(
        bytes: &[u8],
        path: PathBuf,
        previous: Option<&Self>,
        on_disk: bool,
        namespace: Option<ba_data_abi::scene_graph::Id>,
        document_id: Option<ba_data_abi::scene_graph::Id>,
    ) -> Result<Self> {
        Self::parse_with_identity_and_cache(
            bytes,
            path,
            previous,
            on_disk,
            namespace,
            document_id,
            None,
        )
    }
    fn parse_with_identity_and_cache(
        bytes: &[u8],
        path: PathBuf,
        previous: Option<&Self>,
        _on_disk: bool,
        namespace: Option<ba_data_abi::scene_graph::Id>,
        document_id: Option<ba_data_abi::scene_graph::Id>,
        reuse_cache: Option<Arc<crate::blend_bridge::EvalCache>>,
    ) -> Result<Self> {
        let authored_rev = next_authored_rev();
        let plan_rev = authored_rev;
        let id_table_rev = authored_rev;
        let eval_cache = reuse_cache
            .or_else(|| previous.map(|doc| Arc::clone(&doc.eval_cache)))
            .unwrap_or_default();
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let use_init_cache = previous.is_none()
            && namespace.is_none()
            && document_id.is_none()
            && path.as_os_str().is_empty();
        type CachedInit = (
            [u8; 32],
            Arc<crate::blend_bridge::BlendSidecar>,
            Arc<Snapshot>,
        );
        static INIT_CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedInit>>> =
            std::sync::OnceLock::new();
        let init_digest = use_init_cache.then(|| *blake3::hash(bytes).as_bytes());
        let cached_init = init_digest.and_then(|digest| {
            INIT_CACHE
                .get_or_init(|| std::sync::Mutex::new(Vec::with_capacity(8)))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|(h, _, _)| *h == digest)
                .map(|(_, f, g)| (Arc::clone(f), Arc::clone(g)))
        });
        let (file, evaluated, graph, cache_entry) = if let Some((cached_file, cached_graph)) =
            cached_init
        {
            let namespace = cached_file.namespace();
            let document_id = cached_file.document_id();
            if let Some(patched) = eval::compute_channel_patches(cached_file.blend())? {
                let (sampled, graph) = eval::lower_in_memory(
                    &patched,
                    &path,
                    Some(namespace),
                    Some(document_id),
                    Some(&eval_cache),
                )?;
                let original = Arc::clone(sampled.original());
                let authored = Blend::from_reader(bytes, usize::MAX)?;
                let file = Arc::new(crate::blend_bridge::BlendSidecar::unlowered(
                    authored,
                    namespace,
                    document_id,
                    original,
                ));
                (file, Some(sampled), graph, None)
            } else {
                (Self::decouple_sidecar(&cached_file)?, None, cached_graph, None)
            }
        } else {
            let authored = Blend::from_reader(bytes, usize::MAX)?;
            let original = (!bytes.starts_with(b"BLENDER")).then(|| Arc::from(bytes));
            if !use_init_cache {
                return Self::from_parsed_blend_with_revs(
                    authored,
                    original,
                    path,
                    previous,
                    namespace,
                    document_id,
                    eval_cache,
                    authored_rev,
                    plan_rev,
                    id_table_rev,
                );
            }
            let (file, evaluated, graph, sidecar_for_cache) =
                Self::lower_parsed_blend(authored, &path, dir, namespace, document_id, &eval_cache, authored_rev, true)?;
            let cache_entry = sidecar_for_cache.and_then(|sidecar| {
                init_digest.map(|digest| (digest, sidecar, Arc::clone(&graph)))
            });
            (file, evaluated, graph, cache_entry)
        };
        if let Some((digest, sidecar, graph)) = cache_entry {
            let cache = INIT_CACHE.get_or_init(|| std::sync::Mutex::new(Vec::with_capacity(8)));
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.iter().any(|(h, _, _)| *h == digest) {
                if guard.len() >= 8 {
                    guard.remove(0);
                }
                guard.push((digest, sidecar, graph));
            }
        }
        let original = (!bytes.starts_with(b"BLENDER")).then(|| Arc::from(bytes));
        Self::finish_parsed(
            file,
            evaluated,
            graph,
            original,
            path,
            previous,
            eval_cache,
            authored_rev,
            plan_rev,
            id_table_rev,
        )
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn lower_parsed_blend(
        authored: Blend<'static>,
        path: &Path,
        dir: &Path,
        namespace: Option<ba_data_abi::scene_graph::Id>,
        document_id: Option<ba_data_abi::scene_graph::Id>,
        eval_cache: &Arc<crate::blend_bridge::EvalCache>,
        authored_rev: u64,
        decouple_for_cache: bool,
    ) -> Result<(
        Arc<crate::blend_bridge::BlendSidecar>,
        Option<Arc<crate::blend_bridge::BlendSidecar>>,
        Arc<Snapshot>,
        Option<Arc<crate::blend_bridge::BlendSidecar>>,
    )> {
        let patches = eval::compute_channel_patches_blend(&authored, None, None)?;
        let (namespace, document_id) =
            crate::blend_bridge::derive_identity(&authored, namespace, document_id);
        match patches {
            Some(patched) => {
                let (sampled, graph) = eval::lower_blend_rev(
                    patched,
                    path,
                    Some(namespace),
                    Some(document_id),
                    Some(eval_cache),
                    Some(authored_rev),
                )?;
                let original = Arc::clone(sampled.original());
                let file = Arc::new(crate::blend_bridge::BlendSidecar::unlowered(
                    authored,
                    namespace,
                    document_id,
                    original,
                ));
                Ok((file, Some(sampled), graph, None))
            }
            None => {
                let loaded = crate::blend_bridge::load_blend_cached_rev(
                    authored,
                    dir,
                    Some(namespace),
                    Some(document_id),
                    Some(eval_cache),
                    Some(authored_rev),
                )?;
                let sidecar = Arc::new(loaded.sidecar);
                let graph = Arc::clone(sidecar.original());
                if decouple_for_cache {
                    let decoupled = Self::decouple_sidecar(&sidecar)?;
                    Ok((decoupled, None, graph, Some(sidecar)))
                } else {
                    Ok((sidecar, None, graph, None))
                }
            }
        }
    }
    fn from_parsed_blend(
        authored: Blend<'static>,
        original: Option<Arc<[u8]>>,
        path: PathBuf,
        previous: Option<&Self>,
        namespace: Option<ba_data_abi::scene_graph::Id>,
        document_id: Option<ba_data_abi::scene_graph::Id>,
        reuse_cache: Option<Arc<crate::blend_bridge::EvalCache>>,
    ) -> Result<Self> {
        let authored_rev = next_authored_rev();
        let eval_cache = reuse_cache
            .or_else(|| previous.map(|doc| Arc::clone(&doc.eval_cache)))
            .unwrap_or_default();
        Self::from_parsed_blend_with_revs(
            authored,
            original,
            path,
            previous,
            namespace,
            document_id,
            eval_cache,
            authored_rev,
            authored_rev,
            authored_rev,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn from_parsed_blend_with_revs(
        authored: Blend<'static>,
        original: Option<Arc<[u8]>>,
        path: PathBuf,
        previous: Option<&Self>,
        namespace: Option<ba_data_abi::scene_graph::Id>,
        document_id: Option<ba_data_abi::scene_graph::Id>,
        eval_cache: Arc<crate::blend_bridge::EvalCache>,
        authored_rev: u64,
        plan_rev: u64,
        id_table_rev: u64,
    ) -> Result<Self> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let (file, evaluated, graph, _) = Self::lower_parsed_blend(
            authored,
            &path,
            dir,
            namespace,
            document_id,
            &eval_cache,
            authored_rev,
            false,
        )?;
        Self::finish_parsed(
            file,
            evaluated,
            graph,
            original,
            path,
            previous,
            eval_cache,
            authored_rev,
            plan_rev,
            id_table_rev,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn finish_parsed(
        file: Arc<crate::blend_bridge::BlendSidecar>,
        evaluated: Option<Arc<crate::blend_bridge::BlendSidecar>>,
        graph: Arc<Snapshot>,
        original: Option<Arc<[u8]>>,
        path: PathBuf,
        previous: Option<&Self>,
        eval_cache: Arc<crate::blend_bridge::EvalCache>,
        authored_rev: u64,
        plan_rev: u64,
        id_table_rev: u64,
    ) -> Result<Self> {
        let fresh = generation();
        let mut lifetimes = HashMap::with_capacity(file.blend().blocks().len());
        for key in keys(file.blend()) {
            let lifetime = previous
                .and_then(|d| d.lifetimes.get(&key))
                .copied()
                .unwrap_or(fresh);
            lifetimes.insert(key, lifetime);
        }
        let next_addr = next_address(file.blend());
        let mut doc = Self {
            authored: None,
            pending_frame: None,
            pending_bind: None,
            pending_studio_props: Vec::new(),
            evaluated,
            pending_writes: previous
                .map(|doc| doc.pending_writes.clone())
                .unwrap_or_default(),
            stacks: previous.map(|doc| doc.stacks.clone()).unwrap_or_default(),
            file,
            graph,
            original,
            path,
            generation: previous.map_or(fresh, |d| d.generation),
            doc_generation: fresh,
            lifetimes: Arc::new(lifetimes),
            object_ids: Arc::new(std::sync::OnceLock::new()),
            users_cache: Arc::new(std::sync::OnceLock::new()),
            dirty_images: previous
                .map(|d| Arc::clone(&d.dirty_images))
                .unwrap_or_default(),
            ephemeral_packed: previous
                .map(|d| Arc::clone(&d.ephemeral_packed))
                .unwrap_or_default(),
            eval_cache,
            authored_rev,
            plan_rev,
            id_table_rev,
            denoise_use_gpu_override: None,
            next_addr,
            cache: Arc::new(DomCache::default()),
            dirty: false,
            lazy: Arc::new(LazyDoc::default()),
        };
        doc.apply_stacks_only()?;
        doc.object_ids = Arc::new(std::sync::OnceLock::new());
        doc.users_cache = Arc::new(std::sync::OnceLock::new());
        Ok(doc)
    }
    fn blend(&self) -> &Blend<'static> {
        self.authored
            .as_deref()
            .unwrap_or_else(|| self.file.blend())
    }
    pub(super) fn id_users(&self, old: u64) -> i64 {
        let map = self
            .users_cache
            .get_or_init(|| users::compute_id_users(self.blend()));
        map.get(&old).copied().unwrap_or(0)
    }
    fn frame(&self) -> i32 {
        if let Some(f) = self.pending_frame {
            return f;
        }
        scene(self.blend()).map_or(1, |v| v.int("r.cfra") as i32)
    }
    pub(super) fn object_entity_id(&self, name: &str) -> Option<ba_data_abi::scene_graph::Id> {
        let map = self.object_ids.get_or_init(|| {
            let sidecar = self.evaluated();
            let blend = sidecar.blend();
            let sidecar_key = |ns: [u8; 16], domain: &[u8], addr: u64| -> [u8; 16] {
                let mut h = blake3::Hasher::new();
                h.update(&ns).update(domain).update(&addr.to_le_bytes());
                h.finalize().as_bytes()[..16].try_into().unwrap()
            };
            let ns = sidecar.namespace();
            let mut out = HashMap::new();
            for ob in blend.ids("OB") {
                let ob_name = ob.id_name();
                if out.contains_key(ob_name) {
                    continue;
                }
                let id = sidecar_key(ns, b"OB", ob.old());
                if self.graph.entity(id).is_some() {
                    out.insert(ob_name.to_owned(), id);
                }
            }
            out
        });
        map.get(name).copied()
    }

    fn clear_caches(&self) {
        self.cache.reset();
        self.file.blend().reset_indexes();
    }
    pub(super) fn collection_data(&self, key: Key, value: Value<'_>) -> Arc<CollectionData> {
        collection_data(Some(&self.cache), key, value)
    }
    fn parse_edit(
        finished: edit::EditFinish,
        previous: &Document,
        preserve_authored_rev: bool,
        preserve_plan_rev: bool,
    ) -> Result<Document> {
        let mut doc = previous.clone();
        doc.apply_edit_in_place(finished, preserve_authored_rev, preserve_plan_rev)?;
        Ok(doc)
    }
    /// Apply a finished `Edit` in O(|delta|) time when this `Document`'s
    /// `BlendSidecar` and `lifetimes` are uniquely owned, and via copy-on-write
    /// (without copying untouched payload bytes) when shared with a checkpoint.
    fn apply_edit_in_place(
        &mut self,
        finished: edit::EditFinish,
        preserve_authored_rev: bool,
        preserve_plan_rev: bool,
    ) -> Result<()> {
        let empty_graph = empty_snapshot();
        if let Some(authored) = self.authored.take() {
            let blend = match Arc::try_unwrap(authored) {
                Ok(blend) => blend,
                Err(shared) => shared.clone_shared(),
            };
            self.file = Arc::new(crate::blend_bridge::BlendSidecar::from_parts(
                blend,
                self.file.namespace(),
                self.file.document_id(),
                Arc::clone(&empty_graph),
            ));
        }

        // Capture pre-edit metadata strictly for touched keys (O(|delta|)).
        let (deleted_ids_meta, changed_ids_meta, changed_kinds, deleted_kinds) = {
            let prev_blend = self.file.blend();
            let mut deleted_ids_meta = Vec::new();
            for &key in &finished.deleted {
                if key.is_data() {
                    continue;
                }
                let owned = prev_blend.owned_data_olds(key.old);
                let info = prev_blend.id_block_meta(key.old).and_then(|meta| {
                    prev_blend
                        .get(key.old)
                        .map(|v| (meta.code, v.id_name().to_owned()))
                });
                deleted_ids_meta.push((key.old, info, owned));
            }
            let mut changed_ids_meta = Vec::new();
            for &key in &finished.changed_keys {
                if key.is_data() {
                    continue;
                }
                if let Some(meta) = prev_blend.id_block_meta(key.old)
                    && let Some(v) = prev_blend.get(key.old)
                {
                    changed_ids_meta.push((key.old, meta.code, v.id_name().to_owned()));
                }
            }
            let changed_kinds: Vec<(Key, u8)> = finished
                .changed_keys
                .iter()
                .filter_map(|&k| {
                    let kind = DomCache::classify_key(prev_blend, k);
                    (kind == 1 || kind == 2).then_some((k, kind))
                })
                .collect();
            let deleted_kinds: Vec<(Key, u8)> = finished
                .deleted
                .iter()
                .filter_map(|&k| {
                    let kind = DomCache::classify_key(prev_blend, k);
                    (kind != 0).then_some((k, kind))
                })
                .collect();
            (deleted_ids_meta, changed_ids_meta, changed_kinds, deleted_kinds)
        };

        // Release any lazily cached flushed copy so `Arc::get_mut` / `Arc::make_mut`
        // can mutate `self.file` and `self.lifetimes` in place when no checkpoint
        // holds a reference.
        self.lazy = Arc::new(LazyDoc::default());
        self.evaluated = None;

        if let Some(sidecar) = Arc::get_mut(&mut self.file) {
            sidecar.apply_delta_unlowered(finished.delta, Arc::clone(&empty_graph))?;
        } else {
            let new_blend = self.file.blend().with_delta(finished.delta)?;
            self.file = Arc::new(crate::blend_bridge::BlendSidecar::from_parts(
                new_blend,
                self.file.namespace(),
                self.file.document_id(),
                Arc::clone(&empty_graph),
            ));
        }

        let mut id_table_changed = false;
        {
            let new_blend = self.file.blend();
            for &key in &finished.added {
                if key.is_data() {
                    continue;
                }
                if let Some(meta) = new_blend.id_block_meta(key.old)
                    && let Some(value) = new_blend.get(key.old)
                {
                    new_blend.note_id_added(meta.code, key.old, value.id_name());
                    id_table_changed = true;
                }
            }
            for (old, info, _) in &deleted_ids_meta {
                if let Some((code, name)) = info {
                    new_blend.note_id_removed(*code, *old, name);
                    id_table_changed = true;
                }
            }
            for (old, old_code, old_name) in &changed_ids_meta {
                if let Some(new_value) = new_blend.get(*old) {
                    let new_name = new_value.id_name();
                    if old_name.as_str() != new_name {
                        new_blend.note_id_renamed(*old_code, old_name, new_name);
                        id_table_changed = true;
                    }
                }
            }
        }

        self.cache
            .apply_edit_classified(&finished.ops, &changed_kinds, &deleted_kinds);

        if !finished.added.is_empty() || !finished.deleted.is_empty() {
            let map = Arc::make_mut(&mut self.lifetimes);
            for &key in &finished.deleted {
                if key.is_data() {
                    map.remove(&key);
                }
            }
            for (id_old, _, owned) in deleted_ids_meta {
                map.remove(&Key::id(id_old));
                for data_old in owned {
                    map.remove(&Key::data(id_old, data_old));
                }
            }
            let fresh = generation();
            for &key in &finished.added {
                map.insert(key, fresh);
            }
        }

        self.pending_frame = None;
        self.pending_bind = None;
        self.pending_studio_props.clear();
        self.doc_generation = generation();
        self.graph = empty_graph;
        self.original = None;
        if self.object_ids.get().is_some() || Arc::strong_count(&self.object_ids) > 1 {
            self.object_ids = Arc::new(OnceLock::new());
        }
        if self.users_cache.get().is_some() || Arc::strong_count(&self.users_cache) > 1 {
            self.users_cache = Arc::new(OnceLock::new());
        }
        if !preserve_authored_rev {
            self.authored_rev = next_authored_rev();
        }
        if !preserve_plan_rev {
            self.plan_rev = next_authored_rev();
        }
        if id_table_changed {
            self.id_table_rev = next_authored_rev();
        }
        self.next_addr = finished.next_addr;
        self.dirty = true;
        Ok(())
    }
    fn parse_arbitrary(bytes: Vec<u8>, previous: &Document) -> Result<Document> {
        let original = (!bytes.starts_with(b"BLENDER")).then(|| Arc::<[u8]>::from(bytes.as_slice()));
        let dna = previous.file.blend().dna_arc();
        let blend = Blend::from_bytes_with_dna(bytes, dna)?;
        let fresh = generation();
        let mut lifetimes = HashMap::with_capacity(blend.blocks().len());
        for key in keys(&blend) {
            let lifetime = previous.lifetimes.get(&key).copied().unwrap_or(fresh);
            lifetimes.insert(key, lifetime);
        }
        let next_addr = next_address(&blend);
        let empty_graph = empty_snapshot();
        let sidecar = Arc::new(crate::blend_bridge::BlendSidecar::from_parts(
            blend,
            previous.file.namespace(),
            previous.file.document_id(),
            Arc::clone(&empty_graph),
        ));
        Ok(Self {
            authored: None,
            pending_frame: None,
            pending_bind: None,
            pending_studio_props: Vec::new(),
            doc_generation: fresh,
            evaluated: None,
            pending_writes: previous.pending_writes.clone(),
            stacks: previous.stacks.clone(),
            file: sidecar,
            graph: empty_graph,
            original,
            path: previous.path.clone(),
            generation: previous.generation,
            lifetimes: Arc::new(lifetimes),
            object_ids: Arc::new(OnceLock::new()),
            users_cache: Arc::new(OnceLock::new()),
            dirty_images: Arc::clone(&previous.dirty_images),
            ephemeral_packed: Arc::clone(&previous.ephemeral_packed),
            eval_cache: Arc::clone(&previous.eval_cache),
            authored_rev: next_authored_rev(),
            plan_rev: next_authored_rev(),
            id_table_rev: next_authored_rev(),
            denoise_use_gpu_override: previous.denoise_use_gpu_override,
            cache: Arc::new(DomCache::default()),
            next_addr,
            dirty: true,
            lazy: Arc::new(LazyDoc::default()),
        })
    }
    fn flush_document(&self) -> Result<Arc<Document>> {
        if let Some(doc) = self.lazy.flushed.get() {
            return Ok(Arc::clone(doc));
        }
        let mut doc = self.clone();
        doc.lazy = Arc::new(LazyDoc::default());
        doc.dirty = false;
        doc.evaluated = None;
        doc.object_ids = Arc::new(OnceLock::new());
        doc.users_cache = Arc::new(OnceLock::new());
        crate::blend_bridge::with_denoise_use_gpu_override(self.denoise_use_gpu_override, || -> Result<()> {
            let adt_owners = self.eval_cache.adt_owners_for_rev(self.plan_rev);
            let cached_actions = self.eval_cache.actions_for_rev(self.plan_rev);
            let actions_ref = cached_actions
                .as_ref()
                .map(|(a, s)| (a.as_slice(), s.as_ref()));
            if let Some(patched) = eval::compute_channel_patches_blend(
                self.file.blend(),
                adt_owners.as_deref(),
                actions_ref,
            )? {
                let (sampled, graph) = eval::lower_blend_rev(
                    patched,
                    &self.path,
                    Some(self.file.namespace()),
                    Some(self.file.document_id()),
                    Some(&self.eval_cache),
                    Some(self.plan_rev),
                )?;
                doc.file = Arc::new(
                    self.file
                        .with_original_and_polygons(
                            Arc::clone(&graph),
                            sampled.warnings().to_vec(),
                            sampled.lazy_polygons(),
                        )
                        .with_dir(sampled.dir()),
                );
                doc.evaluated = Some(sampled);
                doc.graph = graph;
            } else {
                let (sidecar, graph) = eval::lower_existing_sidecar_rev(
                    &self.file,
                    &self.path,
                    Some(&self.eval_cache),
                    Some(self.plan_rev),
                )?;
                doc.file = sidecar;
                doc.graph = graph;
            }
            Ok(())
        })?;
        doc.apply_stacks_only()?;
        let doc = Arc::new(doc);
        if self.lazy.flushed.set(Arc::clone(&doc)).is_err() {
            return Ok(Arc::clone(self.lazy.flushed.get().unwrap()));
        }
        Ok(doc)
    }
    fn bytes(&self) -> &[u8] {
        if let Some(ref authored) = self.authored {
            return authored.as_bytes();
        }
        self.original
            .as_deref()
            .unwrap_or_else(|| self.file.blend().as_bytes())
    }
    fn exact_save_eq(&self, other: &Self) -> bool {
        let a_orig = self.authored.is_none().then_some(self.original.as_ref()).flatten();
        let b_orig = other.authored.is_none().then_some(other.original.as_ref()).flatten();
        match (a_orig, b_orig) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
            (Some(a), None) => {
                let b = other.authored.as_deref().unwrap_or_else(|| other.file.blend());
                b.bytes_eq(a)
            }
            (None, Some(b)) => {
                let a = self.authored.as_deref().unwrap_or_else(|| self.file.blend());
                a.bytes_eq(b)
            }
            (None, None) => {
                let a = self.authored.as_deref().unwrap_or_else(|| self.file.blend());
                let b = other.authored.as_deref().unwrap_or_else(|| other.file.blend());
                blends_equal(a, b)
            }
        }
    }
}

#[derive(Clone)]
pub struct Checkpoint {
    document: Document,
    store_head: Arc<Snapshot>,
    evaluated: Arc<OnceLock<Arc<Snapshot>>>,
}

impl Checkpoint {
    pub fn exact_save(&self) -> &[u8] {
        self.document.bytes()
    }
    pub fn doc_generation(&self) -> u64 {
        self.document.doc_generation
    }
    pub fn document(&self) -> &Blend<'static> {
        self.document.blend()
    }
    fn snapshot_arc(&self) -> &Arc<Snapshot> {
        self.evaluated.get_or_init(|| {
            if self.document.dirty
                && let Ok(flushed) = self.document.flush_document()
            {
                return Arc::clone(&flushed.graph);
            }
            Arc::clone(&self.store_head)
        })
    }
    pub fn snapshot(&self) -> &Snapshot {
        self.snapshot_arc()
    }
}

#[derive(Debug)]
pub struct Diff {
    pub authored_changed: bool,
    pub added_slabs: Vec<H>,
    pub removed_slabs: Vec<H>,
}

#[derive(Clone, Copy)]
struct PendingLink {
    collection: Key,
    scene: Key,
    object: u64,
}

pub struct NativeEngine {
    doc: Document,
    store: SceneStore,
    epochs: epochs::Epochs,
    renderer: Option<LiveRenderer>,
    shader_limits: Mutex<crate::shader_limits::Ledger>,
    preview_cache: Arc<Mutex<render::PreviewMeshCache>>,
    cancel: RenderCancel,
    gpu: bool,
    defer_eval: bool,
    temp: std::sync::OnceLock<tempfile::TempDir>,
    in_transaction: bool,
    transaction_base: Option<Document>,
    transaction_edits: usize,
    transaction_created: Option<u64>,
    transaction_pending_link: Option<PendingLink>,
    defer_eval_depth: usize,
    preserve_plan_rev_depth: usize,
    frame_eval_active: bool,
}

struct CacheGuard {
    doc: Document,
    active: bool,
}

impl Drop for CacheGuard {
    fn drop(&mut self) {
        if self.active {
            self.doc.clear_caches();
        }
    }
}

fn strip_fluid_trailer(bytes: &[u8]) -> &[u8] {
    if bytes.len() >= 12 && bytes.ends_with(b"BASIM001") {
        let end = bytes.len() - 12;
        let Ok(len_bytes) = bytes[end..end + 4].try_into() else {
            return bytes;
        };
        let len = u32::from_le_bytes(len_bytes) as usize;
        if len < 12 || len > end {
            return bytes;
        }
        let body = &bytes[end - len..end];
        let version = u32::from_le_bytes(body[0..4].try_into().unwrap());
        let Ok(blend) = usize::try_from(u64::from_le_bytes(body[4..12].try_into().unwrap()))
        else {
            return bytes;
        };
        // BASIM001 version 1 = sim tracks only; version 2 = VERSION_WITH_ACTORS
        // (emitted by `--bake-actors` when `actor_tracks` is non-empty).
        if matches!(version, 1 | 2) && blend <= end - len {
            return &bytes[..blend];
        }
        return bytes;
    }
    if !bytes.ends_with(b"BAFLUID1") || bytes.len() < 12 {
        return bytes;
    }
    let end = bytes.len() - 12;
    let Ok(len_bytes) = bytes[end..end + 4].try_into() else {
        return bytes;
    };
    let len = u32::from_le_bytes(len_bytes) as usize;
    if len > (32 << 20) || len > end {
        return bytes;
    }
    #[derive(serde::Deserialize)]
    struct Header {
        blend: usize,
    }
    let Ok(header) = serde_json::from_slice::<Header>(&bytes[end - len..end]) else {
        return bytes;
    };
    if header.blend <= end - len {
        &bytes[..header.blend]
    } else {
        bytes
    }
}
impl NativeEngine {
    pub fn new() -> Result<Self> {
        Self::from_bytes(&ResetSpec::default().encode()?)
    }
    pub fn init_default(gpu: bool) -> Result<Self> {
        let mut engine = Self::new()?;
        engine.gpu = gpu;
        Ok(engine)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::load(bytes, PathBuf::new())
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (authored, original) = read_and_parse_blend(path)?;
        let (authored, original) = reload_linked_libraries(authored, original, path)?;
        let doc = Document::from_parsed_blend(
            authored,
            original,
            path.to_owned(),
            None,
            None,
            None,
            None,
        )?;
        Ok(Self::from_document(doc))
    }
    pub fn open_at(path: impl AsRef<Path>, frame: Option<i32>) -> Result<Self> {
        let path = path.as_ref();
        let Some(frame) = frame else {
            return Self::open(path);
        };
        if !(-1_048_574..=1_048_574).contains(&frame) {
            return Err(ShimError::range("frame outside scene limits"));
        }
        let (blend, original) = read_and_parse_blend(path)?;
        let (blend, original) = reload_linked_libraries(blend, original, path)?;
        let current = scene(&blend).map_or(1, |v| v.int("r.cfra") as i32);
        let (authored, original) = if current != frame {
            let target = scene(&blend).ok_or_else(|| ShimError::missing("no scene"))?;
            let mut edit = Edit::new(&blend);
            edit.int(Key::id(target.old()), "r.cfra", frame.into())?;
            let finished = edit.finish_meta()?;
            let patched = blend.with_delta(finished.delta)?;
            (patched, None)
        } else {
            (blend, original)
        };
        let doc =
            Document::from_parsed_blend(authored, original, path.to_owned(), None, None, None, None)?;
        Ok(Self::from_document(doc))
    }
    fn load(bytes: &[u8], path: PathBuf) -> Result<Self> {
        let doc = Document::parse(bytes, path, None)?;
        Ok(Self::from_document(doc))
    }
    fn from_document(doc: Document) -> Self {
        let graph = (*doc.graph).clone();
        Self {
            doc,
            store: SceneStore::new(graph),
            renderer: None,
            shader_limits: Mutex::default(),
            preview_cache: Arc::default(),
            cancel: RenderCancel::default(),
            epochs: epochs::Epochs::default(),
            gpu: false,
            defer_eval: false,
            temp: std::sync::OnceLock::new(),
            in_transaction: false,
            transaction_base: None,
            transaction_edits: 0,
            transaction_created: None,
            transaction_pending_link: None,
            defer_eval_depth: 0,
            preserve_plan_rev_depth: 0,
            frame_eval_active: false,
        }
    }
    fn has_live_observers(&self) -> bool {
        !(self
            .renderer
            .as_ref()
            .is_none_or(LiveRenderer::is_explicit_only)
            && self.epochs.readers.iter().all(|r| r.strong_count() == 0))
    }
    pub fn document(&self) -> &Blend<'static> {
        self.doc.blend()
    }
    /// The document with the current frame's animated channels and drivers applied.
    pub fn evaluated_document(&self) -> &Blend<'static> {
        self.doc.evaluated().blend()
    }
    /// Run a batch of authored SDNA edits (such as interactive clip switching or timeline/pose
    /// writes) without re-running CPU mesh deformation on every intermediate edit. Call
    /// [`Self::flush_deferred_eval`] before operations that consume evaluated BSG1 geometry.
    pub fn with_deferred_eval<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let prev = std::mem::replace(&mut self.defer_eval, true);
        let out = run(self);
        self.defer_eval = prev;
        out
    }
    /// O(1) stage of scene frame seek for interactive scrubbing; flushed by [`Self::flush_deferred_eval`].
    pub fn stage_deferred_frame(&mut self, frame: i32) -> Result<()> {
        if !(-1_048_574..=1_048_574).contains(&frame) {
            return Err(ShimError::range("frame outside scene limits"));
        }
        let scene_h = self.active_scene()?;
        self.writable(scene_h)?;
        self.doc.pending_frame = Some(frame);
        self.doc.doc_generation = generation();
        Ok(())
    }
    /// O(1) stage of active studio action + frame switch; flushed into SDNA & BSG1 by [`Self::flush_deferred_eval`].
    pub fn stage_deferred_bind_action_at_frame(
        &mut self,
        owner: Handle,
        action: Handle,
        slot: i32,
        frame: i32,
        need_adt: bool,
    ) -> Result<()> {
        if !(-1_048_574..=1_048_574).contains(&frame) {
            return Err(ShimError::range("frame outside scene limits"));
        }
        if self.value(action)?.ty() != "bAction" {
            return Err(ShimError::invalid("expected an action"));
        }
        let scene_h = self.active_scene()?;
        self.writable(owner)?;
        self.writable(scene_h)?;
        self.doc.pending_bind = Some(PendingBindAction {
            owner,
            action,
            slot,
            need_adt,
        });
        self.doc.pending_frame = Some(frame);
        self.doc.doc_generation = generation();
        Ok(())
    }
    pub fn stage_deferred_idprop_string(&mut self, target: Handle, key: &str, value: String) {
        if let Some(existing) = self
            .doc
            .pending_studio_props
            .iter_mut()
            .find(|p| p.target == target && p.key == key)
        {
            existing.value = value;
        } else {
            self.doc.pending_studio_props.push(PendingStudioProp {
                target,
                key: key.to_owned(),
                value,
            });
        }
        self.doc.doc_generation = generation();
    }
    /// Bind `owner`'s `AnimData.action` + `slot` and set active scene frame in one single SDNA edit.
    pub fn bind_action_at_frame(
        &mut self,
        owner: Handle,
        action: Handle,
        slot: i32,
        frame: i32,
    ) -> Result<()> {
        let value = self.value(owner)?;
        let adt = value
            .follow("adt")
            .filter(|a| a.ty() == "AnimData")
            .ok_or_else(|| ShimError::missing("the ID has no animation data"))?;
        if self.value(action)?.ty() != "bAction" {
            return Err(ShimError::invalid("expected an action"));
        }
        let slot_field = if adt.field("slot_handle").is_some() {
            "slot_handle"
        } else {
            "action_slot_handle"
        };
        let adt_key = Key::data(owner.key.owner, adt.old());
        let action_addr = action.old();
        let scene_h = self.active_scene()?;
        self.writable(owner)?;
        self.writable(scene_h)?;
        self.edit(move |e| {
            e.ptr(adt_key, "action", action_addr)?;
            e.int(adt_key, slot_field, i64::from(slot))?;
            e.int(scene_h.key, "r.cfra", i64::from(frame))?;
            if e.value(scene_h.key)?.field("r.subframe").is_some() {
                e.floats(scene_h.key, "r.subframe", &[0.0])?;
            }
            Ok(())
        })
    }
    pub fn has_deferred_eval(&self) -> bool {
        self.doc.dirty
            || self.doc.authored.is_some()
            || self.doc.pending_frame.is_some()
            || self.doc.pending_bind.is_some()
            || !self.doc.pending_studio_props.is_empty()
    }
    pub fn flush_deferred_eval(&mut self) -> Result<()> {
        let pending_bind = self.doc.pending_bind.take();
        let pending_frame = self.doc.pending_frame.take();
        let props = std::mem::take(&mut self.doc.pending_studio_props);
        if pending_bind.is_some() || pending_frame.is_some() || !props.is_empty() {
            let prev = std::mem::replace(&mut self.defer_eval, true);
            if let Some(pb) = pending_bind {
                if pb.need_adt {
                    let _ = self.animation_data_create(pb.owner);
                }
                let f = pending_frame.unwrap_or_else(|| self.doc.frame());
                let _ = self.bind_action_at_frame(pb.owner, pb.action, pb.slot, f);
            } else if let Some(f) = pending_frame {
                let _ = self.frame_set(f);
            }
            for p in props {
                let _ = self.idprop_set(p.target, &p.key, serde_json::Value::String(p.value));
            }
            self.defer_eval = prev;
        }
        self.refresh_frame_data()?;
        if let Some(authored) = self.doc.authored.take() {
            let owned = Arc::try_unwrap(authored).unwrap_or_else(|a| a.clone_shared());
            let doc = Document::from_parsed_blend(
                owned,
                None,
                self.doc.path.clone(),
                Some(&self.doc),
                Some(self.doc.file.namespace()),
                Some(self.doc.file.document_id()),
                None,
            )?;
            if self.in_transaction {
                self.doc = doc;
                return Ok(());
            }
            let graph = (*doc.graph).clone();
            return self.publish(doc, graph);
        }
        if self.doc.dirty {
            let flushed = self.doc.flush_document()?;
            if self.in_transaction {
                self.doc = (*flushed).clone();
            } else {
                let graph = flushed.graph.clone();
                if graph.root() != self.store.head().root() {
                    self.publish((*flushed).clone(), (*graph).clone())?;
                } else {
                    self.doc = (*flushed).clone();
                }
            }
        }
        Ok(())
    }
    pub fn exact_save(&self) -> &[u8] {
        self.doc.bytes()
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        if self.doc.dirty {
            match self.doc.flush_document() {
                Ok(doc) => {
                    let published = if !self.in_transaction
                        && self.doc.lazy.published.load(Ordering::Relaxed) == 0
                        && matches!(self.publish_deferred(&doc.graph), Ok(true))
                    {
                        self.doc.lazy.published.store(1, Ordering::Relaxed);
                        true
                    } else {
                        self.store.head().root() == doc.graph.root()
                    };
                    if published {
                        return self.store.head();
                    }
                    return Arc::clone(&doc.graph);
                }
                Err(_) => return self.store.head(),
            }
        }
        if self.in_transaction {
            return Arc::clone(&self.doc.graph);
        }
        self.store.head()
    }
    pub fn eval_cache_stats(&self) -> (u64, u64) {
        (self.doc.eval_cache.hits(), self.doc.eval_cache.misses())
    }
    pub fn warnings(&self) -> &[String] {
        if self.doc.dirty
            && self.doc.flush_document().is_ok()
            && let Some(flushed) = self.doc.lazy.flushed.get()
        {
            return flushed.evaluated().warnings();
        }
        self.doc.evaluated().warnings()
    }
    /// The evaluated BSG1 entity id of the authored scene object named `name`,
    /// distinct from any synthetic instance copies sharing that name.
    pub fn object_entity_id(&self, name: &str) -> Option<ba_data_abi::scene_graph::Id> {
        if self.doc.dirty
            && let Ok(doc) = self.doc.flush_document()
        {
            return doc.object_entity_id(name);
        }
        self.doc.object_entity_id(name)
    }
    pub fn doc_generation(&self) -> u64 {
        self.doc.doc_generation
    }
    pub fn checkpoint(&self) -> Checkpoint {
        let store_head = self.store.head();
        let evaluated = Arc::new(OnceLock::new());
        if !self.doc.dirty {
            let _ = evaluated.set(Arc::clone(&store_head));
        } else if let Some(flushed) = self.doc.lazy.flushed.get() {
            let _ = evaluated.set(Arc::clone(&flushed.graph));
        }
        Checkpoint {
            document: self.doc.clone(),
            store_head,
            evaluated,
        }
    }
    /// Compare the serialized `exact_save()` byte stream against `checkpoint`
    /// without populating `materialized_bytes` on either `Blend`.
    pub fn exact_save_eq(&self, checkpoint: &Checkpoint) -> bool {
        self.doc.exact_save_eq(&checkpoint.document)
    }
    pub fn diff(&self, checkpoint: &Checkpoint) -> Diff {
        let now = self.snapshot();
        let before = checkpoint.snapshot_arc();
        let authored_changed = if !self.has_deferred_eval()
            && self.doc.doc_generation == checkpoint.document.doc_generation
        {
            false
        } else {
            !self.exact_save_eq(checkpoint)
        };
        Diff {
            authored_changed,
            added_slabs: now.diff(before).collect(),
            removed_slabs: before.diff(&now).collect(),
        }
    }
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        let reset_ids = self.doc.id_table_rev != checkpoint.document.id_table_rev;
        let reset_dom = self.doc.doc_generation != checkpoint.document.doc_generation;
        if reset_dom {
            self.doc.cache.reset();
            checkpoint.document.cache.reset();
            self.doc.eval_cache.clear();
            checkpoint.document.eval_cache.clear();
        }
        if reset_ids {
            self.doc.file.blend().reset_indexes();
            checkpoint.document.file.blend().reset_indexes();
        }
        if !self.has_live_observers() {
            let head = if checkpoint.document.dirty {
                &checkpoint.store_head
            } else {
                checkpoint.snapshot_arc()
            };
            self.store = SceneStore::new((**head).clone());
            if let Some(live) = &self.renderer {
                live.reattach(&self.store);
            }
            self.doc = checkpoint.document.clone();
            self.epochs = epochs::Epochs::default();
            return Ok(());
        }
        let doc = if checkpoint.document.dirty {
            (*checkpoint.document.flush_document()?).clone()
        } else {
            checkpoint.document.clone()
        };
        let snap = checkpoint.snapshot_arc();
        self.publish(doc, (**snap).clone())
    }
    /// Keep intermediate states private, even from live render subscribers.
    /// Dropping the candidate rolls back both `Err` and unwinding closures.
    pub fn transaction<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if !self.has_live_observers() {
            let mut backup = self.doc.clone();
            backup.lazy = Arc::new(LazyDoc::default());
            let mut guard = CacheGuard {
                doc: backup.clone(),
                active: true,
            };
            let outer_transaction = self.in_transaction;
            let outer_base = self.transaction_base.take();
            let outer_edits = std::mem::replace(&mut self.transaction_edits, 0);
            let outer_created = self.transaction_created.take();
            let outer_pending = self.transaction_pending_link.take();
            self.in_transaction = true;
            self.transaction_base = Some(backup.clone());
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(self)));
            self.in_transaction = outer_transaction;
            self.transaction_base = outer_base;
            self.transaction_edits = outer_edits;
            self.transaction_created = outer_created;
            return match outcome {
                Ok(Ok(value)) => {
                    if let Err(error) = self.materialize_pending_link() {
                        self.transaction_pending_link = None;
                        self.transaction_pending_link = outer_pending;
                        self.doc = backup;
                        guard.active = false;
                        guard.doc.clear_caches();
                        return Err(error);
                    }
                    self.transaction_pending_link = outer_pending;
                    if !self.doc.dirty {
                        if self.doc.graph.root() == self.store.head().root() {
                            self.doc.graph = self.store.head();
                        } else if !outer_transaction {
                            let doc = self.doc.clone();
                            let graph = doc.graph.clone();
                            if let Err(error) = self.publish(doc, (*graph).clone()) {
                                self.doc = backup;
                                guard.active = false;
                                guard.doc.clear_caches();
                                return Err(error);
                            }
                        }
                    }
                    guard.active = false;
                    Ok(value)
                }
                Ok(Err(error)) => {
                    self.transaction_pending_link = outer_pending;
                    self.doc = backup;
                    guard.active = false;
                    guard.doc.clear_caches();
                    Err(error)
                }
                Err(payload) => {
                    self.transaction_pending_link = outer_pending;
                    self.doc = backup;
                    guard.active = false;
                    guard.doc.clear_caches();
                    std::panic::resume_unwind(payload)
                }
            };
        }
        let backup = self.doc.clone();
        let mut guard = CacheGuard {
            doc: backup,
            active: true,
        };
        let mut staged = Self {
            doc: self.doc.clone(),
            store: SceneStore::new((*self.snapshot()).clone()),
            renderer: None,
            shader_limits: Mutex::default(),
            preview_cache: Arc::default(),
            cancel: RenderCancel::default(),
            epochs: epochs::Epochs::default(),
            gpu: self.gpu,
            defer_eval: self.defer_eval,
            temp: std::sync::OnceLock::new(),
            in_transaction: true,
            transaction_base: None,
            transaction_edits: 0,
            transaction_created: None,
            transaction_pending_link: None,
            defer_eval_depth: 0,
            preserve_plan_rev_depth: 0,
            frame_eval_active: false,
        };
        staged.doc.lazy = Arc::new(LazyDoc::default());
        let result = run(&mut staged)?;
        let changed = !blends_equal(staged.document(), self.document());
        if changed {
            let doc = if staged.doc.dirty {
                let flushed = staged.doc.flush_document()?;
                (*flushed).clone()
            } else {
                staged.doc.clone()
            };
            let graph = doc.graph.clone();
            self.publish(doc, (*graph).clone())?;
        } else {
            self.doc = staged.doc;
        }
        guard.active = false;
        Ok(result)
    }
    fn replace_bytes(&mut self, bytes: Vec<u8>) -> Result<()> {
        if self.document().bytes_eq(&bytes) {
            return Ok(());
        }
        if self.defer_eval {
            let parsed = Blend::from_owned_bytes(bytes, usize::MAX)?;
            let fresh = generation();
            let mut lifetimes = HashMap::with_capacity(parsed.blocks().len());
            for key in keys(&parsed) {
                let lifetime = self.doc.lifetimes.get(&key).copied().unwrap_or(fresh);
                lifetimes.insert(key, lifetime);
            }
            self.doc.authored = Some(Arc::new(parsed));
            self.doc.original = None;
            self.doc.doc_generation = fresh;
            self.doc.lifetimes = Arc::new(lifetimes);
            return Ok(());
        }
        let lazy = self.in_transaction || !self.has_live_observers();
        let doc = Document::parse_arbitrary(bytes, &self.doc)?;
        if lazy {
            self.doc = doc;
            return Ok(());
        }
        let flushed = doc.flush_document()?;
        let graph = flushed.graph.clone();
        self.publish((*flushed).clone(), (*graph).clone())
    }
    fn edit<T>(&mut self, stage: impl FnOnce(&mut Edit<'_>) -> Result<T>) -> Result<T> {
        self.edit_with_revs(false, false, stage)
    }
    pub(super) fn with_preserved_plan_rev<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.preserve_plan_rev_depth = self.preserve_plan_rev_depth.saturating_add(1);
        let outcome = run(self);
        self.preserve_plan_rev_depth = self.preserve_plan_rev_depth.saturating_sub(1);
        outcome
    }
    fn edit_with_revs<T>(
        &mut self,
        preserve_authored_rev: bool,
        preserve_plan_rev: bool,
        stage: impl FnOnce(&mut Edit<'_>) -> Result<T>,
    ) -> Result<T> {
        if self.transaction_pending_link.is_some() {
            self.materialize_pending_link()?;
        }
        let mut editor = Edit::with_cache(
            self.document(),
            Arc::clone(&self.doc.cache),
            self.doc.next_addr,
        );
        let result = match stage(&mut editor) {
            Ok(result) => result,
            Err(error) => {
                self.doc.file.blend().reset_indexes();
                return Err(error);
            }
        };
        let finished = match editor.finish_meta() {
            Ok(finished) => finished,
            Err(error) => {
                self.doc.file.blend().reset_indexes();
                return Err(error);
            }
        };
        if finished.delta.is_empty() {
            return Ok(result);
        }
        let in_transaction = self.in_transaction;
        let live = self.has_live_observers();
        let lazy_safe = finished.lazy_safe;
        let defer =
            self.defer_eval_depth > 0 || ((self.defer_eval || in_transaction || !live) && lazy_safe);
        let preserve_authored_rev = preserve_authored_rev || self.frame_eval_active;
        let preserve_plan = preserve_plan_rev || self.preserve_plan_rev_depth > 0;
        if defer {
            if let Err(error) =
                self.doc
                    .apply_edit_in_place(finished, preserve_authored_rev, preserve_plan)
            {
                self.doc.file.blend().reset_indexes();
                return Err(error);
            }
            if in_transaction {
                self.transaction_edits = self.transaction_edits.saturating_add(1);
            }
            return Ok(result);
        }
        let backup = self.doc.clone();
        if let Err(error) =
            self.doc
                .apply_edit_in_place(finished, preserve_authored_rev, preserve_plan)
        {
            self.doc = backup;
            self.doc.clear_caches();
            return Err(error);
        }
        let flushed = match self.doc.flush_document() {
            Ok(flushed) => flushed,
            Err(error) => {
                self.doc = backup;
                self.doc.clear_caches();
                return Err(error);
            }
        };
        if in_transaction {
            self.transaction_edits = self.transaction_edits.saturating_add(1);
            self.doc = (*flushed).clone();
        } else {
            let graph = flushed.graph.clone();
            if let Err(error) = self.publish((*flushed).clone(), (*graph).clone()) {
                self.doc = backup;
                self.doc.clear_caches();
                return Err(error);
            }
        }
        Ok(result)
    }
    /// Stage DOM edits without eagerly flushing scene evaluation. The next
    /// `snapshot()`, `defer_evaluation()`, or explicit edit flushes once.
    pub fn defer_edit_no_flush<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.defer_eval_depth = self.defer_eval_depth.saturating_add(1);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(self)));
        self.defer_eval_depth = self.defer_eval_depth.saturating_sub(1);
        match outcome {
            Ok(outcome) => outcome,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
    /// Flush any deferred edits and publish the evaluated snapshot, returning
    /// any evaluation error loudly instead of falling back to a prior snapshot.
    pub fn flush_deferred(&mut self) -> Result<()> {
        self.refresh_frame_data()?;
        if self.doc.dirty {
            let flushed = self.doc.flush_document()?;
            if self.in_transaction {
                self.doc = (*flushed).clone();
            } else {
                let graph = flushed.graph.clone();
                self.publish((*flushed).clone(), (*graph).clone())?;
            }
        }
        Ok(())
    }
    /// Batch a sequence of DOM edits (such as building a multi-node shader graph) and
    /// run evaluation once when the outermost batch finishes.
    pub fn defer_evaluation<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.defer_eval_depth = self.defer_eval_depth.saturating_add(1);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(self)));
        self.defer_eval_depth = self.defer_eval_depth.saturating_sub(1);
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(payload) => std::panic::resume_unwind(payload),
        };
        let value = outcome?;
        if self.defer_eval_depth == 0 && self.doc.dirty {
            let flushed = self.doc.flush_document()?;
            if self.in_transaction {
                self.doc = (*flushed).clone();
            } else {
                let graph = flushed.graph.clone();
                self.publish((*flushed).clone(), (*graph).clone())?;
            }
        }
        Ok(value)
    }
    pub fn frame(&self) -> i32 {
        self.doc.frame()
    }
    pub fn subframe(&self) -> f32 {
        scene(self.doc.file.blend()).map_or(0.0, |v| v.float("r.subframe"))
    }
    /// Monotonic revision bumped on every non-frame scene mutation, open, or reset.
    pub fn authored_rev(&self) -> u64 {
        self.doc.authored_rev
    }
    /// Whether the document has unflushed edits pending evaluation.
    pub fn is_dirty(&self) -> bool {
        self.doc.dirty
    }
    /// Set or clear an ephemeral render-time override for `cycles.denoising_use_gpu`
    /// without mutating the authored `.blend` byte buffer (zero copy, O(1)).
    pub fn set_denoise_use_gpu_override(&mut self, value: Option<bool>) -> Option<bool> {
        let prev = self.doc.denoise_use_gpu_override;
        if prev != value {
            self.doc.denoise_use_gpu_override = value;
            self.doc.dirty = true;
            self.doc.lazy = Arc::new(LazyDoc::default());
        }
        prev
    }
    pub fn frame_set(&mut self, frame: i32) -> Result<()> {
        self.frame_set_subframe(frame, 0.)
    }
    pub fn frame_set_subframe(&mut self, frame: i32, subframe: f32) -> Result<()> {
        if !subframe.is_finite() {
            return Err(ShimError::value("non-finite subframe"));
        }
        if !(0.0..=1.0).contains(&subframe) {
            return Err(ShimError::range("subframe outside 0..1"));
        }
        if !(-1_048_574..=1_048_574).contains(&frame) {
            return Err(ShimError::range("frame outside scene limits"));
        }
        let scene = self.active_scene()?;
        self.writable(scene)?;
        let moved = self.frame() != frame || self.subframe().to_bits() != subframe.to_bits();
        let seek = |engine: &mut Self| {
            if !moved {
                return Ok(());
            }
            engine.edit_with_revs(true, true, |e| {
                e.int(scene.key, "r.cfra", frame.into())?;
                if e.value(scene.key)?.field("r.subframe").is_some() {
                    e.floats(scene.key, "r.subframe", &[subframe])?;
                }
                Ok(())
            })
        };
        if self.frame_eval_active || !frame_data::has_bindings(self.document()) {
            return seek(self);
        }
        // Publish the new frame and the data computed for it together.
        let before = self.doc.clone();
        let outcome = self.defer_edit_no_flush(|engine| {
            seek(engine)?;
            engine.refresh_frame_data()
        });
        if let Err(error) = outcome {
            self.doc = before;
            self.doc.clear_caches();
            return Err(error);
        }
        if self.defer_eval_depth == 0
            && !self.defer_eval
            && !self.in_transaction
            && self.has_live_observers()
        {
            self.flush_deferred()?;
        }
        Ok(())
    }
    pub fn scene_set_frame(&mut self, frame: i32) -> Result<()> {
        self.frame_set(frame)
    }
    pub fn depsgraph_update(&mut self) -> Result<()> {
        let was_dirty = self.doc.dirty;
        self.flush_deferred_eval()?;
        if was_dirty {
            return Ok(());
        }
        let doc = self.doc.reevaluated()?;
        let head = self.snapshot();
        if doc.graph.root() != head.root() {
            let graph = (*doc.graph).clone();
            self.publish(doc, graph)?;
        } else {
            self.doc.eval_cache.adopt_snapshot_if_same_root(&head);
        }
        Ok(())
    }

    fn handle(&self, key: Key) -> Result<Handle> {
        let generation = *self
            .doc
            .lifetimes
            .get(&key)
            .ok_or_else(|| ShimError::removed("unknown handle"))?;
        Ok(Handle { key, generation })
    }
    pub fn value(&self, h: Handle) -> Result<Value<'_>> {
        if self.handle(h.key)? != h {
            return Err(ShimError::removed("stale handle"));
        }
        h.key.value(self.document())
    }
    pub fn kind(&self, h: Handle) -> Result<Kind> {
        Ok(Kind::from_type(self.value(h)?.ty()))
    }
    fn writable(&self, h: Handle) -> Result<()> {
        self.value(h)?;
        let owner = Key::id(h.key.owner).value(self.document())?;
        if owner.ty() == "ID" || owner.ptr("id.lib") != 0 {
            return Err(ShimError::linked(
                "linked datablock: create a local override first",
            ));
        }
        Ok(())
    }
    pub fn items(&self, kind: Kind) -> Vec<Handle> {
        if kind.code().is_empty() {
            return vec![];
        }
        self.document()
            .ids(kind.code())
            .filter_map(|v| self.handle(Key::id(v.old())).ok())
            .collect()
    }
    pub fn find(&self, kind: Kind, name: &str) -> Result<Handle> {
        self.document()
            .ids(kind.code())
            .filter(|v| v.id_name() == name)
            .min_by_key(|v| v.ptr("id.lib") != 0)
            .ok_or_else(|| ShimError::missing(format!("{kind:?} {name:?}")))
            .and_then(|v| self.handle(Key::id(v.old())))
    }
    pub fn active_scene(&self) -> Result<Handle> {
        self.handle(Key::id(
            scene(self.document())
                .ok_or_else(|| ShimError::missing("no scene"))?
                .old(),
        ))
    }
    pub fn view_layer(&self) -> Result<Handle> {
        let sc = self.value(self.active_scene()?)?;
        let active = self
            .document()
            .ids("GLOB")
            .next()
            .map_or(0, |g| g.ptr("cur_view_layer"));
        let layer = sc
            .list("view_layers")
            .find(|v| v.old() == active)
            .or_else(|| sc.list("view_layers").next())
            .ok_or_else(|| ShimError::missing("no view layer"))?;
        self.handle(Key::data(sc.old(), layer.old()))
    }
    pub fn active_object(&self) -> Option<Handle> {
        let base = self.value(self.view_layer().ok()?).ok()?.follow("basact")?;
        self.handle(Key::id(base.ptr("object"))).ok()
    }
    pub fn selected_objects(&self) -> Result<Vec<Handle>> {
        self.value(self.view_layer()?)?
            .list("object_bases")
            .filter(|b| b.int("flag") & 1 != 0)
            .map(|b| self.handle(Key::id(b.ptr("object"))))
            .collect()
    }
    pub fn select(&mut self, selected: &[Handle], active: Option<Handle>) -> Result<()> {
        let layer = self.view_layer()?;
        self.writable(layer)?;
        let mut wanted = HashSet::new();
        for &h in selected.iter().chain(active.iter()) {
            if self.kind(h)? != Kind::Object {
                return Err(ShimError::value("expected an object"));
            }
        }
        wanted.extend(selected.iter().map(|h| h.old()));
        self.edit(|e| {
            let mut current = 0;
            for base in e.value(layer.key)?.list("object_bases") {
                let object = base.ptr("object");
                if active.is_some_and(|h| h.old() == object) {
                    current = base.old();
                }
                let flag = base.int("flag") & !1 | i64::from(wanted.remove(&object));
                e.int(Key::data(layer.key.owner, base.old()), "flag", flag)?;
            }
            if !wanted.is_empty() || (active.is_some() && current == 0) {
                return Err(ShimError::missing("object outside view layer"));
            }
            e.ptr(layer.key, "basact", current)
        })
    }

    pub fn reset(&mut self, spec: ResetSpec) -> Result<()> {
        let next = Self::from_bytes(&spec.encode()?)?;
        // A reset replaces the entire scene; drop any prior persistent worker
        // and clear cached lowering state so nothing leaks across documents.
        self.doc.eval_cache.clear();
        self.stop_renderer();
        self.publish(next.doc, (*next.store.head()).clone())
    }
    pub fn file_reset(&mut self, width: i32, height: i32, samples: i32, fps: i32) -> Result<()> {
        self.reset(ResetSpec {
            width,
            height,
            samples,
            fps,
            factory: false,
        })
    }
    pub fn file_open(&mut self, path: impl AsRef<Path>) -> Result<i32> {
        let next = Self::open(path)?;
        let count = next.document().ids("OB").count() as i32;
        // Opening a different .blend replaces the scene; drop any prior
        // persistent Cycles worker and clear cached lowering state so stale
        // scene/attribute state never leaks.
        self.doc.eval_cache.clear();
        self.stop_renderer();
        self.publish(next.doc, (*next.store.head()).clone())?;
        Ok(count)
    }
    pub fn file_open_copy(&mut self, path: impl AsRef<Path>) -> Result<i32> {
        self.file_open_copy_with_home(path, None)
    }
    /// Read back what [`Self::file_save_exact`] wrote. Unlike [`Self::file_open_copy`], linked
    /// libraries stay as the copy holds them instead of being read again from disk.
    pub fn file_open_exact(&mut self, path: impl AsRef<Path>) -> Result<i32> {
        self.open_copy(path.as_ref(), None, false)
    }
    pub fn file_open_copy_with_home(
        &mut self,
        path: impl AsRef<Path>,
        document_path: Option<&Path>,
    ) -> Result<i32> {
        self.open_copy(path.as_ref(), document_path, true)
    }
    fn open_copy(
        &mut self,
        path: &Path,
        document_path: Option<&Path>,
        reload_libraries: bool,
    ) -> Result<i32> {
        // Parse once, transferring ownership of uncompressed file bytes
        // straight into `Blend` so reading `GLOB.filename` never duplicates or
        // re-parses the `.blend` stream.
        let (authored, original) = read_and_parse_blend(path)?;
        // Prefer the authoring session's live document path (for resolving //
        // relative caches/textures when a .blend was moved between directories
        // or machines), falling back to self.doc.path or GLOB.filename.
        let mut home = document_path
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.doc.path.clone());
        if home.as_os_str().is_empty()
            && let Some(global) = authored.ids("GLOB").next()
        {
            home = PathBuf::from(global.string("filename"));
        }
        let (authored, original) = if reload_libraries {
            let reload_base = if home.as_os_str().is_empty() {
                path
            } else {
                home.as_path()
            };
            reload_linked_libraries(authored, original, reload_base)?
        } else {
            (authored, original)
        };
        let doc = Document::from_parsed_blend(
            authored,
            original,
            home,
            None,
            Some(self.doc.file.namespace()),
            Some(self.doc.file.document_id()),
            Some(Arc::clone(&self.doc.eval_cache)),
        )?;
        let count = doc.file.blend().ids("OB").count() as i32;
        let graph = (*doc.graph).clone();
        self.publish(doc, graph)?;
        Ok(count)
    }
    pub fn file_generation(&self) -> u64 {
        self.doc.generation
    }
    pub fn file_path(&self) -> String {
        self.doc.path.to_string_lossy().into_owned()
    }
    pub fn file_set_filepath(&mut self, path: Option<&str>) -> Result<()> {
        if path.is_some_and(|p| p.contains('\0')) {
            return Err(ShimError::value("NUL in file path"));
        }
        let path = PathBuf::from(path.unwrap_or_default());
        let moved = path.parent() != self.doc.path.parent();
        self.doc.path = path;
        // Relative textures and libraries follow the document. A location
        // that lacks them keeps the last evaluated graph, as a save-as does.
        if moved
            && let Ok(mut doc) = Document::from_parsed_blend(
                self.document().clone_shared(),
                None,
                self.doc.path.clone(),
                Some(&self.doc),
                Some(self.doc.file.namespace()),
                Some(self.doc.file.document_id()),
                None,
            )
        {
            let head = self.snapshot();
            if doc.graph.root() != head.root() {
                doc.original = self.doc.original.clone();
                let graph = (*doc.graph).clone();
                self.publish(doc, graph)?;
            } else {
                self.doc.eval_cache.adopt_snapshot_if_same_root(&head);
            }
        }
        Ok(())
    }
    // The legacy exact copy is always an uncompressed stream: digests and
    // restores parse its blocks. `exact_save` keeps the original encoding.
    pub fn file_save_exact_bytes(&self, _path: impl AsRef<Path>) -> Result<Vec<u8>> {
        Ok(self.document().to_bytes(Compression::Raw)?)
    }
    pub fn file_save_exact_against(&self, _path: impl AsRef<Path>, _base: &[u8]) -> Result<&[u8]> {
        Ok(self.document().as_bytes())
    }
    pub fn file_save_exact(&self, path: impl AsRef<Path>) -> Result<u64> {
        write_blend_file(path.as_ref(), self.document())
    }
    pub fn file_save(&mut self, path: impl AsRef<Path>, copy: bool, compress: bool) -> Result<u64> {
        self.sync_frame_metadata()?;
        let path = path.as_ref();
        let len = if compress {
            write_file(path, &self.document().to_bytes(Compression::Zstd)?)?
        } else {
            write_blend_file(path, self.document())?
        };
        if !copy {
            self.doc.path = path.to_owned();
        }
        Ok(len)
    }
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<u64> {
        self.sync_frame_metadata()?;
        let len = if self.doc.authored.is_none()
            && let Some(ref original) = self.doc.original
        {
            write_file(path.as_ref(), original)?
        } else {
            write_blend_file(path.as_ref(), self.document())?
        };
        self.doc.path = path.as_ref().to_owned();
        Ok(len)
    }
    pub fn version(&self) -> String {
        "5.3.0".into()
    }
    pub fn tempdir_session(&self) -> Result<PathBuf> {
        if self.temp.get().is_none() {
            let _ = self.temp.set(tempfile::tempdir()?);
        }
        Ok(self.temp.get().unwrap().path().to_owned())
    }
}

fn reload_linked_libraries(
    authored: Blend<'static>,
    original: Option<Arc<[u8]>>,
    doc_path: &Path,
) -> Result<(Blend<'static>, Option<Arc<[u8]>>)> {
    if authored.libraries().next().is_some()
        && let Some(reloaded) = ba_data_abi::blend::linker::reload_libraries(&authored, doc_path)?
    {
        return Ok((Blend::from_owned_bytes(reloaded, usize::MAX)?, None));
    }
    Ok((authored, original))
}

fn read_and_parse_blend(path: &Path) -> Result<(Blend<'static>, Option<Arc<[u8]>>)> {
    if let Some(mapped) =
        crate::blend_bridge::open_mapped_blend(path, |bytes| strip_fluid_trailer(bytes).len())?
    {
        return Ok((Blend::from_shared_bytes(mapped, usize::MAX)?, None));
    }
    let mut raw = std::fs::read(path)?;
    let stripped_len = strip_fluid_trailer(&raw).len();
    raw.truncate(stripped_len);
    if raw.starts_with(b"BLENDER") {
        Ok((Blend::from_owned_bytes(raw, usize::MAX)?, None))
    } else {
        let original: Arc<[u8]> = Arc::from(raw.as_slice());
        let parsed = Blend::from_owned_bytes(raw, usize::MAX)?;
        Ok((parsed, Some(original)))
    }
}

fn blends_equal(a: &Blend<'_>, b: &Blend<'_>) -> bool {
    if a.same_backing(b) {
        return true;
    }
    if a.serialized_len() != b.serialized_len() {
        return false;
    }
    let mut ha = blake3::Hasher::new();
    let mut hb = blake3::Hasher::new();
    if a.write_to(&mut ha).is_err() || b.write_to(&mut hb).is_err() {
        return false;
    }
    ha.finalize() == hb.finalize()
}

fn write_blend_file(path: &Path, blend: &Blend<'_>) -> Result<u64> {
    struct CountingWriter<W> {
        inner: W,
        written: u64,
    }
    impl<W: Write> Write for CountingWriter<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.inner.write(buf)?;
            self.written += n as u64;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(parent)?;
    let written = {
        let buffered = std::io::BufWriter::with_capacity(1 << 20, &mut pending);
        let mut counting = CountingWriter {
            inner: buffered,
            written: 0,
        };
        blend.write_to(&mut counting)?;
        counting.flush()?;
        counting.written
    };
    pending.persist(path).map_err(|e| e.error)?;
    Ok(written)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<u64> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(parent)?;
    pending.write_all(bytes)?;
    pending.flush()?;
    pending.persist(path).map_err(|e| e.error)?;
    Ok(bytes.len() as u64)
}
