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
pub use bulk::{MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
mod custom;
pub mod drivers;
mod edit;
mod epochs;
mod fields;
pub use fields::FieldEdits;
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
pub mod media;
pub mod mesh;
mod nested;
mod paths;
mod pose;
pub use pose::{EvaluatedBone, EvaluatedPose};
mod properties;
pub mod render;
pub use render::{RenderCancel, preview_mesh};
mod reset;
mod rna;
pub use rna::{RnaRef, RnaValue};
mod types;

use crate::{SceneStore, cycles_live::LiveRenderer};
use ba_blend::{Blend, Compression, Value};
use ba_scene_graph::{H, Snapshot};
use edit::{Edit, Key};
pub use error::*;
pub use reset::ResetSpec;
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use types::unique_name;
pub use types::{Handle, HandleTable, Kind};

static GENERATION: AtomicU64 = AtomicU64::new(1);
fn generation() -> u64 {
    GENERATION.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone)]
struct Document {
    file: Arc<crate::blend_bridge::BlendSidecar>,
    evaluated: Option<Arc<crate::blend_bridge::BlendSidecar>>,
    graph: Arc<Snapshot>,
    pending_writes: Vec<drivers::PendingAnimWrite>,
    stacks: std::collections::BTreeMap<Key, eval::StackHook>,
    // A raw stream already lives in Blend; keep only the original compressed
    // representation separately, until the first actual edit.
    original: Option<Arc<[u8]>>,
    path: PathBuf,
    generation: u64,
    lifetimes: Arc<HashMap<Key, u64>>,
    object_ids: Arc<std::sync::OnceLock<HashMap<String, ba_scene_graph::Id>>>,
    dirty_images: Arc<HashSet<u64>>,
    ephemeral_packed: Arc<HashSet<u64>>,
    eval_cache: Arc<crate::blend_bridge::EvalCache>,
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
    fn parse_with_identity(
        bytes: &[u8],
        path: PathBuf,
        previous: Option<&Self>,
        _on_disk: bool,
        namespace: Option<ba_scene_graph::Id>,
        document_id: Option<ba_scene_graph::Id>,
    ) -> Result<Self> {
        let eval_cache = previous
            .map(|doc| Arc::clone(&doc.eval_cache))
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
                (cached_file, None, cached_graph, None)
            }
        } else {
            let authored = Blend::from_reader(bytes, usize::MAX)?;
            let patches = eval::compute_channel_patches(&authored)?;
            let (namespace, document_id) =
                crate::blend_bridge::derive_identity(&authored, namespace, document_id);
            match patches {
                Some(patched) => {
                    let (sampled, graph) = eval::lower_in_memory(
                        &patched,
                        &path,
                        Some(namespace),
                        Some(document_id),
                        Some(&eval_cache),
                    )?;
                    let original = Arc::clone(sampled.original());
                    let file = Arc::new(crate::blend_bridge::BlendSidecar::unlowered(
                        authored,
                        namespace,
                        document_id,
                        original,
                    ));
                    (file, Some(sampled), graph, None)
                }
                None => {
                    let loaded = crate::blend_bridge::load_blend_cached(
                        authored,
                        dir,
                        Some(namespace),
                        Some(document_id),
                        Some(&eval_cache),
                    )?;
                    let sidecar = Arc::new(loaded.sidecar);
                    let graph = Arc::clone(sidecar.original());
                    let cache_entry = use_init_cache
                        .then(|| {
                            init_digest
                                .map(|digest| (digest, Arc::clone(&sidecar), Arc::clone(&graph)))
                        })
                        .flatten();
                    (sidecar, None, graph, cache_entry)
                }
            }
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
        let fresh = generation();
        let mut lifetimes = HashMap::with_capacity(file.blend().blocks().len());
        for key in keys(file.blend()) {
            let lifetime = previous
                .and_then(|d| d.lifetimes.get(&key))
                .copied()
                .unwrap_or(fresh);
            lifetimes.insert(key, lifetime);
        }
        let mut doc = Self {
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
            lifetimes: Arc::new(lifetimes),
            object_ids: Arc::new(std::sync::OnceLock::new()),
            dirty_images: previous
                .map(|d| Arc::clone(&d.dirty_images))
                .unwrap_or_default(),
            ephemeral_packed: previous
                .map(|d| Arc::clone(&d.ephemeral_packed))
                .unwrap_or_default(),
            eval_cache,
        };
        doc.apply_stacks_only()?;
        doc.object_ids = Arc::new(std::sync::OnceLock::new());
        Ok(doc)
    }
    fn frame(&self) -> i32 {
        scene(self.file.blend()).map_or(1, |v| v.int("r.cfra") as i32)
    }
    pub(super) fn object_entity_id(&self, name: &str) -> Option<ba_scene_graph::Id> {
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
    fn bytes(&self) -> &[u8] {
        self.original
            .as_deref()
            .unwrap_or_else(|| self.file.blend().as_bytes())
    }
}

#[derive(Clone)]
pub struct Checkpoint {
    document: Document,
    snapshot: Arc<Snapshot>,
}

impl Checkpoint {
    pub fn exact_save(&self) -> &[u8] {
        self.document.bytes()
    }
    pub fn document(&self) -> &Blend<'static> {
        self.document.file.blend()
    }
    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }
}

#[derive(Debug)]
pub struct Diff {
    pub authored_changed: bool,
    pub added_slabs: Vec<H>,
    pub removed_slabs: Vec<H>,
}

pub struct NativeEngine {
    doc: Document,
    store: SceneStore,
    epochs: epochs::Epochs,
    renderer: Option<LiveRenderer>,
    cancel: RenderCancel,
    gpu: bool,
    temp: std::sync::OnceLock<tempfile::TempDir>,
}

fn strip_fluid_trailer(bytes: &[u8]) -> &[u8] {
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
        let raw = std::fs::read(path)?;
        Self::load(strip_fluid_trailer(&raw), path.to_owned())
    }
    pub fn open_at(path: impl AsRef<Path>, frame: Option<i32>) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read(path)?;
        let bytes = strip_fluid_trailer(&raw);
        if let Some(frame) = frame {
            if !(-1_048_574..=1_048_574).contains(&frame) {
                return Err(ShimError::range("frame outside scene limits"));
            }
            let blend = Blend::from_reader(bytes, usize::MAX)?;
            let current = scene(&blend).map_or(1, |v| v.int("r.cfra") as i32);
            if current != frame {
                let target = scene(&blend).ok_or_else(|| ShimError::missing("no scene"))?;
                let mut edit = Edit::new(&blend);
                edit.int(Key::id(target.old()), "r.cfra", frame.into())?;
                let patched = edit.finish()?;
                return Self::load(&patched, path.to_owned());
            }
        }
        Self::load(bytes, path.to_owned())
    }
    fn load(bytes: &[u8], path: PathBuf) -> Result<Self> {
        let doc = Document::parse(bytes, path, None)?;
        let graph = (*doc.graph).clone();
        Ok(Self {
            doc,
            store: SceneStore::new(graph),
            renderer: None,
            cancel: RenderCancel::default(),
            epochs: epochs::Epochs::default(),
            gpu: false,
            temp: std::sync::OnceLock::new(),
        })
    }
    pub fn document(&self) -> &Blend<'static> {
        self.doc.file.blend()
    }
    pub fn exact_save(&self) -> &[u8] {
        self.doc.bytes()
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.store.head()
    }
    pub fn eval_cache_stats(&self) -> (u64, u64) {
        (self.doc.eval_cache.hits(), self.doc.eval_cache.misses())
    }
    pub fn warnings(&self) -> &[String] {
        self.doc.evaluated().warnings()
    }
    /// The evaluated BSG1 entity id of the authored scene object named `name`,
    /// distinct from any synthetic instance copies sharing that name.
    pub fn object_entity_id(&self, name: &str) -> Option<ba_scene_graph::Id> {
        self.doc.object_entity_id(name)
    }
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            document: self.doc.clone(),
            snapshot: self.snapshot(),
        }
    }
    pub fn diff(&self, checkpoint: &Checkpoint) -> Diff {
        let now = self.snapshot();
        Diff {
            authored_changed: self.exact_save() != checkpoint.exact_save(),
            added_slabs: now.diff(&checkpoint.snapshot).collect(),
            removed_slabs: checkpoint.snapshot.diff(&now).collect(),
        }
    }
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        if self
            .renderer
            .as_ref()
            .is_none_or(LiveRenderer::is_explicit_only)
            && self.epochs.readers.iter().all(|r| r.strong_count() == 0)
        {
            self.store = SceneStore::new((*checkpoint.snapshot).clone());
            if let Some(live) = &self.renderer {
                live.reattach(&self.store);
            }
            self.doc = checkpoint.document.clone();
            self.epochs = epochs::Epochs::default();
            return Ok(());
        }
        self.publish(checkpoint.document.clone(), (*checkpoint.snapshot).clone())
    }
    /// Keep intermediate states private, even from live render subscribers.
    /// Dropping the candidate rolls back both `Err` and unwinding closures.
    pub fn transaction<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut staged = Self {
            doc: self.doc.clone(),
            store: SceneStore::new((*self.snapshot()).clone()),
            renderer: None,
            cancel: RenderCancel::default(),
            epochs: epochs::Epochs::default(),
            gpu: self.gpu,
            temp: std::sync::OnceLock::new(),
        };
        let result = run(&mut staged)?;
        let graph = staged.snapshot();
        if graph.revision() != self.snapshot().revision() {
            self.publish(staged.doc, (*graph).clone())?;
        } else {
            self.doc = staged.doc;
        }
        Ok(result)
    }
    fn replace_bytes(&mut self, bytes: Vec<u8>) -> Result<()> {
        if bytes == self.document().as_bytes() {
            return Ok(());
        }
        let doc = Document::parse(&bytes, self.doc.path.clone(), Some(&self.doc))?;
        let graph = (*doc.graph).clone();
        self.publish(doc, graph)
    }
    fn edit<T>(&mut self, stage: impl FnOnce(&mut Edit<'_>) -> Result<T>) -> Result<T> {
        let mut editor = Edit::new(self.document());
        let result = stage(&mut editor)?;
        let bytes = editor.finish()?;
        self.replace_bytes(bytes)?;
        Ok(result)
    }
    pub fn frame(&self) -> i32 {
        self.doc.frame()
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
        self.edit(|e| {
            e.int(scene.key, "r.cfra", frame.into())?;
            if e.value(scene.key)?.field("r.subframe").is_some() {
                e.floats(scene.key, "r.subframe", &[subframe])?;
            }
            Ok(())
        })
    }
    pub fn scene_set_frame(&mut self, frame: i32) -> Result<()> {
        self.frame_set(frame)
    }
    pub fn depsgraph_update(&mut self) -> Result<()> {
        let doc = self.doc.reevaluated()?;
        if doc.graph.root() != self.snapshot().root() {
            let graph = (*doc.graph).clone();
            self.publish(doc, graph)?;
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
        self.publish(next.doc, (*next.store.head()).clone())?;
        Ok(count)
    }
    pub fn file_open_copy(&mut self, path: impl AsRef<Path>) -> Result<i32> {
        let raw = std::fs::read(path)?;
        let bytes = strip_fluid_trailer(&raw);
        // A session without a path takes the one the copy recorded.
        let mut home = self.doc.path.clone();
        if home.as_os_str().is_empty() {
            let copy = Blend::from_reader(bytes, usize::MAX)?;
            if let Some(global) = copy.ids("GLOB").next() {
                home = PathBuf::from(global.string("filename"));
            }
        }
        let doc = Document::parse_with_identity(
            bytes,
            home,
            None,
            false,
            Some(self.doc.file.namespace()),
            Some(self.doc.file.document_id()),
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
            && let Ok(mut doc) = Document::parse_from(
                self.document().as_bytes(),
                self.doc.path.clone(),
                Some(&self.doc),
                false,
            )
            && doc.graph.root() != self.snapshot().root()
        {
            doc.original = self.doc.original.clone();
            let graph = (*doc.graph).clone();
            self.publish(doc, graph)?;
        }
        Ok(())
    }
    // The legacy exact copy is always an uncompressed stream: digests and
    // restores parse its blocks. `exact_save` keeps the original encoding.
    pub fn file_save_exact_bytes(&self, _path: impl AsRef<Path>) -> Result<Vec<u8>> {
        Ok(self.document().as_bytes().to_vec())
    }
    pub fn file_save_exact_against(&self, _path: impl AsRef<Path>, _base: &[u8]) -> Result<&[u8]> {
        Ok(self.document().as_bytes())
    }
    pub fn file_save_exact(&self, path: impl AsRef<Path>) -> Result<u64> {
        write_file(path.as_ref(), self.document().as_bytes())
    }
    pub fn file_save(&mut self, path: impl AsRef<Path>, copy: bool, compress: bool) -> Result<u64> {
        let path = path.as_ref();
        let len = if compress {
            write_file(path, &self.document().to_bytes(Compression::Zstd)?)?
        } else {
            write_file(path, self.document().as_bytes())?
        };
        if !copy {
            self.doc.path = path.to_owned();
        }
        Ok(len)
    }
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<u64> {
        let len = write_file(path.as_ref(), self.exact_save())?;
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
