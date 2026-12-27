//! A byte-preserving block index. Payloads stay in file order; SDNA is
//! consulted only for typed access, never to reserialize unknown data.
use crate::{Block, Compression, Dna, Error, Header, Result, Value, compression};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// Parsed SDNA payloads are reused across edits of the same document. The
/// payload bytes are the cache key, so a changed schema is parsed afresh.
type CachedDna = (Weak<Dna>, Arc<[u8]>);
static DNA_CACHE: OnceLock<Mutex<Vec<CachedDna>>> = OnceLock::new();

fn parse_dna_cached(payload: &[u8], header: Header) -> Result<Arc<Dna>> {
    let cache = DNA_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(weak, _)| weak.strong_count() > 0);
    for (weak, raw) in guard.iter() {
        if raw.as_ref() == payload
            && let Some(dna) = weak.upgrade()
        {
            return Ok(dna);
        }
    }
    let dna = Arc::new(Dna::parse(payload, header)?);
    guard.push((Arc::downgrade(&dna), Arc::from(payload)));
    Ok(dna)
}

fn dna_payload_cached(dna: &Arc<Dna>) -> Option<Arc<[u8]>> {
    let cache = DNA_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(weak, _)| weak.strong_count() > 0);
    for (weak, raw) in guard.iter() {
        if let Some(existing) = weak.upgrade()
            && Arc::ptr_eq(&existing, dna)
        {
            return Some(Arc::clone(raw));
        }
    }
    None
}

/// Indexed ID names and per-stem suffixes for O(1) datablock naming. Shared by
/// the revisions of one document and updated incrementally by edits.
#[derive(Default)]
pub struct NameIndex {
    inner: Mutex<NameInner>,
}

#[derive(Default)]
struct NameInner {
    built: HashSet<[u8; 2]>,
    names: HashMap<[u8; 2], HashSet<String>>,
    hints: HashMap<([u8; 2], String), usize>,
}

fn code_pair(code: &str) -> Option<[u8; 2]> {
    let bytes = code.as_bytes();
    (bytes.len() == 2).then(|| [bytes[0], bytes[1]])
}

impl NameIndex {
    pub fn reset(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.built.clear();
        inner.names.clear();
        inner.hints.clear();
    }

    fn ensure(inner: &mut NameInner, file: &Blend<'_>, key: [u8; 2]) {
        if inner.built.contains(&key) {
            return;
        }
        let mut names = HashSet::new();
        if let Ok(code) = std::str::from_utf8(&key) {
            for value in file.ids(code) {
                let lib = if value.ty() == "ID" {
                    value.ptr("lib")
                } else {
                    value.ptr("id.lib")
                };
                if lib == 0 {
                    names.insert(value.id_name().to_owned());
                }
            }
        }
        inner.names.insert(key, names);
        inner.built.insert(key);
    }

    /// Return whether `name` is currently used by any ID of `code` (O(1) after
    /// the lazy per-code index is built).
    pub fn contains(&self, file: &Blend<'_>, code: &str, name: &str) -> bool {
        let Some(key) = code_pair(code) else {
            return false;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::ensure(&mut inner, file, key);
        inner
            .names
            .get(&key)
            .is_some_and(|names| names.contains(name))
    }

    /// Return `name` if free for `code`, or the first free numeric suffix.
    pub fn unique_name(
        &self,
        file: &Blend<'_>,
        code: &str,
        name: &str,
        max: usize,
    ) -> Option<String> {
        let key = code_pair(code)?;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::ensure(&mut inner, file, key);
        let used = inner.names.get(&key).unwrap();
        if !used.contains(name) {
            return Some(name.to_owned());
        }
        let stem = name
            .rsplit_once('.')
            .filter(|(_, s)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
            .map_or(name, |(s, _)| s);
        let hint_key = (key, stem.to_owned());
        let start = inner.hints.get(&hint_key).copied().unwrap_or(1);
        let limit = used.len() + 1;
        let mut i = start.min(limit).max(1);
        while i <= limit {
            let suffix = format!(".{i:03}");
            let end = stem.floor_char_boundary(max.saturating_sub(suffix.len()).min(stem.len()));
            let candidate = format!("{}{suffix}", &stem[..end]);
            if !used.contains(candidate.as_str()) {
                inner.hints.insert(hint_key, i + 1);
                return Some(candidate);
            }
            i += 1;
        }
        None
    }

    pub fn add(&self, code: &str, name: &str) {
        let Some(key) = code_pair(code) else {
            return;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.built.contains(&key)
            && let Some(names) = inner.names.get_mut(&key)
        {
            names.insert(name.to_owned());
        }
    }

    pub fn remove(&self, code: &str, name: &str) {
        let Some(key) = code_pair(code) else {
            return;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.built.contains(&key)
            && let Some(names) = inner.names.get_mut(&key)
        {
            names.remove(name);
            inner.hints.retain(|(code, _), _| *code != key);
        }
    }
}

#[derive(Default)]
struct IdList {
    order: Vec<u64>,
    set: HashSet<u64>,
}

/// Indexed ID block addresses by four-byte block code. Built lazily once per
/// code and appended/removed incrementally by edits.
#[derive(Default)]
pub struct IdIndex {
    inner: Mutex<HashMap<[u8; 4], IdList>>,
}

impl IdIndex {
    pub fn reset(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn get(&self, code: [u8; 4]) -> Option<Vec<u64>> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&code)
            .map(|list| list.order.clone())
    }

    fn put(&self, code: [u8; 4], order: Vec<u64>) {
        let set: HashSet<u64> = order.iter().copied().collect();
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(code)
            .or_insert(IdList { order, set });
    }

    pub fn insert(&self, code: [u8; 4], old: u64) {
        if let Some(list) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&code)
            && list.set.insert(old)
        {
            list.order.push(old);
        }
    }

    pub fn remove(&self, code: [u8; 4], old: u64) {
        if let Some(list) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&code)
            && list.set.remove(&old)
        {
            list.order.retain(|v| *v != old);
        }
    }
}

type SharedBacking = Arc<dyn AsRef<[u8]> + Send + Sync>;

enum BlendBytes<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<Vec<u8>>),
    External(SharedBacking),
}

impl<'a> BlendBytes<'a> {
    fn from_cow(cow: Cow<'a, [u8]>) -> Self {
        match cow {
            Cow::Borrowed(b) => Self::Borrowed(b),
            Cow::Owned(v) => Self::Shared(Arc::new(v)),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(b) => b,
            Self::Shared(v) => v.as_slice(),
            Self::External(e) => e.as_ref().as_ref(),
        }
    }

    fn to_owned_backing(&self) -> BlendBytes<'static> {
        match self {
            Self::Borrowed(b) => BlendBytes::Shared(Arc::new(b.to_vec())),
            Self::Shared(v) => BlendBytes::Shared(Arc::clone(v)),
            Self::External(e) => BlendBytes::External(Arc::clone(e)),
        }
    }

    fn make_mut(&mut self) -> &mut Vec<u8> {
        match self {
            Self::Shared(_) => {}
            Self::Borrowed(b) => *self = Self::Shared(Arc::new(b.to_vec())),
            Self::External(e) => *self = Self::Shared(Arc::new(e.as_ref().as_ref().to_vec())),
        }
        match self {
            Self::Shared(v) => Arc::make_mut(v),
            Self::Borrowed(_) | Self::External(_) => unreachable!(),
        }
    }
}

/// High-bit tag distinguishing overlay-allocated block tokens from base file
/// offsets inside `Blend` and `Value`. Never exposed as a serialized offset.
const OVERLAY_START_BIT: usize = 1usize << (usize::BITS - 1);

fn is_tracked_id(code: [u8; 4], old: u64) -> bool {
    old != 0 && !matches!(&code, b"REND" | b"TEST" | b"DNA1" | b"ENDB")
}

/// Block header metadata without its serialized file offset, allowing O(1)
/// lookups on documents carrying uncommitted structural edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMeta {
    pub code: [u8; 4],
    pub old: u64,
    pub sdna: usize,
    pub count: usize,
    pub len: usize,
}

impl From<&Block> for BlockMeta {
    fn from(b: &Block) -> Self {
        Self {
            code: b.code,
            old: b.old,
            sdna: b.sdna,
            count: b.count,
            len: b.len,
        }
    }
}

/// One newly added block in a [`BlockDelta`].
pub struct AddedBlockSpec {
    /// Owning ID address for `DATA` blocks, or `None` for top-level ID blocks.
    pub owner: Option<u64>,
    pub code: [u8; 4],
    pub old: u64,
    pub sdna: usize,
    pub count: usize,
    pub payload: Vec<u8>,
}

/// Incremental structural and payload edit applied to a [`Blend`] in O(|delta|)
/// time without copying untouched blocks or flattening the `.blend` buffer.
#[derive(Default)]
pub struct BlockDelta {
    /// Added ID and DATA blocks in insertion order.
    pub added: Vec<AddedBlockSpec>,
    /// Deleted pre-existing ID block addresses.
    pub deleted_ids: Vec<u64>,
    /// Deleted pre-existing DATA blocks as `(owner_old, data_old)`.
    pub deleted_data: Vec<(u64, u64)>,
    /// Same-length payload replacements for surviving ID blocks: `(id_old, payload)`.
    pub changed_ids: Vec<(u64, Vec<u8>)>,
    /// Same-length payload replacements for surviving DATA blocks: `(owner_old, data_old, payload)`.
    pub changed_data: Vec<(u64, u64, Vec<u8>)>,
}

impl BlockDelta {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty()
            && self.deleted_ids.is_empty()
            && self.deleted_data.is_empty()
            && self.changed_ids.is_empty()
            && self.changed_data.is_empty()
    }
}

#[derive(Clone)]
struct BlockLayout {
    blocks: Vec<Block>,
    index: HashMap<u64, usize>,
    unique_data: HashMap<u64, usize>,
    // Duplicate DATA addresses are meaningful only within the owning ID.
    scoped: HashMap<(usize, u64), usize>,
    owners: Vec<usize>,
    owner_olds: Vec<u64>,
}

impl BlockLayout {
    fn owner_pos(&self, from: usize) -> Option<usize> {
        self.owners
            .partition_point(|&start| start <= from)
            .checked_sub(1)
    }

    fn owner_start(&self, from: usize) -> Option<usize> {
        self.owners.get(self.owner_pos(from)?).copied()
    }

    fn owner_old(&self, from: usize) -> Option<u64> {
        self.owner_olds.get(self.owner_pos(from)?).copied()
    }

    fn local_data(&self, from: usize, old: u64) -> Option<&Block> {
        let i = *self.unique_data.get(&old)?;
        let owner = self.owner_start(from)?;
        if i == usize::MAX {
            return self.blocks.get(*self.scoped.get(&(owner, old))?);
        }
        let b = self.blocks.get(i)?;
        (self.owner_start(b.start) == Some(owner)).then_some(b)
    }
}

#[derive(Clone)]
struct AddedBlock {
    /// Header with `start = OVERLAY_START_BIT | slot_idx`.
    block: Block,
    /// Owning ID `old` address (`block.old` for ID blocks).
    owner_old: u64,
    /// Shared payload so copy-on-write cloning of the overlay never copies
    /// mesh or packed-texture bytes.
    payload: Arc<[u8]>,
}

/// Copy-on-write delta layer over an immutable base `.blend` buffer and layout.
#[derive(Clone, Default)]
struct BlockOverlay {
    /// Same-length payload overrides for base blocks, keyed by base `block.start`.
    base_overrides: HashMap<usize, Arc<[u8]>>,
    /// Deleted base ID block addresses.
    deleted_ids: HashSet<u64>,
    /// Deleted base DATA blocks as `(owner_old, data_old)`.
    deleted_data: HashSet<(u64, u64)>,
    /// Arena of added blocks; `None` once deleted so slot indices stay stable
    /// and deleted payloads are released immediately.
    added: Vec<Option<AddedBlock>>,
    /// Added ID slot indices in insertion order.
    added_id_order: Vec<usize>,
    /// Added ID lookup: `id_old -> slot_idx`.
    added_ids: HashMap<u64, usize>,
    /// Added DATA slot indices per owning ID in insertion order.
    added_data_order: HashMap<u64, Vec<usize>>,
    /// Added DATA lookup scoped by owner: `(owner_old, data_old) -> slot_idx`.
    added_data_by_owner: HashMap<(u64, u64), usize>,
    /// Added DATA unscoped lookup: `data_old -> slot_idx` (`usize::MAX` if duplicated).
    added_data_unique: HashMap<u64, usize>,
    /// Number of currently live added blocks.
    live_added_count: usize,
    /// True once any block has been added or deleted.
    structural: bool,
}

/// Lazily computed file-order block directory with exact serialized `start`
/// offsets. Built without copying any block payload bytes.
struct MaterializedLayout {
    layout: BlockLayout,
    /// Parallel to `layout.blocks`: maps each materialized index back to its
    /// internal raw token (base `block.start` or `OVERLAY_START_BIT | slot`).
    raw_starts: Vec<usize>,
    /// Reverse map from internal raw token to serialized `block.start`.
    raw_to_real: HashMap<usize, usize>,
}

pub struct Blend<'a> {
    header: Header,
    bytes: BlendBytes<'a>,
    /// Copy-on-write per-block payload and structural overlay. Lets edits,
    /// frame seeks and channel patches share the immutable base buffer in O(1)
    /// without copying multi-hundred-MB `.blend` files.
    overlay: Option<Arc<BlockOverlay>>,
    materialized_layout: OnceLock<MaterializedLayout>,
    materialized_bytes: OnceLock<Vec<u8>>,
    layout: Arc<BlockLayout>,
    dna: Arc<Dna>,
    names: Arc<NameIndex>,
    ids: Arc<IdIndex>,
    evaluation: crate::scene::InstanceMode,
    root_bound: Option<PathBuf>,
}

impl<'a> Blend<'a> {
    /// Parse without a caller-imposed decompression limit.
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        Self::parse_with_limit(input, usize::MAX)
    }

    pub fn parse_with_limit(input: &'a [u8], max_inflated: usize) -> Result<Self> {
        Self::index(compression::decode(input, max_inflated)?, None)
    }

    /// Parse owned raw bytes while reusing `dna` when the DNA1 payload is
    /// unchanged; otherwise the payload is parsed into a fresh schema.
    pub fn from_bytes_with_dna(bytes: Vec<u8>, dna: Arc<Dna>) -> Result<Self> {
        Self::index(Cow::Owned(bytes), Some(dna))
    }

    /// O(1) shallow clone into an owned `Blend<'static>` sharing the base byte
    /// buffer, layout, and copy-on-write overlay.
    pub fn clone_shared(&self) -> Blend<'static> {
        Blend {
            header: self.header,
            bytes: self.bytes.to_owned_backing(),
            overlay: self.overlay.clone(),
            materialized_layout: OnceLock::new(),
            materialized_bytes: OnceLock::new(),
            layout: Arc::clone(&self.layout),
            dna: Arc::clone(&self.dna),
            names: Arc::clone(&self.names),
            ids: Arc::clone(&self.ids),
            evaluation: self.evaluation,
            root_bound: self.root_bound.clone(),
        }
    }

    /// Construct an owned `Blend<'static>` from `bytes` produced by in-place
    /// scalar payload edits on `self` (identical length, block layout, headers,
    /// IDs, and DNA). Reuses every parsed index without rescanning block headers.
    pub fn with_in_place_bytes(&self, bytes: Vec<u8>) -> Result<Blend<'static>> {
        let layout = if self.is_structural() {
            let ml = self.materialize_layout();
            let expected = ml
                .layout
                .blocks
                .last()
                .map_or(self.header.len_bytes(), |b| b.start + b.len);
            if bytes.len() != expected {
                return Err(Error::Invalid("in-place blend byte length mismatch"));
            }
            Arc::new(ml.layout.clone())
        } else {
            if bytes.len() != self.bytes.as_slice().len() {
                return Err(Error::Invalid("in-place blend byte length mismatch"));
            }
            Arc::clone(&self.layout)
        };
        Ok(Blend {
            header: self.header,
            bytes: BlendBytes::Shared(Arc::new(bytes)),
            overlay: None,
            materialized_layout: OnceLock::new(),
            materialized_bytes: OnceLock::new(),
            layout,
            dna: Arc::clone(&self.dna),
            names: Arc::clone(&self.names),
            ids: Arc::clone(&self.ids),
            evaluation: self.evaluation,
            root_bound: self.root_bound.clone(),
        })
    }

    /// Construct an owned `Blend<'static>` sharing the base byte buffer and
    /// block layout, applying only per-block payload overrides keyed by
    /// serialized `block.start`. Each entry's byte length must match the target
    /// block's exact length.
    pub fn with_block_overrides(
        &self,
        patches: impl IntoIterator<Item = (usize, Vec<u8>)>,
    ) -> Result<Blend<'static>> {
        let mut next = self.clone_shared();
        let mut resolved: Vec<(usize, Vec<u8>)> = Vec::new();
        if self.is_structural() {
            let ml = self.materialize_layout();
            for (start, data) in patches {
                let idx = ml
                    .layout
                    .blocks
                    .binary_search_by_key(&start, |b| b.start)
                    .map_err(|_| Error::Invalid("block override offset not found"))?;
                if ml.layout.blocks[idx].len != data.len() {
                    return Err(Error::Invalid("block override length mismatch"));
                }
                resolved.push((ml.raw_starts[idx], data));
            }
        } else {
            for (start, data) in patches {
                let idx = self
                    .layout
                    .blocks
                    .binary_search_by_key(&start, |b| b.start)
                    .map_err(|_| Error::Invalid("block override offset not found"))?;
                if self.layout.blocks[idx].len != data.len() {
                    return Err(Error::Invalid("block override length mismatch"));
                }
                resolved.push((start, data));
            }
        }
        if resolved.is_empty() {
            return Ok(next);
        }
        let ov_arc = next
            .overlay
            .get_or_insert_with(|| Arc::new(BlockOverlay::default()));
        let ov = Arc::make_mut(ov_arc);
        for (raw_start, data) in resolved {
            let shared: Arc<[u8]> = Arc::from(data);
            if raw_start & OVERLAY_START_BIT != 0 {
                let slot = raw_start & !OVERLAY_START_BIT;
                if let Some(Some(entry)) = ov.added.get_mut(slot) {
                    entry.payload = shared;
                } else {
                    return Err(Error::Invalid("block override offset not found"));
                }
            } else {
                ov.base_overrides.insert(raw_start, shared);
            }
        }
        Ok(next)
    }

    /// Return a new `Blend<'static>` with `delta` applied via copy-on-write,
    /// leaving `self` untouched.
    pub fn with_delta(&self, delta: BlockDelta) -> Result<Blend<'static>> {
        let mut next = self.clone_shared();
        next.apply_delta_in_place(delta)?;
        Ok(next)
    }

    /// Apply `delta` in place in O(|delta|) time when the overlay is uniquely
    /// owned (copy-on-write cloning only overlay metadata, never payload bytes,
    /// when shared with a checkpoint). All entries are validated before any
    /// mutation so `self` is unchanged on error.
    pub fn apply_delta_in_place(&mut self, delta: BlockDelta) -> Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let existing_slots = self.overlay.as_ref().map_or(0, |ov| ov.added.len());
        if existing_slots
            .checked_add(delta.added.len())
            .is_none_or(|total| total >= OVERLAY_START_BIT)
        {
            return Err(Error::Invalid("overlay block index overflow"));
        }

        // Validate everything before mutating `self.overlay` or cached views.
        let mut new_ids: HashSet<u64> = HashSet::new();
        for spec in &delta.added {
            let probe = Block {
                code: spec.code,
                old: spec.old,
                sdna: spec.sdna,
                count: spec.count,
                len: spec.payload.len(),
                start: 0,
            };
            probe.validate_header(self.header)?;
            if spec.owner.is_none() {
                new_ids.insert(spec.old);
            }
        }
        let deleted_id_set: Option<HashSet<u64>> = (delta.deleted_ids.len() > 8)
            .then(|| delta.deleted_ids.iter().copied().collect());
        for spec in &delta.added {
            if let Some(owner_old) = spec.owner {
                if spec.code != *b"DATA" {
                    return Err(Error::Invalid("owned block must have DATA code"));
                }
                let deleted = match &deleted_id_set {
                    Some(set) => set.contains(&owner_old),
                    None => delta.deleted_ids.contains(&owner_old),
                };
                if deleted || (!new_ids.contains(&owner_old) && self.global_raw(owner_old).is_none())
                {
                    return Err(Error::Invalid("unknown DATA owner"));
                }
            }
        }
        let mut resolved_changed_ids = Vec::with_capacity(delta.changed_ids.len());
        for (id_old, payload) in &delta.changed_ids {
            let b = self
                .global_raw(*id_old)
                .ok_or(Error::Invalid("missing edited ID block"))?;
            if b.len != payload.len() {
                return Err(Error::Invalid("edited ID block length mismatch"));
            }
            resolved_changed_ids.push(b.start);
        }
        let mut resolved_changed_data = Vec::with_capacity(delta.changed_data.len());
        for (owner_old, data_old, payload) in &delta.changed_data {
            let b = self
                .local_data_by_owner_raw(*owner_old, *data_old)
                .ok_or(Error::Invalid("missing edited DATA block"))?;
            if b.len != payload.len() {
                return Err(Error::Invalid("edited DATA block length mismatch"));
            }
            resolved_changed_data.push(b.start);
        }

        // Infallible mutation phase.
        let has_structural = !delta.added.is_empty()
            || !delta.deleted_ids.is_empty()
            || !delta.deleted_data.is_empty();
        let ov_arc = self
            .overlay
            .get_or_insert_with(|| Arc::new(BlockOverlay::default()));
        let ov = Arc::make_mut(ov_arc);
        if has_structural {
            ov.structural = true;
        }

        for id_old in delta.deleted_ids {
            if let Some(slot) = ov.added_ids.remove(&id_old) {
                if ov.added[slot].take().is_some() {
                    ov.live_added_count -= 1;
                }
                if ov.added_id_order.last() == Some(&slot) {
                    ov.added_id_order.pop();
                }
            } else {
                ov.deleted_ids.insert(id_old);
                if let Some(&idx) = self.layout.index.get(&id_old) {
                    ov.base_overrides.remove(&self.layout.blocks[idx].start);
                }
            }
            if let Some(dslots) = ov.added_data_order.remove(&id_old) {
                for dslot in dslots {
                    if let Some(entry) = ov.added[dslot].take() {
                        ov.added_data_by_owner.remove(&(id_old, entry.block.old));
                        if ov.added_data_unique.get(&entry.block.old) == Some(&dslot) {
                            ov.added_data_unique.remove(&entry.block.old);
                        }
                        ov.live_added_count -= 1;
                    }
                }
            }
        }

        for (owner_old, data_old) in delta.deleted_data {
            if let Some(slot) = ov.added_data_by_owner.remove(&(owner_old, data_old)) {
                if ov.added[slot].take().is_some() {
                    ov.live_added_count -= 1;
                }
                if ov.added_data_unique.get(&data_old) == Some(&slot) {
                    ov.added_data_unique.remove(&data_old);
                }
            } else {
                ov.deleted_data.insert((owner_old, data_old));
                if let Some(&id_idx) = self.layout.index.get(&owner_old)
                    && let Some(b) = self
                        .layout
                        .local_data(self.layout.blocks[id_idx].start, data_old)
                {
                    ov.base_overrides.remove(&b.start);
                }
            }
        }

        for (raw_start, (_, payload)) in resolved_changed_ids.into_iter().zip(delta.changed_ids) {
            let shared: Arc<[u8]> = Arc::from(payload);
            if raw_start & OVERLAY_START_BIT != 0 {
                let slot = raw_start & !OVERLAY_START_BIT;
                if let Some(Some(entry)) = ov.added.get_mut(slot) {
                    entry.payload = shared;
                }
            } else {
                ov.base_overrides.insert(raw_start, shared);
            }
        }

        for (raw_start, (_, _, payload)) in
            resolved_changed_data.into_iter().zip(delta.changed_data)
        {
            let shared: Arc<[u8]> = Arc::from(payload);
            if raw_start & OVERLAY_START_BIT != 0 {
                let slot = raw_start & !OVERLAY_START_BIT;
                if let Some(Some(entry)) = ov.added.get_mut(slot) {
                    entry.payload = shared;
                }
            } else {
                ov.base_overrides.insert(raw_start, shared);
            }
        }

        for spec in delta.added {
            let slot = ov.added.len();
            let raw_start = OVERLAY_START_BIT | slot;
            let len = spec.payload.len();
            let block = Block {
                code: spec.code,
                old: spec.old,
                sdna: spec.sdna,
                count: spec.count,
                len,
                start: raw_start,
            };
            let (owner_old, is_data) = match spec.owner {
                Some(owner) => (owner, true),
                None => (spec.old, false),
            };
            ov.added.push(Some(AddedBlock {
                block,
                owner_old,
                payload: Arc::from(spec.payload),
            }));
            if is_data {
                ov.added_data_order.entry(owner_old).or_default().push(slot);
                if spec.old != 0 {
                    ov.added_data_by_owner.insert((owner_old, spec.old), slot);
                    ov.added_data_unique
                        .entry(spec.old)
                        .and_modify(|existing| *existing = usize::MAX)
                        .or_insert(slot);
                }
            } else {
                ov.added_id_order.push(slot);
                if is_tracked_id(spec.code, spec.old) {
                    ov.added_ids.insert(spec.old, slot);
                }
            }
            ov.live_added_count += 1;
        }

        if has_structural {
            self.materialized_layout = OnceLock::new();
        }
        self.materialized_bytes = OnceLock::new();
        Ok(())
    }

    /// Parse owned raw bytes of an edit, sharing the cached DNA, name index
    /// and ID index with the document it was edited from.
    pub fn from_edit_bytes(bytes: Vec<u8>, previous: &Blend<'_>) -> Result<Self> {
        let hint = previous.layout.blocks.len()
            + previous.overlay.as_ref().map_or(0, |ov| ov.live_added_count)
            + 8;
        Self::from_indexed(
            Cow::Owned(bytes),
            Some(Arc::clone(&previous.dna)),
            Some(Arc::clone(&previous.names)),
            Some(Arc::clone(&previous.ids)),
            true,
            hint,
        )
    }

    /// Rebuild a blend from an edit's already encoded block directory and byte
    /// stream, reusing the previous revision's maps instead of reparsing every
    /// block header. `old_to_new` maps previous block indices to the new list;
    /// `added` lists (block address, new index) for blocks the edit appended.
    pub fn from_edit_parts(
        previous: &Blend<'_>,
        bytes: Vec<u8>,
        blocks: Vec<Block>,
        owners: Vec<usize>,
        old_to_new: Vec<Option<usize>>,
        added: Vec<(u64, usize)>,
    ) -> Result<Self> {
        if previous.is_structural()
            || previous.layout.unique_data.values().any(|i| *i == usize::MAX)
        {
            return Self::from_indexed(
                Cow::Owned(bytes),
                Some(Arc::clone(&previous.dna)),
                Some(Arc::clone(&previous.names)),
                Some(Arc::clone(&previous.ids)),
                true,
                blocks.len() + 8,
            );
        }
        let mut index = previous.layout.index.clone();
        index.retain(|_, slot| {
            if let Some(new) = old_to_new.get(*slot).and_then(|value| *value) {
                *slot = new;
                true
            } else {
                false
            }
        });
        let mut unique_data = previous.layout.unique_data.clone();
        unique_data.retain(|_, slot| {
            if let Some(new) = old_to_new.get(*slot).and_then(|value| *value) {
                *slot = new;
                true
            } else {
                false
            }
        });
        for &(_old, new_index) in &added {
            let Some(block) = blocks.get(new_index) else {
                return Err(Error::Invalid("edit block index out of range"));
            };
            if block.code == *b"DATA" {
                if block.old != 0 {
                    unique_data.insert(block.old, new_index);
                }
            } else if is_tracked_id(block.code, block.old) {
                index.insert(block.old, new_index);
            }
        }
        let owner_olds: Vec<u64> = blocks
            .iter()
            .filter(|b| b.code != *b"DATA")
            .map(|b| b.old)
            .collect();
        Ok(Self {
            header: previous.header,
            bytes: BlendBytes::Shared(Arc::new(bytes)),
            overlay: None,
            materialized_layout: OnceLock::new(),
            materialized_bytes: OnceLock::new(),
            layout: Arc::new(BlockLayout {
                blocks,
                index,
                unique_data,
                scoped: HashMap::new(),
                owners,
                owner_olds,
            }),
            dna: Arc::clone(&previous.dna),
            names: Arc::clone(&previous.names),
            ids: Arc::clone(&previous.ids),
            evaluation: previous.evaluation,
            root_bound: previous.root_bound.clone(),
        })
    }

    fn index(bytes: Cow<'a, [u8]>, pre_dna: Option<Arc<Dna>>) -> Result<Self> {
        Self::from_indexed_backing(BlendBytes::from_cow(bytes), pre_dna, None, None, false, 16)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_indexed(
        bytes: Cow<'a, [u8]>,
        pre_dna: Option<Arc<Dna>>,
        names: Option<Arc<NameIndex>>,
        ids: Option<Arc<IdIndex>>,
        trusted: bool,
        reserve_hint: usize,
    ) -> Result<Self> {
        Self::from_indexed_backing(
            BlendBytes::from_cow(bytes),
            pre_dna,
            names,
            ids,
            trusted,
            reserve_hint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_indexed_backing(
        backing: BlendBytes<'a>,
        mut pre_dna: Option<Arc<Dna>>,
        names: Option<Arc<NameIndex>>,
        ids: Option<Arc<IdIndex>>,
        trusted: bool,
        reserve_hint: usize,
    ) -> Result<Self> {
        let bytes = backing.as_slice();
        let header = Header::parse(bytes)?;
        let mut offset = header.len_bytes();
        let mut blocks = Vec::with_capacity(reserve_hint);
        let mut dna: Option<Arc<Dna>> = None;
        let mut index = HashMap::with_capacity(reserve_hint);
        let mut owners = Vec::with_capacity(reserve_hint);
        let mut owner_olds = Vec::with_capacity(reserve_hint);
        let mut unique_data = HashMap::new();
        loop {
            let block = Block::parse(bytes, offset, header)?;
            offset = block.start + block.len;
            let last = block.code == *b"ENDB";
            if last && (block.len != 0 || offset != bytes.len()) {
                return Err(Error::Invalid("bad end block"));
            }
            if block.code == *b"DNA1" {
                if dna.is_some() {
                    return Err(Error::Invalid("duplicate DNA1"));
                }
                let payload = &bytes[block.start..offset];
                let loaded = match pre_dna.take() {
                    Some(cached) if trusted => cached,
                    Some(cached) => {
                        let same = match dna_payload_cached(&cached) {
                            Some(raw) => raw.as_ref() == payload,
                            None => cached
                                .encode()
                                .map(|encoded| encoded == payload)
                                .unwrap_or(false),
                        };
                        if same {
                            cached
                        } else {
                            parse_dna_cached(payload, header)?
                        }
                    }
                    None => parse_dna_cached(payload, header)?,
                };
                dna = Some(loaded);
            }
            // Blender uses separate libmap and datamap namespaces. The
            // stack address of REND can even be identical to GLOB.
            if block.code == *b"DATA" {
                if owners.is_empty() {
                    return Err(Error::Invalid("orphan DATA block"));
                }
                if block.old != 0 {
                    unique_data
                        .entry(block.old)
                        .and_modify(|i| *i = usize::MAX)
                        .or_insert(blocks.len());
                }
            } else {
                owners.push(block.start);
                owner_olds.push(block.old);
                if is_tracked_id(block.code, block.old)
                    && index.insert(block.old, blocks.len()).is_some()
                {
                    return Err(Error::Invalid("duplicate ID address"));
                }
            }
            blocks.push(block);
            if last {
                break;
            }
        }
        let dna = dna.ok_or(Error::Invalid("missing DNA1"))?;
        let has_duplicate_data = unique_data.values().any(|i| *i == usize::MAX);
        let mut scoped = HashMap::new();
        if !trusted || has_duplicate_data {
            let mut owner = 0;
            for (i, b) in blocks.iter().enumerate() {
                if b.code != *b"DATA" {
                    owner = b.start;
                }
                if b.code == *b"DATA"
                    && unique_data.get(&b.old) == Some(&usize::MAX)
                    && scoped.insert((owner, b.old), i).is_some()
                {
                    return Err(Error::Invalid("duplicate DATA address within ID"));
                }
                if !trusted && b.sdna != 0 {
                    let st = dna
                        .structure(b.sdna)
                        .ok_or(Error::Invalid("bad SDNA index"))?;
                    if st.size == 0
                        || b.count == 0
                        || st.size.checked_mul(b.count) != Some(b.len)
                    {
                        return Err(Error::Invalid("inconsistent typed block size"));
                    }
                }
            }
        }
        Ok(Self {
            header,
            bytes: backing,
            overlay: None,
            materialized_layout: OnceLock::new(),
            materialized_bytes: OnceLock::new(),
            layout: Arc::new(BlockLayout {
                blocks,
                index,
                unique_data,
                scoped,
                owners,
                owner_olds,
            }),
            dna,
            names: names.unwrap_or_default(),
            ids: ids.unwrap_or_default(),
            evaluation: crate::scene::InstanceMode::Render,
            root_bound: None,
        })
    }

    #[inline]
    fn is_structural(&self) -> bool {
        self.overlay.as_ref().is_some_and(|ov| ov.structural)
    }

    fn materialize_layout(&self) -> &MaterializedLayout {
        self.materialized_layout.get_or_init(|| {
            let ov = self
                .overlay
                .as_deref()
                .expect("materialize_layout requires an overlay");
            let h = self.header;
            let head_size = h.block_size();
            let cap = self.layout.blocks.len() + ov.live_added_count;
            let mut blocks = Vec::with_capacity(cap);
            let mut raw_starts = Vec::with_capacity(cap);
            let mut raw_to_real = HashMap::with_capacity(cap);
            let mut index = HashMap::with_capacity(self.layout.index.len() + ov.added_ids.len());
            let mut unique_data = HashMap::with_capacity(
                self.layout.unique_data.len() + ov.added_data_by_owner.len(),
            );
            let mut owners = Vec::with_capacity(self.layout.owners.len() + ov.added_ids.len());
            let mut owner_olds = Vec::with_capacity(self.layout.owners.len() + ov.added_ids.len());
            let mut has_duplicate_data = false;
            let mut cursor = h.len_bytes();

            let mut push_block = |src: Block, raw_start: usize| {
                let start = cursor + head_size;
                cursor = start + src.len;
                let idx = blocks.len();
                if src.code == *b"DATA" {
                    if src.old != 0 {
                        unique_data
                            .entry(src.old)
                            .and_modify(|existing| {
                                *existing = usize::MAX;
                                has_duplicate_data = true;
                            })
                            .or_insert(idx);
                    }
                } else {
                    owners.push(start);
                    owner_olds.push(src.old);
                    if is_tracked_id(src.code, src.old) {
                        index.insert(src.old, idx);
                    }
                }
                blocks.push(Block { start, ..src });
                raw_starts.push(raw_start);
                raw_to_real.insert(raw_start, start);
            };

            let mut owner = 0u64;
            let mut owner_tracked = false;
            let mut ids_emitted = false;

            for b in &self.layout.blocks {
                if b.code != *b"DATA" {
                    if owner_tracked
                        && !ov.deleted_ids.contains(&owner)
                        && let Some(dslots) = ov.added_data_order.get(&owner)
                    {
                        for &dslot in dslots {
                            if let Some(entry) = &ov.added[dslot] {
                                push_block(entry.block, entry.block.start);
                            }
                        }
                    }
                    owner = b.old;
                    owner_tracked = is_tracked_id(b.code, b.old);
                    if !ids_emitted && matches!(&b.code, b"DNA1" | b"ENDB") {
                        ids_emitted = true;
                        for &slot in &ov.added_id_order {
                            let Some(id_entry) = &ov.added[slot] else {
                                continue;
                            };
                            push_block(id_entry.block, id_entry.block.start);
                            if let Some(dslots) = ov.added_data_order.get(&id_entry.block.old) {
                                for &dslot in dslots {
                                    if let Some(d_entry) = &ov.added[dslot] {
                                        push_block(d_entry.block, d_entry.block.start);
                                    }
                                }
                            }
                        }
                    }
                }
                if is_tracked_id(b.code, b.old) {
                    if b.code == *b"DATA" {
                        if owner_tracked
                            && (ov.deleted_ids.contains(&owner)
                                || ov.deleted_data.contains(&(owner, b.old)))
                        {
                            continue;
                        }
                    } else if ov.deleted_ids.contains(&b.old) {
                        continue;
                    }
                }
                push_block(*b, b.start);
            }

            let mut scoped = HashMap::new();
            if has_duplicate_data {
                let mut cur_owner = 0usize;
                for (i, b) in blocks.iter().enumerate() {
                    if b.code != *b"DATA" {
                        cur_owner = b.start;
                    } else if unique_data.get(&b.old) == Some(&usize::MAX) {
                        scoped.insert((cur_owner, b.old), i);
                    }
                }
            }

            MaterializedLayout {
                layout: BlockLayout {
                    blocks,
                    index,
                    unique_data,
                    scoped,
                    owners,
                    owner_olds,
                },
                raw_starts,
                raw_to_real,
            }
        })
    }

    fn flatten_in_place(&mut self) {
        let Some(ov) = self.overlay.as_ref() else {
            return;
        };
        if ov.structural {
            let bytes = if let Some(bytes) = self.materialized_bytes.take() {
                bytes
            } else {
                let mut out = Vec::with_capacity(self.serialized_len());
                self.write_to(&mut out)
                    .expect("validated overlay block serialization");
                out
            };
            let _ = self.materialize_layout();
            let ml = self
                .materialized_layout
                .take()
                .expect("materialize_layout populated materialized_layout");
            self.bytes = BlendBytes::Shared(Arc::new(bytes));
            self.layout = Arc::new(ml.layout);
            self.overlay = None;
            return;
        }
        let ov_arc = self.overlay.take().unwrap();
        if !ov_arc.base_overrides.is_empty() {
            let buf = self.bytes.make_mut();
            for (&start, data) in &ov_arc.base_overrides {
                if let Some(dst) = buf.get_mut(start..start + data.len()) {
                    dst.copy_from_slice(data);
                }
            }
        }
        self.materialized_layout = OnceLock::new();
        self.materialized_bytes = OnceLock::new();
    }

    /// Select the dependency graph for consumers evaluating this document.
    /// Authored records and the byte-preserving writer are mode independent.
    pub fn with_evaluation(mut self, mode: crate::scene::InstanceMode) -> Self {
        self.evaluation = mode;
        self
    }

    pub fn evaluation(&self) -> crate::scene::InstanceMode {
        self.evaluation
    }

    /// Canonical directory confining relative paths that traverse `..`.
    /// Linked documents inherit the root document's directory.
    pub fn root_bound(&self) -> Option<&std::path::Path> {
        self.root_bound.as_deref()
    }

    pub fn with_root_bound(mut self, root: Option<PathBuf>) -> Self {
        self.root_bound = root;
        self
    }

    pub fn header(&self) -> Header {
        self.header
    }
    pub fn dna(&self) -> &Dna {
        &self.dna
    }
    pub fn dna_arc(&self) -> Arc<Dna> {
        Arc::clone(&self.dna)
    }
    /// Whether `name` is already used by any datablock of `code` (O(1) via the shared name index).
    pub fn has_id_name(&self, code: &str, name: &str) -> bool {
        self.names.contains(self, code, name)
    }
    /// First free datablock name for `code`, from the shared name index.
    pub fn unique_name(&self, code: &str, name: &str, max: usize) -> Option<String> {
        self.names.unique_name(self, code, name, max)
    }
    pub fn reset_indexes(&self) {
        self.names.reset();
        self.ids.reset();
    }
    pub fn note_id_added(&self, code: [u8; 4], old: u64, name: &str) {
        if let Ok(code) = std::str::from_utf8(&code[..2]) {
            self.names.add(code, name);
        }
        self.ids.insert(code, old);
    }
    pub fn note_id_removed(&self, code: [u8; 4], old: u64, name: &str) {
        if let Ok(code) = std::str::from_utf8(&code[..2]) {
            self.names.remove(code, name);
        }
        self.ids.remove(code, old);
    }
    pub fn note_id_renamed(&self, code: [u8; 4], old_name: &str, new_name: &str) {
        if let Ok(code) = std::str::from_utf8(&code[..2]) {
            self.names.remove(code, old_name);
            self.names.add(code, new_name);
        }
    }
    pub fn blocks(&self) -> &[Block] {
        if self.is_structural() {
            return &self.materialize_layout().layout.blocks;
        }
        &self.layout.blocks
    }

    pub(crate) fn real_start(&self, raw_start: usize) -> usize {
        if !self.is_structural() {
            return raw_start;
        }
        self.materialize_layout()
            .raw_to_real
            .get(&raw_start)
            .copied()
            .unwrap_or(raw_start)
    }

    pub(crate) fn raw_start_of_real(&self, real_start: usize) -> Option<usize> {
        if !self.is_structural() {
            return Some(real_start);
        }
        let ml = self.materialize_layout();
        let idx = ml
            .layout
            .blocks
            .binary_search_by_key(&real_start, |b| b.start)
            .ok()?;
        Some(ml.raw_starts[idx])
    }

    pub(crate) fn global_raw(&self, old: u64) -> Option<&Block> {
        if let Some(ov) = &self.overlay {
            if let Some(&slot) = ov.added_ids.get(&old) {
                return ov.added.get(slot)?.as_ref().map(|a| &a.block);
            }
            if ov.deleted_ids.contains(&old) {
                return None;
            }
        }
        self.layout.blocks.get(*self.layout.index.get(&old)?)
    }

    fn local_data_by_owner_raw(&self, owner_old: u64, old: u64) -> Option<&Block> {
        let owner_block = self.global_raw(owner_old)?;
        self.local_data_raw(owner_block.start, old)
    }

    pub(crate) fn local_data_raw(&self, from_raw: usize, old: u64) -> Option<&Block> {
        let Some(ov) = self.overlay.as_deref().filter(|ov| ov.structural) else {
            return self.layout.local_data(from_raw, old);
        };
        let (owner_old, base_owner_start) = if from_raw & OVERLAY_START_BIT != 0 {
            let slot = from_raw & !OVERLAY_START_BIT;
            let entry = ov.added.get(slot)?.as_ref()?;
            let owner_old = entry.owner_old;
            if ov.added_ids.contains_key(&owner_old) {
                let &dslot = ov.added_data_by_owner.get(&(owner_old, old))?;
                return ov.added.get(dslot)?.as_ref().map(|a| &a.block);
            }
            let base_start = self
                .layout
                .index
                .get(&owner_old)
                .and_then(|&i| self.layout.blocks.get(i))
                .map(|b| b.start);
            (owner_old, base_start)
        } else {
            let pos = self.layout.owner_pos(from_raw)?;
            (self.layout.owner_olds[pos], Some(self.layout.owners[pos]))
        };
        if ov.deleted_ids.contains(&owner_old) {
            return None;
        }
        if let Some(&dslot) = ov.added_data_by_owner.get(&(owner_old, old)) {
            return ov.added.get(dslot)?.as_ref().map(|a| &a.block);
        }
        if ov.deleted_data.contains(&(owner_old, old)) {
            return None;
        }
        self.layout.local_data(base_owner_start?, old)
    }

    pub(crate) fn local_data_real(&self, from_raw: usize, old: u64) -> Option<&Block> {
        if !self.is_structural() {
            return self.layout.local_data(from_raw, old);
        }
        let raw = self.local_data_raw(from_raw, old)?;
        let ml = self.materialize_layout();
        let &real_start = ml.raw_to_real.get(&raw.start)?;
        let idx = ml
            .layout
            .blocks
            .binary_search_by_key(&real_start, |b| b.start)
            .ok()?;
        ml.layout.blocks.get(idx)
    }

    fn base_unique_data_live(&self, old: u64) -> Option<&Block> {
        let i = *self.layout.unique_data.get(&old)?;
        let b = self.layout.blocks.get(i)?;
        if let Some(ov) = self.overlay.as_deref().filter(|ov| ov.structural)
            && let Some(owner_old) = self.layout.owner_old(b.start)
            && (ov.deleted_ids.contains(&owner_old) || ov.deleted_data.contains(&(owner_old, old)))
        {
            return None;
        }
        Some(b)
    }

    fn unique_data_raw(&self, old: u64) -> Option<&Block> {
        if let Some(ov) = self.overlay.as_deref().filter(|ov| ov.structural)
            && let Some(&slot) = ov.added_data_unique.get(&old)
        {
            if slot == usize::MAX || self.base_unique_data_live(old).is_some() {
                return None;
            }
            return ov.added.get(slot)?.as_ref().map(|a| &a.block);
        }
        self.base_unique_data_live(old)
    }

    pub(crate) fn block_raw(&self, old: u64) -> Option<&Block> {
        self.global_raw(old).or_else(|| self.unique_data_raw(old))
    }

    pub(crate) fn resolve_raw(&self, from_raw: usize, old: u64) -> Option<&Block> {
        self.local_data_raw(from_raw, old)
            .or_else(|| self.global_raw(old))
            .or_else(|| {
                let b = self.unique_data_raw(old)?;
                // These DATA types are also published in Blender's globmap.
                matches!(
                    self.dna.structure(b.sdna)?.name.as_str(),
                    "ViewLayer" | "WorkSpaceInstanceHook" | "WorkSpaceLayout"
                )
                .then_some(b)
            })
    }

    pub(crate) fn payload_by_raw_start(&self, raw_start: usize, len: usize) -> &[u8] {
        if raw_start & OVERLAY_START_BIT != 0 {
            let slot = raw_start & !OVERLAY_START_BIT;
            return self
                .overlay
                .as_ref()
                .and_then(|ov| ov.added.get(slot))
                .and_then(|entry| entry.as_ref())
                .map_or(&[], |entry| &entry.payload);
        }
        if let Some(ov) = &self.overlay
            && let Some(data) = ov.base_overrides.get(&raw_start)
            && data.len() == len
        {
            return data;
        }
        self.bytes
            .as_slice()
            .get(raw_start..raw_start.saturating_add(len))
            .unwrap_or_default()
    }

    pub(crate) fn payload_raw(&self, block: &Block) -> &[u8] {
        self.payload_by_raw_start(block.start, block.len)
    }

    /// O(1) metadata lookup (global IDs first, then unique DATA) without
    /// materializing serialized file offsets.
    pub fn block_meta(&self, old: u64) -> Option<BlockMeta> {
        self.block_raw(old).map(BlockMeta::from)
    }

    /// O(1) metadata lookup for a tracked top-level ID block without
    /// materializing serialized file offsets.
    pub fn id_block_meta(&self, old: u64) -> Option<BlockMeta> {
        self.global_raw(old).map(BlockMeta::from)
    }

    /// O(1) payload lookup for a tracked top-level ID block.
    pub fn id_payload(&self, old: u64) -> Option<&[u8]> {
        Some(self.payload_raw(self.global_raw(old)?))
    }

    /// O(1) metadata lookup for a DATA block owned by `owner` without
    /// materializing serialized file offsets.
    pub fn local_block_meta(&self, owner: u64, old: u64) -> Option<BlockMeta> {
        self.local_data_by_owner_raw(owner, old)
            .map(BlockMeta::from)
    }

    /// O(1) payload lookup for a DATA block owned by `owner`.
    pub fn local_payload(&self, owner: u64, old: u64) -> Option<&[u8]> {
        Some(self.payload_raw(self.local_data_by_owner_raw(owner, old)?))
    }

    /// Collect all live `DATA` block addresses owned by `owner` in O(|owned|).
    pub fn owned_data_olds(&self, owner: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let ov = self.overlay.as_deref().filter(|ov| ov.structural);
        if ov.is_some_and(|ov| ov.deleted_ids.contains(&owner)) {
            return out;
        }
        if !ov.is_some_and(|ov| ov.added_ids.contains_key(&owner))
            && let Some(&idx) = self.layout.index.get(&owner)
        {
            for b in &self.layout.blocks[idx + 1..] {
                if b.code != *b"DATA" {
                    break;
                }
                if b.old != 0
                    && !ov.is_some_and(|ov| ov.deleted_data.contains(&(owner, b.old)))
                {
                    out.push(b.old);
                }
            }
        }
        if let Some(ov) = ov
            && let Some(dslots) = ov.added_data_order.get(&owner)
        {
            for &dslot in dslots {
                if let Some(entry) = &ov.added[dslot]
                    && entry.block.old != 0
                {
                    out.push(entry.block.old);
                }
            }
        }
        out
    }

    /// Global IDs have priority. For DATA addresses reused across IDs,
    /// use Value::follow, Value::array or Value::data on the owner.
    pub fn block(&self, old: u64) -> Option<&Block> {
        if self.is_structural() {
            let layout = &self.materialize_layout().layout;
            return layout
                .index
                .get(&old)
                .and_then(|&i| layout.blocks.get(i))
                .or_else(|| layout.blocks.get(*layout.unique_data.get(&old)?));
        }
        self.block_raw(old)
    }

    pub fn payload(&self, block: &Block) -> &[u8] {
        if self.is_structural() && (block.start & OVERLAY_START_BIT) == 0 {
            let Some(raw_start) = self.raw_start_of_real(block.start) else {
                return &[];
            };
            return self.payload_by_raw_start(raw_start, block.len);
        }
        self.payload_raw(block)
    }

    pub fn data(&self, old: u64) -> Option<&[u8]> {
        Some(self.payload_raw(self.block_raw(old)?))
    }
    /// Fixed-length edits keep BHeads, relocation addresses and file offsets stable.
    /// The first mutation of a borrowed file makes a private copy.
    pub fn data_mut(&mut self, old: u64) -> Result<&mut [u8]> {
        self.data_mut_in(0, old)
    }
    /// Edit a DATA payload in the specified owning ID. Zero owner uses
    /// unscoped lookup, as in data_mut.
    pub fn data_mut_in(&mut self, owner: u64, old: u64) -> Result<&mut [u8]> {
        // Validate existence before flattening any overlay.
        if owner == 0 {
            if self.block_raw(old).is_none() {
                return Err(Error::Invalid("missing block"));
            }
        } else {
            let id = self
                .global_raw(owner)
                .ok_or(Error::Invalid("unknown DATA owner"))?;
            if self.local_data_raw(id.start, old).is_none() {
                return Err(Error::Invalid("missing block"));
            }
        }
        self.flatten_in_place();
        let range = {
            let b = if owner == 0 {
                self.block_raw(old)
            } else {
                let id = self
                    .global_raw(owner)
                    .ok_or(Error::Invalid("unknown DATA owner"))?;
                self.local_data_raw(id.start, old)
            }
            .ok_or(Error::Invalid("missing block"))?;
            b.start..b.start + b.len
        };
        Ok(&mut self.bytes.make_mut()[range])
    }
    pub fn patch_f32(&mut self, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        self.patch_in(0, old, offset, values)
    }
    pub fn patch_in(&mut self, owner: u64, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        let dest = self
            .data_mut_in(owner, old)?
            .get_mut(offset..)
            .and_then(|s| s.get_mut(..values.len().checked_mul(4)?))
            .ok_or(Error::Invalid("edit outside block"))?;
        for (chunk, &v) in dest.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
    fn id_olds(&self, key: [u8; 4]) -> Vec<u64> {
        if let Some(list) = self.ids.get(key) {
            return list;
        }
        let mut list = Vec::new();
        let ov = self.overlay.as_deref().filter(|ov| ov.structural);
        for block in &self.layout.blocks {
            if block.code == key
                && !ov.is_some_and(|ov| {
                    is_tracked_id(block.code, block.old) && ov.deleted_ids.contains(&block.old)
                })
            {
                list.push(block.old);
            }
        }
        if let Some(ov) = ov {
            for &slot in &ov.added_id_order {
                if let Some(entry) = &ov.added[slot]
                    && entry.block.code == key
                {
                    list.push(entry.block.old);
                }
            }
        }
        self.ids.put(key, list.clone());
        list
    }
    /// Iterate ID blocks, e.g. `ids("OB")`. Embedded IDs reside in DATA blocks.
    pub fn ids(&self, code: &str) -> impl Iterator<Item = Value<'_>> {
        let valid = (1..=4).contains(&code.len());
        let mut key = [0; 4];
        if valid
            && let Some(dst) = key.get_mut(..code.len())
        {
            dst.copy_from_slice(code.as_bytes())
        }
        let olds: Vec<u64> = if valid { self.id_olds(key) } else { Vec::new() };
        olds.into_iter().filter_map(move |old| self.get(old))
    }
    pub fn get(&self, old: u64) -> Option<Value<'_>> {
        Value::from_raw(self, self.block_raw(old)?, 0)
    }
    pub fn array(&self, old: u64) -> impl Iterator<Item = Value<'_>> {
        self.block_raw(old)
            .into_iter()
            .filter(|b| b.sdna != 0)
            .flat_map(move |b| (0..b.count).filter_map(move |i| Value::from_raw(self, b, i)))
    }
    /// Exact uncompressed serialized byte length, computed without copying
    /// block payloads or populating `materialized_bytes`.
    pub fn serialized_len(&self) -> usize {
        if let Some(ov) = self.overlay.as_deref()
            && ov.structural
        {
            return self
                .materialize_layout()
                .layout
                .blocks
                .last()
                .map_or(self.header.len_bytes(), |b| b.start + b.len);
        }
        self.bytes.as_slice().len()
    }

    /// True when `self` and `other` point to the exact same base byte buffer
    /// and copy-on-write overlay allocation.
    pub fn same_backing(&self, other: &Blend<'_>) -> bool {
        let a = self.bytes.as_slice();
        let b = other.bytes.as_slice();
        if !std::ptr::eq(a.as_ptr(), b.as_ptr()) || a.len() != b.len() {
            return false;
        }
        match (&self.overlay, &other.overlay) {
            (None, None) => true,
            (Some(oa), Some(ob)) => Arc::ptr_eq(oa, ob),
            _ => false,
        }
    }

    /// Whether the contiguous `materialized_bytes` cache has been populated.
    pub fn has_materialized_bytes(&self) -> bool {
        self.materialized_bytes.get().is_some()
    }

    /// Stream the exact uncompressed `.blend` byte sequence (base byte runs
    /// plus any `BlockOverlay` overrides and structural blocks) directly into
    /// `writer` without populating `materialized_bytes`.
    pub fn write_to(&self, writer: &mut impl Write) -> Result<()> {
        if let Some(cached) = self.materialized_bytes.get() {
            writer.write_all(cached)?;
            return Ok(());
        }
        let raw = self.bytes.as_slice();
        let Some(ov) = self.overlay.as_deref() else {
            writer.write_all(raw)?;
            return Ok(());
        };
        if !ov.structural {
            if ov.base_overrides.is_empty() {
                writer.write_all(raw)?;
                return Ok(());
            }
            let mut overrides: Vec<(usize, &[u8])> = ov
                .base_overrides
                .iter()
                .filter_map(|(&start, data)| {
                    start
                        .checked_add(data.len())
                        .filter(|&end| end <= raw.len())
                        .map(|_| (start, data.as_ref()))
                })
                .collect();
            overrides.sort_unstable_by_key(|&(start, _)| start);
            let mut cursor = 0usize;
            for (start, data) in overrides {
                if start > cursor {
                    writer.write_all(&raw[cursor..start])?;
                    cursor = start;
                }
                let skip = cursor.saturating_sub(start);
                if skip < data.len() {
                    writer.write_all(&data[skip..])?;
                    cursor = start + data.len();
                }
            }
            if cursor < raw.len() {
                writer.write_all(&raw[cursor..])?;
            }
            return Ok(());
        }
        let h = self.header;
        let head_size = h.block_size();
        let ml = self.materialize_layout();
        let mut head_buf = Vec::with_capacity(head_size);
        let mut run_start = 0usize;
        let mut run_end = h.len_bytes();
        let flush_run =
            |writer: &mut dyn Write, start: &mut usize, end: &mut usize| -> std::io::Result<()> {
                if *start < *end {
                    writer.write_all(&raw[*start..*end])?;
                }
                *start = 0;
                *end = 0;
                Ok(())
            };
        for (block, &raw_start) in ml.layout.blocks.iter().zip(&ml.raw_starts) {
            if raw_start & OVERLAY_START_BIT != 0 {
                flush_run(writer, &mut run_start, &mut run_end)?;
                let slot = raw_start & !OVERLAY_START_BIT;
                let entry = ov.added[slot]
                    .as_ref()
                    .expect("materialized overlay slot is live");
                head_buf.clear();
                block.encode_into(h, &mut head_buf)?;
                writer.write_all(&head_buf)?;
                writer.write_all(&entry.payload)?;
            } else if let Some(ov_data) = ov.base_overrides.get(&raw_start) {
                let old_head = raw_start - head_size;
                if run_start < run_end && run_end == old_head {
                    run_end = raw_start;
                    flush_run(writer, &mut run_start, &mut run_end)?;
                } else {
                    flush_run(writer, &mut run_start, &mut run_end)?;
                    writer.write_all(&raw[old_head..raw_start])?;
                }
                writer.write_all(ov_data)?;
            } else {
                let old_head = raw_start - head_size;
                let old_end = raw_start + block.len;
                if run_start < run_end && run_end == old_head {
                    run_end = old_end;
                } else {
                    flush_run(writer, &mut run_start, &mut run_end)?;
                    run_start = old_head;
                    run_end = old_end;
                }
            }
        }
        flush_run(writer, &mut run_start, &mut run_end)?;
        Ok(())
    }

    /// Compare the serialized uncompressed byte stream against `other`
    /// without populating `materialized_bytes`.
    pub fn bytes_eq(&self, other: &[u8]) -> bool {
        if self.serialized_len() != other.len() {
            return false;
        }
        if let Some(cached) = self.materialized_bytes.get() {
            return cached.as_slice() == other;
        }
        let has_overlay = self
            .overlay
            .as_deref()
            .is_some_and(|ov| ov.structural || !ov.base_overrides.is_empty());
        if !has_overlay {
            return self.bytes.as_slice() == other;
        }
        struct EqWriter<'b> {
            expected: &'b [u8],
            pos: usize,
        }
        impl Write for EqWriter<'_> {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let Some(slice) = self
                    .pos
                    .checked_add(buf.len())
                    .and_then(|end| self.expected.get(self.pos..end))
                else {
                    return Err(std::io::Error::other("length mismatch"));
                };
                if slice != buf {
                    return Err(std::io::Error::other("byte mismatch"));
                }
                self.pos += buf.len();
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut cmp = EqWriter {
            expected: other,
            pos: 0,
        };
        self.write_to(&mut cmp).is_ok() && cmp.pos == other.len()
    }

    pub fn as_bytes(&self) -> &[u8] {
        let Some(ov) = self.overlay.as_deref() else {
            return self.bytes.as_slice();
        };
        if !ov.structural && ov.base_overrides.is_empty() {
            return self.bytes.as_slice();
        }
        self.materialized_bytes
            .get_or_init(|| {
                let mut out = Vec::with_capacity(self.serialized_len());
                self.write_to(&mut out)
                    .expect("validated overlay block serialization");
                out
            })
            .as_slice()
    }
    pub fn to_bytes(&self, mode: Compression) -> Result<Vec<u8>> {
        let has_overlay = self
            .overlay
            .as_deref()
            .is_some_and(|ov| ov.structural || !ov.base_overrides.is_empty());
        if !has_overlay || self.materialized_bytes.get().is_some() {
            return compression::encode(self.as_bytes(), mode);
        }
        let mut raw = Vec::with_capacity(self.serialized_len());
        self.write_to(&mut raw)?;
        match mode {
            Compression::Raw => Ok(raw),
            Compression::Zstd => compression::encode(&raw, mode),
        }
    }
    pub fn write(&self, mut out: impl Write, mode: Compression) -> Result<()> {
        match mode {
            Compression::Raw => self.write_to(&mut out)?,
            Compression::Zstd => out.write_all(&self.to_bytes(mode)?)?,
        }
        Ok(())
    }
}

impl Blend<'static> {
    /// Stream from a file or buffered source, retaining only the decoded
    /// backing store. The byte budget here applies to raw streams too.
    pub fn from_reader(source: impl std::io::Read, limit: usize) -> Result<Self> {
        Self::index(Cow::Owned(compression::read(source, limit)?), None)
    }

    /// Parse from an owned byte buffer, taking ownership directly with zero
    /// copy when the input is an uncompressed `BLENDER` stream.
    pub fn from_owned_bytes(bytes: Vec<u8>, limit: usize) -> Result<Self> {
        if bytes.starts_with(b"BLENDER") {
            if bytes.len() > limit {
                return Err(Error::Invalid("decompression limit exceeded"));
            }
            return Self::index(Cow::Owned(bytes), None);
        }
        let decoded = compression::decode(&bytes, limit)?.into_owned();
        drop(bytes);
        Self::index(Cow::Owned(decoded), None)
    }

    /// Parse from a caller-owned shared byte backing (such as a read-only
    /// memory map), retaining the `Arc` with zero heap copy when the input is
    /// an uncompressed `BLENDER` stream.
    pub fn from_shared_bytes(
        backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
        limit: usize,
    ) -> Result<Self> {
        let raw = backing.as_ref().as_ref();
        if raw.starts_with(b"BLENDER") {
            if raw.len() > limit {
                return Err(Error::Invalid("decompression limit exceeded"));
            }
            return Self::from_indexed_backing(
                BlendBytes::External(backing),
                None,
                None,
                None,
                false,
                16,
            );
        }
        let decoded = compression::decode(raw, limit)?.into_owned();
        drop(backing);
        Self::index(Cow::Owned(decoded), None)
    }
}

#[cfg(test)]
#[test]
fn pbt_no_arbitrary_caps_compressed_blend() {
    use flate2::{Compression, write::GzEncoder};
    let header = Header::parse(b"BLENDER17-01v0503").unwrap();
    let dna = compression::decode(include_bytes!("dna.bin.gz"), usize::MAX).unwrap();
    let mut out = GzEncoder::new(Vec::new(), Compression::fast());
    out.write_all(&header.encode().unwrap()).unwrap();
    for (code, len) in [(*b"TEST", 512 << 20), (*b"DNA1", dna.len()), (*b"ENDB", 0)] {
        let block = Block {
            code,
            old: 0,
            len,
            sdna: 0,
            count: usize::from(len > 0),
            start: 0,
        };
        out.write_all(&block.encode(header).unwrap()).unwrap();
        if &code == b"DNA1" {
            out.write_all(&dna).unwrap();
        } else if len > 0 {
            use std::io::Read;
            std::io::copy(&mut std::io::repeat(0).take(len as u64), &mut out).unwrap();
        }
    }
    let bytes = out.finish().unwrap();
    assert!(Blend::parse_with_limit(&bytes, 4096).is_err());
    let file = Blend::parse(&bytes).unwrap();
    assert!(file.as_bytes().len() > 512 << 20);
    assert_eq!(file.blocks()[0].len, 512 << 20);
}

#[cfg(test)]
#[test]
fn write_to_matches_as_bytes_without_materializing() {
    let header = Header::parse(b"BLENDER17-01v0503").unwrap();
    let dna = compression::decode(include_bytes!("dna.bin.gz"), usize::MAX).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&header.encode().unwrap());
    let blocks: [([u8; 4], u64, Vec<u8>); 5] = [
        (*b"TX\0\0", 0x1000, vec![0x11; 32]),
        (*b"TX\0\0", 0x2000, vec![0x22; 48]),
        (*b"TX\0\0", 0x3000, vec![0x33; 16]),
        (*b"DNA1", 0, dna.into_owned()),
        (*b"ENDB", 0, Vec::new()),
    ];
    for (code, old, payload) in &blocks {
        let block = Block {
            code: *code,
            old: *old,
            len: payload.len(),
            sdna: 0,
            count: usize::from(!payload.is_empty()),
            start: 0,
        };
        raw.extend_from_slice(&block.encode(header).unwrap());
        raw.extend_from_slice(payload);
    }

    // Owned raw parse avoids copying and keeps the exact byte pointer.
    let owned_copy = raw.clone();
    let ptr = owned_copy.as_ptr();
    let base = Blend::from_owned_bytes(owned_copy, usize::MAX).unwrap();
    assert_eq!(base.as_bytes().as_ptr(), ptr);
    assert!(!base.has_materialized_bytes());
    assert_eq!(base.serialized_len(), raw.len());
    assert!(base.bytes_eq(&raw));
    assert!(base.same_backing(&base.clone_shared()));

    // Non-structural overlay (multiple out-of-order base overrides).
    let b0 = base.blocks()[0].start;
    let b2 = base.blocks()[2].start;
    let patched = base
        .with_block_overrides([(b2, vec![0xCC; 16]), (b0, vec![0xAA; 32])])
        .unwrap();
    assert!(!patched.has_materialized_bytes());
    assert!(!patched.same_backing(&base));
    let mut streamed = Vec::new();
    patched.write_to(&mut streamed).unwrap();
    assert!(!patched.has_materialized_bytes());
    assert_eq!(streamed.len(), patched.serialized_len());
    assert!(patched.bytes_eq(&streamed));
    assert!(!patched.bytes_eq(&raw));
    let mut flipped = streamed.clone();
    flipped[b2 + 3] ^= 0x01;
    assert!(!patched.bytes_eq(&flipped));
    assert!(!patched.has_materialized_bytes());
    // to_bytes(Raw) and write(Raw) must not populate materialized_bytes either.
    assert_eq!(patched.to_bytes(Compression::Raw).unwrap(), streamed);
    assert!(!patched.has_materialized_bytes());
    // Compare against as_bytes() and an independent reference copy.
    let mut expected = raw.clone();
    expected[b0..b0 + 32].fill(0xAA);
    expected[b2..b2 + 16].fill(0xCC);
    assert_eq!(streamed, expected);
    assert_eq!(streamed.as_slice(), patched.as_bytes());
    assert!(patched.has_materialized_bytes());

    // Structural overlay: override + delete + add.
    let structural = base
        .with_delta(BlockDelta {
            added: vec![AddedBlockSpec {
                owner: None,
                code: *b"TX\0\0",
                old: 0x4000,
                sdna: 0,
                count: 1,
                payload: vec![0x44; 24],
            }],
            deleted_ids: vec![0x2000],
            changed_ids: vec![(0x1000, vec![0x55; 32])],
            ..Default::default()
        })
        .unwrap();
    assert!(!structural.has_materialized_bytes());
    let mut s_out = Vec::new();
    structural.write_to(&mut s_out).unwrap();
    assert!(!structural.has_materialized_bytes());
    assert_eq!(s_out.len(), structural.serialized_len());
    assert!(structural.bytes_eq(&s_out));
    assert!(!structural.bytes_eq(&raw));
    assert!(!structural.has_materialized_bytes());
    assert_eq!(s_out.as_slice(), structural.as_bytes());
    assert!(structural.has_materialized_bytes());
    // Re-parse the streamed structural output to verify valid block framing.
    let reparsed = Blend::from_owned_bytes(s_out, usize::MAX).unwrap();
    let test_olds: Vec<u64> = reparsed
        .blocks()
        .iter()
        .filter(|b| &b.code == b"TX\0\0")
        .map(|b| b.old)
        .collect();
    assert_eq!(test_olds, vec![0x1000, 0x3000, 0x4000]);
}
