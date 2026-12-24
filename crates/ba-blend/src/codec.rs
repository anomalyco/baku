//! A byte-preserving block index. Payloads stay in file order; SDNA is
//! consulted only for typed access, never to reserialize unknown data.
use crate::{Block, Compression, Dna, Error, Header, Result, Value, compression};
use crate::overlay::{Added, Delta, Overlay, VIRTUAL};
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
                names.insert(value.id_name().to_owned());
            }
        }
        inner.names.insert(key, names);
        inner.built.insert(key);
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

/// Indexed ID block addresses by four-byte block code. Built lazily once per
/// code and appended/removed incrementally by edits.
#[derive(Default)]
pub struct IdIndex {
    inner: Mutex<HashMap<[u8; 4], Vec<u64>>>,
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
            .cloned()
    }

    fn put(&self, code: [u8; 4], list: Vec<u64>) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(code)
            .or_insert(list);
    }

    pub fn insert(&self, code: [u8; 4], old: u64) {
        if let Some(list) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&code)
            && !list.contains(&old)
        {
            list.push(old);
        }
    }

    pub fn remove(&self, code: [u8; 4], old: u64) {
        if let Some(list) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&code)
        {
            list.retain(|v| *v != old);
        }
    }
}

enum BlendBytes<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<Vec<u8>>),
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
        }
    }

    fn to_shared(&self) -> Arc<Vec<u8>> {
        match self {
            Self::Borrowed(b) => Arc::new(b.to_vec()),
            Self::Shared(v) => Arc::clone(v),
        }
    }

    fn make_mut(&mut self) -> &mut Vec<u8> {
        if let Self::Borrowed(b) = *self {
            *self = Self::Shared(Arc::new(b.to_vec()));
        }
        match self {
            Self::Shared(v) => Arc::make_mut(v),
            Self::Borrowed(_) => unreachable!(),
        }
    }
}

struct BlockLayout {
    blocks: Vec<Block>,
    index: HashMap<u64, usize>,
    unique_data: HashMap<u64, usize>,
    // Duplicate DATA addresses are meaningful only within the owning ID.
    scoped: HashMap<(usize, u64), usize>,
    owners: Vec<usize>,
}

pub struct Blend<'a> {
    header: Header,
    bytes: BlendBytes<'a>,
    /// Edits since `bytes`. Lets frame seeks, channel patches and new records
    /// share the immutable base buffer without copying it.
    overlay: Overlay,
    materialized: OnceLock<Vec<u8>>,
    /// Blocks in file order when the overlay adds or removes some.
    merged: OnceLock<Vec<Block>>,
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

    /// Construct an owned `Blend<'static>` from `bytes` produced by in-place
    /// scalar payload edits on `self` (identical length, block layout, headers,
    /// IDs, and DNA). Reuses every parsed index without rescanning block headers.
    pub fn with_in_place_bytes(&self, bytes: Vec<u8>) -> Result<Blend<'static>> {
        if self.overlay.structural() {
            return Ok(Blend::<'static>::from_edit_bytes(bytes, self)?
                .with_evaluation(self.evaluation)
                .with_root_bound(self.root_bound.clone()));
        }
        if bytes.len() != self.bytes.as_slice().len() {
            return Err(Error::Invalid("in-place blend byte length mismatch"));
        }
        Ok(Blend {
            header: self.header,
            bytes: BlendBytes::Shared(Arc::new(bytes)),
            overlay: Overlay::default(),
            materialized: OnceLock::new(),
            merged: OnceLock::new(),
            layout: Arc::clone(&self.layout),
            dna: Arc::clone(&self.dna),
            names: Arc::clone(&self.names),
            ids: Arc::clone(&self.ids),
            evaluation: self.evaluation,
            root_bound: self.root_bound.clone(),
        })
    }

    /// The next revision of this document. Shares the base buffer, block layout
    /// and every earlier edit with this one.
    pub fn with_edit(&self, delta: Delta) -> Result<Blend<'static>> {
        let mut overlay = self.overlay.clone();
        for (start, data) in delta.patches {
            let block = self
                .block_at(start)
                .ok_or(Error::Invalid("block override offset not found"))?;
            if block.len != data.len() {
                return Err(Error::Invalid("block override length mismatch"));
            }
            overlay.patches.insert(start, Arc::new(data));
        }
        for (owner, old) in delta.removed {
            let id = self.global(owner).ok_or(Error::Invalid("unknown DATA owner"))?;
            if owner != old {
                let block = self
                    .local_data(id.start, old)
                    .ok_or(Error::Invalid("removed block not found"))?;
                overlay.remove(block.start);
                continue;
            }
            let start = id.start;
            overlay.remove_data_of(start);
            if let Ok(at) = self.layout.blocks.binary_search_by_key(&start, |b| b.start) {
                for data in self.layout.blocks[at + 1..].iter().take_while(|b| b.code == *b"DATA") {
                    overlay.remove(data.start);
                }
            }
            overlay.remove(start);
        }
        for added in delta.added {
            if added.block.len != added.payload.len() {
                return Err(Error::Invalid("added block length mismatch"));
            }
            let owner = match added.owner {
                None => None,
                Some(old) => Some(match overlay.ids.get(&old) {
                    Some(&start) => start,
                    None => {
                        let id = self.global(old).ok_or(Error::Invalid("unknown DATA owner"))?;
                        id.start
                    }
                }),
            };
            overlay.push(added.block, owner, added.payload);
        }
        Ok(Blend {
            header: self.header,
            bytes: BlendBytes::Shared(self.bytes.to_shared()),
            overlay,
            materialized: OnceLock::new(),
            merged: OnceLock::new(),
            layout: Arc::clone(&self.layout),
            dna: Arc::clone(&self.dna),
            names: Arc::clone(&self.names),
            ids: Arc::clone(&self.ids),
            evaluation: self.evaluation,
            root_bound: self.root_bound.clone(),
        })
    }

    /// [`Self::with_edit`] for payloads of equal length only.
    pub fn with_block_overrides(
        &self,
        patches: impl IntoIterator<Item = (usize, Vec<u8>)>,
    ) -> Result<Blend<'static>> {
        self.with_edit(Delta {
            patches: patches.into_iter().collect(),
            ..Delta::default()
        })
    }

    /// Whether blocks were added or removed since the bytes were laid out.
    /// Positions of added blocks are not file offsets until [`Self::compacted`].
    pub fn is_edited(&self) -> bool {
        self.overlay.structural()
    }

    /// The same document laid out as one file.
    pub fn compacted(&self) -> Result<Blend<'static>> {
        let bytes = self.materialize();
        Ok(Blend::<'static>::from_edit_bytes(bytes, self)?
            .with_evaluation(self.evaluation)
            .with_root_bound(self.root_bound.clone()))
    }

    /// The ID block a value belongs to, and the block that holds it. Works by
    /// position, because DATA addresses can repeat under different IDs.
    pub fn blocks_of(&self, value: Value<'_>) -> Option<(&Block, &Block)> {
        let start = value.block_start();
        Some((self.block_at(self.owner(start)?)?, self.block_at(start)?))
    }

    fn block_at(&self, start: usize) -> Option<&Block> {
        if start >= VIRTUAL {
            return self.overlay.added.get(&start).map(|a| &a.block);
        }
        let at = self.layout.blocks.binary_search_by_key(&start, |b| b.start).ok()?;
        self.kept(at)
    }

    /// A block of the base file, unless an edit removed it.
    fn kept(&self, index: usize) -> Option<&Block> {
        self.layout
            .blocks
            .get(index)
            .filter(|b| self.overlay.removed.is_empty() || !self.overlay.removed.contains(&b.start))
    }

    fn materialize(&self) -> Vec<u8> {
        let base = self.bytes.as_slice();
        if !self.overlay.structural() {
            let mut out = base.to_vec();
            for (&start, data) in &self.overlay.patches {
                out[start..start + data.len()].copy_from_slice(data);
            }
            return out;
        }
        let extra: usize = self.overlay.added.values().map(|a| a.payload.len() + 32).sum();
        let mut out = Vec::with_capacity(base.len() + extra);
        out.extend_from_slice(&base[..self.header.len_bytes()]);
        let head = self.header.block_size();
        for block in self.blocks() {
            if block.start < VIRTUAL {
                out.extend_from_slice(&base[block.start - head..block.start]);
            } else {
                out.extend(block.encode(self.header).expect("encoded when it was added"));
            }
            out.extend_from_slice(self.payload(block));
        }
        out
    }

    fn merge(&self) -> Vec<Block> {
        let mut ids = Vec::new();
        let mut data: HashMap<usize, Vec<Block>> = HashMap::new();
        for (&start, added) in &self.overlay.added {
            if added.owner == start {
                ids.push(added.block);
            } else {
                data.entry(added.owner).or_default().push(added.block);
            }
        }
        let mut out = Vec::with_capacity(self.layout.blocks.len() + self.overlay.added.len());
        let mut owner = usize::MAX;
        for block in &self.layout.blocks {
            if block.code != *b"DATA" {
                out.extend(data.remove(&owner).into_iter().flatten());
                owner = block.start;
                if matches!(&block.code, b"DNA1" | b"ENDB") {
                    for id in ids.drain(..) {
                        out.push(id);
                        out.extend(data.remove(&id.start).into_iter().flatten());
                    }
                }
            }
            if !self.overlay.removed.contains(&block.start) {
                out.push(*block);
            }
        }
        out
    }

    /// Parse owned raw bytes of an edit, sharing the cached DNA, name index
    /// and ID index with the document it was edited from.
    pub fn from_edit_bytes(bytes: Vec<u8>, previous: &Blend<'_>) -> Result<Self> {
        Self::from_indexed(
            Cow::Owned(bytes),
            Some(Arc::clone(&previous.dna)),
            Some(Arc::clone(&previous.names)),
            Some(Arc::clone(&previous.ids)),
            true,
            previous.layout.blocks.len() + 8,
        )
    }

    fn index(bytes: Cow<'a, [u8]>, pre_dna: Option<Arc<Dna>>) -> Result<Self> {
        Self::from_indexed(bytes, pre_dna, None, None, false, 16)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_indexed(
        bytes: Cow<'a, [u8]>,
        mut pre_dna: Option<Arc<Dna>>,
        names: Option<Arc<NameIndex>>,
        ids: Option<Arc<IdIndex>>,
        trusted: bool,
        reserve_hint: usize,
    ) -> Result<Self> {
        let header = Header::parse(&bytes)?;
        let mut offset = header.len_bytes();
        let mut blocks = Vec::with_capacity(reserve_hint);
        let mut dna: Option<Arc<Dna>> = None;
        let mut index = HashMap::with_capacity(reserve_hint);
        let mut owners = Vec::with_capacity(reserve_hint);
        let mut unique_data = HashMap::new();
        loop {
            let block = Block::parse(&bytes, offset, header)?;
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
                if block.old != 0
                    && !matches!(&block.code, b"REND" | b"TEST" | b"DNA1" | b"ENDB")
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
            bytes: BlendBytes::from_cow(bytes),
            overlay: Overlay::default(),
            materialized: OnceLock::new(),
            merged: OnceLock::new(),
            layout: Arc::new(BlockLayout {
                blocks,
                index,
                unique_data,
                scoped,
                owners,
            }),
            dna,
            names: names.unwrap_or_default(),
            ids: ids.unwrap_or_default(),
            evaluation: crate::scene::InstanceMode::Render,
            root_bound: None,
        })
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
        if self.overlay.structural() {
            self.merged.get_or_init(|| self.merge())
        } else {
            &self.layout.blocks
        }
    }
    fn owner(&self, from: usize) -> Option<usize> {
        if from >= VIRTUAL {
            return self.overlay.added.get(&from).map(|a| a.owner);
        }
        let i = self.layout.owners.partition_point(|&start| start <= from);
        self.layout.owners.get(i.checked_sub(1)?).copied()
    }
    fn added(&self, start: Option<&usize>) -> Option<&Added> {
        self.overlay.added.get(start?).map(Arc::as_ref)
    }
    pub(crate) fn local_data(&self, from: usize, old: u64) -> Option<&Block> {
        if let Some(added) = self.added(self.overlay.data.get(&old)) {
            return (self.owner(from) == Some(added.owner)).then_some(&added.block);
        }
        let i = *self.layout.unique_data.get(&old)?;
        let owner = self.owner(from)?;
        if i == usize::MAX {
            return self.kept(*self.layout.scoped.get(&(owner, old))?);
        }
        let b = self.kept(i)?;
        (self.owner(b.start) == Some(owner)).then_some(b)
    }
    pub(crate) fn global(&self, old: u64) -> Option<&Block> {
        if let Some(added) = self.added(self.overlay.ids.get(&old)) {
            return Some(&added.block);
        }
        self.kept(*self.layout.index.get(&old)?)
    }
    /// A DATA block by an address no other DATA block shares.
    fn unscoped(&self, old: u64) -> Option<&Block> {
        if let Some(added) = self.added(self.overlay.data.get(&old)) {
            return Some(&added.block);
        }
        self.kept(*self.layout.unique_data.get(&old)?)
    }
    pub(crate) fn resolve(&self, from: usize, old: u64) -> Option<&Block> {
        self.local_data(from, old)
            .or_else(|| self.global(old))
            .or_else(|| {
                let b = self.unscoped(old)?;
                // These DATA types are also published in Blender's globmap.
                matches!(
                    self.dna.structure(b.sdna)?.name.as_str(),
                    "ViewLayer" | "WorkSpaceInstanceHook" | "WorkSpaceLayout"
                )
                .then_some(b)
            })
    }
    /// Global IDs have priority. For DATA addresses reused across IDs,
    /// use Value::follow, Value::array or Value::data on the owner.
    pub fn block(&self, old: u64) -> Option<&Block> {
        self.global(old).or_else(|| self.unscoped(old))
    }
    pub fn payload(&self, block: &Block) -> &[u8] {
        if !self.overlay.patches.is_empty()
            && let Some(patch) = self.overlay.patches.get(&block.start)
            && patch.len() == block.len
        {
            return patch.as_slice();
        }
        if block.start >= VIRTUAL {
            return self.added(Some(&block.start)).map_or(&[], |a| a.payload.as_slice());
        }
        self.bytes
            .as_slice()
            .get(block.start..block.start.saturating_add(block.len))
            .unwrap_or_default()
    }
    pub fn data(&self, old: u64) -> Option<&[u8]> {
        Some(self.payload(self.block(old)?))
    }
    /// Fixed-length edits keep BHeads, relocation addresses and file offsets stable.
    /// The first mutation of a borrowed file makes a private copy.
    pub fn data_mut(&mut self, old: u64) -> Result<&mut [u8]> {
        self.data_mut_in(0, old)
    }
    /// Edit a DATA payload in the specified owning ID. Zero owner uses
    /// unscoped lookup, as in data_mut.
    pub fn data_mut_in(&mut self, owner: u64, old: u64) -> Result<&mut [u8]> {
        if !self.overlay.is_empty() {
            *self = self.compacted()?;
        }
        let range = {
            let b = if owner == 0 {
                self.block(old)
            } else {
                let id = self
                    .global(owner)
                    .ok_or(Error::Invalid("unknown DATA owner"))?;
                self.local_data(id.start, old)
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
        for block in self.blocks() {
            if block.code == key {
                list.push(block.old);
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
        Value::new(self, self.block(old)?, 0)
    }
    pub fn array(&self, old: u64) -> impl Iterator<Item = Value<'_>> {
        self.block(old)
            .into_iter()
            .filter(|b| b.sdna != 0)
            .flat_map(move |b| (0..b.count).filter_map(move |i| Value::new(self, b, i)))
    }
    pub fn as_bytes(&self) -> &[u8] {
        if self.overlay.is_empty() {
            return self.bytes.as_slice();
        }
        self.materialized.get_or_init(|| self.materialize()).as_slice()
    }
    pub fn to_bytes(&self, mode: Compression) -> Result<Vec<u8>> {
        compression::encode(self.as_bytes(), mode)
    }
    pub fn write(&self, mut out: impl Write, mode: Compression) -> Result<()> {
        match mode {
            Compression::Raw => out.write_all(self.as_bytes())?,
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
