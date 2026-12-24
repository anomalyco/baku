//! A scoped SDNA edit. Only changed payloads are materialized while staging.
//! DATA blocks must follow their ID, and their addresses are only unique within it.
use super::{Kind, Result, ShimError};
use ba_blend::{Blend, Block, Endian, Value};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Key {
    pub owner: u64,
    pub old: u64,
    data: bool,
}

impl Key {
    pub fn old(self) -> u64 {
        self.old
    }
    pub fn is_data(self) -> bool {
        self.data
    }
    pub fn id(old: u64) -> Self {
        Self {
            owner: old,
            old,
            data: false,
        }
    }
    pub fn data(owner: u64, old: u64) -> Self {
        Self {
            owner,
            old,
            data: true,
        }
    }
    pub fn value<'a>(self, file: &'a Blend<'_>) -> Result<Value<'a>> {
        let owner = file
            .get(self.owner)
            .ok_or_else(|| ShimError::removed("missing owning ID"))?;
        if !self.data {
            return Ok(owner);
        }
        owner
            .block(self.old)
            .and_then(|_| owner.get(self.old))
            .ok_or_else(|| ShimError::removed("missing owned DATA"))
    }
}

/// Semantic mutations recorded while staging, so persistent collection, view
/// layer and object-membership indexes update incrementally instead of
/// rescanning the document.
#[derive(Clone, Debug)]
pub(super) enum CacheOp {
    ObjectCreated { old: u64 },
    ObjectDeleted { old: u64 },
    CollectionLinkAdded { collection: Key, link: u64, object: u64 },
    CollectionLinkRemoved { collection: Key, link: u64, object: u64 },
    CollectionChildAdded { collection: Key, link: u64, child: u64 },
    CollectionChildRemoved { collection: Key, link: u64, child: u64 },
    ViewBaseAdded { view_layer: Key, base: u64, object: u64 },
    ViewBaseRemoved { view_layer: Key, base: u64, object: u64 },
    CollectionDeleted { key: Key },
}

pub(super) enum EditPayload {
    /// Zero-copy in-place block payload overrides keyed by `block.start`.
    /// Empty when every edited block ended up byte-identical to the source.
    BlockOverrides(Vec<(usize, Vec<u8>)>),
    Full {
        bytes: Vec<u8>,
        blocks: Vec<Block>,
        owners: Vec<usize>,
        old_to_new: Vec<Option<usize>>,
        added_positions: Vec<(u64, usize)>,
    },
}

pub(super) struct EditFinish {
    pub payload: EditPayload,
    pub added: Vec<Key>,
    pub deleted: Vec<Key>,
    pub changed_keys: Vec<Key>,
    pub ops: Vec<CacheOp>,
    pub next_addr: u64,
    /// Whether this edit only touches records whose evaluation can be deferred
    /// cheaply (objects, collection membership and view-layer bases).
    pub lazy_safe: bool,
}

pub(super) struct Edit<'a> {
    pub file: &'a Blend<'static>,
    cache: Option<Arc<super::DomCache>>,
    added_blocks: HashMap<Key, Block>,
    changed: HashMap<Key, Vec<u8>>,
    added: Vec<Key>,
    deleted: HashSet<Key>,
    ops: Vec<CacheOp>,
    next: u64,
}

impl<'a> Edit<'a> {
    pub fn new(file: &'a Blend<'static>) -> Self {
        let max = file
            .blocks()
            .iter()
            .map(|b| b.old)
            .max()
            .unwrap_or(0);
        let next = (max.saturating_add(0x1000).saturating_add(7)) & !7;
        Self::with_next(file, None, next.max(max.saturating_add(8)))
    }

    pub(super) fn with_cache(file: &'a Blend<'static>, cache: Arc<super::DomCache>, next: u64) -> Self {
        Self::with_next(file, Some(cache), next)
    }

    fn with_next(file: &'a Blend<'static>, cache: Option<Arc<super::DomCache>>, next: u64) -> Self {
        Self {
            file,
            cache,
            added_blocks: HashMap::new(),
            changed: HashMap::new(),
            added: Vec::new(),
            deleted: HashSet::new(),
            ops: Vec::new(),
            next,
        }
    }

    pub fn value(&self, key: Key) -> Result<Value<'a>> {
        key.value(self.file)
    }

    fn exists_id(&self, id: u64) -> bool {
        if self.deleted.contains(&Key::id(id)) {
            return false;
        }
        self.added_blocks.contains_key(&Key::id(id)) || self.file.get(id).is_some()
    }

    fn insert(
        &mut self,
        owner: Option<u64>,
        code: [u8; 4],
        sdna: usize,
        count: usize,
        len: usize,
    ) -> Result<Key> {
        if let Some(id) = owner
            && !self.exists_id(id)
        {
            return Err(ShimError::removed("unknown DATA owner"));
        }
        if i64::try_from(len).is_err() || i64::try_from(count).is_err() || count == 0 {
            return Err(ShimError::range("invalid block size"));
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(len)
            .map_err(|_| ShimError::range("out of memory allocating block"))?;
        payload.resize(len, 0);
        let old = self.next;
        self.next = old
            .checked_add(8)
            .ok_or_else(|| ShimError::range("address space exhausted"))?;
        let key = owner.map_or_else(|| Key::id(old), |id| Key::data(id, old));
        self.added_blocks.insert(
            key,
            Block {
                code,
                old,
                sdna,
                count,
                len,
                start: 0,
            },
        );
        self.added.push(key);
        self.changed.insert(key, payload);
        Ok(key)
    }

    /// Insert an existing ID block payload with the next allocated address.
    pub(super) fn add_raw_id(
        &mut self,
        code: [u8; 4],
        sdna: usize,
        count: usize,
        len: usize,
        payload: &[u8],
    ) -> Result<Key> {
        let key = self.insert(None, code, sdna, count, len)?;
        let dst = self.bytes_mut(key)?;
        if payload.len() != dst.len() {
            return Err(ShimError::range("invalid ID block payload size"));
        }
        dst.copy_from_slice(payload);
        Ok(key)
    }

    pub fn add_id(&mut self, kind: Kind, name: &str) -> Result<Key> {
        let code = kind.code();
        if code.len() != 2 || name.is_empty() {
            return Err(ShimError::value("expected a named ID"));
        }
        let mut tag = [0; 4];
        tag[..2].copy_from_slice(code.as_bytes());
        let sdna = self.schema(kind.sdna())?;
        let len = self.file.dna().structure(sdna).unwrap().size;
        let key = self.insert(None, tag, sdna, 1, len)?;
        self.string(key, "id.name", &format!("{code}{name}"))?;
        // Match Blender 5.3 starting user counts: Scenes start at 1, Texts
        // start with a fake user (id.flag |= 512, us = 1), and newly created
        // unlinked datablocks (meshes, objects, materials, cameras, lights,
        // collections, etc.) start at 0 until referenced.
        match kind {
            Kind::Scene => {
                self.int(key, "id.us", 1)?;
            }
            Kind::Text => {
                self.int(key, "id.flag", 512)?;
                self.int(key, "id.us", 1)?;
            }
            _ => {
                self.int(key, "id.us", 0)?;
            }
        }
        Ok(key)
    }

    fn schema(&self, ty: &str) -> Result<usize> {
        self.file
            .dna()
            .find(ty)
            .ok_or_else(|| ShimError::unsupported(format!("missing SDNA type {ty}")))
    }

    pub fn add(&mut self, owner: u64, ty: &str, count: usize) -> Result<Key> {
        let sdna = self.schema(ty)?;
        let len = self
            .file
            .dna()
            .structure(sdna)
            .unwrap()
            .size
            .checked_mul(count)
            .ok_or_else(|| ShimError::range("block size overflow"))?;
        self.insert(Some(owner), *b"DATA", sdna, count, len)
    }

    pub fn raw(&mut self, owner: u64, bytes: &[u8]) -> Result<Key> {
        let padded = bytes.len().checked_next_multiple_of(4).ok_or_else(|| ShimError::range("block size overflow"))?;
        let key = self.insert(Some(owner), *b"DATA", 0, 1, padded)?;
        self.bytes_mut(key)?[..bytes.len()].copy_from_slice(bytes);
        Ok(key)
    }

    pub fn delete(&mut self, key: Key) -> Result<()> {
        self.block(key)?;
        self.deleted.insert(key);
        Ok(())
    }

    fn block(&self, key: Key) -> Result<Block> {
        if self.deleted.contains(&key) || self.deleted.contains(&Key::id(key.owner)) {
            return Err(ShimError::removed("block no longer exists"));
        }
        if let Some(block) = self.added_blocks.get(&key) {
            return Ok(*block);
        }
        if key.data {
            let owner = self
                .file
                .get(key.owner)
                .ok_or_else(|| ShimError::removed("missing owning ID"))?;
            return owner
                .block(key.old)
                .copied()
                .ok_or_else(|| ShimError::removed("block no longer exists"));
        }
        let block = self
            .file
            .block(key.old)
            .filter(|b| !matches!(&b.code, b"REND" | b"TEST" | b"DNA1" | b"ENDB"))
            .copied()
            .ok_or_else(|| ShimError::removed("block no longer exists"))?;
        Ok(block)
    }
    pub fn bytes(&self, key: Key) -> Result<&[u8]> {
        let b = self.block(key)?;
        Ok(self
            .changed
            .get(&key)
            .map_or_else(|| self.file.payload(&b), Vec::as_slice))
    }
    pub fn bytes_mut(&mut self, key: Key) -> Result<&mut [u8]> {
        let b = self.block(key)?;
        Ok(self
            .changed
            .entry(key)
            .or_insert_with(|| self.file.payload(&b).to_vec()))
    }

    fn range(&self, key: Key, path: &str) -> Result<std::ops::Range<usize>> {
        let dna = self.file.dna();
        let mut sdna = self.block(key)?.sdna;
        let mut start = 0;
        let mut parts = path.split('.').peekable();
        while let Some(name) = parts.next() {
            let field = dna
                .field(sdna, name)
                .ok_or_else(|| ShimError::missing(format!("unknown SDNA field {path}")))?;
            start += field.offset;
            if parts.peek().is_none() {
                return Ok(start..start + field.size);
            }
            if field.pointer {
                return Err(ShimError::value("cannot descend into a pointer"));
            }
            sdna = self.schema(dna.type_name(field.ty))?;
        }
        Err(ShimError::missing("empty SDNA path"))
    }

    pub fn field(&mut self, key: Key, path: &str) -> Result<&mut [u8]> {
        let range = self.range(key, path)?;
        self.bytes_mut(key)?
            .get_mut(range)
            .ok_or_else(|| ShimError::range("field outside block"))
    }

    pub fn ptr(&mut self, key: Key, path: &str, addr: u64) -> Result<()> {
        let e = self.file.header().endian;
        let width = self.file.header().pointer_size;
        let dst = self.field(key, path)?;
        if dst.len() != width {
            return Err(ShimError::value("invalid pointer field"));
        }
        write_uint(e, dst, addr)
    }

    pub fn int(&mut self, key: Key, path: &str, value: i64) -> Result<()> {
        let e = self.file.header().endian;
        let dst = self.field(key, path)?;
        let bits = dst.len() * 8;
        if !matches!(bits, 8 | 16 | 32 | 64)
            || (bits < 64 && (value < -(1_i64 << (bits - 1)) || value >= (1_i64 << bits)))
        {
            return Err(ShimError::range(format!("integer outside {path}")));
        }
        write_uint(e, dst, (value as u64) & (u64::MAX >> (64 - bits)))
    }
    pub fn floats(&mut self, key: Key, path: &str, values: &[f32]) -> Result<()> {
        let e = self.file.header().endian;
        let dst = self.field(key, path)?;
        if dst.len() != std::mem::size_of_val(values) || !values.iter().all(|v| v.is_finite()) {
            return Err(ShimError::value(format!("invalid {path} vector")));
        }
        for (chunk, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            write_uint(e, chunk, u64::from(v.to_bits()))?;
        }
        Ok(())
    }
    pub fn string(&mut self, key: Key, path: &str, value: &str) -> Result<()> {
        let dst = self.field(key, path)?;
        if value.len() >= dst.len() || value.contains('\0') {
            return Err(ShimError::value(format!("invalid string for {path}")));
        }
        dst.fill(0);
        dst[..value.len()].copy_from_slice(value.as_bytes());
        Ok(())
    }

    // Derived records embed Link (or a base containing it) at offset 0.
    fn links(&self, key: Key, path: Option<&str>) -> Result<[u64; 2]> {
        let src = self.bytes(key)?;
        let width = self.file.header().pointer_size;
        let range = match path {
            Some(p) => self.range(key, p)?,
            None => 0..2 * width,
        };
        let data = src
            .get(range)
            .filter(|v| v.len() == 2 * width)
            .ok_or_else(|| ShimError::value("invalid ListBase"))?;
        let read = |s: &[u8]| match width {
            4 => u64::from(self.file.header().endian.u32(s.try_into().unwrap())),
            _ => self.file.header().endian.u64(s.try_into().unwrap()),
        };
        Ok([read(&data[..width]), read(&data[width..])])
    }
    fn set_links(&mut self, key: Key, path: Option<&str>, links: [u64; 2]) -> Result<()> {
        let h = self.file.header();
        let range = match path {
            Some(p) => self.range(key, p)?,
            None => 0..2 * h.pointer_size,
        };
        let dst = self
            .bytes_mut(key)?
            .get_mut(range)
            .filter(|v| v.len() == 2 * h.pointer_size)
            .ok_or_else(|| ShimError::value("invalid list link"))?;
        for (chunk, address) in dst.chunks_exact_mut(h.pointer_size).zip(links) {
            write_uint(h.endian, chunk, address)?;
        }
        Ok(())
    }
    pub fn push(&mut self, parent: Key, list: &str, item: Key) -> Result<()> {
        let [first, last] = self.links(parent, Some(list))?;
        if parent.owner != item.owner
            || first == item.old
            || last == item.old
            || self.links(item, None)? != [0, 0]
            || (first == 0) != (last == 0)
        {
            return Err(ShimError::value("invalid list append"));
        }
        if last != 0 {
            let tail = Key::data(parent.owner, last);
            let [next, prev] = self.links(tail, None)?;
            if next != 0 {
                return Err(ShimError::value("invalid list tail"));
            }
            self.set_links(tail, None, [item.old, prev])?;
        }
        self.set_links(item, None, [0, last])?;
        self.set_links(
            parent,
            Some(list),
            [if first == 0 { item.old } else { first }, item.old],
        )
    }
    pub fn unlink(&mut self, parent: Key, list: &str, item: Key) -> Result<()> {
        let [mut first, mut last] = self.links(parent, Some(list))?;
        let [next, prev] = self.links(item, None)?;
        if parent.owner != item.owner
            || (first == item.old) != (prev == 0)
            || (last == item.old) != (next == 0)
        {
            return Err(ShimError::value("not a member of this list"));
        }
        if prev == 0 {
            first = next;
        } else {
            let before = Key::data(parent.owner, prev);
            let [old, p] = self.links(before, None)?;
            if old != item.old {
                return Err(ShimError::value("broken list link"));
            }
            self.set_links(before, None, [next, p])?;
        }
        if next == 0 {
            last = prev;
        } else {
            let after = Key::data(parent.owner, next);
            let [n, old] = self.links(after, None)?;
            if old != item.old {
                return Err(ShimError::value("broken list link"));
            }
            self.set_links(after, None, [n, prev])?;
        }
        self.set_links(item, None, [0, 0])?;
        self.set_links(parent, Some(list), [first, last])
    }

    pub(super) fn note_object_created(&mut self, old: u64) {
        self.ops.push(CacheOp::ObjectCreated { old });
    }
    pub(super) fn note_object_deleted(&mut self, old: u64) {
        self.ops.push(CacheOp::ObjectDeleted { old });
    }
    pub(super) fn note_collection_link_added(
        &mut self,
        collection: Key,
        link: u64,
        object: u64,
    ) {
        self.ops.push(CacheOp::CollectionLinkAdded {
            collection,
            link,
            object,
        });
    }
    pub(super) fn note_collection_link_removed(
        &mut self,
        collection: Key,
        link: u64,
        object: u64,
    ) {
        self.ops.push(CacheOp::CollectionLinkRemoved {
            collection,
            link,
            object,
        });
    }
    pub(super) fn note_collection_child_added(
        &mut self,
        collection: Key,
        link: u64,
        child: u64,
    ) {
        self.ops.push(CacheOp::CollectionChildAdded {
            collection,
            link,
            child,
        });
    }
    pub(super) fn note_collection_child_removed(
        &mut self,
        collection: Key,
        link: u64,
        child: u64,
    ) {
        self.ops.push(CacheOp::CollectionChildRemoved {
            collection,
            link,
            child,
        });
    }
    pub(super) fn note_view_base_added(&mut self, view_layer: Key, base: u64, object: u64) {
        self.ops.push(CacheOp::ViewBaseAdded {
            view_layer,
            base,
            object,
        });
    }
    pub(super) fn note_view_base_removed(
        &mut self,
        view_layer: Key,
        base: u64,
        object: u64,
    ) {
        self.ops.push(CacheOp::ViewBaseRemoved {
            view_layer,
            base,
            object,
        });
    }
    pub(super) fn note_collection_deleted(&mut self, key: Key) {
        self.ops.push(CacheOp::CollectionDeleted { key });
    }

    pub(super) fn collection_data(&self, key: Key) -> Result<Arc<super::CollectionData>> {
        let value = self.value(key)?;
        Ok(super::collection_data(self.cache.as_deref(), key, value))
    }
    pub(super) fn view_data(&self, key: Key) -> Result<Arc<super::ViewData>> {
        let value = self.value(key)?;
        Ok(super::view_data(self.cache.as_deref(), key, value))
    }
    pub(super) fn object_collections(&self, old: u64) -> Option<Arc<Vec<u64>>> {
        self.cache.as_ref()?.object_collections(old)
    }

    pub fn finish(self) -> Result<Vec<u8>> {
        let file = self.file;
        let finish = self.finish_meta()?;
        match finish.payload {
            EditPayload::Full { bytes, .. } => Ok(bytes),
            EditPayload::BlockOverrides(patches) => {
                if patches.is_empty() {
                    Ok(file.as_bytes().to_vec())
                } else {
                    let mut out = file.as_bytes().to_vec();
                    for (start, data) in patches {
                        out[start..start + data.len()].copy_from_slice(&data);
                    }
                    Ok(out)
                }
            }
        }
    }

    pub(super) fn finish_meta(self) -> Result<EditFinish> {
        // Zero-copy fast path: when no blocks are added or deleted and every
        // edited block preserves its exact byte length, emit only the tiny
        // changed block payloads instead of copying the entire .blend buffer.
        if self.added.is_empty() && self.deleted.is_empty() {
            let mut patches = Vec::with_capacity(self.changed.len());
            let mut in_place_ok = true;
            for (&key, data) in &self.changed {
                let block = if key.data {
                    self.file
                        .get(key.owner)
                        .and_then(|owner| owner.block(key.old))
                } else {
                    self.file.block(key.old)
                };
                let Some(b) = block else {
                    in_place_ok = false;
                    break;
                };
                if b.len != data.len() {
                    in_place_ok = false;
                    break;
                }
                if self.file.payload(b) != data.as_slice() {
                    patches.push((b.start, data.clone()));
                }
            }
            if in_place_ok {
                let changed_keys: Vec<Key> = self.changed.keys().copied().collect();
                let lazy_safe = self.compute_lazy_safe(&[], &[], &changed_keys);
                let ops = self.ops.clone();
                return Ok(EditFinish {
                    payload: EditPayload::BlockOverrides(patches),
                    added: Vec::new(),
                    deleted: Vec::new(),
                    changed_keys,
                    ops,
                    next_addr: self.next,
                    lazy_safe,
                });
            }
        }
        let h = self.file.header();
        let raw = self.file.as_bytes();
        let added_bytes: usize = self
            .added
            .iter()
            .filter(|&&k| !self.deleted.contains(&k) && !self.deleted.contains(&Key::id(k.owner)))
            .map(|k| h.block_size() + self.changed.get(k).map_or(0, Vec::len))
            .sum();
        let mut out = Vec::with_capacity(raw.len().saturating_add(added_bytes));
        out.extend_from_slice(&raw[..h.len_bytes()]);
        let mut new_blocks: Vec<Block> = Vec::with_capacity(self.file.blocks().len() + 8);
        let mut owners: Vec<usize> = Vec::with_capacity(self.file.blocks().len());
        let mut old_to_new: Vec<Option<usize>> = vec![None; self.file.blocks().len()];
        let mut added_positions: Vec<(u64, usize)> = Vec::with_capacity(self.added.len());
        let mut extra: HashMap<u64, Vec<Key>> = HashMap::new();
        let mut ids = Vec::new();
        for &k in &self.added {
            if !k.data {
                ids.push(k);
            } else {
                extra.entry(k.owner).or_default().push(k);
            }
        }
        let head_size = h.block_size();
        let mut raw_pos = h.len_bytes();
        let mut owner = 0;
        let copy_until = |out: &mut Vec<u8>, raw_pos: &mut usize, target: usize| {
            if *raw_pos < target {
                out.extend_from_slice(&raw[*raw_pos..target]);
                *raw_pos = target;
            }
        };
        for (old_index, b) in self.file.blocks().iter().enumerate() {
            let old_head = b.start - head_size;
            let old_end = b.start + b.len;
            if b.code != *b"DATA" {
                if let Some(data) = extra.get(&owner) {
                    let mut any = false;
                    for &k in data {
                        if !self.deleted.contains(&k)
                            && !self.deleted.contains(&Key::id(k.owner))
                        {
                            any = true;
                            break;
                        }
                    }
                    if any {
                        copy_until(&mut out, &mut raw_pos, old_head);
                        for &k in data {
                            if self.deleted.contains(&k)
                                || self.deleted.contains(&Key::id(k.owner))
                            {
                                continue;
                            }
                            let block = self.added_blocks[&k];
                            let start = out.len() + head_size;
                            out.extend(block.encode(h)?);
                            out.extend_from_slice(&self.changed[&k]);
                            let new_index = new_blocks.len();
                            if block.code != *b"DATA" { owners.push(start); }
                            new_blocks.push(Block { start, ..block });
                            added_positions.push((k.old, new_index));
                        }
                    }
                }
                owner = b.old;
                if matches!(&b.code, b"DNA1" | b"ENDB") {
                    copy_until(&mut out, &mut raw_pos, old_head);
                    for k in ids.drain(..) {
                        if self.deleted.contains(&k) || self.deleted.contains(&Key::id(k.owner)) {
                            continue;
                        }
                        let block = self.added_blocks[&k];
                        let start = out.len() + head_size;
                        out.extend(block.encode(h)?);
                        out.extend_from_slice(&self.changed[&k]);
                        let new_index = new_blocks.len();
                        if block.code != *b"DATA" { owners.push(start); }
                        new_blocks.push(Block { start, ..block });
                        added_positions.push((k.old, new_index));
                        if let Some(data) = extra.get(&k.old) {
                            for &data_key in data {
                                if self.deleted.contains(&data_key)
                                    || self.deleted.contains(&Key::id(data_key.owner))
                                {
                                    continue;
                                }
                                let data_block = self.added_blocks[&data_key];
                                let start = out.len() + head_size;
                                out.extend(data_block.encode(h)?);
                                out.extend_from_slice(&self.changed[&data_key]);
                                let data_index = new_blocks.len();
                                if data_block.code != *b"DATA" { owners.push(start); }
                                new_blocks.push(Block {
                                    start,
                                    ..data_block
                                });
                                added_positions.push((data_key.old, data_index));
                            }
                        }
                    }
                }
            }
            let tracked = b.old != 0
                && !matches!(&b.code, b"REND" | b"TEST" | b"DNA1" | b"ENDB");
            if tracked {
                let key = if b.code == *b"DATA" {
                    Key::data(owner, b.old)
                } else {
                    Key::id(b.old)
                };
                if self.deleted.contains(&key) || self.deleted.contains(&Key::id(owner)) {
                    copy_until(&mut out, &mut raw_pos, old_head);
                    raw_pos = old_end;
                    continue;
                }
                if let Some(changed) = self.changed.get(&key) {
                    copy_until(&mut out, &mut raw_pos, old_head);
                    let start = out.len() + head_size;
                    out.extend_from_slice(&raw[old_head..b.start]);
                    out.extend_from_slice(changed);
                    let new_index = new_blocks.len();
                    if b.code != *b"DATA" { owners.push(start); }
                    new_blocks.push(Block { start, ..*b });
                    old_to_new[old_index] = Some(new_index);
                    raw_pos = old_end;
                    continue;
                }
            }
            let shift = out.len() as isize - raw_pos as isize;
            let start = (b.start as isize + shift) as usize;
            let new_index = new_blocks.len();
            if b.code != *b"DATA" { owners.push(start); }
            new_blocks.push(Block { start, ..*b });
            old_to_new[old_index] = Some(new_index);
        }
        copy_until(&mut out, &mut raw_pos, raw.len());
        out.shrink_to_fit();
        let added = self.added.clone();
        let deleted: Vec<Key> = self.deleted.iter().copied().collect();
        let changed_keys: Vec<Key> = self.changed.keys().copied().collect();
        let lazy_safe = self.compute_lazy_safe(&added, &deleted, &changed_keys);
        let ops = self.ops.clone();
        Ok(EditFinish {
            payload: EditPayload::Full {
                bytes: out,
                blocks: new_blocks,
                owners,
                old_to_new,
                added_positions,
            },
            added,
            deleted,
            changed_keys,
            ops,
            next_addr: self.next,
            lazy_safe,
        })
    }

    fn compute_lazy_safe(&self, added: &[Key], deleted: &[Key], changed_keys: &[Key]) -> bool {
        let allowed_added = |ty: &str| {
            matches!(
                ty,
                "Object"
                    | "Mesh"
                    | "Attribute"
                    | "AttributeArray"
                    | "Collection"
                    | "CollectionObject"
                    | "Base"
                    | "ViewLayer"
            )
        };
        let allowed_existing = |ty: &str| {
            matches!(
                ty,
                "Mesh"
                    | "Attribute"
                    | "AttributeArray"
                    | "Collection"
                    | "CollectionObject"
                    | "Base"
                    | "ViewLayer"
            )
        };
        let owner_is_mesh = |owner: u64| {
            self.added_blocks
                .get(&Key::id(owner))
                .and_then(|b| self.file.dna().structure(b.sdna))
                .is_some_and(|s| s.name == "Mesh")
                || self.file.get(owner).is_some_and(|v| v.ty() == "Mesh")
        };
        let mut safe = true;
        let mut check = |key: Key| {
            if !safe {
                return;
            }
            if let Some(block) = self.added_blocks.get(&key) {
                if key.data && block.sdna == 0 && owner_is_mesh(key.owner) {
                    return;
                }
                let ty = self
                    .file
                    .dna()
                    .structure(block.sdna)
                    .map(|s| s.name.as_str());
                if !ty.is_some_and(allowed_added) {
                    safe = false;
                }
            } else if let Ok(value) = key.value(self.file) {
                if !allowed_existing(value.ty()) {
                    safe = false;
                }
            } else if key.data
                && owner_is_mesh(key.owner)
                && self
                    .file
                    .get(key.owner)
                    .and_then(|id| id.block(key.old))
                    .is_some_and(|b| b.sdna == 0)
            {
                // Raw mesh attribute payload block being updated or deleted.
            } else {
                safe = false;
            }
        };
        for &key in added.iter().chain(deleted.iter()).chain(changed_keys.iter()) {
            check(key);
        }
        safe
    }
}

fn write_uint(e: Endian, dst: &mut [u8], value: u64) -> Result<()> {
    if dst.len() > 8 || (dst.len() < 8 && value >= (1u64 << (8 * dst.len()))) {
        return Err(ShimError::range("value does not fit field"));
    }
    match e {
        Endian::Little => dst.copy_from_slice(&value.to_le_bytes()[..dst.len()]),
        Endian::Big => dst.copy_from_slice(&value.to_be_bytes()[8 - dst.len()..]),
    }
    Ok(())
}
