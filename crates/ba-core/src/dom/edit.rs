//! A scoped SDNA edit. Only changed payloads are materialized while staging.
//! DATA blocks must follow their ID, and their addresses are only unique within it.
use super::{Kind, Result, ShimError};
use ba_data_abi::blend::{AddedBlockSpec, Blend, BlockDelta, BlockMeta, Endian, Value};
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
            .local_get(self.old)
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

pub(super) struct EditFinish {
    pub delta: BlockDelta,
    pub added: Vec<Key>,
    pub deleted: Vec<Key>,
    pub changed_keys: Vec<Key>,
    pub ops: Vec<CacheOp>,
    pub next_addr: u64,
    /// Whether this edit only touches records whose evaluation can be deferred
    /// cheaply until the evaluated snapshot is observed.
    pub lazy_safe: bool,
}

pub(super) struct Edit<'a> {
    pub file: &'a Blend<'static>,
    cache: Option<Arc<super::DomCache>>,
    added_blocks: HashMap<Key, BlockMeta>,
    changed: HashMap<Key, Vec<u8>>,
    added: Vec<Key>,
    deleted: HashSet<Key>,
    ops: Vec<CacheOp>,
    next: u64,
    lazy_object_slots: bool,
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
            lazy_object_slots: false,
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

    fn validate_insert(&self, owner: Option<u64>, count: usize, len: usize) -> Result<()> {
        if let Some(id) = owner
            && !self.exists_id(id)
        {
            return Err(ShimError::removed("unknown DATA owner"));
        }
        if i64::try_from(len).is_err() || i64::try_from(count).is_err() || count == 0 {
            return Err(ShimError::range("invalid block size"));
        }
        Ok(())
    }

    fn insert_payload(
        &mut self,
        owner: Option<u64>,
        code: [u8; 4],
        sdna: usize,
        count: usize,
        len: usize,
        payload: Vec<u8>,
    ) -> Result<Key> {
        if payload.len() != len {
            return Err(ShimError::range("invalid block size"));
        }
        let old = self.next;
        self.next = old
            .checked_add(8)
            .ok_or_else(|| ShimError::range("address space exhausted"))?;
        let key = owner.map_or_else(|| Key::id(old), |id| Key::data(id, old));
        self.added_blocks.insert(
            key,
            BlockMeta {
                code,
                old,
                sdna,
                count,
                len,
            },
        );
        self.added.push(key);
        self.changed.insert(key, payload);
        Ok(key)
    }

    fn insert(
        &mut self,
        owner: Option<u64>,
        code: [u8; 4],
        sdna: usize,
        count: usize,
        len: usize,
    ) -> Result<Key> {
        self.validate_insert(owner, count, len)?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(len)
            .map_err(|_| ShimError::range("out of memory allocating block"))?;
        payload.resize(len, 0);
        self.insert_payload(owner, code, sdna, count, len, payload)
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

    /// Insert a raw DATA block, moving `payload` without a second copy.
    pub fn raw_owned(&mut self, owner: u64, mut payload: Vec<u8>) -> Result<Key> {
        let padded = payload
            .len()
            .checked_next_multiple_of(4)
            .ok_or_else(|| ShimError::range("block size overflow"))?;
        self.validate_insert(Some(owner), 1, padded)?;
        if padded != payload.len() {
            let extra = padded - payload.len();
            payload
                .try_reserve_exact(extra)
                .map_err(|_| ShimError::range("out of memory allocating block"))?;
            payload.resize(padded, 0);
        }
        self.insert_payload(Some(owner), *b"DATA", 0, 1, padded, payload)
    }

    pub fn delete(&mut self, key: Key) -> Result<()> {
        self.block(key)?;
        self.deleted.insert(key);
        Ok(())
    }

    fn block(&self, key: Key) -> Result<BlockMeta> {
        if self.deleted.contains(&key) || self.deleted.contains(&Key::id(key.owner)) {
            return Err(ShimError::removed("block no longer exists"));
        }
        if let Some(block) = self.added_blocks.get(&key) {
            return Ok(*block);
        }
        if key.data {
            if self.file.id_block_meta(key.owner).is_none() {
                return Err(ShimError::removed("missing owning ID"));
            }
            return self
                .file
                .local_block_meta(key.owner, key.old)
                .ok_or_else(|| ShimError::removed("block no longer exists"));
        }
        self.file
            .id_block_meta(key.old)
            .ok_or_else(|| ShimError::removed("block no longer exists"))
    }
    fn existing_payload(&self, key: Key) -> Result<&[u8]> {
        if key.data {
            self.file
                .local_payload(key.owner, key.old)
                .ok_or_else(|| ShimError::removed("block no longer exists"))
        } else {
            self.file
                .id_payload(key.old)
                .ok_or_else(|| ShimError::removed("block no longer exists"))
        }
    }
    pub fn bytes(&self, key: Key) -> Result<&[u8]> {
        let _ = self.block(key)?;
        if let Some(buf) = self.changed.get(&key) {
            return Ok(buf.as_slice());
        }
        self.existing_payload(key)
    }
    pub fn bytes_mut(&mut self, key: Key) -> Result<&mut [u8]> {
        let _ = self.block(key)?;
        if !self.changed.contains_key(&key) {
            let copy = self.existing_payload(key)?.to_vec();
            self.changed.insert(key, copy);
        }
        Ok(self.changed.get_mut(&key).unwrap().as_mut_slice())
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

    /// Mark this edit as touching `Object` records solely to update material
    /// slot tables (`mat`, `matbits`, `totcol`, `actcol`), which can safely
    /// defer scene evaluation when no live observer is attached.
    pub(super) fn allow_lazy_object_slots(&mut self) {
        self.lazy_object_slots = true;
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
        if finish.delta.is_empty() {
            return Ok(file.as_bytes().to_vec());
        }
        let next = file.with_delta(finish.delta)?;
        Ok(next.as_bytes().to_vec())
    }

    pub(super) fn finish_meta(mut self) -> Result<EditFinish> {
        let mut delta = BlockDelta::default();
        let mut added = Vec::with_capacity(self.added.len());
        let mut deleted = Vec::with_capacity(self.deleted.len());
        let mut changed_keys = Vec::with_capacity(self.changed.len());

        for &key in &self.added {
            if self.deleted.contains(&key) || self.deleted.contains(&Key::id(key.owner)) {
                self.changed.remove(&key);
                continue;
            }
            let meta = self.added_blocks[&key];
            let payload = self
                .changed
                .remove(&key)
                .ok_or_else(|| ShimError::removed("missing staged block payload"))?;
            delta.added.push(AddedBlockSpec {
                owner: key.data.then_some(key.owner),
                code: meta.code,
                old: meta.old,
                sdna: meta.sdna,
                count: meta.count,
                payload,
            });
            added.push(key);
        }

        for &key in &self.deleted {
            if self.added_blocks.contains_key(&key) {
                continue;
            }
            if key.data {
                if self.deleted.contains(&Key::id(key.owner)) {
                    continue;
                }
                delta.deleted_data.push((key.owner, key.old));
            } else {
                delta.deleted_ids.push(key.old);
            }
            deleted.push(key);
        }

        let remaining_changed = std::mem::take(&mut self.changed);
        for (key, data) in remaining_changed {
            if self.deleted.contains(&key) || self.deleted.contains(&Key::id(key.owner)) {
                continue;
            }
            let existing = self.existing_payload(key)?;
            if existing.len() != data.len() {
                return Err(ShimError::range("edited block length mismatch"));
            }
            if existing == data.as_slice() {
                continue;
            }
            if key.data {
                delta.changed_data.push((key.owner, key.old, data));
            } else {
                delta.changed_ids.push((key.old, data));
            }
            changed_keys.push(key);
        }

        let lazy_safe = self.compute_lazy_safe(&added, &deleted, &changed_keys);
        Ok(EditFinish {
            delta,
            added,
            deleted,
            changed_keys,
            ops: self.ops,
            next_addr: self.next,
            lazy_safe,
        })
    }

    fn compute_lazy_safe(&self, added: &[Key], deleted: &[Key], changed_keys: &[Key]) -> bool {
        let is_shader_or_media = |ty: &str| {
            matches!(
                ty,
                "Material"
                    | "bNodeTree"
                    | "bNode"
                    | "bNodeSocket"
                    | "bNodeLink"
                    | "ColorBand"
                    | "CurveMapping"
                    | "CurveMapPoint"
                    | "Image"
                    | "ImageTile"
                    | "PackedFile"
                    | "ImagePackedFile"
                    | "IDProperty"
                    | "IDPropertyData"
                    | "IDPropertyUIData"
            ) || ty.starts_with("bNodeSocketValue")
                || ty.starts_with("Node")
        };
        let allowed_common = |ty: &str| {
            matches!(
                ty,
                "Mesh"
                    | "Attribute"
                    | "AttributeArray"
                    | "Collection"
                    | "CollectionObject"
                    | "Base"
                    | "ViewLayer"
            ) || is_shader_or_media(ty)
        };
        let owner_type = |owner: u64| -> Option<&str> {
            self.added_blocks
                .get(&Key::id(owner))
                .and_then(|b| self.file.dna().structure(b.sdna))
                .map(|s| s.name.as_str())
                .or_else(|| {
                    self.file
                        .id_block_meta(owner)
                        .and_then(|b| self.file.dna().structure(b.sdna))
                        .map(|s| s.name.as_str())
                })
        };
        let lazy_obj = self.lazy_object_slots;
        let owner_allows_raw = |owner: u64| {
            owner_type(owner).is_some_and(|ty| {
                matches!(ty, "Mesh" | "Material" | "bNodeTree" | "Image")
                    || (lazy_obj && ty == "Object")
            })
        };
        let mut safe = true;
        let mut check = |key: Key| {
            if !safe {
                return;
            }
            if let Some(block) = self.added_blocks.get(&key) {
                if key.data && block.sdna == 0 && owner_allows_raw(key.owner) {
                    return;
                }
                let ty = self
                    .file
                    .dna()
                    .structure(block.sdna)
                    .map(|s| s.name.as_str());
                if !ty.is_some_and(|t| t == "Object" || allowed_common(t)) {
                    safe = false;
                }
            } else if let Ok(value) = key.value(self.file) {
                let ty = value.ty();
                if !allowed_common(ty) && !(lazy_obj && ty == "Object") {
                    safe = false;
                }
            } else if key.data
                && owner_allows_raw(key.owner)
                && self
                    .file
                    .local_block_meta(key.owner, key.old)
                    .is_some_and(|b| b.sdna == 0)
            {
                // Raw mesh/material/node-tree/image payload block being updated or deleted.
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
