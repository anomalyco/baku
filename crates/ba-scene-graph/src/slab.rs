use crate::{
    wire::{self, Codec, Entry},
    *,
};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug)]
pub struct Slab {
    pub entry: Entry,
    bytes: Payload,
}

// Keep the original allocation (including its alignment and destructor) when
// taking ownership of a numeric mesh stream. Only expose a shared byte view.
#[derive(Debug)]
enum Payload {
    Bytes(Vec<u8>),
    Words(Vec<u32>),
    Floats(Vec<f32>),
}
impl Payload {
    fn bytes(&self) -> &[u8] {
        let (ptr, len) = match self {
            Self::Bytes(b) => return b,
            Self::Words(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Self::Floats(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
        };
        // SAFETY: u32 and f32 contain no padding. The initialized range above
        // is borrowed immutably for at most the lifetime of the owning Vec.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Floats(v) => {
                for f in v {
                    // BSG1 has a single encoding for zero. Nonfinite values
                    // are rejected by the same graph walk as received data.
                    let bits = if *f == 0. { 0 } else { f.to_bits() };
                    *f = f32::from_bits(bits.to_le());
                }
            }
            Self::Words(v) if cfg!(target_endian = "big") => {
                for n in v {
                    *n = n.to_le();
                }
            }
            _ => {}
        }
    }
}
impl Slab {
    pub fn bytes(&self) -> &[u8] {
        self.bytes.bytes()
    }
}

/// Persistent CAS. Editing the index copies only B-tree paths. Payloads are
/// never boxed inside those nodes: even a rebalanced node only clones Arcs.
#[derive(Clone, Default, Debug)]
pub struct Resources(pub(crate) Slabs, Option<Slabs>);
type Slabs = im::OrdMap<H, Arc<Slab>>;

impl Resources {
    /// Candidate allocations for rebuilding an existing scene. Only an exact
    /// content hash hit can enter the new graph; old entries are neither
    /// addressable nor counted against the new snapshot's limits.
    pub fn reusing(source: &Snapshot) -> Self {
        Self(Slabs::new(), Some(source.slabs.0.clone()))
    }

    /// Borrow an interned stream without consuming the scene to build a snapshot.
    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.0.get(&hash).map(|s| s.bytes())
    }

    fn add(&mut self, kind: u16, format: u16, stride: u32, bytes: Vec<u8>) -> Result<H, Error> {
        let byte_len = bytes.len() as u64;
        let count = byte_len / u64::from(stride);
        let hash = wire::slab_hash(kind, format, stride, count, &bytes);
        let entry = Entry {
            hash,
            kind,
            format,
            stride,
            count,
            byte_len,
        };
        self.intern(Slab {
            entry,
            bytes: Payload::Bytes(bytes),
        })
    }

    fn intern(&mut self, slab: Slab) -> Result<H, Error> {
        slab.entry.check()?;
        let hash = slab.entry.hash;
        let prior = &self.1;
        self.0.entry(hash).or_insert_with(|| {
            prior
                .as_ref()
                .and_then(|map| map.get(&hash))
                .cloned()
                .unwrap_or_else(|| Arc::new(slab))
        });
        Ok(hash)
    }

    /// Share an immutable validated stream with a rebuilt scene.
    pub fn share(&mut self, source: &Snapshot, hash: H) -> Result<(), Error> {
        let slab = source.slabs.0.get(&hash).ok_or(Error::Reference)?;
        self.0.entry(hash).or_insert_with(|| Arc::clone(slab));
        Ok(())
    }
    pub fn raw(&mut self, format: u16, bytes: Vec<u8>) -> Result<H, Error> {
        let stride = wire::RAW_STRIDES
            .get(
                usize::from(format)
                    .checked_sub(1)
                    .ok_or(Error::Invalid("format"))?,
            )
            .ok_or(Error::Invalid("format"))?;
        self.add(13, format, *stride, bytes)
    }
    fn record(&mut self, kind: u16, record: &impl Codec) -> Result<H, Error> {
        self.add(kind, 1, 1, record.encode())
    }
    pub fn string(&mut self, s: &str) -> Result<H, Error> {
        let mut b = 1u32.encode();
        u32::try_from(s.len()).map_err(|_| Error::Size)?.put(&mut b);
        b.extend(s.as_bytes());
        self.add(14, 1, 1, b)
    }
    pub fn motion(&mut self, m: &Motion) -> Result<H, Error> {
        self.record(12, m)
    }
    pub fn attributes(&mut self, attrs: &mut [Attribute]) -> Result<H, Error> {
        attrs.sort_by_key(|a| a.name);
        self.add(5, 1, 80, pack(attrs))
    }
    pub fn material(&mut self, m: &MaterialGraph) -> Result<H, Error> {
        let (graph, strings) = m.encode()?;
        self.add(14, 1, 1, strings)?;
        self.add(6, 1, 1, graph)
    }
    fn directory(&mut self, entries: &Directory) -> Result<H, Error> {
        let mut b = Vec::with_capacity(entries.len() * 48);
        for (id, h) in entries {
            id.put(&mut b);
            h.put(&mut b)
        }
        self.add(2, 1, 48, b)
    }
    fn mesh(&mut self, mut mesh: Mesh, threshold: usize) -> Result<H, Error> {
        let vertices = mesh.positions.len().try_into().map_err(|_| Error::Size)?;
        let triangles = mesh.indices.len().try_into().map_err(|_| Error::Size)?;
        let mut streams = [
            (7, Payload::Floats(mesh.positions.into_flattened())),
            (9, Payload::Words(mesh.indices.into_flattened())),
            (7, Payload::Floats(mesh.normals.into_flattened())),
            (6, Payload::Floats(mesh.uv.into_flattened())),
            (3, Payload::Words(mesh.tri_material)),
            (1, Payload::Bytes(mesh.tri_flags)),
            (1, Payload::Bytes(mesh.slots.into_flattened())),
        ]
        .map(|(format, bytes)| {
            let stride = wire::RAW_STRIDES[usize::from(format) - 1];
            let byte_len = bytes.bytes().len() as u64;
            Slab {
                entry: Entry {
                    hash: NULL,
                    kind: 13,
                    format,
                    stride,
                    count: byte_len / u64::from(stride),
                    byte_len,
                },
                bytes,
            }
        });
        let large = streams
            .iter()
            .filter(|s| s.bytes().len() >= threshold)
            .count();
        crate::parallel(&mut streams, large, |slab| {
            slab.bytes.canonicalize();
            let e = slab.entry;
            slab.entry.hash = wire::slab_hash(e.kind, e.format, e.stride, e.count, slab.bytes());
        });
        let [
            positions,
            indices,
            normals,
            uv,
            tri_material,
            tri_flags,
            slots,
        ] = streams;
        let record = MeshRecord {
            subtype: 1,
            flags: mesh.corner_normals.into(),
            vertices,
            triangles,
            positions: self.intern(positions)?,
            indices: self.intern(indices)?,
            normals: if normals.bytes().is_empty() {
                NULL
            } else {
                self.intern(normals)?
            },
            uv: if uv.bytes().is_empty() {
                NULL
            } else {
                self.intern(uv)?
            },
            tri_material: self.intern(tri_material)?,
            tri_flags: self.intern(tri_flags)?,
            attrs: if mesh.attrs.is_empty() {
                NULL
            } else {
                self.attributes(&mut mesh.attrs)?
            },
            slots: self.intern(slots)?,
            author_topology: mesh.author_topology,
            deform: mesh.deform,
        };
        self.record(4, &record)
    }
    fn get(&self, h: H) -> &[u8] {
        self.0[&h].bytes()
    }
}

fn pack<T: Codec>(values: &[T]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for v in values {
        v.put(&mut bytes)
    }
    bytes
}

impl Scene {
    pub fn build(self) -> Result<Snapshot, Error> {
        self.build_with_threshold(crate::PARALLEL_BYTES)
    }

    pub(crate) fn build_with_threshold(self, threshold: usize) -> Result<Snapshot, Error> {
        let mut r = self.resources;
        let mut groups = BTreeMap::<u8, Directory>::new();
        for (id, e) in self.entities {
            groups
                .entry(id[0])
                .or_default()
                .insert(id, r.record(3, &e)?);
        }
        let mut pages = [NULL; 256];
        for (key, page) in groups {
            pages[key as usize] = r.directory(&page)?;
        }
        let mut geometry = Directory::new();
        for (id, mesh) in self.meshes {
            geometry.insert(id, r.mesh(mesh, threshold)?);
        }
        let mut materials = Directory::new();
        for (id, m) in self.materials {
            materials.insert(id, r.material(&m)?);
        }
        let mut cameras = Directory::new();
        for (id, c) in self.cameras {
            cameras.insert(id, r.record(7, &c)?);
        }
        let mut lights = Directory::new();
        for (id, l) in self.lights {
            lights.insert(id, r.record(8, &l)?);
        }
        let mut assets = Vec::new();
        for (id, data) in self.assets.0 {
            id.put(&mut assets);
            r.raw(1, data)?.put(&mut assets)
        }
        let mut provenance = u32::try_from(self.provenance.len())
            .map_err(|_| Error::Size)?
            .encode();
        provenance.extend(self.provenance.as_bytes());
        let root = Root {
            document_id: self.document_id,
            scene_id: self.scene_id,
            frame: self.frame,
            subframe: self.subframe,
            fps_num: self.fps[0],
            fps_den: self.fps[1],
            required: 0,
            pages: r.record(17, &pages)?,
            geometry: r.directory(&geometry)?,
            materials: r.directory(&materials)?,
            cameras: r.directory(&cameras)?,
            lights: r.directory(&lights)?,
            world: r.record(9, &self.world)?,
            render: r.record(10, &self.render)?,
            color: r.record(16, &self.color)?,
            assets: r.add(11, 1, 1, assets)?,
            provenance: r.add(15, 1, 1, provenance)?,
        };
        let hash = r.record(1, &root)?;
        r.1 = None; // No history chain in a published snapshot.
        let mut s = Snapshot {
            revision: 0,
            root: hash,
            slabs: r,
        };
        s.prune_and_validate()?;
        Ok(s)
    }
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    revision: u64,
    root: H,
    slabs: Resources,
}

impl Snapshot {
    /// Read concatenated slabs in descriptor order. Validate the complete
    /// graph, including every content hash, before exposing any typed view.
    pub fn read_payloads(
        descriptor: &[u8],
        mut input: impl std::io::Read,
        len: u64,
    ) -> Result<Self, Error> {
        let (revision, root, entries) = wire::parse(descriptor)?;
        require(
            entries.iter().map(|e| e.byte_len).sum::<u64>() == len,
            "snapshot payload length",
        )?;
        let mut slabs = Resources::default();
        for entry in entries {
            let size = usize::try_from(entry.byte_len).map_err(|_| Error::Size)?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size).map_err(|_| Error::Size)?;
            bytes.resize(size, 0);
            input.read_exact(&mut bytes)?;
            slabs.0.insert(
                entry.hash,
                Arc::new(Slab {
                    entry,
                    bytes: Payload::Bytes(bytes),
                }),
            );
        }
        let result = Self {
            revision,
            root,
            slabs,
        };
        Validated::new(descriptor, result.slabs().map(Slab::bytes))?;
        Ok(result)
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn root(&self) -> H {
        self.root
    }
    pub fn descriptor(&self) -> Vec<u8> {
        wire::descriptor(self.revision, self.root, self.slabs().map(|s| s.entry))
    }
    pub fn slabs(&self) -> impl ExactSizeIterator<Item = &Slab> {
        self.slabs.0.values().map(Arc::as_ref)
    }
    pub fn slab(&self, hash: H) -> Option<&Slab> {
        self.slabs.0.get(&hash).map(Arc::as_ref)
    }
    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.slab(hash).map(Slab::bytes)
    }
    pub fn diff<'a>(&'a self, old: &'a Snapshot) -> impl Iterator<Item = H> + 'a {
        self.slabs
            .0
            .keys()
            .copied()
            .filter(|h| !old.slabs.0.contains_key(h))
    }

    // Only the private builder/editor can discard detached roots. On the
    // receiving side an orphan is always an error.
    fn prune_and_validate(&mut self) -> Result<(), Error> {
        let live = validate::reachable(self.root, self.slabs().map(|s| (s.entry, s.bytes())))?;
        let dead: Vec<_> = self
            .slabs
            .0
            .keys()
            .filter(|h| !live.contains(*h))
            .copied()
            .collect();
        for h in dead {
            self.slabs.0.remove(&h);
        }
        Ok(())
    }

    pub(crate) fn apply(
        &self,
        revision: u64,
        ops: &[SceneOp],
    ) -> Result<(Self, Vec<H>, usize), Error> {
        if ops.is_empty() {
            let mut next = self.clone();
            next.revision = revision;
            return Ok((next, vec![], 0));
        }
        let mut groups = BTreeMap::<u8, Vec<(Id, Option<&Entity>)>>::new();
        for op in ops {
            let (id, value) = match op {
                SceneOp::Put(e) => (e.id, Some(e.as_ref())),
                SceneOp::Delete(id) => (*id, None),
            };
            groups.entry(id[0]).or_default().push((id, value));
        }
        let mut root = self.root_record();
        // A validated page directory is exactly 256 hash-sized rows.
        let mut pages = self.slabs.get(root.pages).as_chunks::<32>().0.to_vec();
        let mut r = self.slabs.clone();
        r.0.remove(&self.root);
        r.0.remove(&root.pages);
        let mut changed = Vec::new();
        let mut structural = false;
        for (key, mut edits) in groups {
            edits.sort_unstable_by_key(|(id, _)| *id);
            require(
                !edits.windows(2).any(|a| a[0].0 == a[1].0),
                "multiple operations on one ID",
            )?;
            let slot = &mut pages[usize::from(key)];
            // A single replacement needs no re-sorting or page reconstruction.
            // Insertions, deletions and batches still take the directory path.
            if let [(id, Some(entity))] = edits.as_slice()
                && *slot != NULL
                && let rows = self.slabs.get(*slot).as_chunks::<48>().0
                && let Ok(index) = rows.binary_search_by(|row| row[..16].cmp(id))
            {
                let previous = rows[index][16..].try_into().unwrap();
                let old = Entity::decode(self.slabs.get(previous))?;
                validate::entity_fields(entity)?;
                structural |= !same_edges(&old, entity);
                r.0.remove(slot);
                r.0.remove(&previous);
                let hash = r.record(3, *entity)?;
                let mut updated = rows.to_vec();
                updated[index][16..].copy_from_slice(&hash);
                *slot = r.add(2, 1, 48, updated.into_flattened())?;
                changed.extend([hash, *slot]);
                continue;
            }
            let mut page = Directory::new();
            if *slot != NULL {
                let mut c = self.slabs.get(*slot);
                while !c.is_empty() {
                    page.insert(Id::read(&mut c)?, H::read(&mut c)?);
                }
                r.0.remove(slot);
            }
            for (id, new) in edits {
                let old = page.remove(&id);
                if let Some(hash) = old {
                    r.0.remove(&hash);
                }
                if let Some(e) = new {
                    validate::entity_fields(e)?;
                    let hash = r.record(3, e)?;
                    page.insert(id, hash);
                    changed.push(hash);
                    // Transform/visibility edits preserve every edge. All ID or
                    // resource changes must pass the whole cross-reference walk.
                    structural |= match old {
                        None => true,
                        Some(h) => {
                            let prev = Entity::decode(self.slabs.get(h))?;
                            !same_edges(&prev, e)
                        }
                    };
                } else {
                    require(old.is_some(), "delete missing entity")?;
                    structural = true;
                }
            }
            *slot = if page.is_empty() {
                NULL
            } else {
                let h = r.directory(&page)?;
                changed.push(h);
                h
            };
        }
        root.pages = r.add(17, 1, 1, pages.into_flattened())?;
        let hash = r.record(1, &root)?;
        changed.extend([root.pages, hash]);
        let mut next = Self {
            revision,
            root: hash,
            slabs: r,
        };
        if structural {
            next.prune_and_validate()?;
        }
        changed.retain(|h| !self.slabs.0.contains_key(h));
        changed.sort_unstable();
        let bytes = changed.iter().map(|h| next.slabs.get(*h).len()).sum();
        Ok((next, changed, bytes))
    }
}

fn same_edges(a: &Entity, b: &Entity) -> bool {
    a.parent == b.parent
        && a.geometry == b.geometry
        && a.override_slots == b.override_slots
        && a.motion == b.motion
        && a.attrs == b.attrs
        && a.name == b.name
}

pub(crate) fn lookup(bytes: &[u8], id: Id) -> Option<H> {
    let rows = bytes.as_chunks::<48>().0;
    let i = rows.binary_search_by(|row| row[..16].cmp(&id)).ok()?;
    rows[i][16..].try_into().ok()
}

mod fields;
pub use fields::FieldEdit;
