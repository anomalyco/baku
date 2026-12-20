use crate::{
    wire::{self, Codec, Entry},
    *,
};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug)]
pub struct Slab {
    pub entry: Entry,
    bytes: Vec<u8>,
}
impl Slab {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Persistent CAS. Editing the index copies only B-tree paths. Payloads are
/// never boxed inside those nodes: even a rebalanced node only clones Arcs.
#[derive(Clone, Default, Debug)]
pub struct Resources(pub(crate) im::OrdMap<H, Arc<Slab>>);

impl Resources {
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
        entry.check()?;
        self.0
            .entry(hash)
            .or_insert_with(|| Arc::new(Slab { entry, bytes }));
        Ok(hash)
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
        let mut b = Vec::new();
        for (id, h) in entries {
            id.put(&mut b);
            h.put(&mut b)
        }
        self.add(2, 1, 48, b)
    }
    fn mesh(&mut self, mut mesh: Mesh) -> Result<H, Error> {
        let record = MeshRecord {
            subtype: 1,
            flags: mesh.corner_normals.into(),
            vertices: mesh.positions.len().try_into().map_err(|_| Error::Size)?,
            triangles: mesh.indices.len().try_into().map_err(|_| Error::Size)?,
            positions: self.raw(7, pack(&mesh.positions))?,
            indices: self.raw(9, pack(&mesh.indices))?,
            normals: if mesh.normals.is_empty() {
                NULL
            } else {
                self.raw(7, pack(&mesh.normals))?
            },
            uv: if mesh.uv.is_empty() {
                NULL
            } else {
                self.raw(6, pack(&mesh.uv))?
            },
            tri_material: self.raw(3, pack(&mesh.tri_material))?,
            tri_flags: self.raw(1, mesh.tri_flags)?,
            attrs: if mesh.attrs.is_empty() {
                NULL
            } else {
                self.attributes(&mut mesh.attrs)?
            },
            slots: self.raw(1, pack(&mesh.slots))?,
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
            geometry.insert(id, r.mesh(mesh)?);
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
            slabs.0.insert(entry.hash, Arc::new(Slab { entry, bytes }));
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
        let mut pages = PageDirectory::decode(self.slabs.get(root.pages))?;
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
                            e.parent != prev.parent
                                || e.geometry != prev.geometry
                                || e.override_slots != prev.override_slots
                                || e.motion != prev.motion
                                || e.attrs != prev.attrs
                                || e.name != prev.name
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
        root.pages = r.record(17, &pages)?;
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

pub(crate) fn lookup(bytes: &[u8], id: Id) -> Option<H> {
    let rows = bytes.as_chunks::<48>().0;
    let i = rows.binary_search_by(|row| row[..16].cmp(&id)).ok()?;
    rows[i][16..].try_into().ok()
}

mod fields;
pub use fields::FieldEdit;
