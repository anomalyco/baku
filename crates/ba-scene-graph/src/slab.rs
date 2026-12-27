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

/// Immutable shared backing (for example a read-only `mmap`) holding one or
/// more spilled BSG1 slab payloads outside the anonymous process heap.
pub type SharedSlabBacking = Arc<dyn AsRef<[u8]> + Send + Sync>;

// Keep the original allocation (including its alignment and destructor) when
// taking ownership of a numeric mesh stream. Only expose a shared byte view.
enum Payload {
    Bytes(Vec<u8>),
    Words(Vec<u32>),
    Floats(Vec<f32>),
    Shared {
        backing: SharedSlabBacking,
        offset: usize,
        len: usize,
    },
}
impl std::fmt::Debug for Payload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(b) => f.debug_tuple("Bytes").field(&b.len()).finish(),
            Self::Words(v) => f.debug_tuple("Words").field(&v.len()).finish(),
            Self::Floats(v) => f.debug_tuple("Floats").field(&v.len()).finish(),
            Self::Shared { offset, len, .. } => f
                .debug_struct("Shared")
                .field("offset", offset)
                .field("len", len)
                .finish(),
        }
    }
}
impl Payload {
    fn is_heap(&self) -> bool {
        !matches!(self, Self::Shared { .. })
    }

    fn bytes(&self) -> &[u8] {
        let (ptr, len) = match self {
            Self::Bytes(b) => return b,
            Self::Words(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Self::Floats(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Self::Shared {
                backing,
                offset,
                len,
            } => return &backing.as_ref().as_ref()[*offset..*offset + *len],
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

    /// True when this slab's payload lives in an owned anonymous heap `Vec`
    /// rather than a shared external backing (such as a read-only `mmap`).
    pub fn is_heap(&self) -> bool {
        self.bytes.is_heap()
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

    /// Merge all interned slabs from `other` into `self`.
    pub fn extend_from(&mut self, other: Resources) {
        for (h, slab) in other.0 {
            self.0.entry(h).or_insert(slab);
        }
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

    /// Replace any heap-backed slab present in `source` with `source`'s
    /// `Arc<Slab>` (for example after `source` has been spilled to a read-only
    /// `mmap`), preventing cached `Resources` maps from pinning heap copies.
    pub fn adopt_backing(&mut self, source: &Snapshot) {
        let keys: Vec<H> = self
            .0
            .iter()
            .filter(|(h, slab)| {
                slab.is_heap() && source.slabs.0.get(*h).is_some_and(|s| !s.is_heap())
            })
            .map(|(h, _)| *h)
            .collect();
        for h in keys {
            if let Some(replacement) = source.slabs.0.get(&h) {
                self.0.insert(h, Arc::clone(replacement));
            }
        }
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
    fn mesh(&mut self, mesh: Mesh, threshold: usize) -> Result<H, Error> {
        self.mesh_with_hashes(mesh, threshold, None)
    }
    fn mesh_with_hashes(
        &mut self,
        mut mesh: Mesh,
        threshold: usize,
        prehashed: Option<(H, H)>,
    ) -> Result<H, Error> {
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
        let fixed = [
            prehashed.map(|p| p.0),
            prehashed.map(|p| p.1),
            None,
            None,
            None,
            None,
            None,
        ];
        let work = |(index, slab): (usize, &mut Slab)| {
            slab.bytes.canonicalize();
            if let Some(hash) = fixed[index] {
                slab.entry.hash = hash;
            } else {
                let e = slab.entry;
                slab.entry.hash =
                    wire::slab_hash(e.kind, e.format, e.stride, e.count, slab.bytes());
            }
        };
        if large >= 2 {
            use rayon::prelude::*;
            streams.par_iter_mut().enumerate().for_each(work);
        } else {
            streams.iter_mut().enumerate().for_each(work);
        }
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

/// Topology-preserving deformation patch for an existing mesh in `base`.
/// Reuses `indices`, `uv`, `tri_material`, `tri_flags`, `slots`, and (unless
/// overridden) `attrs` slabs directly from the base snapshot without cloning,
/// canonicalizing, or re-hashing unchanged topology streams.
pub struct MeshDeformPatch {
    pub id: Id,
    pub positions: Vec<[f32; 3]>,
    /// Optional pre-canonicalized BLAKE3 slab hash of `positions` (avoids hashing
    /// the position buffer twice when callers already needed it for `BAATTR02`).
    pub positions_hash: Option<H>,
    pub normals: Vec<[f32; 3]>,
    pub corner_normals: bool,
    pub attrs: Option<Vec<Attribute>>,
}

/// Incremental delta applied to an already-validated [`Snapshot`].
/// Any unchanged mesh, material, entity page, camera, light or asset reuses its
/// pre-hashed, pre-validated slabs directly from the base snapshot.
#[derive(Default)]
pub struct SnapshotPatch {
    pub document_id: Option<Id>,
    pub scene_id: Option<Id>,
    pub frame: Option<i32>,
    pub subframe: Option<f32>,
    pub fps: Option<[u32; 2]>,
    pub provenance: Option<String>,
    pub entities_put: Vec<Entity>,
    pub entities_remove: Vec<Id>,
    pub meshes_put: Vec<(Id, Mesh)>,
    pub meshes_deform_put: Vec<MeshDeformPatch>,
    pub meshes_remove: Vec<Id>,
    pub materials_put: Vec<(Id, MaterialGraph)>,
    pub materials_remove: Vec<Id>,
    pub cameras_put: Vec<(Id, Camera)>,
    pub cameras_remove: Vec<Id>,
    pub lights_replace: Option<BTreeMap<Id, Light>>,
    pub lights_put: Vec<(Id, Light)>,
    pub lights_remove: Vec<Id>,
    pub world: Option<World>,
    pub render: Option<RenderSettings>,
    pub color: Option<ColorConfig>,
    pub assets_put: Vec<(Id, Vec<u8>)>,
    /// Pre-hashed raw assets `(asset_id, slab_hash, bytes)` where `slab_hash` is
    /// already `wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes)`.
    pub assets_put_prehashed: Vec<(Id, H, Vec<u8>)>,
    pub assets_remove: Vec<Id>,
    /// Extra interned resource slabs referenced by new records in this patch.
    pub resources: Resources,
}

fn decode_directory(mut bytes: &[u8]) -> Result<Directory, Error> {
    let mut out = Directory::new();
    while !bytes.is_empty() {
        let id = Id::read(&mut bytes)?;
        let hash = H::read(&mut bytes)?;
        out.insert(id, hash);
    }
    Ok(out)
}

impl Scene {
    pub fn build(self) -> Result<Snapshot, Error> {
        self.build_with_threshold(crate::PARALLEL_BYTES)
    }

    /// Build reusing stream digests that the caller already computed for unchanged mesh buffers.
    pub fn build_with_mesh_hashes(self, hashes: &BTreeMap<Id, (H, H)>) -> Result<Snapshot, Error> {
        self.build_with_threshold_and_hashes(crate::PARALLEL_BYTES, Some(hashes))
    }

    /// Build a snapshot while reusing pre-hashed, pre-validated mesh, material,
    /// and asset slab hashes directly from `base`. Unchanged meshes need not
    /// be present in `self.meshes` if their IDs are in `reused_meshes`.
    pub fn build_incremental(
        self,
        base: &Snapshot,
        reused_meshes: &BTreeMap<Id, H>,
        reused_materials: &BTreeMap<Id, H>,
        reused_assets: &BTreeMap<Id, H>,
    ) -> Result<Snapshot, Error> {
        let threshold = crate::PARALLEL_BYTES;
        let mut r = base.slabs.clone();
        for (h, slab) in self.resources.0 {
            r.0.entry(h).or_insert(slab);
        }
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
        for (&id, &h) in reused_meshes {
            geometry.insert(id, h);
        }
        for (id, mesh) in self.meshes {
            geometry.insert(id, r.mesh(mesh, threshold)?);
        }
        let mut materials = Directory::new();
        for (&id, &h) in reused_materials {
            materials.insert(id, h);
        }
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
        let mut asset_dir = Directory::new();
        for (&id, &h) in reused_assets {
            asset_dir.insert(id, h);
        }
        for (id, data) in self.assets.0 {
            asset_dir.insert(id, r.raw(1, data)?);
        }
        let mut assets = Vec::with_capacity(asset_dir.len() * 48);
        for (id, h) in asset_dir {
            id.put(&mut assets);
            h.put(&mut assets);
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
        r.1 = None;
        let mut s = Snapshot {
            revision: 0,
            root: hash,
            slabs: r,
        };
        s.prune_and_validate_incremental(base)?;
        Ok(s)
    }

    pub(crate) fn build_with_threshold(self, threshold: usize) -> Result<Snapshot, Error> {
        self.build_with_threshold_and_hashes(threshold, None)
    }

    fn build_with_threshold_and_hashes(
        self,
        threshold: usize,
        prehashed: Option<&BTreeMap<Id, (H, H)>>,
    ) -> Result<Snapshot, Error> {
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
            let prehashed = prehashed.and_then(|hashes| hashes.get(&id).copied());
            geometry.insert(id, r.mesh_with_hashes(mesh, threshold, prehashed)?);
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

    /// Total payload bytes currently stored in anonymous heap `Vec`s rather
    /// than a shared external backing (such as a read-only `mmap`).
    pub fn heap_slab_bytes(&self) -> usize {
        self.slabs()
            .filter(|s| s.is_heap())
            .map(|s| s.bytes().len())
            .sum()
    }

    /// Replace heap-backed slabs of at least `min_slab_bytes` with slices into
    /// a single immutable shared backing produced by `pack`. Returns the number
    /// of heap payload bytes moved off the anonymous heap.
    ///
    /// Every slab's `Entry`, hash, descriptor order, and exact byte contents
    /// remain unchanged; the caller guarantees each returned `(hash, offset, len)`
    /// holds the verbatim bytes of the corresponding slab.
    pub fn reback_heap_slabs<F>(&mut self, min_slab_bytes: usize, pack: F) -> std::io::Result<usize>
    where
        F: FnOnce(&[&Slab]) -> std::io::Result<Option<(SharedSlabBacking, Vec<(H, usize, usize)>)>>,
    {
        let candidates: Vec<&Slab> = self
            .slabs()
            .filter(|s| s.is_heap() && s.bytes().len() >= min_slab_bytes)
            .collect();
        if candidates.is_empty() {
            return Ok(0);
        }
        let Some((backing, spans)) = pack(&candidates)? else {
            return Ok(0);
        };
        let total_len = backing.as_ref().as_ref().len();
        let mut moved = 0usize;
        for (hash, offset, len) in spans {
            let Some(existing) = self.slabs.0.get(&hash) else {
                continue;
            };
            if existing.entry.byte_len != len as u64
                || offset.checked_add(len).is_none_or(|end| end > total_len)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "rebacked slab span out of bounds",
                ));
            }
            let entry = existing.entry;
            self.slabs.0.insert(
                hash,
                Arc::new(Slab {
                    entry,
                    bytes: Payload::Shared {
                        backing: Arc::clone(&backing),
                        offset,
                        len,
                    },
                }),
            );
            moved += len;
        }
        Ok(moved)
    }
    pub fn diff<'a>(&'a self, old: &'a Snapshot) -> impl Iterator<Item = H> + 'a {
        self.slabs
            .0
            .keys()
            .copied()
            .filter(|h| !old.slabs.0.contains_key(h))
    }

    /// Return the pre-computed `(positions_hash, indices_hash)` for a mesh ID.
    pub fn mesh_stream_hashes(&self, id: Id) -> Option<(H, H)> {
        let m = self.mesh(id)?;
        Some((m.positions, m.indices))
    }

    /// Read the `(Id, H)` directory for geometry, materials, cameras, lights, or assets.
    pub fn directory_hashes(&self, hash: H) -> Result<Directory, Error> {
        if hash == NULL {
            return Ok(Directory::new());
        }
        let slab = self.slabs.0.get(&hash).ok_or(Error::Reference)?;
        decode_directory(slab.bytes())
    }

    /// Apply a targeted incremental delta to this already-validated snapshot,
    /// reusing pre-hashed, pre-validated slabs for all untouched records.
    pub fn patch_incremental(&self, patch: SnapshotPatch) -> Result<Snapshot, Error> {
        let mut r = self.slabs.clone();
        for (h, slab) in patch.resources.0 {
            r.0.entry(h).or_insert(slab);
        }
        let mut root = self.root_record();
        if let Some(id) = patch.document_id {
            root.document_id = id;
        }
        if let Some(id) = patch.scene_id {
            root.scene_id = id;
        }
        if let Some(frame) = patch.frame {
            root.frame = frame;
        }
        if let Some(subframe) = patch.subframe {
            root.subframe = subframe;
        }
        if let Some(fps) = patch.fps {
            root.fps_num = fps[0];
            root.fps_den = fps[1];
        }
        if !patch.entities_put.is_empty() || !patch.entities_remove.is_empty() {
            let mut pages = self.slabs.get(root.pages).as_chunks::<32>().0.to_vec();
            let mut groups = BTreeMap::<u8, (Vec<Entity>, Vec<Id>)>::new();
            for e in patch.entities_put {
                groups.entry(e.id[0]).or_default().0.push(e);
            }
            for id in patch.entities_remove {
                groups.entry(id[0]).or_default().1.push(id);
            }
            for (key, (puts, removes)) in groups {
                let slot = &mut pages[usize::from(key)];
                let mut page = if *slot != NULL {
                    decode_directory(self.slabs.get(*slot))?
                } else {
                    Directory::new()
                };
                for id in removes {
                    page.remove(&id);
                }
                for e in puts {
                    let h = r.record(3, &e)?;
                    page.insert(e.id, h);
                }
                *slot = if page.is_empty() {
                    NULL
                } else {
                    r.directory(&page)?
                };
            }
            root.pages = r.add(17, 1, 1, pages.into_flattened())?;
        }
        if !patch.meshes_put.is_empty()
            || !patch.meshes_deform_put.is_empty()
            || !patch.meshes_remove.is_empty()
        {
            let mut geometry = decode_directory(self.slabs.get(root.geometry))?;
            for id in patch.meshes_remove {
                geometry.remove(&id);
            }
            for deform in patch.meshes_deform_put {
                let prev_hash = *geometry.get(&deform.id).ok_or(Error::Reference)?;
                let prev_rec = MeshRecord::decode(self.slabs.get(prev_hash))?;
                let vertices: u32 = deform
                    .positions
                    .len()
                    .try_into()
                    .map_err(|_| Error::Size)?;
                if vertices != prev_rec.vertices {
                    return Err(Error::Invalid("mesh deform vertex count mismatch"));
                }
                let mut pos_payload = Payload::Floats(deform.positions.into_flattened());
                let pos_len = pos_payload.bytes().len() as u64;
                let nrm_payload = Payload::Floats(deform.normals.into_flattened());
                let nrm_len = nrm_payload.bytes().len() as u64;
                let (positions, normals) = if let Some(pre_h) = deform.positions_hash {
                    // Canonicalize positions (negative zero -> +0) and hash normals in parallel.
                    let mut nrm_slab = Slab {
                        entry: Entry {
                            hash: NULL,
                            kind: 13,
                            format: 7,
                            stride: 12,
                            count: nrm_len / 12,
                            byte_len: nrm_len,
                        },
                        bytes: nrm_payload,
                    };
                    if pos_len as usize >= crate::PARALLEL_BYTES
                        && nrm_len as usize >= crate::PARALLEL_BYTES
                    {
                        std::thread::scope(|scope| {
                            let h = scope.spawn(|| {
                                pos_payload.canonicalize();
                            });
                            nrm_slab.bytes.canonicalize();
                            let e = nrm_slab.entry;
                            nrm_slab.entry.hash = wire::slab_hash(
                                e.kind,
                                e.format,
                                e.stride,
                                e.count,
                                nrm_slab.bytes(),
                            );
                            let _ = h.join();
                        });
                    } else {
                        pos_payload.canonicalize();
                        nrm_slab.bytes.canonicalize();
                        let e = nrm_slab.entry;
                        nrm_slab.entry.hash = wire::slab_hash(
                            e.kind,
                            e.format,
                            e.stride,
                            e.count,
                            nrm_slab.bytes(),
                        );
                    }
                    let pos_slab = Slab {
                        entry: Entry {
                            hash: pre_h,
                            kind: 13,
                            format: 7,
                            stride: 12,
                            count: pos_len / 12,
                            byte_len: pos_len,
                        },
                        bytes: pos_payload,
                    };
                    (pos_slab, nrm_slab)
                } else {
                    let mut streams = [(7u16, pos_payload), (7u16, nrm_payload)].map(
                        |(format, bytes)| {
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
                        },
                    );
                    let large = streams
                        .iter()
                        .filter(|s| s.bytes().len() >= crate::PARALLEL_BYTES)
                        .count();
                    crate::parallel(&mut streams, large, |slab| {
                        slab.bytes.canonicalize();
                        let e = slab.entry;
                        slab.entry.hash =
                            wire::slab_hash(e.kind, e.format, e.stride, e.count, slab.bytes());
                    });
                    let [p, n] = streams;
                    (p, n)
                };
                let attrs = match deform.attrs {
                    Some(mut attrs) if !attrs.is_empty() => r.attributes(&mut attrs)?,
                    Some(_) => NULL,
                    None => prev_rec.attrs,
                };
                let record = MeshRecord {
                    subtype: prev_rec.subtype,
                    flags: deform.corner_normals.into(),
                    vertices,
                    triangles: prev_rec.triangles,
                    positions: r.intern(positions)?,
                    indices: prev_rec.indices,
                    normals: if normals.bytes().is_empty() {
                        NULL
                    } else {
                        r.intern(normals)?
                    },
                    uv: prev_rec.uv,
                    tri_material: prev_rec.tri_material,
                    tri_flags: prev_rec.tri_flags,
                    attrs,
                    slots: prev_rec.slots,
                    author_topology: prev_rec.author_topology,
                    deform: prev_rec.deform,
                };
                geometry.insert(deform.id, r.record(4, &record)?);
            }
            for (id, mesh) in patch.meshes_put {
                geometry.insert(id, r.mesh(mesh, crate::PARALLEL_BYTES)?);
            }
            root.geometry = r.directory(&geometry)?;
        }
        if !patch.materials_put.is_empty() || !patch.materials_remove.is_empty() {
            let mut materials = decode_directory(self.slabs.get(root.materials))?;
            for id in patch.materials_remove {
                materials.remove(&id);
            }
            for (id, m) in patch.materials_put {
                materials.insert(id, r.material(&m)?);
            }
            root.materials = r.directory(&materials)?;
        }
        if !patch.cameras_put.is_empty() || !patch.cameras_remove.is_empty() {
            let mut cameras = decode_directory(self.slabs.get(root.cameras))?;
            for id in patch.cameras_remove {
                cameras.remove(&id);
            }
            for (id, c) in patch.cameras_put {
                cameras.insert(id, r.record(7, &c)?);
            }
            root.cameras = r.directory(&cameras)?;
        }
        if let Some(lights_map) = patch.lights_replace {
            let mut lights = Directory::new();
            for (id, l) in lights_map {
                lights.insert(id, r.record(8, &l)?);
            }
            root.lights = r.directory(&lights)?;
        } else if !patch.lights_put.is_empty() || !patch.lights_remove.is_empty() {
            let mut lights = decode_directory(self.slabs.get(root.lights))?;
            for id in patch.lights_remove {
                lights.remove(&id);
            }
            for (id, l) in patch.lights_put {
                lights.insert(id, r.record(8, &l)?);
            }
            root.lights = r.directory(&lights)?;
        }
        if let Some(world) = patch.world {
            root.world = r.record(9, &world)?;
        }
        if let Some(render) = patch.render {
            root.render = r.record(10, &render)?;
        }
        if let Some(color) = patch.color {
            root.color = r.record(16, &color)?;
        }
        if !patch.assets_put.is_empty()
            || !patch.assets_put_prehashed.is_empty()
            || !patch.assets_remove.is_empty()
        {
            let mut asset_dir = decode_directory(self.slabs.get(root.assets))?;
            for id in patch.assets_remove {
                asset_dir.remove(&id);
            }
            for (id, hash, bytes) in patch.assets_put_prehashed {
                let byte_len = bytes.len() as u64;
                let slab = Slab {
                    entry: Entry {
                        hash,
                        kind: 13,
                        format: 1,
                        stride: 1,
                        count: byte_len,
                        byte_len,
                    },
                    bytes: Payload::Bytes(bytes),
                };
                asset_dir.insert(id, r.intern(slab)?);
            }
            if !patch.assets_put.is_empty() {
                let mut pending_assets: Vec<(Id, Slab)> = patch
                    .assets_put
                    .into_iter()
                    .map(|(id, bytes)| {
                        let byte_len = bytes.len() as u64;
                        (
                            id,
                            Slab {
                                entry: Entry {
                                    hash: NULL,
                                    kind: 13,
                                    format: 1,
                                    stride: 1,
                                    count: byte_len,
                                    byte_len,
                                },
                                bytes: Payload::Bytes(bytes),
                            },
                        )
                    })
                    .collect();
                let large = pending_assets
                    .iter()
                    .filter(|(_, s)| s.bytes().len() >= crate::PARALLEL_BYTES)
                    .count();
                crate::parallel(&mut pending_assets, large, |(_, slab)| {
                    let e = slab.entry;
                    slab.entry.hash =
                        wire::slab_hash(e.kind, e.format, e.stride, e.count, slab.bytes());
                });
                for (id, slab) in pending_assets {
                    asset_dir.insert(id, r.intern(slab)?);
                }
            }
            let mut assets = Vec::with_capacity(asset_dir.len() * 48);
            for (id, h) in asset_dir {
                id.put(&mut assets);
                h.put(&mut assets);
            }
            root.assets = r.add(11, 1, 1, assets)?;
        }
        if let Some(prov) = patch.provenance {
            let mut provenance = u32::try_from(prov.len())
                .map_err(|_| Error::Size)?
                .encode();
            provenance.extend(prov.as_bytes());
            root.provenance = r.add(15, 1, 1, provenance)?;
        }
        let hash = r.record(1, &root)?;
        r.1 = None;
        let mut next = Snapshot {
            revision: 0,
            root: hash,
            slabs: r,
        };
        next.prune_and_validate_incremental(self)?;
        Ok(next)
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

    fn prune_and_validate_incremental(&mut self, base: &Snapshot) -> Result<(), Error> {
        let base_geom = base.root_record().geometry;
        let next_geom = self.root_record().geometry;
        let mut trusted_meshes = std::collections::HashSet::<H>::new();
        let mut trusted_topo = validate::TrustedMeshTopo::default();
        if let Some(base_slab) = base.slabs.0.get(&base_geom) {
            let base_rows = base_slab.bytes().as_chunks::<48>().0;
            trusted_meshes.reserve(base_rows.len());
            for row in base_rows {
                let mh: H = row[16..].try_into().unwrap();
                trusted_meshes.insert(mh);
            }
            // Only decode base MeshRecords whose ID was modified in `next_geom`!
            if next_geom != base_geom
                && let Some(next_slab) = self.slabs.0.get(&next_geom)
            {
                let mut base_by_id = std::collections::HashMap::<Id, H>::new();
                for row in next_slab.bytes().as_chunks::<48>().0 {
                    let mh: H = row[16..].try_into().unwrap();
                    if !trusted_meshes.contains(&mh) {
                        if base_by_id.is_empty() {
                            base_by_id.reserve(base_rows.len());
                            for brow in base_rows {
                                let bid: Id = brow[..16].try_into().unwrap();
                                let bmh: H = brow[16..].try_into().unwrap();
                                base_by_id.insert(bid, bmh);
                            }
                        }
                        let nid: Id = row[..16].try_into().unwrap();
                        if let Some(&old_mh) = base_by_id.get(&nid)
                            && let Some(m_slab) = base.slabs.0.get(&old_mh)
                            && let Ok(rec) = MeshRecord::decode(m_slab.bytes())
                        {
                            trusted_topo
                                .indices_min_verts
                                .entry(rec.indices)
                                .and_modify(|v| *v = (*v).min(rec.vertices))
                                .or_insert(rec.vertices);
                            if let Some(slots_slab) = base.slabs.0.get(&rec.slots) {
                                let slot_count = slots_slab.bytes().len() / 16;
                                trusted_topo
                                    .materials_min_slots
                                    .entry(rec.tri_material)
                                    .and_modify(|s| *s = (*s).min(slot_count))
                                    .or_insert(slot_count);
                            }
                            trusted_topo.tri_flags.insert(rec.tri_flags);
                        }
                    }
                }
            }
        }
        let live = validate::reachable_incremental(
            self.root,
            self.slabs().map(|s| (s.entry, s.bytes())),
            &base.slabs.0,
            &trusted_meshes,
            &trusted_topo,
        )?;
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

#[cfg(test)]
mod incremental_tests {
    use super::*;

    fn sample_mesh(offset: f32, mat: Id) -> Mesh {
        Mesh {
            positions: vec![
                [offset, 0.0, 0.0],
                [offset + 1.0, 0.0, 0.0],
                [offset, 1.0, 0.0],
            ],
            indices: vec![[0, 1, 2]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            corner_normals: false,
            uv: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            tri_material: vec![0],
            tri_flags: vec![1],
            attrs: vec![],
            slots: vec![mat],
            author_topology: NULL,
            deform: NULL,
        }
    }

    #[test]
    fn patch_incremental_matches_full_build_bit_exact_and_shares_static_slabs() {
        let mat_static = [1u8; 16];
        let mat_dyn = [2u8; 16];
        let mesh_static = [10u8; 16];
        let mesh_dyn = [11u8; 16];
        let ent_static_id = [20u8; 16];
        let ent_dyn_id = [21u8; 16];
        let light_id = [30u8; 16];
        let asset_static = [40u8; 16];
        let asset_dyn = [41u8; 16];

        let mut base_scene = Scene {
            document_id: [1; 16],
            scene_id: [2; 16],
            frame: 1,
            subframe: 0.0,
            fps: [24, 1],
            provenance: "test".into(),
            ..Scene::default()
        };
        base_scene.materials.insert(mat_static, MaterialGraph::principled([0.2, 0.3, 0.4]));
        base_scene.materials.insert(mat_dyn, MaterialGraph::principled([0.9, 0.1, 0.1]));
        base_scene.meshes.insert(mesh_static, sample_mesh(0.0, mat_static));
        base_scene.meshes.insert(mesh_dyn, sample_mesh(2.0, mat_dyn));
        let mut e_static = Entity::new(ent_static_id);
        e_static.geometry = mesh_static;
        let mut e_dyn = Entity::new(ent_dyn_id);
        e_dyn.geometry = mesh_dyn;
        let e_light = Entity::new(light_id);
        base_scene.entities.insert(ent_static_id, e_static.clone());
        base_scene.entities.insert(ent_dyn_id, e_dyn.clone());
        base_scene.entities.insert(light_id, e_light.clone());
        base_scene.lights.insert(
            light_id,
            Light {
                entity: light_id,
                kind: 1,
                flags: 0,
                rgb: [1.0, 1.0, 1.0],
                energy: 100.0,
                size_x: 0.0,
                size_y: 0.0,
                radius: 0.1,
                spot_angle: 0.0,
                blend: 0.0,
                sun_angle: 0.0,
                shader: NULL,
                options: NULL,
            },
        );
        base_scene.assets.0.insert(asset_static, b"STATIC".to_vec());
        base_scene.assets.0.insert(asset_dyn, b"OLD_DYN".to_vec());

        let base_snap = base_scene.clone().build().expect("base build");

        // Frame 2: update dynamic entity transform, dynamic mesh, dynamic material, dynamic light, dynamic asset.
        let mut e_dyn_2 = e_dyn;
        e_dyn_2.transform[3] = 5.0;
        let mesh_dyn_2 = sample_mesh(7.0, mat_dyn);
        let mat_dyn_2 = MaterialGraph::principled([0.1, 0.9, 0.2]);
        let mut light_2 = base_scene.lights[&light_id].clone();
        light_2.energy = 250.0;

        let mut full_deform = base_scene.clone();
        let mut full_scene = base_scene;
        full_scene.frame = 2;
        full_scene.entities.insert(ent_dyn_id, e_dyn_2.clone());
        full_scene.meshes.insert(mesh_dyn, mesh_dyn_2.clone());
        full_scene.materials.insert(mat_dyn, mat_dyn_2.clone());
        full_scene.lights.insert(light_id, light_2.clone());
        full_scene.assets.0.remove(&asset_dyn);
        full_scene.assets.0.insert(asset_dyn, b"NEW_DYN".to_vec());
        let expected = full_scene.build().expect("full frame 2 build");

        let patch = SnapshotPatch {
            frame: Some(2),
            entities_put: vec![e_dyn_2],
            meshes_put: vec![(mesh_dyn, mesh_dyn_2)],
            materials_put: vec![(mat_dyn, mat_dyn_2)],
            lights_put: vec![(light_id, light_2)],
            assets_put: vec![(asset_dyn, b"NEW_DYN".to_vec())],
            ..SnapshotPatch::default()
        };
        let patched = base_snap.patch_incremental(patch).expect("incremental patch");

        assert_eq!(patched.root(), expected.root(), "root hash mismatch");
        assert_eq!(patched.descriptor(), expected.descriptor(), "descriptor mismatch");
        assert_eq!(patched.slabs().len(), expected.slabs().len());
        let desc = patched.descriptor();
        Validated::new(&desc, patched.slabs().map(Slab::bytes)).expect("patched validates");

        // Verify the unchanged static mesh's position slab pointer is literally shared with base_snap.
        let static_base_rec = base_snap.mesh(mesh_static).unwrap();
        let static_patched_rec = patched.mesh(mesh_static).unwrap();
        assert_eq!(static_base_rec.positions, static_patched_rec.positions);
        assert!(std::ptr::eq(
            base_snap.bytes(static_base_rec.positions).unwrap().as_ptr(),
            patched.bytes(static_patched_rec.positions).unwrap().as_ptr(),
        ));

        // Verify MeshDeformPatch + assets_put_prehashed produces bit-exact root hash
        // and shares topology/UV/material/flag slab pointers with the base snapshot.
        let mut deform_mesh = sample_mesh(11.0, mat_dyn);
        deform_mesh.normals = vec![[0.0, 1.0, 0.0]; 3];
        let prehashed_bytes = b"PREHASHED_ATTR".to_vec();
        let prehashed_h =
            wire::slab_hash(13, 1, 1, prehashed_bytes.len() as u64, &prehashed_bytes);
        full_deform.frame = 3;
        full_deform.meshes.insert(mesh_dyn, deform_mesh.clone());
        full_deform.assets.0.insert(asset_dyn, prehashed_bytes.clone());
        let expected_deform = full_deform.build().expect("expected deform build");
        let p_bytes: Vec<u8> = deform_mesh
            .positions
            .iter()
            .flatten()
            .flat_map(|&v| (if v == 0.0 { 0.0f32 } else { v }).to_le_bytes())
            .collect();
        let pos_h = wire::slab_hash(13, 7, 12, deform_mesh.positions.len() as u64, &p_bytes);
        let deform_patch = SnapshotPatch {
            frame: Some(3),
            meshes_deform_put: vec![MeshDeformPatch {
                id: mesh_dyn,
                positions: deform_mesh.positions,
                positions_hash: Some(pos_h),
                normals: deform_mesh.normals,
                corner_normals: false,
                attrs: None,
            }],
            assets_put_prehashed: vec![(asset_dyn, prehashed_h, prehashed_bytes)],
            ..SnapshotPatch::default()
        };
        let patched_deform = base_snap
            .patch_incremental(deform_patch)
            .expect("deform incremental patch");
        assert_eq!(patched_deform.root(), expected_deform.root());
        let base_dyn_rec = base_snap.mesh(mesh_dyn).unwrap();
        let next_dyn_rec = patched_deform.mesh(mesh_dyn).unwrap();
        assert_eq!(base_dyn_rec.indices, next_dyn_rec.indices);
        assert!(std::ptr::eq(
            base_snap.bytes(base_dyn_rec.indices).unwrap().as_ptr(),
            patched_deform.bytes(next_dyn_rec.indices).unwrap().as_ptr(),
        ));
    }


}
