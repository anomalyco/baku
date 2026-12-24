//! Validate by role, following only the edges in the v1 schema. In particular
//! two references to a shared array may impose *different* topology bounds.
use crate::{
    wire::{self, Codec, Entry},
    *,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Blocks<'a> = BTreeMap<H, (Entry, &'a [u8])>;

/// Borrowed view: no payload allocation and no self-referential pointers.
pub struct Validated<'a> {
    revision: u64,
    root: H,
    blocks: Blocks<'a>,
}
impl<'a> Validated<'a> {
    /// Payloads are in descriptor order. The returned view borrows their
    /// immutable backing; callers cannot replace validated bytes underneath it.
    pub fn new(
        descriptor: &[u8],
        payloads: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<Self, Error> {
        let (revision, root, entries) = wire::parse(descriptor)?;
        let mut iter = payloads.into_iter();
        let mut blocks = Blocks::new();
        let mut large = Vec::new();
        for e in entries {
            let b = iter.next().ok_or(Error::Reference)?;
            require(e.byte_len == b.len() as u64, "payload length")?;
            if b.len() >= crate::PARALLEL_BYTES {
                large.push((e, b, false));
            } else if wire::slab_hash(e.kind, e.format, e.stride, e.count, b) != e.hash {
                return Err(Error::Digest);
            }
            blocks.insert(e.hash, (e, b));
        }
        require(iter.next().is_none(), "extra payload")?;
        let count = large.len();
        crate::parallel(&mut large, count, |(e, b, ok)| {
            *ok = wire::slab_hash(e.kind, e.format, e.stride, e.count, b) == e.hash;
        });
        if large.iter().any(|job| !job.2) {
            return Err(Error::Digest);
        }
        let live = check(root, &blocks, None, None, None)?;
        require(live.len() == blocks.len(), "orphan slab")?;
        Ok(Self {
            revision,
            root,
            blocks,
        })
    }
    pub fn root(&self) -> H {
        self.root
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn bytes(&self, hash: H) -> Option<&'a [u8]> {
        self.blocks.get(&hash).map(|x| x.1)
    }
}

pub(crate) fn reachable<'a>(
    root: H,
    slabs: impl Iterator<Item = (Entry, &'a [u8])>,
) -> Result<HashSet<H>, Error> {
    let blocks = slabs.map(|(e, b)| (e.hash, (e, b))).collect();
    check(root, &blocks, None, None, None)
}

#[derive(Default)]
pub(crate) struct TrustedMeshTopo {
    pub indices_min_verts: HashMap<H, u32>,
    pub materials_min_slots: HashMap<H, usize>,
    pub tri_flags: HashSet<H>,
}

pub(crate) fn reachable_incremental<'a>(
    root: H,
    slabs: impl Iterator<Item = (Entry, &'a [u8])>,
    trusted_slabs: &im::OrdMap<H, std::sync::Arc<crate::Slab>>,
    trusted_meshes: &HashSet<H>,
    trusted_topo: &TrustedMeshTopo,
) -> Result<HashSet<H>, Error> {
    let blocks = slabs.map(|(e, b)| (e.hash, (e, b))).collect();
    check(
        root,
        &blocks,
        Some(trusted_slabs),
        Some(trusted_meshes),
        Some(trusted_topo),
    )
}

// Called only on validated u32 and u32x3 streams. Empty streams are
// permitted even for an empty vertex or material table.
fn in_bounds(bytes: &[u8], limit: usize) -> bool {
    bytes.is_empty()
        || (bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .fold(0, u32::max) as usize)
            < limit
}

struct Walk<'b, 'a> {
    blocks: &'b Blocks<'a>,
    trusted_slabs: Option<&'b im::OrdMap<H, std::sync::Arc<crate::Slab>>>,
    trusted_meshes: Option<&'b HashSet<H>>,
    trusted_topo: Option<&'b TrustedMeshTopo>,
    live: HashSet<H>,
    // Bound work amplification when tiny records alias a large table.
    budget: u64,
    materials: Directory,
    assets: HashSet<H>,
    meshes: HashMap<Id, usize>,
}

impl<'a> Walk<'_, 'a> {
    fn block(&mut self, h: H, kind: u16) -> Result<&'a [u8], Error> {
        let &(e, b) = self.blocks.get(&h).ok_or(Error::Reference)?;
        if e.kind != kind {
            return Err(Error::Reference);
        }
        if self.live.insert(h) {
            // Charge each distinct slab once; shared references must not
            // exhaust a work budget on a valid scene.
            self.budget = self.budget.checked_sub(e.byte_len).ok_or(Error::Size)?;
            let already_trusted = self
                .trusted_slabs
                .is_some_and(|trusted| trusted.contains_key(&h));
            if !already_trusted {
                match kind {
                    13 if matches!(e.format, 5..=8 | 10) => {
                        // Entry::check guarantees a multiple of four bytes.
                        // A reduction (rather than a branch per word) vectorizes.
                        let invalid = if b.len() >= crate::PARALLEL_BYTES {
                            use rayon::prelude::*;
                            let workers =
                                std::thread::available_parallelism().map_or(1, usize::from);
                            let words = b.len() / 4;
                            let chunk = words.div_ceil(workers.saturating_mul(4).max(1)).max(1);
                            b.as_chunks::<4>().0.par_chunks(chunk).any(|part| {
                                part.iter().fold(false, |bad, &word| {
                                    let bits = u32::from_le_bytes(word);
                                    bad | !f32::from_bits(bits).is_finite() | (bits == 0x8000_0000)
                                })
                            })
                        } else {
                            b.as_chunks::<4>().0.iter().fold(false, |bad, &word| {
                                let bits = u32::from_le_bytes(word);
                                bad | !f32::from_bits(bits).is_finite() | (bits == 0x8000_0000)
                            })
                        };
                        require(!invalid, "noncanonical float")?;
                    }
                    14 => shader::validate_strings(b)?,
                    _ => {}
                }
            }
        }
        Ok(b)
    }
    fn raw(&mut self, h: H, format: u16, count: Option<u64>) -> Result<&'a [u8], Error> {
        let b = self.block(h, 13)?;
        let e = self.blocks[&h].0;
        require(
            e.format == format && count.is_none_or(|n| n == e.count),
            "stream format/count",
        )?;
        Ok(b)
    }
    fn directory(&mut self, h: H) -> Result<Directory, Error> {
        let b = self.block(h, 2)?;
        directory(b)
    }
    fn name(&mut self, h: H) -> Result<(), Error> {
        let mut b = self.block(h, 14)?;
        require(u32::read(&mut b)? == 1, "single string")
    }
    fn graph(&mut self, h: H) -> Result<(), Error> {
        let b = self.block(h, 6)?;
        let mut c = b;
        H::read(&mut c)?;
        let strings = self.block(H::read(&mut c)?, 14)?;
        for resource in shader::validate(b, strings)? {
            match resource {
                shader::Resource::Image(h) => {
                    require(self.assets.contains(&h), "unindexed shader asset")?
                }
                shader::Resource::Ramp(h) => {
                    self.raw(h, 8, Some(257))?;
                }
            }
        }
        Ok(())
    }
    fn slots(&mut self, h: H) -> Result<usize, Error> {
        let mut c = self.raw(h, 1, None)?;
        let count = c.len() / 16;
        while !c.is_empty() {
            require(
                self.materials.contains_key(&Id::read(&mut c)?),
                "material slot",
            )?;
        }
        Ok(count)
    }
    fn attrs(&mut self, h: H, mesh: Option<(u64, u64)>) -> Result<(), Error> {
        if h == NULL {
            return Ok(());
        }
        let mut c = self.block(h, 5)?;
        let mut prev = NULL;
        while !c.is_empty() {
            let a = Attribute::read(&mut c)?;
            require(
                a.name > prev && a.flags == 0 && a.semantic <= 10,
                "attribute order/flags/semantic",
            )?;
            self.name(a.name)?;
            prev = a.name;
            let n = match (a.domain, mesh) {
                (1, Some((v, _))) => v,
                (4, Some((_, t))) => 3 * t,
                (5, Some((_, t))) => t,
                (9, None) => 1,
                _ => return Err(Error::Invalid("attribute domain")),
            };
            require(a.count == n, "attribute count")?;
            self.raw(a.data, a.format, Some(n))?;
        }
        Ok(())
    }
    fn motion(&mut self, h: H, vertices: Option<u64>) -> Result<(), Error> {
        if h == NULL {
            return Ok(());
        }
        let m = Motion::decode(self.block(h, 12)?)?;
        let n = u64::from(m.n);
        require(n > 0 && m.open <= 0. && m.close >= 0., "motion interval")?;
        let mut times = self.raw(m.times, 5, Some(n))?;
        let mut prev = None;
        let mut center = false;
        while !times.is_empty() {
            let t = f32::read(&mut times)?;
            require(
                t >= m.open && t <= m.close && prev.is_none_or(|p| p < t),
                "motion sample order",
            )?;
            center |= t == 0.;
            prev = Some(t);
        }
        require(center, "motion center")?;
        match (m.mode, vertices) {
            (1, None) => {
                let mut values = self.raw(m.values, 10, Some(n))?;
                let mut previous = None;
                while !values.is_empty() {
                    let next = Affine::read(&mut values)?;
                    affine(&next)?;
                    if let Some(start) = previous {
                        interpolation(&start, &next)?;
                    }
                    previous = Some(next);
                }
            }
            (2, Some(v)) => {
                let mut values = self.raw(m.values, 1, Some(n * 32))?;
                while !values.is_empty() {
                    self.raw(H::read(&mut values)?, 7, Some(v))?;
                }
            }
            _ => return Err(Error::Invalid("motion mode")),
        }
        Ok(())
    }
    fn mesh(&mut self, h: H) -> Result<usize, Error> {
        let m = MeshRecord::decode(self.block(h, 4)?)?;
        let trusted = self
            .trusted_meshes
            .is_some_and(|trusted| trusted.contains(&h));
        require(
            m.subtype == 1 && m.flags <= 1 && m.author_topology == NULL,
            "mesh subtype/features",
        )?;
        let (v, t) = (u64::from(m.vertices), u64::from(m.triangles));
        if 3 * t > i32::MAX as u64 || v > i32::MAX as u64 {
            return Err(Error::Size);
        }
        self.raw(m.positions, 7, Some(v))?;
        let indices = self.raw(m.indices, 9, Some(t))?;
        let indices_trusted = trusted
            || self.trusted_topo.is_some_and(|tt| {
                tt.indices_min_verts
                    .get(&m.indices)
                    .is_some_and(|&min_v| min_v <= m.vertices)
            });
        if !indices_trusted {
            require(in_bounds(indices, m.vertices as usize), "vertex index")?;
        }
        if m.normals != NULL {
            self.raw(m.normals, 7, Some(if m.flags == 1 { 3 * t } else { v }))?;
        } else {
            require(m.flags == 0, "missing corner normals")?;
        }
        if m.uv != NULL {
            self.raw(m.uv, 6, Some(t * 3))?;
        }
        let slots = self.slots(m.slots)?;
        let materials = self.raw(m.tri_material, 3, Some(t))?;
        let tri_flags = self.raw(m.tri_flags, 1, Some(t))?;
        let mats_trusted = trusted
            || self.trusted_topo.is_some_and(|tt| {
                tt.materials_min_slots
                    .get(&m.tri_material)
                    .is_some_and(|&min_s| min_s <= slots)
            });
        if !mats_trusted {
            require(in_bounds(materials, slots), "material index")?;
        }
        let flags_trusted = trusted
            || self
                .trusted_topo
                .is_some_and(|tt| tt.tri_flags.contains(&m.tri_flags));
        if !flags_trusted {
            require(
                tri_flags.iter().copied().max().unwrap_or(0) < 16,
                "triangle flags",
            )?;
        }
        self.attrs(m.attrs, Some((v, t)))?;
        self.motion(m.deform, Some(v))?;
        Ok(slots)
    }
    fn entities(&mut self, h: H) -> Result<BTreeMap<Id, Id>, Error> {
        let pages = PageDirectory::decode(self.block(h, 17)?)?;
        let mut parents = BTreeMap::new();
        for (key, h) in pages.into_iter().enumerate() {
            if h == NULL {
                continue;
            }
            let page = self.directory(h)?;
            require(!page.is_empty(), "empty page")?;
            for (id, hash) in page {
                let e = Entity::decode(self.block(hash, 3)?)?;
                let trusted = self
                    .trusted_slabs
                    .is_some_and(|t| t.contains_key(&hash));
                if !trusted {
                    require(id == e.id && usize::from(id[0]) == key, "entity key")?;
                    entity_fields(&e)?;
                }
                if e.geometry != [0; 16] {
                    let slots = *self.meshes.get(&e.geometry).ok_or(Error::Reference)?;
                    if e.override_slots != NULL {
                        require(self.slots(e.override_slots)? == slots, "override count")?;
                    }
                } else {
                    require(e.override_slots == NULL, "override without geometry")?;
                }
                if e.name != NULL {
                    self.name(e.name)?;
                }
                self.motion(e.motion, None)?;
                self.attrs(e.attrs, None)?;
                parents.insert(id, e.parent);
            }
        }
        // 0 = unvisited, 1 = visiting, 2 = done.
        let mut colors = HashMap::<Id, u8>::new();
        for (&id, &parent) in &parents {
            if parent == [0; 16] || colors.get(&id) == Some(&2) {
                continue;
            }
            let mut chain = Vec::new();
            let mut current = id;
            loop {
                match colors.get(&current).copied().unwrap_or(0) {
                    2 => break,
                    1 => return Err(Error::Depth),
                    _ => {}
                }
                colors.insert(current, 1);
                chain.push(current);
                current = *parents.get(&current).ok_or(Error::Reference)?;
                if current == [0; 16] {
                    break;
                }
            }
            for node in chain {
                colors.insert(node, 2);
            }
        }
        Ok(parents)
    }
    fn settings(&mut self, root: &Root, parents: &BTreeMap<Id, Id>) -> Result<(), Error> {
        let cameras = self.directory(root.cameras)?;
        for &h in cameras.values() {
            let c = Camera::decode(self.block(h, 7)?)?;
            require(
                parents.contains_key(&c.entity)
                    && (1..=2).contains(&c.projection)
                    && c.fit <= 2
                    && c.lens_mm > 0.
                    && c.sensor_x_mm > 0.
                    && c.sensor_y_mm > 0.
                    && c.ortho_scale > 0.
                    && c.near > 0.
                    && c.far > c.near
                    && c.focus_m >= 0.
                    && c.fstop >= 0.
                    && c.aperture_ratio > 0.
                    && c.blades <= i32::MAX as u32
                    && c.options == NULL,
                "camera",
            )?;
        }
        for &h in self.directory(root.lights)?.values() {
            let l = Light::decode(self.block(h, 8)?)?;
            require(
                parents.contains_key(&l.entity)
                    && (1..=4).contains(&l.kind)
                    // Alternate emitter shape: disk/ellipse (area), soft falloff (point/spot).
                    && (l.flags == 0 || (l.flags == 1 && l.kind != 2))
                    && l.energy >= 0.
                    && l.size_x >= 0.
                    && l.size_y >= 0.
                    && l.radius >= 0.
                    && (0.0..=std::f32::consts::PI).contains(&l.spot_angle)
                    && (0.0..=1.).contains(&l.blend)
                    && (0.0..=std::f32::consts::PI).contains(&l.sun_angle)
                    && l.options == NULL,
                "light",
            )?;
            if l.shader != NULL {
                self.graph(l.shader)?;
            }
        }
        let w = World::decode(self.block(root.world, 9)?)?;
        affine(&w.rotation)?;
        require(
            w.strength >= 0. && w.visibility < 64 && w.options == NULL,
            "world",
        )?;
        if w.shader != NULL {
            self.graph(w.shader)?;
        }
        if w.environment != NULL {
            require(self.assets.contains(&w.environment), "environment")?;
        }
        let s = RenderSettings::decode(self.block(root.render, 10)?)?;
        let [x, y, right, top] = s.border;
        require(
            s.width
                .checked_mul(s.height)
                .is_some_and(|n| n > 0 && n <= i32::MAX as u32)
                && s.aspect.iter().all(|&x| x > 0.)
                && x >= 0.
                && y >= 0.
                && right <= 1.
                && top <= 1.
                && x < right
                && y < top
                && s.shutter[0] <= s.shutter[1]
                && s.samples > 0
                && s.samples <= i32::MAX as u32
                && (s.camera == [0; 16] || cameras.contains_key(&s.camera))
                && s.options == NULL,
            "render",
        )?;
        let c = ColorConfig::decode(self.block(root.color, 16)?)?;
        for h in [c.linear_space, c.display, c.view] {
            self.name(h)?;
        }
        if c.look != NULL {
            self.name(c.look)?;
        }
        require(c.gamma > 0., "gamma")?;
        let mut p = self.block(root.provenance, 15)?;
        require(
            u32::read(&mut p)? as usize == p.len() && std::str::from_utf8(p).is_ok(),
            "provenance",
        )
    }
}

fn directory(mut c: &[u8]) -> Result<Directory, Error> {
    if c.len() / 48 > wire::MAX_ENTRIES {
        return Err(Error::Size);
    }
    let mut prev = [0; 16];
    let mut d = Directory::new();
    while !c.is_empty() {
        let id = Id::read(&mut c)?;
        require(id > prev, "directory order/null ID")?;
        prev = id;
        d.insert(id, H::read(&mut c)?);
    }
    Ok(d)
}

fn determinant(rows: [&Affine; 3]) -> f64 {
    let [a, b, c, ..] = rows[0].map(f64::from);
    let [_, _, _, _, d, e, f, ..] = rows[1].map(f64::from);
    let [.., g, h, i, _] = rows[2].map(f64::from);
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn affine(m: &Affine) -> Result<(), Error> {
    require(
        m.iter().all(|x| x.is_finite()) && determinant([m; 3]) != 0.,
        "singular/nonfinite transform",
    )
}

/// The determinant along a linearly interpolated affine is a cubic in t.
/// By multilinearity, the two mixed-row sums are its interior Bernstein
/// coefficients (times three). Accept only segments certified nonsingular
/// throughout, not merely at the samples. Subdivide uncertain motion upstream.
fn interpolation(a: &Affine, b: &Affine) -> Result<(), Error> {
    let start = determinant([a; 3]);
    let end = determinant([b; 3]);
    let first = determinant([b, a, a]) + determinant([a, b, a]) + determinant([a, a, b]);
    let second = determinant([a, b, b]) + determinant([b, a, b]) + determinant([b, b, a]);
    let sign = start.signum();
    require(
        end * sign > 0. && first * sign >= 0. && second * sign >= 0.,
        "uncertified motion interpolation",
    )
}

pub(crate) fn entity_fields(e: &Entity) -> Result<(), Error> {
    require(
        e.id != [0; 16] && e.visibility < 64 && e.flags < 4,
        "entity ID/flags",
    )?;
    affine(&e.transform)
}

fn check(
    root: H,
    blocks: &Blocks<'_>,
    trusted_slabs: Option<&im::OrdMap<H, std::sync::Arc<crate::Slab>>>,
    trusted_meshes: Option<&HashSet<H>>,
    trusted_topo: Option<&TrustedMeshTopo>,
) -> Result<HashSet<H>, Error> {
    if blocks.len() > wire::MAX_ENTRIES {
        return Err(Error::Size);
    }
    let mut total = 0u64;
    for (e, _) in blocks.values() {
        total = total
            .checked_add(e.byte_len)
            .filter(|&n| n <= wire::MAX_BYTES)
            .ok_or(Error::Size)?;
    }
    let mut v = Walk {
        blocks,
        trusted_slabs,
        trusted_meshes,
        trusted_topo,
        live: HashSet::with_capacity(blocks.len()),
        budget: total * 64,
        materials: Directory::new(),
        assets: HashSet::new(),
        meshes: HashMap::new(),
    };
    let root = Root::decode(v.block(root, 1)?)?;
    require(
        root.document_id != [0; 16]
            && root.scene_id != [0; 16]
            && root.fps_num > 0
            && root.fps_den > 0
            && (0.0..1.).contains(&root.subframe)
            && root.required == 0,
        "root",
    )?;
    for h in directory(v.block(root.assets, 11)?)?.into_values() {
        v.raw(h, 1, None)?;
        v.assets.insert(h);
    }
    v.materials = v.directory(root.materials)?;
    for h in v.materials.values().copied().collect::<BTreeSet<_>>() {
        v.graph(h)?;
    }
    for (id, h) in v.directory(root.geometry)? {
        let slots = v.mesh(h)?;
        v.meshes.insert(id, slots);
    }
    let parents = v.entities(root.pages)?;
    v.settings(&root, &parents)?;
    Ok(v.live)
}
