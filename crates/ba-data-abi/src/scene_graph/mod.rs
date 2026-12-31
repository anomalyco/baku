//! BSG1 evaluated scene snapshots. Pure data types and thin RPC client over the
//! pure-Blood `ba_scene_graph` implementation in `blood/ba-scene-graph`.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::hook;
use crate::wire::{R, W};

pub mod lease;
mod store;
pub use store::*;
pub mod shader;
pub use shader::MaterialGraph;
pub mod wire {
    use std::sync::LazyLock;

    use super::{decode_err, write_entry, Error, H};
    use crate::hook;
    use crate::wire::{R, W};

    pub const HEADER: usize = 128;
    pub const ENTRY: usize = 64;
    pub const RAW_STRIDES: [u32; 10] = [1, 2, 4, 4, 4, 8, 12, 16, 12, 48];

    pub static SCHEMA: LazyLock<H> = LazyLock::new(|| {
        let (rc, out) = hook::call(super::OP_BSG_SCHEMA, &[], &[], &[]);
        if rc != 0 {
            panic!("BSG1 schema query failed: {}", decode_err(rc, &out));
        }
        out.get(0..32)
            .and_then(|s| <[u8; 32]>::try_from(s).ok())
            .unwrap_or_else(|| panic!("BSG1 schema response too short"))
    });

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Entry {
        pub hash: H,
        pub kind: u16,
        pub format: u16,
        pub stride: u32,
        pub count: u64,
        pub byte_len: u64,
    }

    impl Entry {
        #[allow(dead_code)]
        pub(crate) fn check(&self) -> Result<(), Error> {
            let mut w = W::with_cap(64);
            write_entry(&mut w, self);
            let (rc, out) = hook::call(super::OP_BSG_ENTRY_CHECK, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(())
        }
    }

    pub fn slab_hash(kind: u16, format: u16, stride: u32, count: u64, bytes: &[u8]) -> H {
        let mut input = [0u8; 16];
        input[0..2].copy_from_slice(&kind.to_le_bytes());
        input[2..4].copy_from_slice(&format.to_le_bytes());
        input[4..8].copy_from_slice(&stride.to_le_bytes());
        input[8..16].copy_from_slice(&count.to_le_bytes());
        let (rc, out) = hook::call(super::OP_BSG_SLAB_HASH, &input, bytes, &[]);
        if rc != 0 {
            panic!("BSG1 slab_hash failed: {}", decode_err(rc, &out));
        }
        out.get(0..32)
            .and_then(|s| <[u8; 32]>::try_from(s).ok())
            .unwrap_or_else(|| panic!("BSG1 slab_hash response too short"))
    }

    pub fn slab_hasher(
        kind: u16,
        format: u16,
        stride: u32,
        count: u64,
        len: u64,
    ) -> blake3::Hasher {
        let mut input = [0u8; 24];
        input[0..2].copy_from_slice(&kind.to_le_bytes());
        input[2..4].copy_from_slice(&format.to_le_bytes());
        input[4..8].copy_from_slice(&stride.to_le_bytes());
        input[8..16].copy_from_slice(&count.to_le_bytes());
        input[16..24].copy_from_slice(&len.to_le_bytes());
        let (rc, out) = hook::call(super::OP_BSG_SLAB_PREFIX, &input, &[], &[]);
        if rc != 0 {
            panic!("BSG1 slab_hasher failed: {}", decode_err(rc, &out));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&out);
        hasher
    }

    pub fn parse(bytes: &[u8]) -> Result<(u64, H, Vec<Entry>), Error> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = hook::call(super::OP_BSG_PARSE_DESCRIPTOR, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let revision = r.u64().map_err(Error::Invalid)?;
        let root = r.b32().map_err(Error::Invalid)?;
        let n = r.count(56).map_err(Error::Invalid)?;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let hash = r.b32().map_err(Error::Invalid)?;
            let kind = r.u16().map_err(Error::Invalid)?;
            let format = r.u16().map_err(Error::Invalid)?;
            let stride = r.u32().map_err(Error::Invalid)?;
            let count = r.u64().map_err(Error::Invalid)?;
            let byte_len = r.u64().map_err(Error::Invalid)?;
            entries.push(Entry {
                hash,
                kind,
                format,
                stride,
                count,
                byte_len,
            });
        }
        Ok((revision, root, entries))
    }
}

pub type H = [u8; 32];
pub type Id = [u8; 16];
pub const NULL: H = [0; 32];

pub(crate) const OP_BSG_SCHEMA: u32 = 0x0400;
pub(crate) const OP_BSG_SLAB_HASH: u32 = 0x0401;
pub(crate) const OP_BSG_SLAB_PREFIX: u32 = 0x0402;
pub(crate) const OP_BSG_DESCRIPTOR: u32 = 0x0403;
pub(crate) const OP_BSG_PARSE_DESCRIPTOR: u32 = 0x0404;
#[allow(dead_code)]
pub(crate) const OP_BSG_ENTRY_CHECK: u32 = 0x0405;
pub(crate) const OP_BSG_READ_PAYLOADS: u32 = 0x0406;
pub(crate) const OP_BSG_VALIDATE_DESCRIPTOR: u32 = 0x0407;
pub(crate) const OP_BSG_QUERY: u32 = 0x0408;
pub(crate) const OP_BSG_PATCH_INCREMENTAL: u32 = 0x0409;
pub(crate) const OP_BSG_BUILD_SCENE: u32 = 0x040A;
pub(crate) const OP_BSG_RESOURCE: u32 = 0x040B;
pub(crate) const OP_BSG_ASSET_INTERN: u32 = 0x040C;
pub(crate) const OP_BSG_SHADER_REGISTRY: u32 = 0x040D;
pub(crate) const OP_BSG_SHADER_VALIDATE: u32 = 0x040E;
pub(crate) const OP_BSG_SHADER_VALIDATE_STRINGS: u32 = 0x040F;
pub(crate) const OP_BSG_GRAPH_ENCODE: u32 = 0x0410;
pub(crate) const OP_BSG_GRAPH_DECODE: u32 = 0x0411;
pub(crate) const OP_BSG_GRAPH_PRINCIPLED: u32 = 0x0412;
pub(crate) const OP_BSG_PROBE: u32 = 0x0413;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("BSG1: {0}")]
    Invalid(String),
    #[error("BSG1 size or resource limit")]
    Size,
    #[error("BSG1 digest mismatch")]
    Digest,
    #[error("BSG1 missing or mistyped slab")]
    Reference,
    #[error("BSG1 cyclic or too deep")]
    Depth,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub(crate) fn decode_err(rc: i32, out: &[u8]) -> Error {
    if rc == 1 && !out.is_empty() {
        let tag = out[0];
        let msg = String::from_utf8_lossy(&out[1..]).into_owned();
        match tag {
            0 => Error::Invalid(msg),
            1 => Error::Size,
            2 => Error::Digest,
            3 => Error::Reference,
            4 => Error::Depth,
            5 => Error::Io(std::io::Error::other(msg)),
            _ => Error::Invalid(msg),
        }
    } else {
        Error::Invalid(String::from_utf8_lossy(out).into_owned())
    }
}

fn require(test: bool, why: &str) -> Result<(), Error> {
    if test {
        Ok(())
    } else {
        Err(Error::Invalid(why.to_owned()))
    }
}

// ---------------- record types ----------------

pub type Affine = [f32; 12];
pub const IDENTITY: Affine = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
pub const IDENTITY_AFFINE: Affine = IDENTITY;
pub type Directory = BTreeMap<Id, H>;
pub type PageDirectory = [H; 256];

#[derive(Clone, Debug, PartialEq)]
pub struct Root {
    pub document_id: Id,
    pub scene_id: Id,
    pub frame: i32,
    pub subframe: f32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub required: u64,
    pub pages: H,
    pub geometry: H,
    pub materials: H,
    pub cameras: H,
    pub lights: H,
    pub world: H,
    pub render: H,
    pub color: H,
    pub assets: H,
    pub provenance: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshRecord {
    pub subtype: u32,
    pub flags: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub positions: H,
    pub indices: H,
    pub normals: H,
    pub uv: H,
    pub tri_material: H,
    pub tri_flags: H,
    pub attrs: H,
    pub slots: H,
    pub author_topology: H,
    pub deform: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    pub name: H,
    pub domain: u16,
    pub format: u16,
    pub semantic: u16,
    pub flags: u16,
    pub count: u64,
    pub data: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entity {
    pub id: Id,
    pub parent: Id,
    pub geometry: Id,
    pub override_slots: H,
    pub visibility: u32,
    pub flags: u32,
    pub transform: Affine,
    pub motion: H,
    pub attrs: H,
    pub name: H,
}

impl Entity {
    pub const AUTHORED_HIDDEN: u32 = 1;

    pub fn new(id: Id) -> Self {
        Self {
            id,
            parent: [0; 16],
            geometry: [0; 16],
            override_slots: NULL,
            visibility: 63,
            flags: 0,
            transform: IDENTITY,
            motion: NULL,
            attrs: NULL,
            name: NULL,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Motion {
    pub n: u32,
    pub mode: u32,
    pub open: f32,
    pub close: f32,
    pub times: H,
    pub values: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub entity: Id,
    pub projection: u32,
    pub fit: u32,
    pub lens_mm: f32,
    pub sensor_x_mm: f32,
    pub sensor_y_mm: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub ortho_scale: f32,
    pub near: f32,
    pub far: f32,
    pub focus_m: f32,
    pub fstop: f32,
    pub aperture_ratio: f32,
    pub blade_rotation: f32,
    pub blades: u32,
    pub options: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub entity: Id,
    pub kind: u32,
    pub flags: u32,
    pub rgb: [f32; 3],
    pub energy: f32,
    pub size_x: f32,
    pub size_y: f32,
    pub radius: f32,
    pub spot_angle: f32,
    pub blend: f32,
    pub sun_angle: f32,
    pub shader: H,
    pub options: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub shader: H,
    pub environment: H,
    pub rotation: Affine,
    pub strength: f32,
    pub visibility: u32,
    pub options: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderSettings {
    pub width: u32,
    pub height: u32,
    pub aspect: [f32; 2],
    pub border: [f32; 4],
    pub shutter: [f32; 2],
    pub samples: u32,
    pub seed: u32,
    pub camera: Id,
    pub options: H,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorConfig {
    pub ocio_digest: H,
    pub linear_space: H,
    pub display: H,
    pub view: H,
    pub look: H,
    pub exposure: f32,
    pub gamma: f32,
}

#[derive(Default, Clone, Debug)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub corner_normals: bool,
    pub uv: Vec<[f32; 2]>,
    pub tri_material: Vec<u32>,
    pub tri_flags: Vec<u8>,
    pub attrs: Vec<Attribute>,
    pub slots: Vec<Id>,
    pub author_topology: H,
    pub deform: H,
}

// ---------------- slab payload and resources ----------------

pub type SharedSlabBacking = Arc<dyn AsRef<[u8]> + Send + Sync>;

#[derive(Debug)]
pub struct Slab {
    pub entry: wire::Entry,
    pub(crate) bytes: Payload,
}

pub(crate) enum Payload {
    Bytes(Vec<u8>),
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
        matches!(self, Self::Bytes(_))
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Bytes(b) => b,
            Self::Shared {
                backing,
                offset,
                len,
            } => &backing.as_ref().as_ref()[*offset..*offset + *len],
        }
    }
}

impl Slab {
    pub fn bytes(&self) -> &[u8] {
        self.bytes.bytes()
    }

    pub fn is_heap(&self) -> bool {
        self.bytes.is_heap()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Resources {
    pub(crate) slabs: BTreeMap<H, Arc<Slab>>,
    pub(crate) prior: Option<BTreeMap<H, Arc<Slab>>>,
}

impl Resources {
    pub fn reusing(source: &Snapshot) -> Self {
        Self {
            slabs: BTreeMap::new(),
            prior: Some(source.slabs.clone()),
        }
    }

    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.slabs.get(&hash).map(|s| s.bytes())
    }

    pub fn extend_from(&mut self, other: Resources) {
        for (h, slab) in other.slabs {
            self.slabs.entry(h).or_insert(slab);
        }
    }

    pub fn share(&mut self, source: &Snapshot, hash: H) -> Result<(), Error> {
        let slab = source.slabs.get(&hash).ok_or(Error::Reference)?;
        self.slabs
            .entry(hash)
            .or_insert_with(|| Arc::clone(slab));
        Ok(())
    }

    pub fn adopt_backing(&mut self, source: &Snapshot) {
        let keys: Vec<H> = self
            .slabs
            .iter()
            .filter(|(h, slab)| {
                slab.is_heap() && source.slabs.get(*h).is_some_and(|s| !s.is_heap())
            })
            .map(|(h, _)| *h)
            .collect();
        for h in keys {
            if let Some(replacement) = source.slabs.get(&h) {
                self.slabs.insert(h, Arc::clone(replacement));
            }
        }
    }

    fn intern_slab(&mut self, entry: wire::Entry, bytes: Vec<u8>) {
        let hash = entry.hash;
        if self.slabs.contains_key(&hash) {
            return;
        }
        if let Some(prior) = &self.prior
            && let Some(existing) = prior.get(&hash)
        {
            self.slabs.insert(hash, Arc::clone(existing));
            return;
        }
        self.slabs.insert(
            hash,
            Arc::new(Slab {
                entry,
                bytes: Payload::Bytes(bytes),
            }),
        );
    }

    pub fn raw(&mut self, format: u16, bytes: Vec<u8>) -> Result<H, Error> {
        let mut w = W::new();
        w.u8(0);
        w.u16(format);
        let (rc, out) = hook::call(OP_BSG_RESOURCE, &w.buf, &bytes, &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let hash = r.b32().map_err(Error::Invalid)?;
        let entry = read_entry(&mut r).map_err(Error::Invalid)?;
        if entry.hash != hash {
            return Err(Error::Invalid("resource hash mismatch".to_owned()));
        }
        self.intern_slab(entry, bytes);
        Ok(hash)
    }

    fn parse_resource_result(&mut self, out: &[u8]) -> Result<H, Error> {
        let mut r = R::new(out);
        let hash = r.b32().map_err(Error::Invalid)?;
        let n = r.count(64).map_err(Error::Invalid)?;
        for _ in 0..n {
            let entry = read_entry(&mut r).map_err(Error::Invalid)?;
            let bytes = r.bytes().map_err(Error::Invalid)?;
            if bytes.len() as u64 != entry.byte_len {
                return Err(Error::Invalid("payload length".to_owned()));
            }
            self.intern_slab(entry, bytes);
        }
        Ok(hash)
    }

    fn call_resource(&mut self, input: &[u8]) -> Result<H, Error> {
        let (rc, out) = hook::call(OP_BSG_RESOURCE, input, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        self.parse_resource_result(&out)
    }

    pub fn string(&mut self, s: &str) -> Result<H, Error> {
        let mut w = W::new();
        w.u8(1);
        w.str(s);
        self.call_resource(&w.buf)
    }

    pub fn motion(&mut self, m: &Motion) -> Result<H, Error> {
        let mut w = W::new();
        w.u8(2);
        write_motion(&mut w, m);
        self.call_resource(&w.buf)
    }

    pub fn attributes(&mut self, attrs: &mut [Attribute]) -> Result<H, Error> {
        attrs.sort_by_key(|a| a.name);
        let mut w = W::new();
        w.u8(3);
        w.u64(attrs.len() as u64);
        for a in attrs.iter() {
            write_attribute(&mut w, a);
        }
        self.call_resource(&w.buf)
    }

    pub fn material(&mut self, m: &MaterialGraph) -> Result<H, Error> {
        let mut w = W::new();
        w.u8(4);
        shader::write_graph(&mut w, m);
        self.call_resource(&w.buf)
    }
}

// ---------------- asset index ----------------

#[derive(Default, Clone, Debug)]
pub struct AssetIndex(pub BTreeMap<Id, Vec<u8>>);

impl AssetIndex {
    pub fn intern_encoded(&mut self, parts: Vec<std::borrow::Cow<'_, [u8]>>) -> Result<H, Error> {
        let mut w = W::new();
        w.u64(parts.len() as u64);
        for part in &parts {
            w.bytes(part.as_ref());
        }
        let (rc, out) = hook::call(OP_BSG_ASSET_INTERN, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let hash = r.b32().map_err(Error::Invalid)?;
        let id = r.b16().map_err(Error::Invalid)?;
        let joined = r.bytes().map_err(Error::Invalid)?;
        match self.0.get(&id) {
            Some(existing) => {
                if existing.as_slice() != joined.as_slice() {
                    return Err(Error::Digest);
                }
            }
            None => {
                self.0.insert(id, joined);
            }
        }
        Ok(hash)
    }
}

// ---------------- Rust-to-RPC wire helpers ----------------

pub(crate) fn write_entry(w: &mut W, e: &wire::Entry) {
    w.b32(e.hash);
    w.u16(e.kind);
    w.u16(e.format);
    w.u32(e.stride);
    w.u64(e.count);
    w.u64(e.byte_len);
}

pub(crate) fn read_entry(r: &mut R<'_>) -> Result<wire::Entry, String> {
    Ok(wire::Entry {
        hash: r.b32()?,
        kind: r.u16()?,
        format: r.u16()?,
        stride: r.u32()?,
        count: r.u64()?,
        byte_len: r.u64()?,
    })
}

pub(crate) fn write_entity(w: &mut W, e: &Entity) {
    w.b16(e.id);
    w.b16(e.parent);
    w.b16(e.geometry);
    w.b32(e.override_slots);
    w.u32(e.visibility);
    w.u32(e.flags);
    for x in e.transform {
        w.f32(x);
    }
    w.b32(e.motion);
    w.b32(e.attrs);
    w.b32(e.name);
}

pub(crate) fn read_entity(r: &mut R<'_>) -> Result<Entity, String> {
    Ok(Entity {
        id: r.b16()?,
        parent: r.b16()?,
        geometry: r.b16()?,
        override_slots: r.b32()?,
        visibility: r.u32()?,
        flags: r.u32()?,
        transform: read_affine(r)?,
        motion: r.b32()?,
        attrs: r.b32()?,
        name: r.b32()?,
    })
}

fn read_affine(r: &mut R<'_>) -> Result<Affine, String> {
    let mut out = [0f32; 12];
    for v in &mut out {
        *v = r.f32()?;
    }
    Ok(out)
}

#[allow(dead_code)]
fn write_attribute(w: &mut W, a: &Attribute) {
    w.b32(a.name);
    w.u16(a.domain);
    w.u16(a.format);
    w.u16(a.semantic);
    w.u16(a.flags);
    w.u64(a.count);
    w.b32(a.data);
}

#[allow(dead_code)]
fn read_attribute(r: &mut R<'_>) -> Result<Attribute, String> {
    Ok(Attribute {
        name: r.b32()?,
        domain: r.u16()?,
        format: r.u16()?,
        semantic: r.u16()?,
        flags: r.u16()?,
        count: r.u64()?,
        data: r.b32()?,
    })
}

fn write_motion(w: &mut W, m: &Motion) {
    w.u32(m.n);
    w.u32(m.mode);
    w.f32(m.open);
    w.f32(m.close);
    w.b32(m.times);
    w.b32(m.values);
}

fn write_camera(w: &mut W, c: &Camera) {
    w.b16(c.entity);
    w.u32(c.projection);
    w.u32(c.fit);
    w.f32(c.lens_mm);
    w.f32(c.sensor_x_mm);
    w.f32(c.sensor_y_mm);
    w.f32(c.shift_x);
    w.f32(c.shift_y);
    w.f32(c.ortho_scale);
    w.f32(c.near);
    w.f32(c.far);
    w.f32(c.focus_m);
    w.f32(c.fstop);
    w.f32(c.aperture_ratio);
    w.f32(c.blade_rotation);
    w.u32(c.blades);
    w.b32(c.options);
}

fn read_camera(r: &mut R<'_>) -> Result<Camera, String> {
    Ok(Camera {
        entity: r.b16()?,
        projection: r.u32()?,
        fit: r.u32()?,
        lens_mm: r.f32()?,
        sensor_x_mm: r.f32()?,
        sensor_y_mm: r.f32()?,
        shift_x: r.f32()?,
        shift_y: r.f32()?,
        ortho_scale: r.f32()?,
        near: r.f32()?,
        far: r.f32()?,
        focus_m: r.f32()?,
        fstop: r.f32()?,
        aperture_ratio: r.f32()?,
        blade_rotation: r.f32()?,
        blades: r.u32()?,
        options: r.b32()?,
    })
}

fn write_light(w: &mut W, l: &Light) {
    w.b16(l.entity);
    w.u32(l.kind);
    w.u32(l.flags);
    w.f32_3(l.rgb);
    w.f32(l.energy);
    w.f32(l.size_x);
    w.f32(l.size_y);
    w.f32(l.radius);
    w.f32(l.spot_angle);
    w.f32(l.blend);
    w.f32(l.sun_angle);
    w.b32(l.shader);
    w.b32(l.options);
}

fn read_light(r: &mut R<'_>) -> Result<Light, String> {
    Ok(Light {
        entity: r.b16()?,
        kind: r.u32()?,
        flags: r.u32()?,
        rgb: r.f32_3()?,
        energy: r.f32()?,
        size_x: r.f32()?,
        size_y: r.f32()?,
        radius: r.f32()?,
        spot_angle: r.f32()?,
        blend: r.f32()?,
        sun_angle: r.f32()?,
        shader: r.b32()?,
        options: r.b32()?,
    })
}

fn write_world(w: &mut W, v: &World) {
    w.b32(v.shader);
    w.b32(v.environment);
    for x in v.rotation {
        w.f32(x);
    }
    w.f32(v.strength);
    w.u32(v.visibility);
    w.b32(v.options);
}

fn read_world(r: &mut R<'_>) -> Result<World, String> {
    Ok(World {
        shader: r.b32()?,
        environment: r.b32()?,
        rotation: read_affine(r)?,
        strength: r.f32()?,
        visibility: r.u32()?,
        options: r.b32()?,
    })
}

fn write_render(w: &mut W, v: &RenderSettings) {
    w.u32(v.width);
    w.u32(v.height);
    w.f32_2(v.aspect);
    w.f32_4(v.border);
    w.f32_2(v.shutter);
    w.u32(v.samples);
    w.u32(v.seed);
    w.b16(v.camera);
    w.b32(v.options);
}

fn read_render(r: &mut R<'_>) -> Result<RenderSettings, String> {
    Ok(RenderSettings {
        width: r.u32()?,
        height: r.u32()?,
        aspect: r.f32_2()?,
        border: r.f32_4()?,
        shutter: r.f32_2()?,
        samples: r.u32()?,
        seed: r.u32()?,
        camera: r.b16()?,
        options: r.b32()?,
    })
}

fn write_color(w: &mut W, v: &ColorConfig) {
    w.b32(v.ocio_digest);
    w.b32(v.linear_space);
    w.b32(v.display);
    w.b32(v.view);
    w.b32(v.look);
    w.f32(v.exposure);
    w.f32(v.gamma);
}

fn read_color(r: &mut R<'_>) -> Result<ColorConfig, String> {
    Ok(ColorConfig {
        ocio_digest: r.b32()?,
        linear_space: r.b32()?,
        display: r.b32()?,
        view: r.b32()?,
        look: r.b32()?,
        exposure: r.f32()?,
        gamma: r.f32()?,
    })
}

fn read_mesh_record(r: &mut R<'_>) -> Result<MeshRecord, String> {
    Ok(MeshRecord {
        subtype: r.u32()?,
        flags: r.u32()?,
        vertices: r.u32()?,
        triangles: r.u32()?,
        positions: r.b32()?,
        indices: r.b32()?,
        normals: r.b32()?,
        uv: r.b32()?,
        tri_material: r.b32()?,
        tri_flags: r.b32()?,
        attrs: r.b32()?,
        slots: r.b32()?,
        author_topology: r.b32()?,
        deform: r.b32()?,
    })
}

fn write_mesh(w: &mut W, m: &Mesh) {
    w.u64(m.positions.len() as u64);
    for p in &m.positions {
        w.f32_3(*p);
    }
    w.u64(m.indices.len() as u64);
    for t in &m.indices {
        w.u32(t[0]);
        w.u32(t[1]);
        w.u32(t[2]);
    }
    w.u64(m.normals.len() as u64);
    for n in &m.normals {
        w.f32_3(*n);
    }
    w.bool(m.corner_normals);
    w.u64(m.uv.len() as u64);
    for u in &m.uv {
        w.f32_2(*u);
    }
    w.u64(m.tri_material.len() as u64);
    for t in &m.tri_material {
        w.u32(*t);
    }
    w.bytes(&m.tri_flags);
    w.u64(m.attrs.len() as u64);
    for a in &m.attrs {
        write_attribute(w, a);
    }
    w.u64(m.slots.len() as u64);
    for s in &m.slots {
        w.b16(*s);
    }
    w.b32(m.author_topology);
    w.b32(m.deform);
}

#[allow(dead_code)]
pub(crate) fn write_field_edit(w: &mut W, edit: &FieldEdit) {
    match edit {
        FieldEdit::Transform(id, tr) => {
            w.u8(0);
            w.b16(*id);
            for x in tr {
                w.f32(*x);
            }
        }
        FieldEdit::Mesh(id, mesh) => {
            w.u8(1);
            w.b16(*id);
            w.b16(*mesh);
        }
        FieldEdit::Visibility(id, visibility) => {
            w.u8(2);
            w.b16(*id);
            w.u32(*visibility);
        }
        FieldEdit::Material(id, material) => {
            w.u8(3);
            w.b16(*id);
            w.b16(*material);
        }
        FieldEdit::Lens(id, lens) => {
            w.u8(4);
            w.b16(*id);
            w.f32(*lens);
        }
        FieldEdit::Energy(id, energy) => {
            w.u8(5);
            w.b16(*id);
            w.f32(*energy);
        }
        FieldEdit::Attribute(id, name, value) => {
            w.u8(6);
            w.b16(*id);
            w.str(name.as_str());
            w.f32(*value);
        }
        FieldEdit::Keyframe(id, frame, tr) => {
            w.u8(7);
            w.b16(*id);
            w.i32(*frame);
            for x in tr {
                w.f32(*x);
            }
        }
        FieldEdit::AddMaterial(id, color) => {
            w.u8(8);
            w.b16(*id);
            w.f32_3(*color);
        }
        FieldEdit::Name(id, name) => {
            w.u8(9);
            w.b16(*id);
            w.str(name.as_str());
        }
    }
}

#[allow(dead_code)]
pub(crate) fn read_field_edit(r: &mut R<'_>) -> Result<FieldEdit, String> {
    let tag = r.u8()?;
    match tag {
        0 => Ok(FieldEdit::Transform(r.b16()?, read_affine(r)?)),
        1 => Ok(FieldEdit::Mesh(r.b16()?, r.b16()?)),
        2 => Ok(FieldEdit::Visibility(r.b16()?, r.u32()?)),
        3 => Ok(FieldEdit::Material(r.b16()?, r.b16()?)),
        4 => Ok(FieldEdit::Lens(r.b16()?, r.f32()?)),
        5 => Ok(FieldEdit::Energy(r.b16()?, r.f32()?)),
        6 => Ok(FieldEdit::Attribute(r.b16()?, r.str()?, r.f32()?)),
        7 => Ok(FieldEdit::Keyframe(r.b16()?, r.i32()?, read_affine(r)?)),
        8 => Ok(FieldEdit::AddMaterial(r.b16()?, r.f32_3()?)),
        9 => Ok(FieldEdit::Name(r.b16()?, r.str()?)),
        _ => Err(format!("unknown field edit tag {tag}")),
    }
}

pub(crate) fn write_snapshot(w: &mut W, s: &Snapshot) {
    w.u64(s.revision);
    w.b32(s.root);
    w.u64(s.slabs.len() as u64);
    for slab in s.slabs.values() {
        write_entry(w, &slab.entry);
        w.bytes(slab.bytes());
    }
}

pub(crate) fn read_snapshot(r: &mut R<'_>) -> Result<Snapshot, String> {
    let revision = r.u64()?;
    let root = r.b32()?;
    let n = r.count(64)?;
    let mut slabs = BTreeMap::new();
    for _ in 0..n {
        let entry = read_entry(r)?;
        let bytes = r.bytes()?;
        if bytes.len() as u64 != entry.byte_len {
            return Err("payload length".to_owned());
        }
        slabs.insert(
            entry.hash,
            Arc::new(Slab {
                entry,
                bytes: Payload::Bytes(bytes),
            }),
        );
    }
    Ok(Snapshot {
        revision,
        root,
        slabs,
    })
}

fn write_snapshot_meta(w: &mut W, s: &Snapshot) {
    w.u64(s.revision);
    w.b32(s.root);
    w.u64(s.slabs.len() as u64);
    for slab in s.slabs.values() {
        write_entry(w, &slab.entry);
    }
}

fn write_scene(w: &mut W, scene: &Scene) {
    w.b16(scene.document_id);
    w.b16(scene.scene_id);
    w.i32(scene.frame);
    w.f32(scene.subframe);
    w.u32(scene.fps[0]);
    w.u32(scene.fps[1]);
    w.str(scene.provenance.as_str());
    w.u64(scene.entities.len() as u64);
    for (id, e) in &scene.entities {
        w.b16(*id);
        write_entity(w, e);
    }
    w.u64(scene.meshes.len() as u64);
    for (id, m) in &scene.meshes {
        w.b16(*id);
        write_mesh(w, m);
    }
    w.u64(scene.materials.len() as u64);
    for (id, g) in &scene.materials {
        w.b16(*id);
        shader::write_graph(w, g);
    }
    w.u64(scene.cameras.len() as u64);
    for (id, c) in &scene.cameras {
        w.b16(*id);
        write_camera(w, c);
    }
    w.u64(scene.lights.len() as u64);
    for (id, l) in &scene.lights {
        w.b16(*id);
        write_light(w, l);
    }
    write_world(w, &scene.world);
    write_render(w, &scene.render);
    write_color(w, &scene.color);
    w.u64(scene.assets.0.len() as u64);
    for (id, data) in &scene.assets.0 {
        w.b16(*id);
        w.bytes(data);
    }
    w.u64(scene.resources.slabs.len() as u64);
    for slab in scene.resources.slabs.values() {
        write_entry(w, &slab.entry);
    }
    match &scene.resources.prior {
        Some(prior) => {
            w.u64(prior.len() as u64);
            for h in prior.keys() {
                w.b32(*h);
            }
        }
        None => w.u64(0),
    }
}

fn write_id_hash_map(w: &mut W, map: &BTreeMap<Id, H>) {
    w.u64(map.len() as u64);
    for (id, h) in map {
        w.b16(*id);
        w.b32(*h);
    }
}

fn write_patch(w: &mut W, patch: &SnapshotPatch) {
    match patch.document_id {
        Some(id) => {
            w.u8(1);
            w.b16(id);
        }
        None => w.u8(0),
    }
    match patch.scene_id {
        Some(id) => {
            w.u8(1);
            w.b16(id);
        }
        None => w.u8(0),
    }
    match patch.frame {
        Some(v) => {
            w.u8(1);
            w.i32(v);
        }
        None => w.u8(0),
    }
    match patch.subframe {
        Some(v) => {
            w.u8(1);
            w.f32(v);
        }
        None => w.u8(0),
    }
    match patch.fps {
        Some(v) => {
            w.u8(1);
            w.u32(v[0]);
            w.u32(v[1]);
        }
        None => w.u8(0),
    }
    w.opt_str(patch.provenance.as_deref());
    w.u64(patch.entities_put.len() as u64);
    for e in &patch.entities_put {
        write_entity(w, e);
    }
    w.u64(patch.entities_remove.len() as u64);
    for id in &patch.entities_remove {
        w.b16(*id);
    }
    w.u64(patch.meshes_put.len() as u64);
    for (id, m) in &patch.meshes_put {
        w.b16(*id);
        write_mesh(w, m);
    }
    w.u64(patch.meshes_deform_put.len() as u64);
    for d in &patch.meshes_deform_put {
        w.b16(d.id);
        w.u64(d.positions.len() as u64);
        for p in &d.positions {
            w.f32_3(*p);
        }
        match d.positions_hash {
            Some(h) => {
                w.u8(1);
                w.b32(h);
            }
            None => w.u8(0),
        }
        w.u64(d.normals.len() as u64);
        for n in &d.normals {
            w.f32_3(*n);
        }
        w.bool(d.corner_normals);
        match &d.attrs {
            Some(attrs) => {
                w.u8(1);
                w.u64(attrs.len() as u64);
                for a in attrs {
                    write_attribute(w, a);
                }
            }
            None => w.u8(0),
        }
    }
    w.u64(patch.meshes_remove.len() as u64);
    for id in &patch.meshes_remove {
        w.b16(*id);
    }
    w.u64(patch.materials_put.len() as u64);
    for (id, g) in &patch.materials_put {
        w.b16(*id);
        shader::write_graph(w, g);
    }
    w.u64(patch.materials_remove.len() as u64);
    for id in &patch.materials_remove {
        w.b16(*id);
    }
    w.u64(patch.cameras_put.len() as u64);
    for (id, c) in &patch.cameras_put {
        w.b16(*id);
        write_camera(w, c);
    }
    w.u64(patch.cameras_remove.len() as u64);
    for id in &patch.cameras_remove {
        w.b16(*id);
    }
    match &patch.lights_replace {
        Some(lights) => {
            w.u8(1);
            w.u64(lights.len() as u64);
            for (id, l) in lights {
                w.b16(*id);
                write_light(w, l);
            }
        }
        None => w.u8(0),
    }
    w.u64(patch.lights_put.len() as u64);
    for (id, l) in &patch.lights_put {
        w.b16(*id);
        write_light(w, l);
    }
    w.u64(patch.lights_remove.len() as u64);
    for id in &patch.lights_remove {
        w.b16(*id);
    }
    match &patch.world {
        Some(v) => {
            w.u8(1);
            write_world(w, v);
        }
        None => w.u8(0),
    }
    match &patch.render {
        Some(v) => {
            w.u8(1);
            write_render(w, v);
        }
        None => w.u8(0),
    }
    match &patch.color {
        Some(v) => {
            w.u8(1);
            write_color(w, v);
        }
        None => w.u8(0),
    }
    w.u64(patch.assets_put.len() as u64);
    for (id, data) in &patch.assets_put {
        w.b16(*id);
        w.bytes(data);
    }
    w.u64(patch.assets_put_prehashed.len() as u64);
    for (id, h, data) in &patch.assets_put_prehashed {
        w.b16(*id);
        w.b32(*h);
        w.bytes(data);
    }
    w.u64(patch.assets_remove.len() as u64);
    for id in &patch.assets_remove {
        w.b16(*id);
    }
    w.u64(patch.resources.slabs.len() as u64);
    for slab in patch.resources.slabs.values() {
        write_entry(w, &slab.entry);
    }
}

// ---------------- lazy slab callback ----------------

trait ValBytes {
    fn lookup_val(&self, h: &H) -> Option<&[u8]>;
}

impl ValBytes for BTreeMap<H, (wire::Entry, &[u8])> {
    fn lookup_val(&self, h: &H) -> Option<&[u8]> {
        self.get(h).map(|(_, b)| *b)
    }
}

struct SlabCtx<'a> {
    snap_a: Option<&'a BTreeMap<H, Arc<Slab>>>,
    snap_b: Option<&'a BTreeMap<H, Arc<Slab>>>,
    val: Option<&'a dyn ValBytes>,
}

impl SlabCtx<'_> {
    fn get(&self, h: &H) -> Option<&[u8]> {
        if let Some(a) = self.snap_a
            && let Some(s) = a.get(h)
        {
            return Some(s.bytes());
        }
        if let Some(b) = self.snap_b
            && let Some(s) = b.get(h)
        {
            return Some(s.bytes());
        }
        if let Some(v) = self.val {
            return v.lookup_val(h);
        }
        None
    }
}

unsafe extern "C" fn slab_cb(
    cb_ctx: u64,
    _kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: hook::WriteOutFn,
    out_ctx: u64,
) -> i32 {
    if cb_ctx == 0 || in_ptr.is_null() || in_len != 32 {
        return 1;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let src = unsafe { &*(cb_ctx as usize as *const SlabCtx<'_>) };
        let mut h = [0u8; 32];
        unsafe {
            std::ptr::copy_nonoverlapping(in_ptr, h.as_mut_ptr(), 32);
        }
        match src.get(&h) {
            Some(bytes) => {
                if !bytes.is_empty() {
                    unsafe {
                        out_fn(out_ctx, bytes.as_ptr(), bytes.len());
                    }
                }
                0
            }
            None => 1,
        }
    }));
    result.unwrap_or(1)
}

fn slab_cb_addr() -> u64 {
    let f: unsafe extern "C" fn(u64, u32, *const u8, usize, hook::WriteOutFn, u64) -> i32 = slab_cb;
    f as usize as u64
}

fn cb_pair(ctx: &SlabCtx<'_>) -> (u64, u64) {
    (
        slab_cb_addr(),
        ctx as *const SlabCtx<'_> as usize as u64,
    )
}

fn query_call<F: FnOnce(&mut W)>(
    ctx: &SlabCtx<'_>,
    revision: u64,
    root: H,
    entries: Vec<wire::Entry>,
    qkind: u8,
    args: F,
) -> Result<Vec<u8>, Error> {
    let mut w = W::new();
    w.u64(revision);
    w.b32(root);
    w.u64(entries.len() as u64);
    for e in &entries {
        write_entry(&mut w, e);
    }
    let (fp, cx) = cb_pair(ctx);
    w.u64(fp);
    w.u64(cx);
    w.u8(qkind);
    args(&mut w);
    let (rc, out) = hook::call(OP_BSG_QUERY, &w.buf, &[], &[]);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    Ok(out)
}

fn decode_err_invalid(err: String) -> Error {
    Error::Invalid(err)
}

fn decode_found<T, F: FnOnce(&mut R<'_>) -> Result<T, String>>(
    out: &[u8],
    read: F,
) -> Result<Option<T>, Error> {
    let mut r = R::new(out);
    let found = r.u8().map_err(decode_err_invalid)?;
    match found {
        0 => Ok(None),
        1 => Ok(Some(read(&mut r).map_err(decode_err_invalid)?)),
        v => Err(Error::Invalid(format!("invalid option tag {v}"))),
    }
}

// ---------------- validated view ----------------

pub struct Validated<'a> {
    revision: u64,
    root: H,
    blocks: BTreeMap<H, (wire::Entry, &'a [u8])>,
}

impl<'a> Validated<'a> {
    pub fn new(
        descriptor: &[u8],
        payloads: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<Self, Error> {
        let payloads: Vec<&'a [u8]> = payloads.into_iter().collect();
        let mut w = W::new();
        w.bytes(descriptor);
        w.u64(payloads.len() as u64);
        for p in &payloads {
            w.bytes(p);
        }
        let (rc, out) = hook::call(OP_BSG_VALIDATE_DESCRIPTOR, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let revision = r.u64().map_err(decode_err_invalid)?;
        let root = r.b32().map_err(decode_err_invalid)?;
        let n = r.count(56).map_err(decode_err_invalid)?;
        if n != payloads.len() {
            return Err(Error::Invalid("payload count".to_owned()));
        }
        let mut blocks = BTreeMap::new();
        for payload in payloads {
            let entry = read_entry(&mut r).map_err(decode_err_invalid)?;
            blocks.insert(entry.hash, (entry, payload));
        }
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
        self.blocks.get(&hash).map(|(_, b)| *b)
    }

    pub fn asset(&self, id: Id) -> Option<&'a [u8]> {
        let h = self.q_asset_hash(id)?;
        self.blocks.get(&h).map(|(_, b)| *b)
    }

    pub fn root_record(&self) -> Root {
        self.q_root_record()
    }

    pub fn entity(&self, id: Id) -> Option<Entity> {
        self.q_entity(id)
    }

    pub fn mesh(&self, id: Id) -> Option<MeshRecord> {
        self.q_mesh(id)
    }

    pub fn mesh_view(&self, id: Id) -> Option<MeshView<'_>> {
        self.q_mesh_view(id)
    }

    pub fn material(&self, id: Id) -> Option<MaterialGraph> {
        self.q_material(id)
    }

    pub fn camera(&self, id: Id) -> Option<Camera> {
        self.q_camera(id)
    }

    pub fn light(&self, id: Id) -> Option<Light> {
        self.q_light(id)
    }

    pub fn world(&self) -> World {
        self.q_world()
    }

    pub fn render_settings(&self) -> RenderSettings {
        self.q_render_settings()
    }

    pub fn color_config(&self) -> ColorConfig {
        self.q_color_config()
    }
}

// ---------------- snapshot ----------------

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub(crate) revision: u64,
    pub(crate) root: H,
    pub(crate) slabs: BTreeMap<H, Arc<Slab>>,
}

impl Snapshot {
    #[allow(dead_code)]
pub(crate) fn from_parts(revision: u64, root: H, slabs: BTreeMap<H, Arc<Slab>>) -> Self {
        Self {
            revision,
            root,
            slabs,
        }
    }

    pub fn read_payloads(
        descriptor: &[u8],
        mut input: impl std::io::Read,
        len: u64,
    ) -> Result<Self, Error> {
        let mut w = W::new();
        w.bytes(descriptor);
        let (rc, out) = hook::call(OP_BSG_PARSE_DESCRIPTOR, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let _revision = r.u64().map_err(decode_err_invalid)?;
        let _root = r.b32().map_err(decode_err_invalid)?;
        let n = r.count(56).map_err(decode_err_invalid)?;
        let mut total = 0u64;
        for _ in 0..n {
            let _hash = r.b32().map_err(decode_err_invalid)?;
            let _kind = r.u16().map_err(decode_err_invalid)?;
            let _format = r.u16().map_err(decode_err_invalid)?;
            let _stride = r.u32().map_err(decode_err_invalid)?;
            let _count = r.u64().map_err(decode_err_invalid)?;
            let byte_len = r.u64().map_err(decode_err_invalid)?;
            total = total
                .checked_add(byte_len)
                .ok_or(Error::Size)?;
        }
        require(total == len, "snapshot payload length")?;
        let size = usize::try_from(len).map_err(|_| Error::Size)?;
        let mut payload = Vec::new();
        payload.try_reserve_exact(size).map_err(|_| Error::Size)?;
        payload.resize(size, 0);
        input.read_exact(&mut payload)?;
        let mut w2 = W::new();
        w2.bytes(descriptor);
        let (rc2, out2) = hook::call(OP_BSG_READ_PAYLOADS, &w2.buf, &payload, &[]);
        if rc2 != 0 {
            return Err(decode_err(rc2, &out2));
        }
        let mut rr = R::new(&out2);
        read_snapshot(&mut rr).map_err(Error::Invalid)
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn root(&self) -> H {
        self.root
    }

    pub fn descriptor(&self) -> Vec<u8> {
        let mut w = W::new();
        w.u64(self.revision);
        w.b32(self.root);
        w.u64(self.slabs.len() as u64);
        for slab in self.slabs.values() {
            write_entry(&mut w, &slab.entry);
        }
        let (rc, out) = hook::call(OP_BSG_DESCRIPTOR, &w.buf, &[], &[]);
        if rc != 0 {
            panic!("BSG1 descriptor failed: {}", decode_err(rc, &out));
        }
        out
    }

    pub fn slabs(&self) -> impl ExactSizeIterator<Item = &Slab> {
        self.slabs.values().map(Arc::as_ref)
    }

    pub fn slab(&self, hash: H) -> Option<&Slab> {
        self.slabs.get(&hash).map(Arc::as_ref)
    }

    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.slab(hash).map(Slab::bytes)
    }

    pub fn heap_slab_bytes(&self) -> usize {
        self.slabs()
            .filter(|s| s.is_heap())
            .map(|s| s.bytes().len())
            .sum()
    }

    pub fn reback_heap_slabs<F>(&mut self, min_slab_bytes: usize, pack: F) -> std::io::Result<usize>
    where
        F: FnOnce(&[&Slab]) -> std::io::Result<Option<(SharedSlabBacking, Vec<(H, usize, usize)>)>>,
    {
        let candidates: Vec<&Slab> = self
            .slabs
            .values()
            .map(Arc::as_ref)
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
            let Some(existing) = self.slabs.get(&hash) else {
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
            self.slabs.insert(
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
            .keys()
            .copied()
            .filter(move |h| !old.slabs.contains_key(h))
    }

    pub fn mesh_stream_hashes(&self, id: Id) -> Option<(H, H)> {
        let m = self.mesh(id)?;
        Some((m.positions, m.indices))
    }

    pub fn directory_hashes(&self, hash: H) -> Result<Directory, Error> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.revision, self.root, entries, 10, |w| {
            w.b32(hash);
        })?;
        let mut r = R::new(&out);
        let n = r.count(48).map_err(decode_err_invalid)?;
        let mut dir = Directory::new();
        for _ in 0..n {
            let id = r.b16().map_err(decode_err_invalid)?;
            let h = r.b32().map_err(decode_err_invalid)?;
            dir.insert(id, h);
        }
        Ok(dir)
    }

    pub fn with_revision(&self, revision: u64) -> Result<Snapshot, Error> {
        Ok(Snapshot {
            revision,
            root: self.root,
            slabs: self.slabs.clone(),
        })
    }

    pub fn patch_incremental(&self, patch: SnapshotPatch) -> Result<Snapshot, Error> {
        let ctx = SlabCtx {
            snap_a: Some(&self.slabs),
            snap_b: Some(&patch.resources.slabs),
            val: None,
        };
        let (fp, cx) = cb_pair(&ctx);
        let mut w = W::new();
        w.u64(fp);
        w.u64(cx);
        write_snapshot_meta(&mut w, self);
        write_patch(&mut w, &patch);
        let (rc, out) = hook::call(OP_BSG_PATCH_INCREMENTAL, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        decode_delta_snapshot(
            &mut r,
            Some(self),
            Some(&patch.resources.slabs),
            None,
        )
    }

    pub fn root_record(&self) -> Root {
        self.q_root_record()
    }

    pub fn entity(&self, id: Id) -> Option<Entity> {
        self.q_entity(id)
    }

    pub fn mesh(&self, id: Id) -> Option<MeshRecord> {
        self.q_mesh(id)
    }

    pub fn mesh_view(&self, id: Id) -> Option<MeshView<'_>> {
        self.q_mesh_view(id)
    }

    pub fn material(&self, id: Id) -> Option<MaterialGraph> {
        self.q_material(id)
    }

    pub fn camera(&self, id: Id) -> Option<Camera> {
        self.q_camera(id)
    }

    pub fn light(&self, id: Id) -> Option<Light> {
        self.q_light(id)
    }

    pub fn world(&self) -> World {
        self.q_world()
    }

    pub fn render_settings(&self) -> RenderSettings {
        self.q_render_settings()
    }

    pub fn color_config(&self) -> ColorConfig {
        self.q_color_config()
    }

    pub fn asset(&self, id: Id) -> Option<&[u8]> {
        let h = self.q_asset_hash(id)?;
        self.bytes(h)
    }

    pub fn attribute_value(&self, id: Id, name: &str) -> Option<f32> {
        self.q_attribute_value(id, name)
    }

    pub fn keyframe(&self, id: Id, frame: i32) -> Option<Affine> {
        self.q_keyframe(id, frame)
    }

    pub fn material_binding(&self, id: Id) -> Option<Id> {
        self.q_material_binding(id)
    }

    pub fn lens(&self, id: Id) -> Option<f32> {
        self.q_lens(id)
    }

    pub fn energy(&self, id: Id) -> Option<f32> {
        self.q_energy(id)
    }

    fn q_ctx(&self) -> SlabCtx<'_> {
        SlabCtx {
            snap_a: Some(&self.slabs),
            snap_b: None,
            val: None,
        }
    }

    fn q_entries(&self) -> Vec<wire::Entry> {
        self.slabs.values().map(|s| s.entry).collect()
    }
}

fn decode_delta_snapshot(
    r: &mut R<'_>,
    base: Option<&Snapshot>,
    res: Option<&BTreeMap<H, Arc<Slab>>>,
    prior: Option<&BTreeMap<H, Arc<Slab>>>,
) -> Result<Snapshot, Error> {
    let revision = r.u64().map_err(decode_err_invalid)?;
    let root = r.b32().map_err(decode_err_invalid)?;
    let n = r.count(33).map_err(decode_err_invalid)?;
    let mut slabs = BTreeMap::new();
    for _ in 0..n {
        let source = r.u8().map_err(decode_err_invalid)?;
        let hash = r.b32().map_err(decode_err_invalid)?;
        let slab = match source {
            0 => {
                let kind = r.u16().map_err(decode_err_invalid)?;
                let format = r.u16().map_err(decode_err_invalid)?;
                let stride = r.u32().map_err(decode_err_invalid)?;
                let count = r.u64().map_err(decode_err_invalid)?;
                let byte_len = r.u64().map_err(decode_err_invalid)?;
                let bytes = r.bytes().map_err(decode_err_invalid)?;
                if bytes.len() as u64 != byte_len {
                    return Err(Error::Invalid("payload length".to_owned()));
                }
                Arc::new(Slab {
                    entry: wire::Entry {
                        hash,
                        kind,
                        format,
                        stride,
                        count,
                        byte_len,
                    },
                    bytes: Payload::Bytes(bytes),
                })
            }
            1 => {
                let map = base
                    .map(|s| &s.slabs)
                    .ok_or_else(|| Error::Invalid("missing base snapshot".to_owned()))?;
                Arc::clone(
                    map.get(&hash)
                        .ok_or_else(|| Error::Invalid("missing kept slab".to_owned()))?,
                )
            }
            2 => {
                let map = res.ok_or_else(|| Error::Invalid("missing resource slabs".to_owned()))?;
                Arc::clone(
                    map.get(&hash)
                        .ok_or_else(|| Error::Invalid("missing kept slab".to_owned()))?,
                )
            }
            3 => {
                let map = prior.ok_or_else(|| Error::Invalid("missing prior slabs".to_owned()))?;
                Arc::clone(
                    map.get(&hash)
                        .ok_or_else(|| Error::Invalid("missing prior slab".to_owned()))?,
                )
            }
            other => {
                return Err(Error::Invalid(format!("invalid slab source {other}")));
            }
        };
        if slab.entry.hash != hash {
            return Err(Error::Invalid("kept slab hash mismatch".to_owned()));
        }
        slabs.insert(hash, slab);
    }
    Ok(Snapshot {
        revision,
        root,
        slabs,
    })
}

// ---------------- shared query implementation ----------------

trait SnapView {
    fn q_ctx(&self) -> SlabCtx<'_>;
    fn q_entries(&self) -> Vec<wire::Entry>;
    fn q_revision(&self) -> u64;
    fn q_root_hash(&self) -> H;
    fn q_bytes(&self, hash: H) -> Option<&[u8]>;

    fn q_root_record(&self) -> Root {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 0, |_| {})
            .unwrap_or_else(|e| panic!("BSG1 root_record: {e}"));
        let mut r = R::new(&out);
        read_root(&mut r).unwrap_or_else(|e| panic!("BSG1 root_record: {e}"))
    }

    fn q_entity(&self, id: Id) -> Option<Entity> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 1, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, read_entity).ok().flatten()
    }

    fn q_mesh(&self, id: Id) -> Option<MeshRecord> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 2, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, read_mesh_record).ok().flatten()
    }

    fn q_mesh_view(&self, id: Id) -> Option<MeshView<'_>> {
        let m = self.q_mesh(id)?;
        Some(MeshView {
            positions: self.q_bytes(m.positions)?.as_chunks().0,
            indices: self.q_bytes(m.indices)?.as_chunks().0,
            normals: self.q_bytes(m.normals).map(|b| b.as_chunks().0),
            uv: self.q_bytes(m.uv).map(|b| b.as_chunks().0),
            tri_material: self.q_bytes(m.tri_material)?.as_chunks().0,
            tri_flags: self.q_bytes(m.tri_flags)?,
            slots: self.q_bytes(m.slots)?.as_chunks().0,
            record: m,
        })
    }

    fn q_material(&self, id: Id) -> Option<MaterialGraph> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 3, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, |r| {
            let mut g = shader::read_graph(r)?;
            let _ = &mut g;
            Ok(g)
        })
        .ok()
        .flatten()
    }

    fn q_camera(&self, id: Id) -> Option<Camera> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 4, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, read_camera).ok().flatten()
    }

    fn q_light(&self, id: Id) -> Option<Light> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 5, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, read_light).ok().flatten()
    }

    fn q_world(&self) -> World {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 6, |_| {})
            .unwrap_or_else(|e| panic!("BSG1 world: {e}"));
        let mut r = R::new(&out);
        read_world(&mut r).unwrap_or_else(|e| panic!("BSG1 world: {e}"))
    }

    fn q_render_settings(&self) -> RenderSettings {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 7, |_| {})
            .unwrap_or_else(|e| panic!("BSG1 render_settings: {e}"));
        let mut r = R::new(&out);
        read_render(&mut r).unwrap_or_else(|e| panic!("BSG1 render_settings: {e}"))
    }

    fn q_color_config(&self) -> ColorConfig {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 8, |_| {})
            .unwrap_or_else(|e| panic!("BSG1 color_config: {e}"));
        let mut r = R::new(&out);
        read_color(&mut r).unwrap_or_else(|e| panic!("BSG1 color_config: {e}"))
    }

    fn q_asset_hash(&self, id: Id) -> Option<H> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 9, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, |r| r.b32()).ok().flatten()
    }

    fn q_attribute_value(&self, id: Id, name: &str) -> Option<f32> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 11, |w| {
            w.b16(id);
            w.str(name);
        })
        .ok()?;
        decode_found(&out, |r| r.f32()).ok().flatten()
    }

    fn q_keyframe(&self, id: Id, frame: i32) -> Option<Affine> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 12, |w| {
            w.b16(id);
            w.i32(frame);
        })
        .ok()?;
        decode_found(&out, read_affine).ok().flatten()
    }

    fn q_material_binding(&self, id: Id) -> Option<Id> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 13, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, |r| r.b16()).ok().flatten()
    }

    fn q_lens(&self, id: Id) -> Option<f32> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 14, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, |r| r.f32()).ok().flatten()
    }

    fn q_energy(&self, id: Id) -> Option<f32> {
        let ctx = self.q_ctx();
        let entries = self.q_entries();
        let out = query_call(&ctx, self.q_revision(), self.q_root_hash(), entries, 15, |w| {
            w.b16(id);
        })
        .ok()?;
        decode_found(&out, |r| r.f32()).ok().flatten()
    }
}

impl SnapView for Snapshot {
    fn q_ctx(&self) -> SlabCtx<'_> {
        SlabCtx {
            snap_a: Some(&self.slabs),
            snap_b: None,
            val: None,
        }
    }
    fn q_entries(&self) -> Vec<wire::Entry> {
        self.slabs.values().map(|s| s.entry).collect()
    }
    fn q_revision(&self) -> u64 {
        self.revision
    }
    fn q_root_hash(&self) -> H {
        self.root
    }
    fn q_bytes(&self, hash: H) -> Option<&[u8]> {
        self.bytes(hash)
    }
}

impl<'a> SnapView for Validated<'a> {
    fn q_ctx(&self) -> SlabCtx<'_> {
        SlabCtx {
            snap_a: None,
            snap_b: None,
            val: Some(&self.blocks),
        }
    }
    fn q_entries(&self) -> Vec<wire::Entry> {
        self.blocks.values().map(|(e, _)| *e).collect()
    }
    fn q_revision(&self) -> u64 {
        self.revision
    }
    fn q_root_hash(&self) -> H {
        self.root
    }
    fn q_bytes(&self, hash: H) -> Option<&[u8]> {
        self.bytes(hash)
    }
}

fn read_root(r: &mut R<'_>) -> Result<Root, String> {
    Ok(Root {
        document_id: r.b16()?,
        scene_id: r.b16()?,
        frame: r.i32()?,
        subframe: r.f32()?,
        fps_num: r.u32()?,
        fps_den: r.u32()?,
        required: r.u64()?,
        pages: r.b32()?,
        geometry: r.b32()?,
        materials: r.b32()?,
        cameras: r.b32()?,
        lights: r.b32()?,
        world: r.b32()?,
        render: r.b32()?,
        color: r.b32()?,
        assets: r.b32()?,
        provenance: r.b32()?,
    })
}

// ---------------- mesh view ----------------

pub struct MeshView<'a> {
    pub record: MeshRecord,
    pub positions: &'a [[u8; 12]],
    pub indices: &'a [[u8; 12]],
    pub normals: Option<&'a [[u8; 12]]>,
    pub uv: Option<&'a [[u8; 8]]>,
    pub tri_material: &'a [[u8; 4]],
    pub tri_flags: &'a [u8],
    pub slots: &'a [Id],
}

fn decode_row_f32(row: &[u8; 12], at: usize) -> Option<f32> {
    let mut b = [0u8; 4];
    b.copy_from_slice(&row[at..at + 4]);
    let bits = u32::from_le_bytes(b);
    if bits == 0x8000_0000 {
        return None;
    }
    let f = f32::from_bits(bits);
    if !f.is_finite() {
        return None;
    }
    Some(f)
}

fn decode_row_u32(row: &[u8; 12], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&row[at..at + 4]);
    u32::from_le_bytes(b)
}

impl MeshView<'_> {
    pub fn position(&self, index: usize) -> Option<[f32; 3]> {
        let row = self.positions.get(index)?;
        Some([
            decode_row_f32(row, 0)?,
            decode_row_f32(row, 4)?,
            decode_row_f32(row, 8)?,
        ])
    }

    pub fn triangle(&self, index: usize) -> Option<[u32; 3]> {
        let row = self.indices.get(index)?;
        Some([
            decode_row_u32(row, 0),
            decode_row_u32(row, 4),
            decode_row_u32(row, 8),
        ])
    }
}

// ---------------- scene builder inputs ----------------

#[derive(Clone)]
pub struct Scene {
    pub document_id: Id,
    pub scene_id: Id,
    pub frame: i32,
    pub subframe: f32,
    pub fps: [u32; 2],
    pub entities: BTreeMap<Id, Entity>,
    pub meshes: BTreeMap<Id, Mesh>,
    pub materials: BTreeMap<Id, MaterialGraph>,
    pub cameras: BTreeMap<Id, Camera>,
    pub lights: BTreeMap<Id, Light>,
    pub world: World,
    pub render: RenderSettings,
    pub color: ColorConfig,
    pub assets: AssetIndex,
    pub provenance: String,
    pub resources: Resources,
}

impl Default for Scene {
    fn default() -> Self {
        let mut resources = Resources::default();
        let linear_space = resources
            .string("scene_linear")
            .unwrap_or_else(|e| panic!("BSG1 scene resources: {e}"));
        let display = resources
            .string("sRGB")
            .unwrap_or_else(|e| panic!("BSG1 scene resources: {e}"));
        let view = resources
            .string("Standard")
            .unwrap_or_else(|e| panic!("BSG1 scene resources: {e}"));
        Self {
            document_id: [1; 16],
            scene_id: [2; 16],
            frame: 1,
            subframe: 0.,
            fps: [24, 1],
            entities: BTreeMap::new(),
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            cameras: BTreeMap::new(),
            lights: BTreeMap::new(),
            assets: AssetIndex::default(),
            world: World {
                shader: NULL,
                environment: NULL,
                rotation: IDENTITY,
                strength: 1.,
                visibility: 63,
                options: NULL,
            },
            render: RenderSettings {
                width: 1920,
                height: 1080,
                aspect: [1., 1.],
                border: [0., 0., 1., 1.],
                shutter: [0., 0.],
                samples: 1,
                seed: 0,
                camera: [0; 16],
                options: NULL,
            },
            color: ColorConfig {
                ocio_digest: NULL,
                linear_space,
                display,
                view,
                look: NULL,
                exposure: 0.,
                gamma: 1.,
            },
            provenance: "native".into(),
            resources,
        }
    }
}

type ReusedMaps<'a> = (
    &'a BTreeMap<Id, H>,
    &'a BTreeMap<Id, H>,
    &'a BTreeMap<Id, H>,
);

impl Scene {
    pub fn build(self) -> Result<Snapshot, Error> {
        self.build_common(0, None, None, None)
    }

    fn build_common(
        self,
        subtype: u8,
        base: Option<&Snapshot>,
        hashes: Option<&BTreeMap<Id, (H, H)>>,
        reused: Option<ReusedMaps<'_>>,
    ) -> Result<Snapshot, Error> {
        let ctx = SlabCtx {
            snap_a: base.map(|b| &b.slabs),
            snap_b: Some(&self.resources.slabs),
            val: None,
        };
        let (fp, cx) = cb_pair(&ctx);
        let mut w = W::new();
        w.u8(subtype);
        w.u64(fp);
        w.u64(cx);
        if subtype == 2 {
            write_snapshot_meta(&mut w, base.expect("base snapshot"));
        }
        write_scene(&mut w, &self);
        if subtype == 1 {
            let hs = hashes.expect("mesh hashes");
            w.u64(hs.len() as u64);
            for (id, (a, b)) in hs {
                w.b16(*id);
                w.b32(*a);
                w.b32(*b);
            }
        }
        if subtype == 2 {
            let (rm, rmat, ra) = reused.expect("reused maps");
            write_id_hash_map(&mut w, rm);
            write_id_hash_map(&mut w, rmat);
            write_id_hash_map(&mut w, ra);
        }
        let (rc, out) = hook::call(OP_BSG_BUILD_SCENE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let prior = if subtype == 2 {
            None
        } else {
            self.resources.prior.as_ref()
        };
        decode_delta_snapshot(&mut r, base, Some(&self.resources.slabs), prior)
    }

    pub fn build_with_mesh_hashes(
        self,
        hashes: &BTreeMap<Id, (H, H)>,
    ) -> Result<Snapshot, Error> {
        self.build_common(1, None, Some(hashes), None)
    }

    pub fn build_incremental(
        self,
        base: &Snapshot,
        reused_meshes: &BTreeMap<Id, H>,
        reused_materials: &BTreeMap<Id, H>,
        reused_assets: &BTreeMap<Id, H>,
    ) -> Result<Snapshot, Error> {
        self.build_common(
            2,
            Some(base),
            None,
            Some((reused_meshes, reused_materials, reused_assets)),
        )
    }
}

// ---------------- incremental patch inputs ----------------

pub struct MeshDeformPatch {
    pub id: Id,
    pub positions: Vec<[f32; 3]>,
    pub positions_hash: Option<H>,
    pub normals: Vec<[f32; 3]>,
    pub corner_normals: bool,
    pub attrs: Option<Vec<Attribute>>,
}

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
    pub assets_put_prehashed: Vec<(Id, H, Vec<u8>)>,
    pub assets_remove: Vec<Id>,
    pub resources: Resources,
}

impl SnapshotPatch {
    pub fn new() -> Self {
        Self::default()
    }
}

// ---------------- field edits ----------------

#[derive(Clone, Debug)]
pub enum FieldEdit {
    Transform(Id, Affine),
    Mesh(Id, Id),
    Visibility(Id, u32),
    Material(Id, Id),
    Lens(Id, f32),
    Energy(Id, f32),
    Attribute(Id, String, f32),
    Keyframe(Id, i32, Affine),
    AddMaterial(Id, [f32; 3]),
    Name(Id, String),
}

impl FieldEdit {
    pub fn id(&self) -> Id {
        use FieldEdit::*;
        match self {
            Transform(id, _)
            | Mesh(id, _)
            | Visibility(id, _)
            | Material(id, _)
            | Lens(id, _)
            | Energy(id, _)
            | Attribute(id, ..)
            | Keyframe(id, ..)
            | AddMaterial(id, _)
            | Name(id, _) => *id,
        }
    }

    pub fn field(&self) -> String {
        use FieldEdit::*;
        match self {
            Transform(..) => "transform",
            Mesh(..) => "mesh",
            Visibility(..) => "visibility",
            Material(..) => "material",
            Lens(..) => "lens",
            Energy(..) => "energy",
            Attribute(_, name, _) => return format!("attributes.{name}"),
            Keyframe(_, frame, _) => return format!("keyframe.{frame}"),
            AddMaterial(..) => "material_add",
            Name(..) => "name",
        }
        .into()
    }
}