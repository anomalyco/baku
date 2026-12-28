//! `BEV2` version 3 evaluator output, `BCI1` evaluator inputs and the `BLB1` /
//! `BLA1` library payloads, in the packed little-endian formats of the v2 extension ABI.

use crate::native_v2::{
    EvalBoneV2, EvalMeshV2, MAGIC_EVAL_V2, NativeExtError, NativeExtResult, decode_eval_v2,
};
pub use crate::native_v2::{
    BA_EXT_ACTOR_HEARS_HIDDEN, BA_EXT_ACTOR_PLACED, BA_EXT_ACTOR_RIG,
};

/// `BCI1` flags: 12 little-endian f32 follow the resident hashes (object to world, row-major 3x4).
pub const BA_INPUTS_PLACED: u32 = 1 << 0;
/// `LNK1` joint kind (B4): cone/twist limit joint.
pub const JOINT_CONE: u32 = 3;

pub const MAGIC_INPUTS_V1: u32 = 0x3149_4342; // "BCI1"
pub const MAGIC_LIBRARY_V1: u32 = 0x3142_4C42; // "BLB1"
pub const MAGIC_APPLY_V1: u32 = 0x3141_4C42; // "BLA1"
const EXTRA_SIM: u32 = 0x314D_4953; // "SIM1"
const EXTRA_LNK: u32 = 0x314B_4E4C; // "LNK1"
const EXTRA_BND: u32 = 0x3144_4E42; // "BND1"
const EXTRA_COL: u32 = 0x314C_4F43; // "COL1"
const EXTRA_SLD: u32 = 0x3144_4C53; // "SLD1"

const MESH_TOPOLOGY: u32 = 1 << 0;
const MESH_QUADS: u32 = 1 << 1;
const MESH_POINT_NORMALS: u32 = 1 << 2;
const MESH_CORNER_NORMALS: u32 = 1 << 3;
const MESH_FACE_MASK: u32 = 1 << 4;
const MESH_FLAT: u32 = 1 << 5;
const MESH_HIDDEN: u32 = 1 << 6;
const MESH_COLLIDER: u32 = 1 << 7;
const CURVES_TOPOLOGY: u32 = 1 << 0;
const CURVES_RADIUS: u32 = 1 << 1;
const CURVES_SURFACE_UV: u32 = 1 << 2;
const CURVES_HIDDEN: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalDomain {
    Point,
    Corner,
    Face,
    Strand,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalAttribute {
    pub name: String,
    pub domain: EvalDomain,
    pub components: u8,
    pub values: Vec<f32>,
}

/// Everything about a mesh that keeps its value while the surface moves.
/// Dropped faces are already removed.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalMeshTopology {
    pub face_sizes: Vec<u8>,
    pub corner_verts: Vec<u32>,
    pub face_slots: Vec<u32>,
    pub uv_layers: Vec<(String, Vec<[f32; 2]>)>,
    /// Corner and face indices kept by the mask, when it dropped any.
    pub kept: Option<(Vec<u32>, Vec<u32>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvalNormals {
    Point(Vec<[f32; 3]>),
    Corner(Vec<[f32; 3]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimKind {
    Cloth,
    Strands,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalSim {
    pub kind: SimKind,
    pub self_collide: bool,
    pub substeps: u32,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: f32,
    pub thickness: f32,
    pub friction: f32,
    pub mass: f32,
    pub pins: String,
    /// Strands to simulate; 0 leaves it to the host.
    pub guides: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalLinkJoint {
    pub kind: u32,
    pub a_kind: u32,
    pub a_index: u32,
    pub b_kind: u32,
    pub b_index: u32,
    pub a_at: [f32; 3],
    pub b_at: [f32; 3],
    pub a_axis: [f32; 3],
    pub b_axis: [f32; 3],
    pub limit: [f32; 2],
    pub compliance: f32,
    pub damping: f32,
    pub a_part: String,
    pub b_part: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvalLinkKind {
    Rod {
        closed: bool,
        collide: u32,
        radius: f32,
        half_width: f32,
        bridge: f32,
        kg_m: f32,
        stretch_n: f32,
        bend: f32,
        bend_flat: f32,
        twist: f32,
        friction: [f32; 2],
        damping: f32,
        layer: i32,
    },
    Body {
        mass: f32,
        com: [f32; 3],
        inertia: [f32; 6],
        collide: u32,
        layer: i32,
        friction: [f32; 2],
        damping: [f32; 2],
        radius: f32,
        kinematic: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalLink {
    pub substeps: u32,
    pub kind: EvalLinkKind,
    pub joints: Vec<EvalLinkJoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalBind {
    pub strand: u32,
    pub target: String,
    pub attr: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalCollider {
    pub group: u32,
    pub layer: i32,
    pub friction: f32,
    pub thickness: f32,
    pub depth: f32,
    pub face_groups: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalSolid {
    pub resolution: u32,
    pub substeps: u32,
    pub young: f32,
    pub poisson: f32,
    pub density: f32,
    pub damping: f32,
    pub friction: f32,
    pub gravity: f32,
    pub core_depth: f32,
    pub pins: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct EvalExtras {
    sim: Option<EvalSim>,
    link: Option<EvalLink>,
    bind: Option<EvalBind>,
    collider_info: Option<EvalCollider>,
    solid: Option<EvalSolid>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalMesh {
    pub name: String,
    pub topology_hash: u64,
    pub flat: bool,
    pub hidden: bool,
    pub collider: bool,
    pub color_rgba: [u8; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub subdiv_viewport: u32,
    pub subdiv_render: u32,
    pub materials: Vec<String>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<EvalNormals>,
    pub topology: Option<EvalMeshTopology>,
    pub attributes: Vec<EvalAttribute>,
    pub sim: Option<EvalSim>,
    pub link: Option<EvalLink>,
    pub bind: Option<EvalBind>,
    pub collider_info: Option<EvalCollider>,
    pub solid: Option<EvalSolid>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalCurvesTopology {
    pub offsets: Vec<u32>,
    pub surface_uv: Option<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalCurves {
    pub name: String,
    pub topology_hash: u64,
    pub hidden: bool,
    pub color_rgba: [u8; 4],
    pub roughness: f32,
    pub material: String,
    pub positions: Vec<[f32; 3]>,
    pub radii: Option<Vec<f32>>,
    pub topology: Option<EvalCurvesTopology>,
    pub attributes: Vec<EvalAttribute>,
    pub sim: Option<EvalSim>,
    pub link: Option<EvalLink>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct EvalOutput {
    pub flags: u16,
    pub eval_ns: u64,
    pub meshes: Vec<EvalMesh>,
    pub curves: Vec<EvalCurves>,
    pub bones: Vec<EvalBoneV2>,
    pub metrics: Vec<(String, f32)>,
    pub export_blob: Vec<u8>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    format: &'static str,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8], format: &'static str) -> Self {
        Self { buf, pos: 0, format }
    }
    fn err(&self, detail: impl Into<String>) -> NativeExtError {
        NativeExtError::InvalidBinary {
            format: self.format,
            detail: detail.into(),
        }
    }
    fn take(&mut self, n: usize) -> NativeExtResult<&'a [u8]> {
        let bytes = self
            .pos
            .checked_add(n)
            .and_then(|end| self.buf.get(self.pos..end))
            .ok_or_else(|| {
                self.err(format!(
                    "unexpected end at offset {} (needed {n} bytes, {} remain)",
                    self.pos,
                    self.buf.len() - self.pos
                ))
            })?;
        self.pos += n;
        Ok(bytes)
    }
    fn u16(&mut self) -> NativeExtResult<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> NativeExtResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn count(&mut self) -> NativeExtResult<usize> {
        Ok(self.u32()? as usize)
    }
    fn u64(&mut self) -> NativeExtResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> NativeExtResult<f32> {
        Ok(self.floats::<1>(1)?[0][0])
    }
    fn align(&mut self) -> NativeExtResult<()> {
        self.take(self.pos.wrapping_neg() & 3).map(|_| ())
    }
    fn str(&mut self) -> NativeExtResult<String> {
        let n = self.count()?;
        let raw = self.take(n)?;
        let text = std::str::from_utf8(raw)
            .map_err(|e| self.err(format!("invalid UTF-8: {e}")))?
            .to_owned();
        self.align()?;
        Ok(text)
    }
    fn array(&mut self, count: usize, stride: usize) -> NativeExtResult<&'a [u8]> {
        let bytes = count
            .checked_mul(stride)
            .ok_or_else(|| self.err("array length overflow"))?;
        self.take(bytes)
    }
    fn u32s(&mut self, count: usize) -> NativeExtResult<Vec<u32>> {
        let bytes = self.array(count, 4)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect())
    }
    fn floats<const N: usize>(&mut self, count: usize) -> NativeExtResult<Vec<[f32; N]>> {
        let bytes = self.array(count, N * 4)?;
        let mut finite = true;
        let values = bytes
            .chunks_exact(N * 4)
            .map(|item| {
                std::array::from_fn(|i| {
                    let v = f32::from_le_bytes(item[i * 4..i * 4 + 4].try_into().unwrap());
                    finite &= v.is_finite();
                    v
                })
            })
            .collect();
        if finite {
            Ok(values)
        } else {
            Err(self.err("non-finite float"))
        }
    }
    /// The body of one length-prefixed record; `self` moves past all of it.
    fn record(&mut self) -> NativeExtResult<Reader<'a>> {
        let start = self.pos;
        let size = self.count()?;
        let end = start
            .checked_add(size)
            .filter(|&end| size >= 4 && end <= self.buf.len())
            .ok_or_else(|| self.err(format!("invalid record size {size} at offset {start}")))?;
        let body = Reader {
            buf: &self.buf[..end],
            pos: self.pos,
            format: self.format,
        };
        self.pos = end;
        Ok(body)
    }
    fn done(&self) -> bool {
        self.pos == self.buf.len()
    }
    fn finish(&self) -> NativeExtResult<()> {
        if self.done() {
            Ok(())
        } else {
            Err(self.err(format!("{} trailing bytes", self.buf.len() - self.pos)))
        }
    }
}

fn read_attributes(
    r: &mut Reader<'_>,
    count: usize,
    elements: impl Fn(EvalDomain) -> Option<usize>,
) -> NativeExtResult<Vec<EvalAttribute>> {
    let mut out = Vec::new();
    for _ in 0..count {
        let name = r.str()?;
        let head = r.take(4)?;
        let domain = match head[0] {
            0 => EvalDomain::Point,
            1 => EvalDomain::Corner,
            2 => EvalDomain::Face,
            3 => EvalDomain::Strand,
            other => return Err(r.err(format!("attribute '{name}' has unknown domain {other}"))),
        };
        let components = head[1];
        let Some(n) = elements(domain).filter(|_| (1..=4).contains(&components)) else {
            return Err(r.err(format!(
                "attribute '{name}' cannot have {components} components on {domain:?}"
            )));
        };
        if name.is_empty() {
            return Err(r.err("attribute without a name"));
        }
        let n = n
            .checked_mul(usize::from(components))
            .ok_or_else(|| r.err("attribute length overflow"))?;
        let values = r.floats::<1>(n)?.into_iter().flatten().collect();
        out.push(EvalAttribute {
            name,
            domain,
            components,
            values,
        });
    }
    Ok(out)
}

fn read_extras(r: &mut Reader<'_>) -> NativeExtResult<EvalExtras> {
    let mut out = EvalExtras::default();
    while !r.done() {
        let tag = r.u32()?;
        let size = r.count()?;
        let payload = r.take(size)?;
        r.align()?;
        let mut s = Reader::new(payload, "BEV2");
        match tag {
            EXTRA_SIM => {
                let kind = match s.u32()? {
                    1 => SimKind::Cloth,
                    2 => SimKind::Strands,
                    other => return Err(r.err(format!("unknown simulation kind {other}"))),
                };
                let flags = s.u32()?;
                let substeps = s.u32()?;
                let [stiffness, damping, gravity, thickness, friction, mass] =
                    s.floats::<6>(1)?[0];
                out.sim = Some(EvalSim {
                    kind,
                    self_collide: flags & 1 != 0,
                    substeps,
                    stiffness,
                    damping,
                    gravity,
                    thickness,
                    friction,
                    mass,
                    pins: s.str()?,
                    guides: if s.done() { 0 } else { s.u32()? },
                });
            }
            EXTRA_LNK => {
                let kind_code = s.u32()?;
                let substeps = s.u32()?;
                let kind = match kind_code {
                    1 => {
                        let closed = s.u32()? != 0;
                        let collide = s.u32()?;
                        let f = s.floats::<11>(1)?[0];
                        let layer = s.u32()? as i32;
                        EvalLinkKind::Rod {
                            closed,
                            collide,
                            radius: f[0],
                            half_width: f[1],
                            bridge: f[2],
                            kg_m: f[3],
                            stretch_n: f[4],
                            bend: f[5],
                            bend_flat: f[6],
                            twist: f[7],
                            friction: [f[8], f[9]],
                            damping: f[10],
                            layer,
                        }
                    }
                    2 => {
                        let mass = s.f32()?;
                        let com = s.floats::<3>(1)?[0];
                        let inertia = s.floats::<6>(1)?[0];
                        let collide = s.u32()?;
                        let layer = s.u32()? as i32;
                        let f = s.floats::<5>(1)?[0];
                        let kinematic = s.u32()? != 0;
                        EvalLinkKind::Body {
                            mass,
                            com,
                            inertia,
                            collide,
                            layer,
                            friction: [f[0], f[1]],
                            damping: [f[2], f[3]],
                            radius: f[4],
                            kinematic,
                        }
                    }
                    other => return Err(r.err(format!("unknown LNK1 kind {other}"))),
                };
                let j_count = s.count()?;
                let mut joints = Vec::new();
                for _ in 0..j_count {
                    let jkind = s.u32()?;
                    if jkind > JOINT_CONE {
                        return Err(s.err(format!("unknown LNK1 joint kind {jkind}")));
                    }
                    let a_kind = s.u32()?;
                    let a_index = s.u32()?;
                    let b_kind = s.u32()?;
                    let b_index = s.u32()?;
                    let a_at = s.floats::<3>(1)?[0];
                    let b_at = s.floats::<3>(1)?[0];
                    let a_axis = s.floats::<3>(1)?[0];
                    let b_axis = s.floats::<3>(1)?[0];
                    let [l0, l1, compliance, damping] = s.floats::<4>(1)?[0];
                    let a_part = s.str()?;
                    let b_part = s.str()?;
                    joints.push(EvalLinkJoint {
                        kind: jkind,
                        a_kind,
                        a_index,
                        b_kind,
                        b_index,
                        a_at,
                        b_at,
                        a_axis,
                        b_axis,
                        limit: [l0, l1],
                        compliance,
                        damping,
                        a_part,
                        b_part,
                    });
                }
                out.link = Some(EvalLink {
                    substeps,
                    kind,
                    joints,
                });
            }
            EXTRA_BND => {
                let strand = s.u32()?;
                let target = s.str()?;
                if target.is_empty() {
                    return Err(r.err("BND1 record has an empty target name"));
                }
                let attr = if s.done() { String::new() } else { s.str()? };
                out.bind = Some(EvalBind {
                    strand,
                    target,
                    attr: if attr.is_empty() {
                        "link_s".to_owned()
                    } else {
                        attr
                    },
                });
            }
            EXTRA_COL => {
                let group = s.u32()?;
                let layer = s.u32()? as i32;
                let [friction, thickness, depth] = s.floats::<3>(1)?[0];
                let fg_count = if s.done() { 0 } else { s.count()? };
                let face_groups = if fg_count > 0 {
                    s.u32s(fg_count)?
                } else {
                    Vec::new()
                };
                out.collider_info = Some(EvalCollider {
                    group,
                    layer,
                    friction,
                    thickness,
                    depth,
                    face_groups,
                });
            }
            EXTRA_SLD => {
                let resolution = s.u32()?;
                let substeps = s.u32()?;
                let [young, poisson, density, damping, friction, gravity, core_depth] =
                    s.floats::<7>(1)?[0];
                let pins = if s.done() { String::new() } else { s.str()? };
                out.solid = Some(EvalSolid {
                    resolution,
                    substeps,
                    young,
                    poisson,
                    density,
                    damping,
                    friction,
                    gravity,
                    core_depth,
                    pins,
                });
            }
            _ => continue,
        }
    }
    Ok(out)
}

fn select<const N: usize, T: Copy>(values: &[T], kept: &[u32]) -> Vec<T> {
    kept.iter()
        .flat_map(|&i| values[i as usize * N..(i as usize + 1) * N].iter().copied())
        .collect()
}

impl EvalMesh {
    /// Drop masked corners and faces from everything indexed by them.
    fn apply_mask(&mut self) {
        let Some((corners, faces)) = self.topology.as_ref().and_then(|t| t.kept.clone()) else {
            return;
        };
        if let Some(EvalNormals::Corner(normals)) = &mut self.normals {
            *normals = select::<1, _>(normals, &corners);
        }
        for a in &mut self.attributes {
            let kept = match a.domain {
                EvalDomain::Corner => &corners,
                EvalDomain::Face => &faces,
                EvalDomain::Point | EvalDomain::Strand => continue,
            };
            let width = usize::from(a.components);
            a.values = kept
                .iter()
                .flat_map(|&i| a.values[i as usize * width..(i as usize + 1) * width].to_vec())
                .collect();
        }
        if let Some(col) = &mut self.collider_info
            && !col.face_groups.is_empty()
        {
            col.face_groups = select::<1, _>(&col.face_groups, &faces);
        }
    }
}

fn read_mesh(r: &mut Reader<'_>) -> NativeExtResult<EvalMesh> {
    let flags = r.u32()?;
    let topology_hash = r.u64()?;
    let vertices = r.count()?;
    let faces = r.count()?;
    let corners = r.count()?;
    let uv_count = r.count()?;
    let attribute_count = r.count()?;
    let slot_count = r.count()?;
    let subdiv_viewport = r.u32()?;
    let subdiv_render = r.u32()?;
    let color_rgba = r.take(4)?.try_into().unwrap();
    let roughness = r.f32()?;
    let metallic = r.f32()?;
    let name = r.str()?;
    if name.is_empty() {
        return Err(r.err("mesh without a name"));
    }
    let mut materials = Vec::new();
    for _ in 0..slot_count {
        materials.push(r.str()?);
    }
    let positions = r.floats::<3>(vertices)?;
    let normals = match flags & (MESH_POINT_NORMALS | MESH_CORNER_NORMALS) {
        0 => None,
        MESH_POINT_NORMALS => Some(EvalNormals::Point(r.floats::<3>(vertices)?)),
        MESH_CORNER_NORMALS => Some(EvalNormals::Corner(r.floats::<3>(corners)?)),
        _ => return Err(r.err(format!("mesh '{name}' has two normal domains"))),
    };
    let topology = if flags & MESH_TOPOLOGY != 0 {
        let width = if flags & MESH_QUADS != 0 { 4 } else { 3 };
        let raw = r.u32s(
            faces
                .checked_mul(width)
                .ok_or_else(|| r.err("face count overflow"))?,
        )?;
        let mut face_sizes = Vec::with_capacity(faces);
        let mut corner_verts = Vec::with_capacity(corners);
        for face in raw.chunks_exact(width) {
            let size = if width == 4 && face[3] == u32::MAX { 3 } else { width };
            let face = &face[..size];
            if face.iter().any(|&v| v as usize >= vertices) {
                return Err(r.err(format!("mesh '{name}' has a vertex index out of range")));
            }
            if (0..size).any(|i| face[i + 1..].contains(&face[i])) {
                return Err(r.err(format!("mesh '{name}' repeats a vertex in one face")));
            }
            face_sizes.push(size as u8);
            corner_verts.extend_from_slice(face);
        }
        if corner_verts.len() != corners {
            return Err(r.err(format!(
                "mesh '{name}' declares {corners} corners but its faces have {}",
                corner_verts.len()
            )));
        }
        let mut face_slots = if slot_count > 1 {
            r.u32s(faces)?
        } else {
            vec![0; faces]
        };
        if face_slots.iter().any(|&s| s as usize >= slot_count.max(1)) {
            return Err(r.err(format!("mesh '{name}' has a material slot out of range")));
        }
        let mask = if flags & MESH_FACE_MASK != 0 {
            let bits = r.take(faces.div_ceil(8))?;
            r.align()?;
            Some(bits)
        } else {
            None
        };
        let mut uv_layers = Vec::new();
        for _ in 0..uv_count {
            let layer = r.str()?;
            if layer.is_empty() {
                return Err(r.err(format!("mesh '{name}' has an unnamed UV layer")));
            }
            uv_layers.push((layer, r.floats::<2>(corners)?));
        }
        let kept = mask.and_then(|bits| {
            let dropped = |face: usize| bits[face / 8] >> (face % 8) & 1 != 0;
            if !(0..faces).any(dropped) {
                return None;
            }
            let mut kept_corners = Vec::new();
            let mut kept_faces = Vec::new();
            let mut at = 0u32;
            for (face, &size) in face_sizes.iter().enumerate() {
                let end = at + u32::from(size);
                if !dropped(face) {
                    kept_faces.push(face as u32);
                    kept_corners.extend(at..end);
                }
                at = end;
            }
            Some((kept_corners, kept_faces))
        });
        if let Some((kept_corners, kept_faces)) = &kept {
            face_sizes = select::<1, _>(&face_sizes, kept_faces);
            face_slots = select::<1, _>(&face_slots, kept_faces);
            corner_verts = select::<1, _>(&corner_verts, kept_corners);
            for (_, uv) in &mut uv_layers {
                *uv = select::<1, _>(uv, kept_corners);
            }
        }
        Some(EvalMeshTopology {
            face_sizes,
            corner_verts,
            face_slots,
            uv_layers,
            kept,
        })
    } else {
        if uv_count != 0 {
            return Err(r.err(format!("mesh '{name}' sends UVs without its topology")));
        }
        None
    };
    let attributes = read_attributes(r, attribute_count, |domain| match domain {
        EvalDomain::Point => Some(vertices),
        EvalDomain::Corner => Some(corners),
        EvalDomain::Face => Some(faces),
        EvalDomain::Strand => None,
    })?;
    let extras = read_extras(r)?;
    if let Some(col) = &extras.collider_info
        && !col.face_groups.is_empty()
        && col.face_groups.len() != faces
    {
        return Err(r.err(format!(
            "mesh '{name}' COL1 face_groups has {} entries, expected {faces}",
            col.face_groups.len()
        )));
    }
    let mut mesh = EvalMesh {
        name,
        topology_hash,
        flat: flags & MESH_FLAT != 0,
        hidden: flags & MESH_HIDDEN != 0,
        collider: flags & MESH_COLLIDER != 0,
        color_rgba,
        roughness,
        metallic,
        subdiv_viewport,
        subdiv_render,
        materials,
        positions,
        normals,
        topology,
        attributes,
        sim: extras.sim,
        link: extras.link,
        bind: extras.bind,
        collider_info: extras.collider_info,
        solid: extras.solid,
    };
    mesh.apply_mask();
    Ok(mesh)
}

fn read_curves(r: &mut Reader<'_>) -> NativeExtResult<EvalCurves> {
    let flags = r.u32()?;
    let topology_hash = r.u64()?;
    let points = r.count()?;
    let strands = r.count()?;
    let attribute_count = r.count()?;
    let color_rgba = r.take(4)?.try_into().unwrap();
    let roughness = r.f32()?;
    let name = r.str()?;
    if name.is_empty() {
        return Err(r.err("curves without a name"));
    }
    let material = r.str()?;
    let positions = r.floats::<3>(points)?;
    let radii = if flags & (CURVES_TOPOLOGY | CURVES_RADIUS) != 0 {
        let radii: Vec<f32> = r.floats::<1>(points)?.into_iter().flatten().collect();
        if radii.iter().any(|&v| v < 0.) {
            return Err(r.err(format!("curves '{name}' have a negative radius")));
        }
        Some(radii)
    } else {
        None
    };
    let topology = if flags & CURVES_TOPOLOGY != 0 {
        let offsets = r.u32s(
            strands
                .checked_add(1)
                .ok_or_else(|| r.err("strand count overflow"))?,
        )?;
        if offsets[0] != 0
            || offsets[strands] as usize != points
            || offsets.windows(2).any(|w| w[1] < w[0] || w[1] - w[0] < 2)
        {
            return Err(r.err(format!("curves '{name}' have invalid strand offsets")));
        }
        let surface_uv = if flags & CURVES_SURFACE_UV != 0 {
            Some(r.floats::<2>(strands)?)
        } else {
            None
        };
        Some(EvalCurvesTopology {
            offsets,
            surface_uv,
        })
    } else {
        None
    };
    let attributes = read_attributes(r, attribute_count, |domain| match domain {
        EvalDomain::Point => Some(points),
        EvalDomain::Strand => Some(strands),
        EvalDomain::Corner | EvalDomain::Face => None,
    })?;
    let extras = read_extras(r)?;
    Ok(EvalCurves {
        name,
        topology_hash,
        hidden: flags & CURVES_HIDDEN != 0,
        color_rgba,
        roughness,
        material,
        positions,
        radii,
        topology,
        attributes,
        sim: extras.sim,
        link: extras.link,
    })
}

fn upgrade(mesh: EvalMeshV2) -> EvalMesh {
    let faces = mesh.triangles.len();
    let uv_layers = mesh
        .uvs
        .map(|uvs| {
            let corners = mesh.triangles.iter().flatten().map(|&v| uvs[v as usize]).collect();
            vec![("UVMap".to_owned(), corners)]
        })
        .unwrap_or_default();
    EvalMesh {
        name: mesh.name,
        topology_hash: 0,
        flat: false,
        hidden: false,
        collider: false,
        color_rgba: mesh.color_rgba,
        roughness: mesh.roughness,
        metallic: mesh.metallic,
        subdiv_viewport: 0,
        subdiv_render: 0,
        materials: Vec::new(),
        positions: mesh.positions,
        normals: mesh.normals.map(EvalNormals::Point),
        topology: Some(EvalMeshTopology {
            face_sizes: vec![3; faces],
            corner_verts: mesh.triangles.into_iter().flatten().collect(),
            face_slots: vec![0; faces],
            uv_layers,
            kept: None,
        }),
        attributes: Vec::new(),
        sim: None,
        link: None,
        bind: None,
        collider_info: None,
        solid: None,
    }
}

/// Decode evaluator output of either supported version into the version 3 shape.
pub fn decode_eval(bytes: &[u8]) -> NativeExtResult<EvalOutput> {
    let mut r = Reader::new(bytes, "BEV2");
    let magic = r.u32()?;
    if magic != MAGIC_EVAL_V2 {
        return Err(r.err(format!("bad magic 0x{magic:08x}")));
    }
    let version = r.u16()?;
    if version == 2 {
        let old = decode_eval_v2(bytes)?;
        return Ok(EvalOutput {
            flags: old.flags,
            eval_ns: old.eval_ns,
            meshes: old.meshes.into_iter().map(upgrade).collect(),
            curves: Vec::new(),
            bones: old.bones,
            metrics: Vec::new(),
            export_blob: old.export_blob,
        });
    }
    if version != 3 {
        return Err(r.err(format!("unsupported version {version}")));
    }
    let flags = r.u16()?;
    let eval_ns = r.u64()?;
    let counts = [r.count()?, r.count()?, r.count()?, r.count()?];
    let export_bytes = r.count()?;
    r.u32()?;
    let mut out = EvalOutput {
        flags,
        eval_ns,
        ..EvalOutput::default()
    };
    for _ in 0..counts[0] {
        out.meshes.push(read_mesh(&mut r.record()?)?);
    }
    for _ in 0..counts[1] {
        out.curves.push(read_curves(&mut r.record()?)?);
    }
    for index in 0..counts[2] {
        let mut b = r.record()?;
        let name = b.str()?;
        let parent_idx = b.u32()? as i32;
        if parent_idx < -1 || parent_idx >= counts[2] as i32 || parent_idx == index as i32 {
            return Err(b.err(format!("bone '{name}' has an invalid parent")));
        }
        out.bones.push(EvalBoneV2 {
            name,
            parent_idx,
            head: b.floats::<3>(1)?[0],
            tail: b.floats::<3>(1)?[0],
            world_mat3x4: b.floats::<12>(1)?[0],
        });
    }
    for _ in 0..counts[3] {
        let mut m = r.record()?;
        out.metrics.push((m.str()?, m.f32()?));
    }
    out.export_blob = r.take(export_bytes)?.to_vec();
    r.finish()?;
    let mut names = std::collections::HashSet::new();
    for name in out
        .meshes
        .iter()
        .map(|m| &m.name)
        .chain(out.curves.iter().map(|c| &c.name))
    {
        if !names.insert(name) {
            return Err(r.err(format!("two parts are named '{name}'")));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ChannelKind {
    Float = 0,
    Vec3 = 1,
    Quat = 2,
    Int = 3,
    Clip = 4,
}

impl ChannelKind {
    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Float,
            1 => Self::Vec3,
            2 => Self::Quat,
            3 => Self::Int,
            4 => Self::Clip,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelValue {
    pub name_hash: u64,
    pub kind: ChannelKind,
    pub v: [f32; 4],
    pub id: u32,
    pub previous_id: u32,
}

/// FNV-1a 64, the channel name key in `BCI1`.
pub fn channel_hash(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

pub fn encode_inputs(frame: f32, fps: f32, channels: &[ChannelValue], resident: &[u64]) -> Vec<u8> {
    encode_inputs_ex(frame, fps, channels, resident, None)
}

/// Encode `BCI1` inputs; when `world` is given the object-to-world row-major 3x4
/// follows the resident hashes and `BA_INPUTS_PLACED` is set in the flags.
pub fn encode_inputs_ex(
    frame: f32,
    fps: f32,
    channels: &[ChannelValue],
    resident: &[u64],
    world: Option<[f32; 12]>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        24 + channels.len() * 40 + resident.len() * 8 + if world.is_some() { 48 } else { 0 },
    );
    out.extend(MAGIC_INPUTS_V1.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    let flags = if world.is_some() { BA_INPUTS_PLACED as u16 } else { 0 };
    out.extend(flags.to_le_bytes());
    out.extend(frame.to_le_bytes());
    out.extend(fps.to_le_bytes());
    out.extend((channels.len() as u32).to_le_bytes());
    out.extend((resident.len() as u32).to_le_bytes());
    for c in channels {
        out.extend(c.name_hash.to_le_bytes());
        out.extend((c.kind as u32).to_le_bytes());
        out.extend(0u32.to_le_bytes());
        for v in c.v {
            out.extend(v.to_le_bytes());
        }
        out.extend(c.id.to_le_bytes());
        out.extend(c.previous_id.to_le_bytes());
    }
    for hash in resident {
        out.extend(hash.to_le_bytes());
    }
    if let Some(world) = world {
        for v in world {
            out.extend(v.to_le_bytes());
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub struct LibraryItem {
    pub id: String,
    pub label: String,
    pub category: String,
    pub tags: Vec<String>,
    /// 0 none, 1 PNG, 2 RGBA8.
    pub thumb_format: u32,
    pub thumb_size: [u32; 2],
    pub thumb: Vec<u8>,
}

pub fn decode_library(bytes: &[u8]) -> NativeExtResult<Vec<LibraryItem>> {
    let mut r = Reader::new(bytes, "BLB1");
    let magic = r.u32()?;
    let version = r.u16()?;
    r.u16()?;
    if magic != MAGIC_LIBRARY_V1 || version != 1 {
        return Err(r.err(format!("bad magic 0x{magic:08x} or version {version}")));
    }
    let count = r.count()?;
    let mut items: Vec<LibraryItem> = Vec::new();
    let mut ids = std::collections::HashSet::new();
    for _ in 0..count {
        let mut i = r.record()?;
        let id = i.str()?;
        if id.is_empty() || !ids.insert(id.clone()) {
            return Err(i.err(format!("missing or repeated item id '{id}'")));
        }
        let label = i.str()?;
        let category = i.str()?;
        let tag_count = i.count()?;
        let mut tags = Vec::new();
        for _ in 0..tag_count {
            tags.push(i.str()?);
        }
        let thumb_format = i.u32()?;
        let thumb_size = [i.u32()?, i.u32()?];
        let size = i.count()?;
        let thumb = i.take(size)?.to_vec();
        let pixels = u64::from(thumb_size[0]) * u64::from(thumb_size[1]);
        let valid = match thumb_format {
            0 => thumb.is_empty(),
            1 => thumb.starts_with(b"\x89PNG\r\n\x1a\n"),
            2 => pixels.checked_mul(4) == Some(thumb.len() as u64),
            _ => false,
        };
        if !valid {
            return Err(i.err(format!("item '{id}' has an invalid thumbnail")));
        }
        items.push(LibraryItem {
            id,
            label,
            category,
            tags,
            thumb_format,
            thumb_size,
            thumb,
        });
    }
    r.finish()?;
    Ok(items)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApplyChannel {
    pub name: String,
    pub kind: ChannelKind,
    pub v: [f32; 4],
    pub id: u32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ApplyResult {
    pub state: Option<Vec<u8>>,
    pub channels: Vec<ApplyChannel>,
}

pub fn decode_apply(bytes: &[u8]) -> NativeExtResult<ApplyResult> {
    let mut r = Reader::new(bytes, "BLA1");
    let magic = r.u32()?;
    let version = r.u16()?;
    let flags = r.u16()?;
    if magic != MAGIC_APPLY_V1 || version != 1 {
        return Err(r.err(format!("bad magic 0x{magic:08x} or version {version}")));
    }
    let state_bytes = r.count()?;
    let channel_count = r.count()?;
    let state = r.take(state_bytes)?.to_vec();
    r.align()?;
    let mut channels = Vec::new();
    for _ in 0..channel_count {
        let mut c = r.record()?;
        let name = c.str()?;
        let code = c.u32()?;
        let kind = ChannelKind::from_code(code)
            .filter(|_| !name.is_empty())
            .ok_or_else(|| c.err(format!("channel '{name}' has unknown kind {code}")))?;
        channels.push(ApplyChannel {
            name,
            kind,
            v: c.floats::<4>(1)?[0],
            id: c.u32()?,
        });
    }
    r.finish()?;
    Ok(ApplyResult {
        state: (flags & 1 != 0).then_some(state),
        channels,
    })
}