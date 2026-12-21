use crate::det::DetHashMap;
use std::collections::BTreeMap;
type EdgeUses = BTreeMap<(u32, u32), Vec<(usize, u32, u32)>>;

use crate::{Engine, Mesh, Result, Topology, Vec2, Vec3, Vec4, bail, check_size, ensure};

const NONE_INDEX: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BevelMode {
    Edges,
    Vertices,
}

#[derive(Clone, Debug)]
pub struct Bevel {
    pub width: f32,
    pub segments: u32,
    pub mode: BevelMode,
}

impl Default for Bevel {
    fn default() -> Self {
        Self {
            width: 0.1,
            segments: 1,
            mode: BevelMode::Edges,
        }
    }
}

impl Bevel {
    pub fn edges(width: f32, segments: u32) -> Self {
        Self {
            width,
            segments,
            mode: BevelMode::Edges,
        }
    }

    pub fn vertices(width: f32, segments: u32) -> Self {
        Self {
            width,
            segments,
            mode: BevelMode::Vertices,
        }
    }

    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        ensure!(
            self.width.is_finite() && self.width > 0.0,
            "bevel width must be finite and positive"
        );
        ensure!(
            (1..=1000).contains(&self.segments),
            "bevel segments must be between 1 and 1000"
        );

        let orig_n = m.vertex_count();
        let face_count = m.topology.face_count();
        if orig_n == 0 || face_count == 0 {
            return Ok(m.clone());
        }

        ensure!(
            m.uvs.len() == orig_n,
            "bevel requires a full-length uv buffer"
        );
        ensure!(
            m.materials.len() == face_count && m.smooth.len() == face_count,
            "bevel requires per-face material and smooth buffers"
        );

        let faces: Vec<&[u32]> = m.topology.faces().collect();
        ensure!(faces.len() == face_count, "inconsistent topology");
        for face in &faces {
            ensure!(
                face.len() >= 3,
                "bevel requires faces with at least three vertices"
            );
            for &v in *face {
                ensure!((v as usize) < orig_n, "bevel topology index out of range");
            }
        }

        check_size(m.topology.indices.len() * (self.segments as usize + 1))?;
        let mut insts: Vec<BevelInst> = Vec::new();
        let mut faces_out: Vec<Vec<u32>> = Vec::new();
        let mut face_src: Vec<u32> = Vec::new();

        match self.mode {
            BevelMode::Edges => build_edge_mode(
                &faces,
                orig_n,
                self.width,
                self.segments,
                &mut insts,
                &mut faces_out,
                &mut face_src,
            )?,
            BevelMode::Vertices => build_vertex_mode(
                &faces,
                self.width,
                self.segments,
                &mut insts,
                &mut faces_out,
                &mut face_src,
            )?,
        }

        ensure!(
            !insts.is_empty() && !faces_out.is_empty(),
            "bevel produced no geometry"
        );
        check_size(insts.len())?;

        let total_indices: usize = faces_out
            .iter()
            .try_fold(0usize, |sum, f| sum.checked_add(f.len()))
            .ok_or_else(|| anyhow::anyhow!("bevel topology index count overflow"))?;
        check_size(total_indices)?;

        let n = insts.len();
        let (positions, uvs) = if e.is_gpu() {
            let inst_buf = e.upload(&insts)?;
            let positions = e.alloc::<Vec4>(n)?;
            let pos_wgsl = match self.mode {
                BevelMode::Edges => EDGE_POS_WGSL,
                BevelMode::Vertices => VERTEX_POS_WGSL,
            };
            e.dispatch(
                "bevel_positions",
                pos_wgsl,
                n,
                &[&m.positions, &inst_buf, &positions],
            )?;

            let uvs = e.alloc::<Vec2>(n)?;
            let uv_wgsl = match self.mode {
                BevelMode::Edges => EDGE_UV_WGSL,
                BevelMode::Vertices => VERTEX_UV_WGSL,
            };
            e.dispatch(
                "bevel_uvs",
                uv_wgsl,
                n,
                &[&m.positions, &m.uvs, &inst_buf, &uvs],
            )?;
            (positions, uvs)
        } else {
            let src_pos = m.positions.cpu()?;
            let src_uv = m.uvs.cpu()?;
            let mut pos = Vec::with_capacity(n);
            let mut uvs_out = Vec::with_capacity(n);
            match self.mode {
                BevelMode::Edges => {
                    for inst in &insts {
                        pos.push(eval_edge_pos(inst, src_pos));
                        uvs_out.push(eval_edge_uv(inst, src_uv));
                    }
                }
                BevelMode::Vertices => {
                    for inst in &insts {
                        pos.push(eval_vertex_pos(inst, src_pos));
                        uvs_out.push(eval_vertex_uv(inst, src_pos, src_uv));
                    }
                }
            }
            (e.upload(&pos)?, e.upload(&uvs_out)?)
        };

        let mut topology = Topology::default();
        for face in &faces_out {
            topology.push(face);
        }
        let materials = crate::gather(e, &m.materials, &face_src)?;
        let smooth = crate::gather(e, &m.smooth, &face_src)?;
        Mesh::from_parts(e, positions, uvs, topology, materials, smooth)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BevelInst {
    a0: u32,
    a1: u32,
    a2: u32,
    b0: u32,
    b1: u32,
    b2: u32,
    t: f32,
    w: f32,
    p0: u32,
    p1: u32,
}

impl BevelInst {
    fn single(prev: u32, cur: u32, next: u32, width: f32) -> Self {
        Self {
            a0: prev,
            a1: cur,
            a2: next,
            b0: NONE_INDEX,
            b1: 0,
            b2: 0,
            t: 0.0,
            w: width,
            p0: 0,
            p1: 0,
        }
    }

    fn row(ca: (u32, u32, u32), cb: (u32, u32, u32), t: f32, width: f32) -> Self {
        Self {
            a0: ca.0,
            a1: ca.1,
            a2: ca.2,
            b0: cb.0,
            b1: cb.1,
            b2: cb.2,
            t,
            w: width,
            p0: 0,
            p1: 0,
        }
    }

    fn vertex_point(v: u32, neighbor: u32, width: f32) -> Self {
        Self {
            a0: v,
            a1: neighbor,
            a2: 0,
            b0: NONE_INDEX,
            b1: 0,
            b2: 0,
            t: 0.0,
            w: width,
            p0: 0,
            p1: 0,
        }
    }
}

fn corner_info(face: &[u32], v: u32) -> Result<(u32, u32, u32)> {
    let n = face.len();
    for i in 0..n {
        if face[i] == v {
            return Ok((face[(i + n - 1) % n], v, face[(i + 1) % n]));
        }
    }
    bail!("bevel corner lookup failed")
}

fn build_edge_mode(
    faces: &[&[u32]],
    vertex_count: usize,
    width: f32,
    segments: u32,
    insts: &mut Vec<BevelInst>,
    faces_out: &mut Vec<Vec<u32>>,
    face_src: &mut Vec<u32>,
) -> Result<()> {
    let mut edge_occ = EdgeUses::new();
    let mut seen = vec![0u32; vertex_count];
    let mut generation = 0u32;
    for (fi, face) in faces.iter().enumerate() {
        generation = generation.wrapping_add(1);
        let n = face.len();
        for i in 0..n {
            let a = face[i];
            if seen[a as usize] == generation {
                bail!("bevel requires simple faces without repeated vertices");
            }
            seen[a as usize] = generation;
            let b = face[(i + 1) % n];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_occ.entry(key).or_default().push((fi, a, b));
        }
    }

    for occ in edge_occ.values() {
        if occ.len() != 2 {
            bail!("bevel edge mode requires manifold edges");
        }
        let (_, a, b) = occ[0];
        let (_, c, d) = occ[1];
        if a != d || b != c {
            bail!("bevel requires consistently oriented manifold edges");
        }
    }
    let mut corner_id: DetHashMap<(usize, u32), u32> = DetHashMap::default();
    for (fi, face) in faces.iter().enumerate() {
        let n = face.len();
        let mut inset_face = Vec::with_capacity(n);
        for i in 0..n {
            let prev = face[(i + n - 1) % n];
            let cur = face[i];
            let next = face[(i + 1) % n];
            let id = insts.len() as u32;
            insts.push(BevelInst::single(prev, cur, next, width));
            if corner_id.insert((fi, cur), id).is_some() {
                bail!("bevel requires simple faces");
            }
            inset_face.push(id);
        }
        faces_out.push(inset_face);
        face_src.push(fi as u32);
    }

    for occ in edge_occ.values() {
        let (fa, u, v) = occ[0];
        let fb = occ[1].0;

        let a_u = corner_id[&(fa, u)];
        let a_v = corner_id[&(fa, v)];
        let b_v = corner_id[&(fb, v)];
        let b_u = corner_id[&(fb, u)];

        let mut urow = Vec::with_capacity(segments as usize + 1);
        let mut vrow = Vec::with_capacity(segments as usize + 1);
        urow.push(a_u);
        vrow.push(a_v);

        let ca_u = corner_info(faces[fa], u)?;
        let cb_u = corner_info(faces[fb], u)?;
        let ca_v = corner_info(faces[fa], v)?;
        let cb_v = corner_info(faces[fb], v)?;

        for r in 1..segments {
            let t = r as f32 / segments as f32;
            let iu = insts.len() as u32;
            insts.push(BevelInst::row(ca_u, cb_u, t, width));
            let iv = insts.len() as u32;
            insts.push(BevelInst::row(ca_v, cb_v, t, width));
            urow.push(iu);
            vrow.push(iv);
        }

        urow.push(b_u);
        vrow.push(b_v);

        for r in 0..segments as usize {
            faces_out.push(vec![vrow[r], urow[r], urow[r + 1], vrow[r + 1]]);
            face_src.push(fa as u32);
        }
    }

    cap(faces_out, face_src)
}

// Remaining open edges form the per-vertex caps. Trace the reversed
// boundary, including all intermediate profile points, in stable ID order.
fn cap(faces: &mut Vec<Vec<u32>>, src: &mut Vec<u32>) -> Result<()> {
    let mut edges = BTreeMap::new();
    for (face, &owner) in faces.iter().zip(src.iter()) {
        for (a, b) in face
            .iter()
            .copied()
            .zip(face.iter().copied().cycle().skip(1))
        {
            if edges.remove(&(b, a)).is_none() {
                ensure!(
                    edges.insert((a, b), owner).is_none(),
                    "inconsistent bevel winding"
                );
            }
        }
    }
    let mut next = BTreeMap::new();
    for ((a, b), owner) in edges {
        ensure!(
            next.insert(b, (a, owner)).is_none(),
            "non-manifold bevel vertex"
        );
    }
    while let Some((&first, &(_, owner))) = next.first_key_value() {
        let mut poly = vec![];
        let mut v = first;
        loop {
            poly.push(v);
            v = next
                .remove(&v)
                .ok_or_else(|| crate::anyhow!("open bevel boundary"))?
                .0;
            if v == first {
                break;
            }
        }
        ensure!(poly.len() >= 3, "degenerate bevel cap");
        faces.push(poly);
        src.push(owner);
    }
    Ok(())
}

fn build_vertex_mode(
    faces: &[&[u32]],
    width: f32,
    segments: u32,
    insts: &mut Vec<BevelInst>,
    faces_out: &mut Vec<Vec<u32>>,
    face_src: &mut Vec<u32>,
) -> Result<()> {
    let mut point_id: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    for (fi, face) in faces.iter().enumerate() {
        let n = face.len();
        let mut poly = Vec::new();
        for (i, &a) in face.iter().enumerate() {
            let prev = face[(i + n - 1) % n];
            let next = face[(i + 1) % n];
            for s in 0..=segments {
                let id = if s == 0 || s == segments {
                    let neighbor = if s == 0 { prev } else { next };
                    *point_id.entry((a, neighbor)).or_insert_with(|| {
                        insts.push(BevelInst::vertex_point(a, neighbor, width));
                        insts.len() as u32 - 1
                    })
                } else {
                    let mut inst = BevelInst::vertex_point(a, prev, width);
                    inst.b0 = next;
                    inst.t = s as f32 / segments as f32;
                    insts.push(inst);
                    insts.len() as u32 - 1
                };
                poly.push(id);
            }
        }
        faces_out.push(poly);
        face_src.push(fi as u32);
    }
    cap(faces_out, face_src)
}

fn inset_cpu(prev: Vec3, cur: Vec3, next: Vec3, width: f32) -> Vec3 {
    let e_in = cur - prev;
    let e_out = next - cur;
    let face_n = e_in.cross(e_out);
    let fn_len = face_n.length();
    if fn_len < 1e-8 {
        return cur;
    }
    let unit_n = face_n / fn_len;
    let l1 = e_in.length();
    let l2 = e_out.length();
    if l1 < 1e-8 || l2 < 1e-8 {
        return cur;
    }
    let d1 = e_in / l1;
    let d2 = e_out / l2;
    let n1 = unit_n.cross(d1).normalize();
    let n2 = unit_n.cross(d2).normalize();
    let p1 = cur + n1 * width;
    let p2 = cur + n2 * width;
    let denom = d1.cross(d2).dot(unit_n);
    let mut out;
    if denom.abs() > 1e-6 {
        let tval = (p2 - p1).cross(d2).dot(unit_n) / denom;
        out = p1 + d1 * tval;
    } else {
        out = cur + (n1 + n2) * width;
    }
    let delta = out - cur;
    let max_len = (width * 4.0).max(1e-6);
    let dl = delta.length();
    if dl > max_len {
        out = cur + delta * (max_len / dl);
    }
    out
}

fn eval_edge_pos(inst: &BevelInst, src: &[Vec4]) -> Vec4 {
    let pa = inset_cpu(
        src[inst.a0 as usize].truncate(),
        src[inst.a1 as usize].truncate(),
        src[inst.a2 as usize].truncate(),
        inst.w,
    );
    let mut p = pa;
    if inst.b0 != NONE_INDEX {
        let pb = inset_cpu(
            src[inst.b0 as usize].truncate(),
            src[inst.b1 as usize].truncate(),
            src[inst.b2 as usize].truncate(),
            inst.w,
        );
        let ctrl = src[inst.a1 as usize].truncate();
        p = pa.lerp(ctrl, inst.t).lerp(ctrl.lerp(pb, inst.t), inst.t);
    }
    Vec4::new(p.x, p.y, p.z, 1.0)
}

fn eval_vertex_pos(inst: &BevelInst, src: &[Vec4]) -> Vec4 {
    let a = src[inst.a0 as usize].truncate();
    let b = src[inst.a1 as usize].truncate();
    let d = b - a;
    let len = d.length();
    let f = if len > 1e-7 {
        (inst.w / len).clamp(0.0, 0.45)
    } else {
        0.0
    };
    let mut p = a + d * f;
    if inst.b0 != NONE_INDEX {
        let delta = src[inst.b0 as usize].truncate() - a;
        let end = a + delta * (inst.w / delta.length().max(1e-7)).min(0.45);
        p = p.lerp(a, inst.t).lerp(a.lerp(end, inst.t), inst.t);
    }
    Vec4::new(p.x, p.y, p.z, 1.0)
}

fn eval_edge_uv(inst: &BevelInst, uv: &[Vec2]) -> Vec2 {
    let base = uv[inst.a1 as usize];
    if inst.b0 != NONE_INDEX {
        let other = uv[inst.b1 as usize];
        base + (other - base) * inst.t
    } else {
        base
    }
}

fn eval_vertex_uv(inst: &BevelInst, pos: &[Vec4], uv: &[Vec2]) -> Vec2 {
    let a3 = pos[inst.a0 as usize].truncate();
    let b3 = pos[inst.a1 as usize].truncate();
    let len = (b3 - a3).length();
    let f = if len > 1e-7 {
        (inst.w / len).clamp(0.0, 0.45)
    } else {
        0.0
    };
    let a = uv[inst.a0 as usize];
    let b = uv[inst.a1 as usize];
    let start = a + (b - a) * f;
    if inst.b0 == NONE_INDEX {
        return start;
    }
    let dl = (pos[inst.b0 as usize].truncate() - a3).length();
    let end = a.lerp(uv[inst.b0 as usize], (inst.w / dl.max(1e-7)).min(0.45));
    start.lerp(a, inst.t).lerp(a.lerp(end, inst.t), inst.t)
}

const EDGE_POS_WGSL: &str = r#"
struct BevelInst {
    a0: u32, a1: u32, a2: u32,
    b0: u32, b1: u32, b2: u32,
    t: f32, w: f32,
    p0: u32, p1: u32,
};

@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> insts: array<BevelInst>;
@group(0) @binding(2) var<storage, read_write> dst_pos: array<vec4<f32>>;

fn inset_pos(prev_p: vec3<f32>, cur_p: vec3<f32>, next_p: vec3<f32>, width: f32) -> vec3<f32> {
    let e_in = cur_p - prev_p;
    let e_out = next_p - cur_p;
    let face_n = cross(e_in, e_out);
    let fn_len = length(face_n);
    if (fn_len < 1.0e-8) { return cur_p; }
    let unit_n = face_n / fn_len;
    let d1 = normalize(e_in);
    let d2 = normalize(e_out);
    let n1 = normalize(cross(unit_n, d1));
    let n2 = normalize(cross(unit_n, d2));
    let p1 = cur_p + width * n1;
    let p2 = cur_p + width * n2;
    let denom = dot(cross(d1, d2), unit_n);
    var out_p = p1;
    if (abs(denom) > 1.0e-6) {
        let tval = dot(cross(p2 - p1, d2), unit_n) / denom;
        out_p = p1 + tval * d1;
    } else {
        out_p = cur_p + width * (n1 + n2);
    }
    let delta = out_p - cur_p;
    let max_len = max(width * 4.0, 1.0e-6);
    let dl = length(delta);
    if (dl > max_len) { out_p = cur_p + delta * (max_len / dl); }
    return out_p;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&dst_pos)) { return; }
    let inst = insts[idx];
    let pa = inset_pos(
        src_pos[inst.a0].xyz,
        src_pos[inst.a1].xyz,
        src_pos[inst.a2].xyz,
        inst.w
    );
    var p = pa;
    if (inst.b0 != 0xffffffffu) {
        let pb = inset_pos(
            src_pos[inst.b0].xyz,
            src_pos[inst.b1].xyz,
            src_pos[inst.b2].xyz,
            inst.w
        );
        let ctrl=src_pos[inst.a1].xyz; p=mix(mix(pa,ctrl,inst.t),mix(ctrl,pb,inst.t),inst.t);
    }
    dst_pos[idx] = vec4<f32>(p, 1.0);
}
"#;

const VERTEX_POS_WGSL: &str = r#"
struct BevelInst {
    a0: u32, a1: u32, a2: u32,
    b0: u32, b1: u32, b2: u32,
    t: f32, w: f32,
    p0: u32, p1: u32,
};

@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> insts: array<BevelInst>;
@group(0) @binding(2) var<storage, read_write> dst_pos: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&dst_pos)) { return; }
    let inst = insts[idx];
    let a = src_pos[inst.a0].xyz;
    let b = src_pos[inst.a1].xyz;
    let d = b - a;
    let len = length(d);
    var f = 0.0;
    if (len > 1.0e-7) { f = clamp(inst.w / len, 0.0, 0.45); }
    var p=mix(a,b,f);
    if inst.b0!=0xffffffffu {let delta=src_pos[inst.b0].xyz-a;let end=a+delta*min(inst.w/max(length(delta),1e-7),0.45);p=mix(mix(p,a,inst.t),mix(a,end,inst.t),inst.t);}
    dst_pos[idx] = vec4<f32>(p, 1.0);
}
"#;

const EDGE_UV_WGSL: &str = r#"
struct BevelInst {
    a0: u32, a1: u32, a2: u32,
    b0: u32, b1: u32, b2: u32,
    t: f32, w: f32,
    p0: u32, p1: u32,
};

@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_uv: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> insts: array<BevelInst>;
@group(0) @binding(3) var<storage, read_write> dst_uv: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&dst_uv)) { return; }
    let inst = insts[idx];
    if inst.a1 >= arrayLength(&src_pos) {return;}
    var uv = src_uv[inst.a1];
    if (inst.b0 != 0xffffffffu) {
        uv = mix(src_uv[inst.a1], src_uv[inst.b1], inst.t);
    }
    dst_uv[idx] = uv;
}
"#;

const VERTEX_UV_WGSL: &str = r#"
struct BevelInst {
    a0: u32, a1: u32, a2: u32,
    b0: u32, b1: u32, b2: u32,
    t: f32, w: f32,
    p0: u32, p1: u32,
};

@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_uv: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> insts: array<BevelInst>;
@group(0) @binding(3) var<storage, read_write> dst_uv: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&dst_uv)) { return; }
    let inst = insts[idx];
    let a3 = src_pos[inst.a0].xyz;
    let b3 = src_pos[inst.a1].xyz;
    let len = length(b3 - a3);
    var f = 0.0;
    if (len > 1.0e-7) { f = clamp(inst.w / len, 0.0, 0.45); }
    let a=src_uv[inst.a0];
    var uv=mix(a,src_uv[inst.a1],f);
    if inst.b0!=0xffffffffu {let dl=length(src_pos[inst.b0].xyz-a3);let end=mix(a,src_uv[inst.b0],min(inst.w/max(dl,1e-7),0.45));uv=mix(mix(uv,a,inst.t),mix(a,end,inst.t),inst.t);}
    dst_uv[idx]=uv;
}
"#;
