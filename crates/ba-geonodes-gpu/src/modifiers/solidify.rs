use crate::det::DetHashMap;

use crate::{Buf, Engine, Mesh, Result, Topology, Vec2, Vec3, Vec4, bail, check_size, ensure};

#[derive(Clone, Debug)]
pub struct Solidify {
    pub thickness: f32,
    pub offset: f32,
    pub rim: bool,
}

impl Solidify {
    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        self.apply_with_flip(e, m, false)
    }

    /// Solidify with Blender's MOD_SOLIDIFY_FLIP layer assignment.
    pub fn apply_flipped(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        self.apply_with_flip(e, m, true)
    }

    pub fn apply_with_flip(&self, e: &Engine, m: &Mesh, flip: bool) -> Result<Mesh> {
        ensure!(
            self.thickness.is_finite(),
            "solidify thickness must be finite"
        );
        ensure!(self.offset.is_finite(), "solidify offset must be finite");

        let outer_shift = self.thickness * (0.5 + 0.5 * self.offset);
        let inner_shift = self.thickness * (0.5 - 0.5 * self.offset);
        ensure!(
            outer_shift.is_finite() && inner_shift.is_finite(),
            "solidify shell offset overflow"
        );
        // Blender's MOD_solidify_extrude.cc assigns the larger signed offset
        // to the original face layer and the smaller one to the flipped
        // copied layer. For positive thickness this is the outer/inner pair;
        // an inverted (negative) thickness swaps which shell moves outward.
        let ofs_orig = -inner_shift;
        let ofs_new = outer_shift;
        let (high, low) = if ofs_new >= ofs_orig {
            (ofs_new, ofs_orig)
        } else {
            (ofs_orig, ofs_new)
        };
        let (first_shift, second_shift) = if flip { (low, high) } else { (high, low) };

        let v = m.vertex_count();
        ensure!(m.positions.len() == v, "positions length mismatch");
        if v == 0 {
            return Ok(m.clone());
        }
        ensure!(m.normals.len() == v, "normals length mismatch");
        ensure!(v <= u32::MAX as usize, "too many vertices");
        ensure!(v <= usize::MAX / 2, "too many vertices");

        let out_len = v * 2;
        check_size(out_len)?;

        let (topology, face_ids) = build_shell_topology(m, v, 0, v as u32, self.rim)?;
        let positions = compute_solidify_positions(e, m, v, out_len, first_shift, second_shift)?;
        let uvs = duplicate_uvs(e, m, v, out_len)?;
        let original_faces = m.topology.face_count();
        let materials = copy_face_attr(e, &m.materials, original_faces, &face_ids)?;
        let smooth = copy_face_attr(e, &m.smooth, original_faces, &face_ids)?;

        Mesh::from_parts(e, positions, uvs, topology, materials, smooth)
    }

    pub fn extrude(e: &Engine, m: &Mesh, offset: Vec3) -> Result<Mesh> {
        ensure!(
            offset.x.is_finite() && offset.y.is_finite() && offset.z.is_finite(),
            "extrude offset must be finite"
        );

        let v = m.vertex_count();
        ensure!(m.positions.len() == v, "positions length mismatch");
        if v == 0 {
            return Ok(m.clone());
        }
        ensure!(v <= u32::MAX as usize, "too many vertices");
        ensure!(v <= usize::MAX / 2, "too many vertices");

        let out_len = v * 2;
        check_size(out_len)?;

        let (topology, face_ids) = build_shell_topology(m, v, v as u32, 0, true)?;
        let positions = compute_extrude_positions(e, m, v, out_len, offset)?;
        let uvs = duplicate_uvs(e, m, v, out_len)?;
        let original_faces = m.topology.face_count();
        let materials = copy_face_attr(e, &m.materials, original_faces, &face_ids)?;
        let smooth = copy_face_attr(e, &m.smooth, original_faces, &face_ids)?;

        Mesh::from_parts(e, positions, uvs, topology, materials, smooth)
    }
}

fn validate_indices(m: &Mesh, v: usize) -> Result<()> {
    for face in m.topology.faces() {
        for &idx in face {
            ensure!((idx as usize) < v, "topology index out of range");
        }
    }
    Ok(())
}

fn boundary_edges(m: &Mesh, v: usize) -> Result<Vec<(u32, u32, u32)>> {
    ensure!(
        m.topology.face_count() <= u32::MAX as usize,
        "too many faces"
    );
    let mut counts: DetHashMap<(u32, u32), u32> = DetHashMap::default();

    for face in m.topology.faces() {
        for &idx in face {
            ensure!((idx as usize) < v, "topology index out of range");
        }
        let n = face.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_default() += 1;
        }
    }

    let mut result = Vec::new();
    for (f, face) in m.topology.faces().enumerate() {
        let n = face.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            if counts.get(&key) == Some(&1) {
                result.push((a, b, f as u32));
            }
        }
    }
    Ok(result)
}

fn push_checked(topo: &mut Topology, face: &[u32]) -> Result<()> {
    const MAX_TOPOLOGY_INDICES: usize = 32_000_000;
    ensure!(
        topo.indices.len().saturating_add(face.len()) <= MAX_TOPOLOGY_INDICES,
        "solidify topology exceeds index limit"
    );
    topo.push(face);
    Ok(())
}

fn build_shell_topology(
    m: &Mesh,
    v: usize,
    layer_same: u32,
    layer_reversed: u32,
    rim: bool,
) -> Result<(Topology, Vec<u32>)> {
    let face_count = m.topology.face_count();
    ensure!(face_count <= u32::MAX as usize, "too many faces");

    let Some(double_faces) = face_count.checked_mul(2) else {
        bail!("too many faces");
    };
    if double_faces > 0 {
        check_size(double_faces)?;
    }

    let boundary = if rim {
        boundary_edges(m, v)?
    } else {
        validate_indices(m, v)?;
        Vec::new()
    };

    let Some(new_face_count) = double_faces.checked_add(boundary.len()) else {
        bail!("too many faces");
    };
    if new_face_count > 0 {
        check_size(new_face_count)?;
    }

    let mut topo = Topology::default();
    let mut face_ids = Vec::with_capacity(new_face_count);
    let mut tmp = Vec::new();

    for (f, face) in m.topology.faces().enumerate() {
        tmp.clear();
        tmp.extend(face.iter().map(|&i| layer_same + i));
        push_checked(&mut topo, &tmp)?;
        face_ids.push(f as u32);
    }

    for (f, face) in m.topology.faces().enumerate() {
        tmp.clear();
        tmp.extend(face.iter().rev().map(|&i| layer_reversed + i));
        push_checked(&mut topo, &tmp)?;
        face_ids.push(f as u32);
    }

    for &(a, b, f) in &boundary {
        let quad = [
            layer_same + a,
            layer_reversed + a,
            layer_reversed + b,
            layer_same + b,
        ];
        push_checked(&mut topo, &quad)?;
        face_ids.push(f);
    }

    Ok((topo, face_ids))
}

fn copy_face_attr(
    e: &Engine,
    attr: &Buf<u32>,
    original_faces: usize,
    face_ids: &[u32],
) -> Result<Buf<u32>> {
    if attr.is_empty() {
        return Ok(attr.clone());
    }
    ensure!(
        attr.len() == original_faces,
        "face attribute length mismatch"
    );
    crate::gather(e, attr, face_ids)
}

fn duplicate_uvs(e: &Engine, m: &Mesh, v: usize, out_len: usize) -> Result<Buf<Vec2>> {
    ensure!(m.uvs.is_empty() || m.uvs.len() == v, "uvs length mismatch");
    if m.uvs.is_empty() {
        let zeros = vec![Vec2::ZERO; out_len];
        return e.upload(&zeros);
    }

    ensure!(v <= u32::MAX as usize, "too many vertices");
    let mut ids = Vec::with_capacity(out_len);
    for i in 0..v {
        ids.push(i as u32);
    }
    for i in 0..v {
        ids.push(i as u32);
    }
    crate::gather(e, &m.uvs, &ids)
}

fn compute_solidify_positions(
    e: &Engine,
    m: &Mesh,
    v: usize,
    out_len: usize,
    first_shift: f32,
    second_shift: f32,
) -> Result<Buf<Vec4>> {
    if e.is_gpu() {
        let out = e.alloc::<Vec4>(out_len)?;
        let wgsl = solidify_wgsl(v, first_shift, second_shift);
        e.dispatch(
            "solidify_positions",
            &wgsl,
            v,
            &[&m.positions, &m.normals, &out],
        )?;
        Ok(out)
    } else {
        let positions = m.positions.cpu()?;
        let normals = m.normals.cpu()?;
        ensure!(
            positions.len() == v && normals.len() == v,
            "solidify input length mismatch"
        );

        let mut out = Vec::with_capacity(out_len);
        for i in 0..v {
            let p = positions[i].truncate();
            let n = normals[i].truncate();
            let q = p + n * first_shift;
            out.push(Vec4::new(q.x, q.y, q.z, 1.0));
        }
        for i in 0..v {
            let p = positions[i].truncate();
            let n = normals[i].truncate();
            let q = p + n * second_shift;
            out.push(Vec4::new(q.x, q.y, q.z, 1.0));
        }
        e.upload(&out)
    }
}

fn compute_extrude_positions(
    e: &Engine,
    m: &Mesh,
    v: usize,
    out_len: usize,
    offset: Vec3,
) -> Result<Buf<Vec4>> {
    if e.is_gpu() {
        let out = e.alloc::<Vec4>(out_len)?;
        let wgsl = extrude_wgsl(v, offset);
        e.dispatch("extrude_positions", &wgsl, v, &[&m.positions, &out])?;
        Ok(out)
    } else {
        let positions = m.positions.cpu()?;
        ensure!(positions.len() == v, "extrude input length mismatch");

        let mut out = Vec::with_capacity(out_len);
        for &p in positions {
            out.push(Vec4::new(p.x, p.y, p.z, 1.0));
        }
        for point in positions {
            let p = point.truncate() + offset;
            out.push(Vec4::new(p.x, p.y, p.z, 1.0));
        }
        e.upload(&out)
    }
}

fn wgsl_f32(x: f32) -> String {
    let mut s = format!("{x:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

fn solidify_wgsl(vertex_count: usize, first_shift: f32, second_shift: f32) -> String {
    format!(
        r#"const VERTEX_COUNT: u32 = {vertex_count}u;
const FIRST_SHIFT: f32 = {first};
const SECOND_SHIFT: f32 = {second};

@group(0) @binding(0) var<storage, read> src_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_positions: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    if (idx >= VERTEX_COUNT) {{
        return;
    }}
    let pos = src_positions[idx];
    let nrm = src_normals[idx];
    dst_positions[idx] = vec4<f32>(pos.xyz + nrm.xyz * FIRST_SHIFT, 1.0);
    dst_positions[idx + VERTEX_COUNT] = vec4<f32>(pos.xyz + nrm.xyz * SECOND_SHIFT, 1.0);
}}
"#,
        vertex_count = vertex_count,
        first = wgsl_f32(first_shift),
        second = wgsl_f32(second_shift),
    )
}

fn extrude_wgsl(vertex_count: usize, offset: Vec3) -> String {
    format!(
        r#"const VERTEX_COUNT: u32 = {vertex_count}u;
const OFFSET_X: f32 = {ox};
const OFFSET_Y: f32 = {oy};
const OFFSET_Z: f32 = {oz};

@group(0) @binding(0) var<storage, read> src_positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst_positions: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    if (idx >= VERTEX_COUNT) {{
        return;
    }}
    let pos = src_positions[idx];
    let offset_xyz = vec3<f32>(OFFSET_X, OFFSET_Y, OFFSET_Z);
    dst_positions[idx] = vec4<f32>(pos.xyz, 1.0);
    dst_positions[idx + VERTEX_COUNT] = vec4<f32>(pos.xyz + offset_xyz, 1.0);
}}
"#,
        vertex_count = vertex_count,
        ox = wgsl_f32(offset.x),
        oy = wgsl_f32(offset.y),
        oz = wgsl_f32(offset.z),
    )
}
