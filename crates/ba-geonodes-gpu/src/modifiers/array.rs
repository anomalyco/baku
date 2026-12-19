use crate::{
    Engine, Mat4, Mesh, Result, Topology, Vec2, Vec3, Vec4, anyhow, bail, check_size, ensure,
    gather,
};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Array {
    pub count: u32,
    pub constant: Vec3,
    pub relative: Vec3,
    pub object: Mat4,
    pub merge: Option<f32>,
}

const MAX_TOPOLOGY_INDICES: usize = 32 * 1024 * 1024;

const ARRAY_BOUNDS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> pos_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> bnd_out: array<vec4<f32>>;
var<workgroup> wg_lo: array<vec4<f32>, 64>;
var<workgroup> wg_hi: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = arrayLength(&pos_in);
    var lo = vec4<f32>(3.4028234e38, 3.4028234e38, 3.4028234e38, 1.0);
    var hi = vec4<f32>(-3.4028234e38, -3.4028234e38, -3.4028234e38, 1.0);
    var i = gid.x;
    while (i < n) {
        let p = pos_in[i];
        lo = min(lo, p);
        hi = max(hi, p);
        i = i + 64u;
    }
    wg_lo[lid.x] = lo;
    wg_hi[lid.x] = hi;
    workgroupBarrier();
    var stride = 32u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_lo[lid.x] = min(wg_lo[lid.x], wg_lo[lid.x + stride]);
            wg_hi[lid.x] = max(wg_hi[lid.x], wg_hi[lid.x + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) {
        bnd_out[0] = wg_lo[0];
        bnd_out[1] = wg_hi[0];
    }
}
"#;

impl Array {
    pub(crate) fn requires_coordinates(&self) -> bool {
        self.merge.is_some()
    }

    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        ensure!(self.count >= 1, "array count must be at least 1");
        ensure!(
            self.constant.is_finite(),
            "array constant offset must be finite"
        );
        ensure!(
            self.relative.is_finite(),
            "array relative offset must be finite"
        );
        let object = crate::affine(self.object)?;
        if let Some(merge) = self.merge {
            ensure!(
                merge.is_finite() && merge > 0.0,
                "array merge threshold must be positive and finite"
            );
        }
        if self.merge.is_some() && e.is_gpu() {
            bail!("Array merge requires CPU topology planning; use the CPU engine");
        }

        m.validate()?;
        let n = m.vertex_count();
        let count = self.count as usize;
        let total_vertices = n
            .checked_mul(count)
            .ok_or_else(|| anyhow!("array vertex count overflow"))?;
        check_size(total_vertices)?;

        let f_count = m.topology.face_count();
        let orig_indices = &m.topology.indices;
        let orig_offsets = &m.topology.face_offsets;
        ensure!(!orig_offsets.is_empty(), "topology has no face offsets");
        ensure!(
            orig_offsets[0] == 0,
            "topology face offsets must start at 0"
        );
        ensure!(
            *orig_offsets.last().unwrap() as usize <= orig_indices.len(),
            "topology face offsets exceed index buffer"
        );
        for pair in orig_offsets.windows(2) {
            ensure!(
                pair[1] >= pair[0],
                "topology face offsets must be monotonic"
            );
        }
        for &idx in orig_indices {
            ensure!((idx as usize) < n, "topology index out of bounds");
        }

        if n == 0 {
            ensure!(f_count == 0, "mesh has faces without vertices");
            return Ok(m.clone());
        }

        let total_indices = orig_indices
            .len()
            .checked_mul(count)
            .ok_or_else(|| anyhow!("array index count overflow"))?;
        ensure!(
            total_indices <= MAX_TOPOLOGY_INDICES,
            "array index count exceeds maximum"
        );
        let total_faces = f_count
            .checked_mul(count)
            .ok_or_else(|| anyhow!("array face count overflow"))?;
        check_size(total_faces)?;

        if f_count > 0 {
            ensure!(m.materials.len() == f_count, "material count mismatch");
            ensure!(m.smooth.len() == f_count, "smooth count mismatch");
        } else {
            ensure!(m.materials.is_empty(), "material count mismatch");
            ensure!(m.smooth.is_empty(), "smooth count mismatch");
        }
        if !m.uvs.is_empty() {
            ensure!(m.uvs.len() == n, "uv count mismatch");
        }

        let mut topology = Topology::default();
        if f_count > 0 {
            let mut indices = Vec::with_capacity(total_indices);
            let mut offsets = Vec::with_capacity(total_faces + 1);
            offsets.push(0);
            for copy in 0..count {
                let v_off = (copy * n) as u32;
                for pair in orig_offsets.windows(2) {
                    let start = pair[0] as usize;
                    let end = pair[1] as usize;
                    for &idx in &orig_indices[start..end] {
                        indices.push(idx + v_off);
                    }
                    if copy % 2 == 1 && object.determinant() < 0. {
                        let begin = indices.len() - (end - start);
                        indices[begin..].reverse();
                    }
                    offsets.push(indices.len() as u32);
                }
            }
            topology.indices = indices;
            topology.face_offsets = offsets;
        }

        let (out_positions, out_uvs, out_materials, out_smooth) = if e.is_gpu() {
            let bounds = e.alloc::<Vec4>(2)?;
            e.dispatch(
                "array_reduce_bounds",
                ARRAY_BOUNDS_WGSL,
                64,
                &[&m.positions, &bounds],
            )?;

            let cols = [object.x_axis, object.y_axis, object.z_axis, object.w_axis];
            let obj_cols = e.upload(&cols)?;
            let positions = e.alloc::<Vec4>(total_vertices)?;
            e.dispatch(
                "array_transform",
                &self.transform_wgsl(),
                total_vertices,
                &[&m.positions, &bounds, &positions, &obj_cols],
            )?;

            let uvs = if m.uvs.is_empty() {
                m.uvs.clone()
            } else {
                let ids = repeat_ids(n, count);
                gather(e, &m.uvs, &ids)?
            };
            let (materials, smooth) = if f_count > 0 {
                let ids = repeat_ids(f_count, count);
                let mats = gather(e, &m.materials, &ids)?;
                let smooth = gather(e, &m.smooth, &ids)?;
                (mats, smooth)
            } else {
                (m.materials.clone(), m.smooth.clone())
            };
            (positions, uvs, materials, smooth)
        } else {
            let positions = m.positions.cpu()?;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for p in positions {
                let v = Vec3::new(p.x, p.y, p.z);
                lo = Vec3::new(lo.x.min(v.x), lo.y.min(v.y), lo.z.min(v.z));
                hi = Vec3::new(hi.x.max(v.x), hi.y.max(v.y), hi.z.max(v.z));
            }
            let size = Vec3::new(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
            let base_offset = Vec3::new(
                self.constant.x + self.relative.x * size.x,
                self.constant.y + self.relative.y * size.y,
                self.constant.z + self.relative.z * size.z,
            );

            let mut out_positions = Vec::with_capacity(total_vertices);
            let step = Mat4::from_translation(base_offset) * object;
            let mut xf = Mat4::IDENTITY;
            for _ in 0..count {
                out_positions.extend(positions.iter().map(|p| xf * *p));
                xf *= step;
            }

            let mut out_uvs = Vec::new();
            let uvs_present = !m.uvs.is_empty();
            if uvs_present {
                let uvs = m.uvs.cpu()?;
                out_uvs.reserve(total_vertices);
                for _ in 0..count {
                    out_uvs.extend_from_slice(uvs);
                }
            }

            let mut owners = Vec::with_capacity(total_faces);
            if let Some(threshold) = self.merge {
                let (welded_pos, welded_uvs, remap) = weld_adjacent(
                    n,
                    count,
                    &out_positions,
                    if uvs_present { Some(&out_uvs) } else { None },
                    threshold,
                )?;
                out_positions = welded_pos;
                if uvs_present {
                    out_uvs = welded_uvs;
                }
                let mut compact = Topology::default();
                for (id, face) in topology.faces().enumerate() {
                    let mut mapped = Vec::with_capacity(face.len());
                    let mut seen = std::collections::HashSet::new();
                    for &v in face {
                        let r = remap[v as usize];
                        if seen.insert(r) {
                            mapped.push(r);
                        }
                    }
                    if mapped.len() >= 3 {
                        compact.push(&mapped);
                        owners.push((id % f_count) as u32);
                    }
                }
                topology = compact;
            } else {
                owners = repeat_ids(f_count, count);
            }
            let out_positions = e.upload(&out_positions)?;
            let out_uvs = e.upload(&out_uvs)?;

            let out_materials = gather(e, &m.materials, &owners)?;
            let out_smooth = gather(e, &m.smooth, &owners)?;
            (out_positions, out_uvs, out_materials, out_smooth)
        };

        Mesh::from_parts(
            e,
            out_positions,
            out_uvs,
            topology,
            out_materials,
            out_smooth,
        )
    }

    fn transform_wgsl(&self) -> String {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> pos_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> bounds_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> obj_cols: array<vec4<f32>>;

fn mat4_mul_arr(a: mat4x4<f32>, b: mat4x4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(a * b[0], a * b[1], a * b[2], a * b[3]);
}

fn mat4_power(base_in: mat4x4<f32>, exp_in: u32) -> mat4x4<f32> {
    var res = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
    var base = base_in;
    var e = exp_in;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = mat4_mul_arr(res, base);
        }
        base = mat4_mul_arr(base, base);
        e = e >> 1u;
    }
    return res;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_n = arrayLength(&pos_out);
    let idx = gid.x;
    if (idx >= out_n) {
        return;
    }
    let n = arrayLength(&pos_in);
    if (n == 0u) {
        return;
    }
    let copy_idx = idx / n;
    let vertex_idx = idx % n;
    let base_offset = vec3<f32>(@CX@, @CY@, @CZ@)
        + vec3<f32>(@RX@, @RY@, @RZ@)
            * (bounds_in[1].xyz - bounds_in[0].xyz);
    let m = mat4x4<f32>(obj_cols[0], obj_cols[1], obj_cols[2], obj_cols[3]+vec4<f32>(base_offset,0.0));
    let xf = mat4_power(m, copy_idx);
    let local_pos = pos_in[vertex_idx];
    let world_pos = xf * local_pos;
    let shifted = world_pos.xyz;
    pos_out[idx] = vec4<f32>(shifted, 1.0);
}
"#;
        src.replace("@CX@", &f32_lit(self.constant.x))
            .replace("@CY@", &f32_lit(self.constant.y))
            .replace("@CZ@", &f32_lit(self.constant.z))
            .replace("@RX@", &f32_lit(self.relative.x))
            .replace("@RY@", &f32_lit(self.relative.y))
            .replace("@RZ@", &f32_lit(self.relative.z))
    }
}

fn f32_lit(v: f32) -> String {
    let s = format!("{:?}", v);
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{}.0", s)
    }
}

fn repeat_ids(len: usize, count: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(len.saturating_mul(count));
    if len == 0 || count == 0 {
        return ids;
    }
    let end = len as u32;
    for _ in 0..count {
        ids.extend(0..end);
    }
    ids
}

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

fn uf_union(parent: &mut [u32], rank: &mut [u8], a: u32, b: u32) {
    let mut ra = uf_find(parent, a);
    let mut rb = uf_find(parent, b);
    if ra == rb {
        return;
    }
    let ia = ra as usize;
    let ib = rb as usize;
    if rank[ia] < rank[ib] {
        std::mem::swap(&mut ra, &mut rb);
    }
    parent[rb as usize] = ra;
    if rank[ia] == rank[ib] {
        rank[ia] = rank[ia].saturating_add(1);
    }
}

fn weld_adjacent(
    n: usize,
    count: usize,
    positions: &[Vec4],
    uvs: Option<&[Vec2]>,
    threshold: f32,
) -> Result<(Vec<Vec4>, Vec<Vec2>, Vec<u32>)> {
    let total = positions.len();
    if let Some(uv) = uvs {
        ensure!(uv.len() == total, "uv buffer length mismatch during merge");
    }
    let mut parent = vec![0u32; total];
    for (i, p) in parent.iter_mut().enumerate() {
        *p = i as u32;
    }
    let mut rank = vec![0u8; total];
    let th2 = threshold * threshold;

    if count > 1 {
        for copy in 0..count - 1 {
            let prev_base = copy * n;
            let next_base = prev_base + n;
            let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
            for (j, p) in positions[prev_base..prev_base + n].iter().enumerate() {
                let key = (
                    (p.x / threshold).floor() as i64,
                    (p.y / threshold).floor() as i64,
                    (p.z / threshold).floor() as i64,
                );
                let gidx = (prev_base + j) as u32;
                grid.entry(key).or_default().push(gidx);
            }
            for (j, p) in positions[next_base..next_base + n].iter().enumerate() {
                let cx = (p.x / threshold).floor() as i64;
                let cy = (p.y / threshold).floor() as i64;
                let cz = (p.z / threshold).floor() as i64;
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        for dz in -1i64..=1 {
                            let key = (
                                cx.saturating_add(dx),
                                cy.saturating_add(dy),
                                cz.saturating_add(dz),
                            );
                            if let Some(cell) = grid.get(&key) {
                                for &prev_idx in cell {
                                    let q = positions[prev_idx as usize];
                                    let ex = p.x - q.x;
                                    let ey = p.y - q.y;
                                    let ez = p.z - q.z;
                                    let d2 = ex * ex + ey * ey + ez * ez;
                                    if d2 <= th2 {
                                        let next_idx = (next_base + j) as u32;
                                        uf_union(&mut parent, &mut rank, prev_idx, next_idx);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut root_to_new: HashMap<u32, u32> = HashMap::new();
    let mut remap = vec![0u32; total];
    let mut out_positions = Vec::with_capacity(total);
    let mut out_uvs = Vec::new();
    if uvs.is_some() {
        out_uvs.reserve(total);
    }
    for old in 0..total {
        let root = uf_find(&mut parent, old as u32);
        let new_id = if let Some(&id) = root_to_new.get(&root) {
            id
        } else {
            let id = out_positions.len() as u32;
            out_positions.push(positions[old]);
            if let Some(uv) = uvs {
                out_uvs.push(uv[old]);
            }
            root_to_new.insert(root, id);
            id
        };
        remap[old] = new_id;
    }
    Ok((out_positions, out_uvs, remap))
}
