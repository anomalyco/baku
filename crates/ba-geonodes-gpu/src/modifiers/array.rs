use crate::det::DetHashMap;
use crate::{
    Engine, Mat4, Mesh, Result, Topology, Vec2, Vec3, Vec4, anyhow, bail, check_size, ensure,
    gather,
};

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
            let bounds = if self.relative == Vec3::ZERO {
                // Fixed offsets need no per-vertex bounds reduction.
                e.upload(&[Vec4::ZERO; 2])?
            } else {
                let bounds = e.alloc::<Vec4>(2)?;
                e.dispatch(
                    "array_reduce_bounds",
                    ARRAY_BOUNDS_WGSL,
                    64,
                    &[&m.positions, &bounds],
                )?;
                bounds
            };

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
            let size = if self.relative == Vec3::ZERO {
                Vec3::ZERO
            } else {
                for p in positions {
                    let v = p.truncate();
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                hi - lo
            };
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
                let mut seen = vec![0u32; out_positions.len()];
                let mut generation = 0u32;
                for (id, face) in topology.faces().enumerate() {
                    generation = generation.wrapping_add(1);
                    let mut mapped = Vec::with_capacity(face.len());
                    for &v in face {
                        let r = remap[v as usize];
                        if seen[r as usize] != generation {
                            seen[r as usize] = generation;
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
            let out_positions = e.upload_owned(out_positions)?;
            let out_uvs = e.upload_owned(out_uvs)?;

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

fn norm_bits(x: f32) -> u32 {
    if x == 0.0 {
        0.0f32.to_bits()
    } else {
        x.to_bits()
    }
}

struct WeldGroups<'a> {
    pos: &'a [Vec4],
    starts: &'a [u32],
    members: &'a [u32],
    parent: &'a mut [u32],
    rank: &'a mut [u8],
    unified: &'a mut [bool],
    threshold_sq: f32,
    skip_sq: f64,
    complete_sq: f64,
}

impl WeldGroups<'_> {
    fn bounds(&self, list: &[u32]) -> ([f32; 3], [f32; 3]) {
        let p = self.pos[list[0] as usize];
        let mut lo = [p.x, p.y, p.z];
        let mut hi = lo;
        for &g in &list[1..] {
            let p = self.pos[g as usize];
            lo[0] = lo[0].min(p.x);
            lo[1] = lo[1].min(p.y);
            lo[2] = lo[2].min(p.z);
            hi[0] = hi[0].max(p.x);
            hi[1] = hi[1].max(p.y);
            hi[2] = hi[2].max(p.z);
        }
        (lo, hi)
    }

    fn split(&self, list: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let (lo, hi) = self.bounds(list);
        let mut axis = 0;
        let mut extent = hi[0] - lo[0];
        for ax in 1..3 {
            let e = hi[ax] - lo[ax];
            if e > extent {
                extent = e;
                axis = ax;
            }
        }
        let mut order = list.to_vec();
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            let pa = self.pos[a as usize];
            let pb = self.pos[b as usize];
            let ca = match axis {
                0 => pa.x,
                1 => pa.y,
                _ => pa.z,
            };
            let cb = match axis {
                0 => pb.x,
                1 => pb.y,
                _ => pb.z,
            };
            ca.total_cmp(&cb).then_with(|| a.cmp(&b))
        });
        let right = order.split_off(mid);
        (order, right)
    }

    fn unite_group(&mut self, g: u32) {
        if self.unified[g as usize] {
            return;
        }
        let start = self.starts[g as usize] as usize;
        let end = self.starts[g as usize + 1] as usize;
        let rep = self.members[start];
        for &member in &self.members[start + 1..end] {
            uf_union(self.parent, self.rank, rep, member);
        }
        self.unified[g as usize] = true;
    }

    fn union_groups(&mut self, a: u32, b: u32) {
        if a == b {
            self.unite_group(a);
            return;
        }
        self.unite_group(a);
        self.unite_group(b);
        let ra = self.members[self.starts[a as usize] as usize];
        let rb = self.members[self.starts[b as usize] as usize];
        uf_union(self.parent, self.rank, ra, rb);
    }

    fn link_complete(&mut self, left: &[u32], right: &[u32]) {
        let Some(&first) = left.first().or_else(|| right.first()) else {
            return;
        };
        self.unite_group(first);
        for &g in left {
            self.union_groups(first, g);
        }
        for &g in right {
            self.union_groups(first, g);
        }
    }

    fn link(&mut self, left: &[u32], right: &[u32]) {
        if left.is_empty() || right.is_empty() {
            return;
        }
        let (alo, ahi) = self.bounds(left);
        let (blo, bhi) = self.bounds(right);
        let mut min_sq = 0f64;
        for ax in 0..3 {
            let gap = if ahi[ax] < blo[ax] {
                blo[ax] as f64 - ahi[ax] as f64
            } else if bhi[ax] < alo[ax] {
                alo[ax] as f64 - bhi[ax] as f64
            } else {
                0.0
            };
            min_sq += gap * gap;
        }
        if min_sq > self.skip_sq {
            return;
        }
        let mut max_sq = 0f64;
        for ax in 0..3 {
            let d1 = (ahi[ax] as f64 - blo[ax] as f64).abs();
            let d2 = (bhi[ax] as f64 - alo[ax] as f64).abs();
            let d = d1.max(d2);
            max_sq += d * d;
        }
        if max_sq <= self.complete_sq {
            self.link_complete(left, right);
            return;
        }
        if left.len().saturating_mul(right.len()) <= 64 {
            for &a in left {
                let p = self.pos[a as usize];
                for &b in right {
                    let q = self.pos[b as usize];
                    let ox = q.x - p.x;
                    let oy = q.y - p.y;
                    let oz = q.z - p.z;
                    let d2 = ox * ox + oy * oy + oz * oz;
                    if d2 <= self.threshold_sq {
                        self.union_groups(a, b);
                    }
                }
            }
            return;
        }
        if left.len() >= right.len() {
            let (l0, l1) = self.split(left);
            self.link(&l0, right);
            self.link(&l1, right);
        } else {
            let (r0, r1) = self.split(right);
            self.link(left, &r0);
            self.link(left, &r1);
        }
    }
}

fn build_grid(
    range: (usize, usize),
    positions: &[Vec4],
    threshold: f32,
) -> DetHashMap<(i64, i64, i64), Vec<u32>> {
    let mut grid: DetHashMap<_, Vec<u32>> = DetHashMap::default();
    for gid in range.0 as u32..range.1 as u32 {
        let p = positions[gid as usize];
        let key = (
            (p.x / threshold).floor() as i64,
            (p.y / threshold).floor() as i64,
            (p.z / threshold).floor() as i64,
        );
        grid.entry(key).or_default().push(gid);
    }
    grid
}

fn weld_adjacent(
    n: usize,
    count: usize,
    positions: &[Vec4],
    uvs: Option<&[Vec2]>,
    threshold: f32,
) -> Result<(Vec<Vec4>, Vec<Vec2>, Vec<u32>)> {
    let total = positions.len();
    ensure!(
        positions.iter().all(|p| p.is_finite()),
        "non-finite array weld position"
    );
    if let Some(uv) = uvs {
        ensure!(uv.len() == total, "uv buffer length mismatch during merge");
    }
    let mut parent = vec![0u32; total];
    for (i, p) in parent.iter_mut().enumerate() {
        *p = i as u32;
    }
    if count <= 1 {
        let mut remap = vec![0u32; total];
        for (i, r) in remap.iter_mut().enumerate() {
            *r = i as u32;
        }
        return Ok((
            positions.to_vec(),
            uvs.map(|u| u.to_vec()).unwrap_or_default(),
            remap,
        ));
    }
    let mut rank = vec![0u8; total];

    // Collapse bit-identical coordinates within a copy. Vertices of different
    // copies at the same point form a complete bipartite edge set, so linking
    // the groups is exactly equivalent to checking every pair.
    let mut group_pos: Vec<Vec4> = Vec::new();
    let mut vertex_group = vec![0u32; total];
    let mut copy_groups: Vec<(usize, usize)> = Vec::with_capacity(count);
    let mut lookup: DetHashMap<[u32; 3], u32> = DetHashMap::default();
    for copy in 0..count {
        lookup.clear();
        let start = group_pos.len();
        let base = copy * n;
        for j in 0..n {
            let p = positions[base + j];
            let key = [norm_bits(p.x), norm_bits(p.y), norm_bits(p.z)];
            let gid = if let Some(&gid) = lookup.get(&key) {
                gid
            } else {
                let gid = u32::try_from(group_pos.len())
                    .map_err(|_| anyhow!("welded group count exceeds u32"))?;
                group_pos.push(p);
                lookup.insert(key, gid);
                gid
            };
            vertex_group[base + j] = gid;
        }
        copy_groups.push((start, group_pos.len()));
    }

    let group_count = group_pos.len();
    let mut group_starts = vec![0u32; group_count + 1];
    for &g in &vertex_group {
        group_starts[g as usize + 1] += 1;
    }
    for i in 0..group_count {
        group_starts[i + 1] += group_starts[i];
    }
    let mut cursor = group_starts[..group_count].to_vec();
    let mut members = vec![0u32; total];
    for (old, &g) in vertex_group.iter().enumerate() {
        let dst = &mut cursor[g as usize];
        members[*dst as usize] = old as u32;
        *dst += 1;
    }

    let th2 = threshold * threshold;
    let mut unified = vec![false; group_count];
    {
        let mut ctx = WeldGroups {
            pos: &group_pos,
            starts: &group_starts,
            members: &members,
            parent: &mut parent,
            rank: &mut rank,
            unified: &mut unified,
            threshold_sq: th2,
            skip_sq: th2 as f64 * 1.000_1 + 1e-30,
            complete_sq: th2 as f64 * 0.999_9,
        };
        let mut prev_grid = build_grid(copy_groups[0], &group_pos, threshold);
        for copy in 0..count - 1 {
            let cur_grid = build_grid(copy_groups[copy + 1], &group_pos, threshold);
            let mut keys: Vec<(i64, i64, i64)> = cur_grid.keys().copied().collect();
            keys.sort_unstable();
            for key in keys {
                let right = &cur_grid[&key];
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        for dz in -1i64..=1 {
                            let neighbor = (
                                key.0.saturating_add(dx),
                                key.1.saturating_add(dy),
                                key.2.saturating_add(dz),
                            );
                            if let Some(left) = prev_grid.get(&neighbor) {
                                ctx.link(left, right);
                            }
                        }
                    }
                }
            }
            prev_grid = cur_grid;
        }
    }

    let mut remap = vec![0u32; total];
    let mut root_to_new = vec![u32::MAX; total];
    let mut out_positions = Vec::with_capacity(total);
    let mut out_uvs = Vec::new();
    if uvs.is_some() {
        out_uvs.reserve(total);
    }
    for old in 0..total {
        let root = uf_find(&mut parent, old as u32) as usize;
        let new_id = if root_to_new[root] != u32::MAX {
            root_to_new[root]
        } else {
            let id = out_positions.len() as u32;
            out_positions.push(positions[old]);
            if let Some(uv) = uvs {
                out_uvs.push(uv[old]);
            }
            root_to_new[root] = id;
            id
        };
        remap[old] = new_id;
    }
    Ok((out_positions, out_uvs, remap))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            let p = parent[x];
            parent[x] = parent[p];
            x = p;
        }
        x
    }

    fn reference_weld(
        n: usize,
        count: usize,
        positions: &[Vec4],
        uvs: Option<&[Vec2]>,
        threshold: f32,
    ) -> (Vec<Vec4>, Vec<Vec2>, Vec<u32>) {
        let total = positions.len();
        let mut parent: Vec<usize> = (0..total).collect();
        let th2 = threshold * threshold;
        for copy in 0..count.saturating_sub(1) {
            let prev = copy * n;
            let next = prev + n;
            for j in 0..n {
                let p = positions[next + j];
                for i in 0..n {
                    let q = positions[prev + i];
                    let ox = p.x - q.x;
                    let oy = p.y - q.y;
                    let oz = p.z - q.z;
                    if ox * ox + oy * oy + oz * oz <= th2 {
                        let ra = find(&mut parent, prev + i);
                        let rb = find(&mut parent, next + j);
                        if ra != rb {
                            parent[rb] = ra;
                        }
                    }
                }
            }
        }
        let mut root_to_new = vec![usize::MAX; total];
        let mut remap = vec![0u32; total];
        let mut out_pos = Vec::new();
        let mut out_uv = Vec::new();
        for old in 0..total {
            let root = find(&mut parent, old);
            if root_to_new[root] == usize::MAX {
                root_to_new[root] = out_pos.len();
                out_pos.push(positions[old]);
                if let Some(uv) = uvs {
                    out_uv.push(uv[old]);
                }
            }
            remap[old] = root_to_new[root] as u32;
        }
        (out_pos, out_uv, remap)
    }

    fn assert_same(
        got: &(Vec<Vec4>, Vec<Vec2>, Vec<u32>),
        want: &(Vec<Vec4>, Vec<Vec2>, Vec<u32>),
    ) {
        assert_eq!(got.0, want.0);
        assert_eq!(got.1, want.1);
        assert_eq!(got.2, want.2);
    }

    #[test]
    fn weld_rejects_invalid_points_before_bucket_aggregation() {
        let p = [
            Vec4::new(f32::NAN, 0., 0., 1.),
            Vec4::W,
            Vec4::new(f32::NAN, 0., 0., 1.),
            Vec4::W,
        ];
        assert!(weld_adjacent(2, 2, &p, None, 0.5).is_err());
    }

    #[test]
    fn weld_adjacent_matches_naive_reference() -> Result<()> {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 11) as f32 * 0.125 - 0.5
        };
        for case in 0..64 {
            let n = (case % 7) + 1;
            let count = (case % 5) + 1;
            let total = n * count;
            let mut positions = Vec::with_capacity(total);
            for _ in 0..total {
                if case % 9 == 0 {
                    positions.push(Vec4::new(0.0, 0.0, 0.0, 1.0));
                } else {
                    positions.push(Vec4::new(next(), next(), next(), 1.0));
                }
            }
            let uvs = if case % 2 == 0 {
                Some(
                    positions
                        .iter()
                        .enumerate()
                        .map(|(i, _)| Vec2::new(i as f32 * 0.25, 1.0))
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            let threshold = match case % 4 {
                0 => 1e-4,
                1 => 0.125,
                2 => 0.3,
                _ => 1.0,
            };
            let want = reference_weld(n, count, &positions, uvs.as_deref(), threshold);
            let got = weld_adjacent(n, count, &positions, uvs.as_deref(), threshold)?;
            assert_same(&got, &want);
            assert_eq!(
                got,
                weld_adjacent(n, count, &positions, uvs.as_deref(), threshold)?
            );
        }
        Ok(())
    }

    #[test]
    fn weld_adjacent_handles_coincident_cluster_linearly() -> Result<()> {
        let n = 2048;
        let count = 32;
        let positions = vec![Vec4::new(0.25, -0.5, 0.75, 1.0); n * count];
        let uvs: Vec<Vec2> = (0..n * count).map(|i| Vec2::new(i as f32, 0.0)).collect();
        let (pos, uv, remap) = weld_adjacent(n, count, &positions, Some(&uvs), 1.0)?;
        assert_eq!(pos, vec![Vec4::new(0.25, -0.5, 0.75, 1.0)]);
        assert_eq!(uv, vec![Vec2::ZERO]);
        assert!(remap.iter().all(|&r| r == 0));
        Ok(())
    }
}
