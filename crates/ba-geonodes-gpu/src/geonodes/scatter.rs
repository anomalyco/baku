use crate::{Buf, Engine, Mesh, Result, Topology, Vec2, Vec3, Vec4, bail, check_size, ensure};
use std::sync::Arc;

const CDF_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_indices: array<u32>;
@group(0) @binding(2) var<storage, read> src_face_offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> cdf_out: array<f32>;

fn tri_area(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    return 0.5 * length(cross(b - a, c - a));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    let face_count = arrayLength(&src_face_offsets) - 1u;
    var accum = 0.0;
    for (var f: u32 = 0u; f < face_count; f = f + 1u) {
        let start = src_face_offsets[f];
        let end = src_face_offsets[f + 1u];
        if (end >= start + 3u) {
            let p0 = src_pos[src_indices[start]].xyz;
            let vert_count = end - start;
            for (var j: u32 = 1u; j + 1u < vert_count; j = j + 1u) {
                let ib = src_indices[start + j];
                let ic = src_indices[start + j + 1u];
                accum = accum + tri_area(p0, src_pos[ib].xyz, src_pos[ic].xyz);
            }
        }
        cdf_out[f] = accum;
    }
}
"#;

const SURFACE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> src_indices: array<u32>;
@group(0) @binding(2) var<storage, read> src_face_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> src_normals: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> src_cdf: array<f32>;

fn tri_area(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    return 0.5 * length(cross(b - a, c - a));
}

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn rand_f32(seed: u32, slot: u32, attempt: u32, stream: u32) -> f32 {
    var h = seed ^ (slot * 0x9e3779b9u) ^ (attempt * 0x85ebca6bu);
    h = hash_u32(h);
    h = hash_u32(h ^ (stream * 0xc2b2ae35u));
    return f32(h >> 8u) * 5.9604645e-8;
}

struct SampleHit {
    pos: vec3<f32>,
    nrm: vec3<f32>,
    ok: bool,
}

fn sample_surface(r1: f32, r2: f32, r3: f32, r4: f32) -> SampleHit {
    var hit = SampleHit(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), false);
    let face_count = arrayLength(&src_face_offsets) - 1u;
    if (face_count == 0u) { return hit; }
    let total = src_cdf[face_count - 1u];
    if (total <= 1e-20) {return SampleHit(src_pos[src_indices[0]].xyz,vec3f(0,0,1),true);}
    var sample_key = r1 * total;
    if (sample_key >= total) { sample_key = total * 0.999999; }
    var lo = 0u;
    var hi = face_count - 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) >> 1u;
        if (src_cdf[mid] <= sample_key) { lo = mid + 1u; } else { hi = mid; }
    }
    let face = lo;
    var prev_area = 0.0;
    if (face > 0u) { prev_area = src_cdf[face - 1u]; }
    let face_area = src_cdf[face] - prev_area;
    let start = src_face_offsets[face];
    let end = src_face_offsets[face + 1u];
    if (end < start + 3u) { return hit; }
    let vert_count = end - start;
    let i0 = src_indices[start];
    let p0 = src_pos[i0].xyz;
    var i1 = src_indices[start + 1u];
    var i2 = src_indices[start + 2u];
    var accum = 0.0;
    let local_sample_key = r2 * face_area;
    for (var j: u32 = 1u; j + 1u < vert_count; j = j + 1u) {
        let ib = src_indices[start + j];
        let ic = src_indices[start + j + 1u];
        accum = accum + tri_area(p0, src_pos[ib].xyz, src_pos[ic].xyz);
        i1 = ib;
        i2 = ic;
        if (accum > local_sample_key || j + 2u == vert_count) { break; }
    }
    let p1 = src_pos[i1].xyz;
    let p2 = src_pos[i2].xyz;
    let su = sqrt(clamp(r3, 0.0, 1.0));
    let sv = clamp(r4, 0.0, 1.0);
    let b0 = 1.0 - su;
    let b1 = su * (1.0 - sv);
    let b2 = su * sv;
    let pos = p0 * b0 + p1 * b1 + p2 * b2;
    let n0 = src_normals[i0].xyz;
    let n1 = src_normals[i1].xyz;
    let n2 = src_normals[i2].xyz;
    var n = n0 * b0 + n1 * b1 + n2 * b2;
    if (dot(n, n) < 1e-12) { n = cross(p1 - p0, p2 - p0); }
    if (dot(n, n) < 1e-12) { n = vec3<f32>(0.0, 0.0, 1.0); }
    return SampleHit(pos, normalize(n), true);
}
"#;

const SAMPLE_MAIN_WGSL: &str = r#"
@group(0) @binding(5) var<storage, read_write> out_pos: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_norm: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_uv: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&out_pos)) { return; }
    let r1 = rand_f32(SCATTER_SEED, i, 0u, 1u);
    let r2 = rand_f32(SCATTER_SEED, i, 0u, 2u);
    let r3 = rand_f32(SCATTER_SEED, i, 0u, 3u);
    let r4 = rand_f32(SCATTER_SEED, i, 0u, 4u);
    let hit = sample_surface(r1, r2, r3, r4);
    if (hit.ok) {
        out_pos[i] = vec4<f32>(hit.pos, 1.0);
        out_norm[i] = vec4<f32>(hit.nrm, 0.0);
    } else {
        out_pos[i] = vec4<f32>(0.0);
        out_norm[i] = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    }
    out_uv[i] = vec2<f32>(0.0);
}
"#;

/// With a positive minimum distance, count is the candidate budget.
/// Thin by stable point priority (Matérn type II); unlike rejection sampling
/// this finishes even when the requested packing is impossible.
#[derive(Clone, Debug)]
pub struct DistributePoints {
    pub count: u32,
    pub seed: u32,
    pub min_distance: f32,
}

impl DistributePoints {
    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        check_size(self.count as usize)?;
        ensure!(
            self.min_distance.is_finite() && self.min_distance >= 0.0,
            "min_distance must be finite and nonnegative"
        );

        if self.count == 0 {
            return empty_point_mesh(e);
        }

        let face_count = m.topology.face_count();
        ensure!(face_count > 0, "scatter requires a mesh with faces");
        ensure!(
            m.topology.face_offsets.len() == face_count + 1,
            "invalid topology face offsets"
        );
        ensure!(
            m.indices.len() == m.topology.indices.len(),
            "index buffer length mismatch"
        );
        ensure!(
            m.face_offsets.len() == face_count + 1,
            "face offset buffer length mismatch"
        );
        ensure!(
            m.normals.len() == m.positions.len(),
            "normal length mismatch"
        );
        for face in m.topology.faces() {
            ensure!(face.len() >= 3, "faces must have at least three vertices");
            for &idx in face {
                ensure!(
                    (idx as usize) < m.positions.len(),
                    "face index out of bounds"
                );
            }
        }
        check_size(face_count)?;

        if self.min_distance > 0. {
            let candidates = Self {
                min_distance: 0.,
                ..*self
            }
            .apply(e, m)?;
            return super::merge_by_distance(e, &candidates, self.min_distance);
        }
        if !e.is_gpu() {
            return self.apply_cpu(e, m);
        }

        let count = self.count as usize;
        let cdf = e.alloc::<f32>(face_count)?;
        let cdf_bindings: [&dyn crate::Binding; 4] = [
            &m.positions as &dyn crate::Binding,
            &m.indices as &dyn crate::Binding,
            &m.face_offsets as &dyn crate::Binding,
            &cdf as &dyn crate::Binding,
        ];
        e.dispatch("scatter-cdf", CDF_WGSL, 1, &cdf_bindings)?;

        let out_pos = e.alloc::<Vec4>(count)?;
        let out_norm = e.alloc::<Vec4>(count)?;
        let out_uv = e.alloc::<Vec2>(count)?;
        let consts = format!("const SCATTER_SEED: u32 = {}u;\n", self.seed);
        let source = format!("{SURFACE_WGSL}\n{consts}{SAMPLE_MAIN_WGSL}");
        let bindings: [&dyn crate::Binding; 8] = [
            &m.positions as &dyn crate::Binding,
            &m.indices as &dyn crate::Binding,
            &m.face_offsets as &dyn crate::Binding,
            &m.normals as &dyn crate::Binding,
            &cdf as &dyn crate::Binding,
            &out_pos as &dyn crate::Binding,
            &out_norm as &dyn crate::Binding,
            &out_uv as &dyn crate::Binding,
        ];
        e.dispatch("scatter-sample", &source, count, &bindings)?;
        point_mesh(e, out_pos, out_norm, out_uv)
    }

    fn apply_cpu(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        let positions = m.positions.cpu()?;
        let normals = m.normals.cpu()?;
        let indices = &m.topology.indices;
        let offsets = &m.topology.face_offsets;
        let face_count = m.topology.face_count();
        let mut cdf = vec![0.0f32; face_count];
        let mut accum = 0.0f32;
        for f in 0..face_count {
            let start = offsets[f] as usize;
            let end = offsets[f + 1] as usize;
            if end >= start + 3 {
                let p0 = positions[indices[start] as usize].truncate();
                let vert_count = end - start;
                for j in 1..vert_count - 1 {
                    let ib = indices[start + j] as usize;
                    let ic = indices[start + j + 1] as usize;
                    accum += tri_area_cpu(p0, positions[ib].truncate(), positions[ic].truncate());
                }
            }
            cdf[f] = accum;
        }

        let count = self.count as usize;
        let mut out_pos = vec![Vec4::ZERO; count];
        let mut out_norm = vec![Vec4::new(0.0, 0.0, 1.0, 0.0); count];

        for i in 0..count {
            let slot = i as u32;
            let r1 = rand_f32_cpu(self.seed, slot, 0, 1);
            let r2 = rand_f32_cpu(self.seed, slot, 0, 2);
            let r3 = rand_f32_cpu(self.seed, slot, 0, 3);
            let r4 = rand_f32_cpu(self.seed, slot, 0, 4);
            let Some((pos, nrm)) =
                sample_cpu(positions, normals, indices, offsets, &cdf, [r1, r2, r3, r4])
            else {
                bail!("failed to sample surface");
            };
            out_pos[i] = Vec4::new(pos.x, pos.y, pos.z, 1.0);
            out_norm[i] = Vec4::new(nrm.x, nrm.y, nrm.z, 0.0);
        }
        let out_uv = vec![Vec2::ZERO; count];
        let pbuf = e.upload(&out_pos)?;
        let nbuf = e.upload(&out_norm)?;
        let ubuf = e.upload(&out_uv)?;
        point_mesh(e, pbuf, nbuf, ubuf)
    }
}

pub(super) fn point_mesh(
    e: &Engine,
    positions: Buf<Vec4>,
    normals: Buf<Vec4>,
    uvs: Buf<Vec2>,
) -> Result<Mesh> {
    let topology = Topology::default();
    let indices = e.upload(&topology.indices)?;
    let face_offsets = e.upload(&topology.face_offsets)?;
    let materials = e.alloc::<u32>(0)?;
    let smooth = e.alloc::<u32>(0)?;
    Ok(Mesh {
        positions,
        normals,
        uvs,
        topology: Arc::new(topology),
        indices,
        face_offsets,
        materials,
        smooth,
    })
}

fn empty_point_mesh(e: &Engine) -> Result<Mesh> {
    let positions = e.alloc::<Vec4>(0)?;
    let normals = e.alloc::<Vec4>(0)?;
    let uvs = e.alloc::<Vec2>(0)?;
    point_mesh(e, positions, normals, uvs)
}

fn tri_area_cpu(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    0.5 * (b - a).cross(c - a).length()
}

fn hash_u32_cpu(v_in: u32) -> u32 {
    let mut v = v_in;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^= v >> 16;
    v
}

fn rand_f32_cpu(seed: u32, slot: u32, attempt: u32, stream: u32) -> f32 {
    let mut h = seed ^ slot.wrapping_mul(0x9e3779b9) ^ attempt.wrapping_mul(0x85ebca6b);
    h = hash_u32_cpu(h);
    h = hash_u32_cpu(h ^ stream.wrapping_mul(0xc2b2ae35));
    ((h >> 8) as f32) * 5.9604645e-8
}

fn sample_cpu(
    positions: &[Vec4],
    normals: &[Vec4],
    indices: &[u32],
    offsets: &[u32],
    cdf: &[f32],
    [r1, r2, r3, r4]: [f32; 4],
) -> Option<(Vec3, Vec3)> {
    let face_count = offsets.len().checked_sub(1)?;
    if face_count == 0 {
        return None;
    }
    let total = cdf[face_count - 1];
    if total <= 1e-20 {
        // Preserve fixed cardinality as a surface collapses during playback.
        return Some((positions[indices[0] as usize].truncate(), Vec3::Z));
    }
    let mut sample_key = r1 * total;
    if sample_key >= total {
        sample_key = total * 0.999999;
    }
    let mut lo = 0usize;
    let mut hi = face_count - 1;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cdf[mid] <= sample_key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let face = lo;
    let prev = if face == 0 { 0.0 } else { cdf[face - 1] };
    let face_area = cdf[face] - prev;
    let start = offsets[face] as usize;
    let end = offsets[face + 1] as usize;
    if end < start + 3 {
        return None;
    }
    let vert_count = end - start;
    let i0 = indices[start] as usize;
    let p0 = positions[i0].truncate();
    let mut i1 = indices[start + 1] as usize;
    let mut i2 = indices[start + 2] as usize;
    let mut accum = 0.0;
    let local_sample_key = r2 * face_area;
    for j in 1..vert_count - 1 {
        let ib = indices[start + j] as usize;
        let ic = indices[start + j + 1] as usize;
        accum += tri_area_cpu(p0, positions[ib].truncate(), positions[ic].truncate());
        i1 = ib;
        i2 = ic;
        if accum > local_sample_key || j + 2 == vert_count {
            break;
        }
    }
    let p1 = positions[i1].truncate();
    let p2 = positions[i2].truncate();
    let su = r3.clamp(0.0, 1.0).sqrt();
    let sv = r4.clamp(0.0, 1.0);
    let b0 = 1.0 - su;
    let b1 = su * (1.0 - sv);
    let b2 = su * sv;
    let pos = p0 * b0 + p1 * b1 + p2 * b2;
    let n0 = normals[i0].truncate();
    let n1 = normals[i1].truncate();
    let n2 = normals[i2].truncate();
    let mut n = n0 * b0 + n1 * b1 + n2 * b2;
    if n.length_squared() < 1e-12 {
        n = (p1 - p0).cross(p2 - p0);
    }
    if n.length_squared() < 1e-12 {
        n = Vec3::new(0.0, 0.0, 1.0);
    }
    Some((pos, n.normalize()))
}
