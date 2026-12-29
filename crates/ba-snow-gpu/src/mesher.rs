//! Surface extraction from the frame's binned particles.
use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use std::collections::{HashMap, HashSet};

use glam::Vec3;

use rayon::prelude::*;

use crate::{
    SnowMesh, SnowResult, SnowSolver,
    cover::{CoverSkirt, smootherstep},
    gpu::{poll_wait, write_chunked},
    mesh_refine::{
        BlockHash, HashInputs, RefineGpu, RefinedVertex, unpack_glaze, unpack_refined,
        unpack_u16x4, unpack_vel,
    },
    solver::{
        At, COUNTERS, PARTICLE_GPU_BYTES, PackedParticle, Slot, TILE_BLOCKS, block_of_fixed,
        tile_of_block,
    },
};

/// Exact Chebyshev block halo around any changed particle block whose refined
/// Surface Nets vertices/quads may change: 1 block covers raw `splat`, `relax`,
/// and `emit_vertices` (at most 4 half-cells into `D ± 1`), and 2 more blocks
/// (20+ half-cells total) strictly enclose 1 + 10 + 6 = 17 geometry hops and
/// 10 + 2 = 12 stain/wet/RGB-dilation hops.
const COMMIT_RADIUS: u32 = 3;
/// Exact Chebyshev block halo around the commit set included in GPU refinement
/// (3 blocks = 24 half-cells >= 17 hops) so every committed boundary vertex
/// receives the exact same bilateral smoothing and normal continuity as a
/// full-domain remesh.
const REFINE_HALO_RADIUS: u32 = 3;
/// 1-block field & `-1` vertex guard around `commit ∪ refine_halo` so `relax`,
/// `classify`, and `emit_triangles` (`vertex_of(b, p - u - w)`) are exact on
/// every brick in `commit ∪ refine_halo`.
const FIELD_HALO_RADIUS: u32 = 1;

const FLAG_FULL: u8 = 1;
const FLAG_INSIDE: u8 = 2;
const FLAG_CAND: u8 = 4;
const FLAG_VISITED: u8 = 8;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuBrickInfo {
    mask: [u32; 16],
    vertex: u32,
    quad: u32,
}

#[derive(Clone, Default)]
struct CachedBrick {
    mask: [u32; 16],
    /// Refined vertices in strict ascending half-cell cube order (`0..512`).
    verts: Vec<RefinedVertex>,
    /// Post-flip quads `[q0, q1, q2, q3]`, each corner packed as
    /// `(octant << 9) | local_v` where `octant = dx | (dy << 1) | (dz << 2)`
    /// addresses `b - (dx, dy, dz)`.
    quads: Vec<[u16; 4]>,
}

/// Per-brick incremental mesh cache for GPU-resident snow solves.
#[derive(Default)]
pub(crate) struct ResidentBrickCache {
    valid: bool,
    with_stain: bool,
    pages: [u32; 3],
    /// Last meshed 128-bit digest per occupied `4^3`-cell block `page_key`.
    block_hashes: HashMap<u32, [u32; 4]>,
    /// Cached non-empty refined surface bricks keyed by `page_key`.
    bricks: HashMap<u32, CachedBrick>,
    /// Bricks whose `(vert_count, quad_count)` has not changed since the last
    /// full build, kept in stable sorted `page_key` order so untouched
    /// 16,384-vertex `BSNOW002` chunks remain aligned and deduplicate.
    static_order: Vec<u32>,
    /// Bricks added or resized after the last full build (emitted after
    /// `static_order` in sorted `page_key` order).
    dynamic_keys: HashSet<u32>,
    /// Reusable page-indexed scratch buffers (cleared on each plan/stitch).
    page_flags: Vec<u8>,
    page_slot: Vec<u32>,
    /// `(committed_bricks, total_candidate_bricks)` from the last `mesh()` call.
    last_committed: u32,
    last_total: u32,
    /// `true` when the last `mesh()` reused clean cached bricks.
    last_incremental: bool,
}

struct BrickPlan {
    /// Concatenated `[commit | refine_halo | field_halo]`, each sorted by `page_key`.
    keys: Vec<u32>,
    n_commit: usize,
    n_refine: usize,
    total_candidates: usize,
    incremental: bool,
    /// Previously cached bricks that are no longer candidate surface bricks.
    removed: Vec<u32>,
}

impl ResidentBrickCache {
    pub(crate) fn clear(&mut self) {
        self.valid = false;
        self.block_hashes.clear();
        self.bricks.clear();
        self.static_order.clear();
        self.dynamic_keys.clear();
    }

    pub(crate) fn last_counts(&self) -> (u32, u32) {
        (self.last_committed, self.last_total)
    }

    fn plan(
        &mut self,
        pages: [u32; 3],
        hashes: &[BlockHash],
        with_stain: bool,
        force_full: bool,
    ) -> (BrickPlan, HashMap<u32, [u32; 4]>) {
        let px = pages[0] as usize;
        let py = pages[1] as usize;
        let pz = pages[2] as usize;
        let pxy = px * py;
        let total_pages = pxy * pz;

        if self.page_flags.len() != total_pages {
            self.page_flags.resize(total_pages, 0);
        }
        self.page_flags.fill(0);

        let can_inc = !force_full && self.valid && self.with_stain == with_stain && self.pages == pages;
        let mut new_hashes = HashMap::with_capacity(hashes.len());
        let mut dirty = Vec::new();
        for bh in hashes {
            let k = bh.key as usize;
            if (bh.flags & 1) != 0 {
                self.page_flags[k] |= FLAG_FULL;
            }
            if can_inc && self.block_hashes.get(&bh.key) != Some(&bh.h) {
                dirty.push(bh.key);
            }
            new_hashes.insert(bh.key, bh.h);
        }
        if can_inc {
            for &old_k in self.block_hashes.keys() {
                if !new_hashes.contains_key(&old_k) {
                    dirty.push(old_k);
                }
            }
        }

        // Fast path: strictly zero blocks changed since the last meshed frame.
        if can_inc && dirty.is_empty() {
            return (
                BrickPlan {
                    keys: Vec::new(),
                    n_commit: 0,
                    n_refine: 0,
                    total_candidates: self.last_total as usize,
                    incremental: true,
                    removed: Vec::new(),
                },
                new_hashes,
            );
        }

        // Mark strictly buried FULL blocks (matches `mesh.wgsl::mark_interior`).
        for bh in hashes {
            if (bh.flags & 1) == 0 {
                continue;
            }
            let k = bh.key as usize;
            let mut all_full = true;
            'nb: for dz in 0..3usize {
                let z_base = k + dz * pxy - pxy;
                for dy in 0..3usize {
                    let y_base = z_base + dy * px - px;
                    for dx in 0..3usize {
                        if (self.page_flags[y_base + dx - 1] & FLAG_FULL) == 0 {
                            all_full = false;
                            break 'nb;
                        }
                    }
                }
            }
            if all_full {
                self.page_flags[k] |= FLAG_INSIDE;
            }
        }

        // Collect all non-INSIDE candidate bricks within ±1 of any occupied block.
        let mut candidates = Vec::with_capacity(hashes.len() * 3);
        for bh in hashes {
            let k = bh.key as usize;
            for dz in 0..3usize {
                let z_base = k + dz * pxy - pxy;
                for dy in 0..3usize {
                    let y_base = z_base + dy * px - px;
                    for dx in 0..3usize {
                        let nk = y_base + dx - 1;
                        let f = self.page_flags[nk];
                        if (f & (FLAG_CAND | FLAG_INSIDE)) == 0 {
                            self.page_flags[nk] = f | FLAG_CAND;
                            candidates.push(nk as u32);
                        }
                    }
                }
            }
        }
        let total_candidates = candidates.len();

        if !can_inc {
            candidates.sort_unstable();
            return (
                BrickPlan {
                    keys: candidates,
                    n_commit: total_candidates,
                    n_refine: total_candidates,
                    total_candidates,
                    incremental: false,
                    removed: Vec::new(),
                },
                new_hashes,
            );
        }

        // Expand `dirty` via exact Chebyshev BFS to build commit, refine-halo,
        // and field-halo sets (each page visited at most once).
        let mut commit = Vec::new();
        let mut refine_halo = Vec::new();
        let mut field_halo = Vec::new();
        let mut frontier = Vec::with_capacity(dirty.len());
        for &dk in &dirty {
            let idx = dk as usize;
            let f = self.page_flags[idx];
            if (f & FLAG_VISITED) == 0 {
                self.page_flags[idx] = f | FLAG_VISITED;
                frontier.push(dk);
                if (f & FLAG_CAND) != 0 {
                    commit.push(dk);
                }
            }
        }

        let max_r = COMMIT_RADIUS + REFINE_HALO_RADIUS + FIELD_HALO_RADIUS;
        let mut next_frontier = Vec::new();
        let px_u = pages[0];
        let py_u = pages[1];
        let pz_u = pages[2];
        let pxy_u = px_u * py_u;
        // Abort early to full remesh when the expanded region covers >= 75% of
        // all candidate bricks (avoids halo overhead on globally active frames).
        let full_threshold = (total_candidates * 3) / 4;
        for r in 1..=max_r {
            next_frontier.clear();
            for &k in &frontier {
                let x = k % px_u;
                let y = (k / px_u) % py_u;
                let z = k / pxy_u;
                let x0 = x.saturating_sub(1).max(1);
                let x1 = (x + 1).min(px_u.saturating_sub(2));
                let y0 = y.saturating_sub(1).max(1);
                let y1 = (y + 1).min(py_u.saturating_sub(2));
                let z0 = z.saturating_sub(1).max(1);
                let z1 = (z + 1).min(pz_u.saturating_sub(2));
                for nz in z0..=z1 {
                    let zb = nz * pxy_u;
                    for ny in y0..=y1 {
                        let yb = zb + ny * px_u;
                        for nx in x0..=x1 {
                            let nk = yb + nx;
                            let f = self.page_flags[nk as usize];
                            if (f & FLAG_VISITED) != 0 {
                                continue;
                            }
                            self.page_flags[nk as usize] = f | FLAG_VISITED;
                            next_frontier.push(nk);
                            if (f & FLAG_CAND) != 0 {
                                if r <= COMMIT_RADIUS {
                                    commit.push(nk);
                                } else if r <= COMMIT_RADIUS + REFINE_HALO_RADIUS {
                                    refine_halo.push(nk);
                                } else {
                                    field_halo.push(nk);
                                }
                            }
                        }
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
            if commit.len() + refine_halo.len() + field_halo.len() >= full_threshold {
                candidates.sort_unstable();
                return (
                    BrickPlan {
                        keys: candidates,
                        n_commit: total_candidates,
                        n_refine: total_candidates,
                        total_candidates,
                        incremental: false,
                        removed: Vec::new(),
                    },
                    new_hashes,
                );
            }
            if frontier.is_empty() {
                break;
            }
        }

        let mut removed = Vec::new();
        for &old_k in self.bricks.keys() {
            if (self.page_flags[old_k as usize] & FLAG_CAND) == 0 {
                removed.push(old_k);
            }
        }

        commit.sort_unstable();
        refine_halo.sort_unstable();
        field_halo.sort_unstable();
        let n_commit = commit.len();
        let n_refine = n_commit + refine_halo.len();
        let mut keys = Vec::with_capacity(n_refine + field_halo.len());
        keys.extend_from_slice(&commit);
        keys.extend_from_slice(&refine_halo);
        keys.extend_from_slice(&field_halo);
        (
            BrickPlan {
                keys,
                n_commit,
                n_refine,
                total_candidates,
                incremental: true,
                removed,
            },
            new_hashes,
        )
    }

    /// Commits newly extracted & GPU-refined bricks `[0..plan.n_commit)` into
    /// the cache. Returns `false` if a clean boundary neighbor's cube mask
    /// ever disagreed (triggering a fail-safe full remesh).
    #[allow(clippy::too_many_arguments)]
    fn commit(
        &mut self,
        pages: [u32; 3],
        with_stain: bool,
        plan: &BrickPlan,
        new_hashes: HashMap<u32, [u32; 4]>,
        infos: &[GpuBrickInfo],
        total_verts: u32,
        total_quads: u32,
        refined_verts: &[RefinedVertex],
        commit_indices: &[u32],
    ) -> bool {
        let px = pages[0];
        let pxy = pages[0] * pages[1];
        let total_pages = (pxy as usize) * (pages[2] as usize);
        if self.page_slot.len() != total_pages {
            self.page_slot.resize(total_pages, u32::MAX);
        }
        for (slot, &k) in plan.keys.iter().enumerate() {
            self.page_slot[k as usize] = slot as u32;
        }

        let n_keys = plan.keys.len();
        let v_end_of = |s: usize| -> u32 {
            if s + 1 < n_keys {
                infos[s + 1].vertex
            } else {
                total_verts
            }
        };
        let q_end_of = |s: usize| -> u32 {
            if s + 1 < n_keys {
                infos[s + 1].quad
            } else {
                total_quads
            }
        };

        let page_slot = &self.page_slot;
        let encode_one = |slot: usize| -> Option<CachedBrick> {
            let key = plan.keys[slot];
            let v0 = infos[slot].vertex as usize;
            let v1 = v_end_of(slot) as usize;
            let q0 = infos[slot].quad as usize;
            let q1 = q_end_of(slot) as usize;
            if v0 == v1 && q0 == q1 {
                return Some(CachedBrick::default());
            }
            let mut nb_ranges = [(u32::MAX, 0u32); 8];
            for (oct, dst) in nb_ranges.iter_mut().enumerate() {
                let dx = (oct & 1) as u32;
                let dy = ((oct >> 1) & 1) as u32;
                let dz = ((oct >> 2) & 1) as u32;
                let sub = dx + dy * px + dz * pxy;
                if key < sub {
                    continue;
                }
                let nk = key - sub;
                let ns = page_slot[nk as usize];
                if ns != u32::MAX {
                    let nsi = ns as usize;
                    *dst = (infos[nsi].vertex, v_end_of(nsi));
                }
            }
            let mut quads = Vec::with_capacity(q1 - q0);
            for raw in commit_indices[q0 * 6..q1 * 6].as_chunks::<6>().0 {
                let corners = [raw[0], raw[1], raw[2], raw[5]];
                let mut packed = [0u16; 4];
                for (ci, &vi) in corners.iter().enumerate() {
                    let mut found = None;
                    for (oct, &(lo, hi)) in nb_ranges.iter().enumerate() {
                        if vi >= lo && vi < hi {
                            let lv = vi - lo;
                            if lv < 512 {
                                found = Some(((oct as u16) << 9) | (lv as u16));
                            }
                            break;
                        }
                    }
                    packed[ci] = found?;
                }
                quads.push(packed);
            }
            Some(CachedBrick {
                mask: infos[slot].mask,
                verts: refined_verts[v0..v1].to_vec(),
                quads,
            })
        };

        // On incremental updates, verify every clean halo neighbor's cube mask
        // adjacent to a committed brick matches the cached topology verbatim.
        if plan.incremental {
            for slot in 0..plan.n_commit {
                let key = plan.keys[slot];
                for oct in 1..8usize {
                    let dx = (oct & 1) as u32;
                    let dy = ((oct >> 1) & 1) as u32;
                    let dz = ((oct >> 2) & 1) as u32;
                    let nk = key - (dx + dy * px + dz * pxy);
                    let ns = page_slot[nk as usize];
                    if ns != u32::MAX && (ns as usize) >= plan.n_commit {
                        let got_mask = infos[ns as usize].mask;
                        let cached_mask = self.bricks.get(&nk).map_or([0u32; 16], |b| b.mask);
                        if got_mask != cached_mask {
                            for &k in &plan.keys {
                                self.page_slot[k as usize] = u32::MAX;
                            }
                            return false;
                        }
                    }
                }
                // Also verify that if a clean brick at `b + (dx, dy, dz)` can
                // reference `key`, `key`'s mask did not change.
                let mut touches_clean_pos = false;
                for oct in 1..8usize {
                    let dx = (oct & 1) as u32;
                    let dy = ((oct >> 1) & 1) as u32;
                    let dz = ((oct >> 2) & 1) as u32;
                    let nk = key + dx + dy * px + dz * pxy;
                    if (nk as usize) < total_pages {
                        let ns = page_slot[nk as usize];
                        if (ns == u32::MAX || (ns as usize) >= plan.n_commit)
                            && self.bricks.contains_key(&nk)
                        {
                            touches_clean_pos = true;
                            break;
                        }
                    }
                }
                if touches_clean_pos {
                    let cached_mask = self.bricks.get(&key).map_or([0u32; 16], |b| b.mask);
                    if infos[slot].mask != cached_mask {
                        for &k in &plan.keys {
                            self.page_slot[k as usize] = u32::MAX;
                        }
                        return false;
                    }
                }
            }
        }

        let built: Option<Vec<CachedBrick>> = (0..plan.n_commit)
            .into_par_iter()
            .map(encode_one)
            .collect();

        for &k in &plan.keys {
            self.page_slot[k as usize] = u32::MAX;
        }
        let Some(built) = built else {
            return false;
        };

        if !plan.incremental {
            self.bricks.clear();
            self.static_order.clear();
            self.dynamic_keys.clear();
            self.bricks.reserve(plan.n_commit);
            for (slot, brick) in built.into_iter().enumerate() {
                if !brick.verts.is_empty() || !brick.quads.is_empty() {
                    let key = plan.keys[slot];
                    self.static_order.push(key);
                    self.bricks.insert(key, brick);
                }
            }
        } else {
            let mut drop_from_static = HashSet::new();
            for &rk in &plan.removed {
                if self.bricks.remove(&rk).is_some() && !self.dynamic_keys.remove(&rk) {
                    drop_from_static.insert(rk);
                }
            }
            for (slot, brick) in built.into_iter().enumerate() {
                let key = plan.keys[slot];
                let empty = brick.verts.is_empty() && brick.quads.is_empty();
                let new_shape = (brick.verts.len(), brick.quads.len());
                if empty {
                    if self.bricks.remove(&key).is_some() && !self.dynamic_keys.remove(&key) {
                        drop_from_static.insert(key);
                    }
                    continue;
                }
                match self.bricks.get_mut(&key) {
                    Some(prev) => {
                        let same_shape = (prev.verts.len(), prev.quads.len()) == new_shape;
                        *prev = brick;
                        if !same_shape && self.dynamic_keys.insert(key) {
                            drop_from_static.insert(key);
                        }
                    }
                    None => {
                        self.bricks.insert(key, brick);
                        self.dynamic_keys.insert(key);
                    }
                }
            }
            if !drop_from_static.is_empty() {
                self.static_order.retain(|k| !drop_from_static.contains(k));
            }
        }

        self.valid = true;
        self.with_stain = with_stain;
        self.pages = pages;
        self.block_hashes = new_hashes;
        self.last_committed = plan.n_commit as u32;
        self.last_total = plan.total_candidates as u32;
        self.last_incremental = plan.incremental;
        true
    }

    /// Assembles all cached refined bricks into a single watertight [`SnowMesh`]
    /// in parallel with zero per-vertex or per-quad hash lookups.
    fn stitch(&mut self, pages: [u32; 3], with_stain: bool) -> SnowMesh {
        if self.bricks.is_empty() {
            return SnowMesh::default();
        }
        let px = pages[0];
        let pxy = pages[0] * pages[1];
        let total_pages = (pxy as usize) * (pages[2] as usize);
        if self.page_slot.len() != total_pages {
            self.page_slot.resize(total_pages, u32::MAX);
        }

        let mut dyn_order: Vec<u32> = self.dynamic_keys.iter().copied().collect();
        dyn_order.sort_unstable();

        let mut order = Vec::with_capacity(self.static_order.len() + dyn_order.len());
        order.extend_from_slice(&self.static_order);
        order.extend_from_slice(&dyn_order);

        let mut total_v = 0usize;
        let mut total_q = 0usize;
        for &k in &order {
            let b = &self.bricks[&k];
            self.page_slot[k as usize] = total_v as u32;
            total_v += b.verts.len();
            total_q += b.quads.len();
        }
        if total_v == 0 || total_q == 0 {
            for &k in &order {
                self.page_slot[k as usize] = u32::MAX;
            }
            return SnowMesh::default();
        }

        let mut mesh = SnowMesh {
            positions: vec![[0.0; 3]; total_v],
            normals: vec![[0.0; 3]; total_v],
            surface: vec![[0.0; 4]; total_v],
            velocities: vec![[0.0; 3]; total_v],
            indices: vec![0u32; total_q * 6],
            stain: if with_stain {
                vec![[0.0; 4]; total_v]
            } else {
                Vec::new()
            },
            glaze: if with_stain {
                vec![0.0; total_v]
            } else {
                Vec::new()
            },
        };

        let chunk_bricks = order.len().div_ceil(32).max(16);
        struct StitchJob<'a> {
            keys: &'a [u32],
            pos: &'a mut [[f32; 3]],
            nrm: &'a mut [[f32; 3]],
            surf: &'a mut [[f32; 4]],
            vel: &'a mut [[f32; 3]],
            stain: &'a mut [[f32; 4]],
            glaze: &'a mut [f32],
            idx: &'a mut [u32],
        }

        let bricks = &self.bricks;
        let page_slot = &self.page_slot;
        {
            let mut pos_r = mesh.positions.as_mut_slice();
            let mut nrm_r = mesh.normals.as_mut_slice();
            let mut surf_r = mesh.surface.as_mut_slice();
            let mut vel_r = mesh.velocities.as_mut_slice();
            let mut stain_r = mesh.stain.as_mut_slice();
            let mut glaze_r = mesh.glaze.as_mut_slice();
            let mut idx_r = mesh.indices.as_mut_slice();

            let mut jobs = Vec::with_capacity(order.len().div_ceil(chunk_bricks));
            for keys in order.chunks(chunk_bricks) {
                let mut cv = 0usize;
                let mut cq = 0usize;
                for &k in keys {
                    let b = &bricks[&k];
                    cv += b.verts.len();
                    cq += b.quads.len();
                }
                let (pos, pr) = pos_r.split_at_mut(cv);
                let (nrm, nr) = nrm_r.split_at_mut(cv);
                let (surf, sr) = surf_r.split_at_mut(cv);
                let (vel, vr) = vel_r.split_at_mut(cv);
                let (stain, str_) = if with_stain {
                    stain_r.split_at_mut(cv)
                } else {
                    (&mut [][..], &mut [][..])
                };
                let (glaze, glr) = if with_stain {
                    glaze_r.split_at_mut(cv)
                } else {
                    (&mut [][..], &mut [][..])
                };
                let (idx, ir) = idx_r.split_at_mut(cq * 6);
                pos_r = pr;
                nrm_r = nr;
                surf_r = sr;
                vel_r = vr;
                stain_r = str_;
                glaze_r = glr;
                idx_r = ir;
                jobs.push(StitchJob {
                    keys,
                    pos,
                    nrm,
                    surf,
                    vel,
                    stain,
                    glaze,
                    idx,
                });
            }

            jobs.into_par_iter().for_each(|job| {
                let mut vo = 0usize;
                let mut io = 0usize;
                for &key in job.keys {
                    let b = &bricks[&key];
                    if with_stain {
                        for v in &b.verts {
                            job.pos[vo] = v.pos;
                            job.nrm[vo] = v.nrm;
                            job.surf[vo] = unpack_u16x4(v.surf);
                            job.vel[vo] = unpack_vel(v);
                            job.stain[vo] = unpack_u16x4(v.stain);
                            job.glaze[vo] = unpack_glaze(v);
                            vo += 1;
                        }
                    } else {
                        for v in &b.verts {
                            job.pos[vo] = v.pos;
                            job.nrm[vo] = v.nrm;
                            job.surf[vo] = unpack_u16x4(v.surf);
                            job.vel[vo] = unpack_vel(v);
                            vo += 1;
                        }
                    }
                    if !b.quads.is_empty() {
                        let mut nb_base = [0u32; 8];
                        for (oct, dst) in nb_base.iter_mut().enumerate() {
                            let dx = (oct & 1) as u32;
                            let dy = ((oct >> 1) & 1) as u32;
                            let dz = ((oct >> 2) & 1) as u32;
                            let sub = dx + dy * px + dz * pxy;
                            if key >= sub {
                                *dst = page_slot[(key - sub) as usize];
                            }
                        }
                        for &[r0, r1, r2, r3] in &b.quads {
                            let g0 = nb_base[(r0 >> 9) as usize] + u32::from(r0 & 511);
                            let g1 = nb_base[(r1 >> 9) as usize] + u32::from(r1 & 511);
                            let g2 = nb_base[(r2 >> 9) as usize] + u32::from(r2 & 511);
                            let g3 = nb_base[(r3 >> 9) as usize] + u32::from(r3 & 511);
                            job.idx[io..io + 6].copy_from_slice(&[g0, g1, g2, g0, g2, g3]);
                            io += 6;
                        }
                    }
                }
            });
        }

        for &k in &order {
            self.page_slot[k as usize] = u32::MAX;
        }
        mesh
    }
}

/// Exact block halo needed around a macro-tile for bit-identical Surface Nets:
/// `emit_triangles` (-1) + `classify`/`emit_vertices` (+1) + `relax` (±1) + `splat` (±1).
const MESH_HALO_BLOCKS: u32 = 3;
/// Soft batch size for slabbed meshing of host-paged scenes (at least one
/// macro-tile is always meshed per batch, so this is never a hard ceiling).
const SLAB_PARTICLE_TARGET: usize = 4_000_000;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PackedVertex {
    position: [f32; 3],
    normal: u32,
    surface: u32,
    velocity: [u32; 2],
    spare: u32,
}

#[derive(Default)]
pub(crate) struct MeshCapacity {
    brick_keys: u32,
    bricks: u32,
    vertices: u32,
    quads: u32,
}

/// Cached Surface Nets output for one `4^3`-block (`16^3`-cell) macro-tile.
#[derive(Clone, Default)]
pub(crate) struct CachedTileMesh {
    /// Unique vertices referenced by `quads`, paired with their exact 45-bit global cube key.
    vertices: Vec<(u64, PackedVertex)>,
    /// Local 4-vertex quad indices `[q0, q1, q2, q3]`.
    quads: Vec<[u32; 4]>,
}

/// Recovers the exact owning block coordinate and 45-bit global half-cell cube
/// key from `PackedVertex::position` and the low-bit tag stored in `spare`.
#[inline]
fn decode_cube_key(v: &PackedVertex, origin: Vec3, dx: f32) -> ([u32; 3], u64) {
    let cube = v.spare & 511;
    let b_low = [
        (v.spare >> 9) & 127,
        (v.spare >> 16) & 127,
        (v.spare >> 23) & 127,
    ];
    let inv = 0.25 / f64::from(dx);
    let mut b = [0u32; 3];
    for k in 0..3 {
        let approx = ((f64::from(v.position[k]) - f64::from(origin[k])) * inv).floor() as i64;
        let diff = (i64::from(b_low[k]) - approx).rem_euclid(128);
        let adj = if diff > 64 { diff - 128 } else { diff };
        b[k] = (approx + adj).max(0) as u32;
    }
    let key = (u64::from(b[0]) << 33)
        | (u64::from(b[1]) << 21)
        | (u64::from(b[2]) << 9)
        | u64::from(cube);
    (b, key)
}

/// True when a global cube can be referenced across a macro-tile boundary
/// (`emit_triangles` only reaches into `b - 1`, so only the `+7` face of a
/// macro-tile is ever shared with a neighbouring tile).
#[inline]
fn is_shared_tile_cube(key: u64) -> bool {
    let mask = u64::from(TILE_BLOCKS - 1);
    let bz = (key >> 9) & mask;
    let by = (key >> 21) & mask;
    let bx = (key >> 33) & mask;
    bx == mask || by == mask || bz == mask
}

#[cfg(test)]
fn octahedral(bits: u32) -> [f32; 3] {
    let axis = |v: u16| f32::from(v as i16).max(-32767.0) / 32767.0;
    let (mut x, mut y) = (axis(bits as u16), axis((bits >> 16) as u16));
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
    }
    let l = (x * x + y * y + z * z).sqrt();
    [x / l, y / l, z / l]
}

pub(crate) fn half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10) & 31;
    let fraction = u32::from(bits) & 1023;
    match exponent {
        0 => f32::from_bits(sign | (fraction as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13)),
    }
}

/// One pass over the packed vertices, split over the machine's cores.
#[cfg(test)]
fn unpack(packed: &[PackedVertex], indices: &[u8], with_stain: bool) -> SnowMesh {
    let n = packed.len();
    let mut mesh = SnowMesh {
        positions: vec![[0.0; 3]; n],
        normals: vec![[0.0; 3]; n],
        surface: vec![[0.0; 4]; n],
        velocities: vec![[0.0; 3]; n],
        indices: vec![0; indices.len() / 4],
        stain: if with_stain {
            vec![[0.0; 4]; n]
        } else {
            Vec::new()
        },
        glaze: if with_stain { vec![0.0; n] } else { Vec::new() },
    };
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(12);
    let chunk = n.div_ceil(workers).max(1 << 15);
    let SnowMesh {
        positions,
        normals,
        surface,
        velocities,
        indices: out,
        stain,
        glaze,
    } = &mut mesh;
    std::thread::scope(|scope| {
        scope.spawn(|| bytemuck::cast_slice_mut::<u32, u8>(out).copy_from_slice(indices));
        if with_stain {
            let parts = packed
                .chunks(chunk)
                .zip(positions.chunks_mut(chunk))
                .zip(normals.chunks_mut(chunk))
                .zip(surface.chunks_mut(chunk))
                .zip(velocities.chunks_mut(chunk))
                .zip(stain.chunks_mut(chunk))
                .zip(glaze.chunks_mut(chunk));
            for ((((((v, p), n), s), u), st), gl) in parts {
                scope.spawn(move || {
                    for (i, v) in v.iter().enumerate() {
                        p[i] = v.position;
                        n[i] = octahedral(v.normal);
                        s[i] = v.surface.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        u[i] = [
                            half(v.velocity[0] as u16),
                            half((v.velocity[0] >> 16) as u16),
                            half(v.velocity[1] as u16),
                        ];
                        st[i] = v.spare.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        let g = half((v.velocity[1] >> 16) as u16);
                        gl[i] = if g.is_finite() {
                            g.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                    }
                });
            }
        } else {
            let parts = packed
                .chunks(chunk)
                .zip(positions.chunks_mut(chunk))
                .zip(normals.chunks_mut(chunk))
                .zip(surface.chunks_mut(chunk))
                .zip(velocities.chunks_mut(chunk));
            for ((((v, p), n), s), u) in parts {
                scope.spawn(move || {
                    for (i, v) in v.iter().enumerate() {
                        p[i] = v.position;
                        n[i] = octahedral(v.normal);
                        s[i] = v.surface.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        u[i] = [
                            half(v.velocity[0] as u16),
                            half((v.velocity[0] >> 16) as u16),
                            half(v.velocity[1] as u16),
                        ];
                    }
                });
            }
        }
    });
    flip_degenerate_quad_diagonals(&mesh.positions, &mut mesh.indices);
    mesh
}

/// `emit_triangles` writes every Surface Nets quad as `[q0, q1, q2, q0, q2, q3]`
/// with its 4 vertices clamped strictly inside the 4 disjoint open cubes around
/// the crossed grid edge. No line can cross all 4 open quadrants in the plane
/// perpendicular to that edge, so if the `(q0, q2)` diagonal produces a
/// collinear zero-area triangle, flipping to `(q1, q3)` yields two strictly
/// positive-area triangles while preserving the exact watertight quad topology.
fn flip_degenerate_quad_diagonals(positions: &[[f32; 3]], indices: &mut [u32]) {
    for quad in indices.as_chunks_mut::<6>().0 {
        let [q0, q1, q2, r0, r2, q3] = *quad;
        if r0 != q0 || r2 != q2 {
            continue;
        }
        let min_ac = tri_area_sq(positions, q0, q1, q2).min(tri_area_sq(positions, q0, q2, q3));
        if min_ac > 0.0 {
            continue;
        }
        let min_bd = tri_area_sq(positions, q1, q2, q3).min(tri_area_sq(positions, q1, q3, q0));
        if min_bd > 0.0 {
            quad.copy_from_slice(&[q1, q2, q3, q1, q3, q0]);
        }
    }
}

fn tri_area_sq(positions: &[[f32; 3]], i0: u32, i1: u32, i2: u32) -> f64 {
    if i0 == i1 || i1 == i2 || i2 == i0 {
        return 0.0;
    }
    let (Some(&a), Some(&b), Some(&c)) = (
        positions.get(i0 as usize),
        positions.get(i1 as usize),
        positions.get(i2 as usize),
    ) else {
        return 0.0;
    };
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    let len_sq = cx * cx + cy * cy + cz * cz;
    if len_sq.is_finite() { len_sq } else { 0.0 }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v);
    if l2.is_finite() && l2 > 1e-18 {
        let inv = l2.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smootherstep_deriv(t: f32) -> f32 {
    if t <= 0.0 || t >= 1.0 {
        return 0.0;
    }
    30.0 * t * t * (t - 1.0) * (t - 1.0)
}

/// Compact CSR vertex 1-ring adjacency with deduplicated neighbors.
#[cfg(test)]
struct Adjacency {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

#[cfg(test)]
impl Adjacency {
    fn build(num_verts: usize, indices: &[u32]) -> Self {
        let mut deg = vec![0u32; num_verts];
        for &[a, b, c] in indices.as_chunks::<3>().0 {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia < num_verts && ib < num_verts && ic < num_verts {
                deg[ia] += 2;
                deg[ib] += 2;
                deg[ic] += 2;
            }
        }
        let mut raw_off = vec![0u32; num_verts + 1];
        for i in 0..num_verts {
            raw_off[i + 1] = raw_off[i] + deg[i];
        }
        let mut cursor = raw_off[..num_verts].to_vec();
        let mut raw = vec![0u32; raw_off[num_verts] as usize];
        let mut push = |u: u32, v: u32| {
            let s = cursor[u as usize] as usize;
            raw[s] = v;
            cursor[u as usize] += 1;
        };
        for &[a, b, c] in indices.as_chunks::<3>().0 {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia < num_verts && ib < num_verts && ic < num_verts {
                push(a, b);
                push(a, c);
                push(b, a);
                push(b, c);
                push(c, a);
                push(c, b);
            }
        }
        let mut offsets = vec![0u32; num_verts + 1];
        let mut write = 0usize;
        for i in 0..num_verts {
            let start = raw_off[i] as usize;
            let end = raw_off[i + 1] as usize;
            raw[start..end].sort_unstable();
            let mut prev = u32::MAX;
            for k in start..end {
                let nb = raw[k];
                if nb != prev && nb != i as u32 {
                    raw[write] = nb;
                    write += 1;
                    prev = nb;
                }
            }
            offsets[i + 1] = write as u32;
        }
        raw.truncate(write);
        Self {
            offsets,
            neighbors: raw,
        }
    }

    #[inline]
    fn of(&self, i: usize) -> &[u32] {
        &self.neighbors[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// Computes area-weighted geometric vertex normals and dual vertex areas (2x triangle area sum).
#[cfg(test)]
fn area_weighted_normals(
    positions: &[[f32; 3]],
    fallback: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = positions.len();
    let mut acc = vec![[0.0f32; 3]; n];
    let mut area = vec![0.0f32; n];
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let (a, b, c) = (positions[ia], positions[ib], positions[ic]);
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let l = dot3(cr, cr).sqrt();
        if !l.is_finite() || l <= 0.0 {
            continue;
        }
        for &idx in &[ia, ib, ic] {
            acc[idx][0] += cr[0];
            acc[idx][1] += cr[1];
            acc[idx][2] += cr[2];
            area[idx] += l;
        }
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let g = norm3(acc[i], fallback[i]);
        // Keep the field-gradient normal if a degenerate sliver ever disagrees.
        if dot3(g, fallback[i]) < 0.0 {
            out.push(fallback[i]);
        } else {
            out.push(g);
        }
    }
    (out, area)
}

/// Feature-preserving bilateral normal filtering and normal-guided vertex
/// projection. Eliminates periodic half-cell contour-line terracing on smooth
/// untouched slopes (where the nonlinear implicit field biases linear edge
/// crossings and single-cube trilinear gradients) while strictly preserving
/// sharp trench walls, boot prints, tire ruts, and fractured crust edges.
#[cfg(test)]
fn smooth_surface_bilateral(mesh: &mut SnowMesh, adj: &Adjacency, cell: f32) {
    let n = mesh.positions.len();
    if n == 0 || !cell.is_finite() || cell <= 0.0 {
        return;
    }
    let (mut fnrm, area) = area_weighted_normals(&mesh.positions, &mesh.normals, &mesh.indices);
    let mut next_n = fnrm.clone();

    // Gate smoothing off on fractured/damaged snow so broken crust & crumbs stay crisp.
    let intact: Vec<f32> = mesh
        .surface
        .iter()
        .map(|s| {
            (1.0 - smoothstep(0.06, 0.32, s[1]))
                * (1.0 - 0.65 * smoothstep(0.20, 0.60, s[0]))
        })
        .collect();

    // 1 - cos(12.8 deg) ~= 0.025: passes shallow contour-line ripples (~1-6 deg)
    // freely while blocking creases, ruts, and trench walls (> 22 deg).
    const INV_SIGMA_N_SQ: f32 = 1.0 / (0.025 * 0.025);
    const NORMAL_ITERS: usize = 10;
    const VERTEX_ITERS: usize = 6;
    let inv_2s2 = 1.0 / (2.0 * (0.85 * cell) * (0.85 * cell));
    let inv_sh2 = 1.0 / ((0.06 * cell) * (0.06 * cell));
    let max_step = 0.04 * cell;
    let max_total = 0.10 * cell;

    use rayon::prelude::*;
    const PAR_MIN: usize = 16_384;

    // 1. Bilateral normal filtering (area-weighted, unbiased on inclined planes).
    let positions = &mesh.positions;
    let filter_normal = |i: usize, fnrm: &[[f32; 3]]| -> [f32; 3] {
        let g = intact[i];
        if g <= 0.01 {
            return fnrm[i];
        }
        let ni = fnrm[i];
        let pi = positions[i];
        let w_self = (0.25 * area[i]).max(1e-12);
        let mut sx = w_self * ni[0];
        let mut sy = w_self * ni[1];
        let mut sz = w_self * ni[2];
        for &ju in adj.of(i) {
            let j = ju as usize;
            let nj = fnrm[j];
            let dn = (1.0 - dot3(ni, nj)).max(0.0);
            if dn > 0.08 {
                continue;
            }
            let pj = positions[j];
            let dx = pj[0] - pi[0];
            let dy = pj[1] - pi[1];
            let dz = pj[2] - pi[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let w = area[j] * (-(dn * dn) * INV_SIGMA_N_SQ - d2 * inv_2s2).exp();
            sx += w * nj[0];
            sy += w * nj[1];
            sz += w * nj[2];
        }
        let avg = norm3([sx, sy, sz], ni);
        if g >= 0.999 {
            avg
        } else {
            norm3(
                [
                    ni[0] + g * (avg[0] - ni[0]),
                    ni[1] + g * (avg[1] - ni[1]),
                    ni[2] + g * (avg[2] - ni[2]),
                ],
                ni,
            )
        }
    };
    for _ in 0..NORMAL_ITERS {
        if n >= PAR_MIN {
            next_n
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| *dst = filter_normal(i, &fnrm));
        } else {
            for (i, dst) in next_n.iter_mut().enumerate() {
                *dst = filter_normal(i, &fnrm);
            }
        }
        std::mem::swap(&mut fnrm, &mut next_n);
    }

    // 2. Bilateral normal-guided vertex projection (removes sub-cell height ripples
    //    without shrinking sharp edges or flat-box volume).
    let mut disp = vec![0.0f32; n];
    let mut next_p = mesh.positions.clone();
    let project_vert = |i: usize, pos: &[[f32; 3]], d_cur: f32| -> ([f32; 3], f32) {
        let g = intact[i];
        let pi = pos[i];
        if g <= 0.01 {
            return (pi, d_cur);
        }
        let ni = fnrm[i];
        let mut h_sum = 0.0f32;
        let mut w_sum = 0.0f32;
        for &ju in adj.of(i) {
            let j = ju as usize;
            let nj = fnrm[j];
            let dn = (1.0 - dot3(ni, nj)).max(0.0);
            if dn > 0.08 {
                continue;
            }
            let pj = pos[j];
            let dp = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
            let h = dot3(dp, ni);
            let d2 = dot3(dp, dp);
            let w = (-(dn * dn) * INV_SIGMA_N_SQ - h * h * inv_sh2 - d2 * inv_2s2).exp();
            h_sum += w * h;
            w_sum += w;
        }
        if w_sum <= 1e-8 {
            return (pi, d_cur);
        }
        let raw_step = (0.6 * g * (h_sum / w_sum)).clamp(-max_step, max_step);
        let new_disp = (d_cur + raw_step).clamp(-max_total, max_total);
        let step = new_disp - d_cur;
        (
            [
                pi[0] + ni[0] * step,
                pi[1] + ni[1] * step,
                pi[2] + ni[2] * step,
            ],
            new_disp,
        )
    };
    for _ in 0..VERTEX_ITERS {
        let pos = &mesh.positions;
        if n >= PAR_MIN {
            next_p
                .par_iter_mut()
                .zip(disp.par_iter_mut())
                .enumerate()
                .for_each(|(i, (dst, d))| {
                    let (p, nd) = project_vert(i, pos, *d);
                    *dst = p;
                    *d = nd;
                });
        } else {
            for i in 0..n {
                let (p, nd) = project_vert(i, pos, disp[i]);
                next_p[i] = p;
                disp[i] = nd;
            }
        }
        std::mem::swap(&mut mesh.positions, &mut next_p);
    }

    // 3. Write filtered shading normals (keeping raw normals on damaged snow).
    for i in 0..n {
        let g = intact[i];
        if g >= 0.999 {
            mesh.normals[i] = fnrm[i];
        } else if g > 0.01 {
            let r = mesh.normals[i];
            let f = fnrm[i];
            mesh.normals[i] = norm3(
                [
                    r[0] + g * (f[0] - r[0]),
                    r[1] + g * (f[1] - r[1]),
                    r[2] + g * (f[2] - r[2]),
                ],
                r,
            );
        }
    }
}

/// Smooth normal-aware tangential diffusion of surface attributes in full f32
/// precision. Stain is diffused in premultiplied `(rgb * a, a)` space and its
/// pigment RGB is dilated 2 rings into the `a == 0` halo so triangle
/// interpolation never produces a muddy dark fringe along the soaked perimeter.
#[cfg(test)]
fn diffuse_surface_attributes(mesh: &mut SnowMesh, adj: &Adjacency, cell: f32, with_stain: bool) {
    let n = mesh.positions.len();
    if n == 0 || !cell.is_finite() || cell <= 0.0 {
        return;
    }
    // Precompute isotropic clamped cotangent edge weights aligned with
    // `adj.neighbors` (sorted per vertex). On triangulated Surface Nets quads,
    // cot(90 deg) == 0 eliminates diagonal-split anisotropy completely.
    let mut weights = vec![0.0f32; adj.neighbors.len()];
    let add_edge_w = |weights: &mut [f32], u: usize, v: u32, w: f32| {
        let base = adj.offsets[u] as usize;
        let end = adj.offsets[u + 1] as usize;
        // Surface Nets vertices have degree ~4..6; linear scan avoids branchy binary search.
        for k in base..end {
            if adj.neighbors[k] == v {
                weights[k] += w;
                break;
            }
        }
    };
    let cot_at = |p: [f32; 3], q: [f32; 3], r: [f32; 3]| -> f32 {
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let cr = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let sin_l = dot3(cr, cr).sqrt();
        if !sin_l.is_finite() || sin_l <= 1e-12 {
            return 0.0;
        }
        (dot3(u, v) / sin_l).clamp(0.0, 4.0)
    };
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let (pa, pb, pc) = (mesh.positions[ia], mesh.positions[ib], mesh.positions[ic]);
        let ca = 0.5 * cot_at(pa, pb, pc);
        let cb = 0.5 * cot_at(pb, pc, pa);
        let cc = 0.5 * cot_at(pc, pa, pb);
        if ca > 0.0 {
            add_edge_w(&mut weights, ib, i2, ca);
            add_edge_w(&mut weights, ic, i1, ca);
        }
        if cb > 0.0 {
            add_edge_w(&mut weights, ic, i0, cb);
            add_edge_w(&mut weights, ia, i2, cb);
        }
        if cc > 0.0 {
            add_edge_w(&mut weights, ia, i1, cc);
            add_edge_w(&mut weights, ib, i0, cc);
        }
    }
    let mut w_totals = vec![0.0f32; n];
    for i in 0..n {
        let ni = mesh.normals[i];
        let a = adj.offsets[i] as usize;
        let b = adj.offsets[i + 1] as usize;
        let mut sum = 0.0f32;
        for k in a..b {
            let j = adj.neighbors[k] as usize;
            let nd = dot3(ni, mesh.normals[j]).max(0.0);
            let w = weights[k] * nd * nd;
            weights[k] = w;
            sum += w;
        }
        w_totals[i] = sum;
    }

    // Gentle 1-pass tangential smoothing of compaction & damage (and base wetness
    // when uncoupled) to remove residual sub-cell/8-bit quantization.
    {
        const LAMBDA_STATE: f32 = 0.22;
        let mut next_s = mesh.surface.clone();
        use rayon::prelude::*;
        let surf = &mesh.surface;
        let smooth_one = |i: usize, dst: &mut [f32; 4]| {
            let wt = w_totals[i];
            if wt <= 1e-8 {
                return;
            }
            let a = adj.offsets[i] as usize;
            let b = adj.offsets[i + 1] as usize;
            let mut acc = [0.0f32; 3];
            for k in a..b {
                let w = weights[k];
                if w <= 0.0 {
                    continue;
                }
                let sj = surf[adj.neighbors[k] as usize];
                acc[0] += w * sj[0];
                acc[1] += w * sj[1];
                acc[2] += w * sj[2];
            }
            let inv = 1.0 / wt;
            let si = surf[i];
            dst[0] = si[0] + LAMBDA_STATE * (acc[0] * inv - si[0]);
            dst[1] = si[1] + LAMBDA_STATE * (acc[1] * inv - si[1]);
            if !with_stain {
                dst[2] = si[2] + LAMBDA_STATE * (acc[2] * inv - si[2]);
            }
        };
        if n >= 16_384 {
            next_s
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| smooth_one(i, dst));
        } else {
            for (i, dst) in next_s.iter_mut().enumerate() {
                smooth_one(i, dst);
            }
        }
        mesh.surface = next_s;
    }

    if !with_stain || mesh.stain.len() != n {
        return;
    }

    // Pack [r*a, g*a, b*a, a, wet, glaze] for cache-friendly multi-pass diffusion.
    let has_glaze = mesh.glaze.len() == n;
    let mut cur: Vec<[f32; 6]> = (0..n)
        .map(|i| {
            let st = mesh.stain[i];
            let a = st[3].clamp(0.0, 1.0);
            [
                st[0] * a,
                st[1] * a,
                st[2] * a,
                a,
                mesh.surface[i][2],
                if has_glaze { mesh.glaze[i] } else { 0.0 },
            ]
        })
        .collect();
    let mut next = cur.clone();

    // Diffuse pigment stain slightly wider than wetness/glaze (10 vs 6 passes)
    // so a pigmented pool's capillary wicking halo is never outrun by an
    // unstained grey wet-only ring (clear water has stain == 0 everywhere).
    const STAIN_ITERS: usize = 10;
    const WET_ITERS: usize = 6;
    const LAMBDA_STAIN: f32 = 0.6;
    use rayon::prelude::*;
    let any_stain_or_wet = cur.iter().any(|c| c[3] > 0.0 || c[4] > 0.0 || c[5] > 0.0);
    let any_stain = cur.iter().any(|c| c[3] > 0.0);
    if any_stain_or_wet {
        let iters = if any_stain { STAIN_ITERS } else { WET_ITERS };
        let step_v = |i: usize, cur: &[[f32; 6]], chans: usize| -> [f32; 6] {
            let wt = w_totals[i];
            let ci = cur[i];
            if wt <= 1e-8 {
                return ci;
            }
            let a = adj.offsets[i] as usize;
            let b = adj.offsets[i + 1] as usize;
            let mut acc = [0.0f32; 6];
            for k in a..b {
                let w = weights[k];
                if w <= 0.0 {
                    continue;
                }
                let cj = cur[adj.neighbors[k] as usize];
                for c in 0..chans {
                    acc[c] += w * cj[c];
                }
            }
            let inv = 1.0 / wt;
            let mut out = ci;
            for c in 0..chans {
                out[c] = ci[c] + LAMBDA_STAIN * (acc[c] * inv - ci[c]);
            }
            out
        };
        for iter in 0..iters {
            let chans = if iter < WET_ITERS { 6 } else { 4 };
            if n >= 16_384 {
                next.par_iter_mut()
                    .enumerate()
                    .for_each(|(i, dst)| *dst = step_v(i, &cur, chans));
            } else {
                for (i, dst) in next.iter_mut().enumerate() {
                    *dst = step_v(i, &cur, chans);
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
    }

    // Un-premultiply and clip microscopic diffusion tails so untouched snow
    // remains strictly 0.0 white.
    const AMT_EPS: f32 = 1e-3;
    for i in 0..n {
        let c = cur[i];
        let a = c[3].clamp(0.0, 1.0);
        if a >= AMT_EPS {
            let inv_a = 1.0 / a;
            mesh.stain[i] = [
                (c[0] * inv_a).clamp(0.0, 1.0),
                (c[1] * inv_a).clamp(0.0, 1.0),
                (c[2] * inv_a).clamp(0.0, 1.0),
                a,
            ];
        } else {
            mesh.stain[i] = [0.0; 4];
        }
        mesh.surface[i][2] = c[4].clamp(0.0, 1.0);
        if has_glaze {
            mesh.glaze[i] = if c[5] >= AMT_EPS {
                c[5].clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }

    // 2-ring pigment RGB dilation into zero-alpha border vertices (alpha stays
    // strictly 0.0 so they render as pure white snow, while preventing RGB
    // interpolation toward black across perimeter triangles).
    if !any_stain {
        return;
    }
    for _ in 0..2 {
        let prev = mesh.stain.clone();
        for i in 0..n {
            let si = prev[i];
            if si[3] > 0.0 || si[0] + si[1] + si[2] > 1e-4 {
                continue;
            }
            let mut rgb = [0.0f32; 3];
            let mut ws = 0.0f32;
            for &ju in adj.of(i) {
                let sj = prev[ju as usize];
                if sj[0] + sj[1] + sj[2] > 1e-4 {
                    let w = sj[3].max(1e-3);
                    rgb[0] += w * sj[0];
                    rgb[1] += w * sj[1];
                    rgb[2] += w * sj[2];
                    ws += w;
                }
            }
            if ws > 0.0 {
                mesh.stain[i] = [rgb[0] / ws, rgb[1] / ws, rgb[2] / ws, 0.0];
            }
        }
    }
}

#[cfg(test)]
fn refine_mesh(mesh: &mut SnowMesh, cell: f32, with_stain: bool) {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return;
    }
    let adj = Adjacency::build(mesh.positions.len(), &mesh.indices);
    smooth_surface_bilateral(mesh, &adj, cell);
    diffuse_surface_attributes(mesh, &adj, cell, with_stain);
    flip_degenerate_quad_diagonals(&mesh.positions, &mut mesh.indices);
}

/// Smoothly tapers and conforms a solved snow mesh's outer perimeter band onto
/// the underlying receiver ground described by `skirt`, matching both exact
/// ground height and ground normal (C2 continuous, including corners) with no
/// vertical cliff, no cracks/holes, and a tucked underside that avoids dark
/// thin-shell SSS seams against surrounding static terrain.
pub fn apply_boundary_skirt(mesh: &mut SnowMesh, skirt: &CoverSkirt, cell: f32) {
    if mesh.positions.is_empty()
        || !skirt.feather_m.is_finite()
        || skirt.feather_m <= 0.0
        || !cell.is_finite()
        || cell <= 0.0
    {
        return;
    }
    // Keep the entire rounded Surface Nets outer shoulder inside the `w == 0`
    // flat-to-ground rim so no vertical lip protrudes above the terrain.
    let rim_pad = (1.25 * cell).min(0.45 * skirt.feather_m);
    let span = (skirt.feather_m - rim_pad).max(1e-6);
    let outer_reach = 2.5 * cell;
    let max_above = skirt.depth_m * 2.5 + 4.0 * cell;
    let max_below = 3.0 * cell;
    let has_stain = mesh.stain.len() == mesh.positions.len();
    let has_glaze = mesh.glaze.len() == mesh.positions.len();
    let has_surface = mesh.surface.len() == mesh.positions.len();

    for i in 0..mesh.positions.len() {
        let p = mesh.positions[i];
        let (x, y, z) = (p[0], p[1], p[2]);
        let dx_lo = x - skirt.min[0];
        let dx_hi = skirt.max[0] - x;
        let dy_lo = y - skirt.min[1];
        let dy_hi = skirt.max[1] - y;
        let dx = dx_lo.min(dx_hi);
        let dy = dy_lo.min(dy_hi);
        if dx < -outer_reach || dy < -outer_reach {
            continue;
        }
        if dx >= skirt.feather_m && dy >= skirt.feather_m {
            continue;
        }
        let Some((zg, ng)) = skirt.sample(x, y) else {
            continue;
        };
        let h = z - zg;
        if h > max_above || h < -max_below {
            continue;
        }

        let tx = ((dx - rim_pad) / span).clamp(0.0, 1.0);
        let ty = ((dy - rim_pad) / span).clamp(0.0, 1.0);
        let wx = smootherstep(tx);
        let wy = smootherstep(ty);
        let w = wx * wy;

        let sx = if dx_lo <= dx_hi { 1.0 } else { -1.0 };
        let sy = if dy_lo <= dy_hi { 1.0 } else { -1.0 };
        let dwdx = if dx > rim_pad && dx < skirt.feather_m {
            smootherstep_deriv(tx) * (sx / span) * wy
        } else {
            0.0
        };
        let dwdy = if dy > rim_pad && dy < skirt.feather_m {
            wx * smootherstep_deriv(ty) * (sy / span)
        } else {
            0.0
        };

        let ni = mesh.normals[i];
        let ndot = dot3(ni, ng);
        if ndot >= 0.15 {
            mesh.positions[i][2] = zg + w * h;
            // Exact analytical normal of z_new(x, y) = z_g(x, y) + w(x, y) * (z(x, y) - z_g(x, y)).
            let n_new = if ni[2] > 0.35 && ng[2] > 0.1 {
                let ggx = -ng[0] / ng[2];
                let ggy = -ng[1] / ng[2];
                let gix = -ni[0] / ni[2];
                let giy = -ni[1] / ni[2];
                let gx = ggx + w * (gix - ggx) + h * dwdx;
                let gy = ggy + w * (giy - ggy) + h * dwdy;
                norm3([-gx, -gy, 1.0], ng)
            } else {
                norm3(
                    [
                        ng[0] + w * (ni[0] - ng[0]),
                        ng[1] + w * (ni[1] - ng[1]),
                        ng[2] + w * (ni[2] - ng[2]),
                    ],
                    ng,
                )
            };
            mesh.normals[i] = n_new;
        } else {
            // Side-wall and underside vertices: tuck strictly below the ground
            // surface in monotonic order of `h` so no cliff pokes above ground,
            // no side-wall quad collapses/inverts, and the slab retains volume
            // beneath the terrain for Random-Walk SSS.
            let up_fac = smoothstep(-0.25, 0.15, ndot);
            let h_ord = (h / cell).clamp(-1.0, 1.0);
            let sink = (1.0 - up_fac) * 0.6 * cell + 0.08 * cell * (1.0 - h_ord) + 1e-4;
            let z_tucked = (zg - sink).min(z);
            mesh.positions[i][2] = z_tucked + w * (z - z_tucked);
        }

        // Fade dynamic surface attributes in the outer half of the feather band
        // so the rim matches surrounding static `snow_look()` defaults seamlessly.
        let t_min = tx.min(ty);
        if t_min < 0.5 {
            let aw = smootherstep(t_min * 2.0);
            if has_surface {
                mesh.surface[i][0] *= aw;
                mesh.surface[i][1] *= aw;
                mesh.surface[i][2] *= aw;
            }
            if has_stain {
                mesh.stain[i][3] *= aw;
            }
            if has_glaze {
                mesh.glaze[i] *= aw;
            }
        }
    }
    flip_degenerate_quad_diagonals(&mesh.positions, &mut mesh.indices);
}

impl SnowSolver {
    /// Destroys all transient GPU mesher buffers immediately.
    pub(crate) fn release_mesh_scratch(&mut self) {
        for slot in [
            Slot::Bricks,
            Slot::BrickKeys,
            Slot::BrickInfo,
            Slot::BrickChunks,
            Slot::Field,
            Slot::RoughField,
            Slot::Totals,
            Slot::MeshArgs,
            Slot::Vertices,
            Slot::Triangles,
        ] {
            self.remove_slot(slot);
        }
        if let Some(refine) = &mut self.refine {
            refine.release_scratch();
        }
        self.mesh_capacity = MeshCapacity::default();
    }

    fn ensure_refine(&mut self) {
        if self.refine.is_none() {
            self.refine = Some(RefineGpu::new(&self.ctx));
        }
    }

    /// Returns `(committed_bricks, total_candidate_bricks)` from the most
    /// recent GPU-resident [`Self::mesh`] call.
    #[must_use]
    pub fn last_mesh_bricks(&self) -> (u32, u32) {
        self.brick_mesh_cache.last_counts()
    }

    fn ensure_mesh_claim_buffers(&mut self, min_keys: u32) -> SnowResult<()> {
        if !self.buffers.contains_key(&Slot::Totals) {
            self.put(Slot::Totals, "snow mesh totals", 32, Usage::empty())?;
            self.put(Slot::MeshArgs, "snow mesh args", 64, Usage::INDIRECT)?;
        }
        if !self.buffers.contains_key(&Slot::Bricks) {
            let pages = self.page_count()? * 4;
            self.put(Slot::Bricks, "snow brick pages", pages, Usage::empty())?;
        }
        if min_keys > self.mesh_capacity.brick_keys {
            let k = u64::from(min_keys);
            self.put(Slot::BrickKeys, "snow bricks", (k + 1) * 4, Usage::empty())?;
            self.mesh_capacity.brick_keys = min_keys;
        }
        Ok(())
    }

    /// Writes per-particle `[wetness, stain_amount, stain_r, stain_g, stain_b]`
    /// (enabling coupling buffers if needed) for deterministic seeding and tests.
    pub fn write_wet_stain(&mut self, values: &[[f32; 5]]) -> SnowResult<()> {
        self.page_in_all()?;
        if values.len() != self.particles as usize {
            return Err(crate::SnowError::InvalidConfig(format!(
                "wet_stain length {} does not match particle count {}",
                values.len(),
                self.particles
            )));
        }
        self.enable_coupling()?;
        if let Some(gpu) = self.coupling.as_mut() {
            gpu.ever_had_liquid = true;
        }
        if values.is_empty() {
            return Ok(());
        }
        let pack = |a: f32, b: f32| -> f32 {
            let qa = (a.clamp(0.0, 1.0) * 65535.0).round() as u32;
            let qb = (b.clamp(0.0, 1.0) * 65535.0).round() as u32;
            f32::from_bits(qa | (qb << 16))
        };
        let raw: Vec<[f32; 4]> = values
            .iter()
            .map(|&[w, amt, r, g, b]| [pack(w, 0.0), pack(amt, 0.0), pack(r, g), pack(b, 0.0)])
            .collect();
        self.ctx.queue.write_buffer(
            &self.buffers[&Slot::WetStain(self.particle_side)],
            0,
            bytemuck::cast_slice(&raw),
        );
        Ok(())
    }

    fn ensure_mesh_field_buffers(&mut self, need_bricks: u32) -> SnowResult<()> {
        if need_bricks <= self.mesh_capacity.bricks {
            return Ok(());
        }
        let target = need_bricks.saturating_add(need_bricks / 8).saturating_add(64);
        let b = u64::from(target);
        // Free all old field scratch together before allocating larger buffers.
        let mut freed = 0u64;
        for slot in [
            Slot::Field,
            Slot::RoughField,
            Slot::BrickInfo,
            Slot::BrickChunks,
        ] {
            freed += self.remove_slot(slot);
        }
        if freed >= 64 * 1024 * 1024 {
            poll_wait(&self.ctx);
        }
        self.put(Slot::Field, "snow field", b * 2048, Usage::empty())?;
        self.put(
            Slot::RoughField,
            "snow rough field",
            b * 4096,
            Usage::empty(),
        )?;
        self.put(Slot::BrickInfo, "snow brick info", b * 72, Usage::empty())?;
        self.put(
            Slot::BrickChunks,
            "snow brick chunks",
            (b / 256 + 2) * 8,
            Usage::empty(),
        )?;
        self.mesh_capacity.bricks = target;
        Ok(())
    }

    fn ensure_mesh_output_buffers(&mut self, need_verts: u32, need_quads: u32) -> SnowResult<()> {
        if need_verts > self.mesh_capacity.vertices {
            let target = need_verts.saturating_add(need_verts / 8).saturating_add(64);
            self.put(
                Slot::Vertices,
                "snow vertices",
                u64::from(target) * 32,
                Usage::empty(),
            )?;
            self.mesh_capacity.vertices = target;
        }
        if need_quads > self.mesh_capacity.quads {
            let target = need_quads.saturating_add(need_quads / 8).saturating_add(64);
            self.put(
                Slot::Triangles,
                "snow triangles",
                u64::from(target) * 24,
                Usage::empty(),
            )?;
            self.mesh_capacity.quads = target;
        }
        Ok(())
    }

    /// Runs Surface Nets on the currently binned GPU-resident particles using
    /// exact-count allocation and interior-brick culling. Returns `(vertices,
    /// quads)` byte counts written into `Slot::Vertices` / `Slot::Triangles`.
    fn run_mesh_resident(&mut self, blocks: u32) -> SnowResult<(u32, u32)> {
        if blocks == 0 {
            return Ok((0, 0));
        }
        let initial_keys = if self.mesh_capacity.brick_keys == 0 {
            blocks.saturating_add(512)
        } else {
            self.mesh_capacity.brick_keys
        };
        self.ensure_mesh_claim_buffers(initial_keys)?;

        let block_groups = blocks.div_ceil(64).max(1);
        use At::*;
        let need_bricks = loop {
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.buffers[&Slot::Bricks], 0, None);
            self.record(
                &mut encoder,
                "bricks",
                &[
                    ("mesh.begin", Once),
                    ("mesh.mark_full", Groups(block_groups)),
                    ("mesh.mark_interior", Groups(block_groups)),
                    ("mesh.claim", Groups(block_groups)),
                ],
                0,
            );
            self.ctx.queue.submit([encoder.finish()]);
            let t = self
                .ctx
                .read_buffer_typed::<u32>(&self.buffers[&Slot::Totals], 4)?;
            if t[0] > self.mesh_capacity.brick_keys {
                let grown = t[0].saturating_add(t[0] / 8).saturating_add(64);
                self.ensure_mesh_claim_buffers(grown)?;
                continue;
            }
            break t[0];
        };
        if need_bricks == 0 {
            return Ok((0, 0));
        }
        self.ensure_mesh_field_buffers(need_bricks)?;

        if let Some(clock) = &self.clock {
            clock.begin();
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        self.record(
            &mut encoder,
            "bricks",
            &[("mesh.plan", Once), ("mesh.number", Mesh(1))],
            0,
        );
        self.record(
            &mut encoder,
            "splat",
            &[
                ("mesh.splat", Mesh(0)),
                ("mesh.close", Mesh(0)),
                ("mesh.open", Mesh(0)),
                ("mesh.relax", Mesh(0)),
            ],
            0,
        );
        self.record(
            &mut encoder,
            "surface",
            &[
                ("mesh.classify", Mesh(0)),
                ("mesh.scan_chunk", Mesh(2)),
                ("mesh.scan_top", Once),
                ("mesh.scan_finish", Mesh(1)),
            ],
            0,
        );
        if let Some(clock) = &self.clock {
            clock.resolve(&mut encoder);
        }
        self.ctx.queue.submit([encoder.finish()]);
        let t = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&Slot::Totals], 4)?;
        let (need_verts, need_quads) = (t[1], t[2]);
        if need_verts == 0 || need_quads == 0 {
            return Ok((0, 0));
        }
        self.ensure_mesh_output_buffers(need_verts, need_quads)?;

        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        if self.coupling.is_some() {
            self.encode_emit_vertices_coupled(&mut encoder);
            self.record(
                &mut encoder,
                "surface",
                &[("mesh.emit_triangles", Mesh(0))],
                0,
            );
        } else {
            self.record(
                &mut encoder,
                "surface",
                &[
                    ("mesh.emit_vertices", Mesh(0)),
                    ("mesh.emit_triangles", Mesh(0)),
                ],
                0,
            );
        }
        self.ctx.queue.submit([encoder.finish()]);
        if let Some(clock) = &self.clock {
            self.stats
                .timings
                .retain(|(l, _)| !matches!(*l, "bricks" | "splat" | "surface"));
            self.stats.timings.extend(clock.read(&self.ctx)?);
        }
        self.record_peak_vram();
        Ok((need_verts, need_quads))
    }

    /// Runs Surface Nets extraction AND deterministic GPU refinement on an
    /// explicit brick list `[commit | refine_halo | field_halo]`.
    /// Returns `(total_verts, total_quads, commit_verts, commit_quads)`.
    fn run_mesh_for_keys(
        &mut self,
        blocks: u32,
        keys: &[u32],
        n_refine: u32,
        n_commit: u32,
        with_stain: bool,
    ) -> SnowResult<(u32, u32, u32, u32)> {
        let n_total = keys.len() as u32;
        if blocks == 0 || n_total == 0 {
            return Ok((0, 0, 0, 0));
        }
        self.ensure_mesh_claim_buffers(n_total)?;
        self.ensure_mesh_field_buffers(n_total)?;

        self.ctx.queue.write_buffer(
            &self.buffers[&Slot::BrickKeys],
            0,
            bytemuck::cast_slice(keys),
        );
        let init_totals = [n_total, 0, 0, 0, n_refine, n_commit, 0, 0];
        self.ctx.queue.write_buffer(
            &self.buffers[&Slot::Totals],
            0,
            bytemuck::cast_slice(&init_totals),
        );

        let block_groups = blocks.div_ceil(64).max(1);
        use At::*;
        if let Some(clock) = &self.clock {
            clock.begin();
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers[&Slot::Bricks], 0, None);
        self.record(
            &mut encoder,
            "bricks",
            &[
                ("mesh.mark_full", Groups(block_groups)),
                ("mesh.mark_interior", Groups(block_groups)),
                ("mesh.plan", Once),
                ("mesh.number", Mesh(1)),
            ],
            0,
        );
        self.record(
            &mut encoder,
            "splat",
            &[
                ("mesh.splat", Mesh(0)),
                ("mesh.close", Mesh(0)),
                ("mesh.open", Mesh(0)),
                ("mesh.relax", Mesh(0)),
            ],
            0,
        );
        self.record(
            &mut encoder,
            "surface",
            &[
                ("mesh.classify", Mesh(0)),
                ("mesh.scan_chunk", Mesh(2)),
                ("mesh.scan_top", Once),
                ("mesh.scan_finish", Mesh(1)),
            ],
            0,
        );
        self.ctx.queue.submit([encoder.finish()]);

        let t = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&Slot::Totals], 8)?;
        let (need_verts, need_quads, commit_verts, commit_quads) = (t[1], t[2], t[6], t[7]);
        if need_verts == 0 || need_quads == 0 {
            if let Some(clock) = &self.clock {
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                clock.resolve(&mut enc);
                self.ctx.queue.submit([enc.finish()]);
                self.stats
                    .timings
                    .retain(|(l, _)| !matches!(*l, "bricks" | "splat" | "surface" | "refine"));
                self.stats.timings.extend(clock.read(&self.ctx)?);
            }
            return Ok((need_verts, need_quads, commit_verts, commit_quads));
        }

        self.ensure_mesh_output_buffers(need_verts, need_quads)?;
        self.ensure_refine();

        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        if with_stain {
            self.encode_emit_vertices_coupled(&mut encoder);
            self.record(
                &mut encoder,
                "surface",
                &[("mesh.emit_triangles", Mesh(3))],
                0,
            );
        } else {
            self.record(
                &mut encoder,
                "surface",
                &[
                    ("mesh.emit_vertices", Mesh(0)),
                    ("mesh.emit_triangles", Mesh(3)),
                ],
                0,
            );
        }
        {
            let refine = self.refine.as_mut().expect("refine initialized");
            refine.encode(
                &self.ctx,
                &mut encoder,
                self.clock.as_ref(),
                &self.buffers[&Slot::Vertices],
                &self.buffers[&Slot::Triangles],
                need_verts,
                need_quads,
                self.config.cell,
                with_stain,
            )?;
        }
        if let Some(clock) = &self.clock {
            clock.resolve(&mut encoder);
        }
        self.ctx.queue.submit([encoder.finish()]);
        if let Some(clock) = &self.clock {
            self.stats
                .timings
                .retain(|(l, _)| !matches!(*l, "bricks" | "splat" | "surface" | "refine"));
            self.stats.timings.extend(clock.read(&self.ctx)?);
        }
        self.record_peak_vram();
        Ok((need_verts, need_quads, commit_verts, commit_quads))
    }

    fn compute_resident_block_hashes(&mut self, blocks: u32) -> SnowResult<Vec<BlockHash>> {
        self.ensure_refine();
        let p = self.particle_side;
        let with_stain = self.coupling.is_some();
        let inputs = HashInputs {
            full_keys: &self.buffers[&Slot::FullKeys],
            full_pages: &self.buffers[&Slot::FullPages],
            cells: &self.buffers[&Slot::Cells],
            place: &self.buffers[&Slot::Place(p)],
            strain_a: &self.buffers[&Slot::StrainA(p)],
            strain_b: &self.buffers[&Slot::StrainB(p)],
            motion: &self.buffers[&Slot::Motion(p)],
            wet_stain: with_stain.then(|| &self.buffers[&Slot::WetStain(p)]),
        };
        let refine = self.refine.as_mut().expect("refine initialized");
        refine.compute_block_hashes(&self.ctx, &mut self.staging, blocks, &inputs)
    }

    fn prepare_resident_mesh(&mut self) -> SnowResult<()> {
        if !self.sorted {
            self.sort_all()?;
        }
        if self.coupling.is_some() && self.frame() == 0 {
            // `encode_emit_vertices_coupled` reads `Slot::Now`, which is
            // otherwise only written on `step_frame()`; populate it on frame 0.
            self.prepare_air(0)?;
        }
        Ok(())
    }

    fn mesh_resident_inner(&mut self, force_full: bool, update_cache: bool) -> SnowResult<SnowMesh> {
        self.prepare_resident_mesh()?;
        let blocks = self.gpu_blocks;
        if blocks == 0 {
            if update_cache {
                self.brick_mesh_cache.clear();
            }
            return Ok(SnowMesh::default());
        }
        let with_stain = self.coupling.is_some();
        let pages = self.pages;
        let hashes = self.compute_resident_block_hashes(blocks)?;

        let mut try_force_full = force_full;
        loop {
            let (plan, new_hashes) =
                self.brick_mesh_cache
                    .plan(pages, &hashes, with_stain, try_force_full);

            if plan.incremental && plan.keys.is_empty() {
                if update_cache {
                    self.brick_mesh_cache.last_committed = 0;
                    self.brick_mesh_cache.last_incremental = true;
                }
                let mesh = self.brick_mesh_cache.stitch(pages, with_stain);
                self.refresh_stats_memory();
                return Ok(mesh);
            }

            if plan.keys.is_empty() {
                if update_cache {
                    self.brick_mesh_cache.clear();
                    self.brick_mesh_cache.valid = true;
                    self.brick_mesh_cache.with_stain = with_stain;
                    self.brick_mesh_cache.pages = pages;
                    self.brick_mesh_cache.block_hashes = new_hashes;
                    self.brick_mesh_cache.last_committed = 0;
                    self.brick_mesh_cache.last_total = 0;
                    self.brick_mesh_cache.last_incremental = false;
                }
                self.refresh_stats_memory();
                return Ok(SnowMesh::default());
            }

            let (total_verts, total_quads, commit_verts, commit_quads) = self.run_mesh_for_keys(
                blocks,
                &plan.keys,
                plan.n_refine as u32,
                plan.n_commit as u32,
                with_stain,
            )?;

            if !update_cache {
                if total_verts == 0 || total_quads == 0 {
                    self.refresh_stats_memory();
                    return Ok(SnowMesh::default());
                }
                let vb = u64::from(total_verts) * size_of::<RefinedVertex>() as u64;
                let ib = u64::from(total_quads) * 24;
                let refined_buf = self.refine.as_ref().expect("refine").refined_buffer();
                let sources = [(refined_buf, vb), (&self.buffers[&Slot::Triangles], ib)];
                let mesh = self.staging.read(&self.ctx, &sources, |bytes| {
                    let (vs, is) = bytes.split_at(vb as usize);
                    unpack_refined(bytemuck::cast_slice(vs), is, with_stain)
                })?;
                self.refresh_stats_memory();
                return Ok(mesh);
            }

            if total_verts == 0 || total_quads == 0 {
                if !plan.incremental {
                    self.brick_mesh_cache.clear();
                    self.brick_mesh_cache.valid = true;
                    self.brick_mesh_cache.with_stain = with_stain;
                    self.brick_mesh_cache.pages = pages;
                    self.brick_mesh_cache.block_hashes = new_hashes;
                    self.brick_mesh_cache.last_committed = plan.n_commit as u32;
                    self.brick_mesh_cache.last_total = plan.total_candidates as u32;
                    self.brick_mesh_cache.last_incremental = false;
                    self.refresh_stats_memory();
                    return Ok(SnowMesh::default());
                }
                if total_verts > 0 {
                    try_force_full = true;
                    continue;
                }
                // Incremental region became completely empty (e.g. melted away).
                let info_bytes = (plan.keys.len() as u64) * size_of::<GpuBrickInfo>() as u64;
                let infos = self.staging.read(
                    &self.ctx,
                    &[(&self.buffers[&Slot::BrickInfo], info_bytes)],
                    |bytes| bytemuck::cast_slice::<u8, GpuBrickInfo>(bytes).to_vec(),
                )?;
                if !self.brick_mesh_cache.commit(
                    pages,
                    with_stain,
                    &plan,
                    new_hashes,
                    &infos,
                    0,
                    0,
                    &[],
                    &[],
                ) {
                    try_force_full = true;
                    continue;
                }
                let mesh = self.brick_mesh_cache.stitch(pages, with_stain);
                self.refresh_stats_memory();
                return Ok(mesh);
            }

            let vb = u64::from(commit_verts) * size_of::<RefinedVertex>() as u64;
            let ib = u64::from(commit_quads) * 24;
            let bb = (plan.keys.len() as u64) * size_of::<GpuBrickInfo>() as u64;
            let refined_buf = self.refine.as_ref().expect("refine").refined_buffer();
            let sources = [
                (refined_buf, vb),
                (&self.buffers[&Slot::Triangles], ib),
                (&self.buffers[&Slot::BrickInfo], bb),
            ];
            let cache = &mut self.brick_mesh_cache;
            let (ok, direct_mesh) = self.staging.read(&self.ctx, &sources, |bytes| {
                let (vs, rest) = bytes.split_at(vb as usize);
                let (is, bs) = rest.split_at(ib as usize);
                let refined_slice: &[RefinedVertex] = bytemuck::cast_slice(vs);
                let idx_slice: &[u32] = bytemuck::cast_slice(is);
                let info_slice: &[GpuBrickInfo] = bytemuck::cast_slice(bs);
                let direct = (!plan.incremental)
                    .then(|| unpack_refined(refined_slice, is, with_stain));
                let committed = cache.commit(
                    pages,
                    with_stain,
                    &plan,
                    new_hashes,
                    info_slice,
                    total_verts,
                    total_quads,
                    refined_slice,
                    idx_slice,
                );
                (committed, direct)
            })?;

            if !ok {
                debug_assert!(!try_force_full, "full-domain brick commit must succeed");
                if try_force_full {
                    self.brick_mesh_cache.clear();
                    self.refresh_stats_memory();
                    return Ok(direct_mesh.unwrap_or_default());
                }
                try_force_full = true;
                continue;
            }

            let mesh = match direct_mesh {
                Some(m) => m,
                None => self.brick_mesh_cache.stitch(pages, with_stain),
            };
            self.refresh_stats_memory();
            return Ok(mesh);
        }
    }

    /// Extracts the snow surface of the current frame, using GPU-resident
    /// deterministic refinement and exact watertight dirty-brick incremental
    /// remeshing when particles are GPU-resident.
    pub fn mesh(&mut self) -> SnowResult<SnowMesh> {
        if self.particles == 0 && self.parked.is_empty() {
            self.brick_mesh_cache.clear();
            return Ok(SnowMesh::default());
        }
        if !self.parked.is_empty() {
            self.brick_mesh_cache.clear();
            return self.mesh_paged();
        }
        self.mesh_resident_inner(false, true)
    }

    /// Extracts the full-domain snow surface of the current frame on GPU
    /// without reusing or mutating the incremental dirty-brick cache.
    pub fn mesh_full(&mut self) -> SnowResult<SnowMesh> {
        if self.particles == 0 && self.parked.is_empty() {
            return Ok(SnowMesh::default());
        }
        if !self.parked.is_empty() {
            return self.mesh_paged();
        }
        self.mesh_resident_inner(true, false)
    }

    /// Test-only helper: extracts the raw Surface Nets mesh once, then returns
    /// `(gpu_refined, cpu_oracle_refined)` from the exact same raw input.
    #[cfg(test)]
    pub(crate) fn mesh_gpu_vs_cpu_oracle(&mut self) -> SnowResult<(SnowMesh, SnowMesh)> {
        self.prepare_resident_mesh()?;
        let blocks = self.gpu_blocks;
        let with_stain = self.coupling.is_some();
        let (verts, quads) = self.run_mesh_resident(blocks)?;
        if verts == 0 || quads == 0 {
            return Ok((SnowMesh::default(), SnowMesh::default()));
        }
        let rvb = u64::from(verts) * 32;
        let ib = u64::from(quads) * 24;
        let mut cpu_mesh = self.staging.read(
            &self.ctx,
            &[
                (&self.buffers[&Slot::Vertices], rvb),
                (&self.buffers[&Slot::Triangles], ib),
            ],
            |bytes| {
                let (vs, is) = bytes.split_at(rvb as usize);
                unpack(bytemuck::cast_slice(vs), is, with_stain)
            },
        )?;
        refine_mesh(&mut cpu_mesh, self.config.cell, with_stain);

        self.ensure_refine();
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let refine = self.refine.as_mut().expect("refine");
            refine.encode(
                &self.ctx,
                &mut encoder,
                None,
                &self.buffers[&Slot::Vertices],
                &self.buffers[&Slot::Triangles],
                verts,
                quads,
                self.config.cell,
                with_stain,
            )?;
        }
        self.ctx.queue.submit([encoder.finish()]);
        let gvb = u64::from(verts) * size_of::<RefinedVertex>() as u64;
        let refined_buf = self.refine.as_ref().expect("refine").refined_buffer();
        let gpu_mesh = self.staging.read(
            &self.ctx,
            &[(refined_buf, gvb), (&self.buffers[&Slot::Triangles], ib)],
            |bytes| {
                let (vs, is) = bytes.split_at(gvb as usize);
                unpack_refined(bytemuck::cast_slice(vs), is, with_stain)
            },
        )?;
        Ok((gpu_mesh, cpu_mesh))
    }

    /// Extracts a watertight full-domain surface when sleeping macro-tiles are
    /// parked in host RAM, meshing only dirty tiles (with an exact 3-block
    /// particle halo) in bounded-VRAM batches and stitching shared boundary
    /// cubes by their exact 45-bit global cube key.
    fn mesh_paged(&mut self) -> SnowResult<SnowMesh> {
        let saved_particles = self.particles;
        let saved_gpu_blocks = self.gpu_blocks;
        let saved_sorted = self.sorted;
        let saved_counters = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&Slot::Counters], COUNTERS as usize)?;
        let saved_active_keys = if saved_sorted && self.stats.active_blocks > 0 {
            self.ctx.read_buffer_typed::<u32>(
                &self.buffers[&Slot::FullKeys],
                self.stats.active_blocks as usize,
            )?
        } else {
            Vec::new()
        };

        // Read back the compact GPU-resident active window and group by tile.
        let mut resident_raw: Vec<(PackedParticle, [f32; 4])> =
            Vec::with_capacity(saved_particles as usize);
        let mut resident_by_tile: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
        let mut resident_bounds: HashMap<[u32; 3], ([u32; 3], [u32; 3])> = HashMap::new();
        if saved_particles > 0 {
            let n = saved_particles as usize;
            let p = self.particle_side;
            let pl = self
                .ctx
                .read_buffer_typed::<[u32; 4]>(&self.buffers[&Slot::Place(p)], n)?;
            let sa = self
                .ctx
                .read_buffer_typed::<[f32; 4]>(&self.buffers[&Slot::StrainA(p)], n)?;
            let sb = self
                .ctx
                .read_buffer_typed::<[f32; 4]>(&self.buffers[&Slot::StrainB(p)], n)?;
            let mo = self
                .ctx
                .read_buffer_typed::<[f32; 4]>(&self.buffers[&Slot::Motion(p)], n)?;
            for i in 0..n {
                let pk = PackedParticle {
                    place: pl[i],
                    strain_a: sa[i],
                    strain_b: sb[i],
                };
                let blk = block_of_fixed(pk.place);
                let t = tile_of_block(blk);
                resident_by_tile.entry(t).or_default().push(i);
                let e = resident_bounds.entry(t).or_insert((blk, blk));
                for k in 0..3 {
                    e.0[k] = e.0[k].min(blk[k]);
                    e.1[k] = e.1[k].max(blk[k]);
                }
                resident_raw.push((pk, mo[i]));
            }
        }

        // Candidate mesh tiles: every tile within 1 block of any occupied block.
        let mut candidates: HashSet<[u32; 3]> = HashSet::new();
        let pages = self.pages;
        let mut add_candidates = |blo: [u32; 3], bhi: [u32; 3]| {
            let tlo = [0, 1, 2].map(|k| blo[k].saturating_sub(1) / TILE_BLOCKS);
            let thi = [0, 1, 2].map(|k| (bhi[k] + 1).min(pages[k] - 1) / TILE_BLOCKS);
            for z in tlo[2]..=thi[2] {
                for y in tlo[1]..=thi[1] {
                    for x in tlo[0]..=thi[0] {
                        candidates.insert([x, y, z]);
                    }
                }
            }
        };
        for tile in self.parked.values() {
            if !tile.particles.is_empty() {
                add_candidates(tile.block_min, tile.block_max);
            }
        }
        for &(blo, bhi) in resident_bounds.values() {
            add_candidates(blo, bhi);
        }
        self.tile_mesh_cache.retain(|t, _| candidates.contains(t));

        let mut dirty: Vec<[u32; 3]> = candidates
            .iter()
            .copied()
            .filter(|t| !self.tile_mesh_cache.contains_key(t))
            .collect();
        dirty.sort_unstable();

        if !dirty.is_empty() {
            let tile_count = |t: &[u32; 3],
                              parked: &HashMap<[u32; 3], crate::solver::ParkedTile>|
             -> usize {
                parked.get(t).map_or(0, |p| p.particles.len())
                    + resident_by_tile.get(t).map_or(0, Vec::len)
            };

            let mut idx = 0usize;
            while idx < dirty.len() {
                let mut batch: Vec<[u32; 3]> = Vec::new();
                let mut batch_set: HashSet<[u32; 3]> = HashSet::new();
                let mut est = 0usize;
                let mut batch_blo = [u32::MAX; 3];
                let mut batch_bhi = [0u32; 3];
                while idx < dirty.len() {
                    let t = dirty[idx];
                    let c = tile_count(&t, &self.parked);
                    if !batch.is_empty() && est + c > SLAB_PARTICLE_TARGET {
                        break;
                    }
                    // Keep batches spatially compact along X so the 3-block halo stays small.
                    if let Some(first) = batch.first()
                        && t[0] > first[0] + 2
                        && est > SLAB_PARTICLE_TARGET / 4
                    {
                        break;
                    }
                    batch.push(t);
                    batch_set.insert(t);
                    for k in 0..3 {
                        batch_blo[k] = batch_blo[k].min(t[k] * TILE_BLOCKS);
                        batch_bhi[k] = batch_bhi[k].max(t[k] * TILE_BLOCKS + TILE_BLOCKS - 1);
                    }
                    est += c;
                    idx += 1;
                }

                // Collect all tiles in `batch` plus their 1-ring neighbours.
                let mut halo_tiles: HashSet<[u32; 3]> = HashSet::new();
                for &t in &batch {
                    for dz in -1i32..=1 {
                        let Some(z) = t[2].checked_add_signed(dz) else {
                            continue;
                        };
                        for dy in -1i32..=1 {
                            let Some(y) = t[1].checked_add_signed(dy) else {
                                continue;
                            };
                            for dx in -1i32..=1 {
                                let Some(x) = t[0].checked_add_signed(dx) else {
                                    continue;
                                };
                                halo_tiles.insert([x, y, z]);
                            }
                        }
                    }
                }
                let hlo = batch_blo.map(|v| v.saturating_sub(MESH_HALO_BLOCKS));
                let hhi = batch_bhi.map(|v| v.saturating_add(MESH_HALO_BLOCKS));
                let in_halo = |b: [u32; 3]| {
                    b[0] >= hlo[0]
                        && b[0] <= hhi[0]
                        && b[1] >= hlo[1]
                        && b[1] <= hhi[1]
                        && b[2] >= hlo[2]
                        && b[2] <= hhi[2]
                };

                let mut pl = Vec::new();
                let mut sa = Vec::new();
                let mut sb = Vec::new();
                let mut mo = Vec::new();
                let mut sorted_halo: Vec<[u32; 3]> = halo_tiles.into_iter().collect();
                sorted_halo.sort_unstable();
                for t in sorted_halo {
                    let is_core = batch_set.contains(&t);
                    if let Some(pt) = self.parked.get(&t) {
                        for pk in &pt.particles {
                            if is_core || in_halo(block_of_fixed(pk.place)) {
                                pl.push(pk.place);
                                sa.push(pk.strain_a);
                                sb.push(pk.strain_b);
                                mo.push([0.0f32; 4]);
                            }
                        }
                    }
                    if let Some(indices) = resident_by_tile.get(&t) {
                        for &ri in indices {
                            let (ref pk, vel) = resident_raw[ri];
                            if is_core || in_halo(block_of_fixed(pk.place)) {
                                pl.push(pk.place);
                                sa.push(pk.strain_a);
                                sb.push(pk.strain_b);
                                mo.push(vel);
                            }
                        }
                    }
                }

                for &t in &batch {
                    self.tile_mesh_cache.insert(t, CachedTileMesh::default());
                }
                if pl.is_empty() {
                    continue;
                }

                let count = pl.len() as u32;
                self.particles = 0;
                if count > self.particle_capacity {
                    self.resize_particles(count.saturating_add(count / 8))?;
                }
                let side = self.particle_side;
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::Place(side)],
                    0,
                    bytemuck::cast_slice(&pl),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::StrainA(side)],
                    0,
                    bytemuck::cast_slice(&sa),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::StrainB(side)],
                    0,
                    bytemuck::cast_slice(&sb),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::Motion(side)],
                    0,
                    bytemuck::cast_slice(&mo),
                );
                drop((pl, sa, sb, mo));
                let mut zero_c = [0u32; COUNTERS as usize];
                zero_c[0] = count;
                self.ctx.queue.write_buffer(
                    &self.buffers[&Slot::Counters],
                    0,
                    bytemuck::cast_slice(&zero_c),
                );
                self.particles = count;
                let slab_blocks = self.bin_only_for_mesh()?;
                let (verts, quads) = self.run_mesh_resident(slab_blocks)?;
                if verts == 0 || quads == 0 {
                    continue;
                }
                let (vb, ib) = (u64::from(verts) * 32, u64::from(quads) * 24);
                let sources = [
                    (&self.buffers[&Slot::Vertices], vb),
                    (&self.buffers[&Slot::Triangles], ib),
                ];
                let (packed_verts, raw_indices): (Vec<PackedVertex>, Vec<u32>) =
                    self.staging.read(&self.ctx, &sources, |bytes| {
                        let (vs, is) = bytes.split_at(vb as usize);
                        (
                            bytemuck::cast_slice::<u8, PackedVertex>(vs).to_vec(),
                            bytemuck::cast_slice::<u8, u32>(is).to_vec(),
                        )
                    })?;

                let origin = self.origin;
                let dx = self.config.cell;
                let decoded: Vec<([u32; 3], u64)> = packed_verts
                    .iter()
                    .map(|v| decode_cube_key(v, origin, dx))
                    .collect();

                let mut local_maps: HashMap<[u32; 3], HashMap<u32, u32>> = HashMap::new();
                for &[q0, q1, q2, _, _, q3] in raw_indices.as_chunks::<6>().0 {
                    let owner = tile_of_block(decoded[q0 as usize].0);
                    if !batch_set.contains(&owner) {
                        continue;
                    }
                    let entry = self.tile_mesh_cache.entry(owner).or_default();
                    let lmap = local_maps.entry(owner).or_default();
                    let mut quad = [0u32; 4];
                    for (slot, vi) in [q0, q1, q2, q3].into_iter().enumerate() {
                        let li = *lmap.entry(vi).or_insert_with(|| {
                            let id = entry.vertices.len() as u32;
                            entry
                                .vertices
                                .push((decoded[vi as usize].1, packed_verts[vi as usize]));
                            id
                        });
                        quad[slot] = li;
                    }
                    entry.quads.push(quad);
                }
            }

            // Restore the GPU-resident active window and counters intact.
            self.particles = 0;
            let target = self.effective_tile_vram_target();
            if saved_particles > self.particle_capacity {
                self.resize_particles(saved_particles)?;
            } else if self.particle_capacity > saved_particles.saturating_mul(2).max(4096)
                && u64::from(self.particle_capacity).saturating_mul(PARTICLE_GPU_BYTES) > target
            {
                self.resize_particles(
                    saved_particles
                        .saturating_add(saved_particles / 4)
                        .max(256),
                )?;
            }
            if saved_particles > 0 {
                let n = resident_raw.len();
                let mut pl = Vec::with_capacity(n);
                let mut sa = Vec::with_capacity(n);
                let mut sb = Vec::with_capacity(n);
                let mut mo = Vec::with_capacity(n);
                for (pk, vel) in &resident_raw {
                    pl.push(pk.place);
                    sa.push(pk.strain_a);
                    sb.push(pk.strain_b);
                    mo.push(*vel);
                }
                let side = self.particle_side;
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::Place(side)],
                    0,
                    bytemuck::cast_slice(&pl),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::StrainA(side)],
                    0,
                    bytemuck::cast_slice(&sa),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::StrainB(side)],
                    0,
                    bytemuck::cast_slice(&sb),
                );
                write_chunked(
                    &self.ctx,
                    &self.buffers[&Slot::Motion(side)],
                    0,
                    bytemuck::cast_slice(&mo),
                );
            }
            self.ctx.queue.write_buffer(
                &self.buffers[&Slot::Counters],
                0,
                bytemuck::cast_slice(&saved_counters),
            );
            self.particles = saved_particles;
            self.gpu_blocks = saved_gpu_blocks;
            if saved_sorted {
                self.remember_active_tile_ranges(&saved_active_keys);
            }
            self.sorted = false;
            self.refresh_stats_memory();
        }

        // Stitch all cached macro-tile meshes in deterministic tile order.
        let mut tile_keys: Vec<[u32; 3]> = self.tile_mesh_cache.keys().copied().collect();
        tile_keys.sort_unstable();
        let mut est_verts = 0usize;
        let mut est_quads = 0usize;
        for t in &tile_keys {
            let cm = &self.tile_mesh_cache[t];
            est_verts += cm.vertices.len();
            est_quads += cm.quads.len();
        }
        if est_quads == 0 {
            return Ok(SnowMesh::default());
        }
        let mut all_verts: Vec<PackedVertex> = Vec::with_capacity(est_verts);
        let mut all_indices: Vec<u32> = Vec::with_capacity(est_quads * 6);
        let mut shared: HashMap<u64, u32> = HashMap::new();
        let mut remap: Vec<u32> = Vec::new();
        for t in tile_keys {
            let cm = &self.tile_mesh_cache[&t];
            if cm.quads.is_empty() {
                continue;
            }
            remap.clear();
            remap.reserve(cm.vertices.len());
            for &(cube_key, pv) in &cm.vertices {
                let gi = if is_shared_tile_cube(cube_key) {
                    *shared.entry(cube_key).or_insert_with(|| {
                        let id = all_verts.len() as u32;
                        all_verts.push(pv);
                        id
                    })
                } else {
                    let id = all_verts.len() as u32;
                    all_verts.push(pv);
                    id
                };
                remap.push(gi);
            }
            for &[q0, q1, q2, q3] in &cm.quads {
                let (a, b, c, d) = (
                    remap[q0 as usize],
                    remap[q1 as usize],
                    remap[q2 as usize],
                    remap[q3 as usize],
                );
                all_indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        let verts = all_verts.len() as u32;
        let quads = (all_indices.len() / 6) as u32;
        self.ensure_mesh_output_buffers(verts, quads)?;
        write_chunked(
            &self.ctx,
            &self.buffers[&Slot::Vertices],
            0,
            bytemuck::cast_slice(&all_verts),
        );
        write_chunked(
            &self.ctx,
            &self.buffers[&Slot::Triangles],
            0,
            bytemuck::cast_slice(&all_indices),
        );
        drop((all_verts, all_indices));
        self.ensure_refine();
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let refine = self.refine.as_mut().expect("refine");
            refine.encode(
                &self.ctx,
                &mut encoder,
                None,
                &self.buffers[&Slot::Vertices],
                &self.buffers[&Slot::Triangles],
                verts,
                quads,
                self.config.cell,
                false,
            )?;
        }
        self.ctx.queue.submit([encoder.finish()]);
        let vb = u64::from(verts) * size_of::<RefinedVertex>() as u64;
        let ib = u64::from(quads) * 24;
        let refined_buf = self.refine.as_ref().expect("refine").refined_buffer();
        let mesh = self.staging.read(
            &self.ctx,
            &[(refined_buf, vb), (&self.buffers[&Slot::Triangles], ib)],
            |bytes| {
                let (vs, is) = bytes.split_at(vb as usize);
                unpack_refined(bytemuck::cast_slice(vs), is, false)
            },
        )?;
        self.refresh_stats_memory();
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_flips_collinear_quad_diagonal_and_stays_watertight() {
        let mk = |position: [f32; 3]| PackedVertex {
            position,
            normal: 0,
            surface: 0,
            velocity: [0; 2],
            spare: 0,
        };
        // Closed 8-vertex box whose top face (4, 5, 6, 7) has 4, 5, 6 strictly
        // inside quadrants Q1, Q2, Q3 and collinear along y = x + 0.5, while 7
        // is in Q4. The (4, 6) diagonal makes (4, 5, 6) zero-area; flipping to
        // (5, 7) keeps all 12 triangles watertight and strictly non-degenerate.
        let verts = [
            mk([0.5, 0.5, 0.0]),
            mk([-0.5, 0.5, 0.0]),
            mk([-0.5, -0.5, 0.0]),
            mk([0.5, -0.5, 0.0]),
            mk([0.25, 0.75, 1.0]),   // Q1: y = x + 0.5
            mk([-0.25, 0.25, 1.0]),  // Q2: y = x + 0.5 (midpoint of 4 and 6)
            mk([-0.75, -0.25, 1.0]), // Q3: y = x + 0.5
            mk([0.5, -0.5, 1.0]),    // Q4
        ];
        let quads: [[u32; 4]; 6] = [
            [0, 3, 2, 1], // bottom
            [4, 5, 6, 7], // top (4, 5, 6 collinear!)
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ];
        let mut raw_indices = Vec::with_capacity(36);
        for [q0, q1, q2, q3] in quads {
            raw_indices.extend_from_slice(&[q0, q1, q2, q0, q2, q3]);
        }
        let mesh = unpack(&verts, bytemuck::cast_slice(&raw_indices), false);
        assert_eq!(mesh.indices.len(), 36, "no triangles may be dropped");
        assert_eq!(&mesh.indices[6..12], &[5, 6, 7, 5, 7, 4]);

        let mut half_edges = std::collections::HashSet::new();
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            assert!(
                tri_area_sq(&mesh.positions, a, b, c) > 0.0,
                "triangle ({a}, {b}, {c}) must be non-degenerate"
            );
            for e in [(a, b), (b, c), (c, a)] {
                assert!(half_edges.insert(e), "duplicate directed half-edge {e:?}");
            }
        }
        for &(u, v) in &half_edges {
            assert!(
                half_edges.contains(&(v, u)),
                "unpaired boundary half-edge ({u}, {v})"
            );
        }
    }

    fn assert_watertight_finite_nondegen(mesh: &SnowMesh, label: &str) {
        assert!(!mesh.positions.is_empty(), "{label}: empty mesh");
        assert_eq!(mesh.indices.len() % 3, 0, "{label}: bad index len");
        for (i, p) in mesh.positions.iter().enumerate() {
            assert!(p.iter().all(|c| c.is_finite()), "{label}: non-finite pos[{i}]={p:?}");
        }
        for (i, n) in mesh.normals.iter().enumerate() {
            assert!(n.iter().all(|c| c.is_finite()), "{label}: non-finite nrm[{i}]={n:?}");
            let len = dot3(*n, *n).sqrt();
            assert!((len - 1.0).abs() < 1e-3, "{label}: unnormalized nrm[{i}] len={len}");
        }
        for (i, s) in mesh.surface.iter().enumerate() {
            assert!(s.iter().all(|c| c.is_finite()), "{label}: non-finite surf[{i}]={s:?}");
        }
        for (i, st) in mesh.stain.iter().enumerate() {
            assert!(st.iter().all(|c| c.is_finite()), "{label}: non-finite stain[{i}]={st:?}");
        }
        for (i, &g) in mesh.glaze.iter().enumerate() {
            assert!(g.is_finite(), "{label}: non-finite glaze[{i}]={g}");
        }
        let mut half_edges: HashMap<(u32, u32), i32> = HashMap::new();
        let mut degen = 0usize;
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            if tri_area_sq(&mesh.positions, a, b, c) <= 0.0 {
                degen += 1;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *half_edges.entry((u, v)).or_insert(0) += 1;
                *half_edges.entry((v, u)).or_insert(0) -= 1;
            }
        }
        let unpaired = half_edges.values().filter(|&&c| c != 0).count();
        assert_eq!(unpaired, 0, "{label}: {unpaired} unpaired half-edges");
        assert_eq!(degen, 0, "{label}: {degen} degenerate triangles");
    }

    fn compare_indexed_meshes(gpu: &SnowMesh, cpu: &SnowMesh, label: &str) {
        assert_eq!(gpu.positions.len(), cpu.positions.len(), "{label}: vert count");
        assert_eq!(gpu.indices.len(), cpu.indices.len(), "{label}: index count");
        assert_eq!(gpu.stain.len(), cpu.stain.len(), "{label}: stain len");
        assert_eq!(gpu.glaze.len(), cpu.glaze.len(), "{label}: glaze len");

        let mut max_pos = 0.0f32;
        let mut max_deg = 0.0f32;
        let mut max_surf = 0.0f32;
        let mut max_wet = 0.0f32;
        let mut max_stain_a = 0.0f32;
        let mut max_stain_rgb = 0.0f32;
        let mut max_glaze = 0.0f32;
        let mut dilated_checked = 0usize;
        let mut stained_checked = 0usize;

        for i in 0..gpu.positions.len() {
            let gp = gpu.positions[i];
            let cp = cpu.positions[i];
            let dp = ((gp[0] - cp[0]).powi(2) + (gp[1] - cp[1]).powi(2) + (gp[2] - cp[2]).powi(2))
                .sqrt();
            max_pos = max_pos.max(dp);

            let d = dot3(gpu.normals[i], cpu.normals[i]).clamp(-1.0, 1.0);
            let deg = d.acos().to_degrees();
            max_deg = max_deg.max(deg);

            for c in 0..4 {
                let err = (gpu.surface[i][c] - cpu.surface[i][c]).abs();
                if c == 2 {
                    max_wet = max_wet.max(err);
                } else {
                    max_surf = max_surf.max(err);
                }
            }
            if !gpu.stain.is_empty() {
                let gs = gpu.stain[i];
                let cs = cpu.stain[i];
                max_stain_a = max_stain_a.max((gs[3] - cs[3]).abs());
                // Skip the exact 1e-3 hard-clip boundary only if both are within 2e-5 of it.
                let near_clip = (gs[3] == 0.0) != (cs[3] == 0.0)
                    && gs[3].max(cs[3]) < 1.05e-3;
                if !near_clip {
                    if cs[3] >= 1e-3 {
                        stained_checked += 1;
                        for c in 0..3 {
                            max_stain_rgb = max_stain_rgb.max((gs[c] - cs[c]).abs());
                        }
                    } else if cs[0] + cs[1] + cs[2] > 1e-4 && gs[0] + gs[1] + gs[2] > 1e-4 {
                        dilated_checked += 1;
                        for c in 0..3 {
                            max_stain_rgb = max_stain_rgb.max((gs[c] - cs[c]).abs());
                        }
                    }
                }
            }
            if !gpu.glaze.is_empty() {
                max_glaze = max_glaze.max((gpu.glaze[i] - cpu.glaze[i]).abs());
            }
        }
        eprintln!(
            "GPU-vs-CPU [{label}] verts={}: max_pos={max_pos:.3e}m max_nrm={max_deg:.4}deg max_surf={max_surf:.3e} max_wet={max_wet:.3e} max_stain_a={max_stain_a:.3e} max_stain_rgb={max_stain_rgb:.3e} max_glaze={max_glaze:.3e} (stained={stained_checked} dilated={dilated_checked})",
            gpu.positions.len()
        );
        assert!(max_pos < 1e-4, "{label}: max_pos={max_pos} >= 1e-4 m");
        assert!(max_deg < 0.5, "{label}: max_nrm={max_deg} >= 0.5 deg");
        assert!(max_surf < 1e-3, "{label}: max_surf={max_surf} >= 1e-3");
        assert!(max_wet < 1e-3, "{label}: max_wet={max_wet} >= 1e-3");
        assert!(max_stain_a < 1e-3, "{label}: max_stain_a={max_stain_a} >= 1e-3");
        assert!(max_stain_rgb < 1e-3, "{label}: max_stain_rgb={max_stain_rgb} >= 1e-3");
        assert!(max_glaze < 1e-3, "{label}: max_glaze={max_glaze} >= 1e-3");
    }

    #[test]
    fn gpu_refine_flips_collinear_quad_diagonal() {
        let Ok(ctx) = ba_fluid_gpu::gpu_context::GpuContext::acquire() else {
            return;
        };
        let mk = |position: [f32; 3]| PackedVertex {
            position,
            normal: 0,
            surface: 0,
            velocity: [0; 2],
            spare: 0,
        };
        let verts = [
            mk([0.5, 0.5, 0.0]),
            mk([-0.5, 0.5, 0.0]),
            mk([-0.5, -0.5, 0.0]),
            mk([0.5, -0.5, 0.0]),
            mk([0.25, 0.75, 1.0]),
            mk([-0.25, 0.25, 1.0]),
            mk([-0.75, -0.25, 1.0]),
            mk([0.5, -0.5, 1.0]),
        ];
        let quads: [[u32; 4]; 6] = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ];
        let mut raw_indices = Vec::with_capacity(36);
        for [q0, q1, q2, q3] in quads {
            raw_indices.extend_from_slice(&[q0, q1, q2, q0, q2, q3]);
        }
        let vb = crate::gpu::storage(&ctx, "test v", (verts.len() * 32) as u64, Usage::empty())
            .unwrap();
        let ib = crate::gpu::storage(
            &ctx,
            "test i",
            (raw_indices.len() * 4) as u64,
            Usage::empty(),
        )
        .unwrap();
        ctx.queue.write_buffer(&vb, 0, bytemuck::cast_slice(&verts));
        ctx.queue
            .write_buffer(&ib, 0, bytemuck::cast_slice(&raw_indices));
        let mut refine = RefineGpu::new(&ctx);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        refine
            .encode(&ctx, &mut enc, None, &vb, &ib, 8, 6, 0.02, false)
            .unwrap();
        ctx.queue.submit([enc.finish()]);
        let out_idx = ctx.read_buffer_typed::<u32>(&ib, 36).unwrap();
        assert_eq!(&out_idx[6..12], &[5, 6, 7, 5, 7, 4]);
    }

    #[test]
    fn gpu_refine_matches_cpu_oracle_sloped_stamped_wet_stained_and_skirt() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        use crate::{
            SnowConfig,
            cover::{CoverConfig, Receiver, sample_cover_with_skirt},
        };
        let cell = 0.02f32;
        let angle_deg = 18.0f32;
        let tan_a = angle_deg.to_radians().tan();
        let half_p = 0.7f32;
        let plane_v = vec![
            [-half_p, -half_p, -half_p * tan_a],
            [half_p, -half_p, half_p * tan_a],
            [half_p, half_p, half_p * tan_a],
            [-half_p, half_p, -half_p * tan_a],
        ];
        let plane_t = vec![[0, 1, 2], [0, 2, 3]];
        let receivers = [Receiver {
            vertices: &plane_v,
            triangles: &plane_t,
            holds_snow: true,
        }];
        let (mut pts, skirt) = sample_cover_with_skirt(
            &receivers,
            &CoverConfig {
                depth_m: 0.14,
                min: [-0.42, -0.42],
                max: [0.42, 0.42],
                feather_m: 0.10,
                undulation: 0.015,
                ..Default::default()
            },
            cell * 0.5,
        )
        .expect("sample cover");
        let skirt = skirt.expect("skirt");

        // Stamp a sharp boot-print depression and vary compaction + damage
        // across intact (0.0), partial (0.35), and fractured (0.85) regimes.
        pts.retain(|p| {
            let zg = p.position[0] * tan_a;
            let in_boot = (p.position[0] + 0.05).abs() < 0.12 && (p.position[1] - 0.06).abs() < 0.07;
            !(in_boot && p.position[2] > zg + 0.04)
        });
        for p in &mut pts {
            let r = (p.position[0].powi(2) + p.position[1].powi(2)).sqrt();
            if p.position[0] > 0.12 && p.position[1] < -0.05 {
                p.damage = 0.85;
                p.compaction = 0.7;
            } else if r < 0.22 {
                p.damage = 0.35;
                p.compaction = 0.5;
            } else {
                p.damage = 0.0;
                p.compaction = 0.15;
            }
        }

        let cfg = SnowConfig {
            cell,
            min: [-0.65, -0.65, -0.45],
            max: [0.65, 0.65, 0.55],
            ..Default::default()
        };

        // 1. Uncoupled sloped + stamped + damaged snow (+ boundary skirt).
        let mut solver = SnowSolver::new(cfg.clone()).expect("solver");
        solver.add(&pts, true).expect("add");
        let (mut gpu_u, mut cpu_u) = solver.mesh_gpu_vs_cpu_oracle().expect("uncoupled oracle");
        assert_watertight_finite_nondegen(&gpu_u, "uncoupled_gpu");
        compare_indexed_meshes(&gpu_u, &cpu_u, "uncoupled_sloped_stamped");
        apply_boundary_skirt(&mut gpu_u, &skirt, cell);
        apply_boundary_skirt(&mut cpu_u, &skirt, cell);
        assert_watertight_finite_nondegen(&gpu_u, "uncoupled_gpu_skirt");
        compare_indexed_meshes(&gpu_u, &cpu_u, "uncoupled_sloped_stamped_skirt");

        // 2. Coupled wet + multi-tone blood-stained + glazed snow (+ skirt).
        let cur_pts = solver.read_particles().expect("read_particles");
        let ws: Vec<[f32; 5]> = cur_pts
            .iter()
            .map(|p| {
                let d1 = ((p.position[0] + 0.04).powi(2) + (p.position[1] - 0.04).powi(2)).sqrt();
                let d2 = ((p.position[0] - 0.10).powi(2) + (p.position[1] + 0.08).powi(2)).sqrt();
                if d1 < 0.14 {
                    let a = (1.0 - d1 / 0.14).clamp(0.0, 1.0);
                    [0.9 * a, a, 0.55, 0.02, 0.015]
                } else if d2 < 0.10 {
                    let a = (1.0 - d2 / 0.10).clamp(0.0, 1.0);
                    [0.75 * a, 0.8 * a, 0.30, 0.01, 0.02]
                } else {
                    [0.0, 0.0, 0.0, 0.0, 0.0]
                }
            })
            .collect();
        solver.write_wet_stain(&ws).expect("write_wet_stain");
        let (mut gpu_c, mut cpu_c) = solver.mesh_gpu_vs_cpu_oracle().expect("coupled oracle");
        assert_watertight_finite_nondegen(&gpu_c, "coupled_gpu");
        assert!(
            gpu_c.stain.iter().any(|s| s[3] > 0.2),
            "expected non-trivial stain"
        );
        assert!(
            gpu_c
                .stain
                .iter()
                .any(|s| s[3] == 0.0 && s[0] + s[1] + s[2] > 0.05),
            "expected 2-ring dilated zero-alpha stain RGB border"
        );
        compare_indexed_meshes(&gpu_c, &cpu_c, "coupled_wet_stained");
        apply_boundary_skirt(&mut gpu_c, &skirt, cell);
        apply_boundary_skirt(&mut cpu_c, &skirt, cell);
        assert_watertight_finite_nondegen(&gpu_c, "coupled_gpu_skirt");
        compare_indexed_meshes(&gpu_c, &cpu_c, "coupled_wet_stained_skirt");

        // 3. Multi-run exact bit-level GPU determinism.
        let ref_mesh = solver.mesh_full().expect("det 0");
        for run in 1..4 {
            let got = solver.mesh_full().expect("det run");
            assert_eq!(got.indices, ref_mesh.indices, "run {run}: indices differ");
            assert_eq!(
                bytemuck::cast_slice::<[f32; 3], u32>(&got.positions),
                bytemuck::cast_slice::<[f32; 3], u32>(&ref_mesh.positions),
                "run {run}: positions not bit-identical"
            );
            assert_eq!(
                bytemuck::cast_slice::<[f32; 3], u32>(&got.normals),
                bytemuck::cast_slice::<[f32; 3], u32>(&ref_mesh.normals),
                "run {run}: normals not bit-identical"
            );
            assert_eq!(
                bytemuck::cast_slice::<[f32; 4], u32>(&got.surface),
                bytemuck::cast_slice::<[f32; 4], u32>(&ref_mesh.surface),
                "run {run}: surface not bit-identical"
            );
            assert_eq!(
                bytemuck::cast_slice::<[f32; 4], u32>(&got.stain),
                bytemuck::cast_slice::<[f32; 4], u32>(&ref_mesh.stain),
                "run {run}: stain not bit-identical"
            );
        }
    }
}
