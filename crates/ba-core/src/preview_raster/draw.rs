//! Deterministic, tile-binned parallel CPU rasterizer with 8x8 block Hi-Z.
use super::{Frame, Preset, Settings, Shading};
use glam::{Vec2, Vec3};
use rayon::prelude::*;

pub(super) const SAMPLE_TILE: usize = 64;
const SAMPLE_TILE_SHIFT: u32 = 6;
const SAMPLE_TILE_U32: u32 = SAMPLE_TILE as u32;
const BLOCK: usize = 8;
const BLOCKS_PER_SIDE: usize = SAMPLE_TILE / BLOCK; // 8
const NUM_BLOCKS: usize = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE; // 64
const EDGE_EPS: f32 = -1e-6;
const REJECT_EPS: f32 = -2e-6;
const ACCEPT_EPS: f32 = 0.0;
const FLAT_FLAG: u32 = 0x8000_0000;
const MAX_DENSE_BIN_CELLS: usize = 2_000_000;

#[inline(always)]
pub(super) fn shade<const MATCAP: bool>(mut n: Vec3, clay: [f32; 3]) -> [u8; 4] {
    n = n.normalize_or_zero();
    if n.z < 0.0 {
        n = -n;
    }
    let light = n.dot(Vec3::new(-0.39, 0.62, 0.68)).max(0.0);
    let mut value = 0.43 + 0.51 * light + 0.06 * n.y;
    if MATCAP {
        let gloss = n.dot(Vec3::new(-0.21, 0.32, 0.923)).max(0.0);
        let g2 = gloss * gloss;
        let g4 = g2 * g2;
        let g8 = g4 * g4;
        let g16 = g8 * g8;
        let g32 = g16 * g16;
        let rim = 1.0 - n.z;
        value += 0.36 * g32 + 0.25 * (rim * rim * rim);
    }
    [
        (clay[0] * value + 0.5) as u8,
        (clay[1] * value + 0.5) as u8,
        (clay[2] * value + 0.5) as u8,
        255,
    ]
}

#[inline(always)]
pub(super) fn shade_settings(n: Vec3, s: &Settings) -> [u8; 4] {
    let clay = [s.clay[0] as f32, s.clay[1] as f32, s.clay[2] as f32];
    if s.shading == Shading::Matcap {
        shade::<true>(n, clay)
    } else {
        shade::<false>(n, clay)
    }
}

/// Compact hot triangle record (72 bytes, `u32` sample bounds for zero
/// resolution cap). Smooth normals and wireframe thresholds live in cold
/// side-arrays on [`TriChunk`].
#[derive(Clone, Copy)]
pub(super) struct TriHot {
    pub(super) min_x: u32,
    pub(super) min_y: u32,
    pub(super) max_x: u32,
    pub(super) max_y: u32,
    pub(super) dx: [f32; 3],
    pub(super) dy: [f32; 3],
    pub(super) base: [f32; 3],
    pub(super) z_base: f32,
    pub(super) z_dx: f32,
    pub(super) z_dy: f32,
    pub(super) z_max: f32,
    /// When bit 31 is set: little-endian `[r, g, b, 255]` flat color (alpha is
    /// always `0xFF`, so bit 31 is always 1). Otherwise: index into
    /// `TriChunk::normals`.
    pub(super) payload: u32,
}

#[derive(Clone, Copy)]
pub(super) struct TileGrid {
    pub(super) sample_w: u32,
    pub(super) sample_h: u32,
    pub(super) tiles_x: usize,
    pub(super) num_tiles: usize,
    pub(super) dense_counts: bool,
}

impl TileGrid {
    pub(super) fn new(sample_w: usize, sample_h: usize, est_chunks: usize) -> Self {
        let tiles_x = sample_w.div_ceil(SAMPLE_TILE);
        let tiles_y = sample_h.div_ceil(SAMPLE_TILE);
        let num_tiles = tiles_x.saturating_mul(tiles_y);
        let dense_counts = est_chunks
            .max(1)
            .checked_mul(num_tiles)
            .is_some_and(|cells| cells <= MAX_DENSE_BIN_CELLS);
        Self {
            sample_w: sample_w as u32,
            sample_h: sample_h as u32,
            tiles_x,
            num_tiles,
            dense_counts,
        }
    }
}

/// Output of one parallel triangle-setup chunk.
pub(super) struct TriChunk {
    pub(super) tris: Vec<TriHot>,
    pub(super) normals: Vec<[Vec3; 3]>,
    /// Parallel to `tris` when `preset == Preset::Wireframe`; empty otherwise.
    pub(super) thresholds: Vec<[f32; 3]>,
    /// Per-tile triangle counts when `grid.dense_counts` is true; empty otherwise.
    pub(super) tile_counts: Vec<u32>,
}

impl TriChunk {
    pub(super) fn new(grid: TileGrid, cap_hint: usize, wire: bool, smooth_hint: bool) -> Self {
        Self {
            tris: Vec::with_capacity(cap_hint),
            normals: if smooth_hint {
                Vec::with_capacity(cap_hint)
            } else {
                Vec::new()
            },
            thresholds: if wire {
                Vec::with_capacity(cap_hint)
            } else {
                Vec::new()
            },
            tile_counts: if grid.dense_counts {
                vec![0u32; grid.num_tiles]
            } else {
                Vec::new()
            },
        }
    }

    /// Set up and append a screen-space triangle (already clipped to frustum).
    /// `flat_normal` is only shaded if the triangle survives setup and `smooth_normals` is `None`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_tri(
        &mut self,
        p: [Vec2; 3],
        z: [f32; 3],
        flat_normal: Vec3,
        smooth_normals: Option<[Vec3; 3]>,
        wire: [bool; 3],
        grid: TileGrid,
        s: &Settings,
    ) {
        let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
        if !area.is_finite() || area.abs() < 1e-8 {
            return;
        }
        let pmin = p[0].min(p[1]).min(p[2]);
        let pmax = p[0].max(p[1]).max(p[2]);
        let min_x = (pmin.x.floor().max(0.0) as u32).min(grid.sample_w);
        let min_y = (pmin.y.floor().max(0.0) as u32).min(grid.sample_h);
        let max_x = (pmax.x.ceil().max(0.0) as u32).min(grid.sample_w);
        let max_y = (pmax.y.ceil().max(0.0) as u32).min(grid.sample_h);
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let inv_area = 1.0 / area;
        let g0 = (p[2] - p[1]).perp() * inv_area;
        let g1 = (p[0] - p[2]).perp() * inv_area;
        let g2 = (p[1] - p[0]).perp() * inv_area;
        let dx = [g0.x, g1.x, g2.x];
        let dy = [g0.y, g1.y, g2.y];
        let half = Vec2::splat(0.5);
        let base = [
            g0.dot(half - p[1]),
            g1.dot(half - p[2]),
            g2.dot(half - p[0]),
        ];

        // Sub-pixel 1x1 bbox reject right in setup (skips shading, storing, and binning).
        if max_x == min_x + 1 && max_y == min_y + 1 {
            let fx = min_x as f32;
            let fy = min_y as f32;
            if (base[0] + dy[0] * fy) + dx[0] * fx < EDGE_EPS
                || (base[1] + dy[1] * fy) + dx[1] * fx < EDGE_EPS
                || (base[2] + dy[2] * fy) + dx[2] * fx < EDGE_EPS
            {
                return;
            }
        }

        // Exact constant-depth preservation: when z[0] == z[1] == z[2],
        // dz0 == dz1 == 0 so z_dx == z_dy == 0 and z_base == z[2] bit-exactly.
        let dz0 = z[0] - z[2];
        let dz1 = z[1] - z[2];
        let z_dx = dx[0] * dz0 + dx[1] * dz1;
        let z_dy = dy[0] * dz0 + dy[1] * dz1;
        let z_base = z[2] + base[0] * dz0 + base[1] * dz1;
        let z_hi = z[0].max(z[1]).max(z[2]);
        let z_lo = z[0].min(z[1]).min(z[2]);
        // Tiny conservative pad for Hi-Z to account for the -1e-6 edge fringe.
        let z_max = z_hi + (z_hi - z_lo) * 4e-6 + f32::EPSILON * z_hi.abs();

        let payload = if let Some(ns) = smooth_normals {
            let idx = self.normals.len() as u32;
            debug_assert!(idx < FLAT_FLAG);
            self.normals.push(ns);
            idx
        } else {
            let rgba = shade_settings(flat_normal, s);
            u32::from_le_bytes(rgba)
        };

        if s.preset == Preset::Wireframe {
            let width = if s.ssaa { 2.5 } else { 1.25 };
            self.thresholds.push([
                if wire[0] { g0.length() * width } else { -1.0 },
                if wire[1] { g1.length() * width } else { -1.0 },
                if wire[2] { g2.length() * width } else { -1.0 },
            ]);
        }

        let tri = TriHot {
            min_x,
            min_y,
            max_x,
            max_y,
            dx,
            dy,
            base,
            z_base,
            z_dx,
            z_dy,
            z_max,
            payload,
        };
        if !self.tile_counts.is_empty() {
            for_each_tri_tile(&tri, grid.tiles_x, |tile| {
                self.tile_counts[tile] += 1;
            });
        }
        self.tris.push(tri);
    }
}

/// Conservative 3-edge trivial-reject test of `t` against inclusive sample rect
/// `[x0..=x1] x [y0..=y1]`. Returns `false` if definitely outside.
#[inline(always)]
fn rect_overlaps_tri(t: &TriHot, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    for i in 0..3 {
        let rx = if t.dx[i] >= 0.0 { x1 } else { x0 };
        let ry = if t.dy[i] >= 0.0 { y1 } else { y0 };
        if (t.base[i] + t.dy[i] * ry) + t.dx[i] * rx < REJECT_EPS {
            return false;
        }
    }
    true
}

/// Returns `true` if every sample in inclusive rect `[x0..=x1] x [y0..=y1]`
/// is guaranteed inside all 3 edges of `t`.
#[inline(always)]
fn rect_inside_tri(t: &TriHot, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    for i in 0..3 {
        let ax = if t.dx[i] >= 0.0 { x0 } else { x1 };
        let ay = if t.dy[i] >= 0.0 { y0 } else { y1 };
        if (t.base[i] + t.dy[i] * ay) + t.dx[i] * ax < ACCEPT_EPS {
            return false;
        }
    }
    true
}

#[inline(always)]
fn for_each_tri_tile(t: &TriHot, tiles_x: usize, mut f: impl FnMut(usize)) {
    let tx0 = (t.min_x >> SAMPLE_TILE_SHIFT) as usize;
    let tx1 = ((t.max_x - 1) >> SAMPLE_TILE_SHIFT) as usize;
    let ty0 = (t.min_y >> SAMPLE_TILE_SHIFT) as usize;
    let ty1 = ((t.max_y - 1) >> SAMPLE_TILE_SHIFT) as usize;
    if tx0 == tx1 && ty0 == ty1 {
        f(ty0 * tiles_x + tx0);
        return;
    }
    for ty in ty0..=ty1 {
        let sy0 = ((ty as u32) << SAMPLE_TILE_SHIFT).max(t.min_y) as f32;
        let sy1 = ((((ty as u32) + 1) << SAMPLE_TILE_SHIFT).min(t.max_y) - 1) as f32;
        let row = ty * tiles_x;
        for tx in tx0..=tx1 {
            let sx0 = ((tx as u32) << SAMPLE_TILE_SHIFT).max(t.min_x) as f32;
            let sx1 = ((((tx as u32) + 1) << SAMPLE_TILE_SHIFT).min(t.max_x) - 1) as f32;
            if rect_overlaps_tri(t, sx0, sy0, sx1, sy1) {
                f(row + tx);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TriRef {
    chunk: u32,
    tri: u32,
}

/// Disjoint-write wrapper for parallel CSR scatter into `bin_refs`.
#[derive(Clone, Copy)]
struct BinWriter {
    ptr: *mut TriRef,
    len: usize,
}
// SAFETY: Each chunk `c` writes strictly into its own prefix-summed sub-range
// `[tile_offsets[t] + cursor[c][t] .. tile_offsets[t] + cursor[c][t] + count[c][t])`,
// which is disjoint from every other `(c', t')`.
unsafe impl Send for BinWriter {}
unsafe impl Sync for BinWriter {}

impl BinWriter {
    #[inline(always)]
    unsafe fn write(self, idx: usize, val: TriRef) {
        debug_assert!(idx < self.len);
        // SAFETY: Caller guarantees `idx < self.len` and exclusive ownership of `idx`.
        unsafe {
            self.ptr.add(idx).write(val);
        }
    }
}

/// Build deterministic CSR tile bins preserving exact `(chunk, tri)` order.
fn bin_triangles(chunks: &mut [TriChunk], grid: TileGrid) -> (Vec<usize>, Vec<TriRef>) {
    let num_tiles = grid.num_tiles;
    let total_tris: usize = chunks.iter().map(|c| c.tris.len()).sum();
    if total_tris == 0 || num_tiles == 0 {
        return (vec![0; num_tiles + 1], Vec::new());
    }

    let can_dense = chunks
        .len()
        .checked_mul(num_tiles)
        .is_some_and(|cells| cells <= MAX_DENSE_BIN_CELLS * 2)
        && chunks.iter().all(|c| c.tile_counts.len() == num_tiles);

    if can_dense {
        // Turn each chunk's `tile_counts[t]` into its relative offset within tile `t`
        // (chunk-outer, tile-inner for sequential cache-friendly access).
        let mut tile_totals = vec![0usize; num_tiles];
        let mut cursors: Vec<Vec<usize>> = Vec::new();
        let fits_u32_in_place = total_tris <= u32::MAX as usize;
        if fits_u32_in_place {
            for c in chunks.iter_mut() {
                if c.tris.is_empty() {
                    continue;
                }
                for (t, cnt) in c.tile_counts.iter_mut().enumerate() {
                    let k = *cnt as usize;
                    if k != 0 {
                        let base = tile_totals[t];
                        *cnt = base as u32;
                        tile_totals[t] = base + k;
                    }
                }
            }
        } else {
            cursors = Vec::with_capacity(chunks.len());
            for c in chunks.iter() {
                let mut cur = vec![0usize; num_tiles];
                for (t, &cnt) in c.tile_counts.iter().enumerate() {
                    let k = cnt as usize;
                    if k != 0 {
                        cur[t] = tile_totals[t];
                        tile_totals[t] += k;
                    }
                }
                cursors.push(cur);
            }
        }

        let mut tile_offsets = Vec::with_capacity(num_tiles + 1);
        let mut running = 0usize;
        for &tot in &tile_totals {
            tile_offsets.push(running);
            running += tot;
        }
        tile_offsets.push(running);
        let total_refs = running;

        let mut bin_refs: Vec<TriRef> = Vec::with_capacity(total_refs);
        let writer = BinWriter {
            ptr: bin_refs.as_mut_ptr(),
            len: total_refs,
        };

        if fits_u32_in_place {
            let scatter_chunk = |(ci, c): (usize, &mut TriChunk)| {
                if c.tris.is_empty() {
                    return;
                }
                let chunk_id = ci as u32;
                let counts = &mut c.tile_counts;
                for (ti, tri) in c.tris.iter().enumerate() {
                    let r = TriRef {
                        chunk: chunk_id,
                        tri: ti as u32,
                    };
                    for_each_tri_tile(tri, grid.tiles_x, |tile| {
                        let rel = counts[tile] as usize;
                        counts[tile] = (rel + 1) as u32;
                        let dst = tile_offsets[tile] + rel;
                        // SAFETY: `dst` is strictly inside this `(chunk, tile)`
                        // disjoint slice because `for_each_tri_tile` matches counting.
                        unsafe { writer.write(dst, r) };
                    });
                }
            };
            if total_refs >= 16_384 && chunks.len() > 1 {
                chunks.par_iter_mut().enumerate().for_each(scatter_chunk);
            } else {
                chunks.iter_mut().enumerate().for_each(scatter_chunk);
            }
        } else {
            chunks
                .par_iter()
                .zip(cursors.par_iter_mut())
                .enumerate()
                .for_each(|(ci, (c, cur))| {
                    let chunk_id = ci as u32;
                    for (ti, tri) in c.tris.iter().enumerate() {
                        let r = TriRef {
                            chunk: chunk_id,
                            tri: ti as u32,
                        };
                        for_each_tri_tile(tri, grid.tiles_x, |tile| {
                            let rel = cur[tile];
                            cur[tile] = rel + 1;
                            let dst = tile_offsets[tile] + rel;
                            // SAFETY: Disjoint `(chunk, tile)` range from prefix sum.
                            unsafe { writer.write(dst, r) };
                        });
                    }
                });
        }
        // SAFETY: Every slot in `0..total_refs` was written exactly once above.
        unsafe {
            bin_refs.set_len(total_refs);
        }
        return (tile_offsets, bin_refs);
    }

    // Sparse fallback for very large tile grids (e.g. >8K with many chunks).
    let mut pairs: Vec<(usize, TriRef)> = chunks
        .par_iter()
        .enumerate()
        .flat_map_iter(|(ci, c)| {
            let chunk_id = ci as u32;
            let mut local = Vec::with_capacity(c.tris.len());
            for (ti, tri) in c.tris.iter().enumerate() {
                let r = TriRef {
                    chunk: chunk_id,
                    tri: ti as u32,
                };
                for_each_tri_tile(tri, grid.tiles_x, |tile| {
                    local.push((tile, r));
                });
            }
            local
        })
        .collect();
    // Stable sort preserves exact `(chunk, tri)` submission order.
    pairs.par_sort_by_key(|&(tile, _)| tile);

    let mut tile_offsets = vec![0usize; num_tiles + 1];
    let mut bin_refs = Vec::with_capacity(pairs.len());
    let mut cur_tile = 0usize;
    for (idx, (tile, r)) in pairs.into_iter().enumerate() {
        while cur_tile <= tile {
            tile_offsets[cur_tile] = idx;
            cur_tile += 1;
        }
        bin_refs.push(r);
    }
    while cur_tile <= num_tiles {
        tile_offsets[cur_tile] = bin_refs.len();
        cur_tile += 1;
    }
    (tile_offsets, bin_refs)
}

/// Disjoint-tile writer into the uninitialized output `Frame` buffers.
#[derive(Clone, Copy)]
struct FrameWriter {
    rgba: *mut [u8; 4],
    depth: *mut f32,
    width: usize,
    height: usize,
    need_depth: bool,
}
// SAFETY: Each tile `(tx, ty)` writes strictly to its own disjoint rectangle
// `[ox0..ox1) x [oy0..oy1)` of `rgba` (and `depth` when `need_depth` is true).
unsafe impl Send for FrameWriter {}
unsafe impl Sync for FrameWriter {}

impl FrameWriter {
    #[inline]
    unsafe fn fill_empty(self, ox0: usize, oy0: usize, ow: usize, oh: usize, bg: [u8; 4]) {
        debug_assert!(ox0 + ow <= self.width && oy0 + oh <= self.height);
        for ly in 0..oh {
            let row = (oy0 + ly) * self.width + ox0;
            // SAFETY: Row segment is within bounds and exclusively owned by this tile.
            // Use MaybeUninit slices because the backing Vec is uninitialized.
            unsafe {
                let dst = std::slice::from_raw_parts_mut(
                    self.rgba.add(row).cast::<std::mem::MaybeUninit<[u8; 4]>>(),
                    ow,
                );
                dst.fill(std::mem::MaybeUninit::new(bg));
                if self.need_depth {
                    let zdst = std::slice::from_raw_parts_mut(
                        self.depth.add(row).cast::<std::mem::MaybeUninit<f32>>(),
                        ow,
                    );
                    zdst.fill(std::mem::MaybeUninit::new(f32::INFINITY));
                }
            }
        }
    }

    #[inline]
    unsafe fn flush_1x(
        self,
        ox0: usize,
        oy0: usize,
        ow: usize,
        oh: usize,
        scratch: &TileScratch,
        perspective: bool,
    ) {
        debug_assert!(ox0 + ow <= self.width && oy0 + oh <= self.height);
        for ly in 0..oh {
            let src_row = ly * SAMPLE_TILE;
            let dst_row = (oy0 + ly) * self.width + ox0;
            // SAFETY: Row segment is within bounds and exclusively owned by this tile.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    scratch.rgba.as_ptr().add(src_row),
                    self.rgba.add(dst_row),
                    ow,
                );
                if self.need_depth {
                    let zdst = self.depth.add(dst_row);
                    if perspective {
                        for lx in 0..ow {
                            let z = scratch.z[src_row + lx];
                            zdst.add(lx).write(if z == f32::NEG_INFINITY {
                                f32::INFINITY
                            } else {
                                1.0 / z
                            });
                        }
                    } else {
                        for lx in 0..ow {
                            let z = scratch.z[src_row + lx];
                            zdst.add(lx).write(if z == f32::NEG_INFINITY {
                                f32::INFINITY
                            } else {
                                -z
                            });
                        }
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn flush_ssaa_2x2(
        self,
        ox0: usize,
        oy0: usize,
        ow: usize,
        oh: usize,
        scratch: &TileScratch,
        bg: [u8; 4],
        perspective: bool,
    ) {
        debug_assert!(ox0 + ow <= self.width && oy0 + oh <= self.height);
        for ly in 0..oh {
            let srow0 = (ly * 2) * SAMPLE_TILE;
            let srow1 = srow0 + SAMPLE_TILE;
            let dst_row = (oy0 + ly) * self.width + ox0;
            for lx in 0..ow {
                let sx = lx * 2;
                let ids = [srow0 + sx, srow0 + sx + 1, srow1 + sx, srow1 + sx + 1];
                let mut alpha = 0u32;
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut best = f32::NEG_INFINITY;
                for j in ids {
                    best = best.max(scratch.z[j]);
                    let px = scratch.rgba[j];
                    let a = px[3] as u32;
                    alpha += a;
                    r += a * px[0] as u32;
                    g += a * px[1] as u32;
                    b += a * px[2] as u32;
                }
                let out_px = if alpha > 0 {
                    let half_a = alpha / 2;
                    [
                        ((r + half_a) / alpha) as u8,
                        ((g + half_a) / alpha) as u8,
                        ((b + half_a) / alpha) as u8,
                        ((alpha + 2) / 4) as u8,
                    ]
                } else {
                    bg
                };
                // SAFETY: Pixel `(ox0 + lx, oy0 + ly)` is exclusively owned by this tile.
                unsafe {
                    self.rgba.add(dst_row + lx).write(out_px);
                    if self.need_depth {
                        let d = if best == f32::NEG_INFINITY {
                            f32::INFINITY
                        } else if perspective {
                            1.0 / best
                        } else {
                            -best
                        };
                        self.depth.add(dst_row + lx).write(d);
                    }
                }
            }
        }
    }
}

struct TileScratch {
    rgba: [[u8; 4]; SAMPLE_TILE * SAMPLE_TILE],
    z: [f32; SAMPLE_TILE * SAMPLE_TILE],
    block_min_z: [f32; NUM_BLOCKS],
}

impl TileScratch {
    fn new() -> Box<Self> {
        Box::new(Self {
            rgba: [[0; 4]; SAMPLE_TILE * SAMPLE_TILE],
            z: [f32::NEG_INFINITY; SAMPLE_TILE * SAMPLE_TILE],
            block_min_z: [f32::NEG_INFINITY; NUM_BLOCKS],
        })
    }

    #[inline]
    fn clear(&mut self, bg: [u8; 4]) {
        self.rgba.fill(bg);
        self.z.fill(f32::NEG_INFINITY);
        self.block_min_z.fill(f32::NEG_INFINITY);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn shade_pixel<const WIRE: bool, const MATCAP: bool>(
    b0: f32,
    b1: f32,
    b2: f32,
    flat: [u8; 4],
    normals: Option<&[Vec3; 3]>,
    thresh: [f32; 3],
    ink: [u8; 4],
    clay: [f32; 3],
) -> [u8; 4] {
    if WIRE && (b0 < thresh[0] || b1 < thresh[1] || b2 < thresh[2]) {
        ink
    } else if let Some([a, b, c]) = normals {
        shade::<MATCAP>(*a * b0 + *b * b1 + *c * b2, clay)
    } else {
        flat
    }
}

#[inline]
fn recompute_block_min_z(z: &[f32; SAMPLE_TILE * SAMPLE_TILE], bx: usize, by: usize) -> f32 {
    let mut m = f32::INFINITY;
    let base_y = by * BLOCK;
    let base_x = bx * BLOCK;
    for dy in 0..BLOCK {
        let row = (base_y + dy) * SAMPLE_TILE + base_x;
        for dx in 0..BLOCK {
            m = m.min(z[row + dx]);
        }
    }
    m
}

#[allow(clippy::too_many_arguments)]
fn raster_tile<const WIRE: bool, const MATCAP: bool>(
    tx: usize,
    ty: usize,
    refs: &[TriRef],
    chunks: &[TriChunk],
    scratch: &mut TileScratch,
    grid: TileGrid,
    s: &Settings,
    clay: [f32; 3],
    ink: [u8; 4],
) {
    scratch.clear(s.background);
    let tile_x0 = (tx as u32) * SAMPLE_TILE_U32;
    let tile_y0 = (ty as u32) * SAMPLE_TILE_U32;
    let tile_x1 = (tile_x0 + SAMPLE_TILE_U32).min(grid.sample_w);
    let tile_y1 = (tile_y0 + SAMPLE_TILE_U32).min(grid.sample_h);
    let full_tile = (tile_x1 - tile_x0) == SAMPLE_TILE_U32 && (tile_y1 - tile_y0) == SAMPLE_TILE_U32;

    let mut tile_min_z = f32::NEG_INFINITY;
    let mut covered_blocks = 0u64;

    for &r in refs {
        let chunk = &chunks[r.chunk as usize];
        let ti = r.tri as usize;
        let t = &chunk.tris[ti];
        if t.z_max <= tile_min_z {
            continue;
        }

        let x0 = t.min_x.max(tile_x0);
        let y0 = t.min_y.max(tile_y0);
        let x1 = t.max_x.min(tile_x1);
        let y1 = t.max_y.min(tile_y1);
        if x0 >= x1 || y0 >= y1 {
            continue;
        }

        let (flat, normals) = if t.payload & FLAT_FLAG != 0 {
            (t.payload.to_le_bytes(), None)
        } else {
            ([0; 4], Some(&chunk.normals[t.payload as usize]))
        };
        let thresh = if WIRE {
            chunk.thresholds[ti]
        } else {
            [-1.0; 3]
        };

        let w = x1 - x0;
        let h = y1 - y0;

        // Fast path for tiny triangles (dominates 100k-1M triangle scenes).
        if w <= 4 && h <= 4 {
            let lx0 = (x0 - tile_x0) as usize;
            let ly0 = (y0 - tile_y0) as usize;
            let lx1 = (x1 - 1 - tile_x0) as usize;
            let ly1 = (y1 - 1 - tile_y0) as usize;
            if (lx0 >> 3) == (lx1 >> 3) && (ly0 >> 3) == (ly1 >> 3) {
                let bi = (ly0 >> 3) * BLOCKS_PER_SIDE + (lx0 >> 3);
                if t.z_max <= scratch.block_min_z[bi] {
                    continue;
                }
            }
            for y in y0..y1 {
                let fy = y as f32;
                let rb0 = t.base[0] + t.dy[0] * fy;
                let rb1 = t.base[1] + t.dy[1] * fy;
                let rb2 = t.base[2] + t.dy[2] * fy;
                let rz = t.z_base + t.z_dy * fy;
                let row = ((y - tile_y0) as usize) * SAMPLE_TILE;
                for x in x0..x1 {
                    let fx = x as f32;
                    let b0 = rb0 + t.dx[0] * fx;
                    let b1 = rb1 + t.dx[1] * fx;
                    let b2 = rb2 + t.dx[2] * fx;
                    if b0 < EDGE_EPS || b1 < EDGE_EPS || b2 < EDGE_EPS {
                        continue;
                    }
                    let d = rz + t.z_dx * fx;
                    let idx = row + (x - tile_x0) as usize;
                    if d <= scratch.z[idx] {
                        continue;
                    }
                    scratch.z[idx] = d;
                    scratch.rgba[idx] =
                        shade_pixel::<WIRE, MATCAP>(b0, b1, b2, flat, normals, thresh, ink, clay);
                }
            }
            continue;
        }

        // 8x8 block traversal with Hi-Z and trivial-reject / trivial-accept corners.
        let bx0 = ((x0 - tile_x0) as usize) >> 3;
        let by0 = ((y0 - tile_y0) as usize) >> 3;
        let bx1 = ((x1 - 1 - tile_x0) as usize) >> 3;
        let by1 = ((y1 - 1 - tile_y0) as usize) >> 3;

        for by in by0..=by1 {
            let sy0 = (tile_y0 + (by * BLOCK) as u32).max(y0);
            let sy1 = (tile_y0 + ((by + 1) * BLOCK) as u32).min(y1);
            let fy0 = sy0 as f32;
            let fy1 = (sy1 - 1) as f32;
            for bx in bx0..=bx1 {
                let bi = by * BLOCKS_PER_SIDE + bx;
                let old_bmin = scratch.block_min_z[bi];
                if t.z_max <= old_bmin {
                    continue;
                }
                let sx0 = (tile_x0 + (bx * BLOCK) as u32).max(x0);
                let sx1 = (tile_x0 + ((bx + 1) * BLOCK) as u32).min(x1);
                let fx0 = sx0 as f32;
                let fx1 = (sx1 - 1) as f32;

                if !rect_overlaps_tri(t, fx0, fy0, fx1, fy1) {
                    continue;
                }

                let full_block = (sx1 - sx0) == BLOCK as u32 && (sy1 - sy0) == BLOCK as u32;
                let mut wrote = false;

                if rect_inside_tri(t, fx0, fy0, fx1, fy1) {
                    // Interior block: skip all 3 edge tests.
                    let mut new_min = f32::INFINITY;
                    if !WIRE && normals.is_none() {
                        // Ultra-fast flat-shaded interior block.
                        for y in sy0..sy1 {
                            let rz = t.z_base + t.z_dy * (y as f32);
                            let row = ((y - tile_y0) as usize) * SAMPLE_TILE;
                            for x in sx0..sx1 {
                                let d = rz + t.z_dx * (x as f32);
                                let idx = row + (x - tile_x0) as usize;
                                let cur = scratch.z[idx];
                                if d > cur {
                                    scratch.z[idx] = d;
                                    scratch.rgba[idx] = flat;
                                    new_min = new_min.min(d);
                                    wrote = true;
                                } else {
                                    new_min = new_min.min(cur);
                                }
                            }
                        }
                    } else {
                        for y in sy0..sy1 {
                            let fy = y as f32;
                            let rb0 = t.base[0] + t.dy[0] * fy;
                            let rb1 = t.base[1] + t.dy[1] * fy;
                            let rb2 = t.base[2] + t.dy[2] * fy;
                            let rz = t.z_base + t.z_dy * fy;
                            let row = ((y - tile_y0) as usize) * SAMPLE_TILE;
                            for x in sx0..sx1 {
                                let fx = x as f32;
                                let d = rz + t.z_dx * fx;
                                let idx = row + (x - tile_x0) as usize;
                                let cur = scratch.z[idx];
                                if d > cur {
                                    scratch.z[idx] = d;
                                    let b0 = rb0 + t.dx[0] * fx;
                                    let b1 = rb1 + t.dx[1] * fx;
                                    let b2 = rb2 + t.dx[2] * fx;
                                    scratch.rgba[idx] = shade_pixel::<WIRE, MATCAP>(
                                        b0, b1, b2, flat, normals, thresh, ink, clay,
                                    );
                                    new_min = new_min.min(d);
                                    wrote = true;
                                } else {
                                    new_min = new_min.min(cur);
                                }
                            }
                        }
                    }
                    if full_block && wrote && new_min > old_bmin {
                        scratch.block_min_z[bi] = new_min;
                        covered_blocks |= 1u64 << bi;
                        if full_tile && covered_blocks == u64::MAX && old_bmin <= tile_min_z {
                            tile_min_z = scratch
                                .block_min_z
                                .iter()
                                .copied()
                                .fold(f32::INFINITY, f32::min);
                        }
                    }
                } else {
                    // Partial block: per-pixel edge + early-Z test.
                    for y in sy0..sy1 {
                        let fy = y as f32;
                        let rb0 = t.base[0] + t.dy[0] * fy;
                        let rb1 = t.base[1] + t.dy[1] * fy;
                        let rb2 = t.base[2] + t.dy[2] * fy;
                        let rz = t.z_base + t.z_dy * fy;
                        let row = ((y - tile_y0) as usize) * SAMPLE_TILE;
                        for x in sx0..sx1 {
                            let fx = x as f32;
                            let b0 = rb0 + t.dx[0] * fx;
                            let b1 = rb1 + t.dx[1] * fx;
                            let b2 = rb2 + t.dx[2] * fx;
                            if b0 < EDGE_EPS || b1 < EDGE_EPS || b2 < EDGE_EPS {
                                continue;
                            }
                            let d = rz + t.z_dx * fx;
                            let idx = row + (x - tile_x0) as usize;
                            if d <= scratch.z[idx] {
                                continue;
                            }
                            scratch.z[idx] = d;
                            scratch.rgba[idx] = shade_pixel::<WIRE, MATCAP>(
                                b0, b1, b2, flat, normals, thresh, ink, clay,
                            );
                            wrote = true;
                        }
                    }
                    if full_block && wrote {
                        let new_min = recompute_block_min_z(&scratch.z, bx, by);
                        if new_min > old_bmin {
                            scratch.block_min_z[bi] = new_min;
                            covered_blocks |= 1u64 << bi;
                            if full_tile && covered_blocks == u64::MAX && old_bmin <= tile_min_z {
                                tile_min_z = scratch
                                    .block_min_z
                                    .iter()
                                    .copied()
                                    .fold(f32::INFINITY, f32::min);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Bin all `chunks` deterministically into `64x64` sample tiles and rasterize
/// into a freshly allocated [`Frame`].
pub(super) fn rasterize(
    mut chunks: Vec<TriChunk>,
    grid: TileGrid,
    s: &Settings,
    perspective: bool,
    need_depth: bool,
) -> Frame {
    let width = s.width;
    let height = s.height;
    let n = width * height;
    let total_tris: usize = chunks.iter().map(|c| c.tris.len()).sum();

    let (tile_offsets, bin_refs) = bin_triangles(&mut chunks, grid);

    let mut rgba: Vec<[u8; 4]> = Vec::with_capacity(n);
    let mut depth: Vec<f32> = if need_depth {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let writer = FrameWriter {
        rgba: rgba.as_mut_ptr(),
        depth: depth.as_mut_ptr(),
        width,
        height,
        need_depth,
    };

    let out_tile = if s.ssaa { SAMPLE_TILE / 2 } else { SAMPLE_TILE };
    let clay = [s.clay[0] as f32, s.clay[1] as f32, s.clay[2] as f32];
    let ink = [s.ink[0], s.ink[1], s.ink[2], 255];
    let wire = s.preset == Preset::Wireframe;
    let matcap = s.shading == Shading::Matcap;
    let chunks_ref = chunks.as_slice();
    let offsets_ref = tile_offsets.as_slice();
    let refs_ref = bin_refs.as_slice();

    let run_tile = |scratch: &mut Option<Box<TileScratch>>, tile: usize| {
        let tx = tile % grid.tiles_x;
        let ty = tile / grid.tiles_x;
        let ox0 = tx * out_tile;
        let oy0 = ty * out_tile;
        let ow = (ox0 + out_tile).min(width) - ox0;
        let oh = (oy0 + out_tile).min(height) - oy0;
        let start = offsets_ref[tile];
        let end = offsets_ref[tile + 1];
        if start == end {
            // SAFETY: Tile `(tx, ty)` owns its disjoint output rectangle.
            unsafe { writer.fill_empty(ox0, oy0, ow, oh, s.background) };
            return;
        }
        let buf = scratch.get_or_insert_with(TileScratch::new);
        let tile_refs = &refs_ref[start..end];
        match (wire, matcap) {
            (false, false) => {
                raster_tile::<false, false>(tx, ty, tile_refs, chunks_ref, buf, grid, s, clay, ink);
            }
            (false, true) => {
                raster_tile::<false, true>(tx, ty, tile_refs, chunks_ref, buf, grid, s, clay, ink);
            }
            (true, false) => {
                raster_tile::<true, false>(tx, ty, tile_refs, chunks_ref, buf, grid, s, clay, ink);
            }
            (true, true) => {
                raster_tile::<true, true>(tx, ty, tile_refs, chunks_ref, buf, grid, s, clay, ink);
            }
        }
        if s.ssaa {
            // SAFETY: Tile `(tx, ty)` owns its disjoint output rectangle.
            unsafe { writer.flush_ssaa_2x2(ox0, oy0, ow, oh, buf, s.background, perspective) };
        } else {
            // SAFETY: Tile `(tx, ty)` owns its disjoint output rectangle.
            unsafe { writer.flush_1x(ox0, oy0, ow, oh, buf, perspective) };
        }
    };

    thread_local! {
        static TILE_SCRATCH: std::cell::Cell<Option<Box<TileScratch>>> =
            const { std::cell::Cell::new(None) };
    }

    if (n < 64 * 1024 && total_tris < 2048) || grid.num_tiles <= 1 {
        TILE_SCRATCH.with(|cell| {
            let mut scratch = cell.take();
            for tile in 0..grid.num_tiles {
                run_tile(&mut scratch, tile);
            }
            cell.set(scratch);
        });
    } else {
        let min_len = if total_tris < 32_768 { 8 } else { 2 };
        (0..grid.num_tiles)
            .into_par_iter()
            .with_min_len(min_len)
            .for_each(|tile| {
                let start = offsets_ref[tile];
                let end = offsets_ref[tile + 1];
                if start == end {
                    let tx = tile % grid.tiles_x;
                    let ty = tile / grid.tiles_x;
                    let ox0 = tx * out_tile;
                    let oy0 = ty * out_tile;
                    let ow = (ox0 + out_tile).min(width) - ox0;
                    let oh = (oy0 + out_tile).min(height) - oy0;
                    // SAFETY: Tile `(tx, ty)` owns its disjoint output rectangle.
                    unsafe { writer.fill_empty(ox0, oy0, ow, oh, s.background) };
                    return;
                }
                TILE_SCRATCH.with(|cell| {
                    let mut scratch = cell.take();
                    run_tile(&mut scratch, tile);
                    cell.set(scratch);
                });
            });
    }

    // SAFETY: The tile grid partitions `[0..width) x [0..height)` completely,
    // and every tile unconditionally initialized all of its pixels above.
    unsafe {
        rgba.set_len(n);
        if need_depth {
            depth.set_len(n);
        }
    }

    Frame {
        width,
        height,
        rgba,
        depth,
    }
}
