//! Surface extraction from the frame's binned particles.
use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    SnowMesh, SnowResult, SnowSolver,
    cover::{CoverSkirt, smootherstep},
    solver::{At, Slot},
};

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
    bricks: u32,
    vertices: u32,
    quads: u32,
}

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
struct Adjacency {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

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
        .map(|s| 1.0 - smoothstep(0.15, 0.55, s[1]))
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

    // 1. Bilateral normal filtering (area-weighted, unbiased on inclined planes).
    for _ in 0..NORMAL_ITERS {
        for i in 0..n {
            let g = intact[i];
            if g <= 0.01 {
                next_n[i] = fnrm[i];
                continue;
            }
            let ni = fnrm[i];
            let pi = mesh.positions[i];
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
                let pj = mesh.positions[j];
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
            next_n[i] = if g >= 0.999 {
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
            };
        }
        std::mem::swap(&mut fnrm, &mut next_n);
    }

    // 2. Bilateral normal-guided vertex projection (removes sub-cell height ripples
    //    without shrinking sharp edges or flat-box volume).
    let mut disp = vec![0.0f32; n];
    let mut next_p = mesh.positions.clone();
    for _ in 0..VERTEX_ITERS {
        for i in 0..n {
            let g = intact[i];
            if g <= 0.01 {
                next_p[i] = mesh.positions[i];
                continue;
            }
            let ni = fnrm[i];
            let pi = mesh.positions[i];
            let mut h_sum = 0.0f32;
            let mut w_sum = 0.0f32;
            for &ju in adj.of(i) {
                let j = ju as usize;
                let nj = fnrm[j];
                let dn = (1.0 - dot3(ni, nj)).max(0.0);
                if dn > 0.08 {
                    continue;
                }
                let pj = mesh.positions[j];
                let dp = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                let h = dot3(dp, ni);
                let d2 = dot3(dp, dp);
                let w = (-(dn * dn) * INV_SIGMA_N_SQ - h * h * inv_sh2 - d2 * inv_2s2).exp();
                h_sum += w * h;
                w_sum += w;
            }
            if w_sum <= 1e-8 {
                next_p[i] = pi;
                continue;
            }
            let raw_step = (0.6 * g * (h_sum / w_sum)).clamp(-max_step, max_step);
            let new_disp = (disp[i] + raw_step).clamp(-max_total, max_total);
            let step = new_disp - disp[i];
            disp[i] = new_disp;
            next_p[i] = [
                pi[0] + ni[0] * step,
                pi[1] + ni[1] * step,
                pi[2] + ni[2] * step,
            ];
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
        let slice = adj.of(u);
        if let Ok(pos) = slice.binary_search(&v) {
            weights[adj.offsets[u] as usize + pos] += w;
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
        const LAMBDA_STATE: f32 = 0.35;
        let mut next_s = mesh.surface.clone();
        for i in 0..n {
            let wt = w_totals[i];
            if wt <= 1e-8 {
                continue;
            }
            let a = adj.offsets[i] as usize;
            let b = adj.offsets[i + 1] as usize;
            let mut acc = [0.0f32; 3];
            for k in a..b {
                let w = weights[k];
                if w <= 0.0 {
                    continue;
                }
                let sj = mesh.surface[adj.neighbors[k] as usize];
                acc[0] += w * sj[0];
                acc[1] += w * sj[1];
                acc[2] += w * sj[2];
            }
            let inv = 1.0 / wt;
            let si = mesh.surface[i];
            next_s[i][0] = si[0] + LAMBDA_STATE * (acc[0] * inv - si[0]);
            next_s[i][1] = si[1] + LAMBDA_STATE * (acc[1] * inv - si[1]);
            if !with_stain {
                next_s[i][2] = si[2] + LAMBDA_STATE * (acc[2] * inv - si[2]);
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
    for iter in 0..STAIN_ITERS {
        let chans = if iter < WET_ITERS { 6 } else { 4 };
        for i in 0..n {
            let wt = w_totals[i];
            if wt <= 1e-8 {
                next[i] = cur[i];
                continue;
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
            let ci = cur[i];
            next[i] = ci;
            for c in 0..chans {
                next[i][c] = ci[c] + LAMBDA_STAIN * (acc[c] * inv - ci[c]);
            }
        }
        std::mem::swap(&mut cur, &mut next);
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
    fn grow_mesh(&mut self, bricks: u32, vertices: u32, quads: u32) -> SnowResult<()> {
        let c = &mut self.mesh_capacity;
        let (had_bricks, had_vertices, had_quads) = (c.bricks, c.vertices, c.quads);
        c.bricks = c.bricks.max(bricks);
        c.vertices = c.vertices.max(vertices);
        c.quads = c.quads.max(quads);
        let (b, v, q) = (
            u64::from(c.bricks),
            u64::from(c.vertices),
            u64::from(c.quads),
        );
        if b > u64::from(had_bricks) {
            self.put(Slot::BrickKeys, "snow bricks", (b + 1) * 4, Usage::empty())?;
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
            let pages = self.page_count()? * 4;
            self.put(Slot::Bricks, "snow brick pages", pages, Usage::empty())?;
        }
        if v > u64::from(had_vertices) {
            self.put(Slot::Vertices, "snow vertices", v * 32, Usage::empty())?;
        }
        if q > u64::from(had_quads) {
            self.put(Slot::Triangles, "snow triangles", q * 24, Usage::empty())?;
        }
        if !self.buffers.contains_key(&Slot::Totals) {
            self.put(Slot::Totals, "snow mesh totals", 16, Usage::empty())?;
            self.put(Slot::MeshArgs, "snow mesh args", 64, Usage::INDIRECT)?;
        }
        Ok(())
    }

    /// Writes per-particle `[wetness, stain_amount, stain_r, stain_g, stain_b]`
    /// (enabling coupling buffers if needed) for deterministic seeding and tests.
    pub fn write_wet_stain(&mut self, values: &[[f32; 5]]) -> SnowResult<()> {
        if values.len() != self.particles as usize {
            return Err(crate::SnowError::InvalidConfig(format!(
                "wet_stain length {} does not match particle count {}",
                values.len(),
                self.particles
            )));
        }
        self.enable_coupling()?;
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

    /// Extracts the snow surface of the current frame.
    pub fn mesh(&mut self) -> SnowResult<SnowMesh> {
        if self.particles == 0 {
            return Ok(SnowMesh::default());
        }
        if !self.sorted {
            self.sort_all()?;
        }
        if self.coupling.is_some() && self.frame() == 0 {
            // `encode_emit_vertices_coupled` reads `Slot::Now`, which is
            // otherwise only written on `step_frame()`; populate it on frame 0.
            self.prepare_air(0)?;
        }
        let blocks = self.stats.blocks;
        if self.mesh_capacity.bricks == 0 {
            self.grow_mesh(blocks * 5 + 512, blocks * 90 + 4096, blocks * 90 + 4096)?;
        }
        loop {
            if let Some(clock) = &self.clock {
                clock.begin();
            }
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            let forget = [
                self.mesh_capacity.bricks.div_ceil(64),
                1,
                1,
                0,
                blocks.div_ceil(64),
                1,
                1,
                0,
            ];
            use At::*;
            self.record(
                &mut encoder,
                "bricks",
                &[
                    ("mesh.forget", Groups(forget[0])),
                    ("mesh.begin", Once),
                    ("mesh.claim", Groups(forget[4])),
                    ("mesh.plan", Once),
                    ("mesh.number", Mesh(1)),
                ],
                0,
            );
            self.record(
                &mut encoder,
                "splat",
                &[("mesh.splat", Mesh(0)), ("mesh.relax", Mesh(0))],
                0,
            );
            if self.coupling.is_some() {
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
                        ("mesh.classify", Mesh(0)),
                        ("mesh.scan_chunk", Mesh(2)),
                        ("mesh.scan_top", Once),
                        ("mesh.scan_finish", Mesh(1)),
                        ("mesh.emit_vertices", Mesh(0)),
                        ("mesh.emit_triangles", Mesh(0)),
                    ],
                    0,
                );
            }
            if let Some(clock) = &self.clock {
                clock.resolve(&mut encoder);
            }
            self.ctx.queue.submit([encoder.finish()]);
            let t = self
                .ctx
                .read_buffer_typed::<u32>(&self.buffers[&Slot::Totals], 4)?;
            if t[0] > self.mesh_capacity.bricks
                || t[1] > self.mesh_capacity.vertices
                || t[2] > self.mesh_capacity.quads
            {
                let more = |n: u32| n.saturating_add(n / 3);
                self.grow_mesh(more(t[0]), more(t[1]), more(t[2]))?;
                continue;
            }
            if let Some(clock) = &self.clock {
                self.stats
                    .timings
                    .retain(|(l, _)| !matches!(*l, "bricks" | "splat" | "surface"));
                self.stats.timings.extend(clock.read(&self.ctx)?);
            }
            let (v, i) = (u64::from(t[1]) * 32, u64::from(t[2]) * 24);
            let sources = [
                (&self.buffers[&Slot::Vertices], v),
                (&self.buffers[&Slot::Triangles], i),
            ];
            let with_stain = self.coupling.is_some();
            let cell = self.config.cell;
            let mut mesh = self.staging.read(&self.ctx, &sources, |bytes| {
                let (vertices, indices) = bytes.split_at(v as usize);
                unpack(bytemuck::cast_slice(vertices), indices, with_stain)
            })?;
            refine_mesh(&mut mesh, cell, with_stain);
            return Ok(mesh);
        }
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
}
