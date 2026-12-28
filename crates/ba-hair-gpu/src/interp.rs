//! Multi-layer fur & hair child strand generator (CPU + GPU).
//!
//! Turns simulated guide rods + a scalp/body [`SkinMesh`] into 100k–1M+
//! renderable Cycles curves with:
//! - Multi-layer profiles: [`FurLayerKind::Undercoat`], [`FurLayerKind::Guard`],
//!   [`FurLayerKind::Whisker`], [`FurLayerKind::Hair`]
//! - Deterministic area-weighted Halton (bases 2, 3, 5) barycentric scattering
//! - Optional density, length, clump and parting-region maps (zero bridging across parts)
//! - Part-partitioned 3D spatial-hash k-nearest guide interpolation (O(N))
//! - Procedural clumping, helical curl, kink/crimp, frizz, tapered radii and
//!   per-strand root UV / layer / random attributes for Cycles `Principled Hair BSDF`.

use crate::Error;
use crate::collider::{MeshCollider, clamp_strands_outside_mesh, safe_unit};
use crate::groom::{Groom, SkinMesh};
use crate::solver::dispatch_2d;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::mpsc;
use std::time::Duration;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

pub const INTERP_WGSL: &str = include_str!("../shaders/interp.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FurLayerKind {
    /// Dense, fine, crimped/kinked, shorter insulating coat.
    Undercoat = 0,
    /// Longer, coarser, glossy-tapered outer fur layer.
    Guard = 1,
    /// Very stiff, single-guide exact vibrissae/whiskers.
    Whisker = 2,
    /// General flowing human hair layer.
    Hair = 3,
}

/// Configuration for one generated fur or hair child layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FurLayer {
    pub kind: FurLayerKind,
    /// Number of child strands to scatter. For `Whisker`, `0` emits 1 exact strand per guide.
    pub count: u32,
    /// Output segments per child strand (`points = segments + 1`). `0` matches primary guide.
    pub segments: u32,
    pub length_scale: f32,
    /// Fractional random length jitter in `[0, 1)`.
    pub length_jitter: f32,
    pub root_radius: f32,
    pub tip_radius: f32,
    pub taper_power: f32,
    /// Clump attraction toward the nearest guide in `[0, 1]`.
    pub clump: f32,
    pub clump_power: f32,
    /// Helical curl radius (metres).
    pub curl_amplitude: f32,
    /// Helical curl turns per strand.
    pub curl_frequency: f32,
    /// High-frequency crimp/kink amplitude (metres).
    pub kink_amplitude: f32,
    /// Crimp/kink cycles per strand.
    pub kink_frequency: f32,
    /// Per-point deterministic frizz amplitude at tip (metres).
    pub frizz: f32,
    /// Number of nearest same-part guides to blend (`1..=4`).
    pub max_guides: u32,
    pub seed: u64,
}

impl FurLayer {
    pub fn undercoat(count: u32) -> Self {
        Self {
            kind: FurLayerKind::Undercoat,
            count,
            segments: 5,
            length_scale: 0.55,
            length_jitter: 0.2,
            root_radius: 18e-6,
            tip_radius: 3e-6,
            taper_power: 1.2,
            clump: 0.25,
            clump_power: 1.4,
            curl_amplitude: 0.0,
            curl_frequency: 0.0,
            kink_amplitude: 0.0018,
            kink_frequency: 4.5,
            frizz: 0.0008,
            max_guides: 3,
            seed: 0x51A7_0001,
        }
    }

    pub fn guard(count: u32) -> Self {
        Self {
            kind: FurLayerKind::Guard,
            count,
            segments: 8,
            length_scale: 1.0,
            length_jitter: 0.15,
            root_radius: 55e-6,
            tip_radius: 4e-6,
            taper_power: 1.8,
            clump: 0.45,
            clump_power: 1.6,
            curl_amplitude: 0.0,
            curl_frequency: 0.0,
            kink_amplitude: 0.0004,
            kink_frequency: 1.5,
            frizz: 0.0005,
            max_guides: 3,
            seed: 0x51A7_0002,
        }
    }

    pub fn whisker() -> Self {
        Self {
            kind: FurLayerKind::Whisker,
            count: 0,
            segments: 0,
            length_scale: 1.0,
            length_jitter: 0.0,
            root_radius: 180e-6,
            tip_radius: 10e-6,
            taper_power: 1.5,
            clump: 0.0,
            clump_power: 1.0,
            curl_amplitude: 0.0,
            curl_frequency: 0.0,
            kink_amplitude: 0.0,
            kink_frequency: 0.0,
            frizz: 0.0,
            max_guides: 1,
            seed: 0x51A7_0003,
        }
    }

    pub fn hair(count: u32) -> Self {
        Self {
            kind: FurLayerKind::Hair,
            count,
            segments: 16,
            length_scale: 1.0,
            length_jitter: 0.08,
            root_radius: 35e-6,
            tip_radius: 5e-6,
            taper_power: 1.4,
            clump: 0.35,
            clump_power: 1.5,
            curl_amplitude: 0.0,
            curl_frequency: 0.0,
            kink_amplitude: 0.0,
            kink_frequency: 0.0,
            frizz: 0.001,
            max_guides: 3,
            seed: 0x51A7_0004,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.length_scale.is_finite()
            || self.length_scale <= 0.0
            || !self.length_jitter.is_finite()
            || !(0.0..1.0).contains(&self.length_jitter)
            || !self.root_radius.is_finite()
            || self.root_radius <= 0.0
            || !self.tip_radius.is_finite()
            || self.tip_radius <= 0.0
            || !self.taper_power.is_finite()
            || self.taper_power <= 0.0
            || !self.clump.is_finite()
            || !(0.0..=1.0).contains(&self.clump)
            || !self.clump_power.is_finite()
            || self.clump_power <= 0.0
            || !self.curl_amplitude.is_finite()
            || self.curl_amplitude < 0.0
            || !self.curl_frequency.is_finite()
            || self.curl_frequency < 0.0
            || !self.kink_amplitude.is_finite()
            || self.kink_amplitude < 0.0
            || !self.kink_frequency.is_finite()
            || self.kink_frequency < 0.0
            || !self.frizz.is_finite()
            || self.frizz < 0.0
            || !(1..=4).contains(&self.max_guides)
        {
            return Err(Error::Invalid("invalid fur layer parameters"));
        }
        Ok(())
    }
}

/// Optional per-vertex / per-triangle weight maps controlling child scattering and parting.
#[derive(Clone, Debug, Default)]
pub struct SurfaceMaps {
    /// Per-vertex or per-triangle non-negative density weight (empty = uniform 1.0).
    pub density: Vec<f32>,
    /// Per-vertex length multiplier (empty = uniform 1.0).
    pub length: Vec<f32>,
    /// Per-triangle parting region ID. Children only blend guides with the same `part_id`.
    pub part_ids: Vec<u32>,
    /// Per-vertex clump multiplier in `[0, ∞)` (empty = uniform 1.0).
    pub clump_mask: Vec<f32>,
}

impl SurfaceMaps {
    pub fn validate(&self, skin: &SkinMesh) -> Result<(), Error> {
        let nv = skin.positions.len();
        let nt = skin.triangles.len();
        if !self.density.is_empty() && self.density.len() != nv && self.density.len() != nt {
            return Err(Error::Invalid(
                "density map must be per-vertex or per-triangle",
            ));
        }
        if self.density.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(Error::Invalid(
                "density map must be finite and non-negative",
            ));
        }
        if !self.length.is_empty()
            && (self.length.len() != nv || self.length.iter().any(|&v| !v.is_finite() || v < 0.0))
        {
            return Err(Error::Invalid("invalid length map"));
        }
        if !self.part_ids.is_empty() && self.part_ids.len() != nt {
            return Err(Error::Invalid("part_ids map must be per-triangle"));
        }
        if !self.clump_mask.is_empty()
            && (self.clump_mask.len() != nv
                || self.clump_mask.iter().any(|&v| !v.is_finite() || v < 0.0))
        {
            return Err(Error::Invalid("invalid clump_mask map"));
        }
        Ok(())
    }
}

/// Generated renderable CSR curves + Cycles `Principled Hair BSDF` attributes.
#[derive(Clone, Debug)]
pub struct ChildCurves {
    pub offsets: Vec<u32>,
    pub points: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    /// Per-strand interpolated root UV (`surface_uv_coordinate`).
    pub surface_uv: Vec<[f32; 2]>,
    /// Per-strand index into the `layers` slice.
    pub layer_ids: Vec<u32>,
    /// Per-strand parting region ID.
    pub part_ids: Vec<u32>,
    /// Per-strand deterministic random value in `[0, 1)`.
    pub random: Vec<f32>,
    /// Per-strand attachment triangle index (`u32::MAX` for exact guide-root whiskers).
    pub root_tris: Vec<u32>,
    /// Per-strand attachment barycentric `(u, v)`.
    pub root_bary: Vec<[f32; 2]>,
}

impl ChildCurves {
    pub fn strand_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Clamp all interpolated child strands cleanly outside `skin` (0 under-skin
    /// points), keeping roots anchored and restoring segment lengths. Returns the
    /// number of points lifted.
    pub fn clamp_outside_skin(
        &mut self,
        skin: &SkinMesh,
        clearance: f32,
        max_depth: f32,
    ) -> Result<usize, Error> {
        skin.validate()?;
        let mesh = MeshCollider::new(skin.positions.clone(), skin.triangles.clone(), false)?;
        Ok(clamp_strands_outside_mesh(
            &self.offsets,
            &mut self.points,
            &self.radii,
            &mesh,
            clearance,
            max_depth,
            true,
            true,
        ))
    }
}

/// Clamp interpolated child strands outside a skin mesh (0 under-skin points).
pub fn clamp_children_outside_skin(
    curves: &mut ChildCurves,
    skin: &SkinMesh,
    clearance: f32,
    max_depth: f32,
) -> Result<usize, Error> {
    curves.clamp_outside_skin(skin, clearance, max_depth)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct InterpParams {
    child_count: u32,
    dispatch_x: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuLayer {
    rad_clump: [f32; 4],
    curl_kink: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuChild {
    root_len: [f32; 4],
    guides: [u32; 4],
    weights: [f32; 4],
    meta: [u32; 4],
    attr: [f32; 4],
}

/// Precomputed deterministic child-strand scatter & guide-weight binding.
/// Reuse across animated frames via [`Self::eval_cpu`] or [`Self::eval_gpu`].
#[derive(Clone, Debug)]
pub struct ChildBinding {
    guide_offsets: Vec<u32>,
    layers: Vec<GpuLayer>,
    children: Vec<GpuChild>,
    pub offsets: Vec<u32>,
    pub surface_uv: Vec<[f32; 2]>,
    pub layer_ids: Vec<u32>,
    pub part_ids: Vec<u32>,
    pub random: Vec<f32>,
    pub root_tris: Vec<u32>,
    pub root_bary: Vec<[f32; 2]>,
    total_points: usize,
}

#[inline]
fn halton(mut index: u64, base: u64) -> f64 {
    let mut f = 1.0f64;
    let mut r = 0.0f64;
    let inv = 1.0 / base as f64;
    while index > 0 {
        f *= inv;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn rand01(seed: u64) -> f32 {
    ((hash_u64(seed) >> 40) as u32) as f32 / 16_777_216.0
}

#[inline]
fn rand_signed(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00ff_ffff) as f32 / 8_388_608.0 - 1.0
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fast 3D spatial-hash index over guide roots belonging to a single parting region.
struct PartGuideIndex {
    ids: Vec<u32>,
    roots: Vec<Vec3>,
    inv_cell: f32,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl PartGuideIndex {
    fn new(ids: Vec<u32>, roots: Vec<Vec3>) -> Self {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &r in &roots {
            lo = lo.min(r);
            hi = hi.max(r);
        }
        let diag = (hi - lo).length().max(1e-3);
        let n = roots.len().max(1) as f32;
        let cell = (diag / n.sqrt() * 1.5).max(1e-4);
        let inv_cell = 1.0 / cell;
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(roots.len());
        if roots.len() > 32 {
            for (local_i, &r) in roots.iter().enumerate() {
                let key = (
                    (r.x * inv_cell).floor() as i32,
                    (r.y * inv_cell).floor() as i32,
                    (r.z * inv_cell).floor() as i32,
                );
                cells.entry(key).or_default().push(local_i as u32);
            }
        }
        Self {
            ids,
            roots,
            inv_cell,
            cells,
        }
    }

    fn k_nearest(&self, p: Vec3, k: usize) -> ([u32; 4], [f32; 4]) {
        let k = k.min(4).min(self.ids.len());
        let mut best = [(f32::INFINITY, u32::MAX); 4];
        let mut found = 0usize;

        let insert = |best: &mut [(f32, u32); 4], found: &mut usize, d2: f32, gid: u32| {
            if d2 < best[k - 1].0 || (d2 == best[k - 1].0 && gid < best[k - 1].1) {
                let mut pos = k - 1;
                while pos > 0
                    && (d2 < best[pos - 1].0 || (d2 == best[pos - 1].0 && gid < best[pos - 1].1))
                {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (d2, gid);
                *found = (*found + 1).min(k);
            }
        };

        if self.cells.is_empty() {
            for i in 0..self.roots.len() {
                insert(&mut best, &mut found, p.distance_squared(self.roots[i]), self.ids[i]);
            }
        } else {
            let cx = (p.x * self.inv_cell).floor() as i32;
            let cy = (p.y * self.inv_cell).floor() as i32;
            let cz = (p.z * self.inv_cell).floor() as i32;
            let cell = 1.0 / self.inv_cell;
            let mut done = false;
            for ring in 0..=4i32 {
                for dz in -ring..=ring {
                    for dy in -ring..=ring {
                        for dx in -ring..=ring {
                            if ring > 0 && dx.abs() < ring && dy.abs() < ring && dz.abs() < ring {
                                continue;
                            }
                            if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &li in bucket {
                                    let li = li as usize;
                                    insert(
                                        &mut best,
                                        &mut found,
                                        p.distance_squared(self.roots[li]),
                                        self.ids[li],
                                    );
                                }
                            }
                        }
                    }
                }
                if found >= k && ring >= 1 {
                    let min_outer = (ring as f32) * cell;
                    if best[k - 1].0 <= min_outer * min_outer {
                        done = true;
                        break;
                    }
                }
            }
            if !done {
                best = [(f32::INFINITY, u32::MAX); 4];
                found = 0;
                for i in 0..self.roots.len() {
                    insert(
                        &mut best,
                        &mut found,
                        p.distance_squared(self.roots[i]),
                        self.ids[i],
                    );
                }
            }
        }

        let mut guides = [u32::MAX; 4];
        let mut weights = [0.0f32; 4];
        if best[0].0 <= 1e-12 {
            guides[0] = best[0].1;
            weights[0] = 1.0;
            return (guides, weights);
        }
        let mut wsum = 0.0f32;
        for i in 0..k {
            if best[i].1 != u32::MAX {
                guides[i] = best[i].1;
                let w = 1.0 / (best[i].0 + 1e-10);
                weights[i] = w;
                wsum += w;
            }
        }
        if wsum > 0.0 {
            for w in &mut weights[..k] {
                *w /= wsum;
            }
        } else {
            guides[0] = self.ids[0];
            weights[0] = 1.0;
        }
        (guides, weights)
    }
}

impl ChildBinding {
    /// Scatter child roots on `skin` and bind each to its nearest same-part guides.
    pub fn build(
        groom: &Groom,
        guide_points: &[[f32; 3]],
        skin: &SkinMesh,
        maps: &SurfaceMaps,
        layers: &[FurLayer],
    ) -> Result<Self, Error> {
        groom.validate()?;
        skin.validate()?;
        maps.validate(skin)?;
        if guide_points.len() != groom.point_count()
            || guide_points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("invalid guide_points for child interpolation"));
        }
        if layers.is_empty() {
            return Err(Error::Invalid("at least one fur layer is required"));
        }
        for l in layers {
            l.validate()?;
        }

        let mut by_part: HashMap<u32, (Vec<u32>, Vec<Vec3>)> = HashMap::new();
        for s in 0..groom.strand_count() {
            let pid = groom.part_ids.get(s).copied().unwrap_or(0);
            let root = Vec3::from(guide_points[groom.offsets[s] as usize]);
            let entry = by_part.entry(pid).or_default();
            entry.0.push(s as u32);
            entry.1.push(root);
        }
        let part_indices: HashMap<u32, PartGuideIndex> = by_part
            .into_iter()
            .map(|(pid, (ids, roots))| (pid, PartGuideIndex::new(ids, roots)))
            .collect();

        let nt = skin.triangles.len();
        let nv = skin.positions.len();
        let per_tri_density = maps.density.len() == nt && nt != nv;
        let mut cdf = Vec::with_capacity(nt);
        let mut total_w = 0.0f64;
        for (ti, &[i0, i1, i2]) in skin.triangles.iter().enumerate() {
            let pid = maps.part_ids.get(ti).copied().unwrap_or(0);
            let has_guides = part_indices.contains_key(&pid);
            let a = Vec3::from(skin.positions[i0 as usize]);
            let b = Vec3::from(skin.positions[i1 as usize]);
            let c = Vec3::from(skin.positions[i2 as usize]);
            let area = 0.5 * f64::from((b - a).cross(c - a).length());
            let dw = if !has_guides {
                0.0
            } else if maps.density.is_empty() {
                1.0
            } else if per_tri_density {
                f64::from(maps.density[ti])
            } else {
                f64::from(
                    maps.density[i0 as usize]
                        + maps.density[i1 as usize]
                        + maps.density[i2 as usize],
                ) / 3.0
            };
            total_w += area * dw;
            cdf.push(total_w);
        }

        let needs_scatter = layers
            .iter()
            .any(|l| !(l.kind == FurLayerKind::Whisker && l.count == 0) && l.count > 0);
        if needs_scatter && total_w <= 0.0 {
            return Err(Error::Invalid(
                "skin mesh has zero weighted area matching guide parting regions",
            ));
        }

        let mut gpu_layers = Vec::with_capacity(layers.len());
        let mut children = Vec::new();
        let mut offsets = vec![0u32];
        let mut surface_uv = Vec::new();
        let mut layer_ids = Vec::new();
        let mut part_ids = Vec::new();
        let mut random = Vec::new();
        let mut root_tris = Vec::new();
        let mut root_bary = Vec::new();
        let mut total_points = 0usize;

        for (li, ly) in layers.iter().enumerate() {
            let exact_whisker = ly.kind == FurLayerKind::Whisker;
            gpu_layers.push(GpuLayer {
                rad_clump: [ly.root_radius, ly.tip_radius, ly.taper_power, ly.clump],
                curl_kink: [
                    ly.clump_power,
                    ly.curl_amplitude,
                    ly.curl_frequency,
                    ly.kink_amplitude,
                ],
                extra: [
                    ly.kink_frequency,
                    ly.frizz,
                    if exact_whisker { 1.0 } else { 0.0 },
                    0.0,
                ],
            });

            if exact_whisker && ly.count == 0 {
                for s in 0..groom.strand_count() {
                    let gs = groom.offsets[s] as usize;
                    let ge = groom.offsets[s + 1] as usize;
                    let out_len = if ly.segments == 0 {
                        ge - gs
                    } else {
                        ly.segments as usize + 1
                    };
                    let root = guide_points[gs];
                    let pid = groom.part_ids.get(s).copied().unwrap_or(0);
                    let r0 = rand01(ly.seed ^ (s as u64).wrapping_mul(0x9e37_79b9));
                    let out_off = u32::try_from(total_points)
                        .map_err(|_| Error::Invalid("child point count overflow"))?;
                    total_points = total_points
                        .checked_add(out_len)
                        .ok_or(Error::Invalid("child point count overflow"))?;
                    offsets.push(
                        u32::try_from(total_points)
                            .map_err(|_| Error::Invalid("child point count overflow"))?,
                    );
                    children.push(GpuChild {
                        root_len: [root[0], root[1], root[2], ly.length_scale],
                        guides: [s as u32, u32::MAX, u32::MAX, u32::MAX],
                        weights: [1.0, 0.0, 0.0, 0.0],
                        meta: [
                            out_off,
                            out_len as u32,
                            li as u32,
                            (ly.seed as u32) ^ s as u32,
                        ],
                        attr: [0.0, r0, 0.0, 0.0],
                    });
                    surface_uv.push([0.0, 0.0]);
                    layer_ids.push(li as u32);
                    part_ids.push(pid);
                    random.push(r0);
                    root_tris.push(u32::MAX);
                    root_bary.push([0.0, 0.0]);
                }
                continue;
            }

            let shift0 = f64::from(rand01(ly.seed ^ 0x1111));
            let shift1 = f64::from(rand01(ly.seed ^ 0x2222));
            let shift2 = f64::from(rand01(ly.seed ^ 0x3333));
            let k_guides = if exact_whisker {
                1
            } else {
                ly.max_guides as usize
            };

            children.reserve(ly.count as usize);
            offsets.reserve(ly.count as usize);
            surface_uv.reserve(ly.count as usize);
            layer_ids.reserve(ly.count as usize);
            part_ids.reserve(ly.count as usize);
            random.reserve(ly.count as usize);
            root_tris.reserve(ly.count as usize);
            root_bary.reserve(ly.count as usize);

            for ci in 0..ly.count {
                let h_idx = u64::from(ci) + 1;
                let u0 = (halton(h_idx, 2) + shift0).fract();
                let u1 = (halton(h_idx, 3) + shift1).fract() as f32;
                let u2 = (halton(h_idx, 5) + shift2).fract() as f32;
                let target = u0 * total_w;
                let ti = cdf.partition_point(|&v| v < target).min(nt - 1);
                let [i0, i1, i2] = skin.triangles[ti];
                let su = u1.sqrt();
                let bu = 1.0 - su;
                let bv = u2 * su;
                let bw = 1.0 - bu - bv;

                let root = Vec3::from(skin.positions[i0 as usize]) * bw
                    + Vec3::from(skin.positions[i1 as usize]) * bu
                    + Vec3::from(skin.positions[i2 as usize]) * bv;
                let pid = maps.part_ids.get(ti).copied().unwrap_or(0);
                let pindex = &part_indices[&pid];
                let (guides, weights) = pindex.k_nearest(root, k_guides);

                let g0 = guides[0] as usize;
                let out_len = if ly.segments == 0 {
                    (groom.offsets[g0 + 1] - groom.offsets[g0]) as usize
                } else {
                    ly.segments as usize + 1
                };

                let cseed64 =
                    hash_u64(ly.seed ^ (u64::from(ci).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                let r0 = rand01(cseed64);
                let r1 = rand01(cseed64 ^ 0xA5A5_5A5A);
                let r2 = rand01(cseed64 ^ 0x5A5A_A5A5);

                let map_len = if maps.length.is_empty() {
                    1.0
                } else {
                    bw * maps.length[i0 as usize]
                        + bu * maps.length[i1 as usize]
                        + bv * maps.length[i2 as usize]
                };
                let jitter = 1.0 + (r2 * 2.0 - 1.0) * ly.length_jitter;
                let len_mult = (ly.length_scale * map_len * jitter).max(1e-3);

                let clump_mult = if maps.clump_mask.is_empty() {
                    1.0
                } else {
                    bw * maps.clump_mask[i0 as usize]
                        + bu * maps.clump_mask[i1 as usize]
                        + bv * maps.clump_mask[i2 as usize]
                };

                let out_off = u32::try_from(total_points)
                    .map_err(|_| Error::Invalid("child point count overflow"))?;
                total_points = total_points
                    .checked_add(out_len)
                    .ok_or(Error::Invalid("child point count overflow"))?;
                offsets.push(
                    u32::try_from(total_points)
                        .map_err(|_| Error::Invalid("child point count overflow"))?,
                );

                children.push(GpuChild {
                    root_len: [root.x, root.y, root.z, len_mult],
                    guides,
                    weights,
                    meta: [out_off, out_len as u32, li as u32, cseed64 as u32],
                    attr: [clump_mult, r0, r1, 0.0],
                });
                surface_uv.push(skin.eval_uv(ti, bu, bv));
                layer_ids.push(li as u32);
                part_ids.push(pid);
                random.push(r0);
                root_tris.push(ti as u32);
                root_bary.push([bu, bv]);
            }
        }

        Ok(Self {
            guide_offsets: groom.offsets.clone(),
            layers: gpu_layers,
            children,
            offsets,
            surface_uv,
            layer_ids,
            part_ids,
            random,
            root_tris,
            root_bary,
            total_points,
        })
    }

    /// Update scattered child root positions from a deformed `skin` mesh (same topology).
    pub fn update_roots(
        &mut self,
        skin: &SkinMesh,
        guide_points: &[[f32; 3]],
    ) -> Result<(), Error> {
        skin.validate()?;
        for (i, ch) in self.children.iter_mut().enumerate() {
            let ti = self.root_tris[i];
            if ti == u32::MAX {
                let g0 = ch.guides[0] as usize;
                let r = guide_points[self.guide_offsets[g0] as usize];
                ch.root_len[0] = r[0];
                ch.root_len[1] = r[1];
                ch.root_len[2] = r[2];
            } else {
                let [i0, i1, i2] = skin.triangles[ti as usize];
                let [bu, bv] = self.root_bary[i];
                let bw = 1.0 - bu - bv;
                let p = Vec3::from(skin.positions[i0 as usize]) * bw
                    + Vec3::from(skin.positions[i1 as usize]) * bu
                    + Vec3::from(skin.positions[i2 as usize]) * bv;
                ch.root_len[0] = p.x;
                ch.root_len[1] = p.y;
                ch.root_len[2] = p.z;
            }
        }
        Ok(())
    }

    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    pub fn total_points(&self) -> usize {
        self.total_points
    }

    /// Evaluate all child curves on the CPU.
    pub fn eval_cpu(&self, guide_points: &[[f32; 3]]) -> Result<ChildCurves, Error> {
        let need = *self.guide_offsets.last().unwrap_or(&0) as usize;
        if guide_points.len() != need || guide_points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid guide_points length or NaN"));
        }
        let mut points = vec![[0.0f32; 3]; self.total_points];
        let mut radii = vec![0.0f32; self.total_points];

        let sample_guide = |gid: u32, u: f32| -> Vec3 {
            let start = self.guide_offsets[gid as usize] as usize;
            let end = self.guide_offsets[gid as usize + 1] as usize;
            let segs = end - start - 1;
            let f = u.clamp(0.0, 1.0) * segs as f32;
            let i = (f.floor() as usize).min(segs - 1);
            let t = f - i as f32;
            Vec3::from(guide_points[start + i]).lerp(Vec3::from(guide_points[start + i + 1]), t)
        };

        for ch in &self.children {
            let ly = &self.layers[ch.meta[2] as usize];
            let out_off = ch.meta[0] as usize;
            let out_len = ch.meta[1] as usize;
            let seed = ch.meta[3];
            let root = Vec3::new(ch.root_len[0], ch.root_len[1], ch.root_len[2]);
            let len_mult = ch.root_len[3];
            let clump = (ly.rad_clump[3] * ch.attr[0]).clamp(0.0, 1.0);
            let clump_pow = ly.curl_kink[0].max(0.05);
            let curl_amp = ly.curl_kink[1];
            let curl_freq = ly.curl_kink[2];
            let kink_amp = ly.curl_kink[3];
            let kink_freq = ly.extra[0];
            let frizz = ly.extra[1];
            let exact = ly.extra[2] > 0.5;
            let phase = ch.attr[1] * TAU;
            let kink_phase = ch.attr[2] * TAU;

            let g0 = ch.guides[0];
            let g0_root = Vec3::from(guide_points[self.guide_offsets[g0 as usize] as usize]);
            let mut prev_base = root;
            let mut prev_n = Vec3::X;

            for i in 0..out_len {
                let u = i as f32 / (out_len - 1) as f32;
                let gu = (u * len_mult).clamp(0.0, 1.0);
                let disp_scale = if len_mult > 1.0 { len_mult } else { 1.0 };

                let mut disp = Vec3::ZERO;
                for k in 0..4 {
                    let w = ch.weights[k];
                    let gid = ch.guides[k];
                    if w > 0.0 && gid != u32::MAX {
                        let gr =
                            Vec3::from(guide_points[self.guide_offsets[gid as usize] as usize]);
                        let gp = sample_guide(gid, gu);
                        disp += (gp - gr) * (w * disp_scale);
                    }
                }
                let mut p = root + disp;

                if !exact && i > 0 {
                    if clump > 0.0 {
                        let target = g0_root + (sample_guide(g0, gu) - g0_root) * disp_scale;
                        p = p.lerp(target, clump * u.powf(clump_pow));
                    }
                    let base_p = p;
                    let tang = safe_unit(base_p - prev_base, Vec3::Z);
                    let mut n = prev_n - tang * prev_n.dot(tang);
                    if n.length_squared() < 1e-10 {
                        let alt = if tang.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                        n = tang.cross(alt);
                    }
                    n = safe_unit(n, Vec3::X);
                    let b = safe_unit(tang.cross(n), Vec3::Y);
                    prev_n = n;
                    prev_base = base_p;

                    let env = smoothstep(0.0, 0.15, u);
                    if curl_amp > 0.0 {
                        let a = u * curl_freq * TAU + phase;
                        p += (n * a.cos() + b * a.sin()) * (curl_amp * env);
                    }
                    if kink_amp > 0.0 {
                        let ka = u * kink_freq * TAU + kink_phase;
                        p += (n * ka.sin() + b * (ka * 1.7 + 1.1).sin() * 0.5) * (kink_amp * env);
                    }
                    if frizz > 0.0 {
                        let iu = (i as u32).wrapping_mul(0x9e37_79b1);
                        let fx = rand_signed(seed ^ iu ^ 1);
                        let fy = rand_signed(seed ^ iu ^ 2);
                        let fz = rand_signed(seed ^ iu ^ 3);
                        p += Vec3::new(fx, fy, fz) * (frizz * u);
                    }
                } else {
                    prev_base = p;
                }

                let t_rad = u.powf(ly.rad_clump[2].max(0.05));
                let r = (ly.rad_clump[0] + (ly.rad_clump[1] - ly.rad_clump[0]) * t_rad).max(1e-7);
                points[out_off + i] = p.to_array();
                radii[out_off + i] = r;
            }
        }

        Ok(ChildCurves {
            offsets: self.offsets.clone(),
            points,
            radii,
            surface_uv: self.surface_uv.clone(),
            layer_ids: self.layer_ids.clone(),
            part_ids: self.part_ids.clone(),
            random: self.random.clone(),
            root_tris: self.root_tris.clone(),
            root_bary: self.root_bary.clone(),
        })
    }

    /// Evaluate all child curves on the GPU using `shaders/interp.wgsl`.
    pub fn eval_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        guide_points: &[[f32; 3]],
    ) -> Result<ChildCurves, Error> {
        let need = *self.guide_offsets.last().unwrap_or(&0) as usize;
        if guide_points.len() != need || guide_points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid guide_points length or NaN"));
        }
        if self.children.is_empty() {
            return self.eval_cpu(guide_points);
        }
        let limits = device.limits();
        let out_bytes = (self.total_points as u64)
            .checked_mul(16)
            .ok_or(Error::Invalid("child output buffer overflow"))?;
        let child_bytes = (self.children.len() as u64) * size_of::<GpuChild>() as u64;
        let max_bind = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if out_bytes > max_bind || child_bytes > max_bind {
            return Err(Error::Invalid(
                "child curves exceed GPU adapter max storage buffer size",
            ));
        }

        let (gx, gy) = dispatch_2d(
            (self.children.len() as u32).div_ceil(64),
            limits.max_compute_workgroups_per_dimension,
        );
        let params = InterpParams {
            child_count: self.children.len() as u32,
            dispatch_x: gx,
            pad0: 0,
            pad1: 0,
        };
        let gp4: Vec<[f32; 4]> = guide_points
            .iter()
            .map(|&[x, y, z]| [x, y, z, 0.0])
            .collect();

        let init = |label: &'static str, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let ubuf = init("interp params", bytemuck::bytes_of(&params), Usage::UNIFORM);
        let goff_buf = init(
            "interp guide offsets",
            bytemuck::cast_slice(&self.guide_offsets),
            Usage::STORAGE,
        );
        let gpts_buf = init(
            "interp guide pts",
            bytemuck::cast_slice(&gp4),
            Usage::STORAGE,
        );
        let lay_buf = init(
            "interp layers",
            bytemuck::cast_slice(&self.layers),
            Usage::STORAGE,
        );
        let ch_buf = init(
            "interp children",
            bytemuck::cast_slice(&self.children),
            Usage::STORAGE,
        );
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("interp out"),
            size: out_bytes.max(16),
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("interp staging"),
            size: out_bytes.max(16),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("interp.wgsl"),
            source: wgpu::ShaderSource::Wgsl(INTERP_WGSL.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eval_children"),
            layout: None,
            module: &module,
            entry_point: Some("eval_children"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bufs = [&ubuf, &goff_buf, &gpts_buf, &lay_buf, &ch_buf, &out_buf];
        let entries: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: bufs[i].as_entire_binding(),
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("interp bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("interp"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eval_children"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        let sub = queue.submit([enc.finish()]);

        let slice = staging.slice(..out_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: Some(Duration::from_secs(60)),
            })
            .map_err(|e| Error::Gpu(e.to_string()))?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
        let mut points = Vec::with_capacity(self.total_points);
        let mut radii = Vec::with_capacity(self.total_points);
        for &[x, y, z, r] in raw {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !r.is_finite() {
                drop(view);
                staging.unmap();
                return Err(Error::Gpu("non-finite GPU interpolated child curve".into()));
            }
            points.push([x, y, z]);
            radii.push(r);
        }
        drop(view);
        staging.unmap();

        Ok(ChildCurves {
            offsets: self.offsets.clone(),
            points,
            radii,
            surface_uv: self.surface_uv.clone(),
            layer_ids: self.layer_ids.clone(),
            part_ids: self.part_ids.clone(),
            random: self.random.clone(),
            root_tris: self.root_tris.clone(),
            root_bary: self.root_bary.clone(),
        })
    }
}


/// Resident GPU evaluator for a [`ChildBinding`]. Compiles the shader and uploads
/// static binding buffers once so animated frames of 100k–1M+ fur/hair curves
/// evaluate in single-digit milliseconds.
pub struct GpuChildEvaluator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    gpts_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    out_bytes: u64,
    gx: u32,
    gy: u32,
    guide_point_count: usize,
    total_points: usize,
    offsets: Vec<u32>,
    surface_uv: Vec<[f32; 2]>,
    layer_ids: Vec<u32>,
    part_ids: Vec<u32>,
    random: Vec<f32>,
    root_tris: Vec<u32>,
    root_bary: Vec<[f32; 2]>,
}

impl GpuChildEvaluator {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        binding: &ChildBinding,
    ) -> Result<Self, Error> {
        if binding.children.is_empty() {
            return Err(Error::Invalid("child binding is empty"));
        }
        let limits = device.limits();
        let out_bytes = (binding.total_points as u64)
            .checked_mul(16)
            .ok_or(Error::Invalid("child output buffer overflow"))?;
        let child_bytes = (binding.children.len() as u64) * size_of::<GpuChild>() as u64;
        let guide_point_count = *binding.guide_offsets.last().unwrap_or(&0) as usize;
        let gpts_bytes = (guide_point_count.max(1) as u64) * 16;
        let max_bind = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if out_bytes > max_bind || child_bytes > max_bind || gpts_bytes > max_bind {
            return Err(Error::Invalid(
                "child curves exceed GPU adapter max storage buffer size",
            ));
        }
        let (gx, gy) = dispatch_2d(
            (binding.children.len() as u32).div_ceil(64),
            limits.max_compute_workgroups_per_dimension,
        );
        let params = InterpParams {
            child_count: binding.children.len() as u32,
            dispatch_x: gx,
            pad0: 0,
            pad1: 0,
        };
        let init = |label: &'static str, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let ubuf = init("interp params", bytemuck::bytes_of(&params), Usage::UNIFORM);
        let goff_buf = init(
            "interp guide offsets",
            bytemuck::cast_slice(&binding.guide_offsets),
            Usage::STORAGE,
        );
        let gpts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("interp guide pts"),
            size: gpts_bytes,
            usage: Usage::STORAGE | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let lay_buf = init(
            "interp layers",
            bytemuck::cast_slice(&binding.layers),
            Usage::STORAGE,
        );
        let ch_buf = init(
            "interp children",
            bytemuck::cast_slice(&binding.children),
            Usage::STORAGE,
        );
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("interp out"),
            size: out_bytes.max(16),
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("interp staging"),
            size: out_bytes.max(16),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("interp.wgsl"),
            source: wgpu::ShaderSource::Wgsl(INTERP_WGSL.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eval_children"),
            layout: None,
            module: &module,
            entry_point: Some("eval_children"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bufs = [&ubuf, &goff_buf, &gpts_buf, &lay_buf, &ch_buf, &out_buf];
        let entries: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: bufs[i].as_entire_binding(),
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("interp bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipe,
            bg,
            gpts_buf,
            out_buf,
            staging,
            out_bytes,
            gx,
            gy,
            guide_point_count,
            total_points: binding.total_points,
            offsets: binding.offsets.clone(),
            surface_uv: binding.surface_uv.clone(),
            layer_ids: binding.layer_ids.clone(),
            part_ids: binding.part_ids.clone(),
            random: binding.random.clone(),
            root_tris: binding.root_tris.clone(),
            root_bary: binding.root_bary.clone(),
        })
    }

    /// Evaluate child curves for a new frame of `guide_points` and read them back.
    pub fn eval(&self, guide_points: &[[f32; 3]]) -> Result<ChildCurves, Error> {
        if guide_points.len() != self.guide_point_count
            || guide_points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("invalid guide_points length or NaN"));
        }
        let gp4: Vec<[f32; 4]> = guide_points
            .iter()
            .map(|&[x, y, z]| [x, y, z, 0.0])
            .collect();
        self.queue
            .write_buffer(&self.gpts_buf, 0, bytemuck::cast_slice(&gp4));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("interp eval"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eval_children"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(self.gx, self.gy, 1);
        }
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.staging, 0, self.out_bytes);
        let sub = self.queue.submit([enc.finish()]);

        let slice = self.staging.slice(..self.out_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: Some(Duration::from_secs(60)),
            })
            .map_err(|e| Error::Gpu(e.to_string()))?;
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let raw: &[[f32; 4]] = bytemuck::cast_slice(&view);
        let mut points = Vec::with_capacity(self.total_points);
        let mut radii = Vec::with_capacity(self.total_points);
        for &[x, y, z, r] in raw {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !r.is_finite() {
                drop(view);
                self.staging.unmap();
                return Err(Error::Gpu("non-finite GPU interpolated child curve".into()));
            }
            points.push([x, y, z]);
            radii.push(r);
        }
        drop(view);
        self.staging.unmap();
        Ok(ChildCurves {
            offsets: self.offsets.clone(),
            points,
            radii,
            surface_uv: self.surface_uv.clone(),
            layer_ids: self.layer_ids.clone(),
            part_ids: self.part_ids.clone(),
            random: self.random.clone(),
            root_tris: self.root_tris.clone(),
            root_bary: self.root_bary.clone(),
        })
    }
}
/// One-shot CPU multi-layer fur & hair child strand generation.
pub fn interpolate_children_cpu(
    groom: &Groom,
    guide_points: &[[f32; 3]],
    skin: &SkinMesh,
    maps: &SurfaceMaps,
    layers: &[FurLayer],
) -> Result<ChildCurves, Error> {
    ChildBinding::build(groom, guide_points, skin, maps, layers)?.eval_cpu(guide_points)
}

/// One-shot GPU multi-layer fur & hair child strand generation.
pub fn interpolate_children_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    groom: &Groom,
    guide_points: &[[f32; 3]],
    skin: &SkinMesh,
    maps: &SurfaceMaps,
    layers: &[FurLayer],
) -> Result<ChildCurves, Error> {
    ChildBinding::build(groom, guide_points, skin, maps, layers)?.eval_gpu(
        device,
        queue,
        guide_points,
    )
}