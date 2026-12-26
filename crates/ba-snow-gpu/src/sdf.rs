//! Mesh distance fields.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::{SnowError, SnowResult};

const BAND_VOXELS: f32 = 3.0;

#[derive(Debug, Clone)]
pub struct MeshSdf {
    pub origin: [f32; 3],
    pub voxel: f32,
    pub dims: [u32; 3],
    /// Metres, x fastest, sample `i` at `origin + i * voxel`, negative inside.
    pub phi: Vec<f32>,
    /// Empty, or per sample surface velocity.
    pub velocity: Vec<[f32; 3]>,
}

impl MeshSdf {
    /// Margin: metres of lattice kept around the bounds. Shell: half thickness for
    /// surfaces of open meshes (closed meshes ignore it).
    pub fn build(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        voxel: f32,
        margin: f32,
        shell: f32,
    ) -> SnowResult<Self> {
        Self::build_inner(
            vertices,
            None,
            triangles,
            voxel,
            margin,
            shell,
            None,
            thread_count(),
        )
    }

    /// Like [`Self::build`], but restricts the lattice to the overlap with
    /// `bounds` (expanded by `margin`). Triangles outside that box still
    /// participate in the closed-mesh sign test so solid meshes keep their
    /// interior sign without sizing the lattice to the full mesh.
    pub fn build_bounded(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        voxel: f32,
        margin: f32,
        shell: f32,
        bounds: ([f32; 3], [f32; 3]),
    ) -> SnowResult<Self> {
        Self::build_inner(
            vertices,
            None,
            triangles,
            voxel,
            margin,
            shell,
            Some(bounds),
            thread_count(),
        )
    }

    pub fn build_moving(
        vertices: &[[f32; 3]],
        velocities: &[[f32; 3]],
        triangles: &[[u32; 3]],
        voxel: f32,
        margin: f32,
        shell: f32,
    ) -> SnowResult<Self> {
        Self::build_inner(
            vertices,
            Some(velocities),
            triangles,
            voxel,
            margin,
            shell,
            None,
            thread_count(),
        )
    }

    pub fn sample(&self, p: [f32; 3]) -> f32 {
        let mut q = [0.0f64; 3];
        let mut outside2 = 0.0f64;
        for c in 0..3 {
            let max = (self.dims[c] - 1) as f64;
            let raw = (p[c] as f64 - self.origin[c] as f64) / self.voxel as f64;
            let clamped = raw.clamp(0.0, max);
            let d = (raw - clamped) * self.voxel as f64;
            outside2 += d * d;
            q[c] = clamped;
        }
        let mut lo = [0usize; 3];
        let mut t = [0.0f64; 3];
        for c in 0..3 {
            let n = self.dims[c] as usize;
            if n == 1 {
                lo[c] = 0;
                t[c] = 0.0;
            } else {
                let l = (q[c].floor() as usize).min(n - 2);
                lo[c] = l;
                t[c] = q[c] - l as f64;
            }
        }
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        let layer = nx * ny;
        let dx = if self.dims[0] > 1 { 1 } else { 0 };
        let dy = if self.dims[1] > 1 { nx } else { 0 };
        let dz = if self.dims[2] > 1 { layer } else { 0 };
        let base = lo[2] * layer + lo[1] * nx + lo[0];
        let i000 = base;
        let i100 = base + dx;
        let i010 = base + dy;
        let i110 = base + dy + dx;
        let i001 = base + dz;
        let i101 = base + dz + dx;
        let i011 = base + dz + dy;
        let i111 = base + dz + dy + dx;
        let c00 = lerp(self.phi[i000] as f64, self.phi[i100] as f64, t[0]);
        let c10 = lerp(self.phi[i010] as f64, self.phi[i110] as f64, t[0]);
        let c01 = lerp(self.phi[i001] as f64, self.phi[i101] as f64, t[0]);
        let c11 = lerp(self.phi[i011] as f64, self.phi[i111] as f64, t[0]);
        let c0 = lerp(c00, c10, t[1]);
        let c1 = lerp(c01, c11, t[1]);
        let value = lerp(c0, c1, t[2]);
        (value + outside2.sqrt()) as f32
    }

    pub fn normal(&self, p: [f32; 3]) -> [f32; 3] {
        let h = 0.5 * self.voxel;
        let mut n = [0.0f32; 3];
        for c in 0..3 {
            let mut a = p;
            let mut b = p;
            a[c] -= h;
            b[c] += h;
            n[c] = self.sample(b) - self.sample(a);
        }
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 0.0 && len.is_finite() {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        vertices: &[[f32; 3]],
        velocities: Option<&[[f32; 3]]>,
        triangles: &[[u32; 3]],
        voxel: f32,
        margin: f32,
        shell: f32,
        bounds: Option<([f32; 3], [f32; 3])>,
        threads: usize,
    ) -> SnowResult<Self> {
        validate(vertices, velocities, triangles, voxel, margin, shell)?;
        if let Some((lo, hi)) = bounds {
            for c in 0..3 {
                if !lo[c].is_finite() || !hi[c].is_finite() || hi[c] < lo[c] {
                    return Err(SnowError::InvalidConfig(
                        "lattice bounds must be finite with max >= min".into(),
                    ));
                }
            }
        }
        let threads = threads.max(1);

        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for v in vertices {
            for c in 0..3 {
                let x = v[c] as f64;
                bmin[c] = bmin[c].min(x);
                bmax[c] = bmax[c].max(x);
            }
        }
        let margin64 = margin as f64;
        let open_topology = is_open_mesh(vertices, triangles);
        let mut lat_min = [0.0f64; 3];
        let mut lat_max = [0.0f64; 3];
        for c in 0..3 {
            lat_min[c] = bmin[c] - margin64;
            lat_max[c] = bmax[c] + margin64;
        }
        let mut clipped = false;
        if let Some((dom_min, dom_max)) = bounds {
            let mut disjoint = false;
            for c in 0..3 {
                let d_lo = dom_min[c] as f64 - margin64;
                let d_hi = dom_max[c] as f64 + margin64;
                if d_lo > lat_min[c] {
                    lat_min[c] = d_lo;
                    clipped = true;
                }
                if d_hi < lat_max[c] {
                    lat_max[c] = d_hi;
                    clipped = true;
                }
                if lat_min[c] > lat_max[c] {
                    disjoint = true;
                }
            }
            if disjoint {
                let dist = aabb_gap(dom_min, dom_max, bmin, bmax);
                let phi = (dist - if open_topology { shell as f64 } else { 0.0 })
                    .max(voxel as f64) as f32;
                return Ok(constant_box_sdf(
                    dom_min,
                    dom_max,
                    voxel,
                    phi,
                    velocities.is_some(),
                ));
            }
        }

        let mut origin = [0.0f32; 3];
        for c in 0..3 {
            origin[c] = lat_min[c] as f32;
        }
        let mut dims = [0u32; 3];
        for c in 0..3 {
            let span = lat_max[c] - origin[c] as f64;
            let n = if span <= 0.0 {
                if margin > 0.0 { 2u32 } else { 1u32 }
            } else {
                let step = (span / voxel as f64).ceil();
                if !step.is_finite() || step > (u32::MAX as f64 - 1.0) {
                    return Err(SnowError::InvalidConfig(
                        "lattice dimensions overflow".into(),
                    ));
                }
                (step as u32)
                    .checked_add(1)
                    .ok_or_else(|| SnowError::InvalidConfig("lattice dimensions overflow".into()))?
            };
            dims[c] = n;
        }
        let nx = dims[0] as usize;
        let ny = dims[1] as usize;
        let nz = dims[2] as usize;
        let total_u64 = (nx as u64)
            .checked_mul(ny as u64)
            .and_then(|v| v.checked_mul(nz as u64))
            .ok_or_else(|| SnowError::InvalidConfig("lattice size overflow".into()))?;
        let total = usize::try_from(total_u64)
            .map_err(|_| SnowError::InvalidConfig("lattice size overflow".into()))?;
        if total > isize::MAX as usize / std::mem::size_of::<[f32; 3]>() {
            return Err(SnowError::InvalidConfig("lattice size overflow".into()));
        }
        if triangles.len() > u32::MAX as usize {
            return Err(SnowError::InvalidGeometry(
                "too many triangles for index storage".into(),
            ));
        }

        let band_voxels = BAND_VOXELS.max((shell / voxel).ceil() + 1.0);
        let voxel64 = voxel as f64;
        let origin64 = [origin[0] as f64, origin[1] as f64, origin[2] as f64];
        let mut q64 = vec![[0.0f64; 3]; vertices.len()];
        for (dst, v) in q64.iter_mut().zip(vertices) {
            for c in 0..3 {
                dst[c] = (v[c] as f64 - origin64[c]) / voxel64;
            }
        }
        let mut q32 = vec![[0.0f32; 3]; vertices.len()];
        for (dst, src) in q32.iter_mut().zip(&q64) {
            dst[0] = src[0] as f32;
            dst[1] = src[1] as f32;
            dst[2] = src[2] as f32;
        }

        let layer = nx * ny;
        let mut base = vec![u32::MAX; total];
        let mut band = vec![f32::INFINITY; total];
        {
            let layers_per = nz.div_ceil(threads).max(1);
            let chunk_len = layer * layers_per;
            let base_ref = &mut base;
            let band_ref = &mut band;
            let q32_ref = &q32;
            let triangles_ref = triangles;
            std::thread::scope(|scope| {
                for (ci, (base_chunk, band_chunk)) in base_ref
                    .chunks_mut(chunk_len)
                    .zip(band_ref.chunks_mut(chunk_len))
                    .enumerate()
                {
                    let z0 = ci * layers_per;
                    let z1 = z0 + base_chunk.len() / layer;
                    scope.spawn(move || {
                        narrow_band_slab(
                            base_chunk,
                            band_chunk,
                            q32_ref,
                            triangles_ref,
                            dims,
                            z0,
                            z1,
                            band_voxels,
                        );
                    });
                }
            });
        }
        drop(band);

        if let Some((dom_min, dom_max)) = bounds
            && base.iter().all(|&b| b == u32::MAX)
        {
            // No triangle entered the bounded narrow band: the entire domain box lies
            // strictly on one side of the surface (either far outside or deep inside
            // a closed mesh).
            let inside = if open_topology {
                false
            } else {
                let center = [
                    (dom_min[0] as f64 + dom_max[0] as f64) * 0.5,
                    (dom_min[1] as f64 + dom_max[1] as f64) * 0.5,
                    (dom_min[2] as f64 + dom_max[2] as f64) * 0.5,
                ];
                let q_center: Vec<[f64; 3]> = vertices
                    .iter()
                    .map(|v| {
                        [
                            v[0] as f64 - center[0],
                            v[1] as f64 - center[1],
                            v[2] as f64 - center[2],
                        ]
                    })
                    .collect();
                compute_votes(&q_center, triangles, [1, 1, 1], 1)?[0] >= 2
            };
            let dist = band_voxels as f64 * voxel64;
            let phi = if inside {
                -(dist as f32)
            } else {
                (dist - if open_topology { shell as f64 } else { 0.0 }).max(voxel64) as f32
            };
            return Ok(constant_box_sdf(
                dom_min,
                dom_max,
                voxel,
                phi,
                velocities.is_some(),
            ));
        }

        let votes = if open_topology {
            Vec::new()
        } else {
            compute_votes(&q64, triangles, dims, threads)?
        };
        // A closed plate thinner than a voxel has no sample inside to carry a
        // sign, so it is handled as a sheet. When clipped by `bounds`, a thick
        // closed mesh whose interior sits just outside the bounded lattice must
        // stay closed so outside distances do not lose `shell`.
        let thin_mesh = (0..3).any(|c| bmax[c] - bmin[c] < voxel64);
        let open = open_topology || ((!clipped || thin_mesh) && !votes.iter().any(|v| *v >= 2));

        let codec = SeedCodec::new(dims).ok_or_else(|| {
            SnowError::InvalidConfig("lattice too large to pack seed coordinates".into())
        })?;
        let mut dist = vec![INF_DIST; total];
        let mut arg = vec![u64::MAX; total];
        for z in 0..nz {
            let zbase = z * layer;
            for y in 0..ny {
                let row = zbase + y * nx;
                for x in 0..nx {
                    let idx = row + x;
                    if base[idx] != u32::MAX {
                        dist[idx] = 0;
                        arg[idx] = codec.pack(x as u32, y as u32, z as u32);
                    }
                }
            }
        }
        for axis in 0..3 {
            edt_axis(&mut dist, &mut arg, dims, axis, threads);
        }
        drop(dist);
        if arg.contains(&u64::MAX) {
            return Err(SnowError::InvalidGeometry(
                "distance propagation left uncovered samples".into(),
            ));
        }

        let mut phi = vec![0.0f32; total];
        let mut velocity = if velocities.is_some() {
            vec![[0.0f32; 3]; total]
        } else {
            Vec::new()
        };
        let layers_per = nz.div_ceil(threads).max(1);
        let chunk_len = layer * layers_per;
        let cur_ref = &arg;
        let base_ref = &base;
        let votes_ref = &votes;
        let q32_ref = &q32;
        let voxel64 = voxel;
        let shell64 = shell as f64;
        let open_flag = open;
        if let Some(vels) = velocities {
            std::thread::scope(|scope| {
                for (ci, (phi_chunk, vel_chunk)) in phi
                    .chunks_mut(chunk_len)
                    .zip(velocity.chunks_mut(chunk_len))
                    .enumerate()
                {
                    let z0 = ci * layers_per;
                    let z1 = z0 + phi_chunk.len() / layer;
                    scope.spawn(move || {
                        eval_slab(
                            phi_chunk,
                            Some(vel_chunk),
                            cur_ref,
                            base_ref,
                            votes_ref,
                            q32_ref,
                            triangles,
                            vels,
                            dims,
                            z0,
                            z1,
                            voxel64,
                            shell64,
                            open_flag,
                        );
                    });
                }
            });
        } else {
            std::thread::scope(|scope| {
                for (ci, phi_chunk) in phi.chunks_mut(chunk_len).enumerate() {
                    let z0 = ci * layers_per;
                    let z1 = z0 + phi_chunk.len() / layer;
                    scope.spawn(move || {
                        eval_slab(
                            phi_chunk,
                            None,
                            cur_ref,
                            base_ref,
                            votes_ref,
                            q32_ref,
                            triangles,
                            &[],
                            dims,
                            z0,
                            z1,
                            voxel64,
                            shell64,
                            open_flag,
                        );
                    });
                }
            });
        }

        Ok(Self {
            origin,
            voxel,
            dims,
            phi,
            velocity,
        })
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn validate(
    vertices: &[[f32; 3]],
    velocities: Option<&[[f32; 3]]>,
    triangles: &[[u32; 3]],
    voxel: f32,
    margin: f32,
    shell: f32,
) -> SnowResult<()> {
    if vertices.is_empty() {
        return Err(SnowError::InvalidGeometry(
            "mesh needs at least one vertex".into(),
        ));
    }
    if triangles.is_empty() {
        return Err(SnowError::InvalidGeometry(
            "mesh needs at least one triangle".into(),
        ));
    }
    if vertices.len() > u32::MAX as usize {
        return Err(SnowError::InvalidGeometry(
            "too many vertices for index storage".into(),
        ));
    }
    if !voxel.is_finite() || voxel <= 0.0 {
        return Err(SnowError::InvalidConfig(
            "voxel size must be finite and positive".into(),
        ));
    }
    if !margin.is_finite() || margin < 0.0 {
        return Err(SnowError::InvalidConfig(
            "margin must be finite and non-negative".into(),
        ));
    }
    if !shell.is_finite() || shell < 0.0 {
        return Err(SnowError::InvalidConfig(
            "shell must be finite and non-negative".into(),
        ));
    }
    for (i, v) in vertices.iter().enumerate() {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(SnowError::InvalidGeometry(format!(
                "vertex {i} is not finite"
            )));
        }
    }
    if let Some(vels) = velocities {
        if vels.len() != vertices.len() {
            return Err(SnowError::InvalidGeometry(format!(
                "velocity count {} does not match vertex count {}",
                vels.len(),
                vertices.len()
            )));
        }
        for (i, v) in vels.iter().enumerate() {
            if !v.iter().all(|x| x.is_finite()) {
                return Err(SnowError::InvalidGeometry(format!(
                    "velocity {i} is not finite"
                )));
            }
        }
    }
    for (i, t) in triangles.iter().enumerate() {
        for &idx in t {
            if idx as usize >= vertices.len() {
                return Err(SnowError::InvalidGeometry(format!(
                    "triangle {i} references vertex {idx} out of range"
                )));
            }
        }
    }
    Ok(())
}

fn is_open_mesh(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> bool {
    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(vertices.len());
    let mut welded = Vec::with_capacity(vertices.len());
    for v in vertices {
        let key = [canon_bits(v[0]), canon_bits(v[1]), canon_bits(v[2])];
        let next = ids.len() as u32;
        let id = *ids.entry(key).or_insert(next);
        welded.push(id);
    }
    let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(triangles.len() * 3);
    for t in triangles {
        let w = [
            welded[t[0] as usize],
            welded[t[1] as usize],
            welded[t[2] as usize],
        ];
        for (a, b) in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    edges.values().any(|&count| count == 1)
}

fn canon_bits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

fn aabb_gap(a_min: [f32; 3], a_max: [f32; 3], b_min: [f64; 3], b_max: [f64; 3]) -> f64 {
    let mut sum = 0.0f64;
    for c in 0..3 {
        let g = (b_min[c] - a_max[c] as f64).max(a_min[c] as f64 - b_max[c]).max(0.0);
        sum += g * g;
    }
    sum.sqrt()
}

fn constant_box_sdf(
    dom_min: [f32; 3],
    dom_max: [f32; 3],
    voxel: f32,
    phi: f32,
    with_velocity: bool,
) -> MeshSdf {
    let span = (dom_max[0] - dom_min[0])
        .max(dom_max[1] - dom_min[1])
        .max(dom_max[2] - dom_min[2])
        .max(voxel);
    MeshSdf {
        origin: dom_min,
        voxel: span,
        dims: [2, 2, 2],
        phi: vec![phi; 8],
        velocity: if with_velocity {
            vec![[0.0; 3]; 8]
        } else {
            Vec::new()
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn narrow_band_slab(
    base_chunk: &mut [u32],
    band_chunk: &mut [f32],
    q32: &[[f32; 3]],
    triangles: &[[u32; 3]],
    dims: [u32; 3],
    z0: usize,
    z1: usize,
    band_voxels: f32,
) {
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nxi = nx as i64;
    let nyi = ny as i64;
    let nzi = dims[2] as i64;
    let z0i = z0 as i64;
    let z1i = z1 as i64;
    for (tri_idx, t) in triangles.iter().enumerate() {
        let a = q32[t[0] as usize];
        let b = q32[t[1] as usize];
        let c = q32[t[2] as usize];
        let minx = a[0].min(b[0]).min(c[0]) - band_voxels;
        let maxx = a[0].max(b[0]).max(c[0]) + band_voxels;
        let miny = a[1].min(b[1]).min(c[1]) - band_voxels;
        let maxy = a[1].max(b[1]).max(c[1]) + band_voxels;
        let minz = a[2].min(b[2]).min(c[2]) - band_voxels;
        let maxz = a[2].max(b[2]).max(c[2]) + band_voxels;
        let ix0 = (minx.floor() as i64).max(0);
        let ix1 = (maxx.ceil() as i64).min(nxi - 1);
        let iy0 = (miny.floor() as i64).max(0);
        let iy1 = (maxy.ceil() as i64).min(nyi - 1);
        let iz0 = (minz.floor() as i64).max(z0i);
        let iz1 = (maxz.ceil() as i64).min(nzi - 1).min(z1i - 1);
        if ix0 > ix1 || iy0 > iy1 || iz0 > iz1 || iz1 < z0i || iz0 >= z1i {
            continue;
        }
        for iz in iz0..=iz1 {
            let zl = (iz - z0i) as usize;
            let zbase = zl * ny;
            for iy in iy0..=iy1 {
                let row = zbase + iy as usize;
                for ix in ix0..=ix1 {
                    let idx = row * nx + ix as usize;
                    let p = [ix as f32, iy as f32, iz as f32];
                    let d2 = closest_triangle(p, a, b, c).0;
                    if d2 <= band_voxels * band_voxels && d2 < band_chunk[idx] {
                        band_chunk[idx] = d2;
                        base_chunk[idx] = tri_idx as u32;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SeedCodec {
    bx: u32,
    by: u32,
    mask_x: u64,
    mask_y: u64,
    mask_z: u64,
}

impl SeedCodec {
    fn new(dims: [u32; 3]) -> Option<Self> {
        let bx = coord_bits(dims[0]);
        let by = coord_bits(dims[1]);
        let bz = coord_bits(dims[2]);
        if bx + by + bz >= 64 {
            return None;
        }
        let mask = |bits: u32| if bits == 0 { 0 } else { (1u64 << bits) - 1 };
        Some(Self {
            bx,
            by,
            mask_x: mask(bx),
            mask_y: mask(by),
            mask_z: mask(bz),
        })
    }

    #[inline]
    fn pack(self, x: u32, y: u32, z: u32) -> u64 {
        (x as u64) | ((y as u64) << self.bx) | ((z as u64) << (self.bx + self.by))
    }

    #[inline]
    fn decode(self, packed: u64) -> (u32, u32, u32) {
        let x = (packed & self.mask_x) as u32;
        let y = ((packed >> self.bx) & self.mask_y) as u32;
        let z = ((packed >> (self.bx + self.by)) & self.mask_z) as u32;
        (x, y, z)
    }
}

fn coord_bits(n: u32) -> u32 {
    32 - (n - 1).leading_zeros()
}

const INF_DIST: u64 = u64::MAX / 4;

fn edt_axis(dist: &mut [u64], arg: &mut [u64], dims: [u32; 3], axis: usize, threads: usize) {
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nz = dims[2] as usize;
    let layer = nx * ny;
    let (n, stride, lines) = match axis {
        0 => (nx, 1usize, ny * nz),
        1 => (ny, nx, nz * nx),
        _ => (nz, layer, nx * ny),
    };
    let lines_per = lines.div_ceil(threads.max(1)).max(1);
    let dist_ptr = dist.as_mut_ptr() as usize;
    let arg_ptr = arg.as_mut_ptr() as usize;
    std::thread::scope(|scope| {
        for chunk in 0..lines.div_ceil(lines_per) {
            let l0 = chunk * lines_per;
            let l1 = (l0 + lines_per).min(lines);
            scope.spawn(move || {
                let dist_ptr = dist_ptr as *mut u64;
                let arg_ptr = arg_ptr as *mut u64;
                let mut f = vec![0u64; n];
                let mut fa = vec![0u64; n];
                let mut d = vec![0u64; n];
                let mut da = vec![0u64; n];
                let mut v = vec![0usize; n];
                let mut zv = vec![0.0f64; n + 1];
                for line in l0..l1 {
                    let offset = match axis {
                        0 => line * nx,
                        1 => (line / nx) * layer + line % nx,
                        _ => line,
                    };
                    for q in 0..n {
                        // SAFETY: each line is owned by exactly one worker and
                        // its samples are at offset + q * stride.
                        unsafe {
                            let idx = offset + q * stride;
                            f[q] = *dist_ptr.add(idx);
                            fa[q] = *arg_ptr.add(idx);
                        }
                    }
                    edt_line(&f, &fa, &mut d, &mut da, &mut v, &mut zv);
                    for q in 0..n {
                        // SAFETY: same disjoint line as above.
                        unsafe {
                            let idx = offset + q * stride;
                            *dist_ptr.add(idx) = d[q];
                            *arg_ptr.add(idx) = da[q];
                        }
                    }
                }
            });
        }
    });
}

fn edt_line(f: &[u64], fa: &[u64], d: &mut [u64], da: &mut [u64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut have = false;
    let mut k = 0usize;
    for (q, &fq) in f.iter().enumerate() {
        if fq >= INF_DIST {
            continue;
        }
        if !have {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            have = true;
            continue;
        }
        let fq_term = fq as f64 + (q * q) as f64;
        loop {
            let vk = v[k];
            let s = (fq_term - (f[vk] as f64 + (vk * vk) as f64)) / (2.0 * (q as f64 - vk as f64));
            if s <= z[k] {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                break;
            }
        }
    }
    if !have {
        d.fill(INF_DIST);
        da.fill(u64::MAX);
        return;
    }
    z[k + 1] = f64::INFINITY;
    let mut kk = 0usize;
    for q in 0..n {
        while z[kk + 1] < q as f64 {
            kk += 1;
        }
        let vk = v[kk];
        let diff = q as i64 - vk as i64;
        d[q] = f[vk] + (diff * diff) as u64;
        da[q] = fa[vk];
    }
}

fn compute_votes(
    q64: &[[f64; 3]],
    triangles: &[[u32; 3]],
    dims: [u32; 3],
    threads: usize,
) -> SnowResult<Vec<u8>> {
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nz = dims[2] as usize;
    let total = nx * ny * nz;
    let votes: Vec<AtomicU8> = (0..total).map(|_| AtomicU8::new(0)).collect();
    let mut diff = vec![0i32; total];
    for axis in 0..3 {
        let (u_idx, v_idx, ax_idx, nu, nv, l, v_major) = match axis {
            0 => (1usize, 2usize, 0usize, ny, nz, nx, true),
            1 => (2usize, 0usize, 1usize, nz, nx, ny, false),
            _ => (0usize, 1usize, 2usize, nx, ny, nz, true),
        };
        let rows = nu * nv;
        let rows_per = rows.div_ceil(threads).max(1);
        let chunk_len = rows_per * l;
        let diffs = &mut diff;
        let votes_ref = &votes;
        std::thread::scope(|scope| {
            for (ci, chunk) in diffs.chunks_mut(chunk_len).enumerate() {
                let r0 = ci * rows_per;
                let r1 = r0 + chunk.len() / l;
                scope.spawn(move || {
                    let r0i = r0 as i64;
                    let r1i = r1 as i64;
                    let nui = nu as i64;
                    let nvi = nv as i64;
                    let li = l as i64;
                    for t in triangles {
                        let a = q64[t[0] as usize];
                        let b = q64[t[1] as usize];
                        let c = q64[t[2] as usize];
                        let pa0 = (a[u_idx], a[v_idx]);
                        let pb0 = (b[u_idx], b[v_idx]);
                        let pc0 = (c[u_idx], c[v_idx]);
                        let area =
                            (pb0.0 - pa0.0) * (pc0.1 - pa0.1) - (pb0.1 - pa0.1) * (pc0.0 - pa0.0);
                        if area == 0.0 {
                            continue;
                        }
                        let (pa, pb, pc, wa_ax, wb_ax, wc_ax, sign, area_abs) = if area > 0.0 {
                            (pa0, pb0, pc0, a[ax_idx], b[ax_idx], c[ax_idx], 1i32, area)
                        } else {
                            (pa0, pc0, pb0, a[ax_idx], c[ax_idx], b[ax_idx], -1i32, -area)
                        };
                        let umin = pa.0.min(pb.0).min(pc.0).floor() as i64;
                        let umax = pa.0.max(pb.0).max(pc.0).ceil() as i64;
                        let vmin = pa.1.min(pb.1).min(pc.1).floor() as i64;
                        let vmax = pa.1.max(pb.1).max(pc.1).ceil() as i64;
                        let umin = umin.max(0);
                        let umax = umax.min(nui - 1);
                        let vmin = vmin.max(0);
                        let vmax = vmax.min(nvi - 1);
                        if umin > umax || vmin > vmax {
                            continue;
                        }
                        let (r_min, r_max) = if v_major {
                            (vmin * nui + umin, vmax * nui + umax)
                        } else {
                            (umin * nvi + vmin, umax * nvi + vmax)
                        };
                        if r_max < r0i || r_min >= r1i {
                            continue;
                        }
                        let mut emit = |pu: f64, pv: f64, row: i64| {
                            if let Some(t_hit) =
                                projection_hit(pa, pb, pc, wa_ax, wb_ax, wc_ax, pu, pv, area_abs)
                            {
                                let kf = t_hit.ceil();
                                if kf > 0.0 {
                                    let k = if kf >= li as f64 { l } else { kf as usize };
                                    let off = (row - r0i) as usize * l;
                                    chunk[off] += sign;
                                    if k < l {
                                        chunk[off + k] -= sign;
                                    }
                                }
                            }
                        };
                        if v_major {
                            let vv0 = vmin.max(r0i.div_euclid(nui));
                            let vv1 = vmax.min((r1i - 1).div_euclid(nui));
                            for v in vv0..=vv1 {
                                let rbase = v * nui;
                                let u_lo = umin.max(r0i - rbase).max(0);
                                let u_hi = umax.min(r1i - 1 - rbase).min(nui - 1);
                                if u_lo > u_hi {
                                    continue;
                                }
                                for u in u_lo..=u_hi {
                                    emit(u as f64, v as f64, rbase + u);
                                }
                            }
                        } else {
                            let uu0 = umin.max(r0i.div_euclid(nvi));
                            let uu1 = umax.min((r1i - 1).div_euclid(nvi));
                            for u in uu0..=uu1 {
                                let rbase = u * nvi;
                                let v_lo = vmin.max(r0i - rbase).max(0);
                                let v_hi = vmax.min(r1i - 1 - rbase).min(nvi - 1);
                                if v_lo > v_hi {
                                    continue;
                                }
                                for v in v_lo..=v_hi {
                                    emit(u as f64, v as f64, rbase + v);
                                }
                            }
                        }
                    }
                    for r in r0..r1 {
                        let off = (r - r0) * l;
                        let mut acc = 0i32;
                        match axis {
                            0 => {
                                let sbase = r * nx;
                                for i in 0..l {
                                    acc += chunk[off + i];
                                    chunk[off + i] = 0;
                                    if acc != 0 {
                                        votes_ref[sbase + i].fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            1 => {
                                let z = r / nx;
                                let x = r % nx;
                                let sbase = z * ny * nx + x;
                                for i in 0..l {
                                    acc += chunk[off + i];
                                    chunk[off + i] = 0;
                                    if acc != 0 {
                                        votes_ref[sbase + i * nx].fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            _ => {
                                for i in 0..l {
                                    acc += chunk[off + i];
                                    chunk[off + i] = 0;
                                    if acc != 0 {
                                        votes_ref[i * ny * nx + r].fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
    }
    Ok(votes.into_iter().map(|v| v.into_inner()).collect())
}

#[inline]
fn owns_edge(a: (f64, f64), b: (f64, f64)) -> bool {
    let du = b.0 - a.0;
    let dv = b.1 - a.1;
    dv > 0.0 || (dv == 0.0 && du < 0.0)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn projection_hit(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    wa: f64,
    wb: f64,
    wc: f64,
    pu: f64,
    pv: f64,
    area: f64,
) -> Option<f64> {
    let e_ab = (b.0 - a.0) * (pv - a.1) - (b.1 - a.1) * (pu - a.0);
    if e_ab < 0.0 || (e_ab == 0.0 && !owns_edge(a, b)) {
        return None;
    }
    let e_bc = (c.0 - b.0) * (pv - b.1) - (c.1 - b.1) * (pu - b.0);
    if e_bc < 0.0 || (e_bc == 0.0 && !owns_edge(b, c)) {
        return None;
    }
    let e_ca = (a.0 - c.0) * (pv - c.1) - (a.1 - c.1) * (pu - c.0);
    if e_ca < 0.0 || (e_ca == 0.0 && !owns_edge(c, a)) {
        return None;
    }
    Some((e_bc * wa + e_ca * wb + e_ab * wc) / area)
}

#[allow(clippy::too_many_arguments)]
fn eval_slab(
    phi_chunk: &mut [f32],
    mut vel_chunk: Option<&mut [[f32; 3]]>,
    cur: &[u64],
    base: &[u32],
    votes: &[u8],
    q32: &[[f32; 3]],
    triangles: &[[u32; 3]],
    vels: &[[f32; 3]],
    dims: [u32; 3],
    z0: usize,
    z1: usize,
    voxel: f32,
    shell: f64,
    open: bool,
) {
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let ny_nx = ny * nx;
    let layer = nx * ny;
    let codec = SeedCodec::new(dims).expect("validated seed codec");
    for z in z0..z1 {
        let zg = z as u64;
        let zbase_g = z * layer;
        let zbase_l = (z - z0) * layer;
        for y in 0..ny {
            let row_g = zbase_g + y * nx;
            let row_l = zbase_l + y * nx;
            for x in 0..nx {
                let idx = row_g + x;
                let packed = cur[idx];
                let (sx, sy, sz) = codec.decode(packed);
                let p = [x as f32, y as f32, zg as f32];
                let mut best_d2 = f32::INFINITY;
                let mut best_w = [0.0f32; 3];
                let mut best_t = [0u32; 3];
                for oz in -1..=1 {
                    let cz = sz as i64 + oz;
                    if cz < 0 || cz >= dims[2] as i64 {
                        continue;
                    }
                    for oy in -1..=1 {
                        let cy = sy as i64 + oy;
                        if cy < 0 || cy >= dims[1] as i64 {
                            continue;
                        }
                        for ox in -1..=1 {
                            let cx = sx as i64 + ox;
                            if cx < 0 || cx >= dims[0] as i64 {
                                continue;
                            }
                            let seed_idx = (cz as usize) * ny_nx + (cy as usize) * nx + cx as usize;
                            let tri_idx = base[seed_idx];
                            if tri_idx == u32::MAX {
                                continue;
                            }
                            let t = triangles[tri_idx as usize];
                            let a = q32[t[0] as usize];
                            let b = q32[t[1] as usize];
                            let c = q32[t[2] as usize];
                            let (d2, w) = closest_triangle(p, a, b, c);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_w = w;
                                best_t = t;
                            }
                        }
                    }
                }
                let dist = best_d2.sqrt() as f64 * voxel as f64;
                let phi_val = if open {
                    dist - shell
                } else {
                    let inside = votes[idx] >= 2;
                    if inside { -dist } else { dist }
                };
                let local = row_l + x;
                phi_chunk[local] = phi_val as f32;
                if let Some(vel_slice) = vel_chunk.as_deref_mut() {
                    let va = vels[best_t[0] as usize];
                    let vb = vels[best_t[1] as usize];
                    let vc = vels[best_t[2] as usize];
                    vel_slice[local] = [
                        best_w[0] * va[0] + best_w[1] * vb[0] + best_w[2] * vc[0],
                        best_w[0] * va[1] + best_w[1] * vb[1] + best_w[2] * vc[1],
                        best_w[0] * va[2] + best_w[1] * vb[2] + best_w[2] * vc[2],
                    ];
                }
            }
        }
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn closest_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dist2(p, a), [1.0, 0.0, 0.0]);
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dist2(p, b), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let den = d1 - d3;
        let v = if den == 0.0 { 0.0 } else { d1 / den };
        let w = [1.0 - v, v, 0.0];
        return (point_weights_dist2(p, a, b, c, w), w);
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dist2(p, c), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let den = d2 - d6;
        let w = if den == 0.0 { 0.0 } else { d2 / den };
        let weights = [1.0 - w, 0.0, w];
        return (point_weights_dist2(p, a, b, c, weights), weights);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let den = (d4 - d3) + (d5 - d6);
        let w = if den == 0.0 { 0.0 } else { (d4 - d3) / den };
        let weights = [0.0, 1.0 - w, w];
        return (point_weights_dist2(p, a, b, c, weights), weights);
    }
    let sum = va + vb + vc;
    if sum == 0.0 || !sum.is_finite() {
        let da = dist2(p, a);
        let db = dist2(p, b);
        let dc = dist2(p, c);
        if da <= db && da <= dc {
            return (da, [1.0, 0.0, 0.0]);
        }
        if db <= dc {
            return (db, [0.0, 1.0, 0.0]);
        }
        return (dc, [0.0, 0.0, 1.0]);
    }
    let v = vb / sum;
    let w = vc / sum;
    let weights = [1.0 - v - w, v, w];
    (point_weights_dist2(p, a, b, c, weights), weights)
}

#[inline]
fn point_weights_dist2(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3], w: [f32; 3]) -> f32 {
    let x = w[0] * a[0] + w[1] * b[0] + w[2] * c[0];
    let y = w[0] * a[1] + w[1] * b[1] + w[2] * c[1];
    let z = w[0] * a[2] + w[1] * b[2] + w[2] * c[2];
    let dx = p[0] - x;
    let dy = p[1] - y;
    let dz = p[2] - z;
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(min: [f32; 3], max: [f32; 3]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v = vec![
            [min[0], min[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], max[1], min[2]],
            [min[0], max[1], min[2]],
            [min[0], min[1], max[2]],
            [max[0], min[1], max[2]],
            [max[0], max[1], max[2]],
            [min[0], max[1], max[2]],
        ];
        let t = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (v, t)
    }

    fn icosphere(subdiv: usize, radius: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let phi = (1.0 + 5.0f32.sqrt()) / 2.0;
        let mut verts = vec![
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ];
        for v in &mut verts {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v[0] /= l;
            v[1] /= l;
            v[2] /= l;
        }
        let mut tris = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdiv {
            let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next = Vec::with_capacity(tris.len() * 4);
            for t in &tris {
                let mut mid = |a: u32, b: u32, verts: &mut Vec<[f32; 3]>| -> u32 {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if let Some(&i) = cache.get(&key) {
                        return i;
                    }
                    let va = verts[a as usize];
                    let vb = verts[b as usize];
                    let mut m = [
                        (va[0] + vb[0]) * 0.5,
                        (va[1] + vb[1]) * 0.5,
                        (va[2] + vb[2]) * 0.5,
                    ];
                    let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
                    m[0] /= l;
                    m[1] /= l;
                    m[2] /= l;
                    verts.push(m);
                    let id = (verts.len() - 1) as u32;
                    cache.insert(key, id);
                    id
                };
                let a = mid(t[0], t[1], &mut verts);
                let b = mid(t[1], t[2], &mut verts);
                let c = mid(t[2], t[0], &mut verts);
                next.push([t[0], a, c]);
                next.push([t[1], b, a]);
                next.push([t[2], c, b]);
                next.push([a, b, c]);
            }
            tris = next;
        }
        for v in &mut verts {
            v[0] *= radius;
            v[1] *= radius;
            v[2] *= radius;
        }
        (verts, tris)
    }

    fn analytic_box(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
        let c = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let h = [
            (max[0] - min[0]) * 0.5,
            (max[1] - min[1]) * 0.5,
            (max[2] - min[2]) * 0.5,
        ];
        let q = [
            (p[0] - c[0]).abs() - h[0],
            (p[1] - c[1]).abs() - h[1],
            (p[2] - c[2]).abs() - h[2],
        ];
        let out = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
        let outside = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt();
        outside + q[0].max(q[1]).max(q[2]).min(0.0)
    }

    #[test]
    fn box_sdf() {
        let (v, t) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let sdf = MeshSdf::build(&v, &t, 0.125, 0.25, 0.0).unwrap();
        assert_eq!(sdf.velocity.len(), 0);
        assert!(sdf.sample([0.0, 0.0, 0.0]) < -0.9);
        assert!(sdf.sample([2.5, 0.0, 0.0]) > 1.3);
        for z in 0..sdf.dims[2] {
            for y in 0..sdf.dims[1] {
                for x in 0..sdf.dims[0] {
                    let p = [
                        sdf.origin[0] + x as f32 * sdf.voxel,
                        sdf.origin[1] + y as f32 * sdf.voxel,
                        sdf.origin[2] + z as f32 * sdf.voxel,
                    ];
                    let exact = analytic_box(p, [-1.0; 3], [1.0; 3]);
                    let got = sdf.sample(p);
                    assert!(
                        (got - exact).abs() < 0.75 * sdf.voxel,
                        "p={p:?} got={got} exact={exact}"
                    );
                }
            }
        }
        let n = sdf.normal([1.0, 0.0, 0.0]);
        assert!(n[0] > 0.9 && n[1].abs() < 0.2 && n[2].abs() < 0.2);
    }

    #[test]
    fn sphere_icosphere_accuracy() {
        let (v, t) = icosphere(3, 1.0);
        let sdf = MeshSdf::build(&v, &t, 0.04, 0.16, 0.0).unwrap();
        let mut max_err = 0.0f32;
        let mut max_p = [0.0f32; 4];
        for z in 0..sdf.dims[2] {
            for y in 0..sdf.dims[1] {
                for x in 0..sdf.dims[0] {
                    let p = [
                        sdf.origin[0] + x as f32 * sdf.voxel,
                        sdf.origin[1] + y as f32 * sdf.voxel,
                        sdf.origin[2] + z as f32 * sdf.voxel,
                    ];
                    let exact = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0;
                    let got = sdf.sample(p);
                    let e = (got - exact).abs();
                    if e > max_err {
                        max_err = e;
                        max_p = [p[0], p[1], p[2], exact];
                    }
                }
            }
        }
        assert!(
            max_err < 0.3 * sdf.voxel,
            "max_err={max_err} at {max_p:?} voxel={}",
            sdf.voxel
        );
    }

    #[test]
    fn overlapping_boxes_union() {
        let (v1, t1) = box_mesh([-1.0, -1.0, -1.0], [0.5, 0.5, 0.5]);
        let (v2, t2) = box_mesh([-0.5, -0.5, -0.5], [1.0, 1.0, 1.0]);
        let mut v = v1;
        let off = v.len() as u32;
        v.extend(v2);
        let mut t = t1;
        t.extend(
            t2.into_iter()
                .map(|tri| [tri[0] + off, tri[1] + off, tri[2] + off]),
        );
        let sdf = MeshSdf::build(&v, &t, 0.1, 0.2, 0.0).unwrap();
        assert!(sdf.sample([-1.4, 0.0, 0.0]) > 0.0);
        assert!(sdf.sample([-0.75, 0.0, 0.0]) < 0.0);
        assert!(sdf.sample([0.75, 0.0, 0.0]) < 0.0);
        assert!(sdf.sample([1.4, 0.0, 0.0]) > 0.0);
        assert!(sdf.sample([0.0, 0.0, 0.0]) < 0.0);
    }

    #[test]
    fn thin_plate_is_closed() {
        let (v, t) = box_mesh([-1.0, -1.0, 0.0], [1.0, 1.0, 0.003]);
        let sdf = MeshSdf::build(&v, &t, 0.005, 0.0035, 0.0).unwrap();
        let inside = sdf.sample([0.0, 0.0, 0.0015]);
        let above = sdf.sample([0.0, 0.0, 0.0115]);
        assert!(inside < 0.0, "inside={inside}");
        assert!(above > 0.0, "above={above}");
    }

    #[test]
    fn open_quad_with_shell() {
        let v = vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        let t = vec![[0, 1, 2], [0, 2, 3]];
        let shell = 0.02;
        let sdf = MeshSdf::build(&v, &t, 0.05, 0.1, shell).unwrap();
        let center = sdf.sample([0.0, 0.0, 0.0]);
        assert!((center + shell).abs() < 1e-3, "center={center}");
        let above = sdf.sample([0.0, 0.0, 0.1]);
        assert!((above - (0.1 - shell)).abs() < 0.02, "above={above}");
    }

    #[test]
    fn moving_velocities() {
        let (v, t) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let vel = vec![[1.0, -2.0, 0.5]; v.len()];
        let sdf = MeshSdf::build_moving(&v, &vel, &t, 0.2, 0.2, 0.0).unwrap();
        assert_eq!(sdf.velocity.len(), sdf.phi.len());
        for x in &sdf.velocity {
            assert!((x[0] - 1.0).abs() < 1e-5);
            assert!((x[1] + 2.0).abs() < 1e-5);
            assert!((x[2] - 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn sample_outside_lattice() {
        let (v, t) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let sdf = MeshSdf::build(&v, &t, 0.25, 0.25, 0.0).unwrap();
        let max = [
            sdf.origin[0] + (sdf.dims[0] - 1) as f32 * sdf.voxel,
            sdf.origin[1] + (sdf.dims[1] - 1) as f32 * sdf.voxel,
            sdf.origin[2] + (sdf.dims[2] - 1) as f32 * sdf.voxel,
        ];
        let p = [max[0] + 2.0, max[1], max[2]];
        let border = sdf.sample(max);
        let got = sdf.sample(p);
        assert!(
            (got - (border + 2.0)).abs() < 1e-3,
            "got={got} border={border}"
        );
    }

    #[test]
    fn deterministic_thread_counts() {
        let (v, t) = icosphere(2, 1.0);
        let a = MeshSdf::build_inner(&v, None, &t, 0.1, 0.2, 0.0, None, 1).unwrap();
        for threads in [2, 3, 8, 16] {
            let b = MeshSdf::build_inner(&v, None, &t, 0.1, 0.2, 0.0, None, threads).unwrap();
            assert_eq!(a.origin, b.origin);
            assert_eq!(a.dims, b.dims);
            assert_eq!(a.phi, b.phi);
            assert_eq!(a.velocity, b.velocity);
        }
    }

    #[test]
    fn bounded_sdf_clips_large_closed_mesh_and_keeps_sign() {
        // Huge closed slab (100 x 100 x 10 m) queried inside a small 4 x 4 x 2 m domain
        // that straddles the top face at z = 0.0.
        let (v, t) = box_mesh([-50.0, -50.0, -10.0], [50.0, 50.0, 0.0]);
        let dom = ([-2.0, -2.0, -1.0], [2.0, 2.0, 1.0]);
        let sdf = MeshSdf::build_bounded(&v, &t, 0.1, 0.3, 0.05, dom).unwrap();
        // Sized to the domain + margin (~4.6 x 4.6 x 2.6 m), not the 100 m mesh.
        assert!(sdf.phi.len() < 100_000, "lattice too large: {}", sdf.phi.len());
        assert!((sdf.sample([0.0, 0.0, 0.5]) - 0.5).abs() < 0.05);
        assert!((sdf.sample([0.0, 0.0, 0.0])).abs() < 0.05);
        assert!((sdf.sample([0.0, 0.0, -0.5]) + 0.5).abs() < 0.05);
    }

    #[test]
    fn bounded_sdf_handles_disjoint_and_enclosing_meshes() {
        // Disjoint: mesh far away from domain -> compact 2x2x2 positive lattice.
        let (v, t) = box_mesh([100.0, 100.0, 0.0], [105.0, 105.0, 2.0]);
        let dom = ([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        let far = MeshSdf::build_bounded(&v, &t, 0.1, 0.3, 0.05, dom).unwrap();
        assert_eq!(far.dims, [2, 2, 2]);
        assert!(far.sample([1.0, 1.0, 1.0]) > 10.0);

        // Enclosing closed mesh with no triangles inside the domain -> compact 2x2x2 negative lattice.
        let (big_v, big_t) = box_mesh([-50.0, -50.0, -50.0], [50.0, 50.0, 50.0]);
        let inside = MeshSdf::build_bounded(&big_v, &big_t, 0.1, 0.3, 0.05, dom).unwrap();
        assert_eq!(inside.dims, [2, 2, 2]);
        assert!(inside.sample([1.0, 1.0, 1.0]) < 0.0);
    }

    #[test]
    fn bounded_sdf_flat_grazing_and_near_closed_edge_cases() {
        // 1. Flat open quad with margin = 0 inside bounds must NOT be treated as disjoint.
        let quad_v = vec![
            [-10.0, -10.0, 0.0],
            [10.0, -10.0, 0.0],
            [10.0, 10.0, 0.0],
            [-10.0, 10.0, 0.0],
        ];
        let quad_t = vec![[0, 1, 2], [0, 2, 3]];
        let flat = MeshSdf::build_bounded(
            &quad_v,
            &quad_t,
            0.1,
            0.0,
            0.02,
            ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        )
        .unwrap();
        assert!((flat.sample([0.0, 0.0, 0.0]) + 0.02).abs() < 1e-3);

        // 2. Mesh whose padded AABB grazes dom_max + margin at a single X coordinate keeps dims >= 2.
        let (graze_v, graze_t) = box_mesh([1.6, -1.0, -1.0], [2.6, 1.0, 1.0]);
        let graze = MeshSdf::build_bounded(
            &graze_v,
            &graze_t,
            0.1,
            0.3,
            0.05,
            ([0.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        )
        .unwrap();
        assert!(graze.dims[0] >= 2 && graze.dims[1] >= 2 && graze.dims[2] >= 2);
        assert!(graze.sample([0.5, 0.0, 0.0]) > 0.0);

        // 3. Thick closed box sitting just below lat_min.z (seeding narrow band, zero interior voxels)
        //    stays closed so outside distance is exact +dist (not dist - shell).
        let (slab_v, slab_t) = box_mesh([-20.0, -20.0, -5.0], [20.0, 20.0, -0.35]);
        let closed_near = MeshSdf::build_bounded(
            &slab_v,
            &slab_t,
            0.1,
            0.3,
            0.25,
            ([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0]),
        )
        .unwrap();
        // Distance from z = 0.0 to top face at z = -0.35 is 0.35 (NOT 0.35 - 0.25 = 0.10).
        let d = closed_near.sample([0.0, 0.0, 0.0]);
        assert!((d - 0.35).abs() < 0.05, "expected closed dist ~0.35, got {d}");
    }

    #[test]
    fn rejects_bad_input() {
        let (v, t) = box_mesh([-1.0; 3], [1.0; 3]);
        assert!(MeshSdf::build(&v, &t, 0.0, 0.1, 0.0).is_err());
        assert!(MeshSdf::build(&[], &t, 0.1, 0.1, 0.0).is_err());
        assert!(MeshSdf::build(&v, &[], 0.1, 0.1, 0.0).is_err());
        assert!(MeshSdf::build(&v, &[[0, 1, 99]], 0.1, 0.1, 0.0).is_err());
        let mut bad = v;
        bad[0][0] = f32::NAN;
        assert!(MeshSdf::build(&bad, &t, 0.1, 0.1, 0.0).is_err());
    }
}
