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

    /// Builds a mesh distance field clamped to `clamp = (min, max)` (plus `margin`).
    /// For large static terrain meshes (e.g. 90 m ground with a 2 m snow domain),
    /// avoids building billions of voxels outside the active simulation domain.
    pub fn build_in_bounds(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        voxel: f32,
        margin: f32,
        shell: f32,
        clamp: Option<([f32; 3], [f32; 3])>,
    ) -> SnowResult<Self> {
        Self::build_inner(
            vertices,
            None,
            triangles,
            voxel,
            margin,
            shell,
            clamp,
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
        let dy = if self.dims[1] > 1 { layer } else { 0 };
        let dz = if self.dims[2] > 1 { nx } else { 0 };
        let base = lo[2] * layer + lo[1] * nx + lo[0];
        let i000 = base;
        let i100 = base + dx;
        let i010 = base + dz;
        let i110 = base + dz + dx;
        let i001 = base + dy;
        let i101 = base + dy + dx;
        let i011 = base + dy + dz;
        let i111 = base + dy + dz + dx;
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
        clamp: Option<([f32; 3], [f32; 3])>,
        threads: usize,
    ) -> SnowResult<Self> {
        validate(vertices, velocities, triangles, voxel, margin, shell)?;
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
        if let Some((cmin, cmax)) = clamp {
            let pad = margin64 + f64::from(BAND_VOXELS) * f64::from(voxel);
            for c in 0..3 {
                bmin[c] = bmin[c].max(f64::from(cmin[c]) - pad);
                bmax[c] = bmax[c].min(f64::from(cmax[c]) + pad);
            }
            if bmin[0] > bmax[0] || bmin[1] > bmax[1] || bmin[2] > bmax[2] {
                return Ok(Self {
                    origin: cmin,
                    voxel,
                    dims: [1, 1, 1],
                    phi: vec![1.0e6],
                    velocity: if velocities.is_some() {
                        vec![[0.0; 3]]
                    } else {
                        Vec::new()
                    },
                });
            }
        }
        let mut origin = [0.0f32; 3];
        for c in 0..3 {
            origin[c] = (bmin[c] - margin64) as f32;
        }
        let mut dims = [0u32; 3];
        for c in 0..3 {
            let span = bmax[c] + margin64 - origin[c] as f64;
            let n = if span <= 0.0 {
                1u32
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

        let open = is_open_mesh(vertices, triangles);
        // When clamped to a simulation domain, cull triangles outside the
        // lattice narrow band so a 90 m terrain mesh only rasterizes local faces.
        let culled_tris: Vec<[u32; 3]>;
        let active_tris: &[[u32; 3]] = if clamp.is_some() {
            let band_m = (BAND_VOXELS + 1.0) * voxel;
            let tlo = [
                origin[0] - band_m,
                origin[1] - band_m,
                origin[2] - band_m,
            ];
            let thi = [
                origin[0] + (dims[0] as f32) * voxel + band_m,
                origin[1] + (dims[1] as f32) * voxel + band_m,
                origin[2] + (dims[2] as f32) * voxel + band_m,
            ];
            culled_tris = triangles
                .iter()
                .copied()
                .filter(|t| {
                    let a = vertices[t[0] as usize];
                    let b = vertices[t[1] as usize];
                    let c = vertices[t[2] as usize];
                    let mx0 = a[0].max(b[0]).max(c[0]);
                    let mn0 = a[0].min(b[0]).min(c[0]);
                    let mx1 = a[1].max(b[1]).max(c[1]);
                    let mn1 = a[1].min(b[1]).min(c[1]);
                    let mx2 = a[2].max(b[2]).max(c[2]);
                    let mn2 = a[2].min(b[2]).min(c[2]);
                    mx0 >= tlo[0]
                        && mn0 <= thi[0]
                        && mx1 >= tlo[1]
                        && mn1 <= thi[1]
                        && mx2 >= tlo[2]
                        && mn2 <= thi[2]
                })
                .collect();
            if culled_tris.is_empty() {
                return Ok(Self {
                    origin,
                    voxel,
                    dims: [1, 1, 1],
                    phi: vec![1.0e6],
                    velocity: if velocities.is_some() {
                        vec![[0.0; 3]]
                    } else {
                        Vec::new()
                    },
                });
            }
            &culled_tris
        } else {
            triangles
        };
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
            let triangles_ref = active_tris;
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
                        );
                    });
                }
            });
        }
        drop(band);

        let votes = if open {
            Vec::new()
        } else {
            compute_votes(&q64, triangles, dims, threads)?
        };
        // A closed plate thinner than a voxel has no sample inside to carry a
        // sign, so it is handled as a sheet.
        let open = open || !votes.iter().any(|v| *v >= 2);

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
                            active_tris,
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
                            active_tris,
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
    let mut raw: Vec<u64> = Vec::with_capacity(triangles.len() * 3);
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a == b {
                continue;
            }
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            raw.push((u64::from(lo) << 32) | u64::from(hi));
        }
    }
    raw.sort_unstable();
    let mut unpaired: Vec<(u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let k = raw[i];
        let mut j = i + 1;
        while j < raw.len() && raw[j] == k {
            j += 1;
        }
        if j - i == 1 {
            unpaired.push(((k >> 32) as u32, k as u32));
        }
        i = j;
    }
    if unpaired.is_empty() {
        return false;
    }
    // Only position-weld vertices on unpaired raw edges (e.g. UV seams).
    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(unpaired.len());
    let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(unpaired.len());
    let mut weld_of = |vi: u32| -> u32 {
        let v = vertices[vi as usize];
        let key = [canon_bits(v[0]), canon_bits(v[1]), canon_bits(v[2])];
        let next = ids.len() as u32;
        *ids.entry(key).or_insert(next)
    };
    for (a, b) in unpaired {
        let wa = weld_of(a);
        let wb = weld_of(b);
        if wa == wb {
            continue;
        }
        let key = if wa < wb { (wa, wb) } else { (wb, wa) };
        *edges.entry(key).or_insert(0) += 1;
    }
    edges.values().any(|&count| count == 1)
}

fn canon_bits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

fn narrow_band_slab(
    base_chunk: &mut [u32],
    band_chunk: &mut [f32],
    q32: &[[f32; 3]],
    triangles: &[[u32; 3]],
    dims: [u32; 3],
    z0: usize,
    z1: usize,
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
        let minx = a[0].min(b[0]).min(c[0]) - BAND_VOXELS;
        let maxx = a[0].max(b[0]).max(c[0]) + BAND_VOXELS;
        let miny = a[1].min(b[1]).min(c[1]) - BAND_VOXELS;
        let maxy = a[1].max(b[1]).max(c[1]) + BAND_VOXELS;
        let minz = a[2].min(b[2]).min(c[2]) - BAND_VOXELS;
        let maxz = a[2].max(b[2]).max(c[2]) + BAND_VOXELS;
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
                    if d2 <= BAND_VOXELS * BAND_VOXELS && d2 < band_chunk[idx] {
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

// ---------------------------------------------------------------------------
// Reusable GPU deforming-collider BVH + narrow-band SDF & contact feedback
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SdfParams {
    dims: [u32; 4],
    origin_vox: [f32; 4],
    meta: [u32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ContactParams {
    counts: [u32; 4],
    timing: [f32; 4],
}

/// One deforming mesh collider's reusable BVH, lattice offsets, and GPU
/// narrow-band midpoint SDF state.
pub(crate) struct DeformingSlot {
    pub collider_index: usize,
    pub cur_offset: u32,
    pub next_offset: u32,
    pub sdf_offset: u32,
    pub sdf_capacity: u32,
    pub sdf_voxel: f32,
    pub shell: f32,
    pub bvh: ba_fluid_gpu::collider::DeformingBvh,
    pub scratch: Vec<f32>,
    pub next_scratch: Vec<f32>,
    pub next_bounds: ([f32; 3], [f32; 3], f32),
    pub params_buf: wgpu::Buffer,
    pub last_cur_frame: Option<u32>,
    pub last_next_frame: Option<u32>,
    pub pending_sdf_voxels: u32,
}

/// Computes the domain-clamped narrow-band SDF box `(origin, dims, total_voxels)`
/// for a swept AABB `[lo, hi]`.
pub(crate) fn clamped_sdf_grid(
    lo: [f32; 3],
    hi: [f32; 3],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    pad: f32,
    voxel: f32,
) -> Option<([f32; 3], [u32; 3], u64)> {
    if !voxel.is_finite() || voxel <= 0.0 {
        return None;
    }
    let mut origin = [0.0f32; 3];
    let mut dims = [0u32; 3];
    let mut total = 1u64;
    for c in 0..3 {
        let a = (lo[c] - pad).max(domain_min[c] - pad);
        let b = (hi[c] + pad).min(domain_max[c] + pad);
        if !a.is_finite() || !b.is_finite() || b <= a {
            return None;
        }
        let n = ((b - a) / voxel).ceil();
        if !n.is_finite() || n < 1.0 || n > u32::MAX as f32 {
            return None;
        }
        let nu = n as u32;
        origin[c] = a;
        dims[c] = nu;
        total = total.checked_mul(u64::from(nu))?;
    }
    Some((origin, dims, total))
}

/// Maximum domain-clamped narrow-band SDF voxel count across all consecutive
/// snapshot intervals of `mesh`.
pub(crate) fn max_deforming_sdf_voxels(
    mesh: &ba_fluid_gpu::collider::DeformingMeshData,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    pad: f32,
    voxel: f32,
) -> u64 {
    if mesh.frames.is_empty() {
        return 0;
    }
    let snap_bounds = |verts: &[[f32; 3]]| {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in verts {
            for c in 0..3 {
                lo[c] = lo[c].min(v[c]);
                hi[c] = hi[c].max(v[c]);
            }
        }
        (lo, hi)
    };
    if mesh.frames.len() == 1 {
        let (lo, hi) = snap_bounds(&mesh.frames[0].vertices);
        return clamped_sdf_grid(lo, hi, domain_min, domain_max, pad, voxel)
            .map_or(0, |(_, _, t)| t);
    }
    let mut best = 0u64;
    let mut prev = snap_bounds(&mesh.frames[0].vertices);
    for snap in &mesh.frames[1..] {
        let cur = snap_bounds(&snap.vertices);
        let lo = [
            prev.0[0].min(cur.0[0]),
            prev.0[1].min(cur.0[1]),
            prev.0[2].min(cur.0[2]),
        ];
        let hi = [
            prev.1[0].max(cur.1[0]),
            prev.1[1].max(cur.1[1]),
            prev.1[2].max(cur.1[2]),
        ];
        if let Some((_, _, t)) = clamped_sdf_grid(lo, hi, domain_min, domain_max, pad, voxel) {
            best = best.max(t);
        }
        prev = cur;
    }
    best
}

pub(crate) struct DeformingSdfGpu {
    kernel: crate::gpu::Kernel,
    pub slots: Vec<DeformingSlot>,
}

impl DeformingSdfGpu {
    pub fn new(ctx: &ba_fluid_gpu::gpu_context::GpuContext, slots: Vec<DeformingSlot>) -> Self {
        use crate::gpu::{Access, Kernel, shader};
        let src = format!(
            "{}\n{}",
            crate::solver::COMMON,
            include_str!("../shaders/deform_sdf.wgsl")
        );
        let module = shader(ctx, "snow deform sdf", &src);
        let kernel = Kernel::new(
            ctx,
            &module,
            "build_narrow_band",
            &[(0, Access::Uniform), (1, Access::Write)],
            None,
        );
        Self { kernel, slots }
    }

    pub fn make_params_buffer(ctx: &ba_fluid_gpu::gpu_context::GpuContext) -> wgpu::Buffer {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow deform sdf params"),
            size: size_of::<SdfParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Refits and uploads `cur_frame` and `next_frame` BVH slots in-place into
    /// `lattice` (zero heap or GPU allocations after construction).
    pub fn prepare(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        config: &crate::SnowConfig,
        lattice: &wgpu::Buffer,
        cur_frame: u32,
        next_frame: u32,
    ) {
        let frame_dt = 1.0 / config.fps;
        let pad = 2.0 * config.cell;
        for slot in &mut self.slots {
            let Some(col) = config.colliders.get(slot.collider_index) else {
                continue;
            };
            if !col.solid.enabled {
                continue;
            }
            let ba_fluid_gpu::collider::ColliderShape::DeformingMesh(mesh) = &col.solid.shape
            else {
                continue;
            };

            if slot.bvh.is_empty() {
                if slot.last_cur_frame.is_none() {
                    slot.bvh.pack_snow_slot(
                        slot.shell,
                        u32::MAX,
                        [0; 3],
                        slot.sdf_voxel,
                        &mut slot.scratch,
                    );
                    ctx.queue.write_buffer(
                        lattice,
                        u64::from(slot.cur_offset) * 4,
                        bytemuck::cast_slice(&slot.scratch),
                    );
                    ctx.queue.write_buffer(
                        lattice,
                        u64::from(slot.next_offset) * 4,
                        bytemuck::cast_slice(&slot.scratch),
                    );
                }
                slot.pending_sdf_voxels = 0;
                slot.last_cur_frame = Some(cur_frame);
                slot.last_next_frame = Some(next_frame);
                continue;
            }
            if slot.last_cur_frame != Some(cur_frame) {
                slot.pending_sdf_voxels = 0;
                let reused = slot.last_next_frame == Some(cur_frame) && !slot.next_scratch.is_empty();
                let (slo, shi, max_disp) = if reused {
                    std::mem::swap(&mut slot.scratch, &mut slot.next_scratch);
                    slot.next_bounds
                } else {
                    slot.bvh.refit_step(mesh, cur_frame, frame_dt);
                    let (a, b) = slot.bvh.swept_bounds();
                    (a, b, slot.bvh.max_displacement())
                };
                let mut use_sdf_off = u32::MAX;
                let mut sdf_dims = [0u32; 3];
                if slot.sdf_offset != u32::MAX
                    && let Some((origin, dims, total)) =
                        clamped_sdf_grid(slo, shi, config.min, config.max, pad, slot.sdf_voxel)
                    && total > 0
                    && total <= u64::from(slot.sdf_capacity)
                {
                    let total_u32 = total as u32;
                    use_sdf_off = slot.sdf_offset;
                    sdf_dims = dims;
                    let params = SdfParams {
                        dims: [dims[0], dims[1], dims[2], slot.cur_offset],
                        origin_vox: [origin[0], origin[1], origin[2], slot.sdf_voxel],
                        meta: [slot.sdf_offset, total_u32, 0, 0],
                        extra: [0.5 * max_disp, 0.0, 0.0, 0.0],
                    };
                    ctx.queue
                        .write_buffer(&slot.params_buf, 0, bytemuck::bytes_of(&params));
                    slot.pending_sdf_voxels = total_u32;
                }
                if reused {
                    slot.scratch[11] = f32::from_bits(use_sdf_off);
                    slot.scratch[12] = f32::from_bits(sdf_dims[0]);
                    slot.scratch[13] = f32::from_bits(sdf_dims[1]);
                    slot.scratch[14] = f32::from_bits(sdf_dims[2]);
                    slot.scratch[15] = slot.sdf_voxel;
                } else {
                    slot.bvh.pack_snow_slot(
                        slot.shell,
                        use_sdf_off,
                        sdf_dims,
                        slot.sdf_voxel,
                        &mut slot.scratch,
                    );
                }
                ctx.queue.write_buffer(
                    lattice,
                    u64::from(slot.cur_offset) * 4,
                    bytemuck::cast_slice(&slot.scratch),
                );
                slot.last_cur_frame = Some(cur_frame);
            }

            if slot.last_next_frame != Some(next_frame) {
                slot.bvh.refit_step(mesh, next_frame, frame_dt);
                let (a, b) = slot.bvh.swept_bounds();
                slot.next_bounds = (a, b, slot.bvh.max_displacement());
                slot.bvh.pack_snow_slot(
                    slot.shell,
                    u32::MAX,
                    [0; 3],
                    slot.sdf_voxel,
                    &mut slot.next_scratch,
                );
                ctx.queue.write_buffer(
                    lattice,
                    u64::from(slot.next_offset) * 4,
                    bytemuck::cast_slice(&slot.next_scratch),
                );
                slot.last_next_frame = Some(next_frame);
            }
        }
    }

    /// Encodes the parallel GPU narrow-band midpoint SDF update for any slot
    /// whose `cur_frame` changed in [`Self::prepare`].
    pub fn encode(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        lattice: &wgpu::Buffer,
    ) {
        for slot in &mut self.slots {
            let total = slot.pending_sdf_voxels;
            if total == 0 {
                continue;
            }
            slot.pending_sdf_voxels = 0;
            let bind = self
                .kernel
                .bind(ctx, &[(0, &slot.params_buf), (1, lattice)]);
            let groups = total.div_ceil(64);
            let gx = groups.min(65_535);
            let gy = groups.div_ceil(65_535);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snow deform narrow-band sdf"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
    }
}

/// Range of tracked vertices owned by one collider in [`ContactFeedbackGpu`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackedRange {
    pub collider_index: usize,
    pub offset: usize,
    pub count: usize,
}

/// Accumulates area-weighted world-space vertex normals from triangles.
fn accumulate_vertex_normals(vertices: &[[f32; 3]], triangles: &[[u32; 3]], out: &mut [[f32; 3]]) {
    out.fill([0.0; 3]);
    for t in triangles {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= vertices.len() || b >= vertices.len() || c >= vertices.len() {
            continue;
        }
        let (va, vb, vc) = (vertices[a], vertices[b], vertices[c]);
        let e1 = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let e2 = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for i in [a, b, c] {
            out[i][0] += n[0];
            out[i][1] += n[1];
            out[i][2] += n[2];
        }
    }
    for n in out.iter_mut() {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        *n = if len > 0.0 && len.is_finite() {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
    }
}

/// Persistent GPU per-vertex snow/wetness/stain accumulation across frames.
pub(crate) struct ContactFeedbackGpu {
    kernel: crate::gpu::Kernel,
    params_buf: wgpu::Buffer,
    verts_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    kin_buf: wgpu::Buffer,
    dummy_wet: wgpu::Buffer,
    verts_scratch: Vec<[f32; 4]>,
    kin_scratch: Vec<[f32; 4]>,
    pos_scratch: Vec<[f32; 3]>,
    prev1_scratch: Vec<[f32; 3]>,
    prev2_scratch: Vec<[f32; 3]>,
    nrm_scratch: Vec<[f32; 3]>,
    total_verts: usize,
    ranges: Vec<TrackedRange>,
}

impl ContactFeedbackGpu {
    pub fn new(
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        config: &crate::SnowConfig,
    ) -> SnowResult<Option<Self>> {
        use crate::gpu::{Access, Kernel, shader, storage};
        use ba_fluid_gpu::collider::ColliderShape;
        let mut ranges = Vec::new();
        let mut total = 0usize;
        for (i, col) in config.colliders.iter().enumerate() {
            if !col.track_contact || !col.solid.enabled {
                continue;
            }
            let count = match &col.solid.shape {
                ColliderShape::DeformingMesh(m) => m.vertex_count(),
                ColliderShape::TriangleMesh(m) => m.vertices.len(),
                _ => 0,
            };
            if count == 0 {
                continue;
            }
            ranges.push(TrackedRange {
                collider_index: i,
                offset: total,
                count,
            });
            total = total.checked_add(count).ok_or_else(|| {
                SnowError::InvalidGeometry("tracked contact vertex count overflow".into())
            })?;
        }
        if total == 0 {
            return Ok(None);
        }
        let _ = u32::try_from(total).map_err(|_| {
            SnowError::InvalidGeometry("tracked contact vertex count exceeds u32".into())
        })?;
        let src = format!(
            "{}\n{}",
            crate::solver::COMMON,
            include_str!("../shaders/contact_feedback.wgsl")
        );
        let module = shader(ctx, "snow contact feedback", &src);
        let kernel = Kernel::new(
            ctx,
            &module,
            "accumulate_contact",
            &[
                (0, Access::Uniform),
                (1, Access::Uniform),
                (2, Access::Read),
                (3, Access::Read),
                (4, Access::Read),
                (5, Access::Read),
                (6, Access::Read),
                (7, Access::Read),
                (8, Access::Read),
                (9, Access::Read),
                (10, Access::Write),
                (11, Access::Read),
            ],
            None,
        );
        let params_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow contact params"),
            size: size_of::<ContactParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let verts_buf = storage(
            ctx,
            "snow contact verts",
            (total as u64) * 16,
            wgpu::BufferUsages::empty(),
        )?;
        let out_bytes = (total as u64) * size_of::<crate::SolidVertexContact>() as u64;
        let out_buf = storage(
            ctx,
            "snow contact feedback",
            out_bytes,
            wgpu::BufferUsages::COPY_SRC,
        )?;
        let kin_buf = storage(
            ctx,
            "snow contact kinematics",
            (total as u64) * 16,
            wgpu::BufferUsages::empty(),
        )?;
        let dummy_wet = storage(
            ctx,
            "snow contact dummy wet",
            16,
            wgpu::BufferUsages::empty(),
        )?;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&out_buf, 0, None);
        enc.clear_buffer(&dummy_wet, 0, None);
        ctx.queue.submit([enc.finish()]);

        Ok(Some(Self {
            kernel,
            params_buf,
            verts_buf,
            out_buf,
            kin_buf,
            dummy_wet,
            verts_scratch: vec![[0.0; 4]; total],
            kin_scratch: vec![[0.0; 4]; total],
            pos_scratch: Vec::new(),
            prev1_scratch: Vec::new(),
            prev2_scratch: Vec::new(),
            nrm_scratch: Vec::new(),
            total_verts: total,
            ranges,
        }))
    }

    pub fn has_collider(&self, collider_index: usize) -> bool {
        self.ranges
            .iter()
            .any(|r| r.collider_index == collider_index)
    }

    /// Uploads world-space vertex positions at `frame` into the reusable GPU buffer.
    pub fn prepare(
        &mut self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        config: &crate::SnowConfig,
        frame: u32,
        has_wet_stain: bool,
    ) {
        use ba_fluid_gpu::collider::ColliderShape;
        let frame_dt = 1.0 / config.fps;
        let inv_dt2 = 1.0 / (frame_dt * frame_dt);
        let t = f64::from(frame);
        let have_history = frame >= 2;
        for r in &self.ranges {
            let col = &config.colliders[r.collider_index];
            let adh = col.adhesion;
            let off = r.offset;
            let count = r.count;
            let dst = &mut self.verts_scratch[off..off + count];
            match &col.solid.shape {
                ColliderShape::DeformingMesh(m) => {
                    m.sample_positions_into(t, &mut self.pos_scratch);
                    for (d, p) in dst.iter_mut().zip(&self.pos_scratch) {
                        *d = [p[0], p[1], p[2], adh];
                    }
                    if have_history {
                        m.sample_positions_into(t - 1.0, &mut self.prev1_scratch);
                        m.sample_positions_into(t - 2.0, &mut self.prev2_scratch);
                    }
                    self.nrm_scratch.clear();
                    self.nrm_scratch.resize(count, [0.0; 3]);
                    accumulate_vertex_normals(
                        &self.pos_scratch,
                        &m.triangles,
                        &mut self.nrm_scratch,
                    );
                }
                ColliderShape::TriangleMesh(m) => {
                    let pose = col.pose(t, frame_dt);
                    self.pos_scratch.clear();
                    for p in &m.vertices {
                        let w = pose.world(glam::Vec3::from(*p));
                        self.pos_scratch.push([w.x, w.y, w.z]);
                    }
                    for (d, p) in dst.iter_mut().zip(&self.pos_scratch) {
                        *d = [p[0], p[1], p[2], adh];
                    }
                    if have_history {
                        let pose1 = col.pose(t - 1.0, frame_dt);
                        let pose2 = col.pose(t - 2.0, frame_dt);
                        self.prev1_scratch.clear();
                        self.prev2_scratch.clear();
                        for p in &m.vertices {
                            let w1 = pose1.world(glam::Vec3::from(*p));
                            let w2 = pose2.world(glam::Vec3::from(*p));
                            self.prev1_scratch.push([w1.x, w1.y, w1.z]);
                            self.prev2_scratch.push([w2.x, w2.y, w2.z]);
                        }
                    }
                    self.nrm_scratch.clear();
                    self.nrm_scratch.resize(count, [0.0; 3]);
                    accumulate_vertex_normals(
                        &self.pos_scratch,
                        &m.triangles,
                        &mut self.nrm_scratch,
                    );
                }
                _ => continue,
            }
            let have_hist = have_history
                && self.prev1_scratch.len() == count
                && self.prev2_scratch.len() == count;
            let kin = &mut self.kin_scratch[off..off + count];
            for i in 0..count {
                let p = self.pos_scratch[i];
                let n = self.nrm_scratch[i];
                let accel = if have_hist {
                    let p1 = self.prev1_scratch[i];
                    let p2 = self.prev2_scratch[i];
                    let ax = p[0] - 2.0 * p1[0] + p2[0];
                    let ay = p[1] - 2.0 * p1[1] + p2[1];
                    let az = p[2] - 2.0 * p1[2] + p2[2];
                    let a = (ax * ax + ay * ay + az * az).sqrt() * inv_dt2;
                    if a.is_finite() { a } else { 0.0 }
                } else {
                    0.0
                };
                kin[i] = [n[0], n[1], n[2], accel];
            }
        }
        ctx.queue
            .write_buffer(&self.verts_buf, 0, bytemuck::cast_slice(&self.verts_scratch));
        ctx.queue
            .write_buffer(&self.kin_buf, 0, bytemuck::cast_slice(&self.kin_scratch));
        let params = ContactParams {
            counts: [self.total_verts as u32, u32::from(has_wet_stain), 0, 0],
            timing: [frame_dt, 1.75, 0.0, 0.0],
        };
        ctx.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        frame_buf: &wgpu::Buffer,
        place: &wgpu::Buffer,
        strain_b: &wgpu::Buffer,
        full_pages: &wgpu::Buffer,
        cells: &wgpu::Buffer,
        materials: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        wet_stain: Option<&wgpu::Buffer>,
    ) {
        let ws = wet_stain.unwrap_or(&self.dummy_wet);
        let bind = self.kernel.bind(
            ctx,
            &[
                (0, frame_buf),
                (1, &self.params_buf),
                (2, place),
                (3, strain_b),
                (4, full_pages),
                (5, cells),
                (6, materials),
                (7, counters),
                (8, ws),
                (9, &self.verts_buf),
                (10, &self.out_buf),
                (11, &self.kin_buf),
            ],
        );
        let groups = (self.total_verts as u32).div_ceil(64);
        let gx = groups.min(65_535);
        let gy = groups.div_ceil(65_535);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow contact feedback"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.kernel.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    pub fn read(
        &self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
        collider_index: usize,
    ) -> SnowResult<Vec<crate::SolidVertexContact>> {
        let Some(r) = self
            .ranges
            .iter()
            .find(|r| r.collider_index == collider_index)
        else {
            return Ok(Vec::new());
        };
        let all =
            ctx.read_buffer_typed::<crate::SolidVertexContact>(&self.out_buf, self.total_verts)?;
        Ok(all[r.offset..r.offset + r.count].to_vec())
    }

    /// Reads every tracked collider's accumulated per-vertex contact feedback
    /// in one GPU readback, preserving the tracked collider order.
    pub fn read_all(
        &self,
        ctx: &ba_fluid_gpu::gpu_context::GpuContext,
    ) -> SnowResult<Vec<crate::SolidContactFrame>> {
        let all =
            ctx.read_buffer_typed::<crate::SolidVertexContact>(&self.out_buf, self.total_verts)?;
        let mut frames = Vec::with_capacity(self.ranges.len());
        for r in &self.ranges {
            frames.push(crate::SolidContactFrame {
                collider_index: r.collider_index as u32,
                vertices: all[r.offset..r.offset + r.count].to_vec(),
            });
        }
        Ok(frames)
    }
}
