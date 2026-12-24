//! Volume, Fog Grid, and SDF Grid Geometry Nodes matching Blender 5.3.
//!
//! Uses flat contiguous voxel arrays with `rayon` slice parallelism and a
//! zero-HashMap dual-contouring / Surface Nets mesher that emits watertight,
//! outward-oriented quad meshes matching OpenVDB's `volumeToMesh` bounds and
//! isosurface thresholds.

use super::mesh_nodes::{Attr, Data, Domain, Geo, Storage, SurfaceTree};
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;

/// A 3D scalar voxel grid (either fog/density or signed distance field).
///
/// Voxel `(x, y, z)` in `0..dims[0], 0..dims[1], 0..dims[2]` corresponds to
/// integer index-space coordinate `(origin_ijk[0] + x, origin_ijk[1] + y, origin_ijk[2] + z)`
/// and world-space position `transform * Vec3(ix, iy, iz)`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FloatGrid {
    pub dims: [usize; 3],
    pub origin_ijk: [i32; 3],
    pub transform: Mat4,
    pub background: f32,
    pub is_sdf: bool,
    pub values: Vec<f32>,
    pub active: Vec<bool>,
}

impl FloatGrid {
    pub(super) fn empty(voxel_size: f32, background: f32, is_sdf: bool) -> Self {
        let vs = if voxel_size.is_finite() && voxel_size > 0.0 {
            voxel_size
        } else {
            1.0
        };
        Self {
            dims: [0, 0, 0],
            origin_ijk: [0, 0, 0],
            transform: Mat4::from_scale(Vec3::splat(vs)),
            background,
            is_sdf,
            values: Vec::new(),
            active: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.dims[0] == 0 || self.dims[1] == 0 || self.dims[2] == 0
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub(super) fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    #[inline]
    pub(super) fn get_ijk(&self, ix: i32, iy: i32, iz: i32) -> f32 {
        let x = ix - self.origin_ijk[0];
        let y = iy - self.origin_ijk[1];
        let z = iz - self.origin_ijk[2];
        if x < 0
            || y < 0
            || z < 0
            || x as usize >= self.dims[0]
            || y as usize >= self.dims[1]
            || z as usize >= self.dims[2]
        {
            self.background
        } else {
            self.values[self.idx(x as usize, y as usize, z as usize)]
        }
    }

    #[inline]
    pub(super) fn voxel_size_approx(&self) -> f32 {
        let sx = self.transform.x_axis.truncate().length();
        let sy = self.transform.y_axis.truncate().length();
        let sz = self.transform.z_axis.truncate().length();
        let avg = (sx + sy + sz) / 3.0;
        if avg.is_finite() && avg > 1e-8 {
            avg
        } else {
            1.0
        }
    }

    #[inline]
    pub(super) fn index_to_world(&self, p: Vec3) -> Vec3 {
        self.transform.transform_point3(p)
    }

    pub(super) fn world_bounds(&self) -> Option<(Vec3, Vec3)> {
        if self.is_empty() {
            return None;
        }
        let lo = [
            self.origin_ijk[0] as f32,
            self.origin_ijk[1] as f32,
            self.origin_ijk[2] as f32,
        ];
        let hi = [
            (self.origin_ijk[0] + self.dims[0] as i32 - 1) as f32,
            (self.origin_ijk[1] + self.dims[1] as i32 - 1) as f32,
            (self.origin_ijk[2] + self.dims[2] as i32 - 1) as f32,
        ];
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for mask in 0..8 {
            let p = Vec3::new(
                if mask & 1 == 0 { lo[0] } else { hi[0] },
                if mask & 2 == 0 { lo[1] } else { hi[1] },
                if mask & 4 == 0 { lo[2] } else { hi[2] },
            );
            let w = self.index_to_world(p);
            mn = mn.min(w);
            mx = mx.max(w);
        }
        Some((mn, mx))
    }

    /// Sample in world space using `interp`:
    /// 0 = Nearest, 1 = Trilinear, 2 = Triquadratic, 3 = Tricubic.
    pub(super) fn sample_world(&self, inv_transform: &Mat4, pos: [f32; 3], interp: i32) -> f32 {
        if self.is_empty() {
            return self.background;
        }
        let p = inv_transform.transform_point3(Vec3::from_array(pos));
        self.sample_index_space(p, interp)
    }

    pub(super) fn sample_index_space(&self, p: Vec3, interp: i32) -> f32 {
        match interp {
            0 => self.get_ijk(p.x.round() as i32, p.y.round() as i32, p.z.round() as i32),
            1 => {
                let x0 = p.x.floor() as i32;
                let y0 = p.y.floor() as i32;
                let z0 = p.z.floor() as i32;
                let fx = p.x - x0 as f32;
                let fy = p.y - y0 as f32;
                let fz = p.z - z0 as f32;
                let c000 = self.get_ijk(x0, y0, z0);
                let c100 = self.get_ijk(x0 + 1, y0, z0);
                let c010 = self.get_ijk(x0, y0 + 1, z0);
                let c110 = self.get_ijk(x0 + 1, y0 + 1, z0);
                let c001 = self.get_ijk(x0, y0, z0 + 1);
                let c101 = self.get_ijk(x0 + 1, y0, z0 + 1);
                let c011 = self.get_ijk(x0, y0 + 1, z0 + 1);
                let c111 = self.get_ijk(x0 + 1, y0 + 1, z0 + 1);
                let c00 = c000 + (c100 - c000) * fx;
                let c10 = c010 + (c110 - c010) * fx;
                let c01 = c001 + (c101 - c001) * fx;
                let c11 = c011 + (c111 - c011) * fx;
                let c0 = c00 + (c10 - c00) * fy;
                let c1 = c01 + (c11 - c01) * fy;
                c0 + (c1 - c0) * fz
            }
            2 => {
                // Quadratic B-spline (3x3x3)
                let q = |t: f32| -> [f32; 3] {
                    [
                        0.5 * (0.5 - t) * (0.5 - t),
                        0.75 - t * t,
                        0.5 * (0.5 + t) * (0.5 + t),
                    ]
                };
                let cx = p.x.round() as i32;
                let cy = p.y.round() as i32;
                let cz = p.z.round() as i32;
                let wx = q(p.x - cx as f32);
                let wy = q(p.y - cy as f32);
                let wz = q(p.z - cz as f32);
                let mut sum = 0.0f32;
                for (kz, &wzv) in wz.iter().enumerate() {
                    for (ky, &wyv) in wy.iter().enumerate() {
                        let wzy = wzv * wyv;
                        for (kx, &wxv) in wx.iter().enumerate() {
                            sum += wzy
                                * wxv
                                * self.get_ijk(
                                    cx + kx as i32 - 1,
                                    cy + ky as i32 - 1,
                                    cz + kz as i32 - 1,
                                );
                        }
                    }
                }
                sum
            }
            _ => {
                // Catmull-Rom tricubic (4x4x4)
                let cr = |t: f32| -> [f32; 4] {
                    let t2 = t * t;
                    let t3 = t2 * t;
                    [
                        -0.5 * t + t2 - 0.5 * t3,
                        1.0 - 2.5 * t2 + 1.5 * t3,
                        0.5 * t + 2.0 * t2 - 1.5 * t3,
                        -0.5 * t2 + 0.5 * t3,
                    ]
                };
                let x0 = p.x.floor() as i32;
                let y0 = p.y.floor() as i32;
                let z0 = p.z.floor() as i32;
                let wx = cr(p.x - x0 as f32);
                let wy = cr(p.y - y0 as f32);
                let wz = cr(p.z - z0 as f32);
                let mut sum = 0.0f32;
                for (kz, &wzv) in wz.iter().enumerate() {
                    for (ky, &wyv) in wy.iter().enumerate() {
                        let wzy = wzv * wyv;
                        for (kx, &wxv) in wx.iter().enumerate() {
                            sum += wzy
                                * wxv
                                * self.get_ijk(
                                    x0 + kx as i32 - 1,
                                    y0 + ky as i32 - 1,
                                    z0 + kz as i32 - 1,
                                );
                        }
                    }
                }
                sum
            }
        }
    }
}

/// Volume geometry component holding named scalar grids.
#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct VolumeGeo {
    pub grids: Vec<(String, Rc<FloatGrid>)>,
}

impl VolumeGeo {
    pub(super) fn single(name: &str, grid: FloatGrid) -> Self {
        Self {
            grids: vec![(name.to_owned(), Rc::new(grid))],
        }
    }

    pub(super) fn get(&self, name: &str) -> Option<Rc<FloatGrid>> {
        self.grids
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, g)| g.clone())
    }

    pub(super) fn insert(&mut self, name: &str, grid: Rc<FloatGrid>) {
        if let Some((_, slot)) = self.grids.iter_mut().find(|(n, _)| n == name) {
            *slot = grid;
        } else {
            self.grids.push((name.to_owned(), grid));
        }
    }

    pub(super) fn remove(&mut self, name: &str) -> Option<Rc<FloatGrid>> {
        let pos = self.grids.iter().position(|(n, _)| n == name)?;
        Some(self.grids.remove(pos).1)
    }

    pub(super) fn total_voxels(&self) -> usize {
        self.grids.iter().map(|(_, g)| g.len()).sum()
    }

    pub(super) fn join(parts: &[&VolumeGeo]) -> Self {
        let mut out = VolumeGeo::default();
        for part in parts {
            for (name, grid) in &part.grids {
                out.grids.push((name.clone(), grid.clone()));
            }
        }
        out
    }
}

fn checked_grid_len(dims: [usize; 3], budget: &mut usize) -> Result<usize> {
    let total = dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .ok_or_else(|| anyhow::anyhow!("volume grid dimensions overflow"))?;
    super::charge(budget, total)?;
    Ok(total)
}

fn build_surface_tree(geo: &Geo) -> Result<Option<SurfaceTree>> {
    if geo.positions.is_empty() || geo.face_count() == 0 {
        return Ok(None);
    }
    let mut tris = Vec::with_capacity(geo.face_count() * 2);
    let mut face_tris = Vec::new();
    for f in 0..geo.face_count() {
        let verts = &geo.corner_verts[geo.face(f)];
        if verts.len() == 3 {
            tris.push([verts[0] as u32, verts[1] as u32, verts[2] as u32]);
        } else {
            crate::triangulate::triangles(
                verts.len(),
                |i| geo.positions[verts[i] as usize],
                &mut face_tris,
            )?;
            for &[a, b, c] in &face_tris {
                tris.push([verts[a] as u32, verts[b] as u32, verts[c] as u32]);
            }
        }
    }
    Ok(SurfaceTree::from_triangles(geo.positions.clone(), tris))
}

fn mesh_bounds(positions: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    if positions.is_empty() {
        return None;
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    mn[0].is_finite().then_some((mn, mx))
}

fn resolve_voxel_size(
    mn: [f32; 3],
    mx: [f32; 3],
    res_mode: i32,
    voxel_size: f32,
    voxel_amount: f32,
) -> Result<f32> {
    let vs = if res_mode == 1 {
        // Size
        voxel_size
    } else {
        // Amount
        let max_ext = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]);
        ensure!(voxel_amount > 0.0 && voxel_amount.is_finite(), "invalid voxel amount");
        if max_ext <= 1e-8 {
            return Ok(0.0);
        }
        max_ext / voxel_amount
    };
    ensure!(vs.is_finite() && vs > 1e-6, "invalid voxel size");
    Ok(vs)
}

/// Convert a mesh to a narrow-band signed distance grid (`GeometryNodeMeshToSDFGrid`).
pub(super) fn mesh_to_sdf_grid(
    geo: &Geo,
    voxel_size: f32,
    band_width_voxels: i32,
    budget: &mut usize,
) -> Result<FloatGrid> {
    ensure!(
        voxel_size.is_finite() && voxel_size > 1e-6,
        "invalid SDF voxel size"
    );
    let band_vox = band_width_voxels.max(1);
    let half_width = band_vox as f32 * voxel_size;
    let Some((mn, mx)) = mesh_bounds(&geo.positions) else {
        return Ok(FloatGrid::empty(voxel_size, half_width, true));
    };
    let Some(tree) = build_surface_tree(geo)? else {
        return Ok(FloatGrid::empty(voxel_size, half_width, true));
    };
    let pad = band_vox + 1;
    let ox = (mn[0] / voxel_size).floor() as i32 - pad;
    let oy = (mn[1] / voxel_size).floor() as i32 - pad;
    let oz = (mn[2] / voxel_size).floor() as i32 - pad;
    let hx = (mx[0] / voxel_size).ceil() as i32 + pad;
    let hy = (mx[1] / voxel_size).ceil() as i32 + pad;
    let hz = (mx[2] / voxel_size).ceil() as i32 + pad;
    let dims = [
        (hx - ox + 1).max(1) as usize,
        (hy - oy + 1).max(1) as usize,
        (hz - oz + 1).max(1) as usize,
    ];
    let total = checked_grid_len(dims, budget)?;
    let slice_len = dims[0] * dims[1];
    let mut values = vec![half_width; total];
    let mut active = vec![false; total];
    let [nx, ny, _] = dims;

    values
        .par_chunks_mut(slice_len)
        .zip(active.par_chunks_mut(slice_len))
        .enumerate()
        .for_each(|(z, (v_slice, a_slice))| {
            let wz = (oz + z as i32) as f32 * voxel_size;
            for y in 0..ny {
                let wy = (oy + y as i32) as f32 * voxel_size;
                let row = y * nx;
                for x in 0..nx {
                    let wx = (ox + x as i32) as f32 * voxel_size;
                    let p = [wx, wy, wz];
                    let dist = tree.nearest(p).map_or(half_width, |c| c.distance);
                    let inside = tree.is_inside(p);
                    let signed = if inside { -dist } else { dist };
                    let clamped = signed.clamp(-half_width, half_width);
                    v_slice[row + x] = clamped;
                    a_slice[row + x] = dist <= half_width;
                }
            }
        });

    Ok(FloatGrid {
        dims,
        origin_ijk: [ox, oy, oz],
        transform: Mat4::from_scale(Vec3::splat(voxel_size)),
        background: half_width,
        is_sdf: true,
        values,
        active,
    })
}

/// Convert a mesh to a fog density grid (`GeometryNodeMeshToDensityGrid`).
pub(super) fn mesh_to_density_grid(
    geo: &Geo,
    density: f32,
    voxel_size: f32,
    gradient_width: f32,
    budget: &mut usize,
) -> Result<FloatGrid> {
    if density <= 0.0 {
        return Ok(FloatGrid::empty(voxel_size.max(1e-3), 0.0, false));
    }
    let gw = gradient_width.max(voxel_size);
    let band_vox = ((gw / voxel_size).ceil() as i32).max(2);
    let mut sdf = mesh_to_sdf_grid(geo, voxel_size, band_vox, budget)?;
    let inv_gw = 1.0 / gw.max(1e-6);
    sdf.values
        .par_iter_mut()
        .zip(sdf.active.par_iter_mut())
        .for_each(|(v, a)| {
            if *v < 0.0 {
                let t = ((-*v) * inv_gw).clamp(0.0, 1.0);
                *v = t * density;
                *a = *v > 0.0;
            } else {
                *v = 0.0;
                *a = false;
            }
        });
    sdf.background = 0.0;
    sdf.is_sdf = false;
    Ok(sdf)
}

/// `GeometryNodeMeshToVolume`.
pub(super) fn mesh_to_volume(
    geo: &Geo,
    density: f32,
    res_mode: i32,
    voxel_size: f32,
    voxel_amount: f32,
    interior_band_width: f32,
    budget: &mut usize,
) -> Result<VolumeGeo> {
    let Some((mn, mx)) = mesh_bounds(&geo.positions) else {
        return Ok(VolumeGeo::default());
    };
    if density <= 0.0 || geo.face_count() == 0 {
        return Ok(VolumeGeo::default());
    }
    let vs = resolve_voxel_size(mn, mx, res_mode, voxel_size, voxel_amount)?;
    if vs <= 0.0 {
        return Ok(VolumeGeo::default());
    }
    let band = interior_band_width.max(vs);
    let grid = mesh_to_density_grid(geo, density, vs, band, budget)?;
    Ok(VolumeGeo::single("density", grid))
}

/// `GeometryNodePointsToSDFGrid`.
pub(super) fn points_to_sdf_grid(
    positions: &[[f32; 3]],
    radii: &[f32],
    voxel_size: f32,
    budget: &mut usize,
) -> Result<FloatGrid> {
    ensure!(
        voxel_size.is_finite() && voxel_size > 1e-6,
        "invalid SDF voxel size"
    );
    let half_width = 3.0 * voxel_size;
    if positions.is_empty() {
        return Ok(FloatGrid::empty(voxel_size, half_width, true));
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for (i, p) in positions.iter().enumerate() {
        let r = radii.get(i).copied().unwrap_or(0.0);
        if r <= 0.0 || !p.iter().all(|v| v.is_finite()) || !r.is_finite() {
            continue;
        }
        any = true;
        for k in 0..3 {
            mn[k] = mn[k].min(p[k] - r);
            mx[k] = mx[k].max(p[k] + r);
        }
    }
    if !any {
        return Ok(FloatGrid::empty(voxel_size, half_width, true));
    }
    let pad = 4i32;
    let ox = (mn[0] / voxel_size).floor() as i32 - pad;
    let oy = (mn[1] / voxel_size).floor() as i32 - pad;
    let oz = (mn[2] / voxel_size).floor() as i32 - pad;
    let hx = (mx[0] / voxel_size).ceil() as i32 + pad;
    let hy = (mx[1] / voxel_size).ceil() as i32 + pad;
    let hz = (mx[2] / voxel_size).ceil() as i32 + pad;
    let dims = [
        (hx - ox + 1).max(1) as usize,
        (hy - oy + 1).max(1) as usize,
        (hz - oz + 1).max(1) as usize,
    ];
    let total = checked_grid_len(dims, budget)?;
    let mut values = vec![half_width; total];
    let mut active = vec![false; total];
    let [nx, ny, nz] = dims;

    // Splat each sphere's narrow-band AABB directly into the flat grid.
    for (i, p) in positions.iter().enumerate() {
        let r = radii.get(i).copied().unwrap_or(0.0);
        if r <= 0.0 || !p.iter().all(|v| v.is_finite()) || !r.is_finite() {
            continue;
        }
        let reach = r + half_width;
        let x0 = (((p[0] - reach) / voxel_size).floor() as i32 - ox).clamp(0, nx as i32 - 1) as usize;
        let x1 = (((p[0] + reach) / voxel_size).ceil() as i32 - ox).clamp(0, nx as i32 - 1) as usize;
        let y0 = (((p[1] - reach) / voxel_size).floor() as i32 - oy).clamp(0, ny as i32 - 1) as usize;
        let y1 = (((p[1] + reach) / voxel_size).ceil() as i32 - oy).clamp(0, ny as i32 - 1) as usize;
        let z0 = (((p[2] - reach) / voxel_size).floor() as i32 - oz).clamp(0, nz as i32 - 1) as usize;
        let z1 = (((p[2] + reach) / voxel_size).ceil() as i32 - oz).clamp(0, nz as i32 - 1) as usize;
        for z in z0..=z1 {
            let dz = (oz + z as i32) as f32 * voxel_size - p[2];
            for y in y0..=y1 {
                let dy = (oy + y as i32) as f32 * voxel_size - p[1];
                let dyz2 = dy * dy + dz * dz;
                let base = (z * ny + y) * nx;
                for x in x0..=x1 {
                    let dx = (ox + x as i32) as f32 * voxel_size - p[0];
                    let d = (dx * dx + dyz2).sqrt() - r;
                    let idx = base + x;
                    if d < values[idx] {
                        values[idx] = d.max(-half_width);
                        active[idx] = d.abs() <= half_width;
                    }
                }
            }
        }
    }

    Ok(FloatGrid {
        dims,
        origin_ijk: [ox, oy, oz],
        transform: Mat4::from_scale(Vec3::splat(voxel_size)),
        background: half_width,
        is_sdf: true,
        values,
        active,
    })
}

/// `GeometryNodePointsToVolume`.
pub(super) fn points_to_volume(
    positions: &[[f32; 3]],
    radii: &[f32],
    density: f32,
    res_mode: i32,
    voxel_size: f32,
    voxel_amount: f32,
    budget: &mut usize,
) -> Result<VolumeGeo> {
    if positions.is_empty() || density <= 0.0 {
        return Ok(VolumeGeo::default());
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for (i, p) in positions.iter().enumerate() {
        let r = radii.get(i).copied().unwrap_or(0.0);
        if r <= 0.0 || !p.iter().all(|v| v.is_finite()) || !r.is_finite() {
            continue;
        }
        any = true;
        for k in 0..3 {
            mn[k] = mn[k].min(p[k] - r);
            mx[k] = mx[k].max(p[k] + r);
        }
    }
    if !any {
        return Ok(VolumeGeo::default());
    }
    let vs = resolve_voxel_size(mn, mx, res_mode, voxel_size, voxel_amount)?;
    if vs <= 0.0 {
        return Ok(VolumeGeo::default());
    }
    let mut sdf = points_to_sdf_grid(positions, radii, vs, budget)?;
    let inv_vs = 1.0 / (2.0 * vs);
    sdf.values
        .par_iter_mut()
        .zip(sdf.active.par_iter_mut())
        .for_each(|(v, a)| {
            if *v < 0.0 {
                let t = ((-*v) * inv_vs).clamp(0.0, 1.0);
                *v = t * density;
                *a = *v > 0.0;
            } else {
                *v = 0.0;
                *a = false;
            }
        });
    sdf.background = 0.0;
    sdf.is_sdf = false;
    Ok(VolumeGeo::single("density", sdf))
}

/// Build the voxel-center positions and `FloatGrid` metadata for `GeometryNodeVolumeCube`.
pub(super) fn volume_cube_coords(
    min: [f32; 3],
    max: [f32; 3],
    res: [usize; 3],
    budget: &mut usize,
) -> Result<(Vec<[f32; 3]>, Mat4)> {
    let total = checked_grid_len(res, budget)?;
    let sx = (max[0] - min[0]) / (res[0].max(1) as f32);
    let sy = (max[1] - min[1]) / (res[1].max(1) as f32);
    let sz = (max[2] - min[2]) / (res[2].max(1) as f32);
    let origin = Vec3::new(min[0] + 0.5 * sx, min[1] + 0.5 * sy, min[2] + 0.5 * sz);
    let transform = Mat4::from_translation(origin) * Mat4::from_scale(Vec3::new(sx, sy, sz));
    let mut coords = Vec::with_capacity(total);
    for z in 0..res[2] {
        let wz = origin.z + z as f32 * sz;
        for y in 0..res[1] {
            let wy = origin.y + y as f32 * sy;
            for x in 0..res[0] {
                coords.push([origin.x + x as f32 * sx, wy, wz]);
            }
        }
    }
    Ok((coords, transform))
}

/// `GeometryNodeSetGridBackground`.
pub(super) fn set_grid_background(
    grid: &FloatGrid,
    background: f32,
    update_inactive: bool,
) -> FloatGrid {
    let mut out = grid.clone();
    let old_bg = out.background;
    out.background = background;
    if update_inactive {
        for (v, &act) in out.values.iter_mut().zip(&out.active) {
            if !act || (*v - old_bg).abs() <= 1e-7 {
                *v = background;
            }
        }
    }
    out
}

/// `GeometryNodeSDFGridOffset`: positive `distance` expands the surface (`sdf - distance`).
pub(super) fn sdf_grid_offset(grid: &FloatGrid, distance: f32) -> FloatGrid {
    let mut out = grid.clone();
    out.values.par_iter_mut().for_each(|v| *v -= distance);
    out.background -= distance;
    out.is_sdf = true;
    out
}

/// `GeometryNodeSDFGridBoolean`: 0 = INTERSECT, 1 = UNION, 2 = DIFFERENCE.
pub(super) fn sdf_grid_boolean(
    op: i32,
    grids: &[&FloatGrid],
    budget: &mut usize,
) -> Result<FloatGrid> {
    if grids.is_empty() {
        return Ok(FloatGrid::empty(1.0, 1.0, true));
    }
    if grids.len() == 1 {
        return Ok(grids[0].clone());
    }
    let vs = grids
        .iter()
        .filter(|g| !g.is_empty())
        .map(|g| g.voxel_size_approx())
        .fold(f32::INFINITY, f32::min);
    if !vs.is_finite() {
        return Ok(grids[0].clone());
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for g in grids {
        if let Some((a, b)) = g.world_bounds() {
            mn = mn.min(a);
            mx = mx.max(b);
        }
    }
    let bg = grids
        .iter()
        .map(|g| g.background.abs())
        .fold(3.0 * vs, f32::max);
    let ox = (mn.x / vs).floor() as i32 - 1;
    let oy = (mn.y / vs).floor() as i32 - 1;
    let oz = (mn.z / vs).floor() as i32 - 1;
    let hx = (mx.x / vs).ceil() as i32 + 1;
    let hy = (mx.y / vs).ceil() as i32 + 1;
    let hz = (mx.z / vs).ceil() as i32 + 1;
    let dims = [
        (hx - ox + 1).max(1) as usize,
        (hy - oy + 1).max(1) as usize,
        (hz - oz + 1).max(1) as usize,
    ];
    let total = checked_grid_len(dims, budget)?;
    let invs: Vec<Mat4> = grids.iter().map(|g| g.transform.inverse()).collect();
    let [nx, ny, _] = dims;
    let slice_len = nx * ny;
    let mut values = vec![bg; total];
    let mut active = vec![false; total];

    values
        .par_chunks_mut(slice_len)
        .zip(active.par_chunks_mut(slice_len))
        .enumerate()
        .for_each(|(z, (v_slice, a_slice))| {
            let wz = (oz + z as i32) as f32 * vs;
            for y in 0..ny {
                let wy = (oy + y as i32) as f32 * vs;
                let row = y * nx;
                for x in 0..nx {
                    let wp = [(ox + x as i32) as f32 * vs, wy, wz];
                    let mut acc = grids[0].sample_world(&invs[0], wp, 1);
                    for (g, inv) in grids[1..].iter().zip(&invs[1..]) {
                        let b = g.sample_world(inv, wp, 1);
                        acc = match op {
                            0 => acc.max(b),  // INTERSECT
                            1 => acc.min(b),  // UNION
                            _ => acc.max(-b), // DIFFERENCE
                        };
                    }
                    v_slice[row + x] = acc;
                    a_slice[row + x] = acc.abs() < bg;
                }
            }
        });

    Ok(FloatGrid {
        dims,
        origin_ijk: [ox, oy, oz],
        transform: Mat4::from_scale(Vec3::splat(vs)),
        background: bg,
        is_sdf: true,
        values,
        active,
    })
}

/// Narrow-band SDF box-mean filter (`GeometryNodeSDFGridMean`).
pub(super) fn sdf_grid_mean(grid: &FloatGrid, width: i32, iterations: i32) -> FloatGrid {
    if grid.is_empty() || iterations <= 0 || width <= 0 {
        return grid.clone();
    }
    let r = width.max(1);
    let mut cur = grid.clone();
    let [nx, ny, _] = cur.dims;
    let [ox, oy, oz] = cur.origin_ijk;
    let slice_len = nx * ny;
    let side = (2 * r + 1) as f32;
    let inv = 1.0 / (side * side * side);
    for _ in 0..iterations {
        let mut next = cur.values.clone();
        next.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(z, slice)| {
                let iz = oz + z as i32;
                for y in 0..ny {
                    let iy = oy + y as i32;
                    let row = y * nx;
                    for x in 0..nx {
                        let ix = ox + x as i32;
                        let mut s = 0.0f32;
                        for dz in -r..=r {
                            for dy in -r..=r {
                                for dx in -r..=r {
                                    s += cur.get_ijk(ix + dx, iy + dy, iz + dz);
                                }
                            }
                        }
                        slice[row + x] = s * inv;
                    }
                }
            });
        cur.values = next;
    }
    cur
}

/// Narrow-band SDF median filter (`GeometryNodeSDFGridMedian`).
pub(super) fn sdf_grid_median(grid: &FloatGrid, width: i32, iterations: i32) -> FloatGrid {
    if grid.is_empty() || iterations <= 0 || width <= 0 {
        return grid.clone();
    }
    let r = width.max(1);
    let mut cur = grid.clone();
    let [nx, ny, _] = cur.dims;
    let [ox, oy, oz] = cur.origin_ijk;
    let slice_len = nx * ny;
    let cap = ((2 * r + 1) * (2 * r + 1) * (2 * r + 1)) as usize;
    for _ in 0..iterations {
        let mut next = cur.values.clone();
        next.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(z, slice)| {
                let mut buf = Vec::with_capacity(cap);
                let iz = oz + z as i32;
                for y in 0..ny {
                    let iy = oy + y as i32;
                    let row = y * nx;
                    for x in 0..nx {
                        let ix = ox + x as i32;
                        buf.clear();
                        for dz in -r..=r {
                            for dy in -r..=r {
                                for dx in -r..=r {
                                    buf.push(cur.get_ijk(ix + dx, iy + dy, iz + dz));
                                }
                            }
                        }
                        let mid = buf.len() / 2;
                        buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                        slice[row + x] = buf[mid];
                    }
                }
            });
        cur.values = next;
    }
    cur
}

/// Narrow-band SDF Laplacian / mean-curvature / fillet smoothing.
/// `mode`: 0 = Laplacian, 1 = MeanCurvature, 2 = Fillet (only smooth concave/negative-laplacian).
pub(super) fn sdf_grid_smooth(grid: &FloatGrid, iterations: i32, mode: u8) -> FloatGrid {
    if grid.is_empty() || iterations <= 0 {
        return grid.clone();
    }
    let mut cur = grid.clone();
    let [nx, ny, _] = cur.dims;
    let [ox, oy, oz] = cur.origin_ijk;
    let slice_len = nx * ny;
    for _ in 0..iterations {
        let mut next = cur.values.clone();
        next.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(z, slice)| {
                let iz = oz + z as i32;
                for y in 0..ny {
                    let iy = oy + y as i32;
                    let row = y * nx;
                    for x in 0..nx {
                        let ix = ox + x as i32;
                        let c = cur.get_ijk(ix, iy, iz);
                        let lap = cur.get_ijk(ix - 1, iy, iz)
                            + cur.get_ijk(ix + 1, iy, iz)
                            + cur.get_ijk(ix, iy - 1, iz)
                            + cur.get_ijk(ix, iy + 1, iz)
                            + cur.get_ijk(ix, iy, iz - 1)
                            + cur.get_ijk(ix, iy, iz + 1)
                            - 6.0 * c;
                        let delta = match mode {
                            2 => (lap * (1.0 / 12.0)).min(0.0),
                            _ => lap * (1.0 / 12.0),
                        };
                        slice[row + x] = c + delta;
                    }
                }
            });
        cur.values = next;
    }
    cur
}

/// Resample a grid to a new uniform voxel size.
fn resample_grid(grid: &FloatGrid, voxel_size: f32, budget: &mut usize) -> Result<FloatGrid> {
    let Some((mn, mx)) = grid.world_bounds() else {
        return Ok(grid.clone());
    };
    let ox = (mn.x / voxel_size).floor() as i32 - 1;
    let oy = (mn.y / voxel_size).floor() as i32 - 1;
    let oz = (mn.z / voxel_size).floor() as i32 - 1;
    let hx = (mx.x / voxel_size).ceil() as i32 + 1;
    let hy = (mx.y / voxel_size).ceil() as i32 + 1;
    let hz = (mx.z / voxel_size).ceil() as i32 + 1;
    let dims = [
        (hx - ox + 1).max(1) as usize,
        (hy - oy + 1).max(1) as usize,
        (hz - oz + 1).max(1) as usize,
    ];
    let total = checked_grid_len(dims, budget)?;
    let inv = grid.transform.inverse();
    let [nx, ny, _] = dims;
    let slice_len = nx * ny;
    let mut values = vec![grid.background; total];
    let mut active = vec![false; total];
    values
        .par_chunks_mut(slice_len)
        .zip(active.par_chunks_mut(slice_len))
        .enumerate()
        .for_each(|(z, (vs_out, as_out))| {
            let wz = (oz + z as i32) as f32 * voxel_size;
            for y in 0..ny {
                let wy = (oy + y as i32) as f32 * voxel_size;
                let row = y * nx;
                for x in 0..nx {
                    let v = grid.sample_world(&inv, [(ox + x as i32) as f32 * voxel_size, wy, wz], 1);
                    vs_out[row + x] = v;
                    as_out[row + x] = (v - grid.background).abs() > 1e-7;
                }
            }
        });
    Ok(FloatGrid {
        dims,
        origin_ijk: [ox, oy, oz],
        transform: Mat4::from_scale(Vec3::splat(voxel_size)),
        background: grid.background,
        is_sdf: grid.is_sdf,
        values,
        active,
    })
}

const CUBE_CORNERS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

const CUBE_EDGES: [[usize; 2]; 12] = [
    [0, 1], [2, 3], [4, 5], [6, 7], // X
    [0, 2], [1, 3], [4, 6], [5, 7], // Y
    [0, 4], [1, 5], [2, 6], [3, 7], // Z
];

/// Extract a watertight, outward-oriented quad mesh from `grid` at `threshold`
/// using Surface Nets (dual contouring with edge-crossing centroid placement).
///
/// Works for both SDF grids (inside: `v < threshold`) and fog/density grids
/// (inside: `v >= threshold`).
pub(super) fn grid_to_mesh(
    grid: &FloatGrid,
    threshold: f32,
    _adaptivity: f32,
    budget: &mut usize,
) -> Result<Geo> {
    if grid.is_empty() || !threshold.is_finite() {
        return Ok(Geo::default());
    }
    let [nx, ny, nz] = grid.dims;
    let [ox, oy, oz] = grid.origin_ijk;
    // Pad by 1 background voxel on every side: cells span -1..nx (count nx+1).
    let cx_n = nx + 1;
    let cy_n = ny + 1;
    let cz_n = nz + 1;
    let cell_count = checked_grid_len([cx_n, cy_n, cz_n], budget)?;

    let inside_less = if grid.is_sdf {
        true
    } else {
        grid.background > threshold
    };
    let is_inside = |v: f32| -> bool {
        if inside_less {
            v < threshold
        } else {
            v >= threshold
        }
    };
    let sample = |x: i32, y: i32, z: i32| -> f32 {
        if x < 0 || y < 0 || z < 0 || x >= nx as i32 || y >= ny as i32 || z >= nz as i32 {
            grid.background
        } else {
            grid.values[grid.idx(x as usize, y as usize, z as usize)]
        }
    };

    // Pass 1 (parallel per Z slice): find active cells and their dual vertices.
    let slice_verts: Vec<Vec<(usize, [f32; 3])>> = (0..cz_n)
        .into_par_iter()
        .map(|cz| {
            let gz = cz as i32 - 1;
            let mut local = Vec::new();
            for cy in 0..cy_n {
                let gy = cy as i32 - 1;
                for cx in 0..cx_n {
                    let gx = cx as i32 - 1;
                    let mut vals = [0.0f32; 8];
                    let mut mask = 0u8;
                    for (i, c) in CUBE_CORNERS.iter().enumerate() {
                        let v = sample(gx + c[0], gy + c[1], gz + c[2]);
                        vals[i] = v;
                        if is_inside(v) {
                            mask |= 1 << i;
                        }
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let mut sum = Vec3::ZERO;
                    let mut hits = 0u32;
                    for &[a, b] in &CUBE_EDGES {
                        let ia = (mask & (1 << a)) != 0;
                        let ib = (mask & (1 << b)) != 0;
                        if ia == ib {
                            continue;
                        }
                        let va = vals[a];
                        let vb = vals[b];
                        let denom = vb - va;
                        let t = if denom.abs() > 1e-12 {
                            ((threshold - va) / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let ca = CUBE_CORNERS[a];
                        let cb = CUBE_CORNERS[b];
                        sum.x += ca[0] as f32 + (cb[0] - ca[0]) as f32 * t;
                        sum.y += ca[1] as f32 + (cb[1] - ca[1]) as f32 * t;
                        sum.z += ca[2] as f32 + (cb[2] - ca[2]) as f32 * t;
                        hits += 1;
                    }
                    let avg = if hits > 0 {
                        sum / hits as f32
                    } else {
                        Vec3::splat(0.5)
                    };
                    let idx_pos = Vec3::new(
                        (ox + gx) as f32 + avg.x,
                        (oy + gy) as f32 + avg.y,
                        (oz + gz) as f32 + avg.z,
                    );
                    let wp = grid.index_to_world(idx_pos).to_array();
                    local.push(((cz * cy_n + cy) * cx_n + cx, wp));
                }
            }
            local
        })
        .collect();

    let total_verts: usize = slice_verts.iter().map(Vec::len).sum();
    if total_verts == 0 {
        return Ok(Geo::default());
    }
    super::charge(budget, total_verts)?;
    let mut cell_vert = vec![-1i32; cell_count];
    let mut positions = Vec::with_capacity(total_verts);
    for sv in slice_verts {
        for (ci, pos) in sv {
            cell_vert[ci] = positions.len() as i32;
            positions.push(pos);
        }
    }

    let cidx = |cx: usize, cy: usize, cz: usize| -> i32 {
        cell_vert[(cz * cy_n + cy) * cx_n + cx]
    };

    // Pass 2: emit quads for each sign-changing grid edge shared by 4 cells.
    let flip_det = grid.transform.determinant() < 0.0;
    let mut corner_verts = Vec::with_capacity(total_verts * 4);
    let mut face_offsets = Vec::with_capacity(total_verts + 1);
    face_offsets.push(0);
    let mut push_quad = |mut q: [i32; 4], flip: bool| {
        if q.iter().any(|&v| v < 0) {
            return;
        }
        if flip ^ flip_det {
            q.swap(1, 3);
        }
        corner_verts.extend_from_slice(&q);
        face_offsets.push(corner_verts.len() as i32);
    };

    for cz in 0..cz_n {
        let gz = cz as i32 - 1;
        for cy in 0..cy_n {
            let gy = cy as i32 - 1;
            for cx in 0..cx_n {
                let gx = cx as i32 - 1;
                let s0 = is_inside(sample(gx, gy, gz));
                // Edge along +X: (gx,gy,gz) -> (gx+1,gy,gz), shared by (cx, cy-1..=cy, cz-1..=cz)
                if cy > 0 && cz > 0 {
                    let sx = is_inside(sample(gx + 1, gy, gz));
                    if s0 != sx {
                        let q = [
                            cidx(cx, cy - 1, cz - 1),
                            cidx(cx, cy, cz - 1),
                            cidx(cx, cy, cz),
                            cidx(cx, cy - 1, cz),
                        ];
                        // Normal of q points +X when s0 is inside (sx outside).
                        push_quad(q, !s0);
                    }
                }
                // Edge along +Y: (gx,gy,gz) -> (gx,gy+1,gz), shared by (cx-1..=cx, cy, cz-1..=cz)
                if cx > 0 && cz > 0 {
                    let sy = is_inside(sample(gx, gy + 1, gz));
                    if s0 != sy {
                        let q = [
                            cidx(cx - 1, cy, cz - 1),
                            cidx(cx - 1, cy, cz),
                            cidx(cx, cy, cz),
                            cidx(cx, cy, cz - 1),
                        ];
                        // Normal of q points +Y when s0 is inside.
                        push_quad(q, !s0);
                    }
                }
                // Edge along +Z: (gx,gy,gz) -> (gx,gy,gz+1), shared by (cx-1..=cx, cy-1..=cy, cz)
                if cx > 0 && cy > 0 {
                    let sz = is_inside(sample(gx, gy, gz + 1));
                    if s0 != sz {
                        let q = [
                            cidx(cx - 1, cy - 1, cz),
                            cidx(cx, cy - 1, cz),
                            cidx(cx, cy, cz),
                            cidx(cx - 1, cy, cz),
                        ];
                        // Normal of q points +Z when s0 is inside.
                        push_quad(q, !s0);
                    }
                }
            }
        }
    }

    if corner_verts.is_empty() {
        return Ok(Geo::default());
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let geo = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        complete: true,
        ..Geo::default()
    };
    geo.check()?;
    Ok(geo)
}

pub(super) fn build_edges_from_faces(
    corner_verts: &[i32],
    face_offsets: &[i32],
) -> (Vec<[i32; 2]>, Vec<i32>) {
    let mut edges = Vec::with_capacity(corner_verts.len() / 2 + 4);
    let mut corner_edges = vec![0i32; corner_verts.len()];
    let mut map: HashMap<u64, i32> = HashMap::with_capacity(corner_verts.len() / 2 + 4);
    for w in face_offsets.windows(2) {
        let start = w[0] as usize;
        let end = w[1] as usize;
        for c in start..end {
            let next = if c + 1 == end { start } else { c + 1 };
            let a = corner_verts[c];
            let b = corner_verts[next];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let key = ((lo as u32 as u64) << 32) | (hi as u32 as u64);
            let e = *map.entry(key).or_insert_with(|| {
                let id = edges.len() as i32;
                edges.push([lo, hi]);
                id
            });
            corner_edges[c] = e;
        }
    }
    (edges, corner_edges)
}

/// `GeometryNodeVolumeToMesh`.
/// `res_mode`: 0 = Grid, 1 = Amount, 2 = Size.
pub(super) fn volume_to_mesh(
    vol: &VolumeGeo,
    res_mode: i32,
    voxel_size: f32,
    voxel_amount: f32,
    threshold: f32,
    adaptivity: f32,
    budget: &mut usize,
) -> Result<Geo> {
    if vol.grids.is_empty() {
        return Ok(Geo::default());
    }
    let mut parts = Vec::new();
    for (_, grid) in &vol.grids {
        if grid.is_empty() {
            continue;
        }
        let mesh = match res_mode {
            0 => grid_to_mesh(grid, threshold, adaptivity, budget)?,
            1 | 2 => {
                let Some((mn, mx)) = grid.world_bounds() else {
                    continue;
                };
                let vs = resolve_voxel_size(
                    mn.to_array(),
                    mx.to_array(),
                    if res_mode == 2 { 1 } else { 0 },
                    voxel_size,
                    voxel_amount,
                )?;
                if vs <= 0.0 {
                    continue;
                }
                let resampled = resample_grid(grid, vs, budget)?;
                grid_to_mesh(&resampled, threshold, adaptivity, budget)?
            }
            _ => bail!("unsupported volume to mesh resolution mode"),
        };
        if !mesh.positions.is_empty() {
            parts.push(mesh);
        }
    }
    if parts.is_empty() {
        return Ok(Geo::default());
    }
    if parts.len() == 1 {
        return Ok(parts.pop().unwrap());
    }
    let refs: Vec<&Geo> = parts.iter().collect();
    Geo::join(&refs, budget)
}

/// `GeometryNodeGridToPoints`: converts active voxels to a point cloud with
/// anonymous attributes for `Value`, `X`, `Y`, `Z`, `Is Tile`, `Extent`.
pub(super) fn grid_to_points(
    grid: &FloatGrid,
    anon_prefix: &str,
    budget: &mut usize,
) -> Result<Geo> {
    if grid.is_empty() {
        return Ok(Geo::default());
    }
    let [nx, ny, nz] = grid.dims;
    let [ox, oy, oz] = grid.origin_ijk;
    let mut positions = Vec::new();
    let mut vals = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = grid.idx(x, y, z);
                if !grid.active[i] {
                    continue;
                }
                let ix = ox + x as i32;
                let iy = oy + y as i32;
                let iz = oz + z as i32;
                positions.push(
                    grid.index_to_world(Vec3::new(ix as f32, iy as f32, iz as f32))
                        .to_array(),
                );
                vals.push(grid.values[i]);
                xs.push(ix);
                ys.push(iy);
                zs.push(iz);
            }
        }
    }
    let n = positions.len();
    super::charge(budget, n)?;
    let attrs = vec![
        Attr {
            name: format!("{anon_prefix}Value"),
            domain: Domain::Point,
            data: Data::Float(vals),
            storage: Storage::Array,
        },
        Attr {
            name: format!("{anon_prefix}X"),
            domain: Domain::Point,
            data: Data::Int(xs),
            storage: Storage::Array,
        },
        Attr {
            name: format!("{anon_prefix}Y"),
            domain: Domain::Point,
            data: Data::Int(ys),
            storage: Storage::Array,
        },
        Attr {
            name: format!("{anon_prefix}Z"),
            domain: Domain::Point,
            data: Data::Int(zs),
            storage: Storage::Array,
        },
        Attr {
            name: format!("{anon_prefix}Is Tile"),
            domain: Domain::Point,
            data: Data::Bool(vec![false; n]),
            storage: Storage::Single,
        },
        Attr {
            name: format!("{anon_prefix}Extent"),
            domain: Domain::Point,
            data: Data::Int(vec![1; n]),
            storage: Storage::Single,
        },
    ];
    Ok(Geo {
        positions,
        cloud: true,
        attrs,
        complete: true,
        ..Geo::default()
    })
}