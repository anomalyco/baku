//! Resting cover sampler: fills snow of any depth on any triangle mesh as MPM particles.

use crate::types::SnowParticle;
use crate::{SnowError, SnowResult};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const MERGE_EPS: f32 = 1e-4;
const INSIDE_EPS: f32 = 1e-4;
const DEFAULT_DEPTH_M: f32 = 0.05;
const DEFAULT_EDGE_ROUNDING_M: f32 = 0.6 * DEFAULT_DEPTH_M;
const DEFAULT_OVERHANG_M: f32 = 0.25 * DEFAULT_DEPTH_M;
const WIND_GAIN: f32 = 0.08;
const SKY_TAPER_M: f32 = 1.0;
const DIFFUSION_ITERS: usize = 3;

/// Parameters of the resting snow cover bake.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverConfig {
    pub depth_m: f32,
    /// World xy region. A degenerate axis (min == max) takes the receiver bounds.
    pub min: [f32; 2],
    pub max: [f32; 2],
    /// Default 58; depth fades from 0.7x this slope to zero at this slope.
    pub max_slope_deg: f32,
    /// Default 0.6 * depth (also selected by any negative value).
    pub edge_rounding_m: f32,
    /// Default 0.25 * depth (also selected by any negative value).
    pub overhang_m: f32,
    /// Relative low-frequency depth variation, 0..1, default 0.12.
    pub undulation: f32,
    pub undulation_scale_m: f32,
    /// Interior particle jitter, 0..1, default 0.6.
    pub grain: f32,
    /// Minimum open vertical height above a surface for it to receive snow.
    pub clearance_m: f32,
    /// How strongly surfaces under a ceiling lose snow, 0..1, default 1.
    pub sky_exposure: f32,
    /// Wind in m/s; thickens lee edges and thins windward edges.
    pub wind: [f32; 2],
    pub material: u32,
    pub seed: u32,
    /// Width in metres over which the outer `[min, max]` perimeter tapers and
    /// conforms smoothly (height and normal) onto the underlying receiver
    /// surface. `0.0` (default) keeps the rounded free-edge profile.
    pub feather_m: f32,
}

impl Default for CoverConfig {
    fn default() -> Self {
        Self {
            depth_m: DEFAULT_DEPTH_M,
            min: [0.0, 0.0],
            max: [0.0, 0.0],
            max_slope_deg: 58.0,
            edge_rounding_m: DEFAULT_EDGE_ROUNDING_M,
            overhang_m: DEFAULT_OVERHANG_M,
            undulation: 0.12,
            undulation_scale_m: 0.6,
            grain: 0.6,
            clearance_m: 0.001,
            sky_exposure: 1.0,
            wind: [0.0, 0.0],
            material: 0,
            seed: 0,
            feather_m: 0.0,
        }
    }
}

/// Triangle mesh that can carry snow, or only block it when holds_snow is false.
#[derive(Debug, Clone, Copy)]
pub struct Receiver<'a> {
    pub vertices: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    pub holds_snow: bool,
}

/// Debug heightfield of the cover top surface, metres. NEG_INFINITY where bare.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverTop {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub spacing_m: f32,
    pub cols: usize,
    pub rows: usize,
    pub heights: Vec<f32>,
}

/// Receiver ground height and upward normal field used to smoothly conform a
/// feathered snow cover's outer perimeter onto surrounding static terrain.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverSkirt {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub feather_m: f32,
    pub depth_m: f32,
    pub spacing_m: f32,
    pub cols: usize,
    pub rows: usize,
    /// Lowest snow-holding receiver surface `z` per lattice column (`NEG_INFINITY` where absent).
    pub ground_z: Vec<f32>,
    /// Unit upward receiver normal per lattice column (`[0, 0, 1]` where absent).
    pub ground_n: Vec<[f32; 3]>,
}

impl CoverSkirt {
    /// Samples `(ground_z, unit_upward_normal)` at world `(x, y)` using
    /// bilinear interpolation inside the lattice and tangent-plane linear
    /// extrapolation outside (so the slightly inflated mesher rim matches
    /// sloped terrain accurately).
    pub fn sample(&self, x: f32, y: f32) -> Option<(f32, [f32; 3])> {
        if self.cols == 0 || self.rows == 0 || self.spacing_m <= 0.0 {
            return None;
        }
        let fx = (x - self.min[0]) / self.spacing_m - 0.5;
        let fy = (y - self.min[1]) / self.spacing_m - 0.5;
        let max_x = (self.cols - 1) as f32;
        let max_y = (self.rows - 1) as f32;
        let cx = fx.clamp(0.0, max_x);
        let cy = fy.clamp(0.0, max_y);
        let ix0 = cx.floor() as usize;
        let iy0 = cy.floor() as usize;
        let ix1 = (ix0 + 1).min(self.cols - 1);
        let iy1 = (iy0 + 1).min(self.rows - 1);
        let tx = cx - ix0 as f32;
        let ty = cy - iy0 as f32;

        let mut z_sum = 0.0f32;
        let mut n_sum = [0.0f32; 3];
        let mut w_sum = 0.0f32;
        for (ix, wx) in [(ix0, 1.0 - tx), (ix1, tx)] {
            for (iy, wy) in [(iy0, 1.0 - ty), (iy1, ty)] {
                let w = wx * wy;
                if w <= 0.0 {
                    continue;
                }
                let idx = iy * self.cols + ix;
                let z = self.ground_z[idx];
                if !z.is_finite() {
                    continue;
                }
                let n = self.ground_n[idx];
                z_sum += w * z;
                n_sum[0] += w * n[0];
                n_sum[1] += w * n[1];
                n_sum[2] += w * n[2];
                w_sum += w;
            }
        }
        if w_sum <= 1e-6 {
            return None;
        }
        let mut z = z_sum / w_sum;
        let nl = (n_sum[0] * n_sum[0] + n_sum[1] * n_sum[1] + n_sum[2] * n_sum[2]).sqrt();
        let n = if nl > 1e-6 {
            [n_sum[0] / nl, n_sum[1] / nl, n_sum[2] / nl]
        } else {
            [0.0, 0.0, 1.0]
        };
        // Extrapolate along the local ground tangent plane when (x, y) lies
        // past the outermost column centers.
        let ex = (fx - cx) * self.spacing_m;
        let ey = (fy - cy) * self.spacing_m;
        if (ex != 0.0 || ey != 0.0) && n[2] > 0.1 {
            z -= (n[0] * ex + n[1] * ey) / n[2];
        }
        Some((z, n))
    }
}

#[inline]
pub(crate) fn smootherstep(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

#[derive(Debug, Clone, Copy)]
struct Resolved {
    depth_m: f32,
    overhang_m: f32,
    undulation: f32,
    undulation_scale_m: f32,
    grain: f32,
    clearance_m: f32,
    sky_exposure: f32,
    wind: [f32; 2],
    wind_speed: f32,
    material: u32,
    seed: u32,
    feather_m: f32,
    min: [f32; 2],
    max: [f32; 2],
    max_slope_rad: f32,
    fade_start_rad: f32,
    max_tan: f32,
    w_profile: f32,
    cols: usize,
    rows: usize,
    spacing: f32,
}

struct RawTri {
    p: [[f32; 3]; 3],
    n: [f32; 3],
    recv: u32,
}

#[derive(Clone, Copy)]
struct RasterTri {
    x0: f32,
    y0: f32,
    z0: f32,
    x1: f32,
    y1: f32,
    z1: f32,
    x2: f32,
    y2: f32,
    z2: f32,
    area: f32,
    n: [f32; 3],
    recv: u32,
    ix0: u32,
    ix1: u32,
    iy0: u32,
    iy1: u32,
}

#[derive(Clone, Copy)]
struct RowHit {
    col: u32,
    z: f32,
    n: [f32; 3],
    recv: u32,
}

#[derive(Clone, Copy)]
struct MergedHit {
    z: f32,
    n: [f32; 3],
    recv: u32,
}

#[derive(Clone, Copy)]
struct Support {
    col: u32,
    layer: u32,
    z: f32,
    n: [f32; 3],
    base_depth: f32,
    d: f32,
    sky_d: f32,
    out_x: f32,
    out_y: f32,
    thick: f32,
    free_dirs: u8,
    has_ceiling: bool,
}

#[derive(Clone, Copy)]
struct Cap {
    col: u32,
    base: f32,
    thick: f32,
}

#[derive(Clone, Copy)]
struct QEntry {
    col: u32,
    steps: u32,
    src: u32,
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn resolve_config(cfg: &CoverConfig, spacing: f32) -> SnowResult<Resolved> {
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(SnowError::InvalidConfig(
            "spacing_m must be finite and positive".into(),
        ));
    }
    if !cfg.depth_m.is_finite() || cfg.depth_m <= 0.0 {
        return Err(SnowError::InvalidConfig(
            "depth_m must be finite and positive".into(),
        ));
    }
    for (i, &v) in cfg.min.iter().chain(cfg.max.iter()).enumerate() {
        if !v.is_finite() {
            return Err(SnowError::InvalidConfig(format!(
                "cover bounds component {i} is not finite"
            )));
        }
    }
    for axis in 0..2 {
        if cfg.min[axis] > cfg.max[axis] {
            return Err(SnowError::InvalidConfig(
                "min bound exceeds max bound".into(),
            ));
        }
    }
    if !cfg.max_slope_deg.is_finite() || cfg.max_slope_deg <= 0.0 || cfg.max_slope_deg > 90.0 {
        return Err(SnowError::InvalidConfig(
            "max_slope_deg must be finite in (0, 90]".into(),
        ));
    }
    let resolve_len = |value: f32, ratio: f32, name: &str| -> SnowResult<f32> {
        if !value.is_finite() {
            return Err(SnowError::InvalidConfig(format!("{name} is not finite")));
        }
        if value < 0.0 {
            return Ok(ratio * cfg.depth_m);
        }
        let default_abs = ratio * DEFAULT_DEPTH_M;
        if (value - default_abs).abs() <= 1e-9 && cfg.depth_m != DEFAULT_DEPTH_M {
            return Ok(ratio * cfg.depth_m);
        }
        Ok(value)
    };
    let edge_rounding_m = resolve_len(cfg.edge_rounding_m, 0.6, "edge_rounding_m")?;
    let overhang_m = resolve_len(cfg.overhang_m, 0.25, "overhang_m")?;
    if !cfg.undulation.is_finite() || !(0.0..=1.0).contains(&cfg.undulation) {
        return Err(SnowError::InvalidConfig(
            "undulation must be finite in 0..=1".into(),
        ));
    }
    if !cfg.undulation_scale_m.is_finite() || cfg.undulation_scale_m <= 0.0 {
        return Err(SnowError::InvalidConfig(
            "undulation_scale_m must be finite and positive".into(),
        ));
    }
    if !cfg.grain.is_finite() || !(0.0..=1.0).contains(&cfg.grain) {
        return Err(SnowError::InvalidConfig(
            "grain must be finite in 0..=1".into(),
        ));
    }
    if !cfg.clearance_m.is_finite() || cfg.clearance_m < 0.0 {
        return Err(SnowError::InvalidConfig(
            "clearance_m must be finite and non-negative".into(),
        ));
    }
    if !cfg.sky_exposure.is_finite() || !(0.0..=1.0).contains(&cfg.sky_exposure) {
        return Err(SnowError::InvalidConfig(
            "sky_exposure must be finite in 0..=1".into(),
        ));
    }
    if !cfg.wind[0].is_finite() || !cfg.wind[1].is_finite() {
        return Err(SnowError::InvalidConfig(
            "wind components must be finite".into(),
        ));
    }
    if !cfg.feather_m.is_finite() || cfg.feather_m < 0.0 {
        return Err(SnowError::InvalidConfig(
            "feather_m must be finite and non-negative".into(),
        ));
    }
    let max_slope_rad = cfg.max_slope_deg.to_radians();
    let cos_slope = max_slope_rad.cos().max(1e-6);
    let max_tan = max_slope_rad.sin() / cos_slope;
    if !max_tan.is_finite() {
        return Err(SnowError::InvalidConfig(
            "slope tangent is not finite".into(),
        ));
    }
    let wind_speed = (cfg.wind[0] * cfg.wind[0] + cfg.wind[1] * cfg.wind[1]).sqrt();
    if !wind_speed.is_finite() {
        return Err(SnowError::InvalidConfig("wind magnitude overflowed".into()));
    }
    let w_profile = edge_rounding_m + overhang_m;
    if !w_profile.is_finite() {
        return Err(SnowError::InvalidConfig(
            "edge_rounding_m + overhang_m overflowed".into(),
        ));
    }
    Ok(Resolved {
        depth_m: cfg.depth_m,
        overhang_m,
        undulation: cfg.undulation,
        undulation_scale_m: cfg.undulation_scale_m,
        grain: cfg.grain,
        clearance_m: cfg.clearance_m,
        sky_exposure: cfg.sky_exposure,
        wind: cfg.wind,
        wind_speed,
        material: cfg.material,
        seed: cfg.seed,
        feather_m: cfg.feather_m,
        min: cfg.min,
        max: cfg.max,
        max_slope_rad,
        fade_start_rad: 0.7 * max_slope_rad,
        max_tan,
        w_profile,
        cols: 0,
        rows: 0,
        spacing,
    })
}

fn position_key(p: [f32; 3]) -> [u32; 3] {
    let clean = |v: f32| if v == 0.0 { 0.0 } else { v };
    [
        clean(p[0]).to_bits(),
        clean(p[1]).to_bits(),
        clean(p[2]).to_bits(),
    ]
}

type Geometry = (Vec<RawTri>, Vec<bool>, Vec<bool>, [f32; 2], [f32; 2]);

fn receiver_is_closed_fast(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> bool {
    let mut raw: Vec<u64> = Vec::with_capacity(triangles.len() * 3);
    for tri in triangles {
        let p0 = vertices[tri[0] as usize];
        let p1 = vertices[tri[1] as usize];
        let p2 = vertices[tri[2] as usize];
        let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let ac = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = cross(ab, ac);
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] == 0.0 {
            continue;
        }
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            raw.push((u64::from(lo) << 32) | u64::from(hi));
        }
    }
    if raw.is_empty() {
        return false;
    }
    raw.sort_unstable();
    let mut non_two: Vec<(u32, u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let k = raw[i];
        let mut j = i + 1;
        while j < raw.len() && raw[j] == k {
            j += 1;
        }
        let count = (j - i) as u32;
        if count != 2 {
            non_two.push(((k >> 32) as u32, k as u32, count));
        }
        i = j;
    }
    if non_two.is_empty() {
        return true;
    }
    let mut weld: HashMap<[u32; 3], u32> = HashMap::with_capacity(non_two.len());
    let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(non_two.len());
    let mut weld_of = |vi: u32| -> u32 {
        let key = position_key(vertices[vi as usize]);
        let next_id = weld.len() as u32;
        *weld.entry(key).or_insert(next_id)
    };
    for (a, b, count) in non_two {
        let wa = weld_of(a);
        let wb = weld_of(b);
        let edge = if wa < wb { (wa, wb) } else { (wb, wa) };
        *edges.entry(edge).or_insert(0) += count;
    }
    edges.values().all(|&count| count == 2)
}

fn build_geometry(
    receivers: &[Receiver<'_>],
    cfg: &CoverConfig,
    spacing: f32,
) -> SnowResult<Geometry> {
    if receivers.is_empty() {
        return Err(SnowError::InvalidGeometry("receivers is empty".into()));
    }
    let cull_x = cfg.min[0] < cfg.max[0];
    let cull_y = cfg.min[1] < cfg.max[1];
    let pad = 3.0 * spacing;
    let x_lo = cfg.min[0] - pad;
    let x_hi = cfg.max[0] + pad;
    let y_lo = cfg.min[1] - pad;
    let y_hi = cfg.max[1] + pad;

    let mut tris = Vec::new();
    let mut closed = vec![false; receivers.len()];
    let mut holds = vec![false; receivers.len()];
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut total_valid_tris = 0usize;
    for (ri, recv) in receivers.iter().enumerate() {
        holds[ri] = recv.holds_snow;
        for (vi, v) in recv.vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Err(SnowError::InvalidGeometry(format!(
                    "receiver {ri} vertex {vi} is not finite"
                )));
            }
        }
        let mut recv_in_window = 0usize;
        let mut any_downward = false;
        for (ti, tri) in recv.triangles.iter().enumerate() {
            let mut p = [[0.0f32; 3]; 3];
            for (k, &idx) in tri.iter().enumerate() {
                let Some(v) = recv.vertices.get(idx as usize) else {
                    return Err(SnowError::InvalidGeometry(format!(
                        "receiver {ri} triangle {ti} index {idx} out of range {}",
                        recv.vertices.len()
                    )));
                };
                p[k] = *v;
            }
            let outside_x = cull_x
                && (p[0][0].max(p[1][0]).max(p[2][0]) < x_lo
                    || p[0][0].min(p[1][0]).min(p[2][0]) > x_hi);
            let outside_y = cull_y
                && (p[0][1].max(p[1][1]).max(p[2][1]) < y_lo
                    || p[0][1].min(p[1][1]).min(p[2][1]) > y_hi);
            if outside_x || outside_y {
                let ab = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
                let ac = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                let n = cross(ab, ac);
                let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                if !l2.is_finite() {
                    return Err(SnowError::InvalidGeometry(format!(
                        "receiver {ri} triangle {ti} normal is not finite"
                    )));
                }
                if l2 > 0.0 {
                    total_valid_tris += 1;
                    if !cull_x {
                        for v in &p {
                            lo[0] = lo[0].min(v[0]);
                            hi[0] = hi[0].max(v[0]);
                        }
                    }
                    if !cull_y {
                        for v in &p {
                            lo[1] = lo[1].min(v[1]);
                            hi[1] = hi[1].max(v[1]);
                        }
                    }
                }
                continue;
            }
            let ab = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let ac = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let n = cross(ab, ac);
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if !len.is_finite() {
                return Err(SnowError::InvalidGeometry(format!(
                    "receiver {ri} triangle {ti} normal is not finite"
                )));
            }
            if len == 0.0 {
                continue;
            }
            let normal = [n[0] / len, n[1] / len, n[2] / len];
            if !normal[0].is_finite() || !normal[1].is_finite() || !normal[2].is_finite() {
                return Err(SnowError::InvalidGeometry(format!(
                    "receiver {ri} triangle {ti} normal overflowed"
                )));
            }
            total_valid_tris += 1;
            if !cull_x {
                for v in &p {
                    lo[0] = lo[0].min(v[0]);
                    hi[0] = hi[0].max(v[0]);
                }
            }
            if !cull_y {
                for v in &p {
                    lo[1] = lo[1].min(v[1]);
                    hi[1] = hi[1].max(v[1]);
                }
            }
            if normal[2] <= 0.0 {
                any_downward = true;
            }
            tris.push(RawTri {
                p,
                n: normal,
                recv: ri as u32,
            });
            recv_in_window += 1;
        }
        if recv_in_window > 0 && (any_downward || !cull_x || !cull_y) {
            closed[ri] = receiver_is_closed_fast(recv.vertices, recv.triangles);
        }
    }
    if total_valid_tris == 0 {
        return Err(SnowError::InvalidGeometry(
            "receivers contain no non-degenerate triangles".into(),
        ));
    }
    Ok((tris, closed, holds, lo, hi))
}

fn resolve_bounds(
    cfg: &CoverConfig,
    geo_lo: [f32; 2],
    geo_hi: [f32; 2],
) -> SnowResult<([f32; 2], [f32; 2])> {
    let mut min = cfg.min;
    let mut max = cfg.max;
    for axis in 0..2 {
        if min[axis] == max[axis] {
            min[axis] = geo_lo[axis];
            max[axis] = geo_hi[axis];
        }
    }
    for axis in 0..2 {
        if max[axis] <= min[axis] {
            return Err(SnowError::InvalidGeometry(
                "cover xy region has zero or negative extent".into(),
            ));
        }
        let span = max[axis] - min[axis];
        if !span.is_finite() {
            return Err(SnowError::InvalidConfig(
                "cover xy extent overflowed".into(),
            ));
        }
    }
    Ok((min, max))
}

fn cell_range(min: f64, max: f64, origin: f64, spacing: f64, n: usize) -> Option<(u32, u32)> {
    let last = (n - 1) as f64;
    let span = (max - min) / spacing;
    if !span.is_finite() {
        return Some((0, last as u32));
    }
    let lo = ((min - origin) / spacing - 0.5).floor() - 1.0;
    let hi = ((max - origin) / spacing - 0.5).ceil() + 1.0;
    if hi < 0.0 || lo > last {
        return None;
    }
    let lo_i = lo.max(0.0).min(last) as u32;
    let hi_i = hi.max(0.0).min(last) as u32;
    if lo_i > hi_i {
        None
    } else {
        Some((lo_i, hi_i))
    }
}

fn build_raster_tris(raw: &[RawTri], res: &Resolved) -> SnowResult<Vec<RasterTri>> {
    let ox = res.min[0] as f64;
    let oy = res.min[1] as f64;
    let s = res.spacing as f64;
    let mut out = Vec::new();
    for tri in raw {
        let a = tri.p[0];
        let b = tri.p[1];
        let c = tri.p[2];
        let area_xy = (b[0] - a[0]) as f64 * (c[1] - a[1]) as f64
            - (b[1] - a[1]) as f64 * (c[0] - a[0]) as f64;
        if area_xy == 0.0 || !area_xy.is_finite() {
            continue;
        }
        let (p1, p2, positive) = if area_xy > 0.0 {
            (b, c, area_xy)
        } else {
            (c, b, -area_xy)
        };
        let xmin = a[0].min(p1[0]).min(p2[0]) as f64;
        let xmax = a[0].max(p1[0]).max(p2[0]) as f64;
        let ymin = a[1].min(p1[1]).min(p2[1]) as f64;
        let ymax = a[1].max(p1[1]).max(p2[1]) as f64;
        let Some((ix0, ix1)) = cell_range(xmin, xmax, ox, s, res.cols) else {
            continue;
        };
        let Some((iy0, iy1)) = cell_range(ymin, ymax, oy, s, res.rows) else {
            continue;
        };
        let area = positive as f32;
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        out.push(RasterTri {
            x0: a[0],
            y0: a[1],
            z0: a[2],
            x1: p1[0],
            y1: p1[1],
            z1: p1[2],
            x2: p2[0],
            y2: p2[1],
            z2: p2[2],
            area,
            n: tri.n,
            recv: tri.recv,
            ix0,
            ix1,
            iy0,
            iy1,
        });
    }
    Ok(out)
}

#[inline]
fn edge_ok(e: f32, ax: f32, ay: f32, bx: f32, by: f32, tol: f32) -> bool {
    if e > tol {
        true
    } else if e < -tol {
        false
    } else {
        by > ay || (by == ay && bx < ax)
    }
}

struct RasterCtx<'a> {
    tris: &'a [RasterTri],
    ox: f32,
    oy: f32,
    s: f32,
    bad: &'a AtomicBool,
}

fn raster_rows(ctx: &RasterCtx<'_>, r0: usize, row_hits: &mut [Vec<RowHit>]) {
    let r1 = r0 + row_hits.len();
    for tri in ctx.tris {
        if ctx.bad.load(Ordering::Relaxed) {
            return;
        }
        let rs = (tri.iy0 as usize).max(r0);
        let re = ((tri.iy1 as usize) + 1).min(r1);
        if rs >= re {
            continue;
        }
        let tol = tri.area * 1e-6;
        let area64 = tri.area as f64;
        for r in rs..re {
            let py = ctx.oy + (r as f32 + 0.5) * ctx.s;
            let row_buf = &mut row_hits[r - r0];
            for i in tri.ix0..=tri.ix1 {
                let px = ctx.ox + (i as f32 + 0.5) * ctx.s;
                let e0 = (tri.x1 - tri.x0) * (py - tri.y0) - (tri.y1 - tri.y0) * (px - tri.x0);
                let e1 = (tri.x2 - tri.x1) * (py - tri.y1) - (tri.y2 - tri.y1) * (px - tri.x1);
                let e2 = (tri.x0 - tri.x2) * (py - tri.y2) - (tri.y0 - tri.y2) * (px - tri.x2);
                if edge_ok(e0, tri.x0, tri.y0, tri.x1, tri.y1, tol)
                    && edge_ok(e1, tri.x1, tri.y1, tri.x2, tri.y2, tol)
                    && edge_ok(e2, tri.x2, tri.y2, tri.x0, tri.y0, tol)
                {
                    let z64 = (e1 as f64 * tri.z0 as f64
                        + e2 as f64 * tri.z1 as f64
                        + e0 as f64 * tri.z2 as f64)
                        / area64;
                    let z = z64 as f32;
                    if !z.is_finite() {
                        ctx.bad.store(true, Ordering::Relaxed);
                        return;
                    }
                    row_buf.push(RowHit {
                        col: i,
                        z,
                        n: tri.n,
                        recv: tri.recv,
                    });
                }
            }
        }
    }
}

struct SupportBuilder<'a> {
    res: &'a Resolved,
    closed: &'a [bool],
    holds: &'a [bool],
    supports: Vec<Support>,
    hit_zs: Vec<f32>,
    solids: Vec<(f32, f32)>,
    col_max_hit: Vec<f32>,
    col_start: Vec<u32>,
    hit_z_start: Vec<u32>,
    solid_start: Vec<u32>,
    zs_buf: Vec<f32>,
}

impl<'a> SupportBuilder<'a> {
    fn new(res: &'a Resolved, closed: &'a [bool], holds: &'a [bool], ncols: usize) -> Self {
        Self {
            res,
            closed,
            holds,
            supports: Vec::new(),
            hit_zs: Vec::new(),
            solids: Vec::new(),
            col_max_hit: vec![f32::NEG_INFINITY; ncols],
            col_start: vec![0; ncols + 1],
            hit_z_start: vec![0; ncols + 1],
            solid_start: vec![0; ncols + 1],
            zs_buf: Vec::new(),
        }
    }

    fn process_column(&mut self, col: usize, raw: &[RowHit]) -> SnowResult<()> {
        self.col_start[col] = self.supports.len() as u32;
        self.hit_z_start[col] = self.hit_zs.len() as u32;
        self.solid_start[col] = self.solids.len() as u32;
        if raw.is_empty() {
            return Ok(());
        }
        let mut merged: Vec<MergedHit> = Vec::with_capacity(raw.len());
        for h in raw {
            if let Some(last) = merged.last_mut()
                && h.z - last.z < MERGE_EPS
            {
                if h.n[2].abs() > last.n[2].abs() {
                    *last = MergedHit {
                        z: h.z,
                        n: h.n,
                        recv: h.recv,
                    };
                }
                continue;
            }
            merged.push(MergedHit {
                z: h.z,
                n: h.n,
                recv: h.recv,
            });
        }
        for m in &merged {
            self.hit_zs.push(m.z);
        }
        self.col_max_hit[col] = merged.last().map_or(f32::NEG_INFINITY, |m| m.z);

        let has_closed = self.closed.iter().any(|&c| c);
        let solid_begin = self.solids.len();
        if has_closed {
            for (r, &is_closed) in self.closed.iter().enumerate() {
                if !is_closed {
                    continue;
                }
                let recv_id = r as u32;
                self.zs_buf.clear();
                for h in raw {
                    if h.recv == recv_id {
                        let distinct = self
                            .zs_buf
                            .last()
                            .is_none_or(|&last| h.z - last >= MERGE_EPS);
                        if distinct {
                            self.zs_buf.push(h.z);
                        }
                    }
                }
                let mut k = 0usize;
                while k + 1 < self.zs_buf.len() {
                    let lo = self.zs_buf[k];
                    let hi = self.zs_buf[k + 1];
                    if hi > lo {
                        self.solids.push((lo, hi));
                    }
                    k += 2;
                }
            }
        }
        let solid_end = self.solids.len();

        for (i, m) in merged.iter().enumerate() {
            let r = m.recv as usize;
            if !self.holds[r] {
                continue;
            }
            let n_up = if self.closed[r] {
                if m.n[2] <= 0.0 {
                    continue;
                }
                m.n
            } else if m.n[2] < 0.0 {
                [-m.n[0], -m.n[1], -m.n[2]]
            } else if m.n[2] > 0.0 {
                m.n
            } else {
                continue;
            };
            let nz = n_up[2].abs();
            let slope = nz.clamp(-1.0, 1.0).acos();
            if slope > self.res.max_slope_rad + 1e-6 {
                continue;
            }
            let fade = if slope <= self.res.fade_start_rad {
                1.0
            } else {
                let t = (slope - self.res.fade_start_rad)
                    / (self.res.max_slope_rad - self.res.fade_start_rad);
                1.0 - smootherstep(t)
            };
            if fade <= 0.0 {
                continue;
            }
            let ztest = m.z + INSIDE_EPS;
            let inside = self.solids[solid_begin..solid_end]
                .iter()
                .any(|&(lo, hi)| lo < ztest && ztest < hi);
            if inside {
                continue;
            }
            let mut gap = f32::INFINITY;
            for later in merged.iter().skip(i + 1) {
                if later.z > m.z + MERGE_EPS {
                    gap = later.z - m.z;
                    break;
                }
            }
            if gap < self.res.clearance_m {
                continue;
            }
            let allowed = self.res.depth_m.min(gap);
            let base_depth = allowed * fade;
            if !base_depth.is_finite() {
                return Err(SnowError::InvalidGeometry(
                    "support snow depth is not finite".into(),
                ));
            }
            if base_depth <= 0.0 {
                continue;
            }
            self.supports.push(Support {
                col: col as u32,
                layer: 0,
                z: m.z,
                n: n_up,
                base_depth,
                d: 0.0,
                sky_d: 0.0,
                out_x: 0.0,
                out_y: 0.0,
                thick: 0.0,
                free_dirs: 0,
                has_ceiling: gap.is_finite(),
            });
        }
        Ok(())
    }

    fn finish(&mut self, ncols: usize) {
        self.col_start[ncols] = self.supports.len() as u32;
        self.hit_z_start[ncols] = self.hit_zs.len() as u32;
        self.solid_start[ncols] = self.solids.len() as u32;
    }
}

#[inline]
fn find_same_layer(
    supports: &[Support],
    col_start: &[u32],
    col: usize,
    layer: u32,
) -> Option<usize> {
    let a = col_start[col] as usize;
    let b = col_start[col + 1] as usize;
    for (i, s) in supports.iter().enumerate().take(b).skip(a) {
        if s.layer == layer {
            return Some(i);
        }
    }
    None
}

fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = parent[x as usize];
    }
    x
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra == rb {
        return;
    }
    if ra < rb {
        parent[rb as usize] = ra;
    } else {
        parent[ra as usize] = rb;
    }
}

fn build_layers(
    supports: &mut [Support],
    col_start: &[u32],
    res: &Resolved,
) -> SnowResult<Vec<Vec<u32>>> {
    let n = supports.len();
    if n > u32::MAX as usize {
        return Err(SnowError::InvalidGeometry(
            "too many support samples for u32 indices".into(),
        ));
    }
    let dz_tol = res.spacing * 1e-3 + 1e-6;
    let threshold = res.spacing * res.max_tan + dz_tol;
    if !threshold.is_finite() {
        return Err(SnowError::InvalidConfig(
            "slope connectivity threshold overflowed".into(),
        ));
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for i in 0..n {
        let s = supports[i];
        let c = s.col as usize;
        let cx = c % res.cols;
        let ry = c / res.cols;
        if cx + 1 < res.cols {
            let nc = c + 1;
            let a = col_start[nc] as usize;
            let b = col_start[nc + 1] as usize;
            for (off, t) in supports[a..b].iter().enumerate() {
                if (t.z - s.z).abs() <= threshold {
                    union(&mut parent, i as u32, (a + off) as u32);
                }
            }
        }
        if ry + 1 < res.rows {
            let nc = c + res.cols;
            let a = col_start[nc] as usize;
            let b = col_start[nc + 1] as usize;
            for (off, t) in supports[a..b].iter().enumerate() {
                if (t.z - s.z).abs() <= threshold {
                    union(&mut parent, i as u32, (a + off) as u32);
                }
            }
        }
    }
    let mut root_layer = vec![u32::MAX; n];
    let mut layer_count = 0u32;
    for (i, s) in supports.iter_mut().enumerate() {
        let root = find_root(&mut parent, i as u32) as usize;
        if root_layer[root] == u32::MAX {
            root_layer[root] = layer_count;
            layer_count += 1;
        }
        s.layer = root_layer[root];
    }
    if layer_count == u32::MAX {
        return Err(SnowError::InvalidGeometry("too many snow layers".into()));
    }
    let lc = layer_count as usize;
    let mut layer_off = vec![0u32; lc + 1];
    for s in supports.iter() {
        layer_off[s.layer as usize + 1] += 1;
    }
    for i in 0..lc {
        layer_off[i + 1] += layer_off[i];
    }
    let mut cursor = layer_off[..lc].to_vec();
    let mut layer_members = vec![0u32; n];
    for (i, s) in supports.iter().enumerate() {
        let slot = cursor[s.layer as usize] as usize;
        layer_members[slot] = i as u32;
        cursor[s.layer as usize] += 1;
    }
    let mut layers = Vec::with_capacity(lc);
    for lid in 0..lc {
        let a = layer_off[lid] as usize;
        let b = layer_off[lid + 1] as usize;
        layers.push(layer_members[a..b].to_vec());
    }
    Ok(layers)
}

fn free_side(
    supports: &[Support],
    col_start: &[u32],
    col_max_hit: &[f32],
    nc: usize,
    layer: u32,
    z: f32,
) -> bool {
    find_same_layer(supports, col_start, nc, layer).is_none() && col_max_hit[nc] <= z + MERGE_EPS
}

fn compute_free_dirs(
    supports: &mut [Support],
    col_start: &[u32],
    col_max_hit: &[f32],
    res: &Resolved,
) {
    for i in 0..supports.len() {
        let s = supports[i];
        let c = s.col as usize;
        let cx = c % res.cols;
        let ry = c / res.cols;
        let mut dirs = 0u8;
        // When feathering onto surrounding terrain, the outer [min, max] border
        // is tapered smoothly by `feather_m` rather than rounded into a cliff/lip.
        let border_free = res.feather_m <= 0.0;
        if (cx == 0 && border_free)
            || (cx > 0 && free_side(supports, col_start, col_max_hit, c - 1, s.layer, s.z))
        {
            dirs |= 1;
        }
        if (cx + 1 >= res.cols && border_free)
            || (cx + 1 < res.cols
                && free_side(supports, col_start, col_max_hit, c + 1, s.layer, s.z))
        {
            dirs |= 2;
        }
        if (ry == 0 && border_free)
            || (ry > 0 && free_side(supports, col_start, col_max_hit, c - res.cols, s.layer, s.z))
        {
            dirs |= 4;
        }
        if (ry + 1 >= res.rows && border_free)
            || (ry + 1 < res.rows
                && free_side(supports, col_start, col_max_hit, c + res.cols, s.layer, s.z))
        {
            dirs |= 8;
        }
        supports[i].free_dirs = dirs;
    }
}

fn relax_from(supports: &mut [Support], idx: usize, ni: usize, w: f32) {
    let nb = supports[ni];
    let s = &mut supports[idx];
    let nd = nb.d + w;
    if nd < s.d {
        s.d = nd;
        s.out_x = nb.out_x;
        s.out_y = nb.out_y;
    }
    let ns = nb.sky_d + w;
    if ns < s.sky_d {
        s.sky_d = ns;
    }
}

fn chamfer_distances(supports: &mut [Support], col_start: &[u32], res: &Resolved) {
    for s in supports.iter_mut() {
        if s.free_dirs != 0 {
            s.d = 0.0;
            let mut dx = 0.0f32;
            let mut dy = 0.0f32;
            if s.free_dirs & 1 != 0 {
                dx -= 1.0;
            }
            if s.free_dirs & 2 != 0 {
                dx += 1.0;
            }
            if s.free_dirs & 4 != 0 {
                dy -= 1.0;
            }
            if s.free_dirs & 8 != 0 {
                dy += 1.0;
            }
            let len = (dx * dx + dy * dy).sqrt();
            if len > 0.0 {
                s.out_x = dx / len;
                s.out_y = dy / len;
            } else {
                s.out_x = 0.0;
                s.out_y = 0.0;
            }
        } else {
            s.d = f32::INFINITY;
            s.out_x = 0.0;
            s.out_y = 0.0;
        }
        s.sky_d = if s.has_ceiling { f32::INFINITY } else { 0.0 };
    }
    let ncols = res.cols * res.rows;
    let w_diag = res.spacing * std::f32::consts::SQRT_2;
    let stride = res.cols;
    for c in 0..ncols {
        let cx = c % stride;
        let ry = c / stride;
        let a = col_start[c] as usize;
        let b = col_start[c + 1] as usize;
        for idx in a..b {
            let layer = supports[idx].layer;
            if cx > 0
                && let Some(ni) = find_same_layer(supports, col_start, c - 1, layer)
            {
                relax_from(supports, idx, ni, res.spacing);
            }
            if ry > 0 {
                if cx > 0
                    && let Some(ni) = find_same_layer(supports, col_start, c - stride - 1, layer)
                {
                    relax_from(supports, idx, ni, w_diag);
                }
                if let Some(ni) = find_same_layer(supports, col_start, c - stride, layer) {
                    relax_from(supports, idx, ni, res.spacing);
                }
                if cx + 1 < stride
                    && let Some(ni) = find_same_layer(supports, col_start, c - stride + 1, layer)
                {
                    relax_from(supports, idx, ni, w_diag);
                }
            }
        }
    }
    for c in (0..ncols).rev() {
        let cx = c % stride;
        let ry = c / stride;
        let a = col_start[c] as usize;
        let b = col_start[c + 1] as usize;
        for idx in a..b {
            let layer = supports[idx].layer;
            if cx + 1 < stride
                && let Some(ni) = find_same_layer(supports, col_start, c + 1, layer)
            {
                relax_from(supports, idx, ni, res.spacing);
            }
            if ry + 1 < res.rows {
                if cx + 1 < stride
                    && let Some(ni) = find_same_layer(supports, col_start, c + stride + 1, layer)
                {
                    relax_from(supports, idx, ni, w_diag);
                }
                if let Some(ni) = find_same_layer(supports, col_start, c + stride, layer) {
                    relax_from(supports, idx, ni, res.spacing);
                }
                if cx > 0
                    && let Some(ni) = find_same_layer(supports, col_start, c + stride - 1, layer)
                {
                    relax_from(supports, idx, ni, w_diag);
                }
            }
        }
    }
}

fn compute_support_thickness(supports: &mut [Support], res: &Resolved) -> SnowResult<()> {
    let wind_speed = res.wind_speed;
    let (wux, wuy) = if wind_speed > 0.0 {
        (res.wind[0] / wind_speed, res.wind[1] / wind_speed)
    } else {
        (0.0, 0.0)
    };
    let reach = res.w_profile.max(res.spacing);
    for s in supports.iter_mut() {
        let exposure = if s.has_ceiling {
            let t = (s.sky_d / SKY_TAPER_M).clamp(0.0, 1.0);
            1.0 - res.sky_exposure * t
        } else {
            1.0
        };
        let wind_factor = if wind_speed > 0.0 {
            let fall = (1.0 - s.d / reach).clamp(0.0, 1.0);
            let dot = s.out_x * wux + s.out_y * wuy;
            (1.0 + WIND_GAIN * wind_speed * dot * fall).max(0.05)
        } else {
            1.0
        };
        let depth_local = s.base_depth * exposure * wind_factor;
        let profile = if res.w_profile > 0.0 {
            let m = ((s.d + res.overhang_m) / res.w_profile).min(1.0);
            (1.0 - (1.0 - m) * (1.0 - m)).max(0.0).sqrt()
        } else {
            1.0
        };
        let mut h = depth_local * profile;
        if res.feather_m > 0.0 && h > 0.0 {
            let c = s.col as usize;
            let cx = c % res.cols;
            let ry = c / res.cols;
            let x = res.min[0] + (cx as f32 + 0.5) * res.spacing;
            let y = res.min[1] + (ry as f32 + 0.5) * res.spacing;
            let dx = (x - res.min[0]).min(res.max[0] - x).max(0.0);
            let dy = (y - res.min[1]).min(res.max[1] - y).max(0.0);
            let w = smootherstep(dx / res.feather_m) * smootherstep(dy / res.feather_m);
            // Keep at least one particle pitch of thickness at the outer rim so
            // the resting MPM sheet stays continuous (zero holes/crumbs); the
            // mesher's `apply_boundary_skirt` finishes the exact C2 blend to z_g.
            let min_sheet = (2.0 * res.spacing).min(h);
            h = min_sheet + (h - min_sheet) * w;
        }
        if !h.is_finite() {
            return Err(SnowError::InvalidConfig("snow thickness overflowed".into()));
        }
        s.thick = h.max(0.0);
    }
    Ok(())
}

struct ColumnGeo<'a> {
    hit_z_start: &'a [u32],
    hit_zs: &'a [f32],
    solid_start: &'a [u32],
    solids: &'a [(f32, f32)],
}

fn column_open_between(col: usize, base: f32, top: f32, geo: &ColumnGeo<'_>) -> bool {
    let a = geo.hit_z_start[col] as usize;
    let b = geo.hit_z_start[col + 1] as usize;
    for &z in &geo.hit_zs[a..b] {
        if z > base + MERGE_EPS && z < top - MERGE_EPS {
            return false;
        }
    }
    let a = geo.solid_start[col] as usize;
    let b = geo.solid_start[col + 1] as usize;
    for &(lo, hi) in &geo.solids[a..b] {
        if lo < top - MERGE_EPS && hi > base + MERGE_EPS {
            return false;
        }
    }
    true
}

struct OverhangCtx<'a> {
    supports: &'a [Support],
    geo: &'a ColumnGeo<'a>,
    res: &'a Resolved,
}

impl OverhangCtx<'_> {
    fn try_cap(&self, col: usize, steps: u32, src: u32) -> Option<Cap> {
        let over = self.res.overhang_m;
        let o = (steps as f32 - 0.5) * self.res.spacing;
        if !(o >= 0.0 && o < over) {
            return None;
        }
        let ratio = o / over;
        let edge = self.supports[src as usize];
        let lip = edge.thick;
        if lip <= 0.0 {
            return None;
        }
        let lift = lip * (1.0 - (1.0 - ratio * ratio).max(0.0).sqrt());
        let base = edge.z + lift;
        let top = edge.z + lip;
        let thick = top - base;
        if thick <= 0.0 || !thick.is_finite() || !base.is_finite() || !top.is_finite() {
            return None;
        }
        if !column_open_between(col, base, top, self.geo) {
            return None;
        }
        Some(Cap {
            col: col as u32,
            base,
            thick,
        })
    }
}

struct SmoothCtx<'a> {
    cols: usize,
    rows: usize,
    token: u32,
    mark: &'a [u32],
    capmark: &'a [u32],
    cur_top: &'a [f32],
}

impl SmoothCtx<'_> {
    fn new_top(&self, c: usize, self_top: f32, base: f32) -> f32 {
        let cx = c % self.cols;
        let ry = c / self.cols;
        let mut sum = 0.0f32;
        let active = |nc: usize| -> f32 {
            if self.mark[nc] == self.token || self.capmark[nc] == self.token {
                self.cur_top[nc]
            } else {
                self_top
            }
        };
        sum += if cx > 0 { active(c - 1) } else { self_top };
        sum += if cx + 1 < self.cols {
            active(c + 1)
        } else {
            self_top
        };
        sum += if ry > 0 {
            active(c - self.cols)
        } else {
            self_top
        };
        sum += if ry + 1 < self.rows {
            active(c + self.cols)
        } else {
            self_top
        };
        let avg = sum * 0.25;
        let new = 0.5 * self_top + 0.5 * avg;
        new.max(base)
    }
}

fn neighbor_col(c: usize, dir: usize, cols: usize, rows: usize) -> Option<usize> {
    let cx = c % cols;
    let ry = c / cols;
    match dir {
        0 if cx > 0 => Some(c - 1),
        1 if cx + 1 < cols => Some(c + 1),
        2 if ry > 0 => Some(c - cols),
        3 if ry + 1 < rows => Some(c + cols),
        _ => None,
    }
}

fn grow_layers(
    supports: &mut [Support],
    layers: &[Vec<u32>],
    caps: &mut Vec<Cap>,
    res: &Resolved,
    geo: &ColumnGeo<'_>,
) -> SnowResult<()> {
    let ncols = res.cols * res.rows;
    let mut mark = vec![0u32; ncols];
    let mut capmark = vec![0u32; ncols];
    let mut cur_top = vec![0.0f32; ncols];
    let mut cur_base = vec![0.0f32; ncols];
    let mut next_top = vec![0.0f32; ncols];
    let mut queue: Vec<QEntry> = Vec::new();
    let has_overhang = res.overhang_m > 0.0;

    for (lid, members) in layers.iter().enumerate() {
        let token = u32::try_from(lid + 1)
            .map_err(|_| SnowError::InvalidGeometry("too many snow layers".into()))?;
        for &idx in members {
            let s = supports[idx as usize];
            let col = s.col as usize;
            mark[col] = token;
            cur_top[col] = s.z + s.thick;
            cur_base[col] = s.z;
        }
        let cap_begin = caps.len();
        if has_overhang {
            queue.clear();
            let octx = OverhangCtx { supports, geo, res };
            for &idx in members {
                let s = supports[idx as usize];
                if s.free_dirs == 0 {
                    continue;
                }
                for dir in 0..4 {
                    if s.free_dirs & (1 << dir) == 0 {
                        continue;
                    }
                    let c = s.col as usize;
                    let Some(nc) = neighbor_col(c, dir, res.cols, res.rows) else {
                        continue;
                    };
                    if mark[nc] == token || capmark[nc] == token {
                        continue;
                    }
                    if let Some(cap) = octx.try_cap(nc, 1, idx) {
                        caps.push(cap);
                        capmark[nc] = token;
                        cur_top[nc] = cap.base + cap.thick;
                        cur_base[nc] = cap.base;
                        queue.push(QEntry {
                            col: nc as u32,
                            steps: 1,
                            src: idx,
                        });
                    }
                }
            }
            let mut head = 0usize;
            while head < queue.len() {
                let entry = queue[head];
                head += 1;
                let Some(steps) = entry.steps.checked_add(1) else {
                    return Err(SnowError::InvalidGeometry(
                        "overhang growth step overflowed".into(),
                    ));
                };
                let c = entry.col as usize;
                for dir in 0..4 {
                    let Some(nc) = neighbor_col(c, dir, res.cols, res.rows) else {
                        continue;
                    };
                    if mark[nc] == token || capmark[nc] == token {
                        continue;
                    }
                    if let Some(cap) = octx.try_cap(nc, steps, entry.src) {
                        caps.push(cap);
                        capmark[nc] = token;
                        cur_top[nc] = cap.base + cap.thick;
                        cur_base[nc] = cap.base;
                        queue.push(QEntry {
                            col: nc as u32,
                            steps,
                            src: entry.src,
                        });
                    }
                }
            }
        }
        for _ in 0..DIFFUSION_ITERS {
            {
                let sctx = SmoothCtx {
                    cols: res.cols,
                    rows: res.rows,
                    token,
                    mark: &mark,
                    capmark: &capmark,
                    cur_top: &cur_top,
                };
                for &idx in members {
                    let col = supports[idx as usize].col as usize;
                    next_top[col] = sctx.new_top(col, cur_top[col], cur_base[col]);
                }
                for cap in &caps[cap_begin..] {
                    let col = cap.col as usize;
                    next_top[col] = sctx.new_top(col, cur_top[col], cur_base[col]);
                }
            }
            for &idx in members {
                let col = supports[idx as usize].col as usize;
                cur_top[col] = next_top[col];
            }
            for cap in &caps[cap_begin..] {
                let col = cap.col as usize;
                cur_top[col] = next_top[col];
            }
        }
        for &idx in members {
            let s = &mut supports[idx as usize];
            let col = s.col as usize;
            s.thick = (cur_top[col] - s.z).max(0.0);
        }
        for cap in &mut caps[cap_begin..] {
            let col = cap.col as usize;
            cap.thick = (cur_top[col] - cap.base).max(0.0);
        }
    }
    Ok(())
}

#[inline]
fn lattice_hash(ix: u32, iy: u32, seed: u32) -> f32 {
    let mut x = ix.wrapping_mul(0x9e37_79b1)
        ^ iy.wrapping_mul(0x85eb_ca77)
        ^ seed.wrapping_mul(0xc2b2_ae3d);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn value_noise(x: f32, y: f32, scale: f32, seed: u32) -> f32 {
    let sx = x / scale;
    let sy = y / scale;
    let xf = sx.floor();
    let yf = sy.floor();
    let ix = xf as i64 as u32;
    let iy = yf as i64 as u32;
    let tx = sx - xf;
    let ty = sy - yf;
    let u = tx * tx * (3.0 - 2.0 * tx);
    let v = ty * ty * (3.0 - 2.0 * ty);
    let v00 = lattice_hash(ix, iy, seed);
    let v10 = lattice_hash(ix.wrapping_add(1), iy, seed);
    let v01 = lattice_hash(ix, iy.wrapping_add(1), seed);
    let v11 = lattice_hash(ix.wrapping_add(1), iy.wrapping_add(1), seed);
    let a = v00 + (v10 - v00) * u;
    let b = v01 + (v11 - v01) * u;
    a + (b - a) * v
}

#[inline]
fn particle_count(h: f32, spacing: f32) -> Option<usize> {
    if !h.is_finite() || h <= 0.0 {
        return None;
    }
    let n = (h as f64 / spacing as f64).ceil();
    if !n.is_finite() || n > usize::MAX as f64 {
        return None;
    }
    Some((n as usize).max(1))
}

#[inline]
fn noise_factor(noise_col: &[f32], mean: f32, undulation: f32, c: usize) -> f32 {
    if undulation > 0.0 {
        (1.0 + undulation * (noise_col[c] - mean)).max(0.0)
    } else {
        1.0
    }
}

#[inline]
fn visit_stacks(
    c: usize,
    col_start: &[u32],
    supports: &[Support],
    cap_off: &[u32],
    caps: &[Cap],
    mut f: impl FnMut(f32, f32),
) {
    let mut i = col_start[c] as usize;
    let i_end = col_start[c + 1] as usize;
    let mut j = cap_off[c] as usize;
    let j_end = cap_off[c + 1] as usize;
    while i < i_end || j < j_end {
        let take_support = if i >= i_end {
            false
        } else if j >= j_end {
            true
        } else {
            supports[i].z <= caps[j].base
        };
        if take_support {
            let s = supports[i];
            i += 1;
            if s.thick > 0.0 {
                f(s.z, s.thick);
            }
        } else {
            let cap = caps[j];
            j += 1;
            if cap.thick > 0.0 {
                f(cap.base, cap.thick);
            }
        }
    }
}

#[inline]
fn hash_particle(seed: u32, col: u32, k: u32, axis: u32) -> f32 {
    let mut x = seed
        ^ col.wrapping_mul(0x9e37_79b1)
        ^ k.wrapping_mul(0x85eb_ca77)
        ^ axis.wrapping_mul(0xc2b2_ae3d);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32 / u32::MAX as f32) * 2.0 - 1.0
}

#[derive(Clone, Copy)]
struct EmitCtx<'a> {
    res: &'a Resolved,
    spacing: f32,
    cols: usize,
    col_start: &'a [u32],
    supports: &'a [Support],
    cap_off: &'a [u32],
    caps: &'a [Cap],
    noise_col: &'a [f32],
    noise_mean: f32,
}

fn emit_row(ctx: &EmitCtx<'_>, row: usize, slice: &mut [SnowParticle]) {
    let res = ctx.res;
    let amp = res.grain * 0.35 * ctx.spacing;
    let y0 = res.min[1] + (row as f32 + 0.5) * ctx.spacing;
    let row_base = row * ctx.cols;
    let mut out_idx = 0usize;
    for cx in 0..ctx.cols {
        let c = row_base + cx;
        let factor = noise_factor(ctx.noise_col, ctx.noise_mean, res.undulation, c);
        if factor <= 0.0 {
            continue;
        }
        let x0 = res.min[0] + (cx as f32 + 0.5) * ctx.spacing;
        visit_stacks(
            c,
            ctx.col_start,
            ctx.supports,
            ctx.cap_off,
            ctx.caps,
            |base, thick| {
                let h = thick * factor;
                if h <= 0.0 {
                    return;
                }
                let n = particle_count(h, ctx.spacing)
                    .expect("particle count validated before emission");
                let top = base + h;
                // Anchor the uppermost 1-2 layers strictly to `top` at full
                // `spacing` pitch and `fill = 1.0`, absorbing the fractional
                // remainder across the lower layers. This keeps total column
                // mass exact (`sum(fill) * spacing == h`), keeps every lower
                // `fill > 0.5`, and prevents any step jump in the top surface
                // when `h` crosses an integer multiple of `spacing`.
                let anchored = if n >= 4 {
                    2usize
                } else if n == 3 {
                    1usize
                } else {
                    0usize
                };
                let lower = n - anchored;
                let h_lower = h - anchored as f32 * ctx.spacing;
                let pitch_lo = h_lower / lower as f32;
                let fill_lo = (h_lower / (lower as f32 * ctx.spacing)).clamp(0.0, 1.0);
                for k in 0..n {
                    let mut x = x0;
                    let mut y = y0;
                    let (mut z, fill) = if k < lower {
                        (base + (k as f32 + 0.5) * pitch_lo, fill_lo)
                    } else {
                        let from_top = (n - 1 - k) as f32;
                        (top - (from_top + 0.5) * ctx.spacing, 1.0)
                    };
                    // Leave the bottom layer and the top 3 layers (within the
                    // mesher's surface kernel support) unjittered so untouched
                    // slopes represent a mathematically smooth surface.
                    if amp > 0.0 && k >= 1 && k + 3 < n {
                        let col_id = c as u32;
                        let ku = k as u32;
                        x += hash_particle(res.seed, col_id, ku, 0) * amp;
                        y += hash_particle(res.seed, col_id, ku, 1) * amp;
                        z = (z + hash_particle(res.seed, col_id, ku, 2) * amp).clamp(base, top);
                    }
                    let overburden = (top - z).max(0.0);
                    slice[out_idx] = SnowParticle {
                        position: [x, y, z],
                        fill,
                        velocity: [0.0; 3],
                        material: res.material,
                        compaction: 0.0,
                        damage: 0.0,
                        overburden,
                        reserved: 0,
                    };
                    out_idx += 1;
                }
            },
        );
    }
    debug_assert_eq!(out_idx, slice.len());
}

fn build(
    receivers: &[Receiver<'_>],
    cfg: &CoverConfig,
    spacing_m: f32,
    emit_particles: bool,
    emit_skirt: bool,
) -> SnowResult<(Vec<SnowParticle>, CoverTop, Option<CoverSkirt>)> {
    let mut res = resolve_config(cfg, spacing_m)?;
    let (raw_tris, closed, holds, geo_lo, geo_hi) = build_geometry(receivers, cfg, spacing_m)?;
    let (min, max) = resolve_bounds(cfg, geo_lo, geo_hi)?;
    res.min = min;
    res.max = max;
    for axis in 0..2 {
        let span = (max[axis] - min[axis]) as f64;
        let cells = (span / spacing_m as f64).ceil();
        if !cells.is_finite() || cells < 1.0 || cells > usize::MAX as f64 {
            return Err(SnowError::InvalidGeometry(
                "lattice column count overflowed".into(),
            ));
        }
        let count = cells as usize;
        if axis == 0 {
            res.cols = count;
        } else {
            res.rows = count;
        }
    }
    let ncols = res
        .cols
        .checked_mul(res.rows)
        .ok_or_else(|| SnowError::InvalidGeometry("lattice cell count overflowed".into()))?;
    if ncols > u32::MAX as usize {
        return Err(SnowError::InvalidGeometry(
            "lattice has too many columns for u32 indices".into(),
        ));
    }
    res.spacing = spacing_m;

    let raster_tris = build_raster_tris(&raw_tris, &res)?;
    drop(raw_tris);

    let mut row_hits: Vec<Vec<RowHit>> = Vec::new();
    row_hits
        .try_reserve_exact(res.rows)
        .map_err(|_| SnowError::InvalidGeometry("cannot allocate lattice rows".into()))?;
    row_hits.resize_with(res.rows, Vec::new);
    let bad = AtomicBool::new(false);
    let rctx = RasterCtx {
        tris: &raster_tris,
        ox: res.min[0],
        oy: res.min[1],
        s: spacing_m,
        bad: &bad,
    };
    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(res.rows.max(1));
    let rows_per = res.rows.div_ceil(threads).max(1);
    thread::scope(|scope| {
        for (chunk_idx, chunk) in row_hits.chunks_mut(rows_per).enumerate() {
            let r0 = chunk_idx * rows_per;
            let ctx = &rctx;
            scope.spawn(move || {
                raster_rows(ctx, r0, chunk);
            });
        }
    });
    if bad.load(Ordering::Relaxed) {
        return Err(SnowError::InvalidGeometry(
            "surface height overflowed while rasterising a triangle".into(),
        ));
    }
    drop(raster_tris);

    let mut total_raw: usize = 0;
    for row in &row_hits {
        total_raw = total_raw
            .checked_add(row.len())
            .ok_or_else(|| SnowError::InvalidGeometry("surface hit count overflowed".into()))?;
    }
    if total_raw == 0 {
        return Err(SnowError::InvalidGeometry(
            "no triangle covers any lattice column in the requested xy region".into(),
        ));
    }
    if total_raw > u32::MAX as usize {
        return Err(SnowError::InvalidGeometry(
            "too many surface hits for u32 indices".into(),
        ));
    }

    let mut builder = SupportBuilder::new(&res, &closed, &holds, ncols);
    for (r, row) in row_hits.iter_mut().enumerate() {
        let mut hits = std::mem::take(row);
        hits.sort_by(|a, b| a.col.cmp(&b.col).then_with(|| a.z.total_cmp(&b.z)));
        let mut ptr = 0usize;
        let row_base = r * res.cols;
        for cx in 0..res.cols {
            let start = ptr;
            while ptr < hits.len() && hits[ptr].col == cx as u32 {
                ptr += 1;
            }
            builder.process_column(row_base + cx, &hits[start..ptr])?;
        }
    }
    drop(row_hits);
    builder.finish(ncols);
    let SupportBuilder {
        mut supports,
        hit_zs,
        solids,
        col_max_hit,
        col_start,
        hit_z_start,
        solid_start,
        ..
    } = builder;
    if supports.is_empty() {
        return Err(SnowError::InvalidGeometry(
            "no up-facing snow-receiving support samples (check holds_snow, max_slope_deg, clearance_m and bounds)"
                .into(),
        ));
    }

    let layers = build_layers(&mut supports, &col_start, &res)?;
    compute_free_dirs(&mut supports, &col_start, &col_max_hit, &res);
    chamfer_distances(&mut supports, &col_start, &res);
    compute_support_thickness(&mut supports, &res)?;

    let mut caps: Vec<Cap> = Vec::new();
    {
        let geo = ColumnGeo {
            hit_z_start: &hit_z_start,
            hit_zs: &hit_zs,
            solid_start: &solid_start,
            solids: &solids,
        };
        grow_layers(&mut supports, &layers, &mut caps, &res, &geo)?;
    }
    drop(layers);
    drop(hit_z_start);
    drop(hit_zs);
    drop(solid_start);
    drop(solids);
    drop(col_max_hit);
    drop(closed);
    drop(holds);

    if caps.len() > u32::MAX as usize {
        return Err(SnowError::InvalidGeometry(
            "too many overhang cap columns for u32 indices".into(),
        ));
    }
    caps.sort_by(|a, b| a.col.cmp(&b.col).then_with(|| a.base.total_cmp(&b.base)));
    let mut cap_off = vec![0u32; ncols + 1];
    for cap in &caps {
        cap_off[cap.col as usize + 1] += 1;
    }
    for c in 0..ncols {
        cap_off[c + 1] += cap_off[c];
    }

    let mut noise_col = vec![0.0f32; ncols];
    let mut noise_mean = 0.0f32;
    if res.undulation > 0.0 {
        for r in 0..res.rows {
            let y = res.min[1] + (r as f32 + 0.5) * spacing_m;
            let row_base = r * res.cols;
            for cx in 0..res.cols {
                let x = res.min[0] + (cx as f32 + 0.5) * spacing_m;
                noise_col[row_base + cx] = value_noise(x, y, res.undulation_scale_m, res.seed);
            }
        }
        let mut sum = 0.0f64;
        let mut count = 0u64;
        for c in 0..ncols {
            let mut active = false;
            for s in &supports[col_start[c] as usize..col_start[c + 1] as usize] {
                if s.thick > 0.0 {
                    active = true;
                    break;
                }
            }
            if !active {
                for cap in &caps[cap_off[c] as usize..cap_off[c + 1] as usize] {
                    if cap.thick > 0.0 {
                        active = true;
                        break;
                    }
                }
            }
            if active {
                sum += noise_col[c] as f64;
                count += 1;
            }
        }
        if count > 0 {
            noise_mean = (sum / count as f64) as f32;
        }
    }

    let mut heights = vec![f32::NEG_INFINITY; ncols];
    let mut offsets = if emit_particles {
        vec![0usize; ncols + 1]
    } else {
        Vec::new()
    };
    let mut total_particles = 0usize;
    let mut any_snow = false;
    for c in 0..ncols {
        let factor = noise_factor(&noise_col, noise_mean, res.undulation, c);
        let mut col_count = 0usize;
        let mut col_top = f32::NEG_INFINITY;
        let mut bad_count = false;
        visit_stacks(c, &col_start, &supports, &cap_off, &caps, |base, thick| {
            let h = thick * factor;
            if h <= 0.0 {
                return;
            }
            let Some(n) = particle_count(h, spacing_m) else {
                bad_count = true;
                return;
            };
            let Some(next) = col_count.checked_add(n) else {
                bad_count = true;
                return;
            };
            let top = base + h;
            if !top.is_finite() {
                bad_count = true;
                return;
            }
            col_count = next;
            if top > col_top {
                col_top = top;
            }
        });
        if bad_count {
            return Err(SnowError::InvalidGeometry(
                "snow particle count overflowed".into(),
            ));
        }
        heights[c] = col_top;
        if col_top.is_finite() {
            any_snow = true;
        }
        if emit_particles {
            total_particles = total_particles.checked_add(col_count).ok_or_else(|| {
                SnowError::InvalidGeometry("snow particle count overflowed".into())
            })?;
            offsets[c + 1] = total_particles;
        }
    }
    if !any_snow {
        return Err(SnowError::InvalidGeometry(
            "snow cover is empty: all supports are shielded from sky or faded to zero".into(),
        ));
    }
    if !emit_particles {
        let top = CoverTop {
            min: res.min,
            max: [
                res.min[0] + res.cols as f32 * spacing_m,
                res.min[1] + res.rows as f32 * spacing_m,
            ],
            spacing_m,
            cols: res.cols,
            rows: res.rows,
            heights,
        };
        return Ok((Vec::new(), top, None));
    }

    let blank = SnowParticle {
        position: [0.0; 3],
        fill: 0.0,
        velocity: [0.0; 3],
        material: res.material,
        compaction: 0.0,
        damage: 0.0,
        overburden: 0.0,
        reserved: 0,
    };
    let mut particles: Vec<SnowParticle> = Vec::new();
    particles.try_reserve_exact(total_particles).map_err(|_| {
        SnowError::InvalidGeometry(format!(
            "cannot allocate {total_particles} particles for snow cover"
        ))
    })?;
    particles.resize(total_particles, blank);
    {
        let mut rest = particles.as_mut_slice();
        let mut row_slices: Vec<&mut [SnowParticle]> = Vec::with_capacity(res.rows);
        for r in 0..res.rows {
            let len = offsets[(r + 1) * res.cols] - offsets[r * res.cols];
            let (head, tail) = rest.split_at_mut(len);
            row_slices.push(head);
            rest = tail;
        }
        let ectx = EmitCtx {
            res: &res,
            spacing: spacing_m,
            cols: res.cols,
            col_start: &col_start,
            supports: &supports,
            cap_off: &cap_off,
            caps: &caps,
            noise_col: &noise_col,
            noise_mean,
        };
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(res.rows.max(1));
        let rows_per = res.rows.div_ceil(threads).max(1);
        thread::scope(|scope| {
            for (chunk_idx, chunk) in row_slices.chunks_mut(rows_per).enumerate() {
                let r0 = chunk_idx * rows_per;
                let ctx = &ectx;
                scope.spawn(move || {
                    for (local, slice) in chunk.iter_mut().enumerate() {
                        emit_row(ctx, r0 + local, slice);
                    }
                });
            }
        });
    }
    let skirt = if emit_skirt && res.feather_m > 0.0 {
        let mut ground_z = vec![f32::NEG_INFINITY; ncols];
        let mut ground_n = vec![[0.0, 0.0, 1.0]; ncols];
        for c in 0..ncols {
            let a = col_start[c] as usize;
            let b = col_start[c + 1] as usize;
            if a < b {
                // Supports within a column are sorted by ascending z; index `a`
                // is the underlying ground surface (below any elevated props).
                let s = supports[a];
                ground_z[c] = s.z;
                ground_n[c] = s.n;
            }
        }
        Some(CoverSkirt {
            min: res.min,
            max: res.max,
            feather_m: res.feather_m,
            depth_m: res.depth_m,
            spacing_m,
            cols: res.cols,
            rows: res.rows,
            ground_z,
            ground_n,
        })
    } else {
        None
    };
    let top = CoverTop {
        min: res.min,
        max: [
            res.min[0] + res.cols as f32 * spacing_m,
            res.min[1] + res.rows as f32 * spacing_m,
        ],
        spacing_m,
        cols: res.cols,
        rows: res.rows,
        heights,
    };
    Ok((particles, top, skirt))
}

/// Sample resting snow cover on the receivers as MPM particles.
pub fn sample_cover(
    receivers: &[Receiver<'_>],
    cfg: &CoverConfig,
    spacing_m: f32,
) -> SnowResult<Vec<SnowParticle>> {
    build(receivers, cfg, spacing_m, true, false).map(|(particles, _, _)| particles)
}

/// Sample resting snow cover and, when `cfg.feather_m > 0.0`, return the
/// receiver [`CoverSkirt`] used to blend the meshed outer perimeter seamlessly
/// onto surrounding static terrain.
pub fn sample_cover_with_skirt(
    receivers: &[Receiver<'_>],
    cfg: &CoverConfig,
    spacing_m: f32,
) -> SnowResult<(Vec<SnowParticle>, Option<CoverSkirt>)> {
    build(receivers, cfg, spacing_m, true, true).map(|(particles, _, skirt)| (particles, skirt))
}

/// Debug heightfield of the highest snow surface per lattice column.
pub fn cover_top(
    receivers: &[Receiver<'_>],
    cfg: &CoverConfig,
    spacing_m: f32,
) -> SnowResult<CoverTop> {
    build(receivers, cfg, spacing_m, false, false).map(|(_, top, _)| top)
}
#[cfg(test)]
mod tests {
    use super::*;

    fn plane_quad(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v = vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
        let t = vec![[0, 1, 2], [0, 2, 3]];
        (v, t)
    }

    fn box_mesh(
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v = vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        let t = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (v, t)
    }

    fn sphere_mesh(
        center: [f32; 3],
        radius: f32,
        lat: usize,
        lon: usize,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut v = Vec::new();
        v.push([center[0], center[1], center[2] + radius]);
        for i in 1..lat {
            let theta = std::f32::consts::PI * i as f32 / lat as f32;
            let st = theta.sin();
            let ct = theta.cos();
            for j in 0..lon {
                let phi = std::f32::consts::TAU * j as f32 / lon as f32;
                v.push([
                    center[0] + radius * st * phi.cos(),
                    center[1] + radius * st * phi.sin(),
                    center[2] + radius * ct,
                ]);
            }
        }
        let bottom = v.len() as u32;
        v.push([center[0], center[1], center[2] - radius]);
        let ring = |i: usize, j: usize| -> u32 { (1 + (i - 1) * lon + j % lon) as u32 };
        let mut t = Vec::new();
        for j in 0..lon {
            t.push([0, ring(1, j), ring(1, j + 1)]);
        }
        for i in 1..lat - 1 {
            for j in 0..lon {
                let u = ring(i, j);
                let un = ring(i, j + 1);
                let l = ring(i + 1, j);
                let ln = ring(i + 1, j + 1);
                t.push([u, l, ln]);
                t.push([u, ln, un]);
            }
        }
        for j in 0..lon {
            t.push([bottom, ring(lat - 1, j + 1), ring(lat - 1, j)]);
        }
        (v, t)
    }

    fn top_at(top: &CoverTop, x: f32, y: f32) -> Option<f32> {
        let ix = ((x - top.min[0]) / top.spacing_m - 0.5).round();
        let iy = ((y - top.min[1]) / top.spacing_m - 0.5).round();
        if ix < 0.0 || iy < 0.0 || ix as usize >= top.cols || iy as usize >= top.rows {
            return None;
        }
        let h = top.heights[iy as usize * top.cols + ix as usize];
        h.is_finite().then_some(h)
    }

    #[test]
    fn flat_plane_mass_matches_area_times_depth() {
        let (v, t) = plane_quad(-4.0, 4.0, -4.0, 4.0, 0.0);
        let receivers = [Receiver {
            vertices: &v,
            triangles: &t,
            holds_snow: true,
        }];
        for (depth, spacing) in [(0.0005f32, 0.01f32), (0.02, 0.01), (0.3, 0.03), (1.2, 0.04)] {
            let cfg = CoverConfig {
                depth_m: depth,
                ..Default::default()
            };
            let particles = sample_cover(&receivers, &cfg, spacing).expect("flat plane cover");
            let margin = 1.275 * depth + 4.0 * spacing;
            let inner = 8.0 - 2.0 * margin;
            let mut volume = 0.0f64;
            for p in &particles {
                let x = p.position[0];
                let y = p.position[1];
                if x > -4.0 + margin && x < 4.0 - margin && y > -4.0 + margin && y < 4.0 - margin {
                    volume += p.fill as f64;
                }
            }
            volume *= (spacing as f64).powi(3);
            let expected = (inner * inner) as f64 * depth as f64;
            let rel = (volume - expected).abs() / expected;
            assert!(
                rel < 0.02,
                "depth {depth}: mass {volume} vs {expected}, rel {rel}"
            );
        }
    }

    #[test]
    fn sphere_gets_top_cap_only() {
        let (v, t) = sphere_mesh([0.0, 0.0, 1.0], 1.0, 16, 32);
        let receivers = [Receiver {
            vertices: &v,
            triangles: &t,
            holds_snow: true,
        }];
        let cfg = CoverConfig {
            depth_m: 0.05,
            ..Default::default()
        };
        let particles = sample_cover(&receivers, &cfg, 0.02).expect("sphere cover");
        assert!(!particles.is_empty());
        let mut max_z = f32::NEG_INFINITY;
        for p in &particles {
            let r2 = p.position[0] * p.position[0] + p.position[1] * p.position[1];
            assert!(r2 < 0.90 * 0.90, "snow on sphere side at r2 {r2}");
            assert!(
                p.position[2] > 1.5,
                "snow below sphere cap at z {}",
                p.position[2]
            );
            let top = p.position[2] + p.overburden;
            max_z = max_z.max(top);
        }
        assert!(max_z > 2.01, "top cap top {max_z}");
    }

    #[test]
    fn table_over_floor_both_receive_with_taper() {
        let (fv, ft) = plane_quad(-2.0, 2.0, -2.0, 2.0, 0.0);
        let (tv, tt) = box_mesh(-0.5, 0.5, -0.6, 0.6, 0.7, 0.74);
        let receivers = [
            Receiver {
                vertices: &fv,
                triangles: &ft,
                holds_snow: true,
            },
            Receiver {
                vertices: &tv,
                triangles: &tt,
                holds_snow: true,
            },
        ];
        let cfg = CoverConfig {
            depth_m: 0.05,
            ..Default::default()
        };
        let particles = sample_cover(&receivers, &cfg, 0.02).expect("table cover");
        let mut table_snow = 0usize;
        let mut center_floor = f32::NEG_INFINITY;
        let mut edge_floor = f32::NEG_INFINITY;
        let mut outer_floor = f32::NEG_INFINITY;
        for p in &particles {
            let (x, y, z) = (p.position[0], p.position[1], p.position[2]);
            let top = z + p.overburden;
            if z > 0.74 {
                table_snow += 1;
            } else if z < 0.5 {
                if x.abs() < 0.12 && y.abs() < 0.12 {
                    center_floor = center_floor.max(top);
                }
                if x > 0.36 && x < 0.5 && y.abs() < 0.12 {
                    edge_floor = edge_floor.max(top);
                }
                if x > 1.0 && y.abs() < 0.12 {
                    outer_floor = outer_floor.max(top);
                }
            }
        }
        assert!(table_snow > 0, "table top bare");
        assert!(center_floor > 0.0, "floor under table center bare");
        assert!(
            edge_floor > center_floor * 1.2,
            "no taper: edge {edge_floor}, center {center_floor}"
        );
        assert!(
            outer_floor > center_floor,
            "outer floor {outer_floor} vs center {center_floor}"
        );
    }

    #[test]
    fn two_slats_bridge_gap() {
        let (lv, lt) = box_mesh(-0.2, -0.03, -0.5, 0.5, 0.6, 0.8);
        let (rv, rt) = box_mesh(0.03, 0.2, -0.5, 0.5, 0.6, 0.8);
        let receivers = [
            Receiver {
                vertices: &lv,
                triangles: &lt,
                holds_snow: true,
            },
            Receiver {
                vertices: &rv,
                triangles: &rt,
                holds_snow: true,
            },
        ];
        let cfg = CoverConfig {
            depth_m: 0.2,
            ..Default::default()
        };
        let top = cover_top(&receivers, &cfg, 0.01).expect("slat cover");
        let mut bridged_cols = 0usize;
        for k in 0..6 {
            let x = -0.025 + k as f32 * 0.01;
            let h = top_at(&top, x, 0.005).expect("bridged gap column bare");
            assert!(h > 0.85, "gap column x {x} snow top {h}");
            bridged_cols += 1;
        }
        assert_eq!(bridged_cols, 6);
    }

    #[test]
    fn wall_abutment_keeps_full_height() {
        let (fv, ft) = plane_quad(-2.0, 2.0, -2.0, 2.0, 0.0);
        let (wv, wt) = box_mesh(0.0, 0.2, -0.5, 0.5, 0.0, 1.0);
        let receivers = [
            Receiver {
                vertices: &fv,
                triangles: &ft,
                holds_snow: true,
            },
            Receiver {
                vertices: &wv,
                triangles: &wt,
                holds_snow: true,
            },
        ];
        let cfg = CoverConfig {
            depth_m: 0.1,
            undulation: 0.0,
            ..Default::default()
        };
        let top = cover_top(&receivers, &cfg, 0.05).expect("wall cover");
        let near_wall = top_at(&top, -0.025, 0.025).expect("ground at wall bare");
        let open_edge = top_at(&top, -1.975, 0.025).expect("open edge bare");
        assert!(
            (near_wall - 0.1).abs() < 1e-3,
            "wall abutment rounded: {near_wall}"
        );
        assert!(open_edge < 0.09, "open edge did not round: {open_edge}");
    }

    #[test]
    fn steep_roof_stays_bare() {
        let slope = 70.0f32.to_radians();
        let z0 = -slope.tan();
        let z1 = slope.tan();
        let v = vec![
            [-1.0, -1.0, z0],
            [1.0, -1.0, z1],
            [1.0, 1.0, z1],
            [-1.0, 1.0, z0],
        ];
        let t = vec![[0, 1, 2], [0, 2, 3]];
        let receivers = [Receiver {
            vertices: &v,
            triangles: &t,
            holds_snow: true,
        }];
        let cfg = CoverConfig {
            depth_m: 0.05,
            ..Default::default()
        };
        let err = sample_cover(&receivers, &cfg, 0.05).expect_err("steep roof got snow");
        match err {
            SnowError::InvalidGeometry(msg) => assert!(!msg.is_empty()),
            other => panic!("unexpected error {other}"),
        }
    }

    #[test]
    fn cover_is_deterministic() {
        let (fv, ft) = plane_quad(-1.5, 1.5, -1.5, 1.5, 0.0);
        let (tv, tt) = box_mesh(-0.3, 0.3, -0.3, 0.3, 0.5, 0.54);
        let receivers = [
            Receiver {
                vertices: &fv,
                triangles: &ft,
                holds_snow: true,
            },
            Receiver {
                vertices: &tv,
                triangles: &tt,
                holds_snow: true,
            },
        ];
        let cfg = CoverConfig {
            depth_m: 0.08,
            seed: 7,
            wind: [2.0, -1.0],
            ..Default::default()
        };
        let a = sample_cover(&receivers, &cfg, 0.03).expect("first bake");
        let b = sample_cover(&receivers, &cfg, 0.03).expect("second bake");
        assert_eq!(a, b);
        let ta = cover_top(&receivers, &cfg, 0.03).expect("first top");
        let tb = cover_top(&receivers, &cfg, 0.03).expect("second top");
        assert_eq!(ta, tb);
    }

    #[test]
    fn a_million_columns_at_one_cm() {
        let (v, t) = plane_quad(-5.0, 5.0, -5.0, 5.0, 0.0);
        let receivers = [Receiver {
            vertices: &v,
            triangles: &t,
            holds_snow: true,
        }];
        let cfg = CoverConfig {
            depth_m: 0.1,
            min: [-5.0, -5.0],
            max: [5.0, 5.0],
            ..Default::default()
        };
        let particles = sample_cover(&receivers, &cfg, 0.01).expect("large cover");
        assert!(particles.len() > 9_000_000, "{}", particles.len());
    }
}
