//! Procedural textures, curve mapping, color ramp, and color mix helpers for
//! the Geometry Nodes interpreter, matching Blender 5.3 math.

use super::node_noise::{
    fractal_distorted, hash1, hash2, hash3, hash4, uint_to_float_01,
};
use anyhow::{Context, Result};
use ba_data_abi::blend::Blend;
use std::f32::consts::PI;

#[inline]
fn hash_int_to_f(x: i32) -> f32 {
    uint_to_float_01(hash1(x as u32))
}

#[inline]
fn hash_int2_to_f2(x: i32, y: i32) -> [f32; 2] {
    [
        uint_to_float_01(hash2(x as u32, y as u32)),
        uint_to_float_01(hash3(x as u32, y as u32, 1)),
    ]
}

#[inline]
fn hash_int3_to_f3(x: i32, y: i32, z: i32) -> [f32; 3] {
    [
        uint_to_float_01(hash3(x as u32, y as u32, z as u32)),
        uint_to_float_01(hash4(x as u32, y as u32, z as u32, 1)),
        uint_to_float_01(hash4(x as u32, y as u32, z as u32, 2)),
    ]
}

#[inline]
fn hash_int4_to_f4(x: i32, y: i32, z: i32, w: i32) -> [f32; 4] {
    let h = hash4(x as u32, y as u32, z as u32, w as u32);
    [
        uint_to_float_01(h),
        uint_to_float_01(hash2(h, 1)),
        uint_to_float_01(hash2(h, 2)),
        uint_to_float_01(hash2(h, 3)),
    ]
}

#[inline]
fn hash_cell_color(dim: usize, c: [i32; 4]) -> [f32; 3] {
    match dim {
        1 => [
            uint_to_float_01(hash1(c[0] as u32)),
            uint_to_float_01(hash2(c[0] as u32, 1)),
            uint_to_float_01(hash2(c[0] as u32, 2)),
        ],
        2 => [
            uint_to_float_01(hash2(c[0] as u32, c[1] as u32)),
            uint_to_float_01(hash3(c[0] as u32, c[1] as u32, 1)),
            uint_to_float_01(hash3(c[0] as u32, c[1] as u32, 2)),
        ],
        3 => hash_int3_to_f3(c[0], c[1], c[2]),
        _ => {
            let v = hash_int4_to_f4(c[0], c[1], c[2], c[3]);
            [v[0], v[1], v[2]]
        }
    }
}

#[inline]
fn hash_cell_offset(dim: usize, c: [i32; 4]) -> [f32; 4] {
    match dim {
        1 => [hash_int_to_f(c[0]), 0.0, 0.0, 0.0],
        2 => {
            let v = hash_int2_to_f2(c[0], c[1]);
            [v[0], v[1], 0.0, 0.0]
        }
        3 => {
            let v = hash_int3_to_f3(c[0], c[1], c[2]);
            [v[0], v[1], v[2], 0.0]
        }
        _ => hash_int4_to_f4(c[0], c[1], c[2], c[3]),
    }
}

#[inline]
fn voronoi_metric(dim: usize, a: [f32; 4], b: [f32; 4], metric: i32, exponent: f32) -> f32 {
    if dim == 1 {
        return (b[0] - a[0]).abs();
    }
    match metric {
        // EUCLIDEAN
        0 => {
            let mut s = 0.0f32;
            for i in 0..dim {
                let d = b[i] - a[i];
                s += d * d;
            }
            s.sqrt()
        }
        // MANHATTAN
        1 => {
            let mut s = 0.0f32;
            for i in 0..dim {
                s += (b[i] - a[i]).abs();
            }
            s
        }
        // CHEBYCHEV
        2 => {
            let mut m = 0.0f32;
            for i in 0..dim {
                m = m.max((b[i] - a[i]).abs());
            }
            m
        }
        // MINKOWSKI
        _ => {
            let exp = exponent.max(1e-6);
            let mut s = 0.0f32;
            for i in 0..dim {
                s += (b[i] - a[i]).abs().powf(exp);
            }
            s.powf(1.0 / exp)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct VoronoiOut {
    pub distance: f32,
    pub color: [f32; 4],
    pub position: [f32; 4],
    pub radius: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct VoronoiParams {
    pub dim: usize,
    pub feature: i32,
    pub metric: i32,
    pub normalize: bool,
    pub exponent: f32,
    pub smoothness: f32,
    pub randomness: f32,
}

fn voronoi_single(coord: [f32; 4], p: VoronoiParams) -> VoronoiOut {
    let dim = p.dim.clamp(1, 4);
    let rand = p.randomness.clamp(0.0, 1.0);
    let mut cell = [0i32; 4];
    let mut local = [0.0f32; 4];
    for i in 0..dim {
        let fl = coord[i].floor();
        cell[i] = fl as i32;
        local[i] = coord[i] - fl;
    }

    let r_range = if p.feature == 2 { 2 } else { 1 };
    let rx = -r_range..=r_range;
    let ry = if dim >= 2 { -r_range..=r_range } else { 0..=0 };
    let rz = if dim >= 3 { -r_range..=r_range } else { 0..=0 };
    let rw = if dim >= 4 { -r_range..=r_range } else { 0..=0 };

    match p.feature {
        // F1 (0) or F2 (1)
        0 | 1 => {
            let mut d1 = f32::MAX;
            let mut d2 = f32::MAX;
            let mut p1 = [0.0f32; 4];
            let mut p2 = [0.0f32; 4];
            let mut o1 = [0i32; 4];
            let mut o2 = [0i32; 4];
            for dw in rw {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            let off = [dx, dy, dz, dw];
                            let c = [
                                cell[0].wrapping_add(dx),
                                cell[1].wrapping_add(dy),
                                cell[2].wrapping_add(dz),
                                cell[3].wrapping_add(dw),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut pt = [0.0f32; 4];
                            for i in 0..dim {
                                pt[i] = off[i] as f32 + h[i] * rand;
                            }
                            let d = voronoi_metric(dim, pt, local, p.metric, p.exponent);
                            if d < d1 {
                                d2 = d1;
                                p2 = p1;
                                o2 = o1;
                                d1 = d;
                                p1 = pt;
                                o1 = c;
                            } else if d < d2 {
                                d2 = d;
                                p2 = pt;
                                o2 = c;
                            }
                        }
                    }
                }
            }
            let (dist, pt, oc) = if p.feature == 0 {
                (d1, p1, o1)
            } else {
                (d2, p2, o2)
            };
            let col = hash_cell_color(dim, oc);
            let mut pos = [0.0f32; 4];
            for i in 0..dim {
                pos[i] = pt[i] + cell[i] as f32;
            }
            VoronoiOut {
                distance: dist,
                color: [col[0], col[1], col[2], 1.0],
                position: pos,
                radius: 0.0,
            }
        }
        // SMOOTH_F1 (2)
        2 => {
            let smooth = p.smoothness.clamp(0.0, 1.0) * 0.5;
            let mut smooth_d = 8.0f32;
            let mut smooth_col = [0.0f32; 3];
            let mut smooth_pos = [0.0f32; 4];
            for dw in rw {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            let off = [dx, dy, dz, dw];
                            let c = [
                                cell[0].wrapping_add(dx),
                                cell[1].wrapping_add(dy),
                                cell[2].wrapping_add(dz),
                                cell[3].wrapping_add(dw),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut pt = [0.0f32; 4];
                            for i in 0..dim {
                                pt[i] = off[i] as f32 + h[i] * rand;
                            }
                            let d = voronoi_metric(dim, pt, local, p.metric, p.exponent);
                            let col = hash_cell_color(dim, c);
                            let k = if smooth > 1e-6 {
                                (0.5 + 0.5 * (smooth_d - d) / smooth).clamp(0.0, 1.0)
                            } else if d < smooth_d {
                                1.0
                            } else {
                                0.0
                            };
                            let corr = smooth * k * (1.0 - k);
                            smooth_d = smooth_d * (1.0 - k) + d * k - corr;
                            for i in 0..3 {
                                smooth_col[i] = smooth_col[i] * (1.0 - k) + col[i] * k - corr;
                            }
                            for i in 0..dim {
                                smooth_pos[i] = smooth_pos[i] * (1.0 - k) + pt[i] * k - corr;
                            }
                        }
                    }
                }
            }
            for i in 0..dim {
                smooth_pos[i] += cell[i] as f32;
            }
            VoronoiOut {
                distance: smooth_d,
                color: [smooth_col[0], smooth_col[1], smooth_col[2], 1.0],
                position: smooth_pos,
                radius: 0.0,
            }
        }
        // DISTANCE_TO_EDGE (3)
        3 => {
            let mut min_d = 8.0f32;
            let mut vec_to_closest = [0.0f32; 4];
            let mut cell_off = [0i32; 4];
            for dw in rw.clone() {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            let off = [dx, dy, dz, dw];
                            let c = [
                                cell[0].wrapping_add(dx),
                                cell[1].wrapping_add(dy),
                                cell[2].wrapping_add(dz),
                                cell[3].wrapping_add(dw),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut v = [0.0f32; 4];
                            let mut d2 = 0.0f32;
                            for i in 0..dim {
                                v[i] = off[i] as f32 + h[i] * rand - local[i];
                                d2 += v[i] * v[i];
                            }
                            if d2 < min_d {
                                min_d = d2;
                                vec_to_closest = v;
                                cell_off = off;
                            }
                        }
                    }
                }
            }
            let mut edge_d = 8.0f32;
            for dw in rw {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            let off = [
                                cell_off[0] + dx,
                                cell_off[1] + dy,
                                cell_off[2] + dz,
                                cell_off[3] + dw,
                            ];
                            let c = [
                                cell[0].wrapping_add(off[0]),
                                cell[1].wrapping_add(off[1]),
                                cell[2].wrapping_add(off[2]),
                                cell[3].wrapping_add(off[3]),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut v = [0.0f32; 4];
                            let mut diff = [0.0f32; 4];
                            let mut diff2 = 0.0f32;
                            for i in 0..dim {
                                v[i] = off[i] as f32 + h[i] * rand - local[i];
                                diff[i] = v[i] - vec_to_closest[i];
                                diff2 += diff[i] * diff[i];
                            }
                            if diff2 > 1e-10 {
                                let inv = 1.0 / diff2.sqrt();
                                let mut proj = 0.0f32;
                                for i in 0..dim {
                                    proj += (vec_to_closest[i] + v[i]) * 0.5 * (diff[i] * inv);
                                }
                                edge_d = edge_d.min(proj);
                            }
                        }
                    }
                }
            }
            VoronoiOut {
                distance: edge_d,
                color: [edge_d, edge_d, edge_d, 1.0],
                position: [0.0; 4],
                radius: 0.0,
            }
        }
        // N_SPHERE_RADIUS (4)
        _ => {
            let mut min_d = 8.0f32;
            let mut closest_pt = [0.0f32; 4];
            let mut closest_off = [0i32; 4];
            for dw in rw.clone() {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            let off = [dx, dy, dz, dw];
                            let c = [
                                cell[0].wrapping_add(dx),
                                cell[1].wrapping_add(dy),
                                cell[2].wrapping_add(dz),
                                cell[3].wrapping_add(dw),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut pt = [0.0f32; 4];
                            let mut d2 = 0.0f32;
                            for i in 0..dim {
                                pt[i] = off[i] as f32 + h[i] * rand;
                                let d = pt[i] - local[i];
                                d2 += d * d;
                            }
                            let d = d2.sqrt();
                            if d < min_d {
                                min_d = d;
                                closest_pt = pt;
                                closest_off = off;
                            }
                        }
                    }
                }
            }
            let mut min_other = 8.0f32;
            for dw in rw {
                for dz in rz.clone() {
                    for dy in ry.clone() {
                        for dx in rx.clone() {
                            if dx == 0 && dy == 0 && dz == 0 && dw == 0 {
                                continue;
                            }
                            let off = [
                                closest_off[0] + dx,
                                closest_off[1] + dy,
                                closest_off[2] + dz,
                                closest_off[3] + dw,
                            ];
                            let c = [
                                cell[0].wrapping_add(off[0]),
                                cell[1].wrapping_add(off[1]),
                                cell[2].wrapping_add(off[2]),
                                cell[3].wrapping_add(off[3]),
                            ];
                            let h = hash_cell_offset(dim, c);
                            let mut d2 = 0.0f32;
                            for i in 0..dim {
                                let d = off[i] as f32 + h[i] * rand - closest_pt[i];
                                d2 += d * d;
                            }
                            min_other = min_other.min(d2.sqrt());
                        }
                    }
                }
            }
            let radius = min_other * 0.5;
            VoronoiOut {
                distance: min_d,
                color: [radius, radius, radius, 1.0],
                position: closest_pt,
                radius,
            }
        }
    }
}

/// Evaluate Blender's fractal Voronoi texture at `coord` (already scaled by `scale`).
pub(super) fn eval_voronoi(
    coord: [f32; 4],
    scale: f32,
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    params: VoronoiParams,
) -> VoronoiOut {
    let mut p = coord;
    for v in p.iter_mut().take(params.dim) {
        *v *= scale;
    }
    let detail = detail.clamp(0.0, 15.0);
    let roughness = roughness.max(0.0);
    let lac = lacunarity.max(0.0);
    let octaves = detail.ceil() as usize;
    let mut amp = 1.0f32;
    let mut max_amp = 0.0f32;
    let mut scale_acc = 1.0f32;
    let mut out_d = 0.0f32;
    let mut out_c = [0.0f32; 3];
    let mut out_p = [0.0f32; 4];
    let mut out_r = 0.0f32;
    let total = if params.feature == 4 { 1 } else { octaves + 1 };
    for i in 0..total {
        let mut q = p;
        for v in q.iter_mut().take(params.dim) {
            *v *= scale_acc;
        }
        let oct = voronoi_single(q, params);
        let is_last = i == octaves && detail.fract() > 0.0;
        let w = if is_last {
            amp * detail.fract()
        } else {
            amp
        };
        out_d += oct.distance * w;
        for k in 0..3 {
            out_c[k] += oct.color[k] * w;
        }
        for k in 0..params.dim {
            out_p[k] += (oct.position[k] / scale_acc.max(1e-6)) * w;
        }
        out_r += oct.radius * w;
        max_amp += w;
        scale_acc *= lac;
        amp *= roughness;
        if amp <= 1e-6 {
            break;
        }
    }
    let inv_amp = if max_amp > 0.0 { 1.0 / max_amp } else { 1.0 };
    if params.normalize && params.feature != 4 {
        let max_d = match params.metric {
            0 => (params.dim as f32).sqrt(),
            1 => params.dim as f32,
            2 => 1.0,
            _ => (params.dim as f32).powf(1.0 / params.exponent.max(1e-6)),
        };
        out_d *= inv_amp / max_d.max(1e-6);
    } else if total > 1 {
        out_d *= inv_amp;
    }
    for c in &mut out_c {
        *c *= inv_amp;
    }
    let inv_scale = if scale.abs() > 1e-6 { 1.0 / scale } else { 0.0 };
    for v in out_p.iter_mut().take(params.dim) {
        *v *= inv_amp * inv_scale;
    }
    VoronoiOut {
        distance: out_d,
        color: [out_c[0], out_c[1], out_c[2], 1.0],
        position: out_p,
        radius: out_r * inv_amp,
    }
}

/// Evaluate Blender's `ShaderNodeTexWave` at `p`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_wave(
    p: [f32; 3],
    scale: f32,
    distortion: f32,
    detail: f32,
    detail_scale: f32,
    detail_roughness: f32,
    phase: f32,
    wave_type: i32,
    bands_dir: i32,
    rings_dir: i32,
    profile: i32,
) -> f32 {
    let sp = [p[0] * scale, p[1] * scale, p[2] * scale];
    let mut n = if wave_type == 0 {
        // BANDS
        match bands_dir {
            0 => sp[0] * 20.0,
            1 => sp[1] * 20.0,
            2 => sp[2] * 20.0,
            _ => (sp[0] + sp[1] + sp[2]) * 10.0,
        }
    } else {
        // RINGS
        let rp = match rings_dir {
            0 => [0.0, sp[1], sp[2]],
            1 => [sp[0], 0.0, sp[2]],
            2 => [sp[0], sp[1], 0.0],
            _ => sp,
        };
        (rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]).sqrt() * 20.0
    };
    n += phase;
    if distortion != 0.0 {
        let dp = [
            sp[0] * detail_scale,
            sp[1] * detail_scale,
            sp[2] * detail_scale,
            0.0,
        ];
        let noise = fractal_distorted(
            3,
            dp,
            detail.clamp(0.0, 15.0),
            detail_roughness.clamp(0.0, 1.0),
            2.0,
            0.0,
            0.0,
            0.0,
            1, // FBM
            true,
        );
        n += distortion * (noise * 2.0 - 1.0);
    }
    match profile {
        // SIN
        0 => 0.5 + 0.5 * (n - 0.5 * PI).sin(),
        // SAW
        1 => {
            let t = n / (2.0 * PI);
            t - t.floor()
        }
        // TRI
        _ => {
            let t = n / (2.0 * PI);
            (2.0 * (t - (t + 0.5).floor())).abs()
        }
    }
}

/// A 1D curve mapping (`ShaderNodeFloatCurve`) decoded from Blender's `CurveMapping` SDNA.
#[derive(Clone, Debug)]
pub(super) struct FloatCurve {
    points: Vec<(f32, f32, bool)>, // (x, y, is_vector_handle)
    extrapolate: bool,
    clip: Option<[f32; 4]>, // xmin, ymin, xmax, ymax
}

impl FloatCurve {
    pub(super) fn from_node(file: &Blend<'_>, node_old: u64) -> Result<Self> {
        let cm_block = file
            .get(node_old)
            .and_then(|n| n.follow("storage"))
            .filter(|s| s.ty() == "CurveMapping")
            .context("missing CurveMapping")?;
        let flag = cm_block.int("flag");
        let use_clip = (flag & 1) != 0; // CUMA_DO_CLIP
        let extrapolate = (flag & 16) != 0; // CUMA_EXTEND_EXTRAPOLATE
        let clip = use_clip.then(|| {
            [
                cm_block.float("clipr.xmin"),
                cm_block.float("clipr.ymin"),
                cm_block.float("clipr.xmax"),
                cm_block.float("clipr.ymax"),
            ]
        });
        let cm0 = cm_block
            .field("cm")
            .and_then(|v| v.at(0))
            .context("missing CurveMap")?;
        let tot = usize::try_from(cm0.int("totpoint").max(0)).unwrap_or(0);
        let mut points = Vec::with_capacity(tot);
        for pt in cm0.array("curve").take(tot) {
            let x = pt.float("x");
            let y = pt.float("y");
            let pflag = pt.int("flag");
            // CUMA_HANDLE_VECTOR = 2
            let is_vec = (pflag & 2) != 0;
            points.push((x, y, is_vec));
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if points.is_empty() {
            points.push((0.0, 0.0, true));
            points.push((1.0, 1.0, true));
        }
        Ok(Self {
            points,
            extrapolate,
            clip,
        })
    }

    pub(super) fn eval(&self, x: f32) -> f32 {
        let pts = &self.points;
        let n = pts.len();
        if n == 1 {
            return pts[0].1;
        }
        let y = if x <= pts[0].0 {
            if self.extrapolate && (pts[1].0 - pts[0].0).abs() > 1e-6 {
                let slope = (pts[1].1 - pts[0].1) / (pts[1].0 - pts[0].0);
                pts[0].1 + slope * (x - pts[0].0)
            } else {
                pts[0].1
            }
        } else if x >= pts[n - 1].0 {
            if self.extrapolate && (pts[n - 1].0 - pts[n - 2].0).abs() > 1e-6 {
                let slope = (pts[n - 1].1 - pts[n - 2].1) / (pts[n - 1].0 - pts[n - 2].0);
                pts[n - 1].1 + slope * (x - pts[n - 1].0)
            } else {
                pts[n - 1].1
            }
        } else {
            let idx = pts.partition_point(|p| p.0 <= x).clamp(1, n - 1);
            let (x0, y0, v0) = pts[idx - 1];
            let (x1, y1, v1) = pts[idx];
            let dx = x1 - x0;
            if dx <= 1e-7 {
                y0
            } else {
                let t = (x - x0) / dx;
                if v0 && v1 {
                    y0 + (y1 - y0) * t
                } else {
                    // Monotone cubic Hermite (matches Blender auto-clamped curve handles closely)
                    let sec = (y1 - y0) / dx;
                    let m0 = if v0 || idx == 1 {
                        sec
                    } else {
                        let (xp, yp, _) = pts[idx - 2];
                        let sp = (y0 - yp) / (x0 - xp).max(1e-6);
                        if sp * sec <= 0.0 {
                            0.0
                        } else {
                            0.5 * (sp + sec)
                        }
                    };
                    let m1 = if v1 || idx + 1 >= n {
                        sec
                    } else {
                        let (xn, yn, _) = pts[idx + 1];
                        let sn = (yn - y1) / (xn - x1).max(1e-6);
                        if sn * sec <= 0.0 {
                            0.0
                        } else {
                            0.5 * (sec + sn)
                        }
                    };
                    let t2 = t * t;
                    let t3 = t2 * t;
                    (2.0 * t3 - 3.0 * t2 + 1.0) * y0
                        + (t3 - 2.0 * t2 + t) * dx * m0
                        + (-2.0 * t3 + 3.0 * t2) * y1
                        + (t3 - t2) * dx * m1
                }
            }
        };
        if let Some([_, ymin, _, ymax]) = self.clip {
            y.clamp(ymin, ymax)
        } else {
            y
        }
    }
}

fn rgb_to_hsv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let s = if max > 1e-6 { d / max } else { 0.0 };
    let h = if d <= 1e-6 {
        0.0
    } else if max == r {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if max == g {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    [h, s, max]
}

fn hsv_to_rgb([h, s, v]: [f32; 3]) -> [f32; 3] {
    let c = v * s;
    let hp = (h.rem_euclid(1.0)) * 6.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = if hp < 1.0 {
        (c, x, 0.0)
    } else if hp < 2.0 {
        (x, c, 0.0)
    } else if hp < 3.0 {
        (0.0, c, x)
    } else if hp < 4.0 {
        (0.0, x, c)
    } else if hp < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let m = v - c;
    [r + m, g + m, b + m]
}

/// Blender's `ramp_blend` (`ShaderNodeMix` with `data_type = RGBA`).
pub(super) fn mix_color(
    blend_type: i32,
    fac: f32,
    a: [f32; 4],
    b: [f32; 4],
    clamp_factor: bool,
    clamp_result: bool,
) -> [f32; 4] {
    let f = if clamp_factor { fac.clamp(0.0, 1.0) } else { fac };
    let mf = 1.0 - f;
    let mut out = [a[0], a[1], a[2], a[3]];
    match blend_type {
        // MIX
        0 => {
            for i in 0..4 {
                out[i] = mf * a[i] + f * b[i];
            }
        }
        // ADD
        1 => {
            for i in 0..3 {
                out[i] = a[i] + f * b[i];
            }
        }
        // MULTIPLY
        2 => {
            for i in 0..3 {
                out[i] = (mf + f * b[i]) * a[i];
            }
        }
        // SUBTRACT
        3 => {
            for i in 0..3 {
                out[i] = a[i] - f * b[i];
            }
        }
        // SCREEN
        4 => {
            for i in 0..3 {
                out[i] = 1.0 - (mf + f * (1.0 - b[i])) * (1.0 - a[i]);
            }
        }
        // DIVIDE
        5 => {
            for i in 0..3 {
                if b[i] != 0.0 {
                    out[i] = (mf * a[i]) + f * (a[i] / b[i]);
                }
            }
        }
        // DIFFERENCE
        6 => {
            for i in 0..3 {
                out[i] = mf * a[i] + f * (a[i] - b[i]).abs();
            }
        }
        // DARKEN
        7 => {
            for i in 0..3 {
                out[i] = a[i].min(b[i]) * f + a[i] * mf;
            }
        }
        // LIGHTEN
        8 => {
            for i in 0..3 {
                out[i] = a[i].max(b[i] * f);
            }
        }
        // OVERLAY
        9 => {
            for i in 0..3 {
                out[i] = if a[i] < 0.5 {
                    a[i] * (mf + 2.0 * f * b[i])
                } else {
                    1.0 - (mf + 2.0 * f * (1.0 - b[i])) * (1.0 - a[i])
                };
            }
        }
        // DODGE
        10 => {
            for i in 0..3 {
                if a[i] != 0.0 {
                    let tmp = 1.0 - f * b[i];
                    out[i] = if tmp <= 0.0 {
                        1.0
                    } else {
                        (a[i] / tmp).min(1.0)
                    };
                }
            }
        }
        // BURN
        11 => {
            for i in 0..3 {
                let tmp = mf + f * b[i];
                out[i] = if tmp <= 0.0 {
                    0.0
                } else {
                    (1.0 - (1.0 - a[i]) / tmp).clamp(0.0, 1.0)
                };
            }
        }
        // HUE / SATURATION / VALUE / COLOR
        12..=15 => {
            let mut ha = rgb_to_hsv([a[0], a[1], a[2]]);
            let hb = rgb_to_hsv([b[0], b[1], b[2]]);
            match blend_type {
                12 => {
                    if hb[1] != 0.0 {
                        ha[0] = hb[0];
                        let rgb = hsv_to_rgb(ha);
                        for i in 0..3 {
                            out[i] = mf * a[i] + f * rgb[i];
                        }
                    }
                }
                13 => {
                    if ha[1] != 0.0 {
                        ha[1] = mf * ha[1] + f * hb[1];
                        let rgb = hsv_to_rgb(ha);
                        out[0..3].copy_from_slice(&rgb);
                    }
                }
                14 => {
                    ha[2] = mf * ha[2] + f * hb[2];
                    let rgb = hsv_to_rgb(ha);
                    out[0..3].copy_from_slice(&rgb);
                }
                _ => {
                    if hb[1] != 0.0 {
                        let rgb = hsv_to_rgb([hb[0], hb[1], ha[2]]);
                        for i in 0..3 {
                            out[i] = mf * a[i] + f * rgb[i];
                        }
                    }
                }
            }
        }
        // SOFT_LIGHT
        16 => {
            for i in 0..3 {
                let scr = 1.0 - (1.0 - b[i]) * (1.0 - a[i]);
                let soft = (1.0 - a[i]) * b[i] * a[i] + a[i] * scr;
                out[i] = mf * a[i] + f * soft;
            }
        }
        // LINEAR_LIGHT
        17 => {
            for i in 0..3 {
                out[i] = if b[i] > 0.5 {
                    a[i] + f * (2.0 * (b[i] - 0.5))
                } else {
                    a[i] + f * (2.0 * b[i] - 1.0)
                };
            }
        }
        // EXCLUSION
        _ => {
            for i in 0..3 {
                out[i] = (mf * a[i] + f * (a[i] + b[i] - 2.0 * a[i] * b[i])).max(0.0);
            }
        }
    }
    if clamp_result {
        for v in &mut out {
            *v = v.clamp(0.0, 1.0);
        }
    }
    out
}