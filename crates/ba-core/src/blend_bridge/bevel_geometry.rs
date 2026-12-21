//! Shared bevel profile, overlap and edge-weight helpers for authored cages.
//!
//! Blender's superellipse profile converts the modifier profile parameter to
//! an exponent and samples equal chords around the first quadrant. Profile 0.5
//! is the circular arc; other values are safe on the polygon-cage kernels when
//! their corner topology is already supported (otherwise callers bail out and
//! leave the general planner in charge).

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, SQRT_2};

use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};

const PROFILE_SQUARE_R: f32 = 1e4;
const PROFILE_CIRCLE_R: f32 = 2.0;
const PROFILE_LINE_R: f32 = 1.0;
const PROFILE_SQUARE_IN_R: f32 = 0.0;

/// Geometry options not carried by the generic GPU bevel modifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::blend_bridge::eval) struct BevelGeometryOptions {
    /// Blender superellipse profile in [0, 1]; 0.5 is circular.
    pub profile: f32,
    /// Blender's use_clamp_overlap flag. Disabled uses the requested width
    /// without the global overlap shrink.
    pub clamp_overlap: bool,
}

impl Default for BevelGeometryOptions {
    fn default() -> Self {
        Self {
            profile: 0.5,
            clamp_overlap: true,
        }
    }
}

impl BevelGeometryOptions {
    pub(in crate::blend_bridge::eval) fn validate(&self) -> Result<()> {
        ensure!(
            self.profile.is_finite() && (0.0..=1.0).contains(&self.profile),
            "bevel profile out of range"
        );
        Ok(())
    }
}

/// Convert Blender's profile UI value to the superellipse exponent.
pub(in crate::blend_bridge::eval) fn profile_exponent(profile: f32) -> Result<f32> {
    ensure!(
        profile.is_finite() && (0.0..=1.0).contains(&profile),
        "bevel profile out of range"
    );
    if profile >= 0.95 {
        return Ok(PROFILE_SQUARE_R);
    }
    if profile <= 0.0 {
        return Ok(PROFILE_SQUARE_IN_R);
    }
    let r = -std::f32::consts::LN_2 / profile.sqrt().ln();
    if (r - PROFILE_CIRCLE_R).abs() < 1e-4 {
        Ok(PROFILE_CIRCLE_R)
    } else if (r - PROFILE_LINE_R).abs() < 1e-4 {
        Ok(PROFILE_LINE_R)
    } else if r < 1e-4 {
        Ok(PROFILE_SQUARE_IN_R)
    } else {
        Ok(r)
    }
}

fn superellipse_co(x: f64, r: f64, rbig: bool) -> f64 {
    if rbig {
        (1.0 - x.powf(r)).powf(1.0 / r)
    } else {
        1.0 - (1.0 - (1.0 - x).powf(r)).powf(1.0 / r)
    }
}

fn chord_distance(x: f64, y: f64, nx: f64, ny: f64) -> f64 {
    ((nx - x).powi(2) + (ny - y).powi(2)).sqrt()
}

fn find_chord_endpoint(x0: f64, target: f64, r: f64, rbig: bool) -> f64 {
    let y0 = superellipse_co(x0, r, rbig);
    let mut lo = x0;
    let mut hi = (x0 + target).min(1.0);
    let mut yhi = superellipse_co(hi, r, rbig);
    while chord_distance(x0, y0, hi, yhi) < target && hi < 1.0 {
        lo = hi;
        hi = (x0 + (hi - x0) * 2.0).min(1.0);
        yhi = superellipse_co(hi, r, rbig);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let d = chord_distance(x0, y0, mid, superellipse_co(mid, r, rbig));
        if d < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

fn even_superellipse_chords(n: usize, r: f32) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n + 1];
    let mut y = vec![0.0; n + 1];
    if r == PROFILE_LINE_R {
        for i in 0..=n {
            x[i] = i as f64 / n as f64;
            y[i] = 1.0 - x[i];
        }
        return (x, y);
    }
    if r == PROFILE_CIRCLE_R {
        let step = FRAC_PI_2 / n as f64;
        for i in 0..=n {
            x[i] = (i as f64 * step).sin();
            y[i] = (i as f64 * step).cos();
        }
        return (x, y);
    }
    let odd = n % 2 == 1;
    let n2 = n / 2;
    if r == PROFILE_SQUARE_IN_R || r == PROFILE_SQUARE_R {
        if !odd {
            for i in 0..=n2 {
                if r == PROFILE_SQUARE_IN_R {
                    x[i] = 0.0;
                    y[i] = 1.0 - i as f64 / n2 as f64;
                } else {
                    x[i] = i as f64 / n2 as f64;
                    y[i] = 1.0;
                }
                x[n - i] = y[i];
                y[n - i] = x[i];
            }
        } else {
            let step = 1.0 / (n2 as f64 + SQRT_2 / 2.0);
            for i in 0..=n2 {
                if r == PROFILE_SQUARE_IN_R {
                    x[i] = 0.0;
                    y[i] = 1.0 - i as f64 * step;
                } else {
                    x[i] = i as f64 * step;
                    y[i] = 1.0;
                }
                x[n - i] = y[i];
                y[n - i] = x[i];
            }
        }
        return (x, y);
    }
    let r = f64::from(r);
    let rbig = r > 1.0;
    let mx = if rbig {
        0.5f64.powf(1.0 / r)
    } else {
        1.0 - 0.5f64.powf(1.0 / r)
    };
    let imax = n.div_ceil(2) - 1;
    for i in 0..=imax {
        x[i] = i as f64 * mx / n as f64 * 2.0;
        y[i] = superellipse_co(x[i], r, rbig);
    }
    y[0] = 1.0;
    let tol = 1e-7;
    for _ in 0..10 {
        let mut sum = 0.0;
        let mut dmin = 2.0f64;
        let mut dmax = 0.0f64;
        for i in 0..imax {
            let d = chord_distance(x[i], y[i], x[i + 1], y[i + 1]);
            sum += d;
            dmax = dmax.max(d);
            dmin = dmin.min(d);
        }
        let davg = if odd {
            sum += SQRT_2 / 2.0 * (y[imax] - x[imax]);
            sum / (imax as f64 + 0.5)
        } else {
            sum += chord_distance(x[imax], y[imax], mx, mx);
            sum / (imax as f64 + 1.0)
        };
        if imax == 0 || ((dmax - davg).abs() <= tol && (davg - dmin).abs() <= tol) {
            break;
        }
        for i in 1..=imax {
            x[i] = find_chord_endpoint(x[i - 1], davg, r, rbig);
            y[i] = superellipse_co(x[i], r, rbig);
        }
    }
    if !odd {
        x[imax + 1] = mx;
        y[imax + 1] = mx;
    }
    for i in (imax + 1)..=n {
        y[i] = x[n - i];
        x[i] = y[n - i];
    }
    if !rbig {
        for i in 0..=n {
            let old = x[i];
            x[i] = 1.0 - y[i];
            y[i] = 1.0 - old;
        }
    }
    (x, y)
}

/// Equal-chord first-quadrant samples for a Blender superellipse profile.
#[derive(Clone, Debug)]
pub(in crate::blend_bridge::eval) struct BevelProfile {
    points: Vec<Vec2>,
}

impl BevelProfile {
    pub(in crate::blend_bridge::eval) fn new(profile: f32, segments: usize) -> Result<Self> {
        ensure!(
            (1..=1000).contains(&segments),
            "bevel segments must be between 1 and 1000"
        );
        let r = profile_exponent(profile)?;
        let (x, y) = even_superellipse_chords(segments, r);
        Ok(Self {
            points: x
                .into_iter()
                .zip(y)
                .map(|(x, y)| Vec2::new(x as f32, y as f32))
                .collect(),
        })
    }

    /// Profile parameter in the superellipse unit square: x runs a -> b,
    /// y runs b -> a. For profile 0.5 this is (sin, cos).
    pub(in crate::blend_bridge::eval) fn xy(&self, step: usize) -> Vec2 {
        self.points[step]
    }

    /// Affine map from the unit square through the middle control point.
    pub(in crate::blend_bridge::eval) fn point(
        &self,
        a: Vec3,
        middle: Vec3,
        b: Vec3,
        step: usize,
    ) -> Vec3 {
        let q = self.points[step];
        a * (1.0 - q.x) + middle * (q.x + q.y - 1.0) + b * (1.0 - q.y)
    }
}

/// Build a canonical undirected edge-weight lookup for weight-limited bevels.
pub(in crate::blend_bridge::eval) fn edge_weight_map(
    weights: &[(u32, u32, f32)],
) -> Result<HashMap<(u32, u32), f32>> {
    let mut map = HashMap::with_capacity(weights.len());
    for &(a, b, weight) in weights {
        ensure!(a != b, "bevel edge has zero length");
        ensure!(weight.is_finite(), "non-finite bevel edge weight");
        if weight <= 0.0 {
            continue;
        }
        let key = (a.min(b), a.max(b));
        let entry = map.entry(key).or_insert(0.0f32);
        *entry = entry.max(weight);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superellipse_profile_midpoint_matches_exponent() -> Result<()> {
        let circle = BevelProfile::new(0.5, 2)?;
        let c = circle.xy(1);
        assert!((c.x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((c.y - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);

        let shaped = BevelProfile::new(0.7, 2)?;
        let q = shaped.xy(1);
        let expected = 0.7f32.sqrt();
        assert!((q.x - expected).abs() < 1e-5, "{q:?} != {expected}");
        assert!((q.y - expected).abs() < 1e-5, "{q:?} != {expected}");

        let a = Vec3::new(0.1, 0.1, 1.0);
        let middle = Vec3::new(0.1, 0.0, 1.0);
        let b = Vec3::new(0.1, 0.0, 0.9);
        let p = shaped.point(a, middle, b, 1);
        let direct = a * (1.0 - q.x) + middle * (q.x + q.y - 1.0) + b * (1.0 - q.y);
        assert!(p.abs_diff_eq(direct, 1e-6));
        assert!(p.y < 0.05 && p.z > 0.97, "profile should bulge: {p:?}");
        Ok(())
    }

    #[test]
    fn profile_validation_and_edge_weights() -> Result<()> {
        assert!(
            BevelGeometryOptions {
                profile: 0.5,
                clamp_overlap: false
            }
            .validate()
            .is_ok()
        );
        assert!(
            BevelGeometryOptions {
                profile: 1.5,
                clamp_overlap: true
            }
            .validate()
            .is_err()
        );
        let map = edge_weight_map(&[(3, 1, 0.4), (1, 3, 0.7), (2, 4, 0.0)])?;
        assert_eq!(map.get(&(1, 3)), Some(&0.7));
        assert!(!map.contains_key(&(2, 4)));
        Ok(())
    }
}
