//! Per-loop UVs preserve seams and winding. Evaluate the metric in world
//! space, so nonuniform scale, skinning and other deformations count.
use super::geometry::Tri;
use glam::{DVec2, DVec4};
use std::f64::consts::SQRT_2;

// One independent triangle per lane. Keep the scalar expression order,
// including both divisions in the tangent basis: even a reciprocal multiply
// can change a peak winner. A negative density encodes reversed UV winding.
#[derive(Clone, Copy, Default)]
struct Metrics {
    ratio: DVec4,
    density: DVec4,
}

fn metrics(batch: [(Tri, [DVec2; 3]); 4]) -> Metrics {
    let edge = |i: usize, axis: usize| DVec4::from(batch.map(|(t, _)| t[i][axis] - t[0][axis]));
    let uv = |i: usize, axis: usize| DVec4::from(batch.map(|(_, t)| t[i][axis] - t[0][axis]));
    let [ax, ay, az] = std::array::from_fn(|k| edge(1, k));
    let [bx, by, bz] = std::array::from_fn(|k| edge(2, k));
    let [du, dv] = std::array::from_fn(|k| uv(1, k));
    let [eu, ev] = std::array::from_fn(|k| uv(2, k));
    let nx = ay * bz - az * by;
    let ny = az * bx - ax * bz;
    let nz = ax * by - ay * bx;
    let area = (nx * nx + ny * ny + nz * nz).map(f64::sqrt);
    let len = (ax * ax + ay * ay + az * az).map(f64::sqrt);
    let dot = ax * bx + ay * by + az * bz;
    let (x, y) = (du / len, dv / len);
    let (s, t) = ((eu * len - x * dot) / area, (ev * len - y * dot) / area);
    let det = (du * ev - dv * eu) / area;
    let trace = (x * x + y * y) + (s * s + t * t);
    let disc = (trace * trace - 4. * det * det).map(|d| d.max(0.).sqrt());
    let ratio = (trace + disc) * 0.5 / det.abs();
    // NaN marks a zero world area (including padding), unlike a zero
    // determinant on a real triangle, which must emit uv_collapsed.
    let density = DVec4::select(
        area.cmpeq(DVec4::ZERO),
        DVec4::splat(f64::NAN),
        det.map(|d| d.abs().sqrt().copysign(d)),
    );
    Metrics { ratio, density }
}

pub(super) struct Issue {
    pub samples: usize,
    pub kind: &'static str,
    pub triangle: usize,
    pub value: f64,
    pub error: bool,
}

// Only retain running records and their ties during ordinary scans. A
// dense distorted layer may have more issues than triangles. Snapshot I/O
// needs all of them, in the original triangle-major order.
pub(super) fn analyze(
    len: usize,
    get: impl Fn(usize) -> (Tri, [DVec2; 3]) + Sync,
    compact: bool,
    exempt: impl Fn(usize) -> bool,
) -> Vec<Issue> {
    let mut blocks = vec![Metrics::default(); len.div_ceil(4)];
    super::parallel_mut(&mut blocks, 4096, |i, slot| {
        *slot = metrics(std::array::from_fn(|j| {
            let index = 4 * i + j;
            if index < len {
                get(index)
            } else {
                Default::default()
            }
        }));
    });
    let mut densities = Vec::with_capacity(len);
    for block in &blocks {
        for d in block.density.to_array() {
            if d.abs() > 0. {
                densities.push(d.abs());
            }
        }
    }
    let n = densities.len();
    let median = if n == 0 {
        0.
    } else {
        let (lower, mid, _) = densities.select_nth_unstable_by(n / 2, f64::total_cmp);
        let left = if n.is_multiple_of(2) {
            *lower.iter().max_by(|a, b| a.total_cmp(b)).unwrap()
        } else {
            *mid
        };
        (left + *mid) * 0.5
    };
    let mut issues = vec![];
    let mut peaks = [0.; 2];
    let mut discarded = [0; 2];
    for (triangle, (ratio, signed)) in blocks
        .into_iter()
        .flat_map(|m| m.ratio.to_array().into_iter().zip(m.density.to_array()))
        .enumerate()
    {
        if signed.is_nan() {
            continue;
        }
        let density = signed.abs();
        let mut report = |kind, value, error| {
            if compact && let Some(k) = variable(kind) {
                if value < peaks[k] {
                    discarded[k] += 1;
                    return;
                }
                peaks[k] = value;
            }
            issues.push(Issue {
                samples: 1,
                kind,
                triangle,
                value,
                error,
            })
        };
        if density == 0. {
            if !exempt(triangle) {
                report("uv_collapsed", 1., true);
            }
            continue;
        }
        if signed < 0. {
            report("uv_flipped", 1., false);
        }
        let above = |value: f64, limit: f64| value - limit > 32. * f64::EPSILON;
        if above(ratio, 1.5) && !exempt(triangle) {
            report("uv_anisotropy", ratio, above(ratio, 2.5));
        }
        let deviation = if density >= median {
            density / median
        } else {
            median / density
        };
        if above(deviation, SQRT_2) {
            report("uv_density", deviation, above(deviation, 2.));
        }
    }
    if compact {
        issues.retain(|i| {
            let Some(k) = variable(i.kind) else {
                return true;
            };
            let keep = i.value >= peaks[k];
            discarded[k] += usize::from(!keep);
            keep
        });
        for i in &mut issues {
            if let Some(k) = variable(i.kind) {
                i.samples += std::mem::take(&mut discarded[k]);
            }
        }
    }
    issues
}

fn variable(kind: &str) -> Option<usize> {
    match kind {
        "uv_anisotropy" => Some(0),
        "uv_density" => Some(1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    #[test]
    fn rotation_scale_and_shear() {
        let tri = [DVec3::ZERO, DVec3::Z, DVec3::X];
        let uv = [DVec2::ZERO, DVec2::Y, -DVec2::X];
        let m = metrics([
            (tri, uv),
            (tri, [DVec2::ZERO, DVec2::X, DVec2::ONE]),
            (tri, [uv[0], uv[2], uv[1]]),
            Default::default(),
        ]);
        assert_eq!((m.ratio.x, m.density.x), (1., 1.));
        assert!((m.ratio.y - 2.61803398875).abs() < 1e-10);
        assert_eq!(m.density.z, -1.);
        assert!(m.density.w.is_nan());
    }

    #[test]
    fn strict_anisotropy_cutoffs_are_independent_of_loop_order() {
        let tri = [DVec3::ZERO, DVec3::X, DVec3::Y];
        for (s, expected) in [
            (1.5, None),
            (1.5001, Some(false)),
            (2.5, Some(false)),
            (2.5001, Some(true)),
        ] {
            let uv = [DVec2::ZERO, DVec2::X * s, DVec2::Y];
            for i in 0..3 {
                let mut t = tri;
                let mut u = uv;
                t.rotate_left(i);
                u.rotate_left(i);
                let severity = analyze(1, |_| (t, u), true, |_| false)
                    .first()
                    .map(|issue| issue.error);
                assert_eq!(severity, expected);
            }
        }
    }

    #[test]
    fn median_is_linear_and_thresholds_are_strict() {
        let tri = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let out: Vec<_> = analyze(
            5,
            |i| {
                let s = [1., 1., 1., 2., 3.][i];
                (tri, [DVec2::ZERO, DVec2::X * s, DVec2::Y * s])
            },
            false,
            |_| false,
        )
        .into_iter()
        .map(|i| (i.kind, i.triangle, i.error))
        .collect();
        assert_eq!(out, vec![("uv_density", 3, false), ("uv_density", 4, true)]);
    }

    #[test]
    fn density_cutoffs_and_peak_ties_across_packets() {
        let tri = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let scales = [
            1.,
            1.,
            1.,
            1.,
            1.,
            1.,
            1.,
            SQRT_2,
            SQRT_2 + 1e-12,
            2.,
            3.,
            2. + 1e-12,
            3.,
        ];
        let get = |i: usize| {
            (
                tri,
                [DVec2::ZERO, DVec2::X * scales[i], DVec2::Y * scales[i]],
            )
        };
        let all = analyze(scales.len(), get, false, |_| false);
        let flags: Vec<_> = all.iter().map(|i| (i.triangle, i.error)).collect();
        assert_eq!(
            flags,
            [(8, false), (9, false), (10, true), (11, true), (12, true)]
        );
        let peaks = analyze(scales.len(), get, true, |_| false);
        let winners: Vec<_> = peaks.iter().map(|i| (i.triangle, i.samples)).collect();
        assert_eq!(winners, [(10, 4), (12, 1)]);
    }
}
