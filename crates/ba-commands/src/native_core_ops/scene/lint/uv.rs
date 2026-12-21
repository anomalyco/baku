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
    // NaN marks a triangle with nothing to measure: a zero world area
    // (including padding) or coordinates that are not finite. A zero
    // determinant on a real triangle is not one: it must emit uv_collapsed.
    let density = DVec4::from(std::array::from_fn(|lane| {
        let (area, det): (f64, f64) = (area[lane], det[lane]);
        if area != 0. && area.is_finite() && det.is_finite() {
            det.abs().sqrt().copysign(det)
        } else {
            f64::NAN
        }
    }));
    Metrics { ratio, density }
}

pub(super) struct Issue {
    pub samples: usize,
    pub kind: &'static str,
    pub triangle: usize,
    pub value: f64,
    pub error: bool,
}

// A packed atlas can give disconnected charts different scales. Join
// triangles only through the same mesh vertex, UV and material. Keep a
// single density reference per slot where there is no sampled image.
pub(super) fn islands(
    faces: &[[usize; 3]],
    tex: impl Fn(usize) -> [DVec2; 3],
    materials: &[i32],
    textured: &[bool],
    exempt: &[bool],
) -> Vec<usize> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<_> = (0..faces.len()).collect();
    let mut seen = std::collections::HashMap::new();
    for (i, face) in faces.iter().enumerate() {
        if exempt[i] {
            continue;
        }
        let slot = materials.get(i).copied().unwrap_or(0);
        if !textured.get(slot as usize).copied().unwrap_or(false) {
            let first = *seen.entry((slot, usize::MAX, [0; 2])).or_insert(i);
            parent[i] = first;
            continue;
        }
        for (&vertex, uv) in face.iter().zip(tex(i)) {
            let key = (slot, vertex, uv.to_array().map(|x| (x as f32).to_bits()));
            if let Some(&other) = seen.get(&key) {
                let (a, b) = (root(&mut parent, i), root(&mut parent, other));
                parent[a.max(b)] = a.min(b);
            } else {
                seen.insert(key, i);
            }
        }
    }
    // Roots precede their children, so compact the chart ids in place.
    let mut next = 0;
    for i in 0..parent.len() {
        parent[i] = if exempt[i] {
            0
        } else if parent[i] == i {
            next += 1;
            next - 1
        } else {
            parent[parent[i]]
        };
    }
    parent
}

// Only retain running records and their ties during ordinary scans. A
// dense distorted layer may have more issues than triangles. Snapshot I/O
// needs all of them, in the original triangle-major order.
pub(super) fn analyze(
    len: usize,
    get: impl Fn(usize) -> (Tri, [DVec2; 3]) + Sync,
    compact: bool,
    charts: &[usize],
    exempt: impl Fn(usize) -> bool + Sync,
) -> Vec<Issue> {
    let mut blocks = vec![Metrics::default(); len.div_ceil(4)];
    super::parallel_mut(&mut blocks, 4096, |i, slot| {
        *slot = metrics(std::array::from_fn(|j| {
            let index = 4 * i + j;
            if index < len && !exempt(index) {
                get(index)
            } else {
                Default::default()
            }
        }));
    });
    let slot = |i: usize| charts.get(i).copied().unwrap_or(0);
    let mut groups = vec![Vec::new(); charts.iter().copied().max().unwrap_or(0) + 1];
    if groups.len() == 1 {
        groups[0].reserve(len);
    }
    for (i, block) in blocks.iter().enumerate() {
        for (j, d) in block.density.to_array().into_iter().enumerate() {
            if d.abs() > 0. {
                groups[slot(i * 4 + j)].push(d.abs());
            }
        }
    }
    let medians: Vec<_> = groups
        .into_iter()
        .map(|mut densities| {
            let n = densities.len();
            if n == 0 {
                0.
            } else {
                let (lower, mid, _) = densities.select_nth_unstable_by(n / 2, f64::total_cmp);
                let left = if n.is_multiple_of(2) {
                    *lower.iter().max_by(|a, b| a.total_cmp(b)).unwrap()
                } else {
                    *mid
                };
                (left + *mid) * 0.5
            }
        })
        .collect();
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
            report("uv_collapsed", 1., true);
            continue;
        }
        if signed < 0. {
            report("uv_flipped", 1., false);
        }
        let above = |value: f64, limit: f64| value - limit > 32. * f64::EPSILON;
        if ratio.is_finite() && above(ratio, 1.5) {
            report("uv_anisotropy", ratio, above(ratio, 2.5));
        }
        let median = medians[slot(triangle)];
        let deviation = if density >= median {
            density / median
        } else {
            median / density
        };
        if deviation.is_finite() && above(deviation, SQRT_2) {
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
                let severity = analyze(1, |_| (t, u), true, &[], |_| false)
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
            &[],
            |_| false,
        )
        .into_iter()
        .map(|i| (i.kind, i.triangle, i.error))
        .collect();
        assert_eq!(out, vec![("uv_density", 3, false), ("uv_density", 4, true)]);
    }

    #[test]
    fn texture_charts_split_at_material_and_uv_seams() {
        let faces = [[0, 1, 2], [2, 1, 3], [0, 1, 2], [0, 1, 2], [4, 5, 6]];
        let charts = islands(
            &faces,
            |i| faces[i].map(|v| DVec2::new(v as f64, f64::from(i == 2))),
            &[0, 0, 0, 1, 0],
            &[true, true],
            &[false; 5],
        );
        assert_eq!(charts, [0, 0, 1, 2, 3]);
    }

    #[test]
    fn density_compares_only_non_exempt_faces_of_the_same_material() {
        let scales = [1., 32., 32., 1., 32., 4., 80., 80.];
        let issues = analyze(
            scales.len(),
            |i| {
                let s = scales[i];
                (
                    [DVec3::ZERO, DVec3::X, DVec3::Y],
                    [DVec2::ZERO, DVec2::X * s, DVec2::Y * s],
                )
            },
            false,
            &[0, 1, 1, 0, 1, 0, 0, 0],
            |i| i >= 6,
        );
        assert_eq!(issues.len(), 1);
        assert_eq!(
            (issues[0].kind, issues[0].triangle, issues[0].value),
            ("uv_density", 5, 4.)
        );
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
        let all = analyze(scales.len(), get, false, &[], |_| false);
        let flags: Vec<_> = all.iter().map(|i| (i.triangle, i.error)).collect();
        assert_eq!(
            flags,
            [(8, false), (9, false), (10, true), (11, true), (12, true)]
        );
        let peaks = analyze(scales.len(), get, true, &[], |_| false);
        let winners: Vec<_> = peaks.iter().map(|i| (i.triangle, i.samples)).collect();
        assert_eq!(winners, [(10, 4), (12, 1)]);
    }

    #[test]
    fn coordinates_that_are_no_numbers_measure_nothing() {
        let tri = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let far = [DVec3::ZERO, DVec3::X * f64::INFINITY, DVec3::Y];
        let cases: [(Tri, [DVec2; 3]); 6] = [
            (tri, [DVec2::ZERO, DVec2::X * f64::INFINITY, DVec2::Y]),
            (tri, [DVec2::ZERO, DVec2::X * f64::NAN, DVec2::Y]),
            (tri, [DVec2::splat(f64::INFINITY); 3]),
            (far, [DVec2::ZERO, DVec2::X, DVec2::Y]),
            (tri.map(|p| p * f64::NAN), [DVec2::ZERO, DVec2::X, DVec2::Y]),
            // A stretch a float can hold is still measured.
            (tri, [DVec2::ZERO, DVec2::X * 1e30, DVec2::Y]),
        ];
        for compact in [false, true] {
            let issues = analyze(cases.len(), |i| cases[i], compact, &[], |_| false);
            assert!(issues.iter().all(|issue| issue.value.is_finite()));
            assert!(issues.iter().all(|issue| issue.triangle == 5), "{compact}");
            assert!(issues.iter().any(|issue| issue.kind == "uv_anisotropy"));
        }
    }
}
