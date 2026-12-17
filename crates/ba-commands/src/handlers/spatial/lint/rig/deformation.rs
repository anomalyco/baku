use super::super::geometry::new_crossings;
use super::{BTreeMap, DVec3, R, Report, Value, json, weights::Weights};
use crate::handlers::spatial::{RIG_MAX_AREA_RATIO, RIG_MAX_EDGE_STRAIN};

fn points(mesh: R) -> Result<Vec<DVec3>, String> {
    Ok(mesh
        .ptr("vertices")?
        .floats("co", 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| glam::Vec3::from(*p).as_dvec3())
        .collect())
}

pub(super) fn check(
    rest: R,
    posed: R,
    weights: &Weights,
    params: &Value,
    report: &mut Report<'_>,
) -> Result<(), String> {
    let n = rest.ptr("vertices")?.len()?;
    let m = posed.ptr("vertices")?.len()?;
    // Counts alone cannot establish vertex correspondence. Require exact
    // ordered face boundaries and loops, then freeze REST triangulation:
    // a bending quad may switch diagonals without changing topology.
    if n != m
        || rest.ptr("polygons")?.len()? != posed.ptr("polygons")?.len()?
        || rest.ptr("loops")?.len()? != posed.ptr("loops")?.len()?
        || rest.ptr("polygons")?.ints("loop_total", 1)?
            != posed.ptr("polygons")?.ints("loop_total", 1)?
        || rest.ptr("loops")?.ints("vertex_index", 1)?
            != posed.ptr("loops")?.ints("vertex_index", 1)?
    {
        report.issue(
            "rig_topology_changed",
            false,
            1.,
            "Inspect the stable skin cage without topology-changing modifiers; strain and self-crossings were skipped.",
            json!({"rest_vertices":n,"posed_vertices":m}),
        );
        return Ok(());
    }
    let a = points(rest)?;
    let b = points(posed)?;
    if a.iter().chain(&b).any(|p| !p.is_finite()) {
        report.issue(
            "rig_nonfinite_mesh",
            true,
            1.,
            "Repair non-finite coordinates or drivers; geometry checks were skipped.",
            json!({}),
        );
        return Ok(());
    }
    if a == b {
        return Ok(());
    }
    rest.invoke("calc_loop_triangles")?;
    let indices = rest.ptr("loop_triangles")?.ints("vertices", 3)?;
    let faces: Vec<_> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    if faces
        .as_flattened()
        .iter()
        .any(|&i| i >= a.len() || i >= b.len())
    {
        report.issue(
            "rig_invalid_index",
            true,
            1.,
            "Repair invalid face indices before evaluating deformation.",
            json!({}),
        );
        return Ok(());
    }
    analyze(&a, &b, &faces, weights, params, report);
    Ok(())
}

#[derive(Default)]
struct Peak {
    count: usize,
    ratio: f64,
    triangle: [usize; 3],
    edge: Option<[usize; 2]>,
}

// Compare signed dihedrals around the same oriented edge in each pose.
// This detects the boundary of a flipped strip even on a coarse cylinder.
// A hinge can legitimately fold this far, so report a possible inversion,
// not a claim about which side moved. Bucket by the lower vertex ID and
// use the higher ID as scratch: no pairwise search at high-valence poles.
fn reversals(
    a: &[DVec3],
    b: &[DVec3],
    faces: &[[usize; 3]],
    mut emit: impl FnMut(usize, usize, [usize; 2]),
) {
    const END: usize = usize::MAX;
    let mut heads = vec![END; a.len()];
    let mut next = Vec::with_capacity(3 * faces.len());
    let mut normals = Vec::with_capacity(faces.len());
    for &face in faces {
        let normal = |p: &[DVec3]| {
            let [u, v, w] = face.map(|i| p[i]);
            (v - u).cross(w - u).normalize_or_zero()
        };
        normals.push((normal(a), normal(b)));
        for k in 0..3 {
            let lo = face[k].min(face[(k + 1) % 3]);
            next.push(std::mem::replace(&mut heads[lo], next.len()));
        }
    }
    let mut seen = vec![(END, END); a.len()];
    for (lo, mut link) in heads.into_iter().enumerate() {
        while link != END {
            let (i, k) = (link / 3, link % 3);
            link = next[link];
            let hi = faces[i][k].max(faces[i][(k + 1) % 3]);
            let (tag, j) = std::mem::replace(&mut seen[hi], (lo, i));
            if tag != lo || i == j {
                continue;
            }
            let ((u, v), (x, y)) = (normals[i], normals[j]);
            let (c, d) = (u.dot(x), v.dot(y));
            // If cos(a)+cos(b)>1, the shortest angular change is <120°.
            if c + d > 1. {
                continue;
            }
            let sin_rest = u.cross(x).dot((a[hi] - a[lo]).normalize_or_zero());
            let sin_pose = v.cross(y).dot((b[hi] - b[lo]).normalize_or_zero());
            if c * d + sin_rest * sin_pose < -0.5 {
                emit(i, j, [lo, hi]);
            }
        }
    }
}
fn analyze(
    a: &[DVec3],
    b: &[DVec3],
    faces: &[[usize; 3]],
    weights: &Weights,
    params: &Value,
    report: &mut Report<'_>,
) {
    let limits = [
        (
            "rig_edge_stretch",
            params["rig_max_edge_strain"]
                .as_f64()
                .unwrap_or(RIG_MAX_EDGE_STRAIN),
            "Inspect the joint pivot and smooth weight falloff across this edge.",
        ),
        (
            "rig_edge_compression",
            params["rig_min_edge_ratio"].as_f64().unwrap_or(0.45),
            "Redistribute weights around the pinched edge or add a flexion corrective.",
        ),
        (
            "rig_area_expansion",
            params["rig_max_area_ratio"]
                .as_f64()
                .unwrap_or(RIG_MAX_AREA_RATIO),
            "Reduce local area growth; review overlapping weights and corrective shapes.",
        ),
        (
            "rig_area_collapse",
            params["rig_min_area_ratio"].as_f64().unwrap_or(0.25),
            "Check twist distribution and restore volume with weights or a corrective.",
        ),
    ];
    let mut stats = BTreeMap::new();
    let mut sums = if weights.attribution_budget(faces) {
        vec![0.; weights.groups()]
    } else {
        report.issue(
            "rig_attribution_budget",
            false,
            1.,
            "Bone attribution skipped; reduce dense skin weights near high-valence vertices.",
            json!({}),
        );
        Vec::new()
    };
    let mut flipped = BTreeMap::new();
    reversals(a, b, faces, |i, j, edge| {
        let left = weights.dominant(faces[i], &mut sums);
        let right = weights.dominant(faces[j], &mut sums);
        let entry = flipped
            .entry(left.or(right))
            .or_insert((0usize, i, j, edge, right));
        entry.0 += 1;
    });
    for &face in faces {
        let edges = |p: &[DVec3]| {
            let [x, y, z] = face.map(|i| p[i]);
            [y - x, z - y, x - z]
        };
        let e = edges(a);
        let f = edges(b);
        let old = e[0].cross(-e[2]);
        let new = f[0].cross(-f[2]);
        let area = old.length();
        if area < 1e-12 {
            continue;
        }
        let mut bone = None;
        let mut sample = |k: usize, ratio: f64, edge| {
            let low = k % 2 == 1;
            if if low {
                ratio >= limits[k].1
            } else {
                ratio <= limits[k].1
            } {
                return;
            }
            let name = *bone.get_or_insert_with(|| weights.dominant(face, &mut sums));
            let peak: &mut Peak = stats.entry((k, name)).or_default();
            if peak.count == 0
                || if low {
                    ratio < peak.ratio
                } else {
                    ratio > peak.ratio
                }
            {
                peak.ratio = ratio;
                peak.triangle = face;
                peak.edge = edge;
            }
            peak.count += 1;
        };
        let ratio = new.length() / area;
        sample(2, ratio, None);
        sample(3, ratio, None);
        for i in 0..3 {
            let ratio = f[i].length() / e[i].length();
            let edge = Some([face[i], face[(i + 1) % 3]]);
            sample(0, ratio, edge);
            sample(1, ratio, edge);
        }
    }
    for (joint, (count, i, j, edge, other)) in flipped {
        report.issue("rig_local_inversion",false,count as f64,
            "Inspect both sides of this possible fold-over; check the hinge, weights and corrective shapes.",
            json!({"bone":joint.map(|p|p.1),"armature":joint.map(|p|p.0),"count":count,"edge":edge,"triangles":[faces[i],faces[j]],"neighbor_bone":other.map(|p|p.1)}));
    }
    for ((k, joint), peak) in stats {
        let (kind, limit, hint) = limits[k];
        let error = k != 1 || peak.ratio < 0.25;
        let severity = if k % 2 == 1 {
            1. - peak.ratio
        } else {
            peak.ratio
        };
        let mut details = json!({"bone":joint.map(|p|p.1),"armature":joint.map(|p|p.0),"ratio":peak.ratio,"limit":limit,"count":peak.count,"triangle":peak.triangle});
        if let Some(edge) = peak.edge {
            details["edge"] = json!(edge);
        }
        report.issue(kind, error, severity, hint, details);
    }
    let hits = new_crossings(a, b, faces);
    if hits.count > 0 {
        let examples: Vec<_> = hits
            .examples
            .iter()
            .map(|pair| {
                let joints=pair.map(|i|weights.dominant(faces[i],&mut sums));
                json!({
                    "triangles":pair,"vertices":pair.map(|i|faces[i]),
                    "bones":joints.map(|joint|joint.map(|p|p.1)),"armatures":joints.map(|joint|joint.map(|p|p.0))
                })
            })
            .collect();
        report.issue(
            "rig_self_intersection",
            true,
            hits.count as f64,
            "Inspect these new crossing pairs; adjust the pose, weights or corrective shapes.",
            json!({"new_pairs":hits.count,"examples":examples,"incomplete":hits.incomplete}),
        );
    }
    if hits.incomplete {
        report.issue(
            "rig_crossing_budget",
            false,
            1.,
            "Self-crossing scan incomplete: check for coincident faces or split dense overlapping geometry.",
            json!({}),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_hinge_detects_signed_change_not_a_rigid_half_turn() {
        let p = |angle: f64| {
            [
                DVec3::ZERO,
                DVec3::X,
                DVec3::Y,
                DVec3::new(0., -angle.cos(), angle.sin()),
            ]
        };
        let a = p(0.9);
        let faces = [[0, 1, 2], [1, 0, 3]];
        let mut hits = vec![];
        let rotated = a.map(|p| DVec3::new(p.x, -p.y, -p.z));
        reversals(&a, &rotated, &faces, |_, _, edge| hits.push(edge));
        reversals(&a, &p(1.5), &faces, |_, _, edge| hits.push(edge));
        assert!(hits.is_empty());
        reversals(&a, &p(-1.6), &faces, |_, _, edge| hits.push(edge));
        assert_eq!(hits, [[0, 1]]);
    }

    #[test]
    fn connected_flipped_strip_reports_boundary_once() {
        let a = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            -DVec3::Y,
            DVec3::X - DVec3::Y,
        ];
        let mut b = a;
        b[3].y = 0.7;
        b[4].y = 0.7;
        let mut hits = vec![];
        reversals(&a, &b, &[[0, 1, 2], [1, 0, 3], [1, 3, 4]], |_, _, edge| {
            hits.push(edge)
        });
        assert_eq!(hits, [[0, 1]]);
    }
}
