use super::super::geometry::new_crossings;
use super::{BTreeMap, DVec3, R, Report, Value, json, weights::Weights};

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

// An unsigned area cannot distinguish a flipped patch. Comparing rest and
// posed normals directly would also flag a rigid half-turn. Instead compare
// with the surrounding one-ring in each pose, excluding the face itself.
fn neighborhood(points: &[DVec3], faces: &[[usize; 3]]) -> Vec<DVec3> {
    let mut sums = vec![DVec3::ZERO; points.len()];
    for &face in faces {
        let [a, b, c] = face.map(|i| points[i]);
        let n = (b - a).cross(c - a);
        for i in face {
            sums[i] += n;
        }
    }
    sums
}

fn reversed(face: [usize; 3], old: DVec3, new: DVec3, rest: &[DVec3], posed: &[DVec3]) -> bool {
    // Require agreement at two corners, with cosines >0.9 then <-0.9.
    let aligned = |a: DVec3, b: DVec3| {
        let dot = a.dot(b);
        dot > 0. && dot * dot > 0.81 * a.length_squared() * b.length_squared()
    };
    face.into_iter()
        .filter(|&i| aligned(-new, posed[i] - new) && aligned(old, rest[i] - old))
        .count()
        >= 2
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
            params["rig_max_edge_strain"].as_f64().unwrap_or(1.65),
            "Inspect the joint pivot and smooth weight falloff across this edge.",
        ),
        (
            "rig_edge_compression",
            params["rig_min_edge_ratio"].as_f64().unwrap_or(0.45),
            "Redistribute weights around the pinched edge or add a flexion corrective.",
        ),
        (
            "rig_area_expansion",
            params["rig_max_area_ratio"].as_f64().unwrap_or(2.2),
            "Reduce local area growth; review overlapping weights and corrective shapes.",
        ),
        (
            "rig_area_collapse",
            params["rig_min_area_ratio"].as_f64().unwrap_or(0.25),
            "Check twist distribution and restore volume with weights or a corrective.",
        ),
    ];
    let mut stats = BTreeMap::new();
    let mut sums = vec![0.; weights.groups()];
    let rest_normals = neighborhood(a, faces);
    let posed_normals = neighborhood(b, faces);
    let mut flipped = BTreeMap::new();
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
        if reversed(face, old, new, &rest_normals, &posed_normals) {
            let name = weights.dominant(face, &mut sums);
            bone = Some(name);
            let entry = flipped.entry(name).or_insert((0usize, face));
            entry.0 += 1;
        }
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
    for (bone, (count, triangle)) in flipped {
        report.issue("rig_local_inversion",false,count as f64,
            "Inspect this possible fold-over against its neighboring faces; adjust weights or add a corrective.",
            json!({"bone":bone,"count":count,"triangle":triangle}));
    }
    for ((k, bone), peak) in stats {
        let (kind, limit, hint) = limits[k];
        let error = k != 1 || peak.ratio < 0.25;
        let severity = if k % 2 == 1 {
            1. - peak.ratio
        } else {
            peak.ratio
        };
        let mut details = json!({"bone":bone,"ratio":peak.ratio,"limit":limit,"count":peak.count,"triangle":peak.triangle});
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
                json!({
                    "triangles":pair,"vertices":pair.map(|i|faces[i]),
                    "bones":pair.map(|i|weights.dominant(faces[i],&mut sums))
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
    fn local_reversal_is_not_a_rigid_turn() {
        let a = [DVec3::ZERO, DVec3::X, DVec3::Y, -DVec3::Y];
        let mut b = a.map(|p| DVec3::new(p.x, -p.y, -p.z));
        let faces = [[0, 1, 2], [1, 0, 3]];
        let rest = neighborhood(&a, &faces);
        assert!(!reversed(
            faces[0],
            DVec3::Z,
            -DVec3::Z,
            &rest,
            &neighborhood(&b, &faces)
        ));
        b[3] = -DVec3::Y;
        assert!(reversed(
            faces[0],
            DVec3::Z,
            -DVec3::Z,
            &rest,
            &neighborhood(&b, &faces)
        ));
    }
}
