//! Blender 5.3.0 differential parity tests for modifier & deformer edge cases.
//!
//! Fixtures are generated directly by stock Blender 5.3.0 via
//! `tests/fixtures/eval/generate_modifier_parity.py`.

use ba_data_abi::blend::{
    Blend,
    mesh::{CustomNormals, Mesh, MeshDomain},
};
use ba_core::{
    SceneStore,
    blend_bridge::{evaluate_polygon_mesh, load_blend_to_store},
};
use ba_data_abi::scene_graph::Scene;
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Debug, Deserialize)]
struct Expected {
    kind: String,
    vert_count: usize,
    face_count: usize,
    corner_count: usize,
    positions: Vec<[f32; 3]>,
    #[serde(default)]
    corner_verts: Vec<usize>,
    #[serde(default)]
    corner_normals: Vec<[f32; 3]>,
    #[serde(default)]
    volume: Option<f64>,
    #[serde(default)]
    materials: Vec<i32>,
    #[serde(default)]
    has_uvs: bool,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/eval")
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn signed_volume(mesh: &Mesh) -> f64 {
    let mut vol = 0.0f64;
    for pair in mesh.face_offsets.windows(2) {
        let fv = &mesh.corner_verts[pair[0] as usize..pair[1] as usize];
        if fv.len() < 3 {
            continue;
        }
        let p0 = mesh.positions[fv[0] as usize].map(f64::from);
        for k in 1..fv.len() - 1 {
            let p1 = mesh.positions[fv[k] as usize].map(f64::from);
            let p2 = mesh.positions[fv[k + 1] as usize].map(f64::from);
            let cx = p1[1] * p2[2] - p1[2] * p2[1];
            let cy = p1[2] * p2[0] - p1[0] * p2[2];
            let cz = p1[0] * p2[1] - p1[1] * p2[0];
            vol += (p0[0] * cx + p0[1] * cy + p0[2] * cz) / 6.0;
        }
    }
    vol
}

fn point_to_segment_dist(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if denom > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    dist3(p, [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t])
}

/// For boolean results, manifold-rust may dissolve redundant collinear
/// valence-2 vertices created where a quad triangulation diagonal crosses a
/// cutter edge. Measure max distance from every evaluated vertex to the
/// expected vertex set and from every expected vertex to the evaluated mesh's
/// edges.
fn boolean_edge_hausdorff(mesh: &Mesh, exp_positions: &[[f32; 3]]) -> f32 {
    let a_to_b = mesh
        .positions
        .iter()
        .map(|&p| {
            exp_positions
                .iter()
                .map(|&q| dist3(p, q))
                .fold(f32::INFINITY, f32::min)
        })
        .fold(0.0f32, f32::max);
    let mut b_to_a = 0.0f32;
    for &q in exp_positions {
        let mut best = f32::INFINITY;
        for pair in mesh.face_offsets.windows(2) {
            let fv = &mesh.corner_verts[pair[0] as usize..pair[1] as usize];
            for k in 0..fv.len() {
                let a = mesh.positions[fv[k] as usize];
                let b = mesh.positions[fv[(k + 1) % fv.len()] as usize];
                best = best.min(point_to_segment_dist(q, a, b));
            }
        }
        b_to_a = b_to_a.max(best);
    }
    a_to_b.max(b_to_a)
}

fn hausdorff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    let one_way = |src: &[[f32; 3]], dst: &[[f32; 3]]| -> f32 {
        src.iter()
            .map(|&p| dst.iter().map(|&q| dist3(p, q)).fold(f32::INFINITY, f32::min))
            .fold(0.0f32, f32::max)
    };
    one_way(a, b).max(one_way(b, a))
}

fn corner_normals_of(mesh: &Mesh) -> Option<Vec<[f32; 3]>> {
    match mesh.custom_normals.as_ref()? {
        CustomNormals::Float(MeshDomain::Corner, v) => Some(v.clone()),
        CustomNormals::Float(MeshDomain::Point, v) => Some(
            mesh.corner_verts
                .iter()
                .map(|&i| v[i as usize])
                .collect(),
        ),
        _ => None,
    }
}

#[test]
fn blender_53_modifier_edge_case_parity() {
    let dir = fixture_dir();
    let blend_path = dir.join("modifier_parity.blend");
    let json_path = dir.join("modifier_parity_expected.json");
    let bytes = fs::read(&blend_path).expect("read modifier_parity.blend");
    let blend = Blend::parse(&bytes).expect("parse modifier_parity.blend");
    let expected: BTreeMap<String, Expected> =
        serde_json::from_slice(&fs::read(&json_path).expect("read expected json"))
            .expect("parse expected json");

    // Also verify full scene load produces zero unsupported-modifier warnings.
    let mut store = SceneStore::new(Scene::default().build().unwrap());
    let loaded = load_blend_to_store(&blend_path, &mut store).expect("load_blend_to_store");
    let mod_warnings: Vec<&String> = loaded
        .sidecar
        .warnings()
        .iter()
        .filter(|w| w.contains("unsupported modifier"))
        .collect();
    for w in &mod_warnings {
        eprintln!("WARNING: {w}");
    }

    let objects: Vec<_> = blend.objects().collect();
    let mut failures = Vec::new();
    for (name, exp) in &expected {
        let Some(obj) = objects.iter().find(|o| &o.name == name) else {
            failures.push(format!("{name}: missing object in .blend"));
            continue;
        };
        let Ok(mesh) = evaluate_polygon_mesh(&blend, &dir, obj.old) else {
            failures.push(format!("{name}: evaluate_polygon_mesh returned None"));
            continue;
        };
        match exp.kind.as_str() {
            "positions" => {
                if mesh.positions.len() != exp.vert_count {
                    failures.push(format!(
                        "{name}: vert_count got {} expected {}",
                        mesh.positions.len(),
                        exp.vert_count
                    ));
                    continue;
                }
                let max_err = mesh
                    .positions
                    .iter()
                    .zip(&exp.positions)
                    .map(|(&a, &b)| dist3(a, b))
                    .fold(0.0f32, f32::max);
                eprintln!("PARITY {name}: verts={} max_pos_err={max_err:.3e}", exp.vert_count);
                if max_err > 1e-4 {
                    failures.push(format!("{name}: max_pos_err={max_err:.3e} > 1e-4"));
                }
            }
            "positions_set" => {
                let h = hausdorff(&mesh.positions, &exp.positions);
                eprintln!(
                    "PARITY {name}: verts={}/{} faces={}/{} hausdorff={h:.3e}",
                    mesh.positions.len(),
                    exp.vert_count,
                    mesh.face_count(),
                    exp.face_count,
                );
                if mesh.positions.len() != exp.vert_count {
                    failures.push(format!(
                        "{name}: vert_count got {} expected {}",
                        mesh.positions.len(),
                        exp.vert_count
                    ));
                }
                if h > 1e-4 {
                    failures.push(format!("{name}: hausdorff={h:.3e} > 1e-4"));
                }
            }
            "exact_normals" => {
                let Some(cn) = corner_normals_of(&mesh) else {
                    failures.push(format!("{name}: missing custom corner normals"));
                    continue;
                };
                if mesh.positions.len() != exp.vert_count
                    || mesh.corner_verts.len() != exp.corner_count
                {
                    let h = hausdorff(&mesh.positions, &exp.positions);
                    failures.push(format!(
                        "{name}: topo mismatch verts={}/{} corners={}/{} hausdorff={h:.3e}",
                        mesh.positions.len(),
                        exp.vert_count,
                        mesh.corner_verts.len(),
                        exp.corner_count
                    ));
                    continue;
                }
                let same_order = mesh
                    .positions
                    .iter()
                    .zip(&exp.positions)
                    .all(|(&a, &b)| dist3(a, b) < 1e-4)
                    && mesh
                        .corner_verts
                        .iter()
                        .zip(&exp.corner_verts)
                        .all(|(&a, &b)| a as usize == b);
                let (pos_err, nrm_err) = if same_order {
                    let pe = mesh
                        .positions
                        .iter()
                        .zip(&exp.positions)
                        .map(|(&a, &b)| dist3(a, b))
                        .fold(0.0f32, f32::max);
                    let ne = cn
                        .iter()
                        .zip(&exp.corner_normals)
                        .map(|(&a, &b)| dist3(a, b))
                        .fold(0.0f32, f32::max);
                    (pe, ne)
                } else {
                    // Match corners by (position, normal) when face/corner order differs.
                    let pe = hausdorff(&mesh.positions, &exp.positions);
                    let mut ne = 0.0f32;
                    for (ci, &cv) in mesh.corner_verts.iter().enumerate() {
                        let p = mesh.positions[cv as usize];
                        let n = cn[ci];
                        let best = exp
                            .corner_verts
                            .iter()
                            .enumerate()
                            .filter(|&(_, &ev)| dist3(p, exp.positions[ev]) < 1e-4)
                            .map(|(ei, _)| dist3(n, exp.corner_normals[ei]))
                            .fold(f32::INFINITY, f32::min);
                        ne = ne.max(best);
                    }
                    (pe, ne)
                };
                eprintln!(
                    "PARITY {name}: verts={} corners={} same_order={same_order} max_pos_err={pos_err:.3e} max_nrm_err={nrm_err:.3e}",
                    exp.vert_count, exp.corner_count
                );
                if pos_err > 1e-4 {
                    failures.push(format!("{name}: max_pos_err={pos_err:.3e} > 1e-4"));
                }
                // Blender 5.3 quantizes custom_normal to INT16_2D (short2) via
                // BKE_lnor_spacevec_to_customdata (~3e-4 LSB rounding with
                // safe_acos_approx); ba-core keeps exact float32 normals.
                if nrm_err > 1e-3 {
                    failures.push(format!("{name}: max_nrm_err={nrm_err:.3e} > 1e-3"));
                }
            }
            "boolean" => {
                let vol = signed_volume(&mesh);
                let exp_vol = exp.volume.unwrap();
                let vol_err = (vol - exp_vol).abs();
                let h = boolean_edge_hausdorff(&mesh, &exp.positions);
                let mut mats: Vec<i32> = mesh.material_indices.clone();
                if mats.is_empty() {
                    mats.push(0);
                }
                mats.sort_unstable();
                mats.dedup();
                eprintln!(
                    "PARITY {name}: verts={}/{} vol={vol:.6} exp={exp_vol:.6} vol_err={vol_err:.3e} hausdorff={h:.3e} mats={mats:?}/{:?} uvs={}/{}",
                    mesh.positions.len(),
                    exp.vert_count,
                    exp.materials,
                    mesh.uvs.len(),
                    mesh.corner_verts.len(),
                );
                if vol_err > 1e-4 {
                    failures.push(format!("{name}: vol_err={vol_err:.3e} > 1e-4"));
                }
                if h > 1e-4 {
                    failures.push(format!("{name}: hausdorff={h:.3e} > 1e-4"));
                }
                if !exp.materials.is_empty() && mats != exp.materials {
                    failures.push(format!(
                        "{name}: materials got {mats:?} expected {:?}",
                        exp.materials
                    ));
                }
                if exp.has_uvs && mesh.uvs.len() != mesh.corner_verts.len() {
                    failures.push(format!(
                        "{name}: UVs missing ({} vs {})",
                        mesh.uvs.len(),
                        mesh.corner_verts.len()
                    ));
                }
            }
            other => panic!("unknown kind {other}"),
        }
    }

    assert!(
        mod_warnings.is_empty(),
        "unexpected unsupported-modifier warnings: {mod_warnings:?}"
    );
    assert!(
        failures.is_empty(),
        "parity failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}