//! Independent, analytically known results across the real script boundary.
#[path = "support/scene.rs"]
mod scene;
use ba_core::dom::{Handle, Kind, mesh::MeshGeometry};
use scene::{Scene, shared_engine};
use serde_json::{Value, json};
use std::ffi::{CStr, CString};
use tear_pbt::prelude::*;

fn create_mesh_object(
    s: &mut Scene<'_>,
    name: &str,
    verts: &[[f64; 3]],
    faces: &[[u32; 3]],
    location: [f64; 3],
    scale: [f64; 3],
) -> Handle {
    let positions: Vec<[f32; 3]> = verts.iter().map(|p| p.map(|x| x as f32)).collect();
    let mut face_offsets = Vec::with_capacity(faces.len() + 1);
    let mut corner_verts = Vec::with_capacity(faces.len() * 3);
    if !faces.is_empty() {
        face_offsets.push(0);
    }
    for face in faces {
        for &index in face {
            let index = i32::try_from(index).expect("vertex index fits i32");
            assert!(
                index >= 0 && (index as usize) < positions.len(),
                "{name}: face index {index} out of range"
            );
            corner_verts.push(index);
        }
        face_offsets.push(i32::try_from(corner_verts.len()).expect("face offset fits i32"));
    }
    let geometry = MeshGeometry {
        positions,
        face_offsets,
        corner_verts,
        sharp_face: vec![true; faces.len()],
        ..Default::default()
    };
    let mesh = s
        .engine
        .create(Kind::Mesh, name)
        .expect("create mesh datablock");
    let object = s
        .engine
        .create_object(name, Some(mesh))
        .expect("create mesh object");
    s.engine
        .mesh_replace(mesh, &geometry)
        .unwrap_or_else(|e| panic!("mesh_replace {name}: {e}"));
    s.engine
        .set_json(object, "location", json!(location))
        .expect("set location");
    s.engine
        .set_json(object, "scale", json!(scale))
        .expect("set scale");
    object
}

#[tear_pbt::test(profile = "pr")]
fn transformed_card() {
    let cases = r#gen::tuple((
        r#gen::i32_range(-40..=40),
        r#gen::i32_range(1..=20),
        r#gen::i32_range(1..=20),
        r#gen::bool(),
        r#gen::i32_range(1..=5),
        r#gen::i32_range(-5..=5),
    ));
    property(cases, |_, (x, w, h, closed, scale, shift)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let root = tempfile::tempdir().unwrap();
            let positions: Vec<[f64; 3]> = vec![
                [0.0, 0.0, 0.0],
                [f64::from(w), 0.0, 0.0],
                [0.0, f64::from(h), 0.0],
                [0.0, 0.0, 1.0],
            ];
            let faces: Vec<[u32; 3]> = if closed {
                vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
            } else {
                vec![[0, 1, 2]]
            };
            let object = create_mesh_object(
                &mut s,
                "Card",
                &positions,
                &faces,
                [f64::from(x), 1.0, 3.0],
                [-f64::from(scale), 1.0, 1.0],
            );
            s.engine
                .shape_key_add(object, "Basis", false)
                .expect("Basis shape key");
            let key = s
                .engine
                .shape_key_add(object, "Offset", false)
                .expect("Offset shape key");
            for (index, p) in positions.iter().enumerate() {
                s.engine
                    .key_block_set_point(
                        key,
                        index,
                        [p[0] as f32, p[1] as f32, p[2] as f32 + 2.0 * shift as f32],
                    )
                    .expect("shape key point");
            }
            s.engine
                .set_json(key, "value", json!(0.5))
                .expect("shape key value");
            s.engine.flush_deferred().expect("flush deferred");
            let qa = s.ok(
                "export.glb",
                json!({"path": root.path().join("card.glb").to_string_lossy().to_string()}),
            );
            assert_eq!(s.engine.items(Kind::Object).len(), 1);
            assert_eq!(qa["triangles"], if closed { 4 } else { 1 });
            assert_eq!(qa["degenerate_tris"], 0);
            assert_eq!(qa["non_manifold_edges"], if closed { 0 } else { 3 });
            let z = f64::from(i32::from(closed));
            assert_eq!(
                qa["bounds_yup"],
                json!({
                    "min": [
                        f64::from(x) - f64::from(w) * f64::from(scale),
                        3.0 + f64::from(shift),
                        -1.0 - f64::from(h),
                    ],
                    "max": [
                        f64::from(x),
                        3.0 + f64::from(shift) + z,
                        -1.0,
                    ],
                    "size": [
                        f64::from(w) * f64::from(scale),
                        z,
                        f64::from(h),
                    ],
                })
            );
            assert_eq!(
                qa["bytes"],
                root.path().join("card.glb").metadata().unwrap().len()
            );
        })
    })
    .property_id("P-GLB-QA")
    .title("Y-up bounds and edge incidence for morphed, reflected open and closed meshes")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn one_changed_pixel() {
    let cases = r#gen::tuple((
        r#gen::u32_range(0..=7),
        r#gen::u32_range(0..=7),
        r#gen::u8_range(1..=255),
        r#gen::bool(),
    ));
    property(cases, |_, (x, y, delta, above)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let root = tempfile::tempdir().unwrap();
            let mut img = image::RgbImage::new(8, 8);
            img.save(root.path().join("a.png")).unwrap();
            img.put_pixel(x, y, image::Rgb([delta, 0, 0]));
            img.save(root.path().join("b.png")).unwrap();
            let path_a = root.path().join("a.png");
            let path_b = root.path().join("b.png");
            let threshold = delta - u8::from(above);
            let single = s.ok(
                "image.stats",
                json!({"path": path_b.to_string_lossy().to_string(), "mask": "r>0"}),
            );
            let diff = s.ok(
                "image.diff",
                json!({
                    "a": path_a.to_string_lossy().to_string(),
                    "b": path_b.to_string_lossy().to_string(),
                    "threshold": threshold,
                }),
            );
            let stats = s.ok(
                "image.stats",
                json!({"paths": [
                    path_b.to_string_lossy().to_string(),
                    path_a.to_string_lossy().to_string(),
                ]}),
            );
            let pairs = s.ok(
                "image.diff",
                json!({
                    "sequence": root.path().join("*.png").to_string_lossy().to_string(),
                    "threshold": threshold,
                }),
            );
            let result = json!([
                single["mask"]["bbox"],
                single["r"]["max"],
                diff["changed_pixels"],
                diff["identical"],
                diff["max_abs_diff"],
                stats["results"]
                    .as_array()
                    .expect("stats results")
                    .iter()
                    .map(|v| v["r"]["max"].clone())
                    .collect::<Vec<_>>(),
                pairs["results"]
                    .as_array()
                    .expect("pair results")
                    .iter()
                    .map(|v| v["changed_pixels"].clone())
                    .collect::<Vec<_>>(),
            ]);
            assert_eq!(
                result,
                json!([
                    [x, y, x, y],
                    delta,
                    u8::from(above),
                    false,
                    delta,
                    [delta, 0],
                    [u8::from(above)]
                ])
            );
        })
    })
    .property_id("P-IMG-CODEMODE")
    .title("Mask location, exact identity and strict channel thresholds in Code Mode")
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial asset QA: topology, winding, degenerates, extreme bounds and
// loud MatGraph/shader failures.
// ---------------------------------------------------------------------------

fn box_mesh(min: [f64; 3], max: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let verts = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let faces = vec![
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
    (verts, faces)
}

fn shared_vertex_cubes() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (a_verts, mut faces) = box_mesh([-1.0; 3], [0.0; 3]);
    let (b_verts, b_faces) = box_mesh([0.0; 3], [1.0; 3]);
    let mut verts = a_verts;
    let mut map = vec![0u32; b_verts.len()];
    map[0] = 6;
    for (i, &p) in b_verts.iter().enumerate().skip(1) {
        map[i] = u32::try_from(verts.len()).unwrap();
        verts.push(p);
    }
    for face in b_faces {
        faces.push(face.map(|i| map[i as usize]));
    }
    (verts, faces)
}

#[allow(clippy::too_many_arguments)]
fn author_and_export(
    s: &mut Scene<'_>,
    root: &std::path::Path,
    name: &str,
    verts: &[[f64; 3]],
    faces: &[[u32; 3]],
    location: [f64; 3],
    scale: [f64; 3],
    file: &str,
) -> Value {
    create_mesh_object(s, name, verts, faces, location, scale);
    let report = s.ok(
        "export.glb",
        json!({
            "path": root.join(file).to_string_lossy().to_string(),
            "objects": [name],
        }),
    );
    assert_eq!(report["objects"], 1, "export QA objects: {report}");
    assert!(
        report["bytes"].as_u64().is_some_and(|n| n > 0),
        "export QA bytes: {report}"
    );
    assert_eq!(
        report["bytes"].as_u64().unwrap(),
        root.join(file).metadata().unwrap().len(),
        "export QA byte count"
    );
    report
}

fn assert_bounds_yup(report: &Value, min: [f64; 3], max: [f64; 3], tol: f64, what: &str) {
    let bounds = &report["bounds_yup"];
    for (axis, expected) in min.iter().enumerate() {
        let got = bounds["min"][axis].as_f64().unwrap();
        assert!(
            (got - expected).abs() <= tol && got.is_finite(),
            "{what}: bounds_yup.min[{axis}] {got} vs {expected}, tol {tol}: {report}"
        );
    }
    for (axis, expected) in max.iter().enumerate() {
        let got = bounds["max"][axis].as_f64().unwrap();
        assert!(
            (got - expected).abs() <= tol && got.is_finite(),
            "{what}: bounds_yup.max[{axis}] {got} vs {expected}, tol {tol}: {report}"
        );
    }
    for axis in 0..3 {
        let got = bounds["size"][axis].as_f64().unwrap();
        let want = max[axis] - min[axis];
        assert!(
            (got - want).abs() <= 2.0 * tol && got.is_finite(),
            "{what}: bounds_yup.size[{axis}] {got} vs {want}, tol {}, {report}",
            2.0 * tol
        );
    }
}

fn world_yup_bounds(
    local: ([f64; 3], [f64; 3]),
    location: [f64; 3],
    scale: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for axis in 0..3 {
        let a = location[axis] + local.0[axis] * scale[axis];
        let b = location[axis] + local.1[axis] * scale[axis];
        lo[axis] = a.min(b);
        hi[axis] = a.max(b);
    }
    ([lo[0], lo[2], -hi[1]], [hi[0], hi[2], -lo[1]])
}

struct QaCase {
    name: &'static str,
    verts: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    tris: u64,
    degenerate: u64,
    non_manifold: u64,
    inspect: Option<(u64, u64, bool)>,
}

/// P-GLB-QA-2: non-manifold edges and degenerate zero-area triangles are
/// counted exactly, and vertex-pinched topology is refused by mesh.inspect.
#[test]
fn asset_qa_detects_non_manifold_edges_and_degenerates() {
    let root = tempfile::tempdir().unwrap();
    let cases = vec![
        QaCase {
            name: "OpenTri",
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            tris: 1,
            degenerate: 0,
            non_manifold: 3,
            inspect: Some((0, 3, false)),
        },
        QaCase {
            name: "Fan3",
            verts: vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            faces: vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
            tris: 3,
            degenerate: 0,
            non_manifold: 7,
            inspect: Some((1, 6, false)),
        },
        QaCase {
            name: "Collinear",
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            faces: vec![[0, 1, 2]],
            tris: 1,
            degenerate: 1,
            non_manifold: 3,
            inspect: Some((0, 3, false)),
        },
        QaCase {
            name: "Collapsed",
            verts: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            faces: vec![[0, 1, 2]],
            tris: 1,
            degenerate: 1,
            non_manifold: 1,
            inspect: None,
        },
    ];
    for QaCase {
        name,
        verts,
        faces,
        tris,
        degenerate,
        non_manifold,
        inspect,
    } in cases
    {
        shared_engine(|engine| {
            let mut s = Scene::new(engine);
            let file = format!("{name}.glb");
            let report = author_and_export(
                &mut s,
                root.path(),
                name,
                &verts,
                &faces,
                [0.0; 3],
                [1.0; 3],
                &file,
            );
            assert_eq!(report["triangles"], tris, "{name}: {report}");
            assert_eq!(report["degenerate_tris"], degenerate, "{name}: {report}");
            assert_eq!(
                report["non_manifold_edges"], non_manifold,
                "{name}: {report}"
            );
            let (local_min, local_max) = (
                [
                    verts.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min),
                    verts.iter().map(|v| v[1]).fold(f64::INFINITY, f64::min),
                    verts.iter().map(|v| v[2]).fold(f64::INFINITY, f64::min),
                ],
                [
                    verts.iter().map(|v| v[0]).fold(f64::NEG_INFINITY, f64::max),
                    verts.iter().map(|v| v[1]).fold(f64::NEG_INFINITY, f64::max),
                    verts.iter().map(|v| v[2]).fold(f64::NEG_INFINITY, f64::max),
                ],
            );
            let (min, max) = world_yup_bounds((local_min, local_max), [0.0; 3], [1.0; 3]);
            assert_bounds_yup(&report, min, max, 1e-6, name);
            if let Some((inspect_non_manifold, inspect_boundary, watertight)) = inspect {
                let metrics = s.ok("mesh.inspect", json!({"object": name}));
                assert_eq!(
                    metrics["non_manifold_edges"], inspect_non_manifold,
                    "{name}: {metrics}"
                );
                assert_eq!(
                    metrics["boundary_edges"], inspect_boundary,
                    "{name}: {metrics}"
                );
                assert_eq!(metrics["watertight"], watertight, "{name}: {metrics}");
            }
        });
    }

    // Two closed cubes touching at one vertex are edge-manifold (every edge
    // has two faces) but not vertex-manifold; inspect must refuse the pinch.
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let (verts, faces) = shared_vertex_cubes();
        let report = author_and_export(
            &mut s,
            root.path(),
            "Bowtie",
            &verts,
            &faces,
            [0.0; 3],
            [1.0; 3],
            "bowtie.glb",
        );
        assert_eq!(report["triangles"], 24, "{report}");
        assert_eq!(report["degenerate_tris"], 0, "{report}");
        assert_eq!(report["non_manifold_edges"], 0, "{report}");
        let metrics = s.ok("mesh.inspect", json!({"object": "Bowtie"}));
        assert_eq!(metrics["watertight"], false, "{metrics}");
        assert_eq!(metrics["non_manifold_edges"], 0, "{metrics}");
        assert_eq!(metrics["boundary_edges"], 0, "{metrics}");
        assert_eq!(metrics["connected_components"], 1, "{metrics}");
        assert!(
            (metrics["signed_volume"].as_f64().unwrap() - 2.0).abs() < 1e-6,
            "{metrics}"
        );
    });
}

/// P-GLB-QA-3: inverted and inconsistently flipped winding are preserved as
/// negative/inconsistent signed volume, including through a GLB round-trip.
#[test]
fn asset_qa_reports_flipped_winding_and_preserves_orientation() {
    let root = tempfile::tempdir().unwrap();
    let (verts, faces) = box_mesh([-1.0; 3], [1.0; 3]);
    let reversed: Vec<[u32; 3]> = faces
        .iter()
        .map(|face| [face[0], face[2], face[1]])
        .collect();
    let mut one_flipped = faces.clone();
    one_flipped[0] = [one_flipped[0][0], one_flipped[0][2], one_flipped[0][1]];

    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let report = author_and_export(
            &mut s,
            root.path(),
            "Inverted",
            &verts,
            &reversed,
            [0.0; 3],
            [1.0; 3],
            "inverted.glb",
        );
        assert_eq!(report["triangles"], 12, "{report}");
        assert_eq!(report["degenerate_tris"], 0, "{report}");
        assert_eq!(report["non_manifold_edges"], 0, "{report}");
        let metrics = s.ok("mesh.inspect", json!({"object": "Inverted"}));
        assert_eq!(metrics["watertight"], true, "{metrics}");
        assert_eq!(metrics["non_manifold_edges"], 0, "{metrics}");
        assert_eq!(metrics["boundary_edges"], 0, "{metrics}");
        assert!(
            (metrics["signed_volume"].as_f64().unwrap() + 8.0).abs() < 1e-5,
            "inverted cube must have negative volume: {metrics}"
        );

        let report = author_and_export(
            &mut s,
            root.path(),
            "OneFlipped",
            &verts,
            &one_flipped,
            [0.0; 3],
            [1.0; 3],
            "one_flipped.glb",
        );
        assert_eq!(report["triangles"], 12, "{report}");
        assert_eq!(report["non_manifold_edges"], 0, "{report}");
        let metrics = s.ok("mesh.inspect", json!({"object": "OneFlipped"}));
        assert_eq!(metrics["watertight"], false, "{metrics}");
        assert_eq!(metrics["non_manifold_edges"], 0, "{metrics}");
        assert_eq!(metrics["boundary_edges"], 0, "{metrics}");
        let volume = metrics["signed_volume"].as_f64().unwrap();
        assert!(
            volume.is_finite() && (volume - 8.0).abs() > 1e-6,
            "{metrics}"
        );
    });

    // Re-import the inverted GLB: winding must not be silently corrected.
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let imported = s.ok(
            "asset.import",
            json!({
                "path": root.path().join("inverted.glb").to_string_lossy(),
                "merge_vertices": true,
            }),
        );
        let objects = imported["datablocks"]["objects"]
            .as_array()
            .unwrap_or_else(|| panic!("missing objects: {imported}"));
        let name = objects
            .iter()
            .filter_map(|v| v.as_str())
            .find(|name| *name == "Inverted")
            .unwrap_or_else(|| panic!("Inverted not imported: {imported}"));
        let metrics = s.ok("mesh.inspect", json!({"object": name}));
        assert_eq!(metrics["watertight"], true, "{metrics}");
        assert!(
            (metrics["signed_volume"].as_f64().unwrap() + 8.0).abs() < 1e-5,
            "GLB round-trip flipped winding: {metrics}"
        );
    });
}

/// P-GLB-QA-4: 1 mm and 10 km objects and far-from-origin transforms keep
/// finite, correctly mapped Y-up bounds and exact sizes within f32 precision.
#[test]
fn asset_qa_extreme_scale_and_far_origin_bounds() {
    let root = tempfile::tempdir().unwrap();
    let (verts, faces) = box_mesh([-0.5; 3], [0.5; 3]);
    let cases: [(&str, [f64; 3], [f64; 3], f64); 3] = [
        ("Millimetre", [0.0; 3], [1e-3; 3], 1e-8),
        ("TenKilometre", [0.0; 3], [10_000.0, 10_000.0, 100.0], 2e-2),
        (
            "FarOrigin",
            [1_000_000.0, -2_000_000.0, 3_000_000.0],
            [1.0; 3],
            0.5,
        ),
    ];
    for (name, location, scale, tol) in cases {
        shared_engine(|engine| {
            let mut s = Scene::new(engine);
            let file = format!("{name}.glb");
            let report = author_and_export(
                &mut s,
                root.path(),
                name,
                &verts,
                &faces,
                location,
                scale,
                &file,
            );
            assert_eq!(report["triangles"], 12, "{name}: {report}");
            assert_eq!(report["degenerate_tris"], 0, "{name}: {report}");
            assert_eq!(report["non_manifold_edges"], 0, "{name}: {report}");
            let (min, max) = world_yup_bounds(([-0.5; 3], [0.5; 3]), location, scale);
            assert_bounds_yup(&report, min, max, tol, name);
            let size = &report["bounds_yup"]["size"];
            for axis in 0..3 {
                let got = size[axis].as_f64().unwrap();
                assert!(
                    got.is_finite() && got > 0.0,
                    "{name}: non-positive size[{axis}]={got}: {report}"
                );
            }
            if name == "FarOrigin" {
                assert!(
                    size[0].as_f64().unwrap() > 0.5 && size[2].as_f64().unwrap() > 0.5,
                    "{report}"
                );
            }
        });
    }
}

fn last_error_string() -> String {
    unsafe { CStr::from_ptr(ba_ffi::ba_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn cstr(text: &str) -> CString {
    CString::new(text).expect("CString without NUL")
}

fn expect_invalid(status: ba_ffi::BaStatus, needle: &str, what: &str) -> String {
    let message = last_error_string();
    assert_eq!(
        status,
        ba_ffi::BaStatus::InvalidArgument,
        "{what}: {message}"
    );
    assert!(
        message
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase()),
        "{what}: expected {needle:?} in error {message:?}"
    );
    message
}

fn expected_pbr() -> ba_ffi::BaPbr {
    ba_ffi::BaPbr {
        base_color: [0.25, 0.5, 0.75],
        metallic: 0.3,
        roughness: 0.42,
        ior: 1.45,
        specular: 0.5,
        coat: 0.0,
        coat_roughness: 0.0,
        transmission: 0.0,
        sss: 0.0,
        aniso: 0.0,
        emission: [0.0; 3],
        emission_strength: 0.0,
        volume_absorption_color: [0.0; 3],
        volume_absorption_density: 0.0,
        volume_scatter_color: [0.0; 3],
        volume_scatter_density: 0.0,
        volume_anisotropy: 0.0,
        thin_wall: 0,
        bump: 0.0,
        noise_scale: 0.0,
    }
}

/// P-MATGRAPH-1: invalid node types, sockets, compatible-type violations,
/// cycles and non-finite scalar inputs fail with explicit errors and leave
/// the material and its graph unchanged.
#[test]
fn matgraph_invalid_sockets_and_inputs_fail_loudly() {
    let material_name = "Mat";
    let mat = expected_pbr();
    let mut engine = ba_core::dom::NativeEngine::new().unwrap();
    let ((), _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        use ba_ffi::{
            BA_MAT_BASE_COLOR, BA_MAT_METALLIC, BA_MAT_ROUGHNESS, BaStatus, ba_material_get_color,
            ba_material_get_float, ba_scene_pbr, ba_shader_link, ba_shader_node_add,
            ba_shader_set_float,
        };
        let mut mat_id = 0u32;
        assert_eq!(
            ba_scene_pbr(scene, cstr(material_name).as_ptr(), &mat, &mut mat_id),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let read_float = |param: u32| -> f32 {
            let mut value = f32::NAN;
            assert_eq!(
                ba_material_get_float(scene, mat_id, param, &mut value),
                BaStatus::Ok,
                "{}",
                last_error_string()
            );
            value
        };
        let read_color = || -> [f32; 4] {
            let mut rgba = [f32::NAN; 4];
            assert_eq!(
                ba_material_get_color(scene, mat_id, BA_MAT_BASE_COLOR, rgba.as_mut_ptr()),
                BaStatus::Ok,
                "{}",
                last_error_string()
            );
            rgba
        };
        assert!((read_float(BA_MAT_ROUGHNESS) - 0.42).abs() < 1e-6);
        assert!((read_float(BA_MAT_METALLIC) - 0.3).abs() < 1e-6);
        let rgba = read_color();
        for (got, want) in rgba[..3].iter().zip([0.25, 0.5, 0.75]) {
            assert!((got - want).abs() < 1e-6, "{rgba:?}");
        }

        // Unknown node type fails loudly and must not burn an id or add a node.
        let mut bad_node = 0u32;
        let status = ba_shader_node_add(
            scene,
            mat_id,
            cstr("not_a_real_shader_node").as_ptr(),
            &mut bad_node,
        );
        expect_invalid(status, "unknown shader node", "unknown node type");

        let mut noise = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("noise").as_ptr(), &mut noise),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        assert_eq!(noise, 2, "failed node add consumed an id");
        let mut emission = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("emission").as_ptr(), &mut emission),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let mut math_a = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("math").as_ptr(), &mut math_a),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let mut math_b = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("math").as_ptr(), &mut math_b),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let mut value_node = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("value").as_ptr(), &mut value_node),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        assert_eq!(value_node, 6, "node ids must be contiguous after a refusal");

        // Unknown output socket names the node, socket and valid outputs.
        let status = ba_shader_link(
            scene,
            mat_id,
            noise,
            cstr("NotAnOutput").as_ptr(),
            1,
            cstr("Roughness").as_ptr(),
        );
        let message = expect_invalid(status, "no output", "unknown output socket");
        assert!(
            message.to_ascii_lowercase().contains("valid outputs"),
            "{message}"
        );
        assert!(message.contains("ShaderNodeTexNoise"), "{message}");

        // Unknown input socket names the node, socket and valid inputs.
        let status = ba_shader_link(
            scene,
            mat_id,
            noise,
            cstr("Fac").as_ptr(),
            1,
            cstr("NotAnInput").as_ptr(),
        );
        let message = expect_invalid(status, "no input", "unknown input socket");
        assert!(
            message.to_ascii_lowercase().contains("valid inputs"),
            "{message}"
        );
        assert!(message.contains("ShaderNodeBsdfPrincipled"), "{message}");

        // Closure output cannot feed a data input, and data cannot feed the surface slot.
        let status = ba_shader_link(
            scene,
            mat_id,
            emission,
            cstr("Emission").as_ptr(),
            1,
            cstr("Roughness").as_ptr(),
        );
        expect_invalid(status, "incompatible shader sockets", "closure to data");
        let status = ba_shader_link(
            scene,
            mat_id,
            noise,
            cstr("Fac").as_ptr(),
            0,
            cstr("Surface").as_ptr(),
        );
        expect_invalid(
            status,
            "incompatible shader sockets",
            "data to closure output",
        );

        // A valid edge, then the reverse edge must be refused as a cycle.
        assert_eq!(
            ba_shader_link(
                scene,
                mat_id,
                math_a,
                cstr("Value").as_ptr(),
                math_b,
                cstr("Value").as_ptr(),
            ),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let status = ba_shader_link(
            scene,
            mat_id,
            math_b,
            cstr("Value").as_ptr(),
            math_a,
            cstr("Value").as_ptr(),
        );
        expect_invalid(status, "shader cycle", "cyclic node graph");

        // Non-finite scalar inputs are refused before touching the socket.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let status = ba_shader_set_float(scene, mat_id, noise, cstr("Scale").as_ptr(), bad);
            expect_invalid(status, "nonfinite", "non-finite scalar");
        }
        let status = ba_shader_set_float(scene, mat_id, noise, cstr("NoSuchInput").as_ptr(), 1.0);
        let message = expect_invalid(status, "no input or property", "missing setter input");
        assert!(
            message.to_ascii_lowercase().contains("valid inputs"),
            "{message}"
        );

        // None of the failures changed the material's authored values.
        assert!((read_float(BA_MAT_ROUGHNESS) - 0.42).abs() < 1e-6);
        assert!((read_float(BA_MAT_METALLIC) - 0.3).abs() < 1e-6);
        let rgba_after = read_color();
        for (got, want) in rgba_after[..3].iter().zip([0.25, 0.5, 0.75]) {
            assert!((got - want).abs() < 1e-6, "{rgba_after:?}");
        }
    });

    // Inspect the graph directly after the scene scope: no failed call left a
    // stray node or link, and the material still has its principled surface.
    let material = engine
        .find(ba_core::dom::Kind::Material, material_name)
        .expect("material");
    let tree = engine
        .node_tree(material)
        .expect("tree")
        .expect("node tree");
    let nodes = engine.nodes(tree).expect("nodes");
    assert_eq!(nodes.len(), 7, "node count after failures");
    let links = engine.links(tree).expect("links");
    assert_eq!(
        links.len(),
        2,
        "only the original surface and valid A->B link remain"
    );
    let noise_node = nodes
        .iter()
        .copied()
        .find(|&node| {
            engine
                .value(node)
                .is_ok_and(|v| v.string("idname") == "ShaderNodeTexNoise")
        })
        .expect("noise node");
    let scale = engine
        .find_socket(noise_node, "Scale")
        .expect("Scale socket");
    let value = engine.value(scale).expect("socket value");
    let default = value.follow("default_value").expect("default_value");
    assert!(
        (default.float("value") - 5.0).abs() < 1e-6,
        "NaN set corrupted scale: {}",
        default.float("value")
    );
}

/// P-MATGRAPH-2: the same loud-error contract holds on the standalone film
/// scene MaterialGraph path.
#[test]
fn film_matgraph_invalid_operations_fail_loudly() {
    let root = tempfile::tempdir().unwrap();
    let mut scene = 0u64;
    unsafe {
        use ba_ffi::{
            BA_MAT_BASE_COLOR, BA_MAT_ROUGHNESS, BaMaterial, BaStatus, ba_material_get_color,
            ba_material_get_float, ba_scene_free, ba_scene_material, ba_scene_new,
            ba_scene_save_blend, ba_shader_link, ba_shader_node_add, ba_shader_set_float,
            ba_shader_set_vec,
        };
        assert_eq!(
            ba_scene_new(&mut scene),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let mat = BaMaterial {
            rgb: [0.2, 0.4, 0.6],
            metallic: 0.25,
            roughness: 0.4,
            emission: [0.0; 3],
            strength: 0.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 0.0,
        };
        let mut mat_id = 0u32;
        assert_eq!(
            ba_scene_material(scene, cstr("FilmMat").as_ptr(), &mat, &mut mat_id),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let roughness = |scene: u64| {
            let mut value = f32::NAN;
            assert_eq!(
                ba_material_get_float(scene, mat_id, BA_MAT_ROUGHNESS, &mut value),
                BaStatus::Ok,
                "{}",
                last_error_string()
            );
            value
        };
        let color = |scene: u64| {
            let mut rgba = [f32::NAN; 4];
            assert_eq!(
                ba_material_get_color(scene, mat_id, BA_MAT_BASE_COLOR, rgba.as_mut_ptr()),
                BaStatus::Ok,
                "{}",
                last_error_string()
            );
            rgba
        };
        assert!((roughness(scene) - 0.4).abs() < 1e-6);
        let initial_color = color(scene);
        assert!((initial_color[0] - 0.2).abs() < 1e-6, "{initial_color:?}");

        let mut bad = 0u32;
        expect_invalid(
            ba_shader_node_add(scene, mat_id, cstr("nope_node").as_ptr(), &mut bad),
            "unknown",
            "film unknown node",
        );
        let mut noise = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("noise").as_ptr(), &mut noise),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        let mut math_a = 0u32;
        let mut math_b = 0u32;
        for node in [&mut math_a, &mut math_b] {
            assert_eq!(
                ba_shader_node_add(scene, mat_id, cstr("math").as_ptr(), node),
                BaStatus::Ok,
                "{}",
                last_error_string()
            );
        }
        let status = ba_shader_link(
            scene,
            mat_id,
            noise,
            cstr("NotAnOutput").as_ptr(),
            1,
            cstr("roughness").as_ptr(),
        );
        let message = expect_invalid(status, "no output", "film unknown output");
        assert!(
            message.to_ascii_lowercase().contains("valid outputs"),
            "{message}"
        );
        let status = ba_shader_link(
            scene,
            mat_id,
            noise,
            cstr("fac").as_ptr(),
            1,
            cstr("NotAnInput").as_ptr(),
        );
        let message = expect_invalid(status, "no input", "film unknown input");
        assert!(
            message.to_ascii_lowercase().contains("valid inputs"),
            "{message}"
        );
        let mut emission = 0u32;
        assert_eq!(
            ba_shader_node_add(scene, mat_id, cstr("emission").as_ptr(), &mut emission),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        expect_invalid(
            ba_shader_link(
                scene,
                mat_id,
                emission,
                cstr("emission").as_ptr(),
                1,
                cstr("roughness").as_ptr(),
            ),
            "incompatible shader sockets",
            "film closure to data",
        );
        assert_eq!(
            ba_shader_link(
                scene,
                mat_id,
                math_a,
                cstr("value").as_ptr(),
                math_b,
                cstr("value1").as_ptr(),
            ),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        expect_invalid(
            ba_shader_link(
                scene,
                mat_id,
                math_b,
                cstr("value").as_ptr(),
                math_a,
                cstr("value2").as_ptr(),
            ),
            "shader cycle",
            "film cycle",
        );
        for bad in [f32::NAN, f32::INFINITY] {
            expect_invalid(
                ba_shader_set_float(scene, mat_id, noise, cstr("Scale").as_ptr(), bad),
                "nonfinite",
                "film non-finite scalar",
            );
        }
        let nan_vec = [f32::NAN, 0.0, 0.0];
        expect_invalid(
            ba_shader_set_vec(
                scene,
                mat_id,
                noise,
                cstr("Vector").as_ptr(),
                nan_vec.as_ptr(),
            ),
            "nonfinite",
            "film non-finite vector",
        );
        expect_invalid(
            ba_shader_set_float(scene, mat_id, noise, cstr("NoSuchInput").as_ptr(), 1.0),
            "no input/parameter",
            "film missing input",
        );

        // Failure must leave the material intact and still saveable.
        assert!((roughness(scene) - 0.4).abs() < 1e-6);
        let after_color = color(scene);
        for (got, want) in after_color.iter().zip(initial_color) {
            assert!(
                (got - want).abs() < 1e-6,
                "{after_color:?} vs {initial_color:?}"
            );
        }
        let path = cstr(&root.path().join("film.blend").to_string_lossy());
        assert_eq!(
            ba_scene_save_blend(scene, path.as_ptr()),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
        assert!(root.path().join("film.blend").metadata().unwrap().len() > 0);
        assert_eq!(
            ba_scene_free(scene),
            BaStatus::Ok,
            "{}",
            last_error_string()
        );
    }
}
