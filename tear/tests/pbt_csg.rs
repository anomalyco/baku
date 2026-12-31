//! P-CSG: script and CLI `mesh.boolean` native CSG operands, topology and
//! algebra. Operands are closed meshes or sphere/box/cylinder primitives in
//! world Blender units. The command creates a new object and leaves inputs intact.

#[path = "support/scene.rs"]
mod scene;
use ba_core::dom::{Kind, NativeEngine, mesh::MeshGeometry};
use scene::{Scene, shared_engine};
use serde_json::{Map, Value, json};
use tear_pbt::prelude::*;

fn volume(result: &Value) -> f64 {
    if result["object"].is_null() {
        return 0.0;
    }
    result["signed_volume"]
        .as_f64()
        .unwrap_or_else(|| panic!("missing signed_volume: {result}"))
}

fn assert_solid(result: &Value, what: &str) {
    assert!(
        !result["object"].is_null(),
        "{what}: unexpected empty: {result}"
    );
    assert_eq!(
        result["watertight"], true,
        "{what}: not watertight: {result}"
    );
    assert_eq!(
        result["boundary_edges"], 0,
        "{what}: boundary edges: {result}"
    );
    assert_eq!(
        result["non_manifold_edges"], 0,
        "{what}: non-manifold edges: {result}"
    );
    assert!(
        result["vertices"].as_u64().is_some_and(|v| v > 0),
        "{what}: vertices: {result}"
    );
    assert!(
        result["triangles"].as_u64().is_some_and(|t| t > 0),
        "{what}: triangles: {result}"
    );
    assert!(
        result["connected_components"]
            .as_u64()
            .is_some_and(|c| c >= 1),
        "{what}: components: {result}"
    );
    assert!(
        result["genus"].as_u64().is_some(),
        "{what}: genus: {result}"
    );
    let v = result["signed_volume"]
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: missing signed_volume: {result}"));
    assert!(
        v.is_finite() && v > 0.,
        "{what}: signed_volume {v}: {result}"
    );
}

fn assert_same_metrics(a: &Value, b: &Value, what: &str) {
    for key in [
        "watertight",
        "vertices",
        "triangles",
        "non_manifold_edges",
        "boundary_edges",
        "connected_components",
        "genus",
    ] {
        assert_eq!(a[key], b[key], "{what}: {key} differs:\n{a}\n{b}");
    }
    assert_eq!(a["bbox"], b["bbox"], "{what}: bbox differs:\n{a}\n{b}");
    let va = volume(a);
    let vb = volume(b);
    let tol = 1e-6 * va.abs().max(vb.abs()).max(1e-12) + 1e-12;
    assert!((va - vb).abs() <= tol, "{what}: signed_volume {va} vs {vb}");
}

fn assert_volume_close(a: &Value, b: &Value, what: &str) {
    let va = volume(a);
    let vb = volume(b);
    let tol = 1e-4 * va.abs().max(vb.abs()).max(1e-9) + 1e-12;
    assert!(
        (va - vb).abs() <= tol,
        "{what}: volume {va} vs {vb}\n{a}\n{b}"
    );
}

fn add_operand(
    kind: u8,
    half: f64,
    center: [f64; 3],
    options: bool,
    name: &str,
    named: &mut Map<String, Value>,
) -> Value {
    let zero = center == [0.0, 0.0, 0.0];
    match kind % 4 {
        0 => {
            let mut operand = json!({
                "type": "box",
                "size": [2.0 * half, 2.0 * half, 2.0 * half],
            });
            if !zero || options {
                operand["center"] = json!(center);
            }
            operand
        }
        1 => {
            let mut operand = json!({"type": "sphere", "radius": half});
            if !zero || options {
                operand["center"] = json!(center);
            }
            if options {
                operand["segments"] = json!(12);
                operand["rings"] = json!(8);
            }
            operand
        }
        2 => {
            let mut operand = json!({
                "type": "cylinder",
                "radius": half,
                "height": 2.0 * half,
            });
            if !zero || options {
                operand["center"] = json!(center);
            }
            if options {
                operand["segments"] = json!(12);
            }
            operand
        }
        _ => {
            named.insert(
                name.to_string(),
                json!({
                    "size": [2.0 * half, 2.0 * half, 2.0 * half],
                    "center": center,
                }),
            );
            json!(name)
        }
    }
}

fn run_boolean(s: &mut Scene<'_>, params: &Value) -> Value {
    s.ok("mesh.boolean", params.clone())
}

fn mesh_geometry_of(engine: &NativeEngine, name: &str) -> MeshGeometry {
    let object = engine
        .find(Kind::Object, name)
        .unwrap_or_else(|e| panic!("missing original {name}: {e}"));
    let mesh = engine
        .ptr(object, "data")
        .unwrap_or_else(|e| panic!("{name}: data: {e}"))
        .unwrap_or_else(|| panic!("{name}: no mesh data"));
    engine
        .mesh_geometry(mesh)
        .unwrap_or_else(|e| panic!("{name}: geometry: {e}"))
}

fn mesh_buffers_equal(s: &Scene<'_>, a: &str, b: &str) -> bool {
    let ga = mesh_geometry_of(s.engine, a);
    let gb = mesh_geometry_of(s.engine, b);
    ga.positions == gb.positions && ga.corner_verts == gb.corner_verts
}

fn object_count(s: &mut Scene<'_>) -> usize {
    s.engine.items(Kind::Object).len()
}

fn snapshot(s: &mut Scene<'_>, names: &[String]) -> Value {
    let mut out = Map::new();
    for name in names {
        let object = s
            .engine
            .find(Kind::Object, name)
            .unwrap_or_else(|e| panic!("missing original {name}: {e}"));
        let geometry = mesh_geometry_of(s.engine, name);
        let co = geometry.positions.first().copied().unwrap_or([0.0; 3]);
        out.insert(
            name.clone(),
            json!({
                "vertices": geometry.positions.len(),
                "polygons": geometry.face_offsets.len().saturating_sub(1),
                "co": [f64::from(co[0]), f64::from(co[1]), f64::from(co[2])],
                "location": s.engine.get_json(object, "location").unwrap(),
                "rotation": s.engine.get_json(object, "rotation_euler").unwrap(),
                "scale": s.engine.get_json(object, "scale").unwrap(),
            }),
        );
    }
    Value::Object(out)
}

fn setup_named(s: &mut Scene<'_>, named: &Map<String, Value>) {
    for (name, spec) in named {
        let size: Vec<f64> = spec["size"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: size"))
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let center: Vec<f64> = spec["center"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: center"))
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!((size.len(), center.len()), (3, 3), "{name}: box spec");
        let half = [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0];
        let min = [
            center[0] - half[0],
            center[1] - half[1],
            center[2] - half[2],
        ];
        let max = [
            center[0] + half[0],
            center[1] + half[1],
            center[2] + half[2],
        ];
        let (verts, faces) = box_mesh(min, max);
        create_mesh(s, name, &verts, &faces);
    }
}

/// P-CSG-1. Random closed operands (named meshes and all primitives, single
/// and array cutters) exercise script and CLI entry points, topology, inspect
/// equivalence, repeatability, input preservation and volume algebra.
#[tear_pbt::test(profile = "pr")]
fn script_and_cli_boolean_algebra() {
    property(
        r#gen::tuple((
            r#gen::tuple((
                r#gen::u8_range(0..=3),
                r#gen::u8_range(0..=3),
                r#gen::u8_range(0..=3),
            )),
            r#gen::f64_range(0.20..=0.28),
            r#gen::f64_range(0.07..=0.12),
            r#gen::tuple((
                r#gen::f64_range(-0.10..=0.10),
                r#gen::f64_range(-0.04..=0.04),
                r#gen::f64_range(-0.04..=0.04),
            )),
            r#gen::u8_range(0..=8),
        )),
        |_, ((base_kind, cut_kind, extra_kind), base_half, cut_half, (dx, dy, dz), mode)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let op = match mode % 3 {
                    0 => "union",
                    1 => "difference",
                    _ => "intersect",
                };
                let form = mode / 3;
                let options = (base_kind + cut_kind) % 2 == 0;
                let mut named = Map::new();
                named.insert(
                    "Keep".into(),
                    json!({"size": [0.1, 0.1, 0.1], "center": [5.0, 0.0, 0.0]}),
                );
                let base = add_operand(
                    base_kind,
                    base_half,
                    [0.0, 0.0, 0.0],
                    options,
                    "SrcA",
                    &mut named,
                );
                let cutter_b = add_operand(
                    cut_kind,
                    cut_half,
                    [dx, dy, dz],
                    options,
                    "SrcB",
                    &mut named,
                );
                let cutter_c = (form == 2).then(|| {
                    add_operand(
                        extra_kind,
                        cut_half * 0.8,
                        [-dx * 0.7, -dy * 0.6 + 0.02, -dz * 0.5],
                        options,
                        "SrcC",
                        &mut named,
                    )
                });
                let cutters = match form {
                    0 => cutter_b.clone(),
                    1 => json!([cutter_b.clone()]),
                    _ => json!([cutter_b.clone(), cutter_c.expect("second cutter")]),
                };
                let names: Vec<String> = named.keys().cloned().collect();
                setup_named(&mut s, &named);
                let before_count = object_count(&mut s);
                let before = snapshot(&mut s, &names);

                let main = json!({"operation": op, "base": base.clone(), "cutters": cutters});
                let first = run_boolean(&mut s, &main);
                let after_first_count = object_count(&mut s);
                let after_first = snapshot(&mut s, &names);
                assert_eq!(after_first, before, "script boolean changed originals: {first}");

                let mut repeat = main.clone();
                repeat["name"] = json!("CsgRepeat");
                let second = s.ok("mesh.boolean", repeat);
                if first["object"].is_null() {
                    assert!(second["object"].is_null(), "repeat empty mismatch: {second}");
                    assert_eq!(after_first_count, before_count, "empty created an object");
                } else {
                    let created = first["object"].as_str().expect("result object name");
                    assert!(!created.is_empty());
                    assert!(!names.iter().any(|n| n == created), "{first}");
                    assert_eq!(after_first_count, before_count + 1, "did not create one object: {first}");
                    assert_eq!(second["object"], "CsgRepeat", "explicit name: {second}");
                    assert_solid(&first, &format!("{op} script"));
                    assert_solid(&second, &format!("{op} cli repeat"));
                    assert_same_metrics(&first, &second, "script vs cli repeatability");
                    assert_eq!(first["signed_volume"], second["signed_volume"]);
                    assert!(
                        mesh_buffers_equal(&s, created, "CsgRepeat"),
                        "different mesh buffers: {main}"
                    );
                    let inspect = s.ok("mesh.inspect", json!({"object": created}));
                    assert_eq!(first["object"], inspect["object"], "{inspect}");
                    assert_same_metrics(&first, &inspect, "boolean vs mesh.inspect");
                    if op == "difference" {
                        // Measure the actual tessellated base, not the larger ideal sphere/cylinder.
                        let uncut = s.ok("mesh.boolean",json!({
                            "base":base, "operation":"difference","cutters":"Keep"
                        }));
                        let bound = volume(&uncut);
                        let diff = volume(&first);
                        assert!(
                            diff <= bound + 1e-5 * bound.max(1e-9),
                            "difference volume {diff} exceeded base bound {bound}: {first}"
                        );
                    }
                }

                let union_ab = s.ok(
                    "mesh.boolean",
                    json!({"operation": "union", "base": base.clone(), "cutters": cutter_b.clone(), "name": "UnionAB"}),
                );
                let union_ba = s.ok(
                    "mesh.boolean",
                    json!({"operation": "union", "base": cutter_b.clone(), "cutters": base.clone(), "name": "UnionBA"}),
                );
                assert_solid(&union_ab, "union ab");
                assert_solid(&union_ba, "union ba");
                assert_volume_close(&union_ab, &union_ba, "union commutativity");

                let inter_ab = s.ok(
                    "mesh.boolean",
                    json!({"operation": "intersect", "base": base.clone(), "cutters": cutter_b.clone(), "name": "InterAB"}),
                );
                let inter_ba = s.ok(
                    "mesh.boolean",
                    json!({"operation": "intersect", "base": cutter_b.clone(), "cutters": base.clone(), "name": "InterBA"}),
                );
                assert_solid(&inter_ab, "intersect ab");
                assert_solid(&inter_ba, "intersect ba");
                assert_volume_close(&inter_ab, &inter_ba, "intersect commutativity");

                let after = snapshot(&mut s, &names);
                assert_eq!(after, before, "boolean operations changed originals");
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-CSG-1")
    .seed(0xBA_13_01)
    .check();
}

/// P-CSG-2. Empty results return object:null without creating geometry and
/// leave existing source meshes untouched.
#[tear_pbt::test(profile = "pr")]
fn empty_boolean_returns_null() {
    property(
        r#gen::tuple((r#gen::u8_range(0..=2), r#gen::f64_range(0.12..=0.40))),
        |_, (kind, half)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let mut named = Map::new();
                named.insert(
                    "Src".into(),
                    json!({"size": [2.0 * half, 2.0 * half, 2.0 * half], "center": [0.0, 0.0, 0.0]}),
                );
                let names = vec!["Src".to_string()];
                setup_named(&mut s, &named);
                let before_count = object_count(&mut s);
                let before = snapshot(&mut s, &names);

                let self_diff = s.ok(
                    "mesh.boolean",
                    json!({"operation": "difference", "base": "Src", "cutters": "Src", "name": "EmptyNamed"}),
                );
                assert!(self_diff["object"].is_null(), "named self difference: {self_diff}");
                assert_eq!(volume(&self_diff), 0.0, "{self_diff}");

                let mut unused = Map::new();
                let operand = add_operand(kind, half, [0.0, 0.0, 0.0], false, "Unused", &mut unused);
                let primitive_diff = run_boolean(
                    &mut s,
                    &json!({"operation": "difference", "base": operand.clone(), "cutters": operand}),
                );
                assert!(primitive_diff["object"].is_null(), "primitive self difference: {primitive_diff}");
                assert_eq!(volume(&primitive_diff), 0.0, "{primitive_diff}");

                let far = json!({"type": "box", "size": [2.0 * half, 2.0 * half, 2.0 * half], "center": [6.0, 0.0, 0.0]});
                let disjoint = s.ok(
                    "mesh.boolean",
                    json!({"operation": "intersect", "base": {"type": "box", "size": [2.0 * half, 2.0 * half, 2.0 * half]}, "cutters": far}),
                );
                assert!(disjoint["object"].is_null(), "disjoint intersect: {disjoint}");
                assert_eq!(volume(&disjoint), 0.0, "{disjoint}");

                assert_eq!(object_count(&mut s), before_count, "empty result created an object");
                assert_eq!(snapshot(&mut s, &names), before, "empty result changed source");
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-CSG-2")
    .seed(0xBA_13_02)
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial geometry: malformed topology, coplanar contact, thin shells,
// extreme scales, disjoint/identical operands and degenerate faces.
// ---------------------------------------------------------------------------

use ba_core::engine_abi::ErrorCode;

fn create_mesh(s: &mut Scene<'_>, name: &str, verts: &[[f64; 3]], faces: &[[u32; 3]]) {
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
    let _object = s
        .engine
        .create_object(name, Some(mesh))
        .expect("create mesh object");
    s.engine
        .mesh_replace(mesh, &geometry)
        .unwrap_or_else(|e| panic!("mesh_replace {name}: {e}"));
    s.engine.flush_deferred().expect("flush deferred");
}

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
    // The max corner of the negative cube and the min corner of the positive
    // cube are both (0, 0, 0): make them one shared vertex index.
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

fn assert_geometry_valid(s: &mut Scene<'_>, object: &str, triangles: u64) {
    let geometry = mesh_geometry_of(s.engine, object);
    assert!(
        geometry.positions.iter().flatten().all(|x| x.is_finite()),
        "{object}: non-finite coordinate"
    );
    let vertex_count = geometry.positions.len();
    assert!(
        geometry
            .corner_verts
            .iter()
            .all(|&index| index >= 0 && (index as usize) < vertex_count),
        "{object}: loop index out of range: {:?}",
        geometry.corner_verts
    );
    let polygons = geometry.face_offsets.len().saturating_sub(1);
    assert_eq!(
        geometry.corner_verts.len() as u64,
        triangles * 3,
        "{object}: loops {} vs triangles {triangles}",
        geometry.corner_verts.len()
    );
    assert_eq!(
        polygons as u64, triangles,
        "{object}: polygons {polygons} vs triangles {triangles}"
    );
    assert!(
        geometry
            .face_offsets
            .windows(2)
            .all(|span| span[1] - span[0] == 3),
        "{object}: non-triangle face: {:?}",
        geometry.face_offsets
    );
}

fn assert_finite_metrics(result: &Value, what: &str) {
    assert!(
        result["signed_volume"].as_f64().is_some_and(f64::is_finite),
        "{what}: signed_volume: {result}"
    );
    if let Some(bbox) = result["bbox"].as_object() {
        for key in ["min", "max"] {
            for x in bbox[key].as_array().into_iter().flatten() {
                assert!(
                    x.as_f64().is_some_and(f64::is_finite),
                    "{what}: bbox {key}: {result}"
                );
            }
        }
    }
}

fn assert_result_valid(s: &mut Scene<'_>, result: &Value, what: &str) -> String {
    assert_solid(result, what);
    assert_finite_metrics(result, what);
    let object = result["object"]
        .as_str()
        .unwrap_or_else(|| panic!("{what}: missing object name: {result}"))
        .to_string();
    let triangles = result["triangles"].as_u64().unwrap();
    assert_geometry_valid(s, &object, triangles);
    object
}

fn assert_bbox_close(result: &Value, min: [f64; 3], max: [f64; 3], tol: f64, what: &str) {
    let bbox = &result["bbox"];
    for (axis, (lo, hi)) in min.iter().zip(&max).enumerate() {
        let got_min = bbox["min"][axis].as_f64().unwrap();
        let got_max = bbox["max"][axis].as_f64().unwrap();
        assert!(
            (got_min - lo).abs() <= tol && (got_max - hi).abs() <= tol,
            "{what}: bbox axis {axis} [{got_min}, {got_max}] vs [{lo}, {hi}] (tol {tol}): {result}"
        );
    }
}

fn assert_volume_relative(result: &Value, expected: f64, rel: f64, what: &str) {
    let got = volume(result);
    let tol = rel * expected.abs().max(1e-30);
    assert!(
        (got - expected).abs() <= tol,
        "{what}: volume {got} vs {expected} (rel {rel}): {result}"
    );
}

/// P-CSG-3: bowtie vertices, three-face edges and open boundaries are refused
/// loudly by CSG, never turned into a corrupt solid, and mesh.inspect reports
/// the topology accurately.
#[test]
fn non_manifold_and_open_operands_rejected_cleanly() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let (cube_v, cube_f) = box_mesh([-1.0; 3], [1.0; 3]);
        create_mesh(&mut s, "Cube", &cube_v, &cube_f);
        let (bow_v, bow_f) = shared_vertex_cubes();
        create_mesh(&mut s, "Bowtie", &bow_v, &bow_f);
        create_mesh(
            &mut s,
            "Fan3",
            &[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            &[[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        );
        let mut open_f = cube_f.clone();
        open_f.pop();
        create_mesh(&mut s, "Open", &cube_v, &open_f);

        let cube = s.ok("mesh.inspect", json!({"object": "Cube"}));
        assert_eq!(cube["watertight"], true);
        assert_eq!(cube["non_manifold_edges"], 0);
        assert_eq!(cube["boundary_edges"], 0);
        assert!((cube["signed_volume"].as_f64().unwrap() - 8.0).abs() < 1e-9);

        let bow = s.ok("mesh.inspect", json!({"object": "Bowtie"}));
        assert_eq!(bow["watertight"], false, "bowtie vertex: {bow}");
        assert_eq!(bow["non_manifold_edges"], 0, "{bow}");
        assert_eq!(bow["boundary_edges"], 0, "{bow}");
        assert_eq!(bow["connected_components"], 1, "{bow}");
        assert!(
            (bow["signed_volume"].as_f64().unwrap() - 2.0).abs() < 1e-6,
            "{bow}"
        );

        let fan = s.ok("mesh.inspect", json!({"object": "Fan3"}));
        assert_eq!(fan["watertight"], false, "{fan}");
        assert_eq!(fan["non_manifold_edges"], 1, "{fan}");
        assert_eq!(fan["boundary_edges"], 6, "{fan}");
        assert_eq!(fan["connected_components"], 1, "{fan}");

        let open = s.ok("mesh.inspect", json!({"object": "Open"}));
        assert_eq!(open["watertight"], false, "{open}");
        assert_eq!(open["non_manifold_edges"], 0, "{open}");
        assert_eq!(open["boundary_edges"], 3, "{open}");
        assert!(
            open["signed_volume"].as_f64().unwrap().is_finite(),
            "{open}"
        );

        let names: Vec<String> = ["Cube", "Bowtie", "Fan3", "Open"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let before_count = object_count(&mut s);
        let before = snapshot(&mut s, &names);
        let cutter = json!({"type": "box", "size": [4.0, 4.0, 4.0], "center": [0.0, 0.0, 0.0]});
        let base = json!({"type": "box", "size": [4.0, 4.0, 4.0]});
        for bad in ["Fan3", "Open"] {
            for op in ["union", "difference", "intersect"] {
                let error = s
                    .call(
                        "mesh.boolean",
                        json!({"operation": op, "base": bad, "cutters": cutter}),
                    )
                    .expect_err(&format!("{bad} as base must be refused in {op}"));
                assert_eq!(
                    error.code,
                    ErrorCode::ValidationError,
                    "{bad} {op}: {error:?}"
                );
                assert!(
                    error
                        .message
                        .contains("Use closed, consistently wound solids"),
                    "{bad} {op}: {}",
                    error.message
                );
                assert_eq!(
                    object_count(&mut s),
                    before_count,
                    "{bad} {op} created an object"
                );
                assert_eq!(
                    snapshot(&mut s, &names),
                    before,
                    "{bad} {op} changed a source mesh"
                );

                let error = s
                    .call(
                        "mesh.boolean",
                        json!({"operation": op, "base": base, "cutters": bad}),
                    )
                    .expect_err(&format!("{bad} as cutter must be refused in {op}"));
                assert_eq!(
                    error.code,
                    ErrorCode::ValidationError,
                    "{bad} {op}: {error:?}"
                );
                assert!(
                    error
                        .message
                        .contains("Use closed, consistently wound solids"),
                    "{bad} {op}: {}",
                    error.message
                );
                assert_eq!(
                    object_count(&mut s),
                    before_count,
                    "{bad} {op} created an object"
                );
                assert_eq!(
                    snapshot(&mut s, &names),
                    before,
                    "{bad} {op} changed a source mesh"
                );
            }
        }

        // A bowtie (two closed cubes sharing one vertex) has no edge-manifold
        // defect, only a pinched vertex. CSG must either refuse it or classify
        // both lobes correctly with a cutter over one cube.
        let one_lobe = json!({"type": "box", "size": [1.0, 1.0, 1.0], "center": [0.5, 0.5, 0.5]});
        for (op, expected_min, expected_max) in [
            ("difference", [-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]),
            ("intersect", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ] {
            let before_count = object_count(&mut s);
            match s.call(
                "mesh.boolean",
                json!({"operation": op, "base": "Bowtie", "cutters": one_lobe}),
            ) {
                Ok(result) => {
                    let what = format!("bowtie {op} one lobe");
                    assert_result_valid(&mut s, &result, &what);
                    assert_volume_relative(&result, 1.0, 1e-4, &what);
                    assert_bbox_close(&result, expected_min, expected_max, 1e-4, &what);
                    assert_eq!(result["connected_components"], 1, "{what}: {result}");
                    assert_eq!(object_count(&mut s), before_count + 1, "{what}");
                }
                Err(error) => {
                    assert_eq!(
                        error.code,
                        ErrorCode::ValidationError,
                        "bowtie {op}: {error:?}"
                    );
                    assert!(
                        error
                            .message
                            .contains("Use closed, consistently wound solids"),
                        "bowtie {op}: {}",
                        error.message
                    );
                    assert_eq!(
                        object_count(&mut s),
                        before_count,
                        "bowtie {op} created an object"
                    );
                }
            }
        }
        assert_eq!(snapshot(&mut s, &names), before);
    });
}

/// P-CSG-4: coplanar overlapping faces and exactly touching faces give the
/// analytic volumes, bounds and component counts in every operation.
#[test]
fn coplanar_overlapping_and_touching_faces() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let (av, af) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let (bv, bf) = box_mesh([0.0, -0.5, -1.0], [2.0, 1.5, 1.0]);
        create_mesh(&mut s, "A", &av, &af);
        create_mesh(&mut s, "B", &bv, &bf);

        let union = s.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "A", "cutters": "B"}),
        );
        assert_result_valid(&mut s, &union, "coplanar union");
        assert_volume_relative(&union, 13.0, 1e-5, "coplanar union");
        assert_bbox_close(
            &union,
            [-1.0, -1.0, -1.0],
            [2.0, 1.5, 1.0],
            1e-5,
            "coplanar union",
        );

        let difference = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "A", "cutters": "B"}),
        );
        assert_result_valid(&mut s, &difference, "coplanar difference");
        assert_volume_relative(&difference, 5.0, 1e-5, "coplanar difference");
        assert_bbox_close(
            &difference,
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            1e-5,
            "coplanar difference",
        );

        let intersect = s.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "A", "cutters": "B"}),
        );
        assert_result_valid(&mut s, &intersect, "coplanar intersect");
        assert_volume_relative(&intersect, 3.0, 1e-5, "coplanar intersect");
        assert_bbox_close(
            &intersect,
            [0.0, -0.5, -1.0],
            [1.0, 1.0, 1.0],
            1e-5,
            "coplanar intersect",
        );

        // Exactly touching cubes share a whole face; their union is one block
        // and their intersection has no volume.
        let (tv, tf) = box_mesh([1.0, -1.0, -1.0], [3.0, 1.0, 1.0]);
        create_mesh(&mut s, "Touching", &tv, &tf);
        let touch_union = s.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "A", "cutters": "Touching"}),
        );
        assert_result_valid(&mut s, &touch_union, "touching union");
        assert_volume_relative(&touch_union, 16.0, 1e-5, "touching union");
        assert_eq!(touch_union["connected_components"], 1, "{touch_union}");
        assert_bbox_close(
            &touch_union,
            [-1.0, -1.0, -1.0],
            [3.0, 1.0, 1.0],
            1e-5,
            "touching union",
        );

        let touch_intersect = s.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "A", "cutters": "Touching"}),
        );
        assert!(
            touch_intersect["object"].is_null(),
            "touching intersection must be empty: {touch_intersect}"
        );
        assert_eq!(volume(&touch_intersect), 0.0);

        let touch_difference = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "A", "cutters": "Touching"}),
        );
        assert_result_valid(&mut s, &touch_difference, "touching difference");
        assert_volume_relative(&touch_difference, 8.0, 1e-5, "touching difference");
        assert_bbox_close(
            &touch_difference,
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            1e-5,
            "touching difference",
        );

        // Repeated operations must be stable with one shared face plane.
        let repeat = s.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "A", "cutters": "B"}),
        );
        assert_result_valid(&mut s, &repeat, "coplanar union repeat");
        assert_same_metrics(&union, &repeat, "coplanar union repeatability");
    });
}

/// P-CSG-5: a 1e-4 thin slab and a 1e-4 hollow shell survive Boolean
/// operations with analytic volumes, bounds and valid topology.
#[test]
fn thin_shells_and_slabs_at_1e_4() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let thickness = 1e-4;
        let slab = json!({"type": "box", "size": [2.0, 2.0, thickness]});
        let cutter = json!({"type": "box", "size": [0.5, 0.5, 1.0]});

        let slab_union = s.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": slab, "cutters": cutter}),
        );
        assert_result_valid(&mut s, &slab_union, "thin slab union");
        assert_volume_relative(&slab_union, 0.25 + 3.0 * thickness, 2e-3, "thin slab union");

        let slab_diff = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": slab, "cutters": cutter}),
        );
        assert_result_valid(&mut s, &slab_diff, "thin slab difference");
        assert_volume_relative(
            &slab_diff,
            4.0 * thickness - thickness / 4.0,
            2e-3,
            "thin slab difference",
        );

        let slab_inter = s.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": slab, "cutters": cutter}),
        );
        assert_result_valid(&mut s, &slab_inter, "thin slab intersect");
        assert_volume_relative(&slab_inter, thickness / 4.0, 2e-3, "thin slab intersect");

        // A hollow shell: outer [-1,1]^3 minus inner [-(1-t),1-t]^3, wall t.
        let (outer_v, outer_f) = box_mesh([-1.0; 3], [1.0; 3]);
        let inner_edge = 1.0 - thickness;
        let (inner_v, inner_f) = box_mesh([-inner_edge; 3], [inner_edge; 3]);
        create_mesh(&mut s, "Outer", &outer_v, &outer_f);
        create_mesh(&mut s, "Inner", &inner_v, &inner_f);
        let shell = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Outer", "cutters": "Inner"}),
        );
        let shell_name = assert_result_valid(&mut s, &shell, "thin hollow shell");
        let inner_side = 2.0 - 2.0 * thickness;
        let expected_shell = 8.0 - inner_side.powi(3);
        assert_volume_relative(&shell, expected_shell, 1e-2, "thin hollow shell");
        assert_bbox_close(&shell, [-1.0; 3], [1.0; 3], 1e-5, "thin hollow shell");

        let cavity_cube = json!({"type": "box", "size": [1.0, 1.0, 1.0]});
        let inside_inter = s.ok("mesh.boolean", json!({"operation": "intersect", "base": shell_name.clone(), "cutters": cavity_cube.clone()}));
        assert!(
            inside_inter["object"].is_null(),
            "cube in cavity must not intersect shell material: {inside_inter}"
        );
        let inside_diff = s.ok("mesh.boolean", json!({"operation": "difference", "base": shell_name.clone(), "cutters": cavity_cube.clone(), "name": "ShellIntact"}));
        assert_result_valid(&mut s, &inside_diff, "shell minus cavity cube");
        assert_volume_relative(
            &inside_diff,
            expected_shell,
            1e-2,
            "shell minus cavity cube",
        );

        // A wall cutter removes one wall plug of known area x thickness.
        let cut_box = json!({"type": "box", "size": [1.0, 1.6, 1.6], "center": [1.0, 0.0, 0.0]});
        let holed = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": shell_name, "cutters": cut_box}),
        );
        assert_result_valid(&mut s, &holed, "thin shell wall cut");
        let plug = 1.6 * 1.6 * thickness;
        assert_volume_relative(&holed, expected_shell - plug, 2e-2, "thin shell wall cut");
        assert_finite_metrics(&holed, "thin shell wall cut");
    });
}

/// P-CSG-6: operands at 1e-4 m and 1e4 m keep exact volume scaling,
/// finite bounds, and valid triangle indices.
#[test]
fn extreme_scales_keep_volume_and_valid_geometry() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let mut name_index = 0usize;
        for scale in [1e-4_f64, 1e4_f64] {
            let base = json!({
                "type": "box",
                "size": [2.0 * scale, 2.0 * scale, 2.0 * scale],
            });
            let cutter = json!({
                "type": "box",
                "size": [scale, 2.0 * scale, 2.0 * scale],
                "center": [-scale / 2.0, 0.0, 0.0],
            });
            let cube_volume = 8.0 * scale.powi(3);
            for (op, expected, min, max) in [
                (
                    "union",
                    cube_volume,
                    [-scale, -scale, -scale],
                    [scale, scale, scale],
                ),
                (
                    "difference",
                    cube_volume / 2.0,
                    [0.0, -scale, -scale],
                    [scale, scale, scale],
                ),
                (
                    "intersect",
                    cube_volume / 2.0,
                    [-scale, -scale, -scale],
                    [0.0, scale, scale],
                ),
            ] {
                name_index += 1;
                let result = s.ok(
                    "mesh.boolean",
                    json!({
                        "operation": op,
                        "base": base.clone(),
                        "cutters": cutter.clone(),
                        "name": format!("Scaled{name_index}"),
                    }),
                );
                let what = format!("{op} at scale {scale:e}");
                assert_result_valid(&mut s, &result, &what);
                assert_volume_relative(&result, expected, 1e-3, &what);
                assert_bbox_close(&result, min, max, 2e-5 * scale, &what);
            }

            // A named mesh operand at the same extreme scale.
            let (verts, faces) = box_mesh([-scale; 3], [scale; 3]);
            let name = format!("ScaledMesh{name_index}");
            create_mesh(&mut s, &name, &verts, &faces);
            let result = s.ok(
                "mesh.boolean",
                json!({
                    "operation": "difference",
                    "base": name,
                    "cutters": cutter,
                    "name": format!("ScaledMeshDiff{name_index}"),
                }),
            );
            let what = format!("named mesh difference at scale {scale:e}");
            assert_result_valid(&mut s, &result, &what);
            assert_volume_relative(&result, cube_volume / 2.0, 1e-3, &what);
            assert_bbox_close(
                &result,
                [0.0, -scale, -scale],
                [scale, scale, scale],
                2e-5 * scale,
                &what,
            );
        }
    });
}

/// P-CSG-7: disjoint union/difference/intersection and identical-mesh
/// self-union/intersection/difference keep volume and emptiness invariants.
#[test]
fn disjoint_and_identical_operands() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let (verts, faces) = box_mesh([-1.0; 3], [1.0; 3]);
        create_mesh(&mut s, "Unit", &verts, &faces);
        let names = vec!["Unit".to_string()];
        let before_count = object_count(&mut s);
        let before = snapshot(&mut s, &names);

        let far = json!({"type": "box", "size": [1.0, 1.0, 1.0], "center": [10.0, 0.0, 0.0]});
        let disjoint_union = s.ok(
            "mesh.boolean",
            json!({"operation": "union", "base": "Unit", "cutters": far}),
        );
        assert_result_valid(&mut s, &disjoint_union, "disjoint union");
        assert_volume_relative(&disjoint_union, 9.0, 1e-5, "disjoint union");
        assert_eq!(
            disjoint_union["connected_components"], 2,
            "{disjoint_union}"
        );
        assert_eq!(disjoint_union["genus"], 0, "{disjoint_union}");
        assert_bbox_close(
            &disjoint_union,
            [-1.0, -1.0, -1.0],
            [10.5, 1.0, 1.0],
            1e-5,
            "disjoint union",
        );

        let disjoint_diff = s.ok(
            "mesh.boolean",
            json!({"operation": "difference", "base": "Unit", "cutters": far}),
        );
        assert_result_valid(&mut s, &disjoint_diff, "disjoint difference");
        assert_volume_relative(&disjoint_diff, 8.0, 1e-5, "disjoint difference");
        assert_bbox_close(
            &disjoint_diff,
            [-1.0; 3],
            [1.0; 3],
            1e-5,
            "disjoint difference",
        );

        let disjoint_inter = s.ok(
            "mesh.boolean",
            json!({"operation": "intersect", "base": "Unit", "cutters": far}),
        );
        assert!(
            disjoint_inter["object"].is_null(),
            "disjoint intersection must be empty: {disjoint_inter}"
        );
        assert_eq!(volume(&disjoint_inter), 0.0);
        assert_eq!(
            object_count(&mut s),
            before_count + 2,
            "only the two solids created objects"
        );

        for (op, empty) in [("difference", true), ("union", false), ("intersect", false)] {
            let result = s.ok(
                "mesh.boolean",
                json!({"operation": op, "base": "Unit", "cutters": "Unit"}),
            );
            if empty {
                assert!(
                    result["object"].is_null(),
                    "self {op} must be empty: {result}"
                );
                assert_eq!(volume(&result), 0.0);
            } else {
                let what = format!("self {op}");
                assert_result_valid(&mut s, &result, &what);
                assert_volume_relative(&result, 8.0, 1e-5, &what);
                assert_bbox_close(&result, [-1.0; 3], [1.0; 3], 1e-5, &what);
                assert_eq!(result["connected_components"], 1, "{result}");
            }
        }
        assert_eq!(
            snapshot(&mut s, &names),
            before,
            "self operations changed Unit"
        );

        let primitive = json!({"type": "box", "size": [2.0, 2.0, 2.0]});
        let self_union = s.ok("mesh.boolean", json!({"operation": "union", "base": primitive, "cutters": primitive, "name": "PrimSelfUnion"}));
        let self_inter = s.ok("mesh.boolean", json!({"operation": "intersect", "base": primitive, "cutters": primitive, "name": "PrimSelfInter"}));
        let self_diff = s.ok("mesh.boolean", json!({"operation": "difference", "base": primitive, "cutters": primitive, "name": "PrimSelfDiff"}));
        assert_result_valid(&mut s, &self_union, "primitive self union");
        assert_result_valid(&mut s, &self_inter, "primitive self intersection");
        assert_volume_relative(&self_union, 8.0, 1e-5, "primitive self union");
        assert_volume_relative(&self_inter, 8.0, 1e-5, "primitive self intersection");
        assert!(
            self_diff["object"].is_null(),
            "primitive self difference must be empty: {self_diff}"
        );
        assert_eq!(volume(&self_diff), 0.0);
    });
}

/// P-CSG-8: empty and zero-area degenerates never panic or yield a corrupt
/// mesh; standalone degenerates are refused, and a degenerate face attached
/// to a valid cube is either refused or ignored without changing the solid.
#[test]
fn empty_and_zero_area_degenerate_faces() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        create_mesh(&mut s, "Empty", &[], &[]);
        create_mesh(
            &mut s,
            "Collinear",
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            &[[0, 1, 2]],
        );

        let error = s
            .call("mesh.boolean", json!({"operation": "union", "base": "Empty", "cutters": {"type": "box", "size": [1.0, 1.0, 1.0]}}))
            .expect_err("empty operand must be refused");
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        assert!(
            error
                .message
                .contains("expected a nonempty finite triangle mesh"),
            "{}",
            error.message
        );

        let error = s
            .call("mesh.boolean", json!({"operation": "union", "base": "Collinear", "cutters": {"type": "box", "size": [1.0, 1.0, 1.0]}}))
            .expect_err("zero-area operand must be refused");
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        assert!(
            error
                .message
                .contains("Use closed, consistently wound solids"),
            "{}",
            error.message
        );

        let collinear = s.ok("mesh.inspect", json!({"object": "Collinear"}));
        assert_eq!(collinear["vertices"], 3, "{collinear}");
        assert_eq!(collinear["triangles"], 1, "{collinear}");
        assert_eq!(collinear["watertight"], false, "{collinear}");
        assert_eq!(collinear["boundary_edges"], 3, "{collinear}");
        assert_eq!(collinear["non_manifold_edges"], 0, "{collinear}");
        assert_eq!(collinear["signed_volume"], 0.0, "{collinear}");
        assert_finite_metrics(&collinear, "collinear inspect");

        let (mut cv, mut cf) = box_mesh([-1.0; 3], [1.0; 3]);
        // A collinear triangle sharing cube edge [0, 1] with a third vertex at
        // its midpoint, and a collapsed triangle (0, 0, 1).
        cf.push([0, 1, 8]);
        create_mesh(
            &mut s,
            "CubePlusDegenerate",
            &{
                let mut v = cv.clone();
                v.push([0.0, -1.0, -1.0]);
                v
            },
            &cf,
        );
        cf.pop();
        let mut collapsed_faces = cf.clone();
        collapsed_faces.push([0, 0, 1]);
        create_mesh(&mut s, "CubePlusCollapsed", &cv, &collapsed_faces);

        let names = vec![
            "Empty".to_string(),
            "Collinear".to_string(),
            "CubePlusDegenerate".to_string(),
            "CubePlusCollapsed".to_string(),
        ];
        let before_count = object_count(&mut s);
        let before = snapshot(&mut s, &names);
        let far = json!({"type": "box", "size": [1.0, 1.0, 1.0], "center": [10.0, 0.0, 0.0]});
        for name in ["CubePlusDegenerate", "CubePlusCollapsed"] {
            let result = s.call(
                "mesh.boolean",
                json!({"operation": "difference", "base": name, "cutters": far}),
            );
            match result {
                Ok(result) => {
                    let what = format!("{name} sanitized");
                    assert_result_valid(&mut s, &result, &what);
                    assert_volume_relative(&result, 8.0, 1e-5, &what);
                    assert_bbox_close(&result, [-1.0; 3], [1.0; 3], 1e-5, &what);
                }
                Err(error) => {
                    assert_eq!(error.code, ErrorCode::ValidationError, "{name}: {error:?}");
                    assert!(
                        error
                            .message
                            .contains("Use closed, consistently wound solids")
                            || error.message.contains("watertight"),
                        "{name}: {}",
                        error.message
                    );
                    assert_eq!(
                        object_count(&mut s),
                        before_count,
                        "{name} created an object"
                    );
                }
            }
        }
        assert_eq!(
            snapshot(&mut s, &names),
            before,
            "degenerate sources changed"
        );
        let _ = (&mut cv, &cf);
    });
}
