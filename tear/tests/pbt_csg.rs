//! P-CSG: script and CLI `mesh.boolean` native CSG operands, topology and
//! algebra. Operands are closed meshes or sphere/box/cylinder primitives in
//! world Blender units. The command creates a new object and leaves inputs intact.

#[path = "support/scene.rs"]
mod scene;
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

fn script_boolean(s: &mut Scene<'_>, params: &Value) -> Value {
    let mut out = s.ok(
        "script.run",
        json!({
            "params": {"call": params},
            "code": "return await ba.mesh.boolean(params.call);",
        }),
    );
    out["result"].take()
}

fn object_count(s: &mut Scene<'_>) -> usize {
    s.js("return D.objects.length")
        .as_u64()
        .expect("object count") as usize
}

fn snapshot(s: &mut Scene<'_>, names: &[String]) -> Value {
    let mut out = s.ok(
        "script.run",
        json!({
            "params": {"names": names.to_vec()},
            "code": r#"
const out = {};
for (const name of params.names) {
    const ob = D.objects.get(name);
    if (!ob) throw new Error("missing original " + name);
    const co = new Float32Array(ob.data.vertices.length * 3);
    ob.data.vertices.foreach_get("co", co);
    out[name] = {
        vertices: ob.data.vertices.length,
        polygons: ob.data.polygons.length,
        co: [co[0], co[1], co[2]],
        location: [ob.location.x, ob.location.y, ob.location.z],
        rotation: [ob.rotation_euler.x, ob.rotation_euler.y, ob.rotation_euler.z],
        scale: [ob.scale.x, ob.scale.y, ob.scale.z],
    };
}
return out;
"#,
        }),
    );
    out["result"].take()
}

const SETUP: &str = r#"
for (const [name, spec] of Object.entries(params.named)) {
    const me = D.meshes.new(name), ob = D.objects.new(name, me);
    C.scene.collection.objects.link(ob);
    const [sx, sy, sz] = spec.size;
    const [cx, cy, cz] = spec.center;
    const v = [];
    for (const dz of [-sz / 2, sz / 2])
        for (const [x, y] of [[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]])
            v.push([cx + x, cy + y, cz + dz]);
    me.from_pydata(v, [], [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [5, 1, 2, 6], [2, 3, 7, 6], [3, 0, 4, 7]]);
}
C.view_layer.update();
return true;
"#;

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
                s.ok(
                    "script.run",
                    json!({"params": {"named": named}, "code": SETUP}),
                );
                let before_count = object_count(&mut s);
                let before = snapshot(&mut s, &names);

                let main = json!({"operation": op, "base": base.clone(), "cutters": cutters});
                let first = script_boolean(&mut s, &main);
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
                    let identical = s.ok("script.run", json!({
                        "params":{"a":created,"b":"CsgRepeat"},
                        "code":r#"
const a = D.objects.get(params.a).data, b = D.objects.get(params.b).data;
for (const [column,key,width,Type] of [["vertices","co",3,Float32Array],["loops","vertex_index",1,Int32Array]]) {
    const left = new Type(a[column].length*width), right = new Type(b[column].length*width);
    a[column].foreach_get(key,left);
    b[column].foreach_get(key,right);
    for (let i=0;i<left.length;i++) if (left[i]!==right[i]) return false;
}
return true;
"#
                    }));
                    assert_eq!(identical["result"], true, "different mesh buffers: {main}");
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
                s.ok(
                    "script.run",
                    json!({"params": {"named": named}, "code": SETUP}),
                );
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
                let primitive_diff = script_boolean(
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
