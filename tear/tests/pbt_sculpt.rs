//! P-SCULPT-1..4: real Blender data, through the command and script front doors.
#[path = "support/scene.rs"]
mod scene;
use scene::{NativeEngine, Scene, shared_engine};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const CMD: &str = "mesh.sculpt_strokes";

fn grid(s: &mut Scene<'_>, width: i32, height: i32, layers: i32, spacing: f32) {
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    for k in 0..layers {
        for y in 0..height {
            for x in 0..width {
                let i = (k * height + y) * width + x;
                positions.extend([
                    (x - width / 2) as f32 * spacing,
                    (y - height / 2) as f32 * spacing,
                    k as f32 * 0.002,
                ]);
                if x > 0 && y > 0 {
                    faces.extend([i - width - 1, i - width, i, i - 1]);
                }
            }
        }
    }
    s.engine
        .mesh_upload("Head", &positions, &faces, &vec![4; faces.len() / 4], true)
        .unwrap();
}

fn head(engine: &mut NativeEngine) -> Scene<'_> {
    let mut s = Scene::new(engine);
    s.js("C.scene.collection.objects.link(D.objects.new('Head',D.meshes.new('Head')))");
    s
}

fn read(s: &mut Scene<'_>) -> Vec<[f32; 3]> {
    let data = s.js(r#"
        const v=D.objects['Head'].data.vertices,p=new Float32Array(3*v.length);
        v.foreach_get('co',p);
        return [...new Uint32Array(p.buffer)];
    "#);
    let bits: Vec<u32> = serde_json::from_value(data).unwrap();
    bits.as_chunks::<3>()
        .0
        .iter()
        .map(|p| p.map(f32::from_bits))
        .collect()
}

fn bits(v: &[[f32; 3]]) -> Vec<[u32; 3]> {
    v.iter().map(|p| p.map(f32::to_bits)).collect()
}

fn sculpt(s: &mut Scene<'_>, strokes: Value) -> Value {
    s.ok(CMD, json!({"object":"Head","strokes":strokes}))
}

#[tear_pbt::test]
fn replay_and_symmetry() {
    property(
        r#gen::tuple((
            r#gen::i32_range(1..=5),
            r#gen::i32_range(1..=10),
            r#gen::constant_from(vec!["smooth", "sphere", "sharp", "constant"]),
        )),
        |_, (x, a, falloff)| {
            shared_engine(move |engine| check_replay(engine, x, a, falloff));
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(12)
    .example((2, 6, "smooth"))
    .property_id("P-SCULPT-1")
    .seed(0xba_5c_01)
    .check();
}

fn check_replay(engine: &mut NativeEngine, x: i32, a: i32, falloff: &'static str) {
    let mut s = head(engine);
    let x = x as f64 / 128.;
    let strength = a as f64 / 10000.;
    let recipe = json!([
        {"op":"inflate","at":[x,0,0],"radius":0.038,"strength":strength,"mirror":"x","falloff":falloff},
        {"op":"crease","curve":[[x,-0.04,0],[x,0.04,0]],"radius":0.02,"strength":strength,"mirror":"x"},
        {"op":"ridge","at":[x,0,0],"radius":0.016,"strength":strength,"mirror":"x"},
        {"op":"pinch","at":[x,0,0],"radius":0.035,"strength":0.12,"mirror":"x"},
        {"op":"grab","at":[x,0,0],"radius":0.04,"delta":[strength,0,strength],"mirror":"x"}
    ]);
    let mut run = || {
        grid(&mut s, 15, 15, 1, 1. / 128.);
        let out = sculpt(&mut s, recipe.clone());
        assert_eq!(out["strokes_applied"], 5);
        assert!(out["vertices_affected"].as_u64().unwrap() > 10);
        read(&mut s)
    };
    let first = run();
    assert_eq!(bits(&first), bits(&run()));
    for row in first.as_chunks::<15>().0 {
        for (l, r) in row.iter().zip(row.iter().rev()) {
            assert!(
                (l[0] + r[0]).abs() < 1e-6
                    && (l[1] - r[1]).abs() < 1e-6
                    && (l[2] - r[2]).abs() < 1e-6,
                "{l:?} {r:?}"
            );
        }
    }
}

// P-SCULPT-2: the sheets are one component. Their only join is 50 mm
// from the stroke centre, well beyond the 20 mm brush.
fn connected_fold(s: &mut Scene<'_>, offset: i32) {
    const N: usize = 21 * 3;
    let mut p = Vec::new();
    let mut quads = Vec::new();
    for z in [0., 0.002] {
        for y in [-0.011, 0., 0.011] {
            for x in -10..=10 {
                let i = (p.len() / 3) as i32;
                p.extend([x as f32 * 0.005, y, z]);
                if x > -10 && y > -0.011 {
                    quads.extend([i - 22, i - 21, i, i - 1]);
                }
            }
        }
    }
    for i in [20, 41] {
        quads.extend([i, i + 21, i + 84, i + 63]);
    }
    s.engine
        .mesh_upload("Head", &p, &quads, &vec![4; quads.len() / 4], true)
        .unwrap();
    let before = read(s);
    let end = 0.015 + f64::from(offset) * 0.001;
    sculpt(
        s,
        json!([{
            "op":"grab","curve":[[-0.02,0,0.002],[-0.015,0,0.0002],[end,0,0.0002]],
            "radius":0.02,"delta":[0,0,0.001],"falloff":"constant"
        }]),
    );
    let after = read(s);
    let moved = bits(&before[..N])
        .iter()
        .zip(bits(&after[..N]))
        .filter(|(a, b)| **a != *b)
        .count();
    assert_eq!(moved, 0, "opposite sheet vertices moved");
    for i in N + 27..=N + 34 {
        assert!(
            (after[i][2] - before[i][2] - 0.001).abs() < 1e-7,
            "missed upper vertex {i}"
        );
    }
}

#[tear_pbt::test]
fn air_gap() {
    property(
        r#gen::tuple((r#gen::i32_range(-3..=3), r#gen::bool())),
        |_, (x, curve)| {
            shared_engine(move |engine| {
                let mut s = head(engine);
                if curve {
                    connected_fold(&mut s, x);
                }
                let offset = x;
                let x = x as f64 / 256.;
                let mut stroke = json!({"op":"inflate","radius":0.02,"strength":0.001});
                if !curve {
                    stroke["at"] = json!([x, 0, 0.002]);
                }
                for aware in [true, false] {
                    grid(&mut s, 13, 13, 2, 1. / 256.);
                    if curve {
                        // The second sample is nearer the wrong sheet. Seeding
                        // each sample independently would paint both layers.
                        stroke["curve"] =
                            json!([[x, -0.015, 0.002], [x, 0, 0.0009], [x, 0.015, 0.002]]);
                    }
                    let before = read(&mut s);
                    if !aware {
                        stroke["topology_aware"] = json!(false);
                    }
                    sculpt(&mut s, json!([stroke]));
                    let after = read(&mut s);
                    assert_eq!(bits(&before[..169]) == bits(&after[..169]), aware);
                    let i = (169 + 84 + offset) as usize;
                    assert!(after[i][2] > before[i][2]);
                }
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(14)
    .example((0, true))
    .property_id("P-SCULPT-2")
    .seed(0xba_5c_02)
    .check();
}

#[tear_pbt::test]
fn shape_and_support() {
    property(r#gen::i32_range(3..=10), |_, k| {
        shared_engine(move |engine| check_shape(engine, k));
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(8)
    .property_id("P-SCULPT-3")
    .seed(0xba_5c_03)
    .check();
}

fn check_shape(engine: &mut NativeEngine, k: i32) {
    let mut s = head(engine);
    let factor = k as f64 / 10.;
    // A closed triangulated sphere: measure signed volume independently of the brush.
    let subdivisions = if k % 2 == 0 { 2 } else { 3 };
    s.js(&format!("await bpy.ops.mesh.primitive_ico_sphere_add({{subdivisions:{subdivisions}}}); C.view_layer.objects.active.name='Ball'"));
    let volume = |s: &mut Scene<'_>| {
        s.js(r#"
                const m=D.objects['Ball'].data; let total=0;
                for(const f of m.polygons) {
                    const [a,b,c]=[...f.vertices].map(i=>m.vertices[i].co);
                    total+=a[0]*(b[1]*c[2]-c[1]*b[2])+a[1]*(b[2]*c[0]-c[2]*b[0])+a[2]*(b[0]*c[1]-c[0]*b[1]);
                }
                return total/6;
            "#).as_f64().unwrap()
    };
    let before = volume(&mut s);
    assert!(before > 3.);
    for preserve in [true, false] {
        s.ok(CMD,json!({"object":"Ball","strokes":[{"op":"smooth","at":[0,0,1],"radius":6,"strength":factor,"falloff":"constant","preserve_volume":preserve}]}));
        let ratio = volume(&mut s) / before;
        if preserve {
            assert!((ratio - 1.).abs() < 0.005, "volume ratio {ratio}");
        } else {
            assert!(ratio < 0.995, "ordinary Laplacian: {ratio}");
        }
    }
    grid(&mut s, 9, 9, 1, 0.01);
    let base = read(&mut s);
    let out = sculpt(
        &mut s,
        json!([{"op":"inflate","at":[0,0,0],"strength":0.002,"radius":0.025}]),
    );
    let raised = read(&mut s);
    assert!((out["max_displacement_mm"].as_f64().unwrap() - 2.).abs() < 1e-5);
    for (a, b) in base.iter().zip(&raised) {
        assert!(b[2] >= a[2]);
        if a[0].hypot(a[1]) >= 0.025 {
            assert_eq!(a, b);
        }
    }
    sculpt(
        &mut s,
        json!([{"op":"flatten","at":[0,0,0],"strength":factor,"radius":0.03}]),
    );
    assert!(read(&mut s)[40][2].abs() < raised[40][2]);
    grid(&mut s, 9, 9, 1, 0.01);
    sculpt(
        &mut s,
        json!([{"op":"grab","at":[0,0,0],"delta":[0.003,-0.002,0.001],"radius":0.025}]),
    );
    assert_eq!(read(&mut s)[40], [0.003, -0.002, 0.001]);
}

#[tear_pbt::test]
fn masks_degeneracy_and_rollback() {
    property(r#gen::i32_range(1..=10), |_, k| {
        shared_engine(move |engine| check_rollback(engine, k));
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SCULPT-4")
    .seed(0xba_5c_04)
    .check();
}

fn check_rollback(engine: &mut NativeEngine, k: i32) {
    let mut s = head(engine);
    grid(&mut s, 5, 5, 1, 0.01);
    s.js(r#"
                const ob=D.objects['Head']; ob.scale=[2,1,0.5]; ob.location=[0,0,1];
                ob.data.vertices[0].co=ob.data.vertices[1].co;
                ob.data.vertices[5].co=ob.data.vertices[1].co; ob.data.vertices[6].co=ob.data.vertices[1].co;
                const w=new Float32Array(25); w[12]=1; w[13]=0.5;
                bulk.vertex_groups({object:'Head',groups:[{name:'M',weights:w}]});
            "#);
    let before = read(&mut s);
    let delta = k as f64 * 0.001;
    let recipe = json!({"object":"Head","space":"world","strokes":[{"op":"grab","at":[0,0,1],"delta":[0,0,delta],"radius":0.1,"mask_group":"M","falloff":"constant"}]});
    let code = r#"
        const o=D.objects['Head'];
        if(o.dimensions[2]!==0) throw new Error('stale bounds after rollback');
        const r=await ba.mesh.sculpt_strokes(params);
        if(r.vertices_affected!==2) throw new Error('bad mask');
        C.view_layer.update();
        if(Math.abs(o.dimensions[2]-params.strokes[0].delta[2])>1e-6)
            throw new Error('stale bounds before rollback');
    "#;
    let bad = json!({"object":"Head","strokes":[recipe["strokes"][0],{"op":"grab","at":[0,0,0],"radius":0.1}]});
    assert!(s.call(CMD, bad).is_err());
    assert_eq!(bits(&before), bits(&read(&mut s)));
    let err = s
        .call(
            "script.run",
            json!({"params":recipe,"code":format!("{code} throw new Error('undo-sculpt')")}),
        )
        .unwrap_err();
    assert!(format!("{err:?}").contains("undo-sculpt"), "{err:?}");
    assert_eq!(bits(&before), bits(&read(&mut s)));
    s.ok(
        "script.run",
        json!({"params":recipe,"code":code,"rollback":true}),
    );
    assert_eq!(bits(&before), bits(&read(&mut s)));
    s.ok(CMD, recipe);
    let after = read(&mut s);
    for (i, p) in after.iter().enumerate() {
        match i {
            12 => assert!((p[2] as f64 - 2. * delta).abs() < 1e-7),
            13 => assert!((p[2] as f64 - delta).abs() < 1e-7),
            _ => assert_eq!(p.map(f32::to_bits), before[i].map(f32::to_bits)),
        }
    }
    sculpt(
        &mut s,
        json!([{"op":"clay","at":[0,0,0],"radius":0.1,"strength":delta},
                {"op":"deflate","at":[0,0,0],"radius":0.1,"strength":delta}]),
    );
    assert!(read(&mut s).iter().flatten().all(|v| v.is_finite()));
}

#[test]
#[ignore = "release-only latency gate: run with --release --ignored --nocapture"]
fn sculpt_latency() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 250, 200, 1, 0.005);
        for n in [5, 10] {
            let strokes: Vec<_> = (0..n)
                .map(|i| {
                    let op = ["inflate", "deflate", "ridge", "crease", "clay"][i % 5];
                    json!({"op":op,"at":[(i as f64-5.)*0.08,0,0],"radius":0.025,"strength":0.0001})
                })
                .collect();
            let mut times = Vec::new();
            for _ in 0..41 {
                let start = std::time::Instant::now();
                let result = sculpt(&mut s, json!(strokes));
                times.push(start.elapsed().as_secs_f64() * 1000.);
                assert!(result["vertices_affected"].as_u64().unwrap() > 100);
            }
            let first = times.remove(0);
            times.sort_by(f64::total_cmp);
            eprintln!(
                "50k vertices, {n} strokes: first {first:.3}, median {:.3}, p95 {:.3} ms",
                times[20], times[37]
            );
            assert!(times[20] < if n == 5 { 2. } else { 5. });
        }
    });
}

/// Fixed binary coordinates catch platform drift even when both local replays agree.
#[test]
fn cross_platform_recipe() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 9, 9, 1, 1. / 128.);
        let strokes = json!([
            {"op":"inflate","at":[0,0,0],"radius":0.03,"strength":0.002},
            {"op":"deflate","at":[0.02,0,0],"radius":0.02,"strength":0.001,"mirror":"x"},
            {"op":"crease","curve":[[0.01,-0.02,0],[0.01,0.02,0]],"radius":0.012,"strength":0.001},
            {"op":"ridge","at":[0,0,0],"radius":0.01,"strength":0.0005},
            {"op":"clay","at":[0.01,0.01,0],"radius":0.02,"strength":0.002},
            {"op":"flatten","at":[0,0,0],"radius":0.022,"strength":0.2},
            {"op":"pinch","at":[0,0,0],"radius":0.025,"strength":0.15},
            {"op":"grab","at":[0,-0.02,0],"radius":0.02,"delta":[0.003,0,0.001]},
            {"op":"smooth","at":[0,0,0],"radius":0.025,"strength":0.4,"preserve_volume":true}
        ]);
        sculpt(&mut s, strokes);
        let mut hash = blake3::Hasher::new();
        for v in read(&mut s).into_iter().flatten() {
            hash.update(&v.to_le_bytes());
        }
        assert_eq!(
            hash.finalize().to_hex().as_str(),
            "afab7f731c09658d67c6d73d472d0146c9e5410062825248e38686e0ba7f73ef"
        );
    });
}

#[test]
fn quad_pyramid_volume() {
    shared_engine(|engine| {
        let mut s = head(engine);
        // Unit square base, unit height. Measure independently as two tetrahedra.
        let mut worst = 0.0_f64;
        for (at, radius) in [
            ([0., 0., 0.], 3.),
            ([0.5, 0.5, 1.], 3.),
            ([0., 0., 0.], 1.1),
            ([0., 0., 0.], 0.9),
        ] {
            s.engine
                .mesh_upload(
                    "Head",
                    &[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0.5, 0.5, 1.],
                    &[0, 3, 2, 1, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4],
                    &[4, 3, 3, 3, 3],
                    true,
                )
                .unwrap();
            let receipt = sculpt(
                &mut s,
                json!([{"op":"smooth","at":at,"radius":radius,"strength":1,"preserve_volume":true,"falloff":"constant"}]),
            );
            let p = read(&mut s)
                .into_iter()
                .map(|v| glam::Vec3::from(v).as_dvec3())
                .collect::<Vec<_>>();
            let tet = |i: usize, j: usize| (p[i] - p[0]).cross(p[j] - p[0]).dot(p[4] - p[0]) / 6.;
            let vol = tet(1, 2) + tet(2, 3);
            worst = worst.max((vol * 3. - 1.).abs());
            assert!(p.iter().all(|v| v.abs().max_element() < 2.), "{receipt}");
        }
        assert!(worst < 0.005, "relative volume change: {worst}");
    });
}

#[test]
fn warm_bounds_and_raycast() {
    shared_engine(|engine| {
        let mut s = head(engine);
        let inspect = |s: &mut Scene<'_>| {
            let bounds = s.js(r#"
                const o=D.objects["Head"], e=o.evaluated_get(C.evaluated_depsgraph_get());
                const hit=o.ray_cast([0.25,0.25,4],[0,0,-1]);
                return [o.dimensions[2],Math.max(...o.bound_box.map(v=>v[2])),
                        e.dimensions[2],Math.max(...e.bound_box.map(v=>v[2])),hit[1][2]];
            "#);
            let hits: Value = serde_json::from_str(
                &s.engine
                    .inspect_op_json("spatial_raycast", r#"{"rays":[[0.25,0.25,4,0,0,-1]]}"#)
                    .unwrap(),
            )
            .unwrap();
            (bounds, hits["hits"][0]["position"][2].clone())
        };
        for recalc in [false, true] {
            s.engine
                .mesh_upload(
                    "Head",
                    &[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.],
                    &[0, 1, 2, 3],
                    &[4],
                    true,
                )
                .unwrap();
            let (before, hit) = inspect(&mut s);
            assert!(
                before
                    .as_array()
                    .unwrap()
                    .iter()
                    .chain([&hit])
                    .all(|n| n.as_f64().unwrap().abs() < 1e-5)
            );
            s.ok(
                CMD,
                json!({
                    "object":"Head","recalc_normals":recalc,
                    "strokes":[{"op":"grab","at":[0.5,0,0],"radius":0.75,"delta":[0,0,2],
                                "falloff":"constant","topology_aware":false}]
                }),
            );
            let (bounds, hit) = inspect(&mut s);
            let scene = s.ok(
                "scene.inspect",
                json!({"name_prefix":"Head","include_bounds":true}),
            );
            assert_eq!(
                scene["objects"][0]["world_bbox"]["max"][2].as_f64(),
                Some(2.)
            );
            for (value, expected) in bounds
                .as_array()
                .unwrap()
                .iter()
                .chain([&hit])
                .zip([2., 2., 2., 2., 1.5, 1.5])
            {
                assert!(
                    (value.as_f64().unwrap() - expected).abs() < 1e-5,
                    "recalc_normals={recalc}, bounds={bounds}, ray={hit}"
                );
            }
        }
    });
}

fn refused(s: &mut Scene<'_>, object: &str) {
    let before = bits(&read(s));
    let err = s
        .call(
            CMD,
            json!({
                "object":object,
                "strokes":[{"op":"grab","at":[0,0,0],"radius":0.5,"delta":[0,0,1]}]
            }),
        )
        .unwrap_err();
    assert_eq!(err.code, ba_core::engine_abi::ErrorCode::InvalidState, "{err:?}");
    assert!(err.fix_hint.is_some());
    assert_eq!(before, bits(&read(s)));
}

#[test]
fn reject_shape_keys() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 3, 3, 1, 1.);
        s.js("D.objects['Head'].shape_key_add({name:'Basis'})");
        refused(&mut s, "Head");
    });
}

#[test]
fn reject_linked_data() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 3, 3, 1, 1.);
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("library.blend");
        s.ok("session.save", json!({"path":file}));
        s.ok("session.reset", json!({}));
        s.ok(
            "script.run",
            json!({"params":{"path":file},"code":r#"
            const loaded=D.libraries.load(params.path,{objects:['Head'],link:true});
            const linked=loaded.objects[0];
            C.scene.collection.objects.link(linked);
            if(!linked.data.library) throw new Error("expected linked data");
            C.scene.collection.objects.link(D.objects.new("Local",linked.data));
        "#}),
        );
        refused(&mut s, "Head");
        refused(&mut s, "Local");
    });
}

#[test]
fn reflected_world_brush_signs() {
    shared_engine(|engine| {
        let mut s = head(engine);
        s.js("D.objects['Head'].scale=[-1,1,1]");
        let mut actual = Vec::new();
        for op in ["inflate", "deflate", "ridge", "crease", "clay"] {
            grid(&mut s, 3, 3, 1, 1.);
            s.ok(
                CMD,
                json!({
                    "object":"Head","space":"world",
                    "strokes":[{"op":op,"at":[0,0,0],"radius":0.5,"strength":0.125}]
                }),
            );
            actual.push(read(&mut s)[4][2]);
        }
        assert_eq!(actual, [0.125, -0.125, 0.125, -0.125, 0.125]);
    });
}

#[test]
fn diagonal_curve_reaches_tail() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 9, 9, 1, 1.);
        sculpt(
            &mut s,
            json!([{"op":"grab","curve":[[-4,-4,0],[4,4,0]],"delta":[0,0,1],"radius":0.75,"falloff":"constant"}]),
        );
        let p = read(&mut s);
        for i in 0..9 {
            assert_eq!(p[i * 10][2], 1., "diagonal vertex {i}");
        }
    });
}

#[test]
fn curve_locks_first_sheet() {
    shared_engine(|engine| {
        let mut s = head(engine);
        grid(&mut s, 13, 13, 2, 0.005);
        s.js("const v=D.objects['Head'].data.vertices; for(let i=0;i<169;i++) v[i].co[0]+=0.001;");
        let before = read(&mut s);
        sculpt(
            &mut s,
            json!([{"op":"grab","curve":[[-0.03,0,0.002],[0,0,0.0002],[0.03,0,0.0002]],
            "delta":[0,0,0.004],"radius":0.01,"falloff":"constant"}]),
        );
        let after = read(&mut s);
        assert_eq!(bits(&before[..169]), bits(&after[..169]));
        for i in 0..13 {
            assert!((after[169 + 78 + i][2] - 0.006).abs() < 1e-7, "column {i}");
        }
    });
}

#[test]
fn boundary_sample_does_not_claim_curve() {
    shared_engine(|engine| {
        let mut s = head(engine);
        // First vertex is exactly one radius off the curve. The rest of the
        // curve passes over the other disconnected triangle.
        s.engine
            .mesh_upload(
                "Head",
                &[
                    0., 1., 0., 0., 2., 0., 1., 2., 0., 3., 0., 0., 4., 0., 0., 3., 1., 0.,
                ],
                &[0, 1, 2, 3, 4, 5],
                &[3, 3],
                true,
            )
            .unwrap();
        sculpt(
            &mut s,
            json!([{"op":"grab","curve":[[0,0,0],[4,0,0]],"delta":[0,0,1],"radius":1,"falloff":"constant"}]),
        );
        let p = read(&mut s);
        assert_eq!(p[0][2], 0.);
        assert_eq!(p[4][2], 1.);
    });
}
