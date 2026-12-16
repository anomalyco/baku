//! P-SCULPT-1..4: real Blender data, through the command and script front doors.
#[path = "support/scene.rs"]
mod scene;
use blender_sys::{BlenderEngine, shared_engine};
use scene::Scene;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const CMD: &str = "mesh.sculpt_strokes";

fn grid(engine: &BlenderEngine, width: i32, height: i32, layers: i32, spacing: f32) {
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
    engine
        .mesh_upload("Head", &positions, &faces, &vec![4; faces.len() / 4], true)
        .unwrap();
}

fn head(engine: &BlenderEngine) -> Scene<'_> {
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
    .example((2, 6, "smooth"))
    .property_id("P-SCULPT-1")
    .seed(0xba_5c_01)
    .check();
}

fn check_replay(engine: &BlenderEngine, x: i32, a: i32, falloff: &'static str) {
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
        grid(engine, 15, 15, 1, 1. / 128.);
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

#[tear_pbt::test]
fn air_gap() {
    property(
        r#gen::tuple((r#gen::i32_range(-3..=3), r#gen::bool())),
        |_, (x, curve)| {
            shared_engine(move |engine| {
                let mut s = head(engine);
                let offset = x;
                let x = x as f64 / 256.;
                let mut stroke = json!({"op":"inflate","radius":0.02,"strength":0.001});
                if !curve {
                    stroke["at"] = json!([x, 0, 0.002]);
                }
                for aware in [true, false] {
                    grid(engine, 13, 13, 2, 1. / 256.);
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
    .property_id("P-SCULPT-3")
    .seed(0xba_5c_03)
    .check();
}

fn check_shape(engine: &BlenderEngine, k: i32) {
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
    grid(engine, 9, 9, 1, 0.01);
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
    grid(engine, 9, 9, 1, 0.01);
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

fn check_rollback(engine: &BlenderEngine, k: i32) {
    let mut s = head(engine);
    grid(engine, 5, 5, 1, 0.01);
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
    let code = "const r=await ba.mesh.sculpt_strokes(params); if(r.vertices_affected!==2) throw new Error('bad mask');";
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
        grid(engine, 250, 200, 1, 0.005);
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
        grid(engine, 9, 9, 1, 1. / 128.);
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
            "5d12e47c68dac6f5f57c2f9ab4b6b6a5d2a3dece9027632409981bef9bc9b4eb"
        );
    });
}
