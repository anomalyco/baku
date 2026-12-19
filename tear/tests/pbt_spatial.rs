//! Differential geometry properties against the live Blender command plane.
#[path = "support/scene.rs"]
mod scene;
use blender_sys::shared_engine;
use glam::{DQuat, DVec3 as P};
use scene::Scene;
use serde_json::{Value, json};
use tear_pbt::prelude::*;

// Independent O(N*M) oracle: the distance between two triangles is the
// distance of the origin to the convex hull of their nine differences.
// Enumerate the supporting facets (including triangulated flat facets).
fn oracle(a: [P; 3], b: [P; 3]) -> f64 {
    let points: [P; 9] = std::array::from_fn(|i| a[i / 3] - b[i % 3]);
    let mut best = f64::INFINITY;
    let mut outside = false;
    for (i, &p) in points.iter().enumerate() {
        for (j, &q) in points.iter().enumerate().skip(i + 1) {
            let u = q - p;
            best = best.min((p - u * (p.dot(u) / u.length_squared()).clamp(-1., 0.)).length());
            for &r in &points[j + 1..] {
                let v = r - p;
                let n = u.cross(v);
                if n.length_squared() < 1e-24 {
                    continue;
                }
                let d = p.dot(n);
                if d.abs() > 1e-12
                    && points
                        .iter()
                        .all(|&x| (x - p).dot(n) * d.signum() >= -1e-12)
                {
                    outside = true;
                }
                let det = u.length_squared() * v.length_squared() - u.dot(v).powi(2);
                let s = (p.dot(v) * u.dot(v) - p.dot(u) * v.length_squared()) / det;
                let t = (p.dot(u) * u.dot(v) - p.dot(v) * u.length_squared()) / det;
                if s >= 0. && t >= 0. && s + t <= 1. {
                    best = best.min(d.abs() / n.length());
                }
            }
        }
    }
    if outside { best } else { 0. }
}

fn symmetric(s: &mut Scene<'_>) -> Value {
    let a = s.ok("spatial.clearance", json!({"a":"A","b":"B"}));
    let b = s.ok("spatial.clearance", json!({"a":"B","b":"A"}));
    for key in ["state", "gap_mm", "signed_distance_mm"] {
        assert_eq!(a[key], b[key]);
    }
    assert_eq!(a["closest_a"], b["closest_b"]);
    assert_eq!(a["closest_b"], b["closest_a"]);
    a
}

#[tear_pbt::test(profile = "pr")]
fn clearance() {
    property(r#gen::i32_range(1..=1_000_000), |_, seed| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let mut state = seed as u32;
            let mut random = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as f64 / u32::MAX as f64
            };
            let mut mesh = |x: f64| {
                let q =
                    DQuat::from_rotation_x(random() * 6.) * DQuat::from_rotation_z(random() * 6.);
                let scale = P::new(-random() - 0.3, random() + 0.2, random() + 0.5);
                (0..11)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            let p = P::new(random(), random(), random()) - P::splat(0.5);
                            (q * (p * scale) + P::X * x).as_vec3().as_dvec3()
                        })
                    })
                    .collect::<Vec<[P; 3]>>()
            };
            let a = mesh(0.);
            let b = mesh((seed % 20) as f64 / 12.);
            let expected = a
                .iter()
                .flat_map(|&p| b.iter().map(move |&q| oracle(p, q)))
                .fold(f64::INFINITY, f64::min);
            let coords = |m: &[[P; 3]]| {
                m.as_flattened()
                    .iter()
                    .map(|p| p.to_array())
                    .collect::<Vec<_>>()
            };
            s.ok(
                "script.run",
                json!({"params":{"A":coords(&a),"B":coords(&b)},"code":r#"
              for(const name of ["A","B"]) {
                const me=D.meshes.new(name),f=[];
                for(let i=0;i<params[name].length;i+=3) f.push([i,i+1,i+2]);
                me.from_pydata(params[name],[],f);
                C.scene.collection.objects.link(D.objects.new(name,me));
              }"#}),
            );
            let result = symmetric(&mut s);
            assert!(
                (result["gap_mm"].as_f64().unwrap() / 1000. - expected).abs() < 1e-6,
                "{seed} {expected} {result}"
            );
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SPATIAL-CLEARANCE")
    .seed(0xBA_12_01)
    .check();
}

#[test]
fn contact_and_hover() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"for (const name of ["A","B"]) {
          await bpy.ops.mesh.primitive_cube_add({size:2});
          const o=C.view_layer.objects.active; o.name=name; o.scale=[-1,1,1];
        }"#);
        for (x, state) in [
            (0., "INTERSECTING"),
            (1.8, "INTERSECTING"),
            (2., "CONTACT"),
            (2.0004, "CONTACT"),
            (2.01, "DISJOINT"),
        ] {
            s.js(&format!("D.objects['B'].location=[{x},0,0]"));
            let r = symmetric(&mut s);
            assert_eq!(r["state"], state, "{r}");
            assert!(
                (r["signed_distance_mm"].as_f64().unwrap() - (x - 2.) * 1000.).abs() < 0.001,
                "{r}"
            );
        }
        s.js("D.objects['B'].scale=[0.3,0.4,0.5]; D.objects['B'].location=[0,0,0]");
        assert_eq!(symmetric(&mut s)["state"], "INTERSECTING");
        s.js("D.objects['B'].scale=[1,1,1]");
        for i in 0..100 {
            let gap = 0.6 + 4.3 * i as f64 / 99.;
            s.js(&format!(
                "D.objects['B'].location=[0,0,{}]",
                2. + gap / 1000.
            ));
            let r = symmetric(&mut s);
            assert_eq!(r["state"], "NEAR_GAP", "{r}");
            let out = s.ok("scene.lint", json!({"near_gap_mm":5}));
            let h = &out["findings"][0];
            assert_eq!(h["kind"], "near_gap", "{out}");
            assert_eq!(h["severity"], "warning");
            assert!((h["gap_mm"].as_f64().unwrap() - gap).abs() < 0.001);
        }
        assert_eq!(
            s.ok("scene.lint", json!({}))["findings"][0]["kind"],
            "near_gap"
        );
        for params in [
            json!({"near_gap_mm":0}),
            json!({"near_gap_mm":5,"allowlist":[{"a":"B*","b":"A","reason":"hover"}]}),
        ] {
            assert_eq!(s.ok("scene.lint", params)["findings"], json!([]));
        }
        let r=s.js("return [await ba.spatial.clearance({a:'A',b:'B'}),await ba.spatial.section({object:'A'}),await ba.scene.lint({near_gap_mm:5})]");
        assert_eq!(r[0]["state"], "NEAR_GAP");
        assert_eq!(r[1]["area"], 4.);
        assert_eq!(r[2]["findings"][0]["kind"], "near_gap");
    });
}

fn section(s: &mut Scene<'_>, params: Value, loops: usize, area: f64) {
    let r = s.ok("spatial.section", params);
    assert_eq!(r["open_chains"], 0, "{r}");
    assert_eq!(r["loops"].as_array().unwrap().len(), loops, "{r}");
    assert!(
        (r["area"].as_f64().unwrap() - area).abs() < 2e-5,
        "expected {area}: {r}"
    );
    if loops == 2 {
        assert_eq!(r["loops"][1]["kind"], "hole");
        assert!(r["loops"][1]["area"].as_f64().unwrap() < 0.);
    }
}

#[tear_pbt::test(profile = "pr")]
fn slices() {
    property(
        r#gen::tuple((r#gen::i32_range(-8..=8), r#gen::i32_range(8..=45))),
        |_, (tilt, n)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                s.ok(
                    "script.run",
                    json!({"params":{"n":n},"code":r#"
              await bpy.ops.mesh.primitive_cube_add({size:2});
              C.view_layer.objects.active.name="Box";
              const n=params.n;
              await bpy.ops.mesh.primitive_cylinder_add({vertices:n,radius:1,depth:2});
              C.view_layer.objects.active.name="Cylinder";
              function add(name,p,f) {
                const me=D.meshes.new(name); me.from_pydata(p,[],f);
                C.scene.collection.objects.link(D.objects.new(name,me));
              }
              add("Oct",[[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]],
                 [[0,1,4],[1,2,4],[2,3,4],[3,0,4],[1,0,5],[2,1,5],[3,2,5],[0,3,5]]);
              for(const name of ["Pipe","Torus"]) {
                const p=[],f=[], k=name==="Pipe"?4:12;
                for(let i=0;i<n;i++) for(let j=0;j<k;j++) {
                  const a=2*Math.PI*i/n, b=2*Math.PI*j/k;
                  const r=name==="Pipe"?(j<2?2:1):1.5+.5*Math.cos(b);
                  const z=name==="Pipe"?(j===1||j===2?1:-1):(j===6?0:.5*Math.sin(b));
                  p.push([r*Math.cos(a),r*Math.sin(a),z]);
                  const h=(i+1)%n,l=(j+1)%k;
                  f.push([i*k+j,h*k+j,h*k+l,i*k+l]);
                }
                add(name,p,f);
              }
            "#}),
                );
                let t = tilt as f64 / 10.;
                section(
                    &mut s,
                    json!({"object":"Box","plane":{"origin":[0,0,0],"normal":[t,0,1]}}),
                    1,
                    4. * (1. + t * t).sqrt(),
                );
                section(&mut s, json!({"object":"Box","axis":"x","value":1}), 1, 4.);
                section(&mut s, json!({"object":"Oct"}), 1, 2.);
                // Blender's circles are regular n-gons, not analytic disks.
                let unit = n as f64 * 0.5 * (std::f64::consts::TAU / n as f64).sin();
                section(&mut s, json!({"object":"Cylinder","value":t}), 1, unit);
                for object in ["Pipe", "Torus"] {
                    section(&mut s, json!({"object":object}), 2, 3. * unit);
                }
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SPATIAL-SECTION")
    .seed(0xBA_12_02)
    .check();
}

#[test]
fn render_stack_instances_and_frame_restore() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"await bpy.ops.mesh.primitive_cube_add({size:2});
            const o=C.view_layer.objects.active; o.name="A";
            const m=o.modifiers.new("stack","ARRAY");
            m.relative_offset_displace=[2,0,0]; m.count=2;
            m.show_viewport=false; m.show_render=true;
            const col=D.collections.new("Assets"); col.objects.link(o);
            const inst=D.objects.new("Inst",null); C.scene.collection.objects.link(inst);
            inst.instance_type="COLLECTION";inst.instance_collection=col;inst.location=[0,10,0];
            C.scene.frame_set(7);"#);
        let r = s.ok("spatial.section", json!({"object":"Inst","frame":11}));
        assert_eq!(r["bounds_2d"], json!([-1., 9., 5., 11.]));
        assert_eq!(r["area"], 8.);
        assert_eq!(
            s.js("return [C.scene.frame_current,D.objects['A'].modifiers[0].show_viewport]"),
            json!([7, false])
        );
        s.js(r#"const o=D.objects["A"];o.modifiers.clear();
            const m=o.modifiers.new("node","NODES");
            const g=D.node_groups.new("Instances","GeometryNodeTree");m.node_group=g;
            for(const io of ["INPUT","OUTPUT"])g.interface.new_socket({name:"Geometry",in_out:io,socket_type:"NodeSocketGeometry"});
            const input=g.nodes.new("NodeGroupInput"),output=g.nodes.new("NodeGroupOutput"),ins=g.nodes.new("GeometryNodeGeometryToInstance");
            g.links.new(input.outputs[0],ins.inputs[0]);g.links.new(ins.outputs[0],output.inputs[0]);"#);
        section(&mut s, json!({"object":"A"}), 1, 4.);
        assert_eq!(
            s.js("return [D.objects.length,D.node_groups.length]"),
            json!([2, 1])
        );
        assert!(
            s.call(
                "spatial.section",
                json!({"object":"A","plane":{"origin":[0,0,0],"normal":[0,0,0]}})
            )
            .is_err()
        );
    });
}

#[test]
fn skew_edges_piercing_and_degenerate_faces() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"for (const [name,p] of [["A",[[-1,0,0],[1,0,0],[0,0,-1]]],["B",[[0,-1,1],[0,1,1],[0,0,2]]]]) {
          const me=D.meshes.new(name); me.from_pydata(p,[],[[0,1,2]]);
          C.scene.collection.objects.link(D.objects.new(name,me));
        }"#);
        let gap = symmetric(&mut s);
        assert_eq!(gap["gap_mm"], 1000.);
        assert_eq!(gap["closest_a"], json!([0., 0., 0.]));
        assert_eq!(gap["closest_b"], json!([0., 0., 1.]));
        s.js("D.objects['B'].location=[0,0,-1.5]");
        assert_eq!(symmetric(&mut s)["state"], "INTERSECTING");
        s.js("D.objects['B'].scale=[0,0,0];D.objects['B'].location=[0,1,-0.5]");
        assert_eq!(symmetric(&mut s)["gap_mm"], 1000.);
        s.js("C.scene.collection.objects.link(D.objects.new('Empty',D.meshes.new('Empty')))");
        assert!(
            s.call("spatial.clearance", json!({"a":"A","b":"Empty"}))
                .is_err()
        );
    });
}

#[test]
fn overlapping_bounds_are_not_contact_and_a_buried_island_is_not_a_gap() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for(const name of ["A","B"]) {
                await bpy.ops.mesh.primitive_cube_add({size:2});
                const o=C.view_layer.objects.active; o.name=name;
                o.rotation_euler=[0,0,Math.PI/4]; o.scale=[-1,1.4,0.8];
                if(name==="B") o.location=[2.003/Math.sqrt(2),2.003/Math.sqrt(2),0];
            }"#);
        let r = symmetric(&mut s);
        assert_eq!(r["state"], "NEAR_GAP");
        assert!((r["gap_mm"].as_f64().unwrap() - 3.).abs() < 0.001);
        let lint = s.ok("scene.lint", json!({"near_gap_mm":5}));
        assert_eq!(lint["findings"][0]["kind"], "near_gap", "{lint}");

        // The nearest surface is just outside A. A separate, non-nearest
        // component of B lies entirely inside it.
        s.js(r#"
            for (const name of ["A","B"]) {
                const o=D.objects[name];o.rotation_euler=[0,0,0];o.scale=[1,1,1];o.location=[0,0,0];
            }
            const m=D.meshes.new("Islands");
            m.from_pydata([[1.002,0,0],[2,1,0],[2,0,1],[0,0,0],[0,.1,0],[0,0,.1]],[],[[0,1,2],[3,4,5]]);
            D.objects["B"].data=m;"#);
        let r = symmetric(&mut s);
        assert_eq!(r["state"], "INTERSECTING", "{r}");
        assert_eq!(r["gap_mm"], 0.);
        let lint = s.ok("scene.lint", json!({"near_gap_mm":5}));
        assert!(
            !lint["findings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v["kind"] == "near_gap")
        );
    });
}

#[test]
fn dense_pair_invalidates_on_same_frame_edits() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"for(const name of ["A","B"]) {
            await bpy.ops.mesh.primitive_uv_sphere_add({segments:64,ring_count:36,radius:1});
            const o=C.view_layer.objects.active;
            o.name=name;
            if(name==="B") o.location=[0,0,2.002];
        }"#);
        assert_eq!(symmetric(&mut s)["state"], "NEAR_GAP");
        assert_eq!(
            s.ok("spatial.clearance", json!({"a":"A","b":"B","contact_mm":3}))["state"],
            "CONTACT"
        );
        s.js("D.objects['B'].location=[0,0,3]");
        assert!((symmetric(&mut s)["gap_mm"].as_f64().unwrap() - 1000.).abs() < 0.001);
        s.js("const m=D.objects['A'].data; for(const v of m.vertices) if(v.co[2]>.999) v.co=[0,0,1.25]; m.update()");
        assert!((symmetric(&mut s)["gap_mm"].as_f64().unwrap() - 750.).abs() < 0.001);
    });
}

#[test]
fn review_crossing_does_not_depend_on_either_diagonal() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        // The x axis can be an internal edge of either sheet or both.
        for flip in 0..4 {
            s.ok("session.reset", json!({}));
            s.js(&format!(
                r#"
                const make=(name,p,flip)=>{{
                    const me=D.meshes.new(name);
                    me.from_pydata(p,[],flip?[[1,2,3],[3,0,1]]:[[0,1,2],[2,3,0]]);
                    C.scene.collection.objects.link(D.objects.new(name,me));
                }};
                make("A",[[-2,0,0],[0,-2,0],[2,0,0],[0,2,0]],{flip}&1);
                make("B",[[-1,0,0],[0,0,-1],[1,0,0],[0,0,1]],{flip}&2);
            "#
            ));
            let r = symmetric(&mut s);
            assert_eq!(r["state"], "INTERSECTING", "flip={flip} {r}");
            assert_eq!(r["gap_mm"], 0.);
        }
        // Folding B back to the same side leaves contact, not a crossing.
        s.js("D.objects['B'].data.vertices[1].co=[0,0,0.5]; D.objects['B'].data.update()");
        assert_eq!(symmetric(&mut s)["state"], "CONTACT");
    });
}

#[test]
fn review_coincident_shells_have_common_interior_away_from_center() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        for torus in [false, true] {
            s.ok("session.reset", json!({}));
            s.js(if torus {r#"
                await bpy.ops.mesh.primitive_torus_add({major_radius:2,minor_radius:0.4,major_segments:24,minor_segments:12});
                const a=C.view_layer.objects.active; a.name="A";
                C.scene.collection.objects.link(D.objects.new("B",a.data));
            "#} else {r#"
                const p=[], f=[];
                for(const x of [-2,2]){
                    const base=p.length;
                    for(const z of [-1,1]) for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,1]]) p.push([x+u,v,z]);
                    for(const face of [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
                        f.push(face.map(i=>i+base));
                }
                const me=D.meshes.new("Twin"); me.from_pydata(p,[],f);
                for(const name of ["A","B"]) C.scene.collection.objects.link(D.objects.new(name,me));
            "#});
            let r = symmetric(&mut s);
            assert_eq!(r["state"], "INTERSECTING", "torus={torus} {r}");
            assert!(r["signed_distance_mm"].as_f64().unwrap() < 0., "{r}");
            if !torus {
                s.js("D.objects['B'].location=[0,0,2]");
                assert_eq!(symmetric(&mut s)["state"], "CONTACT");
            }
        }
    });
}

#[test]
fn review_saddle_sections_follow_filled_sectors_in_any_face_order() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            const p=[[-1,0,0],[1,0,0],[0,-4,-1],[0,0,3],[0,4,-1],[0,0,1]];
            const f=[];
            for(let i=0;i<4;i++){
                const a=2+i,b=2+(i+1)%4;
                f.push([0,b,a],[1,a,b]);
            }
            for(let k=0;k<16;k++){
                const faces=f.map((_,i)=>f[(i*3+k+1)%8].slice());
                if(k>=8) for(const face of faces)face.reverse();
                const me=D.meshes.new("S");me.from_pydata(p,[],faces);
                C.scene.collection.objects.link(D.objects.new("S"+k,me));
            }
        "#);
        for k in 0..16 {
            let r = s.ok("spatial.section", json!({"object":format!("S{k}")}));
            assert_eq!(r["open_chains"], 0, "{r}");
            assert_eq!(r["area"], 2., "order={k}: {r}");
            let loops = r["loops"].as_array().unwrap();
            assert_eq!(loops.len(), 2, "{r}");
            assert!(
                loops
                    .iter()
                    .all(|v| v["kind"] == "outer" && v["area"] == 1.),
                "{r}"
            );
        }
    });
}

#[test]
fn review_readonly_sweeps_preserve_clean_and_caller_writes() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let tmp = tempfile::tempdir().unwrap();
        s.js(r#"for (const name of ["A","B"]) {
            await bpy.ops.mesh.primitive_cube_add({size:2});
            const o=C.view_layer.objects.active;o.name=name;
            if(name==="B")o.location=[0,0,3];
        }
        C.scene.frame_set(7);"#);
        s.ok("session.save", json!({"path":tmp.path().join("qa.blend")}));
        assert!(!s.state.dirty);
        for cmd in [
            "ba.spatial.clearance({a:'A',b:'B',frame:9})",
            "ba.spatial.section({object:'A',frame:9})",
            "ba.scene.lint({frames:[9,10],near_gap_mm:5})",
            "ba.spatial.section({object:'Missing',frame:11})",
            "ba.spatial.clearance({a:'A',b:'Missing',frame:11})",
            "ba.scene.lint({frames:[11],objects:['Missing']})",
        ] {
            let result = s.js(&format!(
                "let caught=false; try {{await {cmd};}} catch(e) {{caught=true;}} return [caught,C.scene.frame_current];"
            ));
            assert_eq!(result, json!([cmd.contains("Missing"), 7]), "{cmd}");
            assert!(!s.state.dirty, "{cmd}");
        }
        s.js("D.objects['B'].location=[1,0,3];await ba.spatial.section({object:'B',frame:8});");
        assert!(s.state.dirty);
    });
}

#[test]
fn folded_sheets_cross_only_when_the_incident_rays_alternate() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for (const [name,left,right] of [["A",1,1],["B",0.5,2]]) {
                const me=D.meshes.new(name);
                me.from_pydata([[-1,0,0],[1,0,0],[0,-1,left],[0,1,right]],[],[[0,1,2],[1,0,3]]);
                C.scene.collection.objects.link(D.objects.new(name,me));
            }
        "#);
        let r = symmetric(&mut s);
        assert_eq!(r["state"], "INTERSECTING", "{r}");
        assert_eq!(r["gap_mm"], 0.);
        // Nested folds and a coincident half-sheet are only contact.
        for z in [0.5, 1.] {
            s.js(&format!(
                "const m=D.objects['B'].data; m.vertices[3].co=[0,1,{z}]; m.update();"
            ));
            assert_eq!(symmetric(&mut s)["state"], "CONTACT");
        }
    });
}

#[tear_pbt::test(profile = "pr")]
fn animated_clearance_batch() {
    property(r#gen::i32_range(1..=1_000_000), |_, seed| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            s.ok(
                "script.run",
                json!({"params":{"seed":seed},"code":r#"
              for (const name of ["Sleeve","Coat","Cuff"]) {
                await bpy.ops.mesh.primitive_cube_add({size:2});
                const o=C.view_layer.objects.active; o.name=name;
                if(name==="Coat") o.scale=[-1,1,1];
                if(name==="Sleeve") {
                    for(const [f,x] of [[1,1.95],[3,2.0002],[5,2.003],[7,2.1]]){
                        o.location=[x,(params.seed%133)/200,0];
                        o.keyframe_insert("location",{frame:f});
                        o.hide_viewport=f===3;
                        o.keyframe_insert("hide_viewport",{frame:f});
                    }
                }
                if(name==="Cuff") {
                    o.location=[4.05,0,0];
                    const m=o.modifiers.new("Edge","BEVEL");
                    m.width=0.01+(params.seed%17)/1000;
                }
              }
              C.scene.frame_set(11,{subframe:0.25});
            "#}),
            );
            let pairs = if seed % 2 == 0 {
                [["Sleeve", "Coat"], ["Cuff", "Sleeve"]]
            } else {
                [["Coat", "Sleeve"], ["Sleeve", "Cuff"]]
            };
            let mut input = json!({"pairs":[{"a":pairs[0][0],"b":pairs[0][1]},pairs[1]]});
            let frames = if seed % 3 == 0 {
                input["frames"] = json!([7, 3, 1, 5, 1]);
                vec![7, 3, 1, 5, 1]
            } else {
                input["frame_start"] = json!(1);
                input["frame_end"] = json!(8);
                input["frame_step"] = json!(2);
                vec![1, 3, 5, 7]
            };
            let got = s.ok("spatial.clearance", input);
            assert_eq!(got["results"].as_array().unwrap().len(), frames.len() * 2);
            assert_eq!(got["worst_state"], "INTERSECTING");
            assert_eq!(got["min_distance_mm"], 0.);
            let mut failures = vec![];
            for (i, f) in frames.iter().enumerate() {
                for (j, [a, b]) in pairs.iter().enumerate() {
                    let oracle = s.ok("spatial.clearance", json!({"a":a,"b":b,"frame":f}));
                    let actual = &got["results"][2 * i + j];
                    if *f == 3 && j == 0 {
                        assert_eq!(actual["state"], "CONTACT", "{got}");
                    }
                    assert_eq!(actual["frame"], *f);
                    assert_eq!(actual["pair"], j);
                    assert_eq!(actual["state"], oracle["state"]);
                    for k in ["gap_mm", "signed_distance_mm"] {
                        assert!(
                            (actual[k].as_f64().unwrap() - oracle[k].as_f64().unwrap()).abs()
                                <= 0.001,
                            "{got} vs {oracle}"
                        );
                    }
                    if oracle["state"] == "INTERSECTING" && !failures.contains(f) {
                        failures.push(*f);
                    }
                }
            }
            assert_eq!(got["failing_frames"], json!(failures));
            let clock = "return [C.scene.frame_current,C.scene.frame_subframe]";
            assert_eq!(s.js(clock), json!([11, 0.25]));
            assert!(
                s.call(
                    "spatial.clearance",
                    json!({"a":"Coat","b":"Missing","frames":[4,6]})
                )
                .is_err()
            );
            assert_eq!(s.js(clock), json!([11, 0.25]));
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-SPATIAL-ANIMATED-CLEARANCE")
    .seed(0xBA_12_36)
    .check();
}

#[test]
fn batch_selectors_chunk_boundary_and_worst_ties() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
            for (const name of ["A","B"]) {
                await bpy.ops.mesh.primitive_cube_add({size:2});
                const ob=C.view_layer.objects.active;ob.name=name;
                if(name==="B")ob.location=[2.002,0,0];
            }
            C.scene.frame_set(7,{subframe:0.25});
        "#);
        let out = s.ok(
            "spatial.clearance",
            json!({"a":"A","b":"B","frame_start":-4,"frame_end":126,"frame_step":2}),
        );
        let results = out["results"].as_array().unwrap();
        assert_eq!(results.len(), 66);
        assert_eq!(results[64]["frame"], 124);
        assert_eq!(out["worst_frame"], -4);
        assert_eq!(out["worst_state"], "NEAR_GAP");
        assert_eq!(out["failing_frames"], json!([]));
        assert_eq!(
            s.js("return [C.scene.frame_current,C.scene.frame_subframe]"),
            json!([7, 0.25])
        );
        for invalid in [
            json!({"a":"A","b":"B","frames":[]}),
            json!({"a":"A","b":"B","frames":[3],"frame":1}),
            json!({"a":"A","b":"B","frame_start":1,"frame_end":257}),
            json!({"a":"A","b":"B","frame_start":1,"frame_end":4,"frame_step":0}),
            json!({"pairs":[["A","A"]]}),
            json!({"pairs":[["A","B","C"]]}),
            json!({"pairs":[["A","B"]],"a":"A"}),
        ] {
            assert!(
                s.call("spatial.clearance", invalid.clone()).is_err(),
                "{invalid}"
            );
        }
    });
}
