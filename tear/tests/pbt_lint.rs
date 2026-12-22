//! P-LINT-2..6. Construct defects from dimensions and UV maps, never from
//! the implementation's BVH, triangulation, visibility or baseline code.
#[path = "support/scene.rs"]
mod scene;
use scene::{Scene, shared_engine};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tear_pbt::prelude::*;

fn finding<'a>(out: &'a Value, kind: &str) -> &'a Value {
    out["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["kind"] == kind)
        .unwrap_or_else(|| panic!("missing {kind}: {out}"))
}

fn near(actual: &Value, expected: f64, tolerance: f64) {
    assert!(
        (actual.as_f64().unwrap() - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

/// P-LINT-2. Each lane has a prop in an outward box, a cavity, an
/// inside-out hull or a room open at the top. The special inner X wall
/// places an exit from the origin on its triangulation diagonal.
#[tear_pbt::test(profile = "pr")]
fn oriented_enclosures() {
    property(
        r#gen::tuple((r#gen::i32_range(1..=30), r#gen::i32_range(-60..=60), r#gen::i32_range(0..=360), r#gen::i32_range(1..=32), r#gen::bool())),
        |_, (side, y, angle, k, grazing)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                s.ok(
                    "script.run",
                    json!({"params":{"side":side,"y":y,"graze":grazing},"code":r#"
                const root=D.objects.new("Root",null); C.scene.collection.objects.link(root);
                for (const [i,name] of ["Solid","Cavity","Inverted","Open"].entries()) {
                    const p=[], f=[];
                    function box(lo,hi,inward) {
                        const n=p.length;
                        for (const z of [lo[2],hi[2]]) for (const [a,b] of [[0,0],[1,0],[1,1],[0,1]])
                            p.push([a?hi[0]:lo[0],b?hi[1]:lo[1],z]);
                        for (const face of [[0,3,2,1],[4,5,6,7],[0,1,5,4],[5,1,2,6],[2,3,7,6],[3,0,4,7]]) {
                            if (name==="Open" && face[0]===4) continue;
                            for (let t of [[face[0],face[1],face[2]],[face[0],face[2],face[3]]])
                                f.push((inward?t.reverse():t).map(j=>j+n));
                        }
                    }
                    box([-350,-350,-350],[350,350,350],name==="Inverted");
                    if (name==="Cavity") box([-200,-176,-11],[200,242,291],true);
                    const me=D.meshes.new(name); me.from_pydata(p,[],f);
                    const ob=D.objects.new(name,me); C.scene.collection.objects.link(ob);
                    ob.parent=root; ob.location=[i*900,0,0];
                    const h=params.side/2;
                    await bpy.ops.mesh.primitive_cube_add({size:params.side});
                    const prop=C.view_layer.objects.active; prop.name="Prop"+i;
                    prop.parent=root; prop.location=[i*900+h,params.graze?h:params.y+(params.y<0?-h:h),h];
                }
            "#}),
                );
                let scale = f64::from(k) / 8.;
                for transformed in [false, true] {
                    if transformed {
                        s.js(&format!(
                            "const r=D.objects['Root']; r.rotation_euler=[.2,1.1,{}]; r.location=[{y},-7,12]; r.scale=[{scale},{scale},{scale}]",
                            f64::from(angle).to_radians()
                        ));
                    }
                    let out = s.ok("scene.lint", json!({"include_static":true}));
                    assert_eq!(out["findings"].as_array().unwrap().len(), 1, "P-LINT-2 {out}");
                    let hit = finding(&out, "containment");
                    assert_eq!(hit["objects"], json!(["Prop0", "Solid"]));
                    assert_eq!(hit["a_in_b"], true);
                    assert_eq!(hit["b_in_a"], false);
                    assert_eq!(hit["intersecting_tris"], 0);
                    // The nearest-to-center point is an authored corner, so
                    // even a sampled maximum must attain this depth.
                    let gap = if grazing { 0. } else { f64::from(y.abs()) };
                    near(&hit["depth_mm"]["max"], (350. - gap) * 1000. * if transformed { scale } else { 1. }, 0.3);
                }
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-2")
    .seed(0xBA_11_02)
    .check();
}

// A unit square with diagonal map (x,y) -> (ax,by). For density use
// two additional identity islands so the population median is exactly 1.
const MAPS: &str = r#"
    for (const [name,a,b,n] of [["Ratio",params.a,1,1],["Density",params.d,params.d,3],
        ["Flip",-1,1,1],["Flat",0,1,1]]) {
        let ob=D.objects.get(name);
        if (!ob) {
            ob=D.objects.new(name,D.meshes.new(name)); C.scene.collection.objects.link(ob);
            ob.location=[0,2*D.objects.length,0];
        } else ob.data=D.meshes.new(name);
        const p=[],faces=[],uv=[];
        for(let i=0;i<n;i++) {
            for(const [u,v] of [[0,0],[1,0],[1,1],[0,1]]) {
                p.push(2*i+u,v,0); uv.push([i?u:u*a,i?v:v*b]);
            }
            for (const face of (params.tris?[[0,1,2],[0,2,3]]:[[0,1,2,3]])) {
                const r=params.rot%face.length;
                faces.push(face.slice(r).concat(face.slice(0,r)).map(j=>4*i+j));
            }
        }
        if(params.swap) faces.reverse();
        const order=faces.flat();
        bulk.mesh_upload({object:name,positions:new Float32Array(p),face_vertices:new Int32Array(order),
            face_sizes:new Int32Array(faces.map(f=>f.length)),uvs:new Float32Array(order.flatMap(j=>uv[j]))});
    }
"#;

/// P-LINT-3. Strict cutoffs, including exact equality and adjacent f32s.
/// Missing coordinates must follow the shader's linked socket through Mapping.
#[tear_pbt::test(profile = "pr")]
fn uv_symmetry() {
    let a = r#gen::constant_from(vec![
        1.,
        1.5,
        1.5000001192092896,
        2.,
        2.5,
        2.500000238418579,
        4.,
    ]);
    let d = r#gen::constant_from(vec![
        0.25f64,
        0.5,
        1.,
        1.4142135381698608,
        1.4142136573791504,
        2.,
        2.000000238418579,
        3.,
    ]);
    property(r#gen::tuple((a, d, r#gen::u8_range(1..=3), r#gen::bool(), r#gen::bool())), |_, (a, d, rot, tris, named)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            s.ok(
                "script.run",
                json!({"params":{"named":named},"code":r#"
                const me=D.meshes.new("Tex"); me.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2]]);
                C.scene.collection.objects.link(D.objects.new("Tex",me));
                const mat=D.materials.new("M"); mat.use_nodes=true; me.materials.append(mat);
                const nt=mat.node_tree, img=nt.nodes.new("ShaderNodeTexImage"), map=nt.nodes.new("ShaderNodeMapping");
                img.image=D.images.new("Grid",8,8);
                const src=nt.nodes.new(params.named?"ShaderNodeUVMap":"ShaderNodeTexCoord");
                if(params.named) {
                    const base=me.uv_layers.new({name:"Base"}); base.uv[0].vector=[0,0]; base.uv[1].vector=[1,0]; base.uv[2].vector=[0,1]; src.uv_map="Logo";
                }
                nt.links.new(src.outputs["UV"],map.inputs["Vector"]);
                nt.links.new(map.outputs["Vector"],img.inputs["Vector"]);
                nt.links.new(img.outputs["Color"],nt.nodes.get("Principled BSDF").inputs["Base Color"]);
            "#}),
            );
            let dev = d.max(1. / d);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("maps.json");
            for swap in [false, true] {
                s.ok("script.run", json!({"params":{"a":a,"d":d,"rot":if swap {rot}else{0},"swap":swap,"tris":tris},"code":MAPS}));
                let out = s.ok("scene.lint", if swap { json!({}) } else { json!({"save_baseline":path}) });
                let mut count = 0;
                for (kind, name, ratio, warn, error) in [
                    ("uv_missing", "Tex", 1., 0., 0.),
                    ("uv_flipped", "Flip", 1., 0., 1.),
                    ("uv_collapsed", "Flat", 1., 0., 0.),
                    ("uv_anisotropy", "Ratio", a, 1.5, 2.5),
                    ("uv_density", "Density", dev, std::f64::consts::SQRT_2, 2.),
                ] {
                    if ratio <= warn {
                        continue;
                    }
                    count += 1;
                    let row = finding(&out, kind);
                    assert_eq!(row["objects"], json!([name]));
                    assert_eq!(row["severity"], if ratio > error { "error" } else { "warning" }, "P-LINT-3 {out}");
                    if name != "Tex" {
                        assert_eq!(row["triangle_samples"], 2);
                    }
                    if warn > 0. {
                        near(&row["ratio"], ratio, 1e-10);
                    }
                }
                assert_eq!(out["findings"].as_array().unwrap().len(), count, "P-LINT-3 {out}");
            }
            let diff = s.ok("scene.lint", json!({"baseline":path}));
            assert_eq!(diff["findings"], json!([]), "P-LINT-3 permutation {diff}");
            // Supply the missing layer. The named variant deliberately keeps
            // Base active: the shader still needs the distorted Logo map.
            s.js(r#"
                const layers=D.objects["Tex"].data.uv_layers;
                const logo=layers.new({name:"Logo"});
                logo.uv[0].vector=[0,0]; logo.uv[1].vector=[3,0]; logo.uv[2].vector=[0,1];
                layers.active_index=0;
            "#);
            let resolved = s.ok("scene.lint", json!({"objects":["Tex"]}));
            assert_eq!(resolved["findings"].as_array().unwrap().len(), 1, "{resolved}");
            let hit = finding(&resolved, "uv_anisotropy");
            near(&hit["ratio"], 3., 1e-10);
            if named {
                assert_eq!(hit["uv_map"], "Logo");
            }
        });
    })
    // Shrunk P-LINT-3, seed 14656373548529075180: the diagonal
    // changes but both old halves had exactly the same defects.
    .example((1., 0.25, 1, false, false))
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-3")
    .seed(0xBA_11_03)
    .check();
}

/// P-LINT-4. Baselines suppress unchanged/resolved issues; the public
/// spelling for both a larger value and a severity promotion is "increased".
#[tear_pbt::test(profile = "pr")]
fn baseline_edits() {
    property(r#gen::tuple((r#gen::i32_range(5..=20), r#gen::i32_range(1..=10), r#gen::u32_range(1..=32), r#gen::bool())), |_, (cm, extra, ulps, tris)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("edit.json");
            s.js(r#"
                await bpy.ops.mesh.primitive_cube_add({size:2}); C.view_layer.objects.active.name="Body";
                await bpy.ops.mesh.primitive_cube_add({size:.8}); C.view_layer.objects.active.name="Pin";
                D.objects["Pin"].location=[2,.1,0]; D.objects["Body"].location=[0,0,0];
            "#);
            let edit = |s: &mut Scene<'_>, depth, a: f32, d, swap| {
                s.js(&format!("D.objects['Pin'].location=[{},.1,0]", if depth == 0 { 2. } else { 1.4 - f64::from(depth) / 100. }));
                s.ok("script.run", json!({"params":{"a":a,"d":d,"swap":swap,"rot":i32::from(swap),"tris":tris},"code":MAPS}));
            };
            let save = json!({"save_baseline":file,"top":0});
            let compare = json!({"baseline":file,"fail_on":"error"});
            edit(&mut s, cm, 2.5, 1, false);
            s.ok("scene.lint", save.clone());
            edit(&mut s, cm, 2.5, 1, true);
            assert_eq!(s.ok("scene.lint", compare.clone())["findings"], json!([]));
            let promoted = f32::from_bits(2.5f32.to_bits() + ulps);
            edit(&mut s, cm + extra, promoted, 3, true);
            let diff = s.ok("scene.lint", compare.clone());
            assert_eq!(diff["errors"], 3, "P-LINT-4 {diff}");
            assert_eq!(diff["warnings"], 0);
            assert_eq!(diff["ok"], false);
            let clip = finding(&diff, "clipping");
            assert_eq!(clip["change"], "increased");
            near(&clip["previous_value"], 10. * f64::from(cm), 0.001);
            near(&clip["depth_mm"]["max"], 10. * f64::from(cm + extra), 0.001);
            let uv = finding(&diff, "uv_anisotropy");
            assert_eq!(uv["change"], "increased");
            assert_eq!(uv["severity"], "error");
            near(&uv["previous_value"], 2.5, 1e-10);
            near(&uv["ratio"], f64::from(promoted), 1e-10);
            assert_eq!(finding(&diff, "uv_density")["change"], "new");
            s.ok("scene.lint", save.clone());
            assert_eq!(s.ok("scene.lint", compare.clone())["findings"], json!([]));
            edit(&mut s, 0, 1., 1, false);
            assert_eq!(s.ok("scene.lint", compare.clone())["findings"], json!([]));
            s.ok("scene.lint", save);
            edit(&mut s, cm, 2.5, 1, true);
            let new = s.ok("scene.lint", compare);
            assert_eq!(new["errors"], 1);
            assert_eq!(new["warnings"], 1);
            for kind in ["clipping", "uv_anisotropy"] {
                assert_eq!(finding(&new, kind)["change"], "new");
            }
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-4")
    .seed(0xBA_11_04)
    .check();
}

/// P-LINT-4. Short streams cross the staging buffer; explicit boundary
/// examples cross the entry and byte caps independently. Failure is atomic.
#[tear_pbt::test(profile = "pr")]
fn streaming_budget() {
    property(r#gen::tuple((r#gen::u32_range(64..=256), r#gen::u32_range(2..=6), r#gen::bool())), |_, (n, frames, long)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("stream.json");
            let name = if long { "Q".repeat(60) } else { "Q".into() };
            s.ok(
                "script.run",
                json!({"params":{"n":n,"name":name},"code":r#"
                C.scene.collection.objects.link(D.objects.new(params.name,D.meshes.new("Grid")));
                const p=[],f=[],uv=[];
                for(let i=0;i<params.n;i++) {
                    p.push(i,0,0,i+1,0,0,i,1,0); f.push(i*3,i*3+1,i*3+2); uv.push(0,0,0,0,0,0);
                }
                bulk.mesh_upload({object:params.name,positions:new Float32Array(p),face_vertices:new Int32Array(f),
                    face_sizes:new Int32Array(params.n).fill(3),uvs:new Float32Array(uv)});
            "#}),
            );
            let mut last = Vec::new();
            for end in [1, frames, frames + 1] {
                let result = s.call("scene.lint", json!({"frames":format!("1:{end}"),"top":0,"save_baseline":file}));
                // Each entry here is <128 bytes for Q and >140 for the long name.
                if n * end > 262144 || (long && n * end >= 245760) {
                    assert!(result.unwrap_err().message.contains("baseline limit"));
                    assert!(fs::read(&file).unwrap() == last, "P-LINT-4 replaced previous baseline");
                } else {
                    assert_eq!(result.unwrap()["findings"], json!([]));
                    let bytes = fs::read(&file).unwrap();
                    assert!(bytes.len() > last.len() && bytes.len() <= 32 * 1024 * 1024);
                    assert_eq!(bytes.windows(14).filter(|b| *b == b"\"uv_collapsed\"").count(), (n * end) as usize);
                    last = bytes;
                }
                assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
            }
        });
    })
    .example((4096, 64, false))
    .example((4096, 60, true))
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-4-budget")
    .seed(0xBA_11_44)
    .check();
}

/// P-LINT-5. An orthographic projection gives exactly 16 pixels/unit.
/// The foreground card hides the seam but leaves both objects visible.
/// A second, flipped square crosses the padded crop near the border.
#[tear_pbt::test(profile = "pr")]
fn visible_region() {
    property(
        r#gen::tuple((r#gen::i32_range(-8..=8), r#gen::i32_range(-8..=8), r#gen::i32_range(0..=12), r#gen::bool(), r#gen::bool())),
        |_, (x, y, inset, border, crop)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let dir = tempfile::tempdir().unwrap();
                s.ok(
                    "script.run",
                    json!({"params":{"x":x,"y":y,"pad":inset,"border":border,"crop":crop},"code":r#"
                const sc=C.scene, r=sc.render;
                const cam=D.objects.new("Cam",D.cameras.new("Cam"));
                sc.collection.objects.link(cam); sc.camera=cam; cam.location=[params.x/16,params.y/16,10];
                cam.data.type="ORTHO"; cam.data.ortho_scale=8;
                r.resolution_x=128; r.resolution_y=128; r.resolution_percentage=100;
                r.use_border=params.border; r.use_crop_to_border=params.crop;
                r.border_min_x=(10+params.pad)/128; r.border_max_x=1-params.pad/128;
                r.border_min_y=params.pad/128; r.border_max_y=1-params.pad/128;
                r.film_transparent=true; sc.cycles.use_denoising=false;
                for(const [name,x,size] of [["A",-1.25,[1.75,1,.5]],["B",1.25,[1.75,.5,.25]]]) {
                    await bpy.ops.mesh.primitive_cube_add({location:[x,0,0]});
                    const ob=C.view_layer.objects.active; ob.name=name; ob.scale=size;
                }
                await bpy.ops.mesh.primitive_plane_add({size:2,location:[0,0,2]});
                sc.collection.objects.link(D.objects.new("U",D.meshes.new("U")));
                bulk.mesh_upload({object:"U",positions:new Float32Array([-2,-2.5,0,-1,-2.5,0,-1,-1.5,0,-2,-1.5,0]),
                    face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                    uvs:new Float32Array([0,0,0,1,1,1,1,0])});
            "#}),
                );
                let err = s.call("scene.lint", json!({"camera":"A"})).unwrap_err();
                assert!(
                    err.message.to_ascii_lowercase().contains("not a camera")
                        && err.message.contains("A"),
                    "{err:?}"
                );
                let out = s.ok("scene.lint", json!({"include_static":true,"camera":"Cam","objects":["A","B","U"],"crops":dir.path()}));
                let clip = finding(&out, "clipping");
                assert_eq!(clip["visible"], false, "P-LINT-5 {out}");
                assert!(clip["crop"].is_null());
                let uv = finding(&out, "uv_flipped");
                assert_eq!(uv["visible"], true);
                let img = image::open(uv["crop"].as_str().unwrap()).unwrap().into_rgba8();
                let (l, t) = (32 - x, 88 + y);
                for (i, p) in [l, t, l + 16, t + 16].into_iter().enumerate() {
                    near(&uv["bbox_px"][i], f64::from(p), 0.001);
                }
                let (left, bottom) = if border && crop { (10 + inset, 128 - inset) } else { (0, 128) };
                let x0 = (l - left).min(24) as u32;
                let y0 = 24;
                let y1 = (bottom - t - 1).min(16) as u32 + y0;
                let mut ink = 0;
                for (i, j, p) in img.enumerate_pixels() {
                    if p.0 == [255, 60, 30, 255] {
                        assert!((x0..=x0 + 16).contains(&i) && (y0..=y1).contains(&j));
                        assert!(i == x0 || i == x0 + 16 || j == y0 || j == y1);
                        ink += 1;
                    }
                }
                assert_eq!(ink, 2 * (16 + y1 - y0), "P-LINT-5 {out}");
                assert!(img.get_pixel(x0 + 8, y0 + 8).0[3] > 200);
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-5")
    .seed(0xBA_11_05)
    .check();
}

fn renders(s: &mut Scene<'_>, dir: &Path) -> Vec<image::RgbaImage> {
    fs::create_dir_all(dir).unwrap();
    let still = dir.join("still.png");
    let sheet = dir.join("sheet.png");
    s.ok("render.frame", json!({"path":still}));
    s.ok(
        "render.contact_sheet",
        json!({"path":sheet,"frames":[1,2],"tile_width":32,"tile_height":32}),
    );
    let seq = s.ok(
        "render.sequence",
        json!({"out_dir":dir,"frame_start":1,"frame_end":2,"detail":true}),
    );
    assert_eq!(seq["frames_rendered"], 2, "{seq}");
    let mut images = vec![still, sheet];
    for frame in seq["frames"].as_array().unwrap() {
        images.push(frame["path"].as_str().unwrap().into());
    }
    assert_eq!(images.len(), 4);
    images
        .iter()
        .map(|p| image::open(p).unwrap().into_rgba8())
        .collect()
}

/// P-LINT-6. Compare decoded outputs, including every sequence frame.
/// The host checks the corresponding process statuses against a real daemon.
#[tear_pbt::test(profile = "pr")]
fn advisory_render_contract() {
    property(r#gen::tuple((r#gen::i32_range(5..=30), r#gen::i32_range(3..=8), r#gen::bool())), |_, (cm, a, truncate)| {
        shared_engine(move |engine| {
            let mut s = Scene::new(engine);
            let dir = tempfile::tempdir().unwrap();
            s.ok(
                "script.run",
                json!({"params":{"x":1.4-f64::from(cm)/100.,"a":a},"code":r#"
                const sc=C.scene,cam=D.objects.new("Cam",D.cameras.new("Cam"));
                sc.collection.objects.link(cam); sc.camera=cam; cam.location=[0,0,9];
                sc.render.engine="CYCLES"; sc.cycles.use_denoising=false; sc.render.film_transparent=true;
                for(const [name,x,size] of [["Body",0,2],["Pin",params.x,.8]]) {
                    await bpy.ops.mesh.primitive_cube_add({location:[x,.1*x,0],size});
                    C.view_layer.objects.active.name=name;
                }
                D.objects["Pin"].keyframe_insert("location",{frame:1});
                const u=D.objects.new("U",D.meshes.new("U")); sc.collection.objects.link(u);
                bulk.mesh_upload({object:"U",positions:new Float32Array([-2,0,0,-1.5,0,0,-2,.5,0]),
                    face_vertices:new Int32Array([0,1,2]),face_sizes:new Int32Array([3]),
                    uvs:new Float32Array([0,0,-params.a,0,0,1])});
            "#}),
            );
            let before = renders(&mut s, &dir.path().join("before"));
            for level in ["", "error", "warning"] {
                let mut args = json!({"top":if truncate {0}else{20}});
                if !level.is_empty() {
                    args["fail_on"] = json!(level);
                }
                let out = s.ok("scene.lint", args);
                assert_eq!(out["errors"], 2, "P-LINT-6 {out}");
                assert_eq!(out["warnings"], 1);
                assert_eq!(out["ok"], level.is_empty());
                assert_eq!(out["findings"].as_array().unwrap().len(), if truncate { 0 } else { 3 });
            }
            let after = renders(&mut s, &dir.path().join("after"));
            for (i, (a, b)) in before.iter().zip(&after).enumerate() {
                assert!(a == b, "P-LINT-6 changed image {i}");
            }
        });
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-6")
    .seed(0xBA_11_06)
    .check();
}

/// P-LINT-3: one bad half cannot baseline the entire quad. Each diagonal
/// has exactly one triangle using the collapsed edge 0–1 in the first map.
#[test]
fn diagonal_switch_requires_both_old_halves() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial.json");
        s.js(r#"
            C.scene.collection.objects.link(D.objects.new("U",D.meshes.new("U")));
            bulk.mesh_upload({object:"U",positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                face_vertices:new Int32Array([0,1,2,3]),face_sizes:new Int32Array([4]),
                uvs:new Float32Array([0,0,0,0,1,1,0,1])});
        "#);
        let before = s.ok("scene.lint", json!({"save_baseline":path}));
        assert_eq!(finding(&before, "uv_collapsed")["triangle_samples"], 1);
        s.js(r#"
            D.objects["U"].data=D.meshes.new("Rotated");
            bulk.mesh_upload({object:"U",positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
                face_vertices:new Int32Array([1,2,3,0]),face_sizes:new Int32Array([4]),
                uvs:new Float32Array(8)});
        "#);
        let after = s.ok("scene.lint", json!({"baseline":path}));
        let hit = finding(&after, "uv_collapsed");
        assert_eq!(hit["triangle_samples"], 2);
        assert_eq!(hit["change"], "new");
    });
}

/// P-LINT-7. A deform group scales one triangle in local X; the other
/// group is a non-deforming mask. The same strain must survive arbitrary
/// world motion and winding-preserving vertex permutations.
#[tear_pbt::test(profile = "pr")]
fn rig_local_strain() {
    property(
        r#gen::tuple((r#gen::i32_range(0..=48), r#gen::i32_range(-180..=180), r#gen::i32_range(0..=2))),
        |_,(k,angle,shift)| {
            shared_engine(move |engine| {
                let mut s=Scene::new(engine);
                let factor = f64::from(k)/16.;
                s.ok("script.run",json!({"params":{"scale":factor,"angle":f64::from(angle).to_radians(),"shift":shift},"code":r#"
const data=D.armatures.new("Data"),rig=D.objects.new("Rig",data);
C.scene.collection.objects.link(rig); C.view_layer.objects.active=rig; rig.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
for(const name of ["custom","mask"]) {
    const b=data.edit_bones.new(name); b.tail=[0,1,0]; b.use_deform=name==="custom";
}
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
const m=D.meshes.new("Triangle"),o=D.objects.new("Skin",m);
C.scene.collection.objects.link(o);
m.from_pydata([[0,0,0],[1,0,0],[0,1,0]],[],[[0,1,2].map(i=>(i+params.shift)%3)]);
await bulk.vertex_groups({object:"Skin",groups:["custom","mask"].map(name=>({name,indices:new Int32Array([0,1,2]),weights:1}))});
o.modifiers.new("Arm","ARMATURE").object=rig;
rig.pose.bones.get("custom").scale=[params.scale,1,1];
for(const ob of [o,rig]) { ob.rotation_euler=[.15,params.angle,.2]; ob.location=[3,0,0]; }
C.view_layer.update();
"#}));
                let out=s.ok("scene.lint",json!({"rig":true,"rig_max_influences":1}));
                let rows=out["findings"].as_array().unwrap();
                for (kind,expected) in [
                    ("rig_edge_stretch",factor>1.65),("rig_edge_compression",factor<0.45),
                    ("rig_area_expansion",factor>2.2),("rig_area_collapse",factor<0.25),
                    ("rig_unweighted",false),("rig_unnormalized",false),("rig_influences",false),
                ] {
                    // At exactly 1/4 a round trip through two f32 object
                    // transforms can land on either side of the boundary.
                    if k==4 && kind=="rig_area_collapse" { continue; }
                    let row=rows.iter().find(|r|r["kind"]==kind);
                    assert_eq!(row.is_some(),expected,"{kind} scale={factor}: {out}");
                    if let Some(r)=row {
                        assert_eq!(r["bone"],"custom");
                        near(&r["ratio"],factor,1e-5);
                    }
                }
            });
        },
    ).suppress_health_check(HealthCheck::TooSlow).property_id("P-LINT-7").seed(0xBA_11_07).check();
}

/// P-LINT-8. Independent lanes contain one constructed crossing each.
/// Rotate and rescale the rig; vary the burial of each fitted part and spike.
/// The shoulder touches the *same* curls object that sits flush on the head.
#[tear_pbt::test(profile = "pr")]
fn fitted_head_contacts() {
    property(
        r#gen::tuple((
            r#gen::i32_range(1..=15),
            r#gen::i32_range(25..=90),
            r#gen::i32_range(-180..=180),
            r#gen::i32_range(5..=40),
            r#gen::bool(),
        )),
        |_, (root, pierce, angle, scale, skin)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                s.ok("script.run", json!({"params":{
                    "root":f64::from(root)/1000., "pierce":f64::from(pierce)/100.,
                    "angle":f64::from(angle).to_radians(),"scale":f64::from(scale)/20., "skin":skin
                }, "code":r#"
const data=D.armatures.new("Data"), rig=D.objects.new("Rig",data);
const link=o=>{ C.scene.collection.objects.link(o); return o };
link(rig); C.view_layer.objects.active=rig; rig.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
for(const name of ["head","shoulder","chest"]) {
    const b=data.edit_bones.new(name); b.tail=[0,1,0];
}
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
function attach(o,bone) {o.parent=rig; o.parent_type="BONE"; o.parent_bone=bone}
const face=link(D.objects.new("Socket",null)); attach(face,"head");
function box(name,x,z,w,h,bone) {
    const m=D.meshes.new(name),o=link(D.objects.new(name,m));
    const v=[];
    for(const t of [z,z+h]) for(const [a,b] of [[-1,-1],[1,-1],[1,1],[-1,1]])
        v.push([x+a*w,b*w,t]);
    m.from_pydata(v,[],[[0,3,2,1],[4,5,6,7],[0,1,5,4],[5,1,2,6],[2,3,7,6],[3,0,4,7]]);
    if(bone==="socket") o.parent=face;
    else if(bone) attach(o,bone);
    else o.location=[0,1,0];
    return o;
}
box("A.Head",0,0,.5,1,"head");
box("A.Curls",0,1-params.root,.35,.15,"socket");
box("Shoulder",.55,1.03,.23,.08,"shoulder");
box("B.Head",3,0,.5,1,"head");
box("B.Hair",3,1-params.pierce,.15,params.pierce+.2,"socket");
box("Glasses",6,0,.4,.3,"head"); box("Stamp",6,.2,.15,.3,null);
box("Torso",9,0,.5,1,"chest"); box("Pillar",9.6,.1,.2,2,null);
box("Arm",12,0,.5,1,"shoulder"); box("Coat",12.5,.1,.1,.8,"shoulder");
for(const [name,z,w,h] of [["C.Head",0,.5,1],["C.Beard",1-params.root,.25,.13]]) {
    const o=box(name,15,z,w,h,params.skin?null:"head");
    if(params.skin) {
        await bulk.vertex_groups({object:name,groups:[{name:"head",indices:new Int32Array([0,1,2,3,4,5,6,7]),weights:1}]});
        o.modifiers.new("Skin","ARMATURE").object=rig;
    }
}
for(const o of D.objects) if(!o.parent) {
    o.rotation_euler=[.17,params.angle,.25];
    o.scale=[params.scale,params.scale,params.scale];
    o.location=o===rig?[0,0,0]:o.rotation_euler.to_matrix().matmul(new Vector([0,params.scale,0]));
}
C.view_layer.update();
"#}));
                let out = s.ok("scene.lint", json!({"include_static":true,"profile":"geometry_only","fail_on":"warning"}));
                let has = |field:&str, pair:[&str;2]| {
                    out[field].as_array().is_some_and(|rows|rows.iter().any(|r|r["objects"]==json!(pair)))
                };
                for pair in [["A.Curls","Shoulder"],["B.Hair","B.Head"],["Glasses","Stamp"],["Pillar","Torso"],["Arm","Coat"]] {
                    assert!(has("findings",pair),"lost {pair:?}: {out}");
                }
                for pair in [["A.Curls","A.Head"],["C.Beard","C.Head"]] {
                    assert!(has("fitted_attachments",pair),"missed {pair:?} skin={skin}: {out}");
                }
                assert_eq!(out["fitted_attachment_count"],2,"{out}");
                // The head and shoulder have a 30 mm clearance before scaling.
                let near = scale <= 6;
                assert_eq!(has("findings",["A.Head","Shoulder"]),near,"{out}");
                assert_eq!(out["findings"].as_array().unwrap().len(),5+usize::from(near),"{out}");
                assert_eq!(out["ok"],false);
                let only=s.ok("scene.lint",json!({"objects":["A.Head","A.Curls"],"include_static":true,"top":0,"fail_on":"warning"}));
                assert_eq!(only["fitted_attachment_count"],1,"{only}");
                assert_eq!(only["ok"],true);
                // The object transform is unchanged when the head joint nods.
                // The rigid skin and the bone-parented case must agree.
                s.js(&format!(r#"
const b=D.objects["Rig"].pose.bones["head"];
b.rotation_mode="XYZ"; b.rotation_euler=[.785398,{},-.27];
C.view_layer.update();
"#,f64::from(angle).to_radians()/3.));
                let posed=s.ok("scene.lint",json!({"include_static":true,"objects":["C.Head","C.Beard"]}));
                assert_eq!(posed["fitted_attachment_count"],1,"skin={skin}, {posed}");
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-8")
    .seed(0xBA_11_08)
    .check();
}

#[test]
fn fitted_attachment_must_hold_at_each_pose() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fit.json");
        s.js(r#"
await bpy.ops.mesh.primitive_cube_add({size:2});
const head=C.view_layer.objects.active; head.name="Head";
await bpy.ops.mesh.primitive_cube_add({size:1});
const hair=C.view_layer.objects.active; hair.name="Hair"; hair.parent=head;
hair.location.z=1.49; hair.keyframe_insert("location",{frame:1});
hair.location.z=.8; hair.keyframe_insert("location",{frame:2});
C.scene.frame_set(1);
"#);
        let out = s.ok(
            "scene.lint",
            json!({"frames":"1:2","fail_on":"error","save_baseline":path}),
        );
        assert_eq!(out["errors"], 1, "{out}");
        assert_eq!(out["ok"], false);
        assert_eq!(finding(&out, "clipping")["frame"], 2);
        assert_eq!(out["fitted_attachments"][0]["frame"], 1);
        assert_eq!(out["fitted_attachments"][0]["contact_kind"], "clipping");
        assert_eq!(out["fitted_attachments"][0]["severity"], "info");
        let suppressed = s.ok(
            "scene.lint",
            json!({"frames":"1:2","suppress":["clipping"]}),
        );
        assert_eq!(suppressed["suppressed_count"], 2, "{suppressed}");
        assert_eq!(suppressed["findings"], json!([]));
        assert!(suppressed.get("fitted_attachments").is_none());
        // Breaking the binding with exactly the same depth must be new.
        s.js(r#"D.objects["Hair"].parent=null; C.view_layer.update();"#);
        let diff = s.ok("scene.lint", json!({"frames":[1],"baseline":path}));
        assert_eq!(finding(&diff, "clipping")["change"], "new");
    });
}

/// Hold geometry and names fixed: the bone and armature, not just a shared
/// ancestor or a matching bone name, must identify the socket.
#[test]
fn shallow_misbindings_remain_actionable() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
function link(o) {C.scene.collection.objects.link(o); return o}
const data=D.armatures.new("Data"), rig=link(D.objects.new("One",data));
C.view_layer.objects.active=rig; rig.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
for(const name of ["head","shoulder"]) data.edit_bones.new(name).tail=[0,1,0];
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
const other=link(D.objects.new("Two",data));
for(const [name,z,size,parent,bone] of [["Head",0,2,rig,"head"],
    ["Hair",1.49,1,rig,"shoulder"],["Beard",1.49,1,other,"head"]]) {
    await bpy.ops.mesh.primitive_cube_add({size});
    const o=C.view_layer.objects.active; o.name=name;
    o.parent=parent; o.parent_type="BONE"; o.parent_bone=bone; o.location.z=z;
}
C.view_layer.update();
"#);
        for name in ["Hair", "Beard"] {
            let out = s.ok(
                "scene.lint",
                json!({"objects":["Head",name],"include_static":true}),
            );
            assert_eq!(out["errors"], 1, "{out}");
            assert!(out.get("fitted_attachments").is_none());
        }
    });
}

/// An open head has no inward samples. Only the 5 mm radius is measured
/// even though the strand runs through the centre and exits the far side.
/// Every vertex lies outside the skull; the interiors of its faces do not.
#[test]
fn thin_strand_through_open_skull() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
const m=D.meshes.new("Open"),head=D.objects.new("Head",m);
C.scene.collection.objects.link(head);
const v=[];
for(const z of [-1,1]) for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) v.push([x,y,z]);
m.from_pydata(v,[],[[0,3,2,1],[4,5,6,7],[0,1,5,4],[5,1,2,6],[2,3,7,6]]);
await bpy.ops.mesh.primitive_cube_add({size:1});
const hair=C.view_layer.objects.active; hair.name="Hair"; hair.parent=head;
hair.scale=[.01,.01,3];
C.view_layer.update();
"#);
        let out = s.ok(
            "scene.lint",
            json!({"include_static":true,"profile":"geometry_only"}),
        );
        let hit = finding(&out, "clipping");
        assert_eq!(hit["severity"], "error");
        near(&hit["depth_mm"]["max"], 5., 0.001);
    });
}

#[test]
fn open_neck_is_not_a_seating_plane() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
const m=D.meshes.new("Open"),head=D.objects.new("Head",m);
C.scene.collection.objects.link(head);
const v=[];
for(const z of [-1,1]) for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) v.push([x,y,z]);
m.from_pydata(v,[],[[4,5,6,7],[0,1,5,4],[5,1,2,6],[2,3,7,6],[3,0,4,7]]);
await bpy.ops.mesh.primitive_cube_add({size:1});
const hair=C.view_layer.objects.active; hair.name="Hair"; hair.parent=head;
hair.location=[0,0,-.97]; hair.scale=[3,.01,.08];
C.view_layer.update();
"#);
        let out = s.ok(
            "scene.lint",
            json!({"include_static":true,"profile":"geometry_only"}),
        );
        assert_eq!(finding(&out, "clipping")["severity"], "error");
    });
}

#[test]
fn untrusted_attachments_keep_their_crossings() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
await bpy.ops.mesh.primitive_cube_add({size:2});
const head=C.view_layer.objects.active; head.name="Head";
head.keyframe_insert("location",{frame:1});
for(const name of ["Brow.l","Eye.Left","Glass_Eye","Band_Hair","Hair","Beard","Curls","Lashes"]) {
    await bpy.ops.mesh.primitive_cube_add({size:1});
    const o=C.view_layer.objects.active; o.name=name; o.parent=head; o.location.z=1.49;
    if(name==="Hair") {
        o.modifiers.new("Hook","HOOK");
        o.location.z=.8;
    }
    if(name==="Beard") {
        const t=D.objects.new("Target",null); C.scene.collection.objects.link(t);
        t.location.z=1.49; o.constraints.new("COPY_LOCATION").target=t;
    }
    if(name==="Curls") o.modifiers.new("Cloth","CLOTH");
    if(name==="Lashes") o.modifiers.new("Smoothing","SUBSURF");
}
C.view_layer.update();
"#);
        for name in [
            "Brow.l",
            "Eye.Left",
            "Glass_Eye",
            "Band_Hair",
            "Hair",
            "Beard",
            "Curls",
        ] {
            let out=s.ok("scene.lint",json!({"objects":["Head",name],"profile":"geometry_only","include_static":name!="Hair"}));
            if matches!(name, "Brow.l" | "Eye.Left") {
                assert_eq!(out["fitted_attachment_count"], 1, "{name}: {out}");
            } else {
                assert_eq!(out["errors"], 1, "{name}: {out}");
            }
        }
        s.js(r#"D.objects["Lashes"].location.z=.9; C.view_layer.update();"#);
        let deep = s.ok(
            "scene.lint",
            json!({"objects":["Head","Lashes"],"profile":"geometry_only"}),
        );
        assert_eq!(deep["errors"], 1, "{deep}");
    });
}

#[test]
fn object_children_do_not_inherit_skin_deformation() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
const data=D.armatures.new("Rig"),rig=D.objects.new("Rig",data);
C.scene.collection.objects.link(rig); C.view_layer.objects.active=rig; rig.select_set(true);
await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
data.edit_bones.new("head").tail=[0,1,0];
await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
await bpy.ops.mesh.primitive_cube_add({size:2});
const h=C.view_layer.objects.active; h.name="Head";
await bulk.vertex_groups({object:"Head",groups:[{name:"head",indices:new Int32Array([0,1,2,3,4,5,6,7]),weights:1}]});
h.modifiers.new("Skin","ARMATURE").object=rig;
await bpy.ops.mesh.primitive_cube_add({size:1});
const o=C.view_layer.objects.active; o.name="Hair"; o.parent=h; o.location.z=1.49;
rig.pose.bones["head"].location.z=.01;
C.view_layer.update();
"#);
        let out = s.ok("scene.lint", json!({"include_static":true}));
        assert_eq!(finding(&out, "clipping")["severity"], "error");
    });
}

#[test]
fn curved_temple_distinguishes_brow_from_deep_cut() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
await bpy.ops.mesh.primitive_uv_sphere_add({radius:1,segments:48,ring_count:32});
const h=C.view_layer.objects.active; h.name="Head";
await bpy.ops.mesh.primitive_uv_sphere_add({radius:.1});
const b=C.view_layer.objects.active; b.name="Brow.R"; b.parent=h;
b.location=[.63,.63,.63]; C.view_layer.update();
"#);
        let out = s.ok(
            "scene.lint",
            json!({"include_static":true,"profile":"geometry_only"}),
        );
        assert_eq!(out["fitted_attachment_count"], 1, "{out}");
        s.js(r#"D.objects["Brow.R"].location=[.56,.56,.56]; C.view_layer.update();"#);
        let cut = s.ok(
            "scene.lint",
            json!({"include_static":true,"profile":"geometry_only"}),
        );
        assert_eq!(finding(&cut, "clipping")["severity"], "error");
    });
}

#[test]
fn active_morph_breaks_an_otherwise_rigid_socket() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
await bpy.ops.mesh.primitive_cube_add({size:2});
const h=C.view_layer.objects.active; h.name="Head";
h.shape_key_add({name:"Basis",from_mix:false});
const key=h.shape_key_add({name:"Bulge",from_mix:false});
for(const p of key.data) if(p.co.z>0) p.co.z+=.01;
key.value=0; h.active_shape_key_index=0;
await bpy.ops.mesh.primitive_cube_add({size:1});
const b=C.view_layer.objects.active; b.name="Brow"; b.parent=h; b.location.z=1.49;
C.view_layer.update();
"#);
        let params = json!({"include_static":true,"profile":"geometry_only"});
        let before = s.ok("scene.lint", params.clone());
        assert_eq!(before["fitted_attachment_count"], 1, "{before}");
        s.js(r#"D.objects["Head"].data.shape_keys.key_blocks["Bulge"].value=1; C.view_layer.update();"#);
        let after = s.ok("scene.lint", params);
        assert_eq!(after["errors"], 1, "{after}");
    });
}

/// A subdivided skull plus a separate open sheet is globally open. Only
/// the component retaining the original skull vertices proves a socket.
#[test]
fn subdivided_cage_with_procedural_overlay() {
    shared_engine(|engine| {
        let mut s = Scene::new(engine);
        s.js(r#"
await bpy.ops.mesh.primitive_cube_add({size:2});
const head=C.view_layer.objects.active; head.name="Head";
const g=D.node_groups.new("Overlay","GeometryNodeTree");
for(const dir of ["INPUT","OUTPUT"])
    g.interface.new_socket("Geometry",{in_out:dir,socket_type:"NodeSocketGeometry"});
const input=g.nodes.new("NodeGroupInput"),output=g.nodes.new("NodeGroupOutput");
const sub=g.nodes.new("GeometryNodeSubdivideMesh"),join=g.nodes.new("GeometryNodeJoinGeometry");
const grid=g.nodes.new("GeometryNodeMeshGrid");
grid.inputs["Size X"].default_value=.2;
grid.inputs["Size Y"].default_value=.2;
g.links.new(input.outputs[0],sub.inputs[0]);
g.links.new(sub.outputs[0],join.inputs[0]);
g.links.new(grid.outputs[0],join.inputs[0]);
g.links.new(join.outputs[0],output.inputs[0]);
head.modifiers.new("Overlay","NODES").node_group=g;
await bpy.ops.mesh.primitive_cube_add({size:1});
const b=C.view_layer.objects.active; b.name="Brow"; b.parent=head; b.location.z=1.49;
C.view_layer.update();
"#);
        let params = json!({"include_static":true,"profile":"geometry_only"});
        let fitted = s.ok("scene.lint", params.clone());
        assert_eq!(fitted["fitted_attachment_count"], 1, "{fitted}");
        s.js(r#"D.node_groups["Overlay"].nodes.get("Grid").inputs["Size X"].default_value=5; C.view_layer.update();"#);
        let changed = s.ok("scene.lint", params);
        assert_eq!(changed["errors"], 1, "{changed}");
    });
}

/// P-LINT-9. Vary sub-millimetre to multi-millimetre gaps and the near_gap_mm
/// cutoff under profile geometry_only. Only positive gaps at or below the
/// cutoff warn, including below the 0.5 mm seam and for stationary objects.
#[tear_pbt::test(profile = "pr")]
fn near_gap_thresholds() {
    property(
        r#gen::tuple((r#gen::i32_range(1..=200), r#gen::i32_range(0..=250))),
        |_, (gap_tenths, limit_tenths)| {
            shared_engine(move |engine| {
                let mut s = Scene::new(engine);
                let gap_mm = f64::from(gap_tenths) / 10.;
                let limit_mm = f64::from(limit_tenths) / 10.;
                let gap = gap_mm / 1000.;
                s.ok(
                    "script.run",
                    json!({"params": {"gap": gap}, "code": r#"
function box(name, x0, x1) {
    const h = 0.05, me = D.meshes.new(name), ob = D.objects.new(name, me);
    C.scene.collection.objects.link(ob);
    const p = [];
    for (const z of [-h, h])
        for (const [x, y] of [[x0, -h], [x1, -h], [x1, h], [x0, h]])
            p.push([x, y, z]);
    me.from_pydata(p, [], [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [5, 1, 2, 6], [2, 3, 7, 6], [3, 0, 4, 7]]);
}
box("Left", -0.1, 0);
box("Right", params.gap, params.gap + 0.1);
C.view_layer.update();
"#}),
                );
                let out = s.ok(
                    "scene.lint",
                    json!({"profile": "geometry_only", "near_gap_mm": limit_mm}),
                );
                let rows = out["findings"].as_array().unwrap();
                let measured_mm = f64::from(gap as f32) * 1000.;
                let expected = limit_mm > 0. && measured_mm <= limit_mm + 1e-9;
                let found = rows.iter().find(|r| r["kind"] == "near_gap");
                assert_eq!(
                    found.is_some(),
                    expected,
                    "gap={gap_mm}mm limit={limit_mm}mm: {out}"
                );
                if let Some(hit) = found {
                    assert_eq!(hit["objects"], json!(["Left", "Right"]), "{out}");
                    assert_eq!(hit["severity"], "warning", "{out}");
                    assert_eq!(hit["motion"], "static", "{out}");
                    near(&hit["gap_mm"], gap_mm, 0.01);
                    assert!(
                        hit["message"].as_str().is_some_and(|message| {
                            message.contains("Left") && message.contains("Right") && message.contains("mm")
                        }),
                        "{out}"
                    );
                    assert!(
                        hit["fix_hint"]
                            .as_str()
                            .is_some_and(|hint| hint.contains("Left") && hint.contains("Right")),
                        "{out}"
                    );
                    assert_eq!(out["errors"], 0, "{out}");
                    assert_eq!(out["warnings"], 1, "{out}");
                    assert_eq!(rows.len(), 1, "{out}");
                    assert!(
                        out["suppressed_codes"]
                            .as_array()
                            .is_none_or(|codes| !codes.iter().any(|code| code == "near_gap")),
                        "{out}"
                    );
                } else {
                    assert_eq!(rows.len(), 0, "gap={gap_mm}mm limit={limit_mm}mm: {out}");
                }
            });
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-LINT-9")
    .seed(0xBA_11_09)
    .check();
}
