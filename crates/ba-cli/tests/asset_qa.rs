//! Drive the real script VM, daemon, replica and CLI in isolated sessions.
mod code_mode;
use code_mode::{Session, success};
use serde_json::{Value, json};
use std::fs;

fn session() -> Session {
    let s = Session(tempfile::tempdir().unwrap());
    success(s.send(&["session.reset"], ""));
    s
}
fn failure(output: std::process::Output) -> Value {
    assert!(!output.status.success(), "{output:?}");
    serde_json::from_slice::<Value>(&output.stderr).unwrap()["error"].clone()
}
fn parse(s: String) -> Value {
    serde_json::from_str(&s).unwrap()
}

#[test]
fn image_qa_matches_local_cli_and_confines_every_input() {
    let s = session();
    let root = s.0.path().canonicalize().unwrap().join("project");
    fs::create_dir(&root).unwrap();
    let a = root.join("a.png");
    let b = root.join("b.png");
    for (path, red) in [(&a, 127), (&b, 130)] {
        image::RgbImage::from_pixel(6, 4, image::Rgb([red, 20, 80]))
            .save(path)
            .unwrap();
    }
    let stats = success(s.send(
        &[
            "image",
            "stats",
            a.to_str().unwrap(),
            "--box",
            "1,1,5,2",
            "--luma-above",
            "20",
            "--mask",
            "r>100",
        ],
        "",
    ));
    let diff = success(s.send(
        &[
            "image",
            "diff",
            a.to_str().unwrap(),
            b.to_str().unwrap(),
            "--threshold",
            "3",
        ],
        "",
    ));
    let script = parse(success(s.script(
        &root,
        r#"
        return [await ba.image.stats({path:"a.png",box:[1,1,5,2],luma_above:20,mask:"r>100"}),
                await ba.image.diff({a:"a.png",b:"b.png",threshold:3})];"#,
    )));
    // JavaScript has a single Number type: integral f64s return as integers.
    fn js_numbers(v: &mut Value) {
        match v {
            Value::Number(n) if n.is_f64() && n.as_f64().unwrap().fract() == 0. => {
                *v = json!(n.as_f64().unwrap() as i64)
            }
            Value::Array(a) => a.iter_mut().for_each(js_numbers),
            Value::Object(o) => o.values_mut().for_each(js_numbers),
            _ => {}
        }
    }
    let mut expected = json!([parse(stats.clone()), parse(diff.clone())]);
    js_numbers(&mut expected);
    assert_eq!(script["result"], expected);
    assert!(script.get("files").is_none_or(|v| v == &json!([])));
    assert_eq!(
        success(s.send(
            &[
                "image.stats",
                "--json",
                &json!({"path":a,"box":"1,1,5,2","luma_above":20,"mask":"r>100"}).to_string()
            ],
            ""
        )),
        stats
    );
    assert_eq!(
        success(s.send(
            &[
                "image.diff",
                "--json",
                &json!({"a":a,"b":b,"threshold":3}).to_string()
            ],
            ""
        )),
        diff
    );
    let batch = parse(success(s.script(
        &root,
        r#"
        const a=await ba.image.stats({paths:["*.png"]});
        const b=await ba.image.diff({sequence:"*.png"});
        return [a.results.length,b.results[0].changed_pixels];"#,
    )));
    assert_eq!(batch["result"], json!([2, 24]));
    let private = s.0.path().join("private.png");
    fs::copy(&a, &private).unwrap();
    for path in ["../private.png", "link.png"] {
        if path == "link.png" {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&private, root.join(path)).unwrap();
            #[cfg(not(unix))]
            continue;
        }
        for expr in [
            "stats({path:p})",
            "diff({a:'a.png',b:p})",
            "diff({a:p,b:'a.png'})",
        ] {
            let refused = s.script(
                &root,
                &format!("const p='{path}';return await ba.image.{expr}"),
            );
            assert_eq!(failure(refused)["code"], "VALIDATION_ERROR");
        }
    }
    #[cfg(unix)]
    {
        let denied = s.script(&root, "return await ba.image.diff({sequence:'*.png'})");
        assert_eq!(failure(denied)["code"], "VALIDATION_ERROR");
    }
    success(s.script(&root, "bpy.ops.mesh.primitive_cube_add()"));
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"qa","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ba_script","arguments":{"root":root,"code":"return await ba.image.stats({path:'a.png'})"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ba_exec","arguments":{"command":"image.diff","params":{"a":a,"b":b}}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ba_describe","arguments":{"command":"export.glb","full":true}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ba_describe","arguments":{"command":"image.stats","full":true}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"ba_exec","arguments":{"command":"export.glb","params":{"path":root.join("via-mcp.glb")}}}}),
    ];
    let input = input.iter().map(|v| format!("{v}\n")).collect::<String>();
    let replies = success(s.send(&["mcp"], &input));
    let rows: Vec<_> = replies.lines().map(|r| parse(r.into())).collect();
    assert!(root.join("via-mcp.glb").is_file(), "{replies}");
    for id in 2..=6 {
        let row = rows.iter().find(|v| v["id"] == id).unwrap();
        assert!(
            row["error"].is_null() && row["result"]["isError"] != true,
            "{row}"
        );
        if matches!(id, 4 | 5) {
            assert_eq!(row["result"]["structuredContent"]["mcp_name"], "ba_exec");
        }
    }
    let content =
        |id: i32| &rows.iter().find(|r| r["id"] == id).unwrap()["result"]["structuredContent"];
    assert_eq!(content(3)["changed_pixels"], 24);
    assert_eq!(content(6)["degenerate_tris"], 0);
    assert_eq!(content(6)["triangles"], 12);
}

#[test]
fn glb_measures_exported_triangles_and_rolls_back() {
    let s = session();
    let root = s.0.path().canonicalize().unwrap().join("project");
    fs::create_dir(&root).unwrap();
    let reply = parse(success(s.script(
        &root,
        r#"
      const m=D.meshes.new("qa");
      m.from_pydata([[0,0,0],[2,0,0],[0,3,0],[0,0,1],[1,0,1],[2,0,1]],[],[[0,1,2],[3,4,5]]);
      const ob=D.objects.new("qa",m); C.scene.collection.objects.link(ob); ob.location=[4,5,6];
      return await ba.export.glb({path:"test.glb",objects:["qa"]});"#,
    )));
    let qa = &reply["result"];
    let path = root.join("test.glb");
    let bytes = fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(qa["path"], json!(path));
    assert_eq!(qa["bytes"], bytes.len());
    for (k, n) in [
        ("objects", 1),
        ("triangles", 2),
        ("vertices", 6),
        ("degenerate_tris", 1),
        ("non_manifold_edges", 6),
    ] {
        assert_eq!(qa[k], n, "{qa}");
    }
    assert_eq!(
        qa["bounds_yup"],
        json!({"min":[4,6,-8],"max":[6,7,-5],"size":[2,1,3]})
    );
    fs::write(&path, b"original").unwrap();
    let abort = s.script(
        &root,
        r#"
        await ba.export.glb({path:"test.glb"});
        await ba.export.glb({path:"new.glb"});
        throw Error("undo export");"#,
    );
    assert_eq!(failure(abort)["code"], "SCRIPT_ERROR");
    assert_eq!(fs::read(&path).unwrap(), b"original");
    assert!(!root.join("new.glb").exists());
    #[cfg(unix)]
    std::os::unix::fs::symlink(s.0.path().join("escaped.glb"), root.join("link.glb")).unwrap();
    for path in [
        "../escaped.glb",
        ".baku/extensions/x.glb",
        "bad.obj",
        "link.glb",
    ] {
        if !cfg!(unix) && path == "link.glb" {
            continue;
        }
        assert!(
            !s.script(
                &root,
                &format!("return await ba.export.glb({{path:'{path}'}})")
            )
            .status
            .success(),
            "{path}"
        );
        assert!(!s.0.path().join("escaped.glb").exists());
    }
    let cube = parse(success(s.script(
        &root,
        r#"
        bpy.ops.mesh.primitive_cube_add();
        return await ba.export.glb({path:"cube.glb",objects:["Cube"]});"#,
    )));
    assert_eq!(cube["result"]["non_manifold_edges"], 0, "{cube}");
    assert_eq!(cube["result"]["triangles"], 12);
    let direct = parse(success(s.send(
        &[
            "export.glb",
            "--json",
            &json!({"path":root.join("direct.glb"),"objects":["Cube"]}).to_string(),
        ],
        "",
    )));
    assert_eq!(direct["triangles"], 12);
    let outside = s.0.path().join("outside.png");
    image::RgbImage::new(2, 2).save(&outside).unwrap();
    success(s.script(
        s.0.path(),
        &format!(
            r#"
        const mat=D.materials.new("outside");mat.use_nodes=true;
        const tree=mat.node_tree;
        const tex=tree.nodes.new("ShaderNodeTexImage");
        tex.image=D.images.load({});
        tree.links.new(tex.outputs["Color"],tree.nodes.get("Principled BSDF").inputs["Base Color"]);
        D.objects["Cube"].data.materials.append(mat);"#,
            json!(outside)
        ),
    ));
    let denied = s.script(&root, "return await ba.export.glb({path:'test.glb'})");
    assert_eq!(failure(denied)["code"], "BLENDER_ERROR");
    assert_eq!(fs::read(&path).unwrap(), b"original");
}

#[test]
fn shutdown_all_alias_respects_named_session_guard() {
    let s = session();
    assert!(!s.send(&["session.shutdown", "--all"], "").status.success());
    let all = |args: &[&str]| {
        parse(success(
            std::process::Command::new(ba_bin())
                .env("BAKU_RUNTIME_DIR", s.0.path())
                .env("BAKU_STATE_DIR", s.0.path())
                .env("BAKU_CONFIG", s.0.path().join("config.json"))
                .args(args)
                .output()
                .unwrap(),
        ))
    };
    let result = all(&["session.shutdown", "--all"]);
    assert_eq!(result["all"], true);
    assert_eq!(result["stopped_count"], 1, "{result}");
    assert_eq!(all(&["session", "stop", "--all"])["stopped_count"], 0);
}

fn sheet(code: &str, mut params: Value) -> Value {
    let s = Session(tempfile::tempdir().unwrap());
    success(
        s.command()
            .env("BAKU_GPU", "1")
            .arg("session.reset")
            .output()
            .unwrap(),
    );
    success(s.script(s.0.path(), code));
    let path = s.0.path().join("sheet.png");
    params["path"] = json!(path);
    params["preset"] = json!("workbench");
    params["detail"] = json!(true);
    params["tile_width"] = json!(320);
    params["tile_height"] = json!(160);
    let result = parse(success(
        s.send(&["render.contact_sheet", "--json", &params.to_string()], ""),
    ));
    assert!(path.is_file());
    let cells = parse(fs::read_to_string(path.with_extension("cells.json")).unwrap());
    for (i, cell) in cells["cells"].as_array().unwrap().iter().enumerate() {
        assert_eq!(cell["label"], result["labels"][i]);
        assert_eq!(cell["blank"], false, "{cell}");
        if params.get("targets").is_some() {
            // Both cubes are far outside a view aimed at the origin.
            let dark = cell["near_black"].as_f64().unwrap();
            assert!(dark > 0.1 && dark < 0.95, "{cell}");
        }
    }
    assert_eq!(
        parse(success(s.script(s.0.path(), "return D.cameras.length")))["result"],
        0
    );
    result
}
#[test]
#[ignore = "requires GPU replica"]
fn orphan_text_curve_reloads() {
    sheet(
        "bpy.ops.object.text_add();bpy.ops.object.convert({target:'MESH'});if(D.curves.length!==1) throw Error('missing orphan');",
        json!({"views":[{"location":[2,-5,3],"target":[0,0,0]}]}),
    );
}
#[test]
#[ignore = "requires GPU replica"]
fn weight_paint_brush_reloads() {
    sheet(
        "bpy.ops.mesh.primitive_cube_add();const g=C.object.vertex_groups.new({name:'Weights'});bpy.ops.object.mode_set({mode:'WEIGHT_PAINT'});g.add([0,1],0.75,'REPLACE');if(g.weight(1)!==0.75) throw Error('weight missing');if(D.libraries.length===0) throw Error('missing library');",
        json!({"views":[{"location":[2,-5,3],"target":[0,0,0]}]}),
    );
}
#[test]
#[ignore = "requires GPU replica"]
fn targets_frame_distant_meshes_without_cameras() {
    let result = sheet(
        "bpy.ops.mesh.primitive_cube_add({location:[40,0,0]});bpy.ops.mesh.primitive_cube_add({location:[-40,0,0]});C.object.scale=[2,1,3];",
        json!({"targets":["Cube","Cube.001"],"stats_overlay":true}),
    );
    assert_eq!(result["source"], "views");
    assert_eq!(
        result["labels"],
        json!(["Cube 12 tri 2x2x2", "Cube.001 12 tri 4x2x6"]),
        "{result}"
    );
}

#[test]
fn review_relative_images_use_caller_and_describe_the_exec_route() {
    let s = session();
    let root = s.0.path().join("caller");
    fs::create_dir(&root).unwrap();
    for (name, color) in [("01.png", 40), ("02.png", 70)] {
        image::RgbImage::from_pixel(2, 3, image::Rgb([color; 3]))
            .save(root.join(name))
            .unwrap();
    }
    let cli = |args: &[&str]| success(s.command().current_dir(&root).args(args).output().unwrap());
    assert_eq!(
        cli(&["image.stats", "--path", "01.png"]),
        cli(&["image", "stats", "01.png"])
    );
    assert_eq!(
        cli(&["image.diff", "--a", "01.png", "--b", "02.png"]),
        cli(&["image", "diff", "01.png", "02.png"])
    );
    assert_eq!(
        parse(cli(&["image.diff", "--sequence", "*.png"]))["results"][0]["a"],
        "01.png"
    );
    let abs = root.join("01.png");
    let batch = parse(cli(&[
        "image.stats",
        "--json",
        &json!({"paths":["./02.png",abs,"*.png"]}).to_string(),
    ]));
    let names = batch["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["path"].clone())
        .collect::<Vec<_>>();
    assert_eq!(json!(names), json!(["./02.png", abs, "01.png", "02.png"]));
    for name in ["image.stats", "image.diff", "export.glb", "texture.project"] {
        for args in [
            vec!["describe", name, "--json"],
            vec!["describe", name, "--full", "--json"],
        ] {
            assert_eq!(parse(cli(&args))["mcp_name"], "ba_exec", "{name}");
        }
    }
}

#[test]
fn review_stop_all_refuses_socket() {
    let s = session();
    for args in [
        vec!["session", "stop", "--all"],
        vec!["session.shutdown", "--all"],
    ] {
        let reply = std::process::Command::new(ba_bin())
            .env("BAKU_RUNTIME_DIR", s.0.path())
            .env("BAKU_STATE_DIR", s.0.path())
            .args(["--socket", "unused"])
            .args(args)
            .output()
            .unwrap();
        assert_eq!(failure(reply)["code"], "PARSE_ERROR");
    }
    success(s.send(&["session.ping"], ""));
}

#[test]
fn review_clean_export_and_directory_rollback() {
    let s = session();
    let root = s.0.path().canonicalize().unwrap();
    success(s.script(&root, "bpy.ops.mesh.primitive_cube_add()"));
    success(s.send(
        &[
            "session.save",
            "--path",
            root.join("clean.blend").to_str().unwrap(),
        ],
        "",
    ));
    let clean = || {
        assert_eq!(
            parse(success(s.send(&["session.info"], "")))["dirty"],
            false
        )
    };
    clean();
    success(s.script(&root, "return await ba.export.glb({path:'clean.glb'})"));
    clean();
    let abort = s.script(
        &root,
        "await ba.export.glb({path:'nested/review/asset.glb'});throw Error('rollback dirs')",
    );
    assert_eq!(failure(abort)["code"], "SCRIPT_ERROR");
    assert!(!root.join("nested").exists());
    let failure=s.script(&root,"bpy.ops.object.empty_add();try{await ba.export.glb({path:'failed/sub/asset.glb',objects:[C.object.name]})}catch(e){return e.message}return null");
    assert!(parse(success(failure))["result"].is_string());
    assert!(!root.join("failed").exists());
}

#[test]
fn review_glb_morph_and_lights() {
    let s = session();
    let root = s.0.path();
    let result = parse(success(s.script(
        root,
        r#"
        bpy.ops.mesh.primitive_cube_add();
        const o=C.object; o.shape_key_add({name:"Basis",from_mix:false});
        const key=o.shape_key_add({name:"Move",from_mix:false});
        for (const p of key.data) p.co=[p.co[0]+4,p.co[1],p.co[2]];
        key.value=0.5;
        bpy.ops.object.light_add({type:"POINT"});
        bpy.ops.object.light_add({type:"AREA"});
        return await ba.export.glb({path:"lit.glb"});"#,
    )));
    let qa = &result["result"];
    assert_eq!(qa["bounds_yup"]["min"], json!([1, -1, -1]), "{qa}");
    assert!(
        qa["warnings"].as_array().is_some_and(|a| !a.is_empty()),
        "{qa}"
    );
}
#[test]
fn review_glb_skin_uses_world_joints_once() {
    let s = session();
    let result = parse(success(s.script(
        s.0.path(),
        r#"
        bpy.ops.object.armature_add({location:[3,0,0]});
        const rig=C.object;
        bpy.ops.mesh.primitive_cube_add({location:[5,0,0]});
        const ob=C.object;
        ob.vertex_groups.new({name:rig.pose.bones[0].name}).add([0,1,2,3,4,5,6,7],1,"REPLACE");
        ob.modifiers.new("Skin","ARMATURE").object=rig;
        rig.pose.bones[0].location=[2,0,0];
        C.view_layer.update();
        return await ba.export.glb({path:"skin.glb"});"#,
    )));
    let qa = &result["result"];
    assert_eq!(qa["bounds_yup"]["min"], json!([6, -1, -1]), "{qa}");
    assert_eq!(qa["bounds_yup"]["max"], json!([8, 1, 1]), "{qa}");
}

#[test]
fn review_rotated_collinear_and_welded_edges() {
    let s = session();
    let result=parse(success(s.script(s.0.path(),r#"
        const mesh=D.meshes.new("Edges");
        mesh.from_pydata([[0.0001,0,0],[1,0,0],[2,0,0],[0,2,0],[0,2,0],[1,2,0],[0,3,0]],[],[[0,1,2],[3,4,5],[3,5,6]]);
        const o=D.objects.new("Edges",mesh); C.scene.collection.objects.link(o);
        o.rotation_euler=[0,0,Math.PI/6];
        return await ba.export.glb({path:"edges.glb"});"#)));
    let qa = &result["result"];
    assert_eq!(qa["degenerate_tris"], 2, "{qa}");
    assert_eq!(qa["non_manifold_edges"], 5, "{qa}");
}

#[test]
#[ignore = "requires GPU replica"]
fn review_target_settings_and_instances() {
    let result = sheet(
        r#"
        bpy.ops.mesh.primitive_cube_add();
        const o=C.object;
        const m=o.modifiers.new("Sub","SUBSURF"); m.levels=2; m.render_levels=1;
        const a=o.modifiers.new("Array","ARRAY"); a.show_viewport=false; a.count=2;
        const b=o.modifiers.new("Skip","ARRAY"); b.show_render=false; b.count=3;
        const group=D.collections.new("Source");
        const copy=o.copy(); copy.modifiers.clear(); group.objects.link(copy);
        const inst=D.objects.new("Instance",null); C.scene.collection.objects.link(inst);
        inst.instance_type="COLLECTION";inst.instance_collection=group;inst.location=[40,0,0];
        "#,
        json!({"targets":["Cube","Instance"],"stats_overlay":true}),
    );
    assert_eq!(
        result["labels"],
        json!(["Cube 24 tri 4x2x2", "Instance 12 tri 2x2x2"]),
        "{result}"
    );
}

#[test]
#[ignore = "requires GPU replica"]
fn review_tiny_far_target_survives_camera_quantization() {
    let result = sheet(
        "bpy.ops.mesh.primitive_cube_add({size:0.0001,location:[5000,5000,5000]});",
        json!({"targets":["Cube"],"stats_overlay":true}),
    );
    let dimensions: Vec<_> = result["labels"][0]
        .as_str()
        .unwrap()
        .split_whitespace()
        .next_back()
        .unwrap()
        .split('x')
        .map(|n| n.parse::<f64>().unwrap())
        .collect();
    assert_eq!(dimensions, [0.0001; 3]);
}

#[test]
fn review_linked_texture_uses_owning_library() {
    let s = session();
    let root = s.0.path().canonicalize().unwrap();
    // Same .blend, image and material names in each library. Only the
    // owning directory distinguishes the two relative //paint.png files.
    for (name, red) in [("First", 128), ("Second", 64)] {
        let lib = root.join(name);
        fs::create_dir(&lib).unwrap();
        let image = lib.join("paint.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([red, 0, 0]))
            .save(&image)
            .unwrap();
        let blend = lib.join("source.blend");
        success(s.script(&root,&format!(r#"
            bpy.ops.mesh.primitive_cube_add();
            C.object.name={};
            const mat=D.materials.new("Paint");mat.use_nodes=true;
            const tree=mat.node_tree;
            const tex=tree.nodes.new("ShaderNodeTexImage");
            tex.image=D.images.load({});
            tree.links.new(tex.outputs["Color"],tree.nodes.get("Principled BSDF").inputs["Base Color"]);
            C.object.data.materials.append(mat);
            const path={};
            await ba.session.save({{path}});bpy.ops.file.make_paths_relative();await ba.session.save({{path}});
        "#,json!(name),json!(image),json!(blend))));
        success(s.send(&["session.reset"], ""));
    }
    success(s.send(
        &[
            "session.save",
            "--path",
            root.join("main.blend").to_str().unwrap(),
        ],
        "",
    ));
    for name in ["First", "Second"] {
        let request = json!({"path":root.join(name).join("source.blend"),"datablocks":{"objects":[name]},"link":true,"relative":true});
        success(s.send(&["asset.load", "--json", &request.to_string()], ""));
        success(s.script(
            &root,
            &format!("C.scene.collection.objects.link(D.objects['{name}'])"),
        ));
    }
    success(s.script(&root, "return await ba.export.glb({path:'linked.glb'})"));
    let glb = fs::read(root.join("linked.glb")).unwrap();
    for name in ["First", "Second"] {
        let expected = fs::read(root.join(name).join("paint.png")).unwrap();
        assert!(
            glb.windows(expected.len()).any(|chunk| chunk == expected),
            "{name} linked source not embedded"
        );
    }
}

#[test]
#[ignore = "requires GPU replica"]
fn rebase_scene_linked_instance_source_once() {
    instance_sheet("");
}

#[test]
#[ignore = "requires GPU replica"]
fn rebase_instancer_with_shared_source_parent() {
    instance_sheet(
        r#"
        const root=D.objects.new("Shared",null); C.scene.collection.objects.link(root);
        root.scale=[2,2,2];
        D.objects["Cube"].parent=root;
        inst.parent=root;
    "#,
    );
}

fn instance_sheet(parenting: &str) {
    let setup = r#"
        bpy.ops.mesh.primitive_cube_add({size:0.0001,location:[1,0,0]});
        const group=D.collections.new("Source");
        C.scene.collection.children.link(group);
        group.objects.link(C.object);
        const inst=D.objects.new("Instance",null); C.scene.collection.objects.link(inst);
        inst.instance_type="COLLECTION"; inst.instance_collection=group; inst.location=[5000,5000,5000];
    "#;
    let result = sheet(
        &format!("{setup}{parenting}"),
        json!({"targets":["Instance"],"stats_overlay":true}),
    );
    assert!(
        result["labels"][0]
            .as_str()
            .unwrap()
            .starts_with("Instance 12 tri")
    );
}

#[test]
#[ignore = "requires GPU replica"]
fn geometry_nodes_instance_bounds() {
    let result = sheet(
        r#"
        bpy.ops.mesh.primitive_cube_add();
        const m=C.object.modifiers.new("GN","NODES");
        const ng=D.node_groups.new("Inst","GeometryNodeTree");
        ng.interface.new_socket("Geometry",{in_out:"OUTPUT",socket_type:"NodeSocketGeometry"});
        m.node_group=ng;
        const cube=ng.nodes.new("GeometryNodeMeshCube");
        cube.inputs.get("Size").default_value=[2,2,2];
        const pt=ng.nodes.new("GeometryNodePoints");
        pt.inputs.get("Count").default_value=1;
        pt.inputs.get("Position").default_value=[40,0,0];
        const inst=ng.nodes.new("GeometryNodeInstanceOnPoints");
        ng.links.new(pt.outputs.get("Points"),inst.inputs.get("Points"));
        ng.links.new(cube.outputs.get("Mesh"),inst.inputs.get("Instance"));
        ng.links.new(inst.outputs.get("Instances"),ng.nodes.new("NodeGroupOutput").inputs.get("Geometry"));
    "#,
        json!({"targets":["Cube"],"stats_overlay":true}),
    );
    assert_eq!(result["labels"], json!(["Cube 12 tri 2x2x2"]));
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
