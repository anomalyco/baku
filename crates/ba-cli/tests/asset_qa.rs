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
            assert!(
                !refused.status.success() && format!("{refused:?}").contains("refused"),
                "{refused:?}"
            );
        }
    }
    #[cfg(unix)]
    {
        let denied = s.script(&root, "return await ba.image.diff({sequence:'*.png'})");
        assert!(
            !denied.status.success() && format!("{denied:?}").contains("refused"),
            "{denied:?}"
        );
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
    assert!(replies.contains("changed_pixels") && replies.contains("degenerate_tris"));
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
    assert!(
        !abort.status.success() && format!("{abort:?}").contains("undo export"),
        "{abort:?}"
    );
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
    assert!(
        !denied.status.success() && format!("{denied:?}").contains("refused"),
        "{denied:?}"
    );
    assert_eq!(fs::read(&path).unwrap(), b"original");
}

#[test]
fn shutdown_all_alias_respects_named_session_guard() {
    let s = session();
    assert!(!s.send(&["session.shutdown", "--all"], "").status.success());
    let all = |args: &[&str]| {
        parse(success(
            std::process::Command::new(env!("CARGO_BIN_EXE_ba"))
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
    let skill = include_str!("../../../.opencode/skills/baku/SKILL.md");
    let quick = skill.lines().take(16).collect::<Vec<_>>().join("\n");
    for text in [
        "ba script",
        "ba render.frame",
        "ba render.contact_sheet",
        "location",
        "tile_width",
        "tile_height",
        "ba session stop --all",
    ] {
        assert!(quick.contains(text), "{text}");
    }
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
        "bpy.ops.mesh.primitive_cube_add();bpy.ops.object.mode_set({mode:'WEIGHT_PAINT'});if(D.libraries.length===0) throw Error('missing library');",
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
