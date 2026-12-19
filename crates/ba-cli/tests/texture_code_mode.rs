//! Real daemon, script VM and stdio MCP: path policy and journalling must
//! survive crossing each API boundary, including references nested in files.
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
mod code_mode;
use code_mode::{Session, success};
use std::fs;
#[test]
fn texture_code_mode() {
    let session = Session(tempfile::tempdir().unwrap());
    let root = session.0.path().join("project");
    fs::create_dir(&root).unwrap();
    RgbaImage::from_pixel(12, 12, Rgba([150, 90, 50, 255]))
        .save(root.join("photo.png"))
        .unwrap();
    fs::copy(root.join("photo.png"), session.0.path().join("private.png")).unwrap();
    fs::write(root.join("mesh.json"),json!({"positions":[[-1,-1,0],[1,-1,0],[0,1,0]],"uvs":[[0,0],[1,0],[0.5,1]],"triangles":[[0,1,2]]}).to_string()).unwrap();
    let view = |image: &str| {
        json!([{"image":image,"eye":[0,0,2],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}])
            .to_string()
    };
    fs::write(root.join("views.json"), view("photo.png")).unwrap();
    fs::write(root.join("bad.json"), view("../private.png")).unwrap();
    assert!(success(session.send(&["describe", "texture.project"], "")).contains("views"));
    success(session.send(&["session.reset"], ""));
    let script = r#"
const clean=await ba.texture.delight({image:"photo.png",out:"clean",pbr:true});
const tile=await ba.texture.extract({image:"clean/albedo.png",out:"tile",box:[0,0,11,11],tileable:true,size:16});
const bake=await ba.texture.project({mesh:"mesh.json",views:"views.json",size:512,out:"atlas"});
return [clean.maps.length,tile.size[0],bake.coverage_pct];"#;
    let receipt: Value = serde_json::from_str(&success(session.script(&root, script))).unwrap();
    assert_eq!(receipt["result"][0], 5, "{receipt}");
    assert_eq!(receipt["result"][1], 16);
    assert!(receipt["result"][2].as_f64().unwrap() > 99.);
    assert_eq!(receipt["files"].as_array().unwrap().len(), 8);
    assert!(root.join("atlas/coverage.png").is_file());
    let direct = success(session.send(
        &[
            "texture.delight",
            "--image",
            root.join("photo.png").to_str().unwrap(),
            "--out",
            root.join("direct").to_str().unwrap(),
        ],
        "",
    ));
    assert!(direct.contains("albedo.png"));
    assert_eq!(
        fs::read(root.join("direct/albedo.png")).unwrap(),
        fs::read(root.join("clean/albedo.png")).unwrap()
    );
    fs::write(session.0.path().join("private.mtl"), "newmtl card\n").unwrap();
    fs::write(root.join("card.obj"),"mtllib ../private.mtl\nv -1 -1 0\nv 1 -1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0.5 1\nusemtl card\nf 1/1 2/2 3/3\n").unwrap();
    for code in [
        r#"await ba.texture.project({mesh:"card.obj",views:"views.json",size:512,out:"dest"})"#,
        r#"await ba.texture.delight({image:"../private.png",out:"dest"})"#,
        r#"await ba.texture.extract({image:"photo.png",out:"../escape",size:16,box:[0,0,11,11]})"#,
        r#"await ba.texture.project({mesh:"mesh.json",views:"bad.json",size:512,out:"dest"})"#,
        r#"await ba.texture.delight({image:"photo.png",out:".baku/extensions/dest"})"#,
    ] {
        let output = session.script(&root, code);
        assert!(!output.status.success(), "{output:?}");
        assert!(!session.0.path().join("escape").exists());
        assert!(!root.join("dest").exists());
    }
    #[cfg(unix)]
    {
        let link = root.join("link");
        fs::create_dir(&link).unwrap();
        std::os::unix::fs::symlink(
            session.0.path().join("private.png"),
            link.join("normal.png"),
        )
        .unwrap();
        let output = session.script(
            &root,
            r#"await ba.texture.delight({image:"photo.png",out:"link",pbr:true})"#,
        );
        assert!(!output.status.success());
        assert!(!link.join("albedo.png").exists());
    }
    fs::create_dir(root.join("undo")).unwrap();
    let old = root.join("undo/albedo.png");
    fs::write(&old, b"original").unwrap();
    let thrown=session.script(&root,r#"await ba.texture.delight({image:"photo.png",out:"undo",pbr:true});throw Error("abort pack");"#);
    assert!(
        !thrown.status.success() && format!("{thrown:?}").contains("abort pack"),
        "{thrown:?}"
    );
    assert_eq!(fs::read(old).unwrap(), b"original");
    assert!(!root.join("undo/normal.png").exists());

    // Force an error after the first replacement: the second preimage
    // cannot fit in the rollback store. A script may catch that failure.
    let pack = root.join("partial");
    fs::create_dir(&pack).unwrap();
    fs::write(pack.join("albedo.png"), b"old").unwrap();
    fs::write(pack.join("normal.png"), b"oversize").unwrap();
    success(session.send(&["config.set", "--file_rollback_max_bytes", "4"], ""));
    for atomic in [true, false] {
        let probe = json!({"atomic":atomic,"root":root,"code":r#"
            try { await ba.texture.delight({image:"photo.png",out:"partial",pbr:true}); }
            catch(e) { return [e.message,fs.read("partial/albedo.png")]; }
            return null;"#});
        let reply = success(session.send(&["script.run", "--json", &probe.to_string()], ""));
        let reply: Value = serde_json::from_str(&reply).unwrap();
        assert_eq!(reply["result"][1], "old", "{reply}");
        assert!(
            reply["result"][0]
                .as_str()
                .unwrap()
                .contains("file_rollback_max_bytes"),
            "{reply}"
        );
        assert_eq!(fs::read(pack.join("normal.png")).unwrap(), b"oversize");
    }
    success(session.send(&["config.set", "--file_rollback_max_bytes", "67108864"], ""));
    let floats = json!({"mesh":root.join("mesh.json"),"views":root.join("views.json"),"out":root.join("floats"),"size":512.0,"gutter":0.0});
    let reply = success(session.send(&["texture.project", "--json", &floats.to_string()], ""));
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["size"], json!([512, 512]));
    let atlas = image::open(root.join("floats/albedo.png"))
        .unwrap()
        .into_rgba8();
    assert!(atlas.pixels().all(|p| p[3] != 0 || p.0 == [0; 4]));
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        for kind in ["dangling", "hard", "alias", "directory"] {
            let dir = root.join(kind);
            fs::create_dir(&dir).unwrap();
            let leaf = dir.join("normal.png");
            match kind {
                "dangling" => symlink(session.0.path().join("escaped.png"), &leaf).unwrap(),
                "hard" => fs::hard_link(session.0.path().join("private.png"), &leaf).unwrap(),
                "alias" => symlink("albedo.png", &leaf).unwrap(),
                _ => fs::create_dir(&leaf).unwrap(),
            }
            let code =
                format!(r#"await ba.texture.delight({{image:"photo.png",out:"{kind}",pbr:true}})"#);
            let failed = session.script(&root, &code);
            assert!(!failed.status.success(), "{kind}: {failed:?}");
            assert!(!dir.join("albedo.png").exists());
            assert!(!session.0.path().join("escaped.png").exists());
        }
    }
    let mut lines = vec![
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"texture-test","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
    ];
    for (name, arguments) in [
        (
            "ba_describe",
            json!({"command":"texture.project","full":true}),
        ),
        (
            "ba_script",
            json!({"root":root,"code":"return await ba.texture.delight({image:'photo.png',out:'via-script'})"}),
        ),
        (
            "ba_exec",
            json!({"command":"texture.extract","params":{"image":root.join("photo.png"),"out":root.join("via-exec"),"size":16,"box":[0,0,11,11]}}),
        ),
    ] {
        lines.push(json!({"jsonrpc":"2.0","id":lines.len(),"method":"tools/call","params":{"name":name,"arguments":arguments}}));
    }
    lines.push(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ba_exec","arguments":{"session":"other","command":"texture.delight","params":{"image":root.join("photo.png"),"out":root.join("legacy-refused")}}}}));
    let input = lines.iter().map(|v| format!("{v}\n")).collect::<String>();
    let replies = success(session.send(&["mcp"], &input));
    let values = replies
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    for id in 2..=4 {
        let response = values
            .iter()
            .find(|v| v["id"] == id)
            .unwrap_or_else(|| panic!("{replies}"));
        assert!(
            response["error"].is_null() && response["result"]["isError"] != true,
            "{response}"
        );
    }
    let invalid = values.iter().find(|v| v["id"] == 5).unwrap();
    assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
    assert!(!root.join("legacy-refused").exists());
    assert!(replies.contains("ortho_width"));
    let described = &values.iter().find(|v| v["id"] == 2).unwrap()["result"]["structuredContent"];
    assert_eq!(described["mcp_name"], "ba_exec", "{described}");
    assert!(described["params_schema"]["properties"]["params"]["properties"]["views"].is_object());
    assert!(described["params_schema"]["properties"]["session"].is_null());
    assert!(root.join("via-script/albedo.png").is_file());
    assert!(root.join("via-exec/albedo.png").is_file());
    let desc_extract = success(session.send(&["describe", "texture.extract", "--full"], ""));
    assert!(!desc_extract.contains("coverage.png"), "{desc_extract}");
    let desc_delight = success(session.send(&["describe", "texture.delight", "--full"], ""));
    assert!(!desc_delight.contains("coverage.png"), "{desc_delight}");
    let desc_project = success(session.send(&["describe", "texture.project", "--full"], ""));
    assert!(desc_project.contains("coverage.png"), "{desc_project}");

    let rect_script = r#"
const r = await ba.texture.extract({
    image: "photo.png",
    out: "rect-out",
    box: [0, 0, 11, 5],
    size: [16, 8],
    tileable: true,
    period: "auto",
    meters_per_px: 0.05
});
const ka = await ba.texture.extract({
    image: "photo.png",
    out: "ka-out",
    box: [0, 0, 10, 5],
    size: 20,
    keep_aspect: true,
    scale_points: { a: [0, 0], b: [10, 0], meters: 1.0 }
});
return { r, ka };"#;
    let ext_reply: Value = serde_json::from_str(&success(session.script(&root, rect_script))).unwrap();
    assert_eq!(ext_reply["result"]["r"]["size"], json!([16, 8]));
    assert_eq!(ext_reply["result"]["r"]["source_size"], json!([12, 12]));
    assert_eq!(ext_reply["result"]["r"]["exif_orientation"], json!(1));
    assert!(ext_reply["result"]["r"]["seam_mae"].as_f64().is_some());
    assert_eq!(ext_reply["result"]["r"]["mean_srgb"].as_array().unwrap().len(), 3);
    assert_eq!(ext_reply["result"]["r"]["source_px_per_texel"].as_array().unwrap().len(), 2);
    assert_eq!(ext_reply["result"]["ka"]["size"], json!([20, 10]));
    assert!((ext_reply["result"]["ka"]["tile_size_m"][0].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((ext_reply["result"]["ka"]["tile_size_m"][1].as_f64().unwrap() - 0.5).abs() < 1e-6);}
