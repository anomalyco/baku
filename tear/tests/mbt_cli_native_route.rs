//! External process model: a successful writer advances one revision. Rejected
//! transactions (even after a save or a caught exception) never publish.
use serde_json::{Value, json};
use std::{
    path::Path,
    process::{Command, Output},
};

fn ba_exe() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("BA_NATIVE_CLI") {
        return p.into();
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let exe = format!("ba{}", std::env::consts::EXE_SUFFIX);
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(std::path::PathBuf::from(dir));
    }
    if let Some(td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        dirs.push(std::path::PathBuf::from(td).join("blood-host/bin"));
    }
    dirs.push(root.join("target/blood-host/bin"));
    dirs.push(root.join("dist/blood-host/bin"));
    for dir in dirs {
        let cand = dir.join(&exe);
        if cand.is_file() {
            return cand;
        }
    }
    panic!("could not locate pure-Blood ba (set BA_TEAR_BIN_DIR or run tools/build-blood-host.sh)");
}

fn cli(dir: &Path) -> Command {
    let mut c = Command::new(ba_exe());
    c.arg("--runtime-dir")
        .arg(dir)
        .args(["--session", "native-test"])
        .env_remove("BA_NATIVE")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_DAEMON_BIN", dir.join("no-daemon"));
    c
}

fn ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn status(dir: &Path) -> Value {
    ok(cli(dir)
        .env("BA_NATIVE", "1")
        .arg("status")
        .output()
        .unwrap())
}

#[test]
fn evaluated_read_only_export_is_pinned_and_stays_in_process() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let blend = dir.join("source.blend");
    let glb = dir.join("frame.glb");
    let run = |command: &str, params: Value| {
        cli(dir)
            .args(["--native-strict", command, "--json", &params.to_string()])
            .output()
            .unwrap()
    };
    ok(run(
        "script.run",
        json!({"code":"ba.mesh.cube({name:'Pinned'})"}),
    ));
    ok(run("session.save", json!({"path":blend})));
    let opened = ok(run("session.open", json!({"path":blend,"read_only":true})));
    std::fs::remove_file(&blend).unwrap();
    let info = status(dir);
    assert_eq!(info["libbaku_loaded"], false);
    assert_eq!(info["revision"], opened["revision"]);
    assert!(!run("session.save", json!({"path":blend})).status.success());
    assert!(!blend.exists());
    ok(run("export.glb", json!({"path":glb})));
    let bytes = std::fs::read(glb).unwrap();
    assert_eq!(&bytes[..8], b"glTF\x02\0\0\0");
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let root: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
    assert!(
        root["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["name"] == "Pinned" && n["mesh"].is_number())
    );
    assert_eq!(status(dir)["revision"], opened["revision"]);
    ok(run("session.reset", json!({})));
    assert_eq!(status(dir)["entities"], 0);
}

#[test]
fn native_commit_and_fail_closed_replay() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let initial = status(dir);
    assert_eq!(initial["engine"], "ba-core");
    assert_eq!(initial["libbaku_loaded"], false);
    assert_eq!(initial["entities"], 0);
    assert_eq!(initial["subscribers"], 0);
    let build = r#"// Comments with import or bpy.ops.rig must be harmless.
    bpy.ops.mesh.primitive_cube_add({size:2});
    const cube=C.active_object; cube.name="Body"; cube.location=[1,0,0];
    return ba.mesh.inspect({object:cube.name});"#;
    let r = ok(cli(dir)
        .args(["--native-strict", "script.run", "--code", build])
        .output()
        .unwrap());
    assert_eq!(r["result"]["watertight"], true);
    let committed = status(dir);
    assert_eq!(committed["revision"], 1);
    assert_eq!(committed["entities"], 1);
    assert_ne!(committed["root"], initial["root"]);
    let active = ok(cli(dir)
        .args([
            "--native-strict",
            "script.run",
            "--code",
            "return C.active_object.name;",
        ])
        .output()
        .unwrap());
    assert_eq!(active["result"], "Body");
    let out = dir.join("sentinel.glb");
    std::fs::write(&out, b"unchanged").unwrap();
    for access in [
        "bpy.ops.object.modifier_add({type:'BOOLEAN'})",
        "bpy['ops']['ri'+'g']",
        "C.object.modifiers.new('Ocean','OCEAN')",
        "bpy.data.worlds = []",
        "bpy.ops.object.join()",
        "bpy.ops.object.join({}, {})",
        r#"const a=C.object;ba.material.create({name:"red"});ba.mesh.cube({material:"red"});bpy.ops.object.join({}, {active_object:a, selected_objects:[a,C.object]})"#,
        "await import(\"bpy\")",
    ] {
        let source = format!(
            "bpy.ops.mesh.primitive_plane_add(); ba.export.glb({{path:params.out}}); try {{ {access}; }} catch(e) {{}} return 42;"
        );
        let args = json!({"code":source,"params":{"out":out}}).to_string();
        let strict = cli(dir)
            .args(["--native-strict", "script.run", "--json", &args])
            .output()
            .unwrap();
        assert!(!strict.status.success());
        let err: Value = serde_json::from_slice(&strict.stderr).unwrap();
        assert_eq!(err["error"]["code"], "FallbackRequired", "{err}");
        let normal = cli(dir)
            .args(["--native", "--no-start", "script.run", "--json", &args])
            .output()
            .unwrap();
        assert!(!normal.status.success());
        assert!(String::from_utf8_lossy(&normal.stderr).contains("Using ba-daemon"));
        assert_eq!(status(dir), committed);
        assert_eq!(std::fs::read(&out).unwrap(), b"unchanged");
    }
    let rejected = cli(dir)
        .args([
            "--native-strict",
            "script.run",
            "--code",
            "ba.mesh.cube(); throw new Error('abort')",
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert_eq!(status(dir), committed);
    let read = ok(cli(dir)
        .args(["--native-strict", "mesh.inspect", "--object", "Body"])
        .output()
        .unwrap());
    assert_eq!(read["watertight"], true);
    assert_eq!(status(dir), committed);
}

#[test]
fn strict_classification_and_default_route() {
    let dir = tempfile::tempdir().unwrap();
    let run = |flags: &[&str]| {
        cli(dir.path())
            .args(flags)
            .args(["--no-start", "session.open", "--path", "missing.blend"])
            .output()
            .unwrap()
    };
    let strict = run(&["--native-strict"]);
    assert!(!strict.status.success());
    let body: Value = serde_json::from_slice(&strict.stderr).unwrap();
    assert_eq!(body["error"]["code"], "FallbackRequired");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("NativeDocument")
    );
    let service = cli(dir.path())
        .args(["--native-strict", "daemon", "start"])
        .output()
        .unwrap();
    assert!(!service.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&service.stderr).unwrap()["error"]["code"],
        "FallbackRequired"
    );
    let default = run(&[]);
    assert!(!default.status.success());
    assert!(!String::from_utf8_lossy(&default.stderr).contains("FallbackRequired"));
    assert!(!dir.path().join("native").exists());
}

#[test]
#[ignore = "full Moon benchmark: run with the release CLI"]
fn moon() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let blend = dir.join("moon.blend");
    let glb = dir.join("moon.glb");
    let args = json!({"blend":blend,"glb":glb}).to_string();
    let script = dir.join("moon.js");
    std::fs::write(
        &script,
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../crates/ba-native-script/examples/moon.js")).expect("moon.js removed with ba-native-script in PR #522"),
    )
    .unwrap();
    let run = ok(cli(dir)
        .args(["--native-strict", "script"])
        .arg(script)
        .args(["--params", &args])
        .output()
        .unwrap());
    eprintln!("{run}");
    assert_eq!(run["libbaku_loaded"], false);
    let result = &run["result"];
    assert_eq!(result["craters"], 268);
    assert_eq!(result["rims"], 88);
    let meshes = result["topology"].as_object().unwrap();
    assert_eq!(meshes.len(), 3);
    assert!(meshes.values().all(|m| m["watertight"] == true));
    assert!(std::fs::metadata(blend).unwrap().len() > 1_000_000);
    assert!(std::fs::read(glb).unwrap().starts_with(b"glTF"));
}
#[test]
fn modeling_surface_and_gap_lint() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let source = r#"
        ba.mesh.cube({name:"Base"});
        bpy.ops.mesh.primitive_cube_add({name:"Other"});
        C.object.location.x = 2.001;
        const gap=ba.mesh.inspect({object:"Base",against:"Other",gap_threshold_mm:2});
        const tri=ba.mesh.from_buffers({name:"Triangle",
            positions:new Float32Array([0,0,0,1,0,0,0,1,0]),indices:new Uint32Array([0,1,2])});
        const bodies=[];
        for (const shape of ["uv_sphere","cylinder","torus","plane"]) {
            bpy.ops.mesh["primitive_"+shape+"_add"]({});
            bodies.push(ba.mesh.inspect({object:C.object.name}).watertight);
        }
        bpy.ops.object.light_add({type:"AREA"});
        C.object.data.energy=30;
        bpy.ops.object.camera_add({location:[1,2,3]});
        C.object.data.lens=45;
        return {gap,tri,bodies,lens:C.object.data.lens,energy:D.objects.get("Light").data.energy};
    "#;
    let value = ok(cli(dir)
        .args(["--native-strict", "script.run", "--code", source])
        .output()
        .unwrap());
    let r = &value["result"];
    assert_eq!(r["gap"]["near_gap"], true);
    assert!((r["gap"]["gap_mm"].as_f64().unwrap() - 1.).abs() < 0.001);
    assert_eq!(r["tri"]["vertices"], 3);
    assert_eq!(r["bodies"], json!([true, true, true, false]));
    assert_eq!(r["lens"], 45);
    assert_eq!(r["energy"], 30);
}

#[test]
fn cold_mug_replay() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let v = ok(cli(dir)
        .args(["--native-strict", "script.run", "--root"])
        .arg(dir)
        .args([
            "--code",
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../crates/ba-native-script/examples/mug.js")).expect("mug.js removed with ba-native-script in PR #522"),
        ])
        .output()
        .unwrap());
    let mesh = &v["result"]["finalInspect"];
    assert_eq!(mesh["watertight"], true);
    assert_eq!(mesh["connected_components"], 1);
    assert_eq!(mesh["genus"], 1);
    assert!(
        std::fs::read(dir.join("mug.glb"))
            .unwrap()
            .starts_with(b"glTF")
    );
    assert!(std::fs::metadata(dir.join("mug.blend")).unwrap().len() > 1000);
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN pointing at an installed dev-76 ba-daemon"]
fn live_daemon_serves_what_the_process_cannot() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let run = |args: &[&str]| {
        cli(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .args(args)
            .output()
            .unwrap()
    };
    let before = status(dir);
    let fallback = run(&[
        "--native",
        "script.run",
        "--code",
        "return bpy.app.version;",
    ]);
    let stop = run(&["daemon", "stop"]);
    assert!(
        stop.status.success(),
        "{}",
        String::from_utf8_lossy(&stop.stderr)
    );
    assert_eq!(ok(fallback)["result"], json!([5, 3, 0]));
    assert_eq!(status(dir), before);
}

#[test]
fn join_preserves_pivot_and_reflected_volume() {
    let tmp = tempfile::tempdir().unwrap();
    let source = r#"
        ba.mesh.cube({location:[5,0,0]});
        const a=C.object;
        ba.mesh.cube({location:[9,0,0],scale:[-1,1,1]});
        bpy.ops.object.join({},{active_object:a,selected_objects:[a,C.object]});
        const pivot=Array.from(a.location);
        a.location=[10,0,0];
        return {pivot,report:ba.mesh.inspect({object:a.name})};
    "#;
    let out = ok(cli(tmp.path())
        .args(["--native-strict", "script.run", "--code", source])
        .output()
        .unwrap());
    assert_eq!(out["result"]["pivot"], json!([5, 0, 0]));
    let mesh = &out["result"]["report"];
    assert_eq!(mesh["bbox"]["min"], json!([9, -1, -1]));
    assert_eq!(mesh["bbox"]["max"], json!([15, 1, 1]));
    assert_eq!(mesh["signed_volume"], 16);
    assert_eq!(mesh["watertight"], true);
}

#[test]
fn explicit_entry_does_not_extend_script_root() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let root = dir.join("outputs");
    std::fs::create_dir(&root).unwrap();
    let source = dir.join("entry.js");
    std::fs::write(&source, "ba.mesh.cube();ba.export.glb({path:params.dest});").unwrap();
    let run = |path: &Path, dest: &Path| {
        cli(dir)
            .args(["--native-strict", "script.run", "--root"])
            .arg(&root)
            .arg("--path")
            .arg(path)
            .arg("--params")
            .arg(json!({"dest":dest}).to_string())
            .output()
            .unwrap()
    };
    // ba-spec allows absolute entry files outside root; all writes remain rooted.
    ok(run(&source, Path::new("inside.glb")));
    assert!(root.join("inside.glb").is_file());
    let before = status(dir);
    let outside = dir.join("outside.glb");
    assert!(!run(&source, &outside).status.success());
    assert!(!outside.exists());
    assert!(
        !run(Path::new("../entry.js"), Path::new("bad.glb"))
            .status
            .success()
    );
    assert!(!root.join("bad.glb").exists());
    assert_eq!(status(dir), before);
}

#[test]
fn overlaps_and_clearance_measure_triangles_in_process() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let run = |command: &str, params: Value| {
        cli(dir)
            .args(["--native-strict", command, "--json", &params.to_string()])
            .output()
            .unwrap()
    };
    // The result of a command, which must have the shape its spec declares.
    let call = |command: &str, params: Value| {
        let result = ok(run(command, params));
        let spec = ba_spec::SpecRegistry::find_command(command).unwrap();
        let errors = ba_spec::validate_params(&result, &spec.result_schema);
        assert!(errors.is_empty(), "{command}: {errors:?} in {result}");
        result
    };
    ok(run(
        "script.run",
        json!({"code": r#"
            ba.mesh.cube({name:"Base"});
            ba.mesh.cube({name:"Near",location:[2.001,0,0]});
            ba.mesh.cube({name:"Inner",size:0.5,location:[0.25,0,0]});
            ba.mesh.cube({name:"Crossing",location:[0.5,1.5,0.5]});
            ba.mesh.uv_sphere({name:"Ball",radius:1,location:[0,0,5]});
            ba.mesh.cube({name:"Corner",size:0.2,location:[0.8,0.8,5.8]});
        "#}),
    ));
    let before = status(dir);

    // A millimetre between two faces.
    let near = call("spatial.clearance", json!({"a":"Base","b":"Near"}));
    assert_eq!(near["state"], "NEAR_GAP");
    assert!((near["gap_mm"].as_f64().unwrap() - 1.).abs() < 0.001, "{near}");
    assert_eq!(near["gap_mm"], near["signed_distance_mm"]);
    assert_eq!(near["closest_a"][0], 1.0);
    assert!((near["closest_b"][0].as_f64().unwrap() - 1.001).abs() < 1e-6);

    // A cube in the corner of a ball's bounding box is clear of the ball itself.
    let pair = json!({"objects":["Ball","Corner"]});
    let boxes = call("scene.overlaps", pair.clone());
    assert_eq!(boxes["mode"], "aabb");
    assert_eq!(boxes["overlap_count"], 1);
    let mut exact = pair;
    exact["exact"] = json!(true);
    exact["gap"] = json!(true);
    let surfaces = call("scene.overlaps", exact);
    assert_eq!(surfaces["mode"], "exact");
    assert_eq!(surfaces["aabb_candidates"], 1);
    assert_eq!(surfaces["overlap_count"], 0);
    assert_eq!(surfaces["pairs"], json!([]));
    assert_eq!(surfaces["gaps"], json!([{"a":"Ball","b":"Corner","distance":0.0}]));
    let clear = call("spatial.clearance", json!({"a":"Corner","b":"Ball"}));
    assert_eq!(clear["state"], "DISJOINT");
    let gap = clear["gap_mm"].as_f64().unwrap();
    assert!((212.0..260.0).contains(&gap), "{clear}");

    // Containment and crossing, each with a depth.
    let all = call("scene.overlaps", json!({"exact":true}));
    assert_eq!(all["objects_checked"], 6);
    // Near and Crossing overlap too; the ball and the cube in its corner do not.
    assert_eq!(all["aabb_candidates"], 4);
    assert_eq!(all["overlap_count"], 3);
    let row = |b: &str| {
        all["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["a"] == "Base" && row["b"] == b)
            .unwrap_or_else(|| panic!("no Base/{b} in {all}"))
    };
    assert_eq!(row("Inner")["contained"], "b_in_a");
    assert_eq!(row("Inner")["intersecting_tris"], 0);
    assert_eq!(row("Crossing")["contained"], Value::Null);
    assert!(row("Crossing")["intersecting_tris"].as_u64().unwrap() > 0);
    assert_eq!(row("Crossing")["intersection"]["min"], json!([-0.5, 0.5, -0.5]));
    assert_eq!(row("Crossing")["intersection"]["max"], json!([1.0, 1.0, 1.0]));
    let batch = call(
        "spatial.clearance",
        json!({"pairs":[["Base","Near"],{"a":"Inner","b":"Base"},["Crossing","Base"]]}),
    );
    assert_eq!(batch["worst_pair"], 1);
    assert_eq!(batch["worst_state"], "INTERSECTING");
    assert_eq!(batch["min_distance_mm"], 0.0);
    assert_eq!(batch["failing_frames"], json!([1]));
    let results = batch["results"].as_array().unwrap();
    assert_eq!(results[0]["state"], "NEAR_GAP");
    assert_eq!(results[1]["signed_distance_mm"], -750.0);
    assert_eq!(results[2]["signed_distance_mm"], -500.0);
    assert!(results.iter().all(|row| row["frame"] == 1));

    // What this host does not measure is named, never answered by halves.
    for (command, params) in [
        ("spatial.clearance", json!({"a":"Base","b":"Near","frame":5})),
        ("scene.overlaps", json!({"include_children":true})),
    ] {
        let refused = run(command, params);
        assert!(!refused.status.success());
        let body: Value = serde_json::from_slice(&refused.stderr).unwrap();
        assert_eq!(body["error"]["code"], "FallbackRequired", "{body}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.ends_with("requires ba-daemon"), "{message}");
    }
    let missing = run("spatial.clearance", json!({"a":"Base","b":"Absent"}));
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("Absent"));
    assert_eq!(status(dir), before);
}