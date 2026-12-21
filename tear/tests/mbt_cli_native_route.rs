//! External process model: a successful writer advances one revision. Rejected
//! transactions (even after a save or a caught exception) never publish.
use serde_json::{Value, json};
use std::{
    path::Path,
    process::{Command, Output},
};

fn cli(dir: &Path) -> Command {
    let mut c = Command::new(
        std::env::var_os("BA_NATIVE_CLI")
            .unwrap_or_else(|| option_env!("CARGO_BIN_EXE_ba").unwrap_or("ba").into()),
    );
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
        include_str!("../../crates/ba-native-script/examples/moon.js"),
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
            include_str!("../../crates/ba-native-script/examples/mug.js"),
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
