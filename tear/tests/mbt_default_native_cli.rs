//! Real processes, one fresh runtime per case. Never pass engine flags on
//! the default path, and never let a missing worker count as a parity pass.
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

fn ba(dir: &Path) -> Command {
    let mut c = Command::new(ba_exe());
    c.env_remove("BA_NATIVE")
        .env_remove("BA_DAEMON")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_RUNTIME_DIR", dir)
        .env("BAKU_SESSION", "proof")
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
fn run(dir: &Path, args: &[&str]) -> Value {
    ok(ba(dir).args(args).output().unwrap())
}

/// The one store of the session these tests use.
fn store(dir: &Path) -> std::path::PathBuf {
    dir.join("native/session-proof")
}

/// The store's owner record.
fn owner(dir: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(store(dir).join("session.json")).unwrap()).unwrap()
}

/// What the store holds besides its locks.
fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(store(dir))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| !name.ends_with(".lock"))
        .collect();
    names.sort();
    names
}
#[test]
fn zero_flag_lifecycle_and_abort() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let file = dir.join("scene.blend");
    let scene = file.to_str().unwrap();
    run(dir, &["session.reset", "--width", "320", "--height", "240"]);
    run(
        dir,
        &[
            "script",
            "--code",
            r#"ba.mesh.cube({name:"Box",location:[1,2,3]})"#,
        ],
    );
    let before = run(dir, &["status"]);
    assert_eq!(before["entities"], 1);
    assert_eq!(before["engine"], "ba-core");
    assert_eq!(before["libbaku_loaded"], false);
    assert_eq!(before["subscribers"], 0);
    assert!(before["cycles_worker"]["available"].is_boolean());
    assert!(before["cycles_worker"]["mode"].is_string());
    for flags in [&["--native-strict"][..], &["--no-start"]] {
        let out = ba(dir)
            .args(flags)
            .args([
                "script",
                "--code",
                "ba.mesh.cube(); return C.view_layer.name;",
            ])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(
            run(dir, &["status"]),
            before,
            "a failed import or move to ba-daemon must not commit"
        );
        // A daemon that could not start leaves no owner and no copy of the document.
        assert_eq!(owner(dir)["owner"], "ba-core");
        assert_eq!(files(dir), ["scene.bin", "session.json", "settings.json"]);
    }
    run(dir, &["session.save", "--path", scene]);
    run(dir, &["session.reset"]);
    assert_eq!(run(dir, &["status"])["entities"], 0);
    run(dir, &["session.open", "--path", scene]);
    let after = run(dir, &["status"]);
    assert_eq!(after["root"], before["root"]);
    assert!(after["revision"].as_u64().unwrap() > before["revision"].as_u64().unwrap());
    assert_eq!(
        run(dir, &["mesh.inspect", "--object", "Box"])["bbox"]["min"],
        json!([0., 1., 2.])
    );
    assert_eq!(run(dir, &["session.shutdown"])["bye"], true);
    assert_eq!(run(dir, &["status"])["entities"], 0);

    // Studio Moon CSG through plain `ba` (no --native/--session/--runtime-dir flags),
    // followed by the portable top-level gates. No worker, daemon or oracle is needed.
    let moon_script = json!({"code": oracle_parity::STUDIO}).to_string();
    let built = run(dir, &["script", "--json", moon_script.as_str()]);
    assert_eq!(built["result"]["watertight"], true, "{built}");
    let before_moon = run(dir, &["status"]);
    assert_eq!(before_moon["engine"], "ba-core");
    assert_eq!(before_moon["libbaku_loaded"], false);
    assert_eq!(before_moon["subscribers"], 0);
    assert!(before_moon["revision"].as_u64().unwrap() >= 1);
    assert!(before_moon["entities"].as_u64().unwrap() >= 3);
    assert!(before_moon["cycles_worker"]["available"].is_boolean());
    assert!(before_moon["cycles_worker"]["mode"].is_string());
    let moon_blend = dir.join("moon.blend");
    let moon_glb = dir.join("moon.glb");
    let moon_blend_s = moon_blend.to_string_lossy().into_owned();
    let moon_glb_s = moon_glb.to_string_lossy().into_owned();
    run(dir, &["session.save", "--path", moon_blend_s.as_str()]);
    assert!(std::fs::read(&moon_blend).unwrap().starts_with(b"BLENDER"));
    let inspected = run(dir, &["mesh.inspect", "--object", "Moon"]);
    assert_eq!(inspected["object"], "Moon");
    assert_eq!(inspected["watertight"], true);
    run(dir, &["export.glb", "--path", moon_glb_s.as_str()]);
    assert!(std::fs::read(&moon_glb).unwrap().starts_with(b"glTF"));
    let lint = run(dir, &["lint"]);
    assert_eq!(lint["ok"], true, "{lint}");
    assert_eq!(lint["errors"], 0, "{lint}");
    let after_moon = run(dir, &["status"]);
    for key in ["root", "revision", "entities", "engine", "libbaku_loaded"] {
        assert_eq!(after_moon[key], before_moon[key]);
    }
    assert_eq!(after_moon["dirty"], false);
    assert_eq!(after_moon["filepath"], moon_blend_s);
    assert_eq!(run(dir, &["session.shutdown"])["bye"], true);
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN"]
fn move_to_daemon_keeps_transforms_and_active_object() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let call = |args: &[&str]| {
        ok(ba(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_GPU", "0")
            .args(args)
            .output()
            .unwrap())
    };
    call(&[
        "script",
        "--code",
        r#"ba.mesh.cube({name:"One",location:[4,5,-3],scale:[3,4,5]});ba.mesh.cube({name:"Two",location:[8,0,1]});"#,
    ]);
    assert_eq!(call(&["status"])["engine"], "ba-core");
    assert_eq!(owner(dir)["owner"], "ba-core");
    let data = call(&[
        "script",
        "--code",
        r#"void C.view_layer.name; return {active:C.view_layer.objects.active.name,objects:Array.from(D.objects,o=>[o.name,Array.from(o.location),Array.from(o.scale)])};"#,
    ]);
    // One store, one owner: the daemon serves the store's own document and nothing of
    // the in-process one is left beside it.
    let record = owner(dir);
    assert_eq!(record["owner"], "ba-daemon");
    assert_eq!(record["document"], json!(store(dir).join("document.blend")));
    assert_eq!(files(dir), ["document.blend", "session.json"]);
    let status = call(&["status"]);
    let info = call(&["session.info"]);
    let sticky = call(&["script", "--code", "return D.objects.get('Two').name;"]);
    call(&["session.shutdown"]);
    assert_eq!(files(dir), [] as [&str; 0]);
    assert_eq!(
        data["result"],
        json!({"active":"Two","objects":[["One",[4,5,-3],[3,4,5]],["Two",[8,0,1],[1,1,1]]]})
    );
    assert_eq!(status["engine"], "ba-daemon");
    // The daemon's own build record says whether it loaded an engine library. A daemon on
    // the native engine reports none; BA_NATIVE_DAEMON=1 insists on that.
    let build = &info["build"];
    let loaded = build["lib"] != "" || !build["lib_patch"].is_null();
    assert_eq!(status["libbaku_loaded"], loaded, "{build}");
    assert_eq!(info["libbaku_loaded"], loaded, "{build}");
    if std::env::var_os("BA_NATIVE_DAEMON").is_some_and(|v| v == "1") {
        assert_eq!(status["libbaku_loaded"], false, "{build}");
    }
    assert_eq!(status["entities"], 2);
    let reason = status["fallback_reason"].as_str().unwrap();
    assert!(reason.contains("bpy.context.view_layer"), "{reason}");
    assert!(reason.ends_with("requires ba-daemon"), "{reason}");
    assert_eq!(sticky["result"], "Two");
    assert!(sticky.get("engine").is_none());
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN"]
fn interrupted_move_never_replays_the_in_process_document() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let call = |args: &[&str]| {
        ok(ba(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_GPU", "0")
            .args(args)
            .output()
            .unwrap())
    };
    call(&["script", "--code", r#"ba.mesh.cube({name:"Old"});"#]);
    let stale = std::fs::read(store(dir).join("scene.bin")).unwrap();
    call(&["--daemon", "session.ping"]);
    // A CLI killed right after the owner record was written leaves the old document.
    std::fs::write(store(dir).join("scene.bin"), &stale).unwrap();
    call(&[
        "script",
        "--code",
        "D.objects.remove(D.objects.get('Old'),{do_unlink:true});",
    ]);
    assert_eq!(files(dir), ["document.blend", "session.json"]);
    let status = call(&["status"]);
    assert_eq!(status["engine"], "ba-daemon");
    assert_eq!(status["entities"], 0);
    // The same leftover with the daemon gone: the session is over, not rolled back.
    std::fs::write(store(dir).join("scene.bin"), &stale).unwrap();
    call(&["daemon", "stop"]);
    assert_eq!(files(dir), [] as [&str; 0]);
    let after = call(&["status"]);
    assert_eq!(after["engine"], "ba-core");
    assert_eq!(after["entities"], 0);
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN"]
fn saved_project_is_served_in_place_and_an_edited_one_is_never_overwritten() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let call = |args: &[&str]| {
        ok(ba(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_GPU", "0")
            .args(args)
            .output()
            .unwrap())
    };
    let project = dir.join("project.blend");
    let path = project.to_str().unwrap();
    call(&["script", "--code", r#"ba.mesh.cube({name:"Saved"});"#]);
    call(&["session.save", "--path", path]);
    let saved = std::fs::read(&project).unwrap();
    call(&["--daemon", "session.ping"]);
    // A clean save is the document: no copy of it enters the store.
    assert_eq!(owner(dir)["document"], json!(project));
    assert_eq!(files(dir), ["session.json"]);
    assert_eq!(call(&["status"])["filepath"], path);
    call(&["session.shutdown"]);
    assert_eq!(std::fs::read(&project).unwrap(), saved);

    call(&["session.open", "--path", path]);
    call(&["script", "--code", r#"ba.mesh.cube({name:"Unsaved"});"#]);
    call(&["--daemon", "session.ping"]);
    let checkpoint = store(dir).join("document.blend");
    assert_eq!(owner(dir)["document"], json!(checkpoint));
    let status = call(&["status"]);
    assert_eq!(status["entities"], 2);
    assert_eq!(status["filepath"], checkpoint.to_str().unwrap());
    call(&["session.shutdown"]);
    assert_eq!(std::fs::read(&project).unwrap(), saved);
    assert_eq!(files(dir), [] as [&str; 0]);
}
#[test]
#[ignore = "requires BA_CYCLES_WORKER"]
fn zero_texels_preserve_original_output() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("light.png");
    std::fs::write(&path, b"original").unwrap();
    run(
        tmp.path(),
        &[
            "script",
            "--code",
            r#"ba.mesh.from_buffers({name:"Tiny",positions:[[0,0,0],[1,0,0],[0,1,0]]});"#,
        ],
    );
    let out = ba(tmp.path())
        .args([
            "bake",
            "--object",
            "Tiny",
            "--resolution",
            "64",
            "--uv",
            "[[0,0],[0,0.0001],[0.0001,0]]",
            "--path",
        ])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("0 texels"));
    assert_eq!(std::fs::read(path).unwrap(), b"original");
}

#[test]
#[ignore = "requires BA_CYCLES_WORKER"]
fn zero_flag_bake_missing_uv_unwraps_simple_atlas() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let script = json!({"code": oracle_parity::STUDIO}).to_string();
    assert_eq!(
        run(dir, &["script", "--json", script.as_str()])["result"]["watertight"],
        true
    );
    let path = dir.join("bake.png");
    let path_s = path.to_string_lossy().into_owned();
    let missing = ba(dir)
        .args([
            "bake",
            "--object",
            "Moon",
            "--path",
            path_s.as_str(),
            "--type",
            "COMBINED",
            "--resolution",
            "64",
            "--samples",
            "4",
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    assert!(!path.exists(), "a rejected bake must not leave an output");
    let out = ba(dir)
        .args([
            "bake",
            "--object",
            "Moon",
            "--path",
            path_s.as_str(),
            "--type",
            "COMBINED",
            "--resolution",
            "64",
            "--samples",
            "4",
            "--unwrap",
            "true",
        ])
        .output()
        .unwrap();
    let baked = ok(out);
    assert_eq!(baked["object"], "Moon", "{baked}");
    assert_eq!(baked["type"], "COMBINED", "{baked}");
    assert_eq!(baked["resolution"], 64, "{baked}");
    assert_eq!(baked["width"], 64, "{baked}");
    assert_eq!(baked["height"], 64, "{baked}");
    assert_eq!(baked["samples"], 4, "{baked}");
    assert_eq!(baked["uv"], "generated", "{baked}");
    assert!(baked["texels"].as_u64().unwrap() > 0, "{baked}");
    assert_eq!(
        baked["bytes"].as_u64().unwrap(),
        std::fs::metadata(&path).unwrap().len()
    );
    let image = image::open(&path).unwrap();
    assert_eq!((image.width(), image.height()), (64, 64));
    assert_eq!(image.color(), image::ColorType::Rgba16);
    let status = run(dir, &["status"]);
    assert_eq!(status["engine"], "ba-core");
    assert_eq!(status["libbaku_loaded"], false);
    assert_eq!(status["cycles_worker"]["available"], true);
    assert_eq!(status["cycles_worker"]["mode"], "serve");
    assert_eq!(run(dir, &["session.shutdown"])["bye"], true);
}
// Independent reference: launch the installed dev-77 in a disjoint runtime,
// load the exact SDNA written by this CLI, configure deterministic CPU Cycles
// and ask that release for the frame and Combined lightmap.
mod oracle_parity {
    use serde_json::{Value, json};
    use std::{path::Path, process::Command};

    pub(super) const STUDIO: &str = r#"ba.session.reset();
ba.material.create({name:"Rock",base_color:[0.65,0.6,0.55,1],roughness:0.5});
ba.mesh.boolean({operation:"difference", name:"Moon",base:{type:"sphere",radius:1,center:[0,0,0],segments:20,rings:10},cutters:[{type:"sphere",radius:0.38,center:[0.22,0.2,1],segments:12,rings:6}]});
ba.object.transform({object:"Moon",material:"Rock"});
ba.light.add({type:"POINT",energy:1000,size:0.1,location:[4,1,6]});
ba.camera.add({location:[0,0,6],lens:50});
const until=Date.now()+(params.hold_ms||0);
while(Date.now()<until){}
return ba.mesh.inspect({object:"Moon"});
"#;
    const CONFIG: &str = r#"const sc=C.scene;
sc.render.engine="CYCLES";
sc.render.dither_intensity=0;
sc.render.resolution_percentage=100;
sc.cycles.samples=4;
sc.cycles.seed=0;
sc.cycles.use_adaptive_sampling=false;
sc.cycles.use_denoising=false;
sc.cycles.device="CPU";
sc.view_settings.view_transform="AgX";
sc.view_settings.look="None";
sc.view_settings.exposure=0;
sc.view_settings.gamma=1;
sc.display_settings.display_device="sRGB";
return [sc.cycles.samples,sc.camera.name];
"#;
    const ATLAS: &str = r#"C.scene.cycles.samples=16;
const object=D.objects.get(params.object);
const me=object.data;
const uv=me.uv_layers.new({name:"UVMap"});
const data=me.uv_layers.active.data;
const n=Math.ceil(Math.sqrt(data.length/3));
for(let i=0;i<data.length/3;i++){
  const x=i%n, y=Math.floor(i/n);
  data[3*i].uv=[x/n,y/n];
  data[3*i+1].uv=[(x+1)/n,y/n];
  data[3*i+2].uv=[(x+.5)/n,(y+1)/n];
}
const img=D.images.new("Reference",params.size,params.size,{alpha:true,float_buffer:true});
const nt=me.materials[0].node_tree, tex=nt.nodes.new("ShaderNodeTexImage");
tex.image=img;
for (const node of Array.from(nt.nodes)) node.select=false;
tex.select=true;nt.nodes.active=tex;
const bake=C.scene.render.bake;
bake.margin=0;bake.use_clear=true;bake.target="IMAGE_TEXTURES";bake.use_selected_to_active=false;
object.select_set(true); C.view_layer.objects.active=object;
const status=await bpy.ops.object.bake({type:"COMBINED",margin:0,use_clear:true,uv_layer:"UVMap"},{active_object:object.name,selected_objects:[object.name]});
if(!String(status).includes("FINISHED"))throw new Error("bake failed");
return await ba.image.save({image:img.name,path:params.path,raw:true,bit_depth:16});
"#;

    fn psnr(reference: &Path, candidate: &Path) -> f64 {
        let a = image::open(reference).unwrap().to_rgb32f();
        let b = image::open(candidate).unwrap().to_rgb32f();
        assert_eq!(a.dimensions(), (128, 128));
        assert_eq!(a.dimensions(), b.dimensions());
        let pixels = a.as_raw();
        assert!(
            pixels.iter().any(|v| (*v - pixels[0]).abs() > 0.1),
            "constant oracle"
        );
        let mse = pixels
            .iter()
            .zip(b.as_raw())
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
            .sum::<f64>()
            / pixels.len() as f64;
        -10. * mse.log10()
    }

    #[test]
    #[ignore = "real BA_CYCLES_WORKER and BA_DEV77_CLI packages"]
    fn moon_frame_and_uv_lightmap_match_dev77() {
        let tmp = tempfile::tempdir().unwrap();
        let path = |name: &str| tmp.path().join(name);
        let oracle = std::env::var_os("BA_DEV77_CLI").expect("set BA_DEV77_CLI");
        let version = Command::new(&oracle).arg("version").output().unwrap();
        assert!(String::from_utf8_lossy(&version.stdout).contains("dev-77 "));
        let binary = crate::ba_exe().into_os_string();
        let run = |oracle_side: bool, cmd: &str, params: Value| -> Value {
            let mut c = Command::new(if oracle_side { &oracle } else { &binary });
            c.env_remove("BA_NATIVE")
                .env_remove("BA_DAEMON")
                .env_remove("BAKU_EXTENSIONS_PROJECT")
                .env(
                    "BAKU_RUNTIME_DIR",
                    path(if oracle_side { "oracle" } else { "candidate" }),
                )
                .env("BAKU_SESSION", "moon")
                .env("BAKU_GPU", "0");
            if oracle_side {
                c.env_remove("BAKU_DAEMON_BIN");
            } else {
                c.env("BAKU_DAEMON_BIN", path("no-daemon"));
            }
            c.arg(cmd);
            if cmd != "status" {
                c.args(["--json", &params.to_string()]);
            }
            let out = c.output().unwrap();
            assert!(
                out.status.success(),
                "{cmd}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice(&out.stdout).unwrap()
        };
        let cli = |cmd: &str, p: Value| run(false, cmd, p);
        let dev = |cmd: &str, p: Value| run(true, cmd, p);
        let scene = path("moon.blend");
        assert_eq!(
            cli("script", json!({"code":STUDIO}))["result"]["watertight"],
            true
        );
        cli("session.save", json!({"path":scene}));
        cli("export.glb", json!({"path":path("moon.glb")}));
        assert!(
            std::fs::read(path("moon.glb"))
                .unwrap()
                .starts_with(b"glTF")
        );
        assert_eq!(cli("lint", json!({}))["errors"], 0);
        let frame = json!({"width":128,"height":128,"device":"CPU","samples":4,"engine":"CYCLES","path":path("frame.png")});
        cli("render.frame", frame.clone());
        let bake = cli(
            "bake",
            json!({"resolution":128,"type":"COMBINED","device":"CPU","samples":16,"unwrap":true,"object":"Moon","path":path("light.png")}),
        );
        assert!(bake["texels"].as_u64().unwrap() > 0);
        assert_eq!(
            image::open(path("light.png")).unwrap().color(),
            image::ColorType::Rgba16
        );
        let status = cli("status", json!({}));
        assert_eq!(status["engine"], "ba-core");
        assert_eq!(status["libbaku_loaded"], false);
        cli("session.shutdown", json!({}));
        dev("session.open", json!({"path":scene}));
        dev("script", json!({"code":CONFIG}));
        let mut reference = frame;
        reference["path"] = json!(path("reference.png"));
        dev("render.frame", reference);
        dev(
            "script",
            json!({"code":ATLAS,"params":{"object":"Moon","size":128,"path":path("reference-uv.png")}}),
        );
        dev("session.shutdown", json!({}));
        let frame_db = psnr(&path("reference.png"), &path("frame.png"));
        let light_db = psnr(&path("reference-uv.png"), &path("light.png"));
        eprintln!("dev-77 CPU, RGB: frame {frame_db:.4} dB, Combined UV {light_db:.4} dB");
        assert!(frame_db >= 60. && light_db >= 60.);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires BA_CYCLES_WORKER and permission to inspect same-user process maps"]
fn no_engine_library_in_session_process_tree() {
    use std::time::{Duration, Instant};
    fn child(pid: u32, name: &str) -> u32 {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let out = Command::new("pgrep")
                .arg("-f")
                .arg("-P")
                .arg(pid.to_string())
                .arg(name)
                .output()
                .unwrap();
            if out.status.success() {
                return String::from_utf8(out.stdout)
                    .unwrap()
                    .lines()
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
            }
            assert!(Instant::now() < deadline, "missing child of {pid}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    fn trace(pid: u32) {
        #[cfg(target_os = "macos")]
        let maps = {
            let out = Command::new("vmmap")
                .arg("-w")
                .arg(pid.to_string())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "vmmap {pid}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        #[cfg(target_os = "linux")]
        let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
        assert!(
            maps.len() > 1024 && !maps.to_lowercase().contains("libbaku"),
            "unexpected loader map for {pid}"
        );
        eprintln!("pid={pid}: {} bytes of mappings, no libbaku", maps.len());
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let build = json!({"code": oracle_parity::STUDIO, "params": {"hold_ms": 1200}}).to_string();
    let job = ba(dir)
        .args(["script", "--json", build.as_str()])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Sample after exec/dyld, while the script is holding its draft.
    std::thread::sleep(Duration::from_millis(100));
    trace(job.id());
    let out = job.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "studio build: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    for (cmd, args, depth) in [
        (
            "render.frame",
            &[
                "--width",
                "512",
                "--height",
                "512",
                "--samples",
                "128",
                "--device",
                "CPU",
            ][..],
            2,
        ),
        (
            "bake",
            &[
                "--object",
                "Moon",
                "--resolution",
                "512",
                "--samples",
                "64",
                "--unwrap",
                "true",
            ][..],
            1,
        ),
    ] {
        let mut job = ba(dir)
            .arg(cmd)
            .args(args)
            .arg("--path")
            .arg(dir.join(format!("{cmd}.png")))
            .spawn()
            .unwrap();
        let mut pids = vec![job.id()];
        for i in 0..depth {
            pids.push(child(
                *pids.last().unwrap(),
                if i + 1 == depth {
                    "ba-cycles-worker"
                } else {
                    "__cycles_serve"
                },
            ));
        }
        for pid in pids.into_iter().rev() {
            trace(pid);
        }
        assert!(job.wait().unwrap().success());
        let status = run(dir, &["status"]);
        assert_eq!(status["engine"], "ba-core");
        assert_eq!(status["libbaku_loaded"], false);
    }
    run(dir, &["session.shutdown"]);
}

#[test]
#[ignore = "requires BA_CYCLES_WORKER"]
fn warm_worker_revisits_a_scene_without_stale_pixels() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    run(dir, &["script", "--code", oracle_parity::STUDIO]);
    let render = |x: i32| {
        run(
            dir,
            &[
                "script",
                "--code",
                &format!("D.objects.get('Moon').location.x={x};"),
            ],
        );
        let file = dir.join("frame.png");
        run(
            dir,
            &[
                "render.frame",
                "--width",
                "64",
                "--height",
                "64",
                "--device",
                "CPU",
                "--samples",
                "1",
                "--path",
                file.to_str().unwrap(),
            ],
        );
        std::fs::read(file).unwrap()
    };
    let first = render(0);
    assert_ne!(render(1), first);
    assert_eq!(render(0), first);
    let result = run(
        dir,
        &[
            "render.sequence",
            "--width",
            "64",
            "--height",
            "64",
            "--device",
            "CPU",
            "--samples",
            "1",
            "--out_dir",
            dir.to_str().unwrap(),
            "--frame_start",
            "2",
            "--frame_end",
            "4",
            "--frame_step",
            "2",
        ],
    );
    assert_eq!(result["frames_rendered"], 2);
    for name in ["frame_0002.png", "frame_0004.png"] {
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), first);
    }
    run(dir, &["session.shutdown"]);
}

#[test]
fn named_native_lifecycle_is_visible_and_exclusive() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let result = run(dir, &["script", "--code", "6*7;"]);
    assert_eq!(result["result"], 42);
    assert_eq!(run(dir, &["session.list"])["sessions"], json!(["proof"]));
    assert_eq!(run(dir, &["session.shutdown"])["bye"], true);
    run(dir, &["script", "--code", "ba.mesh.cube();"]);
    let before = run(dir, &["status"]);
    let missing = ba(dir)
        .args(["session.open", "--path"])
        .arg(dir.join("absent.blend"))
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(3));
    assert_eq!(run(dir, &["status"])["root"], before["root"]);
    assert!(
        !ba(dir)
            .args(["daemon", "start"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(run(dir, &["session.shutdown", "--all"])["stopped_count"], 1);
    assert_eq!(run(dir, &["session.list"])["sessions"], json!([]));
}

#[test]
fn lint_gap_is_measured_before_truncating_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    run(
        dir,
        &[
            "script",
            "--code",
            "ba.mesh.cube(); ba.mesh.cube({location:[2.001,0,0]});",
        ],
    );
    let report = run(dir, &["lint"]);
    assert_eq!(report["findings"][0]["kind"], "near_gap");
    assert!((report["findings"][0]["gap_mm"].as_f64().unwrap() - 1.).abs() < 0.001);
    let rejected = ba(dir)
        .args(["lint", "--fail-on", "warning", "--top", "0"])
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(6));
    let report: Value = serde_json::from_slice(&rejected.stdout).unwrap();
    assert_eq!(report["warnings"], 1);
    assert_eq!(report["findings"], json!([]));
    assert_eq!(run(dir, &["lint", "--near-gap-mm", "0"])["warnings"], 0);
}

#[test]
fn scripted_document_effects_are_checked_before_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    run(dir, &["session.reset", "--width", "320", "--height", "240"]);
    let script = |source: &str| {
        ba(dir)
            .args(["--native-strict", "script", "--root"])
            .arg(dir)
            .args(["--code", source])
            .output()
            .unwrap()
    };
    ok(script(
        "ba.mesh.cube({name:'Box'});ba.session.save({path:'s.blend'});",
    ));
    let status = run(dir, &["status"]);
    assert_eq!(status["dirty"], false);
    assert!(status["filepath"].as_str().unwrap().ends_with("s.blend"));
    let path = dir.join("s.blend");
    run(dir, &["session.open", "--path", path.to_str().unwrap()]);
    assert_eq!(run(dir, &["status"])["entities"], 1);
    ok(script("ba.session.reset();"));
    let empty = run(dir, &["status"]);
    assert_eq!(empty["filepath"], "");
    assert_eq!(empty["entities"], 0);
    let shot = dir.join("shots/s01/main.blend");
    std::fs::create_dir_all(shot.parent().unwrap()).unwrap();
    std::fs::write(dir.join("project.json"), r#"{"schema":"baku.project/1"}"#).unwrap();
    std::fs::write(&shot, b"other editor").unwrap();
    let rejected = script(
        "ba.mesh.cube(); ba.export.glb({path:'early.glb'});const save=ba['session']['save'];save({path:'shots/s01/main.blend'});",
    );
    assert!(!rejected.status.success());
    let body: Value = serde_json::from_slice(&rejected.stderr).unwrap();
    assert_eq!(body["error"]["code"], "FallbackRequired", "{body}");
    assert_eq!(std::fs::read(shot).unwrap(), b"other editor");
    assert!(!dir.join("early.glb").exists());
    for args in [
        &[
            "session.save",
            "--path",
            path.to_str().unwrap(),
            "--background",
            "true",
        ][..],
        &["session.reset", "--background", "true"],
        &["session.shutdown", "--job_name", "a"],
    ] {
        let out = ba(dir).arg("--native-strict").args(args).output().unwrap();
        let body: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(body["error"]["code"], "FallbackRequired", "{body}");
    }
    assert_eq!(run(dir, &["status"])["root"], empty["root"]);
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN"]
fn daemon_generation_owns_checkpoint_and_reason() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let call = |args: &[&str]| {
        ok(ba(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_GPU", "0")
            .args(args)
            .output()
            .unwrap())
    };
    call(&["session.reset"]);
    call(&["--daemon", "session.ping"]);
    call(&["session.ping"]);
    let status = call(&["status"]);
    let path = Path::new(status["filepath"].as_str().unwrap());
    assert_eq!(path, store(dir).join("document.blend"));
    assert!(path.is_file());
    assert_eq!(status["fallback_reason"], owner(dir)["reason"]);
    assert_eq!(
        status["fallback_reason"],
        "session.ping: ba-daemon explicitly selected"
    );
    call(&["daemon", "stop"]);
    assert!(!path.exists());
    assert_eq!(files(dir), [] as [&str; 0]);
    call(&["daemon", "start"]);
    let next = call(&["status"]);
    call(&["session.shutdown"]);
    assert_eq!(next["engine"], "ba-daemon");
    assert!(next.get("fallback_reason").is_none());
}
#[test]
fn dot_notation_image_commands_are_measured_in_the_cli() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for (name, value) in [("01.png", 40), ("02.png", 70)] {
        image::RgbImage::from_pixel(2, 3, image::Rgb([value; 3]))
            .save(dir.join(name))
            .unwrap();
    }
    // No daemon exists and none may be started: a daemon route would fail here.
    let cli = |args: &[&str]| {
        let out = ba(dir)
            .arg("--no-start")
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stderr.is_empty(), "{args:?} printed a hint");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    assert_eq!(
        cli(&["image.stats", "--path", "01.png"]),
        cli(&["image", "stats", "01.png"])
    );
    assert_eq!(
        cli(&["image.diff", "--a", "01.png", "--b", "02.png"]),
        cli(&["image", "diff", "01.png", "02.png"])
    );
    let series = cli(&["image.diff", "--sequence", "*.png"]);
    assert_eq!(series["results"][0]["a"], "01.png");
    assert_eq!(series["results"][0]["b"], "02.png");
    let absolute = dir.join("01.png");
    let batch = cli(&[
        "image.stats",
        "--json",
        &json!({"paths":["./02.png",absolute,"*.png"]}).to_string(),
    ]);
    let names: Vec<&Value> = batch["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| &row["path"])
        .collect();
    assert_eq!(json!(names), json!(["./02.png", absolute, "01.png", "02.png"]));
    let missing = ba(dir)
        .args(["image.stats", "--path", "absent.png"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(!missing.status.success());
    let body: Value = serde_json::from_slice(&missing.stderr).unwrap();
    assert_eq!(body["error"]["code"], "VALIDATION_ERROR", "{body}");
    assert!(!dir.join("native").exists(), "no session was touched");
}
#[cfg(unix)]
#[test]
fn installed_package_worker_is_found_beside_the_bin_directory() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().canonicalize().unwrap();
    let bin = dir.join("pkg/bin");
    let cycles = dir.join("pkg/lib/cycles");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&cycles).unwrap();
    let built = ba_exe();
    let cli = bin.join("ba");
    if std::fs::hard_link(&built, &cli).is_err() {
        let staged = bin.join(".ba.tmp");
        std::fs::copy(&built, &staged).unwrap();
        std::fs::rename(&staged, &cli).unwrap();
    }
    if let Some(src_lib) = built.parent().and_then(Path::parent).map(|p| p.join("lib")) {
        let pkg_lib = dir.join("pkg/lib");
        for name in ["libba_ffi.so", "libba_ffi.dylib"] {
            let src = src_lib.join(name);
            if src.is_file() {
                let dst = pkg_lib.join(name);
                if std::fs::hard_link(&src, &dst).is_err() {
                    std::fs::copy(&src, &dst).unwrap();
                }
            }
        }
    }
    let worker = cycles.join("ba-cycles-worker");
    let worker_tmp = cycles.join(".worker.tmp");
    std::fs::write(
        &worker_tmp,
        "#!/bin/sh\necho 'ba-cycles-worker 0.0.0'\necho 'features=aovs,bake,serve'\n",
    )
    .unwrap();
    std::fs::set_permissions(&worker_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::rename(&worker_tmp, &worker).unwrap();
    let out = loop {
        match Command::new(&cli)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &dir)
            .env("BAKU_RUNTIME_DIR", dir.join("rt"))
            .env("BAKU_STATE_DIR", dir.join("state"))
            .env("BAKU_SESSION", "proof")
            .env("BAKU_DAEMON_BIN", dir.join("no-daemon"))
            .arg("status")
            .output()
        {
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            res => break res.unwrap(),
        }
    };
    let status = ok(out);
    assert_eq!(status["cycles_worker"]["available"], true, "{status}");
    assert_eq!(status["cycles_worker"]["path"], json!(worker), "{status}");
}
#[cfg(unix)]
#[test]
fn run_with_physics_enters_the_slot_it_already_holds() {
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, Instant};
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // A lock file this user cannot write keeps no holder record, so who holds the only
    // slot cannot be read back from it.
    let lock = dir.join("slot-1.lock");
    std::fs::write(&lock, b"").unwrap();
    std::fs::set_permissions(&lock, std::fs::Permissions::from_mode(0o444)).unwrap();
    let script = dir.join("drape.js");
    std::fs::write(
        &script,
        r#"const {plane, cloth} = ba.shape;
plane(0.4, 0.4, {segs: 12}).z0(0.24).put("Drape");
cloth("Drape", {preset: "linen", frames: 2});
"#,
    )
    .unwrap();
    let mut child = ba(dir)
        .env("BAKU_CONFIG", dir.join("config.json"))
        .env("BAKU_GPU_SLOT_PREFIX", dir.join("slot"))
        .env("BAKU_GPU_SLOTS", "1")
        .env("BAKU_GPU_MIN_FREE_MIB", "0")
        .env_remove("BA_GPU_SLOT_HELD")
        .arg("run")
        .arg(&script)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            let out = child.wait_with_output().unwrap();
            panic!(
                "ba run waits for the slot it holds: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    // Without a graphics adapter the solve says so; it never queues behind itself.
    assert!(out.status.success() || stderr.contains("wgpu adapter"), "{stderr}");
    assert!(!stderr.contains("gpu_wait"), "{stderr}");
}
/// One request to the session's daemon on its own socket, and the reply.
#[cfg(unix)]
fn daemon_request(dir: &Path, cmd: &str, params: Value) -> Value {
    use std::io::{Read, Write};
    let record: Value =
        serde_json::from_slice(&std::fs::read(dir.join("sessions/proof.json")).unwrap()).unwrap();
    let body = json!({
        "id": "test", "cmd": cmd, "params": params, "token": record["token"],
        "protocol": ba_core::engine_abi::PROTOCOL_VERSION,
    })
    .to_string();
    let mut stream =
        std::os::unix::net::UnixStream::connect(Path::new(record["socket_path"].as_str().unwrap()))
            .unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .unwrap();
    stream
        .write_all(&(body.len() as u32).to_be_bytes())
        .unwrap();
    stream.write_all(body.as_bytes()).unwrap();
    loop {
        let mut len = [0u8; 4];
        stream.read_exact(&mut len).unwrap();
        let mut frame = vec![0u8; u32::from_be_bytes(len) as usize];
        stream.read_exact(&mut frame).unwrap();
        let frame: Value = serde_json::from_slice(&frame).unwrap();
        if frame.get("keepalive").is_none() {
            return frame;
        }
    }
}

#[cfg(not(unix))]
fn daemon_request(_dir: &Path, _cmd: &str, _params: Value) -> Value {
    panic!("Unix socket requests are unsupported on this platform");
}

#[test]
#[ignore = "requires BAKU_DAEMON_BIN"]
fn parked_and_resumed_daemon_keeps_the_store_document() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let daemon = std::env::var_os("BAKU_DAEMON_BIN").expect("set BAKU_DAEMON_BIN");
    let call = |args: &[&str]| {
        ok(ba(dir)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_GPU", "0")
            .args(args)
            .output()
            .unwrap())
    };
    call(&["script", "--code", r#"ba.mesh.cube({name:"Kept"});"#]);
    call(&["--daemon", "session.ping"]);
    let checkpoint = store(dir).join("document.blend");
    let moved = owner(dir);
    assert_eq!(moved["document"], json!(checkpoint));
    // Park the clean session the way an upgrade does; the next command resumes it in a
    // new daemon process.
    call(&["session.save", "--path", checkpoint.to_str().unwrap()]);
    let info = call(&["session.info"]);
    let parked = daemon_request(
        dir,
        "session.park_clean",
        json!({"build":info["build"]["commit"],"target":"next","session":"proof","pid":info["pid"]}),
    );
    assert_eq!(parked["result"]["parked"], true, "{parked}");
    let resumed = call(&["session.info"]);
    assert_ne!(resumed["pid"], info["pid"]);
    // The resumed daemon still serves the store's document: it is the same session.
    let name = call(&["script", "--code", "return D.objects.get('Kept').name;"]);
    assert_eq!(name["result"], "Kept");
    assert!(checkpoint.is_file(), "the served document was deleted");
    let adopted = owner(dir);
    assert_eq!(adopted["owner"], "ba-daemon");
    assert_eq!(adopted["document"], moved["document"]);
    assert_eq!(adopted["reason"], moved["reason"]);
    assert_ne!(adopted["generation"], moved["generation"]);
    let status = call(&["status"]);
    assert_eq!(status["engine"], "ba-daemon");
    assert_eq!(status["filepath"], checkpoint.to_str().unwrap());
    assert_eq!(status["fallback_reason"], moved["reason"]);
    assert_eq!(status["entities"], 1);
    call(&["session.shutdown"]);
    assert_eq!(files(dir), [] as [&str; 0]);
}