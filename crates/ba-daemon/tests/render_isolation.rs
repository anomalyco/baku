//! Render isolation: the CPU authoring editor survives its GPU renderer child.
//!
//! One GPU session (gpu_slots = 1, max_gpu_sessions = 1, a private slot prefix) authors on the
//! CPU and renders a real EEVEE frame in its renderer child; session.info and session.ping then
//! name that child, with gpu.authoring_enabled false and the author's own pid. Killing the
//! renderer mid-sequence fails the job, keeps the edit and the author's pid, and the next frame
//! renders in a new child. A second long sequence is cancelled after its first frame: terminal
//! quickly, slot released, author intact, next frame works. Every daemon and artifact is
//! removed, panic included.
//!
//!   cargo test -p ba-daemon --test render_isolation -- --ignored

use ba_supervisor::gpu_slot;
use ba_supervisor::{SessionClient, SessionManager};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod common;
const SESSION: &str = "teartest-render-isolation";
const FRAMES: i32 = 900;
const MARKER: &str = "isolation_edit";

/// The test's runtime, daemons and workers, and rendered frames: removed on drop, after a
/// panic too.
struct Guard {
    root: PathBuf,
    manager: SessionManager,
    pids: Arc<Mutex<Vec<u32>>>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        for record in self.manager.list_records() {
            let _ = self.manager.stop(&record.session_id);
        }
        let pids = self.pids.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for pid in pids {
            wait_for(
                &format!("{pid} exits after SIGKILL"),
                Duration::from_secs(30),
                || !alive(pid),
            );
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn alive(pid: u32) -> bool {
    !common::process_gone(pid)
}

fn wait_for(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !done() {
        assert!(Instant::now() < deadline, "{what} within {timeout:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn remember(pids: &Arc<Mutex<Vec<u32>>>, pid: u32) {
    let mut pids = pids.lock().unwrap_or_else(|e| e.into_inner());
    if !pids.contains(&pid) {
        pids.push(pid);
    }
}

fn manager(root: &Path, prefix: &Path) -> SessionManager {
    let config = root.join("config.json");
    std::fs::write(
        &config,
        json!({ "gpu": true, "gpu_slots": 1, "gpu_min_free_mib": 0, "gpu_slot_prefix": prefix.display().to_string(),
                "max_gpu_sessions": 1, "idle_shutdown_secs": 3600 }).to_string(),
    )
    .unwrap();
    let base = ba_supervisor::ba_protocol::BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs: 3600,
        gpu_slots: 1,
        gpu_slot_prefix: Some(prefix.to_path_buf()),
        max_gpu_sessions: 1,
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(root.join("rt")), base);
    manager.set_daemon_launcher(
        ba_supervisor::DaemonLauncher::new(daemon_bin())
            .env("BAKU_CONFIG", config.as_os_str())
            .env("BAKU_GPU_SLOTS", "1")
            .env("BAKU_GPU_MIN_FREE_MIB", "0")
            .env("BAKU_GPU_SLOT_PREFIX", prefix.as_os_str())
            .env("HOME", root.join("home").as_os_str())
            .env("XDG_CACHE_HOME", root.join("cache").as_os_str()),
    );
    manager.set_init_gpu(true);
    manager
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"))
}

fn scene() -> String {
    format!(
        "const holder = D.objects.new('edit-marker', null); C.scene.collection.objects.link(holder); holder['{MARKER}'] = 'kept'; const cam = D.objects.new('render-isolation-cam', D.cameras.new('render-isolation-cam')); C.scene.collection.objects.link(cam); C.scene.camera = cam; cam.location = [0, -6, 1]; cam.rotation_euler = [1.4, 0, 0]; const sc = C.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = 8; sc.render.resolution_x = 160; sc.render.resolution_y = 90; sc.render.resolution_percentage = 100; sc.frame_start = 1; sc.frame_end = {FRAMES}; true;"
    )
}

/// The author's edit, read back through the author.
fn edits(client: &SessionClient) -> Value {
    let code = format!(
        "const ob = D.objects.get('edit-marker'); return ob === undefined ? null : ob['{MARKER}'];"
    );
    call(client, "script.run", json!({"code": code}))["result"].clone()
}

/// The worker pid session.info and session.ping both report, checked against the author.
fn worker(client: &SessionClient, author: u32) -> u32 {
    let mut reported = None;
    for cmd in ["session.info", "session.ping"] {
        let view = call(client, cmd, json!({}));
        assert_eq!(
            view["pid"].as_u64(),
            Some(u64::from(author)),
            "{cmd} must keep the author's pid: {view}"
        );
        if cmd == "session.info" {
            assert_eq!(
                view["gpu"]["authoring_enabled"], false,
                "{cmd}: the GPU worker does not author: {view}"
            );
        }
        let pid = view["gpu"]["worker_pid"]
            .as_u64()
            .filter(|pid| (1..=u64::from(u32::MAX)).contains(pid))
            .unwrap_or_else(|| panic!("{cmd}: gpu.worker_pid is not an actual pid: {view}"));
        assert_ne!(
            pid as u32, author,
            "{cmd}: the worker is not the author: {view}"
        );
        assert_eq!(
            *reported.get_or_insert(pid),
            pid,
            "{cmd} disagrees on the worker"
        );
    }
    reported.unwrap() as u32
}

/// Waits until the sequence has rendered a frame and is still running.
fn wait_running(client: &SessionClient, job: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let view = call(client, "job.status", json!({"job_id": job}));
        if view["state"] == "running" && view["frames_done"].as_i64().is_some_and(|n| n > 0) {
            return view;
        }
        assert!(
            !matches!(
                view["state"].as_str(),
                Some("succeeded" | "failed" | "cancelled")
            ),
            "ended early: {view}"
        );
        assert!(Instant::now() < deadline, "no progress: {view}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn slot_free(prefix: &Path) -> bool {
    gpu_slot::try_acquire(prefix, 1)
        .unwrap_or_else(|e| panic!("gpu slot state: {e}"))
        .is_some()
}

fn assert_author(manager: &SessionManager, client: &SessionClient, author: u32) {
    assert_eq!(
        manager.liveness(SESSION).unwrap().pid(),
        Some(author),
        "the author must survive"
    );
    assert_eq!(
        call(client, "session.info", json!({}))["pid"].as_u64(),
        Some(u64::from(author))
    );
    assert_eq!(edits(client), json!("kept"), "the edit must survive");
}

#[test]
#[ignore = "needs the GPU"]
fn a_gpu_worker_failure_and_cancel_never_touch_the_author() {
    let root = common::root("render");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let prefix = root.join("slots").join("gpu-slot");
    let manager = manager(&root, &prefix);
    let pids = Arc::new(Mutex::new(Vec::new()));
    let _guard = Guard {
        root: root.clone(),
        manager: manager.clone(),
        pids: pids.clone(),
    };
    let out = |name: &str| root.join(name).to_string_lossy().into_owned();
    let sequence = |dir: &str| {
        json!({"out_dir": out(dir), "frame_start": 1, "frame_end": FRAMES,
        "width": 160, "height": 90, "samples": 1, "background": true})
    };

    let client = manager.ensure_running(SESSION).expect("author");
    let author = manager
        .liveness(SESSION)
        .unwrap()
        .pid()
        .expect("the author's pid");
    remember(&pids, author);
    call(&client, "script.run", json!({"code": scene()}));
    assert_eq!(edits(&client), json!("kept"));

    // A real EEVEE frame: the worker that rendered is named, and it is not the author.
    call(
        &client,
        "render.frame",
        json!({"path": out("first.png"), "samples": 4}),
    );
    assert!(Path::new(&out("first.png")).is_file());
    remember(&pids, worker(&client, author));
    assert_author(&manager, &client, author);

    // Kill the worker mid-sequence: the job fails; the author and its edit stay.
    let job = call(&client, "render.sequence", sequence("seq-killed"));
    let id = job["job_id"].as_str().expect("job_id").to_string();
    wait_running(&client, &id);
    let victim = client.ping().unwrap()["gpu"]["worker_pid"]
        .as_u64()
        .unwrap() as u32;
    remember(&pids, victim);
    assert!(
        alive(victim),
        "the worker reported during the render is gone"
    );
    #[cfg(unix)]
    assert_eq!(
        unsafe { libc::kill(victim as libc::pid_t, libc::SIGKILL) },
        0
    );
    #[cfg(windows)]
    {
        use windows_sys::Win32::{
            Foundation::CloseHandle,
            System::Threading::{OpenProcess, PROCESS_TERMINATE, TerminateProcess},
        };
        // SAFETY: the test targets its own running render child and closes its handle.
        unsafe {
            let handle = OpenProcess(PROCESS_TERMINATE, 0, victim);
            assert!(!handle.is_null());
            let killed = TerminateProcess(handle, 1);
            CloseHandle(handle);
            assert_ne!(killed, 0);
        }
    }
    let failed = call(
        &client,
        "job.wait",
        json!({"job_id": id, "timeout_ms": 120_000}),
    );
    assert_eq!(failed["state"], "failed", "{failed}");
    assert_author(&manager, &client, author);

    // The next frame renders on a new worker; the author still answers as itself.
    call(
        &client,
        "render.frame",
        json!({"path": out("recovered.png"), "samples": 4}),
    );
    assert!(Path::new(&out("recovered.png")).is_file());
    let next = worker(&client, author);
    remember(&pids, next);
    assert_ne!(next, victim, "a killed worker cannot render again");
    assert_author(&manager, &client, author);

    // Cancel a second long sequence after its first frame: terminal quickly, slot released.
    let job = call(&client, "render.sequence", sequence("seq-cancelled"));
    let id = job["job_id"].as_str().expect("job_id").to_string();
    wait_running(&client, &id);
    assert_eq!(client.ping().unwrap()["gpu"]["worker_pid"], next);
    let cancelled = call(&client, "job.cancel", json!({"job_id": id}));
    assert_eq!(cancelled["cancelled"], true, "{cancelled}");
    let started = Instant::now();
    let done = call(
        &client,
        "job.wait",
        json!({"job_id": id, "timeout_ms": 60_000}),
    );
    let latency = started.elapsed();
    assert_eq!(done["state"], "cancelled", "{done}");
    eprintln!("cancelled in {latency:?}, victim={victim}, replacement={next}, editor={author}");
    assert!(common::process_gone(next), "cancelled worker still live");
    wait_for(
        "the render slot is released",
        Duration::from_secs(5),
        || slot_free(&prefix),
    );
    assert_author(&manager, &client, author);

    call(
        &client,
        "render.frame",
        json!({"path": out("after-cancel.png"), "samples": 4}),
    );
    assert!(Path::new(&out("after-cancel.png")).is_file());
    remember(&pids, worker(&client, author));
    assert_author(&manager, &client, author);

    // The bake mutates an image in the worker, not the file on disk.
    // Its pixels must be visible in the still-running author afterward.
    call(&client, "session.reset", json!({}));
    let bake = call(
        &client,
        "script.run",
        json!({"code":r#"
        const sc=C.scene;
        sc.render.engine='CYCLES'; sc.cycles.device='GPU'; sc.cycles.samples=1;
        bpy.ops.mesh.primitive_cube_add();
        const m=D.materials.new('Ink'); m.use_nodes=true;
        const n=m.node_tree.nodes.new('ShaderNodeTexImage');
        n.image=D.images.new('Baked',32,32,{float_buffer:true});
        m.node_tree.nodes.active=n; C.active_object.data.materials.append(m);
        return bpy.ops.object.bake({type:'NORMAL',margin:2});
    "#}),
    );
    assert_eq!(bake["result"], json!(["FINISHED"]));
    let readback = call(
        &client,
        "script.run",
        json!({"code":
        "const i=D.images.get('Baked');return [i.pixels[0],i.pixels[1],i.pixels[2],i.is_dirty]"}),
    );
    assert_eq!(readback["result"], json!([0.5, 0.5, 1, true]));
    // A colour attribute bake that only the scene asks for must not
    // report success after baking the image instead.
    let refused = client
        .call(
            "script.run",
            json!({"code":r#"
        C.scene.render.bake.target='VERTEX_COLORS';
        return bpy.ops.object.bake({type:'AO'});
    "#}),
        )
        .unwrap_err();
    assert!(
        refused.to_string().contains("no active colour attribute"),
        "{refused:?}"
    );
    assert_eq!(manager.liveness(SESSION).unwrap().pid(), Some(author));
}

/// Regression: the CPU editor has advanced its live cloth cache, but an
/// isolated renderer would start again with the undraped mesh.
#[test]
#[ignore = "needs GPU to verify the renderer before and after live cloth"]
fn a_live_cloth_cache_never_renders_an_empty_replica() {
    let root = common::root("sim");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let manager = manager(&root, &root.join("slots").join("gpu-slot"));
    let pids = Arc::new(Mutex::new(Vec::new()));
    let _guard = Guard {
        root: root.clone(),
        manager: manager.clone(),
        pids: pids.clone(),
    };
    let client = manager.ensure_running(SESSION).unwrap();
    let author = client.ping().unwrap()["pid"].as_u64().unwrap() as u32;
    remember(&pids, author);
    let run = |code: &str| call(&client, "script.run", json!({"code":code}));
    run(&scene());
    run(
        "bpy.ops.mesh.primitive_plane_add({location:[0,0,3]});C.active_object.name='Cape';return true;",
    );
    let frame = |name: &str| json!({"path":root.join(name),"engine":"BLENDER_EEVEE","samples":1});
    call(&client, "render.frame", frame("warm.png"));
    let pid = worker(&client, author);
    remember(&pids, pid);
    run("D.objects.get('Cape').modifiers.new('Drape','CLOTH');C.scene.frame_set(1);return true;");
    for n in [2, 3] {
        run(&format!(
            "C.scene.frame_set({n});return C.scene.frame_current;"
        ));
        let err = client
            .call("render.frame", frame("wrong.png"))
            .expect_err("cloth simulation is not part of the .blend");
        assert!(err.to_string().contains("CLOTH"), "{err:?}");
        assert!(!root.join("wrong.png").exists());
    }
    run("D.objects.get('Cape').modifiers.clear();return true;");
    call(&client, "render.frame", frame("resumed.png"));
    let info = call(&client, "session.info", json!({}));
    assert_eq!(info["pid"], author);
    assert_eq!(info["gpu"]["worker_pid"], pid);
    assert!(info["gpu"]["mirror"]["changed_ids"].is_null());
}

#[test]
#[ignore = "requires an isolated GPU worker"]
fn unsaved_bake_updates_the_same_live_buffer() {
    let root = common::root("live-bake");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let manager = manager(&root, &root.join("slots").join("gpu-slot"));
    let _guard = Guard {
        root,
        manager: manager.clone(),
        pids: Arc::default(),
    };
    let client = manager.ensure_running(SESSION).unwrap();
    for scale in [false, true] {
        call(&client, "session.reset", json!({}));
        let result = call(
            &client,
            "script.run",
            json!({"params":{"scale":scale},"code":r#"
            const sc=C.scene; sc.render.engine='CYCLES'; sc.cycles.samples=1;
            const me=D.meshes.new("Panel");
            me.from_pydata([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[],[[0,1,2,3]]);
            const uv=me.uv_layers.new({name:"UV"});
            for(let i=0;i<4;i++)uv.uv[i].vector=[[0,0],[1,0],[1,1],[0,1]][i];
            const ob=D.objects.new("Wall",me);
            C.scene.collection.objects.link(ob);
            const m=D.materials.new('Ink'); m.use_nodes=true; me.materials.append(m);
            const n=m.node_tree.nodes.new('ShaderNodeTexImage');
            const image=D.images.new('Baked',16,16,{float_buffer:true,alpha:true});
            n.image=image;m.node_tree.nodes.active=n;
            const emit=m.node_tree.nodes.get("Principled BSDF");
            emit.inputs["Emission Strength"].default_value=1;
            emit.inputs["Emission Color"].default_value=[1,0,0,1];
            const before=image.is_dirty;
            if(params.scale) image.scale(32,32);
            const ctx={active_object:"Wall",selected_objects:["Wall"]};
            const a=bpy.ops.object.bake({type:'EMIT'},ctx);
            const p=Array.from(image.pixels).slice(0,4);
            emit.inputs["Emission Color"].default_value=[0,1,0,1];
            const b=bpy.ops.object.bake({type:'EMIT'},ctx);
            return [before,a,p,b,Array.from(image.pixels).slice(0,4)];
        "#}),
        );
        assert_eq!(
            result["result"],
            json!([
                false,
                ["FINISHED"],
                [1, 0, 0, 1],
                ["FINISHED"],
                [0, 1, 0, 1]
            ])
        );
    }
}

#[test]
#[ignore = "requires an isolated GPU worker"]
fn nonclearing_bake_stages_clean_file_pixels_after_repath() {
    let root = common::root("repath");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let manager = manager(&root, &root.join("slots").join("gpu-slot"));
    let _guard = Guard {
        root: root.clone(),
        manager: manager.clone(),
        pids: Arc::default(),
    };
    let client = manager.ensure_running(SESSION).unwrap();
    call(&client, "session.reset", json!({}));
    let result = call(
        &client,
        "script.run",
        json!({"params":{"red":root.join("red.png"),"green":root.join("green.png")},"code":r#"
        C.scene.render.engine="CYCLES";C.scene.cycles.samples=1;
        const src=D.images.new("Src",16,16,{float_buffer:true});
        for(const [path,r] of [[params.red,1],[params.green,0]]){
            const px=[]; for(let i=0;i<256;i++)px.push(r,1-r,0,1);
            src.pixels=px; await ba.image.save({image:"Src",path,raw:true});
        }
        const im=D.images.load(params.red);
        const red=im.pixels[0]; im.filepath_raw=params.green;
        bpy.ops.mesh.primitive_plane_add();
        const ob=C.active_object;
        for(const loop of ob.data.uv_layers.active.uv)loop.vector=[loop.vector[0]*.5,loop.vector[1]*.5];
        const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
        const n=m.node_tree.nodes.new("ShaderNodeTexImage");n.image=im;m.node_tree.nodes.active=n;
        const clean=!im.is_dirty;
        const status=bpy.ops.object.bake({type:"NORMAL",use_clear:false,margin:0});
        return [red,clean,status,im.pixels[1020],im.pixels[1021]];
    "#}),
    );
    assert_eq!(result["result"], json!([1, true, ["FINISHED"], 1, 0]));
    // Reloading the worker as a byte image would round the resident
    // float EXR before projecting even one texel. Refuse before mutation.
    call(&client, "session.reset", json!({}));
    let result = call(
        &client,
        "script.run",
        json!({"params":{"exr":root.join("hdr.exr"),"png":root.join("green.png")},"code":r#"
        C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
        const src=D.images.new("Src",16,16,{float_buffer:true});
        src.pixels[1020]=2.125;
        await ba.image.save({image:"Src",path:params.exr,raw:true});
        const im=D.images.load(params.exr);
        const old=im.pixels[1020];im.filepath_raw=params.png;
        bpy.ops.mesh.primitive_plane_add();
        const ob=C.active_object;
        for(const loop of ob.data.uv_layers.active.uv)loop.vector=[loop.vector[0]*.5,loop.vector[1]*.5];
        const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
        const n=m.node_tree.nodes.new("ShaderNodeTexImage");n.image=im;m.node_tree.nodes.active=n;
        try{bpy.ops.object.bake({type:"NORMAL",use_clear:false,margin:0});}
        catch(e){return [old,im.pixels[1020],String(e)];}
        return null;
    "#}),
    );
    assert_eq!(result["result"][0], 2.125, "{result}");
    assert_eq!(result["result"][1], 2.125, "{result}");
    assert!(
        result["result"][2]
            .as_str()
            .unwrap()
            .contains("buffer precision"),
        "{result}"
    );
}

#[test]
#[ignore = "requires an isolated GPU worker"]
fn isolated_projection_distinguishes_valid_black_from_no_hits() {
    let root = common::root("projection-mask");
    std::fs::create_dir_all(root.join("home")).unwrap();
    let manager = manager(&root, &root.join("slots").join("gpu-slot"));
    let _guard = Guard {
        root,
        manager: manager.clone(),
        pids: Arc::default(),
    };
    let client = manager.ensure_running(SESSION).unwrap();
    call(&client, "session.reset", json!({}));
    let result = call(
        &client,
        "script.run",
        json!({"code":r#"
        C.scene.render.engine="CYCLES"; C.scene.cycles.samples=1;
        bpy.ops.mesh.primitive_plane_add({location:[0,0,-.1]});
        const source=C.active_object;
        bpy.ops.mesh.primitive_plane_add();
        const ob=C.active_object;ob.name="Low";source.select_set(true);
        const m=D.materials.new("M");m.use_nodes=true;ob.data.materials.append(m);
        const n=m.node_tree.nodes.new("ShaderNodeTexImage");
        n.image=D.images.new("Map",8,8,{alpha:false});m.node_tree.nodes.active=n;
        const bake=()=>bpy.ops.object.bake({type:"EMIT",use_clear:true,use_selected_to_active:true,max_ray_distance:1});
        const hit=bake();
        source.location=[4,0,-.1];
        try {bake();} catch(e){return [hit,String(e)];}
        return null;
    "#}),
    );
    assert_eq!(result["result"][0], json!(["FINISHED"]), "{result}");
    let error = result["result"][1].as_str().unwrap();
    assert!(
        error.contains("0 texels") && error.contains("Map") && error.contains("Low"),
        "{error}"
    );
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
