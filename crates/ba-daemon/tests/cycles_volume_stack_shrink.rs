//! Cycles GPU renders a multi-frame `render.sequence` (which keeps `R_PERSISTENT_DATA` enabled
//! across frames) where overlapping volume-shaded objects — including a Geometry Nodes
//! `Instance on Points` droplet mesh — disappear mid-sequence, shrinking
//! `KernelData::volume_stack_size` from `MAX_VOLUME_STACK_SIZE` (32) down to 3 and back across
//! consecutive frames.
//!
//! Before the fix in `PathTraceWorkGPU::alloc_integrator_soa()`, clearing `integrator_state_soa_`
//! and rewriting only slots `[0, volume_stack_size)` left dangling `device_ptr` entries in
//! `volume_stack` / `shadow_volume_stack` tail slots. On Metal, `MetalDevice::const_copy_to()`
//! dereferenced those freed `MetalMem*` pointers on the next frame, corrupting the malloc freelist
//! (`BUG IN CLIENT OF LIBMALLOC: memory corruption of free block`) or crashing in `objc_msgSend`.
//!
//! Run with: cargo test -p ba-daemon --test cycles_volume_stack_shrink -- --ignored

use ba_protocol::{Request, Response, write_frame};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

mod common;

const FRAMES: u64 = 8;

/// Persistent volume cube + 40 overlapping volume cubes + a Geometry Nodes `Instance on Points`
/// droplet emitter with a `Volume Absorption` shader. Odd frames show all overlapping volume
/// objects (`volume_stack_size = 32`); even frames hide the overlapping cubes and droplets,
/// shrinking `volume_stack_size` to 3 while keeping volume shading active.
const SCENE: &str = "const s = C.scene;\n\
    s.render.engine = 'CYCLES';\n\
    s.cycles.device = 'GPU';\n\
    s.cycles.samples = 4;\n\
    s.cycles.use_denoising = false;\n\
    s.cycles.use_adaptive_sampling = false;\n\
    s.render.use_persistent_data = true;\n\
    s.render.resolution_x = 128;\n\
    s.render.resolution_y = 128;\n\
    s.render.resolution_percentage = 100;\n\
    const cam = D.objects.new('Cam', D.cameras.new('Cam'));\n\
    cam.location = [0, -6, 1.5];\n\
    cam.rotation_euler = [1.35, 0, 0];\n\
    s.collection.objects.link(cam);\n\
    s.camera = cam;\n\
    const sun = D.objects.new('Sun', D.lights.new('Sun', 'SUN'));\n\
    s.collection.objects.link(sun);\n\
    const mat = D.materials.new('VolAbsorption');\n\
    mat.use_nodes = true;\n\
    const nt = mat.node_tree;\n\
    const out = Array.from(nt.nodes).find(n => n.type === 'OUTPUT_MATERIAL');\n\
    const vol = nt.nodes.new('ShaderNodeVolumeAbsorption');\n\
    vol.inputs.get('Density').default_value = 2.0;\n\
    nt.links.new(vol.outputs.get('Volume'), out.inputs.get('Volume'));\n\
    const cube = D.meshes.new('VolCube');\n\
    cube.from_pydata(\n\
      [[-0.5,-0.5,-0.5],[0.5,-0.5,-0.5],[0.5,0.5,-0.5],[-0.5,0.5,-0.5],\n\
       [-0.5,-0.5,0.5],[0.5,-0.5,0.5],[0.5,0.5,0.5],[-0.5,0.5,0.5]],\n\
      [],\n\
      [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,3,7,4],[1,2,6,5]]\n\
    );\n\
    cube.materials.append(mat);\n\
    const keep = D.objects.new('KeepVol', cube);\n\
    keep.location = [3, 0, 0];\n\
    s.collection.objects.link(keep);\n\
    for (let i = 0; i < 40; i++) {\n\
      const ob = D.objects.new('DropVol_' + i, cube);\n\
      ob.location = [0, 0, i * 0.01];\n\
      s.collection.objects.link(ob);\n\
      for (let f = 1; f <= 8; f++) {\n\
        ob.hide_render = (f % 2 === 0);\n\
        ob.keyframe_insert('hide_render', {frame: f});\n\
      }\n\
    }\n\
    const pts = D.meshes.new('SprayPts');\n\
    const verts = [];\n\
    for (let i = 0; i < 40; i++) {\n\
      verts.push([-1.5 + (i % 5) * 0.04, 0, Math.floor(i / 5) * 0.04]);\n\
    }\n\
    pts.from_pydata(verts, [], []);\n\
    const spray = D.objects.new('SprayDrop', pts);\n\
    s.collection.objects.link(spray);\n\
    const mod = spray.modifiers.new('Droplets', 'NODES');\n\
    const ng = D.node_groups.new('DropletsNG', 'GeometryNodeTree');\n\
    ng.interface.new_socket('Geometry', {in_out: 'INPUT', socket_type: 'NodeSocketGeometry'});\n\
    ng.interface.new_socket('Geometry', {in_out: 'OUTPUT', socket_type: 'NodeSocketGeometry'});\n\
    const gin = ng.nodes.new('NodeGroupInput');\n\
    const gout = ng.nodes.new('NodeGroupOutput');\n\
    const ico = ng.nodes.new('GeometryNodeMeshIcoSphere');\n\
    ico.inputs.get('Radius').default_value = 0.08;\n\
    const setMat = ng.nodes.new('GeometryNodeSetMaterial');\n\
    setMat.inputs.get('Material').default_value = mat;\n\
    const inst = ng.nodes.new('GeometryNodeInstanceOnPoints');\n\
    ng.links.new(ico.outputs.get('Mesh'), setMat.inputs.get('Geometry'));\n\
    ng.links.new(gin.outputs.get('Geometry'), inst.inputs.get('Points'));\n\
    ng.links.new(setMat.outputs.get('Geometry'), inst.inputs.get('Instance'));\n\
    ng.links.new(inst.outputs.get('Instances'), gout.inputs.get('Geometry'));\n\
    mod.node_group = ng;\n\
    for (let f = 1; f <= 8; f++) {\n\
      spray.hide_render = (f % 2 === 0);\n\
      spray.keyframe_insert('hide_render', {frame: f});\n\
    }\n\
    return D.objects.length;";

fn connect(socket: &Path) -> ba_protocol::transport::Stream {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ba_protocol::transport::connect(socket) {
            Ok(stream) => return stream,
            Err(error) => {
                assert!(Instant::now() < deadline, "daemon never listened: {error}");
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn ok(stream: &mut ba_protocol::transport::Stream, cmd: &str, params: Value) -> Value {
    let request = Request {
        id: Some(cmd.to_string()),
        cmd: cmd.to_string(),
        params: params.clone(),
        token: None,
        extensions: None,
        protocol: ba_protocol::PROTOCOL_VERSION,
    };
    write_frame(stream, &request).expect("write request");
    let response = Response::read(stream, &mut |_| {})
        .expect("read response")
        .expect("daemon closed the connection");
    assert!(response.ok, "{cmd} {params}: {:?}", response.error);
    response.result.unwrap_or(Value::Null)
}

fn client_scenario(socket: &Path, root: &Path) -> Value {
    let mut stream = connect(socket);
    ok(&mut stream, "session.reset", json!({}));
    ok(&mut stream, "script.run", json!({"code": SCENE}));
    let out = root.join("frames");
    ok(
        &mut stream,
        "render.sequence",
        json!({
            "out_dir": out,
            "frame_start": 1,
            "frame_end": FRAMES,
            "device": "GPU",
        }),
    )
}

#[test]
#[ignore = "needs GPU"]
fn shrinking_volume_stack_across_persistent_frames_does_not_crash_gpu_worker() {
    let root = common::root("vol-stack-shrink");
    let socket = root.join("ba.sock");
    let config_path = root.join("config.json");
    fs::write(
        &config_path,
        json!({
            "gpu": true,
            "gpu_slots": 1,
            "gpu_min_free_mib": 0,
            "gpu_slot_prefix": root.join("slot"),
        })
        .to_string(),
    )
    .expect("write config");

    let mut daemon = std::process::Command::new(daemon_bin())
        .args(["--gpu", "--session", "vol-stack-shrink", "--socket"])
        .arg(&socket)
        .env("BAKU_RUNTIME_DIR", &root)
        .env("BAKU_CONFIG", &config_path)
        .env_remove("BAKU_GPU_SLOT_PREFIX")
        .env_remove("BAKU_TOKEN")
        .spawn()
        .unwrap();

    let (tx, rx) = mpsc::channel();
    let (client_socket, client_root): (PathBuf, PathBuf) = (socket.clone(), root.clone());
    thread::spawn(move || {
        let result = std::panic::catch_unwind(|| client_scenario(&client_socket, &client_root));
        let _ = tx.send(result);
    });
    let outcome = rx.recv_timeout(Duration::from_secs(600));
    if let Ok(mut stream) = ba_protocol::transport::connect(&socket) {
        let _ = write_frame(&mut stream, &Request::new("session.shutdown", json!({})));
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    while daemon.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = daemon.kill();
            let _ = daemon.wait();
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let frames: Vec<_> = fs::read_dir(root.join("frames"))
        .map(|dir| {
            dir.flatten()
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|ext| ext == "png"))
                .collect()
        })
        .unwrap_or_default();
    let non_empty = frames
        .iter()
        .filter(|path| fs::metadata(path).is_ok_and(|meta| meta.len() > 0))
        .count();
    let _ = fs::remove_dir_all(&root);

    let sequence = match outcome {
        Ok(Ok(sequence)) => sequence,
        Ok(Err(panic)) => std::panic::resume_unwind(panic),
        Err(_) => panic!(
            "the render timed out: {} of {FRAMES} frames after 600 s",
            frames.len()
        ),
    };
    assert_ne!(sequence["device"], "CPU", "expected GPU render: {sequence}");
    assert_eq!(sequence["frames_rendered"], FRAMES, "{sequence}");
    assert_eq!(frames.len() as u64, FRAMES, "{frames:?}");
    assert_eq!(non_empty as u64, FRAMES, "{frames:?}");
}

#[allow(dead_code)]
fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}
