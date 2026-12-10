//! Spatial queries over the daemon socket: camera.project, camera.fit and scene.overlaps
//! answer through a real daemon, and their params are validated there. GPU-free: the daemon
//! runs on this test's main thread with init_gpu = false.

use ba_daemon::ServerOptions;
use ba_protocol::{ErrorCode, Request, Response, read_frame, write_frame};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let dir = std::path::Path::new("/tmp").join(format!(
        "ba-spatial-socket-{}-{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp root");
    dir
}

fn connect(socket: &Path) -> UnixStream {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match UnixStream::connect(socket) {
            Ok(stream) => {
                stream
                    .set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                return stream;
            }
            Err(error) => {
                assert!(Instant::now() < deadline, "daemon never listened: {error}");
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn call(stream: &mut UnixStream, cmd: &str, params: Value) -> Response {
    let request = Request {
        id: Some(cmd.to_string()),
        cmd: cmd.to_string(),
        params,
        token: None,
        gpu_admitted: false,
    };
    write_frame(stream, &request).expect("write request");
    let value: Value = read_frame(stream)
        .expect("read response")
        .expect("daemon closed the connection");
    serde_json::from_value(value).expect("response decodes")
}

fn ok(stream: &mut UnixStream, cmd: &str, params: Value) -> Value {
    let response = call(stream, cmd, params.clone());
    assert!(response.ok, "{cmd} {params}: {:?}", response.error);
    response.result.expect("result")
}

fn client_scenario(socket: &Path) {
    let mut s = connect(socket);
    ok(&mut s, "session.reset", json!({}));
    ok(
        &mut s,
        "script.run",
        json!({"code": "const cam = D.objects.new('Cam', D.cameras.new('Cam'));\n\
            C.scene.collection.objects.link(cam);\n\
            cam.location = [0, -10, 0];\n\
            cam.rotation_euler = Vector([0, 0, 0]).sub(cam.location).to_track_quat('-Z', 'Y').to_euler();\n\
            C.scene.camera = cam;\n\
            bpy.ops.mesh.primitive_cube_add({size: 2});\n\
            C.active_object.name = 'Box';\n\
            bpy.ops.mesh.primitive_plane_add({size: 2});\n\
            const floor = C.active_object;\n\
            floor.name = 'Floor';\n\
            floor.location = [0, 0, -4];\n\
            floor.scale = [10, 10, 1];\n\
            return true;"}),
    );

    let p = ok(&mut s, "camera.project", json!({"objects": ["Box"]}));
    assert_eq!(p["objects"][0]["in_frame"], true);
    assert_eq!(p["objects"][0]["visible_fraction"], 1.0);

    let fit = ok(
        &mut s,
        "camera.fit",
        json!({"objects": ["Box"], "fill": 0.5}),
    );
    assert_eq!(fit["applied"], false);
    assert_eq!(fit["after"]["fill"], 0.5);

    let o = ok(&mut s, "scene.overlaps", json!({"exact": true}));
    assert_eq!(
        o["overlap_count"], 0,
        "the box is above the floor, not intersecting it"
    );

    for (cmd, params, needle) in [
        ("camera.fit", json!({"fill": 0.5}), "objects"),
        ("camera.project", json!({"frame_step": 0}), "frame_step"),
    ] {
        let error = call(&mut s, cmd, params.clone())
            .error
            .unwrap_or_else(|| panic!("{cmd} {params} must be rejected"));
        assert_eq!(
            error.code,
            ErrorCode::ValidationError,
            "{cmd}: {}",
            error.message
        );
        assert!(error.message.contains(needle), "{cmd}: {}", error.message);
    }
}

#[test]
fn spatial_queries_answer_on_the_socket() {
    let root = temp_root();
    let socket = root.join("ba.sock");
    let client_socket = socket.clone();
    let clients = thread::spawn(move || client_scenario(&client_socket));

    let served = ba_daemon::serve_session_with(ServerOptions {
        socket_path: socket.clone(),

        runtime_root: socket.parent().unwrap().to_path_buf(),
        session_id: "teartest-r2-spatial-socket".to_string(),
        token: None,
        gpu: false,
        idle_shutdown: Some(Duration::from_secs(1)),
        config_path: Some(root.join("config.json")),
        max_jobs_retained: 16,
        log_level: Some("error".to_string()),
    });

    let client_result = clients.join();
    assert!(
        served.is_ok(),
        "daemon returned an error: {:?}",
        served.err()
    );
    client_result.expect("client scenario failed");
    let _ = fs::remove_dir_all(&root);
}
