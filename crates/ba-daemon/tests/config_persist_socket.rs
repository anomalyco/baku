//! config.set only changes the machine config file on request (persist: true), and then only
//! the keys it names. Regression: a production agent's config.set (persisting by default)
//! wrote its daemon's whole live config over the file, dropping the machine's GPU keys.
//!
//! GPU-free; the daemon runs on the test's main thread (Blender initialises once per process).

use ba_daemon::ServerOptions;
use ba_protocol::{Request, Response, read_frame, write_frame};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

const TOKEN: &str = "config-persist-token";

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // /tmp: socket paths must fit in 100 bytes (macOS's $TMPDIR alone is 53).
    let dir = std::path::Path::new("/tmp").join(format!(
        "ba-config-persist-{}-{}",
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
                assert!(
                    Instant::now() < deadline,
                    "daemon never accepted a connection: {error}"
                );
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn call(stream: &mut UnixStream, cmd: &str, params: Value) -> Value {
    let request = Request {
        id: Some(cmd.to_string()),
        cmd: cmd.to_string(),
        params,
        token: Some(TOKEN.to_string()),
        gpu_admitted: false,
    };
    write_frame(stream, &request).expect("write request");
    let value: Value = read_frame(stream)
        .expect("read response")
        .expect("daemon closed the connection");
    let response: Response = serde_json::from_value(value).expect("response decodes");
    assert!(response.ok, "{cmd} failed: {:?}", response.error);
    response.result.unwrap_or(Value::Null)
}

fn file(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).expect("config file")).expect("config JSON")
}

fn scenario(socket: &Path, config_path: &Path) {
    let mut client = connect(socket);
    let original = fs::read(config_path).unwrap();
    // The live config differs from the file in gpu_slot_prefix (environment override).
    let live = call(&mut client, "config.get", json!({}));
    assert_eq!(live["config"]["gpu_slot_prefix"], "/tmp/env-prefix");

    // Default: session-scoped, the file stays byte-identical.
    let set = call(&mut client, "config.set", json!({"log_level": "debug"}));
    assert_eq!(set["persisted"], false);
    assert_eq!(set["config"]["log_level"], "debug");
    assert_eq!(
        fs::read(config_path).unwrap(),
        original,
        "config.set without persist: true must not touch the file"
    );

    // persist: true merges only the keys set; the file's other keys and unknown keys stay.
    let set = call(
        &mut client,
        "config.set",
        json!({"default_timeout_ms": 1800000, "persist": true}),
    );
    assert_eq!(set["persisted"], true, "{set}");
    let on_disk = file(config_path);
    assert_eq!(on_disk["default_timeout_ms"], 1800000);
    assert_eq!(on_disk["gpu_min_free_mib"], 4000);
    assert_eq!(on_disk["gpu_slot_prefix"], "/tmp/file-prefix");
    assert_eq!(on_disk["future_key"], json!({"kept": true}));
    assert_eq!(
        on_disk.as_object().unwrap().len(),
        4,
        "only the set key may be added: {on_disk}"
    );

    // Two clients persisting different keys at once: neither write is lost.
    let threads: Vec<_> = [("idle_shutdown_secs", json!(0)), ("gpu_slots", json!(3))]
        .into_iter()
        .map(|(key, value)| {
            let socket = socket.to_path_buf();
            thread::spawn(move || {
                let mut client = connect(&socket);
                call(
                    &mut client,
                    "config.set",
                    json!({key: value, "persist": true}),
                )
            })
        })
        .collect();
    for handle in threads {
        assert_eq!(handle.join().unwrap()["persisted"], true);
    }
    let on_disk = file(config_path);
    assert_eq!(on_disk["idle_shutdown_secs"], 0);
    assert_eq!(on_disk["gpu_slots"], 3);
    assert_eq!(on_disk["default_timeout_ms"], 1800000);
    assert_eq!(on_disk["gpu_min_free_mib"], 4000);
    assert_eq!(on_disk["gpu_slot_prefix"], "/tmp/file-prefix");
    assert_eq!(on_disk["future_key"], json!({"kept": true}));

    // One config truth: another process edits the file (here the test, as another session's
    // persist would) and the running daemon takes it up without a restart. The key this session
    // set without persist (log_level) stays its own.
    let mut edited = file(config_path);
    edited["gpu_min_free_mib"] = json!(2500);
    edited["log_level"] = json!("warn");
    fs::write(config_path, edited.to_string()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let live = loop {
        let live = call(&mut client, "config.get", json!({}));
        if live["config"]["gpu_min_free_mib"] == 2500 {
            break live;
        }
        assert!(
            Instant::now() < deadline,
            "the running daemon never read the edited file: {live}"
        );
        thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(
        live["config"]["log_level"], "debug",
        "a session-only key outlives file changes: {live}"
    );
    // A removed key in the file is named and ignored; the rest of the file still applies.
    edited["gpu_wait_timeout_ms"] = json!(900000);
    edited["gpu_min_free_mib"] = json!(2600);
    fs::write(config_path, edited.to_string()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let live = call(&mut client, "config.get", json!({}));
        if live["config"]["gpu_min_free_mib"] == 2600 {
            assert_eq!(
                live["unknown_keys"],
                json!(["future_key", "gpu_wait_timeout_ms"]),
                "{live}"
            );
            break;
        }
        assert!(Instant::now() < deadline, "{live}");
        thread::sleep(Duration::from_millis(50));
    }

    call(&mut client, "session.shutdown", json!({}));
}

#[test]
fn config_writes_touch_only_the_named_keys() {
    let root = temp_root();
    let socket = root.join("ba.sock");
    let config_path = root.join("config.json");
    fs::write(
        &config_path,
        "{\n  \"gpu_min_free_mib\": 4000,\n  \"gpu_slot_prefix\": \"/tmp/file-prefix\",\n  \"future_key\": {\n    \"kept\": true\n  }\n}\n",
    )
    .unwrap();
    // SAFETY: set before the daemon or any other thread starts; this test is alone in its binary.
    unsafe { std::env::set_var("BLENDER_AGENT_GPU_SLOT_PREFIX", "/tmp/env-prefix") };

    let client_socket = socket.clone();
    let client_config = config_path.clone();
    let clients = thread::spawn(move || scenario(&client_socket, &client_config));
    let served = ba_daemon::serve_session_with(ServerOptions {
        socket_path: socket.clone(),

        runtime_root: socket.parent().unwrap().to_path_buf(),
        session_id: "config-persist-test".to_string(),
        token: Some(TOKEN.to_string()),
        gpu: false,
        idle_shutdown: Some(Duration::from_secs(30)),
        config_path: Some(config_path),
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
