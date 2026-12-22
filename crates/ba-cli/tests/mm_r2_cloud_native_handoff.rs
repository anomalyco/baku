//! Regression tests for moving an in-process native session (store Owner::Core) to
//! ba-daemon before a cloud render path bypasses native::dispatch.

use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

fn find_daemon_beside_ba() -> Option<PathBuf> {
    let ba = PathBuf::from(env!("CARGO_BIN_EXE_ba"));
    let name = format!("ba-daemon{}", std::env::consts::EXE_SUFFIX);
    let dir = ba.parent()?;
    [dir.join(&name), dir.parent()?.join(&name)]
        .into_iter()
        .find(|candidate| candidate.is_file())
}

struct TestEnv {
    root: tempfile::TempDir,
    runtime: PathBuf,
    config: PathBuf,
    daemon: PathBuf,
    home: PathBuf,
    state: PathBuf,
    cfg_dir: PathBuf,
}

impl TestEnv {
    fn new(tag: &str) -> Option<Self> {
        let daemon = find_daemon_beside_ba()?;
        let root = tempfile::Builder::new()
            .prefix(&format!("ba-r2-{tag}-"))
            .tempdir()
            .unwrap();
        let runtime = root.path().join("rt");
        let cfg_dir = root.path().join("cfg");
        let state = root.path().join("state");
        let home = root.path().join("home");
        let tmp = root.path().join("tmp");
        for dir in [&runtime, &cfg_dir, &state, &home, &tmp] {
            fs::create_dir_all(dir).unwrap();
        }
        let config = cfg_dir.join("config.json");
        fs::write(
            &config,
            r#"{"gpu":false,"tasks":false,"farm":false}"#,
        )
        .unwrap();
        Some(Self {
            root,
            runtime,
            config,
            daemon,
            home,
            state,
            cfg_dir,
        })
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_ba"));
        cmd.env_remove("BA_NATIVE")
            .env_remove("BA_DAEMON")
            .env_remove("BAKU_SOCKET")
            .env_remove("BAKU_TOKEN")
            .env("HOME", &self.home)
            .env("BAKU_RUNTIME_DIR", &self.runtime)
            .env("BAKU_CONFIG", &self.config)
            .env("BAKU_CONFIG_DIR", &self.cfg_dir)
            .env("BAKU_STATE_DIR", &self.state)
            .env("XDG_CONFIG_HOME", &self.cfg_dir)
            .env("TMPDIR", self.root.path().join("tmp"))
            .env("BAKU_GPU", "0")
            .env("BAKU_DAEMON_BIN", &self.daemon)
            .args(args);
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().expect("run ba")
    }

    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "ba {:?} failed: stdout={} stderr={}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout);
        serde_json::from_str(text.trim()).unwrap_or_else(|e| panic!("invalid JSON: {e}: {text}"))
    }

    fn store(&self) -> PathBuf {
        self.runtime.join("native").join("session-film")
    }

    fn cleanup(&self) {
        let _ = self
            .command(&["daemon", "stop", "--all", "--kill"])
            .output();
    }
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        self.cleanup();
        let _ = &self.root;
    }
}

fn last_json_line(text: &str) -> Value {
    text.lines()
        .rev()
        .find_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
        .unwrap_or_else(|| panic!("no JSON line in output: {text}"))
}

#[test]
fn native_core_session_hands_off_to_daemon_before_cloud_preflight() {
    let Some(env) = TestEnv::new("handoff") else {
        eprintln!("skipping: ba-daemon binary not built beside ba");
        return;
    };
    env.ok(&[
        "--session",
        "film",
        "session.reset",
        "--width",
        "256",
        "--height",
        "144",
    ]);
    let scene = r#"
        ba.mesh.cube({name:"Box"});
        ba.camera.add({location:[0,-4,2],lens:50});
        return true;
    "#;
    env.ok(&["--session", "film", "script.run", "--code", scene]);

    let store = env.store();
    let owner: Value =
        serde_json::from_slice(&fs::read(store.join("session.json")).unwrap()).unwrap();
    assert_ne!(
        owner["owner"], "ba-daemon",
        "native script must stay in-process: {owner}"
    );
    assert!(store.join("scene.bin").is_file(), "native document missing");
    assert!(!store.join("document.blend").exists());

    // A non-directory out_dir fails inside render.farm_preflight after the camera check.
    // That proves preflight reached the handed-off daemon scene without provisioning pods.
    let not_a_dir = env.root.path().join("not-a-dir");
    fs::write(&not_a_dir, b"x").unwrap();
    let params = json!({
        "out_dir": not_a_dir,
        "frame_start": 1,
        "frame_end": 1,
        "width": 64,
        "height": 36,
        "samples": 1
    });
    let out = env.run(&[
        "--session",
        "film",
        "render.sequence",
        "--device",
        "CPU",
        "--invite",
        "0123456789abcdef0123456789abcdef",
        "--params",
        &params.to_string(),
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let combined = format!("{stdout}{stderr}");
    assert!(
        !combined.contains("missing_camera"),
        "handoff lost the native camera: {combined}"
    );
    assert!(
        !out.status.success(),
        "expected preflight validation failure, got: {combined}"
    );
    let reply = last_json_line(&combined);
    assert_eq!(reply["ok"], false, "{reply}");
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("not a directory"),
        "preflight should fail on out_dir, not camera: {reply}"
    );

    let owner: Value =
        serde_json::from_slice(&fs::read(store.join("session.json")).unwrap()).unwrap();
    assert_eq!(owner["owner"], "ba-daemon", "{owner}");
    assert_eq!(
        owner["reason"], "render.sequence on cloud farm requires ba-daemon",
        "{owner}"
    );
    assert!(
        !store.join("scene.bin").exists(),
        "native scene.bin must be retired after handoff"
    );
    assert!(store.join("document.blend").is_file());

    let inspect = env.ok(&["--session", "film", "scene.inspect"]);
    assert_eq!(inspect["counts"]["MESH"], 1, "{inspect}");
    assert_eq!(inspect["counts"]["CAMERA"], 1, "{inspect}");
    assert_eq!(inspect["camera"], "Camera", "{inspect}");

    let status = env.ok(&["--session", "film", "status"]);
    assert_eq!(status["engine"], "ba-daemon", "{status}");
    assert!(status["entities"].as_u64().unwrap_or(0) >= 2, "{status}");
}

#[test]
fn no_start_leaves_a_native_core_session_in_place() {
    let Some(env) = TestEnv::new("nostart") else {
        eprintln!("skipping: ba-daemon binary not built beside ba");
        return;
    };
    env.ok(&["--session", "film", "session.reset"]);
    env.ok(&[
        "--session",
        "film",
        "script.run",
        "--code",
        r#"ba.mesh.cube({name:"Box"}); ba.camera.add({location:[0,0,5]}); return true;"#,
    ]);
    let store = env.store();
    let before: Value =
        serde_json::from_slice(&fs::read(store.join("session.json")).unwrap()).unwrap();
    assert_ne!(before["owner"], "ba-daemon", "{before}");

    let out_dir = env.root.path().join("out");
    let out = env.run(&[
        "--session",
        "film",
        "--no-start",
        "render.sequence",
        "--device",
        "CPU",
        "--invite",
        "0123456789abcdef0123456789abcdef",
        "--out_dir",
        &out_dir.to_string_lossy(),
    ]);
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "{combined}");
    assert!(combined.contains("--no-start"), "{combined}");
    let after: Value =
        serde_json::from_slice(&fs::read(store.join("session.json")).unwrap()).unwrap();
    assert_ne!(after["owner"], "ba-daemon", "{after}");
    assert!(store.join("scene.bin").is_file());
}
