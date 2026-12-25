use ba_cli::args;

#[test]
fn list_json_does_not_consume_global_flags() {
    for flag in ["--pretty", "--runtime-dir"] {
        let mut argv = vec!["session", "list", "--peer", "worker", "--json", flag];
        if flag == "--runtime-dir" {
            argv.push("custom-runtime")
        }
        let parsed = args::parse(&argv.into_iter().map(String::from).collect::<Vec<_>>()).unwrap();
        if flag == "--pretty" {
            assert!(parsed.globals.pretty);
        } else {
            assert_eq!(
                parsed.globals.runtime_dir.as_deref(),
                Some(std::path::Path::new("custom-runtime"))
            );
        }
    }
}

#[cfg(feature = "farm")]
#[test]
fn local_list_survives_stale_watch_socket_but_remote_list_fails() {
    let dir = tempfile::tempdir_in(ba_test_support::test_root()).unwrap();
    ba_supervisor::farm::prepare_endpoints(dir.path()).unwrap();
    let path = ba_supervisor::farm::watch_path(dir.path());
    drop(ba_protocol::transport::bind(&path).unwrap());
    assert!(path.exists());
    let list = |args: &[&str]| {
        std::process::Command::new(ba_bin())
            .arg("--runtime-dir")
            .arg(dir.path())
            .args(["session", "list", "--json", "--pretty"])
            .args(args)
            .output()
            .unwrap()
    };
    let local = list(&[]);
    assert!(local.status.success(), "{local:?}");
    assert!(local.stdout.starts_with(b"{\n"));
    let view: serde_json::Value = serde_json::from_slice(&local.stdout).unwrap();
    assert_eq!(view["sessions"], serde_json::json!([]));
    assert!(!list(&["--peer", "worker"]).status.success());
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
