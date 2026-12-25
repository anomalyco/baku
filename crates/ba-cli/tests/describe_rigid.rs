//! CLI discovery for ba rigid and ba describe rigid.*.

#[test]
fn describe_rigid_commands_and_search() {
    for name in ["rigid.solve", "rigid.presets"] {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", name, "--json"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{name}: {out:?}");
        let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(value["name"], name);
        assert_eq!(value["mcp_name"], "ba_exec");
    }
    let solve = std::process::Command::new(ba_bin())
        .args(["describe", "rigid.solve", "--full", "--json"])
        .output()
        .unwrap();
    assert!(solve.status.success(), "{solve:?}");
    let value: serde_json::Value = serde_json::from_slice(&solve.stdout).unwrap();
    assert_eq!(
        value["params_schema"]["properties"]["to_keyframes"]["default"],
        true
    );
    assert_eq!(
        value["params_schema"]["properties"]["solver"]["default"],
        "AUTO"
    );
    assert_eq!(
        value["result_schema"]["properties"]["rigid_preset"]["type"],
        "string"
    );
    for query in ["rigid", "rigid presets"] {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", "--search", query])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            text.contains("rigid.solve") || text.contains("rigid.presets"),
            "{text}"
        );
    }
}

#[test]
fn ba_rigid_help_and_group_routing() {
    for args in [
        &["rigid", "--help"][..],
        &["rigid", "solve", "--help"][..],
        &["rigid", "presets", "--help"][..],
    ] {
        let out = std::process::Command::new(ba_bin())
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.starts_with("Usage: ba rigid"), "{text}");
        assert!(text.contains("presets") && text.contains("solve"), "{text}");
    }
    let bare = std::process::Command::new(ba_bin())
        .args(["rigid"])
        .output()
        .unwrap();
    assert!(bare.status.success(), "{bare:?}");
    assert!(
        String::from_utf8(bare.stdout)
            .unwrap()
            .starts_with("Usage: ba rigid")
    );
    let help = std::process::Command::new(ba_bin())
        .args(["--help"])
        .output()
        .unwrap();
    assert!(help.status.success(), "{help:?}");
    assert!(String::from_utf8(help.stdout).unwrap().contains("ba rigid"));
    let describe = std::process::Command::new(ba_bin())
        .args(["describe", "rigid", "--json"])
        .output()
        .unwrap();
    assert!(describe.status.success(), "{describe:?}");
    let value: serde_json::Value = serde_json::from_slice(&describe.stdout).unwrap();
    assert!(value["usage"].as_str().unwrap().contains("Usage: ba rigid"));
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
