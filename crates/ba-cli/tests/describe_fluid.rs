#[test]
fn describe_fluid_solve_aliases() {
    for name in ["fluid.solve", "ba.fluid.solve"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ba"))
            .args(["describe", name, "--json"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let usage = value["usage"].as_str().unwrap();
        assert!(usage.contains("ba fluid solve") && usage.contains("ba.fluid.solve"));
    }
}
