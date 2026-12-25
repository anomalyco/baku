#[test]
fn describe_fluid_solve_aliases() {
    for name in ["fluid.solve", "ba.fluid.solve"] {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", name, "--json"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let usage = value["usage"].as_str().unwrap();
        assert!(usage.contains("ba fluid solve") && usage.contains("ba.fluid.solve"));
        for key in [
            "shallow_water",
            "capillary",
            "bed",
            "local_depth_m",
            "rain",
            "--scene rain",
            "--rain",
            "heavy_downpour",
            "pool",
            "drops",
            "textures",
            "flow_accum",
            "sinks",
            "warmup_steps",
            "total_depth_mm",
            "bake_uv",
            "wall_splat_rivulets",
            "object:'Wall'",
        ] {
            assert!(usage.contains(key), "{key}");
        }
    }
}

#[test]
fn discover_fluid_solve() {
    for query in ["fluid", "shallow_water", "rain", "precipitation"] {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", "--search", query])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(
            String::from_utf8(out.stdout)
                .unwrap()
                .contains("fluid.solve")
        );
    }
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
