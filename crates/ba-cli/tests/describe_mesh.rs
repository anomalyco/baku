//! CLI discovery for ba mesh verbs and ba describe mesh.remesh/boolean/decimate.

use ba_cli::args::{Invocation, parse};
use ba_cli::params::coerce_params_with_stdin;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};

const MESH_OPS: [&str; 3] = ["mesh.remesh", "mesh.boolean", "mesh.decimate"];

fn run_params(name: &str, tokens: &[&str]) -> Result<Value, ba_cli::error::CliError> {
    let spec = SpecRegistry::find_command(name).expect("registered command");
    let tokens: Vec<String> = tokens.iter().map(|token| token.to_string()).collect();
    coerce_params_with_stdin(&spec, &tokens, &mut std::io::empty())
}

#[test]
fn describe_and_search_discover_mesh_ops() {
    for name in MESH_OPS {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", name, "--json"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{name}: {out:?}");
        let value: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(value["name"], name);
        assert_eq!(value["mcp_name"], "ba_exec");
        let full = std::process::Command::new(ba_bin())
            .args(["describe", name, "--full", "--json"])
            .output()
            .unwrap();
        assert!(full.status.success(), "{name} --full: {full:?}");
        let full: Value = serde_json::from_slice(&full.stdout).unwrap();
        assert_eq!(
            full["result_schema"]["required"],
            json!(["object", "vertices", "triangles"])
        );
    }
    let remesh = std::process::Command::new(ba_bin())
        .args(["describe", "mesh.remesh", "--full", "--json"])
        .output()
        .unwrap();
    assert!(remesh.status.success(), "{remesh:?}");
    let value: Value = serde_json::from_slice(&remesh.stdout).unwrap();
    assert_eq!(
        value["params_schema"]["properties"]["mode"]["default"],
        "dual_contour"
    );
    assert_eq!(
        value["params_schema"]["properties"]["preserve_sharp"]["default"],
        true
    );
    for (query, expected) in [
        ("remesh", "mesh.remesh"),
        ("boolean", "mesh.boolean"),
        ("decimate", "mesh.decimate"),
    ] {
        let out = std::process::Command::new(ba_bin())
            .args(["describe", "--search", query])
            .output()
            .unwrap();
        assert!(out.status.success(), "{query}: {out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains(expected), "{query}: {text}");
    }
}

#[test]
fn ba_mesh_verbs_route_to_registry_commands() {
    for (verb, command) in [
        ("remesh", "mesh.remesh"),
        ("boolean", "mesh.boolean"),
        ("decimate", "mesh.decimate"),
        ("from_buffers", "mesh.from_buffers"),
        ("inspect", "mesh.inspect"),
        ("compare", "mesh.compare"),
    ] {
        let argv: Vec<String> = ["mesh", verb, "--object", "Hero"]
            .iter()
            .map(|arg| arg.to_string())
            .collect();
        match parse(&argv).unwrap().invocation {
            Invocation::Run { cmd, args } => {
                assert_eq!(cmd, command);
                assert_eq!(args, vec!["--object", "Hero"]);
            }
            other => panic!("expected {command}, got {other:?}"),
        }
    }
    for name in MESH_OPS {
        let verb = name.strip_prefix("mesh.").unwrap();
        let out = std::process::Command::new(ba_bin())
            .args(["mesh", verb, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{name} --help: {out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains(name), "{name} help: {text}");
    }
    for name in MESH_OPS {
        let guide = std::process::Command::new(ba_bin())
            .args(["guide", name])
            .output()
            .unwrap();
        let desc = std::process::Command::new(ba_bin())
            .args(["describe", name])
            .output()
            .unwrap();
        assert!(guide.status.success(), "guide {name}: {guide:?}");
        assert_eq!(guide.stdout, desc.stdout, "guide {name} must match describe");
    }
}

#[test]
fn mesh_op_flags_validate_and_coerce() {
    let native = run_params(
        "mesh.boolean",
        &[
            "--operation",
            "difference",
            "--base.type",
            "box",
            "--base.size",
            "[1,2,3]",
            "--cutters.type",
            "cylinder",
            "--cutters.radius",
            "0.25",
            "--cutters.height",
            "4",
        ],
    )
    .unwrap();
    assert_eq!(native["base"]["type"], "box");
    assert_eq!(native["cutters"]["type"], "cylinder");
    assert_eq!(
        run_params(
            "mesh.remesh",
            &[
                "--object",
                "Hero",
                "--voxel_size_mm",
                "1.5",
                "--mode",
                "surface_nets",
                "--adaptivity",
                "0.25"
            ]
        )
        .unwrap(),
        json!({"object": "Hero", "voxel_size_mm": 1.5, "mode": "surface_nets", "adaptivity": 0.25})
    );
    assert_eq!(
        run_params(
            "mesh.boolean",
            &["--a", "A", "--b", "B", "--op", "smooth_union"]
        )
        .unwrap(),
        json!({"a": "A", "b": "B", "op": "smooth_union"})
    );
    assert_eq!(
        run_params("mesh.decimate", &["--object", "Hero", "--ratio", "0.5"]).unwrap(),
        json!({"object": "Hero", "ratio": 0.5})
    );
    assert_eq!(
        run_params(
            "mesh.decimate",
            &["--object", "Hero", "--target_tris", "12000"]
        )
        .unwrap(),
        json!({"object": "Hero", "target_tris": 12000})
    );
    for (name, tokens) in [
        (
            "mesh.remesh",
            vec!["--object", "Hero", "--voxel_size_mm", "0"],
        ),
        (
            "mesh.remesh",
            vec![
                "--object",
                "Hero",
                "--voxel_size_mm",
                "1",
                "--adaptivity",
                "1",
            ],
        ),
        ("mesh.boolean", vec!["--a", "A", "--b", "B", "--op", "xor"]),
        ("mesh.decimate", vec!["--object", "Hero"]),
        (
            "mesh.decimate",
            vec!["--object", "Hero", "--ratio", "0.5", "--target_tris", "10"],
        ),
    ] {
        let error = run_params(name, &tokens).expect_err("must reject");
        assert_eq!(
            error.code, "VALIDATION_ERROR",
            "{name} {tokens:?}: {error:?}"
        );
    }
    let error = run_params("mesh.decimate", &["--object", "Hero"]).unwrap_err();
    let hint = error.fix_hint.unwrap_or_default();
    assert!(
        hint.contains("--ratio") && hint.contains("--target_tris"),
        "{hint}"
    );
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
