//! Regression guard: tests must never write the user's real config
//! (~/.config/baku/config.json). config.set / config.reset used to persist
//! by default, so spec_contract.rs once reset the machine's config to defaults on
//! every `cargo test --workspace`; the audit stays strict in case a call persists.
//!
//! Every test source (crates/*/tests, tear/src, tear/tests) that runs commands
//! and can persist a config (names config.set / config.reset, calls
//! persist_config, or dispatches every spec's examples) must point the config
//! somewhere private: set_config_path_override, a daemon `config_path`, BAKU_CONFIG,
//! XDG_CONFIG_HOME or `--config`. A file without one passes only if each of its
//! config.set / config.reset calls sends `"persist": false`.

use std::fs;
use std::path::{Path, PathBuf};

/// Ways a test reaches the config handlers: in-process, a daemon, a socket or a spawned binary.
const RUNS_COMMANDS: &[&str] = &["HandlerRegistry", "ba_daemon", "UnixStream"];

const ISOLATION: &[&str] = &[
    "set_config_path_override(Some",
    "config_path: Some(",
    "BAKU_CONFIG",
    "XDG_CONFIG_HOME",
    "\"--config\"",
    "Node::new(",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn tests_that_persist_config_isolate_the_config_path() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    for crate_dir in fs::read_dir(root.join("crates")).expect("read crates") {
        rust_files(
            &crate_dir.expect("crate dir").path().join("tests"),
            &mut files,
        );
    }
    rust_files(&root.join("tear/src"), &mut files);
    rust_files(&root.join("tear/tests"), &mut files);
    assert!(
        files.len() >= 80,
        "expected to audit at least 80 test files, found {}",
        files.len()
    );

    let mut offenders = Vec::new();
    for path in &files {
        let src = fs::read_to_string(path).expect("read test file");
        let code: Vec<&str> = src
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect();
        let text = code.join("\n");
        let sweeps_examples = text.contains("HandlerRegistry") && text.contains(".examples");
        // Spec-only validation (SpecRegistry) never reaches a handler.
        let spawns_non_cargo = text.match_indices("Command::new(").any(|(idx, _)| !text[idx..].starts_with("Command::new(env!(\"CARGO\"))"));
        let runs_commands = spawns_non_cargo || RUNS_COMMANDS.iter().any(|marker| text.contains(marker));
        let persists = runs_commands
            && (text.contains("\"config.set\"")
                || text.contains("\"config.reset\"")
                || text.contains("persist_config(")
                || sweeps_examples);
        if !persists || ISOLATION.iter().any(|marker| text.contains(marker)) {
            continue;
        }
        let name = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        if sweeps_examples || text.contains("persist_config(") {
            offenders.push(format!(
                "{name}: persists config without isolating its path"
            ));
            continue;
        }
        for (idx, line) in code.iter().enumerate() {
            if !(line.contains("\"config.set\"") || line.contains("\"config.reset\"")) {
                continue;
            }
            let call = code[idx..code.len().min(idx + 4)].join(" ");
            if !call.contains("\"persist\": false") {
                offenders.push(format!(
                    "{name}: {} without \"persist\": false",
                    line.trim()
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "tests would write the user's real config; use set_config_path_override, \
         BAKU_CONFIG or \"persist\": false:\n{}",
        offenders.join("\n")
    );
}
