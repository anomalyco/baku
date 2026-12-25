//! The help names only environment variables that exist: of the *_TIMEOUT_MS kind, only
//! BAKU_DEFAULT_TIMEOUT_MS (the env override of config default_timeout_ms, the script
//! budget). The boot and client timeouts are gone.

use std::process::Command;

fn ba(args: &[&str]) -> String {
    let out = Command::new(ba_bin())
        .args(args)
        .env_remove("BAKU_SESSION")
        .output()
        .expect("run ba");
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn timeout_variables(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
        .filter(|word| word.ends_with("_TIMEOUT_MS"))
        .map(str::to_string)
        .collect()
}

#[test]
fn help_names_no_timeout_variable_but_the_script_budget() {
    let mut pages = vec![
        ("ba --help".to_string(), ba(&["--help"])),
        ("ba program.run --help".to_string(), ba(&["program.run", "--help"])),
    ];
    let commands: Vec<String> = ba(&["commands"])
        .split_whitespace()
        .filter(|word| {
            word.contains('.')
                && word
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c == '.' || c == '_')
        })
        .map(str::to_string)
        .collect();
    assert!(
        commands.iter().any(|command| command == "program.run"),
        "{commands:?}"
    );
    for command in &commands {
        pages.push((format!("ba {command} --help"), ba(&[command, "--help"])));
    }
    for (page, text) in &pages {
        for variable in timeout_variables(text) {
            assert_eq!(
                variable, "BAKU_DEFAULT_TIMEOUT_MS",
                "{page} names {variable}"
            );
        }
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
