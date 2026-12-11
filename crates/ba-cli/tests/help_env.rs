//! The help names only environment variables that exist: of the *_TIMEOUT_MS kind, only
//! BLENDER_AGENT_DEFAULT_TIMEOUT_MS (the env override of config default_timeout_ms, the script
//! budget). The boot and client timeouts are gone.

use std::process::Command;

fn ba(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ba"))
        .args(args)
        .env_remove("BLENDER_AGENT_SESSION")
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
        ("ba script --help".to_string(), ba(&["script", "--help"])),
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
        commands.iter().any(|command| command == "script.run"),
        "{commands:?}"
    );
    for command in &commands {
        pages.push((format!("ba {command} --help"), ba(&[command, "--help"])));
    }
    for (page, text) in &pages {
        for variable in timeout_variables(text) {
            assert_eq!(
                variable, "BLENDER_AGENT_DEFAULT_TIMEOUT_MS",
                "{page} names {variable}"
            );
        }
    }
}
