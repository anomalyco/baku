//! Release notes must work without the checkout, a daemon or the network.
use semver::Version;
use serde_json::{Value, json};
use std::process::{Command, Output};

fn invoke(args: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    Command::new(ba_bin())
        .current_dir(dir.path())
        .arg("changelog")
        .args(args)
        .output()
        .unwrap()
}

fn text(args: &[&str]) -> String {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn error(args: &[&str]) -> String {
    let output = invoke(args);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let body: Value = serde_json::from_slice(&output.stderr).unwrap();
    body["error"]["message"].as_str().unwrap().into()
}

#[test]
fn offline_catalog_and_default_follow_the_build() {
    let all: Value = serde_json::from_str(&text(&["--all", "--json"])).unwrap();
    let list = text(&["--list"]);
    let versions: Vec<_> = list.lines().collect();
    assert_eq!(all["versions"], json!(versions));
    assert_eq!(all["current"], env!("BA_BUILD_VERSION"));
    assert!(versions.contains(&"0.6.1"));
    assert!(versions.contains(&"0.7.0"));
    let entries = all["entries"].as_array().unwrap();
    assert_eq!(entries.len(), versions.len());
    let mut expected = vec![];
    for (entry, version) in entries.iter().zip(&versions) {
        assert_eq!(entry["version"], *version);
        let source = std::fs::read_to_string(format!("../../changelog/{version}.md")).unwrap();
        assert_eq!(entry["markdown"], source);
        expected.push(source.trim_end_matches('\n').to_owned());
    }
    assert_eq!(text(&["--all"]).trim_end(), expected.join("\n\n"));
    let current = env!("BA_BUILD_VERSION");
    let default = if versions.contains(&current) && !current.starts_with("0.0.0-dev-") {
        current
    } else {
        versions[0]
    };
    assert_eq!(text(&[]), text(&["--version", default]));
    let single: Value = serde_json::from_str(&text(&["--json", "--pretty"])).unwrap();
    assert_eq!(single["entries"][0]["version"], default);
    assert_eq!(single["entries"].as_array().unwrap().len(), 1);
    assert_eq!(text(&["--help"]).lines().count(), 5);
}

#[test]
fn since_is_exclusive_and_accepts_tags_and_dev_builds() {
    let newer = text(&["--since", "0.6.1"]);
    assert_eq!(newer, text(&["--since", "v0.6.1"]));
    assert!(newer.contains("# Baku 0.7.0"));
    assert!(!newer.contains("# Baku 0.6.1"));
    assert_eq!(text(&["--since", "0.0.0-dev-39.2"]), text(&["--all"]));
    let latest = text(&["--list"]);
    assert_eq!(text(&["--since", latest.lines().next().unwrap()]), "");
    let notes: Value = serde_json::from_str(&text(&["--json", "--since", "0.6.1"])).unwrap();
    for entry in notes["entries"].as_array().unwrap() {
        assert!(
            Version::parse(entry["version"].as_str().unwrap()).unwrap() > Version::new(0, 6, 1)
        );
    }
}

#[test]
fn exact_release_and_explicit_preflight() {
    let notes = include_str!("../../../changelog/0.6.1.md");
    assert_eq!(text(&["--version", "v0.6.1"]).trim_end(), notes.trim_end());
    assert_eq!(text(&["--check", "0.7.0"]), "changelog/0.7.0.md: OK\n");
    assert!(error(&["--check", "9999.0.0"]).contains("Missing changelog/9999.0.0.md"));
    let unknown = error(&["--version", "9999.0.0"]);
    assert!(unknown.contains("Available versions:") && unknown.contains("0.6.1"));
    assert!(error(&["--since", "0.07.0"]).contains("Invalid version"));
    assert!(error(&["--check"]).contains("needs a version"));
    assert!(error(&["--list", "--all"]).contains("Choose one"));
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
