//! T01 `cli_frontdoor`: black-box tests for the `ba` CLI front door.
//!
//! Exercises global flag grammar, typed-flag/JSON parameter validation, error
//! envelopes and exit codes, registry/describe/search/guide metadata, config
//! file/env/persist semantics, the task store switch, BPRF `ba diag`, runtime
//! isolation/tilde expansion/scratch pruning, the symlinked binary, daemon
//! lifecycle/auth, changelog/version, broken pipe, and offline `ba update`
//! validation safety. Every test compares real process behavior against an
//! independent model built in this file, using only the external `ba` and
//! `ba-daemon` binaries.
#![cfg(unix)]

use ba_tear_bb::locks::{process_alive, socket_path_for};
use ba_tear_bb::oracles::{image_diff, read_image};
use ba_tear_bb::{
    CmdOut, Daemon, DaemonOpts, ErrorCode, Sandbox, SandboxOpts, bb_property, has_legacy_ba_code,
    require_blood, require_gpu, run_command, wait_path_gone, wait_until_some,
};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use tear_pbt::prelude::*;

const TOKEN: &str = "t01-session-token";

fn as_refs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

fn socket_args<'a>(socket: &'a str, token: &'a str, args: &[&'a str]) -> Vec<&'a str> {
    let mut out = vec!["--socket", socket, "--token", token];
    out.extend_from_slice(args);
    out
}

fn cli_out(sb: &Sandbox, socket: &str, token: &str, args: &[&str]) -> CmdOut {
    sb.ba(&socket_args(socket, token, args))
        .unwrap_or_else(|e| panic!("spawn ba {args:?}: {e:#}"))
}

fn ok_json(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.json()
        .unwrap_or_else(|e| panic!("{prop}: stdout is not JSON: {e}\n{}", out.summary()))
}

fn error_envelope(out: &CmdOut, prop: &str) -> Value {
    out.assert_err(prop);
    out.assert_no_legacy_error_codes(prop);
    assert!(
        out.stdout.trim().is_empty(),
        "{prop}: an error path wrote to stdout\n{}",
        out.summary()
    );
    let v = out.err_json().unwrap_or_else(|e| {
        panic!("{prop}: stderr is not a JSON error envelope: {e}\n{}", out.summary())
    });
    assert_eq!(v["ok"], json!(false), "{prop}: envelope ok must be false: {v}");
    let err = &v["error"];
    assert!(err.is_object(), "{prop}: missing error object: {v}");
    assert!(
        err["code"].as_str().is_some_and(|c| !c.is_empty()),
        "{prop}: missing error.code: {v}"
    );
    assert!(
        err["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{prop}: missing error.message: {v}"
    );
    assert!(
        err["retryable"].is_boolean(),
        "{prop}: missing error.retryable: {v}"
    );
    if let Some(hint) = err.get("fix_hint") {
        assert!(
            hint.as_str().is_some_and(|h| !h.is_empty()),
            "{prop}: fix_hint must be a non-empty string: {v}"
        );
    }
    v
}

fn expect_error_code(out: &CmdOut, prop: &str, code: &str, exit: i32) -> Value {
    let env = error_envelope(out, prop);
    assert_eq!(
        out.code,
        Some(exit),
        "{prop}: expected exit {exit}\n{}",
        out.summary()
    );
    assert_eq!(
        env["error"]["code"],
        json!(code),
        "{prop}: expected error code {code}\n{}",
        out.summary()
    );
    env
}

fn write_config(sb: &Sandbox, text: &str) -> PathBuf {
    let path = sb.config_home.join("baku/config.json");
    fs::create_dir_all(path.parent().expect("config parent")).expect("create config dir");
    fs::write(&path, text).expect("write config");
    path
}

fn config_get(sb: &Sandbox, socket: &str, token: &str, prop: &str) -> Value {
    ok_json(&cli_out(sb, socket, token, &["config.get"]), prop)
}

fn wait_config<F>(sb: &Sandbox, socket: &str, token: &str, prop: &str, mut pred: F) -> Value
where
    F: FnMut(&Value) -> bool,
{
    wait_until_some(
        Duration::from_secs(5),
        Duration::from_millis(50),
        "config live reload",
        || {
            let got = config_get(sb, socket, token, prop);
            pred(&got).then_some(got)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e}"))
}

fn runtime_has_session_state(sb: &Sandbox) -> bool {
    for dir in ["sockets", "sessions", "scratch"] {
        let path = sb.runtime_dir.join(dir);
        let Ok(rd) = fs::read_dir(&path) else {
            continue;
        };
        for entry in rd.flatten() {
            if entry.path().is_file() {
                return true;
            }
        }
    }
    false
}

fn runtime_has_any_file(root: &Path) -> bool {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                return true;
            }
        }
    }
    false
}

fn dead_pid() -> u32 {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg("exit 0")
        .spawn()
        .expect("spawn short-lived sh");
    let pid = child.id();
    assert!(child.wait().expect("wait sh").success());
    pid
}

fn assert_broken_pipe_succeeds(sb: &Sandbox, args: &[&str], prop: &str) {
    let mut cmd = sb.ba_cmd();
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn ba for broken pipe");
    let mut stdout = child.stdout.take().expect("stdout pipe");
    let mut buf = [0u8; 32];
    let n = stdout.read(&mut buf).expect("read head of stdout");
    assert!(n > 0, "{prop}: ba produced no stdout for {args:?}");
    drop(stdout);
    let status = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(10),
        "ba exits after stdout pipe closed",
        || child.try_wait().ok().flatten(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e}"));
    let mut stderr = Vec::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_end(&mut stderr);
    }
    let text = String::from_utf8_lossy(&stderr);
    assert_eq!(
        status.code(),
        Some(0),
        "{prop}: broken pipe must be treated as success; stderr: {text}"
    );
    assert!(
        !text.contains("panicked at "),
        "{prop}: panic on broken pipe: {text}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-01-1: global flags anywhere, conflicts, value carriers, `--`
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_1_global_flags_positions_and_conflicts() {
    let sb = Sandbox::new("t01-globals").expect("sandbox");
    let rt = sb.root.join("flagrt");
    let rt_s = rt.to_string_lossy().into_owned();

    let bases: Vec<Vec<&str>> = vec![
        vec!["commands", "--json"],
        vec!["describe", "session.ping", "--json"],
        vec!["search", "render", "--json"],
        vec!["guide", "--list"],
        vec!["changelog", "--list"],
        vec!["--version"],
        vec!["--help"],
    ];
    let flags: Vec<Vec<String>> = vec![
        vec!["--pretty".into()],
        vec!["--session".into(), "hero".into()],
        vec!["--runtime-dir".into(), rt_s.clone()],
        vec!["--no-start".into()],
        vec!["--pretty=false".into()],
        vec!["--session=hero".into()],
    ];

    bb_property(
        "P-BB-01-1",
        10,
        gens::tuple((
            gens::usize_range(0..=bases.len() - 1),
            gens::usize_range(0..=12),
            gens::usize_range(0..=flags.len() - 1),
        )),
        |_cx, (base_idx, pos, flag_idx)| {
            let base = &bases[base_idx];
            let flag = &flags[flag_idx];
            let json_at = base.iter().position(|t| *t == "--json");
            let allowed: Vec<usize> = (0..=base.len())
                .filter(|p| json_at.is_none_or(|j| *p != j + 1))
                .collect();
            let at = allowed[pos % allowed.len()];
            let mut inserted: Vec<String> = base.iter().map(|s| (*s).to_owned()).collect();
            inserted.splice(at..at, flag.iter().cloned());
            let mut prepended: Vec<String> = flag.clone();
            prepended.extend(base.iter().map(|s| (*s).to_owned()));

            let out_a = sb.ba(&as_refs(&prepended)).expect("run prepended form");
            let out_b = sb.ba(&as_refs(&inserted)).expect("run inserted form");
            prop_assert_eq!(
                out_a.code,
                Some(0),
                "prepended form failed for base={base:?} flag={flag:?}: {}",
                out_a.summary()
            );
            prop_assert_eq!(
                out_b.code,
                Some(0),
                "inserted form at {at} failed for base={base:?} flag={flag:?}: {}",
                out_b.summary()
            );
            prop_assert!(
                out_a.stderr.is_empty() && out_b.stderr.is_empty(),
                "unexpected stderr for base={base:?} flag={flag:?}: {:?} / {:?}",
                out_a.stderr,
                out_b.stderr
            );
            prop_assert!(
                has_legacy_ba_code(&out_a.stdout).is_none()
                    && has_legacy_ba_code(&out_b.stdout).is_none(),
                "legacy diagnostic code for base={base:?} flag={flag:?}"
            );
            match serde_json::from_str::<Value>(out_a.stdout.trim()) {
                Ok(va) => match serde_json::from_str::<Value>(out_b.stdout.trim()) {
                    Ok(vb) => prop_assert_eq!(
                        va,
                        vb,
                        "JSON differs for base={base:?} flag={flag:?} at={at}"
                    ),
                    Err(e) => prop_assert!(
                        false,
                        "inserted form is not JSON ({e}) for base={base:?} flag={flag:?} at={at}: {}",
                        out_b.summary()
                    ),
                },
                Err(_) => prop_assert_eq!(
                    out_a.stdout,
                    out_b.stdout,
                    "text differs for base={base:?} flag={flag:?} at={at}"
                ),
            }
        },
    )
    .check();

    // Conflicting single-valued globals fail with PARSE_ERROR exit 2 and a hint.
    for (flag, a, b, redacted) in [
        ("--session", "alpha", "beta", false),
        ("--socket", "alpha", "beta", false),
        ("--runtime-dir", "alpha", "beta", false),
        ("--request-key", "key-a", "key-b", false),
        ("--idle-shutdown", "1", "2", false),
        ("--token", "SECRET_TOKEN_A", "SECRET_TOKEN_B", true),
    ] {
        let out = sb
            .ba(&[flag, a, flag, b, "commands", "--json"])
            .expect("run conflict");
        let env = expect_error_code(&out, "P-BB-01-1", "PARSE_ERROR", 2);
        let err = &env["error"];
        assert!(
            err["fix_hint"].as_str().is_some_and(|h| h.contains("only once")),
            "P-BB-01-1: conflict hint for {flag}: {env}"
        );
        assert!(
            err["message"].as_str().is_some_and(|m| m.contains("conflicting")),
            "P-BB-01-1: conflict message for {flag}: {env}"
        );
        if redacted {
            assert!(
                !out.stdout.contains(a)
                    && !out.stdout.contains(b)
                    && !out.stderr.contains(a)
                    && !out.stderr.contains(b),
                "P-BB-01-1: token values leaked in conflict error\n{}",
                out.summary()
            );
        }
    }

    // Identical repeated values are accepted; values never leak for --token.
    let dup = sb
        .ba(&[
            "--session", "dup", "--session", "dup", "--no-start", "--runtime-dir", rt_s.as_str(),
            "commands", "--json",
        ])
        .expect("duplicate session");
    let dup_json = ok_json(&dup, "P-BB-01-1");
    let base_cmds = ok_json(&sb.ba(&["commands", "--json"]).expect("base commands"), "P-BB-01-1");
    assert_eq!(dup_json, base_cmds, "P-BB-01-1: repeated identical global must be accepted");

    for flag in ["--session", "--socket", "--token", "--runtime-dir", "--request-key", "--idle-shutdown"] {
        let out = sb.ba(&[flag]).expect("missing global value");
        let env = expect_error_code(&out, "P-BB-01-1", "PARSE_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains("expects a value")),
            "P-BB-01-1: missing value message for {flag}: {env}"
        );
    }
    for flag in ["--session", "--socket", "--runtime-dir", "--request-key", "--idle-shutdown"] {
        let out = sb.ba(&[flag, "", "commands", "--json"]).expect("empty global value");
        let env = expect_error_code(&out, "P-BB-01-1", "PARSE_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains("must not be empty")),
            "P-BB-01-1: empty value message for {flag}: {env}"
        );
    }
    let tok_empty = sb.ba(&["--token", "", "--version"]).expect("empty token");
    tok_empty.assert_ok("P-BB-01-1");

    let bad_idle = sb.ba(&["--idle-shutdown", "abc", "--version"]).expect("bad idle");
    let env = expect_error_code(&bad_idle, "P-BB-01-1", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("non-negative seconds")),
        "P-BB-01-1: idle-shutdown message: {env}"
    );

    // Backend conflicts: flags and environment.
    for args in [
        vec!["--daemon", "--native", "--version"],
        vec!["--daemon", "--native-strict", "--version"],
    ] {
        let out = sb.ba(&args).expect("backend conflict");
        let env = expect_error_code(&out, "P-BB-01-1", "PARSE_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains("cannot combine --daemon")),
            "P-BB-01-1: backend conflict message: {env}"
        );
        assert!(
            env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("BA_DAEMON=1")),
            "P-BB-01-1: backend conflict hint: {env}"
        );
    }
    for (args, env_key) in [
        (vec!["--daemon", "--version"], "BA_NATIVE"),
        (vec!["--native", "--version"], "BA_DAEMON"),
    ] {
        let out = sb.ba_env(&args, &[(env_key, Some("1"))]).expect("env conflict");
        let env = expect_error_code(&out, "P-BB-01-1", "PARSE_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains("cannot combine --daemon")),
            "P-BB-01-1: env backend conflict: {env}"
        );
    }

    // A command parameter placed before the command is named in details.
    let misplaced = sb.ba(&["--init_gpu", "session.ping"]).expect("misplaced flag");
    let env = expect_error_code(&misplaced, "P-BB-01-1", "PARSE_ERROR", 2);
    assert_eq!(env["error"]["details"]["flag"], json!("--init_gpu"));
    assert_eq!(env["error"]["details"]["command"], json!("session.ping"));
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("after the command name")),
        "P-BB-01-1: misplaced hint: {env}"
    );
    let unknown_global = sb.ba(&["--not-a-flag", "commands"]).expect("unknown global");
    let env = expect_error_code(&unknown_global, "P-BB-01-1", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("unknown global flag '--not-a-flag'")),
        "P-BB-01-1: unknown global message: {env}"
    );

    // --request-key rules.
    let bad_key = sb.ba(&["--request-key", "bad key", "session.ping"]).expect("bad request key");
    let env = expect_error_code(&bad_key, "P-BB-01-1", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("printable ASCII")),
        "P-BB-01-1: request-key validation: {env}"
    );
    let long_key = "a".repeat(200);
    let bad_long = sb
        .ba(&["--request-key", long_key.as_str(), "commands"])
        .expect("long request key");
    expect_error_code(&bad_long, "P-BB-01-1", "VALIDATION_ERROR", 2);
    let wrong_cmd = sb
        .ba(&["--request-key", "open-1", "commands", "--json"])
        .expect("request-key wrong command");
    let env = expect_error_code(&wrong_cmd, "P-BB-01-1", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("--request-key applies to session.open and session.reset")),
        "P-BB-01-1: request-key scope message: {env}"
    );

    // Value carriers: the token after --json/--file/-f is never scanned as a global.
    let json_carrier = sb
        .ba(&["--no-start", "config.get", "--json", "--pretty"])
        .expect("--json carrier");
    let env = expect_error_code(&json_carrier, "P-BB-01-1", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("--json: invalid JSON")),
        "P-BB-01-1: --json must consume the next token: {env}"
    );
    let file_carrier = sb
        .ba(&["--no-start", "config.get", "--file", "--session"])
        .expect("--file carrier");
    let env = expect_error_code(&file_carrier, "P-BB-01-1", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["details"]["parameter"], json!("file"));
    assert!(
        env["error"]["params"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("params.file"))),
        "P-BB-01-1: --file carrier params: {env}"
    );
    let short_f = sb
        .ba(&["--no-start", "config.get", "-f", "--pretty"])
        .expect("-f carrier");
    let env = expect_error_code(&short_f, "P-BB-01-1", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["details"]["parameter"], json!("pretty"));
    let json_before_cmd = sb.ba(&["--json", "{}", "config.get"]).expect("--json before command");
    let env = expect_error_code(&json_before_cmd, "P-BB-01-1", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("unknown global flag '--json'")),
        "P-BB-01-1: misplaced --json: {env}"
    );

    // `--` stops global extraction.
    let after_dash = sb.ba(&["--", "--version"]).expect("-- --version");
    let env = expect_error_code(&after_dash, "P-BB-01-1", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["details"]["command"], json!("--version"));
    let dash_cmd = sb
        .ba(&["--session", "a", "--", "commands", "--json"])
        .expect("-- before command");
    assert_eq!(ok_json(&dash_cmd, "P-BB-01-1"), base_cmds);
    let dash_global = sb
        .ba(&["--", "commands", "--session"])
        .expect("-- stops globals");
    let env = expect_error_code(&dash_global, "P-BB-01-1", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("unknown flag '--session'")),
        "P-BB-01-1: token after -- must not be a global: {env}"
    );

    // Session from environment: --session > BAKU_SESSION > default.
    let from_env = sb
        .ba_env(&["--no-start", "session.info"], &[("BAKU_SESSION", Some("envsess"))])
        .expect("env session");
    let env = expect_error_code(&from_env, "P-BB-01-1", "NOT_FOUND", 3);
    assert_eq!(env["error"]["details"]["session"], json!("envsess"));
    let cli_wins = sb
        .ba_env(
            &["--session", "cli", "--no-start", "session.info"],
            &[("BAKU_SESSION", Some("envsess"))],
        )
        .expect("cli session wins");
    let env = expect_error_code(&cli_wins, "P-BB-01-1", "NOT_FOUND", 3);
    assert_eq!(env["error"]["details"]["session"], json!("cli"));
    let empty_env = sb
        .ba_env(&["--no-start", "session.info"], &[("BAKU_SESSION", Some(""))])
        .expect("empty env session");
    let env = expect_error_code(&empty_env, "P-BB-01-1", "NOT_FOUND", 3);
    assert_eq!(env["error"]["details"]["session"], json!("default"));
}

#[test]
fn p_bb_01_1_global_flag_conflict_property() {
    let sb = Sandbox::new("t01-conflict-prop").expect("sandbox");
    let flags: [(&str, [&str; 3], [&str; 3]); 6] = [
        ("--session", ["alpha", "hero", "shot"], ["beta", "other", "dup"]),
        ("--socket", ["alpha", "hero", "shot"], ["beta", "other", "dup"]),
        ("--token", ["alpha", "hero", "shot"], ["beta", "other", "dup"]),
        (
            "--runtime-dir",
            ["alpha", "hero", "shot"],
            ["beta", "other", "dup"],
        ),
        (
            "--request-key",
            ["alpha", "hero", "shot"],
            ["beta", "other", "dup"],
        ),
        ("--idle-shutdown", ["1", "2", "3"], ["4", "5", "6"]),
    ];
    bb_property(
        "P-BB-01-1",
        10,
        gens::tuple((
            gens::usize_range(0..=flags.len() - 1),
            gens::usize_range(0..=2),
            gens::usize_range(0..=2),
            gens::bool(),
        )),
        |_cx, (flag_idx, va_idx, vb_idx, after_command)| {
            let (flag, va_values, vb_values) = flags[flag_idx];
            let va = va_values[va_idx];
            let vb = vb_values[vb_idx];
            let mut args: Vec<&str> = Vec::new();
            if after_command {
                args.push("commands");
                args.push(flag);
                args.push(va);
                args.push(flag);
                args.push(vb);
                args.push("--json");
            } else {
                args.extend([flag, va, flag, vb, "commands", "--json"]);
            }
            let out = sb.ba(&args).expect("run conflicting globals");
            prop_assert_eq!(
                out.code,
                Some(2),
                "conflict must exit 2 for {args:?}: {}",
                out.summary()
            );
            prop_assert!(out.stdout.trim().is_empty(), "error stdout for {args:?}: {}", out.summary());
            prop_assert!(
                !out.stderr.contains("panicked at "),
                "panic for {args:?}: {}",
                out.summary()
            );
            prop_assert!(
                has_legacy_ba_code(&out.stderr).is_none(),
                "legacy code for {args:?}: {}",
                out.summary()
            );
            let parsed = serde_json::from_str::<Value>(out.stderr.trim());
            prop_assert!(
                parsed.is_ok(),
                "non-JSON error envelope for {args:?}: {}",
                out.summary()
            );
            if let Ok(v) = parsed {
                prop_assert_eq!(v["ok"].as_bool(), Some(false), "envelope for {args:?}: {v}");
                prop_assert_eq!(
                    v["error"]["code"].as_str(),
                    Some("PARSE_ERROR"),
                    "code for {args:?}: {v}"
                );
                prop_assert_eq!(
                    v["error"]["retryable"].as_bool(),
                    Some(false),
                    "retryable for {args:?}: {v}"
                );
                prop_assert!(
                    v["error"]["fix_hint"]
                        .as_str()
                        .is_some_and(|h| h.contains("only once")),
                    "hint for {args:?}: {v}"
                );
                if flag == "--token" {
                    prop_assert!(
                        !out.stderr.contains(va) && !out.stderr.contains(vb),
                        "token values leaked for {args:?}: {}",
                        out.summary()
                    );
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-01-2: parameter validation hints, typed flags vs JSON, schema.*
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_2_param_validation_hints() {
    let sb = Sandbox::new("t01-params").expect("sandbox");

    let missing_query = sb
        .ba(&["--no-start", "--session", "iso", "schema.search"])
        .expect("schema.search missing query");
    let env = expect_error_code(&missing_query, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("params.query: missing required parameter")),
        "P-BB-01-2: missing query message: {env}"
    );
    assert_eq!(env["error"]["details"]["command"], json!("schema.search"));
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("Pass --query VALUE")),
        "P-BB-01-2: missing query hint: {env}"
    );
    assert_eq!(env["error"]["params"], json!(["params.query"]));

    let range = sb
        .ba(&["--no-start", "--session", "iso", "config.set", "--gpu_slots", "99"])
        .expect("range error");
    let env = expect_error_code(&range, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("99 > maximum 64")),
        "P-BB-01-2: range message: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("--gpu_slots")),
        "P-BB-01-2: range hint names the flag: {env}"
    );
    assert_eq!(env["error"]["params"], json!(["params.gpu_slots"]));

    let enum_bad = sb
        .ba(&["--no-start", "--session", "iso", "config.set", "--log_level", "loud"])
        .expect("enum error");
    let env = expect_error_code(&enum_bad, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("'loud' is not an allowed value")),
        "P-BB-01-2: enum message: {env}"
    );
    let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("Allowed values for --log_level") && hint.contains("\"debug\""),
        "P-BB-01-2: enum hint lists allowed values: {env}"
    );

    let hyphen = sb
        .ba(&["--no-start", "--session", "iso", "config.set", "--log-level", "debug"])
        .expect("hyphenated flag");
    let env = expect_error_code(&hyphen, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("snake_case") && m.contains("log_level")),
        "P-BB-01-2: hyphenated flag message: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("--log_level")),
        "P-BB-01-2: hyphenated flag hint: {env}"
    );

    let unknown_flag = sb
        .ba(&["--no-start", "--session", "iso", "config.set", "--gpuslots", "4"])
        .expect("unknown param");
    let env = expect_error_code(&unknown_flag, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("params.gpuslots")),
        "P-BB-01-2: unknown param message: {env}"
    );
    assert!(
        env["error"]["details"]["available"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("gpu_slots"))),
        "P-BB-01-2: unknown param lists accepted params: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("--gpuslots") && h.contains("gpu_slots")),
        "P-BB-01-2: unknown param hint: {env}"
    );

    let json_unknown = sb
        .ba(&["--no-start", "--session", "iso", "config.get", "--json", "{\"bogus\":1}"])
        .expect("unknown json key");
    let env = expect_error_code(&json_unknown, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["params"], json!(["params.bogus"]));
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("--bogus")),
        "P-BB-01-2: unknown json hint: {env}"
    );

    // Multiple --json occurrences deep-merge in argv order.
    let merged = sb
        .ba(&[
            "--no-start", "--session", "iso", "config.get", "--json", "{\"bogus\":1}", "--json",
            "{\"other\":2}",
        ])
        .expect("merged json");
    let env = expect_error_code(&merged, "P-BB-01-2", "VALIDATION_ERROR", 2);
    let errors = env["error"]["details"]["errors"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        errors.iter().any(|v| v.as_str().is_some_and(|s| s.contains("params.bogus")))
            && errors.iter().any(|v| v.as_str().is_some_and(|s| s.contains("params.other"))),
        "P-BB-01-2: repeated --json must deep-merge: {env}"
    );

    let params_file = sb.write_file("params.json", b"{\"bogus\":1}").expect("params file");
    let at_file = sb
        .ba(&[
            "--no-start", "--session", "iso", "config.get", "--json", &format!("@{}", params_file.display()),
        ])
        .expect("@file json");
    let env = expect_error_code(&at_file, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["params"], json!(["params.bogus"]));

    let from_stdin = sb
        .ba_stdin(
            &["--no-start", "--session", "iso", "config.get", "--json", "-"],
            b"{\"bogus\":1}",
        )
        .expect("stdin json");
    let env = expect_error_code(&from_stdin, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["params"], json!(["params.bogus"]));

    let missing_file = sb
        .ba(&["--no-start", "--session", "iso", "config.get", "--json", "@/no/such/params.json"])
        .expect("@missing json");
    let env = expect_error_code(&missing_file, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("failed to read --json file")),
        "P-BB-01-2: missing @file message: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("exists and is readable")),
        "P-BB-01-2: missing @file hint: {env}"
    );

    // Typed flags override --json per key wherever they stand; the override is
    // locally valid so the only failure is the absent daemon.
    for args in [
        vec![
            "--no-start", "--session", "iso", "config.set", "--json", "{\"gpu_slots\":99}",
            "--gpu_slots", "4",
        ],
        vec![
            "--no-start", "--session", "iso", "config.set", "--gpu_slots", "4", "--json",
            "{\"gpu_slots\":99}",
        ],
    ] {
        let out = sb.ba(&args).expect("typed override");
        let env = expect_error_code(&out, "P-BB-01-2", "CONNECTION_ERROR", 1);
        assert_eq!(env["error"]["retryable"], json!(true));
    }

    assert!(
        !runtime_has_session_state(&sb),
        "P-BB-01-2: local validation/connection failures must not create session state"
    );

    // Generated invalid config.set values are always rejected locally with a hint.
    let invalid: &[(&str, &str)] = &[
        ("log_level", "\"loud\""),
        ("log_level", "\"INFO\""),
        ("gpu_slots", "65"),
        ("gpu_slots", "-1"),
        ("default_timeout_ms", "0"),
        ("default_timeout_ms", "86400001"),
        ("default_engine", "\"EEVEE\""),
        ("cycles_device", "\"VULKAN\""),
        ("gpu_min_free_mib", "-1"),
        ("file_rollback_max_bytes", "1099511627777"),
        ("gpu_priority", "{\"a\":101}"),
        ("tasks", "\"yes\""),
        ("gpu", "2"),
    ];
    bb_property(
        "P-BB-01-2",
        12,
        gens::usize_range(0..=invalid.len() - 1),
        |_cx, idx| {
            let (key, value) = invalid[idx];
            let payload = format!("{{\"{key}\": {value}}}");
            let out = sb
                .ba(&[
                    "--no-start", "--session", "iso", "config.set", "--json", payload.as_str(),
                ])
                .expect("invalid config value");
            prop_assert_eq!(
                out.code,
                Some(2),
                "invalid {key}={value} must exit 2: {}",
                out.summary()
            );
            prop_assert!(out.stdout.trim().is_empty(), "error stdout: {}", out.summary());
            prop_assert!(
                !out.stderr.contains("panicked at ") && has_legacy_ba_code(&out.stderr).is_none(),
                "panic/legacy for {key}={value}: {}",
                out.summary()
            );
            let parsed = serde_json::from_str::<Value>(out.stderr.trim());
            prop_assert!(parsed.is_ok(), "non-JSON error for {key}={value}: {}", out.summary());
            if let Ok(v) = parsed {
                prop_assert_eq!(v["error"]["code"].as_str(), Some("VALIDATION_ERROR"));
                prop_assert!(
                    v["error"]["message"].as_str().is_some_and(|m| m.contains(key)),
                    "message for {key}={value} must name the key: {v}"
                );
                prop_assert!(
                    v["error"]["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
                    "missing hint for {key}={value}: {v}"
                );
            }
        },
    )
    .check();
    assert!(
        !runtime_has_session_state(&sb),
        "P-BB-01-2: rejected config values must never reach or start a daemon"
    );
}

#[test]
fn p_bb_01_2_typed_flags_match_json_daemon() {
    let sb = Sandbox::new("t01-typed").expect("sandbox");
    let cfg_path = sb.config_home.join("baku/config.json");
    assert!(!cfg_path.exists(), "fresh sandbox config starts absent");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("typed").token(TOKEN)).expect("daemon");
    let sock = daemon.socket().to_string_lossy().into_owned();

    // persist:false writes nothing.
    let out = cli_out(&sb, &sock, TOKEN, &["config.set", "--gpu_slots", "3"]);
    let v = ok_json(&out, "P-BB-01-2");
    assert_eq!(v["updated"], json!(["gpu_slots"]));
    assert_eq!(v["persisted"], json!(false));
    assert_eq!(v["path"], Value::Null);
    assert_eq!(v["bytes"], Value::Null);
    assert_eq!(v["persist_error"], Value::Null);
    assert_eq!(v["config"]["gpu_slots"], json!(3));
    assert!(!cfg_path.exists(), "P-BB-01-2: persist:false must not write the config file");

    // Typed flags and --json produce the same effective config.
    bb_property(
        "P-BB-01-2",
        6,
        gens::tuple((
            gens::constant_from(vec!["trace", "debug", "info", "warn", "error"]),
            gens::u8_range(1..=8),
            gens::u32_range(1000..=9000),
        )),
        |_cx, (level, slots, ms)| {
            let slots_s = slots.to_string();
            let ms_s = ms.to_string();
            let typed = cli_out(
                &sb,
                &sock,
                TOKEN,
                &[
                    "config.set",
                    "--log_level",
                    level,
                    "--gpu_slots",
                    &slots_s,
                    "--default_timeout_ms",
                    &ms_s,
                ],
            );
            prop_assert_eq!(
                typed.code,
                Some(0),
                "typed config.set failed: {}",
                typed.summary()
            );
            let tv = typed.json().expect("typed JSON");
            prop_assert_eq!(tv["config"]["log_level"].as_str(), Some(level));
            prop_assert_eq!(tv["config"]["gpu_slots"].as_u64(), Some(u64::from(slots)));
            prop_assert_eq!(tv["config"]["default_timeout_ms"].as_u64(), Some(u64::from(ms)));

            let payload = json!({
                "log_level": level,
                "gpu_slots": slots,
                "default_timeout_ms": ms,
            })
            .to_string();
            let via_json = cli_out(&sb, &sock, TOKEN, &["config.set", "--json", payload.as_str()]);
            prop_assert_eq!(
                via_json.code,
                Some(0),
                "--json config.set failed: {}",
                via_json.summary()
            );
            let jv = via_json.json().expect("json JSON");
            prop_assert_eq!(jv["config"], tv["config"], "typed flags and --json must agree");

            let got = config_get(&sb, &sock, TOKEN, "P-BB-01-2");
            prop_assert_eq!(got["config"]["log_level"].as_str(), Some(level));
            prop_assert_eq!(got["config"]["gpu_slots"].as_u64(), Some(u64::from(slots)));
            prop_assert_eq!(got["config"]["default_timeout_ms"].as_u64(), Some(u64::from(ms)));
        },
    )
    .check();

    // Typed flag overrides an invalid value in --json in either order.
    for args in [
        vec![
            "config.set", "--json", "{\"gpu_slots\":99}", "--gpu_slots", "4",
        ],
        vec![
            "config.set", "--gpu_slots", "4", "--json", "{\"gpu_slots\":99}",
        ],
    ] {
        let out = cli_out(&sb, &sock, TOKEN, &args);
        let v = ok_json(&out, "P-BB-01-2");
        assert_eq!(v["config"]["gpu_slots"], json!(4), "P-BB-01-2: typed override: {v}");
    }

    daemon.finish().expect("daemon finish");
}

#[test]
fn p_bb_01_2_schema_search_describe_daemon() {
    let sb = Sandbox::new("t01-schema").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("schema").token(TOKEN)).expect("daemon");
    let sock = daemon.socket().to_string_lossy().into_owned();

    let out = cli_out(
        &sb,
        &sock,
        TOKEN,
        &[
            "schema.search",
            "--json",
            "{\"query\":\"ShaderNodeBsdfPrincipled\",\"limit\":5}",
        ],
    );
    let v = ok_json(&out, "P-BB-01-2");
    assert_eq!(v["query"], json!("ShaderNodeBsdfPrincipled"));
    assert_eq!(v["category"], json!("all"));
    assert!(v["blender_version"].as_str().is_some_and(|s| !s.is_empty()));
    let items = v["items"].as_array().expect("items");
    assert!(!items.is_empty() && items.len() <= 5, "P-BB-01-2: limit respected: {v}");
    assert_eq!(items[0]["id"], json!("ShaderNodeBsdfPrincipled"));
    assert_eq!(items[0]["kind"], json!("shader_node"));
    assert!(items[0]["sockets_preview"]["inputs"].is_array(), "sockets preview: {}", items[0]);
    let total = v["total_matches"].as_u64().expect("total_matches");
    assert!(total >= items.len() as u64);

    let mods = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &[
                "schema.search",
                "--json",
                "{\"query\":\"subdivision\",\"category\":\"modifier\",\"limit\":3}",
            ],
        ),
        "P-BB-01-2",
    );
    let mod_items = mods["items"].as_array().expect("modifier items");
    assert!(!mod_items.is_empty() && mod_items.len() <= 3, "modifier filter: {mods}");
    for item in mod_items {
        assert_eq!(item["kind"], json!("modifier"), "P-BB-01-2: kind filter: {item}");
    }

    let all_ops = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &[
                "schema.search",
                "--json",
                "{\"query\":\"select\",\"category\":\"operator\",\"limit\":100}",
            ],
        ),
        "P-BB-01-2",
    );
    let headless = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &[
                "schema.search",
                "--json",
                "{\"query\":\"select\",\"category\":\"operator\",\"limit\":100,\"headless_only\":true}",
            ],
        ),
        "P-BB-01-2",
    );
    assert!(
        headless["total_matches"].as_u64().unwrap_or(u64::MAX)
            < all_ops["total_matches"].as_u64().unwrap_or(0),
        "P-BB-01-2: headless_only narrows operators: all={} headless={}",
        all_ops["total_matches"],
        headless["total_matches"]
    );
    for item in headless["items"].as_array().expect("headless items") {
        assert_eq!(item["headless_safe"], json!(true), "P-BB-01-2: headless item: {item}");
    }

    let none = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &["schema.search", "--json", "{\"query\":\"zzqqxx\"}"],
        ),
        "P-BB-01-2",
    );
    assert_eq!(none["total_matches"], json!(0));
    assert_eq!(none["items"], json!([]));

    let invalid_query = cli_out(
        &sb,
        &sock,
        TOKEN,
        &["schema.search", "--json", "{\"query\":\"  ...  \"}"],
    );
    expect_error_code(&invalid_query, "P-BB-01-2", "VALIDATION_ERROR", 2);

    let object = ok_json(
        &cli_out(&sb, &sock, TOKEN, &["schema.describe", "--json", "{\"id\":\"Object\"}"]),
        "P-BB-01-2",
    );
    assert_eq!(object["kind"], json!("struct"));
    assert_eq!(object["id"], json!("Object"));
    assert_eq!(object["base"], json!("ID"));
    assert!(
        object["properties"]
            .as_array()
            .is_some_and(|a| a.iter().any(|p| p["name"] == "location")),
        "P-BB-01-2: Object properties include location: {object}"
    );
    assert!(
        object["functions"].as_array().is_some_and(|a| !a.is_empty()),
        "P-BB-01-2: Object functions nonempty"
    );
    assert!(object["description"].as_str().is_some_and(|s| !s.is_empty()));

    let mesh = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &["schema.describe", "--json", "{\"id\":\"mesh\",\"kind\":\"struct\"}"],
        ),
        "P-BB-01-2",
    );
    assert_eq!(mesh["id"], json!("Mesh"));
    assert!(mesh["properties"].as_array().is_some_and(|a| !a.is_empty()));

    let node = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &["schema.describe", "--json", "{\"id\":\"ShaderNodeBsdfPrincipled\"}"],
        ),
        "P-BB-01-2",
    );
    assert_eq!(node["kind"], json!("shader_node"));
    assert!(
        node["inputs"]
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == "Base Color")),
        "P-BB-01-2: Principled inputs include Base Color"
    );

    let modifier = ok_json(
        &cli_out(
            &sb,
            &sock,
            TOKEN,
            &["schema.describe", "--json", "{\"id\":\"SubsurfModifier\"}"],
        ),
        "P-BB-01-2",
    );
    assert_eq!(modifier["kind"], json!("modifier"));

    let unknown = cli_out(
        &sb,
        &sock,
        TOKEN,
        &["schema.describe", "--json", "{\"id\":\"SubsurfModifer\"}"],
    );
    let env = expect_error_code(&unknown, "P-BB-01-2", "NOT_FOUND", 3);
    assert!(
        env["error"]["details"]["suggestions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("SubsurfModifier"))),
        "P-BB-01-2: unknown id suggests SubsurfModifier: {env}"
    );
    let wrong_kind = cli_out(
        &sb,
        &sock,
        TOKEN,
        &[
            "schema.describe", "--json", "{\"id\":\"SubsurfModifier\",\"kind\":\"operator\"}",
        ],
    );
    let env = expect_error_code(&wrong_kind, "P-BB-01-2", "NOT_FOUND", 3);
    assert_eq!(env["error"]["details"]["detected_kind"], json!("modifier"));

    let bad_kind = cli_out(
        &sb,
        &sock,
        TOKEN,
        &["schema.describe", "--json", "{\"id\":\"Object\",\"kind\":\"widget\"}"],
    );
    let env = expect_error_code(&bad_kind, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("kind")),
        "P-BB-01-2: bad kind message: {env}"
    );

    let missing_id = sb
        .ba(&["--no-start", "--session", "iso", "schema.describe"])
        .expect("schema.describe missing id");
    let env = expect_error_code(&missing_id, "P-BB-01-2", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("params.id: missing required parameter")),
        "P-BB-01-2: missing id message: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("Pass --id VALUE")),
        "P-BB-01-2: missing id hint: {env}"
    );

    daemon.finish().expect("daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-01-3 / P-BB-01-4: error envelope, exit codes, arbitrary argv
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_3_error_envelope_exit_codes() {
    let sb = Sandbox::new("t01-envelope").expect("sandbox");

    // exit 0 success, no legacy codes.
    let ok = sb.ba(&["commands", "--json"]).expect("commands");
    ok_json(&ok, "P-BB-01-3");

    // exit 1: missing session with --no-start is a retryable CONNECTION_ERROR.
    let conn = sb
        .ba(&["--no-start", "--session", "missing", "session.ping"])
        .expect("no-start ping");
    let env = expect_error_code(&conn, "P-BB-01-3", "CONNECTION_ERROR", 1);
    assert_eq!(env["error"]["retryable"], json!(true));
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("daemon start")),
        "P-BB-01-3: connection hint: {env}"
    );

    // exit 2: parse, validation, unknown command, auth (daemon below).
    let unknown = sb.ba(&["nosuch.command"]).expect("unknown command");
    let env = expect_error_code(&unknown, "P-BB-01-3", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["retryable"], json!(false));
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("ba commands")),
        "P-BB-01-3: unknown command hint: {env}"
    );
    let parse = sb.ba(&["--session", "a", "--session", "b", "commands"]).expect("parse error");
    let env = expect_error_code(&parse, "P-BB-01-3", "PARSE_ERROR", 2);
    assert_eq!(env["error"]["retryable"], json!(false));
    let validation = sb
        .ba(&["--no-start", "--session", "iso", "config.set", "--gpu_slots", "99"])
        .expect("validation error");
    let env = expect_error_code(&validation, "P-BB-01-3", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["params"], json!(["params.gpu_slots"]));
    assert_eq!(env["error"]["retryable"], json!(false));

    // exit 3: NOT_FOUND from a read-only session query and from diag.
    let not_found = sb
        .ba(&["--no-start", "--session", "ghost", "session.info"])
        .expect("session.info missing");
    let env = expect_error_code(&not_found, "P-BB-01-3", "NOT_FOUND", 3);
    assert_eq!(env["error"]["retryable"], json!(false));
    assert_eq!(env["error"]["details"]["running"], json!(false));
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| h.contains("Read-only session queries never start a daemon")),
        "P-BB-01-3: not-found hint: {env}"
    );
    let diag_missing = sb
        .ba(&["diag", "/no/such/file.bperf"])
        .expect("diag missing path");
    let env = expect_error_code(&diag_missing, "P-BB-01-3", "NOT_FOUND", 3);
    assert_eq!(env["error"]["retryable"], json!(false));

    // Daemon-backed mappings: AUTH_ERROR (2), INVALID_STATE (5), check-failed (6).
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("err").token(TOKEN)).expect("daemon");
    let sock = daemon.socket().to_string_lossy().into_owned();

    let wrong_token = cli_out(&sb, &sock, "wrong-token", &["session.ping"]);
    let env = expect_error_code(&wrong_token, "P-BB-01-3", "AUTH_ERROR", 2);
    assert_eq!(env["error"]["retryable"], json!(false));

    let init_gpu = cli_out(&sb, &sock, TOKEN, &["session.ping", "--json", "{\"init_gpu\":true}"]);
    let env = expect_error_code(&init_gpu, "P-BB-01-3", "INVALID_STATE", 5);
    assert_eq!(env["error"]["retryable"], json!(false));
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("init_gpu")),
        "P-BB-01-3: invalid state message: {env}"
    );
    assert!(
        env["error"]["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
        "P-BB-01-3: invalid state hint: {env}"
    );

    // A check that ran and failed prints its result and exits 6.
    let positions = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
    ];
    let indices = vec![
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6,
        3, 0, 4, 3, 4, 7,
    ];
    for (name, shift) in [("ClipA", 0.0f64), ("ClipB", 0.5f64)] {
        let shifted: Vec<f64> = positions
            .iter()
            .enumerate()
            .map(|(i, v)| if i.is_multiple_of(3) { *v + shift } else { *v })
            .collect();
        let payload = json!({
            "name": name,
            "positions": shifted,
            "indices": indices,
        })
        .to_string();
        let out = cli_out(&sb, &sock, TOKEN, &["mesh.from_buffers", "--json", payload.as_str()]);
        let v = ok_json(&out, "P-BB-01-3");
        assert_eq!(v["object"], json!(name), "P-BB-01-3: mesh.from_buffers result: {v}");
        assert_eq!(v["vertices"], json!(8));
        assert_eq!(v["triangles"], json!(12));
    }
    let lint = cli_out(
        &sb,
        &sock,
        TOKEN,
        &[
            "scene.lint",
            "--json",
            "{\"include_static\":true,\"fail_on\":\"error\"}",
        ],
    );
    lint.assert_no_panic("P-BB-01-3");
    lint.assert_no_legacy_error_codes("P-BB-01-3");
    assert_eq!(
        lint.code,
        Some(6),
        "P-BB-01-3: failed check must exit 6\n{}",
        lint.summary()
    );
    assert!(lint.stderr.trim().is_empty(), "P-BB-01-3: check result writes no stderr: {}", lint.stderr);
    let lv = lint
        .json()
        .unwrap_or_else(|e| panic!("P-BB-01-3: check-failed stdout not JSON: {e}"));
    assert_eq!(lv["ok"], json!(false), "P-BB-01-3: check result ok=false: {lv}");
    assert!(
        lv["errors"].as_u64().is_some_and(|n| n >= 1),
        "P-BB-01-3: overlapping meshes must report an error: {lv}"
    );
    assert!(
        lv["findings"].as_array().is_some_and(|a| !a.is_empty()),
        "P-BB-01-3: findings array populated: {lv}"
    );

    daemon.finish().expect("daemon finish");
}

const ARGV_ATOMS: &[&str] = &[
    "--session",
    "s",
    "--token",
    "tok",
    "--pretty",
    "--no-start",
    "--daemon",
    "--native",
    "--json",
    "{}",
    "--json=1",
    "--",
    "-",
    "commands",
    "describe",
    "search",
    "guide",
    "changelog",
    "--version",
    "--help",
    "--bogus",
    "x",
    "é",
    "--file",
    "-f",
    "@missing",
    "--session=",
    "--pretty=false",
    "--runtime-dir",
    "--request-key",
    "abc",
    "--idle-shutdown",
    "0",
    "nosuch.cmd",
];

/// Mirrors the global-flag parsing enough to tell whether argv invokes `ba search`
/// and whether that command saw `--json`. Returns None for any other command/parse path.
fn search_argv_shape(argv: &[&str]) -> Option<bool> {
    let mut command: Option<&str> = None;
    let mut rest: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i];
        if arg == "--" {
            if command.is_some() {
                rest.push("--");
                rest.extend_from_slice(&argv[i + 1..]);
            } else if let Some(&cmd) = argv.get(i + 1) {
                command = Some(cmd);
                rest.extend_from_slice(&argv[i + 2..]);
            }
            break;
        }
        if command.is_none() && matches!(arg, "-h" | "--help" | "-V" | "--version") {
            return None;
        }
        if let Some((name, _)) = arg.split_once('=') {
            if matches!(
                name,
                "--session"
                    | "--socket"
                    | "--token"
                    | "--runtime-dir"
                    | "--request-key"
                    | "--idle-shutdown"
            ) {
                i += 1;
                continue;
            }
            command?;
            rest.push(arg);
            i += 1;
            continue;
        }
        match arg {
            "--pretty" | "-p" | "--native" | "--native-strict" | "--daemon" | "--no-start" => {
                i += 1;
                continue;
            }
            "--session"
            | "--socket"
            | "--token"
            | "--runtime-dir"
            | "--request-key"
            | "--idle-shutdown" => {
                i += 2;
                continue;
            }
            _ => {}
        }
        if command.is_none() {
            if arg.starts_with('-') && arg != "-" {
                return None;
            }
            command = Some(arg);
            i += 1;
            continue;
        }
        let json_switch = matches!(command, Some("changelog" | "update" | "session.list"))
            || (command == Some("session") && rest.first().copied() == Some("list"));
        if matches!(arg, "--file" | "-f") || (arg == "--json" && !json_switch) {
            rest.push(arg);
            if let Some(&next) = argv.get(i + 1) {
                rest.push(next);
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        rest.push(arg);
        i += 1;
    }
    if command != Some("search") {
        return None;
    }
    Some(rest.contains(&"--json"))
}

#[test]
fn p_bb_01_4_arbitrary_argv_never_panics() {
    let sb = Sandbox::new("t01-argv").expect("sandbox");
    bb_property(
        "P-BB-01-4",
        16,
        gens::vec(gens::constant_from(ARGV_ATOMS.to_vec()), 1..=6),
        |_cx, argv| {
            let out = sb.ba(&argv).expect("run arbitrary argv");
            let sig = out.signal();
            prop_assert!(
                !matches!(sig, Some(4 | 6 | 7 | 8 | 11)),
                "fatal signal {sig:?} for argv {argv:?}\n{}",
                out.summary()
            );
            prop_assert!(
                !out.stderr.contains("panicked at ") && !out.stderr.contains("RUST_BACKTRACE"),
                "panic for argv {argv:?}\n{}",
                out.summary()
            );
            prop_assert!(
                has_legacy_ba_code(&out.stdout).is_none()
                    && has_legacy_ba_code(&out.stderr).is_none(),
                "legacy code for argv {argv:?}\n{}",
                out.summary()
            );
            let code = out.code.unwrap_or(-1);
            prop_assert!(
                matches!(code, 0 | 1 | 2 | 3 | 5 | 6),
                "undocumented exit {code} for argv {argv:?}\n{}",
                out.summary()
            );
            let search_json = search_argv_shape(&argv);
            if code == 0 {
                prop_assert!(
                    !out.stdout.trim().is_empty(),
                    "empty success output for argv {argv:?}"
                );
            } else if code == 3 && search_json.is_some() {
                // `ba search <words>` documents a no-match result (exit 3) on stdout with
                // an empty stderr: nearest names as text, or a JSON result with `--json`.
                prop_assert!(
                    out.stderr.trim().is_empty(),
                    "search no-match wrote stderr for argv {argv:?}\n{}",
                    out.summary()
                );
                prop_assert!(
                    !out.stdout.trim().is_empty(),
                    "search no-match wrote empty stdout for argv {argv:?}\n{}",
                    out.summary()
                );
                if search_json == Some(true) {
                    let parsed = serde_json::from_str::<Value>(out.stdout.trim());
                    prop_assert!(
                        parsed.is_ok(),
                        "search no-match stdout is not JSON for argv {argv:?}\n{}",
                        out.summary()
                    );
                    if let Ok(v) = parsed {
                        prop_assert_eq!(
                            v["count"].as_u64(),
                            Some(0),
                            "search no-match count for argv {argv:?}: {v}"
                        );
                        prop_assert!(
                            v["matches"].as_array().is_some_and(|m| m.is_empty()),
                            "search no-match matches for argv {argv:?}: {v}"
                        );
                        prop_assert!(
                            v["nearest"]
                                .as_array()
                                .is_some_and(|n| !n.is_empty() && n.len() <= 5),
                            "search no-match nearest for argv {argv:?}: {v}"
                        );
                    }
                } else {
                    let text = out.stdout.trim();
                    prop_assert!(
                        text.starts_with("no match for '") && text.contains("; nearest: "),
                        "search no-match text for argv {argv:?}: {text:?}"
                    );
                }
            } else {
                prop_assert!(
                    out.stdout.trim().is_empty(),
                    "error wrote stdout for argv {argv:?}\n{}",
                    out.summary()
                );
                let parsed = serde_json::from_str::<Value>(out.stderr.trim());
                prop_assert!(
                    parsed.is_ok(),
                    "non-JSON error stderr for argv {argv:?}\n{}",
                    out.summary()
                );
                if let Ok(v) = parsed {
                    prop_assert_eq!(
                        v["ok"].as_bool(),
                        Some(false),
                        "envelope ok for argv {argv:?}: {v}"
                    );
                    prop_assert!(
                        v["error"]["code"].as_str().is_some_and(|c| !c.is_empty()),
                        "missing error.code for argv {argv:?}: {v}"
                    );
                    prop_assert!(
                        v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
                        "missing error.message for argv {argv:?}: {v}"
                    );
                    prop_assert!(
                        v["error"]["retryable"].is_boolean(),
                        "missing retryable for argv {argv:?}: {v}"
                    );
                    if let Some(hint) = v["error"].get("fix_hint") {
                        prop_assert!(
                            hint.as_str().is_some_and(|h| !h.is_empty()),
                            "empty fix_hint for argv {argv:?}: {v}"
                        );
                    }
                }
            }
        },
    )
    .check();
    assert!(
        !runtime_has_session_state(&sb),
        "P-BB-01-4: arbitrary offline argv must not create session state"
    );
}

// ---------------------------------------------------------------------------
// P-BB-01-5 / P-BB-01-16: registry, describe, search, guide, lookdev, pipe
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_5_commands_describe_search_guide_lookdev() {
    let sb = Sandbox::new("t01-registry").expect("sandbox");

    let short = ok_json(&sb.ba(&["commands", "--json"]).expect("commands"), "P-BB-01-5");
    let full_out = sb.ba(&["commands", "--full", "--json"]).expect("commands full");
    let full = ok_json(&full_out, "P-BB-01-5");
    let count = full["count"].as_u64().expect("count") as usize;
    let names: Vec<String> = full["names"]
        .as_array()
        .expect("names")
        .iter()
        .map(|v| v.as_str().expect("name string").to_owned())
        .collect();
    let commands = full["commands"].as_array().expect("commands array");
    assert_eq!(count, names.len(), "P-BB-01-5: count matches names");
    assert_eq!(count, commands.len(), "P-BB-01-5: count matches commands");
    let unique: BTreeSet<String> = names.iter().cloned().collect();
    assert_eq!(unique.len(), names.len(), "P-BB-01-5: command names must be unique");
    assert!(count > 50, "P-BB-01-5: registry unexpectedly small: {count}");
    assert_eq!(short["count"].as_u64().map(|n| n as usize), Some(count));
    let categories = short["categories"].as_object().expect("categories object");
    let mut listed = BTreeSet::new();
    for (category, members) in categories {
        for member in members.as_array().expect("category members") {
            let name = member.as_str().expect("member name");
            assert!(listed.insert(name.to_owned()), "P-BB-01-5: {name} listed twice");
            assert!(
                commands.iter().any(|c| c["name"] == json!(name) && c["category"] == json!(category)),
                "P-BB-01-5: category {category} disagrees with spec for {name}"
            );
        }
    }
    assert_eq!(listed, unique, "P-BB-01-5: categories partition the command names");

    let mut by_name: BTreeMap<String, Value> = BTreeMap::new();
    let script_functions: BTreeSet<&str> = ["cloth.presets", "cloth.solve", "softbody.presets", "softbody.solve"]
        .into_iter()
        .collect();
    for spec in commands {
        let name = spec["name"].as_str().expect("spec name");
        assert!(
            !by_name.contains_key(name),
            "P-BB-01-5: duplicate spec name {name}"
        );
        by_name.insert(name.to_owned(), spec.clone());
        for field in ["category", "summary", "description", "cost_hint"] {
            assert!(
                spec[field].as_str().is_some_and(|s| !s.is_empty()),
                "P-BB-01-5: {name} has empty {field}"
            );
        }
        assert!(spec["params_schema"].is_object(), "P-BB-01-5: {name} params_schema");
        assert!(spec["result_schema"].is_object(), "P-BB-01-5: {name} result_schema");
        assert!(
            matches!(spec["plane"].as_str(), Some("scene" | "control")),
            "P-BB-01-5: {name} plane: {}",
            spec["plane"]
        );
        assert!(spec["mutating"].is_boolean(), "P-BB-01-5: {name} mutating bool");
        assert!(spec["returns_image"].is_boolean(), "P-BB-01-5: {name} returns_image bool");
        let side_effects = spec["side_effects"].as_str().expect("side_effects string");
        if spec["mutating"] == json!(true) {
            assert!(
                !side_effects.is_empty(),
                "P-BB-01-5: mutating {name} has empty side_effects"
            );
        }
        assert!(
            spec["scene_write"].is_string() || spec["scene_write"].is_object(),
            "P-BB-01-5: {name} scene_write: {}",
            spec["scene_write"]
        );
        if script_functions.contains(name) {
            assert!(spec.get("mcp_name").is_none(), "P-BB-01-5: script function {name} has no mcp_name");
        } else {
            let mcp = spec["mcp_name"].as_str().expect("mcp_name");
            let expected = name.replace('.', "_");
            assert!(
                mcp == expected || mcp == "ba_exec",
                "P-BB-01-5: {name} mcp_name {mcp} is neither {expected} nor ba_exec"
            );
            let examples = spec["examples"].as_array().expect("examples array");
            assert!(!examples.is_empty(), "P-BB-01-5: {name} has no examples");
        }
        for example in spec["examples"].as_array().expect("examples") {
            assert!(example["params"].is_object(), "P-BB-01-5: {name} example params: {example}");
        }
        assert!(
            by_name.len() <= count,
            "P-BB-01-5: spec count exceeds declared count for {name}"
        );
    }

    // describe --full --json equals the registry entry; short shape stays small.
    for name in [
        "session.ping",
        "config.get",
        "config.set",
        "scene.inspect",
        "program.run",
        "bake.physics",
        "mesh.remesh",
        "schema.search",
        "cloth.solve",
        "softbody.presets",
    ] {
        let out = sb.ba(&["describe", name, "--full", "--json"]).expect("describe full");
        let described = ok_json(&out, "P-BB-01-5");
        assert_eq!(
            &described,
            by_name.get(name).expect("registry entry"),
            "P-BB-01-5: describe {name} --full --json must equal its commands entry"
        );
    }
    for name in names {
        let spec = by_name.get(&name).expect("spec");
        let out = sb.ba(&["describe", &name, "--json"]).expect("describe short");
        let described = ok_json(&out, "P-BB-01-5");
        assert_eq!(described["name"], json!(name), "P-BB-01-5: short describe name {name}");
        assert!(
            described["signature"].as_str().is_some_and(|s| !s.is_empty()),
            "P-BB-01-5: {name} short signature empty"
        );
        assert!(
            described["summary"].as_str().is_some_and(|s| !s.is_empty()),
            "P-BB-01-5: {name} short summary empty"
        );
        assert!(
            described["more"].as_str().is_some_and(|s| !s.is_empty()),
            "P-BB-01-5: {name} short more empty"
        );
        let expected_mcp = spec["mcp_name"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| name.replace('.', "_"));
        assert_eq!(
            described["mcp_name"].as_str(),
            Some(expected_mcp.as_str()),
            "P-BB-01-5: short mcp_name for {name}"
        );
        let has_examples = spec["examples"].as_array().is_some_and(|a| !a.is_empty());
        assert_eq!(
            described.get("example").is_some(),
            has_examples,
            "P-BB-01-5: short example presence for {name}"
        );
        if let Some(example) = described.get("example") {
            assert!(example.is_object(), "P-BB-01-5: short example value for {name}: {example}");
        }
        assert!(
            out.stdout.trim().len() <= 1024,
            "P-BB-01-5: short describe for {name} exceeds byte budget: {} bytes",
            out.stdout.trim().len()
        );
    }

    // describe by mcp_name resolves the command.
    let by_mcp = ok_json(
        &sb.ba(&["describe", "session_ping", "--json"]).expect("describe mcp name"),
        "P-BB-01-5",
    );
    assert_eq!(by_mcp["name"], json!("session.ping"));

    // CLI-only extras and aliases.
    let run_desc = ok_json(&sb.ba(&["describe", "run", "--json"]).expect("describe run"), "P-BB-01-5");
    assert_eq!(run_desc["alias_of"], json!("program.run"));
    assert_eq!(run_desc["name"], json!("run"));
    assert!(run_desc["usage"].as_str().is_some_and(|s| s.contains("ba run")));
    let edit_desc = ok_json(&sb.ba(&["describe", "edit", "--json"]).expect("describe edit"), "P-BB-01-5");
    assert_eq!(edit_desc["name"], json!("edit"));
    assert!(edit_desc["usage"].as_str().is_some_and(|s| !s.is_empty()));
    let bake_desc = ok_json(&sb.ba(&["describe", "bake", "--json"]).expect("describe bake"), "P-BB-01-5");
    assert_eq!(bake_desc["name"], json!("bake"));
    assert!(bake_desc["usage"].as_str().is_some_and(|s| s.contains("--object")));
    let lint_desc = ok_json(&sb.ba(&["describe", "lint", "--json"]).expect("describe lint"), "P-BB-01-5");
    assert_eq!(lint_desc["name"], json!("scene.lint"));
    let describe_no_args = sb.ba(&["describe"]).expect("describe no args");
    describe_no_args.assert_ok("P-BB-01-5");
    assert!(describe_no_args.stdout.starts_with("Baku CLI"));

    let describe_errors = sb
        .ba(&["describe", "session.ping", "--errors"])
        .expect("describe --errors");
    let env = expect_error_code(&describe_errors, "P-BB-01-16", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("unknown flag '--errors'")),
        "P-BB-01-16: --errors must be rejected: {env}"
    );
    let describe_errors_json = sb
        .ba(&["describe", "--errors", "--json"])
        .expect("describe --errors --json");
    expect_error_code(&describe_errors_json, "P-BB-01-16", "PARSE_ERROR", 2);

    let describe_unknown = sb.ba(&["describe", "no.such.command"]).expect("describe unknown");
    let env = expect_error_code(&describe_unknown, "P-BB-01-5", "UNKNOWN_COMMAND", 2);
    assert!(
        env["error"]["details"]["suggestions"].as_array().is_some_and(|a| !a.is_empty()),
        "P-BB-01-5: unknown describe suggests nearest commands: {env}"
    );

    // search: exact hit, ranked words, full, no-match exit 3 + nearest, empty query.
    let exact = ok_json(&sb.ba(&["search", "session.ping", "--json"]).expect("search exact"), "P-BB-01-5");
    assert_eq!(exact["count"], json!(1));
    assert_eq!(exact["matches"][0]["name"], json!("session.ping"));
    assert_eq!(exact["query"], json!("session.ping"));
    assert!(exact.get("nearest").is_none());

    let words = ok_json(&sb.ba(&["search", "render", "frame", "--json"]).expect("search words"), "P-BB-01-5");
    let wcount = words["count"].as_u64().expect("search count");
    assert!((1..=8).contains(&wcount), "P-BB-01-5: search hit cap: {words}");
    let matches = words["matches"].as_array().expect("matches");
    assert_eq!(matches.len() as u64, wcount);
    assert!(
        matches[0]["name"].as_str().is_some_and(|n| n.starts_with("render.")),
        "P-BB-01-5: word ranking puts render.* first: {words}"
    );
    for m in matches {
        assert!(m["name"].is_string() && m["category"].is_string() && m["summary"].is_string());
    }
    let full_words = ok_json(
        &sb.ba(&["search", "render", "frame", "--json", "--full"]).expect("search full"),
        "P-BB-01-5",
    );
    assert!(
        full_words["matches"][0]["description"].as_str().is_some_and(|s| !s.is_empty()),
        "P-BB-01-5: --full search includes description: {}",
        full_words["matches"][0]
    );

    let no_match = sb.ba(&["search", "zzzqqqxyz", "--json"]).expect("search no match");
    no_match.assert_no_panic("P-BB-01-5");
    no_match.assert_no_legacy_error_codes("P-BB-01-5");
    assert_eq!(no_match.code, Some(3), "P-BB-01-5: search no-match exit 3\n{}", no_match.summary());
    assert!(no_match.stderr.trim().is_empty(), "P-BB-01-5: no-match writes JSON on stdout");
    let nm = no_match
        .json()
        .unwrap_or_else(|e| panic!("P-BB-01-5: no-match stdout is not JSON: {e}\n{}", no_match.summary()));
    assert_eq!(nm["count"], json!(0));
    assert_eq!(nm["matches"], json!([]));
    let nearest = nm["nearest"].as_array().expect("nearest");
    assert!(!nearest.is_empty() && nearest.len() <= 5, "P-BB-01-5: nearest suggestions: {nm}");
    let unicode_miss = sb.ba(&["search", "zzéé", "--json"]).expect("search unicode");
    assert_eq!(unicode_miss.code, Some(3));
    let empty_q = sb.ba(&["search", "", "--json"]).expect("search empty");
    expect_error_code(&empty_q, "P-BB-01-5", "PARSE_ERROR", 2);
    let no_q = sb.ba(&["search"]).expect("search no args");
    expect_error_code(&no_q, "P-BB-01-5", "PARSE_ERROR", 2);

    // guide: sections, lookdev alias, unknown topics, --search delegation.
    let list = sb.ba(&["guide", "--list"]).expect("guide --list");
    list.assert_ok("P-BB-01-16").assert_no_legacy_error_codes("P-BB-01-16");
    let sections: Vec<String> = list
        .stdout
        .lines()
        .skip(1)
        .filter_map(|line| line.strip_prefix("  "))
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect();
    for expected in [
        "run", "edit", "shape", "materials", "shaders", "bake", "assets", "snow", "fluid", "rig",
        "scene", "lookdev", "farm", "all",
    ] {
        assert!(sections.iter().any(|s| s == expected), "P-BB-01-16: guide section {expected} missing from {sections:?}");
    }
    assert!(
        !sections.iter().any(|s| s == "qa"),
        "P-BB-01-16: qa must be an alias, not a listed section: {sections:?}"
    );
    let lookdev = sb.ba(&["guide", "lookdev"]).expect("guide lookdev");
    let qa = sb.ba(&["guide", "qa"]).expect("guide qa");
    let upper = sb.ba(&["guide", "LOOKDEV"]).expect("guide LOOKDEV");
    lookdev.assert_ok("P-BB-01-16");
    qa.assert_ok("P-BB-01-16");
    upper.assert_ok("P-BB-01-16");
    assert!(!lookdev.stdout.is_empty());
    assert_eq!(lookdev.stdout, qa.stdout, "P-BB-01-16: qa must resolve to lookdev verbatim");
    assert_eq!(lookdev.stdout, upper.stdout, "P-BB-01-16: guide topics are case-insensitive");
    lookdev.assert_no_legacy_error_codes("P-BB-01-16");

    let guide_all = sb.ba(&["guide", "all"]).expect("guide all");
    guide_all.assert_ok("P-BB-01-16").assert_no_legacy_error_codes("P-BB-01-16");
    assert!(guide_all.stdout.starts_with("blood"), "P-BB-01-16: guide all begins with the SDK section");
    assert!(
        guide_all.stdout.contains("lookdev — check placement"),
        "P-BB-01-16: guide all includes lookdev"
    );
    let guide_default = sb.ba(&["guide"]).expect("guide default");
    guide_default.assert_ok("P-BB-01-16").assert_no_legacy_error_codes("P-BB-01-16");
    assert!(!guide_default.stdout.is_empty());

    let guide_unknown = sb.ba(&["guide", "zzznotopic"]).expect("guide unknown");
    let env = expect_error_code(&guide_unknown, "P-BB-01-16", "UNKNOWN_COMMAND", 2);
    let hint = env["error"]["fix_hint"].as_str().expect("guide hint");
    assert!(
        hint.contains("lookdev") && hint.contains("Sections:"),
        "P-BB-01-16: unknown guide topic hint lists sections including lookdev: {env}"
    );
    let guide_search = sb.ba(&["guide", "--search", "render"]).expect("guide --search");
    guide_search.assert_ok("P-BB-01-16").assert_no_legacy_error_codes("P-BB-01-16");
    assert!(
        guide_search.stdout.lines().any(|l| l.starts_with("render.frame")),
        "P-BB-01-16: guide --search delegates to search: {}",
        guide_search.stdout
    );

    // Broken pipe is treated as success on large outputs.
    assert_broken_pipe_succeeds(&sb, &["commands", "--full", "--json"], "P-BB-01-3");
    assert_broken_pipe_succeeds(&sb, &["guide", "all"], "P-BB-01-3");
}

// ---------------------------------------------------------------------------
// P-BB-01-9: offline changelog semantics and version line
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Semver {
    nums: [u64; 3],
    pre: Option<String>,
}

fn parse_semver(raw: &str) -> Option<Semver> {
    let raw = raw.trim();
    let raw = raw.strip_prefix('v').unwrap_or(raw);
    let (core, pre) = match raw.split_once('-') {
        Some((c, p)) => (c, Some(p.to_owned())),
        None => (raw, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut nums = [0u64; 3];
    for (i, part) in parts.iter().enumerate() {
        nums[i] = part.parse::<u64>().ok()?;
    }
    Some(Semver { nums, pre })
}

fn cmp_pre(a: &str, b: &str) -> Ordering {
    let mut ai = a.split('.');
    let mut bi = b.split('.');
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                if x == y {
                    continue;
                }
                let xn = x.parse::<u64>().ok();
                let yn = y.parse::<u64>().ok();
                let ord = match (xn, yn) {
                    (Some(xv), Some(yv)) => xv.cmp(&yv),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => x.cmp(y),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        }
    }
}

fn cmp_semver(a: &Semver, b: &Semver) -> Ordering {
    match a.nums.cmp(&b.nums) {
        Ordering::Equal => match (&a.pre, &b.pre) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(x), Some(y)) => cmp_pre(x, y),
        },
        other => other,
    }
}

#[test]
fn p_bb_01_9_changelog_version_and_selection_property() {
    let sb = Sandbox::new("t01-changelog").expect("sandbox");

    let v1 = sb.ba(&["--version"]).expect("--version");
    let v2 = sb.ba(&["-V"]).expect("-V");
    let v3 = sb.ba(&["version"]).expect("version");
    for out in [&v1, &v2, &v3] {
        out.assert_ok("P-BB-01-9").assert_no_legacy_error_codes("P-BB-01-9");
    }
    assert_eq!(v1.stdout, v2.stdout, "P-BB-01-9: -V matches --version");
    assert_eq!(v1.stdout, v3.stdout, "P-BB-01-9: version subcommand matches --version");
    let line = v1.stdout.trim_end();
    assert!(line.starts_with("ba ") && line.ends_with(')'), "P-BB-01-9: version shape: {line}");
    let open = line.find(" (").expect("version paren");
    let build_version = line["ba ".len()..open].to_owned();
    assert!(build_version.contains('.'), "P-BB-01-9: build version: {build_version}");
    let inner = &line[open + 2..line.len() - 1];
    let parts: Vec<&str> = inner.split_whitespace().collect();
    assert_eq!(parts.len(), 2, "P-BB-01-9: version line inner shape: {line}");
    let commit_hash = parts[0].strip_suffix("-dirty").unwrap_or(parts[0]);
    assert!(
        commit_hash.len() >= 7 && commit_hash.chars().all(|c| c.is_ascii_hexdigit()),
        "commit: {line}"
    );
    assert_eq!(parts[1].len(), 10, "date shape: {line}");
    assert_eq!(parts[1].matches('-').count(), 2, "date shape: {line}");
    let env_version = sb
        .ba_env(&["--version"], &[("BAKUVERSION", Some("9.9.9"))])
        .expect("env version");
    assert_eq!(env_version.stdout, v1.stdout, "P-BB-01-9: runtime env must not alter --version");

    let help = sb.ba(&["changelog", "--help"]).expect("changelog --help");
    help.assert_ok("P-BB-01-9");
    assert!(help.stdout.starts_with("Usage: ba changelog"), "P-BB-01-9: help usage");

    let all = ok_json(&sb.ba(&["changelog", "--all", "--json"]).expect("changelog all"), "P-BB-01-9");
    let versions: Vec<String> = all["versions"]
        .as_array()
        .expect("versions")
        .iter()
        .map(|v| v.as_str().expect("version string").to_owned())
        .collect();
    let entries = all["entries"].as_array().expect("entries");
    assert!(!versions.is_empty(), "P-BB-01-9: catalog nonempty");
    assert_eq!(entries.len(), versions.len(), "P-BB-01-9: one entry per version");
    for (i, version) in versions.iter().enumerate() {
        let sv = parse_semver(version.as_str())
            .unwrap_or_else(|| panic!("P-BB-01-9: unparseable version {version}"));
        if let Some(next) = versions.get(i + 1) {
            let sn = parse_semver(next.as_str()).expect("next version");
            assert!(
                cmp_semver(&sv, &sn) == Ordering::Greater,
                "P-BB-01-9: versions must be strictly descending: {version} then {next}"
            );
        }
        assert_eq!(entries[i]["version"], json!(version));
        let md = entries[i]["markdown"].as_str().expect("markdown");
        assert!(
            md.lines().next().is_some_and(|l| l.starts_with("# ")),
            "P-BB-01-9: entry {version} markdown heading"
        );
    }
    let list = sb.ba(&["changelog", "--list"]).expect("changelog --list");
    list.assert_ok("P-BB-01-9").assert_no_legacy_error_codes("P-BB-01-9");
    let listed: Vec<&str> = list.stdout.lines().collect();
    let version_refs: Vec<&str> = versions.iter().map(String::as_str).collect();
    assert_eq!(listed, version_refs, "P-BB-01-9: --list equals catalog versions");

    let default_version = if versions.iter().any(|v| v == &build_version)
        && !build_version.starts_with("0.0.0-dev-")
    {
        build_version.clone()
    } else {
        versions[0].clone()
    };
    let default_text = sb.ba(&["changelog"]).expect("changelog default");
    default_text.assert_ok("P-BB-01-9").assert_no_legacy_error_codes("P-BB-01-9");
    let explicit_text = sb
        .ba(&["changelog", "--version", &default_version])
        .expect("changelog version");
    explicit_text.assert_ok("P-BB-01-9");
    assert_eq!(
        default_text.stdout, explicit_text.stdout,
        "P-BB-01-9: default release is the build version or newest"
    );
    let default_json = ok_json(&sb.ba(&["changelog", "--json"]).expect("changelog json"), "P-BB-01-9");
    assert_eq!(default_json["entries"].as_array().map(Vec::len), Some(1));
    assert_eq!(default_json["entries"][0]["version"], json!(default_version));
    assert_eq!(default_json["versions"], all["versions"]);

    let all_text = sb.ba(&["changelog", "--all"]).expect("changelog --all");
    all_text.assert_ok("P-BB-01-9");
    let dev_since = sb
        .ba(&["changelog", "--since", "0.0.0-dev-39.2"])
        .expect("changelog dev since");
    dev_since.assert_ok("P-BB-01-9");
    assert_eq!(dev_since.stdout, all_text.stdout, "P-BB-01-9: dev build is older than every release");
    let newest_since = sb
        .ba(&["changelog", "--since", &versions[0]])
        .expect("changelog since newest");
    newest_since.assert_ok("P-BB-01-9");
    assert_eq!(newest_since.stdout, "", "P-BB-01-9: --since is exclusive");
    let tag_v = format!("v{}", versions[versions.len() - 1]);
    let since_plain = sb
        .ba(&["changelog", "--since", &versions[versions.len() - 1]])
        .expect("changelog since oldest");
    let since_tag = sb
        .ba(&["changelog", "--since", tag_v.as_str()])
        .expect("changelog since v tag");
    assert_eq!(since_plain.stdout, since_tag.stdout, "P-BB-01-9: v-prefix accepted");
    let checked = sb
        .ba(&["changelog", "--check", &versions[versions.len() - 1]])
        .expect("changelog --check");
    checked.assert_ok("P-BB-01-9");
    assert_eq!(
        checked.stdout,
        format!("changelog/{}.md: OK\n", versions[versions.len() - 1])
    );

    let bad_version = sb.ba(&["changelog", "--version", "9999.0.0"]).expect("changelog bad version");
    let env = expect_error_code(&bad_version, "P-BB-01-9", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("Available versions:")),
        "P-BB-01-9: unknown version lists catalog: {env}"
    );
    let bad_since = sb.ba(&["changelog", "--since", "nope"]).expect("changelog bad since");
    let env = expect_error_code(&bad_since, "P-BB-01-9", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("Invalid version 'nope'")),
        "P-BB-01-9: invalid --since message: {env}"
    );
    let bad_check = sb.ba(&["changelog", "--check", "9.9.9"]).expect("changelog bad check");
    let env = expect_error_code(&bad_check, "P-BB-01-9", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("Missing changelog/9.9.9.md")),
        "P-BB-01-9: missing notes message: {env}"
    );
    let no_version = sb.ba(&["changelog", "--check"]).expect("changelog check no version");
    let env = expect_error_code(&no_version, "P-BB-01-9", "VALIDATION_ERROR", 2);
    assert!(env["error"]["message"].as_str().is_some_and(|m| m.contains("version")));
    let conflict = sb
        .ba(&["changelog", "--all", "--list"])
        .expect("changelog selector conflict");
    let env = expect_error_code(&conflict, "P-BB-01-9", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("Choose one of --since, --version, --check, --all or --list")),
        "P-BB-01-9: selector conflict message: {env}"
    );

    let catalog_entries: Vec<Value> = entries.clone();
    bb_property(
        "P-BB-01-9",
        8,
        gens::tuple((gens::usize_range(0..=versions.len() - 1), gens::bool())),
        |_cx, (idx, use_json)| {
            let v = &versions[idx];
            let sv = parse_semver(v.as_str()).expect("generated version parses");
            let expected: Vec<Value> = versions
                .iter()
                .zip(&catalog_entries)
                .filter(|(other, _)| {
                    parse_semver(other.as_str())
                        .is_some_and(|so| cmp_semver(&so, &sv) == Ordering::Greater)
                })
                .map(|(_, entry)| entry.clone())
                .collect();
            if use_json {
                let out = sb.ba(&["changelog", "--since", v, "--json"]).expect("since json");
                prop_assert_eq!(out.code, Some(0), "since json failed: {}", out.summary());
                let doc: Value = out.json().expect("since json body");
                let expected_versions: Vec<Value> =
                    expected.iter().map(|e| e["version"].clone()).collect();
                let got_versions: Vec<Value> = doc["entries"]
                    .as_array()
                    .expect("entries")
                    .iter()
                    .map(|e| e["version"].clone())
                    .collect();
                prop_assert_eq!(got_versions, expected_versions, "--since {v} --json selection");
                prop_assert!(
                    doc["current"] == all["current"],
                    "current changed for --since {v}: {}",
                    doc["current"]
                );
                prop_assert!(
                    doc["versions"] == all["versions"],
                    "catalog versions changed for --since {v}"
                );
            } else {
                let out = sb.ba(&["changelog", "--since", v]).expect("since text");
                prop_assert_eq!(out.code, Some(0), "since text failed: {}", out.summary());
                let expected_text = expected
                    .iter()
                    .map(|e| e["markdown"].as_str().expect("markdown").trim_end())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                prop_assert_eq!(
                    out.stdout.trim_end(),
                    expected_text.trim_end(),
                    "--since {v} text selection"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-01-6 / P-BB-01-7: config file/env precedence, persist, isolation, live
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_6_config_get_env_file_precedence() {
    let sb = Sandbox::with_opts(
        "t01-cfg-get",
        SandboxOpts {
            extra_env: vec![
                ("BAKU_LOG_LEVEL".into(), "warn".into()),
                ("BAKU_CACHE_DIR".into(), "~/envcache".into()),
                ("BAKU_GPU_SLOTS".into(), "65".into()),
            ],
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let cfg_path = sb.config_home.join("baku/config.json");
    let envcache = sb.home.join("envcache");
    let filecache = sb.home.join("filecache");
    fs::write(
        &cfg_path,
        json!({
            "log_level": "debug",
            "gpu_slots": 6,
            "cache_dir": "~/filecache",
            "idle_shutdown_secs": 0,
            "unknown_extra": true,
            "max_gpu_sessions": 2,
        })
        .to_string(),
    )
    .expect("write config");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("cfgget").token(TOKEN)).expect("daemon");
    let sock = daemon.socket().to_string_lossy().into_owned();

    let got = config_get(&sb, &sock, TOKEN, "P-BB-01-6");
    let cfg = &got["config"];
    assert_eq!(cfg["log_level"], json!("warn"), "P-BB-01-6: env wins over file: {got}");
    assert_eq!(cfg["gpu_slots"], json!(6), "P-BB-01-6: invalid env value ignored: {got}");
    assert_eq!(
        cfg["cache_dir"],
        json!(envcache.to_string_lossy().into_owned()),
        "P-BB-01-6: env cache_dir expands ~: {got}"
    );
    assert_eq!(cfg["idle_shutdown_secs"], json!(0));
    assert_eq!(cfg["gpu"], json!(false), "P-BB-01-6: BAKU_GPU=0 is effective: {got}");
    assert_eq!(got["effective"], got["config"]);
    let defaults = &got["defaults"];
    assert_eq!(defaults["log_level"], json!("info"));
    assert_eq!(defaults["default_timeout_ms"], json!(600_000));
    assert_eq!(defaults["gpu_slots"], json!(2));
    assert_eq!(defaults["tasks"], json!(true));
    assert_eq!(defaults["gpu"], json!("auto"));
    assert_eq!(defaults["max_gpu_sessions"], json!(3));
    let keys = got["keys"].as_array().expect("keys");
    assert_eq!(keys.len(), 16, "P-BB-01-6: 16 session keys: {got}");
    for key in [
        "gpu",
        "default_engine",
        "cycles_device",
        "cache_dir",
        "default_timeout_ms",
        "idle_shutdown_secs",
        "render_stall_secs",
        "log_level",
        "shader_cache_size",
        "gpu_slots",
        "gpu_min_free_mib",
        "gpu_slot_prefix",
        "gpu_slots_for_cpu_renders",
        "gpu_priority",
        "file_rollback_max_bytes",
        "tasks",
    ] {
        assert!(
            keys.iter().any(|v| v.as_str() == Some(key)),
            "P-BB-01-6: missing config key {key}"
        );
    }
    assert_eq!(
        got["host_keys"],
        json!(["max_gpu_sessions", "max_parked_bytes", "parked_ttl_secs"])
    );
    assert_eq!(got["path"], json!(cfg_path.display().to_string()));
    assert_eq!(got["exists"], json!(true));
    assert_eq!(got["parse_error"], Value::Null);
    assert_eq!(got["unknown_keys"], json!(["unknown_extra"]));
    let file_cfg = &got["file_config"];
    assert_eq!(file_cfg["log_level"], json!("debug"));
    assert_eq!(file_cfg["gpu_slots"], json!(6));
    assert_eq!(file_cfg["cache_dir"], json!(filecache.to_string_lossy().into_owned()));
    assert_eq!(file_cfg["max_gpu_sessions"], json!(2));
    let env_ov = &got["env_overrides"];
    assert_eq!(env_ov["BAKU_LOG_LEVEL"], json!("warn"));
    assert_eq!(env_ov["BAKU_CACHE_DIR"], json!("~/envcache"));
    assert_eq!(env_ov["BAKU_GPU"], json!("0"));
    assert!(
        env_ov.get("BAKU_GPU_SLOTS").is_none(),
        "P-BB-01-6: invalid env override must not be listed: {env_ov}"
    );

    // Malformed file: defaults + env, parse_error reported, daemon still usable.
    fs::write(&cfg_path, "{not-json").expect("write malformed config");
    let got = wait_config(&sb, &sock, TOKEN, "P-BB-01-6", |got| {
        got["parse_error"].as_str().is_some_and(|s| !s.is_empty())
            && got["config"]["gpu_slots"] == json!(2)
    });
    assert!(
        got["parse_error"].as_str().is_some_and(|s| !s.is_empty()),
        "P-BB-01-6: malformed config reports parse_error: {got}"
    );
    assert_eq!(got["exists"], json!(true));
    assert_eq!(got["config"]["log_level"], json!("warn"));
    assert_eq!(got["config"]["gpu_slots"], json!(2));
    assert_eq!(got["config"]["idle_shutdown_secs"], json!(600));

    // Invalid host policy is fail-closed; the rest of the file applies.
    fs::write(
        &cfg_path,
        json!({
            "max_gpu_sessions": 0,
            "max_parked_bytes": 1024,
            "parked_ttl_secs": 1,
            "log_level": "debug",
            "gpu_slots": 3,
        })
        .to_string(),
    )
    .expect("write host-invalid config");
    let got = wait_config(&sb, &sock, TOKEN, "P-BB-01-6", |got| {
        got["parse_error"]
            .as_str()
            .is_some_and(|s| s.contains("host policy"))
            && got["config"]["max_gpu_sessions"] == json!(3)
            && got["config"]["gpu_slots"] == json!(3)
    });
    assert!(
        got["parse_error"].as_str().is_some_and(|s| s.contains("host policy")),
        "P-BB-01-6: host policy parse_error: {got}"
    );
    let cfg = &got["config"];
    assert_eq!(cfg["max_gpu_sessions"], json!(3));
    assert_eq!(cfg["max_parked_bytes"], json!(4_294_967_296u64));
    assert_eq!(cfg["parked_ttl_secs"], json!(86_400));
    assert_eq!(cfg["log_level"], json!("warn"));
    assert_eq!(cfg["gpu_slots"], json!(3), "P-BB-01-6: non-host keys still apply: {got}");

    // Whitespace-only file behaves as empty defaults without a parse error.
    fs::write(&cfg_path, "   \n").expect("write blank config");
    let got = wait_config(&sb, &sock, TOKEN, "P-BB-01-6", |got| {
        got["parse_error"].is_null() && got["config"]["gpu_slots"] == json!(2)
    });
    assert_eq!(got["parse_error"], Value::Null);
    assert_eq!(got["exists"], json!(true));
    assert_eq!(got["unknown_keys"], json!([]));
    assert_eq!(got["config"]["gpu_slots"], json!(2));
    assert_eq!(got["config"]["log_level"], json!("warn"));

    daemon.finish().expect("daemon finish");
}

#[test]
fn p_bb_01_6_config_set_persist_and_isolation() {
    let sb = Sandbox::new("t01-cfg-set").expect("sandbox");
    let cfg_path = sb.config_home.join("baku/config.json");
    fs::write(
        &cfg_path,
        json!({"log_level": "debug", "gpu_slots": 6, "keep_me": 1}).to_string(),
    )
    .expect("write initial config");
    let mut da = Daemon::start_in(&sb, DaemonOpts::direct("cfga").token("tok-a")).expect("daemon a");
    let mut db = Daemon::start_in(&sb, DaemonOpts::direct("cfgb").token("tok-b")).expect("daemon b");
    let sock_a = da.socket().to_string_lossy().into_owned();
    let sock_b = db.socket().to_string_lossy().into_owned();

    // A persists log_level with a typed flag; the file keeps other keys and is 0600.
    let out = cli_out(&sb, &sock_a, "tok-a", &["config.set", "--log_level", "error", "--persist=true"]);
    let set = ok_json(&out, "P-BB-01-6");
    assert_eq!(set["updated"], json!(["log_level"]));
    assert_eq!(set["persisted"], json!(true));
    assert_eq!(set["path"], json!(cfg_path.display().to_string()));
    assert!(set["bytes"].as_u64().is_some_and(|n| n > 0), "bytes: {set}");
    assert_eq!(set["persist_error"], Value::Null);
    assert_eq!(set["config"]["log_level"], json!("error"));
    let disk: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).expect("read config")).expect("config JSON");
    assert_eq!(disk["log_level"], json!("error"));
    assert_eq!(disk["gpu_slots"], json!(6), "P-BB-01-6: persist merges only set keys");
    assert_eq!(disk["keep_me"], json!(1), "P-BB-01-6: persist preserves unknown keys");
    let mode = fs::metadata(&cfg_path).expect("config metadata").permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "P-BB-01-6: persisted config is mode 0600");
    assert!(cfg_path.with_file_name(".config.json.lock").is_file(), "P-BB-01-6: sibling lock file created");

    // B sees the persisted value via live reload.
    let b_get = wait_config(&sb, &sock_b, "tok-b", "P-BB-01-7", |got| {
        got["config"]["log_level"] == json!("error") && got["config"]["gpu_slots"] == json!(6)
    });
    assert_eq!(b_get["config"]["log_level"], json!("error"));
    assert_eq!(b_get["config"]["gpu_slots"], json!(6));

    // B sets a session-only override; A never sees it.
    let out = cli_out(&sb, &sock_b, "tok-b", &["config.set", "--gpu_slots", "7"]);
    let b_set = ok_json(&out, "P-BB-01-6");
    assert_eq!(b_set["persisted"], json!(false));
    assert_eq!(b_set["path"], Value::Null);
    assert_eq!(b_set["bytes"], Value::Null);
    assert_eq!(b_set["persist_error"], Value::Null);
    assert_eq!(b_set["config"]["gpu_slots"], json!(7));
    let b_get = config_get(&sb, &sock_b, "tok-b", "P-BB-01-7");
    assert_eq!(b_get["config"]["gpu_slots"], json!(7));
    let a_get = config_get(&sb, &sock_a, "tok-a", "P-BB-01-7");
    assert_eq!(a_get["config"]["gpu_slots"], json!(6), "P-BB-01-7: session override is isolated");
    assert_eq!(a_get["config"]["log_level"], json!("error"));

    // A sets log_level session-only; B still sees the file's value.
    ok_json(
        &cli_out(&sb, &sock_a, "tok-a", &["config.set", "--log_level", "warn"]),
        "P-BB-01-6",
    );
    assert_eq!(config_get(&sb, &sock_a, "tok-a", "P-BB-01-7")["config"]["log_level"], json!("warn"));
    assert_eq!(config_get(&sb, &sock_b, "tok-b", "P-BB-01-7")["config"]["log_level"], json!("error"));

    // B persists another key; A's session override and B's gpu_slots override survive.
    let out = cli_out(
        &sb,
        &sock_b,
        "tok-b",
        &["config.set", "--json", "{\"default_timeout_ms\":1234,\"persist\":true}"],
    );
    let set = ok_json(&out, "P-BB-01-6");
    assert_eq!(set["persisted"], json!(true));
    assert_eq!(set["config"]["default_timeout_ms"], json!(1234));
    let disk: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).expect("read config")).expect("config JSON");
    assert_eq!(disk["default_timeout_ms"], json!(1234));
    assert_eq!(disk["log_level"], json!("error"), "P-BB-01-6: A's session override must not leak to file");
    assert_eq!(disk["gpu_slots"], json!(6));
    assert_eq!(disk["keep_me"], json!(1));
    let a_get = wait_config(&sb, &sock_a, "tok-a", "P-BB-01-7", |got| {
        got["config"]["default_timeout_ms"] == json!(1234)
            && got["config"]["log_level"] == json!("warn")
    });
    assert_eq!(a_get["config"]["log_level"], json!("warn"));
    assert_eq!(a_get["config"]["gpu_slots"], json!(6));
    assert_eq!(a_get["config"]["default_timeout_ms"], json!(1234));
    let b_get = config_get(&sb, &sock_b, "tok-b", "P-BB-01-7");
    assert_eq!(b_get["config"]["log_level"], json!("error"));
    assert_eq!(b_get["config"]["gpu_slots"], json!(7));
    assert_eq!(b_get["config"]["default_timeout_ms"], json!(1234));

    // A persists log_level; its override is dropped and B live-reloads the file.
    let out = cli_out(
        &sb,
        &sock_a,
        "tok-a",
        &["config.set", "--json", "{\"log_level\":\"trace\",\"persist\":true}"],
    );
    ok_json(&out, "P-BB-01-6");
    assert_eq!(config_get(&sb, &sock_a, "tok-a", "P-BB-01-7")["config"]["log_level"], json!("trace"));
    let b_get = wait_config(&sb, &sock_b, "tok-b", "P-BB-01-7", |got| {
        got["config"]["log_level"] == json!("trace")
    });
    assert_eq!(b_get["config"]["gpu_slots"], json!(7));
    let disk: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).expect("read config")).expect("config JSON");
    assert_eq!(disk["log_level"], json!("trace"));
    assert_eq!(disk["gpu_slots"], json!(6));
    assert_eq!(disk["default_timeout_ms"], json!(1234));
    assert_eq!(disk["keep_me"], json!(1));

    // Direct wire calls: host policy and unknown keys are rejected; integral floats
    // and blank paths are admitted as documented.
    let before_file = fs::read(&cfg_path).expect("read config bytes");
    let mut client = da.client().expect("wire client");
    let err = client
        .call("config.set", json!({"max_gpu_sessions": 9}))
        .expect("config.set host")
        .expect_err("P-BB-01-6", ErrorCode::ValidationError)
        .expect("host policy rejected");
    assert!(
        err.message.contains("max_gpu_sessions"),
        "P-BB-01-6: host key rejected naming the key: {}",
        err.message
    );
    let err = client
        .call("config.set", json!({"max_gpu_sessions": 9, "persist": true}))
        .expect("config.set host persist")
        .expect_err("P-BB-01-6", ErrorCode::ValidationError)
        .expect("host policy persist rejected");
    assert!(
        err.message.contains("max_gpu_sessions"),
        "P-BB-01-6: persisted host key rejected naming the key: {}",
        err.message
    );
    let err = client
        .call("config.set", json!({"totally_unknown": 1}))
        .expect("config.set unknown")
        .expect_err("P-BB-01-6", ErrorCode::ValidationError)
        .expect("unknown key rejected");
    assert!(
        err.message.contains("totally_unknown"),
        "P-BB-01-6: unknown key message: {}",
        err.message
    );
    let no_keys_cli = cli_out(
        &sb,
        &sock_a,
        "tok-a",
        &["config.set", "--json", "{\"persist\":false}"],
    );
    let env = expect_error_code(&no_keys_cli, "P-BB-01-6", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("no keys")),
        "P-BB-01-6: no keys message: {env}"
    );
    let after_reject = fs::read(&cfg_path).expect("read config bytes");
    assert_eq!(before_file, after_reject, "P-BB-01-6: rejected sets leave the file unchanged");

    let admitted = client
        .call("config.set", json!({"gpu_slots": 4.0}))
        .expect("config.set integral float")
        .expect_ok("P-BB-01-6")
        .expect("integral float admitted");
    assert_eq!(admitted["config"]["gpu_slots"], json!(4));
    assert!(admitted["config"]["gpu_slots"].is_u64(), "P-BB-01-6: integral float becomes integer");
    assert_eq!(admitted["updated"], json!(["gpu_slots"]));
    let blank = client
        .call("config.set", json!({"cache_dir": "   "}))
        .expect("config.set blank path")
        .expect_ok("P-BB-01-6")
        .expect("blank path admitted");
    assert_eq!(blank["config"]["cache_dir"], Value::Null, "P-BB-01-6: blank path becomes null");
    drop(client);

    // CLI-side rejection of a host key or a bad combination leaves the file untouched.
    let before_file = fs::read(&cfg_path).expect("read config bytes");
    let host_cli = cli_out(&sb, &sock_a, "tok-a", &["config.set", "--json", "{\"max_gpu_sessions\":9}"]);
    expect_error_code(&host_cli, "P-BB-01-6", "VALIDATION_ERROR", 2);
    let mixed_cli = cli_out(
        &sb,
        &sock_a,
        "tok-a",
        &["config.set", "--json", "{\"gpu_slots\":5,\"log_level\":\"loud\"}"],
    );
    expect_error_code(&mixed_cli, "P-BB-01-6", "VALIDATION_ERROR", 2);
    assert_eq!(
        before_file,
        fs::read(&cfg_path).expect("read config bytes"),
        "P-BB-01-6: rejected CLI config.set leaves file unchanged"
    );
    assert_eq!(
        config_get(&sb, &sock_a, "tok-a", "P-BB-01-6")["config"]["gpu_slots"],
        json!(4),
        "P-BB-01-6: rejected CLI config.set leaves session config unchanged"
    );

    da.finish().expect("daemon a finish");
    db.finish().expect("daemon b finish");
}

#[test]
fn p_bb_01_6_config_path_resolution_env_xdg() {
    let sb = Sandbox::new("t01-cfgpath").expect("sandbox");
    let xdg_cfg = sb.config_home.join("baku/config.json");
    let alt = sb.write_file("alt-config.json", b"{\"tasks\":true}").expect("write alt");
    let missing = sb.path("missing-config.json");

    // XDG config says tasks:false; BAKU_TASKS unset so the file decides.
    fs::write(&xdg_cfg, b"{\"tasks\":false}").expect("write xdg config");
    let out = sb
        .ba_env(&["task", "add", "x", "--as", "r"], &[("BAKU_TASKS", None)])
        .expect("run task off");
    let env = expect_error_code(&out, "P-BB-01-6", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["details"]["command"], json!("task"));
    assert!(
        !sb.runtime_dir.join("tasks").exists(),
        "P-BB-01-6: tasks off writes no task store"
    );

    // BAKU_CONFIG overrides the XDG path.
    let alt_s = alt.to_string_lossy().into_owned();
    let out = sb
        .ba_env(
            &["task", "add", "alt-task", "--as", "r"],
            &[("BAKU_TASKS", None), ("BAKU_CONFIG", Some(alt_s.as_str()))],
        )
        .expect("run task alt");
    let card = ok_json(&out, "P-BB-01-6");
    assert_eq!(card["id"], json!("t1"));
    assert_eq!(card["state"], json!("open"));
    assert_eq!(card["title"], json!("alt-task"));
    assert!(sb.runtime_dir.join("tasks/log.jsonl").is_file());

    // A missing BAKU_CONFIG file still wins over XDG (defaults have tasks on).
    let missing_s = missing.to_string_lossy().into_owned();
    let out = sb
        .ba_env(
            &["task", "add", "missing-path", "--as", "r"],
            &[("BAKU_TASKS", None), ("BAKU_CONFIG", Some(missing_s.as_str()))],
        )
        .expect("run task missing config");
    let card = ok_json(&out, "P-BB-01-6");
    assert_eq!(
        card["id"],
        json!("t2"),
        "P-BB-01-6: missing BAKU_CONFIG uses defaults, not XDG"
    );

    // HOME/.config/baku/config.json is the fallback when XDG_CONFIG_HOME is unset.
    let home_cfg = sb.home.join(".config/baku/config.json");
    fs::create_dir_all(home_cfg.parent().expect("home cfg parent")).expect("mkdir home cfg");
    fs::write(&home_cfg, b"{\"tasks\":false}").expect("write home config");
    let out = sb
        .ba_env(
            &["task", "add", "home-off", "--as", "r"],
            &[("BAKU_TASKS", None), ("XDG_CONFIG_HOME", None), ("BAKU_CONFIG", None)],
        )
        .expect("run task home config");
    let env = expect_error_code(&out, "P-BB-01-6", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["details"]["command"], json!("task"));

    // With BAKU_CONFIG absent, XDG_CONFIG_HOME/baku/config.json is read (tasks:false).
    let out = sb
        .ba_env(
            &["task", "add", "xdg-off", "--as", "r"],
            &[("BAKU_TASKS", None), ("BAKU_CONFIG", None)],
        )
        .expect("run task xdg config");
    let env = expect_error_code(&out, "P-BB-01-6", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["details"]["command"], json!("task"));
    let log_lines = fs::read_to_string(sb.runtime_dir.join("tasks/log.jsonl"))
        .expect("read task log")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(log_lines, 2, "P-BB-01-6: rejected invocations wrote no task events");

    // Daemon honours BAKU_CONFIG for config.get path and values.
    let alt2 = sb
        .write_file("daemon-alt.json", b"{\"log_level\":\"trace\",\"gpu_slots\":4}")
        .expect("write daemon alt");
    let alt2_s = alt2.to_string_lossy().into_owned();
    let mut daemon = Daemon::start_in(
        &sb,
        DaemonOpts::direct("altcfg").token(TOKEN).env("BAKU_CONFIG", alt2_s.as_str()),
    )
    .expect("daemon alt");
    let sock = daemon.socket().to_string_lossy().into_owned();
    let got = config_get(&sb, &sock, TOKEN, "P-BB-01-6");
    assert_eq!(got["path"], json!(alt2.to_string_lossy().into_owned()));
    assert_eq!(got["config"]["log_level"], json!("trace"));
    assert_eq!(got["config"]["gpu_slots"], json!(4));
    daemon.finish().expect("daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-01-10: task switch, atomic batch, ready frontier, torn tail, status
// ---------------------------------------------------------------------------

fn tasks_cli(sb: &Sandbox, args: &[&str]) -> CmdOut {
    sb.ba_env(args, &[("BAKU_TASKS", None)])
        .unwrap_or_else(|e| panic!("spawn ba {args:?}: {e:#}"))
}

fn tasks_stdin(sb: &Sandbox, args: &[&str], stdin: &[u8]) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    cmd.env_remove("BAKU_TASKS");
    run_command(cmd, Some(stdin), Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("spawn ba {args:?}: {e:#}"))
}

fn task_log(sb: &Sandbox) -> Vec<Value> {
    let path = sb.runtime_dir.join("tasks/log.jsonl");
    let text = fs::read_to_string(&path).unwrap_or_default();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("bad task log line {l:?}: {e}")))
        .collect()
}

fn ready_ids(out: &CmdOut, prop: &str) -> Vec<String> {
    let v = ok_json(out, prop);
    let mut ids: Vec<String> = v["ready"]
        .as_array()
        .expect("ready array")
        .iter()
        .map(|v| v.as_str().expect("ready id").to_owned())
        .collect();
    ids.sort();
    ids
}

#[test]
fn p_bb_01_10_tasks_switch_batch_and_ready_frontier() {
    let sb = Sandbox::new("t01-tasks").expect("sandbox");
    write_config(&sb, "{\"tasks\":true}");

    let t1 = ok_json(
        &tasks_cli(&sb, &["task", "add", "first", "--as", "director", "--to", "ink"]),
        "P-BB-01-10",
    );
    assert_eq!(t1["id"], json!("t1"));
    assert_eq!(t1["state"], json!("open"));
    assert_eq!(t1["by"], json!("director"));
    assert_eq!(t1["to"], json!("ink"));
    assert_eq!(t1["title"], json!("first"));
    assert_eq!(task_log(&sb).len(), 1);
    assert_eq!(task_log(&sb)[0]["kind"], json!("add"));

    let t2 = ok_json(
        &tasks_cli(&sb, &["task", "add", "second", "--as", "ink", "--needs", "t1"]),
        "P-BB-01-10",
    );
    assert_eq!(t2["id"], json!("t2"));
    assert_eq!(task_log(&sb)[1]["needs"], json!([1]));
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1"]
    );

    let done = ok_json(
        &tasks_cli(&sb, &["task", "set", "t1", "--as", "director", "--state", "done"]),
        "P-BB-01-10",
    );
    assert_eq!(done["state"], json!("done"));
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t2"]
    );
    ok_json(
        &tasks_cli(&sb, &["task", "set", "t1", "--as", "director", "--state", "open"]),
        "P-BB-01-10",
    );
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1"]
    );
    ok_json(
        &tasks_cli(&sb, &["task", "set", "t1", "--as", "director", "--state", "blocked"]),
        "P-BB-01-10",
    );
    assert!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10").is_empty(),
        "P-BB-01-10: blocked dependency blocks dependents"
    );
    ok_json(
        &tasks_cli(&sb, &["task", "set", "t1", "--as", "director", "--state", "open"]),
        "P-BB-01-10",
    );

    // Atomic batch append: one JSONL line for both tasks.
    let lines_before = task_log(&sb).len();
    let batch_out = tasks_stdin(
        &sb,
        &["task", "add-batch", "--as", "director"],
        b"[{\"title\":\"b1\",\"to\":\"ink\"},{\"title\":\"b2\",\"needs\":[\"@0\"]}]",
    );
    let batch = ok_json(&batch_out, "P-BB-01-10");
    let batch_tasks = batch["tasks"].as_array().expect("batch tasks");
    assert_eq!(batch_tasks.len(), 2);
    assert_eq!(batch_tasks[0]["id"], json!("t3"));
    assert_eq!(batch_tasks[1]["id"], json!("t4"));
    let log = task_log(&sb);
    assert_eq!(log.len(), lines_before + 1, "P-BB-01-10: add-batch is one JSONL event");
    let event = log.last().expect("last event");
    assert_eq!(event["kind"], json!("add_batch"));
    assert_eq!(event["tasks"][0]["task"], json!(3));
    assert_eq!(event["tasks"][1]["task"], json!(4));
    assert_eq!(event["tasks"][1]["needs"], json!([3]));
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1", "t3"]
    );

    // Invalid batch is rejected whole, with no log growth.
    let lines_before = task_log(&sb).len();
    let bad_batch = tasks_stdin(
        &sb,
        &["task", "add-batch", "--as", "director"],
        b"[{\"title\":\"ok\"},{\"title\":\"bad\",\"needs\":[\"t999\"]}]",
    );
    let env = expect_error_code(&bad_batch, "P-BB-01-10", "NOT_FOUND", 3);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("params.tasks[1]: no task t999")),
        "P-BB-01-10: atomic batch error: {env}"
    );
    assert_eq!(task_log(&sb).len(), lines_before, "P-BB-01-10: invalid batch must not write");
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1", "t3"]
    );
    let empty_batch = tasks_stdin(&sb, &["task", "add-batch", "--as", "director"], b"");
    expect_error_code(&empty_batch, "P-BB-01-10", "VALIDATION_ERROR", 2);
    let bad_json = tasks_stdin(&sb, &["task", "add-batch", "--as", "director"], b"notjson");
    expect_error_code(&bad_json, "P-BB-01-10", "VALIDATION_ERROR", 2);
    assert_eq!(task_log(&sb).len(), lines_before);

    // show/note/error paths.
    let shown = ok_json(&tasks_cli(&sb, &["task", "show", "t2"]), "P-BB-01-10");
    assert_eq!(shown["id"], json!("t2"));
    let noted = ok_json(
        &tasks_cli(&sb, &["task", "note", "t2", "--as", "worker", "hello"]),
        "P-BB-01-10",
    );
    assert!(
        noted["notes"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("worker: hello"))),
        "P-BB-01-10: note recorded: {noted}"
    );
    let claim = tasks_cli(&sb, &["task", "claim", "t2", "--as", "worker", "--seconds", "60"]);
    let env = expect_error_code(&claim, "P-BB-01-10", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("scoped work")),
        "P-BB-01-10: claim without deliver message: {env}"
    );
    let show_missing = tasks_cli(&sb, &["task", "show", "t99"]);
    expect_error_code(&show_missing, "P-BB-01-10", "NOT_FOUND", 3);
    let bad_state = tasks_cli(&sb, &["task", "set", "t1", "--as", "r", "--state", "nope"]);
    let env = expect_error_code(&bad_state, "P-BB-01-10", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["fix_hint"]
            .as_str()
            .is_some_and(|h| h.contains("Use --state open, doing, blocked, review, done or cancelled")),
        "P-BB-01-10: bad state hint: {env}"
    );
    let unknown_flag = tasks_cli(&sb, &["task", "add", "x", "--as", "r", "--bogus", "y"]);
    expect_error_code(&unknown_flag, "P-BB-01-10", "PARSE_ERROR", 2);
    let missing_needs = tasks_cli(&sb, &["task", "add", "x", "--as", "r", "--needs"]);
    expect_error_code(&missing_needs, "P-BB-01-10", "PARSE_ERROR", 2);
    let bad_timeout = tasks_cli(&sb, &["wait", "--as", "ink", "--timeout_ms", "abc"]);
    let env = expect_error_code(&bad_timeout, "P-BB-01-10", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("--timeout_ms takes a whole number")),
        "P-BB-01-10: bad timeout message: {env}"
    );
    let help = ok_json(&tasks_cli(&sb, &["task", "--help"]), "P-BB-01-10");
    assert!(help["usage"].as_str().is_some_and(|s| !s.is_empty()));

    // Completing t3 makes t4 ready; completing t4 leaves t1 only.
    ok_json(
        &tasks_cli(&sb, &["task", "set", "t3", "--as", "worker", "--state", "done"]),
        "P-BB-01-10",
    );
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1", "t4"]
    );
    ok_json(
        &tasks_cli(&sb, &["task", "set", "t4", "--as", "worker", "--state", "done"]),
        "P-BB-01-10",
    );
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1"]
    );
    let alias = ok_json(&tasks_cli(&sb, &["tasks", "ready"]), "P-BB-01-10");
    assert_eq!(alias["ready"], json!(["t1"]));

    let wait0 = tasks_cli(&sb, &["wait", "--as", "ink", "--timeout_ms", "0"]);
    let wv = ok_json(&wait0, "P-BB-01-10");
    assert!(wv["events"].is_array(), "wait events: {wv}");
    assert!(wv["tasks"].is_array(), "wait tasks: {wv}");
    assert!(wv["timed_out"].is_boolean(), "wait timed_out: {wv}");

    let status_out = tasks_cli(&sb, &["--no-start", "status"]);
    let status = ok_json(&status_out, "P-BB-01-10");
    assert!(
        status["tasks"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str().is_some_and(|s| s.starts_with("t1 ")))),
        "P-BB-01-10: status tasks lane lists open task t1: {status}"
    );
    assert_eq!(status["ready"], json!(["t1"]));
    assert!(status["artifacts"].is_array());
    assert!(status["stale"].is_array());

    // Torn tail is repaired by the next appender.
    let lines_before = task_log(&sb).len();
    let log_path = sb.runtime_dir.join("tasks/log.jsonl");
    let mut raw = fs::read_to_string(&log_path).expect("read log");
    raw.push_str("{\"seq\":99,\"kind\":\"add\"");
    fs::write(&log_path, raw).expect("append torn tail");
    let after = ok_json(
        &tasks_cli(&sb, &["task", "add", "after-torn", "--as", "worker"]),
        "P-BB-01-10",
    );
    assert_eq!(after["id"], json!("t5"));
    let log = task_log(&sb);
    assert_eq!(log.len(), lines_before + 1, "P-BB-01-10: torn tail repaired");
    assert_eq!(log.last().expect("last")["title"], json!("after-torn"));
    assert_eq!(
        ready_ids(&tasks_cli(&sb, &["task", "ready"]), "P-BB-01-10"),
        vec!["t1", "t5"]
    );

    // Switch off: default sandbox env BAKU_TASKS=false hides all task words and writes nothing.
    let off = Sandbox::new("t01-tasks-off").expect("sandbox off");
    for (args, command) in [
        (vec!["task", "add", "x", "--as", "director"], "task"),
        (vec!["put", "x", ".", "--as", "a"], "put"),
        (vec!["wait", "--as", "a", "--timeout_ms", "0"], "wait"),
    ] {
        let out = off.ba(&args).expect("off task word");
        let env = expect_error_code(&out, "P-BB-01-10", "UNKNOWN_COMMAND", 2);
        assert_eq!(env["error"]["details"]["command"], json!(command));
    }
    let off_status = ok_json(&off.ba(&["--no-start", "status"]).expect("off status"), "P-BB-01-10");
    assert!(
        off_status.get("tasks").is_none(),
        "P-BB-01-10: status has no tasks lane when off: {off_status}"
    );
    assert!(!off.runtime_dir.join("tasks").exists());

    // Config file tasks:false disables it; env BAKU_TASKS=false overrides file tasks:true.
    write_config(&off, "{\"tasks\":false}");
    let out = tasks_cli(&off, &["task", "add", "x", "--as", "r"]);
    let env = expect_error_code(&out, "P-BB-01-10", "UNKNOWN_COMMAND", 2);
    assert_eq!(env["error"]["details"]["command"], json!("task"));
    write_config(&off, "{\"tasks\":true}");
    let out = off
        .ba_env(&["task", "add", "x", "--as", "r"], &[("BAKU_TASKS", Some("false"))])
        .expect("env off override");
    expect_error_code(&out, "P-BB-01-10", "UNKNOWN_COMMAND", 2);
    assert!(!off.runtime_dir.join("tasks").exists());
}

// ---------------------------------------------------------------------------
// P-BB-01-11: BPRF v1 `ba diag` report, filters, corruption, fuzz
// ---------------------------------------------------------------------------

const BPRF_FLAG_ANOMALY: u8 = 1 << 0;
const BPRF_FLAG_CACHE_HIT: u8 = 1 << 1;
const BPRF_FLAG_ERROR: u8 = 1 << 2;
const BPRF_FLAG_COALESCED: u8 = 1 << 3;
const BPRF_FLAG_REGION_FD: u8 = 1 << 4;
const BPRF_FLAG_POOL_SLOT: u8 = 1 << 5;

#[derive(Clone, Copy)]
struct BprfSpan {
    trace_id: u64,
    req_id: u64,
    start_mono_ns: u64,
    dur_us: u32,
    bytes: u32,
    kind: u16,
    role: u8,
    flags: u8,
    arg0: u32,
    arg1: u32,
    aux: [u8; 20],
}

fn base_span(kind: u16, role: u8, dur_us: u32, flags: u8, aux: &str) -> BprfSpan {
    let mut tail = [0u8; 20];
    let bytes = aux.as_bytes();
    let n = bytes.len().min(20);
    tail[..n].copy_from_slice(&bytes[..n]);
    BprfSpan {
        trace_id: 0,
        req_id: 0,
        start_mono_ns: 0,
        dur_us,
        bytes: 0,
        kind,
        role,
        flags,
        arg0: 0,
        arg1: 0,
        aux: tail,
    }
}

struct BprfBatch<'a> {
    role: u8,
    trigger: u8,
    pid: u32,
    wall_epoch_ns: u64,
    mono_base_ns: u64,
    dropped: u64,
    session: &'a str,
}

fn encode_batch(batch: &BprfBatch, spans: &[BprfSpan]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * (1 + spans.len()));
    out.extend_from_slice(b"BPRF");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(batch.role);
    out.push(batch.trigger);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&batch.pid.to_le_bytes());
    out.extend_from_slice(&batch.wall_epoch_ns.to_le_bytes());
    out.extend_from_slice(&batch.mono_base_ns.to_le_bytes());
    out.extend_from_slice(&(spans.len() as u64).to_le_bytes());
    out.extend_from_slice(&batch.dropped.to_le_bytes());
    let mut tag = [0u8; 16];
    let sb = batch.session.as_bytes();
    let n = sb.len().min(16);
    tag[..n].copy_from_slice(&sb[..n]);
    out.extend_from_slice(&tag);
    assert_eq!(out.len(), 64);
    for s in spans {
        out.extend_from_slice(&s.trace_id.to_le_bytes());
        out.extend_from_slice(&s.req_id.to_le_bytes());
        out.extend_from_slice(&s.start_mono_ns.to_le_bytes());
        out.extend_from_slice(&s.dur_us.to_le_bytes());
        out.extend_from_slice(&s.bytes.to_le_bytes());
        out.extend_from_slice(&s.kind.to_le_bytes());
        out.push(s.role);
        out.push(s.flags);
        out.extend_from_slice(&s.arg0.to_le_bytes());
        out.extend_from_slice(&s.arg1.to_le_bytes());
        out.extend_from_slice(&s.aux);
    }
    out
}

#[test]
fn p_bb_01_11_diag_bprf_report_and_fuzz_property() {
    let sb = Sandbox::new("t01-diag").expect("sandbox");
    let dir = sb.path("bprf");
    let nested = dir.join("nested");
    fs::create_dir_all(&nested).expect("mkdir bprf");

    let ui_wall: u64 = 1_700_000_000_000_000_000;
    let ui_mono: u64 = 1_000_000_000;
    let corr: u64 = 0x0000_0000_ABCD_0001;
    let clip: u64 = 0xABCD_0010;
    let anomaly_trace: u64 = 0x0000_0000_BAD0_0042;

    let mut anomaly_span = base_span(0x0101, 1, 44_250, BPRF_FLAG_ANOMALY, "shader_warmup");
    anomaly_span.trace_id = anomaly_trace;
    anomaly_span.req_id = 99;
    anomaly_span.start_mono_ns = ui_mono + 4_520_000_000;
    anomaly_span.arg0 = 18;
    anomaly_span.arg1 = 2;
    let ui_anomaly_batch = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 2,
            pid: 1001,
            wall_epoch_ns: ui_wall,
            mono_base_ns: ui_mono,
            dropped: 0,
            session: "studio-demo",
        },
        &[anomaly_span],
    );

    let mut mode_switch = base_span(0x0102, 1, 85, 0, "Edit->Animate");
    mode_switch.req_id = 1;
    mode_switch.start_mono_ns = ui_mono + 10_000_000;
    mode_switch.arg0 = 1;
    mode_switch.arg1 = 0;
    let mut clip_cold = base_span(0x0103, 1, 2_450, 0, "walk_cycle");
    clip_cold.trace_id = clip;
    clip_cold.req_id = 3;
    clip_cold.start_mono_ns = ui_mono + 100_000_000;
    clip_cold.bytes = 196_608;
    clip_cold.arg0 = 196_608;
    clip_cold.arg1 = 1;
    let mut clip_hit = base_span(0x0103, 1, 120, BPRF_FLAG_CACHE_HIT, "walk_cycle");
    clip_hit.trace_id = clip;
    clip_hit.req_id = 4;
    clip_hit.start_mono_ns = ui_mono + 120_000_000;
    clip_hit.bytes = 196_608;
    clip_hit.arg0 = 196_608;
    let mut drag = base_span(0x0105, 1, 1_450, 0, "ik_wrist_r");
    drag.trace_id = corr;
    drag.req_id = 77;
    drag.start_mono_ns = ui_mono + 4_500_000_000;
    drag.bytes = 128;
    drag.arg0 = 4;
    drag.arg1 = 1;
    let mut custom = base_span(0x7F01, 1, 64, BPRF_FLAG_ERROR, "gpu_marker");
    custom.req_id = 78;
    custom.start_mono_ns = ui_mono + 4_505_000_000;
    custom.bytes = 64;
    let mut ui_bytes = ui_anomaly_batch;
    ui_bytes.extend(encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 1001,
            wall_epoch_ns: ui_wall,
            mono_base_ns: ui_mono,
            dropped: 0,
            session: "studio-demo",
        },
        &[mode_switch, clip_cold, clip_hit, drag, custom],
    ));
    fs::write(dir.join("perf-ui-studio-demo-1001.bperf"), ui_bytes).expect("write ui bperf");

    let daemon_wall = ui_wall + 50_000_000;
    let daemon_mono: u64 = 2_000_000_000;
    let mono_at_ui_offset = |ui_offset: u64| daemon_mono + ui_offset - 50_000_000;
    let mut daemon_chunk = base_span(0x0203, 2, 1_850, BPRF_FLAG_COALESCED | BPRF_FLAG_REGION_FD, "walk_cycle");
    daemon_chunk.trace_id = clip;
    daemon_chunk.req_id = 3;
    daemon_chunk.start_mono_ns = mono_at_ui_offset(100_200_000);
    daemon_chunk.bytes = 196_608;
    daemon_chunk.arg0 = 1;
    daemon_chunk.arg1 = 96;
    let mut daemon_ik = base_span(0x0202, 2, 620, 0, "ik_wrist_r");
    daemon_ik.trace_id = corr;
    daemon_ik.req_id = 77;
    daemon_ik.start_mono_ns = mono_at_ui_offset(4_500_250_000);
    daemon_ik.bytes = 4_096;
    daemon_ik.arg0 = 12;
    daemon_ik.arg1 = 4;
    let mut daemon_publish = base_span(0x0204, 2, 310, BPRF_FLAG_REGION_FD | BPRF_FLAG_POOL_SLOT, "ik_wrist_r");
    daemon_publish.trace_id = corr;
    daemon_publish.req_id = 77;
    daemon_publish.start_mono_ns = mono_at_ui_offset(4_500_880_000);
    daemon_publish.bytes = 16_384;
    daemon_publish.arg0 = 2;
    let mut daemon_anomaly = base_span(0x0201, 2, 120, 0, "daemon_action");
    daemon_anomaly.trace_id = anomaly_trace;
    daemon_anomaly.req_id = 99;
    daemon_anomaly.start_mono_ns = mono_at_ui_offset(4_520_400_000);
    let daemon_bytes = encode_batch(
        &BprfBatch {
            role: 2,
            trigger: 0,
            pid: 1002,
            wall_epoch_ns: daemon_wall,
            mono_base_ns: daemon_mono,
            dropped: 0,
            session: "studio-demo",
        },
        &[daemon_chunk, daemon_ik, daemon_publish, daemon_anomaly],
    );
    fs::write(nested.join("perf-daemon-studio-demo-1002.BPERF"), daemon_bytes)
        .expect("write daemon bperf");
    fs::write(dir.join("notes.txt"), b"not a bperf capture").expect("write note");

    let dir_s = dir.to_string_lossy().into_owned();
    let report_out = sb.ba(&["diag", dir_s.as_str()]).expect("diag dir");
    report_out.assert_ok("P-BB-01-11");
    report_out.assert_no_legacy_error_codes("P-BB-01-11");
    assert!(report_out.stderr.trim().is_empty(), "diag writes no stderr: {}", report_out.stderr);
    let report = &report_out.stdout;
    assert!(!report.trim_start().starts_with('{'), "P-BB-01-11: diag output is native text");
    for section in [
        "=== 1. Processes & Capture Summary ===",
        "=== 2. Latency & Throughput Breakdown by Span Kind ===",
        "=== 3. Correlated Cross-Process trace_id Waterfalls ===",
        "=== 4. Anomaly Report ===",
    ] {
        assert!(report.contains(section), "P-BB-01-11: missing section {section}");
    }
    assert!(
        report.contains("BPRF v1 Flight Recorder Report | files=2 | batches=3 | spans=10 | dropped=0"),
        "P-BB-01-11: header counts: {report}"
    );
    let section1 = report.split("=== 2.").next().unwrap_or("");
    let ui_pos = section1
        .find("perf-ui-studio-demo-1001.bperf")
        .expect("ui capture row");
    let daemon_pos = section1
        .find("perf-daemon-studio-demo-1002.BPERF")
        .expect("daemon capture row");
    assert!(ui_pos < daemon_pos, "P-BB-01-11: UI role sorts before daemon");
    assert!(
        section1.contains("anomaly_frame_gt_33ms,shutdown"),
        "P-BB-01-11: combined triggers on ui capture: {section1}"
    );
    assert!(report.contains("0x7F01"), "P-BB-01-11: custom span kind in hex");
    for highlight in [
        "Edit->Animate | dur=0.085 ms | rpcs=0",
        "walk_cycle | dur=2.450 ms | blob_bytes=196608 | COLD",
        "walk_cycle | dur=0.120 ms | blob_bytes=196608 | CACHE_HIT",
        "count=1 | p50=1.450 ms | p95=1.450 ms | p99=1.450 ms | max=1.450 ms",
    ] {
        assert!(report.contains(highlight), "P-BB-01-11: missing highlight {highlight}");
    }
    assert!(
        report.contains("Trace 0x00000000abcd0001") && report.contains("hops=ui -> daemon"),
        "P-BB-01-11: correlated waterfall: {report}"
    );
    assert!(report.contains("+0.250 ms") && report.contains("+0.880 ms"));
    assert!(
        report.contains("Trace 0x00000000bad00042") && report.contains("| ANOMALY"),
        "P-BB-01-11: anomaly trace waterfall: {report}"
    );
    assert!(
        report.contains("ANOMALIES: 1 anomalous span(s), 1 anomaly-triggered batch(es)"),
        "P-BB-01-11: anomaly summary: {report}"
    );
    assert!(
        report.contains("44.250") && report.contains("shader_warmup") && report.contains("threshold=33.0ms"),
        "P-BB-01-11: anomaly row details: {report}"
    );

    // --trace accepts hex and decimal, filters waterfalls, and uses the same report.
    let corr_dec = format!("{corr}");
    let hex_trace = sb.ba(&["diag", dir_s.as_str(), "--trace", "0xabcd0001"]).expect("diag trace hex");
    let dec_trace = sb.ba(&["diag", dir_s.as_str(), "--trace", corr_dec.as_str()]).expect("diag trace dec");
    let hex_v = ok_json_text(&hex_trace, "P-BB-01-11");
    let dec_v = ok_json_text(&dec_trace, "P-BB-01-11");
    assert_eq!(hex_v, dec_v, "P-BB-01-11: hex and decimal --trace agree");
    assert!(hex_v.contains("Trace 0x00000000abcd0001"));
    assert!(!hex_v.contains("Trace 0x00000000abcd0010"), "P-BB-01-11: --trace filters other waterfalls");
    assert!(!hex_v.contains("Trace 0x00000000bad00042"));

    // --limit truncates with a note; anomaly trace sorts first.
    let limited = sb.ba(&["diag", dir_s.as_str(), "--limit", "1"]).expect("diag limit");
    let limited_text = ok_json_text(&limited, "P-BB-01-11");
    assert!(
        limited_text.contains("Showing 1 of 3 correlated traces (pass --limit <N> for more)."),
        "P-BB-01-11: limit truncation note: {limited_text}"
    );
    assert!(limited_text.contains("Trace 0x00000000bad00042"));
    assert!(!limited_text.contains("Trace 0x00000000abcd0001"));

    // --anomalies-only filters breakdown and waterfalls to anomaly spans.
    let anomalies_only = sb
        .ba(&["diag", dir_s.as_str(), "--anomalies-only"])
        .expect("diag anomalies-only");
    let ao = ok_json_text(&anomalies_only, "P-BB-01-11");
    assert!(ao.contains("ANOMALIES: 1 anomalous span(s)"));
    assert!(ao.contains("Trace 0x00000000bad00042"));
    assert!(!ao.contains("Trace 0x00000000abcd0001"));
    assert!(!ao.contains("ui.mode_switch"), "P-BB-01-11: anomalies-only drops clean spans: {ao}");

    let missing_trace = sb
        .ba(&["diag", dir_s.as_str(), "--trace", "12345"])
        .expect("diag missing trace");
    let mt = ok_json_text(&missing_trace, "P-BB-01-11");
    assert!(mt.contains("No spans matched trace_id 0x0000000000003039 (12345)."));
    assert!(mt.contains("ANOMALIES (trace 0x0000000000003039): 0"));

    // Clean capture prints the exact zero-anomaly line.
    let mut clean_span = base_span(0x0102, 1, 500, 0, "Idle->Edit");
    clean_span.req_id = 1;
    clean_span.start_mono_ns = 1_000_000;
    let clean_bytes = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 2001,
            wall_epoch_ns: ui_wall,
            mono_base_ns: 0,
            dropped: 0,
            session: "clean",
        },
        &[clean_span],
    );
    let clean_path = sb.path("clean.bperf");
    fs::write(&clean_path, clean_bytes).expect("write clean bperf");
    let clean_s = clean_path.to_string_lossy().into_owned();
    let clean_out = sb.ba(&["diag", clean_s.as_str()]).expect("diag clean");
    let clean_text = ok_json_text(&clean_out, "P-BB-01-11");
    assert!(
        clean_text.contains(
            "ANOMALIES: 0 (all frames <= 33.0 ms, input-to-photon <= 50.0 ms, daemon actions <= 100.0 ms)"
        ),
        "P-BB-01-11: zero-anomaly line missing: {clean_text}"
    );
    assert!(
        clean_text.contains("No correlated multi-span traces found."),
        "P-BB-01-11: clean capture has no waterfall: {clean_text}"
    );

    // Help and option validation.
    let help = sb.ba(&["diag", "--help"]).expect("diag help");
    help.assert_ok("P-BB-01-11").assert_no_legacy_error_codes("P-BB-01-11");
    assert!(help.stdout.starts_with("Usage: ba diag"), "diag help usage");
    for (args, code, exit) in [
        (vec!["diag", "--limit", "0", dir_s.as_str()], "VALIDATION_ERROR", 2),
        (vec!["diag", "--limit", "abc", dir_s.as_str()], "VALIDATION_ERROR", 2),
        (vec!["diag", "--trace", "0", dir_s.as_str()], "VALIDATION_ERROR", 2),
        (vec!["diag", "--trace", "nope!", dir_s.as_str()], "VALIDATION_ERROR", 2),
        (vec!["diag", "--bogus", dir_s.as_str()], "PARSE_ERROR", 2),
        (vec!["diag"], "PARSE_ERROR", 2),
    ] {
        let out = sb.ba(&args).expect("diag bad option");
        expect_error_code(&out, "P-BB-01-11", code, exit);
    }

    // Corrupt inputs produce structured errors and never panic.
    let bad_dir = sb.path("bad-bperf");
    fs::create_dir_all(&bad_dir).expect("mkdir bad");
    let empty = bad_dir.join("empty.bperf");
    fs::write(&empty, b"").expect("write empty");
    let out = sb.ba(&["diag", empty.to_string_lossy().as_ref()]).expect("diag empty");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("empty file")),
        "diag empty message: {env}"
    );
    let bad_magic = bad_dir.join("magic.bperf");
    let mut bytes = vec![0u8; 64];
    bytes[..4].copy_from_slice(b"XXXX");
    fs::write(&bad_magic, bytes).expect("write bad magic");
    let out = sb.ba(&["diag", bad_magic.to_string_lossy().as_ref()]).expect("diag magic");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("invalid BPRF magic")),
        "diag magic message: {env}"
    );
    let bad_version = bad_dir.join("version.bperf");
    let mut bytes = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 1,
            wall_epoch_ns: 0,
            mono_base_ns: 0,
            dropped: 0,
            session: "x",
        },
        &[],
    );
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&bad_version, bytes).expect("write bad version");
    let out = sb.ba(&["diag", bad_version.to_string_lossy().as_ref()]).expect("diag version");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("unsupported BPRF version 2")),
        "diag version message: {env}"
    );
    let bad_reserved = bad_dir.join("reserved.bperf");
    let mut bytes = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 1,
            wall_epoch_ns: 0,
            mono_base_ns: 0,
            dropped: 0,
            session: "x",
        },
        &[],
    );
    bytes[10] = 1;
    fs::write(&bad_reserved, bytes).expect("write reserved");
    let out = sb.ba(&["diag", bad_reserved.to_string_lossy().as_ref()]).expect("diag reserved");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("non-zero BPRF header reserved bytes")),
        "diag reserved message: {env}"
    );
    let truncated = bad_dir.join("truncated.bperf");
    let mut bytes = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 1,
            wall_epoch_ns: 0,
            mono_base_ns: 0,
            dropped: 0,
            session: "x",
        },
        &[base_span(0x0102, 1, 1, 0, "a")],
    );
    bytes[32..40].copy_from_slice(&2u64.to_le_bytes());
    fs::write(&truncated, bytes).expect("write truncated");
    let out = sb.ba(&["diag", truncated.to_string_lossy().as_ref()]).expect("diag truncated");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("truncated BPRF span slice")),
        "diag truncated message: {env}"
    );
    let unaligned = bad_dir.join("unaligned.bperf");
    let mut bytes = encode_batch(
        &BprfBatch {
            role: 1,
            trigger: 0,
            pid: 1,
            wall_epoch_ns: 0,
            mono_base_ns: 0,
            dropped: 0,
            session: "x",
        },
        &[],
    );
    bytes.extend_from_slice(&[0u8; 10]);
    fs::write(&unaligned, bytes).expect("write unaligned");
    let out = sb.ba(&["diag", unaligned.to_string_lossy().as_ref()]).expect("diag unaligned");
    let env = expect_error_code(&out, "P-BB-01-11", "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("not a multiple of 64 bytes")),
        "diag unaligned message: {env}"
    );
    let empty_dir = sb.path("empty-bperf-dir");
    fs::create_dir_all(&empty_dir).expect("mkdir empty dir");
    let out = sb.ba(&["diag", empty_dir.to_string_lossy().as_ref()]).expect("diag empty dir");
    let env = expect_error_code(&out, "P-BB-01-11", "NOT_FOUND", 3);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("no .bperf files found")),
        "diag empty dir message: {env}"
    );
    let out = sb.ba(&["diag", "/no/such/capture.bperf"]).expect("diag missing path");
    let env = expect_error_code(&out, "P-BB-01-11", "NOT_FOUND", 3);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("path does not exist")),
        "diag missing message: {env}"
    );

    // Fuzzed bytes never panic and always produce a documented structured result.
    let fuzz_path = sb.path("fuzz.bperf");
    let fuzz_s = fuzz_path.to_string_lossy().into_owned();
    bb_property(
        "P-BB-01-11",
        14,
        gens::tuple((gens::u8_range(0..=3), gens::bytes_len(0..=140))),
        |_cx, (mode, payload)| {
            let data: Vec<u8> = match mode {
                0 => payload,
                1 => {
                    let mut v = b"BPRF\x01\x00\x00\x00".to_vec();
                    v.extend_from_slice(&payload);
                    v
                }
                2 => {
                    let mut v = b"BPRF\x02\x00\x00\x00".to_vec();
                    v.extend_from_slice(&payload);
                    v
                }
                _ => {
                    let mut v = encode_batch(
                        &BprfBatch {
                            role: 1,
                            trigger: 0,
                            pid: 1,
                            wall_epoch_ns: 0,
                            mono_base_ns: 0,
                            dropped: 0,
                            session: "fuzz",
                        },
                        &[],
                    );
                    if let Some(first) = payload.first() {
                        v[8] = first & 0x07;
                    }
                    v.extend_from_slice(&payload);
                    v
                }
            };
            fs::write(&fuzz_path, &data).expect("write fuzz bperf");
            let out = sb.ba(&["diag", fuzz_s.as_str()]).expect("diag fuzz");
            let sig = out.signal();
            prop_assert!(!matches!(sig, Some(4 | 6 | 7 | 8 | 11)), "fatal signal on fuzz: {}", out.summary());
            prop_assert!(
                !out.stderr.contains("panicked at "),
                "panic on fuzz bytes: {}",
                out.summary()
            );
            prop_assert!(
                has_legacy_ba_code(&out.stdout).is_none()
                    && has_legacy_ba_code(&out.stderr).is_none(),
                "legacy code on fuzz: {}",
                out.summary()
            );
            let code = out.code.unwrap_or(-1);
            prop_assert!(matches!(code, 0 | 2 | 3), "documented diag exit on fuzz: {code}");
            if code == 0 {
                prop_assert!(!out.stdout.trim().is_empty(), "successful diag fuzz output empty");
            } else {
                prop_assert!(out.stdout.trim().is_empty(), "error diag fuzz wrote stdout");
                let parsed = serde_json::from_str::<Value>(out.stderr.trim());
                prop_assert!(parsed.is_ok(), "non-JSON fuzz error: {}", out.summary());
                if let Ok(v) = parsed {
                    prop_assert!(
                        matches!(
                            v["error"]["code"].as_str(),
                            Some("VALIDATION_ERROR" | "NOT_FOUND")
                        ),
                        "unexpected fuzz error code: {v}"
                    );
                }
            }
        },
    )
    .check();
}

fn ok_json_text(out: &CmdOut, prop: &str) -> String {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    assert!(out.stderr.trim().is_empty(), "{prop}: unexpected stderr: {}", out.stderr);
    out.stdout.clone()
}

// ---------------------------------------------------------------------------
// P-BB-01-12: runtime/env isolation, tilde, no-daemon reads, scratch, hints
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_12_runtime_env_tilde_scratch_and_hints() {
    let sb = Sandbox::new("t01-rt").expect("sandbox");
    let flag_rt = sb.root.join("rt-flag");
    let env_rt = sb.root.join("rt-env");
    let state_root = sb.root.join("state-root");
    let state_root2 = sb.root.join("state-root2");
    let flag_s = flag_rt.to_string_lossy().into_owned();
    let env_s = env_rt.to_string_lossy().into_owned();
    let state_s = state_root.to_string_lossy().into_owned();
    let state2_s = state_root2.to_string_lossy().into_owned();

    // --runtime-dir wins over BAKU_RUNTIME_DIR and BAKU_STATE_DIR.
    let out = sb
        .ba_env(
            &["--runtime-dir", flag_s.as_str(), "--no-start", "session.ping"],
            &[
                ("BAKU_RUNTIME_DIR", Some(env_s.as_str())),
                ("BAKU_STATE_DIR", Some(state_s.as_str())),
            ],
        )
        .expect("flag runtime");
    expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert!(flag_rt.exists(), "P-BB-01-12: --runtime-dir selected");
    assert!(!env_rt.exists() && !state_root.exists());

    // BAKU_RUNTIME_DIR wins over BAKU_STATE_DIR.
    let out = sb
        .ba_env(
            &["--no-start", "session.ping"],
            &[
                ("BAKU_RUNTIME_DIR", Some(env_s.as_str())),
                ("BAKU_STATE_DIR", Some(state_s.as_str())),
            ],
        )
        .expect("env runtime");
    expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert!(env_rt.exists(), "P-BB-01-12: BAKU_RUNTIME_DIR selected");
    assert!(!state_root.exists());

    // BAKU_STATE_DIR/runtime is the fallback.
    let out = sb
        .ba_env(
            &["--no-start", "session.ping"],
            &[
                ("BAKU_RUNTIME_DIR", None),
                ("BAKU_STATE_DIR", Some(state2_s.as_str())),
            ],
        )
        .expect("state runtime");
    expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert!(state_root2.join("runtime").exists(), "P-BB-01-12: BAKU_STATE_DIR/runtime selected");
    assert!(!sb.home.join(".baku").exists());

    // HOME/.baku is the final fallback.
    let out = sb
        .ba_env(
            &["--no-start", "session.ping"],
            &[("BAKU_RUNTIME_DIR", None), ("BAKU_STATE_DIR", None)],
        )
        .expect("home runtime");
    expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert!(sb.home.join(".baku").exists(), "P-BB-01-12: ~/.baku fallback");

    // Tilde expansion for --runtime-dir and --socket.
    let out = sb
        .ba_env(
            &["--runtime-dir", "~/ti", "--no-start", "session.ping"],
            &[("BAKU_RUNTIME_DIR", None), ("BAKU_STATE_DIR", None)],
        )
        .expect("tilde runtime");
    expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert!(sb.home.join("ti").exists(), "P-BB-01-12: --runtime-dir ~ expands");
    let out = sb
        .ba(&["--socket", "~/s.sock", "--no-start", "--session", "x", "session.ping"])
        .expect("tilde socket");
    let env = expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    let expected_sock = sb.home.join("s.sock").to_string_lossy().into_owned();
    assert_eq!(
        env["error"]["details"]["socket"],
        json!(expected_sock),
        "P-BB-01-12: --socket ~ expands: {env}"
    );

    // Deep runtime dir names the BAKU_RUNTIME_DIR way out.
    let deep = sb
        .root
        .join("d".repeat(40))
        .join("e".repeat(40))
        .join("f".repeat(40));
    let deep_s = deep.to_string_lossy().into_owned();
    let out = sb
        .ba(&["--runtime-dir", deep_s.as_str(), "--daemon", "--session", "deep", "session.ping"])
        .expect("deep runtime");
    let env = expect_error_code(&out, "P-BB-01-12", "CONNECTION_ERROR", 1);
    assert_eq!(
        env["error"]["fix_hint"],
        json!("Set BAKU_RUNTIME_DIR to a short folder you can write, e.g. BAKU_RUNTIME_DIR=/tmp/baku."),
        "P-BB-01-12: runtime hint: {env}"
    );
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("socket path") && m.contains("100-byte")),
        "P-BB-01-12: socket length message: {env}"
    );
    assert!(!deep.join("sessions/deep.json").exists(), "P-BB-01-12: no session record on refusal");

    // Read-only commands and session queries must not start a daemon or write runtime state.
    let ro = Sandbox::new("t01-readonly").expect("readonly sandbox");
    let rt = &ro.runtime_dir;
    for args in [
        vec!["commands", "--json"],
        vec!["describe", "session.ping", "--json"],
        vec!["search", "render", "--json"],
        vec!["guide", "--list"],
        vec!["changelog", "--list"],
        vec!["--version"],
        vec!["--no-start", "session.list", "--json"],
    ] {
        let out = ro.ba(&args).expect("read-only command");
        out.assert_ok("P-BB-01-12");
    }
    assert!(
        !runtime_has_any_file(rt),
        "P-BB-01-12: read-only offline commands must not write runtime files"
    );
    let list = ok_json(
        &ro.ba(&["--no-start", "session.list", "--json"]).expect("session.list"),
        "P-BB-01-12",
    );
    assert_eq!(list["entries"], json!([]));
    assert_eq!(list["sessions"], json!([]));
    let missing = ro
        .ba(&["--no-start", "--session", "ghost", "session.info"])
        .expect("session.info missing");
    expect_error_code(&missing, "P-BB-01-12", "NOT_FOUND", 3);
    assert!(
        !runtime_has_session_state(&ro),
        "P-BB-01-12: a read-only query must not create a socket or record"
    );

    // Startup prunes dead-PID scratch dirs, preserves live and unrelated dirs.
    let dead = dead_pid();
    let scratch = rt.join("scratch");
    fs::create_dir_all(&scratch).expect("mkdir scratch");
    let stale = scratch.join(format!("ghost-{dead}"));
    let own = scratch.join(format!("ghost-{}", std::process::id()));
    let unrelated = scratch.join("not-a-scratch");
    for dir in [&stale, &own, &unrelated] {
        fs::create_dir_all(dir).expect("mkdir scratch child");
        fs::write(dir.join("keep.bin"), b"x").expect("write scratch file");
    }
    let help = ro.ba(&["--help"]).expect("ba --help");
    help.assert_ok("P-BB-01-12");
    assert!(!stale.exists(), "P-BB-01-12: dead-pid scratch dir pruned");
    assert!(own.exists(), "P-BB-01-12: live pid scratch dir preserved");
    assert!(unrelated.exists(), "P-BB-01-12: unrelated scratch dir preserved");
}

#[test]
fn p_bb_01_12_daemon_beside_symlink() {
    let sb = Sandbox::new("t01-symlink").expect("sandbox");
    let root = sb.root.join("sym");
    let install_prefix = root.join("install");
    let install_bin = install_prefix.join("bin");
    let links = root.join("links");
    fs::create_dir_all(&install_bin).expect("mkdir install bin");
    fs::create_dir_all(&links).expect("mkdir links");
    let dst_ba = install_bin.join("ba");
    fs::copy(&sb.bins.ba, &dst_ba).expect("copy ba binary");
    fs::set_permissions(&dst_ba, fs::Permissions::from_mode(0o755)).expect("chmod ba");
    let src_prefix = sb.bins.ba.parent().and_then(Path::parent);
    if let Some(prefix) = src_prefix {
        let src_lib = prefix.join("lib");
        for name in ["libba_ffi.so", "libba_ffi.dylib"] {
            let src = src_lib.join(name);
            if src.is_file() {
                let dst_lib = install_prefix.join("lib");
                fs::create_dir_all(&dst_lib).expect("mkdir install lib");
                fs::copy(&src, dst_lib.join(name)).expect("copy sibling lib");
            }
        }
    }
    if let Some(prefix) = src_prefix {
        let src_bindings = prefix.join("bindings/blood");
        let dst_bindings = install_prefix.join("bindings/blood");
        if src_bindings.is_dir() && !dst_bindings.exists() {
            fs::create_dir_all(install_prefix.join("bindings")).expect("mkdir install bindings");
            let _ = std::os::unix::fs::symlink(&src_bindings, &dst_bindings);
        }
    }
    let link_ba = links.join("ba");
    std::os::unix::fs::symlink(&dst_ba, &link_ba).expect("symlink ba");
    let rt = root.join("runtime");

    let mut cmd = sb.command(&link_ba);
    cmd.args(["--session", "symlinked", "daemon", "start"]);
    cmd.env_remove("BAKU_DAEMON_BIN");
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("BAKU_RUNTIME_DIR", &rt);
    if src_prefix.is_some() {
        let dst_lib = install_prefix.join("lib");
        if dst_lib.join("libba_ffi.so").is_file() || dst_lib.join("libba_ffi.dylib").is_file() {
            let var = if cfg!(target_os = "macos") {
                "DYLD_LIBRARY_PATH"
            } else {
                "LD_LIBRARY_PATH"
            };
            cmd.env(var, &dst_lib);
        }
    }
    let out = run_command(cmd, None, Duration::from_secs(20)).expect("run symlinked ba");
    out.assert_ok("P-BB-01-12");
    let started = out.json().expect("P-BB-01-12 start json");
    let pid = started["pid"]
        .as_u64()
        .or_else(|| started["result"]["pid"].as_u64())
        .unwrap_or(0);
    assert!(pid > 0, "P-BB-01-12: daemon start must report a pid: {started}");
    #[cfg(target_os = "linux")]
    {
        let exe = fs::read_link(format!("/proc/{pid}/exe")).expect("read daemon /proc/pid/exe");
        let canon_ba = fs::canonicalize(&dst_ba).expect("canonical dst_ba");
        assert_eq!(
            exe, canon_ba,
            "P-BB-01-12: symlinked ba must self-exec canonical ba, not a symlink or PATH binary"
        );
        let cmdline = fs::read(format!("/proc/{pid}/cmdline")).expect("read daemon cmdline");
        let argv: Vec<String> = cmdline
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        assert_eq!(
            (argv.get(1).map(String::as_str), argv.get(2).map(String::as_str)),
            (Some("daemon"), Some("serve")),
            "P-BB-01-12: daemon must be launched as `ba daemon serve ...`, got {argv:?}"
        );
    }
    let mut stop = sb.command(&link_ba);
    stop.args(["--session", "symlinked", "daemon", "stop"]);
    stop.env_remove("BAKU_DAEMON_BIN");
    stop.env("PATH", "/usr/bin:/bin");
    stop.env("BAKU_RUNTIME_DIR", &rt);
    let stop_out = run_command(stop, None, Duration::from_secs(20)).expect("stop symlinked ba");
    stop_out.assert_ok("P-BB-01-12 stop");
}

// ---------------------------------------------------------------------------
// P-BB-01-13: daemon lifecycle, status/list/stop, auth
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_13_daemon_lifecycle_auth_and_status() {
    let sb = Sandbox::new("t01-daemon").expect("sandbox");

    // Offline status for an absent session reports not_found and the expected socket path.
    let ghost = ok_json(
        &sb.ba(&["--session", "ghost", "daemon", "status"]).expect("daemon status ghost"),
        "P-BB-01-13",
    );
    assert_eq!(ghost["session_id"], json!("ghost"));
    assert_eq!(ghost["running"], json!(false));
    assert_eq!(ghost["pid"], Value::Null);
    assert_eq!(ghost["socket_exists"], json!(false));
    assert_eq!(
        ghost["socket_path"],
        json!(socket_path_for(&sb.runtime_dir, "ghost").to_string_lossy().into_owned())
    );
    assert_eq!(ghost["status"], json!("not_found"));

    // A normal command auto-starts the daemon through the supervisor.
    let ping = ok_json(
        &sb.ba(&["--session", "auto", "session.ping"]).expect("auto start ping"),
        "P-BB-01-13",
    );
    assert_eq!(ping["pong"], json!(true));
    assert_eq!(ping["session_id"], json!("auto"));
    let record = sb.session_record("auto").expect("session record");
    let record_socket = record.socket_path.clone();

    let status = ok_json(
        &sb.ba(&["--session", "auto", "daemon", "status"]).expect("daemon status"),
        "P-BB-01-13",
    );
    assert_eq!(status["session_id"], json!("auto"));
    assert_eq!(status["running"], json!(true));
    assert_eq!(status["healthy"], json!(true));
    let record_pid = status["pid"].as_u64().expect("status pid") as u32;
    assert!(record_pid > 0);
    assert!(
        process_alive(record_pid),
        "P-BB-01-13: auto-started daemon must be alive"
    );
    assert_eq!(status["socket_exists"], json!(true));
    assert_eq!(
        status["socket_path"],
        json!(record_socket.to_string_lossy().into_owned())
    );

    let info = ok_json(
        &sb.ba(&["--session", "auto", "session.info"]).expect("session.info"),
        "P-BB-01-13",
    );
    assert_eq!(info["session_id"], json!("auto"));
    assert!(info["blender_version"].as_str().is_some_and(|s| !s.is_empty()));

    let listed = ok_json(
        &sb.ba(&["daemon", "list", "--json"]).expect("daemon list"),
        "P-BB-01-13",
    );
    let sessions = listed["sessions"].as_array().expect("sessions");
    assert!(
        sessions.iter().any(|s| s["session_id"] == json!("auto") && s["running"] == json!(true)),
        "P-BB-01-13: daemon list includes auto: {listed}"
    );
    assert_eq!(listed["count"].as_u64().map(|n| n as usize), Some(sessions.len()));

    // Wrong or missing tokens are rejected with AUTH_ERROR exit 2.
    let sock_s = record_socket.to_string_lossy().into_owned();
    let wrong = sb
        .ba(&["--socket", sock_s.as_str(), "--token", "wrong", "session.ping"])
        .expect("wrong token");
    expect_error_code(&wrong, "P-BB-01-13", "AUTH_ERROR", 2);
    let empty_rt = sb.path("no-record-rt");
    fs::create_dir_all(&empty_rt).expect("create empty runtime dir");
    let empty_rt_s = empty_rt.to_string_lossy().into_owned();
    let missing = sb
        .ba(&[
            "--socket",
            sock_s.as_str(),
            "--runtime-dir",
            empty_rt_s.as_str(),
            "session.ping",
        ])
        .expect("missing token");
    expect_error_code(&missing, "P-BB-01-13", "AUTH_ERROR", 2);

    // stop --session waits for the process and cleans socket/record.
    let stop = ok_json(
        &sb.ba(&["--session", "auto", "daemon", "stop"]).expect("daemon stop"),
        "P-BB-01-13",
    );
    assert_eq!(stop["session_id"], json!("auto"));
    assert_eq!(stop["stopped"], json!(true));
    assert!(!process_alive(record_pid), "P-BB-01-13: stop must wait for process exit");
    wait_path_gone(&record_socket, Duration::from_secs(5)).expect("socket removed after stop");
    let after = ok_json(
        &sb.ba(&["--session", "auto", "daemon", "status"]).expect("status after stop"),
        "P-BB-01-13",
    );
    assert_eq!(after["running"], json!(false));

    // daemon start + stop --all.
    let started = ok_json(
        &sb.ba(&["daemon", "start", "--session", "life"]).expect("daemon start"),
        "P-BB-01-13",
    );
    assert_eq!(started["session_id"], json!("life"));
    assert_eq!(started["running"], json!(true));
    let life_pid = started["pid"].as_u64().expect("life pid") as u32;
    let life_socket = PathBuf::from(started["socket_path"].as_str().expect("life socket"));
    assert!(process_alive(life_pid));
    let all = ok_json(
        &sb.ba(&["daemon", "stop", "--all", "--json"]).expect("daemon stop all"),
        "P-BB-01-13",
    );
    assert_eq!(all["all"], json!(true));
    assert!(all["stopped_count"].as_u64().is_some_and(|n| n >= 1), "stop all count: {all}");
    assert!(
        all["sessions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["session_id"] == json!("life") && s["stopped"] == json!(true))),
        "stop all lists life: {all}"
    );
    assert!(!process_alive(life_pid), "P-BB-01-13: stop --all waits for process exit");
    wait_path_gone(&life_socket, Duration::from_secs(5)).expect("life socket removed");
    let none = ok_json(
        &sb.ba(&["daemon", "stop", "--all", "--json"]).expect("daemon stop all empty"),
        "P-BB-01-13",
    );
    assert_eq!(none["stopped_count"], json!(0));
    assert_eq!(none["sessions"], json!([]));

    // daemon flag conflicts and usage errors.
    for (args, msg) in [
        (vec!["--session", "x", "daemon", "stop", "--all"], "cannot combine --all with a specific session name"),
        (vec!["daemon", "restart", "--all"], "--all is only supported for 'ba daemon stop'"),
        (vec!["daemon", "stop", "--kill", "--all", "--session", "x"], "cannot combine --all"),
    ] {
        let out = sb.ba(&args).expect("daemon bad flags");
        let env = expect_error_code(&out, "P-BB-01-13", "PARSE_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains(msg)),
            "P-BB-01-13: daemon flag error for {args:?}: {env}"
        );
    }
    let bad_op = sb.ba(&["daemon"]).expect("daemon no op");
    let env = expect_error_code(&bad_op, "P-BB-01-13", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("needs one of start, stop, status, restart, list")),
        "P-BB-01-13: daemon usage: {env}"
    );
    let conflict = sb.ba(&["--session", "a", "daemon", "stop", "b"]).expect("daemon session conflict");
    let env = expect_error_code(&conflict, "P-BB-01-13", "PARSE_ERROR", 2);
    assert!(
        env["error"]["message"].as_str().is_some_and(|m| m.contains("conflicting session names")),
        "P-BB-01-13: daemon conflict: {env}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-01-8: offline `ba update` validation safety (never touches the network)
// ---------------------------------------------------------------------------

#[test]
fn p_bb_01_8_update_offline_validation_safety() {
    let sb = Sandbox::new("t01-update").expect("sandbox");
    let prefix = sb.path("install-prefix");
    let bin = sb.path("bin-dir");
    let p = prefix.to_string_lossy().into_owned();
    let b = bin.to_string_lossy().into_owned();
    let p_str = p.as_str();
    let b_str = b.as_str();
    let versions_bin = format!("{p}/versions/bin");
    let current_bin = format!("{p}/current/bin");
    let skills_dir = format!("{p}/skills/x");

    let cases: Vec<(Vec<&str>, &str)> = vec![
        (
            vec!["update", "--check", "--force", "--prefix", p_str, "--install-dir", b_str],
            "Use either --check or --force",
        ),
        (
            vec!["update", "--channel", "nightly", "--prefix", p_str, "--install-dir", b_str],
            "Channel must be stable or dev",
        ),
        (
            vec!["update", "--channel", "stable", "--channel", "dev", "--prefix", p_str, "--install-dir", b_str],
            "Repeated --channel",
        ),
        (vec!["update", "--channel", "--prefix", p_str], "--channel needs a value"),
        (
            vec!["update", "--prefix", "/", "--install-dir", b_str],
            "Cannot install at a filesystem root",
        ),
        (
            vec!["update", "--prefix", p_str, "--install-dir", versions_bin.as_str()],
            "The command directory must be outside current, versions and skills",
        ),
        (
            vec!["update", "--prefix", p_str, "--install-dir", current_bin.as_str()],
            "The command directory must be outside current, versions and skills",
        ),
        (
            vec!["update", "--prefix", p_str, "--install-dir", skills_dir.as_str()],
            "The command directory must be outside current, versions and skills",
        ),
        (vec!["update", "--bogus"], "Unknown update option: --bogus"),
        (
            vec!["update", "--notes", "--channel", "nightly", "--prefix", p_str, "--install-dir", b_str],
            "Channel must be stable or dev",
        ),
    ];
    for (args, message) in &cases {
        let out = sb.ba(args).expect("ba update validation");
        let env = expect_error_code(&out, "P-BB-01-8", "VALIDATION_ERROR", 2);
        assert_eq!(
            env["error"]["fix_hint"],
            json!("Run ba update --help."),
            "P-BB-01-8: update hint for {args:?}: {env}"
        );
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains(*message)),
            "P-BB-01-8: update error for {args:?} must contain {message:?}: {env}"
        );
    }
    let env_cases: [(&str, String, Vec<&str>, &str); 3] = [
        (
            "BAKU_CHANNEL",
            "nightly".to_owned(),
            vec!["update", "--prefix", p_str, "--install-dir", b_str],
            "Channel must be stable or dev",
        ),
        (
            "BAKU_INSTALL",
            versions_bin.clone(),
            vec!["update", "--prefix", p_str],
            "The command directory must be outside current, versions and skills",
        ),
        (
            "BAKU_PREFIX",
            "/".to_owned(),
            vec!["update", "--install-dir", b_str],
            "Cannot install at a filesystem root",
        ),
    ];
    for (env_name, env_value, args, message) in &env_cases {
        let out = sb
            .ba_env(args, &[(*env_name, Some(env_value.as_str()))])
            .expect("ba update env validation");
        let env = expect_error_code(&out, "P-BB-01-8", "VALIDATION_ERROR", 2);
        assert!(
            env["error"]["message"].as_str().is_some_and(|m| m.contains(*message)),
            "P-BB-01-8: env {} error: {env}",
            *env_name
        );
    }
    assert!(
        !prefix.exists(),
        "P-BB-01-8: validation failures must not create the install prefix"
    );
    assert!(!bin.exists(), "P-BB-01-8: validation failures must not create the bin dir");

    // A malformed install receipt fails validation before any network access.
    let bad_prefix = sb.path("bad-prefix");
    fs::create_dir_all(&bad_prefix).expect("mkdir bad prefix");
    let receipt = bad_prefix.join("install.json");
    fs::write(&receipt, "{not-json").expect("write bad receipt");
    let bp = bad_prefix.to_string_lossy().into_owned();
    let out = sb
        .ba(&["update", "--prefix", bp.as_str(), "--install-dir", b_str])
        .expect("ba update bad receipt");
    let env = expect_error_code(&out, "P-BB-01-8", "VALIDATION_ERROR", 2);
    assert_eq!(env["error"]["fix_hint"], json!("Run ba update --help."));
    assert_eq!(fs::read_to_string(&receipt).expect("receipt still readable"), "{not-json");
    let entries: Vec<String> = fs::read_dir(&bad_prefix)
        .expect("read bad prefix")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["install.json".to_owned()], "P-BB-01-8: failed update wrote into prefix");

    let help = sb.ba(&["update", "--help"]).expect("update help");
    help.assert_ok("P-BB-01-8").assert_no_legacy_error_codes("P-BB-01-8");
    assert!(
        help.stdout.starts_with("Usage: ba update") && help.stdout.contains("--check") && help.stdout.contains("--force"),
        "P-BB-01-8: update help usage: {}",
        help.stdout
    );
}

// ---------------------------------------------------------------------------
// P-BB-01-17: GPU tiny render through the Blood front door (--gpu only)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "gpu"]
fn gpu_p_bb_01_17_blood_render_frontdoor() {
    require_gpu("P-BB-01-17");
    let _ = require_blood("P-BB-01-17");
    let sb = Sandbox::new_gpu("t01-gpu").expect("gpu sandbox");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let out_png = sb.path("out.png");
    let out_s = out_png.to_string_lossy().into_owned();
    let run_out = sb
        .run_blood(
            "gpu",
            script,
            &["--preset", "workbench", "--size", "64x48", "--render", &out_s],
        )
        .expect("ba run render");
    run_out.assert_ok("P-BB-01-17").assert_no_legacy_error_codes("P-BB-01-17");
    let result = ok_json(&run_out, "P-BB-01-17");
    assert_eq!(result["ok"], json!(true), "P-BB-01-17: run result ok: {result}");
    assert!(result["artifacts"].is_object(), "P-BB-01-17: artifacts object: {result}");
    let img = read_image(&out_png).expect("independent PNG oracle reads render");
    assert_eq!((img.width, img.height), (64, 48), "P-BB-01-17: render dimensions");
    assert!(img.mean_luma > 0.0, "P-BB-01-17: render is not all black");
    assert!(img.non_black_frac > 0.05, "P-BB-01-17: render has visible pixels");
    assert!(img.distinct_colors >= 2, "P-BB-01-17: render has more than one colour");

    // Negative verification: a different preset must change the pixels.
    let wire_png = sb.path("wire.png");
    let wire_s = wire_png.to_string_lossy().into_owned();
    let wire_out = sb
        .run_blood(
            "gpu-wire",
            script,
            &["--preset", "wireframe", "--size", "64x48", "--render", &wire_s],
        )
        .expect("ba run wireframe");
    wire_out.assert_ok("P-BB-01-17");
    let wire_img = read_image(&wire_png).expect("wireframe PNG oracle");
    assert_eq!((wire_img.width, wire_img.height), (64, 48));
    let diff = image_diff(&img, &wire_img).expect("image diff");
    assert!(
        diff.changed_frac > 0.01,
        "P-BB-01-17: changing preset must change pixels (changed_frac={})",
        diff.changed_frac
    );
}
