//! T05: black-box tests for Blood script execution (`ba run` and `program.run`),
//! warm-session incremental edits, transactional rollback, compilation cache, and
//! CLI/RPC diagnostics.
#![cfg(unix)]

use ba_tear_bb::locks::{life_lock_path, socket_path_for};
use ba_tear_bb::oracles::{ImageDiff, ImageStats, image_diff, read_blend, read_glb, read_image};
use ba_tear_bb::{
    Client, CmdOut, Daemon, DaemonOpts, ErrorCode, PROTOCOL_VERSION, Sandbox, SandboxOpts,
    assert_no_legacy_ba_code, bb_property, require_blood, run_command, wait_path_gone, wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;
use tear_pbt::prelude::*;

const EXT: &str = std::env::consts::DLL_EXTENSION;
const RUN_TIMEOUT: Duration = Duration::from_secs(120);

fn is_valid_plugin_name(name: &str) -> bool {
    let suffix = format!(".{EXT}");
    name.strip_suffix(&suffix).is_some_and(|stem| {
        stem.len() == 64
            && stem
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn valid_plugin_name(seed: u8) -> String {
    let hex = format!("{seed:02x}").repeat(32);
    format!("{hex}.{EXT}")
}

fn ok_result(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result().unwrap_or_else(|e| {
        panic!(
            "{prop}: stdout is not a JSON result: {e:#}\n{}",
            out.summary()
        )
    })
}

fn check_cli_error(out: &CmdOut, prop: &str, expected_code: &str, expected_exit: i32) -> Value {
    out.assert_exit(prop, expected_exit);
    out.assert_no_legacy_error_codes(prop);
    let envelope = out.err_json().unwrap_or_else(|e| {
        panic!(
            "{prop}: stderr is not a JSON error envelope: {e:#}\n{}",
            out.summary()
        )
    });
    assert_eq!(envelope["ok"], false, "{prop}: {envelope}");
    assert_eq!(
        envelope["error"]["code"], expected_code,
        "{prop}: unexpected error code: {envelope}"
    );
    assert!(
        envelope["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.trim().is_empty()),
        "{prop}: empty error message: {envelope}"
    );
    envelope
}

fn run_stdin(sb: &Sandbox, args: &[&str], stdin: &[u8]) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    run_command(cmd, Some(stdin), RUN_TIMEOUT).expect("spawn ba with stdin")
}

fn run_stdin_env(sb: &Sandbox, args: &[&str], stdin: &[u8], env: &[(&str, &str)]) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    for (key, value) in env {
        cmd.env(key, value);
    }
    run_command(cmd, Some(stdin), RUN_TIMEOUT).expect("spawn ba with stdin and env")
}

fn inspect_detail(sb: &Sandbox, session: &str, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "scene.inspect", &json!({"detail": true}))
        .expect("spawn scene.inspect");
    ok_result(&out, prop)
}

fn session_info(sb: &Sandbox, session: &str, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "session.info", &json!({"digest": true}))
        .expect("spawn session.info");
    ok_result(&out, prop)
}

fn render_frame_png(
    sb: &Sandbox,
    session: &str,
    rel: &str,
    width: u32,
    height: u32,
    prop: &str,
) -> ImageStats {
    let path = sb.path(rel);
    let path_str = path.to_string_lossy().into_owned();
    let out = sb
        .ba_json(
            session,
            "render.frame",
            &json!({
                "path": path_str,
                "preset": "workbench",
                "device": "CPU",
                "width": width,
                "height": height,
            }),
        )
        .expect("spawn render.frame");
    ok_result(&out, prop);
    read_image(&path).unwrap_or_else(|e| panic!("{prop}: decode {}: {e:#}", path.display()))
}

fn render_views(
    sb: &Sandbox,
    script: &str,
    views: &str,
    columns: Option<&str>,
    file: &str,
    prop: &str,
) -> ImageStats {
    let mut args = vec![
        "run",
        script,
        "--session",
        "views",
        "--reset",
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "64x64",
        "--views",
        views,
    ];
    if let Some(cols) = columns {
        args.push("--columns");
        args.push(cols);
    }
    args.push("--render");
    args.push(file);
    let out = sb.ba(&args).expect("views run");
    let env = ok_result(&out, prop);
    let sheet = &env["artifacts"]["contact_sheet"];
    assert_eq!(sheet["is_blank"], false, "{prop}: {views} {sheet}");
    let path = PathBuf::from(sheet["path"].as_str().expect("sheet path"));
    assert!(path.is_file(), "{prop}: missing sheet for {views}");
    read_image(&path).expect("decode contact sheet")
}

fn image_diff_ok(a: &ImageStats, b: &ImageStats, prop: &str) -> ImageDiff {
    image_diff(a, b).unwrap_or_else(|e| panic!("{prop}: image diff failed: {e:#}"))
}

fn rows_of_type<'a>(detail: &'a Value, kind: &str, prop: &str) -> Vec<&'a Value> {
    let rows = detail["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: scene.inspect has no objects array: {detail}"));
    rows.iter()
        .filter(|row| row["type"].as_str() == Some(kind))
        .collect()
}

fn locate_row<'a>(detail: &'a Value, name: &str, prop: &str) -> &'a Value {
    let rows = detail["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: scene.inspect has no objects array: {detail}"));
    let mut found = rows.iter().filter(|row| row["name"].as_str() == Some(name));
    let first = found
        .next()
        .unwrap_or_else(|| panic!("{prop}: object '{name}' missing from scene.inspect: {detail}"));
    assert!(
        found.next().is_none(),
        "{prop}: object '{name}' appears more than once in scene.inspect"
    );
    first
}

fn material_names(detail: &Value, prop: &str) -> Vec<String> {
    let entries = detail["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: scene.inspect has no materials array: {detail}"));
    let mut names: Vec<String> = entries
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_owned)
                .or_else(|| entry["name"].as_str().map(str::to_owned))
                .unwrap_or_else(|| panic!("{prop}: material entry without a name: {entry}"))
        })
        .collect();
    names.sort();
    names
}

fn vec3_from(value: &Value, prop: &str) -> [f64; 3] {
    let arr = value
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: expected 3-vector, got {value}"));
    assert_eq!(arr.len(), 3, "{prop}: expected 3-vector, got {value}");
    let mut out = [0.0f64; 3];
    for (index, item) in arr.iter().enumerate() {
        out[index] = item
            .as_f64()
            .unwrap_or_else(|| panic!("{prop}: non-number in 3-vector {value}"));
    }
    out
}

fn assert_vec3_close(actual: [f64; 3], expected: [f64; 3], tol: f64, prop: &str, label: &str) {
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "{prop}: {label}[{index}] got {got}, expected {want} (tol {tol})"
        );
    }
}

fn fnum(value: f64) -> String {
    let mut s = format!("{value:.4}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" { "0.0".to_owned() } else { s }
}

fn write_executable(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create wrapper directory");
    }
    fs::write(path, body).expect("write wrapper script");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod wrapper script");
}

fn logging_wrapper(dir: &Path, real: &Path, log: &Path) -> PathBuf {
    let path = dir.join("blood-logging");
    let body = format!(
        "#!/bin/sh\ncase \"$1\" in --version) exec '{}' \"$@\" ;; esac\nprintf '%s\\n' \"$*\" >> '{}'\nexec '{}' \"$@\"\n",
        real.display(),
        log.display(),
        real.display()
    );
    write_executable(&path, &body);
    path
}

fn log_lines(path: &Path) -> usize {
    fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

fn shutdown_clean(sb: &Sandbox, session: &str, prop: &str) {
    let socket = socket_path_for(&sb.runtime_dir, session);
    let life = life_lock_path(&sb.runtime_dir, session);
    sb.shutdown_session(session);
    wait_path_gone(&socket, Duration::from_secs(10)).unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        &format!("{prop}: session {session} cleanup"),
        || sb.session_record(session).is_none() && !life.exists() && !socket.exists(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
}

fn assert_no_run_leaks(sb: &Sandbox, prop: &str) {
    for sub in ["sessions", "locks", "sockets", "run"] {
        let dir = sb.runtime_dir.join(sub);
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with("run-"),
                "{prop}: leaked ephemeral file '{name}' in {}",
                dir.display()
            );
        }
    }
}

fn count_plugin_files(cache_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(&format!(".{EXT}")))
        })
        .count()
}

fn raw_call(client: &mut Client, cmd: &str, params: Value) -> Value {
    let frame = json!({
        "id": format!("raw-{cmd}"),
        "cmd": cmd,
        "params": params,
        "protocol": PROTOCOL_VERSION,
    });
    client.progress.clear();
    client
        .call_raw(&frame)
        .unwrap_or_else(|e| panic!("call_raw {cmd} failed: {e}"))
        .unwrap_or_else(|| panic!("call_raw {cmd}: connection closed"))
}

fn run_parallel(sb: &Sandbox, scripts: &[String], prop: &str) -> Vec<CmdOut> {
    thread::scope(|scope| {
        let handles: Vec<_> = scripts
            .iter()
            .map(|script| {
                let mut cmd = sb.ba_cmd();
                cmd.args(["run", "-", "--no-qa"]);
                scope.spawn(move || run_command(cmd, Some(script.as_bytes()), RUN_TIMEOUT))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .expect("join parallel ba")
                    .unwrap_or_else(|e| panic!("{prop}: parallel ba failed: {e:#}"))
            })
            .collect()
    })
}

const ARG_SCRIPT_BODY: &str = r#"use baku;

priv fn pair_at(i: u32) -> str needs { baku.Baku } {
    match baku.arg_at(i) {
        .Some { value: a } => "${a.key}=${a.value}",
        .None => "none",
    }
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let a = baku.arg_str("a", "dflt")
    let b = baku.arg_str("b", "dflt")
    let k = baku.arg_str("k", "dflt")
    let c = baku.arg_u32("c", 0u32)
    let z = baku.arg_u32("z", 7u32)
    let x = baku.arg_i32("x", 9i32)
    let y = baku.arg_i32("y", 8i32)
    let d = baku.arg_bool("d", false)
    let w = baku.arg_bool("w", false)
    let fx = baku.arg_f32("fx", 0.0)
    let n = baku.arg_count()
    let _ = s.box("ArgProbeBox", 0.5, 0.5, 0.5)?.at(fx, -0.75, 0.0)?
    let p0 = pair_at(0u32)
    let p1 = pair_at(1u32)
    let p5 = pair_at(5u32)
    let line = "a=${a};b=${b};c=${c};d=${d};k=${k};x=${x};y=${y};z=${z};w=${w};n=${n};p0=${p0};p1=${p1};p5=${p5}\n"
    std.sys.Stdio.write_out(std.bytes.of_str(line)) ?? ()
}
"#;

const CACHE_SCRIPT_V1: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let v = baku.arg_str("v", "dflt")
    let _ = s.box("BoxV1", 1.0, 1.0, 1.0)?
    std.sys.Stdio.write_out(std.bytes.of_str("v=${v}\n")) ?? ()
    s.lint()?
}
"#;

const CACHE_SCRIPT_V2: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let v = baku.arg_str("v", "dflt")
    let _ = s.box("BoxV2", 1.0, 1.0, 1.0)?
    std.sys.Stdio.write_out(std.bytes.of_str("v=${v}\n")) ?? ()
    s.lint()?
}
"#;

const WARM_BASE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.12, 0.14, 0.18)?
    let mat = s.material("WarmMat", baku.pbr(0.75, 0.2, 0.15, 0.1, 0.35))?
    let _ = s.box("BaseBox", 1.4, 1.0, 0.8)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(400.0, 0.2).at(2.0, -2.5, 3.0).color(0.95, 0.9, 0.85))?
    s.shot(baku.Shot { frame: 0u32, name: "WarmCam", camera: baku.camera(38.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;

const ROLLBACK_BASE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("RollBase", baku.pbr(0.30, 0.40, 0.50, 0.15, 0.35))?
    let _ = s.box("AnchorBox", 1.2, 0.9, 0.7)?.at(0.5, -0.25, 0.6)?.rot(0.0, 0.0, 0.2)?.mat(mat)?
    let _ = s.light(baku.point(250.0, 0.4).at(1.5, -2.5, 3.5).color(0.9, 0.85, 0.8))?
    s.shot(baku.Shot { frame: 0u32, name: "RollCam", camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5) })?
    s.lint()?
}
"#;

const ROLLBACK_PROBE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let info = s.scene_info()?
    assert info.mesh_count == 1u32
    assert info.material_count == 1u32
    assert info.light_count == 1u32
    assert info.camera_count == 1u32
    let box_obj = s.object("AnchorBox")?
    let pos = box_obj.pos()?
    assert pos[0] > 0.498 && pos[0] < 0.502
    assert pos[1] > -0.252 && pos[1] < -0.248
    assert pos[2] > 0.598 && pos[2] < 0.602
    let cams = s.cameras()?
    assert cams.len() == 1u64
    let lens = cams[0].get_lens()?
    assert lens > 34.99 && lens < 35.01
    let phantom_mat = match s.try_material("PhantomMat")? {
        .Some { value: m } => m.id != 0u32,
        .None => false,
    }
    assert !phantom_mat
    let phantom_box = match s.find_object("PhantomBox")? {
        .Some { value: o } => o.id != 0u32,
        .None => false,
    }
    assert !phantom_box
    let trap_box = match s.find_object("TrapPhantom")? {
        .Some { value: o } => o.id != 0u32,
        .None => false,
    }
    assert !trap_box
    s.lint()?
}
"#;

/// P-BB-05-1: `ba run` rejects malformed flags, missing/extra script positions,
/// bad sizes/presets/devices/numbers and malformed `--arg` with exit 2 and a
/// `VALIDATION_ERROR` JSON envelope, without starting a daemon or touching files;
/// `ba run --help` exits 0 with usage output.
#[test]
fn p_bb_05_1_cli_usage_contract() {
    const PROP: &str = "P-BB-05-1";
    let sb = Sandbox::new("t05-cli-usage").expect("sandbox");

    let help = sb.ba(&["run", "--help"]).expect("run help");
    help.assert_exit(PROP, 0);
    help.assert_no_legacy_error_codes(PROP);
    assert!(
        help.stdout.lines().count() >= 3,
        "{PROP}: expected multi-line usage guide, got:\n{}",
        help.summary()
    );

    let invalid: Vec<Vec<&'static str>> = vec![
        vec!["run", "--definitely-unknown"],
        vec!["run", "--size", "64"],
        vec!["run", "--size", "0x64"],
        vec!["run", "--size", "64x0"],
        vec!["run", "--preset", "banana"],
        vec!["run", "--device", "QUANTUM"],
        vec!["run", "--spp", "notanumber"],
        vec!["run", "--steps", "1.5"],
        vec!["run", "--columns", "0"],
        vec!["run", "--render"],
        vec!["run", "--arg", "novalue"],
        vec!["run", "--arg", "=x"],
        vec!["run"],
        vec!["run", "a.blood", "b.blood"],
    ];
    let before_entries = fs::read_dir(&sb.work_dir).expect("work dir").count();
    bb_property(PROP, 10, gens::constant_from(invalid), |_cx, args| {
        let out = sb.ba_stdin(&args, b"").expect("spawn invalid ba run");
        let envelope = check_cli_error(&out, PROP, "VALIDATION_ERROR", 2);
        prop_assert!(
            envelope["error"]["retryable"].as_bool() == Some(false),
            "{PROP}: expected retryable=false: {envelope}"
        );
        prop_assert_eq!(
            fs::read_dir(&sb.work_dir).expect("work dir").count(),
            before_entries
        );
    })
    .check();

    assert_no_run_leaks(&sb, PROP);
    assert!(
        sb.session_record("default").is_none(),
        "{PROP}: invalid CLI usage must not create a session"
    );
}

/// P-BB-05-2: Script sourcing resolution (`-` stdin, file path, directory with
/// sibling `.blood` modules), typed CLI argument forms (`--arg`, `--set`, `-- k=v`,
/// `-- --k=v`, `-- --k v`, `-- --flag`, duplicate-key last-wins, `arg_count`/`arg_at`,
/// `arg_str/u32/i32/f32/bool`), and missing-script `NOT_FOUND` exit 3.
#[test]
fn p_bb_05_2_sourcing_and_args() {
    const PROP: &str = "P-BB-05-2";
    let sb = Sandbox::new("t05-sourcing").expect("sandbox");

    // Stdin run in a warm session.
    let stdin_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"FromStdin\", 1.0, 1.0, 1.0)?\n}\n";
    let out = sb.run_blood("src", stdin_script, &[]).expect("stdin run");
    let env = ok_result(&out, PROP);
    assert_eq!(env["session"], "src", "{PROP}: {env}");
    let detail = inspect_detail(&sb, "src", PROP);
    locate_row(&detail, "FromStdin", PROP);

    // File path run in the same warm session.
    let file_script = sb
        .write_file(
            "scene_file.blood",
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"FromFile\", 1.2, 1.2, 1.2)?\n}\n",
        )
        .expect("write script file");
    let out = sb
        .run_blood_file("src", &file_script, &[])
        .expect("file run");
    ok_result(&out, PROP);
    let detail = inspect_detail(&sb, "src", PROP);
    locate_row(&detail, "FromStdin", PROP);
    locate_row(&detail, "FromFile", PROP);

    // Missing file and missing directory entry exit 3 NOT_FOUND.
    let missing = sb
        .ba(&["run", "no_such_script.blood", "--session", "src"])
        .expect("missing script");
    check_cli_error(&missing, PROP, "NOT_FOUND", 3);
    let missing_dir = sb
        .write_file("emptydir/keep.txt", b"x")
        .expect("empty dir fixture");
    let empty_dir = missing_dir.parent().expect("parent").to_path_buf();
    let out = sb
        .ba(&["run", empty_dir.to_str().unwrap(), "--session", "src"])
        .expect("dir without main");
    check_cli_error(&out, PROP, "NOT_FOUND", 3);

    // Multi-file directory resolution with generated module content and box size.
    let mut seq = 0u32;
    bb_property(PROP, 4, gens::f32_range(0.5..=2.5), |_cx, raw_size| {
        seq += 1;
        let size = format!("{raw_size:.4}").parse::<f64>().expect("rounded size");
        let size_lit = fnum(size);
        let dir_name = format!("shot_mod_{seq}");
        let obj_name = format!("DirObj_{seq}");
        let helper = format!("pub fn edge_{seq}() -> f32 {{ {size_lit} }}\n");
        let main_src = format!(
            "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let e = edge_{seq}()\n    let _ = s.box(\"{obj_name}\", e, e, e)?\n}}\n"
        );
        sb.write_file(format!("{dir_name}/helper.blood"), helper.as_bytes())
            .expect("write sibling module");
        let main_path = sb
            .write_file(format!("{dir_name}/main.blood"), main_src.as_bytes())
            .expect("write main module");
        let dir_path = main_path.parent().expect("dir parent").to_path_buf();
        let out = sb
            .run_blood_file("src", &dir_path, &[])
            .expect("directory run");
        ok_result(&out, PROP);
        let detail = inspect_detail(&sb, "src", PROP);
        let row = locate_row(&detail, &obj_name, PROP);
        prop_assert_eq!(row["type"].as_str(), Some("MESH"));
        let out = sb
            .ba_json("src", "scene.object_inspect", &json!({"name": obj_name}))
            .expect("spawn object_inspect");
        let detail_obj = ok_result(&out, PROP);
        let min = vec3_from(&detail_obj["world_bbox"]["min"], PROP);
        let max = vec3_from(&detail_obj["world_bbox"]["max"], PROP);
        let half = size * 0.5;
        prop_assert!((min[0] + half).abs() < 2e-3, "min {min:?} size {size}");
        prop_assert!((max[0] - half).abs() < 2e-3, "max {max:?} size {size}");
    })
    .check();

    // Typed CLI arguments: --arg/--set, trailing k=v, --k=v, --k v, --flag.
    let form1 = run_stdin(
        &sb,
        &[
            "run",
            "-",
            "--session",
            "src",
            "--reset",
            "--arg",
            "a=one",
            "--arg",
            "b=two",
            "--set",
            "c=7",
            "--arg",
            "fx=1.25",
            "--",
            "--d",
            "--flag",
        ],
        ARG_SCRIPT_BODY.as_bytes(),
    );
    let env1 = ok_result(&form1, PROP);
    assert_eq!(
        env1["stdout"],
        "a=one;b=two;c=7;d=true;k=dflt;x=9;y=8;z=7;w=false;n=6;p0=a=one;p1=b=two;p5=flag=true\n",
        "{PROP}: {env1}"
    );
    let detail = inspect_detail(&sb, "src", PROP);
    let row = locate_row(&detail, "ArgProbeBox", PROP);
    let loc = vec3_from(&row["location"], PROP);
    assert_vec3_close(loc, [1.25, -0.75, 0.0], 1e-3, PROP, "ArgProbeBox");

    let form2 = run_stdin(
        &sb,
        &[
            "run",
            "-",
            "--session",
            "src",
            "--reset",
            "--arg",
            "k=first",
            "--arg",
            "k=second",
            "--",
            "x=1",
            "--y=2",
            "--z",
            "3",
            "--w",
            "--fx=-2.5",
        ],
        ARG_SCRIPT_BODY.as_bytes(),
    );
    let env2 = ok_result(&form2, PROP);
    assert_eq!(
        env2["stdout"],
        "a=dflt;b=dflt;c=0;d=false;k=second;x=1;y=2;z=3;w=true;n=7;p0=k=first;p1=k=second;p5=w=true\n",
        "{PROP}: {env2}"
    );
    let detail = inspect_detail(&sb, "src", PROP);
    let row = locate_row(&detail, "ArgProbeBox", PROP);
    let loc = vec3_from(&row["location"], PROP);
    assert_vec3_close(loc, [-2.5, -0.75, 0.0], 1e-3, PROP, "ArgProbeBox");

    // Invalid numeric/bool/float values fall back to defaults.
    let form3 = run_stdin(
        &sb,
        &[
            "run",
            "-",
            "--session",
            "src",
            "--reset",
            "--",
            "c=notnum",
            "d=maybe",
            "fx=nan",
        ],
        ARG_SCRIPT_BODY.as_bytes(),
    );
    let env3 = ok_result(&form3, PROP);
    assert_eq!(
        env3["stdout"],
        "a=dflt;b=dflt;c=0;d=false;k=dflt;x=9;y=8;z=7;w=false;n=3;p0=c=notnum;p1=d=maybe;p5=none\n",
        "{PROP}: {env3}"
    );
    let detail = inspect_detail(&sb, "src", PROP);
    let row = locate_row(&detail, "ArgProbeBox", PROP);
    let loc = vec3_from(&row["location"], PROP);
    assert_vec3_close(loc, [0.0, -0.75, 0.0], 1e-3, PROP, "ArgProbeBox");
}

/// P-BB-05-3: Compilation cache identity: first run misses, repeat hits with the
/// same 64-hex artifact hash and regular cached plugin under `<runtime>/blood-cache`,
/// generated script arguments never change the hash or respawn the compiler, source
/// edits change the hash and compile again, inline/file share the cache key, and no
/// temporary build debris remains.
#[test]
fn p_bb_05_3_cache_identity_and_arg_invariance() {
    const PROP: &str = "P-BB-05-3";
    let real_blood = require_blood(PROP);
    let wrap_dir = tempfile::tempdir().expect("wrapper tempdir");
    let log = wrap_dir.path().join("compiles.log");
    let wrapper = logging_wrapper(wrap_dir.path(), &real_blood, &log);
    let sb = Sandbox::with_opts(
        "t05-cache",
        SandboxOpts {
            extra_env: vec![
                ("BLOOD".into(), wrapper.display().to_string()),
                ("BA_BLOOD_BIN".into(), wrapper.display().to_string()),
            ],
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");

    let out = sb
        .run_blood_args("cache", CACHE_SCRIPT_V1, &[], &[("v", "first")])
        .expect("first cache run");
    let env1 = ok_result(&out, PROP);
    assert_eq!(env1["schema"], "baku.run/1", "{PROP}: {env1}");
    assert_eq!(env1["session"], "cache", "{PROP}: {env1}");
    let b1 = &env1["blood"];
    assert_eq!(b1["cache_hit"], false, "{PROP}: {env1}");
    let hash1 = b1["artifact_hash"]
        .as_str()
        .unwrap_or_else(|| panic!("{PROP}: missing artifact_hash: {env1}"))
        .to_owned();
    let expected_name = format!("{hash1}.{EXT}");
    assert!(
        is_valid_plugin_name(&expected_name),
        "{PROP}: bad hash name {expected_name}"
    );
    let plugin1 = PathBuf::from(
        b1["plugin"]
            .as_str()
            .unwrap_or_else(|| panic!("{PROP}: missing plugin path: {env1}")),
    );
    assert!(
        plugin1.is_file(),
        "{PROP}: plugin missing at {}",
        plugin1.display()
    );
    let cache_dir = sb.runtime_dir.join("blood-cache");
    let canonical_cache = fs::canonicalize(&cache_dir).expect("canonical blood-cache");
    assert_eq!(
        fs::canonicalize(&plugin1)
            .expect("canonical plugin")
            .parent(),
        Some(canonical_cache.as_path()),
        "{PROP}: plugin outside trusted cache"
    );
    assert_eq!(
        plugin1.file_name().and_then(|n| n.to_str()),
        Some(expected_name.as_str()),
        "{PROP}: plugin filename must equal <hash>.<ext>"
    );
    assert_eq!(env1["stdout"], "v=first\n", "{PROP}: {env1}");
    assert_eq!(log_lines(&log), 1, "{PROP}: expected exactly one compile");

    let out = sb
        .run_blood_args("cache", CACHE_SCRIPT_V1, &[], &[("v", "first")])
        .expect("repeat cache run");
    let env2 = ok_result(&out, PROP);
    assert_eq!(env2["blood"]["cache_hit"], true, "{PROP}: {env2}");
    assert_eq!(
        env2["blood"]["artifact_hash"].as_str(),
        Some(hash1.as_str())
    );
    assert_eq!(
        log_lines(&log),
        1,
        "{PROP}: cache hit must not invoke blood"
    );

    bb_property(
        PROP,
        8,
        gens::alphanumeric().min_len(1).max_len(10),
        |_cx, value| {
            let out = sb
                .run_blood_args("cache", CACHE_SCRIPT_V1, &[], &[("v", value.as_str())])
                .expect("arg variant run");
            let env = ok_result(&out, PROP);
            let want = format!("v={value}\n");
            prop_assert_eq!(env["blood"]["cache_hit"].as_bool(), Some(true));
            prop_assert_eq!(env["blood"]["artifact_hash"].as_str(), Some(hash1.as_str()));
            prop_assert_eq!(env["stdout"].as_str(), Some(want.as_str()));
            prop_assert_eq!(log_lines(&log), 1);
        },
    )
    .check();

    let out = sb
        .run_blood_args("cache", CACHE_SCRIPT_V2, &[], &[("v", "first")])
        .expect("edited source run");
    let env3 = ok_result(&out, PROP);
    assert_eq!(
        env3["blood"]["cache_hit"], false,
        "{PROP}: code edit must miss: {env3}"
    );
    let hash2 = env3["blood"]["artifact_hash"]
        .as_str()
        .expect("hash2")
        .to_owned();
    assert_ne!(hash2, hash1, "{PROP}: code edit must change artifact hash");
    assert_eq!(log_lines(&log), 2, "{PROP}: code edit must compile once");

    let out = sb
        .run_blood_args("cache", CACHE_SCRIPT_V1, &[], &[("v", "other")])
        .expect("back to v1");
    let env4 = ok_result(&out, PROP);
    assert_eq!(env4["blood"]["cache_hit"], true, "{PROP}: {env4}");
    assert_eq!(
        env4["blood"]["artifact_hash"].as_str(),
        Some(hash1.as_str())
    );
    assert_eq!(log_lines(&log), 2, "{PROP}: v1 should still be cached");

    let same_file = sb
        .write_file("same.blood", CACHE_SCRIPT_V1)
        .expect("write same script");
    let out = sb
        .run_blood_file("cache", &same_file, &[])
        .expect("same file run");
    let env5 = ok_result(&out, PROP);
    assert_eq!(
        env5["blood"]["cache_hit"], true,
        "{PROP}: file source must share cache key: {env5}"
    );
    assert_eq!(
        env5["blood"]["artifact_hash"].as_str(),
        Some(hash1.as_str())
    );
    assert_eq!(log_lines(&log), 2);

    for entry in fs::read_dir(&cache_dir).expect("read cache dir").flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.starts_with(".tmp-blood-"),
            "{PROP}: temporary build dir leaked: {name}"
        );
        if name.ends_with(&format!(".{EXT}")) {
            assert!(
                is_valid_plugin_name(&name),
                "{PROP}: invalid cached plugin name {name}"
            );
        }
    }
    assert_eq!(
        count_plugin_files(&cache_dir),
        2,
        "{PROP}: expected two cached plugins"
    );
}

/// P-BB-05-4: Parallel compiles of one fresh source serialize through the
/// compiler lock (one compiler invocation, one shared hash/plugin), distinct
/// sources publish distinct plugins, and a failing compiler produces
/// `BLOOD_COMPILE_ERROR` with exit 1 and no partial or temporary artifacts.
#[test]
fn p_bb_05_4_concurrent_compile_lock_and_failing_compiler() {
    const PROP: &str = "P-BB-05-4";
    let real_blood = require_blood(PROP);
    let wrap_dir = tempfile::tempdir().expect("wrapper tempdir");
    let log = wrap_dir.path().join("compiles.log");
    let wrapper = logging_wrapper(wrap_dir.path(), &real_blood, &log);
    let sb = Sandbox::with_opts(
        "t05-par",
        SandboxOpts {
            extra_env: vec![
                ("BLOOD".into(), wrapper.display().to_string()),
                ("BA_BLOOD_BIN".into(), wrapper.display().to_string()),
            ],
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");

    let source = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"ParBox\", 1.0, 1.0, 1.0)?\n    s.lint()?\n}\n";
    let scripts = vec![source.to_owned(); 4];
    let outs = run_parallel(&sb, &scripts, PROP);
    let mut hashes = Vec::new();
    let mut plugins = Vec::new();
    for out in &outs {
        let env = ok_result(out, PROP);
        assert_eq!(env["schema"], "baku.run/1", "{PROP}: {env}");
        let hash = env["blood"]["artifact_hash"]
            .as_str()
            .unwrap_or_else(|| panic!("{PROP}: missing hash: {env}"))
            .to_owned();
        let plugin = PathBuf::from(
            env["blood"]["plugin"]
                .as_str()
                .unwrap_or_else(|| panic!("{PROP}: missing plugin: {env}")),
        );
        hashes.push(hash);
        plugins.push(plugin);
    }
    assert!(
        hashes.iter().all(|h| h == &hashes[0]),
        "{PROP}: parallel same-source hashes diverged: {hashes:?}"
    );
    assert!(
        plugins.iter().all(|p| p == &plugins[0]),
        "{PROP}: parallel same-source plugins diverged: {plugins:?}"
    );
    assert!(plugins[0].is_file(), "{PROP}: cached plugin missing");
    assert_eq!(
        log_lines(&log),
        1,
        "{PROP}: parallel same-source compile must invoke blood once"
    );

    let cache_dir = sb.runtime_dir.join("blood-cache");
    assert_eq!(
        count_plugin_files(&cache_dir),
        1,
        "{PROP}: expected one cached plugin"
    );
    for entry in fs::read_dir(&cache_dir).expect("read cache").flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.starts_with(".tmp-blood-"),
            "{PROP}: temp build dir leaked: {name}"
        );
    }

    let other_a = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"ParA\", 1.0, 1.0, 1.0)?\n}\n".to_owned();
    let other_b = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"ParB\", 1.0, 1.0, 1.0)?\n}\n".to_owned();
    let outs = run_parallel(&sb, &[other_a, other_b], PROP);
    let mut other_hashes = Vec::new();
    for out in &outs {
        let env = ok_result(out, PROP);
        other_hashes.push(
            env["blood"]["artifact_hash"]
                .as_str()
                .expect("other hash")
                .to_owned(),
        );
    }
    assert_ne!(
        other_hashes[0], other_hashes[1],
        "{PROP}: distinct sources need distinct hashes"
    );
    assert_ne!(
        other_hashes[0], hashes[0],
        "{PROP}: new source reused old hash"
    );
    assert_eq!(log_lines(&log), 3, "{PROP}: expected 1 + 2 compiles");
    assert_eq!(
        count_plugin_files(&cache_dir),
        3,
        "{PROP}: expected three cached plugins"
    );
    assert_no_run_leaks(&sb, PROP);

    // Failing compiler wrapper writes no plugin and leaks no session.
    let fail_dir = tempfile::tempdir().expect("fail wrapper tempdir");
    let fail_wrapper = fail_dir.path().join("blood-failing");
    write_executable(
        &fail_wrapper,
        "#!/bin/sh\ncase \"$1\" in --version) printf 'blood 0.0.30\\n'; exit 0 ;; esac\nprintf 'synthetic compiler failure\\n' >&2\nexit 1\n",
    );
    let fail_sb = Sandbox::with_opts(
        "t05-failcc",
        SandboxOpts {
            extra_env: vec![
                ("BLOOD".into(), fail_wrapper.display().to_string()),
                ("BA_BLOOD_BIN".into(), fail_wrapper.display().to_string()),
            ],
            ..SandboxOpts::default()
        },
    )
    .expect("failing sandbox");
    let out = run_stdin(&fail_sb, &["run", "-"], source.as_bytes());
    let envelope = check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
    assert!(
        envelope["error"]["fix_hint"]
            .as_str()
            .is_some_and(|h| !h.trim().is_empty()),
        "{PROP}: compile failure needs fix_hint: {envelope}"
    );
    let fail_cache = fail_sb.runtime_dir.join("blood-cache");
    assert_eq!(
        count_plugin_files(&fail_cache),
        0,
        "{PROP}: failing compiler must not publish a plugin"
    );
    if let Ok(entries) = fs::read_dir(&fail_cache) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with(".tmp-blood-"),
                "{PROP}: failing compiler left temp dir: {name}"
            );
        }
    }
    assert_no_run_leaks(&fail_sb, PROP);
}

/// P-BB-05-5: Compile diagnostics and Blood toolchain gating: malformed scripts
/// exit 1 with `BLOOD_COMPILE_ERROR` and actionable fix hints (including the exact
/// `let mut` hint), no legacy `BAxxx` codes, raw daemon `program.run` reports
/// `SCRIPT_ERROR` + `details.blood_code`, and fake incompatible/missing Blood
/// wrappers fail fast before staging a workspace or publishing plugins.
#[test]
fn p_bb_05_5_compile_diagnostics_and_toolchain_gate() {
    const PROP: &str = "P-BB-05-5";
    let sb = Sandbox::new("t05-diagcc").expect("sandbox");
    let cases = vec![
        (
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"B\", 1.0, 1.0, 1.0)?\n    not_a_real_call(((\n}\n",
            None,
        ),
        (
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let mut x = 1.0f32\n    let _ = s\n}\n",
            Some("let mut"),
        ),
        (
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let x: u32 = 1.0\n    let _ = s\n}\n",
            None,
        ),
        (
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"B\", 1.0)?\n}\n",
            None,
        ),
    ];
    let good = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Good\", 1.0, 1.0, 1.0)?\n}\n";
    let out = run_stdin(&sb, &["run", "-"], good.as_bytes());
    let env = ok_result(&out, PROP);
    let good_hash = env["blood"]["artifact_hash"]
        .as_str()
        .expect("good hash")
        .to_owned();
    let cache_dir = sb.runtime_dir.join("blood-cache");
    let before_count = count_plugin_files(&cache_dir);

    bb_property(
        PROP,
        6,
        gens::constant_from(cases),
        |_cx, (source, hint_marker)| {
            let out = run_stdin(&sb, &["run", "-"], source.as_bytes());
            let envelope = check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
            let message = envelope["error"]["message"].as_str().unwrap_or("");
            let fix_hint = envelope["error"]["fix_hint"].as_str().unwrap_or("");
            prop_assert!(!message.trim().is_empty(), "empty compile diagnostic");
            prop_assert!(!fix_hint.trim().is_empty(), "empty compile fix_hint");
            prop_assert_eq!(
                envelope["error"]["details"]["blood_code"].as_str(),
                Some("BLOOD_COMPILE_ERROR")
            );
            if let Some(marker) = hint_marker {
                prop_assert!(
                    fix_hint.contains(marker),
                    "hint {fix_hint:?} missing {marker:?}"
                );
                prop_assert!(
                    fix_hint.contains("mutable"),
                    "hint {fix_hint:?} should explain mutability"
                );
            }
            prop_assert_eq!(count_plugin_files(&cache_dir), before_count);
            prop_assert!(
                fs::read_dir(&cache_dir)
                    .expect("cache dir")
                    .flatten()
                    .all(|entry| {
                        !entry
                            .file_name()
                            .to_string_lossy()
                            .starts_with(".tmp-blood-")
                    })
            );
            assert_no_run_leaks(&sb, PROP);
        },
    )
    .check();

    // Raw daemon socket sees SCRIPT_ERROR with details.blood_code and no mutation.
    let sb_rpc = Sandbox::new("t05-diagrpc").expect("rpc sandbox");
    let daemon = Daemon::start_in(&sb_rpc, DaemonOpts::direct("diagrpc")).expect("daemon");
    let mut client = daemon.client().expect("client");
    let before = raw_call(&mut client, "scene.inspect", json!({"detail": true}));
    let before = before["result"].clone();
    let reply = client.call(
        "program.run",
        json!({"code": "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let mut x = 1.0f32\n    let _ = s\n}\n", "include_qa": false}),
    );
    let reply =
        reply.unwrap_or_else(|e| panic!("{PROP}: program.run compile error wire failure: {e}"));
    let err = reply
        .expect_err(PROP, ErrorCode::ScriptError)
        .unwrap_or_else(|e| panic!("{PROP}: expected SCRIPT_ERROR: {e}"));
    assert_eq!(err.code, ErrorCode::ScriptError, "{PROP}: {err:?}");
    assert_eq!(
        err.details.as_ref().and_then(|d| d["blood_code"].as_str()),
        Some("BLOOD_COMPILE_ERROR"),
        "{PROP}: {err:?}"
    );
    assert!(!err.message.trim().is_empty(), "{PROP}: empty message");
    assert!(
        err.fix_hint
            .as_deref()
            .is_some_and(|h| h.contains("let mut") && h.contains("mutable")),
        "{PROP}: missing let-mut hint: {err:?}"
    );
    assert_no_legacy_ba_code(PROP, &err.message);
    let after = raw_call(&mut client, "scene.inspect", json!({"detail": true}));
    assert_eq!(
        before, after["result"],
        "{PROP}: compile error must not mutate the scene"
    );

    // Incompatible Blood version: fails fast with actionable hint and no staged workspace/plugin.
    let fake_dir = tempfile::tempdir().expect("fake version dir");
    let fake_log = fake_dir.path().join("calls.log");
    let fake = fake_dir.path().join("blood-old");
    write_executable(
        &fake,
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nprintf 'blood 0.0.21 (mock)\\n'\nexit 0\n",
            fake_log.display()
        ),
    );
    let fake_sb = Sandbox::with_opts(
        "t05-oldblood",
        SandboxOpts {
            extra_env: vec![
                ("BLOOD".into(), fake.display().to_string()),
                ("BA_BLOOD_BIN".into(), fake.display().to_string()),
            ],
            ..SandboxOpts::default()
        },
    )
    .expect("fake sandbox");
    let out = run_stdin(&fake_sb, &["run", "-"], good.as_bytes());
    let envelope = check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
    let message = envelope["error"]["message"].as_str().unwrap_or("");
    let hint = envelope["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        message.contains("0.0.30") && message.contains("0.0.21"),
        "{PROP}: version error must name expected and actual: {message}"
    );
    assert!(
        hint.contains("0.0.30") && hint.contains("BLOOD") && hint.contains("PATH"),
        "{PROP}: version hint must be actionable: {hint}"
    );
    let calls = fs::read_to_string(&fake_log).unwrap_or_default();
    assert!(
        calls.contains("--version"),
        "{PROP}: should probe --version: {calls:?}"
    );
    assert!(
        !calls.lines().any(|line| line.contains(" build ")),
        "{PROP}: mismatched compiler must never be asked to build: {calls:?}"
    );
    let fake_cache = fake_sb.runtime_dir.join("blood-cache");
    if let Ok(entries) = fs::read_dir(&fake_cache) {
        let names: Vec<String> = entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !names
                .iter()
                .any(|name| name.starts_with("workspace-") || name == ".verified-blood"),
            "{PROP}: version mismatch must not stage workspace/stamp: {names:?}"
        );
    }
    assert_eq!(
        count_plugin_files(&fake_cache),
        0,
        "{PROP}: mismatch must not publish plugins"
    );
    assert_no_run_leaks(&fake_sb, PROP);

    // Missing compiler binary via explicit env path fails cleanly with hint.
    let missing = sb.path("does_not_exist/blood");
    let missing_str = missing.to_string_lossy().into_owned();
    let out = run_stdin_env(
        &sb,
        &["run", "-"],
        good.as_bytes(),
        &[("BLOOD", &missing_str), ("BA_BLOOD_BIN", &missing_str)],
    );
    let envelope = check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
    let hint = envelope["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("0.0.30") && hint.contains("BLOOD") && hint.contains("PATH"),
        "{PROP}: missing compiler hint not actionable: {hint}"
    );
    assert_eq!(count_plugin_files(&cache_dir), before_count);
    assert!(
        fs::read_dir(&cache_dir)
            .expect("cache dir")
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy() == format!("{good_hash}.{EXT}")),
        "{PROP}: good cached plugin must survive toolchain failures"
    );
}

/// P-BB-05-6: Raw daemon `program.run` contract: selector exclusivity and unknown
/// parameter rejection (`VALIDATION_ERROR`), non-object payload rejection, args
/// shapes (`[key,value]`, `"k=v"` strings, object map) equivalence without hash
/// change, response field shapes, `qa` nullability, omitted empty stdout/warnings,
/// and removed `script.run` returning `UNKNOWN_COMMAND`.
#[test]
fn p_bb_05_6_program_run_rpc_contract() {
    const PROP: &str = "P-BB-05-6";
    let sb = Sandbox::new("t05-rpc").expect("sandbox");
    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("rpc")).expect("daemon");

    let invalid = vec![
        json!({"code": ""}),
        json!({"path": ""}),
        json!({"path": "   "}),
        json!({"plugin": ""}),
        json!({"plugin": "  "}),
        json!({"code": "use baku\npub fn run(s: baku.Scene) {}", "path": "/tmp/x.blood"}),
        json!({"plugin": "/tmp/a.so", "code": "use baku\npub fn run(s: baku.Scene) {}"}),
        json!({"plugin": "/tmp/a.so", "path": "/tmp/x.blood"}),
        json!({"plugin": "/tmp/a.so", "unknown_key": 1}),
        json!({"code": "use baku\npub fn run(s: baku.Scene) {}", "max_heap_mb": 64}),
    ];
    bb_property(PROP, 12, gens::constant_from(invalid), |_cx, params| {
        let mut client = daemon.client().expect("client");
        let before = raw_call(&mut client, "scene.inspect", json!({"detail": true}));
        let before_result = before["result"].clone();
        let err = client
            .err(
                PROP,
                "program.run",
                params.clone(),
                ErrorCode::ValidationError,
            )
            .unwrap_or_else(|e| panic!("{PROP}: expected VALIDATION_ERROR for {params}: {e}"));
        prop_assert_eq!(err.code, ErrorCode::ValidationError);
        prop_assert!(!err.message.trim().is_empty());
        let after = raw_call(&mut client, "scene.inspect", json!({"detail": true}));
        prop_assert!(before_result == after["result"]);
    })
    .check();

    // Missing selector and non-object payloads are rejected on the raw socket.
    let mut client = daemon.client().expect("client");
    for params in [
        json!({}),
        json!([1, 2, 3]),
        json!("not-an-object"),
        json!(null),
    ] {
        let reply = raw_call(&mut client, "program.run", params.clone());
        assert_eq!(
            reply["ok"], false,
            "{PROP}: {params} unexpectedly succeeded: {reply}"
        );
        assert_eq!(
            reply["error"]["code"], "VALIDATION_ERROR",
            "{PROP}: expected VALIDATION_ERROR for {params}: {reply}"
        );
        assert!(
            reply["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.trim().is_empty()),
            "{PROP}: empty message: {reply}"
        );
        assert!(
            reply["error"]["fix_hint"]
                .as_str()
                .is_some_and(|h| !h.trim().is_empty()),
            "{PROP}: wire error missing fix_hint: {reply}"
        );
    }

    // Valid code selector response contract, cache hit/miss, and qa/stdout/warnings rules.
    let code = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"RpcBox\", 1.0, 1.0, 1.0)?\n}\n";
    let r1 = client
        .ok("program.run", json!({"code": code, "include_qa": false}))
        .expect("program.run #1");
    assert_eq!(r1["ok"], true, "{PROP}: {r1}");
    assert_eq!(r1["cache_hit"], false, "{PROP}: {r1}");
    assert!(
        r1["backend"].as_str().is_some_and(|b| !b.is_empty()),
        "{PROP}: {r1}"
    );
    let hash = r1["artifact_hash"].as_str().expect("hash").to_owned();
    assert!(
        is_valid_plugin_name(&format!("{hash}.{EXT}")),
        "{PROP}: bad hash {hash}"
    );
    let plugin = PathBuf::from(r1["plugin"].as_str().expect("plugin path"));
    assert!(
        plugin.is_file(),
        "{PROP}: plugin missing: {}",
        plugin.display()
    );
    for field in [
        "compile_ms",
        "dlopen_exec_ms",
        "sync_ms",
        "flush_ms",
        "render_ms",
        "worker_render_ms",
    ] {
        let value = r1[field]
            .as_f64()
            .unwrap_or_else(|| panic!("{PROP}: {field} not number: {r1}"));
        assert!(
            value >= 0.0 && value.is_finite(),
            "{PROP}: bad {field}: {r1}"
        );
    }
    assert!(
        r1["worker_pid"].is_u64() || r1["worker_pid"].is_null(),
        "{PROP}: {r1}"
    );
    assert!(r1["artifacts"].is_object(), "{PROP}: {r1}");
    assert!(r1["previews"].is_array(), "{PROP}: {r1}");
    assert!(
        r1["qa"].is_null(),
        "{PROP}: include_qa=false must null qa: {r1}"
    );
    assert!(
        r1.get("stdout").is_none(),
        "{PROP}: quiet script must omit stdout: {r1}"
    );
    assert!(
        r1.get("warnings").is_none(),
        "{PROP}: simple script must omit warnings: {r1}"
    );

    let r2 = client
        .ok("program.run", json!({"code": code, "include_qa": true}))
        .expect("program.run #2");
    assert_eq!(r2["cache_hit"], true, "{PROP}: {r2}");
    assert_eq!(r2["artifact_hash"].as_str(), Some(hash.as_str()));
    assert!(
        r2.get("qa").is_some_and(|qa| !qa.is_null()),
        "{PROP}: include_qa=true must return qa: {r2}"
    );

    // Args shapes are equivalent and excluded from the cache identity.
    let arg_code = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {\n    let k = baku.arg_str(\"k\", \"none\")\n    let _ = s\n    std.sys.Stdio.write_out(std.bytes.of_str(\"shape=${k}\\n\")) ?? ()\n}\n";
    let shapes = [
        json!(["k=shape"]),
        json!([["k", "shape"]]),
        json!({"k": "shape"}),
    ];
    let mut shape_hash: Option<String> = None;
    let mut saw_miss = false;
    for (index, args) in shapes.iter().enumerate() {
        let res = client
            .ok(
                "program.run",
                json!({"code": arg_code, "args": args, "include_qa": false}),
            )
            .expect("args shape run");
        assert_eq!(
            res["stdout"], "shape=shape\n",
            "{PROP}: args shape {index}: {res}"
        );
        let current = res["artifact_hash"]
            .as_str()
            .expect("shape hash")
            .to_owned();
        if let Some(prev) = &shape_hash {
            assert_eq!(&current, prev, "{PROP}: args must not change hash");
        } else {
            shape_hash = Some(current);
            saw_miss = res["cache_hit"] == false;
        }
        if index > 0 {
            assert_eq!(
                res["cache_hit"], true,
                "{PROP}: second args shape should hit cache: {res}"
            );
        }
    }
    assert!(
        saw_miss,
        "{PROP}: first args-shape run should be a cache miss"
    );

    // Plugin selector accepts the trusted cached plugin and re-runs it.
    let plugin_res = client
        .ok(
            "program.run",
            json!({"plugin": plugin.to_string_lossy(), "include_qa": false}),
        )
        .expect("plugin selector");
    assert_eq!(plugin_res["ok"], true, "{PROP}: {plugin_res}");
    assert_eq!(plugin_res["artifact_hash"].as_str(), Some(hash.as_str()));

    // `path` selector (file) is accepted and hits the cache for the same source.
    let script_path = sb
        .write_file("rpc_scene.blood", code)
        .expect("write rpc script");
    let path_res = client
        .ok(
            "program.run",
            json!({"path": script_path.to_string_lossy(), "include_qa": false}),
        )
        .expect("path selector");
    assert_eq!(path_res["ok"], true, "{PROP}: {path_res}");
    assert_eq!(path_res["artifact_hash"].as_str(), Some(hash.as_str()));
    assert_eq!(
        path_res["cache_hit"], true,
        "{PROP}: path should share code cache: {path_res}"
    );

    // Removed `script.run` must fail admission as UNKNOWN_COMMAND on wire.
    let removed = client.call("script.run", json!({"code": "return 1;"}));
    let removed = removed.unwrap_or_else(|e| panic!("{PROP}: script.run wire check failed: {e}"));
    let err = removed
        .expect_err(PROP, ErrorCode::UnknownCommand)
        .unwrap_or_else(|e| panic!("{PROP}: script.run must be UNKNOWN_COMMAND: {e}"));
    assert_eq!(err.code, ErrorCode::UnknownCommand, "{PROP}: {err:?}");
}

/// P-BB-05-7: Trusted-cache plugin confinement: `program.run {"plugin": ...}`
/// accepts only regular files in canonical `<runtime>/blood-cache` named exactly
/// 64 lowercase hex digits plus the platform DLL extension; rejects outside,
/// sibling-prefix, `..`, symlink, nested-dir, directory, and bad-name targets with
/// `PERMISSION_DENIED` (or `NOT_FOUND` for dangling symlinks), leaving the scene
/// digest/inspect untouched.
#[test]
fn p_bb_05_7_plugin_trust_confinement() {
    const PROP: &str = "P-BB-05-7";
    let sb = Sandbox::new("t05-trust").expect("sandbox");
    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("trust")).expect("daemon");
    let mut client = daemon.client().expect("client");
    let cache_dir = sb.runtime_dir.join("blood-cache");

    // Missing cache directory fails closed.
    let missing_plugin = cache_dir.join(valid_plugin_name(0x11));
    let reply = raw_call(
        &mut client,
        "program.run",
        json!({"plugin": missing_plugin.to_string_lossy()}),
    );
    assert_eq!(
        reply["ok"], false,
        "{PROP}: missing cache dir must fail: {reply}"
    );
    assert_eq!(
        reply["error"]["code"], "VALIDATION_ERROR",
        "{PROP}: {reply}"
    );
    assert!(
        reply["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("trusted cache directory")),
        "{PROP}: {reply}"
    );

    fs::create_dir_all(&cache_dir).expect("create cache dir");
    let sibling_dir = sb.runtime_dir.join("blood-cache-evil");
    fs::create_dir_all(&sibling_dir).expect("create sibling dir");

    let before_info = client
        .ok("session.info", json!({"digest": true}))
        .expect("info before");
    let before_digest = before_info["digest"].clone();
    let before_inspect =
        raw_call(&mut client, "scene.inspect", json!({"detail": true}))["result"].clone();

    bb_property(PROP, 6, gens::u8_range(0..=255), |_cx, seed| {
        let mut client = daemon.client().expect("client");
        let work = sb.path(format!("trust_{seed}"));
        let outside = work.join("outside");
        let _ = fs::remove_dir_all(&work);
        fs::create_dir_all(&outside).expect("create outside dir");
        let name = valid_plugin_name(seed);
        let sibling_name = valid_plugin_name(seed.wrapping_add(1));
        let outside_file = outside.join(&name);
        fs::write(&outside_file, b"not-a-dll").expect("write outside file");
        let sibling_file = sibling_dir.join(&name);
        fs::write(&sibling_file, b"not-a-dll").expect("write sibling file");

        let expect_denied = |client: &mut Client, path: &Path| {
            let err = client
                .err(
                    PROP,
                    "program.run",
                    json!({"plugin": path.to_string_lossy()}),
                    ErrorCode::ValidationError,
                )
                .unwrap_or_else(|e| {
                    panic!("{PROP}: path {} must be rejected: {e}", path.display())
                });
            prop_assert_eq!(err.code, ErrorCode::ValidationError);
            prop_assert!(
                err.message.contains("PERMISSION_DENIED"),
                "expected PERMISSION_DENIED, got {err:?}"
            );
        };

        expect_denied(&mut client, &outside_file);
        expect_denied(&mut client, &sibling_file);
        let lexical = cache_dir.join("..").join("blood-cache-evil").join(&name);
        expect_denied(&mut client, &lexical);

        let symlink = cache_dir.join(&name);
        let _ = fs::remove_file(&symlink);
        std::os::unix::fs::symlink(&outside_file, &symlink).expect("symlink outside");
        expect_denied(&mut client, &symlink);
        fs::remove_file(&symlink).expect("remove symlink");

        let nested = cache_dir.join(format!("sub_{seed}"));
        fs::create_dir_all(&nested).expect("create nested");
        let nested_file = nested.join(&name);
        fs::write(&nested_file, b"not-a-dll").expect("write nested file");
        expect_denied(&mut client, &nested_file);

        let dir_plugin = cache_dir.join(&sibling_name);
        let _ = fs::remove_dir_all(&dir_plugin);
        fs::create_dir_all(&dir_plugin).expect("create directory named like plugin");
        expect_denied(&mut client, &dir_plugin);
        let _ = fs::remove_dir_all(&dir_plugin);

        let bad_names = [
            format!("{}.{EXT}", "a".repeat(63)),
            format!("{}.{EXT}", "a".repeat(65)),
            format!("{}.{EXT}", "A".repeat(64)),
            format!("{}g.{EXT}", "a".repeat(63)),
            format!("{}.bin", "a".repeat(64)),
            "a".repeat(64),
            format!("plugin.{EXT}"),
        ];
        for bad in &bad_names {
            let target = cache_dir.join(bad);
            let _ = fs::remove_file(&target);
            let _ = fs::remove_dir_all(&target);
            fs::write(&target, b"not-a-dll").expect("write bad name file");
            let reply = raw_call(
                &mut client,
                "program.run",
                json!({"plugin": target.to_string_lossy()}),
            );
            prop_assert_eq!(
                reply["ok"].as_bool(),
                Some(false),
                "bad name accepted: {bad}"
            );
            prop_assert_eq!(reply["error"]["code"].as_str(), Some("VALIDATION_ERROR"));
            prop_assert!(
                reply["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("PERMISSION_DENIED")),
                "bad name {bad} not denied: {reply}"
            );
            let _ = fs::remove_file(&target);
        }

        let dangling_name = valid_plugin_name(seed.wrapping_add(7));
        let dangling = cache_dir.join(&dangling_name);
        let _ = fs::remove_file(&dangling);
        std::os::unix::fs::symlink(outside.join("missing.so"), &dangling)
            .expect("dangling symlink");
        let err = client
            .err(
                PROP,
                "program.run",
                json!({"plugin": dangling.to_string_lossy()}),
                ErrorCode::NotFound,
            )
            .unwrap_or_else(|e| panic!("{PROP}: dangling symlink must be NOT_FOUND: {e}"));
        prop_assert_eq!(err.code, ErrorCode::NotFound);
        let _ = fs::remove_file(&dangling);

        let info = client
            .ok("session.info", json!({"digest": true}))
            .expect("info after");
        prop_assert!(info["digest"] == before_digest);
        let after_inspect = raw_call(&mut client, "scene.inspect", json!({"detail": true}));
        prop_assert!(after_inspect["result"] == before_inspect);
    })
    .check();
}

/// P-BB-05-9: Warm session incremental edits preserve untouched objects, materials,
/// lights and camera, advance generation/dirty, and change rendered workbench pixels;
/// a cold ephemeral run of the same script produces identical pixels and hash.
#[test]
fn p_bb_05_9_warm_incremental_and_cold_parity() {
    const PROP: &str = "P-BB-05-9";
    let sb = Sandbox::new("t05-warm").expect("sandbox");
    let script_path = sb
        .write_file("warm_scene.blood", WARM_BASE_SCRIPT)
        .expect("write warm script");
    let script_str = script_path.to_string_lossy().into_owned();

    // Cold ephemeral run.
    let cold_out = sb
        .ba(&[
            "run",
            &script_str,
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "128x96",
            "--render",
            "cold.png",
        ])
        .expect("cold run");
    let cold = ok_result(&cold_out, PROP);
    assert_eq!(cold["schema"], "baku.run/1", "{PROP}: {cold}");
    assert_eq!(cold["engine"], "ba-daemon", "{PROP}: {cold}");
    assert_eq!(cold["libbaku_loaded"], false, "{PROP}: {cold}");
    assert!(
        cold["session"]
            .as_str()
            .is_some_and(|s| s.starts_with("run-")),
        "{PROP}: ephemeral session should be run-*: {cold}"
    );
    let cold_hash = cold["blood"]["artifact_hash"]
        .as_str()
        .expect("cold hash")
        .to_owned();
    assert!(is_valid_plugin_name(&format!("{cold_hash}.{EXT}")));
    assert_eq!(cold["artifacts"]["render"]["width"], 128, "{PROP}: {cold}");
    assert_eq!(cold["artifacts"]["render"]["height"], 96, "{PROP}: {cold}");
    assert_eq!(
        cold["artifacts"]["render"]["is_blank"], false,
        "{PROP}: {cold}"
    );
    let cold_img = read_image(&sb.path("cold.png")).expect("decode cold.png");
    assert_eq!((cold_img.width, cold_img.height), (128, 96));
    assert!(
        cold_img.distinct_colors > 2,
        "{PROP}: workbench render is flat"
    );
    assert_no_run_leaks(&sb, PROP);

    // Warm run of same script hits cache and yields identical pixels.
    let out = sb
        .run_blood_file(
            "warm",
            &script_path,
            &[
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "128x96",
                "--render",
                "warm.png",
            ],
        )
        .expect("warm run");
    let warm = ok_result(&out, PROP);
    assert_eq!(warm["session"], "warm", "{PROP}: {warm}");
    assert_eq!(
        warm["blood"]["cache_hit"], true,
        "{PROP}: warm should reuse cold compile: {warm}"
    );
    assert_eq!(
        warm["blood"]["artifact_hash"].as_str(),
        Some(cold_hash.as_str())
    );
    let warm_img = read_image(&sb.path("warm.png")).expect("decode warm.png");
    let parity = image_diff_ok(&cold_img, &warm_img, PROP);
    assert_eq!(
        parity.max_err, 0,
        "{PROP}: cold/warm workbench pixels differ: {parity:?}"
    );

    let detail = inspect_detail(&sb, "warm", PROP);
    let row = locate_row(&detail, "BaseBox", PROP);
    assert_eq!(row["type"], "MESH", "{PROP}: {row}");
    assert_vec3_close(
        vec3_from(&row["location"], PROP),
        [0.0, 0.0, 0.5],
        1e-3,
        PROP,
        "BaseBox",
    );
    assert_eq!(material_names(&detail, PROP), vec!["WarmMat".to_owned()]);
    assert_eq!(rows_of_type(&detail, "LIGHT", PROP).len(), 1);
    assert_eq!(rows_of_type(&detail, "CAMERA", PROP).len(), 1);
    let info1 = session_info(&sb, "warm", PROP);
    let pid = info1["pid"].as_u64().expect("pid");
    let gen1 = info1["producer_generation"].as_u64().expect("generation");
    assert_eq!(info1["dirty"], true, "{PROP}: {info1}");

    // Round 2: move existing box, change material, add extra object.
    let round2 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("BaseBox")?.at(0.9, -0.3, 0.6)?
    let _ = s.find_material("WarmMat")?.set_base_color(0.1, 0.7, 0.2)?.set_roughness(0.8)?
    let extra = s.material("ExtraMat", baku.pbr(0.2, 0.3, 0.8, 0.4, 0.25))?
    let _ = s.box("ExtraBox", 0.8, 0.8, 0.8)?.at(-1.1, 0.45, 0.5)?.mat(extra)?
}
"#;
    let out = sb
        .run_blood(
            "warm",
            round2,
            &[
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "128x96",
                "--render",
                "round2.png",
            ],
        )
        .expect("round 2");
    let env2 = ok_result(&out, PROP);
    assert_eq!(env2["session"], "warm", "{PROP}: {env2}");
    let round2_img = read_image(&sb.path("round2.png")).expect("decode round2.png");
    assert!(
        image_diff_ok(&warm_img, &round2_img, PROP).changed_frac > 0.01,
        "{PROP}: moving/adding geometry did not change rendered pixels"
    );
    let info2 = session_info(&sb, "warm", PROP);
    assert_eq!(
        info2["pid"].as_u64(),
        Some(pid),
        "{PROP}: warm daemon restarted"
    );
    let gen2 = info2["producer_generation"].as_u64().expect("gen2");
    assert!(
        gen2 > gen1,
        "{PROP}: generation did not advance ({gen1} -> {gen2})"
    );
    let detail = inspect_detail(&sb, "warm", PROP);
    assert_vec3_close(
        vec3_from(&locate_row(&detail, "BaseBox", PROP)["location"], PROP),
        [0.9, -0.3, 0.6],
        1e-3,
        PROP,
        "BaseBox",
    );
    assert_vec3_close(
        vec3_from(&locate_row(&detail, "ExtraBox", PROP)["location"], PROP),
        [-1.1, 0.45, 0.5],
        1e-3,
        PROP,
        "ExtraBox",
    );
    assert_eq!(
        material_names(&detail, PROP),
        vec!["ExtraMat".to_owned(), "WarmMat".to_owned()]
    );
    let lights = rows_of_type(&detail, "LIGHT", PROP);
    assert_eq!(lights.len(), 1, "{PROP}: light lost on incremental edit");
    assert!(
        (lights[0]["data"]["energy"].as_f64().unwrap_or(0.0) - 400.0).abs() < 0.1,
        "{PROP}: untouched light energy changed: {detail}"
    );
    assert_eq!(rows_of_type(&detail, "CAMERA", PROP).len(), 1);

    // Round 3: move ExtraBox, keep BaseBox/light/camera/material untouched.
    let round3 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("ExtraBox")?.at(-1.4, -0.1, 0.7)?.scale(1.2, 1.0, 1.0)?
    let _ = s.find_material("WarmMat")?.set_roughness(0.15)?
}
"#;
    let out = sb
        .run_blood(
            "warm",
            round3,
            &[
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "128x96",
                "--render",
                "round3.png",
            ],
        )
        .expect("round 3");
    ok_result(&out, PROP);
    let round3_img = read_image(&sb.path("round3.png")).expect("decode round3.png");
    assert!(
        image_diff_ok(&round2_img, &round3_img, PROP).changed_frac > 0.005,
        "{PROP}: second geometry move did not change rendered pixels"
    );
    let info3 = session_info(&sb, "warm", PROP);
    assert_eq!(info3["pid"].as_u64(), Some(pid));
    assert!(
        info3["producer_generation"].as_u64().unwrap_or(0) > gen2,
        "{PROP}: generation did not advance on round 3"
    );
    let detail = inspect_detail(&sb, "warm", PROP);
    assert_vec3_close(
        vec3_from(&locate_row(&detail, "BaseBox", PROP)["location"], PROP),
        [0.9, -0.3, 0.6],
        1e-3,
        PROP,
        "BaseBox",
    );
    assert_vec3_close(
        vec3_from(&locate_row(&detail, "ExtraBox", PROP)["location"], PROP),
        [-1.4, -0.1, 0.7],
        1e-3,
        PROP,
        "ExtraBox",
    );
    let probe = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mat = s.find_material("WarmMat")?
    let color = mat.get_base_color()?
    assert color[0] > 0.099 && color[0] < 0.101
    assert color[1] > 0.699 && color[1] < 0.701
    assert color[2] > 0.199 && color[2] < 0.201
    let rough = mat.get_roughness()?
    assert rough > 0.149 && rough < 0.151
    let lights = s.lights()?
    assert lights.len() == 1u64
    let energy = lights[0].get_energy()?
    assert energy > 399.9 && energy < 400.1
    let cams = s.cameras()?
    assert cams.len() == 1u64
    s.lint()?
}
"#;
    let out = sb.run_blood("warm", probe, &[]).expect("probe run");
    ok_result(&out, PROP);
    shutdown_clean(&sb, "warm", PROP);
    assert_no_run_leaks(&sb, PROP);
}

/// P-BB-05-10: Compile errors, runtime `BaError`s, mid-script SDK failures, and
/// traps roll back atomically: daemon pid/generation/dirty/digest, full
/// `scene.inspect` detail, and the baseline workbench render stay identical; errors
/// carry structured codes, line/value/fix-hint diagnostics, rollback flags, and
/// preserved stdout; a follow-up valid run still sees the clean baseline.
#[test]
fn p_bb_05_10_atomic_rollback() {
    const PROP: &str = "P-BB-05-10";
    let sb = Sandbox::new("t05-rollback").expect("sandbox");
    let out = sb
        .run_blood(
            "rb",
            ROLLBACK_BASE_SCRIPT,
            &[
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "112x84",
                "--render",
                "rb_base.png",
            ],
        )
        .expect("baseline run");
    let base_env = ok_result(&out, PROP);
    assert_eq!(
        base_env["artifacts"]["render"]["width"], 112,
        "{PROP}: {base_env}"
    );
    assert_eq!(
        base_env["artifacts"]["render"]["height"], 84,
        "{PROP}: {base_env}"
    );
    let baseline_png = read_image(&sb.path("rb_base.png")).expect("decode baseline");
    let detail0 = inspect_detail(&sb, "rb", PROP);
    assert_eq!(material_names(&detail0, PROP), vec!["RollBase".to_owned()]);
    assert_eq!(rows_of_type(&detail0, "LIGHT", PROP).len(), 1);
    assert_eq!(rows_of_type(&detail0, "CAMERA", PROP).len(), 1);

    let compile_error = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    this_is_not_valid_blood(((\n}\n";
    let runtime_error = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let _ = s.object("AnchorBox")?.at(4.0, 4.0, 4.0)?.rot(0.1, 0.2, 0.3)?.scale(2.0, 2.0, 2.0)?
    let _ = s.find_material("RollBase")?.set_base_color(0.9, 0.1, 0.1)?.set_roughness(0.9)?.set_metallic(0.9)?
    let ghost = s.material("PhantomMat", baku.pbr(0.1, 0.9, 0.1, 0.8, 0.8))?
    let _ = s.box("PhantomBox", 1.0, 1.0, 1.0)?.at(-4.0, 0.0, 0.0)?.mat(ghost)?
    let _ = s.light(baku.point(999.0, 0.9).at(3.0, 3.0, 3.0))?
    std.sys.Stdio.write_out(std.bytes.of_str("before fail\n")) ?? ()
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "planned rollback failure" }
}
"#;
    let sdk_error = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("AnchorBox")?.at(4.0, 4.0, 4.0)?
    let ghost = s.material("PhantomMat", baku.pbr(0.1, 0.9, 0.1, 0.8, 0.8))?
    let _ = s.box("PhantomBox", 1.0, 1.0, 1.0)?.at(-4.0, 0.0, 0.0)?.mat(ghost)?
    let _ = s.light(baku.point(999.0, 0.9).at(3.0, 3.0, 3.0))?
    let _ = s.object("Missing_Trigger_Object_42")?
}
"#;
    let trap_error = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("AnchorBox")?.at(-3.0, 1.0, 2.0)?
    let _ = s.box("TrapPhantom", 1.0, 1.0, 1.0)?.at(2.0, 2.0, 2.0)?
    let list = [1.0f32]
    assert list[s.box("TrapIndexBox", 1.0, 1.0, 1.0)?.id.to_u64() + 6u64] > 3.0
}
"#;

    let cases: [(&str, &str, bool); 4] = [
        ("compile", compile_error, false),
        ("runtime-said", runtime_error, false),
        ("sdk-op", sdk_error, false),
        ("trap", trap_error, true),
    ];

    for (index, (kind, source, is_trap)) in cases.iter().enumerate() {
        let pre = session_info(&sb, "rb", PROP);
        let pre_pid = pre["pid"].clone();
        let pre_gen = pre["producer_generation"].clone();
        let pre_dirty = pre["dirty"].clone();
        let pre_digest = pre["digest"].clone();
        assert_eq!(
            inspect_detail(&sb, "rb", PROP),
            detail0,
            "{PROP}: {kind}: pre-state drifted"
        );

        let out = sb.run_blood("rb", source, &[]).expect("failing run");
        let envelope = if *kind == "compile" {
            let env = check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
            assert_eq!(
                env["error"]["details"]["blood_code"].as_str(),
                Some("BLOOD_COMPILE_ERROR"),
                "{PROP}: {kind}: {env}"
            );
            assert!(
                env["error"]["fix_hint"]
                    .as_str()
                    .is_some_and(|h| !h.trim().is_empty()),
                "{PROP}: {kind}: missing fix_hint: {env}"
            );
            env
        } else {
            let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
            assert_eq!(
                env["error"]["details"]["rolled_back"], true,
                "{PROP}: {kind}: must report rollback: {env}"
            );
            if *is_trap {
                assert_eq!(
                    env["error"]["details"]["trapped"], true,
                    "{PROP}: {kind}: {env}"
                );
                assert!(
                    env["error"]["fix_hint"]
                        .as_str()
                        .is_some_and(|h| !h.trim().is_empty()),
                    "{PROP}: {kind}: trap needs fix_hint: {env}"
                );
                assert!(
                    env["error"]["message"]
                        .as_str()
                        .is_some_and(
                            |m| !m.to_ascii_lowercase().contains("trap") && !m.trim().is_empty()
                        ),
                    "{PROP}: trap message must not say 'trap': {env}"
                );
            } else {
                assert!(
                    env["error"]["details"].get("trapped").is_none(),
                    "{PROP}: {kind}: plain failure must not be trapped: {env}"
                );
            }
            if let Some(obj) = env["error"]["details"].as_object() {
                for key in obj.keys() {
                    assert!(
                        matches!(key.as_str(), "rolled_back" | "trapped" | "stdout"),
                        "{PROP}: {kind}: unexpected details key '{key}': {env}"
                    );
                }
            }
            env
        };
        if *kind == "runtime-said" {
            assert_eq!(
                envelope["error"]["details"]["stdout"], "before fail\n",
                "{PROP}: {kind}: failing script stdout not preserved: {envelope}"
            );
            assert!(
                envelope["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.starts_with("<inline>: planned rollback failure")),
                "{PROP}: {kind}: BaError.said not surfaced: {envelope}"
            );
        }
        if *kind == "sdk-op" {
            let message = envelope["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains("Missing_Trigger_Object_42") && message.contains("\"AnchorBox\""),
                "{PROP}: {kind}: SDK error must name missing and existing objects: {envelope}"
            );
        }

        // Failed runs must leave session metadata and scene contents untouched.
        let post = session_info(&sb, "rb", PROP);
        assert_eq!(post["pid"], pre_pid, "{PROP}: {kind}: pid changed");
        assert_eq!(
            post["producer_generation"], pre_gen,
            "{PROP}: {kind}: generation advanced"
        );
        assert_eq!(post["dirty"], pre_dirty, "{PROP}: {kind}: dirty changed");
        assert_eq!(post["digest"], pre_digest, "{PROP}: {kind}: digest changed");
        assert_eq!(
            inspect_detail(&sb, "rb", PROP),
            detail0,
            "{PROP}: {kind}: scene mutated"
        );

        // Re-render live and compare pixel-for-pixel with baseline.
        let after_png =
            render_frame_png(&sb, "rb", &format!("rb_after_{index}.png"), 112, 84, PROP);
        let diff = image_diff_ok(&baseline_png, &after_png, PROP);
        assert_eq!(
            diff.max_err, 0,
            "{PROP}: {kind}: baseline render changed after rollback"
        );

        // Follow-up valid probe sees a clean baseline and no phantom entities.
        let probe = sb
            .run_blood("rb", ROLLBACK_PROBE_SCRIPT, &[])
            .expect("probe run");
        ok_result(&probe, PROP);
        assert_eq!(
            inspect_detail(&sb, "rb", PROP),
            detail0,
            "{PROP}: {kind}: probe mutated scene"
        );
    }
    shutdown_clean(&sb, "rb", PROP);
}

/// P-BB-05-11: `--reset` clears the warm session's previous objects, materials,
/// lights and camera without restarting the daemon, renders a different image, and
/// is harmless on an ephemeral run.
#[test]
fn p_bb_05_11_reset_replaces_scene() {
    const PROP: &str = "P-BB-05-11";
    let sb = Sandbox::new("t05-reset").expect("sandbox");
    let old_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.2, 0.2, 0.2)?
    let ma = s.material("OldMatA", baku.pbr(0.7, 0.1, 0.1, 0.0, 0.4))?
    let mb = s.material("OldMatB", baku.pbr(0.1, 0.1, 0.7, 0.2, 0.5))?
    let _ = s.box("OldBox0", 1.2, 1.2, 1.2)?.at(-2.4, 0.0, 0.6)?.mat(ma)?
    let _ = s.box("OldBox1", 1.2, 1.2, 1.2)?.at(-1.2, 0.0, 0.6)?.mat(mb)?
    let _ = s.box("OldBox2", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(ma)?
    let _ = s.box("OldBox3", 1.2, 1.2, 1.2)?.at(1.2, 0.0, 0.6)?.mat(mb)?
    let _ = s.box("OldBox4", 1.2, 1.2, 1.2)?.at(2.4, 0.0, 0.6)?.mat(ma)?
    let _ = s.light(baku.point(300.0, 0.3).at(1.0, -2.0, 3.0).color(1.0, 0.9, 0.8))?
    s.shot(baku.Shot { frame: 0u32, name: "OldCam", camera: baku.camera(35.0).at(0.0, -6.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let out = sb
        .run_blood(
            "rst",
            old_script,
            &[
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "96x72",
                "--render",
                "rst_before.png",
            ],
        )
        .expect("old scene");
    ok_result(&out, PROP);
    let before_img = read_image(&sb.path("rst_before.png")).expect("decode before");
    let info_before = session_info(&sb, "rst", PROP);
    let pid = info_before["pid"].as_u64().expect("pid");
    let gen_before = info_before["producer_generation"].as_u64().expect("gen");
    let detail_before = inspect_detail(&sb, "rst", PROP);
    assert_eq!(
        material_names(&detail_before, PROP),
        vec!["OldMatA", "OldMatB"]
    );

    let new_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.1, 0.12, 0.16)?
    let mat = s.material("NewMat", baku.pbr(0.2, 0.8, 0.3, 0.1, 0.3))?
    let _ = s.box("NewBox0", 1.6, 1.6, 1.6)?.at(0.8, 0.0, 0.8)?.mat(mat)?
    let _ = s.box("NewBox1", 0.9, 0.9, 0.9)?.at(-1.0, 0.4, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(500.0, 0.2).at(-1.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "NewCam", camera: baku.camera(40.0).at(0.0, -5.5, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let out = sb
        .run_blood(
            "rst",
            new_script,
            &[
                "--reset",
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--size",
                "96x72",
                "--render",
                "rst_after.png",
            ],
        )
        .expect("reset run");
    let env = ok_result(&out, PROP);
    assert_eq!(env["session"], "rst", "{PROP}: {env}");
    assert_eq!(
        env["blood"]["cache_hit"], false,
        "{PROP}: new source should miss: {env}"
    );
    let after_img = read_image(&sb.path("rst_after.png")).expect("decode after");
    assert!(
        image_diff_ok(&before_img, &after_img, PROP).changed_frac > 0.01,
        "{PROP}: --reset render did not change enough pixels"
    );
    let info_after = session_info(&sb, "rst", PROP);
    assert_eq!(
        info_after["pid"].as_u64(),
        Some(pid),
        "{PROP}: --reset restarted daemon"
    );
    assert!(
        info_after["producer_generation"].as_u64().unwrap_or(0) > gen_before,
        "{PROP}: generation did not advance on --reset"
    );
    assert_eq!(info_after["dirty"], true, "{PROP}: {info_after}");
    let detail = inspect_detail(&sb, "rst", PROP);
    assert_eq!(
        material_names(&detail, PROP),
        vec!["NewMat".to_owned()],
        "{PROP}: old materials survived"
    );
    let mut meshes: Vec<String> = rows_of_type(&detail, "MESH", PROP)
        .iter()
        .map(|row| row["name"].as_str().unwrap_or_default().to_owned())
        .collect();
    meshes.sort();
    assert_eq!(meshes, vec!["NewBox0".to_owned(), "NewBox1".to_owned()]);
    for row in detail["objects"].as_array().expect("rows") {
        let name = row["name"].as_str().unwrap_or("");
        assert!(
            !name.starts_with("Old"),
            "{PROP}: old entity '{name}' survived --reset"
        );
    }
    assert_eq!(
        rows_of_type(&detail, "LIGHT", PROP).len(),
        1,
        "{PROP}: expected one new light"
    );
    assert_eq!(
        rows_of_type(&detail, "CAMERA", PROP).len(),
        1,
        "{PROP}: expected one new camera"
    );

    // `--reset` on an ephemeral run is harmless.
    let plain = run_stdin(
        &sb,
        &["run", "-", "--reset", "--no-qa"],
        new_script.as_bytes(),
    );
    let env = ok_result(&plain, PROP);
    assert!(
        env["session"]
            .as_str()
            .is_some_and(|s| s.starts_with("run-")),
        "{PROP}: plain --reset should stay ephemeral: {env}"
    );
    assert_no_run_leaks(&sb, PROP);
}

/// P-BB-05-12: Boundary stdin payloads (empty, whitespace-only, non-UTF-8) reject
/// cleanly without mutating the session; large generated scripts execute with
/// exact scene counts; and large/random `baku.arg_str` values round-trip through
/// stdout with zero recompile.
#[test]
fn p_bb_05_12_boundary_stdin_and_payloads() {
    const PROP: &str = "P-BB-05-12";
    let sb = Sandbox::new("t05-bound").expect("sandbox");
    let base = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let mat = s.material(\"BaseBndMat\", baku.pbr(0.3, 0.4, 0.5, 0.1, 0.4))?\n    let _ = s.box(\"BaseBnd\", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?\n}\n";
    let out = sb.run_blood("bnd", base, &[]).expect("baseline");
    ok_result(&out, PROP);
    let detail0 = inspect_detail(&sb, "bnd", PROP);
    let info0 = session_info(&sb, "bnd", PROP);
    let pid = info0["pid"].clone();

    let check_unchanged = |label: &str| {
        let info = session_info(&sb, "bnd", PROP);
        assert_eq!(info["pid"], pid, "{PROP}: {label}: pid changed");
        assert_eq!(
            info["producer_generation"], info0["producer_generation"],
            "{PROP}: {label}: generation changed"
        );
        assert_eq!(
            info["dirty"], info0["dirty"],
            "{PROP}: {label}: dirty changed"
        );
        assert_eq!(
            info["digest"], info0["digest"],
            "{PROP}: {label}: digest changed"
        );
        assert_eq!(
            inspect_detail(&sb, "bnd", PROP),
            detail0,
            "{PROP}: {label}: scene changed"
        );
    };

    let empty = run_stdin(&sb, &["run", "-", "--session", "bnd"], b"");
    check_cli_error(&empty, PROP, "VALIDATION_ERROR", 2);
    check_unchanged("empty stdin");

    let whitespace = run_stdin(&sb, &["run", "-", "--session", "bnd"], b"   \n\t\n");
    let env = check_cli_error(&whitespace, PROP, "BLOOD_COMPILE_ERROR", 1);
    assert!(
        env["error"]["fix_hint"]
            .as_str()
            .is_some_and(|h| !h.trim().is_empty()),
        "{PROP}: whitespace compile error needs fix_hint: {env}"
    );
    check_unchanged("whitespace stdin");

    let non_utf8 = run_stdin(
        &sb,
        &["run", "-", "--session", "bnd"],
        &[0xff, 0xfe, 0x00, 0x80],
    );
    let env = check_cli_error(&non_utf8, PROP, "VALIDATION_ERROR", 2);
    assert!(
        env["error"]["message"]
            .as_str()
            .is_some_and(|m| m.to_ascii_lowercase().contains("stdin")),
        "{PROP}: non-UTF-8 error should mention stdin: {env}"
    );
    check_unchanged("non-UTF-8 stdin");

    // Generated numbers of meshes accumulate in one script each; the scene must
    // report the exact cumulative mesh count and preserve the base object.
    let mut total_meshes = 1u32;
    let mut all_names = vec!["BaseBnd".to_owned()];
    for count in [1u32, 6u32, 30u32] {
        let mut body = String::new();
        for i in 0..count {
            let x = fnum(f64::from(i) * 0.1 - 2.0);
            let name = format!("Large{count}Box{i}");
            body.push_str(&format!(
                "    let _ = s.box(\"{name}\", 0.4, 0.4, 0.4)?.at({x}, 0.0, 0.5)?\n"
            ));
            all_names.push(name);
        }
        total_meshes += count;
        let script = format!(
            "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n{body}    let info = s.scene_info()?\n    assert info.mesh_count == {total_meshes}u32\n    s.lint()?\n}}\n"
        );
        let out = sb.run_blood("bnd", &script, &[]).expect("large script");
        ok_result(&out, PROP);
        let detail = inspect_detail(&sb, "bnd", PROP);
        assert_eq!(
            rows_of_type(&detail, "MESH", PROP).len(),
            total_meshes as usize,
            "{PROP}: expected {total_meshes} meshes: {detail}"
        );
        for name in &all_names {
            locate_row(&detail, name, PROP);
        }
        let info = session_info(&sb, "bnd", PROP);
        assert_eq!(info["pid"], pid, "{PROP}: large script restarted daemon");
        assert_eq!(info["dirty"], true, "{PROP}: {info}");
    }
    let detail = inspect_detail(&sb, "bnd", PROP);
    assert!(
        material_names(&detail, PROP).contains(&"BaseBndMat".to_owned()),
        "{PROP}: base material lost"
    );

    // Large/random args round-trip to stdout and never recompile.
    let arg_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let blob = baku.arg_str("blob", "")
    let _ = s
    std.sys.Stdio.write_out(std.bytes.of_str("got=${blob}\n")) ?? ()
}
"#;
    let out = sb
        .run_blood_args("bnd", arg_script, &[], &[("blob", "init")])
        .expect("arg init");
    let env = ok_result(&out, PROP);
    assert_eq!(env["stdout"], "got=init\n", "{PROP}: {env}");
    let arg_hash = env["blood"]["artifact_hash"]
        .as_str()
        .expect("arg hash")
        .to_owned();
    for blob in ["ab".repeat(1024), "xyz".repeat(1200)] {
        let out = sb
            .run_blood_args("bnd", arg_script, &[], &[("blob", blob.as_str())])
            .expect("huge arg");
        let env = ok_result(&out, PROP);
        let want = format!("got={blob}\n");
        assert_eq!(
            env["stdout"].as_str(),
            Some(want.as_str()),
            "{PROP}: huge arg did not round-trip"
        );
        assert_eq!(
            env["blood"]["cache_hit"], true,
            "{PROP}: huge arg caused recompile"
        );
        assert_eq!(
            env["blood"]["artifact_hash"].as_str(),
            Some(arg_hash.as_str())
        );
    }
    bb_property(
        PROP,
        6,
        gens::alphanumeric().min_len(1).max_len(48),
        |_cx, blob| {
            let out = sb
                .run_blood_args("bnd", arg_script, &[], &[("blob", blob.as_str())])
                .expect("generated arg");
            let env = ok_result(&out, PROP);
            let want = format!("got={blob}\n");
            prop_assert_eq!(env["stdout"].as_str(), Some(want.as_str()));
            prop_assert_eq!(env["blood"]["cache_hit"].as_bool(), Some(true));
            prop_assert_eq!(
                env["blood"]["artifact_hash"].as_str(),
                Some(arg_hash.as_str())
            );
        },
    )
    .check();
}

/// P-BB-05-13: Two named warm sessions stay isolated across interleaved runs,
/// concurrent runs on the same session serialize without losing edits, and both
/// sessions shut down with no leaked sockets, records or life locks.
#[test]
fn p_bb_05_13_concurrent_session_isolation() {
    const PROP: &str = "P-BB-05-13";
    let sb = Sandbox::new("t05-conc").expect("sandbox");
    let s1_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.material(\"MatS1\", baku.pbr(0.6, 0.2, 0.1, 0.0, 0.4))?\n    let _ = s.box(\"OnlyS1\", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?\n}\n";
    let s2_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.material(\"MatS2\", baku.pbr(0.1, 0.2, 0.6, 0.0, 0.4))?\n    let _ = s.box(\"OnlyS2\", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?\n}\n";
    ok_result(&sb.run_blood("sessA", s1_script, &[]).expect("s1"), PROP);
    ok_result(&sb.run_blood("sessB", s2_script, &[]).expect("s2"), PROP);
    let info_a = session_info(&sb, "sessA", PROP);
    let info_b = session_info(&sb, "sessB", PROP);
    let pid_a = info_a["pid"].as_u64().expect("pid a");
    let pid_b = info_b["pid"].as_u64().expect("pid b");
    assert_ne!(pid_a, pid_b, "{PROP}: sessions must use distinct daemons");
    let detail_a = inspect_detail(&sb, "sessA", PROP);
    let detail_b = inspect_detail(&sb, "sessB", PROP);
    locate_row(&detail_a, "OnlyS1", PROP);
    locate_row(&detail_b, "OnlyS2", PROP);
    assert!(
        detail_a["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "OnlyS2")
    );
    assert!(
        detail_b["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "OnlyS1")
    );
    assert_eq!(material_names(&detail_a, PROP), vec!["MatS1".to_owned()]);
    assert_eq!(material_names(&detail_b, PROP), vec!["MatS2".to_owned()]);

    // Interleaved edits remain isolated.
    let inter_a = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.object(\"OnlyS1\")?.at(0.5, 0.0, 0.5)?\n    let _ = s.box(\"S1Extra\", 0.6, 0.6, 0.6)?.at(-0.8, 0.0, 0.5)?\n}\n";
    let inter_b = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"S2Extra\", 0.6, 0.6, 0.6)?.at(0.8, 0.0, 0.5)?\n}\n";
    ok_result(&sb.run_blood("sessA", inter_a, &[]).expect("inter a"), PROP);
    ok_result(&sb.run_blood("sessB", inter_b, &[]).expect("inter b"), PROP);
    let detail_a = inspect_detail(&sb, "sessA", PROP);
    let detail_b = inspect_detail(&sb, "sessB", PROP);
    locate_row(&detail_a, "S1Extra", PROP);
    locate_row(&detail_b, "S2Extra", PROP);
    assert!(
        detail_a["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "S2Extra")
    );
    assert!(
        detail_b["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "S1Extra")
    );
    assert_eq!(
        session_info(&sb, "sessA", PROP)["pid"].as_u64(),
        Some(pid_a)
    );
    assert_eq!(
        session_info(&sb, "sessB", PROP)["pid"].as_u64(),
        Some(pid_b)
    );

    // Concurrent runs on the same session both persist.
    let gen_before = session_info(&sb, "sessA", PROP)["producer_generation"]
        .as_u64()
        .expect("gen before");
    let conc_a = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.material(\"MatConcA\", baku.pbr(0.9, 0.1, 0.1, 0.1, 0.3))?\n    let _ = s.box(\"ConcA\", 0.5, 0.5, 0.5)?.at(-1.2, 0.6, 0.5)?.mat(m)?\n}\n".to_owned();
    let conc_b = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let m = s.material(\"MatConcB\", baku.pbr(0.1, 0.9, 0.1, 0.1, 0.3))?\n    let _ = s.box(\"ConcB\", 0.5, 0.5, 0.5)?.at(1.2, 0.6, 0.5)?.mat(m)?\n}\n".to_owned();
    let outs = thread::scope(|scope| {
        let mut c1 = sb.ba_cmd();
        c1.args(["run", "-", "--session", "sessA"]);
        let mut c2 = sb.ba_cmd();
        c2.args(["run", "-", "--session", "sessA"]);
        let h1 = scope.spawn(move || run_command(c1, Some(conc_a.as_bytes()), RUN_TIMEOUT));
        let h2 = scope.spawn(move || run_command(c2, Some(conc_b.as_bytes()), RUN_TIMEOUT));
        vec![
            h1.join().expect("join c1").expect("run c1"),
            h2.join().expect("join c2").expect("run c2"),
        ]
    });
    for out in &outs {
        ok_result(out, PROP);
    }
    let detail_a = inspect_detail(&sb, "sessA", PROP);
    locate_row(&detail_a, "ConcA", PROP);
    locate_row(&detail_a, "ConcB", PROP);
    locate_row(&detail_a, "OnlyS1", PROP);
    assert!(
        detail_a["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "OnlyS2")
    );
    let info_after = session_info(&sb, "sessA", PROP);
    assert_eq!(
        info_after["pid"].as_u64(),
        Some(pid_a),
        "{PROP}: concurrent run restarted daemon"
    );
    let gen_after = info_after["producer_generation"]
        .as_u64()
        .expect("gen after");
    assert!(
        gen_after >= gen_before + 2,
        "{PROP}: two concurrent commits must advance generation by at least 2 ({gen_before} -> {gen_after})"
    );
    assert_eq!(
        material_names(&detail_a, PROP),
        vec![
            "MatConcA".to_owned(),
            "MatConcB".to_owned(),
            "MatS1".to_owned()
        ]
    );

    shutdown_clean(&sb, "sessA", PROP);
    shutdown_clean(&sb, "sessB", PROP);
    assert_no_run_leaks(&sb, PROP);
}

/// P-BB-05-14: Ephemeral daemon lifecycle & daemon-only execution: plain
/// `ba run` returns a `baku.run/1` `ba-daemon` envelope with `libbaku_loaded=false`
/// and `run-*` session, tears down all ephemeral session files after success,
/// compile error and runtime error, while explicit `--session` keeps the session
/// warm until shutdown.
#[test]
fn p_bb_05_14_ephemeral_daemon_lifecycle() {
    const PROP: &str = "P-BB-05-14";
    let sb = Sandbox::new("t05-eph").expect("sandbox");
    let script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"EphBox\", 1.0, 1.0, 1.0)?\n    s.lint()?\n}\n";
    let out = run_stdin(&sb, &["run", "-", "--no-qa"], script.as_bytes());
    let env = ok_result(&out, PROP);
    assert_eq!(env["schema"], "baku.run/1", "{PROP}: {env}");
    assert_eq!(env["engine"], "ba-daemon", "{PROP}: {env}");
    assert_eq!(env["backend"], "direct-engine", "{PROP}: {env}");
    assert_eq!(env["language"], "blood", "{PROP}: {env}");
    assert_eq!(env["libbaku_loaded"], false, "{PROP}: {env}");
    assert!(
        env["session"]
            .as_str()
            .is_some_and(|s| s.starts_with("run-")),
        "{PROP}: expected ephemeral session: {env}"
    );
    assert_eq!(env["blood"]["cache_hit"], false, "{PROP}: {env}");
    assert!(
        env.get("qa").is_none(),
        "{PROP}: --no-qa must omit qa: {env}"
    );
    assert!(
        env.get("stdout").is_none(),
        "{PROP}: silent script must omit stdout: {env}"
    );
    assert!(env["artifacts"].is_object(), "{PROP}: {env}");
    for field in ["compile", "script", "sync", "render", "export", "total"] {
        assert!(
            env["elapsed_ms"][field].is_number(),
            "{PROP}: missing elapsed_ms.{field}: {env}"
        );
    }
    assert_no_run_leaks(&sb, PROP);

    // Ephemeral run with a workbench render also cleans up.
    let render_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"EphRender\", 1.0, 1.0, 1.0)?\n    s.shot(baku.Shot { frame: 0u32, name: \"EphCam\", camera: baku.camera(40.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?\n}\n";
    let out = run_stdin(
        &sb,
        &[
            "run",
            "-",
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "64x48",
            "--render",
            "eph.png",
        ],
        render_script.as_bytes(),
    );
    let env = ok_result(&out, PROP);
    assert_eq!(env["artifacts"]["render"]["width"], 64, "{PROP}: {env}");
    assert_eq!(env["artifacts"]["render"]["height"], 48, "{PROP}: {env}");
    let img = read_image(&sb.path("eph.png")).expect("decode eph.png");
    assert_eq!((img.width, img.height), (64, 48));
    assert!(
        img.distinct_colors > 1,
        "{PROP}: ephemeral workbench render is flat"
    );
    assert_no_run_leaks(&sb, PROP);

    // Compile error and runtime error ephemeral paths leave no leaks.
    let bad_code = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    broken(((\n}\n";
    let out = run_stdin(&sb, &["run", "-"], bad_code.as_bytes());
    check_cli_error(&out, PROP, "BLOOD_COMPILE_ERROR", 1);
    assert_no_run_leaks(&sb, PROP);

    let bad_runtime = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.object(\"Definitely_Missing_Ephem\")?\n}\n";
    let out = run_stdin(&sb, &["run", "-"], bad_runtime.as_bytes());
    let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    assert_eq!(
        env["error"]["details"]["rolled_back"], true,
        "{PROP}: {env}"
    );
    assert_no_run_leaks(&sb, PROP);

    // Explicit session persists across runs (pid stable, cache hit, state retained).
    let keep_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"KeepBox\", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?\n}\n";
    let out = sb.run_blood("keeper", keep_script, &[]).expect("keeper #1");
    let env1 = ok_result(&out, PROP);
    assert_eq!(env1["session"], "keeper", "{PROP}: {env1}");
    assert!(
        sb.session_record("keeper").is_some(),
        "{PROP}: explicit session record missing"
    );
    let pid = session_info(&sb, "keeper", PROP)["pid"].clone();
    let out = sb.run_blood("keeper", keep_script, &[]).expect("keeper #2");
    let env2 = ok_result(&out, PROP);
    assert_eq!(env2["blood"]["cache_hit"], true, "{PROP}: {env2}");
    assert_eq!(
        session_info(&sb, "keeper", PROP)["pid"],
        pid,
        "{PROP}: keeper restarted"
    );
    let detail = inspect_detail(&sb, "keeper", PROP);
    locate_row(&detail, "KeepBox", PROP);
    shutdown_clean(&sb, "keeper", PROP);
    assert_no_run_leaks(&sb, PROP);
}

/// P-BB-05-15: Blood `BaError.said` sanitization and status compatibility, failure
/// sites with line/value/fix-hint and caller frames, trap text, stdout capture on
/// success/failure, removed `script.run` as `UNKNOWN_COMMAND` on wire and CLI, and
/// zero legacy `BAxxx` codes.
#[test]
fn p_bb_05_15_diagnostics_stdout_and_removed_script_run() {
    const PROP: &str = "P-BB-05-15";
    let sb = Sandbox::new("t05-diagnostics").expect("sandbox");
    let said_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let msg = baku.arg_str("said", "default")
    let _ = s
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: msg }
}
"#;
    let said_cases = vec![
        ("plain failure said", "plain failure said"),
        ("bad\x1b[31m\x07value", "bad[31mvalue"),
        ("caf\u{e9}-\u{5931}\u{8d25}", "caf\u{e9}-\u{5931}\u{8d25}"),
        ("brace{}[0] colon: value", "brace{}[0] colon: value"),
    ];
    bb_property(
        PROP,
        8,
        gens::constant_from(said_cases),
        |_cx, (said, expected)| {
            let out = sb
                .run_blood_args("diag", said_script, &[], &[("said", said)])
                .expect("said run");
            let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
            let message = env["error"]["message"].as_str().unwrap_or("");
            prop_assert!(
                message.starts_with("<inline>: "),
                "message {message:?} missing inline place"
            );
            prop_assert!(
                message.contains(expected),
                "message {message:?} missing {expected:?}"
            );
            prop_assert!(!message.contains('\x1b') && !message.contains('\x07'));
            prop_assert_eq!(env["error"]["details"]["rolled_back"].as_bool(), Some(true));
        },
    )
    .check();

    // Status-only BaError construction and catch compatibility still compile and pass.
    let compat_script = r#"use baku

fn boom() fails { baku.BaError } {
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
}

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    let code = try { boom()?; 0 } catch { baku.BaError { status } => status }
    if code != baku.BA_INVALID_ARGUMENT {
        fail baku.BaError { status: baku.BA_ENGINE }
    }
}
"#;
    let out = sb
        .run_blood("diag", compat_script, &[])
        .expect("compat run");
    ok_result(&out, PROP);

    // Failed SDK call names the line, value and fix hint.
    let bevel_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let body = s.box(\"Body\", 1.0, 1.0, 1.0)?\n    let _ = body.bevel(-0.02, 3)?\n}\n";
    let out = sb.run_blood("diag", bevel_script, &[]).expect("bevel run");
    let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    let message = env["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.starts_with("<inline>:4:"),
        "{PROP}: wrong failure site: {env}"
    );
    assert!(
        message.contains("'Body'"),
        "{PROP}: site must name object: {env}"
    );
    assert!(
        message.contains("-0.02"),
        "{PROP}: site must name value: {env}"
    );
    let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("above 0"),
        "{PROP}: expected bevel fix hint: {env}"
    );
    assert_eq!(
        env["error"]["details"]["rolled_back"], true,
        "{PROP}: {env}"
    );
    if let Some(obj) = env["error"]["details"].as_object() {
        let keys: Vec<&str> = obj
            .keys()
            .map(String::as_str)
            .filter(|k| *k != "stdout")
            .collect();
        assert_eq!(
            keys,
            vec!["rolled_back"],
            "{PROP}: unexpected details keys: {env}"
        );
    }

    // Helper failure includes the caller frame.
    let helper_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    build(s)?\n}\nfn build(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Body\", 1.0, 1.0, 1.0)?\n    let _ = s.object(\"Bodyy\")?\n}\n";
    let out = sb
        .run_blood("diag", helper_script, &[])
        .expect("helper run");
    let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    let message = env["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.starts_with("<inline>:7:"),
        "{PROP}: helper site line mismatch: {env}"
    );
    assert!(
        message.contains("(called from <inline>:3:"),
        "{PROP}: missing caller frame: {env}"
    );
    assert!(
        message.contains("\"Body\""),
        "{PROP}: missing candidates: {env}"
    );

    // Trap message contains file:line and reason, never "trap", with fix hint.
    let trap_script = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let list = [1.0f32]\n    assert list[s.box(\"B\", 1.0, 1.0, 1.0)?.id.to_u64() + 6u64] > 3.0\n}\n";
    let out = sb.run_blood("diag", trap_script, &[]).expect("trap run");
    let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    let message = env["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains(":4:"),
        "{PROP}: trap message should name line 4: {env}"
    );
    assert!(
        message.contains("a list was read past its end"),
        "{PROP}: trap reason missing: {env}"
    );
    assert!(
        !message.to_ascii_lowercase().contains("trap"),
        "{PROP}: trap text leaked word trap: {env}"
    );
    assert!(
        env["error"]["fix_hint"]
            .as_str()
            .is_some_and(|h| !h.trim().is_empty()),
        "{PROP}: trap fix_hint missing: {env}"
    );
    assert_eq!(env["error"]["details"]["trapped"], true, "{PROP}: {env}");
    assert_eq!(
        env["error"]["details"]["rolled_back"], true,
        "{PROP}: {env}"
    );

    // Stdout capture: success preserves bytes; silent script omits stdout; failure keeps stdout in details.
    let stdout_script = "use baku;\npub fn run(s: baku.Scene) needs { std.sys.Stdio } fails { baku.BaError } {\n    let _ = s\n    std.sys.Stdio.write_out(std.bytes.of_str(\"hello from blood\\n\")) ?? ()\n}\n";
    let out = sb
        .run_blood("diag", stdout_script, &[])
        .expect("stdout run");
    let env = ok_result(&out, PROP);
    assert_eq!(env["stdout"], "hello from blood\n", "{PROP}: {env}");
    let silent_script =
        "use baku;\npub fn run(s: baku.Scene) fails { baku.BaError } {\n    let _ = s\n}\n";
    let out = sb
        .run_blood("diag", silent_script, &[])
        .expect("silent run");
    let env = ok_result(&out, PROP);
    assert!(
        env.get("stdout").is_none(),
        "{PROP}: silent script must omit stdout: {env}"
    );
    let fail_stdout_script = "use baku;\npub fn run(s: baku.Scene) needs { std.sys.Stdio } fails { baku.BaError } {\n    let _ = s\n    std.sys.Stdio.write_out(std.bytes.of_str(\"before fail\\n\")) ?? ()\n    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: \"stopped\" }\n}\n";
    let out = sb
        .run_blood("diag", fail_stdout_script, &[])
        .expect("fail stdout run");
    let env = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    assert_eq!(
        env["error"]["details"]["stdout"], "before fail\n",
        "{PROP}: {env}"
    );
    assert_eq!(
        env["error"]["details"]["rolled_back"], true,
        "{PROP}: {env}"
    );
    assert!(
        env["error"]["message"]
            .as_str()
            .is_some_and(|m| m == "<inline>: stopped"),
        "{PROP}: failure said message mismatch: {env}"
    );

    // Removed `script.run` returns UNKNOWN_COMMAND via CLI and raw daemon socket.
    let record = sb.session_record("diag").expect("diag session record");
    let mut client =
        Client::connect(&record.socket_path, Some(record.token.clone())).expect("connect");
    let reply = client
        .call("script.run", json!({"code": "return 1;"}))
        .unwrap_or_else(|e| panic!("{PROP}: script.run wire failure: {e}"));
    let err = reply
        .expect_err(PROP, ErrorCode::UnknownCommand)
        .unwrap_or_else(|e| panic!("{PROP}: script.run must be UNKNOWN_COMMAND on wire: {e}"));
    assert_eq!(err.code, ErrorCode::UnknownCommand, "{PROP}: {err:?}");
    let out = sb
        .ba_session(
            "diag",
            &["script.run", "--json", "{\"code\":\"return 1;\"}"],
        )
        .expect("spawn CLI script.run");
    check_cli_error(&out, PROP, "UNKNOWN_COMMAND", 2);
}

/// P-BB-05-18: `ba program.run` CLI coercion (`--json`, `--json -`, `--json @file`,
/// `-p`, `--plugin`, selector validation, `--help`) matches the daemon contract, and
/// `ba run --save/--out/--render/--views` writes valid `.blend`, `.glb`, still PNG
/// and contact-sheet artifacts with byte counts matching disk.
#[test]
fn p_bb_05_18_program_run_cli_and_artifacts() {
    const PROP: &str = "P-BB-05-18";
    let sb = Sandbox::new("t05-art").expect("sandbox");
    let script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.1, 0.14)?
    let mat = s.material("ArtMat", baku.pbr(0.8, 0.25, 0.1, 0.05, 0.4))?
    let _ = s.box("ArtBox", 1.2, 1.0, 0.8)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(350.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "ArtCam", camera: baku.camera(40.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let _script_path = sb
        .write_file("scene.blood", script)
        .expect("write art script");

    // `ba run` artifacts: PNG still + .blend + .glb.
    let out = sb
        .ba(&[
            "run",
            "scene.blood",
            "--session",
            "art",
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "96x72",
            "--render",
            "art.png",
            "--save",
            "art.blend",
            "--out",
            "art.glb",
        ])
        .expect("artifact run");
    let env = ok_result(&out, PROP);
    assert_eq!(env["session"], "art", "{PROP}: {env}");
    let render = &env["artifacts"]["render"];
    assert_eq!(render["width"], 96, "{PROP}: {render}");
    assert_eq!(render["height"], 72, "{PROP}: {render}");
    assert_eq!(render["is_blank"], false, "{PROP}: {render}");
    assert!(
        render["mean_luma"].as_f64().unwrap_or(0.0) > 0.0,
        "{PROP}: {render}"
    );
    let render_path = PathBuf::from(render["path"].as_str().expect("render path"));
    assert!(render_path.is_file(), "{PROP}: missing render file");
    let img = read_image(&render_path).expect("decode art.png");
    assert_eq!((img.width, img.height), (96, 72));
    assert!(img.distinct_colors > 2, "{PROP}: artifact PNG is flat");

    let blend_artifact = &env["artifacts"]["blend"];
    let blend_path = PathBuf::from(blend_artifact["path"].as_str().expect("blend path"));
    assert!(blend_path.is_file(), "{PROP}: missing blend file");
    assert_eq!(
        blend_artifact["bytes"].as_u64(),
        Some(fs::metadata(&blend_path).expect("blend metadata").len()),
        "{PROP}: blend artifact bytes mismatch"
    );
    let blend = read_blend(&blend_path).expect("valid blend container");
    assert!(
        blend.has_endb && blend.block_count > 0 && blend.raw_len > 17,
        "{PROP}: {blend:?}"
    );

    let glb_artifact = &env["artifacts"]["glb"];
    let glb_path = PathBuf::from(glb_artifact["path"].as_str().expect("glb path"));
    assert!(glb_path.is_file(), "{PROP}: missing glb file");
    assert_eq!(
        glb_artifact["bytes"].as_u64(),
        Some(fs::metadata(&glb_path).expect("glb metadata").len()),
        "{PROP}: glb artifact bytes mismatch"
    );
    let glb = read_glb(&glb_path).expect("valid glb container");
    assert_eq!(glb.version, 2, "{PROP}: glb version");
    assert!(
        glb.node_names().iter().any(|n| n == "ArtBox"),
        "{PROP}: ArtBox missing from glb nodes: {:?}",
        glb.node_names()
    );
    assert!(
        glb.material_names().iter().any(|n| n == "ArtMat"),
        "{PROP}: ArtMat missing from glb materials: {:?}",
        glb.material_names()
    );
    assert!(glb.mesh_count() >= 1, "{PROP}: glb has no meshes");
    let mesh = glb.extract_mesh(0).expect("extract glb mesh");
    assert!(
        mesh.all_finite() && !mesh.indices.is_empty(),
        "{PROP}: invalid extracted glb mesh"
    );
    let bounds = mesh.bounds().expect("glb mesh bounds");
    assert!(bounds.1[0] > bounds.0[0] && bounds.1[1] > bounds.0[1] && bounds.1[2] > bounds.0[2]);

    // Contact sheet via --views.
    let out = sb
        .ba(&[
            "run",
            "scene.blood",
            "--session",
            "art",
            "--reset",
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "64x64",
            "--views",
            "four_angles",
            "--columns",
            "2",
            "--render",
            "art_sheet.png",
        ])
        .expect("views run");
    let env = ok_result(&out, PROP);
    let sheet_artifact = &env["artifacts"]["contact_sheet"];
    let sheet_path = PathBuf::from(sheet_artifact["path"].as_str().expect("sheet path"));
    assert!(sheet_path.is_file(), "{PROP}: missing contact sheet");
    let sheet = read_image(&sheet_path).expect("decode contact sheet");
    assert!(
        sheet.width >= 64 && sheet.height >= 64,
        "{PROP}: sheet too small: {}x{}",
        sheet.width,
        sheet.height
    );
    assert!(
        sheet.width > 64 || sheet.height > 64,
        "{PROP}: four_angles sheet is not a grid"
    );
    assert!(sheet.distinct_colors > 2, "{PROP}: contact sheet is flat");
    assert_eq!(
        sheet_artifact["is_blank"], false,
        "{PROP}: {sheet_artifact}"
    );

    // CLI `program.run` via --json, --json -, --json @file, -p, and plugin.
    // Use a distinct, idempotent script in its own subdir so the first run is a true
    // cache miss in this sandbox and repeated runs in `artp` never collide on `ArtMat`.
    let pr_script = sb
        .write_file(
            "pr/prog.blood",
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = match s.try_material(\"PrMat\")? {\n        .Some(m) => m,\n        .None => s.material(\"PrMat\", baku.pbr(0.3, 0.6, 0.8, 0.0, 0.5))?,\n    }\n}\n",
        )
        .expect("write pr script");
    let payload = json!({"path": pr_script.to_string_lossy(), "include_qa": false});
    let payload_text = payload.to_string();
    let out = sb
        .ba(&["--session", "artp", "program.run", "--json", &payload_text])
        .expect("program.run json");
    let r1 = ok_result(&out, PROP);
    assert_eq!(r1["ok"], true, "{PROP}: {r1}");
    assert_eq!(r1["cache_hit"], false, "{PROP}: {r1}");
    let hash = r1["artifact_hash"]
        .as_str()
        .expect("program.run hash")
        .to_owned();
    assert!(
        is_valid_plugin_name(&format!("{hash}.{EXT}")),
        "{PROP}: bad hash {hash}"
    );
    let plugin_path = PathBuf::from(r1["plugin"].as_str().expect("plugin"));
    assert!(plugin_path.is_file(), "{PROP}: compiled plugin missing");
    assert!(
        r1["qa"].is_null(),
        "{PROP}: include_qa=false should null qa: {r1}"
    );

    let out = sb
        .ba(&["--session", "artp", "program.run", "--json", &payload_text])
        .expect("program.run json #2");
    let r2 = ok_result(&out, PROP);
    assert_eq!(r2["cache_hit"], true, "{PROP}: {r2}");
    assert_eq!(r2["artifact_hash"].as_str(), Some(hash.as_str()));

    let out = sb
        .ba_stdin(
            &["--session", "artp", "program.run", "--json", "-"],
            payload_text.as_bytes(),
        )
        .expect("program.run stdin json");
    let r3 = ok_result(&out, PROP);
    assert_eq!(r3["cache_hit"], true, "{PROP}: {r3}");
    assert_eq!(r3["artifact_hash"].as_str(), Some(hash.as_str()));

    let payload_file = sb
        .write_file("payload.json", payload_text.as_bytes())
        .expect("payload file");
    let at_arg = format!("@{}", payload_file.display());
    let out = sb
        .ba(&["--session", "artp", "program.run", "--json", &at_arg])
        .expect("program.run @file");
    let r4 = ok_result(&out, PROP);
    assert_eq!(
        r4["artifact_hash"].as_str(),
        Some(hash.as_str()),
        "{PROP}: {r4}"
    );

    let pretty = sb
        .ba(&[
            "--session",
            "artp",
            "-p",
            "program.run",
            "--json",
            &payload_text,
        ])
        .expect("program.run pretty");
    let pretty_env = ok_result(&pretty, PROP);
    assert_eq!(
        pretty_env["artifact_hash"].as_str(),
        Some(hash.as_str()),
        "{PROP}: {pretty_env}"
    );

    let default_qa = json!({"path": pr_script.to_string_lossy()});
    let out = sb
        .ba(&[
            "--session",
            "artp",
            "program.run",
            "--json",
            &default_qa.to_string(),
        ])
        .expect("program.run default qa");
    let r5 = ok_result(&out, PROP);
    assert!(
        r5.get("qa").is_some_and(|qa| !qa.is_null()),
        "{PROP}: default run must include qa: {r5}"
    );

    let plugin_payload = json!({"plugin": plugin_path.to_string_lossy(), "include_qa": false});
    let out = sb
        .ba(&[
            "--session",
            "artp",
            "program.run",
            "--json",
            &plugin_payload.to_string(),
        ])
        .expect("program.run plugin");
    let r6 = ok_result(&out, PROP);
    assert_eq!(r6["ok"], true, "{PROP}: {r6}");
    assert_eq!(
        r6["artifact_hash"].as_str(),
        Some(hash.as_str()),
        "{PROP}: {r6}"
    );

    // CLI selector validation and help.
    let out = sb
        .ba(&["program.run", "--json", "{}"])
        .expect("program.run empty");
    check_cli_error(&out, PROP, "VALIDATION_ERROR", 2);
    let combined = json!({"code": "use baku\npub fn run(s: baku.Scene) {}", "path": "x.blood"});
    let out = sb
        .ba(&["program.run", "--json", &combined.to_string()])
        .expect("program.run combined");
    check_cli_error(&out, PROP, "VALIDATION_ERROR", 2);
    let help = sb.ba(&["program.run", "--help"]).expect("program.run help");
    help.assert_exit(PROP, 0);
    assert!(
        help.stdout.lines().count() >= 2,
        "{PROP}: expected usage text: {}",
        help.summary()
    );
    shutdown_clean(&sb, "artp", PROP);
}

/// P-BB-05-24: `ba run --views` without `--columns` picks an automatic grid
/// (ceil(sqrt(tiles)) columns) that matches the explicit column choice for
/// four_angles, six_angles and ortho3, while an explicit `--columns` still wins.
#[test]
fn p_bb_05_24_views_default_columns_and_override() {
    const PROP: &str = "P-BB-05-24";
    const SCRIPT: &str = "views_scene.blood";
    let sb = Sandbox::new("t05-views").expect("sandbox");
    let script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.1, 0.14)?
    let mat = s.material("ViewsMat", baku.pbr(0.8, 0.25, 0.1, 0.05, 0.4))?
    let _ = s.box("ViewsBox", 1.2, 1.0, 0.8)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(350.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "ViewsCam", camera: baku.camera(40.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;
    sb.write_file(SCRIPT, script).expect("write views script");

    let auto4 = render_views(&sb, SCRIPT, "four_angles", None, "auto4.png", PROP);
    let exp4 = render_views(&sb, SCRIPT, "four_angles", Some("2"), "exp4.png", PROP);
    assert!(
        auto4.width >= 128 && auto4.height >= 128,
        "{PROP}: four_angles default grid too small: {}x{}",
        auto4.width,
        auto4.height
    );
    assert_eq!(
        (auto4.width, auto4.height),
        (exp4.width, exp4.height),
        "{PROP}: four_angles default columns must match --columns 2"
    );

    let wide4 = render_views(&sb, SCRIPT, "four_angles", Some("4"), "wide4.png", PROP);
    assert!(
        wide4.width > auto4.width && wide4.height < auto4.height,
        "{PROP}: --columns 4 not honored: auto {}x{}, wide {}x{}",
        auto4.width,
        auto4.height,
        wide4.width,
        wide4.height
    );

    let auto6 = render_views(&sb, SCRIPT, "six_angles", None, "auto6.png", PROP);
    let exp6 = render_views(&sb, SCRIPT, "six_angles", Some("3"), "exp6.png", PROP);
    assert_eq!(
        (auto6.width, auto6.height),
        (exp6.width, exp6.height),
        "{PROP}: six_angles default columns must match --columns 3"
    );

    let auto3 = render_views(&sb, SCRIPT, "ortho3", None, "auto3.png", PROP);
    let exp3 = render_views(&sb, SCRIPT, "ortho3", Some("2"), "exp3.png", PROP);
    assert_eq!(
        (auto3.width, auto3.height),
        (exp3.width, exp3.height),
        "{PROP}: ortho3 default columns must match --columns 2"
    );
}

/// P-BB-05-25: `ba run --views` frames the scene with its own cameras, so a saved
/// shot must not change the four_angles, six_angles or ortho3 sheets.
#[test]
fn p_bb_05_25_views_ignore_saved_shot() {
    const PROP: &str = "P-BB-05-25";
    const SCENE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.1, 0.14)?
    let mat = s.material("ViewsMat", baku.pbr(0.8, 0.25, 0.1, 0.05, 0.4))?
    let _ = s.box("ViewsBox", 1.2, 1.0, 0.8)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(350.0, 0.2).at(2.0, -2.5, 3.0))?
"#;
    const SAVED_SHOT: &str = r#"    s.shot(baku.Shot {
        frame: 0u32,
        name: "ViewsCam",
        camera: baku.camera(40.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5),
    })?
"#;
    let sb = Sandbox::new("t05-views-shot").expect("sandbox");

    let script_no_shot = format!("{SCENE}}}\n");
    let script_with_shot = format!("{SCENE}{SAVED_SHOT}}}\n");

    sb.write_file("no_shot.blood", &script_no_shot).expect("write script without shot");
    sb.write_file("with_shot.blood", &script_with_shot).expect("write script with shot");

    for views in ["four_angles", "six_angles", "ortho3"] {
        let no_shot_file = format!("{views}_no_shot.png");
        let with_shot_file = format!("{views}_with_shot.png");

        let no_shot = render_views(&sb, "no_shot.blood", views, None, &no_shot_file, PROP);
        let with_shot = render_views(&sb, "with_shot.blood", views, None, &with_shot_file, PROP);

        let difference = image_diff_ok(&no_shot, &with_shot, PROP);
        assert_eq!(
            difference.max_err, 0,
            "{PROP}: saved shot changed the {views} sheet: {difference:?}"
        );
    }
}

/// P-BB-05-23: GPU workbench render through a warm Blood session stays non-blank,
/// and a failed edit rolls back so the GPU workbench pixels remain identical to
/// the baseline.
#[test]
#[ignore = "gpu"]
fn gpu_bb_05_23_workbench_gpu_parity_and_rollback() {
    const PROP: &str = "P-BB-05-23";
    ba_tear_bb::require_gpu(PROP);
    let sb = Sandbox::new_gpu("t05-gpu").expect("gpu sandbox");
    let script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.1, 0.1, 0.12)?
    let mat = s.material("GpuMat", baku.pbr(0.8, 0.2, 0.1, 0.1, 0.4))?
    let _ = s.box("GpuBox", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    s.shot(baku.Shot { frame: 0u32, name: "GpuCam", camera: baku.camera(40.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let out = sb
        .run_blood(
            "gpu",
            script,
            &[
                "--preset",
                "workbench",
                "--device",
                "GPU",
                "--size",
                "64x64",
                "--render",
                "gpu_base.png",
            ],
        )
        .expect("gpu run");
    let env = ok_result(&out, PROP);
    assert_eq!(env["artifacts"]["render"]["width"], 64, "{PROP}: {env}");
    assert_eq!(
        env["artifacts"]["render"]["is_blank"], false,
        "{PROP}: {env}"
    );
    let base_img = read_image(&sb.path("gpu_base.png")).expect("decode gpu_base.png");
    assert_eq!((base_img.width, base_img.height), (64, 64));
    assert!(
        base_img.distinct_colors > 2,
        "{PROP}: GPU workbench render is flat"
    );
    let detail0 = inspect_detail(&sb, "gpu", PROP);
    let info0 = session_info(&sb, "gpu", PROP);

    let bad = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("GpuBox")?.at(2.0, 2.0, 2.0)?
    let ghost = s.material("GpuPhantom", baku.pbr(0.1, 0.9, 0.1, 0.2, 0.3))?
    let _ = s.box("GpuPhantomBox", 1.0, 1.0, 1.0)?.mat(ghost)?
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "gpu rollback" }
}
"#;
    let out = sb.run_blood("gpu", bad, &[]).expect("gpu bad run");
    let err = check_cli_error(&out, PROP, "SCRIPT_ERROR", 1);
    assert_eq!(
        err["error"]["details"]["rolled_back"], true,
        "{PROP}: {err}"
    );
    let info1 = session_info(&sb, "gpu", PROP);
    assert_eq!(info1["pid"], info0["pid"], "{PROP}: GPU session restarted");
    assert_eq!(
        info1["producer_generation"], info0["producer_generation"],
        "{PROP}: generation advanced"
    );
    assert_eq!(info1["digest"], info0["digest"], "{PROP}: digest changed");
    assert_eq!(
        inspect_detail(&sb, "gpu", PROP),
        detail0,
        "{PROP}: scene mutated"
    );

    let out = sb
        .run_blood(
            "gpu",
            "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    s.lint()?\n}\n",
            &[
                "--preset", "workbench", "--device", "GPU",
                "--size", "64x64", "--render", "gpu_rerender.png",
            ],
        )
        .expect("gpu rerender");
    ok_result(&out, PROP);
    let rerender = read_image(&sb.path("gpu_rerender.png")).expect("decode rerender");
    let diff = image_diff_ok(&base_img, &rerender, PROP);
    assert_eq!(
        diff.max_err, 0,
        "{PROP}: GPU workbench baseline changed after rollback"
    );
    shutdown_clean(&sb, "gpu", PROP);
}
