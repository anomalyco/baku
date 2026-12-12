//! .blend text blocks: a file's Psychoscript in Text datablocks (bpy.data.texts) runs through
//! the confined VM, by name (script.run {text}) or on open (session.open {run_scripts: true});
//! Python blocks never do. GPU-free, on the shared engine (blender_sys::shared_engine).
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-blend-text-scripts"),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn fail(&mut self, cmd: &str, params: Value) -> CommandError {
        self.call(cmd, params.clone())
            .expect_err(&format!("{cmd} {params} should fail"))
    }

    /// session.open the file, returning the error since a file may hold a broken script.
    fn open(&mut self, path: &Path, run_scripts: Option<bool>) -> Result<Value, CommandError> {
        let mut params = json!({"path": path.to_string_lossy()});
        if let Some(run_scripts) = run_scripts {
            params["run_scripts"] = json!(run_scripts);
        }
        self.call("session.open", params)
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba_blend_text_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Saves a .blend holding `blocks` (name, program, use_module) as Text datablocks, made in a
/// clean scene through the same RNA a hand-built file has. Returns the file's path.
fn write_blend(
    s: &mut Session<'_>,
    dir: &Path,
    name: &str,
    blocks: &[(&str, &str, bool)],
) -> PathBuf {
    s.ok("session.reset", json!({}));
    let mut program = String::new();
    for (block, source, registered) in blocks {
        program.push_str(&format!(
            "{{ const t = D.texts.new({});
t.from_string({});
t.use_module = {registered};
// A text block nothing uses otherwise still belongs to the file.
t.use_fake_user = true; }}
",
            json!(block),
            json!(source),
        ));
    }
    program.push_str("return D.texts.length;");
    let out = s.ok("script.run", json!({"code": program}));
    assert_eq!(
        out["result"],
        json!(blocks.len()),
        "every text block was made: {out}"
    );
    let path = dir.join(name);
    s.ok("session.save", json!({"path": path.to_string_lossy()}));
    path
}

/// The open scene as script.run sees it, for the assertions that need more than a result.
fn scene_objects(s: &mut Session<'_>) -> Vec<String> {
    let out = s.ok(
        "script.run",
        json!({"code": "return [...D.objects].map((o) => o.name);"}),
    );
    out["result"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|name| name.as_str().map(str::to_string))
        .collect()
}

/// script.run {text}: a .blend text block runs by name with the caller's params, its changes
/// are reported, its diagnostics name the block, and a missing or doubly-given program is a
/// clean error.
#[test]
fn text_block_runs_by_name() {
    shared_engine(|eng| {
        let dir = temp_dir("by_name");
        let mut s = Session::new(eng);
        let blend = write_blend(
            &mut s,
            &dir,
            "build.blend",
            &[
                (
                    "Build",
                    "C.scene.collection.objects.link(D.objects.new('Built', null));
return {n: params.n, text: true};",
                    false,
                ),
                (
                    "Bad",
                    "const x = 1;
throw new Error('boom');",
                    false,
                ),
            ],
        );
        s.ok("session.reset", json!({}));
        s.open(&blend, None).expect("the file opens");

        let out = s.ok("script.run", json!({"text": "Build", "params": {"n": 7}}));
        assert_eq!(out["result"], json!({"n": 7, "text": true}), "{out}");
        assert_eq!(out["summary"]["calls"], json!(0), "{out}");
        assert_eq!(out["changed"]["objects"]["added"], json!(1), "{out}");
        assert_eq!(scene_objects(&mut s), vec!["Built".to_string()]);

        // A runtime failure is located in the text block, which errors name as the program.
        let err = s.fail("script.run", json!({"text": "Bad"}));
        assert_eq!(err.code, ErrorCode::ScriptError, "{err:?}");
        assert!(
            err.message.starts_with("Bad:2:"),
            "the error names the text block and its line: {err:?}"
        );

        // The name is a name: empty is a validation error before anything is looked up.
        let empty = s.fail("script.run", json!({"text": ""}));
        assert_eq!(empty.code, ErrorCode::ValidationError, "{empty:?}");
        assert!(empty.message.contains("minLength"), "{empty:?}");

        // A name bpy.data.texts does not hold is NOT_FOUND, not a compile error.
        let missing = s.fail("script.run", json!({"text": "Missing"}));
        assert_eq!(missing.code, ErrorCode::NotFound, "{missing:?}");
        assert!(missing.message.contains("Missing"), "{missing:?}");
        assert!(missing.message.contains("bpy.data.texts"), "{missing:?}");

        // Two ways to pass the program: a validation error, naming both.
        let both = s.fail("script.run", json!({"code": "return 1;", "text": "Build"}));
        assert_eq!(both.code, ErrorCode::ValidationError, "{both:?}");
        assert!(
            both.message.contains("code and text both given"),
            "{both:?}"
        );
        let program = dir.join("prog.js");
        std::fs::write(&program, "return 2;").expect("write program");
        let both = s.fail(
            "script.run",
            json!({"path": program.to_string_lossy(), "text": "Build"}),
        );
        assert_eq!(both.code, ErrorCode::ValidationError, "{both:?}");
        assert!(
            both.message.contains("path and text both given"),
            "{both:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Opening a file never runs its text blocks unless run_scripts says so: the default and an
/// explicit false leave a registered block untouched, and true runs it.
#[test]
fn open_runs_text_blocks_only_when_asked() {
    shared_engine(|eng| {
        let dir = temp_dir("opt_in");
        let mut s = Session::new(eng);
        let blend = write_blend(
            &mut s,
            &dir,
            "optin.blend",
            &[(
                "Marked",
                "C.scene.collection.objects.link(D.objects.new('RanByOpen', null));
return 'ran';",
                true,
            )],
        );

        s.ok("session.reset", json!({}));
        let out = s.open(&blend, None).expect("open with the default");
        assert!(out.get("scripts_ran").is_none(), "nothing ran: {out}");
        assert!(scene_objects(&mut s).is_empty(), "the block did not run");

        s.ok("session.reset", json!({}));
        let out = s
            .open(&blend, Some(false))
            .expect("open with run_scripts false");
        assert!(out.get("scripts_ran").is_none(), "nothing ran: {out}");
        assert!(scene_objects(&mut s).is_empty(), "the block did not run");

        let out = s
            .open(&blend, Some(true))
            .expect("open with run_scripts true");
        assert_eq!(out["scripts_ran"], json!(["Marked"]), "{out}");
        assert_eq!(scene_objects(&mut s), vec!["RanByOpen".to_string()]);

        // The list is there whenever run_scripts is, empty when nothing is registered.
        let plain = write_blend(
            &mut s,
            &dir,
            "plain.blend",
            &[("Unmarked", "return 'unmarked';", false)],
        );
        let out = s
            .open(&plain, Some(true))
            .expect("open a file with nothing to run");
        assert_eq!(out["scripts_ran"], json!([]), "{out}");
    });
}

/// run_scripts: true runs every registered (use_module) block in bpy.data.texts order, skips
/// the unmarked, and a save/reopen keeps the Register flag.
#[test]
fn run_scripts_runs_registered_blocks_in_order_and_skips_the_rest() {
    shared_engine(|eng| {
        let dir = temp_dir("order");
        let mut s = Session::new(eng);
        let append = |letter: &str| {
            format!(
                "C.scene['step'] = String(C.scene['step'] || '') + '{letter}';
return '{letter}';"
            )
        };
        let blend = write_blend(
            &mut s,
            &dir,
            "order.blend",
            &[
                ("A_append", &append("A"), true),
                ("B_append", &append("B"), true),
                (
                    "C_unmarked",
                    "C.scene['step'] = 'SKIPPED';
return 'C';",
                    false,
                ),
                ("D_append", &append("D"), true),
            ],
        );

        s.ok("session.reset", json!({}));
        let out = s.open(&blend, Some(true)).expect("open and run");
        assert_eq!(
            out["scripts_ran"],
            json!(["A_append", "B_append", "D_append"]),
            "{out}"
        );
        let step = s.ok(
            "script.run",
            json!({"code": "return [C.scene['step'], [...D.texts].map((t) => [t.name, t.use_module])];"}),
        );
        assert_eq!(step["result"][0], json!("ABD"), "{step}");

        // The file keeps which blocks Blender would register.
        let flags: Vec<Value> = step["result"][1].as_array().cloned().unwrap_or_default();
        assert_eq!(
            flags,
            vec![
                json!(["A_append", true]),
                json!(["B_append", true]),
                json!(["C_unmarked", false]),
                json!(["D_append", true]),
            ],
            "{step}"
        );
        s.open(&blend, None).expect("reopen without running");
        let reopened = s.ok(
            "script.run",
            json!({"code": "return [...D.texts].map((t) => t.use_module);"}),
        );
        assert_eq!(reopened["result"], json!([true, true, false, true]));

        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Confinement holds for a text block exactly as for code: no fs without a root, no Python
/// operator, preferences read-only, whether it runs by name or from session.open.
#[test]
fn confinement_holds_for_text_blocks() {
    shared_engine(|eng| {
        let dir = temp_dir("confined");
        let mut s = Session::new(eng);
        let probes = r#"
const attempt = (f) => { try { f(); return 'allowed'; } catch (e) { return e.message; } };
return {
  fs: attempt(() => fs.read('/etc/hostname')),
  python: attempt(() => bpy.ops.text.run_script()),
  preferences: attempt(() => { C.preferences.view.ui_scale = 2; }),
};
"#;
        let blend = write_blend(
            &mut s,
            &dir,
            "confined.blend",
            &[
                ("Probes", probes, false),
                (
                    "ProbesMarked",
                    r#"
const attempt = (f) => { try { f(); return 'allowed'; } catch (e) { return e.message; } };
const fs_err = attempt(() => fs.read('/etc/hostname'));
const python_err = attempt(() => bpy.ops.text.run_script());
const prefs_err = attempt(() => { C.preferences.view.ui_scale = 2; });
const problems = [fs_err, python_err, prefs_err].filter((e) => !(e.includes('no root') || e.includes('runs Python') || e.includes('read-only')));
if (problems.length > 0) { throw new Error('confinement: ' + JSON.stringify([fs_err, python_err, prefs_err])); }
C.scene['confined'] = true;
return 'ok';
"#,
                    true,
                ),
            ],
        );

        s.ok("session.reset", json!({}));
        s.open(&blend, None).expect("the file opens");
        let out = s.ok("script.run", json!({"text": "Probes"}));
        let probes = &out["result"];
        assert!(probes["fs"].as_str().unwrap().contains("no root"), "{out}");
        assert!(
            probes["python"].as_str().unwrap().contains("runs Python"),
            "{out}"
        );
        assert!(
            probes["preferences"]
                .as_str()
                .unwrap()
                .contains("read-only"),
            "{out}"
        );

        // The same probes from session.open: none may succeed, or the block throws.
        let out = s
            .open(&blend, Some(true))
            .expect("the registered probes run confined");
        assert_eq!(out["scripts_ran"], json!(["ProbesMarked"]), "{out}");
        let confined = s.ok(
            "script.run",
            json!({"code": "return C.scene['confined'] === true;"}),
        );
        assert_eq!(confined["result"], json!(true), "{confined}");

        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Every script.run cap applies to a text block: the timeout, max_objects, max_array_length
/// and config.script_max_source_bytes, and session.open's default run keeps
/// config.default_timeout_ms too.
#[test]
fn runtime_caps_apply_to_text_blocks() {
    shared_engine(|eng| {
        let dir = temp_dir("caps");
        let mut s = Session::new(eng);
        let blend = write_blend(
            &mut s,
            &dir,
            "caps.blend",
            &[
                ("Loop", "while (true) {}", true),
                (
                    "Objects",
                    "const keep = []; for (let i = 0; i < 100000; i++) keep.push([i, i]); return keep.length;",
                    false,
                ),
                ("Array", "return new Float64Array(16000000).length;", false),
                (
                    "Huge",
                    &format!("return {}.length;", json!("x".repeat(400))),
                    false,
                ),
            ],
        );
        s.ok("session.reset", json!({}));
        s.open(&blend, None).expect("the file opens");

        let err = s.fail("script.run", json!({"text": "Loop", "timeout_ms": 200}));
        assert_eq!(err.code, ErrorCode::Timeout, "{err:?}");
        assert!(err.message.contains("Loop"), "{err:?}");

        let err = s.fail(
            "script.run",
            json!({"text": "Objects", "max_objects": 1000}),
        );
        assert_eq!(err.code, ErrorCode::ScriptError, "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["kind"],
            json!("ObjectLimitExceeded"),
            "{err:?}"
        );
        // The stop names the setting, once (psychoscript's limit errors), in the message.
        assert!(err.message.contains("raise max_objects"), "{err:?}");
        assert!(
            err.to_body()
                .fix_hint
                .unwrap_or_default()
                .contains("bulk.mesh_upload"),
            "{err:?}"
        );

        let err = s.fail("script.run", json!({"text": "Array"}));
        assert_eq!(err.code, ErrorCode::ScriptError, "{err:?}");

        // The program's size is measured before it runs, the text block named in details.
        s.cfg.script_max_source_bytes = 200;
        let err = s.fail("script.run", json!({"text": "Huge"}));
        assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
        assert!(err.message.contains("script_max_source_bytes"), "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["script_max_source_bytes"],
            json!(200),
            "{err:?}"
        );
        s.cfg.script_max_source_bytes = BaConfig::default().script_max_source_bytes;

        // A file's own run keeps the default budget: the config's timeout stops it.
        s.cfg.default_timeout_ms = 150;
        let err = s.open(&blend, Some(true)).expect_err("the loop times out");
        assert_eq!(err.code, ErrorCode::Timeout, "{err:?}");
        assert!(err.message.contains("Loop"), "{err:?}");
        s.cfg.default_timeout_ms = BaConfig::default().default_timeout_ms;

        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A session.open {run_scripts: true} inside a running program is refused cleanly instead of
/// replacing the program's VM state, and the open file is untouched.
#[test]
fn nested_open_run_scripts_is_refused() {
    shared_engine(|eng| {
        let dir = temp_dir("nested");
        let mut s = Session::new(eng);
        let other = write_blend(
            &mut s,
            &dir,
            "other.blend",
            &[("Other", "return 'other';", true)],
        );
        let mine = write_blend(
            &mut s,
            &dir,
            "mine.blend",
            &[("Mine", "return 'mine';", false)],
        );
        s.ok("session.reset", json!({}));
        s.open(&mine, None).expect("the file opens");

        let code = format!(
            "try {{ await ba.session.open({{path: {}, run_scripts: true}}); return ['opened']; }} catch (e) {{ return [e.code, e.message, e.fix_hint, (await ba.session.info({{}})).filepath]; }}",
            json!(other.to_string_lossy()),
        );
        let out = s.ok("script.run", json!({"code": code}));
        let result = out["result"].as_array().expect("result array");
        assert_eq!(result[0], json!("INVALID_STATE"), "{out}");
        assert!(
            result[1].as_str().unwrap().contains("already running"),
            "{out}"
        );
        assert!(
            result[2].as_str().unwrap().contains("its own request"),
            "{out}"
        );
        assert_eq!(result[3], json!(mine.to_string_lossy()), "{out}");

        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A registered Python text block fails with a clear error naming it; unregistered Python is
/// ignored, and run_scripts: false opens either file without running anything.
#[test]
fn python_text_blocks_never_run() {
    shared_engine(|eng| {
        let dir = temp_dir("python");
        let mut s = Session::new(eng);
        let file = write_blend(
            &mut s,
            &dir,
            "python.blend",
            &[
                (
                    "py_registered",
                    "import bpy
bpy.ops.mesh.primitive_cube_add()
",
                    true,
                ),
                (
                    "py_ignored",
                    "import bpy
bpy.ops.mesh.primitive_cube_add()
",
                    false,
                ),
            ],
        );

        s.ok("session.reset", json!({}));
        let out = s
            .open(&file, Some(false))
            .expect("unrun scripts cannot fail");
        assert!(out.get("scripts_ran").is_none(), "{out}");
        assert!(scene_objects(&mut s).is_empty(), "no Python ran");

        let err = s
            .open(&file, Some(true))
            .expect_err("Python is not Psychoscript");
        assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
        assert!(
            err.message.contains("py_registered"),
            "the error names the text block: {err:?}"
        );
        assert!(
            !err.message.contains("py_ignored"),
            "the unmarked block is not run: {err:?}"
        );
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["text"], json!("py_registered"), "{err:?}");
        assert_eq!(details["scripts_ran"], json!([]), "{err:?}");
        assert!(scene_objects(&mut s).is_empty(), "no Python ran");

        let _ = std::fs::remove_dir_all(&dir);
    });
}
