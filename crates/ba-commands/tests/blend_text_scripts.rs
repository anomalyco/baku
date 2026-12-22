//! .blend text blocks: a file's Psychoscript in Text datablocks (bpy.data.texts) runs through
//! the confined VM, by name (script.run {text}) or on open (session.open {run_scripts: true});
//! Python blocks never do. GPU-free, on the shared engine (crate::support::shared_engine).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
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
                ("Array", "return new Float64Array(70000000).length;", false),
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

/// The closed profile of a program a .blend carries, on both routes: script.run {text} and
/// session.open {run_scripts}. Configuration, session lifecycle, assets, render, RNA file
/// functions, native file-IO operators and file-lifecycle WM operators are all refused. A host
/// boundary refusal names PERMISSION_DENIED; a command root the profile does not publish is
/// absent, so the program cannot reach it at all.
#[test]
fn file_script_capability_matrix_is_refused_on_both_routes() {
    shared_engine(|eng| {
        let dir = temp_dir("capability_matrix");
        let marker = dir.join("must_not_exist");
        let marker = marker.to_string_lossy().into_owned();
        let probes = format!(
            r#"
const attempt = async (f) => {{
  try {{ await f(); return ['ALLOWED', '']; }}
  catch (e) {{ return ['refused', String((e && e.message) || e)]; }}
}};
const m = {marker:?};
const out = {{}};
out['ba.config.set'] = await attempt(() => ba.config.set({{}}));
out['ba.session.save'] = await attempt(() => ba.session.save({{}}));
out['ba.session.reset'] = await attempt(() => ba.session.reset({{}}));
out['ba.session.open'] = await attempt(() => ba.session.open({{path: m + '.blend'}}));
out['ba.asset.export'] = await attempt(() => ba.asset.export({{}}));
out['ba.render.frame'] = await attempt(() => ba.render.frame({{}}));
out['D.images.load'] = await attempt(() => D.images.load(m + '.png'));
out['D.libraries.load'] = await attempt(() => D.libraries.load(m + '.blend'));
out['bpy.ops.uv.export_layout'] = await attempt(() => bpy.ops.uv.export_layout({{filepath: m + '.svg'}}));
out['bpy.ops.export_scene.gltf'] = await attempt(() => bpy.ops.export_scene.gltf({{filepath: m + '.glb'}}));
out['bpy.ops.export_scene.fbx'] = await attempt(() => bpy.ops.export_scene.fbx({{filepath: m + '.fbx'}}));
out['bpy.ops.poselib.copy_as_asset'] = await attempt(() => bpy.ops.poselib.copy_as_asset({{}}));
out['bpy.ops.wm.read_userpref'] = await attempt(() => bpy.ops.wm.read_userpref({{}}));
out['bpy.ops.wm.read_homefile'] = await attempt(() => bpy.ops.wm.read_homefile({{}}));
out['bpy.ops.wm.open_mainfile'] = await attempt(() => bpy.ops.wm.open_mainfile({{filepath: m + '.blend'}}));
C.scene['m3_matrix'] = JSON.stringify(out);
return out;
"#,
            marker = marker
        );
        let mut s = Session::new(eng);
        let blend = write_blend(
            &mut s,
            &dir,
            "matrix.blend",
            &[("Matrix", probes.as_str(), true)],
        );

        let denied = |rows: &Value, name: &str| {
            let row = rows
                .get(name)
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{name} missing: {rows}"));
            assert_eq!(row[0], json!("refused"), "{name} was not refused: {row:?}");
            row[1].as_str().unwrap_or("").to_string()
        };
        let boundary_denied = |rows: &Value, name: &str| {
            let message = denied(rows, name);
            assert!(
                message.contains("PERMISSION_DENIED"),
                "{name} must name PERMISSION_DENIED at the host boundary: {message}"
            );
            message
        };
        let check = |rows: &Value| {
            // Command roots outside the profile are not published at all: the call is a clean
            // TypeError, not an accidental success, and no host authority was reached.
            for name in [
                "ba.config.set",
                "ba.session.save",
                "ba.session.reset",
                "ba.session.open",
                "ba.asset.export",
                "ba.render.frame",
            ] {
                let message = denied(rows, name);
                assert!(
                    message.contains("Cannot read properties of undefined")
                        || message.contains("is not a function")
                        || message.contains("PERMISSION_DENIED"),
                    "{name} must be absent from the closed profile: {message}"
                );
            }
            for name in [
                "D.images.load",
                "D.libraries.load",
                "bpy.ops.uv.export_layout",
                "bpy.ops.export_scene.gltf",
                "bpy.ops.export_scene.fbx",
                "bpy.ops.wm.read_userpref",
                "bpy.ops.wm.read_homefile",
                "bpy.ops.wm.open_mainfile",
            ] {
                boundary_denied(rows, name);
            }
            // A native bl_ops operator with a file side effect: its poll refuses it in this
            // empty scene, so it never runs. (The host boundary refuses the RNA-routed file ops
            // above; this one is unreachable here either way.)
            let message = denied(rows, "bpy.ops.poselib.copy_as_asset");
            assert!(!message.is_empty(), "poselib.copy_as_asset: {message}");
        };

        // Route 1: a named Text data-block run with the caller's script.run.
        s.ok("session.open", json!({"path": blend}));
        let out = s.ok("script.run", json!({"text": "Matrix"}));
        check(&out["result"]);
        // Route 2: the file's registered block, on session.open run_scripts.
        let out = s
            .open(&blend, Some(true))
            .expect("the matrix block only catches refusals");
        assert_eq!(out["scripts_ran"], json!(["Matrix"]), "{out}");
        let stored = s.ok(
            "script.run",
            json!({"code": "return C.scene['m3_matrix'];"}),
        );
        let rows: Value = serde_json::from_str(
            stored["result"]
                .as_str()
                .unwrap_or_else(|| panic!("stored matrix: {stored}")),
        )
        .expect("the matrix is JSON");
        check(&rows);

        // Nothing escaped: no sidecar was written and the session still has the same file.
        for suffix in [".png", ".blend", ".svg", ".glb", ".fbx"] {
            assert!(
                !std::path::Path::new(&format!("{marker}{suffix}")).exists(),
                "a refused file capability wrote {marker}{suffix}"
            );
        }
        let info = s.ok("session.info", json!({}));
        assert_eq!(info["filepath"], json!(blend.to_string_lossy()), "{info}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Two registered blocks, the first editing the opened file and the second failing: the whole
/// session.open is one transaction and rolls back to the prior file, objects and dirty flag. The
/// clean prior stays clean; the dirty prior stays dirty; a successful open reports the live
/// post-script object count.
#[test]
fn session_open_run_scripts_rolls_back_every_block() {
    shared_engine(|eng| {
        let dir = temp_dir("transactional_open");
        let mut s = Session::new(eng);

        // A file with Block A (creates FromA) and Block B (throws).
        let failing = write_blend(
            &mut s,
            &dir,
            "two_blocks.blend",
            &[
                (
                    "A",
                    "C.scene.collection.objects.link(D.objects.new('FromA', null)); return 'a';",
                    true,
                ),
                ("B", "throw new Error('block B boom');", true),
            ],
        );
        // A file whose registered block adds one object: session.open must report the live count.
        let adding = write_blend(
            &mut s,
            &dir,
            "adding.blend",
            &[(
                "AddOne",
                "C.scene.collection.objects.link(D.objects.new('FromScript', null)); return 'added';",
                true,
            )],
        );

        // --- clean prior ---
        s.ok("session.reset", json!({}));
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('PriorKeep', null)); return 1;"}),
        );
        let clean = dir.join("clean_prior.blend");
        s.ok("session.save", json!({"path": clean}));
        s.ok("session.open", json!({"path": clean.clone()}));
        let info = s.ok("session.info", json!({}));
        assert_eq!(
            info["dirty"],
            json!(false),
            "the clean prior must start clean"
        );
        let err = s
            .open(&failing, Some(true))
            .expect_err("Block B must fail the open");
        assert_eq!(err.code, ErrorCode::ScriptError, "{err:?}");
        assert!(err.message.contains("block B boom"), "{err:?}");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["rolled_back"], json!(true), "{details}");
        assert_eq!(details["scripts_ran"], json!(["A"]), "{details}");
        assert_eq!(details["scene"]["objects"], json!(1), "{details}");
        assert_eq!(
            details["scene"]["filepath"],
            json!(clean.to_string_lossy()),
            "{details}"
        );
        assert_eq!(scene_objects(&mut s), vec!["PriorKeep".to_string()]);
        let info = s.ok("session.info", json!({}));
        assert_eq!(
            info["filepath"],
            json!(clean.to_string_lossy()),
            "the prior file must be open again: {info}"
        );
        assert_eq!(
            details["scene"]["dirty"],
            json!(false),
            "clean-prior rollback must keep dirty=false in error details: {details}"
        );
        assert_eq!(
            info["dirty"],
            json!(false),
            "clean-prior rollback must restore dirty=false on the session: {info}"
        );
        s.ok("session.open", json!({"path": clean.clone()}));
        let reopened = s.ok("session.info", json!({}));
        assert_eq!(
            reopened["dirty"],
            json!(false),
            "the restored file is the saved-clean prior: {reopened}"
        );

        // --- dirty prior ---
        s.ok("session.reset", json!({}));
        s.ok(
            "script.run",
            json!({"code": "const ob = D.objects.new('PriorDirty', null); C.scene.collection.objects.link(ob); ob.location = [1, 2, 3]; return 1;"}),
        );
        let info = s.ok("session.info", json!({}));
        assert_eq!(
            info["dirty"],
            json!(true),
            "the dirty prior must start dirty"
        );
        let err = s
            .open(&failing, Some(true))
            .expect_err("Block B must fail the open too");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["rolled_back"], json!(true), "{details}");
        assert_eq!(details["scene"]["dirty"], json!(true), "{details}");
        assert_eq!(scene_objects(&mut s), vec!["PriorDirty".to_string()]);
        let info = s.ok("session.info", json!({}));
        assert_eq!(
            info["dirty"],
            json!(true),
            "a dirty prior stays dirty: {info}"
        );
        assert_eq!(
            info["filepath"],
            json!(""),
            "the unsaved prior has no path: {info}"
        );
        let location = s.ok(
            "script.run",
            json!({"code": "return D.objects.get('PriorDirty').location.toArray();"}),
        );
        let restored: Vec<f64> = location["result"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(
            restored,
            vec![1.0, 2.0, 3.0],
            "the prior edits are restored: {location}"
        );

        // --- successful open: live post-script state, not what the open returned ---
        let before = s.ok(
            "session.open",
            json!({"path": adding.clone(), "run_scripts": true}),
        );
        // The file itself is empty and its block adds one object.
        assert_eq!(before["scripts_ran"], json!(["AddOne"]), "{before}");
        assert_eq!(before["object_count"], json!(1), "{before}");
        assert_eq!(before["dirty"], json!(true), "{before}");
        assert_eq!(
            before["filepath"],
            json!(adding.to_string_lossy()),
            "{before}"
        );
        assert_eq!(scene_objects(&mut s), vec!["FromScript".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A compute-only loop in a file-carried block is stopped by the file-script step ceiling (even
/// with the wall clock out of reach), and the engine is healthy afterwards.
#[test]
fn file_carried_compute_loop_stops_at_the_step_ceiling() {
    shared_engine(|eng| {
        let dir = temp_dir("step_ceiling");
        let mut s = Session::new(eng);
        let blend = write_blend(
            &mut s,
            &dir,
            "steps.blend",
            &[(
                "Forever",
                "let n = 0;
while (true) { n += 1; }
return n;",
                true,
            )],
        );
        s.ok("session.open", json!({"path": blend}));
        let started = std::time::Instant::now();
        let err = s.fail(
            "script.run",
            json!({"text": "Forever", "timeout_ms": 600000}),
        );
        assert_eq!(err.code, ErrorCode::ScriptError, "{err:?}");
        assert!(
            err.message.contains("step") || err.message.contains("steps"),
            "the step ceiling must be named: {err:?}"
        );
        assert_eq!(
            err.details.as_ref().and_then(|d| d.get("kind")),
            Some(&json!("StepExceeded")),
            "{err:?}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(120),
            "the step ceiling must terminate the loop, not hang: {:?}",
            started.elapsed()
        );
        // Healthy: the same session still runs programs and opens files.
        let out = s.ok("script.run", json!({"code": "return 6 * 7;"}));
        assert_eq!(out["result"], json!(42), "{out}");
        s.ok("session.reset", json!({}));
        s.ok("session.open", json!({"path": blend}));
        assert_eq!(scene_objects(&mut s).len(), 0, "the file has no objects");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
