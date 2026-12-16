//! Independent regression suite for the RE-REVIEW-ASTRA remediations (round 2).
//!
//! One test per review item (M1-M8, S1-S3). Every test builds its own scene through script.run's
//! bpy binding, uses a fresh session state and a per-process temporary directory, and asserts
//! observable command/scene results only. Stock Blender is used for one optional fixture (an
//! IDP_IDPARRAY, which only Python assigns); when it is absent the test falls back to patching a
//! string ID property, so the suite stays self-contained.
//!
//! Cross-platform: std only (no libc, no /proc, no Unix-only imports); paths are built with
//! PathBuf, and the FBX host-path check names every platform's absolute prefix.

use ba_commands::{HandlerRegistry, SessionState, checkpoint};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
    tag: String,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, tag: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(format!("teartest-astra-r2-{tag}")),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
            tag: tag.to_string(),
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
            .unwrap_or_else(|e| panic!("[{}] {cmd} {params} failed: {e:?}", self.tag))
    }

    fn fail(&mut self, cmd: &str, params: Value) -> CommandError {
        self.call(cmd, params.clone())
            .expect_err(&format!("[{}] {cmd} {params} should fail", self.tag))
    }

    /// The program's result, from the reply or its spill file.
    fn run(&mut self, code: &str) -> Value {
        self.run_with(json!({"code": code}))
    }

    fn run_with(&mut self, params: Value) -> Value {
        let out = self
            .call("script.run", params.clone())
            .unwrap_or_else(|e| panic!("[{}] script.run failed: {e:?}", self.tag));
        match out.get("result_file").and_then(Value::as_str) {
            Some(path) => serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap(),
            None => out["result"].clone(),
        }
    }
}

/// A fresh empty scene with a known size and frame rate.
fn reset(s: &mut Session<'_>) {
    s.ok(
        "session.reset",
        json!({"width": 64, "height": 48, "fps": 24, "samples": 1}),
    );
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba_astra_r2_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn reset_clear(s: &mut Session<'_>) {
    s.ok(
        "session.reset",
        json!({"width": 64, "height": 48, "fps": 24, "samples": 1, "clear_snapshots": true}),
    );
}

fn save_blend(s: &mut Session<'_>, path: &Path) -> PathBuf {
    s.ok("session.save", json!({"path": path.to_string_lossy()}));
    path.to_path_buf()
}

/// A .blend holding text blocks (name, source, use_module), built through RNA, then saved.
fn write_blend(
    s: &mut Session<'_>,
    dir: &Path,
    name: &str,
    blocks: &[(&str, &str, bool)],
) -> PathBuf {
    reset(s);
    let mut program = String::new();
    for (block, source, registered) in blocks {
        program.push_str(&format!(
            "{{ const t = D.texts.new({});\nt.from_string({});\nt.use_module = {registered};\nt.use_fake_user = true; }}\n",
            json!(block),
            json!(source),
        ));
    }
    program.push_str("return D.texts.length;");
    let made = s.run(&program);
    assert_eq!(made, json!(blocks.len()), "text blocks made: {made}");
    save_blend(s, &dir.join(name))
}

fn no_such_blend(dir: &Path) -> PathBuf {
    dir.join("does-not-exist.blend")
}

// --------------------------------------------------------------------------- //
// M1: recovery operators refused; selection override restores by session UID
// --------------------------------------------------------------------------- //

#[test]
fn m1_recovery_operators_are_refused_and_reported() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m1-recover");

        // The lib names both recovery readers in its file-lifecycle capability list; the operator
        // policy is built from the same predicate.
        let refused: Value = serde_json::from_str(&eng.op_refused_json().unwrap()).unwrap();
        let lifecycle = refused["file_lifecycle"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for op in ["wm.recover_last_session", "wm.recover_auto_save"] {
            assert!(
                lifecycle.iter().any(|item| item.as_str() == Some(op)),
                "{op} must be listed in file_lifecycle: {refused}"
            );
        }

        // schema.describe either exposes the capability (file_lifecycle) or says it cannot run
        // headless. It must not claim the operator is runnable.
        for op in ["wm.recover_last_session", "wm.recover_auto_save"] {
            let described = s.ok("schema.describe", json!({"id": op, "kind": "operator"}));
            let text = serde_json::to_string(&described).unwrap();
            if text.contains("file_lifecycle") {
                assert!(
                    text.contains(op),
                    "schema.describe({op}) names the file_lifecycle operators: {described}"
                );
            } else {
                // The capability list is the structured source; the poll is the per-session
                // answer. A lifecycle operator must not report that it can run.
                assert!(
                    !eng.op_poll(op).unwrap_or(true),
                    "schema.describe({op}) claims it can run and the poll does not refuse it: {described}"
                );
            }
        }

        // A caller's own program gets the structured refusal, not a file replacement.
        for op in ["wm.recover_last_session", "wm.recover_auto_save"] {
            let outcome = s.run(&format!(
                "try {{ await bpy.ops.{op}(); return 'ran'; }} catch (e) {{ return e.message; }}"
            ));
            let message = outcome.as_str().unwrap_or_default();
            assert!(
                message.contains("session.open")
                    || message.contains("lifecycle")
                    || message.contains("poll() is false"),
                "{op} must be refused, not run: {outcome}"
            );
        }

        // A Text block a .blend carries is refused before any poll or execution.
        let dir = temp_dir("m1-blocks");
        let blocks = vec![
            (
                "RecoverLast",
                "await bpy.ops.wm.recover_last_session();\nreturn 'ran';",
                false,
            ),
            (
                "RecoverAuto",
                "await bpy.ops.wm.recover_auto_save();\nreturn 'ran';",
                false,
            ),
        ];
        let blend = write_blend(&mut s, &dir, "recover.blend", &blocks);
        reset(&mut s);
        s.ok("session.open", json!({"path": blend.to_string_lossy()}));
        for name in ["RecoverLast", "RecoverAuto"] {
            let error = s.fail("script.run", json!({"text": name}));
            let message = format!("{:?}", error);
            assert!(
                message.contains("recover") || message.contains("replaces the open session"),
                "{name}: refusal must name the recovery: {message}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn m1_selection_override_restores_the_captured_selection() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m1-selection");
        reset(&mut s);
        s.run(
            r#"
const tri = (name) => {
  const me = D.meshes.new(name + "Mesh");
  me.from_pydata([[-1,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  return ob;
};
const a = tri("KeepA");
const b = tri("KeepB");
const victim = tri("DeleteMe");
for (const ob of [a, b]) ob.select_set(true);
victim.select_set(false);
C.view_layer.objects.active = b;
return [a.name, b.name, victim.name];
"#,
        );

        // The override selects DeleteMe for this call only. object.delete is a native operator:
        // the host restores the captured selection by session UID after it ran.
        let outcome = s.run(
            r#"
const status = await bpy.ops.object.delete({use_global: false}, {selected_objects: ["DeleteMe"], active_object: "DeleteMe"});
const names = [...C.scene.objects].map((o) => o.name);
const selected = [...C.scene.objects].filter((o) => o.select_get()).map((o) => o.name);
const active = C.view_layer.objects.active ? C.view_layer.objects.active.name : null;
return {status: status, names: names, selected: selected, active: active};
"#,
        );
        let selected = outcome["selected"].clone();
        assert_eq!(
            selected,
            json!(["KeepA", "KeepB"]),
            "the override must not replace the session's selection: {outcome}"
        );
        assert_eq!(outcome["active"], json!("KeepB"), "{outcome}");
        assert!(
            !outcome["names"]
                .as_array()
                .unwrap()
                .iter()
                .any(|name| name == "DeleteMe"),
            "the operator acted on the override's object only: {outcome}"
        );

        // An operator that creates an object: the new object was not in the captured selection,
        // so it is left unselected, and the captured objects keep their state.
        let created = s.run(
            r#"
const status = await bpy.ops.object.duplicate({}, {selected_objects: ["KeepA"], active_object: "KeepA"});
const selected = [...C.scene.objects].filter((o) => o.select_get()).map((o) => o.name);
const active = C.view_layer.objects.active ? C.view_layer.objects.active.name : null;
return {status: status, names: [...C.scene.objects].map((o) => o.name), selected: selected, active: active};
"#,
        );
        assert_eq!(
            created["selected"],
            json!(["KeepA", "KeepB"]),
            "a created object must not become part of the restored selection: {created}"
        );
        assert_eq!(created["active"], json!("KeepB"), "{created}");
    });
}

// --------------------------------------------------------------------------- //
// M2a: Freestyle trust is per generation; native budget and status contracts
// --------------------------------------------------------------------------- //

#[test]
fn m2a_freestyle_trust_is_per_generation_and_non_leaking() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m2a-trust");
        let dir = temp_dir("m2a-trust");
        let plain = write_blend(&mut s, &dir, "plain.blend", &[]);
        let throwing = write_blend(
            &mut s,
            &dir,
            "throwing.blend",
            &[("Boom", "throw new Error('boom');", true)],
        );

        // Fresh session: caller work, trusted.
        reset(&mut s);
        assert!(
            s.state.freestyle_scripts_trusted,
            "fresh session is trusted"
        );
        assert!(
            eng.freestyle_get_allow_scripts(),
            "engine bit follows state"
        );

        // A plain open replaces the caller's scene with the file's: untrusted.
        s.ok("session.open", json!({"path": plain.to_string_lossy()}));
        assert!(
            !s.state.freestyle_scripts_trusted,
            "plain open is untrusted"
        );
        assert!(
            !eng.freestyle_get_allow_scripts(),
            "the engine's bit must follow the plain open"
        );

        // A failed run_scripts open must not grant the old file anything, and must not leave the
        // bit set after the failure.
        let missing = no_such_blend(&dir);
        let error = s.fail(
            "session.open",
            json!({"path": missing.to_string_lossy(), "run_scripts": true}),
        );
        assert!(
            !s.state.freestyle_scripts_trusted,
            "a failed open must not flip trust to true: {error:?}"
        );
        assert!(
            !eng.freestyle_get_allow_scripts(),
            "a failed open must not flip the engine bit: {error:?}"
        );

        // The open really succeeded, the block failed, and the rollback restored the prior scene's
        // permission (untrusted), not an unconditional grant.
        let error = s.fail(
            "session.open",
            json!({"path": throwing.to_string_lossy(), "run_scripts": true}),
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], json!(true), "{error:?}");
        assert_eq!(
            details["scene"]["freestyle_scripts_trusted"],
            json!(false),
            "the rolled-back scene's trust must be reported: {error:?}"
        );
        assert!(
            !s.state.freestyle_scripts_trusted,
            "a failed script must restore the prior scene's untrusted bit: {error:?}"
        );
        assert!(
            !eng.freestyle_get_allow_scripts(),
            "the engine bit must be restored with the scene: {error:?}"
        );

        // snapshot.save on an untrusted scene; reset (trusted); snapshot.restore puts it back.
        s.ok("session.open", json!({"path": plain.to_string_lossy()}));
        s.ok("snapshot.save", json!({"name": "untrusted"}));
        reset(&mut s);
        assert!(s.state.freestyle_scripts_trusted);
        s.ok("snapshot.restore", json!({"name": "untrusted"}));
        assert!(
            !s.state.freestyle_scripts_trusted,
            "snapshot.restore must restore the scene's untrusted bit"
        );
        assert!(
            !eng.freestyle_get_allow_scripts(),
            "snapshot.restore must set the engine bit from the snapshot"
        );

        // checkpoint.save / checkpoint.restore carries the bit too.
        reset_clear(&mut s);
        s.ok("session.open", json!({"path": plain.to_string_lossy()}));
        let ckpt = dir.join("checkpoint");
        std::fs::create_dir_all(&ckpt).unwrap();
        let meta = checkpoint::save(&ckpt, eng, &mut s.state).expect("checkpoint save");
        assert_eq!(meta["freestyle_scripts_trusted"], json!(false), "{meta}");
        reset_clear(&mut s);
        assert!(s.state.freestyle_scripts_trusted);
        checkpoint::restore(&ckpt, &meta, eng, &mut s.state).expect("checkpoint restore");
        assert!(
            !s.state.freestyle_scripts_trusted,
            "checkpoint.restore must resume untrusted"
        );
        assert!(
            !eng.freestyle_get_allow_scripts(),
            "checkpoint.restore must set the engine bit"
        );

        // Older records that do not carry the bit resume untrusted, never granted.
        let mut old = meta.clone();
        old.as_object_mut()
            .unwrap()
            .remove("freestyle_scripts_trusted");
        reset_clear(&mut s);
        checkpoint::restore(&ckpt, &old, eng, &mut s.state).expect("old checkpoint restore");
        assert!(
            !s.state.freestyle_scripts_trusted,
            "a checkpoint without the trust field must resume untrusted"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn m2a_freestyle_budget_survives_reset_and_status_is_an_error() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m2a-budget");
        reset(&mut s);
        s.run(
            r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 2;
sc.cycles.use_denoising = false;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4.5, -4.5, 3.0];
const d = Vector([0, 0, 0]).sub(cam.location);
const back = d.mul(-1 / d.length);
const right = Vector([0, 0, 1]).cross(back).normalized();
const up = back.cross(right);
cam.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
sc.camera = cam;
await bpy.ops.mesh.primitive_monkey_add();
sc.render.use_freestyle = true;
C.view_layer.use_freestyle = true;
C.view_layer.freestyle_settings.mode = 'SCRIPT';
return true;
"#,
        );
        // One module exhausts the 2M per-module vertex budget while calling
        // Operators.reset(true) between rounds. A native refusal is a negative status the shim
        // turns into a thrown Error carrying the native diagnostic, never an integer the module
        // could ignore; and reset(true) must not replenish the budget (otherwise no round is
        // refused and the marker says caught=0).
        s.run(
            r#"
const fs = C.view_layer.freestyle_settings;
while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
const source = [
  "import { Operators, TrueUP1D } from 'freestyle';",
  "let caught = 0;",
  "let native = 0;",
  "for (let round = 0; round < 24; round++) {",
  "  Operators.select(TrueUP1D());",
  "  Operators.create(TrueUP1D(), [(stroke) => {",
  "    try {",
  "      const rc = stroke.resample(100000);",
  "      if (typeof rc === 'number' && rc < 0) throw new Error('RETURNED_NEGATIVE: ' + rc);",
  "    } catch (e) {",
  "      const message = String(e.message);",
  "      if (message.indexOf('RETURNED_NEGATIVE') >= 0) throw e;",
  "      if (message.indexOf('budget') < 0) throw e;",
  "      caught++;",
  "      if (message.indexOf('native status') >= 0) native++;",
  "      throw new Error('BUDGET caught=' + caught + ' native=' + native);",
  "    }",
  "  }]);",
  "  Operators.reset(true);",
  "}",
  "throw new Error('BUDGET caught=' + caught + ' native=' + native);",
].join('\n');
const txt = D.texts.new('BudgetStyle.js');
txt.from_string(source);
const m = fs.modules.new();
m.script = txt;
m.use = true;
return true;
"#,
        );
        let dir = temp_dir("m2a-budget");
        let out = dir.join("budget.png");
        let error = s
            .call(
                "render.frame",
                json!({"frame": 1, "path": out.to_string_lossy()}),
            )
            .expect_err("the budget style module must fail the render");
        let message = format!("{error:?}");
        assert!(
            message.contains("budget exceeded") && message.contains("native status -"),
            "the budget must be refused as a native budget error, not escaped by reset: {message}"
        );
        assert!(
            !message.contains("caught=0") && !message.contains("RETURNED_NEGATIVE"),
            "Operators.reset() must not replenish the module's vertex budget: {message}"
        );
        assert!(
            !message.contains("native=0") && !message.contains("RETURNED_NEGATIVE"),
            "a negative native status must be a thrown Error carrying the diagnostic, not a number: {message}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// M2b/M8: cycles.use_shading_nodes is strict about the active light
// --------------------------------------------------------------------------- //

#[test]
fn m2b_cycles_use_shading_nodes_needs_an_active_light() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m2b-shading");
        reset(&mut s);
        let fail_message = s.run(
            r#"
const me = D.meshes.new('M');
me.from_pydata([[-1,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('Mesh', me);
C.scene.collection.objects.link(ob);
C.view_layer.objects.active = ob;
ob.select_set(true);
const mat = D.materials.new('Mat');
mat.use_nodes = false;
me.materials.append(mat);
C.scene.world = D.worlds.new('World');
try { await bpy.ops.cycles.use_shading_nodes(); return 'ran'; }
catch (e) { return e.message; }
"#,
        );
        let message = fail_message
            .as_str()
            .unwrap_or_else(|| panic!("no message: {fail_message}"));
        assert!(
            message.contains("poll") || message.contains("no light"),
            "a mesh/material/world context must fail cleanly on the light poll: {message}"
        );

        // With a valid light context, an undeclared keyword is refused by name (the poll is
        // checked first, so the light has to be present for this branch).
        let kwargs = s.run(
            r#"
const light = D.lights.new('Key', 'POINT');
const ob = D.objects.new('KeyLight', light);
C.scene.collection.objects.link(ob);
C.view_layer.objects.active = ob;
ob.select_set(true);
try { await bpy.ops.cycles.use_shading_nodes({use_nodes: true}); return 'ran'; }
catch (e) { return String(e.message); }
"#,
        );
        let kwargs = kwargs.as_str().unwrap_or_default();
        assert!(
            kwargs.contains("not supported") || kwargs.contains("unexpected keyword"),
            "an undeclared keyword must be refused: {kwargs}"
        );

        // Only with an active light object does it succeed, and it touches that light.
        let success = s.run(
            r#"
const status = await bpy.ops.cycles.use_shading_nodes();
return {status: status, nodes: D.lights['Key'].use_nodes};
"#,
        );
        assert_eq!(success["nodes"], json!(true), "{success}");
        assert!(
            success["status"]
                .as_array()
                .is_some_and(|list| list.iter().any(|s| s == "FINISHED")),
            "{success}"
        );
    });
}

// --------------------------------------------------------------------------- //
// M3: session.open rollback keeps unsaved pixels; text-block deny policy
// --------------------------------------------------------------------------- //

#[test]
fn m3_open_rollback_restores_unsaved_image_pixels() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m3-pixels");
        let dir = temp_dir("m3-pixels");
        let throwing = write_blend(
            &mut s,
            &dir,
            "throws.blend",
            &[("Boom", "throw new Error('open rollback');", true)],
        );

        // The prior scene: an object to recognise it by and a painted, unsaved generated image.
        reset(&mut s);
        s.run(
            r#"
const me = D.meshes.new('Prior');
me.from_pydata([[-1,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('PriorObject', me);
C.scene.collection.objects.link(ob);
const g = D.images.new('Painted', 4, 4);
g.pixels.foreach_set(new Float32Array(64).map((_, i) => ((i * 37) % 256) / 255));
return null;
"#,
        );
        let probe = "const g = D.images['Painted']; return {pixels: Array.from(g.pixels), dirty: g.is_dirty, source: g.source, objects: [...C.scene.objects].map((o) => o.name)};";
        let before = s.run(probe);
        assert_eq!(before["dirty"], json!(true), "{before}");

        let error = s.fail(
            "session.open",
            json!({"path": throwing.to_string_lossy(), "run_scripts": true}),
        );
        let details = error.details.clone().unwrap_or_default();
        assert_eq!(details["rolled_back"], json!(true), "{error:?}");
        assert!(
            details.get("pixels_not_restored").is_none(),
            "the painted buffer must be restored, not named lost: {error:?}"
        );
        let after = s.run(probe);
        assert_eq!(
            after, before,
            "the rolled-back prior scene and the exact unsaved pixels must both be restored"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn m3_text_block_authority_is_closed() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m3-deny");
        let dir = temp_dir("m3-deny");
        // A module the caller's own program may import (config.script_module_paths), which a
        // text block must NOT inherit.
        let modules = dir.join("modules");
        std::fs::create_dir_all(&modules).unwrap();
        std::fs::write(modules.join("helper.js"), "export const answer = 42;\n").unwrap();
        s.cfg.script_module_paths = vec![modules.clone()];

        let blocks = vec![
            (
                "FitImage",
                "await ba.camera.fit({reference: 'file.png'});\nreturn 'ran';",
                false,
            ),
            (
                "Render",
                "await bpy.ops.render.render();\nreturn 'ran';",
                false,
            ),
            ("Bake", "await bpy.ops.object.bake();\nreturn 'ran';", false),
            (
                "Recover",
                "await bpy.ops.wm.recover_last_session();\nreturn 'ran';",
                false,
            ),
            (
                "AppSet",
                "__rna.appset('tempdir', JSON.stringify('/tmp/other'));\nreturn 'ran';",
                false,
            ),
            (
                "Module",
                "import { answer } from './helper.js';\nreturn answer;",
                false,
            ),
            (
                "RenderCommand",
                "await ba.render.frame({frame: 1, path: 'x.png'});\nreturn 'ran';",
                false,
            ),
            (
                "SnapshotCommand",
                "await ba.snapshot.save({name: 'from-file'});\nreturn 'ran';",
                false,
            ),
        ];
        let blend = write_blend(&mut s, &dir, "deny.blend", &blocks);
        reset(&mut s);
        s.ok("session.open", json!({"path": blend.to_string_lossy()}));

        for name in [
            "FitImage",
            "Render",
            "Bake",
            "Recover",
            "AppSet",
            "Module",
            "RenderCommand",
            "SnapshotCommand",
        ] {
            let error = s.fail("script.run", json!({"text": name}));
            let message = format!("{:?}", error);
            if name == "Module" {
                // Module roots are not a capability of a file-carried program: the import is
                // refused before any file is read, whatever config.script_module_paths says.
                assert!(
                    message.contains("no module paths"),
                    "Module: a text block must not inherit config.script_module_paths: {message}"
                );
                assert_eq!(error.code, ErrorCode::ValidationError, "{message}");
            } else {
                assert_eq!(
                    error.code,
                    ErrorCode::ScriptError,
                    "{name}: a closed-profile refusal is a script error: {message}"
                );
                assert!(
                    message.contains("closed profile")
                        || message.contains("may not")
                        || message.contains("no capability")
                        || message.contains("outside the closed")
                        || (name != "FitImage"
                            && name != "Bake"
                            && name != "Recover"
                            && name != "AppSet"
                            && message.contains("undefined")),
                    "{name}: the command must be outside the file program's authority: {message}"
                );
            }
        }

        // The same helper import works for the caller's own program: the module roots are the
        // caller's capability, and only the file-carried programs lose them.
        let caller = s.run("import { answer } from './helper.js';\nreturn answer;");
        assert_eq!(caller, json!(42), "the caller's own module import works");

        s.cfg.script_module_paths.clear();
        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// M4: poselib clipboard is one private session file
// --------------------------------------------------------------------------- //

#[test]
fn m4_poselib_clipboard_reuses_one_private_file() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m4-poselib");
        reset(&mut s);
        let tempdir = s.run("return String(bpy.app.tempdir);");
        let tempdir = PathBuf::from(tempdir.as_str().expect("bpy.app.tempdir string"));
        let before = list_poselib_copies(&tempdir);

        let out = s.run(
            r#"
const arm = D.armatures.new('anim_armature');
const ob = D.objects.new('anim_object', arm);
C.scene.collection.objects.link(ob);
C.view_layer.objects.active = ob;
ob.select_set(true);
await bpy.ops.object.mode_set({mode: 'EDIT'});
for (const name of ['bone', 'bone_2']) {
  const bone = arm.edit_bones.new(name);
  bone.head = [1.0, 0.0, 0.0];
}
await bpy.ops.object.mode_set({mode: 'POSE'});
ob.pose.bones.get('bone').select = true;
ob.pose.bones.get('bone').location = [1.0, 1.0, 2.0];
const action = D.actions.new('Original');
ob.animation_data_create().action = action;
const paths = [];
for (let i = 0; i < 3; i++) {
  const status = await bpy.ops.poselib.copy_as_asset();
  if (!status || status[0] !== 'FINISHED') throw new Error('copy_as_asset did not finish');
  const clip = String(C.window_manager.clipboard);
  if (!clip.startsWith('ASSET-BLEND=')) throw new Error('clipboard did not name an asset: ' + clip);
  paths.push(clip.slice('ASSET-BLEND='.length));
}
return paths;
"#,
        );
        let paths: Vec<String> = out
            .as_array()
            .unwrap_or_else(|| panic!("no clipboard paths: {out}"))
            .iter()
            .filter_map(|p| p.as_str().map(str::to_string))
            .collect();
        assert_eq!(paths.len(), 3, "{out}");
        assert!(
            paths.windows(2).all(|pair| pair[0] == pair[1]),
            "every copy overwrites the one private clipboard file: {paths:?}"
        );
        assert_eq!(
            PathBuf::from(&paths[0])
                .file_name()
                .map(|n| n.to_string_lossy().into_owned()),
            Some("poselib_copy_session.blend".to_string()),
            "the clipboard name is fixed: {paths:?}"
        );
        let expected = tempdir.join("poselib_copy_session.blend");
        assert!(expected.is_file(), "{} must exist", expected.display());

        let after = list_poselib_copies(&tempdir);
        let fresh: Vec<&PathBuf> = after.iter().filter(|p| !before.contains(p)).collect();
        assert!(
            fresh.iter().all(|p| {
                p.file_name().and_then(|n| n.to_str()) == Some("poselib_copy_session.blend")
            }),
            "three copies must not leak per-copy poselib_copy_*.blend files: {fresh:?}"
        );
        assert_eq!(
            after
                .iter()
                .filter(|p| p.file_name().and_then(|n| n.to_str())
                    == Some("poselib_copy_session.blend"))
                .count(),
            1,
            "exactly one session clipboard file remains: {after:?}"
        );
    });
}

fn list_poselib_copies(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("poselib_copy_") && name.ends_with(".blend") {
                out.push(entry.path());
            }
        }
    }
    out.sort();
    out
}

// --------------------------------------------------------------------------- //
// M5: a failed non-PNG Freestyle render leaves an existing file untouched
// --------------------------------------------------------------------------- //

#[test]
fn m5_failed_exr_render_preserves_the_existing_file() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m5-exr");
        reset(&mut s);
        let dir = temp_dir("m5-exr");
        s.run(
            r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 1;
sc.cycles.use_denoising = false;
sc.render.resolution_x = 32;
sc.render.resolution_y = 24;
sc.render.resolution_percentage = 100;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4.5, -4.5, 3.0];
const d = Vector([0, 0, 0]).sub(cam.location);
const back = d.mul(-1 / d.length);
const right = Vector([0, 0, 1]).cross(back).normalized();
const up = back.cross(right);
cam.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
sc.camera = cam;
await bpy.ops.mesh.primitive_monkey_add();
sc.render.use_freestyle = true;
C.view_layer.use_freestyle = true;
const fs = C.view_layer.freestyle_settings;
fs.mode = 'SCRIPT';
while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
const txt = D.texts.new('BadStyle.js');
txt.from_string("throw new Error('deliberate style failure');");
const m = fs.modules.new();
m.script = txt;
m.use = true;
return true;
"#,
        );

        let sentinel = b"PRE-EXISTING EXR SENTINEL BYTES\n".repeat(8);
        for name in ["out.exr", "out.jpg"] {
            let out = dir.join(name);
            std::fs::write(&out, &sentinel).unwrap();
            let error = s
                .call(
                    "render.frame",
                    json!({"frame": 1, "path": out.to_string_lossy()}),
                )
                .expect_err("a throwing style module must fail the render");
            let message = format!("{error:?}");
            assert!(
                message.contains("style") || message.contains("deliberate style failure"),
                "{name}: the render must fail on the style module: {message}"
            );
            assert_eq!(
                std::fs::read(&out).unwrap(),
                sentinel,
                "{name}: a failed render must not touch the existing file"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}
// --------------------------------------------------------------------------- //
// glTF helpers: a GLB's JSON and binary chunk, and float accessors
// --------------------------------------------------------------------------- //

struct Glb {
    doc: Value,
    bin: Vec<u8>,
}

fn load_glb(path: &Path) -> Glb {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&bytes[0..4], b"glTF", "{}: GLB magic", path.display());
    let mut doc = None;
    let mut bin = Vec::new();
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = &bytes[offset + 4..offset + 8];
        let data = &bytes[offset + 8..offset + 8 + len];
        if kind == b"JSON" {
            doc = Some(
                serde_json::from_slice(data)
                    .unwrap_or_else(|e| panic!("{}: JSON chunk: {e}", path.display())),
            );
        } else if kind == b"BIN\0" {
            bin = data.to_vec();
        }
        offset += 8 + len;
    }
    Glb {
        doc: doc.unwrap_or_else(|| panic!("{}: no JSON chunk", path.display())),
        bin,
    }
}

/// A float accessor's values (SCALAR..MAT4), element-major.
fn accessor(glb: &Glb, index: u64) -> Vec<f64> {
    let accessor = &glb.doc["accessors"][index as usize];
    let view = &glb.doc["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let count = accessor["count"].as_u64().unwrap() as usize;
    let components = match accessor["type"].as_str().unwrap() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        other => panic!("unsupported accessor type {other}"),
    };
    let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count * components);
    for i in 0..count * components {
        let at = offset + i * 4;
        out.push(f32::from_le_bytes(glb.bin[at..at + 4].try_into().unwrap()) as f64);
    }
    out
}

/// An unsigned-integer accessor (JOINTS_0), SCALAR or VEC4.
fn accessor_u16(glb: &Glb, index: u64) -> Vec<u16> {
    let accessor = &glb.doc["accessors"][index as usize];
    let view = &glb.doc["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let count = accessor["count"].as_u64().unwrap() as usize;
    let components = if accessor["type"].as_str() == Some("VEC4") {
        4
    } else {
        1
    };
    let width = match accessor["componentType"].as_u64().unwrap() {
        5121 => 1usize,
        5123 => 2,
        other => panic!("unsupported joint componentType {other}"),
    };
    let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count * components);
    for i in 0..count * components {
        let at = offset + i * width;
        out.push(if width == 1 {
            u16::from(glb.bin[at])
        } else {
            u16::from_le_bytes(glb.bin[at..at + 2].try_into().unwrap())
        });
    }
    out
}

/// Parent node indices, from every node's children list.
fn node_parents(doc: &Value) -> Vec<Option<usize>> {
    let nodes = doc["nodes"].as_array().expect("nodes");
    let mut parents = vec![None; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        if let Some(children) = node["children"].as_array() {
            for child in children {
                parents[child.as_u64().unwrap() as usize] = Some(index);
            }
        }
    }
    parents
}

fn node_local(node: &Value) -> [f64; 16] {
    let translation = [0usize, 1, 2].map(|i| node["translation"][i].as_f64().unwrap_or(0.0));
    let x = node["rotation"][0].as_f64().unwrap_or(0.0);
    let y = node["rotation"][1].as_f64().unwrap_or(0.0);
    let z = node["rotation"][2].as_f64().unwrap_or(0.0);
    let w = node["rotation"][3].as_f64().unwrap_or(1.0);
    let scale = [0usize, 1, 2].map(|i| node["scale"][i].as_f64().unwrap_or(1.0));
    let r = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        0.0,
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
        0.0,
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let mut out = [0.0f64; 16];
    for column in 0..3 {
        for row in 0..3 {
            out[column * 4 + row] = r[column * 4 + row] * scale[column];
        }
    }
    out[12] = translation[0];
    out[13] = translation[1];
    out[14] = translation[2];
    out[15] = 1.0;
    out
}

/// Every node's world matrix, parents before children.
fn node_globals(doc: &Value, parents: &[Option<usize>]) -> Vec<[f64; 16]> {
    let nodes = doc["nodes"].as_array().expect("nodes");
    let mut out = vec![[0.0f64; 16]; nodes.len()];
    let mut stack: Vec<usize> = (0..nodes.len()).filter(|i| parents[*i].is_none()).collect();
    while let Some(index) = stack.pop() {
        let local = node_local(&nodes[index]);
        out[index] = match parents[index] {
            Some(parent) => mat4_mul(out[parent], local),
            None => local,
        };
        if let Some(list) = nodes[index]["children"].as_array() {
            for child in list {
                stack.push(child.as_u64().unwrap() as usize);
            }
        }
    }
    out
}

fn mat4_mul(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for column in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[column * 4 + k];
            }
            out[column * 4 + row] = sum;
        }
    }
    out
}

fn mat4_point(matrix: &[f64; 16], point: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for row in 0..4 {
        out[row] = (0..4).map(|k| matrix[k * 4 + row] * point[k]).sum();
    }
    out
}

fn node_index(doc: &Value, name: &str) -> usize {
    doc["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .position(|node| node["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("no node named {name}: {}", doc["nodes"]))
}

fn export_gltf(s: &mut Session<'_>, path: &Path, options: Value) -> Value {
    let mut options = options;
    options["filepath"] = json!(path.to_string_lossy());
    let outcome = s.run(&format!(
        "try {{ const st = await bpy.ops.export_scene.gltf({}); return {{status: st}}; }}
catch (e) {{ return {{error: String(e.message)}}; }}",
        serde_json::to_string(&options).unwrap()
    ));
    if let Some(error) = outcome["error"].as_str() {
        panic!("glTF export {}: {error}", path.display());
    }
    assert!(
        outcome["status"]
            .as_array()
            .is_some_and(|list| list.iter().any(|s| s == "FINISHED")),
        "{}: export did not finish: {outcome}",
        path.display()
    );
    assert!(path.is_file(), "{} was not written", path.display());
    load_glb(path).doc
}

// --------------------------------------------------------------------------- //
// M6: export_yup:false keeps positions, morphs, IBMs and animation Z-up
// --------------------------------------------------------------------------- //

#[test]
fn m6_gltf_export_yup_false_is_consistently_z_up() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m6-zup");
        reset(&mut s);
        let dir = temp_dir("m6-zup");
        s.run(
            r#"
const arm = D.armatures.new('ZArm');
const rig = D.objects.new('ZRig', arm);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode: 'EDIT'});
const lower = arm.edit_bones.new('Lower');
lower.head = [0, 0, 0];
lower.tail = [0, 0, 1];
const upper = arm.edit_bones.new('Upper');
upper.head = [0, 0, 1];
upper.tail = [0, 0, 2];
upper.parent = lower;
await bpy.ops.object.mode_set({mode: 'OBJECT'});
rig.location = [1, -2, 0];
const me = D.meshes.new('ZSheet');
me.from_pydata([[-1,0,0],[1,0,0],[1,0,2],[-1,0,2]], [], [[0,1,2,3]]);
const ob = D.objects.new('ZSheet', me);
C.scene.collection.objects.link(ob);
ob.parent = rig;
ob.location = [0, 0.5, 0];
ob.vertex_groups.new({name: 'Lower'});
ob.vertex_groups.new({name: 'Upper'});
bulk.vertex_groups({object: 'ZSheet', groups: [
  {name: 'Lower', weights: new Float32Array([1, 1, 0, 0])},
  {name: 'Upper', weights: new Float32Array([0, 0, 1, 1])},
]});
ob.modifiers.new('Armature', 'ARMATURE').object = rig;
const basis = ob.shape_key_add({name: 'Basis', from_mix: false});
const key = ob.shape_key_add({name: 'ZUp', from_mix: false});
key.relative_key = basis;
const coords = new Float32Array(4 * 3);
for (let i = 0; i < 4; i++) coords[i * 3 + 2] = 0.25;
key.data.foreach_set('co', coords);
C.scene.frame_start = 1;
C.scene.frame_end = 3;
rig.location = [1, -2, 0]; rig.keyframe_insert('location', {frame: 1});
rig.location = [1, -2, 2]; rig.keyframe_insert('location', {frame: 3});
C.scene.frame_set(1);
return true;
"#,
        );
        let out = dir.join("zup.glb");
        // The static geometry, morphs and skin are checked first: no action is swapped for a
        // non-animated export, so these sites are independent of the animation path below.
        let doc = export_gltf(
            &mut s,
            &out,
            json!({"export_format": "GLB", "export_apply": false, "export_yup": false,
                   "export_animations": false, "export_skins": true, "export_morph": true}),
        );

        // Positions: the mesh's own Z is still Z, its Y stays 0 (a Y-up mesh under Z-up nodes
        // would put the 2-metre extent on Y and zero Z).
        let mesh = &doc["meshes"][0];
        let primitive = &mesh["primitives"][0];
        let positions = accessor(
            &load_glb(&out),
            primitive["attributes"]["POSITION"].as_u64().unwrap(),
        );
        // The skinned mesh is written in armature space: y is the rig's constant -1.5 and z
        // spans the sheet. A Y-up mesh would put that 2-metre extent on Y and hold Z constant.
        let mut min_z = f64::MAX;
        let mut max_z = f64::MIN;
        let mut min_y = f64::MAX;
        let mut max_y = f64::MIN;
        for chunk in positions.chunks(3) {
            min_z = min_z.min(chunk[2]);
            max_z = max_z.max(chunk[2]);
            min_y = min_y.min(chunk[1]);
            max_y = max_y.max(chunk[1]);
        }
        assert!(
            (max_z - min_z - 2.0).abs() < 1e-4,
            "positions lost the Z extent: z {min_z}..{max_z}"
        );
        assert!(
            (max_y - min_y) < 1e-6,
            "positions were converted to Y-up: y {min_y}..{max_y}"
        );

        // Morph deltas: another (x,y,z) -> (x,z,-y) site.
        let target = &primitive["targets"][0]["POSITION"];
        let morph = accessor(&load_glb(&out), target.as_u64().unwrap());
        let mut has_quarter_z = false;
        let mut morph_y: f64 = 0.0;
        for chunk in morph.chunks(3) {
            if (chunk[2] - 0.25).abs() < 1e-3 {
                has_quarter_z = true;
            }
            morph_y = morph_y.max(chunk[1].abs());
        }
        assert!(
            has_quarter_z,
            "the morph's Z displacement was converted: {morph:?}"
        );
        assert!(
            morph_y < 1e-6,
            "the morph's Y displacement was converted: morph_y={morph_y}"
        );

        // Skin: the mesh positions above are in armature space (the exporter parents the skinned
        // mesh with no transform). Applying the joints' world transforms and the inverse bind
        // matrices back must reproduce those Z-up positions. A mesh converted on one axis with
        // IBMs or joints converted on another is inconsistent, and this skinning round trip sees
        // it even though the joints themselves use the bone-local Y-along-bone convention.
        let glb = load_glb(&out);
        let skin = &doc["skins"][0];
        let joints = skin["joints"].as_array().unwrap();
        let ibm = accessor(&glb, skin["inverseBindMatrices"].as_u64().unwrap());
        let primitive = &doc["meshes"][0]["primitives"][0];
        let joint_indices =
            accessor_u16(&glb, primitive["attributes"]["JOINTS_0"].as_u64().unwrap());
        let weights = accessor(&glb, primitive["attributes"]["WEIGHTS_0"].as_u64().unwrap());
        let parents = node_parents(&doc);
        let global = node_globals(&doc, &parents);
        let mut skinned: Vec<[f64; 3]> = Vec::new();
        for (vertex, position) in positions.chunks(3).enumerate() {
            let mut out = [0.0f64; 3];
            for influence in 0..4 {
                let weight = weights[vertex * 4 + influence];
                if weight == 0.0 {
                    continue;
                }
                let joint = joint_indices[vertex * 4 + influence] as usize;
                let world = global[joints[joint].as_u64().unwrap() as usize];
                let inverse: [f64; 16] = ibm[joint * 16..joint * 16 + 16].try_into().unwrap();
                let matrix = mat4_mul(world, inverse);
                let point = mat4_point(&matrix, [position[0], position[1], position[2], 1.0]);
                for axis in 0..3 {
                    out[axis] += weight * point[axis];
                }
            }
            skinned.push(out);
        }
        let mut skin_min_z = f64::MAX;
        let mut skin_max_z = f64::MIN;
        for point in &skinned {
            assert!(
                (point[1] + 1.5).abs() < 1e-4,
                "skinning is not Z-up: y is {} (mesh y is -1.5): {point:?}",
                point[1]
            );
            skin_min_z = skin_min_z.min(point[2]);
            skin_max_z = skin_max_z.max(point[2]);
        }
        assert!(
            (skin_min_z - 0.0).abs() < 1e-4 && (skin_max_z - 2.0).abs() < 1e-4,
            "skinning lost the mesh's Z extent: z range {skin_min_z}..{skin_max_z}"
        );

        // Animation: the rig moves along +Z from (1,-2,0) to (1,-2,2). A Y-up conversion would
        // have put the motion on Y and the -2 on Z.
        let anim_out = dir.join("zup_anim.glb");
        let anim_doc = export_gltf(
            &mut s,
            &anim_out,
            json!({"export_format": "GLB", "export_apply": false, "export_yup": false,
                   "export_animations": true, "export_skins": true, "export_morph": true}),
        );
        let anim_glb = load_glb(&anim_out);
        let anim = &anim_doc["animations"][0];
        let rig = node_index(&anim_doc, "ZRig");
        let channel = anim["channels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| {
                c["target"]["node"].as_u64() == Some(rig as u64)
                    && c["target"]["path"].as_str() == Some("translation")
            })
            .unwrap_or_else(|| panic!("no rig translation channel: {anim}"));
        let sampler = &anim["samplers"][channel["sampler"].as_u64().unwrap() as usize];
        let values = accessor(&anim_glb, sampler["output"].as_u64().unwrap());
        let mut saw_end = false;
        for chunk in values.chunks(3) {
            assert!(
                (chunk[1] + 2.0).abs() < 1e-3,
                "animation Y was converted: {chunk:?}"
            );
            if (chunk[2] - 2.0).abs() < 1e-3 {
                saw_end = true;
            }
        }
        assert!(saw_end, "animation did not reach z=2: {values:?}");

        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// M6: two unmuted NLA tracks both export and the source flags survive
// --------------------------------------------------------------------------- //

#[test]
fn m6_gltf_nla_exports_both_tracks_and_keeps_their_flags() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m6-nla");
        reset(&mut s);
        let dir = temp_dir("m6-nla");
        s.run(
            r#"
const me = D.meshes.new('NlaMesh');
me.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('Nla', me);
C.scene.collection.objects.link(ob);
const ad = ob.animation_data_create();
const first = D.actions.new('FirstAction');
ad.action = first;
ob.location = [0, 0, 0]; ob.keyframe_insert('location', {frame: 1});
ob.location = [2, 0, 0]; ob.keyframe_insert('location', {frame: 3});
const second = D.actions.new('SecondAction');
ad.action = second;
ob.location = [0, 0, 0]; ob.keyframe_insert('location', {frame: 1});
ob.location = [0, 3, 0]; ob.keyframe_insert('location', {frame: 3});
ad.action = null;
const a = ad.nla_tracks.new(); a.name = 'TrackA';
a.strips.new('A', 1, first);
const b = ad.nla_tracks.new(); b.name = 'TrackB';
b.strips.new('B', 1, second);
a.mute = false; a.is_solo = false;
b.mute = false; b.is_solo = false;
return ad.nla_tracks.length;
"#,
        );
        let out = dir.join("nla.glb");
        let doc = export_gltf(
            &mut s,
            &out,
            json!({"export_format": "GLB", "export_apply": false, "export_animations": true,
                   "export_animation_mode": "NLA_TRACKS"}),
        );
        let animations = doc["animations"].as_array().cloned().unwrap_or_default();
        let names: Vec<String> = animations
            .iter()
            .filter_map(|a| a["name"].as_str().map(str::to_string))
            .collect();
        assert!(
            names.contains(&"TrackA".to_string()) && names.contains(&"TrackB".to_string()),
            "both NLA tracks must be exported, not just the first: {names:?}"
        );

        // Sampling one track must not leave the others muted or soloed in the live scene.
        let flags = s.run(
            "const ad = D.objects['Nla'].animation_data; return ad.nla_tracks.map((t) => ({name: t.name, mute: t.mute, solo: t.is_solo}));",
        );
        let flags = flags.as_array().cloned().unwrap_or_default();
        assert_eq!(flags.len(), 2, "{flags:?}");
        for track in &flags {
            assert_eq!(
                track["mute"],
                json!(false),
                "track flags changed: {flags:?}"
            );
            assert_eq!(
                track["solo"],
                json!(false),
                "track flags changed: {flags:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// M6: embedded images stay packed; the unavailable modes are refused by name
// --------------------------------------------------------------------------- //

#[test]
fn m6_gltf_embedded_image_is_packed_and_modes_are_rejected() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m6-embed");
        reset(&mut s);
        let dir = temp_dir("m6-embed");
        s.run(
            r#"
const img = D.images.new('Embedded', 2, 2);
img.pixels.foreach_set(new Float32Array(16).map((_, i) => (i + 1) / 16));
const me = D.meshes.new('TexMesh');
me.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('Tex', me);
C.scene.collection.objects.link(ob);
const mat = D.materials.new('TexMat');
mat.use_nodes = true;
const nt = mat.node_tree;
const bsdf = [...nt.nodes].find((n) => n.type === 'BSDF_PRINCIPLED');
const tex = nt.nodes.new('ShaderNodeTexImage');
tex.image = img;
nt.links.new(bsdf.inputs['Base Color'], tex.outputs['Color']);
me.materials.append(mat);
return true;
"#,
        );
        let out = dir.join("embed.glb");
        export_gltf(
            &mut s,
            &out,
            json!({"export_format": "GLB", "export_apply": false, "export_animations": false}),
        );

        // Import with import_pack_images:false. Embedded bytes have no external file to point at,
        // so the image must still be packed and its pixels readable.
        reset(&mut s);
        let loaded = s.ok(
            "asset.import",
            json!({"path": out.to_string_lossy(), "import_pack_images": false}),
        );
        assert_eq!(loaded["loaded_count"], json!(1), "{loaded}");
        let state = s.run(
            r#"
const images = [...D.images].map((im) => ({
  name: im.name,
  packed: im.packed_file !== null,
  pixels: im.pixels.length,
  size: [im.size[0], im.size[1]],
}));
return images;
"#,
        );
        let images = state.as_array().cloned().unwrap_or_default();
        assert_eq!(images.len(), 1, "one embedded image imported: {state}");
        assert_eq!(
            images[0]["packed"],
            json!(true),
            "an embedded image must be packed even with import_pack_images:false: {state}"
        );
        assert!(
            images[0]["pixels"].as_u64().is_some_and(|n| n >= 16),
            "the imported image must have readable pixels: {state}"
        );

        // GLTF_EMBEDDED is unavailable: refused, and nothing is written under the .gltf name.
        let embedded = dir.join("embedded.gltf");
        let message = s.run(&format!(
            "try {{ await bpy.ops.export_scene.gltf({{filepath: {:?}, export_format: 'GLTF_EMBEDDED'}}); return 'wrote'; }}
catch (e) {{ return String(e.message); }}",
            embedded.to_string_lossy()
        ));
        let message = message.as_str().unwrap_or_default();
        assert!(
            message.contains("GLTF_EMBEDDED") && message.contains("not supported"),
            "GLTF_EMBEDDED must be refused explicitly: {message}"
        );
        assert!(!embedded.exists(), "no binary GLB may be written as .gltf");

        // A stock keyword the native writer does not implement is refused by name.
        let unsupported = s.run(&format!(
            "try {{ await bpy.ops.export_scene.gltf({{filepath: {:?}, export_format: 'GLB', export_use_gltfpack: true}}); return 'wrote'; }}
catch (e) {{ return String(e.message); }}",
            dir.join("unsupported.glb").to_string_lossy()
        ));
        let unsupported = unsupported.as_str().unwrap_or_default();
        assert!(
            unsupported.contains("export_use_gltfpack") && unsupported.contains("not supported"),
            "an unsupported stock keyword must be refused by name: {unsupported}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// M6: FBX adaptive sampling of a cubic smoothstep, and portable texture paths
// --------------------------------------------------------------------------- //

fn load_ufbx(path: &Path) -> ufbx::SceneRoot {
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes {
            right: ufbx::CoordinateAxis::PositiveX,
            up: ufbx::CoordinateAxis::PositiveZ,
            front: ufbx::CoordinateAxis::NegativeY,
        },
        target_camera_axes: ufbx::CoordinateAxes {
            right: ufbx::CoordinateAxis::PositiveX,
            up: ufbx::CoordinateAxis::PositiveY,
            front: ufbx::CoordinateAxis::PositiveZ,
        },
        target_light_axes: ufbx::CoordinateAxes {
            right: ufbx::CoordinateAxis::PositiveX,
            up: ufbx::CoordinateAxis::PositiveY,
            front: ufbx::CoordinateAxis::PositiveZ,
        },
        ..ufbx::LoadOpts::default()
    };
    ufbx::load_file(&path.to_string_lossy(), opts)
        .unwrap_or_else(|e| panic!("ufbx load {}: {}", path.display(), e.description))
}

fn smoothstep(t: f64) -> f64 {
    3.0 * t * t - 2.0 * t * t * t
}

#[test]
fn m6_fbx_samples_the_quarter_points_of_a_smoothstep() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m6-fbx-ease");
        reset(&mut s);
        let dir = temp_dir("m6-fbx-ease");
        let probe = s.run(
            r#"
const me = D.meshes.new('SmoothMesh');
me.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('Smooth', me);
C.scene.collection.objects.link(ob);
ob.location = [0, 0, 0]; ob.keyframe_insert('location', {frame: 1});
ob.location = [1, 0, 0]; ob.keyframe_insert('location', {frame: 25});
let fc = null;
for (const layer of ob.animation_data.action.layers) {
  for (const strip of layer.strips) {
    for (const bag of strip.channelbags) {
      for (const curve of bag.fcurves) {
        if (curve.data_path === 'location' && curve.array_index === 0) fc = curve;
      }
    }
  }
}
if (fc === null) throw new Error('no location[0] fcurve');
const keys = fc.keyframe_points;
keys[0].interpolation = 'BEZIER';
keys[0].handle_right_type = 'FREE';
keys[0].handle_right = [9, 0];
keys[0].handle_left_type = 'FREE';
keys[0].handle_left = [-7, 0];
keys[1].interpolation = 'BEZIER';
keys[1].handle_left_type = 'FREE';
keys[1].handle_left = [17, 1];
keys[1].handle_right_type = 'FREE';
keys[1].handle_right = [33, 1];
fc.update();
C.scene.frame_start = 1;
C.scene.frame_end = 25;
C.scene.frame_set(7);
const quarter = ob.location[0];
C.scene.frame_set(19);
const three_quarters = ob.location[0];
C.scene.frame_set(1);
return {quarter: quarter, three_quarters: three_quarters};
"#,
        );
        let quarter = probe["quarter"].as_f64().unwrap();
        let three_quarters = probe["three_quarters"].as_f64().unwrap();
        assert!(
            (quarter - smoothstep(0.25)).abs() < 1e-4
                && (three_quarters - smoothstep(0.75)).abs() < 1e-4,
            "the setup curve is not the 3t^2-2t^3 smoothstep: {probe}"
        );

        let fbx = dir.join("smooth.fbx");
        s.ok(
            "asset.export",
            json!({"path": fbx.to_string_lossy(), "format": "FBX",
                   "frame_start": 1, "frame_end": 25, "apply_modifiers": false}),
        );

        let loaded = load_ufbx(&fbx);
        let stack = loaded
            .anim_stacks
            .first()
            .unwrap_or_else(|| panic!("{}: no animation stack", fbx.display()));
        let mut interior_keys = 0usize;
        for layer in stack.anim.layers.iter() {
            for anim_value in layer.anim_values.iter() {
                if let Some(curve) = anim_value.curves[0].as_ref() {
                    interior_keys = interior_keys.max(curve.keyframes.len());
                }
            }
        }
        assert!(
            interior_keys > 3,
            "the export kept only {interior_keys} keys: the quarter points were not sampled"
        );

        for (frame, expected) in [(7i64, smoothstep(0.25)), (19, smoothstep(0.75))] {
            let time = (frame - 1) as f64 / 24.0;
            let evaluated =
                ufbx::evaluate_scene(&loaded, &stack.anim, time, ufbx::EvaluateOpts::default())
                    .unwrap_or_else(|e| panic!("evaluate {frame}: {}", e.description));
            let node = evaluated
                .nodes
                .iter()
                .find(|n| n.element.name.as_ref() == "Smooth")
                .unwrap_or_else(|| panic!("no Smooth node at {frame}"));
            let value = node.node_to_world.m03 * loaded.settings.unit_meters;
            assert!(
                (value - expected).abs() <= 1e-3,
                "frame {frame}: the decoded FBX is {value}, smoothstep wants {expected} \
                 (a midpoint-only probe leaves 0.25 here)"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}

fn looks_like_host_path(text: &str) -> bool {
    text.starts_with('/')
        || text.starts_with('\\')
        || text.contains("/tmp/")
        || text.contains("/home/")
        || text.contains("/Users/")
        || text.contains("\\\\")
        || (text.len() >= 3
            && text.as_bytes()[1] == b':'
            && matches!(text.as_bytes()[2], b'\\' | b'/'))
}

#[test]
fn m6_fbx_texture_paths_are_portable() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m6-fbx-tex");
        reset(&mut s);
        let root = temp_dir("m6-fbx-tex");
        let src = root.join("source-images");
        let out_dir = root.join("export");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        let png = src.join("outside.png");
        std::fs::write(
            &png,
            [
                137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
                0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 218, 99,
                252, 207, 192, 80, 15, 0, 4, 133, 1, 128, 132, 169, 140, 33, 0, 0, 0, 0, 73, 69,
                78, 68, 174, 66, 96, 130,
            ],
        )
        .unwrap();
        s.run(&format!(
            r#"
const img = D.images.load({});
const me = D.meshes.new('TexMesh');
me.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
const uv = me.uv_layers.new({{name: 'UVMap'}});
const coords = new Float32Array(me.loops.length * 2);
for (let i = 0; i < me.loops.length; i++) {{ coords[i * 2] = (i % 2); coords[i * 2 + 1] = (i % 2); }}
uv.data.foreach_set('uv', coords);
const ob = D.objects.new('Tex', me);
C.scene.collection.objects.link(ob);
const mat = D.materials.new('TexMat');
mat.use_nodes = true;
const nt = mat.node_tree;
const bsdf = [...nt.nodes].find((n) => n.type === 'BSDF_PRINCIPLED');
const tex = nt.nodes.new('ShaderNodeTexImage');
tex.image = img;
nt.links.new(bsdf.inputs['Base Color'], tex.outputs['Color']);
me.materials.append(mat);
return true;
"#,
            json!(png.to_string_lossy())
        ));
        let fbx = out_dir.join("portable.fbx");
        s.ok(
            "asset.export",
            json!({"path": fbx.to_string_lossy(), "format": "FBX", "apply_modifiers": false}),
        );
        let loaded = load_ufbx(&fbx);
        assert!(
            !loaded.textures.is_empty(),
            "the exported FBX has no texture: {}",
            fbx.display()
        );
        // ufbx resolves its convenience strings against the load directory, so the stored bytes
        // are what decides portability: every filename that ends in .png in the file must be a
        // bare or textures/-relative name, never a host path.
        let raw = std::fs::read(&fbx).unwrap();
        let names = png_filename_strings(&raw);
        assert!(
            !names.is_empty(),
            "the FBX stores no .png filename: {}",
            fbx.display()
        );
        for name in &names {
            assert!(
                !looks_like_host_path(name),
                "a Texture/Video filename kept a host absolute path: {name:?} (export {})",
                fbx.display()
            );
            assert!(
                name.contains("outside.png"),
                "the portable filename names the texture: {name:?}"
            );
        }
        let source = src.to_string_lossy().into_owned();
        let text = String::from_utf8_lossy(&raw);
        assert!(
            !text.contains(&source),
            "the source directory leaked into the FBX: {source}"
        );
        assert!(
            !png_filename_strings(&raw)
                .iter()
                .any(|name| name.contains("/tmp/")
                    || name.contains("/home/")
                    || name.contains("/Users/")),
            "a host prefix leaked into a texture record: {names:?}"
        );
        // The referenced sidecar really exists beside the FBX.
        let sidecar = out_dir.join("textures").join("outside.png");
        assert!(
            sidecar.is_file(),
            "the referenced sidecar {} must be published",
            sidecar.display()
        );
        let _ = std::fs::remove_dir_all(&root);
    });
}

/// Every printable byte run that ends in ".png", as stored in the file (deduplicated).
fn png_filename_strings(bytes: &[u8]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let needle = b".png";
    let mut at = 0usize;
    while at + needle.len() <= bytes.len() {
        if &bytes[at..at + needle.len()] == needle {
            let start = (0..at)
                .rev()
                .take_while(|&index| (0x20..0x7f).contains(&bytes[index]))
                .last()
                .unwrap_or(at);
            let end = at + needle.len();
            let name = String::from_utf8_lossy(&bytes[start..end]).into_owned();
            if !out.contains(&name) {
                out.push(name);
            }
            at = end;
        } else {
            at += 1;
        }
    }
    out
}

// --------------------------------------------------------------------------- //
// M8: invalid-UTF-8 strings (including an IDP_IDPARRAY), INT32_MIN, schemas
// --------------------------------------------------------------------------- //

fn stock_blender() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BA_STOCK_BLENDER") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let path = home.join("opt/blender/blender");
        if path.is_file() {
            return Some(path);
        }
    }
    for name in ["blender", "blender.exe"] {
        if Command::new(name)
            .arg("--version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false)
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Replace every `marker` byte run with an equal-length invalid UTF-8 run.
fn corrupt_marker(bytes: &mut [u8], marker: &[u8], replacement: &[u8]) -> usize {
    assert_eq!(marker.len(), replacement.len());
    let mut count = 0;
    let mut at = 0;
    while at + marker.len() <= bytes.len() {
        if &bytes[at..at + marker.len()] == marker {
            bytes[at..at + marker.len()].copy_from_slice(replacement);
            count += 1;
            at += marker.len();
        } else {
            at += 1;
        }
    }
    count
}

#[test]
fn m8_invalid_utf8_repaired_including_an_idparray() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m8-utf8");
        let dir = temp_dir("m8-utf8");
        let marker = "BakuUtf8Marker0123456789ABCD";
        let replacement: &[u8] = b"Baku\xff\xfe\xfd\xfcMarker0123456789ABCD";
        assert_eq!(marker.len(), replacement.len());

        let (fixture, idparray) = if let Some(stock) = stock_blender() {
            // Only Python assigns an IDP_IDPARRAY (a list of dicts); stock Blender writes one so
            // the validator's IDP_IDPARRAY branch is exercised, not just a plain string property.
            let path = dir.join("idparray.blend");
            let py = format!(
                "import bpy\n\
                 bpy.ops.wm.read_factory_settings(use_empty=True)\n\
                 me = bpy.data.meshes.new('IdpMe')\n\
                 me.from_pydata([(0,0,0),(1,0,0),(0,1,0)], [], [(0,1,2)])\n\
                 ob = bpy.data.objects.new('IdpHost', me)\n\
                 bpy.context.scene.collection.objects.link(ob)\n\
                 ob['arr'] = [{{'tag': {}, 'n': 1}}]\n\
                 bpy.context.preferences.filepaths.use_file_compression = False\n\
                 bpy.ops.wm.save_as_mainfile(filepath={}, compress=False)\n",
                serde_json::to_string(marker).unwrap(),
                serde_json::to_string(&path.to_string_lossy()).unwrap()
            );
            let mut command = Command::new(&stock);
            for key in [
                "LD_LIBRARY_PATH",
                "DYLD_LIBRARY_PATH",
                "DYLD_FALLBACK_LIBRARY_PATH",
                "DYLD_INSERT_LIBRARIES",
                "BAKU_LIB_DIR",
                "BLENDER_SYSTEM_RESOURCES",
                "BLENDER_SYSTEM_SCRIPTS",
                "BLENDER_SYSTEM_DATAFILES",
                "OCIO",
            ] {
                command.env_remove(key);
            }
            let out = command
                .args([
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python-expr",
                    &py,
                ])
                .output()
                .expect("run stock Blender");
            assert!(
                out.status.success(),
                "stock Blender could not write the IDP_IDPARRAY fixture: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            (path, true)
        } else {
            let path = dir.join("string.blend");
            reset(&mut s);
            s.run(&format!(
                "const ob = D.objects.new('IdpHost', null); C.scene.collection.objects.link(ob); ob['tag'] = {}; return true;",
                json!(marker)
            ));
            save_blend(&mut s, &path);
            (path, false)
        };

        let mut bytes = std::fs::read(&fixture).unwrap();
        let patched = corrupt_marker(&mut bytes, marker.as_bytes(), replacement);
        assert_eq!(
            patched, 1,
            "the fixture must contain the marker exactly once"
        );
        std::fs::write(&fixture, &bytes).unwrap();

        // The invalid bytes open, and the validator repairs them (IDP_IDPARRAY walk included).
        reset(&mut s);
        s.ok("session.open", json!({"path": fixture.to_string_lossy()}));
        let report = s.run("return __rna.utf8val();");
        let changed = report["changed"].as_u64().unwrap_or(0);
        assert!(changed >= 1, "invalid UTF-8 was not repaired: {report}");
        let repaired = report["repaired"].as_array().cloned().unwrap_or_default();
        let paths: Vec<String> = repaired
            .iter()
            .filter_map(|p| p.as_str().map(str::to_string))
            .collect();
        assert!(
            paths.iter().any(|p| p.contains("\"tag\"")),
            "the repaired string must be named: {report}"
        );
        if idparray {
            assert!(
                paths.iter().any(|p| p.contains("[\"arr\"]")),
                "the IDP_IDPARRAY entry must be walked and repaired: {report}"
            );
        }
        // A second pass finds nothing left to fix.
        let again = s.run("return __rna.utf8val();");
        assert_eq!(again["changed"], json!(0), "not idempotent: {again}");

        // Save and reopen: the repaired bytes are a valid file that still validates cleanly.
        let saved = dir.join("repaired.blend");
        s.ok("session.save", json!({"path": saved.to_string_lossy()}));
        reset(&mut s);
        s.ok("session.open", json!({"path": saved.to_string_lossy()}));
        let clean = s.run("return __rna.utf8val();");
        assert_eq!(
            clean["changed"],
            json!(0),
            "the saved file is clean: {clean}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn m8_int32_min_and_public_schemas() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "m8-schema");
        reset(&mut s);

        // INT32_MIN is a valid int, not out of range by magnitude.
        let values = s.run(
            r#"
const ob = D.objects.new('IntHost', null);
C.scene.collection.objects.link(ob);
__rna.idpsett(ob.__h, 'minint', 'int', -2147483648);
__rna.idpsett(ob.__h, 'ints', 'int_array', JSON.stringify([-2147483648, 2147483647]));
const host = D.objects['IntHost'];
const array = Array.from(host['ints']);
return {minint: host['minint'], ints: array};
"#,
        );
        assert_eq!(values["minint"], json!(-2147483648i64), "{values}");
        assert_eq!(
            values["ints"],
            json!([-2147483648i64, 2147483647i64]),
            "{values}"
        );

        // asset.import's result schema accepts the optional warnings under additionalProperties:false.
        let specs = SpecRegistry::load_all();
        let spec = specs.get("asset.import").expect("asset.import spec");
        let sample = json!({
            "path": "/assets/hero.glb",
            "link": false,
            "override": false,
            "datablocks": {"objects": ["Hero"]},
            "loaded_count": 1,
            "shadowed": [],
            "libraries": [],
            "warnings": ["sample warning"],
            "elapsed_ms": 1.5
        });
        let errors = ba_spec::validate_params(&sample, &spec.result_schema);
        assert!(
            errors.is_empty(),
            "asset.import must accept warnings in its result: {errors:?}"
        );
        let mut without = sample.clone();
        without.as_object_mut().unwrap().remove("warnings");
        assert!(
            ba_spec::validate_params(&without, &spec.result_schema).is_empty(),
            "warnings stay optional"
        );

        // poselib.paste_asset is not headless-safe and says what its poll needs.
        let described = s.ok(
            "schema.describe",
            json!({"id": "poselib.paste_asset", "kind": "operator"}),
        );
        assert_eq!(
            described["headless_safe"],
            json!(false),
            "poselib.paste_asset needs an Asset Browser: {described}"
        );
        assert!(
            described["poll_error"]
                .as_str()
                .is_some_and(|text| !text.is_empty()),
            "a non-headless operator must name the missing context: {described}"
        );

        // An inverted bake range is refused before any rigid body is removed.
        let setup = s.run(
            r#"
const me = D.meshes.new('RbMesh');
me.from_pydata([[-1,-1,-1],[1,-1,-1],[0,1,1]], [], [[0,1,2]]);
const ob = D.objects.new('Rb', me);
C.scene.collection.objects.link(ob);
C.view_layer.objects.active = ob;
ob.select_set(true);
let world = false;
let body = false;
try { await bpy.ops.rigidbody.world_add(); world = C.scene.rigidbody_world !== null; } catch (e) {}
try { await bpy.ops.rigidbody.object_add(); body = ob.rigid_body !== null; } catch (e) {}
return {world: world, body: body};
"#,
        );
        let error = s.fail(
            "bake.physics",
            json!({"kind": "RIGIDBODY", "frame_start": 10, "frame_end": 1}),
        );
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        assert!(
            error.message.contains("frame_end") && error.message.contains("frame_start"),
            "{error:?}"
        );
        if setup["body"] == json!(true) {
            let still = s.run("return D.objects['Rb'].rigid_body !== null;");
            assert_eq!(
                still,
                json!(true),
                "the refused bake must not remove the rigid body"
            );
        }
    });
}

// --------------------------------------------------------------------------- //
// S1: complete, truthful ABI manifest
// --------------------------------------------------------------------------- //

#[test]
fn s1_abi_manifest_is_complete() {
    shared_engine(|eng| {
        let manifest = eng.abi_manifest().expect("ABI manifest");
        assert!(
            manifest["blender_version"]
                .as_str()
                .is_some_and(|v| !v.is_empty()),
            "the ABI manifest must name the Blender version: {manifest}"
        );
        assert_eq!(
            manifest["features"]["python"],
            json!(false),
            "this build has no CPython: {manifest}"
        );
        assert_eq!(
            manifest["features"]["ktx"],
            json!(true),
            "the KTX bridge is compiled in: {manifest}"
        );
        let sizes = manifest["struct_sizes"]
            .as_object()
            .unwrap_or_else(|| panic!("no struct_sizes: {manifest}"));
        assert!(
            sizes
                .get("BaFrsLineSetPod")
                .and_then(Value::as_u64)
                .is_some_and(|n| n > 0),
            "BaFrsLineSetPod must be listed with its size: {manifest}"
        );
        let aligns = manifest["struct_alignments"]
            .as_object()
            .unwrap_or_else(|| panic!("no struct_alignments: {manifest}"));
        assert!(
            !aligns.is_empty()
                && aligns
                    .get("BaFrsLineSetPod")
                    .and_then(Value::as_u64)
                    .is_some_and(|n| n > 0),
            "struct_alignments must describe the shared structs: {manifest}"
        );
    });
}

// --------------------------------------------------------------------------- //
// S2: an animated OBJ export writes one file per frame
// --------------------------------------------------------------------------- //

#[test]
fn s2_animated_obj_export_writes_every_frame() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "s2-obj");
        reset(&mut s);
        let dir = temp_dir("s2-obj");
        s.run(
            r#"
const me = D.meshes.new('ObjMesh');
me.from_pydata([[-1,-1,0],[1,-1,0],[0,1,0]], [], [[0,1,2]]);
const ob = D.objects.new('ObjMover', me);
C.scene.collection.objects.link(ob);
ob.location = [0, 0, 0]; ob.keyframe_insert('location', {frame: 1});
ob.location = [2, 0, 0]; ob.keyframe_insert('location', {frame: 3});
C.scene.frame_start = 1;
C.scene.frame_end = 3;
return true;
"#,
        );
        let out = dir.join("anim.obj");
        let result = s.ok(
            "asset.export",
            json!({"path": out.to_string_lossy(), "format": "OBJ",
                   "frame_start": 1, "frame_end": 3, "export_animations": true,
                   "apply_modifiers": false}),
        );
        let mut written: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("obj"))
            .collect();
        written.sort();
        assert_eq!(
            written.len(),
            3,
            "an animated OBJ export writes one file per frame: {result} {written:?}"
        );
        for frame in 1..=3 {
            let name = format!("anim{frame:04}.obj");
            let path = dir.join(&name);
            assert!(path.is_file(), "missing {name}: {written:?}");
            assert!(
                std::fs::metadata(&path).unwrap().len() > 0,
                "{name} is empty"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------------------- //
// S3: the 32 MiB retained module bound is enforced on every read
// --------------------------------------------------------------------------- //

#[test]
fn s3_module_cache_refuses_graphs_over_32_mib() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "s3-modules");
        reset(&mut s);
        let dir = temp_dir("s3-modules");
        // Three 8 MiB modules: each is charged ~1.5x its source, so two fit and the third
        // would put the system over the 32 MiB bound.
        let big = 8 * 1024 * 1024;
        std::fs::create_dir_all(&dir).unwrap();
        for index in 0..3 {
            let mut source = String::with_capacity(big + 64);
            source.push_str("export const value = 1;\n/*");
            source.push_str(&"x".repeat(big));
            source.push_str("*/");
            std::fs::write(dir.join(format!("big{index}.js")), source).unwrap();
        }

        // One run whose whole graph would be 36 MiB is refused before it compiles.
        let program = "import './big0.js';\nimport './big1.js';\nimport './big2.js';\nreturn 1;";
        let error = s.fail(
            "script.run",
            json!({"code": program, "module_paths": [dir.to_string_lossy()]}),
        );
        let message = format!("{:?}", error);
        assert!(
            message.contains("33554432") || message.contains("module cache"),
            "a graph over the 32 MiB bound must be refused: {message}"
        );

        // Two of them fit: the compiled cache now holds 24 MiB for this module system.
        let inside = s.ok(
            "script.run",
            json!({"code": "import './big0.js';\nimport './big1.js';\nreturn 1;",
                   "module_paths": [dir.to_string_lossy()]}),
        );
        assert_eq!(inside["result"], json!(1), "{inside}");

        // The bound is cumulative across runs: the third module alone would make the retained
        // graph 36 MiB, so it is refused even though this run names only one module.
        let again = s.fail(
            "script.run",
            json!({"code": "import './big2.js';\nreturn 1;", "module_paths": [dir.to_string_lossy()]}),
        );
        let message = format!("{:?}", again);
        assert!(
            message.contains("module cache") || message.contains("33554432"),
            "the bound is charged across runs: {message}"
        );

        // A module already inside the bound still answers from the cache, and the refusal did
        // not evict it.
        let cached = s.ok(
            "script.run",
            json!({"code": "import './big0.js';\nreturn 1;", "module_paths": [dir.to_string_lossy()]}),
        );
        assert_eq!(cached["result"], json!(1), "{cached}");

        let _ = std::fs::remove_dir_all(&dir);
    });
}
