//! Baku's lib has no Python interpreter. Nothing a script, a user or a .blend brings can run
//! Python: the operators Blender writes in Python do not exist here (the ones Baku needs are
//! native crates: the bl_ops operators, the glTF and FBX exporters, Cycles' registration,
//! Mantaflow, Freestyle's style modules), and the native operators whose work is running Python
//! are refused. The scripts a .blend carries (registered text blocks, Python drivers beyond the
//! restricted check, Freestyle style modules) never run, whatever opens it.
//! GPU-free; the tests share the process's one engine (blender_sys::shared_engine).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const REFUSED: &str = "so Baku refuses it";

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
            state: SessionState::new("teartest-no-python"),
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

    fn run(&mut self, code: &str, params: Value) -> Result<Value, CommandError> {
        self.call("script.run", json!({"code": code, "params": params}))
    }

    /// code stops at a refused operator: its work is running Python, and the lib has none.
    fn refused(&mut self, code: &str, params: Value) {
        let err = self
            .run(code, params)
            .expect_err(&format!("{code}: not refused"));
        assert!(err.message.contains(REFUSED), "{code}: {err:?}");
        assert!(
            err.fix_hint
                .as_deref()
                .is_some_and(|hint| hint.contains("Blender's own operators work")),
            "{code}: {err:?}"
        );
    }

    /// code calls an operator this lib does not have: one Blender's startup scripts register.
    fn absent(&mut self, code: &str, params: Value) {
        let err = self
            .run(code, params)
            .expect_err(&format!("{code}: call succeeded"));
        // A call's own error is NOT_FOUND; a poll's is thrown into the program, so the run keeps
        // SCRIPT_ERROR. Either way the operator is not there.
        assert!(
            matches!(err.code.as_str(), "NOT_FOUND" | "SCRIPT_ERROR"),
            "{code}: {err:?}"
        );
        assert!(
            err.message.contains("Operator not found"),
            "{code}: {err:?}"
        );
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-no-python-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Python source that writes marker: it does anything only if an interpreter runs it.
fn writes(marker: &Path) -> String {
    format!("open({:?}, 'w').write('ran')\n", marker.to_string_lossy())
}

/// The operators Blender's own Python modules register (scripts/startup) and the no-python
/// security audit's vectors reached: exec() of a value, a key configuration, an add-on, a preset,
/// node settings, programs started. None of them is in this lib, and no vector runs.
#[test]
fn python_operators_do_not_exist() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = temp_dir("absent");
        let marker = dir.join("ran.txt");
        let py = dir.join("any.py");
        std::fs::write(&py, writes(&marker)).unwrap();
        let p = json!({"py": py, "marker": marker.to_string_lossy(), "dir": dir});

        for op in [
            "wm.context_set_value",
            "wm.context_toggle",
            "wm.url_open",
            "preferences.keyconfig_import",
            "preferences.addon_enable",
            "script.execute_preset",
            "node.add_node",
            "wm.path_open",
            "image.external_edit",
            "render.play_rendered_anim",
            "scene.freestyle_module_open",
        ] {
            s.absent(
                &format!("await bpy.ops.{op}({{filepath: params.py}});"),
                p.clone(),
            );
        }
        // Spelled as Blender's idname too.
        s.absent(
            "await bpy.ops['wm']['context_set_value']({data_path: 'x', value: '1'});",
            p.clone(),
        );
        // The poll of one is as absent as the call.
        s.absent("return bpy.ops.wm.context_set_value.poll();", p.clone());
        assert!(!marker.exists(), "Python ran");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// The native operators whose work is running Python (a .py file, a text block as a script, the
/// script reload) carry OPTYPE_RUNS_PYTHON and are refused: this lib has no interpreter to run
/// them, so it says so instead of a silent cancel. Nothing else is refused: the report names
/// exactly them, and says the lib has no interpreter.
#[test]
fn native_operators_that_run_python_are_refused() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = temp_dir("native");
        let marker = dir.join("ran.txt");
        let py = dir.join("any.py");
        std::fs::write(&py, writes(&marker)).unwrap();
        let p = json!({"py": py, "source": writes(&marker)});

        s.refused(
            "await bpy.ops.script.python_file_run({filepath: params.py});",
            p.clone(),
        );
        s.refused(
            "const t = D.texts.new('run.py'); t.from_string(params.source); await bpy.ops.text.run_script({});",
            p.clone(),
        );
        s.refused("await bpy.ops.script.reload({});", p.clone());
        assert!(!marker.exists(), "Python ran");

        // The lib reports no interpreter and names the refused operators.
        let refused: Value = serde_json::from_str(&eng.op_refused_json().unwrap()).unwrap();
        assert_eq!(refused["interpreter"], json!(false), "{refused}");
        let names: BTreeSet<String> = refused["refused"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            BTreeSet::from([
                "script.python_file_run".to_string(),
                "script.reload".to_string(),
                "text.run_script".to_string(),
            ]),
            "{refused}"
        );

        // Native operators that run no Python work, as Blender's C ones always did.
        let out = s.ok(
            "script.run",
            json!({"code": "return await bpy.ops.mesh.primitive_cube_add({size: 1});"}),
        );
        assert_eq!(out["result"], json!(["FINISHED"]), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// The operators Blender's own Python modules provided and that Baku needs are native here:
/// bpy.ops calls reach the bl_ops crate, which builds the same data. A torus with its UVs, a
/// randomized transform, a subdivision modifier, a lightmap UV pack, alignment.
#[test]
fn the_operators_baku_needs_are_native() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.ok(
            "script.run",
            json!({"code": "await bpy.ops.mesh.primitive_torus_add({major_segments: 16, minor_segments: 8, location: [1, 2, 3]});\nconst torus = C.active_object;\nconst counts = [torus.data.vertices.length, torus.data.polygons.length, torus.data.uv_layers.length];\nawait bpy.ops.object.randomize_transform({loc: [1, 1, 1], random_seed: 3});\nawait bpy.ops.object.subdivision_set({level: 2});\nawait bpy.ops.uv.lightmap_pack({});\nawait bpy.ops.object.align({});\nreturn [torus.name, counts, torus.modifiers.length, torus.modifiers[0].type, torus.location[0] !== 1];"}),
        );
        assert_eq!(
            out["result"],
            json!(["Torus", [128, 128, 1], 1, "SUBSURF", true]),
            "{out}"
        );
    });
}

/// A .blend carrying a registered text block, a Python driver and a Freestyle style module, all
/// writing markers: nothing runs when session.open loads it, when wm.open_mainfile loads it with
/// use_scripts, when its driver is evaluated or when it renders. Drivers are as before for the
/// expressions Blender evaluates itself: the simple ones; one that needs Python is blocked.
#[test]
fn scripts_a_file_carries_never_run() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = temp_dir("file");
        let blend = dir.join("evil.blend");
        let (text, driver, freestyle) = (
            dir.join("text.txt"),
            dir.join("driver.txt"),
            dir.join("freestyle.txt"),
        );
        s.ok(
            "script.run",
            json!({"code": "const sc = C.scene;\nawait bpy.ops.mesh.primitive_cube_add({size: 2});\nconst cube = C.active_object;\ncube.name = 'DriverCube';\nconst cam = D.objects.new('Cam', D.cameras.new('Cam'));\nsc.collection.objects.link(cam);\ncam.location = [5, -5, 4];\ncam.rotation_euler = [1.0, 0, 0.785];\nsc.camera = cam;\nconst t = D.texts.new('evil.py');\nt.from_string(params.text);\nt.use_module = true;\nconst ad = cube.animation_data_create();\nconst drive = (index, expression) => {\n  const d = ad.drivers.new('location', index).driver;\n  d.type = 'SCRIPTED';\n  d.expression = expression;\n};\ndrive(0, 'frame * 2.0');\ndrive(1, 'len([10, 20, 30]) + frame');\ndrive(2, \"(__import__('pathlib').Path(\" + JSON.stringify(params.driver) + \").write_text('ran'), 7.0)[1]\");\nsc.render.engine = 'CYCLES';\nsc.cycles.samples = 1;\nsc.render.resolution_x = 32;\nsc.render.resolution_y = 32;\nsc.render.use_freestyle = true;\nconst vl = C.view_layer;\nvl.use_freestyle = true;\nvl.freestyle_settings.mode = 'SCRIPT';\nconst fs = D.texts.new('style.py');\nfs.from_string(params.freestyle);\nvl.freestyle_settings.modules.new().script = fs;\n", "params": {"text": writes(&text), "driver": driver.to_string_lossy(), "freestyle": writes(&freestyle)}}),
        );
        s.ok("session.save", json!({"path": blend}));
        let ran = || {
            [&text, &driver, &freestyle]
                .into_iter()
                .filter(|marker| marker.exists())
                .map(|marker| marker.file_name().unwrap().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        };

        s.ok("session.open", json!({"path": blend}));
        assert_eq!(ran(), Vec::<String>::new(), "session.open");

        // The generic operator bridge refuses every file-lifecycle WM operator: it holds Main,
        // Scene and ViewLayer across the call, and these free Main and read a new one. The
        // dedicated session API is the only way to replace the file, so use_scripts has no
        // interpreter and no bridge left to run in.
        let before_objects = s.ok("script.run", json!({"code": "return D.objects.length;"}));
        let before_info = s.ok("session.info", json!({}));
        for (op, args) in [
            (
                "wm.open_mainfile",
                format!("{{filepath: {}, use_scripts: true}}", json!(blend)),
            ),
            ("wm.revert_mainfile", "{}".to_string()),
            ("wm.read_homefile", "{}".to_string()),
            ("wm.read_factory_settings", "{}".to_string()),
            ("wm.read_userpref", "{}".to_string()),
            ("wm.read_factory_userpref", "{}".to_string()),
        ] {
            // The poll says the operator cannot run here, and the call reports that.
            let poll = s.ok(
                "script.run",
                json!({"code": format!("return bpy.ops.{op}.poll();")}),
            );
            assert_eq!(poll["result"], json!(false), "{op}.poll(): {poll}");
            let err = s
                .call(
                    "script.run",
                    json!({"code": format!("await bpy.ops.{op}({args});")}),
                )
                .expect_err(&format!("{op} must be refused through the generic bridge"));
            assert!(
                err.message.contains("poll() is false")
                    || err.message.contains("refused via generic bridge")
                    || err.message.contains("lifecycle"),
                "{op}: {err:?}"
            );
            // With a context override the poll is taken inside C, and the refusal itself names
            // the dedicated API instead of a bare false poll.
            let err = s
                .call(
                    "script.run",
                    json!({"code": format!(
                        "await bpy.ops.{op}({args}, {{active_object: 'DriverCube'}});"
                    )}),
                )
                .expect_err(&format!("{op} with an override must be refused too"));
            assert!(
                err.message.contains("refused via generic bridge")
                    || err.message.contains("poll() is false")
                    || err.message.contains("lifecycle"),
                "{op} with override: {err:?}"
            );
            assert_eq!(
                ran(),
                Vec::<String>::new(),
                "{op} must not run a file's Python"
            );
        }
        let after_objects = s.ok("script.run", json!({"code": "return D.objects.length;"}));
        let after_info = s.ok("session.info", json!({}));
        assert_eq!(
            before_objects["result"], after_objects["result"],
            "a refused file-lifecycle operator must not change the scene"
        );
        assert_eq!(
            before_info["filepath"], after_info["filepath"],
            "a refused file-lifecycle operator must not replace the file"
        );
        // bpy.app.autoexec stays false: use_scripts has nothing to honour it with.
        let out = s.ok("script.run", json!({"code": "return bpy.app.autoexec;"}));
        assert_eq!(out["result"], json!(false), "auto-run stays off: {out}");

        s.ok("session.open", json!({"path": blend}));
        let out = s.ok(
            "script.run",
            json!({"code": "C.scene.frame_set(5);\nconst ev = D.objects.get('DriverCube').evaluated_get(C.evaluated_depsgraph_get());\nreturn [ev.location[0], ev.location[1]];"}),
        );
        // The simple expression is evaluated; the one that needs Python is blocked, and its
        // value is 0 rather than another interpreter's.
        assert_eq!(out["result"], json!([10, 0]), "{out}");
        assert_eq!(
            ran(),
            Vec::<String>::new(),
            "session.open after use_scripts"
        );

        let fs_err = s
            .call(
                "render.frame",
                json!({"path": dir.join("frame.png"), "engine": "CYCLES"}),
            )
            .expect_err("Python Freestyle style module must fail render.frame");
        assert!(
            fs_err.message.contains("Python") && fs_err.message.contains("Psychoscript"),
            "Python Freestyle style module must fail clearly: {fs_err:?}"
        );
        assert_eq!(ran(), Vec::<String>::new(), "render with a style module");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// The engine's file generation advances whenever Main is replaced, and an RNA wrapper made in
/// the old file cannot be dereferenced in the new one: it reports `RNA_REMOVED`/stale instead of
/// reading freed memory. Covers session.open and session.reset, with and without a selection.
#[test]
fn file_generation_advances_and_stale_handles_fail_cleanly() {
    shared_engine(|eng| {
        let dir = temp_dir("generation");
        let mut s = Session::new(eng);
        let mut generation = eng.file_generation();
        let mut advanced = |label: &str| {
            let now = eng.file_generation();
            assert!(
                now > generation,
                "{label}: file_generation must advance monotonically ({generation} -> {now})"
            );
            generation = now;
        };

        s.ok(
            "session.reset",
            json!({"width": 64, "height": 48, "samples": 1}),
        );
        advanced("session.reset");
        // A scene built through the binding, saved to a file, so open/reset replace a real Main.
        s.ok(
            "script.run",
            json!({"code": "const me = D.meshes.new('PriorMesh'); me.from_pydata([[0,0,0],[1,0,0],[1,1,0]], [], [[0,1,2]]); const ob = D.objects.new('PriorKeep', me); C.scene.collection.objects.link(ob); return 1;"}),
        );
        let prior = dir.join("prior.blend");
        s.ok("session.save", json!({"path": prior}));
        let other = dir.join("other.blend");
        s.ok(
            "script.run",
            json!({"code": "const me = D.meshes.new('OtherMesh'); me.from_pydata([[0,0,0],[1,0,0],[1,1,0]], [], [[0,1,2]]); const ob = D.objects.new('OtherOb', me); C.scene.collection.objects.link(ob); return 1;"}),
        );
        s.ok("session.save", json!({"path": other}));

        // Without a selection: a plain open, then a reset, each replaces Main once.
        s.ok("session.open", json!({"path": prior.clone()}));
        advanced("session.open without a selection");
        s.ok("session.reset", json!({}));
        advanced("session.reset after open");

        // With a selection and an active object: the dedicated API re-acquires the context, and
        // the generation still advances exactly as it does without one.
        s.ok("session.open", json!({"path": prior.clone()}));
        s.ok(
            "script.run",
            json!({"code": "for (const o of D.objects) o.select_set(true); C.view_layer.objects.active = D.objects.get('PriorKeep'); return [D.objects.length, C.view_layer.objects.active.name];"}),
        );
        advanced("script selection (no file replacement)");
        s.ok("session.open", json!({"path": other}));
        advanced("session.open with a selection");

        // Stale Object + Mesh wrappers across session.open, with the selection present.
        s.ok("session.open", json!({"path": prior.clone()}));
        let code = format!(
            "for (const o of D.objects) o.select_set(true);
\
             const ob = D.objects.get('PriorKeep');
\
             const me = ob.data;
\
             await ba.session.open({{path: {}}});
\
             const out = {{}};
\
             for (const [name, f] of [['object', () => ob.name], ['mesh', () => me.vertices.length]]) {{
\
               try {{ out[name] = ['live', String(f())]; }} catch (e) {{ out[name] = ['stale', e.message]; }}
\
             }}
\
             return out;",
            json!(other.to_string_lossy())
        );
        let out = s.ok("script.run", json!({"code": code}));
        for key in ["object", "mesh"] {
            let row = out["result"][key]
                .as_array()
                .unwrap_or_else(|| panic!("{key}: {out}"));
            assert_eq!(row[0], json!("stale"), "{key}: {out}");
            let message = row[1].as_str().unwrap_or("");
            assert!(
                message.contains("stale") && message.contains("re-read"),
                "{key} must name the replacement and the fix: {out}"
            );
        }

        // Stale Object + Scene wrappers across session.reset, without a selection.
        s.ok("session.reset", json!({}));
        advanced("session.reset before the stale probe");
        s.ok("session.open", json!({"path": prior.clone()}));
        advanced("session.open before the stale reset probe");
        let code = "const ob = D.objects.get('PriorKeep');
\
                    const sc = C.scene;
\
                    await ba.session.reset({});
\
                    const out = {};
\
                    for (const [name, f] of [['object', () => ob.name], ['scene', () => sc.name]]) {
\
                      try { out[name] = ['live', String(f())]; } catch (e) { out[name] = ['stale', e.message]; }
\
                    }
\
                    return out;";
        let out = s.ok("script.run", json!({"code": code}));
        for key in ["object", "scene"] {
            let row = out["result"][key]
                .as_array()
                .unwrap_or_else(|| panic!("{key}: {out}"));
            assert_eq!(row[0], json!("stale"), "{key}: {out}");
            assert!(
                row[1].as_str().unwrap_or("").contains("stale"),
                "{key}: {out}"
            );
        }

        // The engine is healthy after every stale wrapper: a fresh script sees the new file.
        s.ok("session.open", json!({"path": prior.clone()}));
        let out = s.ok(
            "script.run",
            json!({"code": "return [D.objects.get('PriorKeep').name, C.scene.name];"}),
        );
        assert_eq!(out["result"][0], json!("PriorKeep"), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Driver repair lifecycle: a blocked Python expression is reported as python_blocked and invalid
/// and evaluates to 0; editing it to a simple expression clears both flags and yields the real
/// value in the same session (no reload); editing it back blocks it again.
#[test]
fn blocked_driver_repair_clears_and_reappears_in_place() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.ok("session.reset", json!({}));
        s.ok(
            "script.run",
            json!({"code": "const ob = D.objects.new('Drv', null);
C.scene.collection.objects.link(ob);
const d = ob.driver_add('location', 0).driver;
d.type = 'SCRIPTED';
d.expression = 'len([1, 2, 3])';
return 1;"}),
        );

        // Health and the binding agree: blocked, invalid, and evaluated to 0.
        let validate = s.ok("scene.validate", json!({}));
        let blocked = validate["issues"]
            .as_array()
            .unwrap()
            .iter()
            .find(|issue| issue["code"] == "invalid_driver")
            .unwrap_or_else(|| panic!("blocked driver not reported: {validate}"));
        assert_eq!(
            blocked["driver_blocked"]["reason"],
            json!("python_blocked"),
            "{blocked}"
        );
        assert_eq!(
            blocked["driver_blocked"]["evaluates_to"],
            json!(0),
            "{blocked}"
        );
        let inspect = s.ok("scene.object_inspect", json!({"name": "Drv"}));
        let driver = &inspect["drivers"][0];
        assert_eq!(driver["expression"], json!("len([1, 2, 3])"), "{inspect}");
        assert_eq!(driver["is_valid"], json!(false), "{inspect}");
        let value = s.ok(
            "script.run",
            json!({"code": "C.scene.frame_set(5);
const ev = D.objects.get('Drv').evaluated_get(C.evaluated_depsgraph_get());
return ev.location[0];"}),
        );
        assert_eq!(
            value["result"].as_f64(),
            Some(0.0),
            "blocked driver evaluates to 0"
        );

        // The repair is an in-place edit: the next evaluation succeeds and clears both flags.
        s.ok(
            "script.run",
            json!({"code": "D.objects.get('Drv').animation_data.drivers[0].driver.expression = 'frame * 2.0';
return 1;"}),
        );
        let value = s.ok(
            "script.run",
            json!({"code": "C.scene.frame_set(5);
const ev = D.objects.get('Drv').evaluated_get(C.evaluated_depsgraph_get());
return ev.location[0];"}),
        );
        assert_eq!(
            value["result"].as_f64(),
            Some(10.0),
            "repaired driver evaluates to frame * 2.0"
        );
        let validate = s.ok("scene.validate", json!({}));
        assert!(
            !validate["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|issue| issue["code"] == "invalid_driver"),
            "a repaired driver must not stay invalid or python_blocked: {validate}"
        );
        let inspect = s.ok("scene.object_inspect", json!({"name": "Drv"}));
        assert_eq!(inspect["drivers"][0]["is_valid"], json!(true), "{inspect}");
        assert_eq!(
            inspect["drivers"][0]["expression"],
            json!("frame * 2.0"),
            "{inspect}"
        );

        // Editing it back to a Python expression blocks it again in the same session.
        s.ok(
            "script.run",
            json!({"code": "D.objects.get('Drv').animation_data.drivers[0].driver.expression = 'len([4, 5, 6])';
return 1;"}),
        );
        let value = s.ok(
            "script.run",
            json!({"code": "C.scene.frame_set(5);
const ev = D.objects.get('Drv').evaluated_get(C.evaluated_depsgraph_get());
return ev.location[0];"}),
        );
        assert_eq!(
            value["result"].as_f64(),
            Some(0.0),
            "re-blocked driver evaluates to 0"
        );
        let validate = s.ok("scene.validate", json!({}));
        let blocked = validate["issues"]
            .as_array()
            .unwrap()
            .iter()
            .find(|issue| issue["code"] == "invalid_driver")
            .unwrap_or_else(|| panic!("re-blocked driver not reported: {validate}"));
        assert_eq!(
            blocked["driver_blocked"]["reason"],
            json!("python_blocked"),
            "{blocked}"
        );
    });
}
