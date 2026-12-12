//! Baku's lib has no Python interpreter. Nothing a script, a user or a .blend brings can run
//! Python: the operators Blender writes in Python do not exist here (the ones Baku needs are
//! native crates: the bl_ops operators, the glTF and FBX exporters, Cycles' registration,
//! Mantaflow, Freestyle's style modules), and the native operators whose work is running Python
//! are refused. The scripts a .blend carries (registered text blocks, Python drivers beyond the
//! restricted check, Freestyle style modules) never run, whatever opens it.
//! GPU-free; the tests share the process's one engine (blender_sys::shared_engine).
#![cfg(feature = "script")]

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

        // use_scripts is Blender's own switch and there is no interpreter to honour it with.
        let out = s.ok(
            "script.run",
            json!({"code": "await bpy.ops.wm.open_mainfile({filepath: params.path, use_scripts: true});\nreturn bpy.app.autoexec;", "params": {"path": blend}}),
        );
        assert_eq!(ran(), Vec::<String>::new(), "wm.open_mainfile use_scripts");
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
