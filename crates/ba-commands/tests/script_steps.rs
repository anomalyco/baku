//! script.run: rollback on failure, compact results, short errors, and a session that stays
//! live between runs. The checkpoint (ba.step) tests are gone with the feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::{SpecRegistry, validate_params};
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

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
            state: SessionState::new("teartest-script-steps"),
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

    /// How many objects the scene holds.
    fn objects(&mut self) -> u64 {
        let out = self.ok(
            "script.run",
            json!({"code": "return C.scene.objects.length;"}),
        );
        out["result"].as_u64().unwrap()
    }

    fn names(&mut self) -> Vec<String> {
        let out = self.ok(
            "script.run",
            json!({"code": "return (await ba.scene.inspect({})).objects.map(o => o.name).sort()"}),
        );
        serde_json::from_value(out["result"].clone()).unwrap()
    }
}

/// Creates an empty object through the bpy binding, the only way left to add one.
fn create_empty(name: &str) -> Value {
    json!({"code": format!("C.scene.collection.objects.link(D.objects.new('{name}', null));")})
}

#[test]
fn failures_roll_back_unless_atomic_is_false() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.ok("script.run", create_empty("Keep"));
        let code = "C.scene.collection.objects.link(D.objects.new('Half', null));\nthrow new Error('late failure');";

        let err = s.call("script.run", json!({"code": code})).unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        assert!(
            err.fix_hint
                .as_deref()
                .unwrap_or("")
                .contains("rolled back"),
            "{err:?}"
        );
        assert_eq!(s.names(), vec!["Keep"]);

        let err = s
            .call("script.run", json!({"code": code, "atomic": false}))
            .unwrap_err();
        assert!(
            err.details.as_ref().unwrap().get("rolled_back").is_none(),
            "{err:?}"
        );
        assert_eq!(s.names(), vec!["Half", "Keep"]);

        // A run that only read leaves nothing to roll back and saves nothing.
        let err = s
            .call(
                "script.run",
                json!({"code": "await ba.scene.inspect({});\nnull.x;"}),
            )
            .unwrap_err();
        assert!(
            err.details.as_ref().unwrap().get("rolled_back").is_none(),
            "{err:?}"
        );
        assert_eq!(s.names(), vec!["Half", "Keep"]);
    });
}

#[test]
fn the_session_stays_live_between_runs() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.ok("script.run", create_empty("Live"));
        let out = s.ok(
            "script.run",
            json!({"code": "return (await ba.scene.object_inspect({name: 'Live'})).name"}),
        );
        assert_eq!(out["result"], json!("Live"), "{out}");
    });
}

#[test]
fn results_are_compact_with_truncation_and_detail() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        // A typical script: a few dozen objects, logs, a modest return value.
        let typical = "const names = [];
for (let i = 0; i < 30; i++) {
  const o = D.objects.new('T' + i, null);
  C.scene.collection.objects.link(o);
  o.location = [i, 0, 0];
  console.log('made', o.name);
  names.push(o.name);
}
const scene = await ba.scene.inspect({});
return {count: scene.objects.length, names};";
        let out = s.ok("script.run", json!({"code": typical}));
        let text = out.to_string();
        assert_eq!(out["summary"]["calls"], json!(1), "{out}");
        assert_eq!(out["summary"]["logs"], json!(30), "{out}");
        assert!(
            out.get("detail").is_none() && out.get("logs").is_none(),
            "{out}"
        );
        assert!(out.get("result_file").is_none(), "{out}");
        println!("typical result: {} bytes: {text}", text.len());

        // A big return value is null in the reply and whole in result_file.
        let big = "return Array.from({length: 5000}, (_, i) => 'item-' + i)";
        let filed = s.ok("script.run", json!({"code": big}));
        assert!(filed["result"].is_null(), "{filed}");
        let path = filed["result_file"].as_str().unwrap();
        let whole: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(whole.as_array().unwrap().len(), 5000);

        // detail: true restores logs and per-command calls.
        let out = s.ok(
            "script.run",
            json!({"code": typical.replace("'T'", "'D'"), "detail": true}),
        );
        let detail = &out["detail"];
        assert_eq!(detail["logs"].as_array().unwrap().len(), 30, "{out}");
        assert_eq!(
            detail["calls"]["commands"]["scene.inspect"]["count"],
            json!(1),
            "{out}"
        );
        assert_eq!(detail["calls"]["count"], json!(1), "{out}");
    });
}

#[test]
fn errors_are_three_lines_with_location_and_hint() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let short = |err: &CommandError| {
            let lines = err.message.lines().count()
                + err.fix_hint.as_deref().map_or(0, |h| h.lines().count());
            assert!(lines <= 3, "{} lines: {err:?}", lines);
            assert_eq!(err.message.lines().count(), 1, "{err:?}");
        };

        // A misspelt command: the closest name and what to call.
        let err = s
            .call(
                "script.run",
                json!({"code": "const a = 1;\nawait ba.scene.inspectt({});"}),
            )
            .unwrap_err();
        short(&err);
        assert!(err.message.starts_with("<program>:2:"), "{err:?}");
        assert!(
            err.fix_hint
                .as_deref()
                .unwrap_or("")
                .contains("scene.inspect"),
            "{err:?}"
        );

        // A failing command keeps its code and its own hint.
        let err = s
            .call(
                "script.run",
                json!({"code": "\n\nawait ba.scene.object_inspect({name: 'Missing'});"}),
            )
            .unwrap_err();
        short(&err);
        assert_eq!(err.code.as_str(), "NOT_FOUND", "{err:?}");
        assert!(err.message.starts_with("<program>:3:"), "{err:?}");
        assert!(err.fix_hint.is_some(), "{err:?}");

        // A thrown error deep in functions: one line, the stack in details.
        let err = s
            .call("script.run", json!({"code": "function a() { b(); }\nfunction b() { throw new Error('deep'); }\na();"}))
            .unwrap_err();
        short(&err);
        assert!(err.message.contains("deep"), "{err:?}");
    });
}

#[test]
fn atomic_rollback_covers_idprops_bpy_ops_and_filepath() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.ok(
            "script.run",
            json!({"code": "await bpy.ops.mesh.primitive_cube_add({});\nD.objects['Cube'].name = 'BaseBox';"}),
        );

        // ID property write + bpy.ops followed by an operator write and a throw: all must
        // roll back.
        let err = s
            .call(
                "script.run",
                json!({
                    "code": "D.objects['BaseBox']['poison'] = 'stayed'; await bpy.ops.mesh.primitive_uv_sphere_add(); await bpy.ops.mesh.primitive_cube_add({}); throw new Error('boom');"
                }),
            )
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        let after = s.ok(
            "script.run",
            json!({"code": "return {objects: D.objects.keys(), poison: D.objects['BaseBox']['poison']};"}),
        );
        assert_eq!(after["result"]["objects"], json!(["BaseBox"]), "{after}");
        assert_eq!(after["result"]["poison"], json!(null), "{after}");

        // Standalone ID property write & bpy.ops on success report changed.
        let id_ok = s.ok(
            "script.run",
            json!({"code": "D.objects['BaseBox']['ok_prop'] = 42; return 'ok';"}),
        );
        assert!(
            id_ok.get("changed").is_some(),
            "expected changed digest: {id_ok}"
        );

        // Failed script that called session.open restores pre-run filepath and dirty flag.
        let dir = std::env::temp_dir().join(format!("ba-rollback-fp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_b = dir.join("b.blend");
        s.ok("session.save", json!({"path": file_b}));
        s.ok("session.reset", json!({}));
        assert_eq!(s.ok("session.info", json!({}))["filepath"], json!(""));
        assert!(!s.state.dirty);
        let err = s
            .call(
                "script.run",
                json!({
                    "code": format!(
                        "await ba.session.open({{path: {:?}}}); throw new Error('abort_open');",
                        file_b.to_string_lossy()
                    )
                }),
            )
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        assert_eq!(
            s.ok("session.info", json!({}))["filepath"],
            json!(""),
            "filepath leaked past rollback"
        );
        assert!(!s.state.dirty, "dirty flag leaked past rollback");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A rollback reopens a copy in the scratch directory; bpy.data.filepath must name the session's
/// own file again (empty when it never opened one), the same after snapshot.restore.
#[test]
fn rollback_and_restore_keep_bpy_data_filepath() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let dir = std::env::temp_dir().join(format!("ba-data-fp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("room.blend");
        let path = file.to_string_lossy().to_string();

        s.ok(
            "script.run",
            json!({"code": "const ob = D.objects.new('Box', null); C.scene.collection.objects.link(ob); ob.location = [1, 0, 0]; ob.keyframe_insert('location', 0, 1);"}),
        );
        s.ok("session.save", json!({"path": file}));
        assert_eq!(s.ok("session.info", json!({}))["filepath"], json!(path));
        assert_eq!(
            s.ok("script.run", json!({"code": "return D.filepath;"}))["result"],
            json!(path)
        );

        // A copy save writes elsewhere and leaves the session's file alone (bmain->filepath is
        // only updated by copy=false).
        let copy_path = dir.join("copy.blend");
        s.ok("session.save", json!({"path": copy_path, "copy": true}));
        assert!(copy_path.is_file());
        assert_eq!(
            s.ok("session.info", json!({}))["filepath"],
            json!(path),
            "session.save copy=true moved the session's file"
        );
        assert_eq!(
            s.ok("script.run", json!({"code": "return D.filepath;"}))["result"],
            json!(path),
            "session.save copy=true moved D.filepath"
        );

        // A thrown error rolls back to the pre-run copy.
        let err = s
            .call(
                "script.run",
                json!({"code": "D.objects['Box'].scale = [2, 2, 2]; throw new Error('boom');"}),
            )
            .unwrap_err();
        assert_eq!(
            err.details.as_ref().unwrap()["rolled_back"],
            json!(true),
            "{err:?}"
        );
        assert_eq!(
            s.ok("script.run", json!({"code": "return D.filepath;"}))["result"],
            json!(path),
            "a throw rollback left D.filepath on the rollback copy"
        );
        assert_eq!(
            s.ok("session.info", json!({}))["filepath"],
            json!(path),
            "a throw rollback left session.info on the rollback copy"
        );

        // snapshot.restore opens the snapshot's .blend but keeps the session's file.
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('SnapBox', null));"}),
        );
        s.ok("snapshot.save", json!({"name": "base"}));
        s.ok(
            "script.run",
            json!({"code": "D.objects['SnapBox'].location = [5, 5, 5];"}),
        );
        s.ok("snapshot.restore", json!({"name": "base"}));
        assert_eq!(
            s.ok(
                "script.run",
                json!({"code": "return [D.filepath, D.objects.get('SnapBox').location[0]];"})
            )["result"],
            json!([path, 0]),
            "snapshot.restore left D.filepath on the snapshot file"
        );
        let info = s.ok("session.info", json!({}));
        assert_eq!(
            info["filepath"],
            json!(path),
            "snapshot.restore left session.info on the snapshot file"
        );
        let snap_file = s.state.snapshots["base"].path.to_string_lossy().to_string();
        assert!(
            info["filepath"].as_str() != Some(snap_file.as_str()),
            "snapshot.restore reported the RAM copy: {info}"
        );

        // With no file open, both keep an empty path.
        s.ok("session.reset", json!({}));
        assert_eq!(
            s.ok("script.run", json!({"code": "return D.filepath;"}))["result"],
            json!(""),
            "session.reset left D.filepath"
        );
        assert_eq!(
            s.ok("session.info", json!({}))["filepath"],
            json!(""),
            "session.reset left session.info filepath"
        );
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('NoFile', null));"}),
        );
        s.ok("snapshot.save", json!({"name": "nofile"}));
        s.ok("snapshot.restore", json!({"name": "nofile"}));
        assert_eq!(
            s.ok("script.run", json!({"code": "return D.filepath;"}))["result"],
            json!(""),
            "snapshot.restore set D.filepath with no file open"
        );
        assert_eq!(
            s.ok("session.info", json!({}))["filepath"],
            json!(""),
            "snapshot.restore set session.info filepath with no file open"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}

// --------------------------------------------------------------- post steps

/// One call: the read-back, the checkpoint, and the receipt. The program's result and summary
/// are its own (the steps are not in summary), and the checkpoint is exact and restorable.
#[test]
fn post_runs_after_the_program_and_returns_each_result() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.ok(
            "script.run",
            json!({
                "code": "C.scene.collection.objects.link(D.objects.new('Kept', null));\nreturn 7;",
                "post": {"inspect": {"limit": 5}, "checkpoint": "post-checkpoint"}
            }),
        );
        assert_eq!(out["result"], json!(7), "{out}");
        assert_eq!(
            out["post"]["inspect"]["objects"][0]["name"], "Kept",
            "{out}"
        );
        assert_eq!(
            out["post"]["checkpoint"]["name"], "post-checkpoint",
            "{out}"
        );
        assert!(out["post"].get("error").is_none(), "{out}");
        assert_eq!(out["summary"]["calls"], json!(0), "{out}");
        let schema = &s.specs.get("script.run").expect("spec").result_schema;
        assert!(validate_params(&out, schema).is_empty(), "{out}");
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('Later', null));"}),
        );
        s.ok("snapshot.restore", json!({"name": "post-checkpoint"}));
        assert_eq!(s.names(), vec!["Kept".to_string()], "an exact checkpoint");
    });
}

/// A program that throws runs no step: no snapshot, and the scene rolled back.
#[test]
fn a_failed_program_runs_no_post_step() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let code = "C.scene.collection.objects.link(D.objects.new('Half', null));\nthrow new Error('late');";
        let call = json!({"code": code, "post": {"checkpoint": "after-failure"}});
        let err = s.call("script.run", call).unwrap_err();
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["rolled_back"], json!(true), "{err:?}");
        assert_eq!(s.ok("session.info", json!({}))["snapshots_count"], json!(0));
        assert_eq!(s.objects(), 0, "the link was rolled back");
    });
}

/// A result over 32 KiB is spilled to a file: when that write fails the run fails, and a failed
/// run runs no step (the spill happens after the program and before the steps).
#[test]
fn a_result_spill_that_fails_runs_no_post_step() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let blocked = s
            .state
            .scratch_dir
            .join(format!("script-result-{}.json", s.state.command_count));
        std::fs::create_dir_all(&blocked).unwrap();
        let code = "const a = []; for (let i = 0; i < 9000; i++) a.push(i); return a;";
        let call = json!({"code": code, "post": {"checkpoint": "spilled"}});
        let err = s.call("script.run", call).unwrap_err();
        std::fs::remove_dir_all(&blocked).unwrap();
        assert!(
            err.message.contains("Could not write the result"),
            "{err:?}"
        );
        assert_eq!(s.ok("session.info", json!({}))["snapshots_count"], json!(0));
    });
}

/// A failing step stops the rest and is reported in post.error; the program's change stays and
/// nothing is rolled back. Here the preview fails: no camera, so EEVEE refuses it before any
/// checkpoint would run.
#[test]
fn a_failed_post_step_stops_the_rest_and_keeps_the_program() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let out = s.ok(
            "script.run",
            json!({
                "code": "C.scene.collection.objects.link(D.objects.new('Kept', null));\nreturn 'done';",
                "post": {"preview": {"camera":"Missing"}, "checkpoint": "never"}
            }),
        );
        assert_eq!(out["result"], json!("done"), "{out}");
        assert_eq!(out["post"]["error"]["failed"], "preview", "{out}");
        assert_eq!(
            out["post"]["error"]["details"]["camera"], "Missing",
            "{out}"
        );
        assert!(out["post"]["error"]["elapsed_ms"].is_number());
        assert!(out["post"]["error"]["gpu_wait_ms"].is_number());
        assert!(out["post"].get("preview").is_none(), "{out}");
        assert!(out["post"].get("checkpoint").is_none(), "{out}");
        assert_eq!(s.ok("session.info", json!({}))["snapshots_count"], json!(0));
        assert_eq!(s.objects(), 1, "the program's object stands");
    });
}

/// The preview is the run's image: attached once through previews, its file listed in files.
#[test]
fn a_post_preview_is_the_runs_image_and_file() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.cfg.cycles_device = "CPU".into();
        s.ok("session.reset", json!({"width": 64, "height": 36}));
        let picture = s.state.scratch_dir.join("post-preview.png");
        let code = "const sc = C.scene;\nsc.render.engine = 'CYCLES';\nsc.cycles.samples = 1;\n\
                    bpy.ops.mesh.primitive_cube_add();\n\
                    const cam = D.objects.new('Cam', D.cameras.new('Cam'));\n\
                    sc.collection.objects.link(cam);\ncam.location = [4, -4, 3];\n\
                    cam.rotation_euler = [1.1, 0, 0.785];\nsc.camera = cam;\n\
                    const sun = D.objects.new('Sun', D.lights.new('Sun', 'SUN'));\n\
                    sc.collection.objects.link(sun);\nsun.data.energy = 3;\nreturn 1;";
        let out = s.ok(
            "script.run",
            json!({"code": code, "post": {"preview": {"path": picture.clone()}}}),
        );
        let preview = &out["post"]["preview"];
        assert!(preview["bytes"].as_u64().unwrap() > 0, "{out}");
        assert_eq!(preview["stats"]["is_blank"], json!(false), "{out}");
        let image = out["previews"][0].as_str().expect("model image");
        assert_eq!(out["previews"], json!([image]), "{out}");
        assert_eq!(out["files"], json!([picture]), "{out}");
        assert!(std::path::Path::new(image).is_file(), "{image}");
    });
}

/// A bad step is a parameter error before the program runs: its params through the registry's
/// own schema, job options refused.
#[test]
fn bad_post_steps_change_nothing() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        let js = "C.scene.collection.objects.link(D.objects.new('Never', null));";
        for p in [
            json!({}),
            json!({"nope": {}}),
            json!({"inspect": {"nope": true}}),
            json!({"preview": {"width": -1}}),
            json!({"preview": {"background": true}}),
        ] {
            let call = json!({"code": js, "post": p.clone()});
            let err = s.call("script.run", call).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{p}: {err:?}");
            assert_eq!(s.objects(), 0, "{p}: the program did not run");
        }
    });
}

#[test]
fn post_shares_the_result_budget_and_spills_separately() {
    shared_engine(|eng| {
        let mut s = Session::new(eng);
        s.ok("script.run",json!({"code":"for(let i=0;i<600;i++) C.scene.collection.objects.link(D.objects.new('Dense'+i,null));"}));
        let inspect = json!({"limit":600,"detail":true});
        let out = s.ok(
            "script.run",
            json!({"code":"return 42","post":{"inspect":inspect}}),
        );
        assert_eq!(out["result"], 42);
        let post = &out["post"];
        let raw = std::fs::read(post["result_file"].as_str().expect("post spill")).unwrap();
        assert!(raw.len() > 32768);
        assert_eq!(post["result_bytes"], raw.len());
        assert_eq!(
            serde_json::from_slice::<Value>(&raw).unwrap()["inspect"]["objects"]
                .as_array()
                .unwrap()
                .len(),
            600
        );
        let small = s.ok(
            "script.run",
            json!({"code":"return 'x'.repeat(40000);","post":{"inspect":{"limit":1}}}),
        );
        assert!(small["result_file"].is_string());
        assert_eq!(
            small["post"]["inspect"]["objects"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert!(small["post"].get("result_file").is_none());
        let over=s.ok("script.run",json!({"code":"D.objects.get('Dense0').location.x=3;return 'x'.repeat(1048500);","max_result_mb":1,"post":{"inspect":inspect,"checkpoint":"skipped"}}));
        assert_eq!(over["post"]["error"]["failed"], "inspect", "{over}");
        assert!(
            over["post"]["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_result_mb")
        );
        assert!(over["result_file"].is_string());
        assert_eq!(s.ok("session.info", json!({}))["snapshots_count"], 0);
        assert_eq!(
            s.ok(
                "script.run",
                json!({"code":"return D.objects.get('Dense0').location.x"})
            )["result"],
            3
        );
    });
}
