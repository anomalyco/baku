//! Temporary script runs use the atomic transaction without a named snapshot.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::fs;

struct Session<'a> {
    engine: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
}

impl<'a> Session<'a> {
    fn new(engine: &'a mut NativeEngine) -> Self {
        let mut s = Self {
            engine,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("test-rollback-success"),
            config: BaConfig::default(),
        };
        s.call("session.reset", json!({})).unwrap();
        s
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    fn run(&mut self, params: Value) -> Value {
        self.call("script.run", params).unwrap()
    }
}

#[test]
fn project_temporary_geometry_and_text_without_changing_a_clean_or_dirty_file() {
    shared_engine(|engine| {
        let mut s = Session::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("camera.blend");
        s.run(json!({"code": r#"
            const cam = D.objects.new('Cam', D.cameras.new('Cam'));
            C.scene.collection.objects.link(cam);
            cam.location = [0, 0, 10];
            C.scene.camera = cam;
        "#}));
        s.call("session.save", json!({"path":path})).unwrap();
        let read = json!({"code": r#"return {
            path: D.filepath, frame: C.scene.frame_current, camera: C.scene.camera.name,
            x: D.objects.get('Cam').location[0], objects: [...D.objects].map(o => o.name),
            meshes: D.meshes.length, curves: D.curves.length, app: bpy.app.debug_value
        };"#});
        for dirty in [false, true] {
            if dirty {
                s.run(json!({"code":"C.scene.frame_current = 17;", "rollback":false}));
            }
            let before = s.run(read.clone())["result"].clone();
            assert_eq!(before["path"], json!(path));
            assert_eq!(before["frame"], if dirty { 17 } else { 1 });
            assert_eq!(s.state.dirty, dirty);
            let reply = s.run(json!({"rollback":true, "detail":true, "code":r#"
                bpy.app.debug_value = 23;
                C.scene.frame_current = 8;
                bpy.ops.mesh.primitive_cube_add({size: 2});
                C.active_object.name = 'Probe';
                const font = D.curves.new('Label', 'FONT');
                font.body = 'Sample';
                const label = D.objects.new('Label', font);
                C.scene.collection.objects.link(label);
                C.view_layer.update();
                const projection = await ba.camera.project({objects:['Probe']});
                console.log('measured');
                return {bounds: projection.objects[0].bounds, width: label.dimensions[0],
                        size: D.objects.get('Probe').dimensions[0], frame: C.scene.frame_current};
            "#}));
            let result = &reply["result"];
            assert_eq!(result["frame"], 8);
            assert_eq!(result["size"].as_f64(), Some(2.0));
            assert!(result["width"].as_f64().unwrap() > 0.0);
            assert!(result["bounds"][0].as_f64().unwrap() < 0.5);
            assert!(result["bounds"][2].as_f64().unwrap() > 0.5);
            assert_eq!(reply["detail"]["logs"], json!(["measured"]));
            assert!(reply.get("changed").is_none(), "{reply}");
            assert_eq!(s.state.dirty, dirty);
            assert_eq!(s.run(read.clone())["result"], before);
            let staged = s.run(json!({"rollback":true, "code":
                "const o = D.objects.get('Cam'); o.location[0] = 6; return o.location[0];"}));
            assert_eq!(staged["result"].as_f64(), Some(6.0));
            assert_eq!(s.state.dirty, dirty);
            assert_eq!(s.run(read.clone())["result"], before);
            assert!(s.state.snapshots.is_empty());
            assert!(!s.state.scratch_dir.join("script-prerun.blend").exists());
        }
    });
}

#[test]
fn tracked_writes_are_visible_then_undone_and_large_results_still_spill() {
    shared_engine(|engine| {
        let mut s = Session::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("note"), b"original").unwrap();
        let reply = s.run(json!({"rollback":true, "root":root, "params":{"png":root.join("new.png")}, "code":r#"
            fs.write('note', 'first');
            fs.write('note', 'second');
            fs.write_bytes('sub/data', new Uint8Array([255, 1]));
            D.images.new('Probe', 4, 4);
            await ba.image.save({image:'Probe', path:params.png});
            return [fs.read('note'), fs.read_bytes('sub/data')[0], fs.exists('new.png'), 'x'.repeat(34000)];
        "#}));
        let result: Value =
            serde_json::from_slice(&fs::read(reply["result_file"].as_str().unwrap()).unwrap())
                .unwrap();
        assert_eq!(result, json!(["second", 255, true, "x".repeat(34000)]));
        assert!(reply.get("files").is_none(), "{reply}");
        assert_eq!(fs::read(root.join("note")).unwrap(), b"original");
        assert!(!root.join("sub").exists());
        assert!(!root.join("new.png").exists());
        assert!(s.state.file_run.is_none());
        assert!(!s.state.scratch_dir.join("file-preimages").exists());
        let err = s.call("script.run", json!({
            "root":root, "rollback":true,
            "code":"fs.write('note', 'temporary'); C.scene.frame_current = 4; throw Error('probe failed');"
        })).unwrap_err();
        assert!(err.message.contains("probe failed"), "{err:?}");
        assert_eq!(err.details.unwrap()["rolled_back"], true);
        assert_eq!(fs::read(root.join("note")).unwrap(), b"original");
    });
}

#[test]
fn incompatible_options_and_untracked_outputs_are_refused() {
    shared_engine(|engine| {
        let mut s = Session::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for mut params in [json!({"atomic":false}), json!({"post":{"inspect":{}}})] {
            params["rollback"] = json!(true);
            params["code"] = json!("throw Error('must not run');");
            let err = s.call("script.run", params).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
            assert!(err.message.contains("rollback:true"), "{err:?}");
        }
        for code in [
            "await ba.session.save({path:params.path});",
            "await ba.session.shutdown({});",
            "await ba.session.ping({init_gpu:true});",
            "await ba.snapshot.save({name:'probe'});",
            "await ba.config.set({log_level:'debug',persist:false});",
            "await ba.render.frame({path:params.path});",
            "await ba.asset.export({path:params.path});",
            "await ba.bake.physics({});",
            "await ba.fluid.solve({scene:'blood'});",
            "bpy.ops.wm.obj_export({filepath:params.path});",
            "bpy.ops.wm.save_as_mainfile({filepath:params.path});",
            "D.images.new('Image', 4, 4).save_render(params.path);",
        ] {
            let err = s
                .call(
                    "script.run",
                    json!({"code":code, "rollback":true, "root":root,
                        "params":{"path":root.join("out.blend")}}),
                )
                .unwrap_err();
            assert!(err.message.contains("rollback:true"), "{code}: {err:?}");
            assert!(!s.state.shutdown_requested);
            assert!(s.state.snapshots.is_empty());
            assert_eq!(fs::read_dir(root).unwrap().count(), 0);
        }
    });
}

#[cfg(unix)]
#[test]
fn failed_file_restore_cannot_report_success() {
    shared_engine(|engine| {
        let mut s = Session::new(engine);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = root.join("data.png");
        fs::write(&path, b"original").unwrap();
        fs::hard_link(&path, root.join("alias")).unwrap();
        // The image writer doesn't use the in-place copy hook; only restoration will.
        s.run(json!({"code":"D.images.new('Source', 4, 4); return null;"}));
        ba_commands::file_rollback::fail_next_in_place_copy();
        let err = s
            .call(
                "script.run",
                json!({"rollback":true, "params":{"path":path},
                    "code":"await ba.image.save({image:'Source', path:params.path}); return 42;"}),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        let details = err.details.unwrap();
        let row = &details["files"]["not_restored"][0];
        assert_eq!(row["path"], json!(path), "{details}");
        assert_eq!(
            fs::read(row["kept"].as_str().unwrap()).unwrap(),
            b"original"
        );
    });
}
