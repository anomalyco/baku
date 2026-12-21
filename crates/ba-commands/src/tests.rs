//! The registry on the native engine: every command of the spec is served, a failed command
//! leaves the session as it found it, and a program reaches the session's commands, files and
//! journal through `script.run`.

use crate::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{NativeEngine, ResetSpec};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Session {
    engine: NativeEngine,
    state: SessionState,
    config: BaConfig,
    specs: SpecRegistry,
    reg: HandlerRegistry,
    dir: tempfile::TempDir,
}

impl Session {
    /// Blender's factory scene: Cube, Camera and Light.
    fn factory() -> Self {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .expect("reset scene");
        let id = format!(
            "registry-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            engine: NativeEngine::from_bytes(&bytes).expect("native engine"),
            state: SessionState::new(id),
            config: BaConfig::default(),
            specs: SpecRegistry::load_all(),
            reg: HandlerRegistry::new(),
            dir: tempfile::tempdir().expect("temp dir"),
        }
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.reg.dispatch(
            cmd,
            &params,
            &mut self.engine,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params)
            .unwrap_or_else(|e| panic!("{cmd} failed: {:?} {} {:?}", e.code, e.message, e.details))
    }

    fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.call(cmd, params) {
            Ok(value) => panic!("{cmd} succeeded: {value:#}"),
            Err(error) => error,
        }
    }

    /// The real path of this session's private directory, as a program's root.
    fn root(&self) -> std::path::PathBuf {
        self.dir.path().canonicalize().expect("temp dir")
    }

    fn cube_x(&self) -> f64 {
        let location = crate::shots::rna_value(&self.engine, "data.objects[\"Cube\"].location");
        location.expect("location")[0].as_f64().expect("x")
    }
}

#[test]
fn every_command_of_the_spec_has_a_handler() {
    let specs = SpecRegistry::load_all();
    assert_eq!(HandlerRegistry::new().names(), specs.names());
    for name in crate::handlers::physics::script_functions() {
        assert!(specs.get(name).is_none(), "{name} is a command");
    }
}

fn moved_then_failed(ctx: &mut CommandContext<'_>, _params: &Value) -> Result<Value, CommandError> {
    let cube = ctx
        .engine
        .find(ba_core::dom::Kind::Object, "Cube")
        .expect("Cube");
    ctx.engine
        .set_vec(cube, "location", &[4., 0., 0.])
        .expect("write");
    Err(CommandError::new(ErrorCode::InvalidState, "after the edit"))
}

#[test]
fn a_failed_command_leaves_the_scene_and_the_dirty_flag() {
    let mut s = Session::factory();
    // camera.fit writes the scene, so the registry marks the session dirty before the handler.
    s.reg.register("camera.fit", moved_then_failed);
    let bytes = s.engine.exact_save().to_vec();
    let count = s.state.command_count;
    let error = s.err("camera.fit", json!({}));
    assert_eq!(error.message, "after the edit");
    assert_eq!(s.engine.exact_save(), bytes.as_slice());
    assert!(!s.state.dirty);
    assert_eq!(s.state.command_count, count);
    assert_eq!(s.cube_x(), 0.0);
}

#[test]
fn a_command_writes_through_the_sessions_journal() {
    let mut s = Session::factory();
    let path = s.dir.path().join("scene.glb");
    let path = path.to_string_lossy().into_owned();
    s.ok("export.glb", json!({"path": path}));
    assert!(std::path::Path::new(&path).is_file());
    // Without a restore point nothing is kept.
    assert!(s.state.files.is_empty());
    // A snapshot is a restore point for the files the session writes after it.
    s.ok("snapshot.save", json!({"name": "before"}));
    let point = s.state.latest_file_point().expect("a restore point");
    assert!(!s.state.files.touched_since(point));
    s.ok("export.glb", json!({"path": path}));
    assert!(s.state.files.touched_since(point));
}

#[test]
fn loading_a_scene_stamps_the_files_it_reads() {
    let mut s = Session::factory();
    let library = s.dir.path().join("library.blend");
    let library = library.to_string_lossy().into_owned();
    s.ok("session.save", json!({"path": library}));
    s.ok("session.reset", json!({}));
    assert!(s.state.inputs.library_receipts().is_empty());
    // A linked library is read at the load: its receipt is taken then, so a render of this
    // session verifies the file instead of refusing one it never saw.
    s.ok(
        "asset.load",
        json!({"path": library, "link": true, "datablocks": {"objects": ["Cube"]}}),
    );
    let receipts = s.state.inputs.library_receipts();
    assert_eq!(receipts.len(), 1, "{receipts:?}");
    assert!(receipts.values().all(Option::is_some), "{receipts:?}");
    s.state.inputs.verify_libraries().unwrap();

    // A scene that replaces this one starts from its own files.
    s.ok("session.reset", json!({}));
    assert!(s.state.inputs.library_receipts().is_empty());
    assert!(s.state.inputs.inspection_error().is_none());
}

#[cfg(feature = "script")]
mod script {
    use super::*;

    fn run(s: &mut Session, params: Value) -> Result<Value, CommandError> {
        s.call("script.run", params)
    }

    #[test]
    fn a_program_calls_the_sessions_commands_and_functions() {
        let mut s = Session::factory();
        let out = run(
            &mut s,
            json!({"code": "const scene = await ba.scene.inspect({}); const cube = await ba.scene.object_inspect({name: 'Cube'}); const presets = await ba.cloth.presets(); return [scene.objects.length, cube.name, Array.isArray(presets) && presets.length > 0, typeof ba.fluid.solve, typeof ba.rigid.solve, typeof ba.script, typeof ba.job];"}),
        )
        .unwrap();
        assert_eq!(
            out["result"],
            json!([
                3,
                "Cube",
                true,
                "function",
                "function",
                "undefined",
                "undefined"
            ])
        );
        // Reads only: nothing changed, nothing to save.
        assert!(out.get("changed").is_none(), "{out}");
        assert!(!s.state.dirty);
    }

    #[test]
    fn a_call_from_a_program_is_admitted_like_a_clients() {
        let mut s = Session::factory();
        let out = run(
            &mut s,
            json!({"code": "try { await ba.spatial.clearance({a: 'Cube'}); } catch (e) { return [e.code, e.command]; }"}),
        )
        .unwrap();
        assert_eq!(
            out["result"],
            json!(["VALIDATION_ERROR", "spatial.clearance"])
        );
    }

    #[test]
    fn the_dirty_flag_follows_what_the_program_left() {
        let mut s = Session::factory();
        let write = "D.objects.get('Cube').location = [2, 0, 0];";
        let out = run(&mut s, json!({"code": write})).unwrap();
        assert!(out.get("changed").is_some(), "{out}");
        assert!(s.state.dirty);
        assert_eq!(s.cube_x(), 2.0);

        // A save the program makes after its last write leaves the session clean.
        let file = s.dir.path().join("saved.blend");
        let file = file.to_string_lossy().replace('\\', "/");
        run(
            &mut s,
            json!({"code": format!("D.objects.get('Cube').location = [3, 0, 0]; await ba.session.save({{path: '{file}'}});")}),
        )
        .unwrap();
        assert!(!s.state.dirty);
        assert_eq!(s.cube_x(), 3.0);

        // A run that fails is put back whole, the flag included.
        let error = run(
            &mut s,
            json!({"code": format!("{write} throw new Error('boom');")}),
        )
        .unwrap_err();
        assert_eq!(error.details.as_ref().unwrap()["rolled_back"], true);
        assert!(!s.state.dirty);
        assert_eq!(s.cube_x(), 3.0);

        // Without atomic the write stays, and so the session has something to save.
        run(
            &mut s,
            json!({"atomic": false, "code": format!("{write} throw new Error('boom');")}),
        )
        .unwrap_err();
        assert!(s.state.dirty);
        assert_eq!(s.cube_x(), 2.0);
    }

    #[test]
    fn a_program_s_commands_write_under_its_root() {
        let mut s = Session::factory();
        let root = s.root();
        let out = run(
            &mut s,
            json!({"root": root, "code": "const made = await ba.export.glb({path: 'out/scene.glb'}); let refused; try { await ba.export.glb({path: '/outside.glb'}); } catch (e) { refused = e.code; } return [made.path, refused];"}),
        )
        .unwrap();
        let made = root.join("out/scene.glb");
        assert!(made.is_file(), "{out}");
        assert_eq!(out["result"][1], "VALIDATION_ERROR", "{out}");
        assert!(!std::path::Path::new("/outside.glb").exists());

        // A failed atomic run takes the files its commands wrote back with it.
        let error = run(
            &mut s,
            json!({"root": root, "code": "await ba.export.glb({path: 'gone.glb'}); throw new Error('boom');"}),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ScriptError);
        assert!(!root.join("gone.glb").exists());
        assert!(made.is_file());
    }

    #[test]
    fn opening_a_file_runs_the_blocks_it_registers() {
        let mut s = Session::factory();
        let file = s.dir.path().join("blocks.blend");
        let file = file.to_string_lossy().replace('\\', "/");
        run(
            &mut s,
            json!({"code": "const t = D.texts.new('move'); t.from_string(\"D.objects.get('Cube').location = [5, 0, 0];\"); t.use_module = true;"}),
        )
        .unwrap();
        s.ok("session.save", json!({"path": file}));
        s.ok("session.reset", json!({}));
        let plain = s.ok("session.open", json!({"path": file}));
        assert!(plain.get("scripts_ran").is_none(), "{plain}");
        assert_eq!(s.cube_x(), 0.0);
        let opened = s.ok("session.open", json!({"path": file, "run_scripts": true}));
        assert_eq!(opened["scripts_ran"], json!(["move"]));
        assert_eq!(opened["dirty"], true);
        assert!(s.state.dirty);
        assert_eq!(s.cube_x(), 5.0);
    }
    #[test]
    fn a_program_reads_the_specs_without_a_call() {
        let mut s = Session::factory();
        let out = run(
            &mut s,
            json!({"code": "const short = ba.describe('scene.inspect'); const full = ba.describe('cloth.solve', {full: true}); const found = ba.search('clearance'); let missing; try { ba.describe('scene.inspekt'); } catch (e) { missing = [e.code, e.command, e.details.nearest.includes('scene.inspect')]; } return [short.name, full.name, typeof full.params_schema, found.matches.some((m) => m.name === 'spatial.clearance'), missing];"}),
        )
        .unwrap();
        assert_eq!(
            out["result"],
            json!([
                "scene.inspect",
                "cloth.solve",
                "object",
                true,
                ["NOT_FOUND", "ba.describe", true]
            ])
        );
        assert!(!s.state.dirty);
    }

    #[test]
    fn the_file_operators_run_the_sessions_asset_commands() {
        let mut s = Session::factory();
        let root = s.root();
        let out = run(
            &mut s,
            json!({"root": root, "code": "const before = D.objects.length; const wrote = bpy.ops.export_scene.gltf({filepath: 'op/scene.glb', export_format: 'GLB'}); const read = bpy.ops.import_scene.gltf({filepath: 'op/scene.glb'}); let refused; try { bpy.ops.export_scene.gltf({filepath: 'op/other.glb', export_texture_dir: 'tex'}); } catch (e) { refused = [e.code, e.message.includes('export_texture_dir')]; } let outside; try { bpy.ops.export_scene.gltf({filepath: '/outside-the-root.glb'}); } catch (e) { outside = true; } return [wrote, read, D.objects.length > before, refused, outside];"}),
        )
        .unwrap();
        assert_eq!(
            out["result"],
            json!([
                ["FINISHED"],
                ["FINISHED"],
                true,
                ["VALIDATION_ERROR", true],
                true
            ]),
            "{out}"
        );
        assert!(root.join("op/scene.glb").is_file());
        assert!(!root.join("op/other.glb").exists());
        assert!(!std::path::Path::new("/outside-the-root.glb").exists());
        assert!(s.state.dirty);

        // A failed atomic run takes the operator's file back with it.
        run(
            &mut s,
            json!({"root": root, "code": "bpy.ops.export_scene.gltf({filepath: 'gone.glb'}); throw new Error('boom');"}),
        )
        .unwrap_err();
        assert!(!root.join("gone.glb").exists());
    }

    #[test]
    fn post_save_publishes_a_copy_and_leaves_the_session_where_it_was() {
        let mut s = Session::factory();
        let root = s.root();
        let home = root.join("home.blend");
        s.ok("session.save", json!({"path": home}));
        let out = run(
            &mut s,
            json!({"root": root, "code": "D.objects.get('Cube').location = [6, 0, 0];", "post": {"save": root.join("takes/one.blend")}}),
        )
        .unwrap();
        let published = root.join("takes/one.blend");
        assert!(published.is_file(), "{out}");
        assert!(out["post"].get("error").is_none(), "{out}");
        // The session still edits its own file, with the program's write unsaved in it.
        assert_eq!(
            std::path::Path::new(&s.engine.file_path())
                .canonicalize()
                .unwrap(),
            home.canonicalize().unwrap()
        );
        assert!(s.state.dirty);
        assert!(!s.state.staging_save);
        // The copy holds the edit.
        s.ok("session.open", json!({"path": published}));
        assert_eq!(s.cube_x(), 6.0);
    }
    #[test]
    fn a_program_with_roots_names_no_file_outside_them() {
        let mut s = Session::factory();
        let root = s.root();
        let elsewhere = tempfile::tempdir().unwrap();
        let outside = elsewhere.path().canonicalize().unwrap();
        std::fs::write(outside.join("in.png"), b"not read").unwrap();
        std::fs::write(outside.join("base.json"), b"{}").unwrap();
        let out = run(
            &mut s,
            json!({"root": root, "params": {"out": outside}, "code": "const out = params.out; const tries = { assets_read: () => ba.image.stats({path: out + '/in.png'}), assets_write: () => ba.export.glb({path: out + '/x.glb'}), physics_write: () => ba.bake.maps({low: 'Cube', high: 'Cube', directory: out + '/maps'}), core_read: () => ba.scene.lint({baseline: out + '/base.json'}), core_write: () => ba.mesh.compare({a: 'Cube', b: 'Cube', heatmap_out: out + '/heat.png'}), core_dir: () => ba.scene.lint({crops: out + '/crops'}), fit_read: () => ba.camera.fit({reference: out + '/in.png', render: out + '/in.png'}), render_read: () => ba.render.frame({reference: out + '/in.png'}), render_write: () => ba.render.frame({path: out + '/frame.png'}), sequence_dir: () => ba.render.sequence({out_dir: out + '/frames'}), sheet_rows: () => ba.render.contact_sheet({images: [{path: out + '/in.png', frame: 1}], path: 'sheet.png'}) }; const got = {}; for (const [name, call] of Object.entries(tries)) { try { await call(); got[name] = 'ran'; } catch (e) { got[name] = [e.code, e.message.includes('outside')]; } } return got;"}),
        )
        .unwrap();
        let refused = json!(["VALIDATION_ERROR", true]);
        for (name, got) in out["result"].as_object().expect("a row per call") {
            assert_eq!(*got, refused, "{name}: {out}");
        }
        assert_eq!(out["result"].as_object().unwrap().len(), 11);
        let mut left: Vec<_> = std::fs::read_dir(&outside)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        left.sort();
        assert_eq!(left, ["base.json", "in.png"]);

        // Under the root the same parameters name files: a relative path is taken there.
        let out = run(
            &mut s,
            json!({"root": root, "code": "await ba.scene.lint({save_baseline: 'lint/base.json'}); await ba.scene.lint({baseline: 'lint/base.json'}); return true;"}),
        )
        .unwrap();
        assert_eq!(out["result"], true, "{out}");
        assert!(root.join("lint/base.json").is_file());

        // Saving is the session's, wherever the file goes.
        let saved = outside.join("saved.blend");
        run(
            &mut s,
            json!({"root": root, "params": {"path": saved}, "code": "await ba.session.save({path: params.path, copy: true});"}),
        )
        .unwrap();
        assert!(saved.is_file());
    }

    #[test]
    fn every_path_parameter_is_classified_for_a_program() {
        for (cmd, key) in crate::PATH_PARAMS {
            assert!(
                crate::handlers::script::path_use(cmd, key).is_some(),
                "{cmd} {key}: say in handlers::script::path_use how a program's path is confined"
            );
        }
    }
    #[test]
    fn a_rollback_restamps_the_render_inputs_it_put_back() {
        let mut s = Session::factory();
        let root = s.root();
        let texture = root.join("wood.png");
        std::fs::write(&texture, "as the session read it").unwrap();
        s.state.inputs.loaded(&texture);
        s.state.inputs.verify().unwrap();
        // The run replaces the file and fails: the file is put back, with a new time.
        std::thread::sleep(std::time::Duration::from_millis(20));
        run(
            &mut s,
            json!({"root": root, "code": "fs.write('wood.png', 'changed by the run, longer'); throw new Error('boom');"}),
        )
        .unwrap_err();
        assert_eq!(
            std::fs::read_to_string(&texture).unwrap(),
            "as the session read it"
        );
        // What was put back is what the session read: a render does not refuse it as changed.
        s.state.inputs.verify().unwrap();
    }
    #[test]
    fn no_post_step_writes_the_extension_lockfile_or_store() {
        let mut s = Session::factory();
        let root = s.root();
        let lock = root.join(ba_ext::LOCKFILE_NAME);
        std::fs::write(&lock, "{\"pinned\": true}\n").unwrap();
        std::fs::hard_link(&lock, root.join("notes.jsonl")).unwrap();
        let store = root.join(".baku/extensions");
        std::fs::create_dir_all(&store).unwrap();
        let edit = "D.objects.get('Cube').location = [8, 0, 0];";
        let entry = json!({"round": 1});
        for (step, post) in [
            (
                "log",
                json!({"log": {"path": ba_ext::LOCKFILE_NAME, "entry": entry}}),
            ),
            // The lockfile under another name: a hard link to it.
            (
                "log",
                json!({"log": {"path": "notes.jsonl", "entry": entry}}),
            ),
            (
                "log",
                json!({"log": {"path": ".baku/extensions/log.jsonl", "entry": entry}}),
            ),
            ("save", json!({"save": store.join("take.blend")})),
            (
                "preview",
                json!({"preview": {"path": store.join("take.png")}}),
            ),
            // Staged beside a saved copy, and on its own.
            (
                "preview",
                json!({"save": root.join("take.blend"), "preview": {"path": store.join("take.png")}}),
            ),
        ] {
            let error = run(&mut s, json!({"root": root, "code": edit, "post": post})).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{step}: {error:?}");
            assert!(
                error.message.starts_with(&format!("post.{step}"))
                    && error.message.contains("read-only to scripts"),
                "{step}: {}",
                error.message
            );
            // Refused before the program ran: the edit was not made.
            assert_eq!(s.cube_x(), 0.0, "{step}");
        }
        assert_eq!(
            std::fs::read_to_string(&lock).unwrap(),
            "{\"pinned\": true}\n"
        );
        assert_eq!(std::fs::read_dir(&store).unwrap().count(), 0);

        // A row beside them is appended as before.
        let out = run(
            &mut s,
            json!({"root": root, "code": edit, "post": {"log": {"path": "takes.jsonl", "entry": entry}}}),
        )
        .unwrap();
        assert!(out["post"].get("error").is_none(), "{out}");
        assert!(root.join("takes.jsonl").is_file());
    }
    /// The post steps of a request, each with a destination that leads to the extension
    /// lockfile or store by `how`.
    #[cfg(unix)]
    fn redirected_posts(root: &std::path::Path) -> Vec<(&'static str, &'static str, Value)> {
        let entry = json!({"round": 1});
        let take = root.join("take.blend");
        let mut posts = Vec::new();
        for (how, image, blend, log) in [
            // A link to the lockfile, where a file is expected.
            ("file link", "to-lock.png", "to-lock.blend", "to-lock.jsonl"),
            // A link to the store, where a directory is expected.
            (
                "directory link",
                "to-store/take.png",
                "to-store/take.blend",
                "to-store/log.jsonl",
            ),
            // A name without an extension, whose suffixed file is the lockfile under another
            // name; a save and a log take their names as given.
            ("hard link", "linked", "linked.blend", "linked.jsonl"),
        ] {
            posts.push((
                "preview",
                how,
                json!({"preview": {"path": root.join(image)}}),
            ));
            posts.push((
                "preview",
                how,
                json!({"save": take, "preview": {"path": root.join(image)}}),
            ));
            posts.push(("save", how, json!({"save": root.join(blend)})));
            posts.push(("log", how, json!({"log": {"path": log, "entry": entry}})));
        }
        posts
    }

    #[cfg(unix)]
    #[test]
    fn no_post_step_follows_a_link_to_the_extension_lockfile_or_store() {
        use std::os::unix::fs::symlink;
        let mut s = Session::factory();
        let root = s.root();
        let lock = root.join(ba_ext::LOCKFILE_NAME);
        let pinned = "{\"pinned\": true}\n";
        std::fs::write(&lock, pinned).unwrap();
        let store = root.join(".baku/extensions");
        std::fs::create_dir_all(&store).unwrap();
        for name in ["to-lock.png", "to-lock.blend", "to-lock.jsonl"] {
            symlink(&lock, root.join(name)).unwrap();
        }
        symlink(&store, root.join("to-store")).unwrap();
        for name in [
            "linked.png",
            "linked.jpg",
            "linked.exr",
            "linked.blend",
            "linked.jsonl",
        ] {
            std::fs::hard_link(&lock, root.join(name)).unwrap();
        }
        let edit = "D.objects.get('Cube').location = [8, 0, 0];";
        for (step, how, post) in redirected_posts(&root) {
            let error = run(&mut s, json!({"root": root, "code": edit, "post": post}))
                .expect_err(&format!("{step} through a {how}"));
            assert!(
                error.message.starts_with(&format!("post.{step}")),
                "{step} through a {how}: {}",
                error.message
            );
            // Refused before the program ran: the edit was not made.
            assert_eq!(s.cube_x(), 0.0, "{step} through a {how}");
            assert_eq!(
                std::fs::read_to_string(&lock).unwrap(),
                pinned,
                "{step} {how}"
            );
            assert_eq!(
                std::fs::read_dir(&store).unwrap().count(),
                0,
                "{step} {how}"
            );
        }
        assert!(!root.join("take.blend").exists());
    }

    #[test]
    fn a_preview_on_its_own_is_rendered_to_the_path_it_names() {
        let mut s = Session::factory();
        let root = s.root();
        let out = run(
            &mut s,
            json!({"root": root, "code": "D.objects.get('Cube').location = [1, 0, 0];", "post": {"preview": {"path": root.join("views/take"), "preset": "workbench"}}}),
        )
        .unwrap();
        assert_eq!(s.cube_x(), 1.0);
        // The step was admitted and reached the renderer: where this machine has one the
        // image is there under the name render.frame gives it, and where it has none the
        // failure is the renderer's.
        match out["post"].get("error") {
            None => assert!(root.join("views/take.png").is_file(), "{out}"),
            Some(error) => {
                assert_eq!(error["failed"], "preview", "{out}");
                assert_ne!(error["code"], "VALIDATION_ERROR", "{out}");
            }
        }
    }
    #[test]
    fn a_name_inside_a_confined_folder_cannot_climb_out_of_it() {
        let mut s = Session::factory();
        let root = s.root();
        let lock = root.join(ba_ext::LOCKFILE_NAME);
        std::fs::write(&lock, "pinned").unwrap();
        let out = run(
            &mut s,
            json!({"root": root, "code": "const got = {}; for (const [name, video] of [['outside', '../../outside/escape.mp4'], ['lockfile', '../baku.extensions.lock'], ['inside', 'clip.mp4']]) { try { await ba.render.sequence({out_dir: 'frames', encode_mp4: video, frame_start: 1, frame_end: 1}); got[name] = 'ran'; } catch (e) { got[name] = [e.code, e.message.includes('outside'), e.message.includes('extension lockfile'), e.message.includes('encode_mp4')]; } } return got;"}),
        )
        .unwrap();
        let got = &out["result"];
        assert_eq!(
            got["outside"],
            json!(["VALIDATION_ERROR", true, false, false]),
            "{out}"
        );
        assert_eq!(
            got["lockfile"],
            json!(["VALIDATION_ERROR", false, true, false]),
            "{out}"
        );
        // A plain name is a file in the folder: the frames are rendered there, and the video
        // beside them where this machine has the movie codecs (the encoder says so if not).
        assert!(root.join("frames/frame_0001.png").is_file(), "{out}");
        let inside = &got["inside"];
        if inside == "ran" {
            assert!(root.join("frames/clip.mp4").is_file(), "{out}");
        } else {
            assert_eq!(
                json!([inside[1], inside[2], inside[3]]),
                json!([false, false, true]),
                "{out}"
            );
        }
        assert_eq!(std::fs::read_to_string(&lock).unwrap(), "pinned");
        assert!(!root.parent().unwrap().join("outside").exists());
    }
}
