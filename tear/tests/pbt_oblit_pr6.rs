//! P-OB-13..14: script.run on the native document engine.
//! Registered in ba-commands as well as the isolated Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "script"))]
#[test]
fn native_script_properties() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-commands",
                "--features",
                "script",
                "--test",
                "pbt_oblit_pr6"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "script")]
mod native {
    use ba_commands::native_script_ops::{
        CommandHost, FILE_SCRIPT_ALLOWED_ROOTS, FileTracking, PERMISSION_DENIED, Policy, RunFiles,
        ScriptOrigin, Session, handle_run, run_text_scripts,
    };
    use ba_core::dom::{Kind, NativeEngine, ResetSpec};
    use ba_protocol::{BaConfig, CommandError, ErrorCode};
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    const TRIALS: usize = 1024;

    /// A JSON array of numbers: 1 and 1.0 are the same coordinate.
    fn numbers(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("expected an array, got {value}"))
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect()
    }

    fn fixture() -> &'static [u8] {
        static DATA: OnceLock<Vec<u8>> = OnceLock::new();
        DATA.get_or_init(|| {
            ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap()
        })
    }

    /// A folder's real path as a program writes it: without Windows' verbatim prefix, which does
    /// not survive forward slashes.
    fn real(path: &Path) -> PathBuf {
        let path = path.canonicalize().unwrap();
        match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
            Some(plain) if !plain.starts_with("UNC") => PathBuf::from(plain),
            _ => path,
        }
    }

    /// A library holding the factory scene, shared by every case: nothing writes it.
    fn library() -> &'static str {
        static LIBRARY: OnceLock<(tempfile::TempDir, String)> = OnceLock::new();
        &LIBRARY
            .get_or_init(|| {
                let dir = tempfile::tempdir().unwrap();
                let path = real(dir.path()).join("lib.blend");
                NativeEngine::from_bytes(fixture())
                    .unwrap()
                    .save(&path)
                    .unwrap();
                let path = path.to_string_lossy().replace('\\', "/");
                (dir, path)
            })
            .1
    }

    /// Every case runs on its own engine; the cases share nothing but the fixture's bytes.
    fn cases(test: impl Fn(usize, u32) + Sync) {
        let lanes = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 8));
        std::thread::scope(|scope| {
            for lane in 0..lanes {
                let f = &test;
                scope.spawn(move || {
                    for i in (lane..TRIALS).step_by(lanes) {
                        let mut r = (i as u32).wrapping_add(0x9e37_79b9);
                        r ^= r << 13;
                        r ^= r >> 17;
                        r ^= r << 5;
                        let outcome =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i, r)));
                        if let Err(panic) = outcome {
                            eprintln!("case {i}, seed {r} failed");
                            std::panic::resume_unwind(panic);
                        }
                    }
                });
            }
        });
    }

    /// The session's commands as a program reaches them, recorded. `scene.touch` moves the cube.
    struct Recorder {
        calls: Vec<String>,
        files: RunFiles,
    }

    /// A command under every root the closed profile opens, and under roots it does not.
    const COMMANDS: &[&str] = &[
        "animation.inspect",
        "asset.load",
        "bake.maps",
        "camera.project",
        "collection.list",
        "config.set",
        "inspect.scene",
        "job.list",
        "light.inspect",
        "material.inspect",
        "mesh.inspect",
        "modifier.list",
        "node.list",
        "object.inspect",
        "preferences.get",
        "render.frame",
        "rig.inspect",
        "scene.inspect",
        "scene.touch",
        "schema.search",
        "script.run",
        "session.save",
        "snapshot.save",
        "tasks.list",
    ];

    impl CommandHost for Recorder {
        fn commands(&self) -> Vec<String> {
            COMMANDS.iter().map(|name| (*name).to_owned()).collect()
        }

        fn writes_scene(&self, cmd: &str, _params: &Value) -> bool {
            cmd == "scene.touch"
        }

        fn dispatch(
            &mut self,
            engine: &mut NativeEngine,
            cmd: &str,
            params: Value,
        ) -> Result<Value, CommandError> {
            self.calls.push(cmd.to_owned());
            if cmd == "scene.touch" {
                let cube = engine.find(Kind::Object, "Cube")?;
                engine.set_vec(cube, "location", &[9., 9., 9.])?;
            }
            Ok(json!({"cmd": cmd, "params": params}))
        }

        fn files(&mut self) -> &mut dyn FileTracking {
            &mut self.files
        }
    }

    struct Bench {
        engine: NativeEngine,
        config: BaConfig,
        scratch: tempfile::TempDir,
        host: Recorder,
    }

    impl Bench {
        fn new() -> Self {
            let scratch = tempfile::tempdir().unwrap();
            let config = BaConfig::default();
            Self {
                engine: NativeEngine::from_bytes(fixture()).unwrap(),
                host: Recorder {
                    calls: Vec::new(),
                    files: RunFiles::new(scratch.path(), config.file_rollback_max_bytes),
                },
                config,
                scratch,
            }
        }

        fn session(&mut self) -> Session<'_> {
            Session {
                engine: &mut self.engine,
                config: &self.config,
                scratch_dir: self.scratch.path(),
                command_count: 1,
                commands: &mut self.host,
                cancel: None,
            }
        }

        fn request(&mut self, params: Value) -> Result<Value, CommandError> {
            handle_run(&mut self.session(), &params)
        }

        #[track_caller]
        fn result(&mut self, params: Value) -> Value {
            match self.request(params) {
                Ok(out) => out["result"].clone(),
                Err(error) => panic!("{}: {:?}", error.message, error.details),
            }
        }

        fn cube(&self) -> Value {
            let cube = self.engine.find(Kind::Object, "Cube").unwrap();
            self.engine.get_json(cube, "location").unwrap()
        }
    }

    /// The program of P-OB-13: edits through D and C, a mesh upload and its read back, mathutils,
    /// a library load, a frame change, then a return or a throw.
    const EDIT: &str = r#"
const ob = D.objects.get('Cube');
ob.location = params.location;
ob.location.y = params.y;
ob['trial'] = params.trial;
const made = await bulk.mesh_upload({
  object: 'Grid',
  positions: new Float32Array(params.positions),
  face_vertices: new Int32Array(params.face_vertices),
  face_sizes: new Uint32Array(params.face_sizes),
});
const read = await bulk.mesh_read({object: 'Grid', evaluated: false});
const a = Vector(params.a), b = Vector(params.b);
const lib = params.load ? D.libraries.load(params.library, {objects: ['Light'], link: params.link}) : null;
C.scene.frame_set(params.frame);
C.view_layer.update();
const out = {
  location: ob.location.toArray(),
  world: ob.matrix_world.to_translation().toArray(),
  trial: ob['trial'],
  objects: D.objects.length,
  made,
  vertices: read.positions.length / 3,
  corners: Array.from(read.face_vertices),
  sizes: Array.from(read.face_sizes),
  cross: a.cross(b).toArray(),
  dot: a.dot(b),
  sum: ob.location.add(a).toArray(),
  frame: C.scene.frame_current,
  loaded: lib === null ? null : [lib.objects[0].name, lib.objects[0].library === null],
};
if (params.fail) throw new Error('trial ' + params.trial);
return out;
"#;

    #[test]
    fn p_ob_13_script_edits_commit_or_roll_back_whole() {
        cases(|i, r| {
            let mut bench = Bench::new();
            let before = bench.engine.exact_save().to_vec();
            let graph = bench.engine.snapshot().root();
            // 0 commits, 1 throws at the end, 2 is a probe.
            let mode = i % 3;
            let (cols, rows) = (1 + (r % 4) as usize, 1 + ((r >> 2) % 3) as usize);
            let mut positions = Vec::new();
            for y in 0..=rows {
                for x in 0..=cols {
                    positions.extend([x as f32, y as f32, ((r >> 8) % 5) as f32 * 0.25]);
                }
            }
            let (mut corners, mut sizes) = (Vec::new(), Vec::new());
            for y in 0..rows {
                for x in 0..cols {
                    let at = |x: usize, y: usize| (y * (cols + 1) + x) as i32;
                    corners.extend([at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)]);
                    sizes.push(4);
                }
            }
            let small = |shift: u32| ((r >> shift) % 9) as i32 - 4;
            let a = [small(0), small(4), small(8)];
            let b = [small(12), small(16), small(20)];
            let location = [small(3) as f32 * 0.5, 0.0, small(11) as f32 * 0.25];
            let y = small(7) as f32 * 0.125;
            let frame = 1 + (r % 240) as i32;
            let link = r & 1 == 1;
            let load = mode != 2;
            let params = json!({
                "location": location, "y": y, "trial": i, "positions": positions,
                "face_vertices": corners, "face_sizes": sizes, "a": a, "b": b,
                "library": library(), "link": link, "load": load, "frame": frame,
                "fail": mode == 1,
            });
            let outcome = bench.request(json!({
                "code": EDIT, "params": params, "rollback": mode == 2,
            }));
            let vertices = (cols + 1) * (rows + 1);
            let moved = [location[0], y, location[2]].map(f64::from);
            if mode == 1 {
                let error = outcome.expect_err("the program throws");
                assert_eq!(error.code, ErrorCode::ScriptError);
                assert!(error.message.ends_with(&format!("Error: trial {i}")));
                assert_eq!(error.details.unwrap()["rolled_back"], true);
            } else {
                let out = outcome.unwrap_or_else(|e| panic!("{}: {:?}", e.message, e.details));
                let seen = &out["result"];
                assert_eq!(numbers(&seen["location"]), moved);
                assert_eq!(numbers(&seen["world"]), moved);
                assert_eq!(seen["trial"], i);
                assert_eq!(seen["objects"], if load { 5 } else { 4 });
                assert_eq!(
                    seen["made"],
                    json!({"object": "Grid", "vertices": vertices, "polygons": sizes.len()})
                );
                assert_eq!(seen["vertices"], vertices);
                assert_eq!(seen["corners"], json!(corners));
                assert_eq!(seen["sizes"], json!(sizes));
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                assert_eq!(seen["cross"], json!(cross));
                assert_eq!(seen["dot"], a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
                let sum: Vec<f64> = (0..3).map(|k| moved[k] + f64::from(a[k])).collect();
                assert_eq!(numbers(&seen["sum"]), sum);
                assert_eq!(seen["frame"], frame);
                if load {
                    // An appended copy is renamed beside the local light; a linked one keeps its
                    // name and its library.
                    let name = if link { "Light" } else { "Light.001" };
                    assert_eq!(seen["loaded"], json!([name, !link]));
                }
                if mode == 2 {
                    assert!(out.get("changed").is_none() && out.get("files").is_none());
                } else {
                    let added = &out["changed"]["objects"]["added_names"];
                    assert!(
                        added.as_array().unwrap().contains(&json!("Grid")),
                        "{added}"
                    );
                    assert_eq!(out["changed"]["objects"]["changed_names"], json!(["Cube"]));
                }
            }
            if mode == 0 {
                // What the program saw is what the document holds, and a reopen holds it too.
                assert_eq!(numbers(&bench.cube()), moved);
                assert_eq!(bench.engine.frame(), frame);
                let reopened = NativeEngine::from_bytes(bench.engine.exact_save()).unwrap();
                let grid = reopened.find(Kind::Object, "Grid").unwrap();
                let mesh = reopened.mesh_read(grid).unwrap();
                assert_eq!(mesh.positions.len(), vertices);
                assert_eq!(mesh.corner_verts, corners);
                let cube = reopened.find(Kind::Object, "Cube").unwrap();
                assert_eq!(
                    numbers(&reopened.get_json(cube, "location").unwrap()),
                    moved
                );
                assert_eq!(reopened.idprop_get(cube, "trial").unwrap(), json!(i));
                assert_eq!(reopened.items(Kind::Library).len(), usize::from(link));
            } else {
                // Thrown or probed: not one byte of the document moved, nor its evaluated graph.
                assert_eq!(bench.engine.exact_save(), before);
                assert_eq!(bench.engine.snapshot().root(), graph);
                assert!(bench.engine.find(Kind::Object, "Grid").is_err());
                assert_eq!(bench.engine.frame(), 1);
            }
        });
    }

    /// The independent model of the closed profile: the roots a file's program may call.
    const OPEN_ROOTS: &[&str] = &[
        "animation",
        "bulk",
        "camera",
        "collection",
        "inspect",
        "light",
        "material",
        "mesh",
        "modifier",
        "node",
        "object",
        "rig",
        "scene",
        "schema",
    ];

    /// The program of the confinement check, with its inputs in `P`: a file's registered block
    /// is given no params. It leaves its report on the cube, the one place every origin may
    /// write.
    const CONFINED: &str = r#"
const [group, name] = P.command.split('.');
let command = 'absent';
if (ba[group] !== undefined && typeof ba[group][name] === 'function') {
  try { await ba[group][name]({}); command = 'ran'; }
  catch (e) { command = String(e.message).includes('PERMISSION_DENIED') ? 'denied' : 'failed'; }
}
const [og, on] = P.operator.split('.');
let operator;
try { bpy.ops[og][on](); operator = 'ran'; }
catch (e) { operator = String(e.message).includes('PERMISSION_DENIED') ? 'denied' : e.code; }
let library;
try { D.libraries.load(P.library); library = 'ran'; }
catch (e) { library = String(e.message).includes('PERMISSION_DENIED') ? 'denied' : 'failed'; }
let file;
try { fs.write('made.txt', 'x'); file = 'ran'; }
catch (e) { file = 'refused'; }
D.objects.get('Cube')['report'] = JSON.stringify({command, operator, library, file, names: Object.keys(ba).sort(), trial: P.trial});
"#;

    const OPERATORS: &[(&str, bool)] = &[
        ("wm.save_mainfile", false),
        ("wm.open_mainfile", false),
        ("wm.read_homefile", false),
        ("wm.save_userpref", false),
        ("wm.recover_last_session", false),
        ("render.render", false),
        ("render.opengl", false),
        ("bake.maps", false),
        ("object.bake", false),
        ("ptcache.bake_all", false),
        ("export_scene.gltf", false),
        ("wm.obj_export", false),
        ("object.select_all", true),
        ("mesh.primitive_cube_add", true),
    ];

    /// The lexical walk the jail must agree with: a path that climbs above the root, goes
    /// through the link out of it, or names a place outside it is refused; any other lands
    /// under the root.
    fn lands(path: &str, root: &Path) -> Option<PathBuf> {
        let relative = if Path::new(path).is_absolute() {
            Path::new(path).strip_prefix(root).ok()?.to_owned()
        } else {
            PathBuf::from(path)
        };
        let mut at = Vec::new();
        for part in relative.to_string_lossy().replace('\\', "/").split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    at.pop()?;
                }
                name => at.push(name.to_owned()),
            }
        }
        // The root's own `up` is a link to the directory above it.
        if cfg!(unix) && at.first().is_some_and(|first| first == "up") {
            return None;
        }
        Some(
            at.iter()
                .fold(root.to_owned(), |path, part| path.join(part)),
        )
    }

    const WRITES: &str = r#"
return params.paths.map((path) => {
  let write, read, seen;
  try { fs.write(path, 'trial ' + params.trial); write = true; } catch (e) { write = String(e.message); }
  try { read = fs.read(path) === 'trial ' + params.trial; } catch (e) { read = String(e.message); }
  try { seen = fs.exists(path); } catch (e) { seen = String(e.message); }
  return [write, read, seen];
});
"#;

    const BAD_WRITES: &[(&str, &str)] = &[
        (
            "D.objects.get('Cube').location = new Array(params.n).fill(1);",
            "RNA_VALUE",
        ),
        (
            "const v = [1, 2, 3]; v[params.n % 3] = params.n % 2 ? NaN : -Infinity; D.objects.get('Cube').scale = v;",
            "RNA_VALUE",
        ),
        (
            "D.objects.get('Cube').location[params.n % 3] = NaN;",
            "RNA_VALUE",
        ),
        ("C.scene.render.engine = 'ENGINE_' + params.n;", "RNA_VALUE"),
        (
            "D.objects.get('Cube').rotation_mode = 'ORDER_' + params.n;",
            "RNA_VALUE",
        ),
        ("C.scene.render.resolution_x = params.n % 4;", "RNA_RANGE"),
        (
            "C.scene.render.resolution_y = 65537 + params.n;",
            "RNA_RANGE",
        ),
        (
            "D.objects.get('Camera').data.lens = -params.n;",
            "RNA_RANGE",
        ),
        ("C.scene.frame_set(1048575 + params.n);", "RNA_RANGE"),
        (
            "D.materials.new('M').roughness = 1.5 + params.n;",
            "RNA_RANGE",
        ),
        ("D.objects.get('Cube').type = 'EMPTY';", "RNA_READ_ONLY"),
        (
            "D.objects.get('Cube').matrix_world = Matrix.Identity(4);",
            "RNA_READ_ONLY",
        ),
        ("C.scene = D.scenes.get('Scene');", "RNA_READ_ONLY"),
        (
            "D.objects.get('Cube')['typo' + params.n] = D.objects.get('Camera');",
            "RNA_TYPE",
        ),
        ("D.objects.get('Cube').typo = params.n;", "RNA_TYPE"),
        ("C.scene.render.typo = params.n;", "RNA_TYPE"),
        (
            "const ob = D.objects.get('Cube'); ob.driver_add('location', params.n % 3); ob.location = [1, 2, 3];",
            "RNA_DRIVEN",
        ),
        (
            "const ob = D.objects.get('Light'); ob.driver_add('scale', params.n % 3); ob.keyframe_insert('scale', {frame: params.n});",
            "RNA_DRIVEN",
        ),
        (
            "const ob = D.objects.get('Cube'); D.objects.remove(ob); ob.location = [1, 2, 3];",
            "RNA_REMOVED",
        ),
        (
            "const me = D.meshes.new('Gone'); D.meshes.remove(me); me.from_pydata([[0, 0, 0]], [], []);",
            "RNA_REMOVED",
        ),
        (
            "const ob = D.libraries.load(params.library, {objects: ['Cube'], link: true}).objects[0]; ob.location = [params.n, 0, 0];",
            "RNA_LINKED",
        ),
        (
            "const ob = D.libraries.load(params.library, {objects: ['Camera'], link: true}).objects[0]; ob.data.lens = 50 + params.n;",
            "RNA_LINKED",
        ),
    ];

    const KEYS: &str = r#"
const ob = D.objects.get('Cube');
for (const [frame, value] of params.keys) {
  ob.location = [value, -value, value / 2];
  ob.keyframe_insert('location', {frame});
}
if (params.scale >= 0) ob.keyframe_insert('scale', {index: params.scale, frame: params.keys[0][0]});
const action = ob.animation_data.action;
const layer = action.layers.get(0), strip = layer.strips.get(0), bag = strip.channelbags.get(0);
const at = [];
for (const [frame] of params.keys) {
  C.scene.frame_set(frame);
  at.push(ob.matrix_world.to_translation().toArray());
}
const removed = ob.keyframe_delete('location', {index: 1, frame: params.keys[0][0]});
if (params.fail) throw new Error('trial');
return {
  action: action.name, actions: D.actions.keys(), slots: action.slots.length, slot: action.slots.get(0).name,
  layers: action.layers.length, strips: layer.strips.length, bags: strip.channelbags.length,
  curves: bag.fcurves.length, flat: action.fcurves.length, at, removed,
};
"#;

    #[test]
    fn p_ob_14_confinement_jail_loud_writes_and_action_slots() {
        cases(|i, r| {
            // A program the file carries reaches the closed profile and nothing else.
            let command = COMMANDS[(r as usize) % COMMANDS.len()];
            let (operator, scene_operator) = OPERATORS[(r as usize >> 4) % OPERATORS.len()];
            let root_of = command.split('.').next().unwrap();
            let open = OPEN_ROOTS.contains(&root_of);
            assert_eq!(open, FILE_SCRIPT_ALLOWED_ROOTS.contains(&root_of));
            for origin in [ScriptOrigin::BlendText, ScriptOrigin::BlendAutoRun] {
                assert_eq!(origin.permits_command(command), open, "{command}");
                let policy = Policy {
                    origin,
                    rollback: false,
                    root: None,
                };
                match policy.command_refusal(command) {
                    Some(error) => {
                        assert!(!open, "{command}");
                        assert_eq!(error.details.unwrap()["code"], PERMISSION_DENIED);
                    }
                    None => assert!(open, "{command}"),
                }
                assert_eq!(
                    policy.operator_refusal(operator, None).is_none(),
                    scene_operator
                );
            }
            assert!(ScriptOrigin::Caller.permits_command(command));
            let inputs = json!({
                "command": command, "operator": operator, "library": library(), "trial": i,
            });
            let source = format!("const P = {inputs};\n{CONFINED}");
            let listed = !matches!(root_of, "script" | "job");
            // The caller's own program, a Text block the caller names, a block the file registers.
            for origin in 0..3 {
                let confined = origin != 0;
                let mut bench = Bench::new();
                let before = bench.engine.exact_save().to_vec();
                match origin {
                    0 => {
                        bench.result(json!({"code": source}));
                    }
                    _ => {
                        bench.result(json!({
                            "code": "const t = D.texts.new('carried'); t.from_string(params.source); t.use_module = params.register;",
                            "params": {"source": source, "register": origin == 2},
                        }));
                        if origin == 1 {
                            bench.result(json!({"text": "carried"}));
                        } else {
                            let ran = run_text_scripts(&mut bench.session(), &json!({})).unwrap();
                            assert_eq!(ran, ["carried"]);
                        }
                    }
                }
                let cube = bench.engine.find(Kind::Object, "Cube").unwrap();
                let report = bench.engine.idprop_get(cube, "report").unwrap();
                let seen: Value = serde_json::from_str(report.as_str().unwrap()).unwrap();
                assert_eq!(seen["trial"], i);
                let dispatched = bench.host.calls.iter().filter(|c| *c == command).count();
                let expected = match (confined, open, listed) {
                    (true, true, _) | (false, _, true) => "ran",
                    _ => "absent",
                };
                assert_eq!(seen["command"], expected, "{command}");
                assert_eq!(dispatched, usize::from(expected == "ran"), "{command}");
                for name in seen["names"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_str)
                {
                    assert!(
                        !confined || name == "bulk" || OPEN_ROOTS.contains(&name),
                        "{name}"
                    );
                    assert!(!matches!(name, "script" | "job"));
                }
                let operator_seen = match (confined, scene_operator) {
                    (_, true) => "ran",
                    (true, false) => "denied",
                    // A file operator the session serves reaches its writer, which wants a path.
                    (false, false) if operator == "export_scene.gltf" => "VALIDATION_ERROR",
                    (false, false) => "RNA_ERROR",
                };
                assert_eq!(seen["operator"], operator_seen, "{operator}");
                assert_eq!(seen["library"], if confined { "denied" } else { "ran" });
                assert_eq!(seen["file"], "refused");
                assert_ne!(bench.engine.exact_save(), before);
            }

            // fs stays under its root, whatever the path spells.
            let outside = tempfile::tempdir().unwrap();
            let base = real(outside.path());
            let root = base.join("root");
            std::fs::create_dir(&root).unwrap();
            std::fs::write(base.join("sentinel.txt"), "outside").unwrap();
            let linked = cfg!(unix);
            #[cfg(unix)]
            std::os::unix::fs::symlink(&base, root.join("up")).unwrap();
            let parts = ["d1", "d2", ".", "..", "..", "up"];
            let mut state = r;
            let mut next = |bound: usize| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as usize % bound
            };
            let mut paths = Vec::new();
            for k in 0..4 {
                let mut path = String::new();
                for _ in 0..next(5) {
                    let part = parts[next(if linked { parts.len() } else { parts.len() - 1 })];
                    path.push_str(part);
                    path.push('/');
                }
                path.push_str(&format!("f{k}.txt"));
                paths.push(path);
            }
            let slashes = |path: PathBuf| path.to_string_lossy().replace('\\', "/");
            paths.push(slashes(base.join(format!("escape{i}.txt"))));
            paths.push(slashes(root.join("d1").join("absolute.txt")));
            paths.push(format!("{}/../sentinel.txt", slashes(root.clone())));
            let mut bench = Bench::new();
            let seen = bench.result(json!({
                "code": WRITES, "root": root, "params": {"paths": paths, "trial": i},
            }));
            for (path, outcome) in paths.iter().zip(seen.as_array().unwrap()) {
                match lands(path, &root) {
                    Some(target) => {
                        assert_eq!(outcome, &json!([true, true, true]), "{path}");
                        assert_eq!(
                            std::fs::read_to_string(&target).unwrap(),
                            format!("trial {i}"),
                            "{path}"
                        );
                        assert!(real(&target).starts_with(&root), "{path}");
                    }
                    // Refused to write, to read and to see: each on its own.
                    None => assert!(
                        outcome[0].is_string() && outcome[1].is_string() && outcome[2] != true,
                        "{path} was reached: {outcome}"
                    ),
                }
            }
            let mut entries: Vec<String> = std::fs::read_dir(&base)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            entries.sort();
            assert_eq!(entries, ["root", "sentinel.txt"]);
            assert_eq!(
                std::fs::read_to_string(base.join("sentinel.txt")).unwrap(),
                "outside"
            );

            // A bad write fails where it is made, with its code, and the document is untouched.
            let mut bench = Bench::new();
            let before = bench.engine.exact_save().to_vec();
            let picks: Vec<(&str, &str)> = (0..3)
                .map(|k| BAD_WRITES[(r as usize >> (k * 5)) % BAD_WRITES.len()])
                .collect();
            let n = 4 + (r >> 9) % 60;
            let n = if n % 4 == 3 { n + 1 } else { n };
            for (code, expected) in &picks {
                let caught =
                    format!("try {{ {code} return 'wrote'; }} catch (e) {{ return e.code; }}");
                let seen = bench.result(json!({
                    "code": caught, "rollback": true, "params": {"n": n, "library": library()},
                }));
                // rollback: true may not load a library; the write behind it is tested unprobed.
                if *expected != "RNA_LINKED" {
                    assert_eq!(seen, *expected, "{code}");
                }
                let error = bench
                    .request(json!({"code": code, "params": {"n": n, "library": library()}}))
                    .expect_err(code);
                assert_eq!(
                    error.code,
                    ErrorCode::ScriptError,
                    "{code}: {}",
                    error.message
                );
                assert_eq!(bench.engine.exact_save(), before, "{code}");
                if *expected == "RNA_LINKED" {
                    let caught =
                        format!("try {{ {code} return 'wrote'; }} catch (e) {{ return e.code; }}");
                    let seen = bench.result(json!({
                        "code": caught, "atomic": false, "params": {"n": n, "library": library()},
                    }));
                    assert_eq!(seen, *expected, "{code}");
                    bench = Bench::new();
                }
            }

            // Keys go into one slot, one layer, one strip and one channel bag, and evaluate.
            let count = 2 + (r as usize >> 3) % 4;
            let mut frame = 1 + (r % 7) as i32;
            let keys: Vec<(i32, i32)> = (0..count)
                .map(|k| {
                    let key = (frame, ((r >> (k * 3)) % 11) as i32 - 5);
                    frame += 1 + ((r >> (k * 2)) % 9) as i32;
                    key
                })
                .collect();
            let scale = (r >> 6) as i32 % 4 - 1;
            for fail in [false, true] {
                let mut bench = Bench::new();
                let before = bench.engine.exact_save().to_vec();
                let outcome = bench.request(json!({
                    "code": KEYS, "params": {"keys": keys, "scale": scale, "fail": fail},
                }));
                if fail {
                    assert_eq!(outcome.unwrap_err().details.unwrap()["rolled_back"], true);
                    assert_eq!(bench.engine.exact_save(), before);
                    assert!(bench.engine.items(Kind::Action).is_empty());
                    continue;
                }
                let out = outcome.unwrap_or_else(|e| panic!("{}: {:?}", e.message, e.details));
                let seen = &out["result"];
                let curves = 3 + usize::from(scale >= 0);
                assert_eq!(seen["action"], "CubeAction");
                assert_eq!(seen["actions"], json!(["CubeAction"]));
                assert_eq!(
                    (
                        &seen["slots"],
                        &seen["layers"],
                        &seen["strips"],
                        &seen["bags"]
                    ),
                    (&json!(1), &json!(1), &json!(1), &json!(1))
                );
                assert_eq!(seen["slot"], "OBCube");
                assert_eq!(seen["curves"], curves);
                assert_eq!(seen["flat"], curves);
                assert_eq!(seen["removed"], true);
                for ((_, value), at) in keys.iter().zip(seen["at"].as_array().unwrap()) {
                    let want = [*value as f32, -*value as f32, *value as f32 / 2.];
                    for (axis, want) in want.iter().enumerate() {
                        let got = at[axis].as_f64().unwrap() as f32;
                        assert!((got - want).abs() < 1e-4, "{at} != {want:?}");
                    }
                }
                assert_eq!(
                    out["changed"]["datablocks"]["actions"]["added_names"],
                    json!(["CubeAction"])
                );
                let reopened = NativeEngine::from_bytes(bench.engine.exact_save()).unwrap();
                assert_eq!(reopened.items(Kind::Action).len(), 1);
            }
        });
    }
}
