//! Tests of the native script host against a real document engine.

use super::*;
use crate::file_rollback::FileJournal;
use ba_core::dom::{Kind, NativeEngine, ResetSpec};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};

fn factory() -> NativeEngine {
    static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let bytes = BYTES.get_or_init(|| {
        ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap()
    });
    NativeEngine::from_bytes(bytes).unwrap()
}

/// A session's commands, recorded: `scene.touch` moves the cube, `render.frame` fails, the rest
/// echo their parameters.
#[derive(Default)]
struct Recorder {
    calls: Vec<(String, Value)>,
}

impl CommandHost for Recorder {
    fn commands(&self) -> Vec<String> {
        [
            "scene.inspect",
            "scene.touch",
            "session.save",
            "session.info",
            "render.frame",
            "snapshot.save",
            "config.set",
            "script.run",
            "job.list",
        ]
        .map(String::from)
        .to_vec()
    }

    fn writes_scene(&self, cmd: &str, _params: &Value) -> bool {
        cmd == "scene.touch"
    }

    fn admit(&self, cmd: &str, params: &Value) -> Result<(), CommandError> {
        if cmd == "session.save" && !params["path"].is_string() {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                "path: expected a string",
            ));
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        engine: &mut NativeEngine,
        cmd: &str,
        params: Value,
    ) -> Result<Value, CommandError> {
        self.calls.push((cmd.to_string(), params.clone()));
        match cmd {
            "scene.touch" => {
                let cube = engine.find(Kind::Object, "Cube")?;
                engine.set_vec(cube, "location", &[9., 9., 9.])?;
                Ok(json!({"ok": true}))
            }
            "render.frame" => {
                Err(CommandError::new(ErrorCode::InvalidState, "no renderer")
                    .with_hint("Start one."))
            }
            "scene.inspect" => Ok(json!({"nested": in_script(), "params": params})),
            _ => Ok(json!({"cmd": cmd, "params": params})),
        }
    }
}

struct Bench {
    engine: NativeEngine,
    config: BaConfig,
    files: FileJournal,
    scratch: tempfile::TempDir,
    host: Recorder,
    cancel: Option<CancelCheck>,
}

impl Bench {
    fn new() -> Self {
        Self {
            engine: factory(),
            config: BaConfig::default(),
            files: FileJournal::default(),
            scratch: tempfile::tempdir().unwrap(),
            host: Recorder::default(),
            cancel: None,
        }
    }

    fn session(&mut self) -> Session<'_> {
        Session {
            engine: &mut self.engine,
            config: &self.config,
            files: &mut self.files,
            scratch_dir: self.scratch.path(),
            command_count: 1,
            commands: &mut self.host,
            cancel: self.cancel.clone(),
        }
    }

    fn request(&mut self, params: Value) -> Result<Value, CommandError> {
        handle_run(&mut self.session(), &params)
    }

    fn run(&mut self, code: &str) -> Result<Value, CommandError> {
        self.request(json!({"code": code}))
    }

    #[track_caller]
    fn result(&mut self, code: &str) -> Value {
        match self.run(code) {
            Ok(value) => value["result"].clone(),
            Err(error) => panic!(
                "{}: {:?} {:?}",
                error.message, error.fix_hint, error.details
            ),
        }
    }

    #[track_caller]
    fn fails(&mut self, code: &str) -> CommandError {
        match self.run(code) {
            Ok(value) => panic!("expected a failure, got {value}"),
            Err(error) => error,
        }
    }

    fn cube_location(&self) -> Value {
        let cube = self.engine.find(Kind::Object, "Cube").unwrap();
        self.engine.get_json(cube, "location").unwrap()
    }
}

/// A library file holding the factory scene, and its directory.
fn library() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().canonicalize().unwrap().join("lib.blend");
    factory().save(&path).unwrap();
    let path = path.to_string_lossy().replace('\\', "/");
    (dir, path)
}

#[test]
fn data_and_context_read_the_document() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("return [D.objects.keys(), D.meshes.length, C.scene.name, C.scene.frame_current, C.object.name, D.filepath, typeof globalThis.D, C.mode];"),
        json!([["Camera", "Light", "Cube"], 1, "Scene", 1, "Camera", "", "object", "OBJECT"])
    );
    assert_eq!(
        bench.result("const ob = D.objects.get('Cube'); return [ob === D.objects['Cube'], ob === C.scene.objects.get('Cube'), ob.type, ob.data.name, D.objects.get('Nope'), D.objects.get('Nope', 3), D.objects['Nope'] === undefined, D.objects.find('Cube'), [...D.objects].length];"),
        json!([true, true, "MESH", "Cube", null, 3, true, 2, 3])
    );
    // A read changes nothing, so the result reports no change.
    assert!(
        bench
            .run("return D.objects.length;")
            .unwrap()
            .get("changed")
            .is_none()
    );
}

#[test]
fn writes_reach_the_document_and_live_vectors_write_through() {
    let mut bench = Bench::new();
    let out = bench
        .run("const ob = D.objects.get('Cube'); ob.location = [1, 2, 3]; ob.location.x = 5; ob.scale[2] = 4; ob.rotation_euler = new Float32Array([0, 0, 1]); return [ob.location.toArray(), [...ob.scale], ob.rotation_euler.z, ob.rotation_euler.order, ob.location.length, ob.matrix_world.to_translation().toArray()];")
        .unwrap();
    assert_eq!(
        out["result"],
        json!([[5, 2, 3], [1, 1, 4], 1, "XYZ", 6.164413928985596, [5, 2, 3]])
    );
    assert_eq!(out["changed"]["objects"]["changed_names"], json!(["Cube"]));
    assert_eq!(bench.cube_location(), json!([5.0, 2.0, 3.0]));
    assert_eq!(
        bench.result("C.scene.render.resolution_x = 640; C.scene.frame_start = 10; return [C.scene.render.resolution_x, C.scene.frame_start, C.scene.render.engine];"),
        json!([640, 10, "BLENDER_EEVEE"])
    );
}

#[test]
fn a_bad_write_fails_loud_with_its_code_and_changes_nothing() {
    let (_dir, lib) = library();
    for (code, expected) in [
        ("D.objects.get('Cube').location = [1, 2];", "RNA_VALUE"),
        ("D.objects.get('Cube').location = [1, NaN, 2];", "RNA_VALUE"),
        ("D.objects.get('Cube').location.x = Infinity;", "RNA_VALUE"),
        ("C.scene.render.engine = 'EEVEE';", "RNA_VALUE"),
        ("C.scene.render.resolution_x = 1;", "RNA_RANGE"),
        ("D.objects.get('Camera').data.lens = 0;", "RNA_RANGE"),
        ("D.objects.get('Cube').type = 'EMPTY';", "RNA_READ_ONLY"),
        ("D.objects = 1;", "RNA_READ_ONLY"),
        ("C.scene = null;", "RNA_READ_ONLY"),
        ("D.objects.get('Cube').typo = 3;", "RNA_TYPE"),
        ("C.scene.render.typo = 3;", "RNA_TYPE"),
        ("D.objects['Cube'] = null;", "RNA_TYPE"),
        (
            "const ob = D.objects.get('Cube'); ob.driver_add('location', 0); ob.location = [1, 2, 3];",
            "RNA_DRIVEN",
        ),
        (
            "const ob = D.objects.get('Cube'); D.objects.remove(ob); ob.location = [1, 2, 3];",
            "RNA_REMOVED",
        ),
    ] {
        let mut bench = Bench::new();
        let before = bench.engine.exact_save().to_vec();
        // The program sees the code where it wrote.
        let caught = format!("try {{ {code} return 'wrote'; }} catch (e) {{ return e.code; }}");
        assert_eq!(
            bench
                .request(json!({"code": caught, "rollback": true}))
                .unwrap()["result"],
            json!(expected),
            "{code}"
        );
        // Uncaught, the run fails and the document is as it was.
        let error = bench.fails(code);
        assert_eq!(error.code, ErrorCode::ScriptError, "{code}");
        assert_eq!(bench.engine.exact_save(), before, "{code}");
    }
    let mut bench = Bench::new();
    let linked = format!(
        "const r = D.libraries.load('{lib}', {{objects: ['Cube'], link: true}}); const ob = r.objects[0]; try {{ ob.location = [1, 2, 3]; }} catch (e) {{ return [e.code, ob.library.name, D.libraries.length]; }}"
    );
    assert_eq!(bench.result(&linked), json!(["RNA_LINKED", "lib", 1]));
}

#[test]
fn custom_properties_are_bracket_keys() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("const ob = D.objects.get('Cube'); ob['tag'] = 7; ob['list'] = [1, 2, 3]; ob['note'] = 'x'; const keys = ob.keys(); const popped = ob.pop('note'); delete ob['list']; return [ob['tag'], ob.tag, ob.get('missing', 4), keys, popped, ob.keys(), ob.items()];"),
        json!([7, 7, 4, ["tag", "list", "note"], "x", ["tag"], [["tag", 7]]])
    );
    let cube = bench.engine.find(Kind::Object, "Cube").unwrap();
    assert_eq!(bench.engine.idprop_get(cube, "tag").unwrap(), json!(7));
    let error = bench.fails("D.objects.get('Cube')['ref'] = D.objects.get('Camera');");
    assert!(
        error.message.contains("custom property"),
        "{}",
        error.message
    );
    let error = bench.fails("delete D.objects.get('Cube')['missing'];");
    assert!(error.message.contains("KeyError"), "{}", error.message);
}

#[test]
fn collections_make_link_and_remove() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("const me = D.meshes.new('M'); me.from_pydata([[0,0,0],[1,0,0],[0,1,0],[1,1,0]], [], [[0,1,3,2]]); const ob = D.objects.new('O', me); const props = D.collections.new('Props'); C.scene.collection.children.link(props); props.objects.link(ob); const empty = D.objects.new('E', null); const cam = D.objects.new('C2', D.cameras.new('C2')); const sun = D.lights.new('S', 'SUN'); return [me.vertices.length, me.edges.length, me.polygons.length, me.loops.length, ob.type, empty.type, cam.type, sun.type, props.objects.keys(), ob.users_collection.map((c) => c.name).sort(), D.objects.new('O', null).name];"),
        json!([4, 4, 1, 4, "MESH", "EMPTY", "CAMERA", "SUN", ["O"], ["Props", "Scene Collection"], "O.001"])
    );
    assert_eq!(
        bench.result("const ob = D.objects.get('O'); D.collections.get('Props').objects.unlink(ob); D.objects.remove(D.objects.get('E')); D.objects.remove(D.objects.get('Cube')); D.meshes.remove(D.meshes.get('Cube')); return [D.collections.get('Props').objects.length, D.objects.keys().includes('E'), D.meshes.keys()];"),
        json!([0, false, ["M"]])
    );
    let error = bench.fails("D.objects.remove(D.meshes.get('M'));");
    assert!(error.message.contains("collection"), "{}", error.message);
    let error = bench.fails("const c = D.collections.get('Props'); const o = D.objects.get('O'); c.objects.link(o); c.objects.link(o);");
    assert!(
        error.message.contains("already in the collection"),
        "{}",
        error.message
    );
    assert_eq!(
        bench.result("const ob = D.objects.get('O'); const mod = ob.modifiers.new('Sub', 'SUBSURF'); mod.levels = 2; const c = ob.constraints.new('TRACK_TO'); c.target = D.objects.get('Camera'); const m = D.materials.new('Mat'); m.use_nodes = true; const t = m.node_tree; t.nodes.get('Principled BSDF').inputs.get('Base Color').default_value = [1, 0, 0, 1]; t.links.remove(t.links.get(0)); t.links.new(t.nodes.get('Material Output').inputs.get(0), t.nodes.get('Principled BSDF').outputs.get(0)); ob.data.materials.append(m); return [ob.modifiers.keys(), mod.levels, c.target.name, t.nodes.keys(), t.links.length, [...t.nodes.get('Principled BSDF').inputs.get('Base Color').default_value], ob.active_material.name];"),
        json!([["Sub"], 2, "Camera", ["Material Output", "Principled BSDF"], 1, [1, 0, 0, 1], "Mat"])
    );
    assert_eq!(
        bench.result("const t = D.texts.new('note'); t.from_string('a'); t.write('b'); t.use_module = true; return [t.as_string(), t.use_module];"),
        json!(["ab", true])
    );
}

#[test]
fn libraries_load_lists_appends_links_and_overrides() {
    let (_dir, lib) = library();
    let mut bench = Bench::new();
    let listed = bench.result(&format!("return D.libraries.load('{lib}');"));
    assert_eq!(listed["objects"], json!(["Camera", "Light", "Cube"]));
    assert_eq!(listed["version"], json!([5, 3, 0]));
    assert_eq!(
        bench.result(&format!(
            "return D.libraries.load('{lib}', {{types: ['meshes']}}).meshes;"
        )),
        json!(["Cube"])
    );
    assert_eq!(
        bench.result(&format!("const r = D.libraries.load('{lib}', {{objects: ['Light', 'Cube']}}); return [r.objects.map((o) => o.name), r.objects.map((o) => o.library), r.link, D.objects.length, D.meshes.keys()];")),
        json!([["Light.001", "Cube.001"], [null, null], false, 5, ["Cube", "Cube.001"]])
    );
    assert_eq!(
        bench.result(&format!("const r = D.libraries.load('{lib}', {{objects: ['Camera'], link: true, override: true}}); const ob = r.objects[0]; ob.location = [1, 2, 3]; return [ob.library, ob.location.toArray(), r.override, D.libraries.keys()];")),
        json!([null, [1, 2, 3], true, ["lib"]])
    );
    for (code, needle) in [
        (
            format!("D.libraries.load('{lib}', {{objects: ['Nope']}});"),
            "has no objects named 'Nope'",
        ),
        (
            format!("D.libraries.load('{lib}', {{}});"),
            "nothing to load",
        ),
        (
            format!("D.libraries.load('{lib}', {{link: true}});"),
            "nothing to load",
        ),
        (
            "D.libraries.load('/no/such/file.blend');".to_owned(),
            "D.libraries",
        ),
        ("D.libraries.new('x');".to_owned(), "D.libraries.load"),
    ] {
        let before = bench.engine.exact_save().to_vec();
        let error = bench.fails(&code);
        assert!(error.message.contains(needle), "{}", error.message);
        assert_eq!(bench.engine.exact_save(), before);
    }
    // A load is part of the run's transaction: a later throw takes it back.
    let before = bench.engine.exact_save().to_vec();
    bench.fails(&format!(
        "D.libraries.load('{lib}', {{objects: ['Cube']}}); throw new Error('no');"
    ));
    assert_eq!(bench.engine.exact_save(), before);
    // A probe may not load: the library file is outside its transaction.
    let error = bench
        .request(json!({"code": format!("D.libraries.load('{lib}', {{objects: ['Cube']}});"), "rollback": true}))
        .unwrap_err();
    assert!(
        error.message.contains("rollback:true does not support"),
        "{}",
        error.message
    );
}

#[test]
fn keyframes_make_a_slotted_layered_action() {
    let mut bench = Bench::new();
    let out = bench.result("const ob = D.objects.get('Cube'); ob.keyframe_insert('location', {frame: 1}); ob.location = [0, 0, 5]; ob.keyframe_insert('location', {frame: 10}); ob.keyframe_insert('scale', {index: 2, frame: 4}); const action = ob.animation_data.action; const bag = action.layers.get(0).strips.get(0).channelbags.get(0); C.scene.frame_set(10); const at10 = ob.matrix_world.to_translation().toArray(); C.scene.frame_set(1); C.view_layer.update(); return [action.name, D.actions.keys(), action.slots.length, action.slots.get(0).name, action.layers.length, action.layers.get(0).strips.length, bag.fcurves.length, action.fcurves.length, at10, ob.matrix_world.to_translation().toArray(), C.scene.frame_current, ob.keyframe_delete('scale', {index: 2, frame: 4}), action.fcurves.length];");
    assert_eq!(
        out,
        json!([
            "CubeAction",
            ["CubeAction"],
            1,
            "OBCube",
            1,
            1,
            4,
            4,
            [0, 0, 5],
            [0, 0, 0],
            1,
            true,
            3
        ])
    );
    for (code, expected) in [
        (
            "D.objects.get('Cube').keyframe_insert('location', {frame: NaN});",
            "RNA_VALUE",
        ),
        (
            "D.objects.get('Cube').keyframe_insert('', {frame: 1});",
            "RNA_VALUE",
        ),
        ("C.scene.frame_set(1.5);", "RNA_VALUE"),
        ("C.scene.frame_set(5000000);", "RNA_RANGE"),
    ] {
        let caught = format!("try {{ {code} }} catch (e) {{ return e.code; }}");
        assert_eq!(bench.result(&caught), json!(expected), "{code}");
    }
    // A driven property refuses a key.
    assert_eq!(
        bench.result("const ob = D.objects.get('Light'); const curve = ob.driver_add('location', 1); try { ob.keyframe_insert('location', {frame: 2}); } catch (e) { return [e.code, ob.driver_remove('location', 1), ob.keyframe_insert('location', {frame: 2})]; }"),
        json!(["RNA_DRIVEN", true, true])
    );
}

#[test]
fn operators_run_natively_or_in_bl_ops() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("const made = []; for (const [op, kw] of [['primitive_plane_add', {}], ['primitive_cube_add', {size: 4, location: [1, 0, 0]}], ['primitive_uv_sphere_add', {segments: 8, ring_count: 4}], ['primitive_cylinder_add', {vertices: 6}], ['primitive_cone_add', {vertices: 6}], ['primitive_grid_add', {x_subdivisions: 2, y_subdivisions: 3}], ['primitive_circle_add', {vertices: 5}]]) { const status = bpy.ops.mesh[op](kw); const me = C.object.data; made.push([status[0], C.object.name, me.vertices.length, me.edges.length, me.polygons.length]); } return [made, C.selected_objects.map((o) => o.name), D.objects.get('Cube.001').location.toArray()];"),
        json!([
            [
                ["FINISHED", "Plane", 4, 4, 1],
                ["FINISHED", "Cube.001", 8, 12, 6],
                ["FINISHED", "Sphere", 26, 56, 32],
                ["FINISHED", "Cylinder", 12, 18, 8],
                ["FINISHED", "Cone", 7, 12, 7],
                ["FINISHED", "Grid", 12, 17, 6],
                ["FINISHED", "Circle", 5, 5, 0]
            ],
            ["Circle"],
            [1, 0, 0]
        ])
    );
    assert_eq!(
        bench.result("bpy.ops.object.light_add({type: 'SUN'}); bpy.ops.object.camera_add(); bpy.ops.object.empty_add({location: [0, 0, 2]}); const added = [D.objects.get('Sun').data.type, D.objects.get('Camera.001').type, C.object.name]; bpy.ops.object.select_all({action: 'DESELECT'}); D.objects.get('Sphere').select_set(true); D.objects.get('Grid').select_set(true); bpy.ops.object.shade_smooth(); const status = bpy.ops.object.delete(); return [added, status, bpy.ops.object.delete(), D.objects.keys().includes('Sphere'), bpy.ops.object.select_all.poll()];"),
        json!([["SUN", "CAMERA", "Empty"], ["FINISHED"], ["CANCELLED"], false, true])
    );
    // Operators Blender defines in scripts run from the bl_ops module, over D and C.
    assert_eq!(
        bench.result("import { has } from 'bl_ops'; const before = [C.scene.render.resolution_x, C.scene.render.resolution_y]; bpy.ops.render.swap_dimensions(); bpy.ops.object.select_camera(); return [has('render.swap_dimensions'), before, [C.scene.render.resolution_x, C.scene.render.resolution_y], C.selected_objects.map((o) => o.name)];"),
        json!([true, [1920, 1080], [1080, 1920], ["Camera"]])
    );
    for (code, needle) in [
        (
            "bpy.ops.mesh.primitive_cube_add({sizee: 1});",
            "Unknown operator argument 'sizee'",
        ),
        (
            "bpy.ops.mesh.primitive_cube_add({size: -1});",
            "'size' is outside",
        ),
        (
            "bpy.ops.mesh.primitive_cube_add({enter_editmode: true});",
            "no edit mode",
        ),
        ("bpy.ops.wm.save_mainfile();", "is not available"),
        (
            "bpy.ops.object.select_all({action: 'ALL'});",
            "not an enum item",
        ),
    ] {
        let error = bench.fails(code);
        assert!(error.message.contains(needle), "{}", error.message);
    }
}

#[test]
fn bulk_moves_columns_as_typed_arrays() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("const made = await bulk.mesh_upload({object: 'Q', positions: new Float32Array([0,0,0, 1,0,0, 1,1,0, 0,1,0]), face_vertices: new Uint32Array([0,1,2,3]), face_sizes: new Uint32Array([4]), uvs: new Float32Array([0,0, 1,0, 1,1, 0,1]), material_indices: new Int32Array([0]), smooth: true}); const r = await ba.bulk.mesh_read({object: 'Q'}); return [made, Array.from(r.positions), Array.from(r.face_vertices), Array.from(r.face_sizes), Array.from(r.material_indices), Array.from(r.uvs), r.uv_name, r.normals.length, r.positions.constructor.name, r.face_vertices.constructor.name];"),
        json!([{"object": "Q", "vertices": 4, "polygons": 1}, [0,0,0, 1,0,0, 1,1,0, 0,1,0], [0,1,2,3], [4], [0], [0,0, 1,0, 1,1, 0,1], "UVMap", 12, "Float32Array", "Int32Array"])
    );
    // An upload to an existing object replaces its geometry; a modifier makes the evaluated
    // read differ from the base one.
    assert_eq!(
        bench.result("await bulk.mesh_upload({object: 'Cube', positions: new Float32Array([0,0,0, 2,0,0, 0,2,0]), face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([3])}); const base = await bulk.mesh_read({object: 'Cube', normals: false}); D.objects.get('Cube').modifiers.new('Sub', 'SUBSURF'); const evaluated = await bulk.mesh_read({object: 'Cube'}); const plain = await bulk.mesh_read({object: 'Cube', evaluated: false}); return [base.positions.length, base.normals === undefined, evaluated.positions.length > plain.positions.length, plain.positions.length, D.objects.length];"),
        json!([9, true, true, 9, 4])
    );
    assert_eq!(
        bench.result("const d = await bulk.mesh_distance({object: 'Q', positions: new Float32Array([0.5,0.5,2, 3,0,0])}); return Array.from(d.distances);"),
        json!([2, 2])
    );
    let mut bench = Bench::new();
    // Negative inside a closed surface: the factory cube spans -1..1.
    assert_eq!(
        bench.result("const d = await bulk.mesh_distance({object: 'Cube', positions: new Float32Array([0,0,0, 3,0,0, 0,0,1.5])}); return Array.from(d.distances);"),
        json!([-1, 2, 0.5])
    );
    assert_eq!(
        bench.result("const r = await bulk.vertex_groups({object: 'Cube', groups: [{name: 'top', indices: new Int32Array([0, 1]), weights: 1}, {name: 'all', weights: new Float32Array(8).fill(0.5)}]}); const w = await bulk.vertex_group_weights({object: 'Cube'}); const one = await bulk.vertex_group_weights({object: 'Cube', groups: ['top']}); return [r, w.vertices, w.groups.map((g) => [g.name, Array.from(g.weights)]), one.groups.length, one.groups[0].weights.constructor.name];"),
        json!([
            {"object": "Cube", "vertices": 8, "removed": [], "groups": [{"name": "top", "index": 0, "assigned": 2}, {"name": "all", "index": 1, "assigned": 8}]},
            8,
            [["top", [1, 1, 0, 0, 0, 0, 0, 0]], ["all", [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]],
            1,
            "Float32Array"
        ])
    );
    let tri = "positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([3])";
    for (code, needle) in [
        ("await bulk.mesh_upload({object: 'X', positions: new Float32Array([0,0,0,1,0,0,0,1,0]), face_vertices: new Int32Array([0,1,5]), face_sizes: new Int32Array([3])});".to_owned(), "index outside positions"),
        ("await bulk.mesh_upload({object: 'X', positions: new Float32Array([0,0,0,1,0,0,0,1]), face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([3])});".to_owned(), "multiple of 3"),
        ("await bulk.mesh_upload({object: 'X', positions: new Float32Array([0,0,0,1,0,0,0,NaN,0]), face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([3])});".to_owned(), "must be finite"),
        ("await bulk.mesh_upload({object: 'X', positions: new Float32Array([0,0,0,1,0,0,0,1,0]), face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([2])});".to_owned(), "at least 3 each"),
        ("await bulk.mesh_upload({object: 'X', positions: [0,0,0,1,0,0,0,1,0], face_vertices: new Int32Array([0,1,2]), face_sizes: new Int32Array([3])});".to_owned(), "expected a Float32Array"),
        (format!("await bulk.mesh_upload({{object: 'X', {tri}, uvs: new Float32Array(4)}});"), "two floats per face corner"),
        (format!("await bulk.mesh_upload({{object: 'X', {tri}, material_indices: new Int32Array([-1])}});"), "non-negative"),
        (format!("await bulk.mesh_upload({{object: 'X', {tri}, colors: new Float32Array(12).fill(1)}});"), "no color attribute"),
        (format!("await bulk.mesh_upload({{object: 'X', {tri}, extra: 1}});"), "unexpected argument 'extra'"),
        ("await bulk.mesh_read({object: 'Nope'});".to_owned(), "No object named 'Nope'"),
        ("await bulk.mesh_read({object: 'Camera'});".to_owned(), "is not a mesh object"),
        ("await bulk.mesh_distance({object: 'Cube', positions: new Float32Array([1, 2])});".to_owned(), "finite XYZ triples"),
        ("await bulk.vertex_groups({object: 'Cube', groups: [{name: 'g', weights: 1}]});".to_owned(), "one number needs indices"),
        ("await bulk.vertex_groups({object: 'Cube', groups: [{name: 'g', weights: new Float32Array(8).fill(2)}]});".to_owned(), "in [0, 1]"),
        ("await bulk.vertex_groups({object: 'Cube', clear: true});".to_owned(), "cannot remove or clear"),
        ("await bulk.vertex_group_weights({object: 'Cube', groups: ['nope']});".to_owned(), "no vertex group named 'nope'"),
    ] {
        let before = bench.engine.exact_save().to_vec();
        let error = bench.fails(&code);
        assert!(error.message.contains(needle), "{code}: {}", error.message);
        assert_ne!(error.code, ErrorCode::ScriptError, "{code}");
        assert_eq!(bench.engine.exact_save(), before, "{code}");
    }
    // The first failing call is named with its place in the program.
    let error = bench.fails("\nawait bulk.mesh_read({object: 'Nope'});");
    let details = error.details.unwrap();
    assert_eq!(details["first_error"]["command"], "bulk.mesh_read");
    assert_eq!(details["first_error"]["line"], 2);
    assert_eq!(details["line"], 2);
}

#[test]
fn mesh_columns_read_and_write_in_place() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("const me = D.objects.get('Cube').data; const co = new Float32Array(me.vertices.length * 3); me.vertices.foreach_get('co', co); co[0] = 5; me.vertices.foreach_set('co', co); const back = new Float32Array(co.length); me.vertices.foreach_get('co', back); const corners = new Int32Array(me.loops.length); me.loops.foreach_get('vertex_index', corners); const sizes = new Int32Array(me.polygons.length); me.polygons.foreach_get('loop_total', sizes); me.shade_smooth(); const smooth = new Uint8Array(me.polygons.length); me.polygons.foreach_get('use_smooth', smooth); return [back[0], me.vertices.length, me.edges.length, me.polygons.length, me.loops.length, Math.max(...corners), Array.from(sizes), Array.from(smooth)];"),
        json!([5, 8, 12, 6, 24, 7, [4, 4, 4, 4, 4, 4], [1, 1, 1, 1, 1, 1]])
    );
    for (code, needle) in [
        (
            "const me = D.objects.get('Cube').data; me.vertices.foreach_get('co', new Float32Array(5));",
            "multiple",
        ),
        (
            "const me = D.objects.get('Cube').data; me.vertices.foreach_get('co', [1, 2, 3]);",
            "takes a Float32Array",
        ),
        (
            "const me = D.objects.get('Cube').data; me.vertices.foreach_set('co', new Float32Array(24).fill(NaN));",
            "non-finite",
        ),
        (
            "D.meshes.get('Cube').from_pydata([[0, 0, 0]], [], [[0, 1, 2]]);",
            "outside vertices",
        ),
        (
            "D.meshes.get('Cube').from_pydata([[0, 0]], [], []);",
            "must be [x, y, z]",
        ),
    ] {
        let error = bench.fails(code);
        assert!(error.message.contains(needle), "{code}: {}", error.message);
    }
}

#[test]
fn mathutils_is_the_run_s_own() {
    let mut bench = Bench::new();
    assert_eq!(
        bench.result("import { Vector as V } from 'mathutils'; const ob = D.objects.get('Cube'); ob.location = Vector([1, 2, 2]); const m = Matrix.Translation([1, 0, 0]); return [V === Vector, Vector([1, 0, 0]).cross(Vector([0, 1, 0])).toArray(), ob.location.length, ob.location.add(Vector([1, 1, 1])).toArray(), ob.location.normalized().length > 0.999, m.matmul(Vector([0, 0, 0])).toArray(), Euler([0, 0, Math.PI]).to_quaternion().w < 1e-6, ob.location.copy().toArray(), mathutils.Vector === Vector];"),
        json!([true, [0, 0, 1], 3, [2, 3, 3], true, [1, 0, 0], true, [1, 2, 2], true])
    );
}

#[test]
fn a_throw_puts_the_document_and_the_files_back() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    std::fs::write(root.join("kept.txt"), "before").unwrap();
    let mut bench = Bench::new();
    let before = bench.engine.exact_save().to_vec();
    let graph = bench.engine.snapshot().root();
    let error = bench
        .request(json!({"root": root, "code": "fs.write('kept.txt', 'after'); fs.write('made/new.txt', 'x'); fs.write_bytes('bytes.bin', new Uint8Array([1, 2, 3])); const ob = D.objects.get('Cube'); ob.location = [7, 7, 7]; D.objects.new('Extra', null); await ba.scene.touch({}); bpy.ops.mesh.primitive_cube_add(); throw new Error('boom');"}))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ScriptError);
    assert!(error.message.ends_with("Error: boom"), "{}", error.message);
    assert!(error.fix_hint.unwrap().contains("rolled back"));
    let details = error.details.unwrap();
    assert_eq!(details["rolled_back"], true);
    assert_eq!(details["files"]["restored"].as_array().unwrap().len(), 1);
    assert_eq!(details["files"]["removed"].as_array().unwrap().len(), 2);
    assert_eq!(bench.engine.exact_save(), before);
    assert_eq!(bench.engine.snapshot().root(), graph);
    assert_eq!(
        std::fs::read_to_string(root.join("kept.txt")).unwrap(),
        "before"
    );
    assert!(!root.join("made").exists());
    assert!(!root.join("bytes.bin").exists());
    // The same program without the throw commits all of it.
    let out = bench
        .request(json!({"root": root, "code": "fs.write('kept.txt', 'after'); fs.write_bytes('bytes.bin', new Uint8Array([1, 2, 3])); D.objects.get('Cube').location = [7, 7, 7]; return Array.from(fs.read_bytes('bytes.bin', {offset: 1}));"}))
        .unwrap();
    assert_eq!(out["result"], json!([2, 3]));
    assert_eq!(out["files"].as_array().unwrap().len(), 2);
    assert_eq!(bench.cube_location(), json!([7.0, 7.0, 7.0]));
    assert_eq!(
        std::fs::read_to_string(root.join("kept.txt")).unwrap(),
        "after"
    );
}

#[test]
fn a_probe_never_commits_and_a_non_atomic_run_keeps_what_it_did() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let mut bench = Bench::new();
    let before = bench.engine.exact_save().to_vec();
    let out = bench
        .request(json!({"root": root, "rollback": true, "code": "fs.write('probe.txt', 'x'); const ob = D.objects.get('Cube'); ob.location = [3, 3, 3]; bpy.ops.mesh.primitive_cube_add(); return [ob.location.toArray(), D.objects.length, fs.exists('probe.txt')];"}))
        .unwrap();
    assert_eq!(out["result"], json!([[3, 3, 3], 4, true]));
    assert!(out.get("files").is_none() && out.get("changed").is_none());
    assert_eq!(bench.engine.exact_save(), before);
    assert!(!root.join("probe.txt").exists());
    for (params, needle) in [
        (
            json!({"rollback": true, "atomic": false, "code": "return 1;"}),
            "requires atomic:true",
        ),
        (
            json!({"rollback": true, "post": {"inspect": {}}, "code": "return 1;"}),
            "cannot run post steps",
        ),
        (
            json!({"rollback": true, "code": "await ba.scene.touch({});"}),
            "rollback:true does not support ba.scene.touch",
        ),
        (
            json!({"rollback": true, "code": "bpy.ops.wm.save_mainfile();"}),
            "rollback:true does not support bpy.ops.wm.save_mainfile",
        ),
    ] {
        let error = bench.request(params).unwrap_err();
        assert!(error.message.contains(needle), "{}", error.message);
        assert_eq!(bench.engine.exact_save(), before);
    }
    // A read-only command is part of a probe.
    assert_eq!(
        bench
            .request(
                json!({"rollback": true, "code": "return (await ba.scene.inspect({})).nested;"})
            )
            .unwrap()["result"],
        json!(true)
    );
    // atomic: false: the edit before the throw stands, and the error says what changed.
    let error = bench
        .request(json!({"root": root, "atomic": false, "code": "fs.write('kept.txt', 'x'); D.objects.get('Cube').location = [4, 4, 4]; throw new Error('late');"}))
        .unwrap_err();
    let details = error.details.unwrap();
    assert!(details.get("rolled_back").is_none());
    assert_eq!(
        details["changed"]["objects"]["changed_names"],
        json!(["Cube"])
    );
    assert_eq!(bench.cube_location(), json!([4.0, 4.0, 4.0]));
    assert!(root.join("kept.txt").exists());
}

#[test]
fn fs_stays_under_its_root() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let root = base.join("root");
    let modules = base.join("modules");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&modules).unwrap();
    std::fs::write(base.join("secret.txt"), "secret").unwrap();
    std::fs::write(modules.join("data.json"), "{\"a\": 1}").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&base, root.join("up")).unwrap();
        std::os::unix::fs::symlink(base.join("secret.txt"), root.join("leak.txt")).unwrap();
    }
    let mut bench = Bench::new();
    let mut ask = |code: &str| {
        bench
            .request(json!({"root": root, "module_paths": [modules], "code": code}))
            .map(|out| out["result"].clone())
    };
    assert_eq!(
        ask("fs.write('a/b.txt', 'hi'); const abs = fs.stat('a/b.txt').path; return [fs.read('a/b.txt'), fs.read(abs), fs.list('a'), fs.exists('nope'), fs.stat('a').kind, JSON.parse(fs.read('data.json')).a, fs.list().includes('a/')];").unwrap(),
        json!(["hi", "hi", ["b.txt"], false, "dir", 1, true])
    );
    let secret = base.join("secret.txt").to_string_lossy().replace('\\', "/");
    let mut refused = vec![
        "fs.read('../secret.txt');".to_owned(),
        "fs.write('../x.txt', 'x');".to_owned(),
        "fs.write('a/../../x.txt', 'x');".to_owned(),
        format!("fs.read('{secret}');"),
        format!("fs.write('{secret}', 'x');"),
        "fs.read('a\\u0000b');".to_owned(),
        // The module paths are read-only.
        format!(
            "fs.write('{}', 'x');",
            modules
                .join("data.json")
                .to_string_lossy()
                .replace('\\', "/")
        ),
        "fs.read(3);".to_owned(),
        "fs.write('a.txt', {a: 1});".to_owned(),
        "fs.append('a.txt', 'x');".to_owned(),
    ];
    if cfg!(unix) {
        refused.extend(
            [
                "fs.read('up/secret.txt');",
                "fs.write('up/x.txt', 'x');",
                "fs.read('leak.txt');",
                "fs.write('leak.txt', 'x');",
            ]
            .map(String::from),
        );
    }
    for code in refused {
        let error = ask(&code).unwrap_err();
        assert!(
            error.message.contains("refused")
                || error.message.contains("fs.")
                || error.message.contains("fs has no member"),
            "{code}: {}",
            error.message
        );
    }
    assert_eq!(
        std::fs::read_to_string(base.join("secret.txt")).unwrap(),
        "secret"
    );
    assert_eq!(
        std::fs::read_to_string(modules.join("data.json")).unwrap(),
        "{\"a\": 1}"
    );
    assert!(!base.join("x.txt").exists());
    // Without a root there is nowhere to write.
    let error = bench.fails("fs.write('a.txt', 'x');");
    assert!(
        error.message.contains("no root was given"),
        "{}",
        error.message
    );
    assert_eq!(error.code, ErrorCode::ValidationError);
}

#[test]
fn a_program_the_file_carries_runs_in_the_closed_profile() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let mut bench = Bench::new();
    bench.result("for (const [name, source] of [['edit', \"D.objects.get('Cube').location = [1, 1, 1]; return [Object.keys(ba).sort(), (await ba.scene.inspect({})).nested];\"], ['config', 'await ba.config.set({a: 1});'], ['smuggled', \"const call = ba.scene.inspect; return await call.call(null, {});\"], ['save', 'bpy.ops.wm.save_mainfile();'], ['library', \"D.libraries.load('/x.blend');\"], ['read', \"return fs.read('x.txt');\"], ['write', \"fs.write('x.txt', 'x');\"], ['render', 'bpy.ops.render.render();']]) { D.texts.new(name).from_string(source); }");
    let out = bench.request(json!({"text": "edit"})).unwrap();
    assert_eq!(out["result"], json!([["bulk", "scene"], true]));
    assert_eq!(bench.cube_location(), json!([1.0, 1.0, 1.0]));
    // The closed profile holds no ba.config at all: the name is not there to call.
    let error = bench.request(json!({"text": "config"})).unwrap_err();
    assert!(error.message.starts_with("config:1:"), "{}", error.message);
    assert!(bench.host.calls.iter().all(|(cmd, _)| cmd != "config.set"));
    for (name, capability) in [
        ("save", "call bpy.ops.wm.save_mainfile"),
        ("library", "call BlendDataLibraries.load"),
        ("render", "call bpy.ops.render.render"),
    ] {
        let error = bench.request(json!({"text": name})).unwrap_err();
        assert_eq!(error.code, ErrorCode::ScriptError);
        assert!(
            error.message.contains(PERMISSION_DENIED),
            "{}",
            error.message
        );
        let details = error.details.unwrap();
        assert_eq!(details["code"], PERMISSION_DENIED);
        assert_eq!(details["capability"], capability);
        assert_eq!(details["origin"], "blend_text");
    }
    // No root, no file; a root the caller gave is the only place it reaches.
    for name in ["read", "write"] {
        let error = bench.request(json!({"text": name})).unwrap_err();
        assert!(error.message.contains("no root"), "{}", error.message);
    }
    bench
        .request(json!({"text": "write", "root": root}))
        .unwrap();
    assert_eq!(
        bench
            .request(json!({"text": "read", "root": root}))
            .unwrap()["result"],
        "x"
    );
    for (params, needle) in [
        (
            json!({"text": "edit", "post": {"inspect": {}}}),
            "may not use script.run post steps",
        ),
        (
            json!({"text": "edit", "code": "return 1;"}),
            "code and text both given",
        ),
        (json!({"text": "nope"}), "no Text datablock named 'nope'"),
    ] {
        let error = bench.request(params).unwrap_err();
        assert!(error.message.contains(needle), "{}", error.message);
    }
    // The dispatch itself refuses a command outside the profile, whatever name reaches it.
    let policy = Policy {
        origin: ScriptOrigin::BlendText,
        rollback: false,
        root: None,
    };
    for cmd in [
        "config.set",
        "session.save",
        "render.frame",
        "snapshot.save",
        "asset.load",
        "unknown.thing",
    ] {
        let error = policy.command_refusal(cmd).unwrap();
        assert_eq!(error.details.unwrap()["code"], PERMISSION_DENIED, "{cmd}");
    }
    assert!(policy.command_refusal("scene.inspect").is_none());
}

#[test]
fn a_file_s_registered_blocks_run_in_order_and_stop_at_the_first_failure() {
    let mut bench = Bench::new();
    bench.result("for (const [name, source, register] of [['a', \"D.objects.get('Cube')['ran'] = [1];\", true], ['skipped', \"throw new Error('unregistered');\", false], ['b', \"const ob = D.objects.get('Cube'); ob['ran'] = [...ob['ran'], 2];\", true]]) { const t = D.texts.new(name); t.from_string(source); t.use_module = register; }");
    assert_eq!(
        run_text_scripts(&mut bench.session(), &json!({})).unwrap(),
        ["a", "b"]
    );
    assert_eq!(
        bench.result("return D.objects.get('Cube')['ran'];"),
        json!([1, 2])
    );
    bench.result("const t = D.texts.new('c'); t.from_string(\"D.objects.get('Cube').location = [5, 5, 5]; await ba.session.save({path: '/tmp/x.blend'});\"); t.use_module = true; const d = D.texts.new('d'); d.from_string('return 1;'); d.use_module = true;");
    let error = run_text_scripts(&mut bench.session(), &json!({})).unwrap_err();
    let details = error.details.unwrap();
    assert_eq!(details["text"], "c");
    assert_eq!(details["scripts_ran"], json!(["a", "b"]));
    assert_eq!(details["origin"], "blend_autorun");
    assert_eq!(bench.cube_location(), json!([0.0, 0.0, 0.0]));
    assert!(
        bench
            .host
            .calls
            .iter()
            .all(|(cmd, _)| cmd != "session.save")
    );
}

#[test]
fn typescript_is_erased_and_modules_load_from_their_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    std::fs::write(root.join("util.ts"), "export const twice = (x: number): number => x * 2;\nexport let count: number = 0;\nexport function bump(): void { count += 1; }\n").unwrap();
    std::fs::write(root.join("main.mts"), "import { twice, count, bump } from './util.ts';\ninterface Point { x: number }\nconst p: Point = { x: twice(4) };\nbump();\nconst lazy = await import('./util.ts');\nreturn [p.x as number, count, lazy.twice(1)];\n").unwrap();
    std::fs::write(root.join("bad.js"), "export const x = ;").unwrap();
    let mut bench = Bench::new();
    assert_eq!(
        bench
            .request(json!({"path": root.join("main.mts")}))
            .unwrap()["result"],
        json!([8, 1, 2])
    );
    assert_eq!(
        bench.request(json!({"typescript": true, "code": "const n: number = 3; type T = { a: number }; return (n as number) + 1;"})).unwrap()["result"],
        json!(4)
    );
    assert_eq!(
        bench.request(json!({"module_paths": [root], "code": "import { twice } from 'util.ts'; return twice(21);"})).unwrap()["result"],
        json!(42)
    );
    // Plain JavaScript does not take type syntax, and says where.
    let error = bench.fails("const n: number = 3;");
    assert_eq!(error.code, ErrorCode::ValidationError);
    let details = error.details.unwrap();
    assert_eq!(
        (
            details["kind"].as_str(),
            details["line"].as_u64(),
            details["param"].as_str()
        ),
        (Some("ParseError"), Some(1), Some("code"))
    );
    for (params, needle, param) in [
        (
            json!({"module_paths": [root], "code": "import './bad.js';"}),
            "bad.js:1:",
            "module_paths",
        ),
        (
            json!({"module_paths": [root], "code": "import '../outside.js';"}),
            "import '../outside.js'",
            "code",
        ),
        (
            json!({"code": "import './util.ts';"}),
            "import './util.ts'",
            "code",
        ),
        (
            json!({"module_paths": [root.join("nope")], "code": "return 1;"}),
            "module path",
            "",
        ),
        (json!({"path": "relative.js"}), "not an absolute path", ""),
        (
            json!({"path": root.join("main.mts"), "code": "return 1;"}),
            "code and path both given",
            "",
        ),
        (json!({}), "no program", ""),
    ] {
        let error = bench.request(params).unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
        assert!(error.message.contains(needle), "{}", error.message);
        if !param.is_empty() {
            assert_eq!(error.details.unwrap()["param"], param);
        }
    }
    // An error in a module names the module's file and line.
    std::fs::write(
        root.join("thrower.js"),
        "export function fail() {\n  throw new Error('inner');\n}\n",
    )
    .unwrap();
    let error = bench
        .request(
            json!({"module_paths": [root], "code": "import { fail } from 'thrower.js';\nfail();"}),
        )
        .unwrap_err();
    let details = error.details.unwrap();
    assert_eq!(
        (details["file"].as_str(), details["line"].as_u64()),
        (Some("thrower.js"), Some(2))
    );
    assert_eq!(details["stack"][1], "at <program>:2:1");
}

#[test]
fn commands_go_through_the_session_s_hook() {
    let mut bench = Bench::new();
    let out = bench
        .request(json!({"detail": true, "params": {"n": 2}, "code": "console.log('start'); const a = await ba.scene.inspect({n: params.n}); const pending = ba.scene.touch({}); const moved = D.objects.get('Cube').location.toArray(); await pending; let failed; try { await ba.render.frame({}); } catch (e) { failed = [e.code, e.command, e.fix_hint, e.retryable, e.message]; } return [a, moved, failed, typeof ba.script, typeof ba.job, typeof ba.bulk.mesh_read];"}))
        .unwrap();
    assert_eq!(
        out["result"],
        json!([{"nested": true, "params": {"n": 2}}, [9, 9, 9], ["INVALID_STATE", "render.frame", "Start one.", false, "render.frame: no renderer"], "undefined", "undefined", "function"])
    );
    assert_eq!(out["summary"]["calls"], 3);
    assert_eq!(out["summary"]["errors"], 1);
    assert_eq!(out["summary"]["logs"], 1);
    assert_eq!(out["first_error"]["command"], "render.frame");
    assert_eq!(out["detail"]["logs"], json!(["start"]));
    assert_eq!(
        out["detail"]["calls"]["commands"]["scene.touch"]["count"],
        1
    );
    assert_eq!(out["changed"]["objects"]["changed_names"], json!(["Cube"]));
    assert!(!in_script());
    // An uncaught command failure keeps the command's code and hint.
    let error = bench.fails("await ba.render.frame({});");
    assert_eq!(error.code, ErrorCode::InvalidState);
    assert_eq!(error.fix_hint.as_deref(), Some("Start one."));
    let error = bench.fails("await ba.scene.inspect({background: true});");
    assert!(
        error.message.contains("background: true is only supported"),
        "{}",
        error.message
    );
    let error = bench.fails("await ba.scene.inspekt({});");
    assert!(
        error
            .fix_hint
            .unwrap()
            .contains("did you mean ba.scene.inspect")
    );
}

#[test]
fn a_large_result_goes_to_a_file() {
    let mut bench = Bench::new();
    let out = bench.run("return 'x'.repeat(40000);").unwrap();
    assert_eq!(out["result"], Value::Null);
    assert_eq!(out["result_bytes"], 40002);
    let path = out["result_file"].as_str().unwrap();
    assert_eq!(std::fs::read_to_string(path).unwrap().len(), 40002);
    let out = bench
        .request(json!({"code": "return 'x'.repeat(40000);", "inline_result": true}))
        .unwrap();
    assert_eq!(out["result"].as_str().unwrap().len(), 40000);
    let out = bench
        .request(json!({"code": "return 'x'.repeat(40000);", "discard_result": true}))
        .unwrap();
    assert_eq!(out["result_discarded"], true);
    assert!(out.get("result_file").is_none());
}

#[test]
fn the_budget_and_a_cancel_stop_a_run_and_roll_it_back() {
    let mut bench = Bench::new();
    let before = bench.engine.exact_save().to_vec();
    let error = bench
        .request(json!({"timeout_ms": 200, "code": "D.objects.get('Cube').location = [1, 1, 1]; while (true) {}"}))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Timeout);
    let details = error.details.unwrap();
    assert_eq!(details["kind"], "TimeoutExceeded");
    assert_eq!(details["timeout_from"], "timeout_ms");
    assert_eq!(details["rolled_back"], true);
    assert_eq!(bench.engine.exact_save(), before);
    // A synchronous host call cannot be suspended: the next one ends the run.
    let error = bench
        .request(json!({"timeout_ms": 200, "code": "const ob = D.objects.get('Cube'); while (true) { ob.location.x; }"}))
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Timeout);
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let check = std::sync::Arc::clone(&flag);
    bench.cancel = Some(std::sync::Arc::new(move || check.load(Ordering::SeqCst)));
    let setter = std::sync::Arc::clone(&flag);
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        setter.store(true, Ordering::SeqCst);
    });
    let error = bench.fails("D.objects.get('Cube').location = [1, 1, 1]; while (true) {}");
    canceller.join().unwrap();
    assert_eq!(error.code, ErrorCode::JobCancelled);
    assert_eq!(bench.engine.exact_save(), before);
}

#[test]
fn post_steps_run_after_the_commit() {
    let mut bench = Bench::new();
    let out = bench
        .request(json!({"code": "D.objects.get('Cube').location = [2, 2, 2]; return 1;", "post": {"checkpoint": "after", "save": "/tmp/take.blend", "inspect": {"limit": 1}}}))
        .unwrap();
    assert_eq!(out["result"], 1);
    assert_eq!(out["post"]["inspect"]["params"], json!({"limit": 1}));
    assert_eq!(
        out["post"]["save"]["params"],
        json!({"path": "/tmp/take.blend", "copy": true})
    );
    // The steps run in their fixed order, after the program committed.
    let order: Vec<&str> = bench
        .host
        .calls
        .iter()
        .map(|(cmd, _)| cmd.as_str())
        .collect();
    assert_eq!(order, ["scene.inspect", "session.save", "snapshot.save"]);
    assert_eq!(bench.cube_location(), json!([2.0, 2.0, 2.0]));
    // A zero count is not repeated in a take's receipt.
    assert_eq!(
        out["changed"],
        json!({"objects": {"changed": 1, "changed_names": ["Cube"]}})
    );
    // A failed step is reported in the receipt: the edit and the steps before it stand.
    let out = bench
        .request(json!({"code": "D.objects.get('Cube').location = [3, 3, 3];", "post": {"save": "/tmp/take.blend", "preview": {}, "checkpoint": "never"}}))
        .unwrap();
    let error = &out["post"]["error"];
    assert_eq!(
        (error["failed"].as_str(), error["code"].as_str()),
        (Some("preview"), Some("INVALID_STATE"))
    );
    assert_eq!(error["details"]["completed"], json!(["save"]));
    assert!(out["post"].get("checkpoint").is_none());
    assert_eq!(bench.cube_location(), json!([3.0, 3.0, 3.0]));
    // A step that cannot be admitted stops the request before the program's first write.
    for (post, needle) in [
        (json!({"save": 3}), "post.save: path: expected a string"),
        (json!({"checkpoint": " "}), "non-blank snapshot name"),
        (
            json!({"inspect": {"background": true}}),
            "drop background and job_name",
        ),
        (json!({"render": {}}), "unknown step"),
        (json!({"log": "takes.jsonl"}), "post.log"),
    ] {
        let error = bench
            .request(json!({"code": "D.objects.get('Cube').location = [8, 8, 8];", "post": post}))
            .unwrap_err();
        assert!(error.message.contains(needle), "{}", error.message);
        assert_eq!(bench.cube_location(), json!([3.0, 3.0, 3.0]));
    }
}

#[test]
fn the_builtin_sources_name_no_other_engine() {
    let sources = js_sources();
    assert_eq!(
        sources.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [
            "bpy",
            "mathutils",
            "bpy_extras.object_utils",
            "bl_ops",
            "<program>"
        ]
    );
    assert!(scripts_available());
}
