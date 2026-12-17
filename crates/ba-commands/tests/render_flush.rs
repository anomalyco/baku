//! CPU-only exact-export regressions: Blender flushes edit data on save;
//! the renderer checks unsupported modes and records library overrides.

use ba_commands::{HandlerRegistry, SessionState, blend_digest, render_flush};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, rna, shared_engine};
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
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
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
            .unwrap_or_else(|error| panic!("{cmd} {params} failed: {error:?}"))
    }

    /// The whole script.run result.
    fn run_params(&mut self, code: &str, params: Value) -> Value {
        self.ok("script.run", json!({"code": code, "params": params}))
    }

    /// The program's result.
    fn script(&mut self, code: &str) -> Value {
        self.script_params(code, json!({}))
    }

    fn script_params(&mut self, code: &str, params: Value) -> Value {
        self.run_params(code, params)["result"].clone()
    }
}

/// The exact copy the executor stages at `path`, and the global digest the renderer checks
/// after it loads that copy.
fn export(eng: &BlenderEngine, path: &Path) -> u64 {
    let bytes = eng
        .file_save_exact_bytes(path)
        .expect("the in-memory exact save");
    std::fs::write(path, &bytes).expect("write the staged copy");
    blend_digest::digest_blend(&bytes, &[])
        .expect("digest the staged copy")
        .global
}

/// What the renderer's own check computes: the digest of a fresh exact save of the loaded copy.
fn reloaded(eng: &BlenderEngine, path: &Path) -> u64 {
    let bytes = eng
        .file_save_exact_bytes(path)
        .expect("the renderer's exact save of the loaded copy");
    blend_digest::digest_blend(&bytes, &[])
        .expect("digest the reloaded copy")
        .global
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-render-flush-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// A cube left in Edit mode with 26 vertices: the cube's 8 vertices stay in its mesh data-block
/// until an exact save flushes the BMesh. Render export must preserve that behavior.
#[test]
fn an_edit_mode_mesh_is_flushed_before_the_exact_copy() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-edit");
        let dir = temp_dir("edit");
        let editing = s.script(
            "await bpy.ops.mesh.primitive_cube_add({});
             await bpy.ops.object.mode_set({mode: 'EDIT'});
             await bpy.ops.mesh.select_all({action: 'SELECT'});
             await bpy.ops.mesh.subdivide({number_cuts: 1});
             return [D.objects[0].mode, D.objects[0].data.vertices.length];",
        );
        assert_eq!(
            editing,
            json!(["EDIT", 8]),
            "the edit lives in the BMesh; the mesh data-block still holds the cube"
        );

        let native = export(eng, &dir.join("before.blend"));
        render_flush::prepare(eng).expect("flush the edit data");
        let flushed = export(eng, &dir.join("after.blend"));
        assert_eq!(
            native, flushed,
            "the exact-save shim already flushes the BMesh"
        );
        assert_eq!(
            s.script("return [D.objects[0].mode, D.objects[0].data.vertices.length];"),
            json!(["EDIT", 26]),
            "the author stays in Edit mode, on the flushed geometry"
        );
        render_flush::prepare(eng).expect("a second prepare");
        assert_eq!(
            export(eng, &dir.join("again.blend")),
            flushed,
            "prepare is idempotent"
        );

        eng.file_open_copy(dir.join("before.blend"))
            .expect("open the native exact copy");
        assert_eq!(
            s.script("return D.objects[0].data.vertices.length;"),
            json!(26)
        );
        assert_eq!(reloaded(eng, &dir.join("before.blend")), native);

        // The copy prepare wrote holds the edit, and the renderer's load of it keeps the digest.
        eng.file_open_copy(dir.join("after.blend"))
            .expect("open the flushed copy");
        assert_eq!(
            s.script("return D.objects[0].data.vertices.length;"),
            json!(26)
        );
        assert_eq!(reloaded(eng, &dir.join("after.blend")), flushed);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// Two objects selected into one edit session: both meshes are stale until each object's edit
/// data is flushed, and the export covers every object, not just the active one.
#[test]
fn a_multi_object_edit_is_flushed_for_every_object() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-multi");
        let dir = temp_dir("multi");
        let editing = s.script(
            "await bpy.ops.mesh.primitive_cube_add({});
             await bpy.ops.mesh.primitive_cube_add({location: [3, 0, 0]});
             const [a, b] = Array.from(D.objects);
             bpy.ops.object.select_all({action: 'DESELECT'});
             a.select_set({state: true}); b.select_set({state: true});
             C.view_layer.objects.active = a;
             await bpy.ops.object.mode_set({mode: 'EDIT'});
             await bpy.ops.mesh.select_all({action: 'SELECT'});
             await bpy.ops.mesh.subdivide({number_cuts: 1});
             return [a.mode, b.mode];",
        );
        assert_eq!(editing, json!(["EDIT", "EDIT"]));
        render_flush::prepare(eng).expect("prepare both objects");
        let path = dir.join("multi.blend");
        let digest = export(eng, &path);
        assert_eq!(
            s.script(
                "return Array.from(D.objects).map((o) => [o.name, o.mode, o.data.vertices.length]);"
            ),
            json!([["Cube", "EDIT", 26], ["Cube.001", "EDIT", 26]])
        );
        eng.file_open_copy(&path).expect("open the copy");
        assert_eq!(
            s.script("return Object.fromEntries(Array.from(D.objects).map((o) => [o.name, o.data.vertices.length]));"),
            json!({"Cube": 26, "Cube.001": 26})
        );
        assert_eq!(reloaded(eng, &path), digest);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// A mode whose edits are only in a runtime buffer cannot be put in a copy: the export is
/// refused with the object and mode, and the author's scene and mode are left alone.
#[test]
fn a_mode_an_exact_copy_cannot_hold_is_refused() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-refuse");
        assert_eq!(
            s.script(
                "await bpy.ops.mesh.primitive_cube_add({});
                 await bpy.ops.object.mode_set({mode: 'SCULPT'});
                 return [D.objects[0].mode, D.objects[0].data.vertices.length];"
            ),
            json!(["SCULPT", 8])
        );
        let error = render_flush::prepare(eng).expect_err("sculpt data cannot be copied");
        assert_eq!(error.code, ErrorCode::InvalidState, "{error:?}");
        assert!(
            error.message.contains("'Cube'") && error.message.contains("SCULPT"),
            "{}",
            error.message
        );
        assert!(
            error
                .fix_hint
                .as_deref()
                .unwrap_or_default()
                .contains("Object mode"),
            "{}",
            error.fix_hint.as_deref().unwrap_or_default()
        );
        assert_eq!(
            error.details,
            Some(json!({"object": "Cube", "mode": "SCULPT"}))
        );
        assert_eq!(
            s.script("return [D.objects[0].mode, D.objects[0].data.vertices.length];"),
            json!(["SCULPT", 8]),
            "the refusal leaves the scene and its mode alone"
        );
        s.script("await bpy.ops.object.mode_set({mode: 'OBJECT'}); return 1;");
        render_flush::prepare(eng).expect("Object mode needs no flush");
    });
}

/// The override rules (`override_library.properties[*].rna_path`) of a local override named
/// `name` in `kind` (`objects`, `materials`), read straight through RNA: no command runs, and
/// a command's start flushes the depsgraph, which records an edited override's operations.
fn override_rules(kind: &str, name: &str) -> Vec<String> {
    let property = |handle: f64, property: &str| -> Option<u32> {
        let raw = rna::type_json((handle as u64 % 65536) as u32).ok()?;
        let ty: Value = serde_json::from_str(&raw).ok()?;
        ty["props"]
            .as_array()?
            .iter()
            .position(|entry| entry[0] == property)
            .map(|at| at as u32)
    };
    let pointer = |handle: f64, property_name: &str| -> Option<f64> {
        let value = rna::get(handle, property(handle, property_name)?).ok()?;
        (value.tag == rna::HANDLE).then_some(value.num)
    };
    let mut rules = Vec::new();
    if rna::begin().is_err() {
        return rules;
    }
    if let Ok(data) = rna::root(0)
        && let Some(at) = property(data, kind)
        && let Ok(items) = rna::get(data, at)
        && items.tag == rna::HANDLE
        && let Ok(handles) = rna::coll_items(items.num, |items| items.to_vec())
    {
        for handle in handles {
            let Some(override_library) = pointer(handle, "override_library") else {
                continue;
            };
            let Some(at) = property(handle, "name") else {
                continue;
            };
            let Ok(item) = rna::get(handle, at) else {
                continue;
            };
            if item.text() != name {
                continue;
            }
            let Some(at) = property(override_library, "properties") else {
                continue;
            };
            let Ok(list) = rna::get(override_library, at) else {
                continue;
            };
            let Ok(properties) = rna::coll_items(list.num, |items| items.to_vec()) else {
                continue;
            };
            for rule in properties {
                let Some(at) = property(rule, "rna_path") else {
                    continue;
                };
                let Ok(path) = rna::get(rule, at) else {
                    continue;
                };
                rules.push(path.text().into_owned());
            }
        }
    }
    rna::end();
    rules.sort();
    rules
}

/// The library: a collection with one mesh object and a material whose driver reads the object's
/// custom property, which puts the material in the override hierarchy as an override itself.
const BUILD_LIBRARY: &str = r#"
const coll = D.collections.new('Fig');
C.scene.collection.children.link(coll);
const me = D.meshes.new('FigMe');
me.from_pydata([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new('Fig', me);
coll.objects.link(ob);
ob['tint'] = 0.5;
const skin = D.materials.new('Skin');
skin.use_nodes = true;
me.materials.append(skin);
const fc = skin.node_tree.nodes.get('Principled BSDF').inputs.get('Roughness').driver_add('default_value');
fc.driver.type = 'AVERAGE';
const variable = fc.driver.variables.new();
variable.type = 'SINGLE_PROP';
variable.targets[0].id = ob;
variable.targets[0].data_path = '["tint"]';
await ba.session.save({path: params.lib});
return D.objects.length;
"#;

/// An edited override: prepare leaves the edits recorded as override operations (as Blender's
/// save does), and the exact copy reloads as the edited override at the author's digest.
#[test]
fn library_override_edits_are_recorded_and_survive_the_exact_copy() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-override");
        let dir = temp_dir("override");
        let library = dir.join("fig_lib.blend");
        let lib = json!({"lib": library.to_string_lossy()});
        assert_eq!(s.script_params(BUILD_LIBRARY, lib.clone()), json!(1));
        assert!(library.is_file(), "the library was written");

        s.ok("session.reset", json!({}));
        let linked = s.script_params(
            "D.libraries.load(params.lib, {collections: ['Fig'], link: true, override: true});
             const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             const skin = D.materials.find((m) => m.name === 'Skin' && m.override_library);
             return [ob.override_library !== null, skin !== null];",
            lib,
        );
        assert_eq!(
            linked,
            json!([true, true]),
            "an overridden object and material"
        );

        let rejected=s.call("script.run",json!({"code":r#"
            await bulk.mesh_upload({object:'Fig', positions:new Float32Array([0,0,0,1,0,0,1,1,0]),face_vertices:new Int32Array([0,1,2]),face_sizes:new Int32Array([3])});
        "#})).expect_err("an override does not make its linked mesh local");
        assert!(rejected.message.contains("mesh is linked"), "{rejected:?}");
        let edit = s.script(
            "const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             const skin = D.materials.find((m) => m.name === 'Skin' && m.override_library);
             ob.pass_index = 3; ob.location.x = 7; skin.roughness = 0.25;
             return [ob.pass_index, ob.location.x, skin.roughness];",
        );
        assert_eq!(
            (edit[0].as_i64(), edit[1].as_f64(), edit[2].as_f64()),
            (Some(3), Some(7.0), Some(0.25)),
            "the scene holds the edits: {edit}"
        );

        render_flush::prepare(eng).expect("record the override edits");
        let object_rules = override_rules("objects", "Fig");
        for path in ["location", "pass_index"] {
            assert!(
                object_rules.iter().any(|rule| rule == path),
                "prepare records '{path}' as the save does: {object_rules:?}"
            );
        }
        let material_rules = override_rules("materials", "Skin");
        assert!(
            material_rules.iter().any(|rule| rule == "roughness"),
            "prepare records the material's edit too: {material_rules:?}"
        );

        let path = dir.join("override.blend");
        let digest = export(eng, &path);
        render_flush::prepare(eng).expect("a second override pass");
        assert_eq!(
            export(eng, &dir.join("override-again.blend")),
            digest,
            "the override pass is idempotent"
        );

        eng.file_open_copy(&path)
            .expect("open the copy the renderer would");
        let loaded = s.script(
            "const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             const skin = D.materials.find((m) => m.name === 'Skin' && m.override_library);
             return [ob.pass_index, ob.location.x, skin.roughness, ob.override_library !== null,
                     ob.library !== null, skin.override_library !== null];",
        );
        assert_eq!(
            (loaded[0].as_i64(), loaded[1].as_f64(), loaded[2].as_f64()),
            (Some(3), Some(7.0), Some(0.25)),
            "the reloaded copy holds the override's edits: {loaded}"
        );
        assert_eq!(
            (
                loaded[3].as_bool(),
                loaded[4].as_bool(),
                loaded[5].as_bool()
            ),
            (Some(true), Some(false), Some(true)),
            "the reloaded copy is still the override, not the library's: {loaded}"
        );
        assert_eq!(
            reloaded(eng, &path),
            digest,
            "the reloaded copy keeps the author's digest"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// `Object.update_from_editmode()` returns whether it loaded edit data: false in Object mode,
/// true for an object in Edit mode with or without changes. prepare's check depends on that, so a
/// false means a real failure to flush and never a refusal of a valid scene.
#[test]
fn update_from_editmode_reports_whether_it_loaded_edit_data() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-boolean");
        assert_eq!(
            s.script(
                "await bpy.ops.mesh.primitive_cube_add({});
                 const cube = C.active_object;
                 const object = cube.update_from_editmode();
                 await bpy.ops.object.mode_set({mode: 'EDIT'});
                 const empty = cube.update_from_editmode();
                 await bpy.ops.mesh.select_all({action: 'SELECT'});
                 await bpy.ops.mesh.subdivide({number_cuts: 1});
                 const edited = cube.update_from_editmode();
                 return [object, empty, edited, cube.mode];"
            ),
            json!([false, true, true, "EDIT"]),
            "true only for an object in Edit mode"
        );
    });
}

/// A session saved next to its library stores the link as `//fig_lib.blend`; the exact copy keeps
/// that relative path, and the renderer's load of it still resolves the override and the edit,
/// at the author's digest.
#[test]
fn a_saved_session_with_a_relative_library_override_keeps_its_digest() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "render-flush-relative-override");
        let dir = temp_dir("relative");
        let library = dir.join("fig_lib.blend");
        let lib = json!({"lib": library.to_string_lossy()});
        s.script_params(BUILD_LIBRARY, lib.clone());
        s.ok("session.reset", json!({}));
        s.script_params(
            "D.libraries.load(params.lib, {collections: ['Fig'], link: true, override: true});",
            lib,
        );
        let main = dir.join("main.blend");
        s.script_params(
            "const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             ob.pass_index = 3;
             await ba.session.save({path: params.path});
             return 0;",
            json!({"path": main.to_string_lossy()}),
        );
        assert_eq!(
            s.script("return [D.filepath, D.libraries[0].filepath];"),
            json!([main.to_string_lossy(), "//fig_lib.blend"]),
            "the save stores the library beside it, relative"
        );

        s.script(
            "const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             ob.pass_index = 5;
             return 0;",
        );
        render_flush::prepare(eng).expect("prepare the override");
        let path = dir.join("relative.blend");
        let digest = export(eng, &path);
        eng.file_open_copy(&path)
            .expect("open the copy the renderer would");
        let loaded = s.script(
            "const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
             return [ob.pass_index, ob.override_library !== null, D.libraries[0].filepath];",
        );
        assert_eq!(
            (loaded[0].as_i64(), loaded[1].as_bool(), loaded[2].as_str()),
            (Some(5), Some(true), Some("//fig_lib.blend")),
            "the reloaded copy holds the edit and the relative link: {loaded}"
        );
        assert_eq!(
            reloaded(eng, &path),
            digest,
            "the reloaded copy keeps the author's digest"
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}
