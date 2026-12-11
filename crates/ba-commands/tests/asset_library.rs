//! Assets from a library .blend: what asset.library reports, what asset.load appends or links
//! (a rigged character with its action, driver, constraint, custom properties and material
//! intact), library overrides that make linked data editable, and catalogs assigned by path.
//!
//! The fixture library is built by a script in this test, not committed. Blender is
//! initialized once for this binary; sub-cases reset the file. No GPU, no render.
//! Run with --test-threads=1.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

/// Builds the library: a rigged character collection (armature with an action, a mesh with an
/// armature modifier, vertex groups, a material and a constraint, a driver reading a control
/// custom property), a light, and three data-blocks marked as assets in one catalog.
const BUILD_LIBRARY: &str = r#"const out = {};
await ba.session.reset({});
const coll = D.collections.new('HeroRig');
C.scene.collection.children.link(coll);
const arm = D.armatures.new('HeroArm');
const hero = D.objects.new('Hero', arm);
coll.objects.link(hero);
C.view_layer.objects.active = hero;
hero.select_set(true);
await bpy.ops.object.mode_set({mode: 'EDIT'}, {object: hero});
const root = arm.edit_bones.new('root');
root.head = [0, 0, 0];
root.tail = [0, 0, 1];
const spine = arm.edit_bones.new('spine');
spine.head = [0, 0, 1];
spine.tail = [0, 0, 2];
spine.parent = root;
spine.use_connect = true;
await bpy.ops.object.mode_set({mode: 'OBJECT'}, {object: hero});
const bodyMesh = D.meshes.new('HeroBodyMe');
bodyMesh.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                     [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                      [2, 6, 7, 3], [3, 7, 4, 0]]);
const body = D.objects.new('HeroBody', bodyMesh);
coll.objects.link(body);
body.parent = hero;
const md = body.modifiers.new('Armature', 'ARMATURE');
md.object = hero;
body.vertex_groups.new({name: 'spine'});
await bulk.vertex_groups({object: 'HeroBody', groups: [{name: 'spine', indices: new Int32Array([0, 1, 2, 3, 4, 5, 6, 7]), weights: 1}]});
const skin = D.materials.new('HeroSkin');
skin.use_nodes = true;
skin.node_tree.nodes.get('Principled BSDF').inputs.get('Base Color').default_value = [0.8, 0.4, 0.2, 1.0];
bodyMesh.materials.append(skin);
const follow = body.constraints.new('COPY_ROTATION');
follow.name = 'FollowRig';
follow.target = hero;
const pb = hero.pose.bones.get('spine');
pb.rotation_mode = 'XYZ';
pb.rotation_euler = [0, 0, 0];
pb.keyframe_insert('rotation_euler', {frame: 1});
pb.rotation_euler = [0.6, 0, 0];
pb.keyframe_insert('rotation_euler', {frame: 12});
hero.animation_data.action.name = 'HeroWave';
hero['lift'] = 0.5;
hero.id_properties_ui('lift').update({min: 0.0, max: 2.0});
hero['rig_version'] = '1.2';
hero['limits'] = [1, 2, 3];
const drive = body.driver_add('location', 2);
drive.driver.type = 'SCRIPTED';
drive.driver.expression = 'lift * 2';
const variable = drive.driver.variables.new();
variable.name = 'lift';
variable.type = 'SINGLE_PROP';
variable.targets[0].id = hero;
variable.targets[0].data_path = '["lift"]';
const ld = D.lights.new('KeyLightData', 'AREA');
ld.energy = 500;
const lo = D.objects.new('KeyLight', ld);
coll.objects.link(lo);
// Catalogs live beside the file, so the library gets its path first.
await ba.session.save({path: params.path});
function mark(id, description) {
  const catalog = D.libraries.catalog(id, 'character/hero');
  id.asset_data.description = description;
  id.asset_data.author = 'test';
  return catalog;
}
out.catalog = mark(coll, 'Rigged hero character');
mark(D.materials.get('HeroSkin'), 'Hero skin shader');
mark(lo, 'Area key light');
D.materials.get('HeroSkin').asset_data.tags.new('skin');
out.saved = await ba.session.save({path: params.path});
return out;"#;

/// What must survive an append: the rig, its action, the driver, the constraint and the
/// custom properties.
const PROBE_RIG: &str = "const hero = D.objects.get('Hero');\nconst body = D.objects.get('HeroBody');\nreturn {\n  bones: hero.pose.bones.keys(),\n  action: hero.animation_data.action.name,\n  props: {lift: hero['lift'], rig_version: hero['rig_version'], limits: hero['limits']},\n  modifier: {type: body.modifiers[0].type, target: body.modifiers[0].object.name},\n  constraint: {name: body.constraints[0].name, type: body.constraints[0].type, target: body.constraints[0].target.name},\n  vertex_groups: body.vertex_groups.keys(),\n  material: body.material_slots[0].material.name,\n  parent: body.parent.name,\n  drivers: body.animation_data.drivers.map((d) => ({path: d.data_path, expr: d.driver.expression, valid: d.driver.is_valid, target: d.driver.variables[0].targets[0].id.name})),\n  description: hero.asset_data === null ? null : hero.asset_data.description,\n};";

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
            state: SessionState::new("teartest-asset-library"),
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

    fn err(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.call(cmd, params.clone()) {
            Ok(value) => panic!("{cmd} {params} should have failed, got {value}"),
            Err(error) => error,
        }
    }

    /// A script's return value.
    fn script(&mut self, code: &str, params: Value) -> Value {
        let out = self.ok(
            "script.run",
            json!({"code": code, "params": params, "atomic": false, "full_result": true}),
        );
        out["result"].clone()
    }

    fn assert_schema(&self, cmd: &str, result: &Value) {
        let errors = ba_spec::validate_params(result, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result does not match its schema: {errors:?}\n{result}"
        );
    }
}

fn main_test(eng: &BlenderEngine) {
    let dir = std::env::temp_dir().join(format!("ba-asset-library-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let library = dir.join("hero_lib.blend");
    let path = library.to_string_lossy().to_string();
    let mut s = Session::new(eng);

    let built = s.script(BUILD_LIBRARY, json!({"path": path}));
    assert!(library.is_file(), "library not written: {built}");
    let catalog_id = built["catalog"]["id"]
        .as_str()
        .expect("catalog id")
        .to_string();

    listing_reports_contents_and_assets(&mut s, &path, &catalog_id);
    append_keeps_the_rig_intact(&mut s, &path);
    link_with_override_is_editable(&mut s, &path);
    a_material_and_a_light_append_by_name(&mut s, &path);
    a_missing_name_is_not_found(&mut s, &path);
    a_load_with_nothing_to_load_raises(&mut s, &path);
    what_no_scene_has_is_reported(&mut s, &path);
    the_load_flags_do_what_they_say(&mut s, &path, &dir);
    catalogs_are_assigned_by_path(&mut s, &dir);
    loading_a_blend_has_one_way(&mut s);

    let _ = std::fs::remove_dir_all(&dir);
}

/// asset.library reports every data-block by bpy.data collection, and the assets with their
/// description, catalog path and tags, without opening the file as a scene.
fn listing_reports_contents_and_assets(s: &mut Session<'_>, path: &str, catalog_id: &str) {
    let listed = s.ok("asset.library", json!({"path": path}));
    s.assert_schema("asset.library", &listed);
    let blocks = &listed["datablocks"];
    for (plural, name) in [
        ("collections", "HeroRig"),
        ("objects", "Hero"),
        ("objects", "HeroBody"),
        ("objects", "KeyLight"),
        ("armatures", "HeroArm"),
        ("materials", "HeroSkin"),
        ("actions", "HeroWave"),
        ("lights", "KeyLightData"),
    ] {
        let names = blocks[plural]
            .as_array()
            .unwrap_or_else(|| panic!("no {plural} in {listed}"));
        assert!(
            names.iter().any(|item| item == name),
            "{plural} should list {name}: {listed}"
        );
    }
    assert_eq!(listed["asset_count"], json!(3), "{listed}");
    let assets = listed["assets"].as_array().expect("assets");
    let hero = assets
        .iter()
        .find(|asset| asset["name"] == json!("HeroRig"))
        .unwrap_or_else(|| panic!("no HeroRig asset: {listed}"));
    assert_eq!(hero["type"], json!("collections"));
    assert_eq!(hero["description"], json!("Rigged hero character"));
    assert_eq!(hero["author"], json!("test"));
    assert_eq!(hero["catalog_id"], json!(catalog_id));
    assert_eq!(
        hero["catalog"],
        json!("character/hero"),
        "catalog path resolved"
    );
    let skin = assets
        .iter()
        .find(|asset| asset["name"] == json!("HeroSkin"))
        .expect("material asset");
    assert_eq!(skin["tags"], json!(["skin"]));
    // The library's catalogs come with the listing, not from a call of their own.
    assert_eq!(
        listed["catalogs"],
        json!([{
            "id": catalog_id,
            "path": "character/hero",
            "simple_name": "character-hero",
        }]),
        "{listed}"
    );

    // Only the assets, and only the types asked for.
    let marked = s.ok(
        "asset.library",
        json!({"path": path, "assets_only": true, "types": ["collections"]}),
    );
    assert_eq!(marked["datablocks"]["collections"], json!(["HeroRig"]));
    assert!(
        marked["datablocks"].get("objects").is_none(),
        "objects were not asked for: {marked}"
    );
    assert_eq!(marked["asset_count"], json!(1), "{marked}");

    // An unknown bpy.data collection name is refused, naming the ones that exist.
    let error = s.err("asset.library", json!({"path": path, "types": ["object"]}));
    assert!(
        error.message.contains("object") && error.message.contains("objects"),
        "{error:?}"
    );
}

/// Appending the character collection brings its rig, action, driver, constraint, custom
/// properties, vertex groups and material, and the driver still drives after the append.
fn append_keeps_the_rig_intact(s: &mut Session<'_>, path: &str) {
    s.ok("session.reset", json!({}));
    let loaded = s.ok(
        "asset.load",
        json!({"path": path, "datablocks": {"collections": ["HeroRig"]}}),
    );
    s.assert_schema("asset.load", &loaded);
    assert_eq!(loaded["link"], json!(false));
    assert_eq!(loaded["datablocks"]["collections"], json!(["HeroRig"]));
    assert_eq!(loaded["loaded_count"], json!(1), "{loaded}");
    assert_eq!(loaded["libraries"], json!([]), "append keeps no library");

    // Nothing is instantiated, as with bpy's loader: the scene gets the collection here.
    let linked = s.script(
        "C.scene.collection.children.link(D.collections.get('HeroRig'));
         return C.scene.collection.children.keys();",
        json!({}),
    );
    assert_eq!(linked, json!(["HeroRig"]), "{linked}");

    let rig = s.script(PROBE_RIG, json!({}));
    assert_eq!(rig["bones"], json!(["root", "spine"]), "{rig}");
    assert_eq!(rig["action"], json!("HeroWave"), "{rig}");
    assert_eq!(rig["props"]["lift"], json!(0.5), "{rig}");
    assert_eq!(rig["props"]["rig_version"], json!("1.2"), "{rig}");
    assert_eq!(rig["props"]["limits"], json!([1, 2, 3]), "{rig}");
    assert_eq!(rig["modifier"]["type"], json!("ARMATURE"), "{rig}");
    assert_eq!(rig["modifier"]["target"], json!("Hero"), "{rig}");
    assert_eq!(rig["constraint"]["type"], json!("COPY_ROTATION"), "{rig}");
    assert_eq!(rig["constraint"]["target"], json!("Hero"), "{rig}");
    assert_eq!(rig["vertex_groups"], json!(["spine"]), "{rig}");
    assert_eq!(rig["material"], json!("HeroSkin"), "{rig}");
    assert_eq!(rig["parent"], json!("Hero"), "{rig}");
    assert_eq!(rig["drivers"][0]["expr"], json!("lift * 2"), "{rig}");
    assert_eq!(rig["drivers"][0]["valid"], json!(true), "{rig}");
    assert_eq!(rig["drivers"][0]["target"], json!("Hero"), "{rig}");

    // The action plays: the keyed bone has turned by frame 12.
    let posed = s.ok(
        "scene.object_inspect",
        json!({"objects": ["Hero"], "frames": [1, 12], "bones": true}),
    );
    let tail_at = |frame: usize| {
        posed["frames"][frame]["objects"][0]["bones"][1]["tail"][1]
            .as_f64()
            .unwrap_or_else(|| panic!("bone tail missing: {posed}"))
    };
    assert!(tail_at(0).abs() < 1e-6, "bone at rest on frame 1: {posed}");
    assert!(tail_at(1) < -0.4, "bone rotated on frame 12: {posed}");

    // The driver drives: the control moves the body.
    let z = |s: &mut Session<'_>| {
        s.ok(
            "scene.object_inspect",
            json!({"objects": ["HeroBody"], "frames": [1]}),
        )["frames"][0]["objects"][0]["location"][2]
            .as_f64()
            .expect("location z")
    };
    assert!((z(s) - 1.0).abs() < 1e-6, "lift 0.5 drives z to 1");
    s.script("D.objects['Hero']['lift'] = 1.5;", json!({}));
    assert!((z(s) - 3.0).abs() < 1e-6, "lift 1.5 drives z to 3");
}

/// link keeps the data read-only and in the library; override: true adds a fully editable
/// override of the hierarchy, so the rig poses while the source stays linked.
fn link_with_override_is_editable(s: &mut Session<'_>, path: &str) {
    s.ok("session.reset", json!({}));
    let linked = s.ok(
        "asset.load",
        json!({"path": path, "datablocks": {"objects": ["Hero"]}, "link": true}),
    );
    s.assert_schema("asset.load", &linked);
    assert_eq!(linked["libraries"], json!([path]), "{linked}");
    let state = s.script(
        "const hero = D.objects.get('Hero');
         const out = {library: hero.library === null ? null : hero.library.filepath, override: hero.override_library !== null};
         try { hero.location = [1, 0, 0]; out.write = 'allowed'; } catch (e) { out.write = String(e); }
         return out;",
        json!({}),
    );
    assert_eq!(state["library"], json!(path), "{state}");
    assert_eq!(state["override"], json!(false), "{state}");
    assert!(
        state["write"].as_str().unwrap().contains("read-only"),
        "linked data stays read-only: {state}"
    );

    s.ok("session.reset", json!({}));
    let overridden = s.ok(
        "asset.load",
        json!({
            "path": path,
            "datablocks": {"collections": ["HeroRig"]},
            "link": true,
            "override": true,
        }),
    );
    s.assert_schema("asset.load", &overridden);
    assert_eq!(overridden["override"], json!(true));
    assert_eq!(overridden["datablocks"]["collections"], json!(["HeroRig"]));
    let edited = s.script(
        "const coll = D.collections.get('HeroRig');
         const hero = D.objects.filter((o) => o.library === null && o.name === 'Hero')[0];
         const out = {
           override_of: coll.override_library === null ? null : coll.override_library.reference.name,
           scene_children: C.scene.collection.children.keys(),
           sources_linked: D.objects.filter((o) => o.library !== null).map((o) => o.name).sort(),
         };
         hero.location = [1, 0, 0];
         // The override's action is still the library's HeroWave: linked, so read-only and
         // unkeyable. A pose written under it would not persist, so the override gets an
         // action of its own and the pose is keyed into that.
         const spine = hero.pose.bones.get('spine');
         out.linked_action_editable = hero.animation_data.action.library === null;
         hero.animation_data.action = D.actions.new('HeroWaveOverride');
         spine.rotation_euler = [0.3, 0, 0];
         spine.keyframe_insert('rotation_euler', {frame: 1});
         out.posed_action = {name: hero.animation_data.action.name, local: hero.animation_data.action.library === null};
         out.moved = hero.location.toArray();
         out.posed = spine.rotation_euler.toArray()[0];
         return out;",
        json!({}),
    );
    assert_eq!(edited["override_of"], json!("HeroRig"), "{edited}");
    assert_eq!(edited["scene_children"], json!(["HeroRig"]), "{edited}");
    assert_eq!(
        edited["sources_linked"],
        json!(["Hero", "HeroBody", "KeyLight"]),
        "the library's objects stay linked: {edited}"
    );
    assert_eq!(edited["moved"][0].as_f64(), Some(1.0), "{edited}");
    assert_eq!(
        edited["linked_action_editable"],
        json!(false),
        "the override keeps the library's linked action until it replaces it: {edited}"
    );
    assert_eq!(
        edited["posed_action"],
        json!({"name": "HeroWaveOverride", "local": true}),
        "the pose is keyed into the override's own action: {edited}"
    );
    assert!(
        (edited["posed"].as_f64().unwrap() - 0.3).abs() < 1e-6,
        "the override poses: {edited}"
    );

    // override without link has nothing to override.
    let error = s.err(
        "asset.load",
        json!({"path": path, "datablocks": {"objects": ["Hero"]}, "override": true}),
    );
    assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
    assert!(error.message.contains("link"), "{error:?}");
}

/// A material and a light preset come in by name, under their final names.
fn a_material_and_a_light_append_by_name(s: &mut Session<'_>, path: &str) {
    s.ok("session.reset", json!({}));
    let loaded = s.ok(
        "asset.load",
        json!({
            "path": path,
            "datablocks": {"materials": ["HeroSkin"], "objects": ["KeyLight"]},
        }),
    );
    s.assert_schema("asset.load", &loaded);
    assert_eq!(loaded["datablocks"]["materials"], json!(["HeroSkin"]));
    assert_eq!(loaded["datablocks"]["objects"], json!(["KeyLight"]));
    assert_eq!(loaded["loaded_count"], json!(2), "{loaded}");
    let look = s.script(
        "const light = D.objects.get('KeyLight');
         return {
           energy: light.data.energy,
           light_type: light.data.type,
           base_color: D.materials.get('HeroSkin').node_tree.nodes.get('Principled BSDF').inputs.get('Base Color').default_value.toArray(),
           description: D.materials.get('HeroSkin').asset_data.description,
         };",
        json!({}),
    );
    assert_eq!(look["energy"].as_f64(), Some(500.0), "{look}");
    assert_eq!(look["light_type"], json!("AREA"), "{look}");
    assert!(
        (look["base_color"][0].as_f64().unwrap() - 0.8).abs() < 1e-5,
        "the material came with its nodes: {look}"
    );
    assert_eq!(look["description"], json!("Hero skin shader"), "{look}");
}

/// A name the library does not have fails before anything is loaded.
fn a_missing_name_is_not_found(s: &mut Session<'_>, path: &str) {
    s.ok("session.reset", json!({}));
    let error = s.err(
        "asset.load",
        json!({"path": path, "datablocks": {"objects": ["Hero", "NoSuchObject"]}}),
    );
    assert_eq!(error.code, ErrorCode::NotFound, "{error:?}");
    assert!(error.message.contains("NoSuchObject"), "{error:?}");
    let names = s.script("return D.objects.keys();", json!({}));
    assert_eq!(names, json!([]), "nothing was loaded: {names}");
}

/// A load with nothing selected raises instead of quietly listing the library: an empty
/// selector, a selector naming nothing, only the flags a load reads, and an unknown key. A
/// bare load(path) is the listing, and so is one narrowed by the listing's own filters
/// (assets_only, types).
fn a_load_with_nothing_to_load_raises(s: &mut Session<'_>, path: &str) {
    s.ok("session.reset", json!({}));
    let tried = s.script(
        "const out = {};
         function attempt(label, options) {
           try { D.libraries.load(params.path, options); out[label] = 'loaded'; }
           catch (e) { out[label] = String(e); }
         }
         attempt('empty_selector', {});
         attempt('no_names', {collections: []});
         attempt('link_only', {link: true});
         attempt('load_flags', {link: true, override: true, relative: true, reuse_local: true});
         attempt('unknown_type', {collection: ['HeroRig']});
         attempt('unknown_key', {bogus: 1});
         out.loaded_nothing = D.objects.length + D.collections.length;
         return out;",
        json!({"path": path}),
    );
    for refused in ["empty_selector", "no_names", "link_only", "load_flags"] {
        let message = tried[refused].as_str().unwrap_or("loaded");
        assert!(
            message.contains("nothing to load") && message.contains("collections"),
            "{refused} should name the selectors: {message}"
        );
    }
    // A selector naming a collection bpy.data has not got reaches asset.load, which says so;
    // an unknown key is refused too, neither passing for a flag.
    assert!(
        tried["unknown_type"]
            .as_str()
            .unwrap_or_default()
            .contains("Unknown data-block type"),
        "{tried}"
    );
    assert_ne!(tried["unknown_key"], json!("loaded"), "{tried}");
    assert_eq!(
        tried["loaded_nothing"],
        json!(0),
        "nothing came in: {tried}"
    );

    // The listing form is unchanged, its type keys are bpy.data's collection names, and
    // types the library has nothing of are left out rather than present as empty arrays.
    // assets_only narrows the same listing to the library's assets (it is not a load with
    // nothing selected), and types narrows it to the collections named.
    let listing = s.script(
        "const listed = D.libraries.load(params.path);
         const fixed = ['path', 'version', 'assets', 'catalogs'];
         const types = Object.keys(listed).filter((key) => !fixed.includes(key));
         const assets = D.libraries.load(params.path, {assets_only: true});
         const typed = D.libraries.load(params.path, {types: ['objects']});
         return {
           types: types.sort(),
           all_are_bpy_data_collections: types.every((key) => D[key] !== undefined && typeof D[key].keys === 'function'),
           none_empty: types.every((key) => listed[key].length > 0),
           absent: ['cameras', 'images', 'worlds'].filter((key) => listed[key] !== undefined),
           objects: listed.objects,
           asset_objects: assets.objects,
           asset_types: Object.keys(assets).filter((key) => !fixed.includes(key)).sort(),
           typed_objects: typed.objects,
           typed_types: Object.keys(typed).filter((key) => !fixed.includes(key)).sort(),
         };",
        json!({"path": path}),
    );
    assert_eq!(
        listing["all_are_bpy_data_collections"],
        json!(true),
        "{listing}"
    );
    assert_eq!(listing["none_empty"], json!(true), "{listing}");
    assert_eq!(listing["absent"], json!([]), "{listing}");
    assert_eq!(
        listing["types"],
        json!([
            "actions",
            "armatures",
            "collections",
            "lights",
            "materials",
            "meshes",
            "objects",
            "scenes",
            "workspaces"
        ]),
        "{listing}"
    );
    // assets_only lists, filtered: objects keeps only the object marked as an asset, and the
    // types with no assets are left out.
    assert_eq!(listing["asset_objects"], json!(["KeyLight"]), "{listing}");
    assert!(
        !listing["asset_types"]
            .as_array()
            .unwrap()
            .contains(&json!("armatures")),
        "{listing}"
    );
    for want in ["collections", "materials", "objects"] {
        assert!(
            listing["asset_types"]
                .as_array()
                .unwrap()
                .contains(&json!(want)),
            "assets_only keeps {want}: {listing}"
        );
    }
    // types lists the collections named, with the same names as the whole listing.
    assert_eq!(listing["typed_objects"], listing["objects"], "{listing}");
    assert_eq!(listing["typed_types"], json!(["objects"]), "{listing}");
}

/// Loaded data is file-level: a collection or object no scene references is reported in
/// not_in_scene, which is absent once everything loaded is in a scene.
fn what_no_scene_has_is_reported(s: &mut Session<'_>, path: &str) {
    let load = |s: &mut Session<'_>, params: Value| -> Value {
        let result = s.ok("asset.load", params);
        s.assert_schema("asset.load", &result);
        result
    };

    // A collection, loaded and not linked: in the file, in no scene.
    s.ok("session.reset", json!({}));
    let loaded = load(
        s,
        json!({"path": path, "datablocks": {"collections": ["HeroRig"]}}),
    );
    assert_eq!(
        loaded["not_in_scene"],
        json!([{"type": "collections", "name": "HeroRig"}]),
        "{loaded}"
    );

    // Linked into the scene, that collection is no longer reported; the second append is a
    // new copy, and that one is.
    let linked = s.script(
        "C.scene.collection.children.link(D.collections.get('HeroRig'));
         return C.scene.collection.children.keys();",
        json!({}),
    );
    assert_eq!(linked, json!(["HeroRig"]), "{linked}");
    let again = load(
        s,
        json!({"path": path, "datablocks": {"collections": ["HeroRig"]}}),
    );
    assert_eq!(
        again["not_in_scene"],
        json!([{"type": "collections", "name": "HeroRig.001"}]),
        "only the copy no scene has: {again}"
    );

    // An object loaded on its own behaves the same.
    s.ok("session.reset", json!({}));
    let object = load(
        s,
        json!({"path": path, "datablocks": {"objects": ["KeyLight"]}}),
    );
    assert_eq!(
        object["not_in_scene"],
        json!([{"type": "objects", "name": "KeyLight"}]),
        "{object}"
    );
    s.script(
        "C.scene.collection.objects.link(D.objects.get('KeyLight'));",
        json!({}),
    );
    let object_again = load(
        s,
        json!({"path": path, "datablocks": {"objects": ["KeyLight"]}}),
    );
    assert_eq!(
        object_again["not_in_scene"],
        json!([{"type": "objects", "name": "KeyLight.001"}]),
        "{object_again}"
    );

    // Absent when everything loaded is in a scene: an override is instantiated, and a
    // material belongs to the file by nature.
    s.ok("session.reset", json!({}));
    let overridden = load(
        s,
        json!({
            "path": path,
            "datablocks": {"collections": ["HeroRig"]},
            "link": true,
            "override": true,
        }),
    );
    assert!(
        overridden.get("not_in_scene").is_none(),
        "an override is in the scene: {overridden}"
    );
    s.ok("session.reset", json!({}));
    let material = load(
        s,
        json!({"path": path, "datablocks": {"materials": ["HeroSkin"]}}),
    );
    assert!(
        material.get("not_in_scene").is_none(),
        "a material is used through a reference, not a scene: {material}"
    );
}

/// reuse_local appends an already appended data-block once, assets_only sees only assets, and
/// relative stores the library path relative to the open .blend.
fn the_load_flags_do_what_they_say(s: &mut Session<'_>, path: &str, dir: &std::path::Path) {
    s.ok("session.reset", json!({}));
    let one = json!({"path": path, "datablocks": {"materials": ["HeroSkin"]}});
    let first = s.ok("asset.load", one.clone());
    assert_eq!(first["datablocks"]["materials"], json!(["HeroSkin"]));
    let mut reuse = one.clone();
    reuse["reuse_local"] = json!(true);
    let reused = s.ok("asset.load", reuse);
    assert_eq!(
        reused["datablocks"]["materials"],
        json!(["HeroSkin"]),
        "reuse_local appends no second copy: {reused}"
    );
    let copy = s.ok("asset.load", one);
    assert_eq!(
        copy["datablocks"]["materials"],
        json!(["HeroSkin.001"]),
        "without it Blender makes a copy: {copy}"
    );

    // HeroBody is in the library but not marked as an asset.
    s.ok("session.reset", json!({}));
    let error = s.err(
        "asset.load",
        json!({"path": path, "datablocks": {"objects": ["HeroBody"]}, "assets_only": true}),
    );
    assert_eq!(error.code, ErrorCode::NotFound, "{error:?}");
    assert!(
        error
            .fix_hint
            .as_deref()
            .unwrap_or_default()
            .contains("assets_only"),
        "{error:?}"
    );
    let asset = s.ok(
        "asset.load",
        json!({"path": path, "datablocks": {"collections": ["HeroRig"]}, "assets_only": true}),
    );
    assert_eq!(asset["datablocks"]["collections"], json!(["HeroRig"]));

    s.ok("session.reset", json!({}));
    s.ok("session.save", json!({"path": dir.join("host.blend")}));
    s.ok(
        "asset.load",
        json!({
            "path": path,
            "datablocks": {"collections": ["HeroRig"]},
            "link": true,
            "relative": true,
        }),
    );
    let stored = s.script("return D.libraries.map((l) => l.filepath);", json!({}));
    assert_eq!(stored, json!(["//hero_lib.blend"]), "{stored}");
}

/// One call per asset: D.libraries.catalog(datablock, 'prop/set/crate') creates the catalog in
/// the file being authored if it is missing, assigns it, and reads the path back without one.
/// The same path twice is one catalog, and the file keeps the lines it already had.
fn catalogs_are_assigned_by_path(s: &mut Session<'_>, dir: &std::path::Path) {
    let library = dir.join("props.blend");
    let path = library.to_string_lossy().to_string();
    let file = dir.join("blender_assets.cats.txt");
    let before = std::fs::read_to_string(&file).expect("the library's catalog file exists");

    s.ok("session.reset", json!({}));
    let marked = s.script(
        "const crateMesh = D.meshes.new('CrateMe');
         crateMesh.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                               [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                                [2, 6, 7, 3], [3, 7, 4, 0]]);
         C.scene.collection.objects.link(D.objects.new('Crate', crateMesh));
         const barrelMesh = D.meshes.new('BarrelMe');
         barrelMesh.from_pydata([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                                 [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [],
                                [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                                 [2, 6, 7, 3], [3, 7, 4, 0]]);
         C.scene.collection.objects.link(D.objects.new('Barrel', barrelMesh));
         const out = {};
         try { D.libraries.catalog(D.objects.get('Crate'), 'prop/set/crate'); } catch (e) { out.unsaved = String(e); }
         await ba.session.save({path: params.path});
         out.first = D.libraries.catalog(D.objects.get('Crate'), 'prop/set/crate');
         D.objects.get('Crate').asset_data.description = 'Crate asset';
         out.again = D.libraries.catalog(D.objects.get('Barrel'), 'prop/set/crate');
         out.marked_by_the_call = D.objects.get('Barrel').asset_data !== null;
         out.crate_id = D.objects.get('Crate').asset_data.catalog_id;
         out.barrel_id = D.objects.get('Barrel').asset_data.catalog_id;
         out.read_back = D.libraries.catalog(D.objects.get('Crate'));
         out.unmarked = D.libraries.catalog(D.objects.new('NotAnAsset', null));
         await ba.session.save({path: params.path});
         return out;",
        json!({"path": path}),
    );
    assert!(
        marked["unsaved"]
            .as_str()
            .unwrap_or_default()
            .contains("save it first"),
        "a file without a path has nowhere to put catalogs: {marked}"
    );
    assert_eq!(marked["first"]["path"], json!("prop/set/crate"), "{marked}");
    assert_eq!(marked["first"]["created"], json!(true), "{marked}");
    assert_eq!(
        marked["first"]["simple_name"],
        json!("prop-set-crate"),
        "{marked}"
    );
    assert_eq!(marked["again"]["created"], json!(false), "{marked}");
    assert_eq!(
        marked["again"]["id"], marked["first"]["id"],
        "the same path is one catalog: {marked}"
    );
    assert_eq!(marked["marked_by_the_call"], json!(true), "{marked}");
    assert_eq!(
        marked["crate_id"], marked["barrel_id"],
        "both assets are in one catalog: {marked}"
    );
    assert_eq!(
        marked["read_back"]["path"],
        json!("prop/set/crate"),
        "the same call without a path reads it back: {marked}"
    );
    assert_eq!(
        marked["unmarked"],
        json!(null),
        "a data-block that is not an asset has no catalog: {marked}"
    );

    // Blender's format, and the entries that were there before are untouched.
    let after = std::fs::read_to_string(&file).expect("catalog file");
    assert_eq!(
        &after[..before.len()],
        before,
        "earlier bytes kept: {after}"
    );
    assert!(after.contains("VERSION 1"), "{after}");
    let id = marked["first"]["id"].as_str().unwrap();
    assert!(
        after.contains(&format!("{id}:prop/set/crate:prop-set-crate")),
        "UUID:path:simple_name line: {after}"
    );

    // Reopening the saved library resolves the catalog path again, and the listing reports it.
    let reopened = s.script(
        "await ba.session.open({path: params.path});
         const ob = D.objects.get('Crate');
         return {
           description: ob.asset_data.description,
           catalog_id: ob.asset_data.catalog_id,
           catalog: D.libraries.catalog(ob).path,
         };",
        json!({"path": path}),
    );
    assert_eq!(reopened["description"], json!("Crate asset"), "{reopened}");
    assert_eq!(reopened["catalog_id"], marked["crate_id"], "{reopened}");
    assert_eq!(reopened["catalog"], json!("prop/set/crate"), "{reopened}");

    let listed = s.ok("asset.catalog", json!({"path": path}));
    s.assert_schema("asset.catalog", &listed);
    assert_eq!(listed["exists"], json!(true), "{listed}");
    assert_eq!(listed["created"], json!([]), "{listed}");
    let paths: Vec<&str> = listed["catalogs"]
        .as_array()
        .expect("catalogs")
        .iter()
        .map(|catalog| catalog["path"].as_str().unwrap())
        .collect();
    assert!(
        paths.contains(&"character/hero") && paths.contains(&"prop/set/crate"),
        "both catalogs listed: {listed}"
    );
    let assets = s.ok("asset.library", json!({"path": path, "assets_only": true}));
    let crate_asset = assets["assets"]
        .as_array()
        .expect("assets")
        .iter()
        .find(|asset| asset["name"] == json!("Crate"))
        .unwrap_or_else(|| panic!("no Crate asset: {assets}"));
    assert_eq!(crate_asset["catalog"], json!("prop/set/crate"), "{assets}");
}

/// asset.load is the only way in: there is no second command that reads a .blend.
fn loading_a_blend_has_one_way(s: &mut Session<'_>) {
    let commands = s.handlers.names();
    assert!(
        commands.iter().any(|name| name == "asset.load"),
        "{commands:?}"
    );
    for gone in ["asset.import", "asset.append", "asset.link"] {
        assert!(
            !commands.iter().any(|name| name == gone),
            "{gone} should not exist: {commands:?}"
        );
    }
    assert!(
        s.specs.get("asset.import").is_none(),
        "spec still registered"
    );
}

#[test]
fn assets_come_from_a_library_blend() {
    shared_engine(main_test);
}
