//! What a reopen of a saved file drops from library-override data, and session.save's warning
//! about it: copies of override data, custom properties no override stores, edits a stale
//! override rule overrules, libraries whose file is gone. Every case is checked against a real
//! save and reopen; a save with nothing at risk carries no problems. Also
//! bpy_struct.property_overridable_library_set / is_property_overridable_library.
//!
//! The fixture library is built by a script in this test, not committed. Blender is
//! initialized once for this binary. No GPU, no render. Run with --test-threads=1.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};
use std::path::Path;

/// The library: collection Fig with a mesh object carrying custom property tint and material
/// Skin, which a driver on tint makes part of the override hierarchy (an override itself).
const BUILD_LIBRARY: &str = r#"await ba.session.reset({});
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
return await ba.session.save({path: params.path});"#;

/// Every case starts from a fresh scene with Fig linked as an override: ob, skin (its override
/// material) and drop(id, path), which removes the override rule of that RNA path.
const LINK: &str = r#"await ba.session.reset({});
D.libraries.load(params.lib, {collections: ['Fig'], link: true, override: true});
const ob = D.objects.find((o) => o.name === 'Fig' && !o.library);
const skin = D.materials.find((m) => m.name === 'Skin' && m.override_library);
const drop = (id, path) => { const props = id.override_library.properties; props.remove([...props].find((p) => p.rna_path === path)); };
"#;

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
            state: SessionState::new("teartest-override-reopen"),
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

    /// The whole script.run result (result, problems, ...).
    fn run(&mut self, code: &str, params: Value) -> Value {
        self.ok(
            "script.run",
            json!({"code": code, "params": params, "atomic": false, "full_result": true}),
        )
    }

    fn script(&mut self, code: &str, params: Value) -> Value {
        self.run(code, params)["result"].clone()
    }

    fn assert_schema(&self, cmd: &str, result: &Value) {
        let errors = ba_spec::validate_params(result, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result does not match its schema: {errors:?}\n{result}"
        );
    }
}

struct Fixture {
    lib: String,
    out: String,
}

/// The codes of a problems block's issues.
fn codes(problems: &Value) -> Vec<String> {
    problems["top"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|issue| issue["code"].as_str().map(str::to_string))
        .collect()
}

/// The save's warning of `code`, asserting the run surfaced the same one.
fn warning<'v>(run: &Value, saved: &'v Value, code: &str) -> &'v Value {
    let issue = saved["problems"]["top"]
        .as_array()
        .and_then(|top| top.iter().find(|issue| issue["code"] == code))
        .unwrap_or_else(|| panic!("no {code} warning in the save: {saved}"));
    assert_eq!(issue["severity"], "warning", "{issue}");
    assert!(
        codes(&run["problems"]).iter().any(|c| c == code),
        "the run's own problems carry the save's {code} warning: {run}"
    );
    issue
}

/// LINK + `edit`, then a save inside the run: (the whole run, the save's result).
fn save_case(s: &mut Session<'_>, fx: &Fixture, edit: &str) -> (Value, Value) {
    let code = format!("{LINK}{edit}\nreturn await ba.session.save({{path: params.out}});");
    let run = s.run(&code, json!({"lib": fx.lib, "out": fx.out}));
    let saved = run["result"].clone();
    s.assert_schema("session.save", &saved);
    (run, saved)
}

/// The saved file reopened: `probe` evaluated with ob (the override object) bound.
fn reopened(s: &mut Session<'_>, fx: &Fixture, probe: &str) -> Value {
    let code = format!(
        "await ba.session.open({{path: params.out}});\nconst ob = D.objects.find((o) => o.name === 'Fig' && !o.library);\nreturn {probe};"
    );
    s.script(&code, json!({"out": fx.out}))
}

fn main_test(eng: &BlenderEngine) {
    let dir = std::env::temp_dir().join(format!("ba-override-reopen-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let library = dir.join("fig_lib.blend");
    let fx = Fixture {
        lib: library.to_string_lossy().to_string(),
        out: dir.join("scene.blend").to_string_lossy().to_string(),
    };
    let mut s = Session::new(eng);
    let built = s.script(BUILD_LIBRARY, json!({"path": fx.lib}));
    assert!(library.is_file(), "library not written: {built}");

    nothing_at_risk_saves_silently(&mut s, &fx);
    a_copy_of_override_data_is_dropped(&mut s, &fx);
    a_stale_override_rule_empties_an_object_slot(&mut s, &fx);
    custom_properties_no_override_stores_revert(&mut s, &fx);
    a_missing_library_is_reported(&mut s, &fx, &dir);
    property_overridable_library_set_is_bpy_identical(&mut s, &fx);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Overridable edits survive, and neither session.save nor the run carries a problems block
/// for them.
fn nothing_at_risk_saves_silently(s: &mut Session<'_>, fx: &Fixture) {
    let (run, saved) = save_case(s, fx, "ob.pass_index = 3;\nskin.roughness = 0.25;");
    assert!(saved.get("problems").is_none(), "{saved}");
    assert!(run.get("problems").is_none(), "{run}");
    let direct = s.ok("session.save", json!({"path": fx.out}));
    assert!(direct.get("problems").is_none(), "{direct}");
    let back = reopened(
        s,
        fx,
        "{pass_index: ob.pass_index, roughness: D.materials.find((m) => m.name === 'Skin' && m.override_library).roughness}",
    );
    assert_eq!(back["pass_index"], json!(3), "{back}");
    assert!(
        (back["roughness"].as_f64().unwrap() - 0.25).abs() < 1e-6,
        "{back}"
    );
}

/// ID.copy() of override data is another override of the same reference. A copy that took the
/// original's only use is what the file holds of that reference (the save leaves out an unused
/// override beside a used one of its reference), so it comes back. While the original is still used, on reopen
/// the slot gets the original back and the copy is gone. A local copy (make_local) with the
/// slot's stale rule removed survives.
fn a_copy_of_override_data_is_dropped(s: &mut Session<'_>, fx: &Fixture) {
    let (run, saved) = save_case(
        s,
        fx,
        "const copy = skin.copy();\nob.data.materials[0] = copy;\nif (skin.users !== 0) throw new Error('the original is still used');",
    );
    assert!(saved.get("problems").is_none(), "{saved}");
    assert!(run.get("problems").is_none(), "{run}");
    let back = reopened(
        s,
        fx,
        "{slot: ob.data.materials[0].name, override: ob.data.materials[0].override_library !== null}",
    );
    assert_eq!(
        back,
        json!({"slot": "Skin.001", "override": true}),
        "the copy that replaced the original's only use survives"
    );

    let (run, saved) = save_case(
        s,
        fx,
        "const other = D.objects.new('Other', D.meshes.new('OtherMe'));\nC.scene.collection.objects.link(other);\nother.data.materials.append(skin);\nconst copy = skin.copy();\nob.data.materials[0] = copy;\nif (copy.override_library === null) throw new Error('the copy is not an override');",
    );
    let issue = warning(&run, &saved, "override_copy_dropped");
    assert_eq!(issue["count"], json!(1), "{issue}");
    assert_eq!(issue["object"], json!("Skin.001"), "{issue}");
    let back = reopened(
        s,
        fx,
        "{slot: ob.data.materials[0].name, copy: D.materials.get('Skin.001') !== null}",
    );
    assert_eq!(
        back,
        json!({"slot": "Skin", "copy": false}),
        "the copy is dropped"
    );

    let (run, saved) = save_case(
        s,
        fx,
        "const copy = skin.copy();\ncopy.make_local();\nob.data.materials[0] = copy;\ndrop(ob.data, 'materials');",
    );
    assert!(saved.get("problems").is_none(), "{saved}");
    assert!(run.get("problems").is_none(), "{run}");
    let back = reopened(
        s,
        fx,
        "{slot: ob.data.materials[0].name, local: ob.data.materials[0].override_library === null && ob.data.materials[0].library === null}",
    );
    assert_eq!(
        back,
        json!({"slot": "Skin.001", "local": true}),
        "the local copy survives"
    );
}

/// An object-linked material slot set after the override was made: the stored material rule
/// precedes the link rule, so the slot comes back empty, unless that rule is removed first.
fn a_stale_override_rule_empties_an_object_slot(s: &mut Session<'_>, fx: &Fixture) {
    const ASSIGN: &str = "ob.material_slots[0].link = 'OBJECT';\nob.material_slots[0].material = D.materials.new('Mine');";
    let (run, saved) = save_case(s, fx, ASSIGN);
    let issue = warning(&run, &saved, "override_stale_rule");
    assert_eq!(issue["count"], json!(1), "{issue}");
    assert_eq!(issue["object"], json!("Fig"), "{issue}");
    // The hint is the removal itself: run as written, it lets the edit survive.
    let removal = issue["fix_hint"].as_str().expect("fix_hint");
    let removal = &removal[removal.find("const props").expect("the removal")..];
    let removal = &removal[..removal.find("; the save").expect("its end") + 1];
    let fixed = save_case(s, fx, &format!("{ASSIGN}\n{removal}")).1;
    assert!(fixed.get("problems").is_none(), "{fixed}");
    let back = reopened(
        s,
        fx,
        "ob.material_slots[0].material === null ? null : ob.material_slots[0].material.name",
    );
    assert_eq!(back, json!("Mine"), "the hint's removal keeps the slot");
    let (run, saved) = save_case(s, fx, ASSIGN);
    warning(&run, &saved, "override_stale_rule");
    let probe = "{link: ob.material_slots[0].link, material: ob.material_slots[0].material === null ? null : ob.material_slots[0].material.name}";
    let back = reopened(s, fx, probe);
    assert_eq!(
        back,
        json!({"link": "OBJECT", "material": null}),
        "the slot is emptied"
    );

    let (_, saved) = save_case(
        s,
        fx,
        &format!("{ASSIGN}\ndrop(ob, 'material_slots[0].material');"),
    );
    assert!(saved.get("problems").is_none(), "{saved}");
    let back = reopened(s, fx, probe);
    assert_eq!(
        back,
        json!({"link": "OBJECT", "material": "Mine"}),
        "the slot survives"
    );
}

/// A custom property not marked overridable, or one the library lacks, reverts on reopen; one
/// marked overridable, or set again by its F-curve, survives.
fn custom_properties_no_override_stores_revert(s: &mut Session<'_>, fx: &Fixture) {
    let probe = "{tint: ob['tint'], extra: ob['extra'] === undefined ? null : ob['extra']}";

    let (run, saved) = save_case(s, fx, "ob['tint'] = 2.0;");
    let issue = warning(&run, &saved, "override_property_dropped");
    assert_eq!(issue["count"], json!(1), "{issue}");
    assert_eq!(reopened(s, fx, probe), json!({"tint": 0.5, "extra": null}));

    let (run, saved) = save_case(
        s,
        fx,
        "ob['extra'] = 7;\nob.property_overridable_library_set('[\"extra\"]', true);",
    );
    warning(&run, &saved, "override_property_dropped");
    assert_eq!(reopened(s, fx, probe), json!({"tint": 0.5, "extra": null}));

    let (run, saved) = save_case(
        s,
        fx,
        "ob.property_overridable_library_set('[\"tint\"]', true);\nob['tint'] = 2.0;",
    );
    assert!(saved.get("problems").is_none(), "{saved}");
    assert!(run.get("problems").is_none(), "{run}");
    assert_eq!(reopened(s, fx, probe), json!({"tint": 2, "extra": null}));

    let (_, saved) = save_case(
        s,
        fx,
        "ob['tint'] = 2.0;\nob.keyframe_insert('[\"tint\"]', {frame: 1});",
    );
    assert!(saved.get("problems").is_none(), "{saved}");
    let back = reopened(s, fx, "(C.scene.frame_set(1), {tint: ob['tint']})");
    assert_eq!(back, json!({"tint": 2}));
}

/// Linked data whose library file is gone by the save is missing on reopen.
fn a_missing_library_is_reported(s: &mut Session<'_>, fx: &Fixture, dir: &Path) {
    let gone = dir.join("gone_lib.blend");
    std::fs::copy(&fx.lib, &gone).expect("copy library");
    let code = "await ba.session.reset({});\nconst got = D.libraries.load(params.lib, {objects: ['Fig'], link: true});\nC.scene.collection.objects.link(got.objects[0]);\nreturn await ba.session.save({path: params.out});";
    let run = s.run(code, json!({"lib": gone.to_string_lossy(), "out": fx.out}));
    assert!(run["result"].get("problems").is_none(), "{run}");
    std::fs::remove_file(&gone).expect("remove library");
    let saved = s.ok("session.save", json!({"path": fx.out}));
    s.assert_schema("session.save", &saved);
    assert_eq!(
        codes(&saved["problems"]),
        vec!["missing_library"],
        "{saved}"
    );
    assert_eq!(
        saved["problems"]["top"][0]["object"],
        json!("gone_lib.blend")
    );
}

/// As bpy: an RNA property reports its overridable flag and cannot be set (false); a custom
/// property is found by its '["name"]' path and can; an unknown name raises. The flag is an
/// edit: it marks the session dirty and a failed atomic run rolls it back.
fn property_overridable_library_set_is_bpy_identical(s: &mut Session<'_>, fx: &Fixture) {
    let got = s.script(
        &format!(
            "{LINK}const before = ob.is_property_overridable_library('[\"tint\"]');\nconst set = ob.property_overridable_library_set('[\"tint\"]', true);\nconst rna = [ob.is_property_overridable_library('location'), ob.property_overridable_library_set('location', false), ob.is_property_overridable_library('location')];\nlet unknown = null;\ntry {{ ob.is_property_overridable_library('tint'); }} catch (e) {{ unknown = e.code; }}\nreturn {{before, set, after: ob.is_property_overridable_library('[\"tint\"]'), rna, unknown, cleared: [ob.property_overridable_library_set('[\"tint\"]', false), ob.is_property_overridable_library('[\"tint\"]')]}};"
        ),
        json!({"lib": fx.lib}),
    );
    assert_eq!(
        got,
        json!({
            "before": false,
            "set": true,
            "after": true,
            "rna": [true, false, true],
            "unknown": "RNA_TYPE",
            "cleared": [true, false],
        }),
        "{got}"
    );

    s.ok("session.save", json!({"path": fx.out}));
    assert_eq!(s.ok("session.info", json!({}))["dirty"], json!(false));
    s.script(
        "D.objects.find((o) => o.name === 'Fig' && !o.library).property_overridable_library_set('[\"tint\"]', true);",
        json!({}),
    );
    assert_eq!(s.ok("session.info", json!({}))["dirty"], json!(true));

    // A local object's flag is file data as is (an override's custom properties are rebuilt from
    // the library on every read, the rollback's included).
    s.script(
        "const local = D.objects.new('Local', null);\nC.scene.collection.objects.link(local);\nlocal['k'] = 1;",
        json!({}),
    );
    let failed = s.call(
        "script.run",
        json!({"code": "D.objects.get('Local').property_overridable_library_set('[\"k\"]', true);\nthrow new Error('roll back');", "atomic": true}),
    );
    assert!(failed.is_err(), "{failed:?}");
    let kept = s.script(
        "return D.objects.get('Local').is_property_overridable_library('[\"k\"]');",
        json!({}),
    );
    assert_eq!(kept, json!(false), "the rollback undoes the flag");
    let set = s.script(
        "D.objects.get('Local').property_overridable_library_set('[\"k\"]', true);\nreturn D.objects.get('Local').is_property_overridable_library('[\"k\"]');",
        json!({}),
    );
    assert_eq!(set, json!(true));
}

#[test]
fn override_edits_a_reopen_drops_are_reported() {
    shared_engine(main_test);
}
