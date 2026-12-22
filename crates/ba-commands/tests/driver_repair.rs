//! Finding and repairing an invalid driver from script.run: scene.object_inspect lists every
//! driver's variables and targets, scene.validate names the unresolved target, and the same
//! D/C paths repair it in place. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    fn new(name: &str) -> Self {
        Self {
            eng: NativeEngine::init_default(false).expect("ba_init failed"),
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        }
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            &mut self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }
}

// Crate.location[2] = lift * 2 + 1 with the variable's target path misspelled; a valid TRANSFORMS
// driver on Crate.rotation_euler[2] and a driver on the mesh data.
const BUILD: &str = r#"const mesh = D.meshes.new('CrateMesh');
mesh.from_pydata([[0,0,0],[1,0,0],[1,1,0]], [], [[0,1,2]]);
const crate = D.objects.new('Crate', mesh);
C.scene.collection.objects.link(crate);
crate['lift'] = 0.5;
const d = crate.driver_add('location', 2).driver;
d.type = 'SCRIPTED';
d.expression = 'lift * 2 + 1';
const v = d.variables.new();
v.name = 'lift';
v.type = 'SINGLE_PROP';
v.targets[0].id = crate;
v.targets[0].data_path = '["lfit"]';
const r = crate.driver_add('rotation_euler', 2).driver;
r.type = 'SCRIPTED';
r.expression = 'rx';
const v2 = r.variables.new();
v2.name = 'rx';
v2.type = 'TRANSFORMS';
v2.targets[0].id = crate;
v2.targets[0].transform_type = 'ROT_X';
v2.targets[0].transform_space = 'LOCAL_SPACE';
mesh['ext'] = 1.0;
const m = mesh.driver_add('["ext"]').driver;
m.type = 'SCRIPTED';
m.expression = '0.25';
return D.objects.length;"#;

fn invalid_driver_issues(report: &Value) -> Vec<Value> {
    report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["code"] == "invalid_driver")
        .cloned()
        .collect()
}

#[test]
fn invalid_driver_is_found_inspected_and_repaired_in_place() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("teartest-r2-driver-repair");
    h.ok("session.reset", json!({}));
    h.run(BUILD);

    // scene.object_inspect: variables and targets, per-target validity, rna_path, source.
    let crate_row = h.ok("scene.object_inspect", json!({"name": "Crate"}));
    let drivers = crate_row["drivers"].as_array().unwrap();
    let lift = drivers
        .iter()
        .find(|d| d["data_path"] == "location" && d["index"] == 2)
        .expect("location driver");
    assert_eq!(lift["source"], "object");
    assert_eq!(lift["is_valid"], false);
    assert_eq!(
        lift["rna_path"],
        "objects[\"Crate\"].animation_data.drivers[0]"
    );
    assert_eq!(
        lift["variables"],
        json!([{"name": "lift", "type": "SINGLE_PROP", "is_valid": true, "targets": [
            {"id_type": "OBJECT", "id": "Crate", "data_path": "[\"lfit\"]", "is_valid": false}
        ]}]),
        "{crate_row}"
    );
    let rot = drivers
        .iter()
        .find(|d| d["data_path"] == "rotation_euler")
        .expect("rotation driver");
    let rot_target = &rot["variables"][0]["targets"][0];
    assert_eq!(rot["variables"][0]["type"], "TRANSFORMS");
    assert_eq!(rot_target["transform_type"], "ROT_X");
    assert_eq!(rot_target["transform_space"], "LOCAL_SPACE");
    assert_eq!(rot_target["rotation_mode"], "AUTO");
    assert_eq!(rot_target["bone_target"], "");
    assert!(rot_target.get("data_path").is_none(), "{rot_target}");
    let data = drivers
        .iter()
        .find(|d| d["source"] == "data")
        .expect("mesh data driver");
    assert_eq!(data["data_path"], "[\"ext\"]");
    assert_eq!(
        data["rna_path"],
        "meshes[\"CrateMesh\"].animation_data.drivers[0]"
    );

    // scene.validate names the unresolved target; the fix hint points at script.run.
    let report = h.ok("scene.validate", json!({}));
    let issues = invalid_driver_issues(&report);
    assert_eq!(issues.len(), 1, "{report}");
    let message = issues[0]["message"].as_str().unwrap();
    assert!(
        message.contains("variable 'lift' targets Crate[\"lfit\"], which does not resolve"),
        "{message}"
    );
    let hint = issues[0]["fix_hint"].as_str().unwrap();
    assert!(hint.contains("script.run"), "{hint}");
    assert!(
        hint.contains("objects[\"Crate\"].animation_data.drivers[0]"),
        "{hint}"
    );

    // The repair is a write through the same binding the hint names.
    h.run(
        "D.objects.get('Crate').animation_data.drivers[0].driver.variables[0].targets[0].data_path = '[\"lift\"]';\
         return 1",
    );
    let report = h.ok("scene.validate", json!({}));
    assert!(invalid_driver_issues(&report).is_empty(), "{report}");
    let crate_row = h.ok("scene.object_inspect", json!({"name": "Crate"}));
    let lift = &crate_row["drivers"][0];
    assert_eq!(lift["is_valid"], true, "{lift}");
    assert_eq!(lift["expression"], "lift * 2 + 1");
    assert_eq!(lift["is_simple_expression"], true, "{lift}");
    assert_eq!(lift["variables"][0]["targets"][0]["is_valid"], true);
    // lift = 0.5 -> location.z = 2.0 after evaluation.
    let z = crate_row["transform"]["location"][2].as_f64().unwrap();
    assert!((z - 2.0).abs() < 1e-4, "{crate_row}");
}
