//! Lazy depsgraph evaluation (ba_commands::eval): scene changes leave their evaluation to the
//! next command that needs it. Each sequence runs twice in a fresh scene, lazily and with a
//! read after every command (which evaluates at once, as before), and every command result
//! and the final state of every object must match. Covers parenting (matrix_world), hidden
//! objects, drivers, duplicates and deletes, and mesh edits through mesh.bmesh_ops. The edits
//! themselves go through script.run's bpy binding, the one write path left. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

struct Harness {
    eng: BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    fn call(&mut self, cmd: &str, params: &Value) -> Value {
        match self.handlers.dispatch(
            cmd,
            params,
            &self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        ) {
            Ok(value) => value,
            Err(e) => json!({"error": e.code, "message": e.message}),
        }
    }

    /// Run `steps` in a fresh scene; `eager` reads after every step. Returns every step's
    /// result and the final scene.object_inspect of `objects`.
    fn run(&mut self, steps: &[Step], objects: &[&str], eager: bool) -> Vec<Value> {
        self.call("session.reset", &json!({}));
        let mut out = Vec::new();
        for (cmd, params) in steps {
            out.push(stable(
                &json!({"cmd": cmd, "result": self.call(cmd, params)}),
            ));
            if eager {
                self.call("scene.inspect", &json!({}));
            }
        }
        for name in objects {
            out.push(stable(&json!({
                "object": name,
                "detail": self.call("scene.object_inspect", &json!({"name": name})),
            })));
        }
        out
    }
}

fn harness() -> Harness {
    Harness {
        eng: BlenderEngine::init_default(false).expect("ba_init failed"),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-lazy-eval"),
        cfg: BaConfig::default(),
    }
}

/// A command and its params.
type Step = (&'static str, Value);
/// A label, its steps and the objects whose final state is compared.
type Sequence = (&'static str, Vec<Step>, Vec<&'static str>);

/// JSON without wall-clock times, so two runs compare equal. `prep_ms` is the one-time cost of
/// compiling and importing the builtin modules: the first call pays ~300 ms to compile them and
/// the second reuses the compiled bytecode in ~1 ms, so a lazy-then-eager pair cannot match on
/// it. It separates the cold compile from the command's own work, while `elapsed_ms` times the
/// command itself; both are timing, not scene state.
fn stable(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(key, _)| !matches!(key.as_str(), "elapsed_ms" | "prep_ms"))
                .map(|(key, value)| (key.clone(), stable(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(stable).collect()),
        other => other.clone(),
    }
}

fn script(code: &str) -> Step {
    ("script.run", json!({"code": code}))
}

const CUBE: &str = "function cube(name) {\
    const me = D.meshes.new(name);\
    me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);\
    const ob = D.objects.new(name, me);\
    C.scene.collection.objects.link(ob);\
    return ob;\
}";

fn sequences() -> Vec<Sequence> {
    vec![
        (
            "parenting and matrix_world",
            vec![
                script(&format!(
                    "{CUBE}\nconst P = D.objects.new('P', null); C.scene.collection.objects.link(P); P.location = [1, 2, 3]; return 1"
                )),
                script(&format!(
                    "{CUBE}\nconst Cobj = cube('C'); Cobj.parent = D.objects.get('P'); Cobj.location = [0, 1, 0]; return 1"
                )),
                script(
                    "const P = D.objects.get('P'); P.location = [5, 0, 0]; P.rotation_euler = [0, 0, 1.5707963267948966]; return 1",
                ),
                script(&format!(
                    "{CUBE}\nconst G = cube('G'); G.parent = D.objects.get('C'); G.location = [2, 2, 2]; return 1"
                )),
                script("D.objects.get('C').scale = [2, 2, 2]; return 1"),
                script("D.objects.get('P').location = [0, 0, 4]; return 1"),
                script("D.objects.get('G').rotation_euler = [0.3, 0.2, 0.1]; return 1"),
            ],
            vec!["P", "C", "G"],
        ),
        (
            "hidden objects",
            vec![
                script(&format!("{CUBE}\ncube('H'); return 1")),
                script(
                    "C.scene.collection.objects.link(D.objects.new('Ctl', null)); D.objects.get('Ctl')['lift'] = 1.5; return 1",
                ),
                script("D.objects.get('H').hide_viewport = true; return 1"),
                script("D.objects.get('H').location = [3, 0, 0]; return 1"),
                script(
                    "const d = D.objects.get('H').driver_add('location', 2).driver;\
                        d.type = 'SCRIPTED'; d.expression = 'lift * 2';\
                        const v = d.variables.new(); v.name = 'lift'; v.type = 'SINGLE_PROP';\
                        v.targets[0].id = D.objects.get('Ctl'); v.targets[0].data_path = '[\"lift\"]';\
                        return 1",
                ),
                script(&format!(
                    "{CUBE}\nconst K = cube('K'); K.parent = D.objects.get('H'); K.location = [0, 0, 1]; return 1"
                )),
            ],
            vec!["H", "K"],
        ),
        (
            "drivers",
            vec![
                script(
                    "C.scene.collection.objects.link(D.objects.new('Ctl', null)); D.objects.get('Ctl')['lift'] = 0.5; return 1",
                ),
                script(&format!(
                    "{CUBE}\nconst A = cube('A'); A.location = [0, 0, 9];\
                     const d = A.driver_add('location', 2).driver;\
                     d.type = 'SCRIPTED'; d.expression = 'lift * 2';\
                     const v = d.variables.new(); v.name = 'lift'; v.type = 'SINGLE_PROP';\
                     v.targets[0].id = D.objects.get('Ctl'); v.targets[0].data_path = '[\"lift\"]';\
                     return 1"
                )),
                script("D.objects.get('Ctl')['lift'] = 3.5; return 1"),
                script(&format!(
                    "{CUBE}\nconst B = cube('B');\
                     const d = B.driver_add('location', 1).driver;\
                     d.type = 'SCRIPTED'; d.expression = 'lift + 1';\
                     const v = d.variables.new(); v.name = 'lift'; v.type = 'SINGLE_PROP';\
                     v.targets[0].id = D.objects.get('Ctl'); v.targets[0].data_path = '[\"lift\"]';\
                     return 1"
                )),
                script("D.objects.get('Ctl').location = [1, 1, 1]; return 1"),
                script(
                    "const B = D.objects.get('B');\
                        const d = B.driver_add('location', 2).driver;\
                        d.type = 'SCRIPTED'; d.expression = 'zero + 1';\
                        const v = d.variables.new(); v.name = 'zero'; v.type = 'TRANSFORMS';\
                        v.targets[0].id = D.objects.get('Ctl'); v.targets[0].transform_type = 'LOC_X';\
                        return 1",
                ),
            ],
            vec!["Ctl", "A", "B"],
        ),
        (
            "duplicate, delete, parenting and mesh edits",
            vec![
                script(
                    "C.scene.collection.objects.link(D.objects.new('Ctl', null)); D.objects.get('Ctl')['lift'] = 0.5; return 1",
                ),
                script(
                    "const P = D.objects.new('P', null); C.scene.collection.objects.link(P); P.location = [0, 0, 2]; return 1",
                ),
                script(&format!(
                    "{CUBE}\nconst Cobj = cube('C'); Cobj.parent = D.objects.get('P'); Cobj.location = [1, 0, 0]; return 1"
                )),
                script("D.objects.get('C')['w'] = 1.5; return 1"),
                script(
                    "const Cobj = D.objects.get('C');\
                        const d = Cobj.driver_add('location', 2).driver;\
                        d.type = 'SCRIPTED'; d.expression = 'lift * 2';\
                        const v = d.variables.new(); v.name = 'lift'; v.type = 'SINGLE_PROP';\
                        v.targets[0].id = D.objects.get('Ctl'); v.targets[0].data_path = '[\"lift\"]';\
                        return 1",
                ),
                script("D.objects.get('Ctl')['lift'] = 1.0; return 1"),
                script(&format!(
                    "{CUBE}\nconst Dob = cube('D');\
                     const d = Dob.driver_add('location', 1).driver;\
                     d.type = 'SCRIPTED'; d.expression = 'lift + 1';\
                     const v = d.variables.new(); v.name = 'lift'; v.type = 'SINGLE_PROP';\
                     v.targets[0].id = D.objects.get('Ctl'); v.targets[0].data_path = '[\"lift\"]';\
                     return 1"
                )),
                script(
                    "const Dob = D.objects.get('D'); Dob.hide_render = true; Dob.name = 'D2'; return 1",
                ),
                script("D.objects.get('D2').parent = D.objects.get('P'); return 1"),
                script(
                    // The duplicate inherits D2's location driver; remove it on the copy so the
                    // placement below writes authored location instead of a driven property.
                    "const src = D.objects.get('D2');\
                        const dup = src.copy(); dup.data = src.data; dup.name = 'Dup';\
                        dup.driver_remove('location', 1);\
                        dup.location = [src.location[0], src.location[1] + 3, src.location[2]];\
                        C.scene.collection.objects.link(dup);\
                        return 1",
                ),
                script(
                    "const src = D.objects.get('C');\
                        const dup = src.copy(); dup.data = src.data; dup.name = 'CDup';\
                        C.scene.collection.objects.link(dup);\
                        return 1",
                ),
                script(&format!(
                    "{CUBE}\nconst E = cube('E'); E.parent = D.objects.get('D2'); E.location = [2, 2, 0]; return 1"
                )),
                script("D.objects.remove(D.objects.get('D2')); return 1"),
                script(
                    "const me = D.meshes.new('M');\
                        me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);\
                        const ob = D.objects.new('M', me);\
                        ob.location = [0, 0, 4];\
                        C.scene.collection.objects.link(ob);\
                        return 1",
                ),
                (
                    "mesh.bmesh_ops",
                    json!({"object": "C", "ops": [{"op": "subdivide", "cuts": 1}]}),
                ),
                script(
                    "const c = D.objects.get('E').constraints.new('COPY_LOCATION'); c.target = D.objects.get('P'); return 1",
                ),
            ],
            vec!["Ctl", "P", "C", "Dup", "CDup", "E", "M"],
        ),
    ]
}

/// One Blender per process: the checks share it.
#[test]
fn lazy_evaluation_matches_eager() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = harness();
    for (label, steps, objects) in sequences() {
        let lazy = h.run(&steps, &objects, false);
        let eager = h.run(&steps, &objects, true);
        for (l, e) in lazy.iter().zip(&eager) {
            assert_eq!(l, e, "{label}: lazy and eager differ");
        }
        // Every step ran.
        let failed: Vec<&Value> = lazy
            .iter()
            .filter(|row| !row["result"]["error"].is_null())
            .collect();
        assert_eq!(failed.len(), 0, "{label}: {failed:#?}");
    }
}
