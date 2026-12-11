//! Rigs without operators: a rig and its pose bones built through script.run's bpy binding,
//! scene.object_inspect's bones mode in world space over frames, and script.run's bulk vertex
//! groups. GPU-free, on the shared engine.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

mod support;
use support::key_two;

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine) -> Self {
        let mut s = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-rig"),
            cfg: BaConfig::default(),
        };
        s.ok("session.reset", json!({}));
        s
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
}

fn near(a: &Value, b: &[f64]) -> bool {
    a.as_array().is_some_and(|v| {
        v.len() == b.len()
            && v.iter()
                .zip(b)
                .all(|(x, y)| (x.as_f64().unwrap() - y).abs() < 1e-4)
    })
}

fn bone<'v>(inspect: &'v Value, name: &str) -> &'v Value {
    inspect["bones"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["name"] == json!(name))
        .unwrap_or_else(|| panic!("no bone {name}: {inspect}"))
}

/// A small two-bone rig, built through the binding (armature.bones is gone).
const RIG: &str = r#"const armature = D.armatures.new('Rig');
const rig = D.objects.new('Rig', armature);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode: 'EDIT'}, {object: rig});
const root = armature.edit_bones.new('root');
root.head = [0, 0, 0];
root.tail = [0, 0, 1];
const spine = armature.edit_bones.new('spine');
spine.head = [0, 0, 1];
spine.tail = [0, 0, 1.4];
spine.parent = root;
await bpy.ops.object.mode_set({mode: 'OBJECT'}, {object: rig});
return armature.bones.length;"#;

#[test]
fn pose_bones_in_world_space_over_frames() {
    shared_engine(false, |eng| {
        let mut s = Session::new(eng);
        let built = s.ok("script.run", json!({"code": RIG}));
        assert_eq!(built["result"], json!(2), "{built}");
        s.ok(
            "script.run",
            json!({"code": "C.scene.collection.objects.link(D.objects.new('E', null)); return 1"}),
        );
        s.ok(
            "script.run",
            key_two("Rig", "location", 0, [(1.0, 0.0), (11.0, 10.0)]),
        );
        let rows = s.ok(
            "scene.object_inspect",
            json!({"objects": ["Rig", "E"], "frames": [1, 11], "bones": true}),
        );
        let frames = rows["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 2, "{rows}");
        for (frame, x) in frames.iter().zip([0.0, 10.0]) {
            let objects = frame["objects"].as_array().unwrap();
            let rig = objects.iter().find(|o| o["name"] == "Rig").unwrap();
            let spine = bone(rig, "spine");
            assert!(near(&spine["head"], &[x, 0.0, 1.0]), "{spine}");
            assert!(near(&spine["tail"], &[x, 0.0, 1.4]), "{spine}");
            let m = &spine["matrix_world"];
            assert!(
                near(&json!([m[0][3], m[1][3], m[2][3]]), &[x, 0.0, 1.0]),
                "{m}"
            );
            assert_eq!(rig["bones"].as_array().unwrap().len(), 2);
            let empty = objects.iter().find(|o| o["name"] == "E").unwrap();
            assert!(empty.get("bones").is_none(), "{empty}");
        }
        assert_eq!(
            s.ok("scene.inspect", json!({}))["frame_current"],
            json!(1),
            "frame restored"
        );
    });
}

#[test]
fn bulk_vertex_groups_round_trip() {
    shared_engine(false, |eng| {
        let mut s = Session::new(eng);
        // A 7x7 grid: 49 vertices, 36 quads.
        let built = s.ok(
            "script.run",
            json!({"code": r#"const n = 6;
            const verts = [];
            const faces = [];
            for (let y = 0; y <= n; y++) {
              for (let x = 0; x <= n; x++) verts.push([x / n, y / n, 0]);
            }
            for (let y = 0; y < n; y++) {
              for (let x = 0; x < n; x++) {
                const a = y * (n + 1) + x;
                faces.push([a, a + 1, a + n + 2, a + n + 1]);
              }
            }
            const me = D.meshes.new('Skin');
            me.from_pydata(verts, [], faces);
            C.scene.collection.objects.link(D.objects.new('Skin', me));
            return me.vertices.length;"#}),
        );
        assert_eq!(built["result"], json!(49), "{built}");

        let code = "const n = (await ba.scene.object_inspect({name: 'Skin'})).mesh.vertices;\n\
            const w = new Float32Array(n);\n\
            for (let i = 0; i < n; i++) w[i] = (i % 7) / 6;\n\
            const idx = new Int32Array([0, 1, 2]);\n\
            const set = await bulk.vertex_groups({object: 'Skin', groups: [{name: 'dense', weights: w}, {name: 'sparse', indices: idx, weights: 0.75}]});\n\
            const got = await bulk.vertex_group_weights({object: 'Skin'});\n\
            const dense = got.groups.find(g => g.name === 'dense').weights;\n\
            let maxErr = 0; for (let i = 0; i < n; i++) maxErr = Math.max(maxErr, Math.abs(dense[i] - w[i]));\n\
            const sparse = got.groups.find(g => g.name === 'sparse').weights;\n\
            return {n, vertices: got.vertices, maxErr, sparse: [sparse[0], sparse[2], sparse[3]], isTyped: dense instanceof Float32Array, set: set.groups.map(g => [g.name, g.assigned])};";
        let out = s.ok("script.run", json!({"code": code}));
        let r = &out["result"];
        assert_eq!(r["n"], r["vertices"], "{out}");
        assert!(r["maxErr"].as_f64().unwrap() < 1e-6, "{out}");
        assert_eq!(r["sparse"], json!([0.75, 0.75, 0]), "{out}");
        assert_eq!(r["isTyped"], json!(true));
        // Zero weights leave the vertex unassigned: 1 in 7 weights is 0.
        let n = r["n"].as_u64().unwrap();
        assert_eq!(r["set"][0], json!(["dense", n - n.div_ceil(7)]), "{out}");
        let err = s
            .call(
                "script.run",
                json!({"code": "await bulk.vertex_groups({object: 'Skin', groups: [{name: 'x', weights: [1, 2]}]})"}),
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    });
}

/// Every bulk.* argument is checked against the function's spec: a wrong shape, a key the spec
/// does not have and a missing one fail with VALIDATION_ERROR pointing at the function's
/// describe, instead of doing nothing; ba.describe gives the spec inside the script.
#[test]
fn bulk_arguments_are_checked_against_their_spec() {
    shared_engine(false, |eng| {
        let mut s = Session::new(eng);
        let out = s.ok(
            "script.run",
            json!({"code": r#"
            const me = D.meshes.new('Strict');
            me.from_pydata([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [], [[0, 1, 2]]);
            C.scene.collection.objects.link(D.objects.new('Strict', me));
            const w = new Float32Array([1, 1, 1]);
            const calls = {
              groups_object: () => bulk.vertex_groups({object: 'Strict', groups: {G: w}}),
              top_key: () => bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: w}], bogus: 1}),
              group_key: () => bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: w, wieght: 1}]}),
              plain_weights: () => bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: [1, 1, 1]}]}),
              number_without_indices: () => bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: 1}]}),
              bad_mode: () => bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: w, mode: 'MAX'}]}),
              remove_string: () => bulk.vertex_groups({object: 'Strict', remove: 'G'}),
              clear_number: () => bulk.vertex_groups({object: 'Strict', clear: 1}),
              no_argument: () => bulk.vertex_groups(),
              upload_key: () => bulk.mesh_upload({object: 'Strict', positions: w, face_vertices: new Int32Array([0, 1, 2]), face_sizes: new Int32Array([3]), smoth: true}),
              upload_missing: () => bulk.mesh_upload({object: 'Strict', positions: w}),
              weights_groups: () => bulk.vertex_group_weights({object: 'Strict', groups: 'G'}),
            };
            const errors = {};
            for (const [name, call] of Object.entries(calls)) {
              try { await call(); errors[name] = 'accepted'; }
              catch (e) { errors[name] = [e.code, e.fix_hint.includes(`ba describe ${e.command} `)]; }
            }
            const ok = await bulk.vertex_groups({object: 'Strict', groups: [{name: 'G', weights: w, indices: undefined}]});
            const spec = ba.describe('bulk.vertex_groups', {full: true});
            return {errors, created: ok.groups.map((g) => g.name), groups_items: spec.params_schema.properties.groups.items.required};
            "#}),
        );
        let r = &out["result"];
        for (name, error) in r["errors"].as_object().unwrap() {
            assert_eq!(error, &json!(["VALIDATION_ERROR", true]), "{name}: {out}");
        }
        assert_eq!(r["errors"].as_object().unwrap().len(), 12, "{out}");
        assert_eq!(r["created"], json!(["G"]), "{out}");
        assert_eq!(r["groups_items"], json!(["name", "weights"]), "{out}");
    });
}
