//! The datablock digest sees the render-visibility properties of an object and the authored
//! content of a material's node tree (socket default_values, mute, re-wiring), so snapshot.diff
//! reports an edit to them instead of "unchanged", while a no-op still reports nothing. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

/// Every Object.visibility_flag property a render reads beside hide_viewport/hide_render,
/// with the value that is away from its default.
const VISIBILITY_PROPS: [(&str, bool); 11] = [
    ("visible_camera", false),
    ("visible_diffuse", false),
    ("visible_glossy", false),
    ("visible_transmission", false),
    ("visible_volume_scatter", false),
    ("visible_shadow", false),
    ("is_holdout", true),
    ("is_shadow_catcher", true),
    ("hide_probe_volume", true),
    ("hide_probe_sphere", true),
    ("hide_probe_plane", true),
];

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    /// A cube with one Principled material, so both halves of the digest have something to see.
    fn new(eng: &'a BlenderEngine, session: &str) -> Self {
        let mut s = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(session),
            cfg: BaConfig::default(),
        };
        s.ok("session.reset", json!({}));
        s.run(
            "const me = D.meshes.new('Box');\
             me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);\
             const ob = D.objects.new('Box', me);\
             C.scene.collection.objects.link(ob);\
             const mat = D.materials.new('Mat');\
             mat.use_nodes = true;\
             mat.node_tree.nodes.get('Principled BSDF').inputs.get('Base Color').default_value = [0.8, 0.2, 0.1, 1.0];\
             me.materials.append(mat);\
             return 1",
        );
        s
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, ba_protocol::CommandError> {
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

    /// Write scene state through the bpy binding (rna.set is gone).
    fn run(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }

    fn digest(&mut self) -> Value {
        self.ok("session.info", json!({"digest": true}))["digest"].clone()
    }

    /// snapshot.diff of the live scene against a snapshot saved right before `edit` runs.
    fn diff_after(&mut self, edit: impl FnOnce(&mut Self)) -> Value {
        self.ok("snapshot.save", json!({"name": "s"}));
        edit(self);
        self.ok("snapshot.diff", json!({"name": "s"}))
    }
}

/// The object names snapshot.diff reports as changed.
fn changed_objects(diff: &Value) -> Vec<&str> {
    diff["objects"]["changed"]
        .as_array()
        .expect("objects.changed")
        .iter()
        .filter_map(Value::as_str)
        .collect()
}

fn changed_materials(diff: &Value) -> Vec<&str> {
    diff["materials"]["changed"]
        .as_array()
        .expect("materials.changed")
        .iter()
        .filter_map(Value::as_str)
        .collect()
}

#[test]
fn every_render_visibility_property_is_in_the_digest() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-r2-digestfields-vis");

        for (prop, away) in VISIBILITY_PROPS {
            let diff = s.diff_after(|s| {
                s.run(&format!("D.objects.get('Box').{prop} = {away}; return 1"));
            });
            assert_eq!(
                changed_objects(&diff),
                ["Box"],
                "{prop}: snapshot.diff must report it: {diff}"
            );
            assert_eq!(
                changed_materials(&diff),
                Vec::<&str>::new(),
                "{prop}: {diff}"
            );
            assert_eq!(diff["summary"]["changed"], json!(1), "{prop}: {diff}");

            // Back to the default: reported again, and the digest returns to what it was.
            let before = s.digest();
            let diff = s.diff_after(|s| {
                s.run(&format!(
                    "D.objects.get('Box').{prop} = {}; return 1",
                    !away
                ));
            });
            assert_eq!(changed_objects(&diff), ["Box"], "{prop} restored: {diff}");
            assert_ne!(before, s.digest(), "{prop} restored must change the digest");
        }
    });
}

#[test]
fn material_node_socket_values_are_in_the_digest() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-r2-digestfields-mat");
        let socket = |node: &str, kind: &str, name: &str| {
            format!(
                "D.materials.get('Mat').node_tree.nodes.get('{node}').{kind}.get('{name}').default_value"
            )
        };

        // A socket value on an existing node, with no node added or removed.
        for (name, value) in [
            ("Base Color", json!([0.1, 0.9, 0.2, 1.0])),
            ("Roughness", json!(0.123)),
            ("Metallic", json!(0.77)),
            ("IOR", json!(1.9)),
        ] {
            let path = socket("Principled BSDF", "inputs", name);
            let diff = s.diff_after(|s| {
                s.run(&format!("{path} = {value}; return 1"));
            });
            assert_eq!(
                changed_materials(&diff),
                ["Mat"],
                "socket {name}: snapshot.diff must report the material: {diff}"
            );
            assert_eq!(
                changed_objects(&diff),
                Vec::<&str>::new(),
                "socket {name}: no object changed: {diff}"
            );
            assert_eq!(diff["summary"]["changed"], json!(1), "{name}: {diff}");
        }

        // An output socket's value (what a Value node emits) counts too, and so does muting.
        s.run("D.materials.get('Mat').node_tree.nodes.new('ShaderNodeValue').name = 'V'; return 1");
        let diff = s.diff_after(|s| {
            s.run(&format!(
                "{} = 0.25; return 1",
                socket("V", "outputs", "Value")
            ));
        });
        assert_eq!(
            changed_materials(&diff),
            ["Mat"],
            "an output socket's value must be reported: {diff}"
        );
        let diff = s.diff_after(|s| {
            s.run("D.materials.get('Mat').node_tree.nodes.get('V').mute = true; return 1");
        });
        assert_eq!(
            changed_materials(&diff),
            ["Mat"],
            "a muted node must be reported: {diff}"
        );

        // The material's own render settings, not just its tree.
        let diff = s.diff_after(|s| {
            s.run("D.materials.get('Mat').use_backface_culling = true; return 1");
        });
        assert_eq!(
            changed_materials(&diff),
            ["Mat"],
            "use_backface_culling must be reported: {diff}"
        );
    });
}

#[test]
fn writing_the_live_values_again_is_not_a_change() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-r2-digestfields-noop");

        let diff = s.diff_after(|s| {
            s.run(
                "const mat = D.materials.get('Mat');\
                 mat.node_tree.nodes.get('Principled BSDF').inputs.get('Roughness').default_value = 0.5;\
                 D.objects.get('Box').visible_shadow = true;\
                 return 1",
            );
        });
        assert_eq!(
            diff["summary"]["changed"],
            json!(0),
            "re-writing the live values is not an edit: {diff}"
        );
        assert_eq!(changed_objects(&diff), Vec::<&str>::new(), "{diff}");

        // Reading the digest again, and after commands that only look, gives the same bytes.
        let before = s.digest();
        s.ok("scene.inspect", json!({"detail": true}));
        s.ok("scene.validate", json!({}));
        s.ok("scene.object_inspect", json!({"name": "Box"}));
        assert_eq!(before, s.digest(), "an untouched scene must hash the same");

        // Sanity: a real edit to the same socket does change it.
        s.run(
            "D.materials.get('Mat').node_tree.nodes.get('Principled BSDF').inputs.get('Roughness').default_value = 0.4; return 1",
        );
        assert_ne!(before, s.digest(), "0.5 -> 0.4 must change the digest");
    });
}

#[test]
fn node_add_remove_and_object_rename_are_reported() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-r2-digestfields-nodes");

        let diff = s.diff_after(|s| {
            s.run(
                "D.materials.get('Mat').node_tree.nodes.new('ShaderNodeTexNoise').name = 'N1'; return 1",
            );
        });
        assert_eq!(changed_materials(&diff), ["Mat"], "adding a node: {diff}");

        // Removing the node it added is reported as a change of the same material.
        let diff = s.diff_after(|s| {
            s.run(
                "const tree = D.materials.get('Mat').node_tree;\
                 tree.nodes.remove(tree.nodes.get('N1'));\
                 return 1",
            );
        });
        assert_eq!(changed_materials(&diff), ["Mat"], "removing a node: {diff}");

        // A renamed object is removed + added: the diff identifies a datablock by its name.
        let diff = s.diff_after(|s| {
            s.run("D.objects.get('Box').name = 'Crate'; return 1");
        });
        assert_eq!(diff["objects"]["removed"], json!(["Box"]), "rename: {diff}");
        assert_eq!(diff["objects"]["added"], json!(["Crate"]), "rename: {diff}");

        // A rename plus a visibility change is still one removal and one addition.
        let diff = s.diff_after(|s| {
            s.run(
                "D.objects.get('Crate').name = 'Box';\
                 D.objects.get('Box').visible_shadow = false;\
                 return 1",
            );
        });
        assert_eq!(
            diff["objects"]["removed"],
            json!(["Crate"]),
            "rename with a visibility change: {diff}"
        );
        assert_eq!(
            diff["objects"]["added"],
            json!(["Box"]),
            "rename with a visibility change: {diff}"
        );
    });
}

#[test]
fn a_render_does_not_change_the_digest() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-r2-digestfields-render");
        s.cfg.gpu = ba_protocol::GpuMode::Off;
        s.cfg.cycles_device = "CPU".into();
        s.run(
            "C.scene.collection.objects.link(D.objects.new('Cam', D.cameras.new('Cam')));\
             D.objects.get('Cam').location = [6, -6, 4];\
             D.objects.get('Cam').rotation_euler = [1.1, 0, 0.8];\
             const key = D.objects.new('Key', D.lights.new('Key', 'SUN'));\
             C.scene.collection.objects.link(key);\
             return 1",
        );

        // Rendering evaluates the node tree and the object's visibility; neither is authored
        // state, so the digest must be the same bytes afterwards.
        let before = s.digest();
        let dir = std::env::temp_dir().join("ba-digestfields-render");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("f.png");
        s.ok(
            "render.frame",
            json!({"path": out.to_str().expect("path"), "camera": "Cam",
                   "engine": "CYCLES", "width": 32, "height": 32, "samples": 1}),
        );
        assert_eq!(before, s.digest(), "a render must not change the digest");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
