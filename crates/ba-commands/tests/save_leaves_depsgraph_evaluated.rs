//! Saving a copy leaves the scene's depsgraph evaluated: ba's exact copies (snapshots, the script
//! run's pre-run copy), which keep every path as it is, and Blender's save as copy (session.save
//! with copy), which rebases every relative path for the written file and puts it back. When that
//! tagged each data-block with a path for an update, the next evaluation re-evaluated everything
//! using them (every image texture, every material and object with one). Observed through the
//! depsgraph's own state, not time. GPU-free, on the shared engine.
#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a BlenderEngine, name: &str) -> Self {
        Self {
            eng,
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

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].take()
    }

    /// Whether the depsgraph is fully evaluated: nothing tagged for an update since.
    fn evaluated(&self) -> bool {
        let state: Value =
            serde_json::from_str(&self.eng.inspect_op_json("depsgraph_state", "{}").unwrap())
                .unwrap();
        state["evaluated"].as_bool().unwrap()
    }
}

/// A plane with a material whose image texture is a file beside the saved scene, by a relative
/// path.
const SCENE: &str = r#"const me = D.meshes.new("Plane");
me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me); C.scene.collection.objects.link(ob);
const mat = D.materials.new("Textured"); me.materials.append(mat);
const nt = mat.node_tree;
const tex = nt.nodes.new("ShaderNodeTexImage");
tex.image = D.images.load(IMAGE);
tex.image.filepath = "//tex.png";
nt.links.new(tex.outputs.get("Color"), nt.nodes.get("Principled BSDF").inputs.get("Base Color"));
return tex.image.filepath;"#;

#[test]
fn an_exact_copy_leaves_the_depsgraph_evaluated() {
    shared_engine(|eng| {
        let dir = std::env::temp_dir().join(format!("ba_save_no_reeval_{}", std::process::id()));
        let elsewhere = dir.join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let image = dir.join("tex.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([200, 80, 20]))
            .save(&image)
            .unwrap();
        let mut s = Session::new(eng, "teartest-save-no-reeval");
        s.ok("session.reset", json!({}));
        s.ok(
            "session.save",
            json!({"path": dir.join("scene.blend").to_string_lossy()}),
        );
        let code = SCENE.replace("IMAGE", &format!("{:?}", image.to_string_lossy()));
        assert_eq!(s.script(&code), json!("//tex.png"));
        s.script("C.evaluated_depsgraph_get(); return 0;");
        assert!(s.evaluated(), "evaluated before any copy");

        // A snapshot, in the snapshot directory.
        s.ok("snapshot.save", json!({"name": "probe"}));
        assert!(s.evaluated(), "after snapshot.save");
        // An exact copy anywhere else (the pre-run copy's path).
        s.eng.file_save_exact(elsewhere.join("copy.blend")).unwrap();
        assert!(s.evaluated(), "after file_save_exact");
        // A copy saved elsewhere by session.save (Blender's save as copy).
        s.ok(
            "session.save",
            json!({"path": elsewhere.join("saved_copy.blend").to_string_lossy(), "copy": true}),
        );
        assert!(s.evaluated(), "after session.save copy");

        // The copies still restore the scene with its relative path resolving to the same file.
        s.ok("snapshot.restore", json!({"name": "probe"}));
        let restored = s.script(
            "const img = D.images.get('tex.png'); return [img.filepath, bpy.path.abspath(img.filepath)];",
        );
        assert_eq!(restored[0], json!("//tex.png"));
        assert_eq!(
            std::path::Path::new(restored[1].as_str().unwrap()),
            image.as_path()
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}
