//! A render's preview is named after its content: re-rendering an output path gives a new
//! preview path when the pixels change and the same one when they do not, so a client can tell a
//! fresh preview from a stale one. Each output path keeps only its latest preview in the session's
//! scratch directory. Cycles on the CPU, on the shared engine.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine, name: &str) -> Self {
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::Off,
                cycles_device: "CPU".into(),
                ..BaConfig::default()
            },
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
}

/// An emissive plane filling a camera's view, its colour set per render; Cycles on the CPU.
const SCENE: &str = r#"const sc = C.scene;
sc.render.engine = "CYCLES"; sc.cycles.samples = 1; sc.cycles.device = "CPU";
const me = D.meshes.new("Plane");
me.from_pydata([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me); sc.collection.objects.link(ob);
const mat = D.materials.new("Glow"); me.materials.append(mat);
const nt = mat.node_tree; nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission"); em.name = "Glow";
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
const cam = D.objects.new("Cam", D.cameras.new("Cam")); sc.collection.objects.link(cam);
cam.location = [0, 0, 4]; sc.camera = cam;
return 0;"#;

fn colour(s: &mut Session, rgb: [f64; 3]) {
    s.ok(
        "script.run",
        json!({"code": format!(
            "D.materials.get('Glow').node_tree.nodes.get('Glow').inputs.get('Color').default_value = [{}, {}, {}, 1]; return 0;",
            rgb[0], rgb[1], rgb[2]
        )}),
    );
}

#[test]
fn a_preview_is_named_after_its_pixels_and_each_output_keeps_one() {
    shared_engine(|eng| {
        let dir = std::env::temp_dir().join(format!("ba_preview_path_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("frame.png");
        let mut s = Session::new(eng, "teartest-preview-path");
        s.ok("session.reset", json!({"width": 64, "height": 36}));
        s.ok("script.run", json!({"code": SCENE}));
        let render = |s: &mut Session, rgb: [f64; 3]| {
            colour(s, rgb);
            let result = s.ok("render.frame", json!({"path": out.to_string_lossy()}));
            let preview = result["preview"]["path"].as_str().unwrap().to_string();
            // A small PNG reaches a model as it is: the preview is its bytes.
            assert_eq!(
                std::fs::read(&preview).unwrap(),
                std::fs::read(&out).unwrap(),
                "{result}"
            );
            preview
        };
        let red = render(&mut s, [0.8, 0.1, 0.1]);
        let blue = render(&mut s, [0.1, 0.1, 0.8]);
        let blue_again = render(&mut s, [0.1, 0.1, 0.8]);
        assert_ne!(red, blue, "a new render has a new preview path");
        assert_eq!(
            blue, blue_again,
            "the same pixels have the same preview path"
        );
        assert_ne!(std::path::Path::new(&blue), out.as_path());

        // The output path keeps only its latest preview.
        let previews: Vec<String> = std::fs::read_dir(&s.state.scratch_dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("preview-"))
            .collect();
        assert_eq!(previews.len(), 1, "{previews:?}");
        assert!(!std::path::Path::new(&red).exists());
        let _ = std::fs::remove_dir_all(&dir);
    });
}
