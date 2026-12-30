//! Materials over a fixed Cycles shader limit, rendered with the real worker.
use crate::support::NativeEngine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::{Handle, Kind};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::path::Path;

const FLOAT: &str = "NodeSocketFloat";
const COLOR: &str = "NodeSocketColor";
const SHADER: &str = "NodeSocketShader";

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    /// A camera over three tiles, one per material of `TILES`, in a bright world.
    fn new() -> Self {
        let mut eng = NativeEngine::init_default(false).unwrap();
        eng.file_reset(96, 32, 1, 24).unwrap();
        let data = eng.create(Kind::Camera, "Camera").unwrap();
        let camera = eng.create_object("Camera", Some(data)).unwrap();
        eng.set_vec(camera, "location", &[0., 0., 8.]).unwrap();
        for (path, value) in [
            ("scene.camera", r#""Camera""#),
            ("scene.render.engine", r#""CYCLES""#),
            ("scene.cycles.use_denoising", "false"),
        ] {
            eng.rna_set_any_json(path, value).unwrap();
        }
        let world = eng.create(Kind::World, "World").unwrap();
        eng.set_vec(world, "color", &[1., 1., 1.]).unwrap();
        eng.rna_set_any_json("scene.world", r#""World""#).unwrap();
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("shader-limits"),
            cfg: BaConfig {
                gpu: GpuMode::Off,
                cycles_device: "CPU".into(),
                ..Default::default()
            },
        }
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        let result = self
            .handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} {params}: {e:?}"));
        let schema = &self.specs.get(cmd).unwrap().result_schema;
        let errors = ba_spec::validate_params(&result, schema);
        assert!(errors.is_empty(), "{cmd}: {errors:?}\n{result}");
        result
    }

    fn frame(&mut self, path: &Path) -> Vec<String> {
        let result = self.ok(
            "render.frame",
            json!({"frame": 1, "samples": 4, "path": path, "denoise": false}),
        );
        warnings(&result)
    }

    /// A 2x2 tile at `x` with a material built by `surface`, which returns its shader node.
    fn tile(&mut self, name: &str, x: f32, surface: impl FnOnce(&mut Nodes) -> Handle) {
        let material = self.eng.create(Kind::Material, name).unwrap();
        self.eng.enable_nodes(material).unwrap();
        let tree = self.eng.node_tree(material).unwrap().unwrap();
        for link in self.eng.links(tree).unwrap() {
            self.eng.remove_link(tree, link).unwrap();
        }
        for node in self.eng.nodes(tree).unwrap() {
            self.eng.remove_node(tree, node).unwrap();
        }
        let mut nodes = Nodes {
            eng: &mut self.eng,
            tree,
        };
        let shader = surface(&mut nodes);
        let output = nodes.add("ShaderNodeOutputMaterial", &[(SHADER, "Surface")], None);
        nodes.link(shader, output, 0);
        let (l, r) = (x - 1., x + 1.);
        self.ok(
            "mesh.from_buffers",
            json!({
                "name": format!("{name} Tile"),
                "positions": [l, -1., 0., r, -1., 0., r, 1., 0., l, 1., 0.],
                "indices": [0, 1, 2, 0, 2, 3],
                "material": name,
            }),
        );
    }
}

fn warnings(result: &Value) -> Vec<String> {
    let rows = result["warnings"].as_array().into_iter().flatten();
    rows.map(|w| w.as_str().unwrap().to_owned())
        .filter(|w| w.contains("Cycles' shader"))
        .collect()
}

struct Nodes<'a> {
    eng: &'a mut NativeEngine,
    tree: Handle,
}

impl Nodes<'_> {
    fn add(&mut self, ty: &str, inputs: &[(&str, &str)], output: Option<(&str, &str)>) -> Handle {
        let node = self.eng.create_node(self.tree, ty, ty).unwrap();
        for (kind, name) in inputs {
            self.eng
                .create_input_socket(node, kind, name, name)
                .unwrap();
        }
        if let Some((kind, name)) = output {
            self.eng
                .create_output_socket(node, kind, name, name)
                .unwrap();
        }
        node
    }

    fn link(&mut self, from: Handle, to: Handle, input: usize) {
        let out = self.eng.outputs(from).unwrap()[0];
        let input = self.eng.inputs(to).unwrap()[input];
        self.eng
            .create_link(self.tree, from, out, to, input)
            .unwrap();
    }

    fn principled(&mut self, color: [f32; 4]) -> Handle {
        let bsdf = self.add(
            "ShaderNodeBsdfPrincipled",
            &[(COLOR, "Base Color")],
            Some((SHADER, "BSDF")),
        );
        let socket = self.eng.inputs(bsdf).unwrap()[0];
        self.eng.set_socket_color(socket, color).unwrap();
        bsdf
    }

    fn mix(&mut self, a: Handle, b: Handle) -> Handle {
        let mix = self.add(
            "ShaderNodeMixShader",
            &[(FLOAT, "Fac"), (SHADER, "Shader"), (SHADER, "Shader_001")],
            Some((SHADER, "Shader")),
        );
        let factor = self.eng.inputs(mix).unwrap()[0];
        self.eng.set_socket_float(factor, 0.5).unwrap();
        self.link(a, mix, 1);
        self.link(b, mix, 2);
        mix
    }

    /// `count` Principled BSDFs joined by Mix Shaders.
    fn layered(&mut self, count: usize) -> Handle {
        let mut shader = self.principled([0.8, 0.2, 0.1, 1.]);
        for i in 1..count {
            let layer = self.principled([0.1, 0.1 * i as f32, 0.8, 1.]);
            shader = self.mix(shader, layer);
        }
        shader
    }

    fn math(&mut self, operation: &str, constant: f32) -> Handle {
        let node = self.add(
            "ShaderNodeMath",
            &[(FLOAT, "Value"), (FLOAT, "Value_001")],
            Some((FLOAT, "Value")),
        );
        self.eng.set_str(node, "operation", operation).unwrap();
        let socket = self.eng.inputs(node).unwrap()[1];
        self.eng.set_socket_float(socket, constant).unwrap();
        node
    }

    /// `count` different values that vary over the surface.
    fn values(&mut self, count: usize) -> Vec<Handle> {
        let source = self.add(
            "ShaderNodeLightFalloff",
            &[(FLOAT, "Strength"), (FLOAT, "Smooth")],
            Some((FLOAT, "Quadratic")),
        );
        (0..count)
            .map(|i| {
                let value = self.math("MULTIPLY", 0.001 + i as f32 * 1e-5);
                self.link(source, value, 0);
                value
            })
            .collect()
    }

    /// A Principled BSDF colored by `values` folded with `operation`.
    fn folded(&mut self, values: &[Handle], operation: &str) -> Handle {
        let mut total = values[0];
        for &value in &values[1..] {
            let next = self.math(operation, 0.);
            self.link(total, next, 0);
            self.link(value, next, 1);
            total = next;
        }
        let bsdf = self.principled([1.; 4]);
        self.link(total, bsdf, 0);
        bsdf
    }

    /// Two BSDFs that read the same values: Cycles computes all of them before the first BSDF
    /// and holds them until the second.
    fn shared(&mut self, count: usize) -> Handle {
        let values = self.values(count);
        let sum = self.folded(&values, "ADD");
        let peak = self.folded(&values, "MAXIMUM");
        self.mix(sum, peak)
    }
}

fn luma(path: &Path, x: u32) -> u8 {
    image::open(path).unwrap().to_luma8().get_pixel(x, 16).0[0]
}

fn only(warnings: Vec<String>) -> String {
    let [warning] = warnings.try_into().expect("one warning");
    warning
}

#[test]
fn material_over_the_closure_limit_is_named_until_it_is_fixed() {
    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping shader_limits: ba-cycles-worker not configured");
        return;
    }
    let mut h = Harness::new();
    let dir = tempfile::tempdir().unwrap();
    h.tile("Plain Clay", -1.9, |n| n.principled([0.8; 4]));
    h.tile("Layered Rust", 0., |n| n.layered(8));
    h.tile("Two Layers", 1.9, |n| n.layered(2));

    let first = only(h.frame(&dir.path().join("cold.png")));
    assert!(
        first.starts_with("Material 'Layered Rust' exceeds Cycles' shader closure limit (96 > 64"),
        "{first}"
    );
    // The warm worker keeps the compiled shader and does not report it again.
    assert_eq!(only(h.frame(&dir.path().join("warm.png"))), first);
    let sequence = h.ok(
        "render.sequence",
        json!({"out_dir": dir.path().join("frames"), "frame_start": 1, "frame_end": 3, "samples": 1, "denoise": true}),
    );
    assert_eq!(only(warnings(&sequence)), first);

    let material = h.eng.find(Kind::Material, "Layered Rust").unwrap();
    let tree = h.eng.node_tree(material).unwrap().unwrap();
    let nodes = h.eng.nodes(tree).unwrap();
    let mut graph = Nodes {
        eng: &mut h.eng,
        tree,
    };
    let output = *nodes.last().unwrap();
    for link in graph.eng.links(tree).unwrap() {
        graph.eng.remove_link(tree, link).unwrap();
    }
    graph.link(nodes[0], output, 0);
    assert!(h.frame(&dir.path().join("fixed.png")).is_empty());
}

#[test]
fn material_over_the_stack_limit_is_told_from_one_that_fits() {
    let Ok(worker) = ba_core::cycles_live::discover_worker(&[]) else {
        eprintln!("skipping shader_limits: ba-cycles-worker not configured");
        return;
    };
    let mut h = Harness::new();
    let dir = tempfile::tempdir().unwrap();
    h.tile("Plain Clay", -1.9, |n| n.principled([0.8; 4]));
    h.tile("Blended Masks", 0., |n| n.shared(300));
    // More linked values in total than the stack holds, but few live at once.
    h.tile("Long Sum", 1.9, |n| {
        let values = n.values(300);
        n.folded(&values, "ADD")
    });

    // A farm worker's log stays on its machine: the submitter compiles its own copy.
    let remote = only(h.eng.remote_shader_limit_warnings(&worker));
    assert!(
        remote.starts_with(
            "Material 'Blended Masks' exceeds Cycles' shader stack (SVM stack > 255 slots)"
        ),
        "{remote}"
    );
    let path = dir.path().join("local.png");
    assert_eq!(only(h.frame(&path)), remote);
    assert_eq!(luma(&path, 48), 0);
    assert!(luma(&path, 16) > 20 && luma(&path, 80) > 0);
}
