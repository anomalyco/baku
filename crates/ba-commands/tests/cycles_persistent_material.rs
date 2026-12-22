//! A warm (persistent-data) Cycles render after a material / shading change equals a cold render
//! of the same saved state (the object is rotated, so whether Cycles applies its static transform
//! matters; a mesh that lost its SSS material used to stay "instanced" with persistent data): swapping the material in a slot (non-emissive to emissive and back,
//! SSS), a new material whose node tree nodegraph.apply builds after creation, nodegraph.apply
//! patches on an in-use material, material.assign with face_indices, world node edits and light
//! linking. Cycles CPU, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The command runner the cases take.
type OkFn<'a> = dyn FnMut(&str, Value) -> Value + 'a;

/// Shader and scene helpers every program in this test starts with.
const PRELUDE: &str = r#"
const newMat = (name) => { const m = D.materials.new(name); m.use_nodes = true; return m; };
const principled = (name) => D.materials.get(name).node_tree.nodes.get('Principled BSDF');
const inputOf = (name, socket) => principled(name).inputs.get(socket);
const sss = (name) => {
  const m = newMat(name);
  inputOf(name, 'Base Color').default_value = [0.9, 0.6, 0.5, 1];
  inputOf(name, 'Subsurface Weight').default_value = 0.2;
  inputOf(name, 'Subsurface Scale').default_value = 0.05;
  inputOf(name, 'Emission Color').default_value = [0.0, 0.2, 0.0, 1];
  inputOf(name, 'Emission Strength').default_value = 0.0;
  return m.name;
};
const plain = (name, color) => {
  const m = newMat(name);
  inputOf(name, 'Base Color').default_value = [color[0], color[1], color[2], 1];
  return m.name;
};
const emissiveGraph = (name) => {
  const m = newMat(name);
  const nt = m.node_tree;
  nt.nodes.clear();
  const mk = (label, type) => { const node = nt.nodes.new(type); node.name = label; return node; };
  const tc = mk('TC', 'ShaderNodeTexCoord');
  const noise = mk('Noise', 'ShaderNodeTexNoise');
  noise.inputs.get('Scale').default_value = 1.0;
  noise.inputs.get('Detail').default_value = 2.0;
  const wave = mk('Wave', 'ShaderNodeTexWave');
  wave.inputs.get('Scale').default_value = 1.0;
  const emission = mk('E', 'ShaderNodeEmission');
  emission.inputs.get('Strength').default_value = 1.0;
  const diffuse = mk('G', 'ShaderNodeBsdfDiffuse');
  const mix = mk('Mix', 'ShaderNodeMixShader');
  const out = mk('Out', 'ShaderNodeOutputMaterial');
  nt.links.new(tc.outputs.get('Object'), noise.inputs.get('Vector'));
  nt.links.new(tc.outputs.get('Generated'), wave.inputs.get('Vector'));
  nt.links.new(noise.outputs.get('Color'), emission.inputs.get('Color'));
  nt.links.new(wave.outputs.get('Color'), diffuse.inputs.get('Color'));
  nt.links.new(noise.outputs.get('Fac'), mix.inputs.get(0));
  nt.links.new(diffuse.outputs.get('BSDF'), mix.inputs.get(1));
  nt.links.new(emission.outputs.get('Emission'), mix.inputs.get(2));
  nt.links.new(mix.outputs.get('Shader'), out.inputs.get('Surface'));
  return m.name;
};
const patch = (name, inputs) => {
  const p = principled(name);
  for (const key of Object.keys(inputs)) p.inputs.get(key).default_value = inputs[key];
};
const assign = (object, material) => {
  const data = D.objects.get(object).data;
  data.materials.clear();
  data.materials.append(D.materials.get(material));
  return material;
};
const assignFaces = (object, material, slot, count) => {
  const data = D.objects.get(object).data;
  if (data.materials.length < slot) throw new Error('slot ' + slot + ' needs ' + slot + ' materials');
  data.materials.append(D.materials.get(material));
  const indices = new Int32Array(data.polygons.length);
  for (let i = 0; i < count && i < indices.length; i++) indices[i] = slot;
  data.polygons.foreach_set('material_index', indices);
  return material;
};
const world = (color, strength) => {
  const sc = C.scene;
  if (!sc.world) sc.world = D.worlds.new('World');
  sc.world.use_nodes = true;
  const background = sc.world.node_tree.nodes.get('Background');
  background.inputs.get('Color').default_value = [color[0], color[1], color[2], 1];
  background.inputs.get('Strength').default_value = strength;
};
"#;

/// The scene every case starts from: deterministic Cycles CPU settings, a camera looking at the
/// origin, the rotated monkey and a point light.
const SCENE: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 4;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.cycles.use_animated_seed = false;
sc.render.dither_intensity = 0.0;
sc.view_settings.view_transform = 'Standard';
const look = (ob, at) => {
  const d = Vector(at).sub(ob.location);
  const back = d.mul(-1 / d.length);
  const right = Vector([0, 0, 1]).cross(back).normalized();
  const up = back.cross(right);
  ob.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
};
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [5.0, -5.0, 3.5];
look(cam, [0, 0, 0]);
sc.camera = cam;
// Rotated, so whether Cycles applies the object transform to the mesh (only for non-instanced,
// non-SSS meshes) changes the result.
await bpy.ops.mesh.primitive_monkey_add({rotation: [10 * Math.PI / 180, 0, 30 * Math.PI / 180]});
C.active_object.name = 'Base';
const key = D.lights.new('Key', 'POINT');
const keyObject = D.objects.new('Key', key);
sc.collection.objects.link(keyObject);
key.energy = 800.0;
keyObject.location = [3.0, -2.0, 4.0];
world([0.05, 0.06, 0.08], 1.0);
return true;
"#;

fn read_rgba(path: &Path) -> Vec<u8> {
    image::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgba8()
        .into_raw()
}

fn run(ok: &mut OkFn<'_>, body: &str) -> Value {
    ok("script.run", json!({"code": format!("{PRELUDE}\n{body}")}))
}

#[test]
fn warm_cycles_render_after_material_change_equals_cold() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-cycles-persistent-material");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_cycles_persist_mat_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = |name: &str| -> PathBuf { dir.join(format!("{name}.png")) };

    type Step = Box<dyn Fn(&mut OkFn<'_>)>;
    // (label, setup before the warm-up render, change after it)
    let mut cases: Vec<(&str, Step, Step)> = vec![
        (
            "sss_to_new_emissive_graph",
            Box::new(|ok| {
                run(ok, "sss('F1'); assign('Base', 'F1');");
            }),
            Box::new(|ok| {
                run(ok, "emissiveGraph('F2'); assign('Base', 'F2');");
            }),
        ),
        (
            "plain_to_emissive_swap",
            Box::new(|ok| {
                run(
                    ok,
                    "plain('P1', [0.2, 0.5, 0.8]); assign('Base', 'P1'); emissiveGraph('E1');",
                );
            }),
            Box::new(|ok| {
                run(ok, "assign('Base', 'E1');");
            }),
        ),
        (
            "emissive_to_plain_swap",
            Box::new(|ok| {
                run(
                    ok,
                    "emissiveGraph('E1'); assign('Base', 'E1'); plain('P1', [0.2, 0.5, 0.8]);",
                );
            }),
            Box::new(|ok| {
                run(ok, "assign('Base', 'P1');");
            }),
        ),
        (
            "sss_to_plain_swap",
            Box::new(|ok| {
                run(
                    ok,
                    "sss('F1'); assign('Base', 'F1'); plain('P1', [0.2, 0.5, 0.8]);",
                );
            }),
            Box::new(|ok| {
                run(ok, "assign('Base', 'P1');");
            }),
        ),
        (
            "plain_to_sss_swap",
            Box::new(|ok| {
                run(
                    ok,
                    "plain('P1', [0.2, 0.5, 0.8]); assign('Base', 'P1'); sss('F1');",
                );
            }),
            Box::new(|ok| {
                run(ok, "assign('Base', 'F1');");
            }),
        ),
        (
            "patch_sss_off_in_use",
            Box::new(|ok| {
                run(ok, "sss('F1'); assign('Base', 'F1');");
            }),
            Box::new(|ok| {
                run(ok, "patch('F1', {'Subsurface Weight': 0.0});");
            }),
        ),
        (
            "patch_sss_off_emission_on_in_use",
            Box::new(|ok| {
                run(ok, "sss('F1'); assign('Base', 'F1');");
            }),
            Box::new(|ok| {
                run(
                    ok,
                    "patch('F1', {'Subsurface Weight': 0.0, 'Emission Strength': 2.0, \
                     'Emission Color': [0.2, 0.8, 0.3, 1.0]});",
                );
            }),
        ),
        (
            "patch_in_use_material_to_emissive",
            Box::new(|ok| {
                run(ok, "plain('P1', [0.2, 0.5, 0.8]); assign('Base', 'P1');");
            }),
            Box::new(|ok| {
                run(
                    ok,
                    "patch('P1', {'Emission Strength': 3.0, 'Emission Color': [1.0, 0.5, 0.1, 1.0]});",
                );
            }),
        ),
        (
            "assign_face_indices_emissive",
            Box::new(|ok| {
                run(
                    ok,
                    "plain('P1', [0.2, 0.5, 0.8]); assign('Base', 'P1'); emissiveGraph('E1');",
                );
            }),
            Box::new(|ok| {
                run(ok, "assignFaces('Base', 'E1', 1, 200);");
            }),
        ),
        (
            "world_edit",
            Box::new(|_ok| {}),
            Box::new(|ok| {
                run(ok, "world([0.4, 0.2, 0.1], 2.0);");
            }),
        ),
    ];
    // Light linking needs a new collection, which only the binding can make, so this case
    // runs where the VM is built in.
    {
        let setup: Step = Box::new(|ok: &mut OkFn<'_>| {
            ok(
                "script.run",
                json!({"code": "await bpy.ops.mesh.primitive_cube_add({location: [-2.0, 1.0, 0.0]}); C.active_object.name = 'Other'; return true;"}),
            );
        });
        let change: Step = Box::new(|ok: &mut OkFn<'_>| {
            ok(
                "script.run",
                json!({"code": "const c = D.collections.new('Lit');\nc.objects.link(D.objects.get('Other'));\nD.objects.get('Key').light_linking.receiver_collection = c;\nreturn 1;"}),
            );
        });
        cases.push(("light_linking", setup, change));
    }

    let mut failures = Vec::new();
    for (label, setup, change) in &cases {
        ok("session.reset", json!({"width": 48, "height": 27}));
        ok("script.run", json!({"code": format!("{PRELUDE}\n{SCENE}")}));
        setup(&mut ok);
        ok(
            "render.frame",
            json!({"frame": 1, "path": png(&format!("{label}_before")).to_string_lossy()}),
        );
        change(&mut ok);
        ok(
            "render.frame",
            json!({"frame": 1, "path": png(&format!("{label}_warm")).to_string_lossy()}),
        );
        let blend = dir.join(format!("{label}.blend"));
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": png(&format!("{label}_cold")).to_string_lossy()}),
        );
        let before = read_rgba(&png(&format!("{label}_before")));
        let warm = read_rgba(&png(&format!("{label}_warm")));
        let cold = read_rgba(&png(&format!("{label}_cold")));
        let d = warm
            .iter()
            .zip(&cold)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        eprintln!(
            "CASE {label}: warm vs cold max {d}, changed vs before: {}",
            before != warm
        );
        if d != 0 {
            failures.push(format!("{label}: warm differs from cold by up to {d}/255"));
        }
        if before == cold {
            failures.push(format!(
                "{label}: the change has no visible effect; the case tests nothing"
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "stale warm renders:\n{}",
        failures.join("\n")
    );
}
