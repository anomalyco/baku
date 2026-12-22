//! Persistent (warm) renders must pick up objects added or removed by every scene op.
//!
//! Each op that adds data has to invalidate the reused render depsgraph (relations + the
//! headless mutation counter); otherwise a warm render keeps the old object set. Cycles CPU
//! only, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
    dir: PathBuf,
}

impl Harness {
    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))
    }

    fn render(&mut self, name: &str) -> Vec<u8> {
        let path = self.dir.join(format!("{name}.png"));
        self.ok(
            "render.frame",
            json!({"engine": "CYCLES", "frame": 1, "path": path.to_string_lossy()}),
        );
        read_rgb(&path)
    }

    /// Save, reopen (drops all persistent render data) and render cold.
    fn render_cold(&mut self, name: &str) -> Vec<u8> {
        let blend = self.dir.join(format!("{name}.blend"));
        self.ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        self.ok("session.open", json!({"path": blend.to_string_lossy()}));
        self.render(&format!("{name}_cold"))
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read_rgb(path: &Path) -> Vec<u8> {
    image::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgb8()
        .into_raw()
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "image sizes differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn changed_pixels(a: &[u8], b: &[u8]) -> usize {
    a.chunks(3)
        .zip(b.chunks(3))
        .filter(|(x, y)| x.iter().zip(y.iter()).any(|(p, q)| p.abs_diff(*q) > 8))
        .count()
}

/// Builds the base scene (camera, light, world, one cube) with deterministic Cycles CPU settings.
fn base_scene(h: &mut Harness) {
    h.ok("session.reset", json!({"width": 48, "height": 27}));
    h.script(
        r#"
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
look(cam, [0.0, 0.0, 0.5]);
sc.camera = cam;
const key = D.lights.new('Key', 'POINT');
const keyObject = D.objects.new('Key', key);
sc.collection.objects.link(keyObject);
key.energy = 800.0;
keyObject.location = [3.0, -2.0, 4.0];
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const background = sc.world.node_tree.nodes.get('Background');
background.inputs.get('Color').default_value = [0.05, 0.06, 0.08, 1];
background.inputs.get('Strength').default_value = 1.0;
await bpy.ops.mesh.primitive_cube_add({size: 2});
const base = C.active_object;
base.name = 'Base';
base.location = [-1.5, 0.0, 0.0];
base.scale = [0.5, 0.5, 0.5];
return true;
"#,
    );
}

/// Renders warm, applies `op`, renders warm again: the op must show up and match a cold render.
fn check_op(h: &mut Harness, label: &str, op: impl FnOnce(&mut Harness)) {
    base_scene(h);
    let before = h.render(&format!("{label}_before"));
    op(h);
    let warm = h.render(&format!("{label}_warm"));
    let changed = changed_pixels(&before, &warm);
    assert!(
        changed >= 20,
        "[{label}] warm render after the op is unchanged ({changed} px differ): stale persistent render"
    );
    let cold = h.render_cold(label);
    let d = max_diff(&warm, &cold);
    assert!(
        d <= 2,
        "[{label}] warm render differs from cold render (max {d}/255)"
    );
}

#[test]
fn warm_render_picks_up_objects_from_every_create_path() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = NativeEngine::init_default(false).expect("ba_init failed");
    let dir = std::env::temp_dir().join(format!("ba_persist_ops_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut h = Harness {
        eng,
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new("teartest-fix-shim-digest-render-persist"),
        cfg,
        dir,
    };

    check_op(&mut h, "monkey", |h| {
        let r = h.script(
            "await bpy.ops.mesh.primitive_monkey_add({location: [0.0, 0.0, 1.2]});\n\
             const ob = C.active_object;\n\
             ob.name = 'O1';\n\
             ob.scale = [0.6, 0.6, 0.6];\n\
             return ob.name;",
        );
        assert_eq!(r["result"], "O1", "monkey result: {r}");
        let info = h.ok("scene.object_inspect", json!({"name": "O1"}));
        assert!(
            info.to_string().contains("507"),
            "monkey has no Suzanne topology (507 verts): {info}"
        );
    });
    check_op(&mut h, "curve", |h| {
        h.script(
            "const curve = D.curves.new('C1', 'CURVE');\n\
             curve.dimensions = '3D';\n\
             const spline = curve.splines.new('POLY');\n\
             spline.points.add(2);\n\
             spline.points.foreach_set('co', new Float32Array([-1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.0]));\n\
             curve.extrude = 0.25;\n\
             const ob = D.objects.new('C1', curve);\n\
             C.scene.collection.objects.link(ob);\n\
             return ob.name;",
        );
    });
    check_op(&mut h, "mesh_from_data", |h| {
        h.script(
            "const mesh = D.meshes.new('Tri');\n\
             mesh.from_pydata([[0.0, -0.5, 0.0], [1.5, -0.5, 0.0], [0.5, 0.5, 2.0]], [], [[0, 1, 2]]);\n\
             const ob = D.objects.new('Tri', mesh);\n\
             C.scene.collection.objects.link(ob);\n\
             return ob.name;",
        );
    });
}
