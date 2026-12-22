//! End-to-end GPU rigid-body bake and cold .blend reopen regression.
//!
//! A live Blender scene with a PASSIVE floor and ACTIVE boxes is baked through the GPU API
//! (`bake.physics` with `solver: "GPU"`, `kind: "RIGIDBODY"`, `to_keyframes: true`), saved,
//! and reopened in a second, fresh Blender process. The keyed motion must move the boxes,
//! stay above the floor, and evaluate identically after the cold reopen with the ACTIVE
//! rigid bodies gone.
//!
//! GPU-backed, so ignored like the other GPU suites. Run in isolation:
//!
//! cargo test -p ba-commands --features script --test integration rigid_gpu:: -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

const FRAME_START: i64 = 1;
const FRAME_END: i64 = 24;
const CHECK_FRAMES: [i64; 5] = [1, 6, 12, 18, 24];
const BOXES: [&str; 6] = ["Box0", "Box1", "Box2", "Box3", "Box4", "Box5"];

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new("teartest-rigid-gpu"),
            cfg: BaConfig {
                gpu: ba_protocol::GpuMode::On,
                gpu_min_free_mib: 0,
                ..BaConfig::default()
            },
        }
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

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }

    fn assert_schema(&self, cmd: &str, result: &Value) {
        let errors = ba_spec::validate_params(result, &self.specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result does not match its schema: {errors:?}\n{result}"
        );
    }
}

/// Six ACTIVE boxes falling onto a PASSIVE floor slab whose top is at z=0, over FRAME_START..FRAME_END.
fn build_scene(s: &mut Session<'_>) {
    s.ok("session.reset", json!({}));
    s.script(&format!(
        r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {{do_unlink: true}});
sc.render.fps = 24;
sc.render.fps_base = 1.0;
sc.frame_start = {start};
sc.frame_end = {end};
const make_box = (name, half) => {{
  const [x, y, z] = half;
  const me = D.meshes.new(name + "Mesh");
  me.from_pydata(
    [[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
     [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]],
    [],
    [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]);
  return D.objects.new(name, me);
}};
const floor = make_box("Floor", [4.0, 4.0, 0.25]);
floor.location = [0, 0, -0.25];
sc.collection.objects.link(floor);
const boxes = [];
{boxes}.forEach((name, i) => {{
  const ob = make_box(name, [0.25, 0.25, 0.25]);
  ob.location = [(i % 3 - 1) * 0.8, (Math.floor(i / 3) - 0.5) * 0.8, 0.8 + i * 0.35];
  sc.collection.objects.link(ob);
  boxes.push(ob);
}});
bpy.ops.rigidbody.world_add();
const world = sc.rigidbody_world;
sc.gravity = [0.0, 0.0, -9.81];
world.time_scale = 1.0;
world.substeps_per_frame = 10;
world.solver_iterations = 10;
world.point_cache.frame_start = {start};
world.point_cache.frame_end = {end};
for (const [ob, kind] of [[floor, "PASSIVE"], ...boxes.map((b) => [b, "ACTIVE"])]) {{
  for (const other of D.objects) other.select_set(false);
  ob.select_set(true);
  C.view_layer.objects.active = ob;
  bpy.ops.rigidbody.object_add({{type: kind}});
  ob.rigid_body.collision_shape = "BOX";
  ob.rigid_body.friction = 0.5;
  ob.rigid_body.restitution = 0.0;
  ob.rigid_body.use_margin = true;
  ob.rigid_body.collision_margin = 0.0;
  if (kind === "ACTIVE") ob.rigid_body.mass = 1.0;
}}
"#,
        start = FRAME_START,
        end = FRAME_END,
        boxes = json!(BOXES),
    ));
    assert_eq!(
        s.script("return [C.scene.render.fps, C.scene.frame_start, C.scene.frame_end]"),
        json!([24, FRAME_START, FRAME_END])
    );
}

type FrameSamples = Vec<Vec<[f64; 3]>>;

/// Evaluated world locations and rotations of the boxes at `frames`.
fn sample(s: &mut Session<'_>, frames: &[i64]) -> (FrameSamples, FrameSamples) {
    let result = s.ok(
        "scene.object_inspect",
        json!({"objects": BOXES, "frames": frames}),
    );
    let rows = result["frames"]
        .as_array()
        .unwrap_or_else(|| panic!("no frames rows: {result}"));
    assert_eq!(rows.len(), frames.len(), "frames rows: {result}");
    let mut locations = Vec::new();
    let mut rotations = Vec::new();
    for frame in rows {
        let objects = frame["objects"]
            .as_array()
            .unwrap_or_else(|| panic!("no objects row: {frame}"));
        let mut frame_loc = Vec::new();
        let mut frame_rot = Vec::new();
        for name in BOXES {
            let row = objects
                .iter()
                .find(|row| row["name"] == name)
                .unwrap_or_else(|| panic!("no row for {name} in {frame}"));
            let read3 = |key: &str| -> [f64; 3] {
                let v = row[key]
                    .as_array()
                    .unwrap_or_else(|| panic!("{name}.{key}: {row}"));
                assert_eq!(v.len(), 3, "{name}.{key}: {row}");
                [
                    v[0].as_f64().unwrap(),
                    v[1].as_f64().unwrap(),
                    v[2].as_f64().unwrap(),
                ]
            };
            frame_loc.push(read3("location"));
            frame_rot.push(read3("rotation_euler"));
        }
        locations.push(frame_loc);
        rotations.push(frame_rot);
    }
    (locations, rotations)
}

fn fcurve_probe(s: &mut Session<'_>) -> Value {
    s.script(
        r#"
const keys = {};
for (const ob of D.objects) {
  const ad = ob.animation_data;
  if (ad && ad.action) {
    const bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot);
    if (bag) {
      const counts = {};
      for (const fc of bag.fcurves) counts[fc.data_path + "[" + fc.array_index + "]"] = fc.keyframe_points.length;
      keys[ob.name] = counts;
    }
  }
}
return {keys, bodies: [...D.objects].filter((o) => o.rigid_body).map((o) => o.name)};
"#,
    )
}

fn max_difference(a: &[Vec<[f64; 3]>], b: &[Vec<[f64; 3]>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (frame_a, frame_b) in a.iter().zip(b) {
        for (row_a, row_b) in frame_a.iter().zip(frame_b) {
            for axis in 0..3 {
                worst = worst.max((row_a[axis] - row_b[axis]).abs());
            }
        }
    }
    worst
}

fn max_rotation_difference(a: &[Vec<[f64; 3]>], b: &[Vec<[f64; 3]>]) -> f64 {
    use std::f64::consts::TAU;
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (frame_a, frame_b) in a.iter().zip(b) {
        for (row_a, row_b) in frame_a.iter().zip(frame_b) {
            for axis in 0..3 {
                let mut d = (row_a[axis] - row_b[axis]).rem_euclid(TAU);
                if d > TAU / 2.0 {
                    d = TAU - d;
                }
                worst = worst.max(d);
            }
        }
    }
    worst
}

fn run_bake_phase(dir: &Path) {
    let blend = dir.join("rigid_gpu_baked.blend");
    let expected_path = dir.join("rigid_gpu_expected.json");
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true) failed");
    let mut s = Session::new(&mut eng);
    build_scene(&mut s);

    let bake_params = json!({
        "kind": "RIGID_BODY",
        "solver": "GPU",
        "to_keyframes": true,
        "frame_start": FRAME_START,
        "frame_end": FRAME_END,
    });
    let baked = s.ok("bake.physics", bake_params.clone());
    s.assert_schema("bake.physics", &baked);
    assert!(
        baked["errors"].as_array().is_none_or(|e| e.is_empty()),
        "GPU rigid bake reported errors: {baked}"
    );
    assert_eq!(
        baked["solver"], "GPU",
        "bake fell back off the GPU solver: {baked}"
    );
    assert_eq!(baked["count"], 1, "rigid-body world bake: {baked}");
    let row = &baked["baked"][0];
    assert_eq!(row["kind"], "RIGIDBODY", "{baked}");
    assert_eq!(row["frame_start"], FRAME_START, "{baked}");
    assert_eq!(row["frame_end"], FRAME_END, "{baked}");
    let keyed = baked["keyed"]
        .as_array()
        .unwrap_or_else(|| panic!("to_keyframes wrote no keyed rows: {baked}"));
    assert_eq!(
        keyed.len(),
        BOXES.len(),
        "PASSIVE floor must not be keyed: {baked}"
    );
    for row in keyed {
        let channels = row["channels"].as_i64().expect("channels");
        assert!(
            channels == 6 || channels == 7,
            "expected 3 location + 3/4 rotation channels: {row}"
        );
        assert_eq!(row["keys"].as_i64(), Some(channels * FRAME_END), "{row}");
    }
    assert_eq!(
        baked["keyed_frames"].as_i64(),
        Some(FRAME_END),
        "every frame must be sampled: {baked}"
    );
    assert!(
        baked["keys_inserted"].as_i64().unwrap_or(0) > 0,
        "no keys inserted: {baked}"
    );

    let probe = fcurve_probe(&mut s);
    assert_eq!(
        probe["bodies"],
        json!(["Floor"]),
        "ACTIVE bodies were not removed: {probe}"
    );
    for name in BOXES {
        let curves = probe["keys"][name]
            .as_object()
            .unwrap_or_else(|| panic!("no F-curves on {name}: {probe}"));
        assert!(
            curves.len() == 6 || curves.len() == 7,
            "{name} channels: {probe}"
        );
        for (channel, count) in curves {
            assert_eq!(count, &json!(FRAME_END), "{name}.{channel}: {probe}");
        }
    }

    let (locations, rotations) = sample(&mut s, &CHECK_FRAMES);
    assert!(
        max_difference(&locations[..1], &locations[4..]) > 0.2,
        "keyed boxes did not fall: {locations:?}"
    );
    for frame in &locations {
        for position in frame {
            assert!(
                position[2] >= 0.20,
                "box centre sank through the floor top (half extent 0.25): {position:?}"
            );
        }
    }

    let save = s.ok("session.save", json!({"path": blend.to_string_lossy()}));
    if let Some(problems) = save.get("problems") {
        panic!("save reported reopen problems: {problems}");
    }
    assert!(blend.is_file(), "saved file missing: {save}");
    std::fs::write(
        &expected_path,
        serde_json::to_vec(&json!({
            "frames": CHECK_FRAMES,
            "boxes": BOXES,
            "locations": locations,
            "rotations": rotations,
        }))
        .unwrap(),
    )
    .unwrap();
}

fn run_reopen_phase(dir: &Path) {
    let blend = dir.join("rigid_gpu_baked.blend");
    let expected: Value =
        serde_json::from_slice(&std::fs::read(dir.join("rigid_gpu_expected.json")).unwrap())
            .unwrap();
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true) failed");
    let mut s = Session::new(&mut eng);
    let open = s.ok("session.open", json!({"path": blend.to_string_lossy()}));
    s.assert_schema("session.open", &open);

    let probe = fcurve_probe(&mut s);
    assert_eq!(
        probe["bodies"],
        json!(["Floor"]),
        "reopened file resurrected keyed rigid bodies: {probe}"
    );
    for name in BOXES {
        let curves = probe["keys"][name]
            .as_object()
            .unwrap_or_else(|| panic!("reopened {name} lost F-curves: {probe}"));
        let total_keys: i64 = curves
            .values()
            .map(|count| count.as_i64().expect("key count"))
            .sum();
        assert!(
            total_keys >= 3 * FRAME_END,
            "reopened {name} lost keys: {probe}"
        );
    }

    let (locations, rotations) = sample(&mut s, &CHECK_FRAMES);
    let expect_locations: Vec<Vec<[f64; 3]>> =
        serde_json::from_value(expected["locations"].clone()).unwrap();
    let expect_rotations: Vec<Vec<[f64; 3]>> =
        serde_json::from_value(expected["rotations"].clone()).unwrap();
    let loc_diff = max_difference(&locations, &expect_locations);
    assert!(
        loc_diff < 1e-3,
        "cold reopen motion drifted from the baked keys by {loc_diff}\nreopened={locations:?}\nbaked={expect_locations:?}"
    );
    let rot_diff = max_rotation_difference(&rotations, &expect_rotations);
    assert!(
        rot_diff < 1e-3,
        "cold reopen rotation drifted from the baked keys by {rot_diff}\nreopened={rotations:?}\nbaked={expect_rotations:?}"
    );
}

fn fallback_phase() {
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true)");
    let mut s = Session::new(&mut eng);
    build_scene(&mut s);
    assert_eq!(
        s.ok("rigid.presets", json!({}))["presets"],
        json!(["preview", "balanced", "quality"])
    );
    // Place the floor on a disjoint collision layer. Treating it as
    // collidable would produce a plausible-looking but incorrect bake.
    s.script(
        r#"
        const rb=D.objects.get("Floor").rigid_body;
        rb.collision_collections[1]=true;
        rb.collision_collections[0]=false;
    "#,
    );
    let strict = s
        .call("rigid.solve", json!({"solver":"GPU","frame_end":24}))
        .unwrap_err();
    assert!(strict.message.contains("collision filtering"), "{strict:?}");
    assert_eq!(
        s.script("return [...D.objects].filter(o=>o.rigid_body).length"),
        7
    );
    let auto = s.ok("rigid.solve", json!({"solver":"AUTO","frame_end":24}));
    s.assert_schema("rigid.solve", &auto);
    assert_eq!(auto["solver"], "BULLET");
    assert_eq!(auto["keyed"].as_array().unwrap().len(), BOXES.len());
    let (rows, _) = sample(&mut s, &[24]);
    assert!(rows[0][0][2] < 0.0, "excluded floor stopped box: {rows:?}");
}
fn run_child(dir: &Path, phase: &str) -> bool {
    let status = Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            "rigid_gpu::rigid_gpu_bake_survives_cold_blend_reopen",
            "--include-ignored",
            "--nocapture",
        ])
        .env("BA_RIGID_GPU_PHASE", phase)
        .env("BA_RIGID_GPU_DIR", dir)
        .status()
        .expect("spawn phase process");
    status.success()
}

#[test]
#[ignore = "needs GPU"]
fn rigid_gpu_bake_survives_cold_blend_reopen() {
    if let Ok(phase) = std::env::var("BA_RIGID_GPU_PHASE") {
        let dir = std::path::PathBuf::from(
            std::env::var_os("BA_RIGID_GPU_DIR").expect("BA_RIGID_GPU_DIR"),
        );
        match phase.as_str() {
            "fallback" => fallback_phase(),
            "bake" => run_bake_phase(&dir),
            "reopen" => run_reopen_phase(&dir),
            other => panic!("unknown phase {other}"),
        }
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "ba-rigid-gpu-cold-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    assert!(
        run_child(&dir, "fallback"),
        "unsupported-scene fallback failed"
    );
    assert!(
        run_child(&dir, "bake"),
        "GPU rigid bake phase failed; scratch kept at {}",
        dir.display()
    );
    assert!(
        run_child(&dir, "reopen"),
        "cold .blend reopen phase failed; scratch kept at {}",
        dir.display()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
