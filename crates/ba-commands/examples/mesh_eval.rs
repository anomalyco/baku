//! `cargo run -p ba-commands --features script --example mesh_eval`.
//! Fixture generation is not timed. The timed script.run evaluates 100 actual frames:
//! scene.frame_set + evaluated_depsgraph_get + Object.evaluated_get + to_mesh + to_mesh_clear.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::time::Instant;

const SETUP: &str = r#"
const R = 1.0, r = 0.25, N = 100, M = 50;
const verts = [], faces = [];
for (let k = 0; k < M; k++) {
  for (let j = 0; j < N; j++) {
    const u = 2 * Math.PI * j / N, v = 2 * Math.PI * k / M;
    const rr = R + r * Math.cos(v);
    verts.push([rr * Math.cos(u), rr * Math.sin(u), r * Math.sin(v)]);
  }
}
for (let k = 0; k < M; k++) {
  for (let j = 0; j < N; j++) {
    const a = k * N + j;
    const b = k * N + ((j + 1) % N);
    const c = ((k + 1) % M) * N + ((j + 1) % N);
    const d = ((k + 1) % M) * N + j;
    faces.push([a, b, c, d]);
  }
}
const me = D.meshes.new("Torus");
me.from_pydata(verts, [], faces);
me.shade_smooth();
const torus = D.objects.new("Torus", me);
C.scene.collection.objects.link(torus);

const arm = D.armatures.new("RigData");
const rig = D.objects.new("Rig", arm);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode: "EDIT"}, {object: rig});
const boneA = arm.edit_bones.new("A");
boneA.head = [0, 0, 0];
boneA.tail = [0,1.2,0];
const boneB = arm.edit_bones.new("B");
boneB.head = [0, 0, 0];
boneB.tail = [0,1.5,0];
await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: rig});

C.scene.frame_start = 1;
C.scene.frame_end = 100;
const pbA = rig.pose.bones["A"];
const pbB = rig.pose.bones["B"];
pbA.rotation_mode = "QUATERNION";
pbB.rotation_mode = "QUATERNION";
for (let f = 1; f <= 100; f++) {
  C.scene.frame_set(f);
  const angle = 0.35 * Math.sin(2 * Math.PI * (f - 1) / 100);
  pbA.rotation_quaternion = [Math.cos(angle / 2), 0, Math.sin(-angle / 2), 0];
  pbA.keyframe_insert("rotation_quaternion", {frame: f});
  pbB.rotation_quaternion = [Math.cos(-angle / 2), 0, Math.sin(angle / 2), 0];
  pbB.keyframe_insert("rotation_quaternion", {frame: f});
}
C.scene.frame_set(1);

const n = verts.length;
const wA = new Float32Array(n), wB = new Float32Array(n);
for (let k = 0; k < M; k++) {
  for (let j = 0; j < N; j++) {
    const u = 2 * Math.PI * j / N;
    const w = 0.5 + 0.5 * Math.cos(u);
    const i = k * N + j;
    wA[i] = w;
    wB[i] = 1 - w;
  }
}
await bulk.vertex_groups({object: "Torus", groups: [
  {name: "A", weights: wA},
  {name: "B", weights: wB},
]});

const armMod = torus.modifiers.new("Armature", "ARMATURE");
armMod.object = rig;
armMod.use_deform_preserve_volume = true;

const sub = torus.modifiers.new("Subsurf", "SUBSURF");
sub.subdivision_type = "CATMULL_CLARK";
sub.levels = 2;
sub.render_levels = 2; sub.use_limit_surface=false;

const cs = torus.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH");
cs.smooth_type = "SIMPLE";
cs.factor = 0.5;
cs.iterations = 2;
cs.use_only_smooth = true;
cs.rest_source = "ORCO";
cs.scale = 1.0;
cs.use_pin_boundary = false;

const wn = torus.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL");
wn.mode = "FACE_AREA";

return {
  base_vertices: me.vertices.length,
  base_polygons: me.polygons.length,
  modifiers: torus.modifiers.map((m) => m.type),
  bones: arm.bones.length,
  dq: armMod.use_deform_preserve_volume,
  corrective: [cs.smooth_type, cs.factor, cs.iterations, cs.use_only_smooth],
  weighted_normal: wn.mode,
};
"#;

const EVAL: &str = r#"
const sc = C.scene;
const ob = D.objects.get("Torus");
let vertices = 0, polygons = 0;
for (let f = 1; f <= 100; f++) {
  sc.frame_set(f);
  const dg = C.evaluated_depsgraph_get();
  const ev = ob.evaluated_get(dg);
  const me = ev.to_mesh();
  if (f === 1 || f === 100) {
    vertices += me.vertices.length;
    polygons += me.polygons.length;
  }
  ev.to_mesh_clear();
}
return {frames: 100, vertices_first_and_last: vertices, polygons_first_and_last: polygons};
"#;

fn main() {
    let engine = BlenderEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("eval-cpu");
    let mut config = BaConfig::default();
    let mut call = |cmd: &str, p: Value| {
        handlers
            .dispatch(cmd, &p, &engine, &mut state, &mut config, &specs)
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    };

    call(
        "session.reset",
        json!({"width": 32, "height": 32, "samples": 1}),
    );
    let setup = call(
        "script.run",
        json!({"code": SETUP, "atomic": false, "max_heap_mb": 256}),
    );
    println!("setup: {}", setup["result"]);
    assert_eq!(setup["result"]["base_vertices"], 5000, "{setup}");
    assert_eq!(setup["result"]["base_polygons"], 5000, "{setup}");
    assert_eq!(setup["result"]["bones"], 2, "{setup}");

    let start = Instant::now();
    let out = call(
        "script.run",
        json!({"code": EVAL, "atomic": false, "max_heap_mb": 256}),
    );
    let rust_ms = start.elapsed().as_secs_f64() * 1e3;
    println!(
        "eval: rust_ms={rust_ms:.3} ms_per_frame={:.3} result={}",
        rust_ms / 100.0,
        out["result"]
    );
    assert_eq!(out["result"]["vertices_first_and_last"], 160000, "{out}");
    assert_eq!(out["result"]["polygons_first_and_last"], 160000, "{out}");
}
