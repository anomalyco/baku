//! RSS retention gate for consecutive bulk.mesh_upload calls and render.frame renders.
//!
//! Each case runs in its own OS process because heap arenas and the engine's
//! persistent caches are process-global.

use crate::support::NativeEngine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};

const MIB: u64 = 1024 * 1024;

fn rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .unwrap();
    line.split_whitespace().next().unwrap().parse().unwrap()
}

fn rss_mib(kib: u64) -> f64 {
    kib as f64 / 1024.0
}

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl Harness {
    fn new(name: &str) -> Self {
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut eng = NativeEngine::init_default(false).expect("init_default");
        ba_commands::handlers::render::init_cycles_device(&mut eng, &cfg);
        cfg.cycles_device = "CPU".into();
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg,
        }
    }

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
            .unwrap_or_else(|error| panic!("{cmd} {params} failed: {error:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code}))["result"].clone()
    }
}

/// A triangle grid whose raw typed arrays total about 7 MiB:
/// positions (3 f32/vertex), face_vertices (3 u32/triangle), face_sizes
/// (1 u32/triangle) and uvs (6 f32/triangle).
fn grid_upload_code(object: &str, side: usize, seed: u32, create: bool) -> String {
    let create_object = if create {
        format!(
            "const me = D.meshes.new('{object}');\nconst ob = D.objects.new('{object}', me);\nC.scene.collection.objects.link(ob);\n"
        )
    } else {
        String::new()
    };
    format!(
        r#"{create_object}const n = {side};
const row = n + 1;
const quads = n * n;
const tris = quads * 2;
const positions = new Float32Array(row * row * 3);
const face_vertices = new Uint32Array(tris * 3);
const face_sizes = new Uint32Array(tris);
const uvs = new Float32Array(tris * 3 * 2);
face_sizes.fill(3);
let p = 0;
const offset = {seed} * 0.0005;
for (let y = 0; y < row; y++) {{
  for (let x = 0; x < row; x++) {{
    positions[p++] = x / n;
    positions[p++] = y / n;
    positions[p++] = offset + ((x + y) & 3) * 0.0001;
  }}
}}
let c = 0, u = 0;
for (let y = 0; y < n; y++) {{
  for (let x = 0; x < n; x++) {{
    const a = y * row + x;
    const b = a + 1;
    const d = a + row + 1;
    const e = a + row;
    face_vertices[c++] = a;
    face_vertices[c++] = b;
    face_vertices[c++] = d;
    face_vertices[c++] = a;
    face_vertices[c++] = d;
    face_vertices[c++] = e;
    uvs[u++] = 0; uvs[u++] = 0;
    uvs[u++] = 1; uvs[u++] = 0;
    uvs[u++] = 1; uvs[u++] = 1;
    uvs[u++] = 0; uvs[u++] = 0;
    uvs[u++] = 1; uvs[u++] = 1;
    uvs[u++] = 0; uvs[u++] = 1;
  }}
}}
const made = await bulk.mesh_upload({{
  object: '{object}',
  positions,
  face_vertices,
  face_sizes,
  uvs,
  smooth: true,
}});
return made.vertices;
"#
    )
}

fn grid_raw_bytes(side: usize) -> u64 {
    let row = side + 1;
    let tris = side * side * 2;
    (row * row * 3 * 4 + tris * 3 * 4 + tris * 4 + tris * 3 * 2 * 4) as u64
}

const GRID_SIDE: usize = 283;

#[test]
fn distinct_bulk_uploads_keep_rss_bounded() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("rss-bulk-distinct");
    // Warm the script runtime and handler tables before measuring.
    h.script("return 1;");
    let baseline = rss_kib();
    let mut readings = Vec::new();
    for i in 0..13usize {
        let name = format!("Obj{i}");
        let vertices = h.script(&grid_upload_code(&name, GRID_SIDE, i as u32, true));
        assert_eq!(vertices, json!((GRID_SIDE + 1) * (GRID_SIDE + 1)));
        readings.push(rss_kib());
    }
    let final_rss = *readings.last().unwrap();
    let growth_kib = final_rss.saturating_sub(baseline);
    let raw_bytes = grid_raw_bytes(GRID_SIDE) * 13;
    eprintln!(
        "distinct bulk.mesh_upload: baseline {:.1} MiB, uploads {:?}, final {:.1} MiB, growth {:.1} MiB for {:.1} MiB raw",
        rss_mib(baseline),
        readings
            .iter()
            .map(|kib| (rss_mib(*kib) * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        rss_mib(final_rss),
        rss_mib(growth_kib),
        raw_bytes as f64 / MIB as f64,
    );
    assert!(
        growth_kib < 450 * 1024,
        "13 distinct ~7 MiB uploads grew RSS by {:.1} MiB (limit 450 MiB)",
        rss_mib(growth_kib)
    );
}

#[test]
fn repeated_single_mesh_overwrite_keeps_rss_flat() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("rss-bulk-overwrite");
    h.script(
        "const me = D.meshes.new('Obj0'); const ob = D.objects.new('Obj0', me); C.scene.collection.objects.link(ob);",
    );
    h.script("return 1;");
    let mut readings = Vec::new();
    for i in 0..13usize {
        let vertices = h.script(&grid_upload_code("Obj0", GRID_SIDE, i as u32, false));
        assert_eq!(vertices, json!((GRID_SIDE + 1) * (GRID_SIDE + 1)));
        readings.push(rss_kib());
    }
    let after_warmup = readings[2];
    let final_rss = *readings.last().unwrap();
    let growth_kib = final_rss.saturating_sub(after_warmup);
    eprintln!(
        "repeated overwrite: upload #3 {:.1} MiB, after #13 {:.1} MiB, growth {:.1} MiB, readings {:?}",
        rss_mib(after_warmup),
        rss_mib(final_rss),
        rss_mib(growth_kib),
        readings
            .iter()
            .map(|kib| (rss_mib(*kib) * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
    );
    assert!(
        growth_kib < 80 * 1024,
        "13 overwrites of one ~7 MiB mesh grew RSS by {:.1} MiB after warmup (limit 80 MiB)",
        rss_mib(growth_kib)
    );
}

fn render_scene_code(cycles: bool) -> String {
    let engine = if cycles { "CYCLES" } else { "BLENDER_EEVEE" };
    format!(
        r#"const sc = C.scene;
sc.render.engine = '{engine}';
sc.cycles.samples = 1;
sc.cycles.use_denoising = false;
sc.cycles.use_adaptive_sampling = false;
sc.cycles.seed = 0;
sc.view_settings.view_transform = 'Standard';
sc.render.film_transparent = false;
sc.render.resolution_x = 64;
sc.render.resolution_y = 36;
sc.render.resolution_percentage = 100;
const camData = D.cameras.new('Cam');
const cam = D.objects.new('Cam', camData);
sc.collection.objects.link(cam);
cam.location = [0.5, -1.2, 0.9];
cam.rotation_euler = Vector([0.5, 0.5, 0.0]).sub(cam.location).to_track_quat('-Z', 'Y').to_euler();
sc.camera = cam;
const light = D.objects.new('Key', D.lights.new('Key', 'SUN'));
sc.collection.objects.link(light);
light.rotation_euler = [0.6, 0.2, 0.4];
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
sc.world.node_tree.nodes.get('Background').inputs.get('Strength').default_value = 0.5;
return true;"#
    )
}

fn configure_cycles_worker() -> bool {
    if let Ok(found) = ba_core::cycles_live::discover_worker(&[])
        && found.is_file()
    {
        return true;
    }
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cwd = std::env::current_dir().unwrap_or_default();
    let relative = std::path::Path::new("build/ba-cycles-worker/package/ba-cycles-worker");
    for root in [manifest, cwd.as_path()] {
        for ancestor in root.ancestors().take(8) {
            let candidate = ancestor.join(relative);
            if candidate.is_file() {
                // SAFETY: called only in a fresh isolated test process before the engine starts any threads.
                unsafe {
                    std::env::set_var("BA_CYCLES_WORKER", &candidate);
                }
                return true;
            }
        }
    }
    false
}

#[test]
fn repeated_render_frame_keeps_rss_flat() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let cycles = configure_cycles_worker();
    let mut h = Harness::new("rss-render-frame");
    h.ok(
        "session.reset",
        json!({"width": 64, "height": 36, "samples": 1}),
    );
    for i in 0..4usize {
        let name = format!("Mesh{i}");
        h.script(&grid_upload_code(&name, GRID_SIDE, i as u32, true));
    }
    h.script(&render_scene_code(cycles));
    let dir = tempfile::tempdir().expect("tempdir");
    eprintln!("render.frame RSS gate: cycles worker available = {cycles}");
    let mut readings = Vec::new();
    for frame in 1..=3i32 {
        h.script(&format!(
            "for (const name of ['Mesh0','Mesh1','Mesh2','Mesh3']) {{ const ob = D.objects.get(name); ob.location = [0.03 * {frame}, 0, 0]; }} return true;"
        ));
        let params = if cycles {
            json!({
                "frame": frame,
                "width": 64,
                "height": 36,
                "percentage": 100,
                "samples": 1,
                "engine": "CYCLES",
                "path": dir.path().join(format!("frame_{frame}.png")).to_string_lossy(),
            })
        } else {
            json!({
                "frame": frame,
                "width": 64,
                "height": 36,
                "percentage": 100,
                "samples": 1,
                "preset": "workbench",
                "path": dir.path().join(format!("frame_{frame}.png")).to_string_lossy(),
            })
        };
        let rendered = h.ok("render.frame", params);
        assert_eq!(rendered["width"], 64);
        assert!(dir.path().join(format!("frame_{frame}.png")).is_file());
        readings.push(rss_kib());
    }
    let growth_kib = readings[2].saturating_sub(readings[0]);
    eprintln!(
        "render.frame RSS: {:?} MiB, render #1 -> #3 growth {:.1} MiB",
        readings
            .iter()
            .map(|kib| (rss_mib(*kib) * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        rss_mib(growth_kib)
    );
    assert!(
        growth_kib < 60 * 1024,
        "render.frame #1 -> #3 grew RSS by {:.1} MiB (limit 60 MiB)",
        rss_mib(growth_kib)
    );
    // The CPU raster preview path works independently of the Cycles worker.
    let preview = h.ok(
        "render.frame",
        json!({
            "preset": "workbench",
            "frame": 3,
            "width": 64,
            "height": 36,
            "samples": 1,
            "path": dir.path().join("preview.png").to_string_lossy(),
        }),
    );
    assert_eq!(preview["width"], 64);
    assert!(dir.path().join("preview.png").is_file());
}
