//! End-to-end `ba-core` parity tests for varying-topology `MESH_SEQUENCE_CACHE`
//! (Alembic Ogawa `.abc` and OpenUSD `.usda` / `.usdc`), including forward and
//! backward seeks, empty frames, `CacheFile` timing controls, `is_sequence`,
//! archive-cache invalidation, and `BAMOT001` velocity-based motion blur.

use ba_core::dom::{Kind, NativeEngine, ResetSpec, mesh::MeshGeometry};
use serde_json::json;
use std::path::Path;

const ABC_FRAC: &[u8] =
    include_bytes!("../../../blood/ba-blend/testdata/mesh_cache/varying_frac.abc");
const USDA_FRAC: &[u8] =
    include_bytes!("../../../blood/ba-blend/testdata/mesh_cache/varying_frac.usda");
const USDC_FRAC: &[u8] =
    include_bytes!("../../../blood/ba-blend/testdata/mesh_cache/varying_frac.usdc");

fn setup_cached_scene(
    dir: &Path,
    cache_rel: &str,
    object_path: &str,
    with_materials: bool,
) -> NativeEngine {
    let bytes = ResetSpec::default().encode().expect("reset spec");
    let mut eng = NativeEngine::from_bytes(&bytes).expect("engine");
    let scene = eng.active_scene().expect("scene");
    let master = eng
        .ptr(scene, "master_collection")
        .expect("ptr")
        .expect("master_collection");

    let mesh = eng.create(Kind::Mesh, "Placeholder").expect("mesh");
    let ob = eng.create_object("FracObj", Some(mesh)).expect("object");
    let _ = eng.link_object(master, ob);
    if with_materials {
        let mat_a = eng.create(Kind::Material, "MatA").expect("MatA");
        let mat_b = eng.create(Kind::Material, "MatB").expect("MatB");
        eng.append_material(ob, mat_a).expect("append MatA");
        eng.append_material(ob, mat_b).expect("append MatB");
    }
    eng.mesh_replace(
        ob,
        &MeshGeometry {
            positions: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            edges: Vec::new(),
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            ..MeshGeometry::default()
        },
    )
    .expect("placeholder geom");

    let cf = eng.create(Kind::CacheFile, "FracCache").expect("CacheFile");
    eng.set_json(cf, "filepath", json!(cache_rel))
        .expect("filepath");
    let mod_h = eng
        .create_modifier(ob, "MESH_SEQUENCE_CACHE", "SeqCache")
        .expect("modifier");
    eng.set_ptr(mod_h, "cache_file", Some(cf))
        .expect("cache_file");
    eng.set_json(mod_h, "object_path", json!(object_path))
        .expect("object_path");

    let blend_path = dir.join("scene.blend");
    eng.save(&blend_path).expect("save");
    NativeEngine::open(&blend_path).expect("reopen")
}

struct DecodedMotionRecord {
    name: String,
    times: Vec<f32>,
    vertices: usize,
    /// `positions[step][vertex]`
    positions: Vec<Vec<[f32; 3]>>,
}

fn decode_bamot(eng: &NativeEngine) -> Vec<DecodedMotionRecord> {
    let snap = eng.snapshot();
    let scene = ba_core::scene::rebuild(&snap).expect("rebuild");
    let mut out = Vec::new();
    for data in scene.assets.0.values() {
        if !data.starts_with(b"BAMOT001") {
            continue;
        }
        let mut pos = 8;
        let _frame = i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let _sub = f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let n_samples = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut times = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            times.push(f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let n_recs = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        for _ in 0..n_recs {
            let nlen = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let name = String::from_utf8(data[pos..pos + nlen].to_vec()).unwrap();
            pos += nlen;
            let flags = data[pos];
            pos += 1;
            let stride = data[pos] as usize;
            pos += 1;
            pos += 12 * 4; // center affine
            let rec_times: Vec<f32> = times.iter().copied().step_by(stride).collect();
            let steps = rec_times.len();
            if flags & 1 != 0 {
                pos += steps * 12 * 4;
            }
            if flags & 2 != 0 {
                let vertices = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let mut positions = Vec::with_capacity(steps);
                for _ in 0..steps {
                    let mut step_pts = Vec::with_capacity(vertices);
                    for _ in 0..vertices {
                        let x = f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                        let y = f32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
                        let z = f32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
                        pos += 12;
                        step_pts.push([x, y, z]);
                    }
                    positions.push(step_pts);
                }
                if flags & 4 != 0 {
                    let shaded = if flags & 8 != 0 {
                        let c =
                            u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                        pos += 4;
                        c
                    } else {
                        vertices
                    };
                    pos += steps * shaded * 12;
                }
                out.push(DecodedMotionRecord {
                    name,
                    times: rec_times,
                    vertices,
                    positions,
                });
            }
        }
    }
    out
}

#[test]
fn varying_topology_abc_usda_usdc_forward_backward_and_empty_frame() {
    for (filename, bytes, obj_path, check_abc_mats) in [
        ("frac.abc", ABC_FRAC, "/Frac/Frac", true),
        ("frac.usda", USDA_FRAC, "/root/Frac/Frac", false),
        ("frac.usdc", USDC_FRAC, "/root/Frac/Frac", false),
    ] {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join(filename), bytes).expect("write cache");
        let mut eng = setup_cached_scene(tmp.path(), &format!("//{filename}"), obj_path, true);

        for (frame, want_v, want_t) in [
            (1, 5, 3), // quad (2 tris) + tri (1 tri)
            (2, 8, 4), // pentagon (3 tris) + tri (1 tri)
            (3, 3, 1), // single tri
            (4, 0, 0), // empty frame
            (2, 8, 4), // backward seek from empty
            (1, 5, 3), // backward seek to start
        ] {
            eng.frame_set(frame).expect("frame_set");
            let cache_warnings: Vec<_> = eng
                .warnings()
                .iter()
                .filter(|w| w.contains("MESH_SEQUENCE_CACHE"))
                .collect();
            assert!(
                cache_warnings.is_empty(),
                "{filename} f{frame} unexpected warnings: {cache_warnings:?}"
            );
            if want_v == 0 && want_t == 0 {
                // BSG1 omits geometry bindings (`entity.geometry == NULL`) for empty 0-vert meshes.
                if let Ok(m) = eng.evaluated_mesh_named("FracObj") {
                    assert_eq!(m.positions.len(), 0, "{filename} f{frame} verts");
                    assert_eq!(m.triangles.len(), 0, "{filename} f{frame} tris");
                }
                continue;
            }
            let m = eng
                .evaluated_mesh_named("FracObj")
                .unwrap_or_else(|e| panic!("{filename} f{frame} eval: {e}"));
            assert_eq!(m.positions.len(), want_v, "{filename} f{frame} verts");
            assert_eq!(m.triangles.len(), want_t, "{filename} f{frame} tris");
            if frame == 1 {
                assert_eq!(m.tri_material, vec![0, 0, 1], "{filename} f1 tri_material");
            } else if check_abc_mats && frame == 2 {
                assert_eq!(m.tri_material, vec![1, 1, 1, 0], "{filename} f2 tri_material");
            } else if check_abc_mats && frame == 3 {
                assert_eq!(m.tri_material, vec![1], "{filename} f3 tri_material");
            }
        }
    }
}

#[test]
fn cache_file_frame_offset_override_frame_and_sequence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::write(tmp.path().join("frac.abc"), ABC_FRAC).expect("write abc");
    let mut eng = setup_cached_scene(tmp.path(), "//frac.abc", "/Frac/Frac", false);
    let cf = eng.find(Kind::CacheFile, "FracCache").expect("cf");

    // frame_offset = 1.0 -> scene frame 3 samples cache frame 2 (8 verts).
    eng.set_json(cf, "frame_offset", json!(1.0)).unwrap();
    eng.frame_set(3).unwrap();
    assert_eq!(eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 8);

    // override_frame = true, frame = 3.0 -> scene frame 1 samples cache frame 3 (3 verts).
    eng.set_json(cf, "override_frame", json!(true)).unwrap();
    eng.set_json(cf, "frame", json!(3.0)).unwrap();
    eng.frame_set(1).unwrap();
    assert_eq!(eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 3);

    // is_sequence with per-frame .usda files and #### pattern.
    let f1_usda = r#"#usda 1.0
( upAxis = "Z" )
def Mesh "Sim" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
}
"#;
    let f2_usda = r#"#usda 1.0
( upAxis = "Z" )
def Mesh "Sim" {
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0,0,0), (2,0,0), (2,2,0), (0,2,0)]
}
"#;
    std::fs::write(tmp.path().join("sim_0001.usda"), f1_usda).unwrap();
    std::fs::write(tmp.path().join("sim_0002.usda"), f2_usda).unwrap();
    let mut seq_eng = setup_cached_scene(tmp.path(), "//sim_####.usda", "/Sim", false);
    let seq_cf = seq_eng.find(Kind::CacheFile, "FracCache").unwrap();
    seq_eng.set_json(seq_cf, "is_sequence", json!(true)).unwrap();
    seq_eng.frame_set(1).unwrap();
    assert_eq!(seq_eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 3);
    seq_eng.frame_set(2).unwrap();
    assert_eq!(seq_eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 4);
    seq_eng.frame_set(1).unwrap();
    assert_eq!(seq_eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 3);

    // Overwriting sim_0001.usda invalidates the cached UsdStage handle.
    std::fs::write(tmp.path().join("sim_0001.usda"), f2_usda).unwrap();
    seq_eng.frame_set(2).unwrap();
    seq_eng.frame_set(1).unwrap();
    assert_eq!(seq_eng.evaluated_mesh_named("FracObj").unwrap().positions.len(), 4);
}

#[test]
fn velocity_motion_blur_emits_bamot001_without_actions() {
    for (filename, bytes, obj_path) in [
        ("frac.abc", ABC_FRAC, "/Frac/Frac"),
        ("frac.usdc", USDC_FRAC, "/root/Frac/Frac"),
    ] {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join(filename), bytes).expect("write cache");
        let mut eng = setup_cached_scene(tmp.path(), &format!("//{filename}"), obj_path, true);
        let scene = eng.active_scene().unwrap();
        eng.set_json(scene, "render.use_motion_blur", json!(true))
            .expect("enable motion blur");
        // Frame 2 has 8 verts and velocity = (0, 4, 1) in units/second.
        eng.frame_set(2).unwrap();
        let recs = decode_bamot(&eng);
        let rec = recs
            .iter()
            .find(|r| r.name == "FracObj")
            .unwrap_or_else(|| panic!("{filename}: missing BAMOT001 record for FracObj"));
        assert_eq!(rec.vertices, 8, "{filename} motion verts");
        assert!(rec.times.len() >= 3, "{filename} motion steps");
        let zero = rec.times.iter().position(|&t| t == 0.0).expect("t=0");
        let center = &rec.positions[zero];
        for (si, &dt) in rec.times.iter().enumerate() {
            let p = rec.positions[si][0];
            let c = center[0];
            assert!((p[0] - c[0]).abs() < 1e-5, "{filename} x at dt={dt}");
            assert!((p[1] - (c[1] + 4.0 * dt)).abs() < 1e-5, "{filename} y at dt={dt}");
            assert!((p[2] - (c[2] + 1.0 * dt)).abs() < 1e-5, "{filename} z at dt={dt}");
        }

        // Switch velocity_unit = FRAME (24 fps) and velocity_scale = 2.0 -> 48x!
        let cf = eng.find(Kind::CacheFile, "FracCache").unwrap();
        let ob = eng.find(Kind::Object, "FracObj").unwrap();
        eng.set_json(cf, "velocity_unit", json!("FRAME")).unwrap();
        let mod_h = eng.modifiers(ob).unwrap()[0];
        eng.set_json(mod_h, "velocity_scale", json!(2.0)).unwrap();
        eng.frame_set(2).unwrap();
        let recs2 = decode_bamot(&eng);
        let rec2 = recs2.iter().find(|r| r.name == "FracObj").expect("rec2");
        let dt_last = *rec2.times.last().unwrap();
        let p_last = rec2.positions.last().unwrap()[0];
        let p_zero = rec2.positions[rec2.times.iter().position(|&t| t == 0.0).unwrap()][0];
        assert!(
            (p_last[1] - (p_zero[1] + 192.0 * dt_last)).abs() < 1e-3,
            "{filename} FRAME*2 y: got {}, want {}",
            p_last[1],
            p_zero[1] + 192.0 * dt_last
        );

        // velocity_scale = 0.0 disables velocity motion blur.
        eng.set_json(mod_h, "velocity_scale", json!(0.0)).unwrap();
        eng.frame_set(2).unwrap();
        assert!(
            decode_bamot(&eng).iter().all(|r| r.name != "FracObj"),
            "{filename}: velocity_scale=0 should not emit motion record"
        );
    }
}
#[test]
#[ignore = "requires BA_CYCLES_WORKER and BA_CACHE_BENCH_DIR"]
fn live_cycles_varying_topology_and_velocity_blur_parity() {
    use ba_core::cycles_live::LiveConfig;
    use std::path::PathBuf;
    use std::time::Duration;

    let worker = PathBuf::from(std::env::var("BA_CYCLES_WORKER").expect("BA_CYCLES_WORKER"));
    let dir = PathBuf::from(
        std::env::var("BA_CACHE_BENCH_DIR").unwrap_or_else(|_| "/tmp/ba_cache_bench".to_owned()),
    );

    // 1. Persistent live Cycles worker across 1 -> 2 -> 3 -> 4 (empty) -> 2 -> 1!
    let mut eng = NativeEngine::open(dir.join("parity_abc.blend")).expect("open parity_abc.blend");
    let cfg = LiveConfig::new(worker.clone(), 128, 128, vec![16]).with_device("CPU");
    let mut first_pid = None;
    let mut f2_first = Vec::new();
    for (tag, frame) in [
        ("f1", 1),
        ("f2", 2),
        ("f3", 3),
        ("f4", 4),
        ("f2_back", 2),
        ("f1_back", 1),
    ] {
        eng.frame_set(frame).expect("frame_set");
        let out = eng
            .render_cycles_output(cfg.clone(), Duration::from_secs(60), |_| {})
            .unwrap_or_else(|e| panic!("render {tag}: {e}"));
        let pid = eng.renderer_pid().expect("worker alive");
        if let Some(prev) = first_pid {
            assert_eq!(pid, prev, "persistent worker must not restart on {tag}");
        } else {
            first_pid = Some(pid);
        }
        out.save_png(dir.join(format!("ba_{tag}.png")))
            .expect("save png");
        if tag == "f2" {
            f2_first = out.rgba8().to_vec();
        } else if tag == "f2_back" {
            assert_eq!(
                out.rgba8(),
                f2_first.as_slice(),
                "backward seek to f2 after empty f4 must match identically"
            );
        }
    }
    eng.stop_renderer();

    // 2. Velocity motion blur on frame 2 (velocity_scale = 20.0, shutter = 0.5).
    let mut eng_mb =
        NativeEngine::open(dir.join("parity_abc_mb.blend")).expect("open parity_abc_mb.blend");
    eng_mb.frame_set(2).expect("frame_set 2");
    let cfg_mb = LiveConfig::new(worker, 128, 128, vec![64]).with_device("CPU");
    let out_mb = eng_mb
        .render_cycles_output(cfg_mb, Duration::from_secs(60), |_| {})
        .expect("render mb");
    out_mb.save_png(dir.join("ba_f2_mb.png")).expect("save mb");
    eng_mb.stop_renderer();
}