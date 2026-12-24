//! Track 1 — Blender 5.3 varying-topology mesh sequence cache parity properties.
//!
//! Covers `MESH_SEQUENCE_CACHE` + `CacheFile` (`.usda` time-sampled `UsdGeomMesh`):
//! - Varying vertex and face counts across frames
//! - Time-sampled `primvars:st` UVs and `GeomSubset` face-sets / material indices
//! - Velocity-driven deformation motion blur (`velocities` + `velocity_scale` + `BAMOT001`)
//! - Deterministic forward & backward frame seeks (no stale cached topology)
//! - `CacheFile` `frame_offset`, `scale`, `override_frame`, and `read_flag` bitmasks
//!   (`MOD_MESHSEQ_READ_VERT | POLY | UV | COLOR | ATTRIBUTES`).

#[path = "support/blend53.rs"]
mod blend53;

use ba_core::dom::{Kind, NativeEngine};
use blend53::{BlendPatch, plane_mesh, snapshot_assets_with_prefix};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

const MOD_MESHSEQ_READ_VERT: i64 = 1 << 0;
const MOD_MESHSEQ_READ_POLY: i64 = 1 << 1;
const MOD_MESHSEQ_READ_UV: i64 = 1 << 2;
const MOD_MESHSEQ_READ_COLOR: i64 = 1 << 3;
const MOD_MESHSEQ_READ_ALL: i64 =
    MOD_MESHSEQ_READ_VERT | MOD_MESHSEQ_READ_POLY | MOD_MESHSEQ_READ_UV | MOD_MESHSEQ_READ_COLOR;

fn write_varying_usda(dir: &Path) -> PathBuf {
    let usda = r#"#usda 1.0
(
    startTimeCode = 1
    endTimeCode = 3
    timeCodesPerSecond = 24
    framesPerSecond = 24
    upAxis = "Z"
)

def Xform "Root"
{
    def Mesh "Fluid"
    {
        int[] faceVertexCounts.timeSamples = {
            1: [3],
            2: [4, 3],
            3: [3, 3, 3, 3],
        }
        int[] faceVertexIndices.timeSamples = {
            1: [0, 1, 2],
            2: [0, 1, 2, 3, 1, 4, 2],
            3: [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1],
        }
        point3f[] points.timeSamples = {
            1: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            2: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0.5, 0.25)],
            3: [(0, 0, 1), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)],
        }
        texCoord2f[] primvars:st.timeSamples = {
            1: [(0, 0), (1, 0), (0, 1)],
            2: [(0, 0), (0.5, 0), (0.5, 1), (0, 1), (0.5, 0), (1, 0.5), (0.5, 1)],
            3: [(0.5, 0.5), (1, 0.5), (0.5, 1), (0.5, 0.5), (0.5, 1), (0, 0.5), (0.5, 0.5), (0, 0.5), (0.5, 0), (0.5, 0.5), (0.5, 0), (1, 0.5)],
        } (
            interpolation = "faceVarying"
        )
        vector3f[] velocities.timeSamples = {
            1: [(24, 0, 0), (24, 0, 0), (24, 0, 0)],
            2: [(0, 12, 0), (0, 12, 0), (0, 12, 0), (0, 12, 0), (0, 12, 0)],
            3: [(0, 0, -24), (0, 0, -24), (0, 0, -24), (0, 0, -24), (0, 0, -24)],
        }
        def GeomSubset "Mat1"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices.timeSamples = {
                1: [],
                2: [1],
                3: [1, 3],
            }
        }
    }
}
"#;
    let path = dir.join("varying.usda");
    fs::write(&path, usda).unwrap();
    path
}

fn build_cached_scene(
    dir: &Path,
    usda_rel: &str,
    read_flag: i64,
    frame_offset: f32,
    scale: f32,
    motion_blur: bool,
) -> PathBuf {
    let mut engine = NativeEngine::new().unwrap();
    let scene = engine.active_scene().unwrap();
    if motion_blur {
        engine
            .set_json(scene, "render.use_motion_blur", json!(true))
            .unwrap();
    }
    let m0 = engine.create(Kind::Material, "Mat0").unwrap();
    let m1 = engine.create(Kind::Material, "Mat1").unwrap();
    let mesh = engine.create(Kind::Mesh, "FluidMesh").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(0.5)).unwrap();
    engine.append_material(mesh, m0).unwrap();
    engine.append_material(mesh, m1).unwrap();
    let obj = engine.create_object("Fluid", Some(mesh)).unwrap();
    let cf = engine.create(Kind::CacheFile, "VaryingCache").unwrap();
    let md = engine
        .create_modifier(obj, "MESH_SEQUENCE_CACHE", "SeqCache")
        .unwrap();
    engine.flush_deferred().unwrap();

    let cf_old = cf.old();
    let md_old = md.old();
    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    patch.set_str(cf_old, 0, "CacheFile", "filepath", usda_rel);
    patch.set_f32(cf_old, 0, "CacheFile", "scale", scale);
    patch.set_f32(cf_old, 0, "CacheFile", "frame_offset", frame_offset);
    patch.set_i64(cf_old, 0, "CacheFile", "type", 2); // CACHEFILE_TYPE_USD
    patch.set_str(cf_old, 0, "CacheFile", "velocity_name", "velocities");
    patch.set_u64(md_old, 0, "MeshSeqCacheModifierData", "cache_file", cf_old);
    patch.set_str(
        md_old,
        0,
        "MeshSeqCacheModifierData",
        "object_path",
        "/Root/Fluid",
    );
    patch.set_i64(md_old, 0, "MeshSeqCacheModifierData", "read_flag", read_flag);
    patch.set_f32(md_old, 0, "MeshSeqCacheModifierData", "velocity_scale", 1.0);

    let blend_path = dir.join("scene.blend");
    fs::write(&blend_path, patch.finish()).unwrap();
    blend_path
}

#[test]
fn cache_varying_vertex_and_face_counts_across_frames() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 0.0, 1.0, false);
    let mut engine = NativeEngine::open(&blend).unwrap();

    // Frame 1: 1 triangle (3 verts, 1 tri).
    // Frame 2: 1 quad + 1 tri (5 verts, 3 tris).
    // Frame 3: 4 triangles (5 verts, 4 tris).
    for (frame, exp_tris) in [(1, 1usize), (2, 3), (3, 4)] {
        engine.frame_set(frame).unwrap();
        let ev = engine.evaluated_mesh_named("Fluid").unwrap();
        assert_eq!(
            ev.triangles.len(),
            exp_tris,
            "frame {frame}: expected {exp_tris} triangles, got {} (verts={})",
            ev.triangles.len(),
            ev.positions.len()
        );
    }
}

#[test]
fn cache_forward_and_backward_seek_determinism() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 0.0, 1.0, false);
    let mut engine = NativeEngine::open(&blend).unwrap();

    engine.frame_set(1).unwrap();
    let f1_a = engine.evaluated_mesh_named("Fluid").unwrap();
    engine.frame_set(3).unwrap();
    let f3_a = engine.evaluated_mesh_named("Fluid").unwrap();
    engine.frame_set(2).unwrap();
    let f2_a = engine.evaluated_mesh_named("Fluid").unwrap();
    engine.frame_set(1).unwrap();
    let f1_b = engine.evaluated_mesh_named("Fluid").unwrap();
    engine.frame_set(3).unwrap();
    let f3_b = engine.evaluated_mesh_named("Fluid").unwrap();

    assert_eq!(f1_a.triangles.len(), 1);
    assert_eq!(f2_a.triangles.len(), 3);
    assert_eq!(f3_a.triangles.len(), 4);
    assert_eq!(f1_a.positions, f1_b.positions, "backward seek to f1 drifted");
    assert_eq!(f1_a.triangles, f1_b.triangles, "backward seek to f1 topology drifted");
    assert_eq!(f3_a.positions, f3_b.positions, "re-seek to f3 drifted");
    assert_eq!(f3_a.triangles, f3_b.triangles, "re-seek to f3 topology drifted");
}

#[test]
fn cache_time_sampled_uvs_preserved_per_frame() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 0.0, 1.0, false);
    let mut engine = NativeEngine::open(&blend).unwrap();

    engine.frame_set(2).unwrap();
    let ev = engine.evaluated_mesh_named("Fluid").unwrap();
    assert_eq!(ev.triangles.len(), 3);
    assert!(
        !ev.uvs.is_empty(),
        "frame 2 must carry faceVarying primvars:st UVs"
    );
    assert!(
        ev.uvs.iter().any(|&[u, v]| (u - 1.0).abs() < 1e-4 && (v - 0.5).abs() < 1e-4),
        "expected UV (1.0, 0.5) on frame 2, got {:?}",
        ev.uvs
    );
}

#[test]
#[ignore = "parity-target:varying-topology-cache"]
fn cache_geom_subset_face_sets_map_to_material_indices() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 0.0, 1.0, false);
    let mut engine = NativeEngine::open(&blend).unwrap();

    engine.frame_set(2).unwrap();
    let ev = engine.evaluated_mesh_named("Fluid").unwrap();
    assert_eq!(ev.triangles.len(), 3);
    // Quad (face 0 -> 2 tris) is slot 0; tri (face 1 -> 1 tri, in GeomSubset Mat1) is slot 1.
    let slot1 = ev.tri_material.iter().filter(|&&m| m == 1).count();
    assert_eq!(
        slot1, 1,
        "expected 1 triangle assigned to Mat1 (slot 1) on frame 2, got {:?}",
        ev.tri_material
    );
}

#[test]
fn cache_file_offset_and_scale() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());

    // frame_offset = 10 -> scene frame 12 reads cache frame 2 (3 tris); scale = 2.5 scales points.
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 10.0, 2.5, false);
    let mut engine = NativeEngine::open(&blend).unwrap();
    engine.frame_set(12).unwrap();
    let ev = engine.evaluated_mesh_named("Fluid").unwrap();
    assert_eq!(ev.triangles.len(), 3, "frame_offset=10 at frame 12 must sample cache frame 2");
    let max_x = ev.positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (max_x - 5.0).abs() < 1e-4,
        "CacheFile.scale=2.5 must scale x=2.0 to 5.0, got {max_x}"
    );
}

#[test]
#[ignore = "parity-target:varying-topology-cache"]
fn cache_file_read_flags_suppress_uv_and_disable() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());

    // read_flag without MOD_MESHSEQ_READ_UV must suppress cached UVs.
    let no_uv = build_cached_scene(
        tmp.path(),
        "//varying.usda",
        MOD_MESHSEQ_READ_VERT | MOD_MESHSEQ_READ_POLY,
        0.0,
        1.0,
        false,
    );
    let mut eng_no_uv = NativeEngine::open(&no_uv).unwrap();
    eng_no_uv.frame_set(2).unwrap();
    let ev_no_uv = eng_no_uv.evaluated_mesh_named("Fluid").unwrap();
    assert!(
        ev_no_uv.uvs.is_empty(),
        "read_flag without READ_UV must not load cached UVs, got {} UVs",
        ev_no_uv.uvs.len()
    );

    // read_flag == 0 disables the modifier and keeps the authored 2-tri plane.
    let disabled = build_cached_scene(tmp.path(), "//varying.usda", 0, 0.0, 1.0, false);
    let mut eng_dis = NativeEngine::open(&disabled).unwrap();
    eng_dis.frame_set(3).unwrap();
    let ev_dis = eng_dis.evaluated_mesh_named("Fluid").unwrap();
    assert_eq!(ev_dis.triangles.len(), 2, "read_flag=0 must keep authored plane");
}

#[test]
#[ignore = "parity-target:varying-topology-cache"]
fn cache_varying_topology_velocity_motion_blur_emits_bamot() {
    let tmp = tempfile::tempdir().unwrap();
    write_varying_usda(tmp.path());
    let blend = build_cached_scene(tmp.path(), "//varying.usda", MOD_MESHSEQ_READ_ALL, 0.0, 1.0, true);
    let mut engine = NativeEngine::open(&blend).unwrap();
    engine.frame_set(2).unwrap();
    let snap = engine.snapshot();
    let mot = snapshot_assets_with_prefix(&snap, b"BAMOT001");
    assert_eq!(
        mot.len(),
        1,
        "varying-topology cache with velocities and motion blur enabled must emit BAMOT001"
    );
}
