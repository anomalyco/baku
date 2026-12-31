//! Blender 5.3 `NativeEngine` & `ba-shape` property-based parity tests (post-PR #520/#521/#522):
//! - `ba_anim_set_interpolation` across all channels `0..=6` (objects, shape keys, lights, camera)
//! - `FieldEdits` COW consecutive edits, stale-batch rejection, and bounds/safety guards
//! - `program.run` atomic rollback invariance (SHA-256 byte-identical on error/trap/bad plugin)
//! - `ba-shape::model` pure-Rust geometry invariants (`lathe`, `sweep`, `bevel`, `mirror`,
//!   `boolean`, `subsurf`, `displace`, `clearance`): manifoldness, bounds, determinism.

use ba_commands::handlers::blood::{self, BLOOD_CACHE_SUBDIR};
use ba_commands::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{Handle, Kind, NativeEngine, mesh::MeshGeometry};
use ba_ffi::{
    BA_INTERP_BEZIER, BA_INTERP_LINEAR, BA_INTERP_STEP, BA_INVALID_ID, BaStatus,
    ba_anim_set_interpolation, ba_camera_key_dof, ba_camera_key_lens, ba_camera_key_loc,
    ba_camera_key_target, ba_light_as_object, ba_light_find, ba_light_key_color,
    ba_light_key_energy, ba_light_key_temperature, ba_scene_find_object, ba_scene_pose,
    with_engine_scene,
};
use ba_core::engine_abi::BaConfig;
use ba_shape::{
    Geometry, model,
    shape::{bounds, placement, solids},
};
use ba_commands::spec_abi::SpecRegistry;
use glam::DVec3;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use tear_pbt::prelude::*;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize_range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn cube_mesh() -> MeshGeometry {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets: (0..=6).map(|i| i * 4).collect(),
        corner_verts: faces.into_iter().flatten().collect(),
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

fn mode_to_ipo(mode: u32) -> u8 {
    match mode {
        BA_INTERP_LINEAR => 1,
        BA_INTERP_BEZIER => 2,
        BA_INTERP_STEP => 0,
        _ => unreachable!(),
    }
}

fn owner_ipos(engine: &NativeEngine, owner: Handle) -> Vec<(String, Vec<u8>)> {
    let Some((action, slot)) = engine.bound_action(owner).unwrap() else {
        return Vec::new();
    };
    let val = engine.value(action).unwrap();
    let parsed = ba_data_abi::blend::rig::action(val).unwrap();
    let mut curves: Vec<_> = parsed.slot_fcurves(slot).collect();
    if curves.is_empty() {
        curves = parsed.all_fcurves().collect();
    }
    curves
        .into_iter()
        .map(|c| {
            (
                c.rna_path.clone(),
                c.keyframes.iter().map(|k| k.interpolation).collect(),
            )
        })
        .collect()
}

fn assert_path_ipo(engine: &NativeEngine, owner: Handle, path: &str, expected: u8) {
    let curves = owner_ipos(engine, owner);
    let hits: Vec<_> = curves.iter().filter(|(p, _)| p == path).collect();
    assert!(!hits.is_empty(), "missing F-curve {path:?} in {curves:?}");
    for (_, ipos) in hits {
        assert!(!ipos.is_empty());
        assert!(
            ipos.iter().all(|&i| i == expected),
            "path {path:?}: expected ipo {expected}, got {ipos:?}"
        );
    }
}

#[tear_pbt::test]
fn p_eng_1_anim_set_interpolation_channels_0_to_6_isolation() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();

        // Object with location, rotation_euler, scale, and shape key.
        let mesh = engine.create(Kind::Mesh, "HeroMesh").unwrap();
        engine.mesh_replace(mesh, &cube_mesh()).unwrap();
        let obj = engine.create_object("Hero", Some(mesh)).unwrap();
        let _basis = engine.shape_key_add(obj, "Basis", false).unwrap();
        let _smile = engine.shape_key_add(obj, "Smile", false).unwrap();
        let key = engine.ptr(mesh, "key").unwrap().expect("shape key block");
        for frame in [1.0, 10.0] {
            engine.keyframe_insert(obj, "location", -1, Some(frame)).unwrap();
            engine
                .keyframe_insert(obj, "rotation_euler", -1, Some(frame))
                .unwrap();
            engine.keyframe_insert(obj, "scale", -1, Some(frame)).unwrap();
            engine
                .keyframe_insert(key, "key_blocks[\"Smile\"].value", 0, Some(frame))
                .unwrap();
        }

        // Light + Camera.
        let light_data = engine.create(Kind::Light, "Key").unwrap();
        let light_obj = engine.create_object("Key", Some(light_data)).unwrap();
        let cam_data = engine.create(Kind::Camera, "Cam").unwrap();
        let cam_obj = engine.create_object("Cam", Some(cam_data)).unwrap();
        engine.set_ptr(scene, "camera", Some(cam_obj)).unwrap();
        engine.flush_deferred().unwrap();

        // Reference model of expected ipo per channel group:
        // [loc, rot, scale, shape_key, light, camera]
        let mut model = [1u8; 6];
        let ((), _) = with_engine_scene(&mut engine, |s| {
            let mut oid = BA_INVALID_ID;
            ok(
                unsafe { ba_scene_find_object(s, c"Hero".as_ptr(), &mut oid) },
                "find Hero",
            );
            let mut lid = BA_INVALID_ID;
            ok(
                unsafe { ba_light_find(s, c"Key".as_ptr(), &mut lid) },
                "find Key",
            );
            let mut loid = BA_INVALID_ID;
            ok(
                unsafe { ba_light_as_object(s, lid, &mut loid) },
                "light_as_object",
            );

            for f in [1, 10] {
                let t = f as f32;
                ok(ba_light_key_energy(s, lid, f, 100.0 * t), "light energy");
                ok(ba_light_key_color(s, lid, f, 1.0, 0.9, 0.8), "light color");
                ok(
                    ba_light_key_temperature(s, lid, f, 3000.0 + 200.0 * t),
                    "light temp",
                );
                ok(ba_scene_pose(s, loid, 3, f, t, -2.0, 4.0), "light loc");
                ok(ba_camera_key_loc(s, f, t, -5.0, 2.0), "cam loc");
                ok(ba_camera_key_target(s, f, 0.0, 0.0, 0.5 * t), "cam target");
                ok(ba_camera_key_lens(s, f, 30.0 + 3.0 * t), "cam lens");
                ok(ba_camera_key_dof(s, f, 2.0 + t, 2.8), "cam dof");
            }

            // Initialize all 6 groups to Linear (ipo 1).
            ok(ba_anim_set_interpolation(s, oid, 0, BA_INTERP_LINEAR), "init obj");
            ok(ba_anim_set_interpolation(s, lid, 5, BA_INTERP_LINEAR), "init light");
            ok(ba_anim_set_interpolation(s, 0, 6, BA_INTERP_LINEAR), "init cam");

            // Apply 12 randomized (channel, mode) transitions.
            for _ in 0..12 {
                let ch = rng.usize_range(0, 6) as u32;
                let mode = rng.usize_range(0, 2) as u32;
                let target = match ch {
                    5 => lid,
                    6 => 0,
                    _ => oid,
                };
                ok(
                    ba_anim_set_interpolation(s, target, ch, mode),
                    "set interp",
                );
                let ipo = mode_to_ipo(mode);
                match ch {
                    0 => {
                        model[0] = ipo;
                        model[1] = ipo;
                        model[2] = ipo;
                        model[3] = ipo;
                    }
                    1 => model[0] = ipo,
                    2 => model[1] = ipo,
                    3 => model[2] = ipo,
                    4 => model[3] = ipo,
                    5 => model[4] = ipo,
                    6 => model[5] = ipo,
                    _ => unreachable!(),
                }
            }

            // Out-of-range channel/mode and invalid IDs must fail closed.
            assert_eq!(
                ba_anim_set_interpolation(s, oid, 7, BA_INTERP_LINEAR),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_anim_set_interpolation(s, oid, 1, 3),
                BaStatus::InvalidArgument
            );
            assert_eq!(
                ba_anim_set_interpolation(s, 99999, 5, BA_INTERP_STEP),
                BaStatus::InvalidArgument
            );
        });

        assert_path_ipo(&engine, obj, "location", model[0]);
        assert_path_ipo(&engine, obj, "rotation_euler", model[1]);
        assert_path_ipo(&engine, obj, "scale", model[2]);
        assert_path_ipo(&engine, key, "key_blocks[\"Smile\"].value", model[3]);
        for p in ["energy", "color", "temperature"] {
            assert_path_ipo(&engine, light_data, p, model[4]);
        }
        assert_path_ipo(&engine, light_obj, "location", model[4]);
        for p in ["location", "rotation_euler"] {
            assert_path_ipo(&engine, cam_obj, p, model[5]);
        }
        for p in ["lens", "dof.focus_distance", "dof.aperture_fstop"] {
            assert_path_ipo(&engine, cam_data, p, model[5]);
        }
    })
    .property_id("P-ENG-1")
    .seed(0x0521_0001)
    .runs(16)
    .check();
}

#[tear_pbt::test]
fn p_eng_2_field_edits_cow_consecutive_and_stale_rejection() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);
        let mut engine = NativeEngine::new().unwrap();
        let mesh = engine.create(Kind::Mesh, "M").unwrap();
        engine.mesh_replace(mesh, &cube_mesh()).unwrap();
        let obj = engine.create_object("Obj", Some(mesh)).unwrap();
        let disp = engine.create_modifier(obj, "DISPLACE", "Disp").unwrap();
        engine.flush_deferred().unwrap();

        // Capture a stale batch before the first COW edit.
        let mut stale = engine.field_edits();
        let angle_field = engine.value(obj).unwrap().field("rotAngle").unwrap();
        stale.float(angle_field, 1.25).unwrap();

        // Dropping an uncommitted batch leaves bytes untouched.
        let before_drop = sha256(engine.exact_save());
        {
            let mut dropped = engine.field_edits();
            let f = engine.value(obj).unwrap().field("rotAngle").unwrap();
            dropped.float(f, 9.0).unwrap();
        }
        prop_assert_eq!(sha256(engine.exact_save()), before_drop);

        // Consecutive COW edits on both ID (Object) and DATA (DisplaceModifierData) blocks.
        let mut exp_axis = [0.0_f32; 3];
        for step in 0..8 {
            let exp_angle = rng.f32_range(-3.0, 3.0);
            let ax_i = step % 3;
            exp_axis[ax_i] = rng.f32_range(-1.0, 1.0);
            let exp_strength = rng.f32_range(-2.0, 2.0);

            let mut edits = engine.field_edits();
            let ov = engine.value(obj).unwrap();
            edits.float(ov.field("rotAngle").unwrap(), exp_angle).unwrap();
            edits
                .float(ov.field("rotAxis").unwrap().at(ax_i).unwrap(), exp_axis[ax_i])
                .unwrap();
            let dv = engine.value(disp).unwrap();
            edits
                .float(dv.field("strength").unwrap(), exp_strength)
                .unwrap();
            engine.apply_fields(edits).unwrap();

            let ov = engine.value(obj).unwrap();
            prop_assert_eq!(ov.float("rotAngle"), exp_angle);
            let ax_bytes: [u8; 4] = ov
                .field("rotAxis")
                .unwrap()
                .at(ax_i)
                .unwrap()
                .bytes()
                .try_into()
                .unwrap();
            prop_assert_eq!(ov.header().endian.f32(ax_bytes), exp_axis[ax_i]);
            prop_assert_eq!(engine.value(disp).unwrap().float("strength"), exp_strength);
        }

        // Stale batch from before the COW overrides must be rejected without mutating bytes.
        let before_stale = sha256(engine.exact_save());
        prop_assert!(engine.apply_fields(stale).is_err());
        prop_assert_eq!(sha256(engine.exact_save()), before_stale);

        // Non-finite float and disallowed field must be rejected.
        let mut bad = engine.field_edits();
        let ov = engine.value(obj).unwrap();
        prop_assert!(bad.float(ov.field("rotAngle").unwrap(), f32::NAN).is_err());
        prop_assert!(bad.float(ov.field("rotAngle").unwrap(), f32::INFINITY).is_err());
        prop_assert!(bad.int(ov.field("type").unwrap(), 0).is_err());
        prop_assert_eq!(sha256(engine.exact_save()), before_stale);
    })
    .property_id("P-ENG-2")
    .seed(0x0521_0002)
    .runs(20)
    .check();
}

#[cfg(unix)]
fn compile_c_plugin(cache_dir: &Path, tag: u8, c_source: &str) -> std::path::PathBuf {
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("crates/ba-ffi/include");
    let src_path = cache_dir.parent().unwrap().join(format!("plugin_{tag:02x}.c"));
    fs::write(&src_path, c_source).unwrap();
    let so_name = format!(
        "{}.{}",
        format!("{tag:02x}").repeat(32),
        std::env::consts::DLL_EXTENSION
    );
    let so_path = cache_dir.join(so_name);
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let out = Command::new(&cc)
        .args(["-shared", "-fPIC", "-O0", "-I"])
        .arg(&include_dir)
        .arg(&src_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .expect("invoke C compiler for program.run plugin");
    assert!(
        out.status.success(),
        "failed to compile test plugin: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    so_path
}

#[cfg(unix)]
#[test]
fn p_eng_3_program_run_atomic_rollback_sha256_identical() {
    let tmp = tempfile::tempdir().unwrap();
    let runtime = tmp.path().join("rt");
    let cache = runtime.join(BLOOD_CACHE_SUBDIR);
    fs::create_dir_all(&cache).unwrap();

    // 1. Plugin that mutates the scene via BaHostApi::scene_add_mesh and returns BA_OK (0).
    let ok_so = compile_c_plugin(
        &cache,
        0x01,
        r#"
        #include "baku.h"
        int32_t ba_blood_entry(const BaHostApi *api, BaScene scene) {
            const float xyz[9] = {0.f,0.f,0.f, 1.f,0.f,0.f, 0.f,1.f,0.f};
            const uint32_t idx[3] = {0, 1, 2};
            uint32_t id = 0;
            return (int32_t)api->scene_add_mesh(scene, "CommittedTri", xyz, 3, idx, 1, &id);
        }
        "#,
    );

    // 2. Plugins that mutate the scene and then return every non-zero BaStatus (1..=6).
    let mut fail_sos = Vec::new();
    for code in 1..=6u8 {
        let src = format!(
            r#"
            #include "baku.h"
            int32_t ba_blood_entry(const BaHostApi *api, BaScene scene) {{
                const float xyz[9] = {{0.f,0.f,0.f, 2.f,0.f,0.f, 0.f,2.f,0.f}};
                const uint32_t idx[3] = {{0, 1, 2}};
                uint32_t id = 0;
                (void)api->scene_add_mesh(scene, "RolledBack_{code}", xyz, 3, idx, 1, &id);
                return {code};
            }}
            "#
        );
        fail_sos.push((code, compile_c_plugin(&cache, 0x10 + code, &src)));
    }

    // 3. Plugin that mutates the scene, returns BA_OK, but signals a Blood runtime trap.
    let trap_so = compile_c_plugin(
        &cache,
        0x20,
        r#"
        #include "baku.h"
        static int32_t g_trap = 0;
        int32_t blood_cdylib_last_trap(void) { return g_trap; }
        int32_t blood_cdylib_last_trap_code(void) { return 42; }
        const char *blood_cdylib_last_trap_msg(void) { return "synthetic trap"; }
        int32_t ba_blood_entry(const BaHostApi *api, BaScene scene) {
            const float xyz[9] = {0.f,0.f,0.f, 3.f,0.f,0.f, 0.f,3.f,0.f};
            const uint32_t idx[3] = {0, 1, 2};
            uint32_t id = 0;
            (void)api->scene_add_mesh(scene, "TrappedTri", xyz, 3, idx, 1, &id);
            g_trap = 1;
            return 0;
        }
        "#,
    );

    // 4. Shared library missing `ba_blood_entry`.
    let nosym_so = compile_c_plugin(&cache, 0x30, "int unrelated_symbol(void) { return 7; }\n");

    let mut engine = NativeEngine::new().unwrap();
    let mut state = SessionState::new("pbt-rollback");
    let mut config = BaConfig::default();
    let specs = SpecRegistry::load_all();
    let names = HandlerRegistry::new().names();

    let invoke = |engine: &mut NativeEngine,
                  state: &mut SessionState,
                  config: &mut BaConfig,
                  so: &Path| {
        let mut ctx = CommandContext {
            engine,
            state,
            config,
            registry: &specs,
            registered_commands: &names,
        };
        blood::handle_with_runtime(
            &mut ctx,
            &json!({ "plugin": so.to_str().unwrap() }),
            Some(&runtime),
        )
    };

    // Commit baseline mutation first.
    let initial_hash = sha256(engine.exact_save());
    invoke(&mut engine, &mut state, &mut config, &ok_so).expect("ok plugin commits");
    assert!(engine.find(Kind::Object, "CommittedTri").is_ok());
    let committed_bytes = engine.exact_save().to_vec();
    let committed_hash = sha256(&committed_bytes);
    assert_ne!(committed_hash, initial_hash);
    state.dirty = false;

    // Every failing status 1..=6 must roll back SHA-256 byte-identically.
    for (code, so) in &fail_sos {
        let err = invoke(&mut engine, &mut state, &mut config, so)
            .expect_err(&format!("status {code} must fail"));
        let _ = err;
        assert_eq!(
            sha256(engine.exact_save()),
            committed_hash,
            "status {code} broke SHA-256 atomic rollback"
        );
        assert_eq!(engine.exact_save(), committed_bytes.as_slice());
        assert!(engine.find(Kind::Object, &format!("RolledBack_{code}")).is_err());
        assert!(!state.dirty, "status {code} must restore dirty flag");
    }

    // Trap plugin must roll back SHA-256 byte-identically.
    assert!(invoke(&mut engine, &mut state, &mut config, &trap_so).is_err());
    assert_eq!(sha256(engine.exact_save()), committed_hash);
    assert!(engine.find(Kind::Object, "TrappedTri").is_err());
    assert!(!state.dirty);

    // Missing symbol plugin must roll back SHA-256 byte-identically.
    assert!(invoke(&mut engine, &mut state, &mut config, &nosym_so).is_err());
    assert_eq!(sha256(engine.exact_save()), committed_hash);
    assert!(!state.dirty);
}

fn check_manifold(g: &Geometry) -> (bool, f64) {
    if g.positions.is_empty()
        || g.indices.is_empty()
        || g.positions.iter().flatten().any(|v| !v.is_finite())
    {
        return (false, 0.0);
    }
    let mut edges: HashMap<(u32, u32), usize> = HashMap::with_capacity(g.indices.len() * 3);
    let mut six_vol = 0.0_f64;
    for &[a, b, c] in &g.indices {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= g.positions.len() || ib >= g.positions.len() || ic >= g.positions.len() {
            return (false, 0.0);
        }
        let pa = DVec3::from(g.positions[ia].map(f64::from));
        let pb = DVec3::from(g.positions[ib].map(f64::from));
        let pc = DVec3::from(g.positions[ic].map(f64::from));
        if a == b || b == c || c == a || (pb - pa).cross(pc - pa).length_squared() <= 1e-30 {
            return (false, 0.0);
        }
        six_vol += pa.dot(pb.cross(pc));
        *edges.entry((a, b)).or_insert(0) += 1;
        *edges.entry((b, c)).or_insert(0) += 1;
        *edges.entry((c, a)).or_insert(0) += 1;
    }
    let ok = edges
        .iter()
        .all(|(&(u, v), &n)| n == 1 && edges.get(&(v, u)) == Some(&1));
    (ok, six_vol / 6.0)
}

fn assert_bit_identical(a: &Geometry, b: &Geometry, label: &str) {
    assert_eq!(a.indices, b.indices, "{label}: non-deterministic indices");
    assert_eq!(
        a.positions.len(),
        b.positions.len(),
        "{label}: non-deterministic vertex count"
    );
    for (i, (pa, pb)) in a.positions.iter().zip(&b.positions).enumerate() {
        assert_eq!(
            pa.map(f32::to_bits),
            pb.map(f32::to_bits),
            "{label}: non-deterministic vertex {i}"
        );
    }
}

#[tear_pbt::test]
fn p_eng_4_ba_shape_model_manifold_bounds_and_determinism() {
    property(r#gen::u64_range(1..=10_000), |_cx, seed| {
        let mut rng = Rng::new(seed);

        // 1. lathe (closed hollow ring profile)
        let r0 = rng.f32_range(0.1, 0.5);
        let r1 = r0 + rng.f32_range(0.05, 0.25);
        let h = rng.f32_range(0.1, 0.8);
        let segs = rng.usize_range(8, 24);
        let prof = [[r0, 0.0], [r1, 0.0], [r1, h], [r0, h]];
        let l1 = model::lathe(&prof, segs, true).unwrap();
        let l2 = model::lathe(&prof, segs, true).unwrap();
        assert_bit_identical(&l1, &l2, "lathe");
        let (lm, lv) = check_manifold(&l1);
        prop_assert!(lm && lv > 0.0, "lathe not manifold: {lm} vol={lv}");
        let (llo, lhi) = bounds(&l1);
        prop_assert!(llo.z >= -1e-5 && lhi.z <= h + 1e-5);
        prop_assert!(lhi.x <= r1 + 1e-5 && llo.x >= -r1 - 1e-5);

        // 2. sweep (square profile along 3-point path)
        let hw = rng.f32_range(0.03, 0.12);
        let sprof = [[-hw, -hw], [hw, -hw], [hw, hw], [-hw, hw]];
        let spath = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.2, 0.0, 1.0]];
        let sw1 = model::sweep(&sprof, &spath).unwrap();
        let sw2 = model::sweep(&sprof, &spath).unwrap();
        assert_bit_identical(&sw1, &sw2, "sweep");
        let (swm, swv) = check_manifold(&sw1);
        prop_assert!(swm && swv > 0.0, "sweep not manifold: {swm} vol={swv}");

        // 3. bevel on box: stays inside box bounds, strictly reduces volume, manifold, deterministic.
        let (bx, by, bz) = (
            rng.f32_range(0.4, 1.5),
            rng.f32_range(0.4, 1.5),
            rng.f32_range(0.4, 1.5),
        );
        let box_a = solids::build("box", &[json!(bx), json!(by), json!(bz)], &json!({})).unwrap();
        let bw = bx.min(by).min(bz) * rng.f32_range(0.05, 0.25);
        let bsegs = rng.usize_range(1, 4);
        let bv1 = model::bevel(&box_a, bw, bsegs).unwrap();
        let bv2 = model::bevel(&box_a, bw, bsegs).unwrap();
        assert_bit_identical(&bv1, &bv2, "bevel");
        let (bvm, bvv) = check_manifold(&bv1);
        let (_, av) = check_manifold(&box_a);
        prop_assert!(bvm && bvv > 0.0 && bvv < av, "bevel vol={bvv} orig={av}");
        let (alo, ahi) = bounds(&box_a);
        let (blo, bhi) = bounds(&bv1);
        for k in 0..3 {
            prop_assert!(blo[k] >= alo[k] - 1e-4 && bhi[k] <= ahi[k] + 1e-4);
        }

        // 4. mirror about X plane: disjoint copy doubles volume and reflects bounds symmetrically.
        let about = rng.f32_range(-0.5, 0.5);
        let shifted = placement::apply(
            &box_a,
            "move",
            &[json!(about + bx + 0.2), json!(0.0), json!(0.0)],
            None,
            &json!({}),
        )
        .unwrap();
        let mr1 = model::mirror(&shifted, "x", about).unwrap();
        let mr2 = model::mirror(&shifted, "x", about).unwrap();
        assert_bit_identical(&mr1, &mr2, "mirror");
        let (mrm, mrv) = check_manifold(&mr1);
        prop_assert!(mrm && (mrv - 2.0 * av).abs() < 1e-4 * av.max(1.0));
        let (mlo, mhi) = bounds(&mr1);
        prop_assert!(((mlo.x + mhi.x) * 0.5 - about).abs() < 1e-4);

        // 5. boolean union / difference / intersect: inclusion-exclusion volume identity!
        let offset_x = bx * 0.4;
        let box_b = placement::apply(
            &box_a,
            "move",
            &[json!(offset_x), json!(0.0), json!(0.0)],
            None,
            &json!({}),
        )
        .unwrap();
        let u1 = model::boolean(&box_a, &box_b, "union").unwrap();
        let u2 = model::boolean(&box_a, &box_b, "union").unwrap();
        assert_bit_identical(&u1, &u2, "boolean union");
        let d = model::boolean(&box_a, &box_b, "difference").unwrap();
        let inter = model::boolean(&box_a, &box_b, "intersect").unwrap();
        let (um, uv) = check_manifold(&u1);
        let (dm, dv) = check_manifold(&d);
        let (im, iv) = check_manifold(&inter);
        prop_assert!(um && dm && im, "boolean manifold: u={um} d={dm} i={im}");
        // |A U B| == |A| + |B| - |A n B| and |A \ B| == |A| - |A n B|
        prop_assert!((uv - (2.0 * av - iv)).abs() < 1e-3 * av.max(1.0));
        prop_assert!((dv - (av - iv)).abs() < 1e-3 * av.max(1.0));

        // 6. subsurf: stays within original convex box bounds, manifold, deterministic.
        let ss1 = model::subsurf(&box_a, 1).unwrap();
        let ss2 = model::subsurf(&box_a, 1).unwrap();
        assert_bit_identical(&ss1, &ss2, "subsurf");
        let (ssm, ssv) = check_manifold(&ss1);
        prop_assert!(ssm && ssv > 0.0 && ss1.indices.len() > box_a.indices.len());
        let (slo, shi) = bounds(&ss1);
        for k in 0..3 {
            prop_assert!(slo[k] >= alo[k] - 1e-4 && shi[k] <= ahi[k] + 1e-4);
        }

        // 7. displace: zero strength is identity; nonzero is deterministic & bounded by |strength|.
        let d0 = model::displace(ss1.clone(), 0.0, 1.0, 2).unwrap();
        assert_bit_identical(&d0, &ss1, "displace zero");
        let strength = rng.f32_range(-0.2, 0.2);
        let dp1 = model::displace(ss1.clone(), strength, 1.5, 2).unwrap();
        let dp2 = model::displace(ss1.clone(), strength, 1.5, 2).unwrap();
        assert_bit_identical(&dp1, &dp2, "displace");
        for (p0, p1) in ss1.positions.iter().zip(&dp1.positions) {
            prop_assert!((p1[0] - p0[0]).abs() < 1e-6);
            prop_assert!((p1[1] - p0[1]).abs() < 1e-6);
            prop_assert!((p1[2] - p0[2]).abs() <= strength.abs() + 1e-5);
        }

        // 8. clearance: symmetric and matches exact AABB gap.
        let gap = rng.f32_range(-0.1, 0.5);
        let box_c = placement::apply(
            &box_a,
            "move",
            &[json!(bx + gap), json!(0.0), json!(0.0)],
            None,
            &json!({}),
        )
        .unwrap();
        let c_ab = model::clearance(&box_a, &box_c);
        let c_ba = model::clearance(&box_c, &box_a);
        prop_assert!((c_ab - c_ba).abs() < 1e-6, "clearance asymmetry");
        prop_assert!((c_ab - gap).abs() < 1e-4, "expected gap {gap}, got {c_ab}");
    })
    .property_id("P-ENG-4")
    .seed(0x0522_0004)
    .runs(24)
    .check();

    // Invalid inputs must fail closed.
    let unit = solids::build("box", &[json!(1.0)], &json!({})).unwrap();
    assert!(model::lathe(&[[0.5, 0.0], [0.5, 1.0]], 2, false).is_err());
    assert!(model::bevel(&unit, 0.0, 1).is_err());
    assert!(model::bevel(&unit, f32::NAN, 1).is_err());
    assert!(model::bevel(&unit, 0.1, 0).is_err());
    assert!(model::boolean(&unit, &unit, "xor").is_err());
    assert!(model::displace(unit.clone(), f32::INFINITY, 1.0, 1).is_err());
    assert!(model::displace(unit, 0.1, 0.0, 1).is_err());
}
