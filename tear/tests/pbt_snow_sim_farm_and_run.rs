//! Randomized property-based tests for shipped invariants from PRs #545, #548,
//! #549, #553, and #555 (`P-SFR-1` through `P-SFR-15`).
//!
//! Covers:
//! - PR #545: snow sort-batch even parity, mid-frame reversing collider speed,
//!   and Coulomb friction before bond slip-weakening.
//! - PR #548: packed binary `ba-frames` EXR / multi-layer EXR round-trip and
//!   prune, `colorInteropID` + Rec.709/D65 chromaticities, per-camera sequence
//!   digest isolation, and pure-binary `BKU1` `0x0f`/`0x10`/`0x1a` codecs.
//! - PR #549: `BSNOW002` chunk-dedup + zstd (rejecting standalone `BSNOW001`), `BFLUID01`
//!   round-trip and bounded RAM LRU caches, `camera_key_target` non-snapshot
//!   invariant, `ba run` CLI args hash invariance and sibling module
//!   invalidation, typed zero-JSON `ba edit` CLI and unified `ba guide` /
//!   `SKILL.md`, and lazy GPU admission vs `GpuMode::Off` rejection.
//! - PR #553 & #555: `BASIM001` packed binary trailer and CAS swarm-shared
//!   chunk projection, `BASIMSRC` `.blend` persistence across `session.save`,
//!   `checkpoint::save` idle-park and standalone `source::local`, and `CYCLES`
//!   default / `render.sequence --engine CYCLES` override.

use ba_cli::{
    blood_compile::{
        collect_local_modules, parse_script_kv, parse_trailing_script_args,
        prepare_and_hash_artifact, sdk_hash_hex,
    },
    edit::{ParsedEditSummary, parse_edit_for_test, usage_text},
    shape_guide,
};
use ba_commands::{
    CommandContext, HandlerRegistry, NativeEngine, SessionState,
    blend_digest::sequence_camera_digests,
    handlers::{
        blood::BloodSceneState,
        gpu as gpu_handler,
        render::{
            preflight_farm_sequence, test_bin_device_str, test_device_override_probe,
            test_preflight_requested_device,
        },
        test_source_local,
    },
};
use ba_core::dom::{Kind, ResetSpec};
use ba_farm::test_project_sim_bundle;
use ba_ffi::{
    BA_SNOW_SOLID_PLANE, BaSnowConfig, BaSnowCover, BaSnowLook, BaSnowMaterial, BaSnowSolid,
    BaStatus, EngineOverlay, ba_camera_key_loc, ba_camera_key_target, ba_host_api,
    ba_scene_export_bsg1, ba_scene_find_object, ba_scene_frame, ba_scene_free, ba_scene_new,
    ba_scene_save_blend, ba_scene_set_render_engine, ba_scene_snow, ba_snow_material,
    overlay_materialize_calls,
    sim_persist::{
        BFLUID01_MAGIC, PersistedSimSources, PersistedSnowSource, encode_bfluid01_bytes,
        read_persisted_sim_sources, write_persisted_sim_sources,
    },
    snapshot_for_render_calls,
    snow_test_hooks::CoupledSnowCacheProbe,
    test_hooks::{
        BfluidSurface, LocalLiquidCacheProbe, SharedLiquidCacheProbe, decode_bfluid01,
        encode_bfluid01, read_bfluid_frame, write_bfluid_frame,
    },
    with_engine_scene_overlay, with_host_args,
};
use ba_fluid_gpu::{
    collider::{ColliderKeyframe, ColliderShape},
    gpu_context::gpu_available,
    mesher::FluidMesh,
};
use ba_frames::{FrameFormat, Frozen, KeyHasher, Store, binary as fb, path_for};
use ba_imaging::{
    ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrPass, ExrWindow, PngChannels,
    encode_exr_multilayer, encode_exr_single, encode_png_rgba8,
    exr_io::{COLOR_INTEROP_ID_ATTR, LIN_REC709_SCENE, rec709_chromaticities, verify_exr},
};
use ba_protocol::{
    BaConfig, ErrorCode, GpuMode,
    farm::sim_bundle::{Liquid01Sample, Liquid01Track, SimIndex, SnowChunk, SnowSample, SnowTrack},
};
use ba_snow_gpu::{
    AirKind, AirborneSnow, SnowCollider, SnowConfig, SnowError, SnowFrame, SnowMaterial, SnowMesh,
    SnowParticle, SnowSolver, cache, solver::sort_batch_plan,
};
use ba_ui_rpc::binary::{
    Call, Frame, MAGIC as BKU1_MAGIC, RenderedFrame, Request, Response, bridge,
};
use bytemuck::Zeroable;
use exr::meta::{
    MetaData,
    attribute::{AttributeValue, Text},
};
use glam::{Quat, Vec3};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};
use tear_pbt::prelude::*;

/// Serialize tests that mutate process-global GPU renderer state or run wgpu snow solvers.
static GPU_STATE_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn dir_total_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total += dir_total_bytes(&path);
        } else if let Ok(meta) = entry.metadata() {
            total += meta.len();
        }
    }
    total
}

fn factory_engine(engine_name: &str) -> NativeEngine {
    let bytes = ResetSpec {
        width: 256,
        height: 256,
        samples: 2,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
    eng.rna_set_str("scene.render.engine", engine_name).unwrap();
    eng.rna_set_str("scene.render.image_settings.file_format", "PNG")
        .unwrap();
    eng
}

fn make_chunked_snow_frame(
    frame: u32,
    extra_verts: usize,
    static_z: f32,
    dyn_z: f32,
    with_air: bool,
) -> SnowFrame {
    // > 16_384 vertices forces BSNOW002 to split positions/normals/surface into
    // at least two chunks: chunk 0 is static across frames, chunk 1 moves.
    let verts = 16_384 + extra_verts.max(3);
    let mut positions = Vec::with_capacity(verts);
    let mut normals = Vec::with_capacity(verts);
    let mut surface = Vec::with_capacity(verts);
    let mut velocities = Vec::with_capacity(verts);
    let mut stain = Vec::with_capacity(verts);
    let mut glaze = Vec::with_capacity(verts);
    for i in 0..verts {
        let x = (i % 200) as f32 * 0.05;
        let y = (i / 200) as f32 * 0.05;
        let is_dyn = i >= 16_384;
        positions.push([x, y, if is_dyn { dyn_z } else { static_z }]);
        normals.push([0.0, 0.0, 1.0]);
        surface.push(if is_dyn {
            [0.8, 0.4, (0.05 * frame as f32).min(1.0), 1.0]
        } else {
            [0.2, 0.0, 0.05, 1.0]
        });
        velocities.push([0.0, 0.0, if is_dyn { 0.5 } else { 0.0 }]);
        stain.push(if is_dyn {
            [0.6, 0.05, 0.05, 0.7]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        });
        glaze.push(if is_dyn { 0.4 } else { 0.0 });
    }
    let indices = vec![0, 1, 200, 16_384, 16_385, 16_386];
    let air = if with_air {
        vec![
            AirborneSnow {
                position: [frame as f32 * 0.25, 0.0, 2.0 + dyn_z * 0.1],
                radius: 0.02,
                velocity: [0.0, 0.0, -0.5],
                kind: AirKind::Dendrite as u32,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 1e-6,
                age: 0.2,
                id: 1,
                seed: 42 + frame,
            },
            AirborneSnow {
                position: [-0.5, frame as f32 * 0.15, 1.5],
                radius: 0.015,
                velocity: [0.2, 0.0, 0.4],
                kind: AirKind::Powder as u32,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 5e-7,
                age: 0.1,
                id: 2,
                seed: 99 + frame,
            },
        ]
    } else {
        Vec::new()
    };
    SnowFrame {
        frame,
        mesh: SnowMesh {
            positions,
            normals,
            indices,
            surface,
            velocities,
            stain,
            glaze,
        },
        air,
        ..Default::default()
    }
}

fn make_small_snow_frame(frame: u32, tris: usize, z: f32) -> SnowFrame {
    let tris = tris.max(1);
    let verts = tris * 3;
    let mut positions = Vec::with_capacity(verts);
    let mut indices = Vec::with_capacity(verts);
    for t in 0..tris {
        let x = t as f32 * 0.1;
        positions.push([x, 0.0, z]);
        positions.push([x + 0.08, 0.0, z]);
        positions.push([x, 0.08, z]);
        let b = (t * 3) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2]);
    }
    SnowFrame {
        frame,
        mesh: SnowMesh {
            positions,
            normals: vec![[0.0, 0.0, 1.0]; verts],
            indices,
            surface: vec![[0.3, 0.1, 0.05, 1.0]; verts],
            velocities: vec![[0.0, 0.0, 0.1]; verts],
            stain: vec![[0.5, 0.1, 0.1, 0.8]; verts],
            glaze: vec![0.25; verts],
        },
        air: Vec::new(),
        ..Default::default()
    }
}

fn make_fluid_mesh(tris: usize, z: f32) -> FluidMesh {
    let tris = tris.max(1);
    let verts = tris * 3;
    let mut positions = Vec::with_capacity(verts);
    let mut indices = Vec::with_capacity(verts);
    for t in 0..tris {
        let x = t as f32 * 0.1;
        positions.push([x, 0.0, z]);
        positions.push([x + 0.08, 0.0, z]);
        positions.push([x, 0.08, z + 0.01]);
        let b = (t * 3) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2]);
    }
    FluidMesh {
        positions,
        normals: vec![[0.0, 0.0, 1.0]; verts],
        velocities: vec![[0.0, 0.0, 0.2]; verts],
        indices,
        active_cells: tris as u32,
        vertex_overflow: false,
        triangle_overflow: false,
        extract_ms: 0.0,
    }
}

fn check_sort_batch_plan(steps: u32, raw_every: u32) {
    let plan = sort_batch_plan(steps, raw_every);
    assert_eq!(plan.sorts % 2, 0, "P-SFR-1: sorts must be even: {plan:?}");
    assert!(
        plan.every >= 1 && plan.every <= raw_every,
        "P-SFR-1: refined every {} outside 1..={raw_every} (steps={steps})",
        plan.every
    );
    let mut cursor = 0u32;
    let mut particle_side = 0u32;
    let mut layout_side = 0u32;
    let mut last_settled_layout_side = 0u32;
    for &(start, end) in &plan.batches {
        assert_eq!(
            start, cursor,
            "P-SFR-1: gap or overlap at ({steps}, {raw_every}): {plan:?}"
        );
        let len = end - start;
        assert!(
            (1..=plan.every).contains(&len),
            "P-SFR-1: batch len {len} outside 1..={} for ({steps}, {raw_every})",
            plan.every
        );
        // Each batch runs encode_layout (flipping both sides) then grid.settle.
        particle_side ^= 1;
        layout_side ^= 1;
        last_settled_layout_side = layout_side;
        cursor = end;
    }
    assert_eq!(
        cursor, steps,
        "P-SFR-1: incomplete coverage for ({steps}, {raw_every})"
    );
    if plan.sorts <= steps {
        assert_eq!(
            plan.batches.len() as u32,
            plan.sorts,
            "P-SFR-1: expected exact even sort count for ({steps}, {raw_every})"
        );
        assert_eq!(plan.batches.len() % 2, 0);
        assert!(!plan.trailing_layout_flip);
        assert_eq!(particle_side, 0);
        assert_eq!(layout_side, 0);
    } else {
        assert_eq!(steps % 2, 1, "P-SFR-1: sorts > steps only for odd steps");
        assert_eq!(plan.every, 1);
        assert_eq!(plan.batches.len() as u32, steps);
        assert!(plan.trailing_layout_flip);
        // Trailing encode_layout realigns active particles with sleeping ones,
        // then `self.layout_side ^= 1` keeps the live grid on the settled side.
        particle_side ^= 1;
        layout_side ^= 1;
        layout_side ^= 1;
        assert_eq!(particle_side, 0);
        assert_eq!(layout_side, last_settled_layout_side);
    }
}

/// P-SFR-1: Sort-batch even-parity invariant (PR #545).
#[tear_pbt::test(profile = "pr")]
fn pbt_snow_sort_batch_even_parity() {
    let cases = r#gen::tuple((r#gen::u32_range(1..=160), r#gen::u32_range(1..=32)));
    property(cases, |_, (steps, every)| {
        check_sort_batch_plan(steps, every);
    })
    .seed(0x5450_0001)
    .runs(256)
    .property_id("P-SFR-1")
    .title("snow sort-batch partition preserves even parity and live layout_side")
    .check();

    // Exhaustive sweep of the full 1..=160 x 1..=32 domain (5,120 pairs, <1 ms),
    // including the PR #545 regression (steps = 53, every = 5 -> sorts = 12).
    for steps in 1..=160 {
        for every in 1..=32 {
            check_sort_batch_plan(steps, every);
        }
    }
}

/// P-SFR-2: Mid-frame reversing collider speed (PR #545).
#[tear_pbt::test(profile = "pr")]
fn pbt_snow_mid_frame_reversing_collider_speed() {
    let cases = r#gen::tuple((
        r#gen::u32_range(12..=120),
        r#gen::u32_range(2..=200),
        r#gen::i32_range(-10..=10),
        r#gen::i32_range(-10..=10),
        r#gen::i32_range(-10..=10),
        r#gen::u32_range(1..=6),
        r#gen::u32_range(5..=90),
    ));
    property(cases, |_, (fps_u, amp_cm, dx, dy, dz, peak, angle_deg)| {
        let fps = fps_u as f32;
        let amp = amp_cm as f32 * 0.01;
        let raw_dir = Vec3::new(dx as f32, dy as f32, dz as f32);
        let dir = if raw_dir.length_squared() < 1e-6 {
            Vec3::X
        } else {
            raw_dir.normalize()
        };
        let disp = (dir * amp).to_array();
        let peak_i = peak as i32;
        let shaker = SnowCollider::new(
            "shaker",
            ColliderShape::Sphere {
                center: [0.0; 3],
                radius: 0.1,
            },
        )
        .keys(vec![
            ColliderKeyframe {
                frame: peak_i - 1,
                translation: [0.0; 3],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: peak_i,
                translation: disp,
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: peak_i + 1,
                translation: [0.0; 3],
                rotation: Quat::IDENTITY.to_array(),
            },
        ]);
        let cfg = SnowConfig {
            fps,
            min: [-5.0; 3],
            max: [5.0; 3],
            colliders: vec![shaker],
            ..Default::default()
        };
        let mean_speed = amp * fps;
        let reported = cfg.collider_speed(peak);
        prop_assert!(
            reported.is_finite() && reported > 0.0,
            "P-SFR-2: {reported}"
        );
        prop_assert!(
            reported >= mean_speed * 0.99,
            "P-SFR-2: reversing shake missed mid-frame peak: got {reported}, mean {mean_speed}"
        );

        // Pure rotational reversal around `dir` must also report strictly positive speed.
        let rot = Quat::from_axis_angle(dir, (angle_deg as f32).to_radians()).to_array();
        let spinner = SnowCollider::new(
            "spinner",
            ColliderShape::Sphere {
                center: [0.0; 3],
                radius: 0.25,
            },
        )
        .keys(vec![
            ColliderKeyframe {
                frame: peak_i - 1,
                translation: [0.0; 3],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: peak_i,
                translation: [0.0; 3],
                rotation: rot,
            },
            ColliderKeyframe {
                frame: peak_i + 1,
                translation: [0.0; 3],
                rotation: Quat::IDENTITY.to_array(),
            },
        ]);
        let mut disabled = spinner.clone();
        disabled.solid.enabled = false;
        let rot_cfg = SnowConfig {
            fps,
            min: [-5.0; 3],
            max: [5.0; 3],
            colliders: vec![spinner],
            ..Default::default()
        };
        prop_assert!(rot_cfg.collider_speed(peak) > 0.0);
        let off_cfg = SnowConfig {
            fps,
            colliders: vec![disabled],
            ..Default::default()
        };
        prop_assert_eq!(off_cfg.collider_speed(peak), 0.0);
    })
    .seed(0x5450_0002)
    .property_id("P-SFR-2")
    .title("SnowConfig::collider_speed captures mid-frame peak on reversing shakes")
    .check();
}

fn grid_wgsl_contact(
    away: f32,
    speed: f32,
    mu: f32,
    bond: f32,
    unit_y: f32,
) -> (f32, f32, f32, f32) {
    let coulomb = mu * (-away).max(0.0);
    let shear = (speed - coulomb).max(0.0);
    let loose = (shear.hypot(away.max(0.0)) - bond).max(0.0);
    let hold = bond * (-loose * unit_y * 4.0).exp();
    let pull = away.clamp(0.0, hold);
    let grip = coulomb + (hold * hold - pull * pull).max(0.0).sqrt();
    let next_speed = speed * (1.0 - grip / speed.max(1e-12)).max(0.0);
    (coulomb, loose, hold, next_speed)
}

/// P-SFR-3: Coulomb friction before bond slip-weakening (PR #545).
#[tear_pbt::test(profile = "pr")]
fn pbt_snow_coulomb_friction_before_bond_weakening() {
    // Verify the shipped WGSL shader computes Coulomb friction before loading the bond.
    let wgsl = fs::read_to_string(repo_root().join("crates/ba-snow-gpu/shaders/grid.wgsl"))
        .expect("read grid.wgsl");
    let i_coulomb = wgsl
        .find("let coulomb = pose.linear.w * max(-away, 0.0);")
        .expect("P-SFR-3: grid.wgsl missing coulomb term");
    let i_shear = wgsl
        .find("let shear = max(speed - coulomb, 0.0);")
        .expect("P-SFR-3: grid.wgsl missing shear-after-coulomb term");
    let i_loose = wgsl
        .find("let loose = max(length(vec2(shear, max(away, 0.0))) - bond, 0.0);")
        .expect("P-SFR-3: grid.wgsl missing loose-from-shear term");
    assert!(i_coulomb < i_shear && i_shear < i_loose);

    // Randomized contact-law property matching grid.wgsl::settle.
    let cases = r#gen::tuple((
        r#gen::u32_range(1..=500),
        r#gen::u32_range(1..=200),
        r#gen::u32_range(1..=200),
        r#gen::u32_range(1..=100),
        r#gen::u32_range(0..=100),
    ));
    property(cases, |_, (comp_m, mu_c, bond_m, uy_d, frac_pct)| {
        let away = -(comp_m as f32) * 0.001;
        let mu = mu_c as f32 * 0.01;
        let bond = bond_m as f32 * 0.001;
        let unit_y = uy_d as f32 * 0.5;
        let coulomb = mu * (-away);

        // Strictly sub-Coulomb shear: zero bond weakening and zero slip.
        let sub_speed = coulomb * (frac_pct as f32 * 0.01);
        let (_, loose, hold, next_speed) = grid_wgsl_contact(away, sub_speed, mu, bond, unit_y);
        prop_assert_eq!(loose, 0.0);
        prop_assert_eq!(hold, bond);
        prop_assert_eq!(next_speed, 0.0);

        // Shear in (coulomb, coulomb + bond]: still zero bond decay and zero slip.
        let mid_speed = coulomb + bond * (frac_pct as f32 * 0.0099);
        let (_, loose_m, hold_m, next_m) = grid_wgsl_contact(away, mid_speed, mu, bond, unit_y);
        prop_assert_eq!(loose_m, 0.0);
        prop_assert_eq!(hold_m, bond);
        prop_assert!(next_m <= 1e-6, "P-SFR-3: unexpected slip {next_m}");

        // Shear strictly above coulomb + bond: slip-weakening engages.
        let over_speed = coulomb + bond + 0.05;
        let (_, loose_o, hold_o, next_o) = grid_wgsl_contact(away, over_speed, mu, bond, unit_y);
        prop_assert!(loose_o > 0.0);
        prop_assert!(hold_o < bond);
        prop_assert!(next_o > 0.0);
    })
    .seed(0x5450_0003)
    .runs(200)
    .property_id("P-SFR-3")
    .title("compressed static-friction nodes do not decay adhesion under sub-Coulomb shear")
    .check();

    // Real GPU behavioral check through SnowSolver (grid.wgsl::settle on hardware).
    let _guard = GPU_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        return;
    }
    let run_slab = |mu: f32, adhesion: f32, gx: f32, gz: f32| -> f32 {
        let ground = SnowCollider::new(
            "ground",
            ColliderShape::Plane {
                normal: [0.0, 0.0, 1.0],
                offset: 0.0,
            },
        )
        .grip(mu, adhesion);
        let mut solver = SnowSolver::new(SnowConfig {
            cell: 0.04,
            fps: 60.0,
            min: [-0.4, -0.4, -0.2],
            max: [0.8, 0.4, 0.4],
            gravity: [gx, 0.0, gz],
            materials: vec![SnowMaterial::packed()],
            colliders: vec![ground],
            substeps: 8,
            ..Default::default()
        })
        .unwrap();
        let mut pts = Vec::new();
        let spacing = 0.02f32;
        for iz in 0..3 {
            for iy in 0..4 {
                for ix in 0..4 {
                    pts.push(SnowParticle {
                        position: [
                            -0.04 + (ix as f32 + 0.5) * spacing,
                            -0.04 + (iy as f32 + 0.5) * spacing,
                            (iz as f32 + 0.5) * spacing,
                        ],
                        fill: 1.0,
                        material: 0,
                        overburden: (3 - iz) as f32 * spacing,
                        ..Zeroable::zeroed()
                    });
                }
            }
        }
        let x0 = pts.iter().map(|p| p.position[0]).sum::<f32>() / pts.len() as f32;
        solver.add(&pts, false).unwrap();
        for _ in 0..6 {
            solver.step_frame().unwrap();
        }
        let out = solver.read_particles().unwrap();
        let x1 = out.iter().map(|p| p.position[0]).sum::<f32>() / out.len() as f32;
        x1 - x0
    };
    // Sub-Coulomb shear (gx = 3.0 < mu * |gz| = 0.8 * 10 = 8.0) with modest adhesion holds.
    let sub_dx = run_slab(0.8, 50.0, 3.0, -10.0);
    // Super-Coulomb shear (gx = 12.0 >> mu * |gz| = 0.1 * 10 = 1.0) with zero adhesion slides.
    let super_dx = run_slab(0.1, 0.0, 12.0, -10.0);
    assert!(
        sub_dx.abs() < 0.01,
        "P-SFR-3: compressed sub-Coulomb slab slipped: dx={sub_dx}"
    );
    assert!(
        super_dx > 0.02 && super_dx > sub_dx.abs() * 5.0,
        "P-SFR-3: expected super-Coulomb slab to slide: super_dx={super_dx}, sub_dx={sub_dx}"
    );
}

fn encode_test_exr_single(w: u32, h: u32, depth: ExrDepth, seed: f32) -> Vec<u8> {
    let px: Vec<[f32; 4]> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                [
                    (x as f32 / w as f32) * 1.5 + seed,
                    y as f32 / h as f32,
                    0.25,
                    1.0,
                ]
            })
        })
        .collect();
    encode_exr_single(
        &px,
        ExrOptions {
            depth,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(w, h),
        },
    )
    .unwrap()
}

fn encode_test_exr_multilayer(w: u32, h: u32, depth: ExrDepth, seed: f32) -> Vec<u8> {
    let n = (w * h) as usize;
    let r: Vec<f32> = (0..n).map(|i| (i as f32 / n as f32) + seed).collect();
    let passes = vec![
        ExrPass {
            name: "ViewLayer.Combined",
            channels: vec![
                ("R", r),
                ("G", vec![0.4; n]),
                ("B", vec![0.2; n]),
                ("A", vec![1.0; n]),
            ],
        },
        ExrPass {
            name: "ViewLayer.Emit",
            channels: vec![
                ("R", vec![0.8; n]),
                ("G", vec![0.2; n]),
                ("B", vec![0.1; n]),
            ],
        },
        ExrPass {
            name: "ViewLayer.Depth",
            channels: vec![("Z", vec![3.5; n])],
        },
        ExrPass {
            name: "ViewLayer.Normal",
            channels: vec![
                ("R", vec![0.0; n]),
                ("G", vec![0.0; n]),
                ("B", vec![1.0; n]),
            ],
        },
    ];
    encode_exr_multilayer(&passes, depth, ExrCodec::Zip, ExrWindow::full(w, h)).unwrap()
}

fn encode_test_png(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[
                (x as u8).wrapping_mul(17).wrapping_add(seed),
                (y as u8).wrapping_mul(23),
                80,
                255,
            ]);
        }
    }
    encode_png_rgba8(w, h, &rgba, PngChannels::Rgba).unwrap()
}

/// P-SFR-4: Packed binary `ba-frames` EXR / multi-layer EXR round-trip, `colorInteropID` & prune (PR #548).
#[tear_pbt::test(profile = "pr")]
fn pbt_frames_exr_multilayer_binary_roundtrip_and_prune() {
    const PASS_POOL: [&str; 5] = ["Combined", "Depth", "Normal", "Emit", "DiffCol"];
    let cases = r#gen::tuple((
        r#gen::u32_range(2..=20),
        r#gen::u32_range(2..=20),
        r#gen::vec(r#gen::i32_range(-4..=40), 1..=4),
        r#gen::vec(r#gen::u8_range(0..=4), 0..=8),
        r#gen::u8_range(0..=2),
        r#gen::bool(),
        r#gen::u8_range(1..=200),
    ));
    property(
        cases,
        |_, (w, h, raw_frames, pass_idx, fmt_tag, use_float, seed)| {
            let mut frames: Vec<i32> = raw_frames
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            frames.sort_unstable();
            let format = match fmt_tag {
                0 => FrameFormat::Png,
                1 => FrameFormat::OpenExr,
                _ => FrameFormat::OpenExrMultilayer,
            };
            let depth = if use_float {
                ExrDepth::Float
            } else {
                ExrDepth::Half
            };
            let unordered_passes: Vec<String> = pass_idx
                .iter()
                .map(|&i| PASS_POOL[usize::from(i)].to_owned())
                .collect();
            let mut dedup_passes = unordered_passes.clone();
            dedup_passes.sort();
            dedup_passes.dedup();

            let mut sh = KeyHasher::new("scene:pbt");
            sh.u8(seed).u32(w).u32(h);
            let scene_hex = sh.finish_hex();
            let mut rh = KeyHasher::new("renderer:pbt");
            rh.str("cycles-cpu");
            let rend_hex = rh.finish_hex();

            let proof = Frozen::from_digests([w, h], scene_hex.clone(), rend_hex.clone())
                .with_format(format)
                .with_camera(Some("Cam_A".into()))
                .with_passes(unordered_passes);
            let proof_canon = Frozen::from_digests([w, h], scene_hex, rend_hex)
                .with_format(format)
                .with_camera(Some("Cam_A".into()))
                .with_passes(dedup_passes);
            prop_assert_eq!(proof.passes_digest(), proof_canon.passes_digest());
            for &f in &frames {
                prop_assert_eq!(
                    proof.frame_key(f).unwrap(),
                    proof_canon.frame_key(f).unwrap()
                );
            }

            let tmp = tempfile::tempdir().unwrap();
            let store_dir = tmp.path().join("store");
            let out_dir = tmp.path().join("out");
            let store = Store::new(&store_dir);

            let (manifest, report) = store
                .resolve(&proof, &frames, 1, 16, Some(&out_dir), |run, stage| {
                    for &f in run {
                        let s = (f + 10) as f32 * 0.05 + f32::from(seed) * 0.001;
                        let bytes = match format {
                            FrameFormat::Png => encode_test_png(w, h, seed.wrapping_add(f as u8)),
                            FrameFormat::OpenExr => encode_test_exr_single(w, h, depth, s),
                            FrameFormat::OpenExrMultilayer => {
                                encode_test_exr_multilayer(w, h, depth, s)
                            }
                        };
                        fs::write(path_for(stage, f, format), bytes)?;
                    }
                    Ok(())
                })
                .unwrap();
            prop_assert_eq!(report.rendered, frames.len());
            prop_assert_eq!(report.hit_verified, 0);

            // Packed binary BAFR0001 / BAFM0001 / BAFP0001 round-trip for every format.
            for r in &manifest.frames {
                let enc = fb::encode_receipt(r).unwrap();
                prop_assert!(enc.starts_with(&fb::RECEIPT_MAGIC));
                prop_assert_eq!(fb::decode_receipt(&enc).unwrap(), *r);
            }
            let m_enc = fb::encode_manifest(&manifest).unwrap();
            prop_assert!(m_enc.starts_with(&fb::MANIFEST_MAGIC));
            let m_dec = fb::decode_manifest(&m_enc).unwrap();
            prop_assert_eq!(m_dec.frozen, manifest.frozen);
            prop_assert_eq!(m_dec.frames, manifest.frames);
            let p_enc = fb::encode_report(&report).unwrap();
            prop_assert!(p_enc.starts_with(&fb::REPORT_MAGIC));
            prop_assert_eq!(fb::decode_report(&p_enc).unwrap(), report);

            // Second resolve is a 100% verified hit.
            let (_, report2) = store
                .resolve(&proof_canon, &frames, 1, 16, Some(&out_dir), |_, _| {
                    anyhow::bail!("P-SFR-4: unexpected cache miss on second resolve")
                })
                .unwrap();
            prop_assert_eq!(report2.hit_verified, frames.len());
            prop_assert_eq!(report2.rendered, 0);

            if format.is_exr() {
                prop_assert!(!out_dir.join("frames.json").exists());
                prop_assert!(!out_dir.join("frame-report.json").exists());
                let bfm = fs::read(out_dir.join(fb::MANIFEST_FILE)).unwrap();
                prop_assert!(bfm.starts_with(&fb::MANIFEST_MAGIC));
                let bfrp = fs::read(out_dir.join(fb::REPORT_FILE)).unwrap();
                prop_assert!(bfrp.starts_with(&fb::REPORT_MAGIC));

                let sample = fs::read(path_for(&out_dir, frames[0], format)).unwrap();
                let verified = verify_exr(&sample, Some([w, h]), |_| {}).unwrap();
                prop_assert_eq!(verified.display_size, [w, h]);
                // Wrong expected size, truncation, bad magic, bad version, and corrupt tail.
                prop_assert!(verify_exr(&sample, Some([w + 1, h]), |_| {}).is_err());
                let cut = sample.len() / 2;
                prop_assert!(verify_exr(&sample[..cut], Some([w, h]), |_| {}).is_err());
                let mut bad_magic = sample.clone();
                bad_magic[0] ^= 0xff;
                prop_assert!(verify_exr(&bad_magic, Some([w, h]), |_| {}).is_err());
                let mut bad_ver = sample.clone();
                bad_ver[4] = 9;
                prop_assert!(verify_exr(&bad_ver, Some([w, h]), |_| {}).is_err());
                let mut corrupt = sample.clone();
                let tail = corrupt.len() - 1;
                corrupt[tail] ^= 0x55;
                prop_assert!(verify_exr(&corrupt, Some([w, h]), |_| {}).is_err());

                // colorInteropID and Rec.709/D65 chromaticities.
                let meta = MetaData::read_from_buffered(Cursor::new(&sample), true).unwrap();
                let cid_key = Text::from(COLOR_INTEROP_ID_ATTR);
                let expected_cid = AttributeValue::Text(Text::from(LIN_REC709_SCENE));
                for hdr in &meta.headers {
                    prop_assert_eq!(
                        hdr.shared_attributes.chromaticities,
                        Some(rec709_chromaticities())
                    );
                }
                if format == FrameFormat::OpenExr {
                    prop_assert_eq!(
                        meta.headers[0].own_attributes.other.get(&cid_key),
                        Some(&expected_cid)
                    );
                } else {
                    for hdr in &meta.headers {
                        let name = hdr
                            .own_attributes
                            .layer_name
                            .as_ref()
                            .map(|t| t.to_string())
                            .unwrap_or_default();
                        let got = hdr.own_attributes.other.get(&cid_key);
                        if name.ends_with(".Depth") || name.ends_with(".Normal") {
                            prop_assert_eq!(got, None, "P-SFR-4: utility pass {name} tagged");
                        } else {
                            prop_assert_eq!(
                                got,
                                Some(&expected_cid),
                                "P-SFR-4: color pass {name} missing colorInteropID"
                            );
                        }
                    }
                }

                // Store::prune(0) reclaims both .exr blobs and .bfr receipts (returns bytes retained).
                prop_assert!(dir_total_bytes(&store_dir.join("blobs")) > 0);
                prop_assert!(dir_total_bytes(&store_dir.join("frames")) > 0);
                let retained = store.prune(0).unwrap();
                prop_assert_eq!(retained, 0, "P-SFR-4: expected prune(0) to retain 0 bytes");
                for sub in ["frames", "blobs"] {
                    let p = store_dir.join(sub);
                    if let Ok(rd) = fs::read_dir(&p) {
                        for entry in rd.flatten() {
                            let ext = entry
                                .path()
                                .extension()
                                .and_then(|e| e.to_str())
                                .unwrap_or("")
                                .to_owned();
                            prop_assert!(
                                ext != "exr" && ext != fb::RECEIPT_EXT,
                                "P-SFR-4: prune left {:?}",
                                entry.path()
                            );
                        }
                    }
                }
            }
        },
    )
    .seed(0x5480_0004)
    .runs(24)
    .property_id("P-SFR-4")
    .title("ba-frames binary EXR/multilayer round-trip, colorInteropID, verify_exr, and prune")
    .check();
}

/// P-SFR-5: Per-camera sequence digest isolation (PR #548).
#[tear_pbt::test(profile = "pr")]
fn pbt_per_camera_sequence_digest_isolation() {
    let cases = r#gen::tuple((
        r#gen::u8_range(2..=4),
        r#gen::i32_range(-20..=20),
        r#gen::i32_range(-20..=20),
        r#gen::i32_range(1..=20),
        r#gen::u32_range(18..=120),
        r#gen::bool(),
    ));
    property(
        cases,
        |_, (cam_count, ax, ay, delta, lens_mm, mutate_lens)| {
            let mut eng = factory_engine("CYCLES");
            let names = ["Cam_A", "Cam_B", "Cam_C", "Cam_D"];
            let active_names = &names[..usize::from(cam_count)];
            for (i, &name) in active_names.iter().enumerate() {
                let data = eng.create(Kind::Camera, &format!("{name}_Data")).unwrap();
                eng.create_object(name, Some(data)).unwrap();
                eng.rna_set_f32_array(
                    &format!("D.objects[\"{name}\"].location"),
                    &[ax as f32 + i as f32 * 3.0, ay as f32 - 5.0, 2.0 + i as f32],
                )
                .unwrap();
                eng.rna_set_f64(&format!("D.cameras[\"{name}_Data\"].lens"), 35.0)
                    .unwrap();
            }
            eng.flush_deferred().unwrap();
            let before = sequence_camera_digests(eng.exact_save()).unwrap();
            for &name in active_names {
                prop_assert!(
                    before.cameras.contains_key(name),
                    "P-SFR-5: {name} should be isolated"
                );
            }

            if mutate_lens && lens_mm != 35 {
                eng.rna_set_f64("D.cameras[\"Cam_A_Data\"].lens", f64::from(lens_mm))
                    .unwrap();
            } else {
                eng.rna_set_f32_array(
                    "D.objects[\"Cam_A\"].location",
                    &[ax as f32 + delta as f32, ay as f32 - 5.0, 2.0],
                )
                .unwrap();
            }
            eng.flush_deferred().unwrap();
            let after = sequence_camera_digests(eng.exact_save()).unwrap();

            prop_assert_ne!(before.cameras["Cam_A"], after.cameras["Cam_A"]);
            prop_assert_ne!(before.for_camera("Cam_A"), after.for_camera("Cam_A"));
            prop_assert_eq!(before.global, after.global);
            for &other in &active_names[1..] {
                prop_assert_eq!(
                    before.cameras[other],
                    after.cameras[other],
                    "P-SFR-5: mutating Cam_A changed {other}"
                );
                prop_assert_eq!(before.for_camera(other), after.for_camera(other));
            }

            // Mutating a shared scene object invalidates global and every camera.
            eng.mesh_upload(
                "SharedProp",
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                &[0, 1, 2],
                &[3],
                false,
            )
            .unwrap();
            eng.flush_deferred().unwrap();
            let shared = sequence_camera_digests(eng.exact_save()).unwrap();
            prop_assert_ne!(after.global, shared.global);
            for &name in active_names {
                prop_assert_ne!(after.for_camera(name), shared.for_camera(name));
            }
        },
    )
    .seed(0x5480_0005)
    .runs(16)
    .property_id("P-SFR-5")
    .title("mutating Cam_A invalidates only Cam_A and leaves Cam_B bit-identical")
    .check();
}

/// P-SFR-6: Pure-binary `BKU1` `0x0f`/`0x8f`, `0x10`/`0x90`, `0x1a`/`0x9a` codec & validation (PR #548).
#[tear_pbt::test(profile = "pr")]
fn pbt_bku1_render_opcodes_codec_and_validation() {
    let cases = r#gen::vec(r#gen::u8_range(0..=255), 16..=64);
    property(cases, |_, b| {
        let id = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let session = format!("s_{}", b[4]);
        let f = (i32::from(b[5]) - 128) * 100;
        let width = if b[6] & 1 == 0 {
            0
        } else {
            4 + u32::from(b[6]) * 16
        };
        let height = if b[7] & 1 == 0 {
            0
        } else {
            4 + u32::from(b[7]) * 16
        };
        let percentage = if b[8] & 1 == 0 {
            0
        } else {
            1 + u32::from(b[8])
        };
        let samples = if b[9] & 1 == 0 {
            0
        } else {
            1 + u32::from(b[9])
        };
        let engine = b[10] % 2;
        let device = b[11] % 5;
        let file_format = b[12] % 3;
        let flags = b[13];
        let opt_s = |bit: u8, tag: &str| (flags & bit != 0).then(|| format!("{tag}_{}", b[14]));
        let passes: Vec<String> = (0..usize::from(b[15] % 5))
            .map(|i| format!("pass_{i}"))
            .collect();
        let frames: Vec<i32> = b[16..]
            .iter()
            .take(6)
            .map(|&x| i32::from(x) - 100)
            .collect();
        // BKU1 routing headers carry either a token or a peer, never both.
        let (token, peer) = match flags & 3 {
            1 => (Some("tok"), None),
            2 => (None, Some("peer_a")),
            _ => (None, None),
        };

        let pairs = [
            (
                0x0fu8,
                0x8fu8,
                false,
                Call::SessionInfo {
                    session: session.clone(),
                    want_digest: flags & 4 != 0,
                    camera: opt_s(8, "Cam"),
                },
                Response::SessionInfo {
                    session_id: session.clone(),
                    pid: 1 + u32::from(b[4]),
                    producer_generation: u64::from(id) << 16 | u64::from(b[5]),
                    scene: "Scene".into(),
                    filepath: opt_s(16, "/work/s").unwrap_or_default(),
                    dirty: flags & 32 != 0,
                    sequence_digest: (flags & 4 != 0).then(|| "a".repeat(64)),
                },
            ),
            (
                0x10,
                0x90,
                true,
                Call::RenderFrame {
                    session: session.clone(),
                    frame: f,
                    width,
                    height,
                    percentage,
                    samples,
                    engine,
                    device,
                    file_format,
                    film_transparent: flags & 4 != 0,
                    camera: opt_s(8, "Cam"),
                    scene: opt_s(16, "Scene"),
                    passes: passes.clone(),
                    path: opt_s(32, "/tmp/f.exr"),
                    use_cache: flags & 64 != 0,
                },
                Response::RenderFrame {
                    path: "/tmp/f.exr".into(),
                    frame: f,
                    width: width.max(4),
                    height: height.max(4),
                    file_format,
                    bytes: u64::from(id),
                    producer_generation: u64::from(b[6]),
                    cached: flags & 64 != 0,
                },
            ),
            (
                0x1a,
                0x9a,
                true,
                Call::RenderSequence {
                    session: session.clone(),
                    start: (flags & 1 != 0).then_some(f),
                    end: (flags & 2 != 0).then_some(f + 10),
                    step: (flags & 4 != 0).then_some(1 + i32::from(b[14] % 10)),
                    frames: frames.clone(),
                    width,
                    height,
                    percentage,
                    samples,
                    engine,
                    device,
                    file_format,
                    film_transparent: flags & 8 != 0,
                    camera: opt_s(16, "Cam"),
                    scene: opt_s(32, "Scene"),
                    passes,
                    output_dir: opt_s(64, "/tmp/seq"),
                    use_cache: flags & 128 != 0,
                },
                Response::RenderSequence {
                    sequence_digest: "b".repeat(64),
                    producer_generation: u64::from(id),
                    cached_count: u32::from(b[7]),
                    rendered_count: frames.len() as u32,
                    frames: frames
                        .iter()
                        .map(|&fr| RenderedFrame {
                            frame: fr,
                            path: format!("/tmp/seq/frame_{fr}.exr"),
                            cached: fr % 2 == 0,
                        })
                        .collect(),
                },
            ),
        ];

        for (req_op, rep_op, ctrl, call, resp) in pairs {
            prop_assert_eq!(call.op(), req_op);
            prop_assert_eq!(resp.op(), rep_op);
            prop_assert_eq!(call.requires_control(), ctrl);
            prop_assert!(call.accepts(rep_op));
            prop_assert_eq!(call.session(), Some(session.as_str()));

            prop_assert!(call.request(id, Some("tok"), Some("peer_a")).is_err());
            let wire = call.request(id, token, peer).unwrap();
            prop_assert_eq!(&wire[..4], &BKU1_MAGIC);
            prop_assert_eq!(wire[4], req_op);
            prop_assert!(bridge::decode(&wire[4..]).unwrap().is_none());

            let mut cur = &wire[4..];
            let dec = Request::read(&mut cur, 4 << 20).unwrap();
            prop_assert!(cur.is_empty());
            prop_assert_eq!(dec.id, id);
            prop_assert_eq!(dec.token.as_deref(), token);
            prop_assert_eq!(dec.peer.as_deref(), peer);
            prop_assert_eq!(dec.call, call);

            // Truncation rejected.
            let cut = 4 + (id as usize % (wire.len() - 4));
            prop_assert!(Request::read(&mut &wire[4..cut], 4 << 20).is_err());

            // Trailing byte inside envelope body rejected.
            let mut trailing = wire.clone();
            let body_len = u32::from_le_bytes(trailing[12..16].try_into().unwrap()) + 1;
            trailing[12..16].copy_from_slice(&body_len.to_le_bytes());
            trailing.push(0);
            prop_assert!(Request::read(&mut &trailing[4..], 4 << 20).is_err());

            // Response round-trip and trailing-byte rejection.
            let rep_wire = resp.prefix(id, 0).unwrap();
            prop_assert_eq!(rep_wire[0], rep_op);
            let mut rcur = &rep_wire[..];
            let frame = Frame::read(&mut rcur, id).unwrap();
            prop_assert!(rcur.is_empty());
            prop_assert_eq!(frame.response, resp);
            let mut rep_trail = rep_wire.clone();
            let rlen = u32::from_le_bytes(rep_trail[8..12].try_into().unwrap()) + 1;
            rep_trail[8..12].copy_from_slice(&rlen.to_le_bytes());
            rep_trail.push(0);
            prop_assert!(Frame::read(&mut &rep_trail[..], id).is_err());
        }

        // Invalid enum tags, NULs, empty optional strings, and out-of-range fields.
        let bad_engine = 2 + (b[10] % 250);
        let bad_device = 5 + (b[11] % 250);
        let bad_fmt = 3 + (b[12] % 250);
        let base_rf = |eng, dev, fmt, w, cam, pass: Vec<String>| Call::RenderFrame {
            session: "s".into(),
            frame: 1,
            width: w,
            height: 0,
            percentage: 0,
            samples: 0,
            engine: eng,
            device: dev,
            file_format: fmt,
            film_transparent: false,
            camera: cam,
            scene: None,
            passes: pass,
            path: None,
            use_cache: false,
        };
        prop_assert!(
            base_rf(bad_engine, 0, 0, 0, None, vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, bad_device, 0, 0, None, vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, 0, bad_fmt, 0, None, vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, 0, 0, 2, None, vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, 0, 0, 0, Some("Cam\0A".into()), vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, 0, 0, 0, Some(String::new()), vec![])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            base_rf(0, 0, 0, 0, None, vec!["depth\0".into()])
                .request(1, None, None)
                .is_err()
        );
        prop_assert!(
            Call::SessionInfo {
                session: "s".into(),
                want_digest: false,
                camera: Some("a\0b".into()),
            }
            .request(1, None, None)
            .is_err()
        );
        prop_assert!(
            Call::RenderSequence {
                session: "s".into(),
                start: None,
                end: None,
                step: Some(0),
                frames: vec![],
                width: 0,
                height: 0,
                percentage: 0,
                samples: 0,
                engine: 0,
                device: 0,
                file_format: 0,
                film_transparent: false,
                camera: None,
                scene: None,
                passes: vec![],
                output_dir: None,
                use_cache: false,
            }
            .request(1, None, None)
            .is_err()
        );
        prop_assert!(
            Response::RenderFrame {
                path: "/tmp/a.exr".into(),
                frame: 1,
                width: 8,
                height: 8,
                file_format: bad_fmt,
                bytes: 1,
                producer_generation: 1,
                cached: false,
            }
            .prefix(1, 0)
            .is_err()
        );
    })
    .seed(0x5480_0006)
    .property_id("P-SFR-6")
    .title("BKU1 0x0f/0x10/0x1a round-trip and reject invalid tags, NULs, and trailing bytes")
    .check();
}

/// P-SFR-7: `BSNOW002` chunk-dedup + zstd and standalone `BSNOW001` rejection (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_bsnow002_chunk_dedup_zstd_and_bsnow001_rejection() {
    let cases = r#gen::tuple((
        r#gen::u32_range(3..=5),
        r#gen::u32_range(64..=1024),
        r#gen::u32_range(0..=50),
        r#gen::bool(),
    ));
    property(cases, |_, (n_frames, extra_verts, static_cm, with_air)| {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("snow");
        let static_z = static_cm as f32 * 0.01;
        let mut total_inner_bytes = 0u64;
        let mut total_raw_bytes = 0u64;
        let mut total_refs = 0usize;
        let mut per_frame_refs = Vec::new();

        for f in 0..n_frames {
            let dyn_z = 1.0 + f as f32 * 0.35;
            let orig = make_chunked_snow_frame(f, extra_verts as usize, static_z, dyn_z, with_air);
            total_raw_bytes += (orig.mesh.positions.len() * (12 + 12 + 16 + 12 + 16 + 4)
                + orig.mesh.indices.len() * 4) as u64;

            let v2_inline = cache::encode_v2(&orig).unwrap();
            prop_assert_eq!(&v2_inline[..8], &cache::MAGIC_V2);
            prop_assert!(cache::referenced_chunks(&v2_inline).unwrap().is_empty());
            // Bytes 24..32 carry the uncompressed inner BSNOW001 payload length.
            total_inner_bytes += u64::from_le_bytes(v2_inline[24..32].try_into().unwrap());
            let dec_v2_inline = cache::decode(&v2_inline).unwrap();
            prop_assert_eq!(dec_v2_inline.frame, f);
            prop_assert_eq!(dec_v2_inline.mesh.positions.len(), orig.mesh.positions.len());

            let path = cache::write_frame(&dir, &orig).unwrap();
            let disk_bytes = fs::read(&path).unwrap();
            prop_assert_eq!(&disk_bytes[..8], &cache::MAGIC_V2);
            let refs = cache::referenced_chunks(&disk_bytes).unwrap();
            prop_assert!(!refs.is_empty());
            total_refs += refs.len();
            per_frame_refs.push(refs.into_iter().collect::<BTreeSet<_>>());

            prop_assert_eq!(
                &disk_bytes[32..32 + cache::HEADER_SIZE],
                &v2_inline[32..32 + cache::HEADER_SIZE]
            );
            prop_assert!(cache::has_frame(&dir, f));

            let dec_disk = cache::read_frame(&dir, f).unwrap();
            prop_assert_eq!(dec_disk.mesh.positions, dec_v2_inline.mesh.positions);
            prop_assert_eq!(dec_disk.mesh.normals, dec_v2_inline.mesh.normals);
            prop_assert_eq!(dec_disk.mesh.indices, orig.mesh.indices);
            prop_assert_eq!(dec_disk.air.len(), orig.air.len());
            for (a, b) in orig.mesh.positions.iter().zip(&dec_disk.mesh.positions) {
                for k in 0..3 {
                    prop_assert!((a[k] - b[k]).abs() < 1e-2, "P-SFR-7: pos drift {a:?} vs {b:?}");
                }
            }
        }

        // Static chunk(s) must be shared by every frame and stored only once in chunks/*.bchk.
        let mut shared = per_frame_refs[0].clone();
        for set in &per_frame_refs[1..] {
            shared.retain(|h| set.contains(h));
        }
        prop_assert!(!shared.is_empty(), "P-SFR-7: expected shared static chunks");
        let bchk_count = fs::read_dir(dir.join(cache::CHUNK_DIR))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("bchk"))
            .count();
        prop_assert!(
            bchk_count < total_refs,
            "P-SFR-7: expected chunk dedup: {bchk_count} files vs {total_refs} refs"
        );

        let disk_total = dir_total_bytes(&dir);
        prop_assert!(
            disk_total < total_inner_bytes && disk_total < total_raw_bytes,
            "P-SFR-7: expected strong compression: disk={disk_total} inner={total_inner_bytes} raw={total_raw_bytes}"
        );

        // Inline BSNOW002 placed on disk reads cleanly; standalone BSNOW001 is rejected.
        let inline_frame = make_small_snow_frame(99, 2, 0.75);
        let inline_bytes = cache::encode_v2(&inline_frame).unwrap();
        fs::write(dir.join(cache::frame_name(99)), &inline_bytes).unwrap();
        let inline_dec = cache::read_frame(&dir, 99).unwrap();
        prop_assert_eq!(inline_dec.frame, 99);
        prop_assert_eq!(inline_dec.mesh.indices, inline_frame.mesh.indices);

        let inner_v1 = &inline_bytes[32..32 + cache::HEADER_SIZE];
        prop_assert_eq!(&inner_v1[..8], b"BSNOW001");
        prop_assert!(cache::decode(inner_v1).is_err());
        prop_assert!(cache::referenced_chunks(inner_v1).is_err());
        fs::write(dir.join(cache::frame_name(100)), inner_v1).unwrap();
        prop_assert!(!cache::has_frame(&dir, 100));
        prop_assert!(cache::read_frame(&dir, 100).is_err());
    })
    .seed(0x5490_0007)
    .runs(6)
    .property_id("P-SFR-7")
    .title("BSNOW002 deduplicates static chunks with zstd and rejects standalone BSNOW001")
    .check();
}

/// P-SFR-8: `BFLUID01` round-trip & strictly bounded RAM LRU caches (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_bfluid01_roundtrip_and_bounded_ram_lru() {
    let cases = r#gen::tuple((
        r#gen::u32_range(20..=80),
        r#gen::u32_range(0..=8192),
        r#gen::u8_range(0..=5),
        r#gen::u8_range(1..=12),
        r#gen::bool(),
        r#gen::bool(),
    ));
    property(
        cases,
        |_, (n_frames, budget_u, max_f_u, tris_u, with_spray, with_wet)| {
            let budget = budget_u as usize;
            let max_frames = (max_f_u > 0).then_some(usize::from(max_f_u));
            let tris = usize::from(tris_u);

            // BFLUID01 codec round-trip + rejection of malformed buffers.
            let sample = BfluidSurface::new(
                make_fluid_mesh(tris, 1.25),
                with_spray.then(|| make_fluid_mesh(2, 2.0)),
                with_wet.then(|| (make_fluid_mesh(1, 0.0), vec![0.25, 0.5, 0.75])),
            );
            let enc = encode_bfluid01(7, &sample).unwrap();
            prop_assert_eq!(&enc[..8], &BFLUID01_MAGIC);
            let dec = decode_bfluid01(&enc, 7).unwrap();
            prop_assert_eq!(dec.liquid().indices, sample.liquid().indices);
            prop_assert_eq!(dec.spray().is_some(), with_spray);
            prop_assert_eq!(dec.wetting().is_some(), with_wet);
            for (a, b) in sample
                .liquid()
                .positions
                .iter()
                .zip(&dec.liquid().positions)
            {
                for k in 0..3 {
                    prop_assert!((a[k] - b[k]).abs() < 1e-2);
                }
            }
            prop_assert!(decode_bfluid01(&enc, 8).is_err());
            prop_assert!(decode_bfluid01(&enc[..16], 7).is_err());
            let mut bad = enc.clone();
            bad[0] ^= 0xff;
            prop_assert!(decode_bfluid01(&bad, 7).is_err());

            // Bounded RAM LRU: CoupledSnowCache, LocalLiquidCache, SharedLiquidCache.
            let tmp = tempfile::tempdir().unwrap();
            let no_disk_dir = tmp.path().join("must_stay_empty");
            fs::create_dir_all(&no_disk_dir).unwrap();
            let liq_dir = tmp.path().join("liq_cache");
            let snow_dir = tmp.path().join("snow_cache");

            let mut snow_lru = CoupledSnowCacheProbe::with_limits(budget, max_frames);
            let mut local_lru = LocalLiquidCacheProbe::with_limits(budget, max_frames);
            let mut nodisk_lru = LocalLiquidCacheProbe::with_limits(budget, max_frames);
            let mut shared_lru = SharedLiquidCacheProbe::with_budget(budget);
            let hash_a = *blake3::hash(&[n_frames as u8, tris_u, max_f_u, 1]).as_bytes();
            let hash_b = *blake3::hash(&[n_frames as u8, tris_u, max_f_u, 2]).as_bytes();

            for f in 0..n_frames {
                let z = f as f32 * 0.05;
                let sf = make_small_snow_frame(f, tris + (f as usize % 3), z);
                if f < 3 {
                    cache::write_frame(&snow_dir, &sf).unwrap();
                }
                snow_lru.insert(f, sf);
                prop_assert!(snow_lru.contains(f), "P-SFR-8: snow dropped latest {f}");
                if snow_lru.len() > 1 {
                    prop_assert!(snow_lru.total_bytes() <= budget);
                    if let Some(m) = max_frames {
                        prop_assert!(snow_lru.len() <= m.max(1));
                    }
                }

                let surf =
                    BfluidSurface::new(make_fluid_mesh(tris + (f as usize % 3), z), None, None);
                // No cache_dir => 0 bytes written to disk.
                nodisk_lru.cache_surface(None, hash_b, f, &surf).unwrap();
                if f < 3 {
                    write_bfluid_frame(&liq_dir, hash_a, f, &surf).unwrap();
                }
                local_lru.insert(f, &surf);
                prop_assert!(local_lru.contains(f), "P-SFR-8: local dropped latest {f}");
                if local_lru.len() > 1 {
                    prop_assert!(local_lru.total_bytes() <= budget);
                    if let Some(m) = max_frames {
                        prop_assert!(local_lru.len() <= m.max(1));
                    }
                }

                let h = if f % 2 == 0 { hash_a } else { hash_b };
                shared_lru.insert(h, f, &surf);
                prop_assert!(
                    shared_lru.get(h, f).is_some(),
                    "P-SFR-8: shared dropped latest {f}"
                );
                if shared_lru.len() > 1 {
                    prop_assert!(shared_lru.total_bytes() <= budget);
                }
            }

            prop_assert_eq!(dir_total_bytes(&no_disk_dir), 0);
            prop_assert_eq!(fs::read_dir(&no_disk_dir).unwrap().count(), 0);

            // Backward seek reloads evicted frame 0 cleanly from disk (BSNOW002 & BFLUID01).
            let reloaded_snow = cache::read_frame(&snow_dir, 0).unwrap();
            prop_assert_eq!(reloaded_snow.frame, 0);
            prop_assert_eq!(reloaded_snow.mesh.positions.len(), tris * 3);

            let reloaded_liq = read_bfluid_frame(&liq_dir, hash_a, 0)
                .unwrap()
                .expect("P-SFR-8: frame 0 BFLUID01 must reload from disk");
            prop_assert_eq!(reloaded_liq.liquid().positions.len(), tris * 3);
            let mut fresh_local = LocalLiquidCacheProbe::with_limits(budget, Some(2));
            let via_lookup = fresh_local
                .lookup_surface(Some(&liq_dir), hash_a, 0)
                .unwrap()
                .expect("P-SFR-8: lookup_surface must reload from disk");
            prop_assert_eq!(via_lookup.liquid().indices, reloaded_liq.liquid().indices);
        },
    )
    .seed(0x5490_0008)
    .runs(20)
    .property_id("P-SFR-8")
    .title("BFLUID01 round-trips and snow/liquid RAM LRUs stay bounded while keeping latest frame")
    .check();
}

fn register_snow_overlay(
    engine: &mut NativeEngine,
    cache_root: Option<&Path>,
    sample_frame0: bool,
) -> EngineOverlay {
    let verts: [f32; 12] = [
        -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    engine
        .mesh_upload("Ground", &verts, &[0, 1, 2, 0, 2, 3], &[3, 3], true)
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut overlay = EngineOverlay::default();
    let cache_c = cache_root.map(|p| CString::new(p.to_str().unwrap()).unwrap());
    let ground_c = CString::new("Ground").unwrap();
    let tmp_bsg = tempfile::tempdir().unwrap();
    let desc_c = CString::new(tmp_bsg.path().join("f0.bsg1").to_str().unwrap()).unwrap();
    let arena_c = CString::new(tmp_bsg.path().join("f0.arena").to_str().unwrap()).unwrap();

    let ((), _) = with_engine_scene_overlay(engine, &mut overlay, |scene| {
        let mut ground_id = 0u32;
        assert_eq!(
            unsafe { ba_scene_find_object(scene, ground_c.as_ptr(), &mut ground_id) },
            BaStatus::Ok
        );
        let cfg = BaSnowConfig {
            cell: 0.08,
            fps: 24.0,
            min: [-0.4, -0.4, -0.1],
            max: [0.4, 0.4, 0.4],
            gravity: [0.0, 0.0, -9.81],
            substeps: 1,
            courant: 0.45,
            rest_speed: 0.03,
            rest_frames: 5,
            measure_contact: 0,
            last_frame: 1,
        };
        let mut packed = BaSnowMaterial::default();
        assert_eq!(
            unsafe { ba_snow_material(c"packed".as_ptr(), &mut packed) },
            BaStatus::Ok
        );
        let mats = [packed];
        let solids = [BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p0: [0.0, 0.0, 0.0],
            p1: [0.0, 0.0, 1.0],
            friction: 0.6,
            adhesion: 300.0,
            ..Default::default()
        }];
        let cover = BaSnowCover {
            depth_m: 0.08,
            min: [-0.3, -0.3],
            max: [0.3, 0.3],
            first_receiver: 0,
            receiver_count: 1,
            ..Default::default()
        };
        let receivers = [ground_id];
        let look = BaSnowLook::default();
        let mut out = 0u32;
        let cache_ptr = cache_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    scene,
                    &cfg,
                    mats.as_ptr(),
                    mats.len(),
                    solids.as_ptr(),
                    solids.len(),
                    &cover,
                    1,
                    receivers.as_ptr(),
                    receivers.len(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    cache_ptr,
                    &mut out,
                )
            },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
        if sample_frame0 {
            assert_eq!(ba_scene_frame(scene, 0), BaStatus::Ok);
            assert_eq!(
                unsafe {
                    ba_scene_export_bsg1(scene, desc_c.as_ptr(), arena_c.as_ptr(), 16, 16, 1)
                },
                BaStatus::Ok,
                "{}",
                ba_ffi::last_error_string()
            );
        }
    });
    assert!(overlay.has_snow());
    overlay
}

/// P-SFR-9: `camera_key_target` O(1) non-snapshot invariant (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_camera_key_target_non_snapshot_invariant() {
    let mut engine = NativeEngine::new().unwrap();
    let tri_count = 20_000usize;
    let mut verts = Vec::with_capacity(tri_count * 9);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let mut faces = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let x = (t % 200) as f32 * 0.1;
        let y = (t / 200) as f32 * 0.1;
        verts.extend_from_slice(&[x, y, 0.0, x + 0.08, y, 0.0, x, y + 0.08, 0.02]);
        let b = (t * 3) as i32;
        indices.extend_from_slice(&[b, b + 1, b + 2]);
        faces.push(3i32);
    }
    engine
        .mesh_upload("HeavyHillside", &verts, &indices, &faces, true)
        .unwrap();
    let mut overlay = register_snow_overlay(&mut engine, None, false);

    let cases = r#gen::tuple((
        r#gen::u32_range(10..=40),
        r#gen::u32_range(3..=15),
        r#gen::i32_range(-3..=3),
    ));
    property(cases, |_, (count, radius, tz)| {
        let before_mat = overlay_materialize_calls();
        let before_snap = snapshot_for_render_calls();
        let t0 = Instant::now();
        engine
            .defer_edit_no_flush(|eng| {
                let ((), edited) = with_engine_scene_overlay(eng, &mut overlay, |s| {
                    for f in 0..count {
                        let a = f as f32 * 0.11;
                        let r = radius as f32;
                        assert_eq!(
                            ba_camera_key_loc(s, f, a.cos() * r, a.sin() * r, 3.0),
                            BaStatus::Ok
                        );
                        assert_eq!(
                            ba_camera_key_target(s, f, 0.0, 0.0, tz as f32 * 0.25),
                            BaStatus::Ok
                        );
                    }
                });
                assert!(edited);
                Ok(())
            })
            .unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        prop_assert_eq!(
            overlay_materialize_calls(),
            before_mat,
            "P-SFR-9: camera_key_target triggered overlay materialization"
        );
        prop_assert_eq!(
            snapshot_for_render_calls(),
            before_snap,
            "P-SFR-9: camera_key_target triggered snapshot_for_render"
        );
        prop_assert!(!overlay.has_materialized_objects());
        prop_assert!(
            elapsed_ms < 5_000.0,
            "P-SFR-9: {count} camera keys took {elapsed_ms:.1} ms"
        );
    })
    .seed(0x5490_0009)
    .runs(8)
    .property_id("P-SFR-9")
    .title("camera_key_loc + camera_key_target never materialize overlays or take render snapshots")
    .check();
}

/// P-SFR-10: `ba run` CLI args hash invariance & multi-file module invalidation (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_ba_run_cli_args_hash_invariance_and_module_invalidation() {
    let cases = r#gen::tuple((
        r#gen::u8_range(1..=4),
        r#gen::u8_range(0..=3),
        r#gen::vec(
            r#gen::tuple((r#gen::u8_range(0..=3), r#gen::u32_range(0..=999))),
            1..=8,
        ),
        r#gen::u32_range(1..=9999),
    ));
    let sdk = sdk_hash_hex();
    let api = unsafe { &*ba_host_api() };
    property(cases, |_, (mod_count, edit_pick, arg_specs, salt)| {
        let tmp = tempfile::tempdir().unwrap();
        let entry = tmp.path().join("main.blood");
        let main_src = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } { s.lint()? }\n";
        fs::write(&entry, main_src).unwrap();
        let mut mod_paths = Vec::new();
        for i in 0..mod_count {
            let p = tmp.path().join(format!("helper_{i}.blood"));
            fs::write(&p, format!("pub fn val_{i}() -> u32 {{ {i}u32 }}\n")).unwrap();
            mod_paths.push(p);
        }

        let mods = collect_local_modules(&entry, false).unwrap();
        prop_assert_eq!(mods.len(), usize::from(mod_count));
        let (_, _, _, base_hash) =
            prepare_and_hash_artifact(sdk, 123_456, 789_012, main_src, &[], &mods);

        // Parse randomized --arg k=v and trailing -- key=val / --k=v / --k v / --flag.
        let mut parsed = Vec::new();
        let mut trailing = Vec::new();
        let mut expected_trailing = Vec::new();
        let mut bare_flags = Vec::new();
        for (idx, &(kind, val)) in arg_specs.iter().enumerate() {
            let k = format!("k{idx}");
            let v = format!("v{val}");
            match kind {
                0 => {
                    let kv = parse_script_kv(&format!("{k}={v}")).unwrap();
                    prop_assert_eq!(kv, (k.clone(), v.clone()));
                    parsed.push(kv);
                }
                1 => {
                    trailing.push(format!("{k}={v}"));
                    expected_trailing.push((k, v));
                }
                2 => {
                    trailing.push(format!("--{k}={v}"));
                    expected_trailing.push((k, v));
                }
                _ => {
                    // Place bare boolean flags after positional key=val so they
                    // are followed by another `--` token or EOF.
                    bare_flags.push(k);
                }
            }
        }
        for k in bare_flags {
            trailing.push(format!("--{k}"));
            expected_trailing.push((k, "true".to_owned()));
        }
        // Also test `--flag val` followed by a non-`--` token.
        trailing.push("--mode".into());
        trailing.push(format!("m{salt}"));
        expected_trailing.push(("mode".into(), format!("m{salt}")));

        let mut got_trailing = Vec::new();
        parse_trailing_script_args(&trailing, &mut got_trailing).unwrap();
        prop_assert_eq!(got_trailing.clone(), expected_trailing);
        parsed.extend(got_trailing);

        // Artifact hash is 100% invariant to active CLI args; host_arg_* exposes them cleanly.
        let expected_len = parsed.len() as u32;
        with_host_args(parsed, || {
            let mut count = 0u32;
            assert_eq!(unsafe { (api.host_arg_count)(&mut count) }, BaStatus::Ok);
            assert_eq!(count, expected_len);
            let (_, _, _, h_with_args) =
                prepare_and_hash_artifact(sdk, 123_456, 789_012, main_src, &[], &mods);
            assert_eq!(h_with_args, base_hash);
        });
        let mut after_count = 99u32;
        prop_assert_eq!(
            unsafe { (api.host_arg_count)(&mut after_count) },
            BaStatus::Ok
        );
        prop_assert_eq!(after_count, 0);

        // Editing any sibling local .blood module strictly invalidates the hash.
        let target = &mod_paths[usize::from(edit_pick) % mod_paths.len()];
        fs::write(target, format!("pub fn changed() -> u32 {{ {salt}u32 }}\n")).unwrap();
        let mods_after = collect_local_modules(&entry, false).unwrap();
        let (_, _, _, edited_hash) =
            prepare_and_hash_artifact(sdk, 123_456, 789_012, main_src, &[], &mods_after);
        prop_assert_ne!(
            base_hash,
            edited_hash,
            "P-SFR-10: sibling module edit did not invalidate artifact hash"
        );

        // Malformed args are rejected.
        prop_assert!(parse_script_kv("no_equals").is_err());
        prop_assert!(parse_script_kv("=val").is_err());
        let mut sink = Vec::new();
        prop_assert!(parse_trailing_script_args(&["--".to_owned()], &mut sink).is_err());
    })
    .seed(0x5490_000a)
    .runs(40)
    .property_id("P-SFR-10")
    .title("ba run artifact hash is invariant to CLI args and invalidated by sibling module edits")
    .check();
}

/// P-SFR-11: Typed zero-JSON `ba edit` CLI + unified lean `ba guide` / `SKILL.md` (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_typed_zero_json_ba_edit_and_unified_guide() {
    let cases = r#gen::tuple((
        r#gen::u32_range(12..=60),
        r#gen::u32_range(1..=48),
        r#gen::u32_range(1..=8),
        r#gen::u32_range(1..=8),
        r#gen::i32_range(-24..=-6),
        r#gen::u32_range(0..=500),
        r#gen::u32_range(1..=120),
        r#gen::bool(),
    ));
    property(
        cases,
        |_, (fps, hold, cols, rows, lufs, start, dur, labels)| {
            let end = start + dur;
            let to_vec = |xs: Vec<String>| {
                for tok in &xs {
                    assert!(!tok.contains('{') && !tok.contains('}'));
                }
                xs
            };

            let conform = parse_edit_for_test(&to_vec(vec![
                "conform".into(),
                "--project".into(),
                "reel".into(),
                "--images".into(),
                "frames/*.png".into(),
                "--hold".into(),
                hold.to_string(),
                "--fps".into(),
                fps.to_string(),
                "--size".into(),
                "1280x720".into(),
                "--audio".into(),
                "mix.wav".into(),
                "--lufs".into(),
                lufs.to_string(),
                "--out".into(),
                "shot.mp4".into(),
            ]))
            .unwrap();
            match conform {
                ParsedEditSummary::Request {
                    input, copy_out, ..
                } => {
                    prop_assert_eq!(&input["action"], "build");
                    prop_assert_eq!(input["args"]["conform"]["rate"][0], fps);
                    prop_assert_eq!(input["args"]["conform"]["clips"][0]["hold_frames"], hold);
                    prop_assert_eq!(copy_out, Some(PathBuf::from("shot.mp4")));
                }
                other => panic!("P-SFR-11: unexpected conform result: {other:?}"),
            }

            let mut sheet_args = vec![
                "sheet".into(),
                "--project".into(),
                "reel".into(),
                "--images".into(),
                "frames/*.png".into(),
                "--cols".into(),
                cols.to_string(),
                "--rows".into(),
                rows.to_string(),
                "--out".into(),
                "contact.png".into(),
            ];
            if labels {
                sheet_args.push("--labels".into());
            }
            match parse_edit_for_test(&to_vec(sheet_args)).unwrap() {
                ParsedEditSummary::ImageSheet {
                    cols: c,
                    rows: r,
                    labels: l,
                    ..
                } => {
                    prop_assert_eq!(c, cols as usize);
                    prop_assert_eq!(r, Some(rows as usize));
                    prop_assert_eq!(l, labels);
                }
                other => panic!("P-SFR-11: unexpected sheet result: {other:?}"),
            }

            let cmds = [
                (
                    "stem.set",
                    vec![
                        "stem",
                        "set",
                        "--id",
                        "bed",
                        "--role",
                        "music",
                        "--source",
                        "m.wav",
                        "--gain-db",
                        "-3",
                    ],
                ),
                ("stem.remove", vec!["stem", "remove", "--id", "bed"]),
                (
                    "mastering.set",
                    vec!["master", "--lufs", "-16", "--true-peak", "-1.5"],
                ),
                ("overlay.remove", vec!["overlay", "remove", "--id", "card"]),
                (
                    "take.pick",
                    vec!["take", "pick", "--shot", "s1", "--take", "t2"],
                ),
            ];
            for (expected_op, raw) in cmds {
                let toks: Vec<String> = raw.into_iter().map(String::from).collect();
                match parse_edit_for_test(&to_vec(toks)).unwrap() {
                    ParsedEditSummary::Request { input, .. } => {
                        prop_assert_eq!(&input["action"], "apply");
                        prop_assert_eq!(&input["args"]["ops"][0]["op"], expected_op);
                    }
                    other => panic!("P-SFR-11: unexpected {expected_op}: {other:?}"),
                }
            }

            let ov = parse_edit_for_test(&to_vec(vec![
                "overlay".into(),
                "set".into(),
                "--id".into(),
                "card".into(),
                "--path".into(),
                "card.png".into(),
                "--start".into(),
                start.to_string(),
                "--end".into(),
                end.to_string(),
                "--z".into(),
                "5".into(),
            ]))
            .unwrap();
            match ov {
                ParsedEditSummary::Request { input, .. } => {
                    prop_assert_eq!(&input["args"]["ops"][0]["op"], "overlay.set");
                    prop_assert_eq!(input["args"]["ops"][0]["at"], json!([start, end]));
                }
                other => panic!("P-SFR-11: unexpected overlay.set: {other:?}"),
            }

            for insp_args in [
                vec!["inspect", "--audio", "film.mp4"],
                vec!["inspect", "--mix", "--meter"],
            ] {
                let toks: Vec<String> = insp_args.into_iter().map(String::from).collect();
                match parse_edit_for_test(&to_vec(toks)).unwrap() {
                    ParsedEditSummary::Request { input, .. } => {
                        prop_assert_eq!(&input["action"], "get");
                    }
                    other => panic!("P-SFR-11: unexpected inspect: {other:?}"),
                }
            }
        },
    )
    .seed(0x5490_000b)
    .runs(32)
    .property_id("P-SFR-11")
    .title("typed ba edit CLI parses with zero JSON and ba guide / SKILL.md stay unified and clean")
    .check();

    let (usage, export_help) = usage_text();
    assert!(!usage.contains("--args") && !usage.contains("--ops") && !usage.contains('{'));
    assert!(!export_help.contains("--args"));

    let manifest = shape_guide::manifest();
    let topics: Vec<&str> = manifest
        .lines()
        .skip(1)
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert_eq!(topics.first().copied(), Some("run"));
    assert!(
        !topics.contains(&"blood"),
        "P-SFR-11: ba guide --list must not list a separate blood topic: {topics:?}"
    );

    let root = repo_root();
    let docs = [
        ("shape_guide::all", shape_guide::lookup("all").unwrap()),
        (
            "guide.md",
            fs::read_to_string(root.join("crates/ba-spec/src/guide.md")).unwrap(),
        ),
        (
            ".opencode/skills/baku/SKILL.md",
            fs::read_to_string(root.join(".opencode/skills/baku/SKILL.md")).unwrap(),
        ),
        (
            "bindings/blood/SKILL.md",
            fs::read_to_string(root.join("bindings/blood/SKILL.md")).unwrap(),
        ),
    ];
    for (label, text) in docs {
        let lower = text.to_ascii_lowercase();
        for forbidden in ["ba.shape", "script.run", "ffmpeg", "ffprobe"] {
            assert!(
                !lower.contains(forbidden),
                "P-SFR-11: {label} contains forbidden token '{forbidden}'"
            );
        }
    }
}

struct RendererStateReset;
impl Drop for RendererStateReset {
    fn drop(&mut self) {
        gpu_handler::renderer_state(
            json!({"enabled": false, "backend": "NONE", "cycles_device": "CPU"}),
            None,
        );
    }
}

/// P-SFR-12: Lazy GPU explicit `GPU`/`OPTIX`/`METAL` acceptance vs `GpuMode::Off` rejection (PR #549).
#[tear_pbt::test(profile = "pr")]
fn pbt_lazy_gpu_device_admission_vs_gpu_off() {
    let _lock = GPU_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _reset = RendererStateReset;

    for (tag, expected) in [
        (0u8, "AUTO"),
        (1, "CPU"),
        (2, "GPU"),
        (3, "OPTIX"),
        (4, "METAL"),
    ] {
        assert_eq!(test_bin_device_str(tag).unwrap(), expected);
        assert_eq!(test_preflight_requested_device(expected).unwrap(), expected);
        assert_eq!(
            test_preflight_requested_device(&expected.to_ascii_lowercase()).unwrap(),
            expected
        );
    }

    let specs = ba_spec::SpecRegistry::load_all();
    let mut eng = NativeEngine::init_default(false).unwrap();
    let mut state = SessionState::new("pbt-lazy-gpu");
    let platform_backend = if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    };

    let cases = r#gen::tuple((
        r#gen::u8_range(0..=2),
        r#gen::bool(),
        r#gen::bool(),
        r#gen::u8_range(5..=255),
    ));
    property(cases, |_, (dev_idx, lazy_on, lowercase, bad_tag)| {
        prop_assert!(test_bin_device_str(bad_tag).is_err());
        prop_assert!(test_preflight_requested_device(&format!("BAD_{bad_tag}")).is_err());

        let raw = ["GPU", "OPTIX", "METAL"][usize::from(dev_idx)];
        let req = if lowercase {
            raw.to_ascii_lowercase()
        } else {
            raw.to_owned()
        };
        let mut cfg = BaConfig {
            gpu: if lazy_on { GpuMode::On } else { GpuMode::Off },
            ..Default::default()
        };
        gpu_handler::renderer_state(
            json!({
                "enabled": lazy_on,
                "backend": if lazy_on { "lazy" } else { "NONE" },
                "cycles_device": if lazy_on { "AUTO" } else { "CPU" },
            }),
            None,
        );
        prop_assert!(!eng.gpu_enabled());
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        let res = test_device_override_probe(&mut ctx, &req, Some("CYCLES"));
        if !lazy_on {
            let err = res.expect_err("P-SFR-12: GpuMode::Off must reject explicit GPU device");
            prop_assert_eq!(err.code, ErrorCode::InvalidState);
            prop_assert!(err.message.contains("gpu = false"), "{}", err.message);
            prop_assert!(!ctx.engine.gpu_enabled());
        } else if raw == "GPU" || raw == platform_backend {
            let (during_gpu, during_dev, after_gpu) =
                res.unwrap_or_else(|e| panic!("P-SFR-12: lazy GPU rejected {req}: {}", e.message));
            prop_assert!(during_gpu);
            prop_assert_eq!(during_dev.as_deref(), Some("GPU"));
            prop_assert!(!after_gpu, "P-SFR-12: restore must reset lazy gpu_enabled");
        } else {
            // Other-OS backend passes the lazy-GPU gate (never fails with "gpu = false")
            // and always leaves gpu_enabled reset on return.
            if let Err(err) = res {
                prop_assert!(!err.message.contains("gpu = false"), "{}", err.message);
            }
            prop_assert!(!ctx.engine.gpu_enabled());
        }
    })
    .seed(0x5490_000c)
    .runs(24)
    .property_id("P-SFR-12")
    .title("lazy GPU admits explicit GPU/OPTIX/METAL and GpuMode::Off rejects them")
    .check();
}

/// P-SFR-13: `BASIM001` packed binary trailer & CAS swarm-shared chunk projection (PR #553).
#[tear_pbt::test(profile = "pr")]
fn pbt_basim001_bundle_trailer_and_shared_chunk_projection() {
    let cases = r#gen::tuple((
        r#gen::u32_range(3..=5),
        r#gen::u32_range(64..=512),
        r#gen::u8_range(0..=4),
    ));
    property(cases, |_, (n_frames, extra_verts, pick)| {
        let tmp = tempfile::tempdir().unwrap();
        let snow_dir = tmp.path().join("snow");
        let mut frame_blobs = Vec::new();
        let mut frame_refs = Vec::new();
        let mut all_hashes = BTreeSet::new();

        for f in 1..=n_frames {
            let sf =
                make_chunked_snow_frame(f, extra_verts as usize, 0.0, 1.0 + f as f32 * 0.4, false);
            let p = cache::write_frame(&snow_dir, &sf).unwrap();
            let bytes = fs::read(p).unwrap();
            let refs = cache::referenced_chunks(&bytes).unwrap();
            all_hashes.extend(refs.iter().copied());
            frame_refs.push(refs);
            frame_blobs.push(bytes);
        }

        let mut data = b"BLENDER_PBT_SCENE".to_vec();
        let blend = data.len();
        let mut push = |payload: &[u8]| {
            let start = data.len();
            data.extend_from_slice(payload);
            start..data.len()
        };

        let mut snow_chunks = Vec::new();
        let mut hash_to_idx = BTreeMap::new();
        for (i, hash) in all_hashes.into_iter().enumerate() {
            let blob = fs::read(
                snow_dir
                    .join(cache::CHUNK_DIR)
                    .join(cache::chunk_file_name(&hash)),
            )
            .unwrap();
            let span = push(&blob);
            snow_chunks.push(SnowChunk { hash, span });
            hash_to_idx.insert(hash, i as u32);
        }

        let mut snow_frames = BTreeMap::new();
        let mut liq_frames = BTreeMap::new();
        let mut expected_liq = BTreeMap::new();
        for (idx, f) in (1..=n_frames).enumerate() {
            let span = push(&frame_blobs[idx]);
            let mut chunk_refs: Vec<u32> = frame_refs[idx].iter().map(|h| hash_to_idx[h]).collect();
            chunk_refs.sort_unstable();
            chunk_refs.dedup();
            snow_frames.insert(
                f as i32,
                SnowSample {
                    number: f,
                    data: Some(span),
                    chunk_refs,
                },
            );
            let lb =
                encode_bfluid01_bytes(f, make_fluid_mesh(2, f as f32 * 0.3), None, None).unwrap();
            let lspan = push(&lb);
            expected_liq.insert(f as i32, lb);
            liq_frames.insert(
                f as i32,
                Liquid01Sample {
                    number: f,
                    data: Some(lspan),
                },
            );
        }
        let payload_end = data.len();

        let sim = SimIndex {
            blend,
            fluid_tracks: Vec::new(),
            snow_chunks,
            snow_tracks: vec![SnowTrack {
                index: 0,
                target_object: String::new(),
                fps: 24.0,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.0,
                snow_material: "Snow.0.Mat".into(),
                flake_material: "Snow.0.Flake".into(),
                powder_material: String::new(),
                frames: snow_frames,
            }],
            liquid01_tracks: vec![Liquid01Track {
                index: 0,
                fps: 24.0,
                body_material: "Liquid.0.Body".into(),
                spray_material: String::new(),
                pool_material: String::new(),
                frames: liq_frames,
            }],
            actor_tracks: Vec::new(),
        };
        sim.validate_extents(payload_end, true).unwrap();

        let encoded = sim.encode().unwrap();
        prop_assert_eq!(SimIndex::decode(&encoded).unwrap(), sim);
        let mut with_trail = encoded.clone();
        with_trail.push(0);
        prop_assert!(SimIndex::decode(&with_trail).is_err());

        // Unsorted snow_chunks and out-of-bounds spans must be rejected.
        if sim.snow_chunks.len() >= 2 {
            let mut unsorted = sim.clone();
            unsorted.snow_chunks.swap(0, 1);
            prop_assert!(unsorted.encode().is_err());
        }
        let mut oob = sim.clone();
        oob.snow_chunks[0].span = 0..(payload_end + 10);
        prop_assert!(oob.validate_extents(payload_end, false).is_err());

        let mut bundle = data;
        bundle.extend(sim.encode_trailer().unwrap());
        let (parsed, parsed_end) = SimIndex::parse_from_scene(&bundle).unwrap().unwrap();
        prop_assert_eq!(parsed_end, payload_end);
        prop_assert_eq!(parsed, sim);

        // Project two distinct frame leases; static chunks must live in shared prefix ONCE.
        let f_a = 1 + (u32::from(pick) % n_frames) as i32;
        let f_b = 1 + ((u32::from(pick) + 1) % n_frames) as i32;
        let pa = test_project_sim_bundle(bundle.clone(), &[f_a]).unwrap();
        let pb = test_project_sim_bundle(bundle, &[f_b]).unwrap();
        prop_assert!(pa.shared.0 >= 2, "P-SFR-13: expected blend + shared chunks");
        prop_assert_eq!(pa.shared.0, pb.shared.0);
        let shared_n = pa.shared.0 as usize;
        prop_assert_eq!(&pa.chunk_blake3[..shared_n], &pb.chunk_blake3[..shared_n]);

        let (proj_idx, proj_end) = SimIndex::parse_from_scene(&pa.wire).unwrap().unwrap();
        proj_idx.validate_extents(proj_end, false).unwrap();
        prop_assert_eq!(proj_idx.snow_tracks[0].frames.len(), 1);
        prop_assert!(proj_idx.snow_tracks[0].frames.contains_key(&f_a));
        let unique_hashes: BTreeSet<[u8; 32]> =
            proj_idx.snow_chunks.iter().map(|c| c.hash).collect();
        prop_assert_eq!(unique_hashes.len(), proj_idx.snow_chunks.len());

        // Zero-copy decode_with_chunks directly from projected wire slices.
        let s_span = proj_idx.snow_tracks[0].frames[&f_a].data.as_ref().unwrap();
        let decoded = cache::decode_with_chunks(&pa.wire[s_span.clone()], |h| {
            let sp = proj_idx
                .find_snow_chunk(h)
                .ok_or_else(|| SnowError::Corrupt("missing projected chunk".into()))?;
            Ok(&pa.wire[sp.clone()])
        })
        .unwrap();
        let disk_ref = cache::read_frame(&snow_dir, f_a as u32).unwrap();
        prop_assert_eq!(decoded.mesh.positions, disk_ref.mesh.positions);
        prop_assert_eq!(decoded.mesh.indices, disk_ref.mesh.indices);

        let l_span = proj_idx.liquid01_tracks[0].frames[&f_a]
            .data
            .as_ref()
            .unwrap();
        prop_assert_eq!(&pa.wire[l_span.clone()], expected_liq[&f_a].as_slice());
        let l_dec = decode_bfluid01(&pa.wire[l_span.clone()], f_a as u32).unwrap();
        prop_assert_eq!(l_dec.liquid().positions.len(), 6);
    })
    .seed(0x5530_000d)
    .runs(6)
    .property_id("P-SFR-13")
    .title("BASIM001 round-trips, rejects bad extents, and projects shared static chunks once")
    .check();
}

fn verify_standalone_reopen_binds_frames(
    reopened: &mut NativeEngine,
    expected_root: &Path,
    z0: f32,
    z1: f32,
    with_air: bool,
    expect_flushed_f0: bool,
) {
    let persisted = read_persisted_sim_sources(reopened)
        .unwrap()
        .expect("P-SFR-14: reopened .blend must carry BASIMSRC");
    assert_eq!(persisted.snow.len(), 1);
    let src = &persisted.snow[0];
    let key_dir = Path::new(&src.cache_dir);
    assert!(
        key_dir.is_absolute(),
        "P-SFR-14: cache_dir not absolute: {key_dir:?}"
    );
    assert!(key_dir.starts_with(expected_root));
    if expect_flushed_f0 {
        let flushed = fs::read(key_dir.join(cache::frame_name(0)))
            .expect("P-SFR-14: background .bsnow writer must flush frame 0 on save/park");
        assert_eq!(&flushed[..8], &cache::MAGIC_V2);
        assert!(reopened.find(Kind::Material, &src.snow_material).is_ok());
        assert!(reopened.find(Kind::Material, &src.flake_material).is_ok());
    }

    let f0 = make_chunked_snow_frame(0, 128, 0.0, z0, with_air);
    let f1 = make_chunked_snow_frame(1, 128, 0.0, z1, with_air);
    cache::write_frame(key_dir, &f0).unwrap();
    cache::write_frame(key_dir, &f1).unwrap();

    // Outside any ba-edit project, handlers::source::local must discover BASIMSRC.
    let baseline = reopened.exact_save().to_vec();
    let local = test_source_local(reopened, &json!({}))
        .unwrap()
        .expect("P-SFR-14: standalone source::local must discover BASIMSRC");
    for (frame, expected_z) in [(0i32, z0), (1i32, z1)] {
        let decoded = cache::read_frame(key_dir, frame as u32).unwrap();
        let bound = local.bind(reopened, frame).unwrap();
        let obj = reopened.find(Kind::Object, "Snow.0.Surface").unwrap();
        let mesh = reopened.ptr(obj, "data").unwrap().unwrap();
        let geo = reopened.mesh_geometry(mesh).unwrap();
        assert_eq!(geo.positions, decoded.mesh.positions);
        let max_z = geo
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_z - expected_z).abs() < 1e-2,
            "P-SFR-14: frame {frame} max_z={max_z} expected {expected_z}"
        );
        bound.finish(reopened).unwrap();
    }
    assert_eq!(reopened.exact_save(), baseline.as_slice());
}

/// P-SFR-14: `BASIMSRC` `.blend` round-trip across `session.save`, `checkpoint::save`, and `source::local` (PR #555).
#[tear_pbt::test(profile = "pr")]
fn pbt_basimsrc_roundtrip_session_save_park_and_standalone_local() {
    let _lock = GPU_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_gpu = gpu_available();
    let specs = ba_spec::SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();

    let cases = r#gen::tuple((
        r#gen::u32_range(5..=20),
        r#gen::u32_range(25..=50),
        r#gen::bool(),
    ));
    property(cases, |_, (z0_d, z1_d, with_air)| {
        let z0 = z0_d as f32 * 0.1;
        let z1 = z1_d as f32 * 0.1;
        for use_park in [false, true] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().canonicalize().unwrap();
            let cache_root = root.join("snow_cache");
            fs::create_dir_all(&cache_root).unwrap();

            let mut engine = factory_engine("CYCLES");
            let mut state = SessionState::new("pbt-basimsrc");
            if has_gpu {
                let overlay = register_snow_overlay(&mut engine, Some(&cache_root), true);
                prop_assert!(read_persisted_sim_sources(&engine).unwrap().is_none());
                state.blood_scene = Some(BloodSceneState { overlay });
            } else {
                let mat = engine.create(Kind::Material, "Snow.0.Mat").unwrap();
                let _ = mat;
                write_persisted_sim_sources(
                    &mut engine,
                    &PersistedSimSources {
                        snow: vec![PersistedSnowSource {
                            index: 0,
                            cache_dir: cache_root.to_string_lossy().into_owned(),
                            fps: 24.0,
                            last_frame: 1,
                            show_powder_mesh: false,
                            mist_density: 0.0,
                            mist_cell: 0.0,
                            snow_material: "Snow.0.Mat".into(),
                            flake_material: String::new(),
                            powder_material: String::new(),
                            contact_targets: Vec::new(),
                        }],
                        liquids: Vec::new(),
                    },
                )
                .unwrap();
            }

            if use_park {
                let park_dir = root.join("park");
                fs::create_dir_all(&park_dir).unwrap();
                let meta =
                    ba_commands::checkpoint::save(&park_dir, &mut engine, &mut state).unwrap();
                drop(state);
                drop(engine);
                let mut restored = NativeEngine::init_default(false).unwrap();
                let mut restored_state = SessionState::new("pbt-basimsrc");
                ba_commands::checkpoint::restore(
                    &park_dir,
                    &meta,
                    &mut restored,
                    &mut restored_state,
                )
                .unwrap();
                prop_assert!(restored_state.blood_scene.is_none());
                verify_standalone_reopen_binds_frames(
                    &mut restored,
                    &cache_root,
                    z0,
                    z1,
                    with_air,
                    has_gpu,
                );
            } else {
                let mut cfg = BaConfig::default();
                let saved = root.join("shot.blend");
                handlers
                    .dispatch(
                        "session.save",
                        &json!({"path": saved.to_str().unwrap()}),
                        &mut engine,
                        &mut state,
                        &mut cfg,
                        &specs,
                    )
                    .unwrap();
                let copy = root.join("sub").join("copy.blend");
                handlers
                    .dispatch(
                        "session.save",
                        &json!({"path": copy.to_str().unwrap(), "copy": true}),
                        &mut engine,
                        &mut state,
                        &mut cfg,
                        &specs,
                    )
                    .unwrap();
                let mut reopened = NativeEngine::init_default(false).unwrap();
                reopened.file_open(&saved).unwrap();
                verify_standalone_reopen_binds_frames(
                    &mut reopened,
                    &cache_root,
                    z0,
                    z1,
                    with_air,
                    has_gpu,
                );
                let mut reopened_copy = NativeEngine::init_default(false).unwrap();
                reopened_copy.file_open(&copy).unwrap();
                prop_assert!(
                    read_persisted_sim_sources(&reopened_copy)
                        .unwrap()
                        .is_some()
                );
            }
        }
    })
    .seed(0x5550_000e)
    .runs(2)
    .property_id("P-SFR-14")
    .title("BASIMSRC persists across session.save and checkpoint::save and binds via source::local")
    .check();
}

/// P-SFR-15: `CYCLES` default & `render.sequence --engine CYCLES` override (PR #553).
#[tear_pbt::test(profile = "pr")]
fn pbt_cycles_default_and_render_sequence_engine_override() {
    // Fresh Scene.new() (ba_scene_new) defaults to CYCLES when saved to .blend.
    let tmp = tempfile::tempdir().unwrap();
    let fresh_path = tmp.path().join("fresh.blend");
    let fresh_c = CString::new(fresh_path.to_str().unwrap()).unwrap();
    let mut scene = 0u64;
    unsafe {
        assert_eq!(ba_scene_new(&mut scene), BaStatus::Ok);
        assert_eq!(ba_scene_save_blend(scene, fresh_c.as_ptr()), BaStatus::Ok);
        assert_eq!(ba_scene_free(scene), BaStatus::Ok);
    }
    let mut opened = NativeEngine::init_default(false).unwrap();
    opened.file_open(&fresh_path).unwrap();
    assert_eq!(
        opened.rna_get_json("scene.render.engine").unwrap(),
        "\"CYCLES\""
    );

    let specs = ba_spec::SpecRegistry::load_all();
    let cases = r#gen::tuple((
        r#gen::u8_range(0..=4),
        r#gen::i32_range(1..=20),
        r#gen::i32_range(1..=5),
        r#gen::u32_range(2..=8),
    ));
    let engine_map = [
        ("CYCLES", "\"CYCLES\""),
        ("BLENDER_EEVEE", "\"BLENDER_EEVEE\""),
        ("EEVEE", "\"BLENDER_EEVEE\""),
        ("BLENDER_WORKBENCH", "\"BLENDER_WORKBENCH\""),
        ("WORKBENCH", "\"BLENDER_WORKBENCH\""),
    ];
    property(cases, |_, (eng_idx, f_start, f_len, dim_mul)| {
        let (input_name, expected_json) = engine_map[usize::from(eng_idx)];
        let name_c = CString::new(input_name).unwrap();

        // Scene.render_engine on standalone Document scene.
        let p = tmp.path().join(format!("sw_{eng_idx}_{f_start}.blend"));
        let pc = CString::new(p.to_str().unwrap()).unwrap();
        let mut s = 0u64;
        unsafe {
            prop_assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            prop_assert_eq!(
                ba_scene_set_render_engine(s, c"BOGUS".as_ptr()),
                BaStatus::InvalidArgument
            );
            prop_assert_eq!(ba_scene_set_render_engine(s, name_c.as_ptr()), BaStatus::Ok);
            prop_assert_eq!(ba_scene_save_blend(s, pc.as_ptr()), BaStatus::Ok);
            prop_assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
        let mut chk = NativeEngine::init_default(false).unwrap();
        chk.file_open(&p).unwrap();
        prop_assert_eq!(
            chk.rna_get_json("scene.render.engine").unwrap(),
            expected_json
        );

        // Scene.render_engine on engine-backed scene.
        let mut ov = EngineOverlay::default();
        let ((), _) = with_engine_scene_overlay(&mut chk, &mut ov, |es| unsafe {
            assert_eq!(
                ba_scene_set_render_engine(es, c"CYCLES".as_ptr()),
                BaStatus::Ok
            );
        });
        prop_assert_eq!(
            chk.rna_get_json("scene.render.engine").unwrap(),
            "\"CYCLES\""
        );

        // render.sequence farm preflight: EEVEE refused without --engine, accepted with CYCLES.
        let mut eevee = factory_engine("BLENDER_EEVEE");
        let mut state = SessionState::new("pbt-cycles-override");
        let mut cfg = BaConfig {
            farm: true,
            ..Default::default()
        };
        let out_dir = tmp.path().join(format!("out_{f_start}_{dim_mul}"));
        let dim = dim_mul * 128;
        let mut ctx = CommandContext {
            engine: &mut eevee,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &[],
        };
        let err = preflight_farm_sequence(
            &mut ctx,
            &json!({
                "out_dir": out_dir,
                "frame_start": f_start,
                "frame_end": f_start + f_len,
                "width": dim,
                "height": dim,
            }),
            false,
        )
        .unwrap_err();
        prop_assert!(err.message.contains("not_cycles"), "{}", err.message);
        prop_assert!(
            err.fix_hint
                .as_deref()
                .is_some_and(|h| h.contains("--engine CYCLES"))
        );

        let ok = preflight_farm_sequence(
            &mut ctx,
            &json!({
                "out_dir": out_dir,
                "frame_start": f_start,
                "frame_end": f_start + f_len,
                "width": dim,
                "height": dim,
                "engine": "CYCLES",
            }),
            false,
        )
        .unwrap();
        prop_assert!(ok.is_object());
        prop_assert_eq!(
            ctx.engine.rna_get_json("scene.render.engine").unwrap(),
            "\"BLENDER_EEVEE\""
        );
    })
    .seed(0x5530_000f)
    .runs(10)
    .property_id("P-SFR-15")
    .title("Scene.new defaults to CYCLES and render.sequence --engine CYCLES overrides EEVEE")
    .check();
}
