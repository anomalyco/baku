#![cfg(feature = "farm")]

use ba_commands::handlers::render::preflight_farm_sequence;
use ba_commands::render_export::fluids::Bundle;
use ba_commands::{CommandContext, NativeEngine, SessionState};
use ba_core::dom::{Kind, ResetSpec};
use ba_ffi::sim_persist::{
    PersistedLiquidSource, PersistedSimSources, PersistedSnowSource, bfluid01_frame_name,
    encode_bfluid01_bytes, write_persisted_sim_sources,
};
use ba_fluid_gpu::mesher::FluidMesh;
use ba_commands::farm_abi::sim_bundle::{self, SimIndex};
use ba_snow_gpu::{AirKind, AirborneSnow, SnowFrame, SnowMesh, cache};
use serde_json::json;
use std::fs;
use std::path::Path;

fn make_hillside_frame(frame: u32, with_air: bool) -> SnowFrame {
    // > 16384 vertices so BSNOW002 splits positions/normals/surface into
    // multiple chunks: chunk 0 is 100% static across all frames, while the
    // final chunk moves with `frame` (simulating a reindeer footprint).
    let verts = 20_000usize;
    let mut positions = Vec::with_capacity(verts);
    let mut normals = Vec::with_capacity(verts);
    let mut surface = Vec::with_capacity(verts);
    let mut velocities = Vec::with_capacity(verts);
    let mut stain = Vec::with_capacity(verts);
    let mut glaze = Vec::with_capacity(verts);
    for i in 0..verts {
        let x = (i % 200) as f32 * 0.05;
        let y = (i / 200) as f32 * 0.05;
        let is_dynamic = i >= 16_384;
        let z = if is_dynamic {
            1.0 + frame as f32 * 0.25
        } else {
            0.0
        };
        positions.push([x, y, z]);
        normals.push([0.0, 0.0, 1.0]);
        surface.push(if is_dynamic {
            [0.8, 0.5, 0.1 * frame as f32, 1.0]
        } else {
            [0.2, 0.0, 0.05, 1.0]
        });
        velocities.push([0.0, 0.0, if is_dynamic { 0.5 } else { 0.0 }]);
        stain.push(if is_dynamic {
            [0.6, 0.05, 0.05, 0.7]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        });
        glaze.push(if is_dynamic { 0.4 } else { 0.0 });
    }
    let indices = vec![0, 1, 200, 16_384, 16_385, 16_584];
    let air = if with_air {
        vec![
            AirborneSnow {
                position: [frame as f32 * 0.5, 0.0, 2.0 + frame as f32 * 0.1],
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
                position: [-0.5, frame as f32 * 0.3, 1.5],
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

fn make_small_snow_frame(frame: u32) -> SnowFrame {
    let z = frame as f32 * 0.5;
    SnowFrame {
        frame,
        mesh: SnowMesh {
            positions: vec![[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
            surface: vec![[0.3, 0.1, 0.05, 1.0]; 3],
            velocities: vec![[0.0, 0.0, 0.1]; 3],
            stain: vec![[0.5, 0.1, 0.1, 0.8]; 3],
            glaze: vec![0.25; 3],
        },
        air: Vec::new(),
        ..Default::default()
    }
}

fn make_fluid_mesh(z: f32) -> FluidMesh {
    FluidMesh {
        positions: vec![[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        velocities: vec![[0.0, 0.0, 0.2]; 3],
        indices: vec![0, 1, 2],
        active_cells: 1,
        vertex_overflow: false,
        triangle_overflow: false,
        extract_ms: 0.0,
    }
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

fn attr_names(engine: &NativeEngine, object_name: &str) -> Vec<String> {
    let obj = engine.find(Kind::Object, object_name).unwrap();
    engine
        .mesh_attributes(obj)
        .unwrap()
        .into_iter()
        .map(|a| a.name)
        .collect()
}

fn max_z(engine: &NativeEngine, object_name: &str) -> f32 {
    let obj = engine.find(Kind::Object, object_name).unwrap();
    let mesh = engine.ptr(obj, "data").unwrap().unwrap();
    let geo = engine.mesh_geometry(mesh).unwrap();
    geo.positions
        .iter()
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max)
}

fn open_worker_bundle(bundle_bytes: &[u8], worker_dir: &Path) -> (NativeEngine, Bundle) {
    let sealed_path = worker_dir.join("scene.blend");
    fs::write(&sealed_path, bundle_bytes).unwrap();
    let file = fs::File::open(&sealed_path).unwrap();
    // SAFETY: test-owned immutable file.
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let bundle = Bundle::parse(mmap).unwrap();
    let mut worker_eng = NativeEngine::init_default(false).unwrap();
    let count = worker_eng.file_open_copy(&sealed_path).unwrap();
    assert!(count > 0);
    bundle.eligible(&worker_eng).unwrap();
    (worker_eng, bundle)
}

#[test]
fn bsnow002_dedup_and_bsnow001_pack_transfer_and_bind_distinct_frames() {
    let home = tempfile::tempdir().unwrap();
    let home_root = home.path().canonicalize().unwrap();
    let v2_dir = home_root.join("snow_v2");
    let v1_dir = home_root.join("snow_v1");
    fs::create_dir_all(&v2_dir).unwrap();
    fs::create_dir_all(&v1_dir).unwrap();

    // Write 3 BSNOW002 deduplicated frames (frame 3 has no airborne snow).
    for f in 1u32..=3 {
        let frame = make_hillside_frame(f, f < 3);
        cache::write_frame(&v2_dir, &frame).unwrap();
    }
    assert!(v2_dir.join(cache::CHUNK_DIR).is_dir());

    // Write 3 self-contained inline BSNOW002 frames for a second proxy object.
    for f in 1u32..=3 {
        let bytes = cache::encode_v2(&make_small_snow_frame(f)).unwrap();
        assert_eq!(&bytes[..8], &cache::MAGIC_V2);
        // Standalone BSNOW001 (the inner 128-byte header) must be rejected.
        let inner = &bytes[32..32 + cache::HEADER_SIZE];
        assert_eq!(&inner[..8], b"BSNOW001");
        assert!(cache::decode(inner).is_err());
        assert!(cache::referenced_chunks(inner).is_err());
        fs::write(v1_dir.join(cache::frame_name(f)), bytes).unwrap();
    }

    let mut eng = factory_engine("CYCLES");
    let snow_mat = eng.create(Kind::Material, "Snow.Look").unwrap();
    let flake_mat = eng.create(Kind::Material, "Snow.Flake").unwrap();
    let _ = eng.set_bool(snow_mat, "use_fake_user", true);
    let _ = eng.set_bool(flake_mat, "use_fake_user", true);

    write_persisted_sim_sources(
        &mut eng,
        &PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: v2_dir.to_string_lossy().into_owned(),
                fps: 24.0,
                last_frame: 3,
                show_powder_mesh: true,
                mist_density: 0.0,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Flake".into(),
                contact_targets: Vec::new(),
            }],
            liquids: vec![],
        },
    )
    .unwrap();

    // Tag the factory Cube as an inline BSNOW002 proxy object.
    let cube = eng.find(Kind::Object, "Cube").unwrap();
    eng.idprop_set(
        cube,
        "baku_snow_dir",
        json!(v1_dir.to_string_lossy().into_owned()),
    )
    .unwrap();

    // Save and reopen to prove metadata survives .blend round-trip.
    let blend_path = home_root.join("shot.blend");
    eng.file_save_exact(blend_path.to_str().unwrap()).unwrap();
    let mut reopened = NativeEngine::init_default(false).unwrap();
    reopened.file_open(&blend_path).unwrap();

    Bundle::preflight(&reopened, &[1, 2, 3]).unwrap();
    let scratch = home_root.join("scratch");
    fs::create_dir_all(&scratch).unwrap();
    let captured = Bundle::capture_detailed(&reopened, &scratch, &[1, 2, 3], true)
        .unwrap()
        .expect("expected BASIM001 bundle");
    assert!(captured.bytes.ends_with(sim_bundle::MAGIC));
    assert!(captured.external());

    // Verify BSNOW002 chunks are deduplicated inside the binary BASIM001 trailer.
    let (sim, payload_end) = SimIndex::parse_from_scene(&captured.bytes)
        .unwrap()
        .unwrap();
    sim.validate_extents(payload_end, true).unwrap();
    let total_refs: usize = sim.snow_tracks[0]
        .frames
        .values()
        .map(|s| s.chunk_refs.len())
        .sum();
    assert!(
        !sim.snow_chunks.is_empty() && sim.snow_chunks.len() < total_refs,
        "expected deduplicated chunks: unique={} < total_refs={}",
        sim.snow_chunks.len(),
        total_refs
    );
    let wire_bytes = captured.bytes.to_vec();
    drop(captured);

    // Remove the entire home directory so the simulated worker cannot read any host cache path!
    drop(home);

    let worker = tempfile::tempdir().unwrap();
    let worker_scratch = worker.path().join("jobs");
    fs::create_dir_all(&worker_scratch).unwrap();
    let (mut worker_eng, bundle) = open_worker_bundle(&wire_bytes, worker.path());
    let baseline = worker_eng.exact_save().to_vec();

    let mut v2_heights = Vec::new();
    let mut v1_heights = Vec::new();
    let mut flake_heights = Vec::new();
    for frame in 1..=3 {
        let bound = bundle.bind(&mut worker_eng, frame, &worker_scratch).unwrap();
        v2_heights.push(max_z(&worker_eng, "Snow.0.Surface"));
        v1_heights.push(max_z(&worker_eng, "Cube"));

        let attrs = attr_names(&worker_eng, "Snow.0.Surface");
        for expected in ["snow_state", "snow_stain", "snow_glaze", "custom_normal"] {
            assert!(
                attrs.iter().any(|a| a == expected),
                "frame {frame} missing attribute {expected} in {attrs:?}"
            );
        }
        let surf_obj = worker_eng.find(Kind::Object, "Snow.0.Surface").unwrap();
        let slots = worker_eng.material_slots(surf_obj).unwrap();
        assert_eq!(slots.len(), 1);
        assert!(slots[0].is_some());

        if frame < 3 {
            assert!(worker_eng.find(Kind::Object, "Snow.0.Flakes").is_ok());
            assert!(worker_eng.find(Kind::Object, "Snow.0.Powder").is_ok());
            flake_heights.push(max_z(&worker_eng, "Snow.0.Flakes"));
        } else {
            assert!(worker_eng.find(Kind::Object, "Snow.0.Flakes").is_err());
            assert!(worker_eng.find(Kind::Object, "Snow.0.Powder").is_err());
        }

        bound.finish(&mut worker_eng).unwrap();
        assert_eq!(worker_eng.exact_save(), baseline.as_slice());
    }

    assert!(
        (v2_heights[1] - v2_heights[0]) > 0.2 && (v2_heights[2] - v2_heights[1]) > 0.2,
        "expected distinct animated BSNOW002 heights, got {v2_heights:?}"
    );
    assert!(
        (v1_heights[1] - v1_heights[0]) > 0.4 && (v1_heights[2] - v1_heights[1]) > 0.4,
        "expected distinct animated inline BSNOW002 heights, got {v1_heights:?}"
    );
    assert!(
        (flake_heights[1] - flake_heights[0]).abs() > 0.05,
        "expected distinct animated airborne flake heights, got {flake_heights:?}"
    );
}

#[test]
fn coupled_snow_and_bfluid01_transfers_cleanly_to_worker() {
    let home = tempfile::tempdir().unwrap();
    let home_root = home.path().canonicalize().unwrap();
    let snow_dir = home_root.join("snow");
    let liq_dir = home_root.join("liquid");
    fs::create_dir_all(&snow_dir).unwrap();
    fs::create_dir_all(&liq_dir).unwrap();

    for f in 1u32..=2 {
        cache::write_frame(&snow_dir, &make_small_snow_frame(f)).unwrap();
        let z = f as f32 * 0.75;
        let bfluid = encode_bfluid01_bytes(
            f,
            make_fluid_mesh(z),
            Some(make_fluid_mesh(z + 1.0)),
            Some((make_fluid_mesh(z - 0.1), vec![0.2, 0.5, 0.9])),
        )
        .unwrap();
        fs::write(liq_dir.join(bfluid01_frame_name(f)), bfluid).unwrap();
    }

    let mut eng = factory_engine("CYCLES");
    for name in ["Snow.Look", "Snow.Flake", "Liquid.Body", "Liquid.Spray", "Liquid.Pool"] {
        let m = eng.create(Kind::Material, name).unwrap();
        let _ = eng.set_bool(m, "use_fake_user", true);
    }
    write_persisted_sim_sources(
        &mut eng,
        &PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: snow_dir.to_string_lossy().into_owned(),
                fps: 24.0,
                last_frame: 2,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.0,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Flake".into(),
                contact_targets: Vec::new(),
            }],
            liquids: vec![PersistedLiquidSource {
                index: 0,
                cache_dir: liq_dir.to_string_lossy().into_owned(),
                fps: 24.0,
                body_material: "Liquid.Body".into(),
                spray_material: "Liquid.Spray".into(),
                pool_material: "Liquid.Pool".into(),
            }],
        },
    )
    .unwrap();

    let scratch = home_root.join("scratch");
    fs::create_dir_all(&scratch).unwrap();
    let captured = Bundle::capture_detailed(&eng, &scratch, &[1, 2], true)
        .unwrap()
        .unwrap();
    assert!(captured.bytes.ends_with(sim_bundle::MAGIC));
    let wire_bytes = captured.bytes.to_vec();
    drop(captured);
    drop(home);

    let worker = tempfile::tempdir().unwrap();
    let worker_scratch = worker.path().join("jobs");
    fs::create_dir_all(&worker_scratch).unwrap();
    let (mut worker_eng, bundle) = open_worker_bundle(&wire_bytes, worker.path());

    let mut liq_z = Vec::new();
    let mut snow_z = Vec::new();
    for frame in 1..=2 {
        let bound = bundle.bind(&mut worker_eng, frame, &worker_scratch).unwrap();
        snow_z.push(max_z(&worker_eng, "Snow.0.Surface"));
        liq_z.push(max_z(&worker_eng, "Fluid.0.Liquid"));
        assert!(worker_eng.find(Kind::Object, "Fluid.0.Spray").is_ok());
        let wet_attrs = attr_names(&worker_eng, "Fluid.0.Wetting.0");
        assert!(wet_attrs.iter().any(|a| a == "wet_mask"), "{wet_attrs:?}");
        bound.finish(&mut worker_eng).unwrap();
    }
    assert!((snow_z[1] - snow_z[0]) > 0.4, "{snow_z:?}");
    assert!((liq_z[1] - liq_z[0]) > 0.6, "{liq_z:?}");
}

#[test]
fn eevee_scene_accepted_by_farm_preflight_with_engine_cycles_override() {
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("frames");
    let mut engine = factory_engine("BLENDER_EEVEE");
    let mut state = SessionState::new("farm-engine-override");
    let mut config = ba_core::engine_abi::BaConfig {
        farm: true,
        ..Default::default()
    };
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    assert!(ba_commands::spec_abi::SpecRegistry::find_command("render.sequence").is_some());

    let mut ctx = CommandContext {
        engine: &mut engine,
        state: &mut state,
        config: &mut config,
        registry: &specs,
        registered_commands: &[],
    };

    // Without --engine, an EEVEE scene is still refused fail-fast with a helpful hint.
    let err = preflight_farm_sequence(
        &mut ctx,
        &json!({"out_dir": out_dir, "frame_start": 1, "frame_end": 2, "width": 512, "height": 512}),
        false,
    )
    .unwrap_err();
    assert!(err.message.contains("not_cycles"), "{}", err.message);
    assert!(
        err.fix_hint
            .as_deref()
            .is_some_and(|h| h.contains("--engine CYCLES")),
        "{:?}",
        err.fix_hint
    );

    // With --engine CYCLES, preflight succeeds and restores the session's engine afterward.
    let ok = preflight_farm_sequence(
        &mut ctx,
        &json!({
            "out_dir": out_dir,
            "frame_start": 1,
            "frame_end": 2,
            "width": 512,
            "height": 512,
            "engine": "CYCLES",
        }),
        false,
    )
    .expect("EEVEE scene with engine=CYCLES must pass farm preflight");
    assert!(ok.is_object());
    assert_eq!(
        ctx.engine.rna_get_json("scene.render.engine").unwrap(),
        "\"BLENDER_EEVEE\""
    );

    // Invalid engine is rejected cleanly.
    let bad = preflight_farm_sequence(
        &mut ctx,
        &json!({
            "out_dir": out_dir,
            "frame_start": 1,
            "frame_end": 2,
            "engine": "BOGUS",
        }),
        false,
    )
    .unwrap_err();
    assert!(bad.message.contains("Unsupported render engine"), "{}", bad.message);
}

fn attach_disk_backed_snow_overlay(
    engine: &mut NativeEngine,
    cache_root: &Path,
) -> ba_ffi::EngineOverlay {
    use ba_ffi::{
        BA_SNOW_SOLID_PLANE, BaSnowConfig, BaSnowCover, BaSnowLook, BaSnowMaterial, BaSnowSolid,
        BaStatus, EngineOverlay, ba_scene_export_bsg1, ba_scene_find_object, ba_scene_frame,
        ba_scene_snow, ba_snow_material, with_engine_scene_overlay,
    };
    use std::ffi::CString;

    let verts: [f32; 12] = [
        -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    engine
        .mesh_upload("Ground", &verts, &[0, 1, 2, 0, 2, 3], &[3, 3], true)
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut overlay = EngineOverlay::default();
    let cache_c = CString::new(cache_root.to_str().unwrap()).unwrap();
    let ground_c = CString::new("Ground").unwrap();
    let tmp_bsg = tempfile::tempdir().unwrap();
    let desc_c = CString::new(tmp_bsg.path().join("f0.bsg1").to_str().unwrap()).unwrap();
    let arena_c = CString::new(tmp_bsg.path().join("f0.arena").to_str().unwrap()).unwrap();

    let ((), _) = with_engine_scene_overlay(engine, &mut overlay, |scene| {
        let mut ground_id = 0u32;
        assert_eq!(
            unsafe { ba_scene_find_object(scene, ground_c.as_ptr(), &mut ground_id) },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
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
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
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
                    cache_c.as_ptr(),
                    &mut out,
                )
            },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
        assert_eq!(out, 0);
        // Sample frame 0 so the background .bsnow writer is engaged before save/park.
        assert_eq!(ba_scene_frame(scene, 0), BaStatus::Ok);
        assert_eq!(
            unsafe {
                ba_scene_export_bsg1(scene, desc_c.as_ptr(), arena_c.as_ptr(), 16, 16, 1)
            },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
    });
    assert!(overlay.has_snow());
    overlay
}

fn assert_reopened_binds_animated_bsnow002(reopened: &mut NativeEngine, expected_root: &Path) {
    use ba_commands::render_export::fluids::Local;
    use ba_ffi::sim_persist::read_persisted_sim_sources;

    let persisted = read_persisted_sim_sources(reopened)
        .unwrap()
        .expect("reopened .blend must carry BASIMSRC (baku_sim_sources)");
    assert_eq!(persisted.snow.len(), 1);
    let src = &persisted.snow[0];
    let key_dir = Path::new(&src.cache_dir);
    assert!(key_dir.is_absolute(), "cache_dir must be absolute: {key_dir:?}");
    assert!(
        key_dir.starts_with(expected_root),
        "cache_dir {key_dir:?} should live under {expected_root:?}"
    );
    // Background writer for frame 0 must have been flushed before the .blend was written.
    let flushed_f0 = fs::read(key_dir.join(cache::frame_name(0)))
        .expect("frame 0 .bsnow must be flushed to disk on save/park");
    assert_eq!(&flushed_f0[..8], &cache::MAGIC_V2);

    // Referenced snow materials must survive save (including unused-datablock stripping).
    assert!(
        reopened.find(Kind::Material, &src.snow_material).is_ok(),
        "missing snow material '{}'",
        src.snow_material
    );
    assert!(
        reopened.find(Kind::Material, &src.flake_material).is_ok(),
        "missing flake material '{}'",
        src.flake_material
    );

    // Replace cache frames 0 and 1 with deterministic chunked BSNOW002 geometry
    // and verify exact animated vertex binding on the reopened engine.
    let f0 = make_hillside_frame(0, true);
    let f1 = make_hillside_frame(1, true);
    cache::write_frame(key_dir, &f0).unwrap();
    cache::write_frame(key_dir, &f1).unwrap();
    assert!(key_dir.join(cache::CHUNK_DIR).is_dir());

    let baseline = reopened.exact_save().to_vec();
    let local = Local::discover_sim_only(reopened)
        .unwrap()
        .expect("Local::discover_sim_only must find persisted BASIMSRC");
    let mut heights = Vec::new();
    for frame in [0i32, 1i32] {
        let decoded = cache::read_frame(key_dir, frame as u32).unwrap();
        let bound = local.bind(reopened, frame).unwrap();
        let obj = reopened
            .find(Kind::Object, "Snow.0.Surface")
            .expect("Snow.0.Surface must be bound");
        let mesh = reopened.ptr(obj, "data").unwrap().unwrap();
        let geo = reopened.mesh_geometry(mesh).unwrap();
        assert_eq!(
            geo.positions.len(),
            decoded.mesh.positions.len(),
            "frame {frame} vertex count mismatch"
        );
        assert!(
            geo.positions == decoded.mesh.positions,
            "frame {frame} snow positions must match decoded BSNOW002 exactly"
        );
        heights.push(max_z(reopened, "Snow.0.Surface"));
        let slots = reopened.material_slots(obj).unwrap();
        assert_eq!(slots.len(), 1);
        assert!(slots[0].is_some(), "frame {frame} snow material must be assigned");
        bound.finish(reopened).unwrap();
    }
    assert!((heights[0] - 1.0).abs() < 1e-3, "frame 0 height: {heights:?}");
    assert!((heights[1] - 1.25).abs() < 1e-3, "frame 1 height: {heights:?}");
    assert_eq!(reopened.exact_save(), baseline.as_slice());
}

#[test]
fn session_save_persists_bsnow002_and_reopen_binds_animated_frames() {
    use ba_commands::HandlerRegistry;
    use ba_commands::handlers::blood::BloodSceneState;
    use ba_ffi::sim_persist::read_persisted_sim_sources;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let cache_root = root.join("snow_cache");
    fs::create_dir_all(&cache_root).unwrap();

    let mut engine = factory_engine("CYCLES");
    let overlay = attach_disk_backed_snow_overlay(&mut engine, &cache_root);
    assert!(
        read_persisted_sim_sources(&engine).unwrap().is_none(),
        "precondition: BASIMSRC is not yet embedded before session.save"
    );

    let mut state = SessionState::new("save-bsnow");
    state.blood_scene = Some(BloodSceneState { overlay });
    let mut cfg = ba_core::engine_abi::BaConfig::default();
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();

    let saved_path = root.join("shot.blend");
    handlers
        .dispatch(
            "session.save",
            &json!({"path": saved_path.to_str().unwrap()}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.save must succeed");

    let copy_path = root.join("sub").join("copy.blend");
    handlers
        .dispatch(
            "session.save",
            &json!({"path": copy_path.to_str().unwrap(), "copy": true}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.save copy must succeed");

    let mut reopened = NativeEngine::init_default(false).unwrap();
    reopened.file_open(&saved_path).unwrap();
    assert_reopened_binds_animated_bsnow002(&mut reopened, &cache_root);

    let mut reopened_copy = NativeEngine::init_default(false).unwrap();
    reopened_copy.file_open(&copy_path).unwrap();
    assert!(
        read_persisted_sim_sources(&reopened_copy)
            .unwrap()
            .is_some(),
        "session.save copy must also carry BASIMSRC"
    );
}

#[test]
fn checkpoint_save_and_restore_persists_bsnow002_on_unsaved_session() {
    use ba_commands::handlers::blood::BloodSceneState;
    use ba_ffi::sim_persist::read_persisted_sim_sources;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let cache_root = root.join("snow_cache");
    let park_dir = root.join("park");
    fs::create_dir_all(&cache_root).unwrap();
    fs::create_dir_all(&park_dir).unwrap();

    let mut engine = factory_engine("CYCLES");
    assert!(engine.file_path().is_empty());
    let overlay = attach_disk_backed_snow_overlay(&mut engine, &cache_root);
    assert!(
        read_persisted_sim_sources(&engine).unwrap().is_none(),
        "precondition: BASIMSRC is not yet embedded before checkpoint::save"
    );

    let mut state = SessionState::new("park-bsnow");
    state.blood_scene = Some(BloodSceneState { overlay });
    let meta = ba_commands::checkpoint::save(&park_dir, &mut engine, &mut state)
        .expect("checkpoint::save must flush and embed BASIMSRC");
    // Drop the parked session so its scratch-dir flock is released before waking.
    drop(state);
    drop(engine);

    let mut restored = NativeEngine::init_default(false).unwrap();
    let mut restored_state = SessionState::new("park-bsnow");
    ba_commands::checkpoint::restore(&park_dir, &meta, &mut restored, &mut restored_state)
        .expect("checkpoint::restore must verify digest and load BASIMSRC");
    assert!(restored_state.blood_scene.is_none());
    assert!(restored.file_path().is_empty());
    assert_reopened_binds_animated_bsnow002(&mut restored, &cache_root);
}

fn attach_uncached_snow_overlay(
    engine: &mut NativeEngine,
    default_cache_dir: &Path,
) -> ba_ffi::EngineOverlay {
    use ba_ffi::{
        BA_SNOW_SOLID_PLANE, BaSnowConfig, BaSnowCover, BaSnowLook, BaSnowMaterial, BaSnowSolid,
        BaStatus, EngineOverlay, ba_scene_find_object, ba_scene_snow, ba_snow_material,
        with_engine_scene_overlay,
    };
    use std::ffi::CString;

    let verts: [f32; 12] = [
        -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    engine
        .mesh_upload("Ground", &verts, &[0, 1, 2, 0, 2, 3], &[3, 3], true)
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut overlay = EngineOverlay::default();
    overlay.set_default_snow_cache_dir(Some(default_cache_dir.to_path_buf()));
    let ground_c = CString::new("Ground").unwrap();

    let ((), _) = with_engine_scene_overlay(engine, &mut overlay, |scene| {
        let mut ground_id = 0u32;
        assert_eq!(
            unsafe { ba_scene_find_object(scene, ground_c.as_ptr(), &mut ground_id) },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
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
            last_frame: 2,
        };
        let mut packed = BaSnowMaterial::default();
        assert_eq!(
            unsafe { ba_snow_material(c"packed".as_ptr(), &mut packed) },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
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
        // Pass NULL cache_dir (just like `s.snow(baku.Snow { ... })` with omitted `cache`),
        // and do NOT sample/export or call snow_materialize inside the script.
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
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
        assert_eq!(out, 0);
    });
    assert!(overlay.has_snow());
    overlay
}

#[test]
fn uncached_snow_overlay_auto_caches_saves_to_blendcache_and_fails_loudly() {
    use ba_commands::HandlerRegistry;
    use ba_commands::handlers::blood::{BloodSceneState, persist_sim_sources};
    use ba_commands::render_export::fluids::Local;
    use ba_ffi::sim_persist::read_persisted_sim_sources;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut cfg = ba_core::engine_abi::BaConfig {
        cache_dir: Some(root.join("cache")),
        ..Default::default()
    };
    let mut state = SessionState::new("auto-bsnow");
    let auto_snow_root = state.ensure_auto_snow_cache_dir(&cfg);
    let session_auto_dir = state.auto_sim_cache_dir.clone().unwrap();

    let mut engine = factory_engine("CYCLES");
    let overlay = attach_uncached_snow_overlay(&mut engine, &auto_snow_root);
    state.blood_scene = Some(BloodSceneState { overlay });

    // 1. Persisting an uncached s.snow() must NOT silently skip it, and its
    //    auto cache directory must be allowed by Home farm export policy.
    assert!(persist_sim_sources(&mut engine, &mut state).unwrap());
    let persisted = read_persisted_sim_sources(&engine)
        .unwrap()
        .expect("uncached s.snow() must persist BASIMSRC");
    assert_eq!(persisted.snow.len(), 1);
    let auto_key_dir = std::path::PathBuf::from(&persisted.snow[0].cache_dir);
    assert!(auto_key_dir.starts_with(&auto_snow_root));
    assert!(
        !ba_ffi::sim_persist::is_protected_baku_cache_path(&auto_key_dir),
        "auto snow cache {auto_key_dir:?} must not be denied by farm export policy"
    );

    // 2. On-demand frame solving writes and flushes .bsnow frames without snow_materialize.
    {
        let bs = state.blood_scene.as_mut().unwrap();
        ba_ffi::engine_ensure_sim_frames(&mut engine, &mut bs.overlay, &[2, 0])
            .expect("engine_ensure_sim_frames must solve and flush frames 0..=2");
    }
    for f in 0..=2u32 {
        let p = auto_key_dir.join(cache::frame_name(f));
        let raw = fs::read(&p).unwrap_or_else(|e| panic!("missing {}: {e}", p.display()));
        assert_eq!(&raw[..8], &cache::MAGIC_V2);
    }

    // 3. Farm preflight succeeds directly on the unsaved session's auto cache.
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    let registered = handlers.names();
    {
        let mut ctx = CommandContext {
            engine: &mut engine,
            state: &mut state,
            config: &mut cfg,
            registry: &specs,
            registered_commands: &registered,
        };
        let pf = preflight_farm_sequence(
            &mut ctx,
            &json!({"frame_start": 0, "frame_end": 2, "out_dir": root.join("out")}),
            false,
        )
        .expect("farm preflight must accept auto-cached snow on unsaved session");
        assert_eq!(pf["eligible"], true, "preflight: {pf}");
    }

    // 4. session.save (copy: true) writes sibling blendcache_copy/snow without
    //    repointing the live session.
    let copy_path = root.join("sub").join("copy.blend");
    handlers
        .dispatch(
            "session.save",
            &json!({"path": copy_path.to_str().unwrap(), "copy": true}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.save copy must succeed");
    let live_after_copy = read_persisted_sim_sources(&engine).unwrap().unwrap();
    assert_eq!(
        live_after_copy.snow[0].cache_dir,
        auto_key_dir.to_string_lossy(),
        "copy save must not repoint live session BASIMSRC"
    );
    let mut reopened_copy = NativeEngine::init_default(false).unwrap();
    reopened_copy.file_open(&copy_path).unwrap();
    let copy_persisted = read_persisted_sim_sources(&reopened_copy).unwrap().unwrap();
    let copy_key_dir = std::path::PathBuf::from(&copy_persisted.snow[0].cache_dir);
    assert!(
        copy_key_dir.starts_with(root.join("sub").join("blendcache_copy").join("snow")),
        "copy cache dir: {copy_key_dir:?}"
    );
    assert!(copy_key_dir.join(cache::frame_name(2)).is_file());

    // 5. session.save relocates auto cache to sibling blendcache_shot/snow, and
    //    dropping SessionState cleans up the temporary session auto-cache dir.
    let saved_path = root.join("shot.blend");
    handlers
        .dispatch(
            "session.save",
            &json!({"path": saved_path.to_str().unwrap()}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("session.save must succeed");
    drop(state);
    drop(engine);
    assert!(
        !session_auto_dir.exists(),
        "session-owned auto snow cache {session_auto_dir:?} must be cleaned up on drop"
    );

    // 6. Reopen in a fresh engine and verify binding works for frames 0 and 2.
    let mut reopened = NativeEngine::init_default(false).unwrap();
    reopened.file_open(&saved_path).unwrap();
    let saved_persisted = read_persisted_sim_sources(&reopened).unwrap().unwrap();
    let saved_key_dir = std::path::PathBuf::from(&saved_persisted.snow[0].cache_dir);
    assert!(
        saved_key_dir.starts_with(root.join("blendcache_shot").join("snow")),
        "saved cache dir: {saved_key_dir:?}"
    );
    let local = Local::discover_sim_only(&reopened)
        .unwrap()
        .expect("reopened .blend must discover BASIMSRC");
    for f in [0i32, 2i32] {
        let bound = local.bind(&mut reopened, f).expect("bind saved snow frame");
        assert!(reopened.find(Kind::Object, "Snow.0.Surface").is_ok());
        bound.finish(&mut reopened).unwrap();
    }

    // 7. Zero silent omission: missing or corrupt .bsnow frames fail loudly.
    let f2_path = saved_key_dir.join(cache::frame_name(2));
    fs::remove_file(&f2_path).unwrap();
    let missing_err = local
        .bind(&mut reopened, 2)
        .err()
        .expect("missing .bsnow frame must fail loudly");
    let missing_msg = format!("{missing_err:#}");
    assert!(
        missing_msg.contains("snow_000002.bsnow"),
        "missing error must name file: {missing_msg}"
    );

    let f0_path = saved_key_dir.join(cache::frame_name(0));
    fs::write(&f0_path, b"NOTBSNOWgarbage!").unwrap();
    let corrupt_err = local
        .bind(&mut reopened, 0)
        .err()
        .expect("corrupt .bsnow frame must fail loudly");
    let corrupt_msg = format!("{corrupt_err:#}");
    assert!(
        corrupt_msg.contains("snow_000000.bsnow") && corrupt_msg.contains("BSNOW002"),
        "corrupt error must name file and cause: {corrupt_msg}"
    );
}

#[test]
fn checkpoint_save_retains_auto_snow_cache_on_unsaved_session() {
    use ba_commands::handlers::blood::BloodSceneState;
    use ba_commands::render_export::fluids::Local;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let park_dir = root.join("park");
    fs::create_dir_all(&park_dir).unwrap();
    let cfg = ba_core::engine_abi::BaConfig {
        cache_dir: Some(root.join("cache")),
        ..Default::default()
    };

    let mut state = SessionState::new("park-auto-bsnow");
    let auto_snow_root = state.ensure_auto_snow_cache_dir(&cfg);
    let session_auto_dir = state.auto_sim_cache_dir.clone().unwrap();
    let mut engine = factory_engine("CYCLES");
    let overlay = attach_uncached_snow_overlay(&mut engine, &auto_snow_root);
    state.blood_scene = Some(BloodSceneState { overlay });
    {
        let bs = state.blood_scene.as_mut().unwrap();
        ba_ffi::engine_ensure_sim_frames(&mut engine, &mut bs.overlay, &[0]).unwrap();
    }

    let meta = ba_commands::checkpoint::save(&park_dir, &mut engine, &mut state)
        .expect("checkpoint::save must persist auto-cached snow");
    assert!(state.keep_auto_sim_cache);
    drop(state);
    drop(engine);
    assert!(
        session_auto_dir.exists(),
        "parked unsaved session must retain its auto snow cache"
    );

    let mut restored = NativeEngine::init_default(false).unwrap();
    let mut restored_state = SessionState::new("park-auto-bsnow");
    ba_commands::checkpoint::restore(&park_dir, &meta, &mut restored, &mut restored_state)
        .expect("checkpoint::restore must succeed");
    let local = Local::discover_sim_only(&restored)
        .unwrap()
        .expect("restored session must discover BASIMSRC");
    let bound = local.bind(&mut restored, 0).expect("bind parked snow frame 0");
    assert!(restored.find(Kind::Object, "Snow.0.Surface").is_ok());
    bound.finish(&mut restored).unwrap();
}

/// A jet that only starts at frame 4 beside one that runs from the start, with
/// no cache directory and nothing sampled: what `s.blood_jet(...)` leaves behind.
fn attach_uncached_liquid(engine: &mut NativeEngine, overlay: &mut ba_ffi::EngineOverlay) {
    use ba_ffi::{
        BA_EMITTER_JET, BaEmitter, BaLiquidDomain, BaLiquidLook, BaObstacle, BaStatus,
        ba_scene_liquid, with_engine_scene_overlay,
    };

    let jet = |x: f32, start_frame, end_frame| BaEmitter {
        kind: BA_EMITTER_JET,
        continuous: 1,
        start_frame,
        end_frame,
        p0: [x, 0.0, 0.3],
        p1: [0.0, 0.0, -2.5],
        velocity: [0.0, 0.0, -2.5],
        r0: 0.05,
        spread: 0.1,
        turbulence: 0.1,
        jitter: -1.0,
        ..Default::default()
    };
    let domain = BaLiquidDomain {
        min: [-0.4, -0.4, -0.1],
        max: [0.4, 0.4, 0.4],
        grid: [32, 32, 20],
        rate: 90.0,
        weber: 1.8,
        eject: 0.26,
        custom_splash: 1,
        ..Default::default()
    };
    let floor = BaObstacle {
        scene: 0,
        id: 0,
        sticky: 1,
        center: [0.0, 0.0, -0.06],
        half_extents: [0.4, 0.4, 0.04],
        adhesion: -1.0,
        friction: -1.0,
    };
    let emitters = [jet(-0.15, 0, 3), jet(0.15, 4, 9)];
    let ((), _) = with_engine_scene_overlay(engine, overlay, |scene| {
        assert_eq!(
            unsafe {
                ba_scene_liquid(
                    scene,
                    c"blood".as_ptr(),
                    u32::MAX,
                    &domain,
                    &BaLiquidLook::default(),
                    emitters.as_ptr(),
                    emitters.len(),
                    &floor,
                    1,
                )
            },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
    });
}

/// Run `render.sequence` against a cloud worker stand-in and return the sealed
/// scene it was handed.
fn sealed_by_render_sequence(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut ba_core::engine_abi::BaConfig,
    frames: &[i32],
    out_dir: &Path,
) -> Result<Vec<u8>, ba_core::engine_abi::CommandError> {
    use ba_commands::farm_abi::{FarmClient, Outcome, RenderLane, RunSpec};
    use std::{cell::RefCell, rc::Rc};

    struct Cloud(Rc<RefCell<Vec<u8>>>);
    impl FarmClient for Cloud {
        fn skip_home(&self) -> bool {
            true
        }
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {}
        fn run(
            &self,
            _: &RunSpec,
            scene: &[u8],
            _: &mut dyn RenderLane,
        ) -> Result<Outcome, ba_core::engine_abi::CommandError> {
            *self.0.borrow_mut() = scene.to_vec();
            Ok(Outcome::Local("no_compatible_worker"))
        }
    }

    let sealed = Rc::new(RefCell::new(Vec::new()));
    ba_commands::render_plan::install(Some(Box::new(Cloud(sealed.clone()))));
    cfg.farm = true;
    let result = ba_commands::HandlerRegistry::new().dispatch(
        "render.sequence",
        &json!({"frames": frames, "out_dir": out_dir, "samples": 1}),
        engine,
        state,
        cfg,
        &ba_commands::spec_abi::SpecRegistry::load_all(),
    );
    ba_commands::render_plan::install(None);
    let err = result.expect_err("the stand-in renders nothing");
    let sealed = sealed.take();
    if sealed.is_empty() {
        Err(err)
    } else {
        Ok(sealed)
    }
}

/// Seal the session the way a pod does at the end of `ba run --cloud-only`.
fn sealed_by_remote_run(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut ba_core::engine_abi::BaConfig,
    frames: &[i32],
    out: &Path,
) -> Result<Vec<u8>, ba_core::engine_abi::CommandError> {
    let mut ctx = CommandContext {
        engine,
        state,
        config: cfg,
        registry: &ba_commands::spec_abi::SpecRegistry::load_all(),
        registered_commands: &[],
    };
    let spec = ba_commands::farm_abi::remote_run::RemoteRunSpec {
        frames: frames.to_vec(),
        samples: Some(1),
        ..Default::default()
    };
    let meta = ba_commands::handlers::remote_run::pack_remote_scene(&mut ctx, &spec, out)?;
    assert!(meta.has_sim_bundle && meta.sim_bytes > 0, "{meta:?}");
    Ok(fs::read(out).unwrap())
}

fn positions(engine: &NativeEngine, object_name: &str) -> Vec<[f32; 3]> {
    let Ok(object) = engine.find(Kind::Object, object_name) else {
        return Vec::new();
    };
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    engine.mesh_geometry(mesh).unwrap().positions
}

/// The liquid a worker shows for each frame of a sealed scene.
fn replayed_liquid(sealed: &[u8], frames: &[i32]) -> Vec<Vec<[f32; 3]>> {
    let (index, _) = SimIndex::parse_from_scene(sealed)
        .unwrap()
        .expect("sealed scene must carry BASIM001");
    assert_eq!(index.liquid01_tracks.len(), 1);
    let worker = tempfile::tempdir().unwrap();
    let (mut engine, bundle) = open_worker_bundle(sealed, worker.path());
    assert!(bundle.external());
    frames
        .iter()
        .map(|&frame| {
            let bound = bundle.bind(&mut engine, frame, worker.path()).unwrap();
            let shown = positions(&engine, "Fluid.0.Liquid");
            bound.finish(&mut engine).unwrap();
            shown
        })
        .collect()
}

fn liquid_session(root: &Path, name: &str) -> (NativeEngine, SessionState, ba_core::engine_abi::BaConfig) {
    let cfg = ba_core::engine_abi::BaConfig {
        cache_dir: Some(root.join("cache")),
        ..Default::default()
    };
    let mut state = SessionState::new(name);
    let mut overlay = ba_ffi::EngineOverlay::default();
    overlay.set_default_snow_cache_dir(Some(state.ensure_auto_snow_cache_dir(&cfg)));
    let mut engine = factory_engine("CYCLES");
    attach_uncached_liquid(&mut engine, &mut overlay);
    state.blood_scene = Some(ba_commands::handlers::blood::BloodSceneState { overlay });
    (engine, state, cfg)
}

#[test]
fn uncached_liquid_plays_on_workers_from_both_farm_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let frames = [-2, 0, 1, 3, 10];

    let (mut engine, mut state, mut cfg) = liquid_session(&root, "liquid-seq");
    // The frame a finished script leaves on show, which every pod used to repeat.
    let bs = state.blood_scene.as_mut().unwrap();
    ba_ffi::engine_materialize_overlay(&mut engine, &mut bs.overlay, 1).unwrap();
    let left_on_show = positions(&engine, "Fluid.0.Liquid");
    let sealed = sealed_by_render_sequence(
        &mut engine,
        &mut state,
        &mut cfg,
        &frames,
        &root.join("out"),
    )
    .expect("render.sequence must seal the live liquid");
    let sequence = replayed_liquid(&sealed, &frames);

    let (mut engine, mut state, mut cfg) = liquid_session(&root, "liquid-run");
    let sealed = sealed_by_remote_run(
        &mut engine,
        &mut state,
        &mut cfg,
        &frames,
        &root.join("run.scene"),
    )
    .expect("a remote run must seal the live liquid");
    let remote_run = replayed_liquid(&sealed, &frames);

    assert_eq!(sequence[2].len(), left_on_show.len());
    for shown in [&sequence, &remote_run] {
        assert_eq!(shown[0], shown[1], "before frame 0 the liquid is at rest");
        for pair in shown[1..].windows(2) {
            assert_ne!(pair[0], pair[1], "the liquid stands still on the worker");
        }
        // The second jet starts at frame 4, on the other side.
        let reaches = |frame: &[[f32; 3]]| frame.iter().any(|p| p[0] > 0.1);
        assert!(!reaches(&shown[3]) && reaches(&shown[4]));
    }
}

#[test]
fn coupled_snow_and_live_liquid_play_together_on_workers() {
    use ba_commands::handlers::blood::BloodSceneState;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut cfg = ba_core::engine_abi::BaConfig {
        cache_dir: Some(root.join("cache")),
        ..Default::default()
    };
    let mut state = SessionState::new("coupled-liquid");
    let auto_root = state.ensure_auto_snow_cache_dir(&cfg);
    let mut engine = factory_engine("CYCLES");
    let mut overlay = attach_uncached_snow_overlay(&mut engine, &auto_root);
    attach_uncached_liquid(&mut engine, &mut overlay);
    state.blood_scene = Some(BloodSceneState { overlay });

    let frames = [0, 1, 2];
    let sealed = sealed_by_render_sequence(
        &mut engine,
        &mut state,
        &mut cfg,
        &frames,
        &root.join("out"),
    )
    .expect("render.sequence must seal coupled snow and liquid");
    let (index, _) = SimIndex::parse_from_scene(&sealed).unwrap().unwrap();
    assert_eq!(index.snow_tracks.len(), 1);
    let shown = replayed_liquid(&sealed, &frames);
    assert!(shown[1] != shown[0] && shown[2] != shown[1]);

    // Both sides share the key of the coupled solve.
    let bs = state.blood_scene.as_mut().unwrap();
    ba_ffi::engine_persist_sim_sources(&mut engine, &mut bs.overlay).unwrap();
    let persisted = ba_ffi::sim_persist::read_persisted_sim_sources(&engine)
        .unwrap()
        .unwrap();
    assert_eq!(
        Path::new(&persisted.snow[0].cache_dir).file_name(),
        Path::new(&persisted.liquids[0].cache_dir).file_name()
    );
}

#[test]
fn saved_and_parked_sessions_keep_their_live_liquid() {
    use ba_commands::render_export::fluids::Local;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let (mut engine, mut state, mut cfg) = liquid_session(&root, "liquid-save");
    let bs = state.blood_scene.as_mut().unwrap();
    ba_ffi::engine_ensure_sim_frames(&mut engine, &mut bs.overlay, &[1, 6]).unwrap();

    let park = root.join("park");
    fs::create_dir_all(&park).unwrap();
    ba_commands::checkpoint::save(&park, &mut engine, &mut state).unwrap();
    assert!(state.keep_auto_sim_cache, "a parked liquid needs its cache");
    state.keep_auto_sim_cache = false;

    let saved = root.join("shot.blend");
    ba_commands::HandlerRegistry::new()
        .dispatch(
            "session.save",
            &json!({"path": saved}),
            &mut engine,
            &mut state,
            &mut cfg,
            &ba_commands::spec_abi::SpecRegistry::load_all(),
        )
        .unwrap();
    let session_cache = state.auto_sim_cache_dir.clone().unwrap();
    drop(state);
    assert!(!session_cache.exists());

    let mut reopened = NativeEngine::init_default(false).unwrap();
    reopened.file_open(&saved).unwrap();
    let local = Local::discover_sim_only(&reopened).unwrap().unwrap();
    let mut shown = Vec::new();
    for frame in [1, 6] {
        let bound = local.bind(&mut reopened, frame).unwrap();
        shown.push(positions(&reopened, "Fluid.0.Liquid"));
        bound.finish(&mut reopened).unwrap();
    }
    assert_ne!(shown[0], shown[1]);
    assert!(
        local.bind(&mut reopened, 30).is_err(),
        "a frame nobody solved must not show another one"
    );
}

#[test]
fn rain_is_refused_rather_than_frozen() {
    use ba_ffi::{BaRain, BaStatus, ba_scene_rain, with_engine_scene_overlay};

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let (mut engine, mut state, mut cfg) = liquid_session(&root, "liquid-rain");
    let rain = BaRain {
        drops: 64,
        seed: 1,
        fps: 24.0,
        rate_mm_hr: 20.0,
        min: [-1.0, -1.0, 0.0],
        max: [1.0, 1.0, 2.0],
        wind: [0.0; 2],
        center: [0.0; 2],
        radius: [0.0; 2],
        road_z: 0.0,
    };
    let bs = state.blood_scene.as_mut().unwrap();
    let ((), _) = with_engine_scene_overlay(&mut engine, &mut bs.overlay, |scene| {
        assert_eq!(
            unsafe { ba_scene_rain(scene, u32::MAX, &rain) },
            BaStatus::Ok,
            "{}",
            ba_ffi::last_error_string()
        );
    });
    let refusals = [
        sealed_by_render_sequence(
            &mut engine,
            &mut state,
            &mut cfg,
            &[1, 2],
            &root.join("out"),
        ),
        sealed_by_remote_run(
            &mut engine,
            &mut state,
            &mut cfg,
            &[1, 2],
            &root.join("run.scene"),
        ),
    ];
    for refusal in refusals {
        let err = refusal.expect_err("rain has no frame cache to seal");
        assert!(err.message.contains("rain"), "{err:?}");
    }
}
