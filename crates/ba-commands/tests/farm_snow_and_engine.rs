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
use ba_protocol::farm::sim_bundle::{self, SimIndex};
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

    // Write 3 legacy BSNOW001 frames for a second proxy object.
    for f in 1u32..=3 {
        let bytes = cache::encode(&make_small_snow_frame(f)).unwrap();
        assert_eq!(&bytes[..8], &cache::MAGIC);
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
            }],
            liquids: vec![],
        },
    )
    .unwrap();

    // Tag the factory Cube as a legacy BSNOW001 proxy object.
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
        "expected distinct animated BSNOW001 heights, got {v1_heights:?}"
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
    let mut config = ba_protocol::BaConfig {
        farm: true,
        ..Default::default()
    };
    let specs = ba_spec::SpecRegistry::load_all();
    let seq_spec = ba_spec::SpecRegistry::find_command("render.sequence").unwrap();
    assert!(
        seq_spec.params_schema["properties"]["engine"].is_object(),
        "render.sequence schema must expose engine"
    );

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