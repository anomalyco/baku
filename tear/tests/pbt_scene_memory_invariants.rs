//! Tear property-based and model-based invariants preventing scene-memory
//! duplication across `.blend` streaming saves, `CachedLower` BSG1 reuse, lazy
//! `PreviewPolygons`, single-parse opens, and direct local `CYCLES` dispatch.

use ba_blend::{AddedBlockSpec, Blend, BlockDelta, Compression};
use ba_commands::render_executor::{self, Operation, Outcome, RenderExecutor, Task};
use ba_commands::{CommandContext, HandlerRegistry, SessionState};
use ba_core::dom::{Kind, NativeEngine, ResetSpec};
use ba_core::preview_raster;
use ba_protocol::{BaConfig, CommandError, ErrorCode, GpuMode};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tear_pbt::prelude::*;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn factory_bytes() -> Vec<u8> {
    ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .expect("encode factory blend")
}

fn make_grid(n: usize, z_offset: f32) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let mut xyz = Vec::with_capacity((n + 1) * (n + 1) * 3);
    for y in 0..=n {
        for x in 0..=n {
            xyz.extend_from_slice(&[x as f32 * 0.05, y as f32 * 0.05, z_offset]);
        }
    }
    let mut fv = Vec::with_capacity(n * n * 4);
    let mut fs = Vec::with_capacity(n * n);
    let row = (n + 1) as i32;
    for y in 0..n as i32 {
        for x in 0..n as i32 {
            let a = y * row + x;
            fv.extend_from_slice(&[a, a + 1, a + row + 1, a + row]);
            fs.push(4);
        }
    }
    (xyz, fv, fs)
}

/// P-MEM-1: Streaming `Blend::write_to`, `serialized_len`, `bytes_eq`, and
/// `to_bytes(Raw)` are byte-identical to `as_bytes()` across randomized
/// non-structural and structural `BlockOverlay` sequences without ever
/// populating `materialized_bytes`.
#[tear_pbt::test]
fn p_mem_1_streaming_blend_write_to_never_materializes() {
    let base_raw = factory_bytes();
    property(r#gen::u64_range(1..=u64::MAX), |_, seed| {
        let mut rng = seed;
        let base = Blend::from_owned_bytes(base_raw.clone(), usize::MAX).unwrap();
        prop_assert!(!base.has_materialized_bytes());
        prop_assert!(base.bytes_eq(&base_raw));

        // Seed 3..=6 synthetic tracked ID blocks via structural delta, then
        // apply a random sequence of overrides, adds, and deletes.
        let initial_n = 3 + (xorshift64(&mut rng) % 4) as usize;
        let mut next_old = 0x7000_0000u64;
        let mut live: Vec<(u64, usize)> = Vec::new();
        let mut added = Vec::new();
        for _ in 0..initial_n {
            let len = 8 + (xorshift64(&mut rng) % 120) as usize;
            let fill = (xorshift64(&mut rng) & 0xff) as u8;
            added.push(AddedBlockSpec {
                owner: None,
                code: *b"TX\0\0",
                old: next_old,
                sdna: 0,
                count: 1,
                payload: vec![fill; len],
            });
            live.push((next_old, len));
            next_old += 0x100;
        }
        let mut cur = base
            .with_delta(BlockDelta {
                added,
                ..Default::default()
            })
            .unwrap();

        let steps = 1 + (xorshift64(&mut rng) % 6) as usize;
        for _ in 0..steps {
            let op = xorshift64(&mut rng) % 3;
            let mut delta = BlockDelta::default();
            match op {
                0 => {
                    let len = 4 + (xorshift64(&mut rng) % 96) as usize;
                    let fill = (xorshift64(&mut rng) & 0xff) as u8;
                    delta.added.push(AddedBlockSpec {
                        owner: None,
                        code: *b"TX\0\0",
                        old: next_old,
                        sdna: 0,
                        count: 1,
                        payload: vec![fill; len],
                    });
                    live.push((next_old, len));
                    next_old += 0x100;
                }
                1 if !live.is_empty() => {
                    let idx = (xorshift64(&mut rng) as usize) % live.len();
                    let (old, len) = live[idx];
                    let fill = (xorshift64(&mut rng) & 0xff) as u8;
                    delta.changed_ids.push((old, vec![fill; len]));
                }
                2 if live.len() > 1 => {
                    let idx = (xorshift64(&mut rng) as usize) % live.len();
                    let (old, _) = live.swap_remove(idx);
                    delta.deleted_ids.push(old);
                }
                _ => continue,
            }
            cur = cur.with_delta(delta).unwrap();
        }

        // Also test a pure non-structural override on a flattened copy.
        let mut streamed = Vec::new();
        cur.write_to(&mut streamed).unwrap();
        prop_assert!(!cur.has_materialized_bytes());
        prop_assert_eq!(streamed.len(), cur.serialized_len());
        prop_assert!(cur.bytes_eq(&streamed));
        prop_assert!(!cur.has_materialized_bytes());

        if !streamed.is_empty() {
            let mut mutated = streamed.clone();
            let pos = (xorshift64(&mut rng) as usize) % mutated.len();
            mutated[pos] ^= 0x80;
            prop_assert!(!cur.bytes_eq(&mutated));
            prop_assert!(!cur.has_materialized_bytes());
        }

        let via_to_bytes = cur.to_bytes(Compression::Raw).unwrap();
        prop_assert!(!cur.has_materialized_bytes());
        prop_assert_eq!(via_to_bytes, streamed);

        // Exact byte-for-byte parity with as_bytes().
        prop_assert_eq!(streamed.as_slice(), cur.as_bytes());

        // Non-structural override round-trip on the re-parsed buffer.
        let flat = Blend::from_owned_bytes(streamed, usize::MAX).unwrap();
        let tx_blocks: Vec<(usize, usize)> = flat
            .blocks()
            .iter()
            .filter(|b| &b.code == b"TX\0\0" && b.len > 0)
            .map(|b| (b.start, b.len))
            .collect();
        if !tx_blocks.is_empty() {
            let patches: Vec<(usize, Vec<u8>)> = tx_blocks
                .iter()
                .rev()
                .map(|&(start, len)| {
                    let fill = (xorshift64(&mut rng) & 0xff) as u8;
                    (start, vec![fill; len])
                })
                .collect();
            let ov = flat.with_block_overrides(patches).unwrap();
            let mut ov_stream = Vec::new();
            ov.write_to(&mut ov_stream).unwrap();
            prop_assert!(!ov.has_materialized_bytes());
            prop_assert!(ov.bytes_eq(&ov_stream));
            prop_assert!(!ov.has_materialized_bytes());
            prop_assert_eq!(ov_stream.as_slice(), ov.as_bytes());
        }
    })
    .property_id("P-MEM-1")
    .seed(0xBA_AE_01)
    .runs(32)
    .check();
}

/// P-MEM-2: `CachedLower` incremental reuse matches a fresh uncached lower's
/// BSG1 geometry slab hashes across randomized multi-mesh edit and frame-seek
/// histories, while retaining zero `graph::Mesh` copies and constant-size
/// per-mesh metadata.
#[tear_pbt::test]
fn p_mem_2_cached_lower_reuse_parity_without_mesh_copies() {
    let base_raw = factory_bytes();
    property(r#gen::u64_range(1..=u64::MAX), |_, seed| {
        let mut rng = seed;
        let mut engine = NativeEngine::from_bytes(&base_raw).unwrap();
        let mesh_count = 2 + (xorshift64(&mut rng) % 3) as usize;
        for i in 0..mesh_count {
            let n = 8 + (xorshift64(&mut rng) % 12) as usize;
            let (xyz, fv, fs) = make_grid(n, i as f32);
            engine
                .mesh_upload(&format!("Part{i}"), &xyz, &fv, &fs, i % 2 == 0)
                .unwrap();
        }
        let _ = engine.snapshot();
        prop_assert_eq!(engine.eval_cache_mesh_counts().0, 0);
        prop_assert!(!engine.has_preview_polygons_loaded());

        let tmp = tempfile::tempdir().unwrap();
        let steps = 3 + (xorshift64(&mut rng) % 4) as usize;
        for step in 0..steps {
            match xorshift64(&mut rng) % 3 {
                0 => {
                    // Transform edit on one object (all meshes reused).
                    let idx = (xorshift64(&mut rng) as usize) % mesh_count;
                    let obj = engine.find(Kind::Object, &format!("Part{idx}")).unwrap();
                    let dx = ((xorshift64(&mut rng) % 100) as f32) * 0.1;
                    engine
                        .set_json(obj, "location", json!([dx, step as f32, 0.0]))
                        .unwrap();
                }
                1 => {
                    // Frame seek (exact/incremental reuse).
                    let frame = 1 + (xorshift64(&mut rng) % 30) as i32;
                    engine.frame_set(frame).unwrap();
                }
                _ => {
                    // Replace geometry of ONE mesh while all siblings stay reused.
                    let idx = (xorshift64(&mut rng) as usize) % mesh_count;
                    let n = 6 + (xorshift64(&mut rng) % 14) as usize;
                    let (xyz, fv, fs) = make_grid(n, (step + 1) as f32 * 0.25);
                    engine
                        .mesh_upload(&format!("Part{idx}"), &xyz, &fv, &fs, true)
                        .unwrap();
                }
            }
            let cached_snap = engine.snapshot();
            let (retained, meta_entries) = engine.eval_cache_mesh_counts();
            prop_assert_eq!(retained, 0);
            prop_assert!(meta_entries >= mesh_count);
            // Per-mesh metadata is O(slots), never O(vertices/triangles).
            prop_assert!(engine.eval_cache_mesh_metadata_bytes() <= meta_entries * 128);
            prop_assert!(!engine.has_preview_polygons_loaded());

            // Streaming save must not materialize bytes.
            let path = tmp.path().join(format!("step-{step}.blend"));
            engine.file_save_exact(&path).unwrap();
            prop_assert!(!engine.document().has_materialized_bytes());

            // Compare exact BSG1 root and every geometry slab hash against a
            // completely fresh, uncached lower with identical identity (and
            // verify stream-level parity against a standalone NativeEngine::open).
            let mut fresh_same_id = NativeEngine::from_bytes(&base_raw).unwrap();
            fresh_same_id.file_open_copy_with_home(&path, None).unwrap();
            prop_assert_eq!(
                cached_snap
                    .directory_hashes(cached_snap.root_record().geometry)
                    .unwrap(),
                fresh_same_id
                    .snapshot()
                    .directory_hashes(fresh_same_id.snapshot().root_record().geometry)
                    .unwrap()
            );
            prop_assert_eq!(cached_snap.root(), fresh_same_id.snapshot().root());
            prop_assert!(!fresh_same_id.has_preview_polygons_loaded());

            let fresh = NativeEngine::open(&path).unwrap();
            let fresh_snap = fresh.snapshot();
            let streams = |s: &ba_scene_graph::Snapshot| {
                let mut v: Vec<_> = s
                    .directory_hashes(s.root_record().geometry)
                    .unwrap()
                    .into_keys()
                    .filter_map(|id| s.mesh(id))
                    .map(|m| {
                        (
                            m.flags,
                            m.vertices,
                            m.triangles,
                            m.positions,
                            m.indices,
                            m.normals,
                            m.uv,
                            m.tri_material,
                            m.tri_flags,
                        )
                    })
                    .collect();
                v.sort();
                v
            };
            prop_assert_eq!(streams(&cached_snap), streams(&fresh_snap));
            prop_assert!(!fresh.has_preview_polygons_loaded());
        }
    })
    .property_id("P-MEM-2")
    .seed(0xBA_AE_02)
    .runs(12)
    .check();
}

/// P-MEM-3: `PreviewPolygons` remain unallocated during BSG1/Cycles lowering
/// and produce identical Workbench and Wireframe preview pixels (and exact
/// quad/n-gon counts) once lazily materialized on demand.
#[test]
fn p_mem_3_lazy_preview_polygons_workbench_and_wireframe_parity() {
    let mut engine = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    let (xyz, fv, fs) = make_grid(12, 0.5);
    engine
        .mesh_upload("QuadGrid", &xyz, &fv, &fs, false)
        .unwrap();
    let _ = engine.snapshot();
    assert!(
        !engine.has_preview_polygons_loaded(),
        "BSG1 lowering must not allocate PreviewPolygons"
    );

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("preview.blend");
    engine.file_save_exact(&path).unwrap();
    assert!(!engine.has_preview_polygons_loaded());

    // Render Workbench + Wireframe on the live engine (triggers lazy build).
    let wb_live = engine.render_workbench(160, 120).unwrap();
    assert!(
        engine.has_preview_polygons_loaded(),
        "Workbench preview must lazily build PreviewPolygons"
    );
    let wire_settings = preview_raster::Settings {
        width: 160,
        height: 120,
        preset: preview_raster::Preset::Wireframe,
        ..Default::default()
    };
    let wire_live = engine
        .render_preview_with_device(wire_settings.clone(), preview_raster::Device::Cpu)
        .unwrap();

    // Freshly reopened engine (single-parse open) must match pixel-for-pixel.
    let fresh = NativeEngine::open(&path).unwrap();
    assert!(!fresh.has_preview_polygons_loaded());
    let wb_fresh = fresh.render_workbench(160, 120).unwrap();
    let wire_fresh = fresh
        .render_preview_with_device(wire_settings, preview_raster::Device::Cpu)
        .unwrap();
    assert_eq!(wb_live.rgba8(), wb_fresh.rgba8(), "Workbench pixel parity");
    assert_eq!(wire_live.rgba, wire_fresh.rgba, "Wireframe pixel parity");

    let poly = fresh.preview_mesh_polygons().unwrap();
    assert_eq!(poly.faces.len(), 6 + 12 * 12);
    assert!(poly.faces.iter().all(|f| f.corners.len() == 4));
}

/// P-MEM-4: Direct local `CYCLES` dispatch routes through the author engine's
/// `RenderExecutor` direct hooks without writing `.render.blend` or reserving a
/// `--render-worker` replica, preserves `gpu_slot` admission, handles cancel
/// and watchdog recovery, and keeps `EvalCache` metadata O(meshes) (not
/// O(triangles)) on a large multi-mesh scene.
#[test]
fn p_mem_4_direct_cycles_dispatch_cancel_recovery_and_scaling() {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            render_executor::install(None);
        }
    }
    struct DirectRecorder {
        log: Arc<Mutex<Vec<String>>>,
        replica_called: Arc<AtomicBool>,
    }
    impl RenderExecutor for DirectRecorder {
        fn supports_direct_cycles(&self) -> bool {
            true
        }
        fn prepare_direct_cycles(
            &mut self,
            engine: &mut NativeEngine,
            _config: &BaConfig,
        ) -> Result<String, CommandError> {
            assert!(engine.gpu_enabled());
            self.log.lock().unwrap().push("prepare".into());
            Ok("OPTIX".into())
        }
        fn finish_direct_cycles(&mut self, _engine: &mut NativeEngine, watchdog: bool) {
            self.log.lock().unwrap().push(format!("finish:{watchdog}"));
        }
        fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
            self.replica_called.store(true, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InternalError,
                "unexpected replica reserve",
            ))
        }
        fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
            Ok(())
        }
        fn execute(&mut self, _task: Task) -> Result<Outcome, CommandError> {
            self.replica_called.store(true, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InternalError,
                "unexpected replica execute",
            ))
        }
        fn tick(&mut self) {}
        fn identity(&self) -> Option<Value> {
            Some(json!({"backend": "OPTIX"}))
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    // 4 meshes x 100x100 quads = 80,000 triangles total; metadata must stay < 1 KiB.
    for i in 0..4 {
        let (xyz, fv, fs) = make_grid(100, i as f32 * 0.5);
        eng.mesh_upload(&format!("Heavy{i}"), &xyz, &fv, &fs, true)
            .unwrap();
    }
    let _ = eng.snapshot();
    assert_eq!(eng.eval_cache_mesh_counts().0, 0);
    assert!(eng.eval_cache_mesh_metadata_bytes() < 1024);
    assert!(!eng.has_preview_polygons_loaded());

    // Measure RSS delta across 5 edit+save+re-lower cycles: must stay flat (no
    // retained duplicate graph::Mesh or materialized_bytes).
    let rss_kib = || -> Option<usize> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        s.lines().find_map(|line| {
            let rest = line.strip_prefix("VmRSS:")?;
            rest.split_whitespace().next()?.parse().ok()
        })
    };
    let save_path = tmp.path().join("heavy.blend");
    eng.file_save_exact(&save_path).unwrap();
    let rss_before = rss_kib();
    for step in 0..5 {
        let obj = eng.find(Kind::Object, "Heavy0").unwrap();
        eng.set_json(obj, "location", json!([step as f32, 0.0, 0.0]))
            .unwrap();
        let _ = eng.snapshot();
        eng.file_save_exact(&save_path).unwrap();
        assert!(!eng.document().has_materialized_bytes());
        assert_eq!(eng.eval_cache_mesh_counts().0, 0);
    }
    if let (Some(before), Some(after)) = (rss_before, rss_kib()) {
        // 5 no-geometry-change edit+save cycles must not accumulate multi-x copies.
        assert!(
            after <= before + 64 * 1024,
            "RSS grew unexpectedly across reused edit+save cycles: {before} -> {after} KiB"
        );
    }

    // Verify direct Cycles dispatch, gpu_slot, watchdog recovery, and cancel.
    let log = Arc::new(Mutex::new(Vec::new()));
    let replica_called = Arc::new(AtomicBool::new(false));
    let _guard = Guard;
    render_executor::install(Some(Box::new(DirectRecorder {
        log: Arc::clone(&log),
        replica_called: Arc::clone(&replica_called),
    })));
    let mut state = SessionState::new("p-mem-4");
    state.scratch_dir = tmp.path().join("scratch");
    let mut config = BaConfig {
        gpu: GpuMode::On,
        gpu_slots: 1,
        gpu_min_free_mib: 0,
        gpu_slot_prefix: Some(tmp.path().join("slot")),
        ..Default::default()
    };
    let specs = SpecRegistry::load_all();
    let registered = HandlerRegistry::new().names();
    let calls = Cell::new(0usize);
    let watchdog_msg = "Command buffer not completed. status = 5. \
        Error Domain=MTLCommandBufferErrorDomain Code=1 \
        \"Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)\"";

    let res = ba_commands::handlers::gpu::run_command(None, || {
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &registered,
        };
        render_executor::dispatch_direct_cycles(&mut ctx, Operation::Frame, &json!({}), |_, _| {
            ba_commands::handlers::gpu::acquire()?;
            let c = calls.get();
            calls.set(c + 1);
            if c == 0 {
                Err(CommandError::new(ErrorCode::BlenderError, watchdog_msg))
            } else {
                Ok(json!({"rendered": true}))
            }
        })
    })
    .unwrap();
    assert_eq!(res["rendered"], true);
    assert!(res.get("gpu_slot").is_some());
    assert!(!replica_called.load(Ordering::SeqCst));
    assert!(!state.scratch_dir.join(".render.blend").exists());
    assert!(!eng.gpu_enabled());
    assert_eq!(
        *log.lock().unwrap(),
        vec!["prepare", "finish:true", "prepare", "finish:false"]
    );

    // Cancelled direct render does not retry and keeps author CPU-only.
    let cancel = Arc::new(AtomicBool::new(true));
    let cancel_calls = Cell::new(0usize);
    let err = ba_commands::handlers::jobs::with_request_cancel(cancel, || {
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &registered,
        };
        render_executor::dispatch_direct_cycles(&mut ctx, Operation::Frame, &json!({}), |_, _| {
            cancel_calls.set(cancel_calls.get() + 1);
            Err(CommandError::new(ErrorCode::JobCancelled, "cancelled"))
        })
    })
    .unwrap_err();
    assert_eq!(err.code, ErrorCode::JobCancelled);
    assert_eq!(cancel_calls.get(), 1);
    assert!(!eng.gpu_enabled());
    assert!(!replica_called.load(Ordering::SeqCst));
}
