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
        .render_preview_with_device(wire_settings, preview_raster::Device::Cpu)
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

fn proc_status_kib(key: &str) -> Option<usize> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let prefix = format!("{key}:");
    s.lines().find_map(|line| {
        let rest = line.strip_prefix(&prefix)?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// P-MEM-5: Read-only `mmap` `.blend` open (`Blend::from_shared_bytes`),
/// `Snapshot` slab spilling (`>= 1 MiB` moved off the anonymous heap),
/// zero-materialization `exact_save_eq` / `diff` / `depsgraph_update` /
/// `file_set_filepath` / `open_at` / `blend_digest::*_doc`, and streaming
/// `session.save` preserve exact SHA-256 `.blend` parity and never populate
/// `materialized_bytes`.
#[test]
fn p_mem_5_mmap_open_slab_spill_and_zero_materialization_parity() {
    use sha2::{Digest, Sha256};

    let tmp = tempfile::tempdir().unwrap();
    let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    // 300x300 quads = 180k tris -> indices = 2.16 MB, positions = 1.09 MB (> 1 MiB spill threshold).
    let (xyz, fv, fs) = make_grid(300, 0.25);
    eng.mesh_upload("BigGrid", &xyz, &fv, &fs, true).unwrap();
    let snap = eng.snapshot();
    // Every slab >= 1 MiB must have been spilled to a read-only mmap arena.
    let large_heap: usize = snap
        .slabs()
        .filter(|s| s.is_heap() && s.bytes().len() >= (1 << 20))
        .count();
    assert_eq!(
        large_heap, 0,
        "large BSG1 slabs must be mmap-backed, not heap"
    );
    let total_slab_bytes: usize = snap.slabs().map(|s| s.bytes().len()).sum();
    assert!(snap.heap_slab_bytes() < total_slab_bytes / 2);

    let path_a = tmp.path().join("a").join("scene.blend");
    std::fs::create_dir_all(path_a.parent().unwrap()).unwrap();
    eng.file_save_exact(&path_a).unwrap();
    assert!(!eng.document().has_materialized_bytes());

    // Reopen via mmap-backed NativeEngine::open and open_at(Some(7)).
    let mut reopened = NativeEngine::open(&path_a).unwrap();
    assert!(!reopened.document().has_materialized_bytes());
    let at_7 = NativeEngine::open_at(&path_a, Some(7)).unwrap();
    assert_eq!(at_7.frame(), 7);
    assert!(!at_7.document().has_materialized_bytes());

    // Apply an edit so a BlockOverlay is active, then exercise every former
    // materialization hotspot.
    let cp_before = reopened.checkpoint();
    let obj = reopened.find(Kind::Object, "BigGrid").unwrap();
    reopened
        .set_json(obj, "location", json!([1.5, -2.0, 0.5]))
        .unwrap();
    assert!(!reopened.exact_save_eq(&cp_before));
    let cp_after = reopened.checkpoint();
    assert!(reopened.exact_save_eq(&cp_after));
    let diff = reopened.diff(&cp_before);
    assert!(diff.authored_changed);
    assert!(!reopened.document().has_materialized_bytes());

    // Zero-materialization blend_digest::*_doc matches byte-slice digests verbatim.
    let cams = vec!["Camera".to_string()];
    let d_doc = ba_commands::blend_digest::digest_blend_doc(reopened.document(), &cams).unwrap();
    let ids_doc = ba_commands::blend_digest::digest_blend_ids_doc(reopened.document()).unwrap();
    let seq_doc =
        ba_commands::blend_digest::sequence_camera_digests_doc(reopened.document()).unwrap();
    assert!(!reopened.document().has_materialized_bytes());

    // depsgraph_update and cross-directory file_set_filepath must not materialize.
    reopened.depsgraph_update().unwrap();
    assert!(!reopened.document().has_materialized_bytes());
    let path_b = tmp.path().join("b").join("saved.blend");
    std::fs::create_dir_all(path_b.parent().unwrap()).unwrap();
    reopened
        .file_set_filepath(Some(path_b.to_str().unwrap()))
        .unwrap();
    assert!(!reopened.document().has_materialized_bytes());

    // Streamed session.save via HandlerRegistry (including an unused datablock
    // to exercise PatchSkipWriter) must not materialize and must match exact bytes.
    let _unused_mat = reopened.create(Kind::Material, "OrphanMat").unwrap();
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("p-mem-5");
    state.scratch_dir = tmp.path().join("scratch");
    let mut config = BaConfig::default();
    let path_c = tmp.path().join("c").join("streamed.blend");
    registry
        .dispatch(
            "session.save",
            &json!({"path": path_c, "compress": false}),
            &mut reopened,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
    assert!(!reopened.document().has_materialized_bytes());

    // Verify streamed file parses cleanly, drops OrphanMat, and preserves BigGrid.
    let saved_bytes = std::fs::read(&path_c).unwrap();
    let saved_sha = Sha256::digest(&saved_bytes);
    let check = NativeEngine::open(&path_c).unwrap();
    assert!(check.find(Kind::Material, "OrphanMat").is_err());
    assert!(check.find(Kind::Object, "BigGrid").is_ok());
    let path_c2 = tmp.path().join("c").join("resaved.blend");
    check.file_save_exact(&path_c2).unwrap();
    assert_eq!(Sha256::digest(std::fs::read(&path_c2).unwrap()), saved_sha);

    // Compare *_doc digests against the raw serialized bytes of the pre-orphan checkpoint.
    let raw_after = cp_after.exact_save();
    let d_raw = ba_commands::blend_digest::digest_blend(raw_after, &cams).unwrap();
    let ids_raw = ba_commands::blend_digest::digest_blend_ids(raw_after).unwrap();
    let seq_raw = ba_commands::blend_digest::sequence_camera_digests(raw_after).unwrap();
    assert_eq!(d_doc.global, d_raw.global);
    assert_eq!(d_doc.datablocks, d_raw.datablocks);
    assert_eq!(ids_doc, ids_raw);
    assert_eq!(seq_doc.for_camera("Camera"), seq_raw.for_camera("Camera"));
}

/// P-MEM-6: 200 objects sharing 1 `Mesh` datablock emit O(1) BSG1 geometry
/// records for both DATA-linked and identical OBJECT-linked material slots
/// (and exactly 2 records when split across 2 distinct OBJECT-linked materials),
/// keeping `RssAnon` flat and preserving Workbench pixel parity.
#[test]
fn p_mem_6_two_hundred_instance_shared_mesh_is_o1() {
    let build = |count: usize, obj_linked: bool, split_two: bool| -> NativeEngine {
        let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
        let (xyz, fv, fs) = make_grid(80, 0.0); // 12,800 tris per instance
        eng.mesh_upload("Pine_000", &xyz, &fv, &fs, true).unwrap();
        let base_ob = eng.find(Kind::Object, "Pine_000").unwrap();
        let mesh = eng.ptr(base_ob, "data").unwrap().unwrap();
        let mat_a = eng.create(Kind::Material, "PineMatA").unwrap();
        let mat_b = eng.create(Kind::Material, "PineMatB").unwrap();
        eng.append_material(mesh, mat_a).unwrap();
        if obj_linked {
            eng.set_material_slot_link(base_ob, 0, "OBJECT").unwrap();
            eng.set_material_slot(base_ob, 0, Some(mat_a)).unwrap();
        }
        eng.defer_edit_no_flush(|eng| {
            for i in 1..count {
                let ob = eng.create_object(&format!("Pine_{i:03}"), Some(mesh))?;
                eng.set_json(
                    ob,
                    "location",
                    json!([(i % 20) as f32 * 2.0, (i / 20) as f32 * 2.0, 0.0]),
                )?;
                if obj_linked {
                    eng.set_material_slot_link(ob, 0, "OBJECT")?;
                    let chosen = if split_two && i % 2 == 1 {
                        mat_b
                    } else {
                        mat_a
                    };
                    eng.set_material_slot(ob, 0, Some(chosen))?;
                }
            }
            Ok(())
        })
        .unwrap();
        eng.flush_deferred_eval().unwrap();
        eng
    };

    let geom_count = |eng: &NativeEngine| -> usize {
        let s = eng.snapshot();
        s.directory_hashes(s.root_record().geometry).unwrap().len()
    };

    let one = build(1, false, false);
    let base_geom = geom_count(&one); // default Cube + 1 Pine = 2
    assert_eq!(base_geom, 2);
    let anon_one = proc_status_kib("RssAnon");

    let data_200 = build(200, false, false);
    assert_eq!(
        geom_count(&data_200),
        base_geom,
        "200 DATA-linked instances must share 1 BSG1 mesh record"
    );

    let obj_200 = build(200, true, false);
    assert_eq!(
        geom_count(&obj_200),
        base_geom,
        "200 OBJECT-linked instances with identical slots must share 1 BSG1 mesh record"
    );

    let obj_200_split = build(200, true, true);
    assert_eq!(
        geom_count(&obj_200_split),
        base_geom + 1,
        "200 OBJECT-linked instances across 2 distinct materials must emit exactly 2 Pine mesh records"
    );

    // Workbench parity between DATA-linked and identical OBJECT-linked 200-instance scenes.
    let wb_data = data_200.render_workbench(120, 90).unwrap();
    let wb_obj = obj_200.render_workbench(120, 90).unwrap();
    assert_eq!(wb_data.rgba8(), wb_obj.rgba8());

    if let (Some(before), Some(after)) = (anon_one, proc_status_kib("RssAnon")) {
        assert!(
            after <= before + 64 * 1024,
            "200-instance shared mesh grew RssAnon unexpectedly: {before} -> {after} KiB"
        );
    }
}

/// P-MEM-7: Batch multi-mutation (`defer_edit_no_flush` with 60 meshes and
/// transform edits) followed by a failing command rollback check,
/// `session.info --digest`, and `snapshot.save` never materializes
/// `materialized_bytes` and keeps `RssAnon` bounded.
#[test]
fn p_mem_7_batch_mutations_and_failed_command_never_materialize() {
    let tmp = tempfile::tempdir().unwrap();
    let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    let (base_xyz, base_fv, base_fs) = make_grid(200, 0.0);
    eng.mesh_upload("BaseTerrain", &base_xyz, &base_fv, &base_fs, true)
        .unwrap();
    let _ = eng.snapshot();
    let anon_before = proc_status_kib("RssAnon");

    let (xyz, fv, fs) = make_grid(12, 0.0);
    eng.defer_edit_no_flush(|eng| {
        for i in 0..60 {
            let name = format!("BatchPart_{i:02}");
            eng.mesh_upload(&name, &xyz, &fv, &fs, i % 2 == 0)?;
            let ob = eng.find(Kind::Object, &name)?;
            eng.set_json(ob, "location", json!([i as f32, 0.0, 1.0]))?;
            eng.set_json(ob, "location", json!([i as f32 + 0.25, 0.5, 1.5]))?;
        }
        Ok(())
    })
    .unwrap();
    eng.flush_deferred_eval().unwrap();
    assert!(!eng.document().has_materialized_bytes());

    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("p-mem-7");
    state.scratch_dir = tmp.path().join("scratch");
    std::fs::create_dir_all(&state.scratch_dir).unwrap();
    let mut config = BaConfig::default();

    // A failing command must run its rollback equality check without calling exact_save().
    let err = registry.dispatch(
        "camera.fit",
        &json!({"objects": ["DoesNotExist"], "apply": true}),
        &mut eng,
        &mut state,
        &mut config,
        &specs,
    );
    assert!(err.is_err());
    assert!(
        !eng.document().has_materialized_bytes(),
        "failed command rollback must not materialize .blend bytes"
    );

    // session.info(digest=true) and snapshot.save must also stay zero-materialization.
    let info = registry
        .dispatch(
            "session.info",
            &json!({"digest": true}),
            &mut eng,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
    assert!(info.get("digest").is_some());
    assert!(!eng.document().has_materialized_bytes());

    registry
        .dispatch(
            "snapshot.save",
            &json!({"name": "after-batch"}),
            &mut eng,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
    assert!(!eng.document().has_materialized_bytes());

    if let (Some(before), Some(after)) = (anon_before, proc_status_kib("RssAnon")) {
        assert!(
            after <= before + 64 * 1024,
            "batch mutation + rollback + digest grew RssAnon unexpectedly: {before} -> {after} KiB"
        );
    }
}

/// P-MEM-8: Multi-frame deforming mesh sequence keeps large BSG1 slabs
/// mmap-backed (zero large heap slabs retained) and `RssAnon` flat across 12
/// consecutive frames, while reusing the unchanged static mesh slab.
#[test]
fn p_mem_8_multiframe_deforming_sequence_reclaims_heap_slabs() {
    let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    let (s_xyz, s_fv, s_fs) = make_grid(300, 0.0); // static ~180k tris
    eng.mesh_upload("Static", &s_xyz, &s_fv, &s_fs, true)
        .unwrap();
    let (d_xyz, d_fv, d_fs) = make_grid(250, 1.0); // deforming ~125k tris
    eng.mesh_upload("Deform", &d_xyz, &d_fv, &d_fs, true)
        .unwrap();
    let first = eng.snapshot();
    let static_id = eng
        .object_entity_id("Static")
        .and_then(|eid| first.entity(eid))
        .unwrap()
        .geometry;
    let static_hash = first
        .directory_hashes(first.root_record().geometry)
        .unwrap()[&static_id];
    drop(first);

    let anon_f1 = proc_status_kib("RssAnon");
    for frame in 1..=12 {
        let (xyz, fv, fs) = make_grid(250, 1.0 + frame as f32 * 0.05);
        eng.mesh_upload("Deform", &xyz, &fv, &fs, true).unwrap();
        eng.frame_set(frame).unwrap();
        let snap = eng.snapshot();
        assert_eq!(
            snap.directory_hashes(snap.root_record().geometry).unwrap()[&static_id],
            static_hash,
            "static mesh slab hash must stay reused on frame {frame}"
        );
        let large_heap = snap
            .slabs()
            .filter(|s| s.is_heap() && s.bytes().len() >= (1 << 20))
            .count();
        assert_eq!(large_heap, 0, "frame {frame} retained a >=1 MiB heap slab");
    }
    if let (Some(before), Some(after)) = (anon_f1, proc_status_kib("RssAnon")) {
        assert!(
            after <= before + 64 * 1024,
            "12-frame deforming sequence grew RssAnon: {before} -> {after} KiB"
        );
    }
}

/// P-MEM-9: Streaming farm BSG1 framing (`ba_farm::bsg::pack_to_writer`) is
/// byte-identical to `pack`, `render_export::seal` seals a large edited scene
/// via `mmap` without populating `materialized_bytes`, and explicit CPU
/// Workbench/Wireframe renders bypass `--render-worker` and `.render.blend`.
#[test]
fn p_mem_9_streaming_farm_pack_and_cpu_workbench_direct_dispatch() {
    use sha2::{Digest, Sha256};
    use std::io::{Read, Seek, SeekFrom, Write};

    let tmp = tempfile::tempdir().unwrap();
    let mut eng = NativeEngine::from_bytes(&factory_bytes()).unwrap();
    eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    let (xyz, fv, fs) = make_grid(250, 0.0);
    eng.mesh_upload("FarmGrid", &xyz, &fv, &fs, true).unwrap();
    let snap = eng.snapshot();

    // Build a 64-byte-aligned BSG1 arena and compare pack_to_writer vs pack.
    let descriptor = snap.descriptor();
    let mut arena = Vec::new();
    let zeros = [0u8; 64];
    for slab in snap.slabs() {
        let b = slab.bytes();
        arena.extend_from_slice(b);
        let pad = if b.is_empty() {
            64
        } else {
            (64 - b.len() % 64) % 64
        };
        if pad > 0 {
            arena.extend_from_slice(&zeros[..pad]);
        }
    }
    let mut file = tempfile::tempfile_in(tmp.path()).unwrap();
    let written = {
        let mut bw = std::io::BufWriter::with_capacity(64 * 1024, &mut file);
        let n = ba_farm::bsg::pack_to_writer(&descriptor, &arena, &mut bw).unwrap();
        bw.flush().unwrap();
        n
    };
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut streamed_hash = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_read = 0u64;
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        streamed_hash.update(&buf[..n]);
        total_read += n as u64;
    }
    let expected = ba_farm::bsg::pack(&descriptor, &arena).unwrap();
    assert_eq!(written, expected.len() as u64);
    assert_eq!(total_read, written);
    assert_eq!(streamed_hash.finalize(), Sha256::digest(&expected));

    // render_export::seal on an edited scene returns a read-only Mmap without
    // populating materialized_bytes and matches file_save_exact SHA-256.
    let scratch = tmp.path().join("seal-scratch");
    std::fs::create_dir_all(&scratch).unwrap();
    let sealed = ba_commands::render_export::seal(&eng, &scratch).unwrap();
    assert!(!eng.document().has_materialized_bytes());
    let exact_path = tmp.path().join("exact.blend");
    eng.file_save_exact(&exact_path).unwrap();
    assert_eq!(
        Sha256::digest(&sealed[..]),
        Sha256::digest(std::fs::read(&exact_path).unwrap())
    );

    // Explicit CPU Workbench and Wireframe renders must not invoke --render-worker.
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            render_executor::install(None);
        }
    }
    struct NoReplica(Arc<AtomicBool>);
    impl RenderExecutor for NoReplica {
        fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
            self.0.store(true, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InternalError,
                "CPU workbench/wireframe must not reserve --render-worker",
            ))
        }
        fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
            Ok(())
        }
        fn execute(&mut self, _task: Task) -> Result<Outcome, CommandError> {
            self.0.store(true, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InternalError,
                "CPU workbench/wireframe must not execute --render-worker",
            ))
        }
        fn tick(&mut self) {}
        fn identity(&self) -> Option<Value> {
            None
        }
    }
    let called = Arc::new(AtomicBool::new(false));
    let _guard = Guard;
    render_executor::install(Some(Box::new(NoReplica(Arc::clone(&called)))));
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("p-mem-9");
    state.scratch_dir = tmp.path().join("wb-scratch");
    std::fs::create_dir_all(&state.scratch_dir).unwrap();
    let mut config = BaConfig::default();
    for preset in ["workbench", "wireframe"] {
        let out = tmp.path().join(format!("{preset}.png"));
        let res = registry
            .dispatch(
                "render.frame",
                &json!({
                    "preset": preset,
                    "device": "CPU",
                    "width": 64,
                    "height": 48,
                    "path": out,
                    "attach": "none"
                }),
                &mut eng,
                &mut state,
                &mut config,
                &specs,
            )
            .unwrap();
        assert_eq!(res["width"], 64);
        assert!(!called.load(Ordering::SeqCst), "{preset} spawned replica");
        assert!(!state.scratch_dir.join(".render.blend").exists());
    }
}
