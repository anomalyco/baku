//! In-datacenter remote bake ("cloud in DC") regression tests:
//! 1. BRSP0001 remote scene pin checkpoint round-trip and clean invalidation.
//! 2. Three-pod in-DC remote bake -> remote-seeded render with zero Home bake
//!    bytes and tiny descriptor-only render-phase uplink.
//! 3. Packed binary codec property tests for remote-run records, child frames,
//!    and the new BCB1 request/response variants.

use anyhow::{Context, Result, ensure};
use ba_commands::{NativeEngine, SessionState, checkpoint};
use ba_core::dom::Kind;
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Event, Home, RemoteRunEvent},
    endpoint::Network,
    ext::{ExtCaps, host_target_triple},
    home::testing::{throttle, uplink_bytes},
    manifest::Manifest,
    sha256,
    trust::{Role, Trust},
    wire::Reason,
    worker::{RemoteRunChildOutput, Renderer, Worker},
};
use ba_protocol::farm::{
    Calibration, RunSpec,
    cloud_broker::{
        HEADER_LEN, PullSceneHeader, RequestFrame, ResponseFrame, SubmitRemoteJobHeader,
        SubmitRemoteRunHeader, decode_header,
    },
    remote_run::{
        PIN_MAGIC, RemoteRunChildReq, RemoteRunChildResp, RemoteRunErr, RemoteRunOk,
        RemoteRunResult, RemoteRunSpec, RemoteSceneMeta, RemoteScenePin, decode_child_header,
        read_input_bundle_spec, unpack_input_bundle, write_input_bundle,
    },
};
use image::{ImageFormat, Rgba, RgbaImage};
use std::{
    fs,
    io::Cursor,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tear_pbt::prelude::*;
use tokio::time::{sleep, timeout};

const CPU: Cohort = Cohort {
    abi: [31; 32],
    profile: [32; 32],
    device: Device::Cpu,
};
const DOC: [u8; 16] = [33; 16];

fn loopback_net() -> Network {
    Network {
        loopback: true,
        ..Default::default()
    }
}

fn recipe(w: u32, h: u32, samples: u32) -> Recipe {
    Recipe {
        product: Product::Sequence,
        device: Device::Cpu,
        width: w,
        height: h,
        percentage: 100,
        samples,
    }
}

fn spec(frames: Vec<i32>) -> RunSpec {
    RunSpec {
        session: "shot6".into(),
        job: None,
        worker: None,
        calibration: Calibration::Off,
        frames,
        chunk_size: 1,
        recipe: recipe(8, 8, 1),
        extensions: Default::default(),
    }
}

fn incompressible_scene(size: usize, salt: u64) -> Vec<u8> {
    use ba_protocol::farm::sim_bundle::{FluidLayer, FluidSample, FluidTrack, SimIndex};
    use std::collections::BTreeMap;
    let payload_len = 64 * 1024;
    let make_index = |blend: usize| SimIndex {
        blend,
        fluid_tracks: vec![FluidTrack {
            name: "water".to_owned(),
            layer: FluidLayer::Liquid,
            index: None,
            frames: BTreeMap::from([(
                1,
                FluidSample {
                    number: 1,
                    data: Some(blend..(blend + payload_len)),
                    scalars: None,
                },
            )]),
        }],
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks: Vec::new(),
    };
    let trailer_len = make_index(1).encode_trailer().unwrap().len();
    assert!(size > payload_len + trailer_len + 16);
    let blend_len = size - payload_len - trailer_len;
    let trailer = make_index(blend_len).encode_trailer().unwrap();
    assert_eq!(trailer.len(), trailer_len);
    let mut data = vec![0u8; size];
    blake3::Hasher::new()
        .update(&salt.to_le_bytes())
        .finalize_xof()
        .fill(&mut data[..blend_len + payload_len]);
    data[..7].copy_from_slice(b"BLENDER");
    data[blend_len + payload_len..].copy_from_slice(&trailer);
    data
}

fn tiny_png(w: u32, h: u32, shade: u8) -> Vec<u8> {
    let mut img = RgbaImage::new(w, h);
    for p in img.pixels_mut() {
        *p = Rgba([shade, shade.saturating_add(17), shade.saturating_add(43), 255]);
    }
    let mut out = Vec::new();
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .expect("encode png");
    out
}

fn sample_meta(frame_end: i32) -> RemoteSceneMeta {
    RemoteSceneMeta {
        width: 8,
        height: 8,
        percentage: 100,
        samples: 1,
        device: Device::Cpu,
        frame_start: 1,
        frame_end,
        fps: 24.0,
        engine: "CYCLES".into(),
        file_format: "PNG".into(),
        color_mode: "RGBA".into(),
        color_depth: "8".into(),
        film_transparent: false,
        packed_frames: (1..=frame_end).collect(),
        has_sim_bundle: true,
        sim_bytes: 4096,
        blend_bytes: 8192,
        raw_scene_len: 12_288,
        raw_scene_sha256: [0x4d; 32],
        has_ext_envelope: false,
        required_extensions: Vec::new(),
        warnings: Vec::new(),
    }
}

fn sample_pin(descriptor: Vec<u8>, logical_bytes: u64, seed: u8, frame_end: i32) -> RemoteScenePin {
    let manifest_sha256 = sha256(&descriptor);
    RemoteScenePin {
        manifest_descriptor: descriptor,
        manifest_sha256,
        logical_bytes,
        seeder_id: [seed; 32],
        shared_volume: false,
        volume_id: "vol_dc_test".into(),
        provider: "studio".into(),
        preset: "rtx4090".into(),
        meta: sample_meta(frame_end),
        input_bytes_uploaded: 512,
        input_cache_hit_bytes: 64,
        cas_new_bytes: logical_bytes,
        cas_reused_bytes: 0,
        sim_slices: None,
    }
}

#[test]
fn remote_scene_pin_checkpoint_roundtrip_and_invalidation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let park_dir = root.join("park");
    fs::create_dir_all(&park_dir)?;

    let scene = incompressible_scene(64 * 1024 + 123, 0x51);
    let manifest = Manifest::from_bytes(&scene, recipe(8, 8, 1))?;
    let descriptor = manifest.encode()?;
    let pin = sample_pin(descriptor, manifest.len, 0x6a, 3);

    let mut engine = NativeEngine::init_default(false)?;
    let mut state = SessionState::new("pin-checkpoint");
    state.set_remote_scene(&engine, pin.clone());
    assert_eq!(state.active_remote_scene(&engine), Some(&pin));

    let meta = checkpoint::save(&park_dir, &mut engine, &mut state)
        .map_err(|e| anyhow::anyhow!("checkpoint save failed: {e}"))?;
    let sidecar_path = park_dir.join("remote_scene.brsp");
    ensure!(
        sidecar_path.is_file(),
        "checkpoint did not write remote_scene.brsp"
    );
    let sidecar = fs::read(&sidecar_path)?;
    ensure!(
        sidecar.starts_with(PIN_MAGIC),
        "remote_scene.brsp must start with BRSP0001 magic"
    );
    ensure!(
        serde_json::from_slice::<serde_json::Value>(&sidecar).is_err(),
        "remote_scene.brsp contained JSON; expected packed binary BRSP0001"
    );
    let decoded = RemoteScenePin::decode_le(&sidecar)
        .map_err(|e| anyhow::anyhow!("BRSP0001 sidecar decode failed: {e}"))?;
    assert_eq!(decoded, pin);

    drop(state);
    drop(engine);
    let mut restored_engine = NativeEngine::init_default(false)?;
    let mut restored_state = SessionState::new("pin-checkpoint");
    checkpoint::restore(
        &park_dir,
        &meta,
        &mut restored_engine,
        &mut restored_state,
    )
    .map_err(|e| anyhow::anyhow!("checkpoint restore failed: {e}"))?;
    assert_eq!(
        restored_state.active_remote_scene(&restored_engine),
        Some(&pin)
    );

    // A real local scene mutation must invalidate the remote pin cleanly.
    restored_engine.create(Kind::Material, "InvalidateRemotePin")?;
    assert_eq!(restored_state.active_remote_scene(&restored_engine), None);

    // And an explicit reset/clear drops it as well.
    restored_state.set_remote_scene(&restored_engine, pin.clone());
    assert!(restored_state.active_remote_scene(&restored_engine).is_some());
    restored_state.clear_remote_scene();
    assert_eq!(restored_state.active_remote_scene(&restored_engine), None);
    Ok(())
}

struct RemotePodRenderer {
    scene: Vec<u8>,
    scene_sha256: [u8; 32],
    work_dir: PathBuf,
    rendered: Arc<AtomicUsize>,
    next_file: AtomicU64,
}

impl RemotePodRenderer {
    fn new(scene: Vec<u8>, work_dir: PathBuf) -> Self {
        let scene_sha256 = sha256(&scene);
        fs::create_dir_all(&work_dir).expect("create pod work dir");
        Self {
            scene,
            scene_sha256,
            work_dir,
            rendered: Arc::new(AtomicUsize::new(0)),
            next_file: AtomicU64::new(0),
        }
    }
}

impl Renderer for RemotePodRenderer {
    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        if sha256(&bytes) != self.scene_sha256
            || !bytes.windows(8).any(|w| w == b"BASIM001")
        {
            return Err(Reason::Failed);
        }
        self.rendered.fetch_add(1, Ordering::SeqCst);
        Ok(tiny_png(
            recipe.width,
            recipe.height,
            (unit.frame & 0xff) as u8,
        ))
    }

    async fn run_remote(
        &self,
        bundle_path: PathBuf,
        _ext_dirs: Vec<PathBuf>,
        progress: tokio::sync::mpsc::UnboundedSender<(u8, u64)>,
        _stop: CancellationToken,
    ) -> std::result::Result<RemoteRunChildOutput, RemoteRunErr> {
        let scene = self.scene.clone();
        let scene_sha256 = self.scene_sha256;
        let work_dir = self.work_dir.clone();
        let seq = self.next_file.fetch_add(1, Ordering::SeqCst);
        let _ = progress.send((1, 10));
        let bundle_spec = read_input_bundle_spec(&bundle_path).map_err(|e| RemoteRunErr {
            error_code: "BUNDLE_ERROR".into(),
            message: e.to_string(),
            hint: String::new(),
            stdout: String::new(),
        })?;
        let unpack_dir = work_dir.join(format!("unpack-{seq}"));
        unpack_input_bundle(&bundle_path, &unpack_dir).map_err(|e| RemoteRunErr {
            error_code: "BUNDLE_ERROR".into(),
            message: e.to_string(),
            hint: String::new(),
            stdout: String::new(),
        })?;
        let script_path = unpack_dir.join(&bundle_spec.entry);
        let script = fs::read(&script_path).map_err(|e| RemoteRunErr {
            error_code: "SCRIPT_ERROR".into(),
            message: e.to_string(),
            hint: String::new(),
            stdout: String::new(),
        })?;
        let sealed_path = work_dir.join(format!("sealed-{seq}.blend"));
        fs::write(&sealed_path, &scene).map_err(|e| RemoteRunErr {
            error_code: "PACK_ERROR".into(),
            message: e.to_string(),
            hint: String::new(),
            stdout: String::new(),
        })?;
        let _ = progress.send((3, 20));
        let _ = progress.send((4, 30));
        Ok(RemoteRunChildOutput {
            sealed_scene_path: sealed_path,
            meta: RemoteSceneMeta {
                width: 8,
                height: 8,
                percentage: 100,
                samples: 1,
                device: Device::Cpu,
                frame_start: 1,
                frame_end: 6,
                fps: 24.0,
                engine: "CYCLES".into(),
                file_format: "PNG".into(),
                color_mode: "RGBA".into(),
                color_depth: "8".into(),
                film_transparent: false,
                packed_frames: (1..=6).collect(),
                has_sim_bundle: true,
                sim_bytes: 4096,
                blend_bytes: scene.len() as u64 - 4096,
                raw_scene_len: scene.len() as u64,
                raw_scene_sha256: scene_sha256,
                has_ext_envelope: false,
                required_extensions: Vec::new(),
                warnings: Vec::new(),
            },
            stdout: format!("remote script bytes={}\n", script.len()),
            artifact_hash: ba_protocol::farm::remote_run::hex_lower(
                blake3::hash(&script).as_bytes(),
            ),
            cache_hit: false,
            compile_ms: 1,
            exec_ms: 2,
            pack_ms: 3,
            qa_summary: "ok".into(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mbt_three_pod_in_dc_bake_uplink_invariant() -> Result<()> {
    timeout(Duration::from_secs(90), async {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
            root.join("runs"),
            vec![CPU],
        )?
        .with_document_check(|name, doc| name == "shot6" && doc == DOC);
        let server = home.listen(loopback_net()).await?;

        let scene = incompressible_scene(8 << 20, 0xb4);
        let scene_sha = sha256(&scene);
        let scene_len = scene.len() as u64;

        let mut ids = Vec::new();
        let mut worker_ids = Vec::new();
        let mut rendered_by_pod = Vec::new();
        let mut tasks = Vec::new();
        let mut routers = Vec::new();
        for i in 0..3 {
            let (id, ticket) = home.invite("shot6", DOC, server.address()?, 600)?;
            ids.push(id);
            let pdir = root.join(format!("pod{i}"));
            fs::create_dir_all(&pdir)?;
            let renderer = RemotePodRenderer::new(scene.clone(), pdir.join("sealed"));
            rendered_by_pod.push(renderer.rendered.clone());
            let caps = ExtCaps {
                target: host_target_triple(),
                has_blood: true,
                installed: Vec::new(),
            };
            let worker = Arc::new(
                Worker::bind_with_cache(
                    Trust::fixture(&pdir.join("id"), Role::Worker, ba_farm::random())?,
                    loopback_net(),
                    pdir.join("cache"),
                    CPU,
                    renderer,
                    ba_farm::store::Config::default().with_shared_cache_dir(None),
                )
                .await?
                .with_ext_caps(caps),
            );
            worker_ids.push(*worker.id().as_bytes());
            routers.push(worker.seed_router().spawn());
            tasks.push(tokio::spawn(async move {
                let session = worker.connect(Some(&ticket)).await?;
                worker.serve(session).await
            }));
        }
        while !ids.iter().all(|id| home.invite_state(id) == "idle") {
            sleep(Duration::from_millis(10)).await;
        }

        let script_path = root.join("main.blood");
        fs::write(
            &script_path,
            b"use baku\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    s.frame_range(1i32, 6i32)?\n    s.frame(1u32)?\n}\n",
        )?;
        let mut run_spec = RemoteRunSpec {
            session_id: "shot6".into(),
            keep_session: false,
            reset: false,
            entry_mode: ba_protocol::farm::remote_run::EntryMode::Path,
            entry: "main.blood".into(),
            rel_cwd: String::new(),
            inputs: Vec::new(),
            args: Vec::new(),
            denoise: true,
            include_qa: false,
            bake_actors: false,
            frames: vec![1, 2, 3, 4, 5, 6],
            width: Some(8),
            height: Some(8),
            samples: Some(1),
            file_format: Some("PNG".into()),
            film_transparent: Some(false),
            engine: Some("CYCLES".into()),
            preferred_seeder: Some(worker_ids[0]),
            require_preferred_seeder: true,
            provider: "studio".into(),
            preset: "rtx4090".into(),
            volume_id: "vol_dc_test".into(),
            extensions: Default::default(),
        };
        run_spec.extensions.bake_actors = false;
        let bundle_path = root.join("input.brrb");
        let bundle_bytes = write_input_bundle(
            &bundle_path,
            &run_spec,
            &[("main.blood".into(), script_path.clone())],
        )?;
        ensure!(bundle_bytes > 0 && bundle_bytes < 65_536);

        let permit = home.permit_with_options("shot6", DOC, &ids, true)?;
        let mut remote = home.start_cloud_remote_run(
            "shot6",
            None,
            &permit,
            &run_spec,
            &bundle_path,
        )?;
        let result = loop {
            match timeout(Duration::from_secs(30), remote.next())
                .await
                .context("timed out waiting for remote run")?
            {
                Some(RemoteRunEvent::Done(res)) => break res,
                Some(RemoteRunEvent::Failed(msg)) => anyhow::bail!("remote run failed: {msg}"),
                Some(RemoteRunEvent::Progress { .. }) => {}
                None => anyhow::bail!("remote run stream ended without a result"),
            }
        };
        drop(remote);
        let pin = match result {
            RemoteRunResult::Ok(ok) => ok.pin,
            RemoteRunResult::Err(err) => {
                anyhow::bail!("remote run error {}: {}", err.error_code, err.message)
            }
        };
        ensure!(
            pin.seeder_id == worker_ids[0],
            "expected pod 0 to be the pinned seeder"
        );
        ensure!(pin.meta.has_sim_bundle, "pin missing BASIM001 sim bundle");
        ensure!(
            pin.meta.raw_scene_sha256 == scene_sha && pin.logical_bytes == scene_len,
            "pin scene identity/length mismatch"
        );

        // Wait until pod 0 is idle again before consuming the next permit.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while ids.iter().any(|id| home.invite_state(id) != "idle") {
            ensure!(std::time::Instant::now() < deadline, "pods did not return idle");
            sleep(Duration::from_millis(10)).await;
        }

        // Reset throttled uplink accounting so only the render phase is measured.
        throttle(&home, 8 << 20);
        let render_uplink_base = uplink_bytes(&home);
        let permit3 = home.permit_with_options("shot6", DOC, &ids, true)?;
        let mut run = home.start_cloud_remote(spec((1..=6).collect()), None, &permit3, &pin)?;
        let mut verified = 0u32;
        loop {
            match timeout(Duration::from_secs(30), run.next())
                .await
                .context("timed out waiting for cloud remote render")??
            {
                Event::Verified { done, .. } => verified = done,
                Event::Complete => break,
                Event::Render { .. } => anyhow::bail!("skip_home run must not render on Home"),
            }
        }
        ensure!(verified == 6, "expected 6 verified frames, got {verified}");
        let rendered_total: usize = rendered_by_pod
            .iter()
            .map(|c| c.load(Ordering::SeqCst))
            .sum();
        ensure!(rendered_total == 6, "expected 6 pod renders, got {rendered_total}");

        let acct = home.bake_accounting();
        let render_uplink = uplink_bytes(&home).saturating_sub(render_uplink_base);
        eprintln!(
            "in-dc-bake: bundle={bundle_bytes} logical={} cas_new={} cas_reused={} input_uploaded={} input_cache_hit={} home_bake_sent={} home_bake_recv={} remote_run_input_sent={} pod_to_pod={} render_uplink={} rendered={} verified={}",
            pin.logical_bytes,
            pin.cas_new_bytes,
            pin.cas_reused_bytes,
            pin.input_bytes_uploaded,
            pin.input_cache_hit_bytes,
            acct.home_bake_bytes_sent,
            acct.home_bake_bytes_recv,
            acct.remote_run_input_bytes_sent,
            acct.pod_to_pod_bytes,
            render_uplink,
            rendered_total,
            verified,
        );

        ensure!(
            acct.home_bake_bytes_sent == 0,
            "Home bake bytes sent must be zero, got {}",
            acct.home_bake_bytes_sent
        );
        ensure!(
            acct.home_bake_bytes_recv == 0,
            "Home bake bytes recv must be zero, got {}",
            acct.home_bake_bytes_recv
        );
        ensure!(
            acct.pod_to_pod_bytes > 0,
            "expected pod-to-pod CAS bytes during remote-seeded render, got 0"
        );
        ensure!(
            acct.remote_run_input_bytes_sent == bundle_bytes,
            "remote-run input accounting {} != bundle bytes {bundle_bytes}",
            acct.remote_run_input_bytes_sent
        );
        ensure!(
            render_uplink < 65_536,
            "render-phase Home uplink {render_uplink} is not tiny descriptor-only bytes"
        );
        ensure!(
            render_uplink < scene_len / 16,
            "render-phase Home uplink {render_uplink} is suspiciously close to scene {scene_len}"
        );

        drop(run);
        for t in tasks {
            t.abort();
        }
        for r in routers {
            let _ = r.shutdown().await;
        }
        server.shutdown().await
    })
    .await?
}

fn build_sample_spec(b: &[u8]) -> RemoteRunSpec {
    let word = |off: usize, len: usize| -> String {
        (0..len)
            .map(|i| {
                let c = b[(off + i) % b.len()] % 62;
                char::from(if c < 10 {
                    b'0' + c
                } else if c < 36 {
                    b'a' + (c - 10)
                } else {
                    b'A' + (c - 36)
                })
            })
            .collect()
    };
    RemoteRunSpec {
        session_id: word(1, 12),
        keep_session: b[2] & 1 != 0,
        reset: b[3] & 1 != 0,
        entry_mode: if b[4] & 1 == 0 {
            ba_protocol::farm::remote_run::EntryMode::Path
        } else {
            ba_protocol::farm::remote_run::EntryMode::Code
        },
        entry: format!("src/{}.blood", word(5, 9)),
        rel_cwd: if b[6] & 1 == 0 {
            String::new()
        } else {
            format!("shots/{}", word(7, 5))
        },
        inputs: vec![format!("assets/{}.blend", word(8, 7))],
        args: vec![("k".into(), word(9, 6)), ("temperature".into(), word(10, 4))],
        denoise: b[11] & 1 != 0,
        include_qa: b[12] & 1 != 0,
        bake_actors: b[13] & 1 != 0,
        frames: vec![i32::from(b[14]) - 120, i32::from(b[15]) + 1],
        width: (b[16] & 1 != 0).then(|| 64 + u32::from(b[17])),
        height: (b[18] & 1 != 0).then(|| 64 + u32::from(b[19])),
        samples: (b[20] & 1 != 0).then(|| 1 + u32::from(b[21])),
        file_format: (b[22] & 1 != 0).then(|| ["PNG", "OPEN_EXR", "OPEN_EXR_MULTILAYER"][b[23] as usize % 3].into()),
        film_transparent: (b[24] & 1 != 0).then(|| b[25] & 1 != 0),
        engine: (b[26] & 1 != 0).then(|| ["CYCLES", "BLENDER_EEVEE", "BLENDER_WORKBENCH"][b[27] as usize % 3].into()),
        preferred_seeder: (b[28] & 1 != 0).then(|| [b[29]; 32]),
        require_preferred_seeder: b[30] & 1 != 0,
        provider: word(31, 8),
        preset: word(32, 8),
        volume_id: word(33, 8),
        extensions: ba_protocol::farm::ext::ExtRunSpec {
            required: vec![ba_protocol::farm::ext::ExtRequirement {
                id: format!("baku.{}", word(34, 6)),
                eval_ids: vec![word(35, 5)],
                provenance: None,
            }],
            sources: vec![ba_protocol::farm::ext::ExtSource {
                id: format!("baku.{}", word(36, 6)),
                source: format!("/ext/{}", word(37, 8)),
                target: (b[38] & 1 != 0).then(|| "source".into()),
            }],
            bake_actors: b[39] & 1 != 0,
        },
    }
}

fn sample_meta_pbt(b: &[u8]) -> RemoteSceneMeta {
    RemoteSceneMeta {
        width: 8 + u32::from(b[1]),
        height: 8 + u32::from(b[2]),
        percentage: 100,
        samples: 1 + u32::from(b[3] % 16),
        device: Device::Cpu,
        frame_start: 1,
        frame_end: 1 + i32::from(b[4] % 8),
        fps: 24.0 + f32::from(b[5] % 16),
        engine: "CYCLES".into(),
        file_format: "PNG".into(),
        color_mode: "RGBA".into(),
        color_depth: "8".into(),
        film_transparent: b[6] & 1 != 0,
        packed_frames: vec![1, 2],
        has_sim_bundle: b[7] & 1 != 0,
        sim_bytes: u64::from(b[8]),
        blend_bytes: u64::from(b[9]),
        raw_scene_len: u64::from(b[10] | 1),
        raw_scene_sha256: [b[11]; 32],
        has_ext_envelope: b[12] & 1 != 0,
        required_extensions: Vec::new(),
        warnings: vec![format!("w{}", b[13])],
    }
}

fn sample_pin_pbt(b: &[u8], descriptor_len: usize) -> RemoteScenePin {
    let descriptor: Vec<u8> = (0..descriptor_len.max(1))
        .map(|i| b[(i + 1) % b.len()] ^ (i as u8))
        .collect();
    let manifest_sha256 = sha256(&descriptor);
    RemoteScenePin {
        manifest_descriptor: descriptor,
        manifest_sha256,
        logical_bytes: u64::from(b[2]) * 1024 + u64::from(b[3]),
        seeder_id: [b[4]; 32],
        shared_volume: b[5] & 1 != 0,
        volume_id: format!("vol_{}", b[6]),
        provider: format!("p{}", b[7]),
        preset: format!("r{}", b[8]),
        meta: sample_meta_pbt(b),
        input_bytes_uploaded: u64::from(b[9]),
        input_cache_hit_bytes: u64::from(b[10]),
        cas_new_bytes: u64::from(b[11]),
        cas_reused_bytes: u64::from(b[12]),
        sim_slices: None,
    }
}

fn assert_all_truncations_and_trailing_fail<F>(raw: &[u8], mut decode: F)
where
    F: FnMut(&[u8]) -> std::result::Result<(), String>,
{
    decode(raw).expect("full encoding must decode");
    // Every proper prefix (including empty) must fail closed.
    for cut in 0..raw.len() {
        assert!(
            decode(&raw[..cut]).is_err(),
            "truncation at {cut}/{} decoded successfully",
            raw.len()
        );
    }
    let mut trailing = raw.to_vec();
    trailing.push(0);
    assert!(
        decode(&trailing).is_err(),
        "encoding with a trailing byte decoded successfully"
    );
}

fn decode_child_strict(raw: &[u8]) -> std::result::Result<Vec<u8>, String> {
    if raw.len() < ba_protocol::farm::remote_run::CHILD_HEADER_LEN {
        return Err("truncated child frame header".into());
    }
    let header_len = ba_protocol::farm::remote_run::CHILD_HEADER_LEN;
    let mut hdr = [0u8; ba_protocol::farm::remote_run::CHILD_HEADER_LEN];
    hdr.copy_from_slice(&raw[..header_len]);
    let len = decode_child_header(&hdr)? as usize;
    if raw.len() != hdr.len() + len {
        return Err("child frame length mismatch or trailing bytes".into());
    }
    Ok(raw[header_len..].to_vec())
}

fn decode_request_strict(raw: &[u8]) -> std::result::Result<(), String> {
    if raw.len() < HEADER_LEN {
        return Err("truncated BCB1 header".into());
    }
    let mut hdr = [0u8; HEADER_LEN];
    hdr.copy_from_slice(&raw[..HEADER_LEN]);
    let (tag, len) = decode_header(&hdr)?;
    let body = &raw[HEADER_LEN..];
    if body.len() != len as usize {
        return Err("truncated or trailing BCB1 request body".into());
    }
    RequestFrame::decode_body(tag, body).map(|_| ())
}

fn decode_response_strict(raw: &[u8]) -> std::result::Result<(), String> {
    if raw.len() < HEADER_LEN {
        return Err("truncated BCB1 header".into());
    }
    let mut hdr = [0u8; HEADER_LEN];
    hdr.copy_from_slice(&raw[..HEADER_LEN]);
    let (tag, len) = decode_header(&hdr)?;
    let body = &raw[HEADER_LEN..];
    if body.len() != len as usize {
        return Err("truncated or trailing BCB1 response body".into());
    }
    ResponseFrame::decode_body(tag, body).map(|_| ())
}

#[test]
fn pbt_remote_run_binary_codecs_reject_truncation_and_trailing_bytes() {
    let gen_case = r#gen::tuple((
        r#gen::vec(r#gen::u8_range(0..=255), 64..=160),
        r#gen::u32_range(1..=512),
        r#gen::u8_range(0..=3),
        r#gen::bool(),
    ));
    property(
        gen_case,
        |_cx, (b, descriptor_len, variant, is_ok)| {
            // RemoteRunSpec
            let run_spec = build_sample_spec(&b);
            let spec_raw = run_spec.encode_le().unwrap();
            assert_eq!(RemoteRunSpec::decode_le(&spec_raw).unwrap(), run_spec);
            assert_all_truncations_and_trailing_fail(&spec_raw, |raw| {
                RemoteRunSpec::decode_le(raw).map(|_| ())
            });

            // RemoteScenePin
            let pin = sample_pin_pbt(&b, descriptor_len as usize);
            let pin_raw = pin.encode_le().unwrap();
            assert!(pin_raw.starts_with(PIN_MAGIC));
            assert_eq!(RemoteScenePin::decode_le(&pin_raw).unwrap(), pin);
            assert_all_truncations_and_trailing_fail(&pin_raw, |raw| {
                RemoteScenePin::decode_le(raw).map(|_| ())
            });

            // RemoteRunResult (both Ok(pin) and Err)
            let result = if is_ok {
                RemoteRunResult::Ok(Box::new(RemoteRunOk {
                    pin: pin.clone(),
                    stdout: format!("baked {}", b[1]),
                    artifact_hash: ba_protocol::farm::remote_run::hex_lower(
                        blake3::hash(&b).as_bytes(),
                    ),
                    cache_hit: b[2] & 1 != 0,
                    compile_ms: u64::from(b[3]),
                    exec_ms: u64::from(b[4]),
                    pack_ms: u64::from(b[5]),
                    qa_summary: format!("qa {}", b[6]),
                }))
            } else {
                RemoteRunResult::Err(RemoteRunErr {
                    error_code: format!("E{}", b[1]),
                    message: format!("boom {}", b[2]),
                    hint: format!("fix {}", b[3]),
                    stdout: format!("out {}", b[4]),
                })
            };
            let result_raw = result.encode_le().unwrap();
            assert_eq!(RemoteRunResult::decode_le(&result_raw).unwrap(), result);
            assert_all_truncations_and_trailing_fail(&result_raw, |raw| {
                RemoteRunResult::decode_le(raw).map(|_| ())
            });

            // RemoteRunChildReq / RemoteRunChildResp frames (real BRRC0001 header)
            let req = if b[7] & 1 == 0 {
                RemoteRunChildReq::Run {
                    bundle_path: format!("/tmp/b{}.brrb", b[8]),
                    out_scene_path: format!("/tmp/o{}.blend", b[9]),
                }
            } else {
                RemoteRunChildReq::Shutdown
            };
            let req_frame = req.encode_frame().unwrap();
            assert_all_truncations_and_trailing_fail(&req_frame, |raw| {
                decode_child_strict(raw)?;
                let header_len = ba_protocol::farm::remote_run::CHILD_HEADER_LEN;
                let mut hdr = [0u8; ba_protocol::farm::remote_run::CHILD_HEADER_LEN];
                hdr.copy_from_slice(&raw[..header_len]);
                let len = decode_child_header(&hdr)? as usize;
                let body = &raw[header_len..header_len + len];
                RemoteRunChildReq::decode_body(body).map(|_| ())
            });
            let header_len = ba_protocol::farm::remote_run::CHILD_HEADER_LEN;
            let mut hdr = [0u8; ba_protocol::farm::remote_run::CHILD_HEADER_LEN];
            hdr.copy_from_slice(&req_frame[..header_len]);
            let len = decode_child_header(&hdr).unwrap() as usize;
            assert_eq!(
                RemoteRunChildReq::decode_body(&req_frame[header_len..header_len + len]).unwrap(),
                req
            );

            let resp = match variant {
                0 => RemoteRunChildResp::Progress {
                    stage: b[10],
                    elapsed_ms: u64::from_be_bytes(b[..8].try_into().unwrap()),
                },
                1 => RemoteRunChildResp::Done {
                    meta: Box::new(sample_meta_pbt(&b)),
                    stdout: format!("done {}", b[11]),
                    artifact_hash: ba_protocol::farm::remote_run::hex_lower(
                        blake3::hash(&b).as_bytes(),
                    ),
                    cache_hit: b[12] & 1 != 0,
                    compile_ms: u64::from(b[13]),
                    exec_ms: u64::from(b[14]),
                    pack_ms: u64::from(b[15]),
                    qa_summary: format!("qa {}", b[16]),
                },
                _ => RemoteRunChildResp::Error(RemoteRunErr {
                    error_code: format!("E{}", b[17]),
                    message: format!("err {}", b[18]),
                    hint: format!("hint {}", b[19]),
                    stdout: format!("out {}", b[20]),
                }),
            };
            let resp_frame = resp.encode_frame().unwrap();
            assert_all_truncations_and_trailing_fail(&resp_frame, |raw| {
                decode_child_strict(raw)?;
                let header_len = ba_protocol::farm::remote_run::CHILD_HEADER_LEN;
                let mut hdr = [0u8; ba_protocol::farm::remote_run::CHILD_HEADER_LEN];
                hdr.copy_from_slice(&raw[..header_len]);
                let len = decode_child_header(&hdr)? as usize;
                let body = &raw[header_len..header_len + len];
                RemoteRunChildResp::decode_body(body).map(|_| ())
            });
            let header_len = ba_protocol::farm::remote_run::CHILD_HEADER_LEN;
            let mut rhdr = [0u8; ba_protocol::farm::remote_run::CHILD_HEADER_LEN];
            rhdr.copy_from_slice(&resp_frame[..header_len]);
            let rlen = decode_child_header(&rhdr).unwrap() as usize;
            assert_eq!(
                RemoteRunChildResp::decode_body(&resp_frame[header_len..header_len + rlen]).unwrap(),
                resp
            );

            // BCB1: 3 new RequestFrame variants and 2 new ResponseFrame variants.
            let selection = ba_farm::cloud_broker::CloudSelection {
                provider: format!("p{}", b[21]),
                preset: format!("r{}", b[22]),
                count: 1 + u32::from(b[23] % 8),
                image: (b[24] & 1 != 0).then(|| format!("repo/img:v{}", b[25])),
                keep_warm_s: (b[26] & 1 != 0).then(|| u64::from(b[27])),
                max_usd_micro: (b[28] & 1 != 0).then(|| u64::from(b[29]) * 1000),
                cloud_only: b[30] & 1 != 0,
                region: (b[31] & 1 != 0).then(|| format!("R{}", b[32])),
                volume_id: (b[33] & 1 != 0).then(|| format!("v{}", b[34])),
                volume_mount: (b[35] & 1 != 0).then(|| format!("/mnt/{}", b[36])),
            };
            let pin_bytes = pin_raw.clone();
            let ext_bundles = vec![ba_farm::cloud_broker::PackedExtMeta {
                id: format!("baku.x{}", b[37]),
                target: "source".into(),
                len: u64::from(b[38]),
                sha256: [b[39]; 32],
            }];
            let request_frames = vec![
                RequestFrame::SubmitRemoteRun(Box::new(SubmitRemoteRunHeader {
                    selection: selection.clone(),
                    session: format!("s{}", b[40]),
                    bundle_len: u64::from(b[41]) * 17 + 1,
                    bundle_sha256: [b[42]; 32],
                    ext_bundles: ext_bundles.clone(),
                })),
                RequestFrame::SubmitRemoteJob(Box::new(SubmitRemoteJobHeader {
                    selection: selection.clone(),
                    scene_label: (b[43] & 1 != 0).then(|| format!("shot{}", b[44])),
                    spec: {
                        let mut job_spec = spec(vec![1, i32::from(b[45])]);
                        job_spec.recipe.width = 8 + u32::from(b[45]);
                        job_spec
                    },
                    pin_bytes: pin_bytes.clone(),
                })),
                RequestFrame::PullScene(Box::new(PullSceneHeader {
                    selection: selection.clone(),
                    session: format!("s{}", b[46]),
                    pin_bytes: pin_bytes.clone(),
                })),
            ];
            for frame in request_frames {
                let raw = frame.encode().unwrap();
                assert_eq!(&raw[..4], b"BCB1");
                decode_request_strict(&raw).unwrap();
                let mut hdr = [0u8; HEADER_LEN];
                hdr.copy_from_slice(&raw[..HEADER_LEN]);
                let (tag, len) = decode_header(&hdr).unwrap();
                assert_eq!(len as usize, raw.len() - HEADER_LEN);
                assert_eq!(
                    RequestFrame::decode_body(tag, &raw[HEADER_LEN..]).unwrap(),
                    frame
                );
                assert_all_truncations_and_trailing_fail(&raw, decode_request_strict);
            }
            let response_frames = vec![
                ResponseFrame::RemoteRunDone {
                    len: u64::from(b[47]) * 29 + 1,
                    sha256: [b[48]; 32],
                },
                ResponseFrame::SceneChunk {
                    len: u32::from(b[49]) * 11 + 1,
                },
            ];
            for frame in response_frames {
                let raw = frame.encode().unwrap();
                assert_eq!(&raw[..4], b"BCB1");
                decode_response_strict(&raw).unwrap();
                let mut hdr = [0u8; HEADER_LEN];
                hdr.copy_from_slice(&raw[..HEADER_LEN]);
                let (tag, len) = decode_header(&hdr).unwrap();
                assert_eq!(len as usize, raw.len() - HEADER_LEN);
                assert_eq!(
                    ResponseFrame::decode_body(tag, &raw[HEADER_LEN..]).unwrap(),
                    frame
                );
                assert_all_truncations_and_trailing_fail(&raw, decode_response_strict);
            }
        },
    )
    .seed(0x4243_4231)
    .runs(32)
    .property_id("P-INDC-BIN")
    .title("remote-run and BCB1 binary codecs round-trip and reject truncation/trailing bytes")
    .check();
}
