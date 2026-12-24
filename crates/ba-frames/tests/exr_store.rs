use ba_frames::{FrameFormat, Frozen, KeyHasher, Store, binary, path_for, verify};
use ba_imaging::{
    ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrPass, ExrWindow, PngChannels,
    encode_exr_multilayer, encode_exr_single, encode_png_rgba8,
};
use std::fs;

fn sample_exr(w: u32, h: u32, seed: f32) -> Vec<u8> {
    let px: Vec<[f32; 4]> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                [
                    (x as f32 / w as f32) * 2.0 + seed,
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
            depth: ExrDepth::Half,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(w, h),
        },
    )
    .unwrap()
}

fn sample_multilayer(w: u32, h: u32, seed: f32) -> Vec<u8> {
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
    encode_exr_multilayer(&passes, ExrDepth::Float, ExrCodec::Zip, ExrWindow::full(w, h)).unwrap()
}

fn sample_png(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 80, 255]);
        }
    }
    encode_png_rgba8(w, h, &rgba, PngChannels::Rgba).unwrap()
}

fn proof_bin(scene_tag: &str, format: FrameFormat) -> Frozen {
    let mut sh = KeyHasher::new("scene:test");
    sh.str(scene_tag);
    let mut rh = KeyHasher::new("renderer:test");
    rh.str("cpu");
    Frozen::from_digests([8, 6], sh.finish_hex(), rh.finish_hex()).with_format(format)
}

#[test]
fn exr_and_multilayer_store_hit_verify_and_prune_with_binary_receipts() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("store");
    let store = Store::new(&store_dir);

    // 1. OPEN_EXR
    let exr_out = tmp.path().join("out_exr");
    let exr_proof = proof_bin("shot1", FrameFormat::OpenExr).with_camera(Some("Cam_A".into()));
    let (m1, r1) = store
        .resolve(&exr_proof, &[1, 3, 4], 1, 10, Some(&exr_out), |run, stage| {
            for &f in run {
                fs::write(
                    path_for(stage, f, FrameFormat::OpenExr),
                    sample_exr(8, 6, f as f32 * 0.1),
                )?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!((r1.rendered, r1.hit_verified), (3, 0));
    assert_eq!(r1.runs, vec![[1, 1, 1], [3, 4, 1]]);
    assert!(exr_out.join("frame_0001.exr").is_file());
    assert!(exr_out.join("frame_0003.exr").is_file());
    assert!(exr_out.join("frame_0004.exr").is_file());
    // Binary sidecars only — zero JSON emitted for EXR.
    assert!(!exr_out.join("frames.json").exists());
    assert!(!exr_out.join("frame-report.json").exists());
    let bfm = fs::read(exr_out.join(binary::MANIFEST_FILE)).unwrap();
    assert!(bfm.starts_with(&binary::MANIFEST_MAGIC));
    let decoded_m = binary::decode_manifest(&bfm).unwrap();
    assert_eq!(decoded_m.frozen, m1.frozen);
    assert_eq!(decoded_m.frames, m1.frames);
    let bfrp = fs::read(exr_out.join(binary::REPORT_FILE)).unwrap();
    assert!(bfrp.starts_with(&binary::REPORT_MAGIC));
    assert_eq!(binary::decode_report(&bfrp).unwrap(), r1);

    // Store receipts are .bfr (BAFR0001), blobs are .exr, zero .json in store so far.
    for entry in fs::read_dir(store_dir.join("frames")).unwrap() {
        let p = entry.unwrap().path();
        assert_eq!(p.extension().unwrap(), binary::RECEIPT_EXT);
        let raw = fs::read(&p).unwrap();
        assert_eq!(raw.len(), binary::RECEIPT_BYTES);
        assert!(raw.starts_with(&binary::RECEIPT_MAGIC));
    }
    for entry in fs::read_dir(store_dir.join("blobs")).unwrap() {
        assert_eq!(entry.unwrap().path().extension().unwrap(), "exr");
    }

    // Repeat with one extra frame (2): 1, 3, 4 are verified hits; only 2 renders.
    let (_, r2) = store
        .resolve(
            &exr_proof,
            &[1, 2, 3, 4],
            1,
            10,
            Some(&exr_out),
            |run, stage| {
                assert_eq!(run, &[2]);
                fs::write(
                    path_for(stage, 2, FrameFormat::OpenExr),
                    sample_exr(8, 6, 0.2),
                )?;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!((r2.rendered, r2.hit_verified), (1, 3));

    // Delete materialized output frame_0003.exr -> rematerialized from cache without re-render.
    fs::remove_file(exr_out.join("frame_0003.exr")).unwrap();
    let (_, r3) = store
        .resolve(&exr_proof, &[1, 3], 1, 10, Some(&exr_out), |_, _| {
            anyhow::bail!("should be a cache hit")
        })
        .unwrap();
    assert_eq!((r3.rendered, r3.hit_verified, r3.rematerialized), (0, 2, 1));
    assert!(exr_out.join("frame_0003.exr").is_file());

    // 2. OPEN_EXR_MULTILAYER with deterministic pass-list digest.
    let ml_out = tmp.path().join("out_ml");
    let ml_a = proof_bin("shot1", FrameFormat::OpenExrMultilayer)
        .with_camera(Some("Cam_A".into()))
        .with_passes(["normal", "depth", "depth"]);
    let ml_b = proof_bin("shot1", FrameFormat::OpenExrMultilayer)
        .with_camera(Some("Cam_A".into()))
        .with_passes(["depth", "normal"]);
    let ml_c = proof_bin("shot1", FrameFormat::OpenExrMultilayer)
        .with_camera(Some("Cam_A".into()))
        .with_passes(["depth"]);
    assert_eq!(ml_a.frame_key(1).unwrap(), ml_b.frame_key(1).unwrap());
    assert_ne!(ml_a.frame_key(1).unwrap(), ml_c.frame_key(1).unwrap());
    assert_ne!(ml_a.frame_key(1).unwrap(), exr_proof.frame_key(1).unwrap());

    let (ml_m, ml_r) = store
        .resolve(&ml_a, &[1], 1, 10, Some(&ml_out), |run, stage| {
            for &f in run {
                fs::write(
                    path_for(stage, f, FrameFormat::OpenExrMultilayer),
                    sample_multilayer(8, 6, 0.5),
                )?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!((ml_r.rendered, ml_r.hit_verified), (1, 0));
    assert_eq!(ml_m.frames[0].depth, 32);
    assert_eq!(ml_m.frames[0].format, FrameFormat::OpenExrMultilayer);

    // Reordered pass list hits the exact same cached multilayer EXR.
    let (_, ml_hit) = store
        .resolve(&ml_b, &[1], 1, 10, Some(&ml_out), |_, _| {
            anyhow::bail!("reordered passes must hit cache")
        })
        .unwrap();
    assert_eq!((ml_hit.rendered, ml_hit.hit_verified), (0, 1));

    // 3. Legacy PNG coexists in the exact same store.
    let png_out = tmp.path().join("out_png");
    let png_proof = Frozen::new([8, 6], &"shot1", &"cpu").unwrap();
    assert!(png_proof.is_legacy_png());
    let (_, png_r) = store
        .resolve(&png_proof, &[1], 1, 10, Some(&png_out), |run, stage| {
            for &f in run {
                fs::write(ba_frames::path(stage, f), sample_png(8, 6))?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!((png_r.rendered, png_r.hit_verified), (1, 0));
    assert!(png_out.join("frame_0001.png").is_file());
    assert!(png_out.join("frames.json").is_file());

    // 4. Prune removes both PNG and EXR blobs and both .json and .bfr receipts.
    let retained = store.prune(0).unwrap();
    assert_eq!(retained, 0);
    assert_eq!(fs::read_dir(store_dir.join("blobs")).unwrap().count(), 0);
    assert_eq!(fs::read_dir(store_dir.join("frames")).unwrap().count(), 0);
}

#[test]
fn verify_rejects_truncated_exr_and_unnamed_single_layer_for_multilayer() {
    let single = sample_exr(8, 6, 0.0);
    let exr_proof = proof_bin("s", FrameFormat::OpenExr);
    assert!(verify(&exr_proof, 1, &single).is_ok());
    assert!(verify(&exr_proof, 1, &single[..single.len() - 1]).is_err());
    assert!(verify(&exr_proof, 1, &single[..single.len() / 2]).is_err());
    assert!(verify(&exr_proof, 1, &[]).is_err());

    let ml_proof = proof_bin("s", FrameFormat::OpenExrMultilayer);
    assert!(
        verify(&ml_proof, 1, &single).is_err(),
        "unnamed single-layer EXR must be rejected for OPEN_EXR_MULTILAYER"
    );
    let multi = sample_multilayer(8, 6, 0.0);
    assert!(verify(&ml_proof, 1, &multi).is_ok());
    assert!(verify(&ml_proof, 1, &multi[..multi.len() - 1]).is_err());
}

#[test]
fn corrupted_cached_exr_blob_is_rejected_and_repaired() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::new(tmp.path().join("store"));
    let out = tmp.path().join("out");
    let proof = proof_bin("repair", FrameFormat::OpenExr);
    let (m, _) = store
        .resolve(&proof, &[1], 1, 10, Some(&out), |_, stage| {
            fs::write(path_for(stage, 1, FrameFormat::OpenExr), sample_exr(8, 6, 0.1))?;
            Ok(())
        })
        .unwrap();
    let blob = store.blob(&m.frames[0]).unwrap();
    let mut raw = fs::read(&blob).unwrap();
    raw.truncate(raw.len() - 3);
    fs::write(&blob, &raw).unwrap();

    let (_, r) = store
        .resolve(&proof, &[1], 1, 10, Some(&out), |_, stage| {
            fs::write(path_for(stage, 1, FrameFormat::OpenExr), sample_exr(8, 6, 0.1))?;
            Ok(())
        })
        .unwrap();
    assert_eq!((r.rejected, r.rendered, r.hit_verified), (1, 1, 0));
}