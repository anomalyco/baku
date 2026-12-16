//! Exercise the on-disk protocol through independent Store handles.
use anyhow::{Result, bail};
use ba_frames::{Frozen, Store, path, runs, verify};
use image::{Rgb, RgbImage};
use std::{
    fs,
    path::Path,
    sync::{Barrier, Mutex},
};

fn png(frame: i32) -> Vec<u8> {
    ba_imaging::encode_png_rgb8(&RgbImage::from_pixel(8, 6, Rgb([frame as u8, 0, 0]))).unwrap()
}
fn render(frames: &[i32], out: &Path) -> Result<()> {
    for &f in frames {
        fs::write(path(out, f), png(f))?;
    }
    Ok(())
}
fn frozen() -> Frozen {
    Frozen::new([8, 6], &"toy", &"CPU").unwrap()
}

#[test]
fn overlapping_callers_have_one_producer_per_key() {
    let root = tempfile::tempdir().unwrap();
    let produced = Mutex::new(Vec::new());
    let barrier = Barrier::new(2);
    std::thread::scope(|scope| {
        let call = |start| {
            barrier.wait();
            let frames: Vec<_> = (start..start + 12).collect();
            let (ready, _) = Store::new(root.path())
                .resolve(&frozen(), &frames, 1, 10, None, |run, dir| {
                    produced.lock().unwrap().extend_from_slice(run);
                    render(run, dir)
                })
                .unwrap();
            for r in ready.frames {
                assert_eq!(r, verify(&frozen(), r.frame, &png(r.frame)).unwrap());
            }
        };
        scope.spawn(move || call(1));
        scope.spawn(move || call(5));
    });
    let mut got = produced.into_inner().unwrap();
    got.sort_unstable();
    assert_eq!(got, (1..=16).collect::<Vec<_>>());
}

#[test]
fn interrupted_take_resumes_from_last_verified_run() -> Result<()> {
    let root = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let frames: Vec<_> = (1..=50).collect();
    let attempt = store.resolve(&frozen(), &frames, 1, 17, None, |run, dir| {
        render(run, dir)?;
        if run[0] == 18 {
            bail!("interrupted")
        }
        Ok(())
    });
    assert!(attempt.is_err());
    let (_, report) = store.resolve(&frozen(), &frames, 1, 50, None, render)?;
    assert_eq!((report.hit_verified, report.rendered), (17, 33));
    assert_eq!(report.runs, [[18, 50, 1]]);
    Ok(())
}

#[test]
fn sparse_phase_and_local_influence() -> Result<()> {
    let chunks: Vec<_> = runs(&[1, 3, 7, 9, 11], 2, 64).collect();
    assert_eq!(chunks, [&[1, 3][..], &[7, 9, 11]]);
    let root = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let frames = [-3, -1, 1, 5, 7];
    let mut proof = frozen();
    store.resolve(&proof, &[-1], 1, 1, None, render)?;
    let (old, report) = store.resolve(&proof, &frames, 2, 8, None, render)?;
    assert_eq!(report.runs, [[-3, -3, 2], [1, 1, 2], [5, 7, 2]]);
    proof.mapped.insert(1, "new plate".into());
    let (new, report) = store.resolve(&proof, &frames, 2, 8, None, render)?;
    assert_eq!(report.runs, [[1, 1, 2]]);
    assert_ne!(old.frames[2].key, new.frames[2].key);
    assert_eq!(old.frames[2].pixels, new.frames[2].pixels);
    Ok(())
}

#[test]
fn stale_and_corrupt_data_never_count_as_hits() -> Result<()> {
    let root = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let frames = [1, 2, 3, 4, 5, 6];
    let resolve = || store.resolve(&frozen(), &frames, 1, 10, None, render);
    let (initial, _) = resolve()?;
    let r = &initial.frames;
    let mut a = png(1);
    a.truncate(a.len() - 12); // full IDAT, no IEND
    fs::write(store.blob(&r[0])?, a)?;
    let mut b = png(2);
    *b.last_mut().unwrap() ^= 1;
    fs::write(store.blob(&r[1])?, b)?;
    let c = png(9);
    assert_eq!(c.len() as u64, r[2].bytes);
    fs::write(store.blob(&r[2])?, c)?;
    let entry = root.path().join(format!("frames/{}.json", r[4].key));
    fs::write(entry, serde_json::to_vec(&r[3])?)?;
    let (ready, report) = resolve()?;
    assert_eq!(report.runs, [[1, 3, 1], [5, 5, 1]]);
    assert_eq!(report.rejected, 4);
    assert_eq!(&ready.frames, r);
    let invalid = Frozen::new([8, 8], &"toy", &"cpu")?;
    assert!(verify(&invalid, 1, &png(1)).is_err());
    Ok(())
}

#[test]
fn a_partial_native_success_cannot_publish_holes() -> Result<()> {
    let root = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let mut attempts = Vec::new();
    let frames = [1, 2, 3, 4, 5];
    let (m, r) = store.resolve(&frozen(), &frames, 1, 5, None, |run, stage| {
        attempts.push(run.to_vec());
        render(run, stage)?;
        if attempts.len() == 1 {
            for f in [1, 2, 5] {
                fs::write(path(stage, f), [])?;
            }
        }
        Ok(())
    })?;
    assert_eq!(attempts, vec![frames.to_vec(), vec![1, 2], vec![5]]);
    assert_eq!((m.frames.len(), r.rejected), (5, 3));
    let output = root.path().join("out");
    assert!(
        store
            .resolve(&frozen(), &[6], 1, 5, Some(&output), |_, _| Ok(()))
            .is_err()
    );
    assert!(!output.join("frames.json").exists());
    Ok(())
}

#[test]
fn cold_output_cannot_hide_an_empty_write() -> Result<()> {
    let root = tempfile::tempdir()?;
    render(&[1, 2], root.path())?;
    let result = ba_frames::render_once(root.path(), Some([8, 6]), &[1, 2], 1, 2, |_, dir| {
        render(&[1], dir)?;
        fs::write(path(dir, 2), [])?;
        Ok(())
    });
    assert!(result.is_err());
    Ok(())
}

/// A single uncompressed deflate block split across two IDATs. All PNG
/// chunk CRCs are valid, including when only the zlib trailer is damaged.
fn numbered_png(trailer: usize, flip: bool) -> Vec<u8> {
    fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(data);
        png.extend(crc32fast::hash(&png[start..]).to_be_bytes());
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut png, b"IHDR", &[0, 0, 0, 8, 0, 0, 0, 6, 8, 2, 0, 0, 0]);
    let mut block = vec![0x78, 1, 1, 150, 0, 105, 255];
    let (mut a, mut b) = (1_u32, 0_u32);
    for y in 0..6u8 {
        for c in std::iter::once(0).chain((0..24).map(|i| i * 10 + y)) {
            block.push(c);
            a = (a + u32::from(c)) % 65521;
            b = (b + a) % 65521;
        }
    }
    block.extend(&((b << 16) | (a ^ u32::from(flip))).to_be_bytes()[..trailer]);
    chunk(&mut png, b"IDAT", &block[..76]);
    chunk(&mut png, b"IDAT", &block[76..]);
    chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn a_complete_raster_without_a_valid_zlib_trailer_is_never_a_hit() -> Result<()> {
    let ok = numbered_png(4, false);
    verify(&frozen(), 1, &ok)?;
    let mut accepted = Vec::new();
    for (trailer, flip) in [(4, true), (0, false), (3, false)] {
        let dir = tempfile::tempdir()?;
        let store = Store::new(dir.path());
        let bytes = numbered_png(trailer, flip);
        let result = store.resolve(&frozen(), &[1], 1, 1, None, |_, stage| {
            fs::write(path(stage, 1), &bytes)?;
            Ok(())
        });
        let (_, report) = store.resolve(&frozen(), &[1], 1, 1, None, render)?;
        if result.is_ok() || report.hit_verified != 0 {
            accepted.push((trailer, flip));
        }
    }
    assert!(
        accepted.is_empty(),
        "accepted invalid IDAT trailers {accepted:?}"
    );
    Ok(())
}

#[test]
fn cold_replacement_retires_the_previous_delivery_proof() -> Result<()> {
    let root = tempfile::tempdir()?;
    let out = root.path().join("delivery");
    let store = Store::new(root.path().join("cas"));
    store.resolve(&frozen(), &[1, 2], 1, 2, Some(&out), render)?;
    assert!(out.join("frames.json").is_file());
    ba_frames::render_once(&out, Some([8, 6]), &[1, 2], 1, 2, |frames, stage| {
        for &f in frames {
            fs::write(path(stage, f), png(f + 10))?;
        }
        Ok(())
    })?;
    assert_eq!(fs::read(path(&out, 1))?, png(11));
    for file in ["frames.json", "frame-report.json"] {
        assert!(!out.join(file).exists(), "stale {file} after cold render");
    }
    Ok(())
}

#[test]
fn uncached_validation_releases_first_and_reports_only_public_paths() -> Result<()> {
    use ba_frames::{Event, render_once_with_progress};
    let root = tempfile::tempdir()?;
    let out = root.path();
    let mut events = Vec::new();
    let result = render_once_with_progress(
        out,
        Some([8, 6]),
        &[1, 2, 3, 4],
        1,
        2,
        |run, stage| {
            render(run, stage)?;
            if run.contains(&4) {
                fs::write(path(stage, 4), numbered_png(3, false))?;
            }
            Ok(())
        },
        |e| {
            events.push(match e {
                Event::Rendered => 0,
                Event::Verified(f) => f,
                _ => unreachable!(),
            });
            Ok(())
        },
    );
    assert_eq!(events, [0, 1, 2, 3]);
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains(&path(out, 4).display().to_string()) && !error.contains(".ba-render-"),
        "{error}"
    );
    let store = Store::new(out.join("store"));
    let err = store
        .resolve(&frozen(), &[4], 1, 1, Some(out), |_, _| Ok(()))
        .unwrap_err();
    let error = format!("{err:#}");
    assert!(
        error.contains(&path(out, 4).display().to_string()) && !error.contains(".ba-render-"),
        "{error}"
    );
    Ok(())
}

#[test]
fn cancelled_delivery_removes_its_stage_without_publishing() -> Result<()> {
    let root = tempfile::tempdir()?;
    let result = ba_frames::render_once_with_progress(
        root.path(),
        Some([8, 6]),
        &[1, 2, 3, 4],
        1,
        2,
        render,
        |e| {
            if matches!(e, ba_frames::Event::Verified(_)) {
                bail!("cancelled")
            } else {
                Ok(())
            }
        },
    );
    assert!(result.is_err());
    assert_eq!(fs::read_dir(root.path())?.count(), 0);
    Ok(())
}

#[test]
fn offline_prune_respects_pins_and_counts_shared_blobs_once() -> Result<()> {
    let root = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let plate = png(1);
    let (m, _) = store.resolve(&frozen(), &[1, 2], 1, 2, None, |frames, dir| {
        for &f in frames {
            fs::write(path(dir, f), &plate)?;
        }
        Ok(())
    })?;
    let pin = store.pin()?;
    assert!(store.prune(0).is_err());
    drop(pin);
    let mut cap = plate.len() as u64;
    for r in &m.frames {
        cap += fs::metadata(root.path().join(format!("frames/{}.json", r.key)))?.len();
    }
    let other = root.path().join("blobs/manual.png");
    fs::write(&other, &plate)?;
    assert_eq!(store.prune(cap)?, cap);
    assert!(store.prune(cap - 1)? < cap);
    assert_eq!(fs::read_dir(root.path().join("frames"))?.count(), 1);
    assert!(store.blob(&m.frames[0])?.exists());
    assert_eq!(store.prune(0)?, 0);
    assert!(!store.blob(&m.frames[0])?.exists());
    assert!(other.exists());
    assert_eq!(fs::read_dir(root.path().join("leases"))?.count(), 0);
    Ok(())
}

#[test]
fn mixed_preview_delivers_pixels_without_satisfying_strict_rerun() -> Result<()> {
    let root = tempfile::tempdir()?;
    let out = tempfile::tempdir()?;
    let store = Store::new(root.path());
    let frames = [1, 2, 3];
    store.resolve_with_provenance(
        &frozen(),
        &frames,
        1,
        3,
        Some(out.path()),
        |run, dir| {
            render(run, dir)?;
            Ok(ba_frames::Provenance::Mixed)
        },
        |_| Ok(()),
    )?;
    assert_eq!(fs::read(path(out.path(), 2))?, png(2));
    assert!(ba_frames::delivery_sidecars(out.path())?.is_empty());
    let (_, report) = store.resolve(&frozen(), &frames, 1, 3, Some(out.path()), render)?;
    assert_eq!(report.hit_verified, 0);
    assert_eq!(report.rendered, 3);
    assert_eq!(ba_frames::delivery_sidecars(out.path())?.len(), 2);
    Ok(())
}
