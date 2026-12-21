//! P-CM: public broker APIs plus a real, isolated out-of-process quick run.
//! Build ba-chaos, ba-cli and ba-daemon first; set BA_CHAOS_BIN and PATH
//! for a non-default target directory. No cloud credentials or GPU required.
use anyhow::{Context, Result, ensure};
use ba_farm::{
    leases::Owner,
    scheduler::{Reject, Scheduler},
};
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::OnceLock,
    time::{Duration, Instant},
};

#[test]
fn p_cm_1_expiry_fences_old_pixels_before_and_after_reassignment() -> Result<()> {
    // Reproducible random histories: change owner epochs, the amount of
    // untouched work, expiry source and when the delayed upload hits Home.
    let mut seed = 0xc04d_4e21_8ea0_1167u64;
    for trial in 0..1024 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let frames = (1..=(4 + (seed % 93) as i32)).collect::<Vec<_>>();
        let mut queue = Scheduler::new(&frames, 1)?;
        let owner = Owner::new([1; 32], seed);
        let peer = Owner::new([2; 32], seed.wrapping_add(1));
        let now = Instant::now();
        let old = queue.pull(owner, 2, now).context("lease")?;
        let n = old.units[0].ordinal;
        let late = old.expires + Duration::from_millis(seed % 500);
        if seed & 8 == 0 {
            queue.release(owner)
        } else {
            assert!(queue.expire(late).contains(&owner));
        }
        let delayed = |q: &mut Scheduler| {
            let result = q.commit_reconnected(owner, old.attempt, n, [9; 32], 40, late);
            assert_eq!(
                result.unwrap_err().downcast_ref::<Reject>(),
                Some(&Reject::Stale),
                "trial {trial}"
            );
        };
        if seed & 1 != 0 {
            delayed(&mut queue);
        }
        let next = queue.pull(peer, 2, late).context("priority retry")?;
        assert_eq!(next.units[0].ordinal, n);
        assert!(next.attempt_sequence() > old.attempt_sequence());
        if seed & 2 != 0 {
            delayed(&mut queue);
        }
        assert!(queue.commit(peer, next.attempt, n, [5; 32], 30, late)?);
        delayed(&mut queue);
        assert_eq!(queue.done_hash(n), Some([5; 32]));
        assert_eq!(queue.stale_rejections(), 1 + (seed & 3).count_ones() as u64);
        assert_eq!(queue.verified(), 1);
        assert_eq!(queue.retries(), 1);
        assert_eq!(queue.in_flight(), 0);
    }
    Ok(())
}

fn binary() -> PathBuf {
    std::env::var_os("BA_CHAOS_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/debug")
                .join(format!("ba-chaos{}", std::env::consts::EXE_SUFFIX))
        })
}

struct Quick {
    _temp: tempfile::TempDir,
    root: PathBuf,
    report: Value,
}

fn quick() -> Result<&'static Quick> {
    static RUN: OnceLock<Result<Quick, String>> = OnceLock::new();
    RUN.get_or_init(|| {
        (|| -> Result<Quick> {
            let dir = tempfile::tempdir()?;
            let exe = binary()
                .canonicalize()
                .context("build ba-chaos or set BA_CHAOS_BIN")?;
            let output = Command::new(&exe)
                .args(["--local-only", "--profile", "quick"])
                .current_dir(dir.path())
                .output()?;
            ensure!(
                output.status.success(),
                "quick failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let root = fs::read_dir(dir.path().join("ba-chaos-out"))?
                .next()
                .context("missing run")??
                .path();
            let report = serde_json::from_slice(&fs::read(root.join("report.json"))?)?;
            ensure!(root.join("report.md").is_file(), "no Markdown report");
            Ok(Quick {
                _temp: dir,
                root,
                report,
            })
        })()
        .map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow::anyhow!("{e}"))
}
fn check<'a>(run: &'a Quick, prefix: &str) -> Result<&'a Value> {
    let row = run.report["checks"]
        .as_array()
        .context("checks")?
        .iter()
        .find(|r| {
            r["scenario"]
                .as_str()
                .is_some_and(|id| id.starts_with(prefix))
        })
        .context("scenario absent")?;
    ensure!(row["status"] == "pass", "{row}");
    Ok(&row["measurements"])
}

#[test]
fn p_cm_2_first_complete_has_decodable_published_files() -> Result<()> {
    let run = quick()?;
    // The controller collects these hashes on the first Complete packet,
    // before waiting for CLI exit. Re-read independently after teardown.
    let m = check(run, "F10-")?;
    let frames = m["sha256"].as_array().context("completion hashes")?;
    assert!(frames.len() >= 4);
    for (i, digest) in frames.iter().enumerate() {
        let file = run
            .root
            .join("endurance-synthetic-local")
            .join(format!("frame_{:04}.png", i + 1));
        let bytes = fs::read(file)?;
        let png = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)?;
        assert_eq!(png.width(), m["width"]);
        assert_eq!(png.height(), m["height"]);
        use sha2::{Digest, Sha256};
        assert_eq!(*digest, format!("{:x}", Sha256::digest(bytes)));
    }
    Ok(())
}

#[test]
fn p_cm_3_churn_and_bounded_admission() -> Result<()> {
    use ba_farm::{
        channels::{ChannelLimiter, WATCH_ROSTERS},
        watch::{self, WatchError},
    };
    let slots = ChannelLimiter::default();
    let held = (0..WATCH_ROSTERS)
        .map(|_| slots.roster())
        .collect::<Result<Vec<_>>>()?;
    assert!(held.len() >= 30);
    let full = slots.roster().unwrap_err();
    assert_eq!(
        watch::error_header(&full).unwrap()["error"]["code"],
        "WATCH_BUSY"
    );
    let denied = WatchError::denied("no grant").into();
    assert_eq!(
        watch::error_header(&denied).unwrap()["error"]["code"],
        "PEER_DENIED"
    );
    drop(held);
    let reopened = (0..WATCH_ROSTERS)
        .map(|_| slots.roster())
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(reopened.len(), WATCH_ROSTERS);
    let churn = check(quick()?, "F5")?;
    assert!(churn["clients"].as_u64().is_some_and(|n| n >= 30));
    assert!(churn["generations"].as_u64() > churn["clients"].as_u64());
    for key in ["fd_delta", "sequence_gaps", "stream_errors"] {
        assert_eq!(churn[key], 0);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn p_cm_4_interrupted_cache_exchange_keeps_last_good_generation() -> Result<()> {
    use ba_daemon::farm::{restore_probe_cache, save_probe};
    const BUCKET: &str = "cycles-metal-cache";
    let state = tempfile::tempdir()?;
    let src = state.path().join("factory");
    let bin = |name: &str, kind: &str| format!("kernels/device/{name}/PSO_{kind}/kernel.bin");
    let names = [
        bin("integrator_shade_shadow", "GENERIC"),
        bin("integrator_shade_surface", "GENERIC"),
        bin("integrator_shade_surface", "SPECIALIZED_SHADE"),
    ];
    let data = b"\xcb\xfe\xba\xbecomplete-archiveENDT\0\0\0\0";
    for name in &names {
        let f = src.join(name);
        fs::create_dir_all(f.parent().unwrap())?;
        fs::write(f, data)?;
    }
    save_probe(state.path(), &src, BUCKET, 4096, b"build");
    // A killed writer can leave a staging tree but cannot publish it.
    let orphan = state.path().join(".shader-staging/data");
    fs::create_dir_all(&orphan)?;
    fs::write(orphan.join("torn.bin"), b"truncated")?;
    fs::write(src.join(&names[0]), [])?;
    save_probe(state.path(), &src, BUCKET, 4096, b"next");
    let dest = state.path().join("restart");
    assert!(restore_probe_cache(
        state.path(),
        &dest,
        BUCKET,
        4096,
        b"build"
    ));
    for name in names {
        assert_eq!(fs::read(dest.join(name))?, data);
    }
    assert!(!dest.join("torn.bin").exists());
    Ok(())
}

#[test]
fn p_cm_5_configuration_quick_execution_and_teardown() -> Result<()> {
    let exe = binary();
    let template = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/ba-chaos/examples/local-only.toml");
    let dir = tempfile::tempdir()?;
    let validate = |path: &std::path::Path| {
        Command::new(&exe)
            .arg("--config")
            .arg(path)
            .arg("--validate")
            .output()
    };
    assert!(validate(&template)?.status.success());
    let bad = dir.path().join("bad.toml");
    fs::write(
        &bad,
        fs::read_to_string(template)?.replace("transport = \"local\"", "transport = \"ssh\""),
    )?;
    assert!(!validate(&bad)?.status.success());
    let proof = check(quick()?, "F11")?;
    assert_eq!(proof["home_stopped"], true);
    assert_eq!(proof["workers_released"], 1);
    Ok(())
}
