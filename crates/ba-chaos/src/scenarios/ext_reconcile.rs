//! G7 (`portable_ext_p2p_chaos`) and G8 (`reconcile_null_id_wedge_chaos`):
//! - G7: cross-ABI / source-bundle extension source layout plus out-of-process
//!   `ba farm ext add|list|rm` configuration round-trip. Multi-cluster P2P
//!   extension delivery over the pure-Blood farm is exercised by G12
//!   (`url_ext_and_multi_cluster_p2p`).
//! - G8: stale `id: null` / `observed_live: false` / `retiring: true` aborted-
//!   spawn reservation recovery via `ba farm reconcile --provider <name>`,
//!   verifying the orphaned `.use` lock is removed, the provider is unwedged,
//!   a subsequent cloud render succeeds cleanly, and zero pods leak.

use crate::{Harness, Workload, config::Provider, process, scenarios::cloud::Cloud};
use anyhow::{Context, Result, ensure};
use ba_supervisor::{
    durable::now_secs,
    farm::cloud::{Limits, Request, Store},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const EXT_ID: &str = "baku.chaos_portable";
const EXT_LIB: &str = "chaos_portable";
const EXPECTED_PING: i32 = 137;

#[cfg(test)]
fn render_patterned_png(ping: u8, frame: i32) -> Vec<u8> {
    use std::io::Cursor;
    let mut img = image::RgbaImage::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ping.wrapping_add((x * 3) as u8);
        let g = ((frame * 29) as u8).wrapping_add((y * 5) as u8);
        let b = if (x + y) % 2 == 0 { 220 } else { 40 };
        *px = image::Rgba([r, g, b, 255]);
    }
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode png");
    out
}

/// Verify a rendered PNG buffer is non-blank (positive mean luminance and
/// non-zero luminance spread).
#[cfg(test)]
pub(crate) fn assert_non_blank_png(bytes: &[u8], label: &str) -> Result<(f64, u8, u8)> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .with_context(|| format!("{label}: decode PNG"))?
        .into_rgb8();
    ensure!(
        img.width() > 0 && img.height() > 0,
        "{label}: empty PNG dimensions"
    );
    let mut sum = 0u64;
    let mut min_l = u8::MAX;
    let mut max_l = u8::MIN;
    let mut count = 0u64;
    for px in img.pixels() {
        let luma = ((u32::from(px[0]) * 299 + u32::from(px[1]) * 587 + u32::from(px[2]) * 114)
            / 1000) as u8;
        sum += u64::from(luma);
        min_l = min_l.min(luma);
        max_l = max_l.max(luma);
        count += 1;
    }
    let mean = sum as f64 / count as f64;
    ensure!(
        mean > 1.0 && max_l > min_l,
        "{label}: rendered PNG appears blank (mean={mean:.2}, min={min_l}, max={max_l})"
    );
    Ok((mean, min_l, max_l))
}

fn write_cross_abi_blood_ext(dir: &Path, asset_bytes: usize) -> Result<String> {
    fs::create_dir_all(dir.join("assets"))?;
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{EXT_ID}\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"{EXT_LIB}\"\n"
        ),
    )?;
    // Omit `entry:` to match real Blood extensions that declare only `name:` and `ffi:`.
    fs::write(
        dir.join("package.blood"),
        format!(
            "Package {{\n    name: \"{EXT_LIB}\"\n    version: \"1.0.0\"\n    ffi: .Some {{ value: Ffi {{\n        symbols: [\"{EXT_LIB}_ping\"]\n    }} }}\n}}\n"
        ),
    )?;
    fs::write(
        dir.join("lib.blood"),
        format!(
            "@export(\"{EXT_LIB}_ping\")\npub fn {EXT_LIB}_ping() -> i32 {{ {EXPECTED_PING} }}\n"
        ),
    )?;
    let mut blob = vec![0u8; asset_bytes];
    for (i, b) in blob.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8;
    }
    fs::write(dir.join("assets/weights.bin"), blob)?;
    // Corrupt/ABI-incompatible root-level prebuilt binary (simulates GLIBC mismatch).
    let root_lib = format!(
        "{}{EXT_LIB}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    fs::write(dir.join(&root_lib), b"INCOMPATIBLE_GLIBC_2_99_PREBUILT")?;
    // Build caches and VCS metadata must be stripped during packing.
    fs::create_dir_all(dir.join("target/release"))?;
    fs::write(dir.join("target/release/ignored.bin"), b"ignored")?;
    fs::create_dir_all(dir.join(".git/objects"))?;
    fs::write(dir.join(".git/objects/ignored"), b"ignored")?;
    Ok(root_lib)
}

/// G7 (`portable_ext_p2p_chaos`): verifies the cross-ABI/source-bundle
/// extension source layout and out-of-process `ba farm ext add|list|rm`
/// round-trip.
pub fn portable_ext_p2p(h: &Harness) -> Result<Value> {
    h.check()?;
    let tmp = tempfile::Builder::new()
        .prefix("ba-g7-")
        .tempdir_in(&h.cfg.home.workdir)
        .context("create G7 workdir")?;

    let ext_dir = tmp.path().join(EXT_LIB);
    let root_lib = write_cross_abi_blood_ext(&ext_dir, 5 * 1024 * 1024)?;
    ensure!(
        ext_dir.join("package.blood").is_file() && ext_dir.join("lib.blood").is_file(),
        "G7 source extension layout incomplete at {}",
        ext_dir.display()
    );

    // Verify out-of-process `ba farm ext add/list/rm` round-trip.
    let src_arg = ext_dir.display().to_string();
    let mut add = process::isolated(h, &h.cfg.home.ba_bin);
    add.args(["farm", "ext", "add", EXT_ID, "--source", &src_arg]);
    process::capture_diag(&mut add, h.deadline).context("ba farm ext add")?;
    let mut list = process::isolated(h, &h.cfg.home.ba_bin);
    list.args(["farm", "ext", "list"]);
    let listed = process::capture_diag(&mut list, h.deadline).context("ba farm ext list")?;
    ensure!(
        listed.contains(EXT_ID),
        "ba farm ext list missing {EXT_ID}: {listed}"
    );
    let mut rm = process::isolated(h, &h.cfg.home.ba_bin);
    rm.args(["farm", "ext", "rm", EXT_ID]);
    process::capture_diag(&mut rm, h.deadline).context("ba farm ext rm")?;
    let mut list_after = process::isolated(h, &h.cfg.home.ba_bin);
    list_after.args(["farm", "ext", "list"]);
    let listed_after =
        process::capture_diag(&mut list_after, h.deadline).context("ba farm ext list after rm")?;
    ensure!(
        !listed_after.contains(EXT_ID),
        "ba farm ext list still contains {EXT_ID} after rm: {listed_after}"
    );

    Ok(json!({
        "ext_id": EXT_ID,
        "asset_bytes": 5 * 1024 * 1024,
        "corrupt_root_library": root_lib,
        "cli_ext_roundtrip": true,
    }))
}

/// Inject a stale, unacknowledged (`id: None`, `observed_live: false`,
/// `retiring: true`) reservation for a dead session + an orphaned unheld
/// `<tag>.use` lock file into `state_dir`'s provider ledger.
pub(crate) fn inject_wedged_reservation(
    state_dir: &Path,
    provider_name: &str,
    preset: &str,
) -> Result<(String, PathBuf)> {
    let mut store = Store::open(state_dir, provider_name)
        .with_context(|| format!("open cloud ledger for {provider_name}"))?;
    let now = now_secs().max(store.ledger.updated_at);
    let invite = random_invite_hex();
    // Use 1 micro-USD/h so settling the synthetic aborted reservation stays
    // within the provider's configured funding cap while passing Ledger::validate().
    let limits = Limits {
        max_instances: 32,
        max_hourly_micro: u64::MAX / 4,
        max_total_micro: u64::MAX / 4,
        idle_shutdown_s: 60,
        max_lifetime_s: 3600,
    };
    let tag = store.ledger.reserve(
        limits,
        Request {
            session: "chaos-dead-session",
            preset,
            count: 1,
            rate_micro: 1,
            keep_warm_s: 0,
            now,
            max_usd_micro: None,
        },
        &invite,
    )?;
    let row = store
        .ledger
        .instances
        .iter_mut()
        .find(|r| r.tag == tag)
        .context("newly reserved row missing")?;
    row.id = None;
    row.observed_live = false;
    row.retiring = true;
    store.save()?;
    let use_path = store.directory().join(format!("{tag}.use"));
    fs::write(&use_path, b"")?;
    Ok((tag, use_path))
}

fn random_invite_hex() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(b"ba-chaos-g8-invite\0");
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    let digest = hasher.finalize();
    digest[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// G8 (`reconcile_null_id_wedge_chaos`): injects a dead `id: null` /
/// `observed_live: false` / `retiring: true` reservation for a missing session
/// and invite, runs `ba farm reconcile --provider <name>`, verifies the row
/// and orphaned `.use` lock are cleared, and runs a subsequent cloud render to
/// prove the provider is completely unwedged (with `F11` auditing 0 leaked pods).
pub fn reconcile_null_id_wedge(
    h: &Harness,
    w: &Workload,
    p: &Provider,
    cloud: &Cloud<'_>,
) -> Result<Value> {
    h.check()?;
    let state_dir = h.private.path().join("state");
    let (tag, use_path) = inject_wedged_reservation(&state_dir, &p.name, &p.preset)?;

    let mut rec = process::isolated(h, &h.cfg.home.ba_bin);
    rec.args(["farm", "reconcile", "--provider", &p.name]);
    let rec_out = process::capture_diag(&mut rec, h.deadline)
        .with_context(|| format!("ba farm reconcile --provider {} failed to unwedge {tag}", p.name))?;

    let mut status_cmd = process::isolated(h, &h.cfg.home.ba_bin);
    status_cmd.args(["farm", "status", "--provider", &p.name]);
    let status_raw = process::capture_diag(&mut status_cmd, h.deadline)
        .context("ba farm status after reconcile")?;
    let status: Value = serde_json::from_str(&status_raw).context("parse farm status")?;
    let still_present = status["instances"]
        .as_array()
        .is_some_and(|rows| rows.iter().any(|r| r["tag"].as_str() == Some(tag.as_str())));
    ensure!(
        !still_present,
        "wedged reservation {tag} remained after reconcile: {status_raw} (reconcile={rec_out})"
    );
    ensure!(
        !use_path.exists(),
        "orphaned lock file {} remained after reconcile",
        use_path.display()
    );

    // Prove the provider is unwedged by completing a subsequent cloud render.
    let mut short = w.clone();
    short.frames = short.frames.clamp(1, 4);
    let out = h.root.join(format!("g8-unwedged-{}", p.name));
    let args = cloud.render_flags();
    let flags: Vec<_> = args.iter().map(String::as_str).collect();
    h.render(&short, &out, &flags)?.wait()?;
    let hashes = h.audit(&short, &out)?;

    Ok(json!({
        "provider": p.name,
        "cleared_tag": tag,
        "use_lock_removed": true,
        "subsequent_frames_rendered": hashes.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_blank_png_check_accepts_patterned_and_rejects_flat() {
        let ok = render_patterned_png(EXPECTED_PING as u8, 1);
        let (mean, min_l, max_l) = assert_non_blank_png(&ok, "patterned").unwrap();
        assert!(mean > 1.0 && max_l > min_l);

        let flat_img = image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 255]));
        let mut flat = Vec::new();
        flat_img
            .write_to(&mut std::io::Cursor::new(&mut flat), image::ImageFormat::Png)
            .unwrap();
        assert!(assert_non_blank_png(&flat, "flat").is_err());
    }

    #[test]
    fn inject_wedged_reservation_produces_valid_null_id_retiring_ledger_and_use_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (tag, use_path) = inject_wedged_reservation(dir.path(), "studio", "rtx5090").unwrap();
        assert!(use_path.is_file());
        let store = Store::open(dir.path(), "studio").unwrap();
        assert_eq!(store.ledger.instances.len(), 1);
        let row = &store.ledger.instances[0];
        assert_eq!(row.tag, tag);
        assert!(row.id.is_none());
        assert!(!row.observed_live);
        assert!(row.retiring);
        assert_eq!(row.session, "chaos-dead-session");
    }

    #[test]
    fn cross_abi_blood_extension_layout_contains_source_bundle_assets() {
        let dir = tempfile::tempdir().unwrap();
        let ext_dir = dir.path().join(EXT_LIB);
        let root_lib = write_cross_abi_blood_ext(&ext_dir, 5 * 1024 * 1024).unwrap();
        assert!(ext_dir.join("extension.toml").is_file());
        assert!(ext_dir.join("package.blood").is_file());
        assert!(ext_dir.join("lib.blood").is_file());
        assert_eq!(
            fs::read(ext_dir.join("assets/weights.bin")).unwrap().len(),
            5 * 1024 * 1024
        );
        assert_eq!(
            fs::read(ext_dir.join(&root_lib)).unwrap(),
            b"INCOMPATIBLE_GLIBC_2_99_PREBUILT"
        );
        assert!(ext_dir.join("target/release/ignored.bin").is_file());
        assert!(ext_dir.join(".git/objects/ignored").is_file());
    }
}
