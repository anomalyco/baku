// Embeds the build identity: BA_BUILD_VERSION (BAKU_VERSION when set at build time, so CI can
// stamp a build without editing Cargo.toml; else the package version), BA_BUILD_COMMIT (git
// short commit, "-dirty" for uncommitted changes to tracked files, "unknown" outside git) and
// BA_BUILD_DATE (UTC build date). ba-daemon and ba-mcp include this same script.

use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Watches a git-internal file; a missing one (e.g. a packed ref) would re-run every build.
fn watch_git_path(root: &Path, name: &str) {
    if let Some(p) = git(root, &["rev-parse", "--git-path", name]) {
        let path = root.join(p);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Civil date (UTC) from days since 1970-01-01 (Howard Hinnant's days_from_civil inverse).
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The version every binary reports: `baku_version` (BAKU_VERSION) unless unset or blank, else
/// the package's own.
pub(crate) fn build_version(baku_version: Option<String>, package: &str) -> String {
    baku_version
        .map(|version| version.trim().to_string())
        .filter(|version| !version.is_empty())
        .unwrap_or_else(|| package.to_string())
}

// pub(crate): ba-daemon's build script calls it from a module.
pub(crate) fn main() {
    println!("cargo:rerun-if-env-changed=BAKU_VERSION");
    let version = build_version(
        std::env::var("BAKU_VERSION").ok(),
        &std::env::var("CARGO_PKG_VERSION").unwrap_or_default(),
    );
    println!("cargo:rustc-env=BA_BUILD_VERSION={version}");
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let root = Path::new(&manifest).join("../..");
    let commit = match git(&root, &["rev-parse", "--short=7", "HEAD"]) {
        Some(hash) if !hash.is_empty() => {
            let dirty = git(
                &root,
                &[
                    "--no-optional-locks",
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                ],
            )
            .is_some_and(|status| !status.is_empty());
            if dirty { format!("{hash}-dirty") } else { hash }
        }
        _ => "unknown".to_string(),
    };
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    println!("cargo:rustc-env=BA_BUILD_COMMIT={commit}");
    let stamp = git(&root, &["show", "-s", "--format=%ct", "HEAD"]).unwrap_or_default();
    println!("cargo:rustc-env=BA_COMMIT_TIME={stamp}");
    println!(
        "cargo:rustc-env=BA_BUILD_DATE={}",
        civil_date(secs / 86_400)
    );

    // Re-run on a new commit/checkout and on source edits (for "-dirty"); outside git only
    // the source directories are watched.
    for path in ["HEAD", "index", "packed-refs"] {
        watch_git_path(&root, path);
    }
    if let Some(head_ref) = git(&root, &["symbolic-ref", "-q", "HEAD"]) {
        watch_git_path(&root, &head_ref);
    }
    for dir in ["crates", "patches", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", root.join(dir).display());
    }
}
