//! Binary, toolchain, and capability discovery for the black-box Tear suite.
//!
//! Reads `BA_TEAR_BIN_DIR` (required) and optional external-tool overrides once,
//! caching the result so child processes can safely run with a scrubbed
//! environment while never mutating the parent process environment in
//! multi-threaded `cargo test` binaries.

use anyhow::{Context, Result, bail};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Pinned fallback Blood compiler directory name when no explicit `BLOOD` is set.
const DEFAULT_BLOOD_VERSION: &str = "0.0.30";

/// Resolved external executables and runtime companion directories.
#[derive(Clone, Debug)]
pub struct Bins {
    /// Directory containing `ba` and `ba-daemon` under test.
    pub bin_dir: PathBuf,
    /// `ba` executable under test.
    pub ba: PathBuf,
    /// `ba-daemon` executable under test.
    pub daemon: PathBuf,
    /// Optional separate directory with a `ba` compiled to honor
    /// `BAKU_FARM_MOCK_HTTP` (defaults to `bin_dir` if it already supports it).
    pub cloud_bin_dir: Option<PathBuf>,
    /// Optional `ba-cycles-worker` executable.
    pub cycles_worker: Option<PathBuf>,
    /// Optional real `p2p-relay` executable for relay/backpressure tests.
    pub p2p_relay: Option<PathBuf>,
    /// Optional OCIO `config.ocio` alongside `ba-cycles-worker`.
    pub ocio_config: Option<PathBuf>,
    /// Optional directory containing `libba_media.{so,dylib}` / `ba_media.dll`.
    pub edit_lib_dir: Option<PathBuf>,
    /// Optional `blood` compiler executable.
    pub blood: Option<PathBuf>,
    /// Optional `bindings/blood` SDK directory.
    pub blood_sdk: Option<PathBuf>,
    /// Original `HOME` captured before any sandbox isolation.
    pub host_home: Option<PathBuf>,
    /// Original `PATH` captured before any sandbox isolation.
    pub host_path: String,
    /// Base directory for sandbox roots (preferring NVMe `BA_TEAR_TMPDIR` / `TMPDIR`).
    pub tmp_base: PathBuf,
}

static CACHED_BINS: OnceLock<std::result::Result<Bins, String>> = OnceLock::new();

fn exe_name(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

fn non_empty_env(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn first_env(keys: &[&str]) -> Option<PathBuf> {
    keys.iter().find_map(|k| non_empty_env(k))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_in_path(name: &str, path_var: &str) -> Option<PathBuf> {
    let exe = exe_name(name);
    for dir in std::env::split_paths(path_var) {
        let cand = dir.join(&exe);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn edit_lib_filename() -> &'static str {
    if cfg!(target_os = "macos") {
        "libba_media.dylib"
    } else if cfg!(windows) {
        "ba_media.dll"
    } else {
        "libba_media.so"
    }
}

fn discover_bins() -> Result<Bins> {
    let raw_bin_dir = non_empty_env("BA_TEAR_BIN_DIR").context(
        "BA_TEAR_BIN_DIR is not set; point it at a directory containing `ba` and `ba-daemon` \
         (or run via tear/run-blackbox.sh --bin-dir <DIR>)",
    )?;
    let bin_dir = fs::canonicalize(&raw_bin_dir)
        .with_context(|| format!("BA_TEAR_BIN_DIR does not exist: {}", raw_bin_dir.display()))?;
    let ba = bin_dir.join(exe_name("ba"));
    let daemon = bin_dir.join(exe_name("ba-daemon"));
    if !is_executable_file(&ba) {
        bail!("missing executable `ba` in BA_TEAR_BIN_DIR={}", bin_dir.display());
    }
    if !is_executable_file(&daemon) {
        bail!(
            "missing executable `ba-daemon` in BA_TEAR_BIN_DIR={}",
            bin_dir.display()
        );
    }

    let prefix = bin_dir.parent();
    let host_home = non_empty_env("HOME");
    let host_path = std::env::var("PATH").unwrap_or_default();

    let cycles_worker = first_env(&["BA_TEAR_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CORE_CYCLES_WORKER"])
        .or_else(|| {
            prefix
                .map(|p| p.join("lib/cycles").join(exe_name("ba-cycles-worker")))
                .filter(|p| is_executable_file(p))
        })
        .map(|p| fs::canonicalize(&p).unwrap_or(p));
    if let Some(ref cw) = cycles_worker
        && !is_executable_file(cw)
    {
        bail!("configured Cycles worker is not executable: {}", cw.display());
    }

    let p2p_relay = first_env(&["BA_TEAR_P2P_RELAY", "BAKU_P2P_RELAY_BIN"])
        .or_else(|| find_in_path("p2p-relay", &host_path))
        .map(|p| fs::canonicalize(&p).unwrap_or(p));
    if let Some(ref pr) = p2p_relay
        && !is_executable_file(pr)
    {
        bail!("configured p2p-relay is not executable: {}", pr.display());
    }

    let ocio_config = first_env(&["BA_TEAR_OCIO", "OCIO"])
        .filter(|p| p.is_file())
        .or_else(|| {
            cycles_worker
                .as_ref()
                .and_then(|cw| cw.parent())
                .map(|d| d.join("colormanagement/config.ocio"))
                .filter(|p| p.is_file())
        });

    let edit_lib_dir = first_env(&["BA_TEAR_EDIT_LIB_DIR", "BAKU_EDIT_LIB_DIR"])
        .or_else(|| {
            prefix
                .map(|p| p.join("lib/edit"))
                .filter(|d| d.join(edit_lib_filename()).is_file())
        })
        .map(|d| fs::canonicalize(&d).unwrap_or(d))
        .filter(|d| d.join(edit_lib_filename()).is_file());

    let blood = first_env(&["BA_TEAR_BLOOD_BIN", "BLOOD", "BA_BLOOD_BIN"])
        .or_else(|| {
            host_home
                .as_ref()
                .map(|h| {
                    h.join(".local/share")
                        .join(format!("blood-{DEFAULT_BLOOD_VERSION}"))
                        .join(exe_name("blood"))
                })
                .filter(|p| is_executable_file(p))
        })
        .or_else(|| find_in_path("blood", &host_path))
        .map(|p| fs::canonicalize(&p).unwrap_or(p));
    if let Some(ref b) = blood
        && !is_executable_file(b)
    {
        bail!("configured Blood compiler is not executable: {}", b.display());
    }

    let repo_sdk = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|r| r.join("bindings/blood"))
        .filter(|p| p.join("baku.blood").is_file());
    let blood_sdk = first_env(&["BA_TEAR_BLOOD_SDK", "BAKU_BLOOD_SDK"])
        .filter(|p| p.join("baku.blood").is_file())
        .or_else(|| {
            prefix
                .map(|p| p.join("bindings/blood"))
                .filter(|p| p.join("baku.blood").is_file())
        })
        .or(repo_sdk)
        .map(|p| fs::canonicalize(&p).unwrap_or(p));

    let cloud_bin_dir = if let Some(raw) = non_empty_env("BA_TEAR_CLOUD_BIN_DIR") {
        let canon = fs::canonicalize(&raw).with_context(|| {
            format!("BA_TEAR_CLOUD_BIN_DIR does not exist: {}", raw.display())
        })?;
        if !dir_supports_cloud_mock(&canon) {
            bail!(
                "BA_TEAR_CLOUD_BIN_DIR={} does not contain a `ba` supporting BAKU_FARM_MOCK_HTTP",
                canon.display()
            );
        }
        Some(canon)
    } else if dir_supports_cloud_mock(&bin_dir) {
        Some(bin_dir.clone())
    } else {
        None
    };

    let tmp_base = first_env(&["BA_TEAR_TMPDIR", "TMPDIR"]).unwrap_or_else(std::env::temp_dir);
    fs::create_dir_all(&tmp_base)
        .with_context(|| format!("create tmp base {}", tmp_base.display()))?;
    let tmp_base = fs::canonicalize(&tmp_base).unwrap_or(tmp_base);

    Ok(Bins {
        bin_dir,
        ba,
        daemon,
        cloud_bin_dir,
        cycles_worker,
        p2p_relay,
        ocio_config,
        edit_lib_dir,
        blood,
        blood_sdk,
        host_home,
        host_path,
        tmp_base,
    })
}

impl Bins {
    /// Locate and cache the binaries under test.
    pub fn locate() -> Result<&'static Bins> {
        let cached = CACHED_BINS.get_or_init(|| discover_bins().map_err(|e| format!("{e:#}")));
        match cached {
            Ok(b) => Ok(b),
            Err(msg) => bail!("{msg}"),
        }
    }

    /// Return a copy targeting an alternate `bin_dir` (e.g. a [`crate::FaultBinDir`]
    /// or `cloud_bin_dir`) while preserving companion tools.
    #[must_use]
    pub fn with_bin_dir(&self, dir: &Path) -> Self {
        let mut copy = self.clone();
        copy.bin_dir = dir.to_path_buf();
        copy.ba = dir.join(exe_name("ba"));
        let d = dir.join(exe_name("ba-daemon"));
        if is_executable_file(&d) {
            copy.daemon = d;
        }
        copy
    }

    /// Return a copy pointing at the cloud-mock-capable `ba` binary, if available.
    pub fn for_cloud_mock(&self) -> Result<Self> {
        let Some(ref dir) = self.cloud_bin_dir else {
            bail!(
                "cloud mock HTTP tests require a `ba` binary supporting BAKU_FARM_MOCK_HTTP \
                 (pass --cloud-bin-dir or set BA_TEAR_CLOUD_BIN_DIR)"
            );
        };
        Ok(self.with_bin_dir(dir))
    }

    /// `true` when the primary `bin_dir` (or `cloud_bin_dir`) supports `BAKU_FARM_MOCK_HTTP`.
    #[must_use]
    pub fn has_cloud_mock(&self) -> bool {
        self.cloud_bin_dir.is_some()
    }

    /// Return the discovered `p2p-relay` executable, or panic with a clear message
    /// unless `BA_TEAR_ALLOW_MISSING_OPTIONAL=1`. When `BA_TEAR_REQUIRE_P2P_RELAY=1`
    /// is set, always panic when missing (even if `BA_TEAR_ALLOW_MISSING_OPTIONAL=1`).
    pub fn require_p2p_relay(&self, test_id: &str) -> Option<PathBuf> {
        if let Some(ref p) = self.p2p_relay {
            return Some(p.clone());
        }
        if std::env::var("BA_TEAR_REQUIRE_P2P_RELAY").as_deref() == Ok("1") {
            panic!(
                "{test_id}: p2p-relay not found; set BA_TEAR_P2P_RELAY or pass --p2p-relay-bin                  (BA_TEAR_REQUIRE_P2P_RELAY=1 is set)"
            );
        }
        if std::env::var("BA_TEAR_ALLOW_MISSING_OPTIONAL").as_deref() == Ok("1") {
            eprintln!("[skip] {test_id}: no p2p-relay configured");
            return None;
        }
        panic!(
            "{test_id}: p2p-relay not found; set BA_TEAR_P2P_RELAY or pass --p2p-relay-bin              (or set BA_TEAR_ALLOW_MISSING_OPTIONAL=1 to skip optional relay tests)"
        );
    }
}

fn file_contains_bytes(path: &Path, needle: &[u8]) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = vec![0u8; 1 << 20];
    let mut carry = 0usize;
    loop {
        let Ok(n) = file.read(&mut buf[carry..]) else {
            return false;
        };
        if n == 0 {
            return false;
        }
        let end = carry + n;
        if buf[..end].windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        carry = end.min(needle.len().saturating_sub(1));
        buf.copy_within(end - carry..end, 0);
    }
}

/// Check whether `dir/ba` (or its linked `../lib/libba_ffi.{so,dylib}` for dynamic
/// Blood host builds) includes the `BAKU_FARM_MOCK_HTTP` loopback override.
/// Refusing before running guarantees a production binary is never handed even a
/// dummy credential.
#[must_use]
pub fn dir_supports_cloud_mock(dir: &Path) -> bool {
    let marker = b"BAKU_FARM_MOCK_HTTP";
    let ba_path = dir.join(exe_name("ba"));
    if !is_executable_file(&ba_path) {
        return false;
    }
    if file_contains_bytes(&ba_path, marker) {
        return true;
    }
    dir.parent().is_some_and(|prefix| {
        ["libba_ffi.so", "libba_ffi.dylib", "ba_ffi.dll"]
            .iter()
            .any(|name| {
                file_contains_bytes(&ba_path, name.as_bytes())
                    && file_contains_bytes(&prefix.join("lib").join(name), marker)
            })
    })
}

/// Convenience wrapper around [`dir_supports_cloud_mock`] for `bins.bin_dir`.
#[must_use]
pub fn binary_supports_cloud_mock(bins: &Bins) -> bool {
    dir_supports_cloud_mock(&bins.bin_dir)
}

/// `true` when `BA_TEAR_GPU=1`.
#[must_use]
pub fn gpu_enabled() -> bool {
    std::env::var("BA_TEAR_GPU").as_deref() == Ok("1")
}

/// `true` when `BA_TEAR_CLOUD_MOCK=1`.
#[must_use]
pub fn cloud_mock_enabled() -> bool {
    std::env::var("BA_TEAR_CLOUD_MOCK").as_deref() == Ok("1")
}

/// `true` when `BA_TEAR_KEEP_TMP=1` (keep sandbox dirs on drop for debugging).
#[must_use]
pub fn keep_tmp() -> bool {
    std::env::var("BA_TEAR_KEEP_TMP").as_deref() == Ok("1")
}

/// Scale a property's default run count via `BA_TEAR_PBT_SCALE` (integer >= 1,
/// or float > 0.0, clamped to >= 1).
#[must_use]
pub fn pbt_runs(default_runs: usize) -> usize {
    let base = default_runs.max(1);
    if let Ok(raw) = std::env::var("BA_TEAR_PBT_SCALE")
        && let Ok(scale) = raw.trim().parse::<f64>()
        && scale.is_finite()
        && scale > 0.0
    {
        return ((base as f64) * scale).round().max(1.0) as usize;
    }
    base
}

/// Assert that GPU mode is enabled (`BA_TEAR_GPU=1`).
pub fn require_gpu(test_id: &str) {
    assert!(
        gpu_enabled(),
        "{test_id}: requires BA_TEAR_GPU=1 (run via tear/run-blackbox.sh --gpu)"
    );
}

/// Return the discovered Cycles worker path, or panic with a clear message unless
/// `BA_TEAR_ALLOW_MISSING_OPTIONAL=1` (in which case `None` is returned).
pub fn require_cycles(test_id: &str) -> Option<PathBuf> {
    let bins = Bins::locate().expect("locate BA_TEAR_BIN_DIR");
    if let Some(ref p) = bins.cycles_worker {
        return Some(p.clone());
    }
    if std::env::var("BA_TEAR_ALLOW_MISSING_OPTIONAL").as_deref() == Ok("1") {
        eprintln!("[skip] {test_id}: no ba-cycles-worker configured");
        return None;
    }
    panic!(
        "{test_id}: ba-cycles-worker not found; set BA_CYCLES_WORKER or stage ../lib/cycles/ \
         (or set BA_TEAR_ALLOW_MISSING_OPTIONAL=1 to skip optional companion tests)"
    );
}

/// Return the discovered `libba_media` directory, or panic unless
/// `BA_TEAR_ALLOW_MISSING_OPTIONAL=1`.
pub fn require_edit_lib(test_id: &str) -> Option<PathBuf> {
    let bins = Bins::locate().expect("locate BA_TEAR_BIN_DIR");
    if let Some(ref p) = bins.edit_lib_dir {
        return Some(p.clone());
    }
    if std::env::var("BA_TEAR_ALLOW_MISSING_OPTIONAL").as_deref() == Ok("1") {
        eprintln!("[skip] {test_id}: no libba_media edit bundle configured");
        return None;
    }
    panic!(
        "{test_id}: libba_media not found; set BAKU_EDIT_LIB_DIR or stage ../lib/edit/ \
         (or set BA_TEAR_ALLOW_MISSING_OPTIONAL=1 to skip optional companion tests)"
    );
}

/// Return the discovered Blood compiler path, or panic if missing.
pub fn require_blood(test_id: &str) -> PathBuf {
    let bins = Bins::locate().expect("locate BA_TEAR_BIN_DIR");
    bins.blood.clone().unwrap_or_else(|| {
        panic!(
            "{test_id}: blood compiler not found; set BLOOD or BA_TEAR_BLOOD_BIN to blood {DEFAULT_BLOOD_VERSION}"
        )
    })
}

/// Return cloud-mock-capable `Bins`, panicking if unavailable.
pub fn require_cloud_mock(test_id: &str) -> Bins {
    let bins = Bins::locate().expect("locate BA_TEAR_BIN_DIR");
    bins.for_cloud_mock()
        .unwrap_or_else(|e| panic!("{test_id}: {e:#}"))
}

/// Capture `Bins` first, then strip ambient `BAKU_*` / `BA_*` (except `BA_TEAR_*`)
/// and cloud-provider credential variables from the single-threaded MBT host.
///
/// # Safety
/// Must be called once at the top of `main` before spawning any threads.
pub unsafe fn sanitize_host_env() {
    let _ = Bins::locate();
    let doomed: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| is_scrubbed_env_key(k) && !k.starts_with("BA_TEAR_"))
        .collect();
    for k in doomed {
        // SAFETY: caller guarantees the process is single-threaded.
        unsafe { std::env::remove_var(&k) };
    }
}

/// `true` for environment variable names that must never leak from the host into
/// a sandboxed `ba` or `ba-daemon` process.
#[must_use]
pub fn is_scrubbed_env_key(k: &str) -> bool {
    k.starts_with("BAKU_")
        || k.starts_with("BA_")
        || k == "BLOOD"
        || k.starts_with("BLOOD_")
        || k == "OCIO"
        || k.starts_with("RUNPOD_")
        || k.starts_with("SHADEFORM_")
        || k.starts_with("HF_")
        || k.starts_with("HUGGINGFACE_")
        || k.starts_with("AWS_")
        || k == "HTTP_PROXY"
        || k == "HTTPS_PROXY"
        || k == "ALL_PROXY"
        || k == "http_proxy"
        || k == "https_proxy"
        || k == "all_proxy"
        || k == "DBUS_SESSION_BUS_ADDRESS"
        || k == "DISPLAY"
        || k == "WAYLAND_DISPLAY"
}
