//! Linux runtime presentation for render namespaces on any host layout.
//!
//! FHS hosts keep their read-only library trees. Hosts without them (NixOS,
//! Guix, immutable distributions, custom root-owned prefixes) get the
//! program's ELF64 dependency closure instead, one verified root-owned file
//! at a time: never a store root, a package directory or `/run`. The
//! bubblewrap launcher itself is discovered the same way and revalidated
//! against the probed inode before every use.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs::{File, Metadata};
use std::io::{self, Read as _};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};

use super::Device;
use super::elf::{ElfError, ElfInfo, parse_elf64};
use super::linux::{arg, path_str, require_absolute};

/// Fixed system locations of bubblewrap, in order. An existing candidate
/// that fails verification is a hard refusal, never a reason to keep looking.
const BWRAP_CANDIDATES: [&str; 4] = [
    "/usr/bin/bwrap",
    "/run/wrappers/bin/bwrap",
    "/run/current-system/sw/bin/bwrap",
    "/run/current-system/profile/bin/bwrap",
];

/// Same limit as the kernel's `MAXSYMLINKS`.
const MAX_SYMLINK_HOPS: usize = 40;
const MAX_PATH_BYTES: usize = 4096;

/// Bounds for one runtime closure walk.
const MAX_OBJECTS: usize = 256;
const MAX_EDGES: usize = 4096;
const MAX_BINDS: usize = 512;

/// Child directory for verified libraries that have no reachable path of
/// their own in the namespace. Follows the runtime root in `LD_LIBRARY_PATH`
/// when used.
pub(super) const SYSLIB: &str = "/app/syslib";

/// Host trees and files bound at the same path when present.
const USR_TREES: [&str; 7] = [
    "/usr/lib",
    "/usr/lib64",
    "/usr/share/locale",
    "/usr/share/vulkan",
    "/usr/share/fonts",
    "/usr/share/zoneinfo",
    "/usr/share/glvnd",
];
const ETC_FILES: [&str; 4] = [
    "/etc/ld.so.cache",
    "/etc/localtime",
    "/etc/fonts",
    "/etc/mime.types",
];

/// Library roots an FHS loader reaches through the runtime mounts.
const FHS_LIB_ROOTS: [&str; 4] = ["/lib", "/lib64", "/usr/lib", "/usr/lib64"];

#[cfg(target_arch = "x86_64")]
const MULTIARCH: &str = "x86_64-linux-gnu";
#[cfg(target_arch = "aarch64")]
const MULTIARCH: &str = "aarch64-linux-gnu";

/// Namespace paths no closure file may be bound at or below.
const RESERVED: [&str; 13] = [
    "/proc", "/dev", "/jobs", "/tmp", "/in", "/out", "/home", "/root", "/sys", "/run", "/var/run",
    "/app/bin", "/app/lib",
];

/// Namespace trees that only exist inside the sandbox; a search path there
/// never finds a host file.
const SANDBOX_ONLY: [&str; 6] = ["/proc", "/dev", "/jobs", "/tmp", "/in", "/out"];

/// Real loader behind NixOS `programs.nix-ld` when `NIX_LD` is not set.
const NIX_LD_LOADER: &str = "/run/current-system/sw/share/nix-ld/lib/ld.so";

/// NixOS driver tree. Only verified files from it are bound, never the tree.
const OPENGL_DRIVER: &str = "/run/opengl-driver";
const VULKAN_ICDS: &str = "/etc/vulkan/icd.d";
const NVIDIA_ICDS: [&str; 2] = ["nvidia_icd.json", "nvidia_icd.x86_64.json"];
const RADEON_ICDS: [&str; 3] = [
    "radeon_icd.json",
    "radeon_icd.x86_64.json",
    "radeon_icd.aarch64.json",
];
const AMDGPU_IDS: &str = "/usr/share/libdrm/amdgpu.ids";
const ROCM_LIB: &str = "/opt/rocm/lib";
const NVIDIA_LIBS: [&str; 3] = [
    "libcuda.so.1",
    "libnvidia-ptxjitcompiler.so.1",
    "libnvoptix.so.1",
];
/// Driver-versioned NVIDIA runtime libraries loaded via `dlopen` outside
/// `DT_NEEDED` (for example `libnvidia-rtcore.so.580.196.07`).
const NVIDIA_VERSIONED_PREFIXES: [&str; 4] = [
    "libnvidia-rtcore.so.",
    "libnvidia-gpucomp.so.",
    "libnvidia-glvkspirv.so.",
    "libnvidia-ptxjitcompiler.so.",
];
const MAX_NVIDIA_DIR_ENTRIES: usize = 4096;
const NVOPTIX_MODELS: &str = "/usr/share/nvidia/nvoptix.bin";
const MAX_ICD_BYTES: u64 = 64 << 10;

/// What the containment probe established about this host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ProbeOutcome {
    /// The verified launcher that passed the probe.
    Bubblewrap(VerifiedLauncher),
    /// The kernel refused bubblewrap's namespaces. Only a disposable
    /// container may then run renders under its own boundary.
    NamespaceDenied,
}

/// Cached containment probe result. A cached launcher is revalidated against
/// its inode on every check, so an upgraded or replaced `bwrap` triggers a
/// fresh probe. A failed probe stays failed.
pub(super) struct ProbeCache(Mutex<Option<Result<ProbeOutcome, String>>>);

impl ProbeCache {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(super) fn get(
        &self,
        check: impl Fn(&VerifiedLauncher) -> Result<()>,
        run_probe: impl FnOnce() -> Result<ProbeOutcome>,
    ) -> Result<ProbeOutcome> {
        let mut guard = self.0.lock().unwrap_or_else(|poison| poison.into_inner());
        match guard.as_ref() {
            Some(Ok(ProbeOutcome::Bubblewrap(launcher))) if check(launcher).is_err() => {}
            Some(Ok(outcome)) => return Ok(outcome.clone()),
            Some(Err(message)) => bail!("{message}"),
            None => {}
        }
        let fresh = run_probe().map_err(|error| format!("{error:#}"));
        *guard = Some(fresh.clone());
        fresh.map_err(|message| anyhow::anyhow!("{message}"))
    }
}

/// The installed daemon, resolved to the file that will be bound. Package
/// managers commonly install a link; the target must still be `ba-daemon`.
pub(super) fn check_program(exe: &Path) -> Result<PathBuf> {
    require_absolute(exe, "render executable")?;
    if exe.file_name() != Some(OsStr::new("ba-daemon")) {
        bail!("render executable must be the installed ba-daemon");
    }
    let canonical = std::fs::canonicalize(exe)
        .with_context(|| format!("render executable {}", exe.display()))?;
    if canonical.file_name() != Some(OsStr::new("ba-daemon")) {
        bail!(
            "render executable must be the installed ba-daemon, not {}",
            canonical.display()
        );
    }
    let meta = std::fs::symlink_metadata(&canonical)
        .with_context(|| format!("render executable {}", canonical.display()))?;
    if !meta.file_type().is_file() {
        bail!("render executable is not a regular file");
    }
    if meta.mode() & 0o111 == 0 {
        bail!("render executable is not executable");
    }
    if meta.len() == 0 {
        bail!("render executable is empty");
    }
    Ok(canonical)
}

pub(super) fn check_lib(lib: &Path) -> Result<PathBuf> {
    require_absolute(lib, "runtime root")?;
    let canonical =
        std::fs::canonicalize(lib).with_context(|| format!("runtime root {}", lib.display()))?;
    let meta = std::fs::symlink_metadata(&canonical)
        .with_context(|| format!("runtime root {}", canonical.display()))?;
    if !meta.is_dir() {
        bail!("runtime root is not a directory");
    }
    app_file(&canonical, Path::new("libbaku.so")).context("runtime root has no libbaku.so")?;
    if !canonical.join("5.3").is_dir() {
        bail!("runtime root has no 5.3 resources");
    }
    Ok(canonical)
}

/// A regular file inside the canonical runtime root whose links stay inside.
pub(super) fn app_file(root: &Path, relative: &Path) -> Result<PathBuf> {
    let path = root.join(relative);
    let canonical =
        std::fs::canonicalize(&path).with_context(|| format!("resolving {}", path.display()))?;
    if !canonical.starts_with(root) {
        bail!(
            "{} escapes the runtime root {}",
            path.display(),
            root.display()
        );
    }
    if !std::fs::metadata(&canonical)?.is_file() {
        bail!("{} is not a regular file", canonical.display());
    }
    Ok(canonical)
}

// ---------------------------------------------------------------------------
// Verified root-owned paths.

/// Who must own every directory, link and file on a verified path.
#[derive(Clone, Debug)]
struct Trust {
    uid: u32,
    /// Directory whose ancestors are not inspected: `/` in production, a
    /// private directory in unit tests.
    anchor: PathBuf,
}

impl Trust {
    fn root() -> Self {
        Self {
            uid: 0,
            anchor: PathBuf::from("/"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want {
    Executable,
    File,
    Dir,
}

/// A verified path: its canonical location and the inode it named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VerifiedFile {
    pub(super) path: PathBuf,
    dev: u64,
    ino: u64,
}

/// The bubblewrap launcher the containment probe ran, retaining both its
/// discovery path (so profile symlink switches are detected) and its verified
/// canonical inode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VerifiedLauncher {
    pub discovered: PathBuf,
    pub path: PathBuf,
    pub dev: u64,
    pub ino: u64,
}

/// A path resolved one component at a time.
struct Walk {
    path: PathBuf,
    meta: Metadata,
    /// Every symbolic link followed, in order.
    links: Vec<PathBuf>,
}

/// A directory only `uid` can change entries in. Sticky group-writable store
/// roots (`/nix/store` 1775 root:nixbld, `/gnu/store` 1775 root:guixbuild)
/// qualify; world-writable ones such as `/tmp` never do.
fn dir_trusted(meta: &Metadata, uid: u32) -> bool {
    let mode = meta.mode();
    meta.is_dir()
        && meta.uid() == uid
        && (mode & 0o022 == 0 || (mode & 0o002 == 0 && mode & 0o1000 != 0))
}

fn push_components(pending: &mut VecDeque<OsString>, path: &Path) {
    for component in path.components().rev() {
        match component {
            Component::Normal(name) => pending.push_front(name.to_os_string()),
            Component::ParentDir => pending.push_front(OsString::from("..")),
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
}

/// Starts (or restarts, for an absolute link target) a walk at the trust
/// anchor when the path is inside it, otherwise at `/`.
fn walk_start(
    target: &Path,
    anchor: &Path,
    trust: Option<&Trust>,
    current: &mut PathBuf,
    pending: &mut VecDeque<OsString>,
) -> Result<Metadata> {
    let (start, rest) = match target.strip_prefix(anchor) {
        Ok(rest) => (anchor, rest),
        Err(_) => (Path::new("/"), target.strip_prefix("/").unwrap_or(target)),
    };
    push_components(pending, rest);
    *current = start.to_path_buf();
    let meta = std::fs::symlink_metadata(start)
        .with_context(|| format!("inspecting {}", start.display()))?;
    if let Some(trust) = trust
        && !dir_trusted(&meta, trust.uid)
    {
        bail!(
            "{} is not a directory owned by uid {} and closed to others",
            start.display(),
            trust.uid
        );
    }
    Ok(meta)
}

/// Resolves `path` component by component without trusting `canonicalize`.
/// With `trust`, every directory passed through and every link followed
/// must belong to `trust.uid` and only it may modify those directories.
fn walk_path(path: &Path, trust: Option<&Trust>) -> Result<Walk> {
    if !path.is_absolute() {
        bail!("path must be absolute: {}", path.display());
    }
    if path.as_os_str().len() > MAX_PATH_BYTES {
        bail!("path is too long: {}", path.display());
    }
    let anchor = trust.map_or(Path::new("/"), |trust| trust.anchor.as_path());
    let mut pending = VecDeque::new();
    let mut current = PathBuf::new();
    let mut meta = walk_start(path, anchor, trust, &mut current, &mut pending)?;
    let mut links = Vec::new();
    let mut hops = 0usize;
    while let Some(name) = pending.pop_front() {
        if name == ".." {
            if current == anchor && anchor != Path::new("/") {
                bail!("{} leaves the trusted tree", path.display());
            }
            current.pop();
            meta = std::fs::symlink_metadata(&current)
                .with_context(|| format!("inspecting {}", current.display()))?;
            continue;
        }
        let next = current.join(&name);
        let next_meta = std::fs::symlink_metadata(&next)
            .with_context(|| format!("inspecting {}", next.display()))?;
        if next_meta.file_type().is_symlink() {
            hops += 1;
            if hops > MAX_SYMLINK_HOPS {
                bail!("too many symbolic links resolving {}", path.display());
            }
            // A link's own mode is always 0777 on Linux; its directory was
            // already verified, so only its owner matters.
            if let Some(trust) = trust
                && next_meta.uid() != trust.uid
            {
                bail!(
                    "symbolic link {} is not owned by uid {}",
                    next.display(),
                    trust.uid
                );
            }
            let target = std::fs::read_link(&next)
                .with_context(|| format!("reading link {}", next.display()))?;
            if target.as_os_str().len() > MAX_PATH_BYTES {
                bail!("link target is too long: {}", next.display());
            }
            links.push(next);
            if target.is_absolute() {
                meta = walk_start(&target, anchor, trust, &mut current, &mut pending)?;
            } else {
                push_components(&mut pending, &target);
            }
            continue;
        }
        if !pending.is_empty() {
            if !next_meta.is_dir() {
                bail!("{} is not a directory", next.display());
            }
            if let Some(trust) = trust
                && !dir_trusted(&next_meta, trust.uid)
            {
                bail!(
                    "directory {} is not owned by uid {} or is writable by others",
                    next.display(),
                    trust.uid
                );
            }
        }
        current = next;
        meta = next_meta;
    }
    Ok(Walk {
        path: current,
        meta,
        links,
    })
}

/// Verifies the whole chain to `path` and the final object, which must belong
/// to `trust.uid` and not be writable by group or other.
fn verify_walk(path: &Path, trust: &Trust, want: Want) -> Result<Walk> {
    let walk =
        walk_path(path, Some(trust)).with_context(|| format!("verifying {}", path.display()))?;
    let meta = &walk.meta;
    let shown = walk.path.display();
    if meta.uid() != trust.uid {
        bail!("{shown} is not owned by uid {}", trust.uid);
    }
    if meta.mode() & 0o022 != 0 {
        bail!("{shown} is writable by group or other");
    }
    match want {
        Want::Dir if !meta.is_dir() => bail!("{shown} is not a directory"),
        Want::File | Want::Executable if !meta.is_file() => {
            bail!("{shown} is not a regular file")
        }
        Want::Executable if meta.mode() & 0o111 == 0 => bail!("{shown} is not executable"),
        _ => {}
    }
    Ok(walk)
}

fn verify(path: &Path, trust: &Trust, want: Want) -> Result<VerifiedFile> {
    let walk = verify_walk(path, trust, want)?;
    Ok(VerifiedFile {
        dev: walk.meta.dev(),
        ino: walk.meta.ino(),
        path: walk.path,
    })
}

pub(super) fn discover_bwrap() -> Result<VerifiedLauncher> {
    let candidates: Vec<PathBuf> = BWRAP_CANDIDATES.iter().map(PathBuf::from).collect();
    discover_bwrap_in(
        &candidates,
        std::env::var_os("PATH").as_deref(),
        &Trust::root(),
    )
}

/// The first fixed candidate that exists must verify. Only when none exists
/// is `PATH` scanned, and there only verified directories are considered.
fn discover_bwrap_in(
    candidates: &[PathBuf],
    search: Option<&OsStr>,
    trust: &Trust,
) -> Result<VerifiedLauncher> {
    for candidate in candidates {
        match std::fs::symlink_metadata(candidate) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            _ => {
                let file = verify(candidate, trust, Want::Executable).with_context(|| {
                    format!(
                        "bubblewrap at {} is not a verified root-owned executable",
                        candidate.display()
                    )
                })?;
                return Ok(VerifiedLauncher {
                    discovered: candidate.clone(),
                    path: file.path,
                    dev: file.dev,
                    ino: file.ino,
                });
            }
        }
    }
    for directory in search.map(std::env::split_paths).into_iter().flatten() {
        if directory.as_os_str().is_empty() || !directory.is_absolute() {
            continue;
        }
        if verify(&directory, trust, Want::Dir).is_err() {
            continue;
        }
        let candidate = directory.join("bwrap");
        if let Ok(file) = verify(&candidate, trust, Want::Executable) {
            return Ok(VerifiedLauncher {
                discovered: candidate,
                path: file.path,
                dev: file.dev,
                ino: file.ino,
            });
        }
    }
    bail!("bubblewrap is not installed as a verified root-owned executable")
}

/// Refuses a launcher that changed or switched generations since the probe ran.
pub(super) fn revalidate(launcher: &VerifiedLauncher) -> Result<()> {
    revalidate_with(launcher, &Trust::root())
}

fn revalidate_with(launcher: &VerifiedLauncher, trust: &Trust) -> Result<()> {
    let now = verify(&launcher.discovered, trust, Want::Executable)?;
    if (now.path.as_path(), now.dev, now.ino)
        != (launcher.path.as_path(), launcher.dev, launcher.ino)
    {
        bail!(
            "bubblewrap at {} was replaced after the containment probe",
            launcher.discovered.display()
        );
    }
    Ok(())
}

/// The containment probe's shell, verified like every runtime file.
pub(super) fn verify_shell() -> Result<VerifiedFile> {
    Host::system()
        .verify(Path::new("/bin/sh"), Want::Executable)
        .context("no verified root-owned /bin/sh to check the sandbox with")
}

// ---------------------------------------------------------------------------
// Runtime closure.

/// Host facts the runtime closure is resolved against. Absolute paths in the
/// child's system namespace name `sysroot` on the host (`/` in production).
pub(super) struct Host {
    trust: Trust,
    sysroot: PathBuf,
    /// Real loaders behind a `nix-ld` interpreter, most specific first.
    nix_ld: Vec<PathBuf>,
    /// Last-resort library directories; hits are bound at `/app/syslib`.
    fallback: Vec<PathBuf>,
}

impl Host {
    pub(super) fn system() -> Self {
        let list = |name: &str| -> Vec<PathBuf> {
            std::env::var_os(name)
                .map(|value| {
                    std::env::split_paths(&value)
                        .filter(|path| path.is_absolute())
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut nix_ld: Vec<PathBuf> = std::env::var_os("NIX_LD")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .into_iter()
            .collect();
        nix_ld.push(PathBuf::from(NIX_LD_LOADER));
        let mut fallback = list("NIX_LD_LIBRARY_PATH");
        fallback.push(PathBuf::from("/run/current-system/sw/share/nix-ld/lib"));
        fallback.extend(list("LD_LIBRARY_PATH"));
        fallback.push(PathBuf::from("/run/current-system/sw/lib"));
        fallback.push(PathBuf::from("/run/current-system/profile/lib"));
        let mut unique = BTreeSet::new();
        fallback.retain(|path| unique.insert(path.clone()));
        Self {
            trust: Trust::root(),
            sysroot: PathBuf::from("/"),
            nix_ld,
            fallback,
        }
    }

    fn host(&self, path: &Path) -> PathBuf {
        self.sysroot.join(path.strip_prefix("/").unwrap_or(path))
    }

    /// The system-namespace path of a host path, if it is inside `sysroot`.
    fn system_path(&self, host: &Path) -> Option<PathBuf> {
        host.strip_prefix(&self.sysroot)
            .ok()
            .map(|rest| Path::new("/").join(rest))
    }

    /// Whether `path` names something, following links like the loader.
    fn present(&self, path: &Path) -> Result<bool> {
        match std::fs::metadata(self.host(path)) {
            Ok(_) => Ok(true),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(error).with_context(|| format!("inspecting {}", path.display())),
        }
    }

    fn exists_nofollow(&self, path: &Path) -> bool {
        std::fs::symlink_metadata(self.host(path)).is_ok()
    }

    fn is_dir(&self, path: &Path) -> bool {
        std::fs::metadata(self.host(path)).is_ok_and(|meta| meta.is_dir())
    }

    fn verify(&self, path: &Path, want: Want) -> Result<VerifiedFile> {
        verify(&self.host(path), &self.trust, want)
    }
}

/// One object mapped by the loader or the runtime, and its child path.
pub(super) struct Root {
    host: PathBuf,
    child: PathBuf,
    /// Dynamically loaded (`dlopen`) root relocated away from its host
    /// directory; walked after startup roots with its own `dlopen`-local
    /// loaded set and its canonical host parent as `host_origin`.
    dlopen: bool,
    /// Host ROCm library directory mounted read-only at `/opt/rocm/lib`
    /// by [`super::hip::Card::binds`].
    rocm_lib: Option<PathBuf>,
}

impl Root {
    pub(super) fn new(host: &Path, child: &str) -> Self {
        Self {
            host: host.to_path_buf(),
            child: PathBuf::from(child),
            dlopen: false,
            rocm_lib: None,
        }
    }

    pub(super) fn hip(host: &Path, rocm_lib: Option<&Path>) -> Self {
        Self {
            host: host.to_path_buf(),
            child: PathBuf::from("/app/hip/libamdhip64.so"),
            dlopen: true,
            rocm_lib: rocm_lib.map(Path::to_path_buf),
        }
    }
}

/// How the runtime outside `/app` is presented to one child, computed before
/// any bubblewrap argument is emitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RuntimePlan {
    /// `/usr` exists, so its library and data trees are bound when present.
    fhs_usr: bool,
    /// The interpreter is bound inside `/lib` or `/lib64`, so the host's own
    /// tree there (for example a `nix-ld` shim) must not be mounted.
    suppress_lib: bool,
    suppress_lib64: bool,
    /// Child destination to verified canonical host file.
    file_binds: BTreeMap<PathBuf, PathBuf>,
    /// Some file is bound under `/app/syslib`.
    pub(super) use_syslib: bool,
}

impl RuntimePlan {
    /// Resolves the loader closure of `roots` (the first one is the program)
    /// plus the accelerator files of `device`, failing closed when any
    /// dependency has no verified source the child can reach.
    pub(super) fn resolve(
        host: &Host,
        roots: &[Root],
        app: Option<&Path>,
        device: Device,
    ) -> Result<Self> {
        let mut closure = Closure::new(host, app, roots);
        closure.run(roots, device)?;
        let mut plan = closure.plan;
        plan.use_syslib = plan.file_binds.keys().any(|dest| dest.starts_with(SYSLIB));
        Ok(plan)
    }
}

/// A queued object: where it lives on the host and where the child sees it.
struct Object {
    host: PathBuf,
    /// Child directory the loader expands `$ORIGIN` to.
    origin: PathBuf,
    /// Host directory (in system-namespace coordinates) when this object was
    /// relocated into `/app/syslib`, so its `$ORIGIN` entries still locate
    /// host siblings and bind them into `/app/syslib`.
    host_origin: Option<PathBuf>,
    info: ElfInfo,
    /// `DT_RPATH` of the loading chain, nearest first, with binding placement.
    inherited: Vec<(PathBuf, Place)>,
}

/// A dependency located in one search directory.
struct Found {
    host: PathBuf,
    origin: PathBuf,
    host_origin: Option<PathBuf>,
    info: ElfInfo,
    /// Where it must be bound, if the runtime mounts do not show it already.
    dest: Option<PathBuf>,
}

/// Where a hit in a search directory is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// At the searched path when it is free, else under `/app/syslib`.
    Natural,
    /// At exactly the searched path (explicit `DT_NEEDED` paths).
    Exact,
    /// Always under `/app/syslib`.
    Syslib,
}

struct Closure<'a> {
    host: &'a Host,
    /// Canonical runtime root bound at `/app/lib`.
    app: Option<&'a Path>,
    /// Verified `/opt/rocm*` library directory mounted at `/opt/rocm/lib`.
    rocm_lib: Option<PathBuf>,
    plan: RuntimePlan,
    /// Child paths of the roots, bound by the caller.
    fixed: Vec<PathBuf>,
    /// Host trees and files mounted at the same child path.
    mounted: Vec<PathBuf>,
    /// The subset of `mounted` an FHS loader searches.
    fhs_roots: Vec<PathBuf>,
    /// The interpreter is the host's FHS loader, which also searches the FHS
    /// default directories and `/etc/ld.so.cache`.
    fhs_loader: bool,
    interp_dir: Option<PathBuf>,
    /// Bare SONAMEs and requested names already loaded by the dynamic loader
    /// in BFS order, reused on subsequent `DT_NEEDED` hits like `ld.so`.
    loaded_names: BTreeSet<String>,
    parsed: BTreeMap<PathBuf, ElfInfo>,
    seen: BTreeSet<(PathBuf, PathBuf)>,
    queue: VecDeque<Object>,
    edges: usize,
}

fn syslib(name: &str) -> PathBuf {
    Path::new(SYSLIB).join(name)
}

fn under_any(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

fn overlaps(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// A normalized absolute child destination outside every reserved tree.
fn check_dest(dest: &Path) -> Result<PathBuf> {
    let text = path_str(dest)?;
    if text.len() > MAX_PATH_BYTES {
        bail!("bind destination is too long: {text}");
    }
    let mut components = dest.components();
    if components.next() != Some(Component::RootDir) {
        bail!("bind destination must be absolute: {text}");
    }
    let mut normal = PathBuf::from("/");
    for component in components {
        match component {
            Component::Normal(name) => normal.push(name),
            _ => bail!("bind destination must be a plain absolute path: {text}"),
        }
    }
    let depth = normal.components().count() - 1;
    if depth == 0 {
        bail!("bind destination must not be the root");
    }
    if let Some(reserved) = RESERVED
        .iter()
        .find(|reserved| normal.starts_with(reserved))
    {
        bail!("bind destination {text} is inside reserved {reserved}");
    }
    if normal.starts_with("/app") && !(normal.starts_with(SYSLIB) && depth == 3) {
        bail!("only {SYSLIB}/<name> may be bound under /app, not {text}");
    }
    Ok(normal)
}

/// Expands `$ORIGIN`/`${ORIGIN}` entries, pairing each directory with its
/// binding placement. When an object was relocated into `/app/syslib`, entries
/// using `$ORIGIN` expand against its original host directory and bind hits
/// into `/app/syslib` so the child loader reaches them via `LD_LIBRARY_PATH`.
fn expand_placed(
    entries: &[String],
    origin: &Path,
    host_origin: Option<&Path>,
) -> Vec<(PathBuf, Place)> {
    let mut dirs = Vec::new();
    for entry in entries {
        if entry.is_empty() {
            continue;
        }
        let uses_origin = entry.contains("$ORIGIN") || entry.contains("${ORIGIN}");
        let (base, place) = match (uses_origin, host_origin) {
            (true, Some(host_origin)) => (host_origin, Place::Syslib),
            _ => (origin, Place::Natural),
        };
        let Some(base) = base.to_str() else {
            continue;
        };
        let Some(text) = expand_origin(entry, base) else {
            continue;
        };
        let path = Path::new(&text);
        if !path.is_absolute() || text.len() > MAX_PATH_BYTES {
            continue;
        }
        let mut normal = PathBuf::from("/");
        for component in path.components() {
            match component {
                Component::Normal(name) => normal.push(name),
                // Relocated host-side searches may traverse directory symlinks,
                // so retain `..` and let `walk_path` resolve symlinks before `..`.
                Component::ParentDir if place == Place::Syslib => normal.push(".."),
                Component::ParentDir => {
                    normal.pop();
                }
                _ => {}
            }
        }
        let item = (normal, place);
        if !dirs.contains(&item) {
            dirs.push(item);
        }
    }
    dirs
}

/// Expands `$ORIGIN`/`${ORIGIN}` in loader search entries against the child
/// directory of the object. Empty, relative and unsupported entries (`$LIB`,
/// `$PLATFORM`) name nothing the child can reach and are dropped.
#[cfg(test)]
fn expand(entries: &[String], origin: &Path) -> Vec<PathBuf> {
    expand_placed(entries, origin, None)
        .into_iter()
        .map(|(dir, _)| dir)
        .collect()
}

fn expand_origin(entry: &str, origin: &str) -> Option<String> {
    let mut out = String::with_capacity(entry.len() + origin.len());
    let mut rest = entry;
    while let Some(at) = rest.find('$') {
        out.push_str(&rest[..at]);
        let token = &rest[at + 1..];
        if let Some(after) = token.strip_prefix("{ORIGIN}") {
            out.push_str(origin);
            rest = after;
        } else if let Some(after) = token.strip_prefix("ORIGIN")
            && !after.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
        {
            out.push_str(origin);
            rest = after;
        } else {
            return None;
        }
    }
    out.push_str(rest);
    Some(out)
}

fn check_soname(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\0')
        || name.len() > 255
    {
        bail!("invalid DT_NEEDED name {name:?}");
    }
    Ok(())
}

impl<'a> Closure<'a> {
    fn new(host: &'a Host, app: Option<&'a Path>, roots: &[Root]) -> Self {
        let mut closure = Self {
            host,
            app,
            rocm_lib: None,
            plan: RuntimePlan {
                fhs_usr: host.is_dir(Path::new("/usr")),
                ..RuntimePlan::default()
            },
            fixed: roots.iter().map(|root| root.child.clone()).collect(),
            mounted: Vec::new(),
            fhs_roots: Vec::new(),
            fhs_loader: false,
            interp_dir: None,
            loaded_names: BTreeSet::new(),
            parsed: BTreeMap::new(),
            seen: BTreeSet::new(),
            queue: VecDeque::new(),
            edges: 0,
        };
        closure.refresh_mounts();
        closure
    }

    /// Mirrors what [`push_runtime_args`] will mount.
    fn refresh_mounts(&mut self) {
        let mut mounted = Vec::new();
        if self.plan.fhs_usr {
            mounted.extend(
                USR_TREES
                    .iter()
                    .map(PathBuf::from)
                    .filter(|path| self.host.is_dir(path)),
            );
        }
        for (name, suppressed) in [
            ("/lib", self.plan.suppress_lib),
            ("/lib64", self.plan.suppress_lib64),
        ] {
            if !suppressed && self.host.exists_nofollow(Path::new(name)) {
                mounted.push(PathBuf::from(name));
            }
        }
        self.fhs_roots = mounted
            .iter()
            .filter(|path| {
                FHS_LIB_ROOTS
                    .iter()
                    .any(|root| path.as_path() == Path::new(root))
            })
            .cloned()
            .collect();
        mounted.extend(
            ETC_FILES
                .iter()
                .map(PathBuf::from)
                .filter(|path| self.host.exists_nofollow(path)),
        );
        if self.rocm_lib.is_some() {
            mounted.push(PathBuf::from(ROCM_LIB));
        }
        self.mounted = mounted;
    }

    fn run(&mut self, roots: &[Root], device: Device) -> Result<()> {
        let (main, rest) = roots.split_first().context("no runtime roots")?;
        if device == Device::Hip {
            for root in roots {
                if let Some(dir) = &root.rocm_lib {
                    let sys_dir = self.host.system_path(dir).with_context(|| {
                        format!("invalid ROCm library directory {}", dir.display())
                    })?;
                    if !super::hip::is_rocm_lib_dir(&sys_dir) {
                        bail!("unexpected ROCm library directory {}", sys_dir.display());
                    }
                    let verified = self
                        .host
                        .verify(&sys_dir, Want::Dir)
                        .context("ROCm library directory is not verified root-owned")?;
                    self.rocm_lib = Some(verified.path);
                    self.refresh_mounts();
                }
            }
        }
        let info = self.parse(&main.host)?;
        if let Some(interp) = &info.interp {
            self.interp(interp)?;
        }
        let origin = |root: &Root| root.child.parent().unwrap_or(Path::new("/")).to_path_buf();
        let chain = if info.runpath.is_empty() {
            expand_placed(&info.rpath, &origin(main), None)
        } else {
            Vec::new()
        };
        // Walk startup roots completely first so dynamically loaded drivers
        // cannot displace or suppress startup libraries.
        self.enqueue(main.host.clone(), origin(main), None, info, Vec::new())?;
        for root in rest.iter().filter(|root| !root.dlopen) {
            let info = self.parse(&root.host)?;
            self.record_loaded(
                root.child.file_name().and_then(OsStr::to_str),
                info.soname.as_deref(),
            );
            self.enqueue(root.host.clone(), origin(root), None, info, chain.clone())?;
        }
        self.walk()?;

        let startup_loaded = self.loaded_names.clone();
        let startup_seen = self.seen.clone();
        let mut all_seen = startup_seen.clone();

        for root in rest.iter().filter(|root| root.dlopen) {
            self.walk_dlopen(&startup_loaded, &startup_seen, &mut all_seen, |this| {
                let info = this.parse(&root.host)?;
                this.record_loaded(
                    root.child.file_name().and_then(OsStr::to_str),
                    info.soname.as_deref(),
                );
                let host_origin = std::fs::canonicalize(&root.host)
                    .ok()
                    .and_then(|path| path.parent().and_then(|dir| this.host.system_path(dir)));
                this.enqueue(
                    root.host.clone(),
                    origin(root),
                    host_origin,
                    info,
                    chain.clone(),
                )
            })?;
        }
        if matches!(device, Device::Optix | Device::Cuda) {
            self.walk_dlopen(&startup_loaded, &startup_seen, &mut all_seen, |this| {
                this.nvidia(device, &chain)
            })?;
        }
        if device == Device::Hip {
            self.amd_hip(&chain, &startup_loaded, &startup_seen, &mut all_seen)?;
            self.amd_hip_ids(&all_seen)?;
        }
        Ok(())
    }

    /// Walks one dynamically loaded driver closure inheriting startup-loaded
    /// SONAMEs without letting driver dependencies pollute startup or
    /// unrelated driver graphs.
    fn walk_dlopen(
        &mut self,
        startup_loaded: &BTreeSet<String>,
        startup_seen: &BTreeSet<(PathBuf, PathBuf)>,
        all_seen: &mut BTreeSet<(PathBuf, PathBuf)>,
        enqueue: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.loaded_names = startup_loaded.clone();
        self.seen = startup_seen.clone();
        enqueue(self)?;
        self.walk()?;
        all_seen.extend(self.seen.iter().cloned());
        if all_seen.len() > MAX_OBJECTS {
            bail!("runtime closure has more than {MAX_OBJECTS} objects");
        }
        Ok(())
    }

    fn parse(&mut self, path: &Path) -> Result<ElfInfo> {
        match self.parse_search(path)? {
            Some(info) => Ok(info),
            None => bail!("{} is not a native ELF64 object", path.display()),
        }
    }

    /// Like [`Self::parse`], but an object for another class or machine is
    /// `None`: the loader skips those while searching.
    fn parse_search(&mut self, path: &Path) -> Result<Option<ElfInfo>> {
        if let Some(info) = self.parsed.get(path) {
            return Ok(Some(info.clone()));
        }
        match parse_elf64(path) {
            Ok(info) => {
                self.parsed.insert(path.to_path_buf(), info.clone());
                Ok(Some(info))
            }
            Err(ElfError::Incompatible(_)) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Classifies `PT_INTERP`: the host FHS loader stays as mounted; a
    /// `nix-ld` shim is replaced by its verified real loader; any other
    /// interpreter is bound as one verified file at its own path.
    fn interp(&mut self, interp: &Path) -> Result<()> {
        let interp = check_dest(interp)
            .with_context(|| format!("unsupported program interpreter {}", interp.display()))?;
        let canonical = std::fs::canonicalize(self.host.host(&interp))
            .with_context(|| format!("program interpreter {} is missing", interp.display()))?;
        let real = if canonical.file_name() == Some(OsStr::new("nix-ld")) {
            let real = self.nix_ld_loader()?;
            self.bind_interp(&interp, &real.path)?;
            real.path
        } else if let Some(file) = self.covered(&interp)? {
            self.fhs_loader = true;
            file
        } else {
            let real = self
                .host
                .verify(&interp, Want::Executable)
                .context("program interpreter is not a verified root-owned executable")?;
            self.bind_interp(&interp, &real.path)?;
            real.path
        };
        let info = self.parse(&real)?;
        let directory = real
            .parent()
            .and_then(|parent| self.host.system_path(parent))
            .context("program interpreter has no directory")?;
        self.interp_dir = Some(directory);
        self.record_loaded(None, info.soname.as_deref());
        for path in [interp.as_path(), real.as_path()] {
            self.record_loaded(path.file_name().and_then(OsStr::to_str), None);
        }
        Ok(())
    }

    fn nix_ld_loader(&self) -> Result<VerifiedFile> {
        for candidate in &self.host.nix_ld {
            if !self.host.present(candidate)? {
                continue;
            }
            return self
                .host
                .verify(candidate, Want::Executable)
                .with_context(|| {
                    format!(
                        "nix-ld loader {} is not a verified root-owned executable",
                        candidate.display()
                    )
                });
        }
        bail!(
            "the program interpreter is nix-ld, but no real loader was found (NIX_LD or {NIX_LD_LOADER})"
        )
    }

    fn bind_interp(&mut self, interp: &Path, real: &Path) -> Result<()> {
        if interp.starts_with("/lib64") {
            self.plan.suppress_lib64 = true;
        } else if interp.starts_with("/lib") {
            self.plan.suppress_lib = true;
        }
        self.refresh_mounts();
        self.insert_bind(interp, real)?;
        Ok(())
    }

    /// The canonical host file when `path` is already visible through the
    /// FHS runtime mounts: the path and every link it follows stay inside.
    fn covered(&self, path: &Path) -> Result<Option<PathBuf>> {
        if !under_any(path, &self.fhs_roots) || !self.host.present(path)? {
            return Ok(None);
        }
        let walk = walk_path(&self.host.host(path), None)?;
        let visible = |host: &Path| {
            self.host
                .system_path(host)
                .is_some_and(|path| under_any(&path, &self.fhs_roots))
        };
        if !walk.meta.is_file()
            || !visible(&walk.path)
            || !walk.links.iter().all(|link| visible(link))
        {
            return Ok(None);
        }
        Ok(Some(walk.path))
    }

    /// Mounts that would hide or be hidden by a file bound at `dest`.
    fn blocked(&self, dest: &Path) -> bool {
        self.mounted
            .iter()
            .chain(&self.fixed)
            .any(|tree| overlaps(dest, tree))
    }

    /// Records one verified file bind. The same file twice is a no-op; a
    /// different file, an overlapping destination or a reserved one fails.
    fn insert_bind(&mut self, dest: &Path, source: &Path) -> Result<bool> {
        let dest = check_dest(dest)?;
        if self.blocked(&dest) {
            bail!(
                "bind destination {} overlaps a runtime mount",
                dest.display()
            );
        }
        match self.plan.file_binds.get(&dest) {
            Some(existing) if existing == source => return Ok(false),
            Some(existing) => bail!(
                "conflicting runtime files for {}: {} and {}",
                dest.display(),
                existing.display(),
                source.display()
            ),
            None => {}
        }
        if let Some(other) = self
            .plan
            .file_binds
            .keys()
            .find(|other| overlaps(&dest, other))
        {
            bail!(
                "bind destination {} overlaps {}",
                dest.display(),
                other.display()
            );
        }
        if self.plan.file_binds.len() >= MAX_BINDS {
            bail!("runtime closure needs more than {MAX_BINDS} file binds");
        }
        self.plan.file_binds.insert(dest, source.to_path_buf());
        Ok(true)
    }

    fn place(&self, natural: &Path, name: &str) -> PathBuf {
        let free = check_dest(natural).is_ok_and(|dest| {
            !self.blocked(&dest)
                && self
                    .plan
                    .file_binds
                    .keys()
                    .all(|other| other == &dest || !overlaps(&dest, other))
        });
        if free {
            natural.to_path_buf()
        } else {
            syslib(name)
        }
    }

    fn record_loaded(&mut self, requested: Option<&str>, soname: Option<&str>) {
        for name in [requested, soname].into_iter().flatten() {
            if !name.is_empty() && !name.contains('/') {
                self.loaded_names.insert(name.to_owned());
            }
        }
    }

    fn enqueue(
        &mut self,
        host: PathBuf,
        origin: PathBuf,
        host_origin: Option<PathBuf>,
        info: ElfInfo,
        inherited: Vec<(PathBuf, Place)>,
    ) -> Result<()> {
        if !self.seen.insert((host.clone(), origin.clone())) {
            return Ok(());
        }
        if self.seen.len() > MAX_OBJECTS {
            bail!("runtime closure has more than {MAX_OBJECTS} objects");
        }
        self.queue.push_back(Object {
            host,
            origin,
            host_origin,
            info,
            inherited,
        });
        Ok(())
    }

    fn accept(
        &mut self,
        found: Found,
        requested: Option<&str>,
        inherited: &[(PathBuf, Place)],
    ) -> Result<()> {
        if let Some(dest) = &found.dest {
            self.insert_bind(dest, &found.host)?;
        }
        self.record_loaded(requested, found.info.soname.as_deref());
        self.enqueue(
            found.host,
            found.origin,
            found.host_origin,
            found.info,
            inherited.to_vec(),
        )
    }

    fn walk(&mut self) -> Result<()> {
        while let Some(object) = self.queue.pop_front() {
            let runpath = expand_placed(
                &object.info.runpath,
                &object.origin,
                object.host_origin.as_deref(),
            );
            // DT_RUNPATH disables DT_RPATH for this object and its loaders.
            let mut chain = if object.info.runpath.is_empty() {
                expand_placed(
                    &object.info.rpath,
                    &object.origin,
                    object.host_origin.as_deref(),
                )
            } else {
                Vec::new()
            };
            chain.extend(object.inherited.iter().cloned());
            for needed in &object.info.needed {
                self.edges += 1;
                if self.edges > MAX_EDGES {
                    bail!("runtime closure has more than {MAX_EDGES} dependencies");
                }
                self.resolve_needed(&object, needed, &chain, &runpath)
                    .with_context(|| format!("{needed} needed by {}", object.host.display()))?;
            }
        }
        Ok(())
    }

    /// Searches like `ld.so(8)`: already-loaded names are reused, then the
    /// loading chain's `DT_RPATH` (only without `DT_RUNPATH`),
    /// `LD_LIBRARY_PATH`, the object's `DT_RUNPATH`, the interpreter's own
    /// directory and, for an FHS loader, the default directories. Verified
    /// fallback directories come last.
    fn resolve_needed(
        &mut self,
        object: &Object,
        needed: &str,
        chain: &[(PathBuf, Place)],
        runpath: &[(PathBuf, Place)],
    ) -> Result<()> {
        if self.loaded_names.contains(needed) {
            return Ok(());
        }
        if needed.contains('/') {
            let path = Path::new(needed);
            let dest = check_dest(path).context("unsupported DT_NEEDED path")?;
            let (Some(dir), Some(name)) = (dest.parent(), dest.file_name().and_then(OsStr::to_str))
            else {
                bail!("unsupported DT_NEEDED path");
            };
            let (dir, name) = (dir.to_path_buf(), name.to_owned());
            return match self.find_in(&dir, &name, Place::Exact)? {
                Some(found) => self.accept(found, None, chain),
                None => bail!("{needed} is not available from a verified location"),
            };
        }
        check_soname(needed)?;
        let mut dirs: Vec<(PathBuf, Place)> = Vec::new();
        if object.info.runpath.is_empty() {
            dirs.extend(chain.iter().cloned());
        }
        for dir in ["/app/lib", "/app/lib/lib"] {
            dirs.push((PathBuf::from(dir), Place::Natural));
        }
        if self.rocm_lib.is_some() {
            dirs.push((PathBuf::from(ROCM_LIB), Place::Natural));
        }
        dirs.push((PathBuf::from(SYSLIB), Place::Natural));
        dirs.extend(runpath.iter().cloned());
        if let Some(dir) = &self.interp_dir {
            // A non-FHS loader may be relocated away from its compiled-in
            // default search dirs, so bind hits found only via `interp_dir`
            // under `/app/syslib` where `LD_LIBRARY_PATH` always finds them.
            let place = if self.fhs_loader {
                Place::Natural
            } else {
                Place::Syslib
            };
            dirs.push((dir.clone(), place));
        }
        if self.fhs_loader {
            for dir in [
                format!("/lib/{MULTIARCH}"),
                format!("/usr/lib/{MULTIARCH}"),
                "/lib64".into(),
                "/usr/lib64".into(),
                "/lib".into(),
                "/usr/lib".into(),
            ] {
                dirs.push((PathBuf::from(dir), Place::Natural));
            }
        }
        dirs.extend(
            self.host
                .fallback
                .iter()
                .map(|dir| (dir.clone(), Place::Syslib)),
        );
        for (dir, place) in dirs {
            if let Some(found) = self.find_in(&dir, needed, place)? {
                return self.accept(found, Some(needed), chain);
            }
        }
        // An FHS loader still consults the host's ld.so.cache, which may
        // list vendor directories under the mounted trees.
        if self.fhs_loader
            && self.host.present(Path::new("/etc/ld.so.cache"))?
            && (self.host.is_dir(Path::new("/usr/lib"))
                || self.host.is_dir(Path::new("/usr/lib64")))
        {
            return Ok(());
        }
        bail!("not found in any verified library directory")
    }

    /// Looks `name` up in one child-visible directory.
    fn find_in(&mut self, dir: &Path, name: &str, place: Place) -> Result<Option<Found>> {
        let child = dir.join(name);
        if let Some(source) = self.plan.file_binds.get(&child) {
            // Already bound (and queued) under this exact child path.
            let host = source.clone();
            let Some(info) = self.parse_search(&host)? else {
                return Ok(None);
            };
            let host_origin = if dir == Path::new(SYSLIB) {
                host.parent()
                    .and_then(|parent| self.host.system_path(parent))
            } else {
                None
            };
            return Ok(Some(Found {
                host,
                origin: dir.to_path_buf(),
                host_origin,
                info,
                dest: None,
            }));
        }
        if dir.starts_with("/app") {
            let (Some(app), Ok(rest)) = (self.app, dir.strip_prefix("/app/lib")) else {
                return Ok(None);
            };
            let path = app.join(rest).join(name);
            match std::fs::metadata(&path) {
                Ok(_) => {}
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                    ) =>
                {
                    return Ok(None);
                }
                Err(error) => {
                    return Err(error).with_context(|| format!("inspecting {}", path.display()));
                }
            }
            return self.resolve_app_library(app, dir, rest, name);
        }
        if let Some(rocm_lib) = self.rocm_lib.clone() {
            let mapped = if let Ok(rest) = dir.strip_prefix(ROCM_LIB) {
                Some((dir.to_path_buf(), rest))
            } else if place != Place::Exact
                && walk_path(&self.host.host(dir), Some(&self.host.trust))
                    .ok()
                    .is_some_and(|walk| walk.path == rocm_lib)
            {
                Some((PathBuf::from(ROCM_LIB), Path::new("")))
            } else {
                None
            };
            if let Some((child_dir, rest)) = mapped {
                return self.resolve_rocm_library(&rocm_lib, &child_dir, rest, name, place);
            }
        }
        if under_any(dir, &SANDBOX_ONLY.map(PathBuf::from)) || !self.host.present(&child)? {
            return Ok(None);
        }
        if place != Place::Syslib
            && let Some(host) = self.covered(&child)?
        {
            let Some(info) = self.parse_search(&host)? else {
                return Ok(None);
            };
            return Ok(Some(Found {
                host,
                origin: dir.to_path_buf(),
                host_origin: None,
                info,
                dest: None,
            }));
        }
        let verified = self.host.verify(&child, Want::File)?;
        let Some(info) = self.parse_search(&verified.path)? else {
            return Ok(None);
        };
        let dest = match place {
            Place::Natural => self.place(&child, name),
            Place::Exact => child,
            Place::Syslib => syslib(name),
        };
        let origin = dest.parent().unwrap_or(Path::new("/")).to_path_buf();
        // glibc `RTLD_DI_ORIGIN` preserves the searched directory through
        // symlinks (such as a profile link into `/nix/store`), while the bind
        // source remains the verified canonical file.
        let host_origin = (origin == Path::new(SYSLIB)).then(|| dir.to_path_buf());
        Ok(Some(Found {
            host: verified.path,
            origin,
            host_origin,
            info,
            dest: Some(dest),
        }))
    }

    /// Resolves a library located under `/app/lib`. Regular files and links
    /// staying inside `app` are already visible through `/app/lib`; an absolute
    /// link to a separate root-owned store package (as installed by Nix/Guix)
    /// is verified and bound at its exact link target so the in-bundle link
    /// resolves inside the namespace. Untrusted or escaping links fail closed.
    fn resolve_app_library(
        &mut self,
        app: &Path,
        dir: &Path,
        rest: &Path,
        name: &str,
    ) -> Result<Option<Found>> {
        let rel = rest.join(name);
        if let Ok(host) = app_file(app, &rel) {
            let Some(info) = self.parse_search(&host)? else {
                return Ok(None);
            };
            return Ok(Some(Found {
                host,
                origin: dir.to_path_buf(),
                host_origin: None,
                info,
                dest: None,
            }));
        }
        let external = first_external_link_target(app, &rel)?;
        let Some(target_sys) = self.host.system_path(&external) else {
            bail!(
                "{} escapes the runtime root {}",
                app.join(&rel).display(),
                app.display()
            );
        };
        if let Some(host) = self.covered(&target_sys)? {
            let Some(info) = self.parse_search(&host)? else {
                return Ok(None);
            };
            return Ok(Some(Found {
                host,
                origin: dir.to_path_buf(),
                host_origin: None,
                info,
                dest: None,
            }));
        }
        let verified = self.host.verify(&target_sys, Want::File).with_context(|| {
            format!(
                "{} links to unverified target {}",
                app.join(&rel).display(),
                target_sys.display()
            )
        })?;
        let Some(info) = self.parse_search(&verified.path)? else {
            return Ok(None);
        };
        Ok(Some(Found {
            host: verified.path,
            origin: dir.to_path_buf(),
            host_origin: None,
            info,
            dest: Some(target_sys),
        }))
    }

    /// Resolves a verified library inside the host `/opt/rocm*` directory
    /// mounted read-only at `/opt/rocm/lib`. Files whose symlink chain stays
    /// visible inside `/opt/rocm/lib` or mounted FHS trees need no extra bind;
    /// verified escaping links are bound into `/app/syslib`.
    fn resolve_rocm_library(
        &mut self,
        rocm_lib: &Path,
        child_dir: &Path,
        rest: &Path,
        name: &str,
        place: Place,
    ) -> Result<Option<Found>> {
        let path = rocm_lib.join(rest).join(name);
        match std::fs::metadata(&path) {
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None);
            }
            Err(error) => {
                return Err(error).with_context(|| format!("inspecting {}", path.display()));
            }
        }
        let walk = verify_walk(&path, &self.host.trust, Want::File)?;
        let Some(info) = self.parse_search(&walk.path)? else {
            return Ok(None);
        };
        let in_fhs = |p: &Path| {
            self.host
                .system_path(p)
                .is_some_and(|sys| under_any(&sys, &self.fhs_roots))
        };
        let mut visible = walk.path.starts_with(rocm_lib) || in_fhs(&walk.path);
        if visible {
            for link in &walk.links {
                if !link.starts_with(rocm_lib) && !in_fhs(link) {
                    visible = false;
                    break;
                }
                let target = std::fs::read_link(link)
                    .with_context(|| format!("reading link {}", link.display()))?;
                if target.is_absolute() {
                    let sys_target = self.host.system_path(&target).unwrap_or(target);
                    if !under_any(&sys_target, &self.fhs_roots) && !sys_target.starts_with(ROCM_LIB)
                    {
                        visible = false;
                        break;
                    }
                }
            }
        }
        if visible {
            Ok(Some(Found {
                host: walk.path,
                origin: child_dir.to_path_buf(),
                host_origin: None,
                info,
                dest: None,
            }))
        } else if place == Place::Exact {
            Ok(None)
        } else {
            let host_origin = walk
                .path
                .parent()
                .and_then(|parent| self.host.system_path(parent));
            Ok(Some(Found {
                host: walk.path,
                origin: PathBuf::from(SYSLIB),
                host_origin,
                info,
                dest: Some(syslib(name)),
            }))
        }
    }

    /// Binds one verified Vulkan ICD manifest into `dest` and enqueues its
    /// verified `library_path` for ELF64 closure walking.
    fn bind_vulkan_icd(
        &mut self,
        source: &Path,
        dest: &Path,
        chain: &[(PathBuf, Place)],
        optional_library: bool,
        require_in_place: bool,
    ) -> Result<()> {
        let manifest = self.host.verify(source, Want::File)?;
        self.insert_bind(dest, &manifest.path)?;
        let Some(library) = icd_library(&manifest.path)? else {
            return Ok(());
        };
        let exists = if optional_library {
            self.host.present(&library)?
        } else {
            self.host.exists_nofollow(&library)
        };
        if !exists {
            return Ok(());
        }
        let file = library
            .file_name()
            .and_then(OsStr::to_str)
            .context("ICD library has no file name")?;
        if let Some(host) = self.covered(&library)? {
            let info = self.parse(&host)?;
            let origin = library.parent().unwrap_or(Path::new("/")).to_path_buf();
            return self.accept(
                Found {
                    host,
                    origin,
                    host_origin: None,
                    info,
                    dest: None,
                },
                Some(file),
                chain,
            );
        }
        let verified = self.host.verify(&library, Want::File)?;
        let info = self.parse(&verified.path)?;
        let lib_dest = self.place(&library, file);
        if require_in_place && lib_dest != library {
            bail!(
                "Vulkan ICD {} library_path {} cannot be bound in place inside the sandbox",
                manifest.path.display(),
                library.display()
            );
        }
        let origin = lib_dest.parent().unwrap_or(Path::new("/")).to_path_buf();
        let host_origin = (origin == Path::new(SYSLIB))
            .then(|| library.parent().map(Path::to_path_buf))
            .flatten();
        self.accept(
            Found {
                host: verified.path,
                origin,
                host_origin,
                info,
                dest: Some(lib_dest),
            },
            Some(file),
            chain,
        )
    }

    /// NVIDIA user-space driver files from a NixOS-style driver tree, one
    /// verified file at a time. FHS hosts keep their `--ro-bind-try` paths.
    fn nvidia(&mut self, device: Device, chain: &[(PathBuf, Place)]) -> Result<()> {
        if !matches!(device, Device::Optix | Device::Cuda) {
            return Ok(());
        }
        let driver = Path::new(OPENGL_DRIVER);
        if !self.host.present(driver)? {
            return Ok(());
        }
        self.host
            .verify(driver, Want::Dir)
            .context("NVIDIA driver tree is not verified root-owned")?;
        for name in NVIDIA_ICDS {
            let dest = Path::new(VULKAN_ICDS).join(name);
            let source = driver.join("share/vulkan/icd.d").join(name);
            if self.host.present(&dest)? || !self.host.present(&source)? {
                continue;
            }
            self.bind_vulkan_icd(&source, &dest, chain, true, false)?;
        }
        let driver_lib = driver.join("lib");
        let mut optix_dir = None;
        for name in collect_nvidia_libs(&self.host.host(&driver_lib))? {
            let source = driver_lib.join(&name);
            if !self.host.present(&source)? {
                continue;
            }
            let verified = self.host.verify(&source, Want::File)?;
            let Some(info) = self.parse_search(&verified.path)? else {
                continue;
            };
            if name == "libnvoptix.so.1" {
                optix_dir = verified.path.parent().map(Path::to_path_buf);
            }
            self.accept(
                Found {
                    host: verified.path,
                    origin: PathBuf::from(SYSLIB),
                    host_origin: Some(driver_lib.clone()),
                    info,
                    dest: Some(syslib(&name)),
                },
                Some(&name),
                chain,
            )?;
        }
        if let Some(dir) = &optix_dir
            && let Some(sys_dir) = self.host.system_path(dir)
            && sys_dir != driver_lib
        {
            for name in collect_nvidia_libs(dir)? {
                if !is_nvidia_versioned_lib(&name) || self.loaded_names.contains(&name) {
                    continue;
                }
                let source = sys_dir.join(&name);
                if !self.host.present(&source)? {
                    continue;
                }
                let verified = self.host.verify(&source, Want::File)?;
                let Some(info) = self.parse_search(&verified.path)? else {
                    continue;
                };
                self.accept(
                    Found {
                        host: verified.path,
                        origin: PathBuf::from(SYSLIB),
                        host_origin: Some(sys_dir.clone()),
                        info,
                        dest: Some(syslib(&name)),
                    },
                    Some(&name),
                    chain,
                )?;
            }
        }
        if device != Device::Optix {
            return Ok(());
        }
        let models = Path::new(NVOPTIX_MODELS);
        let shared = driver.join("share/nvidia/nvoptix.bin");
        if !self.host.present(models)? && self.host.present(&shared)? {
            let verified = self.host.verify(&shared, Want::File)?;
            self.insert_bind(models, &verified.path)?;
        }
        if let Some(dir) = optix_dir {
            let beside = dir.join("nvoptix.bin");
            if std::fs::symlink_metadata(&beside).is_ok() {
                let verified = verify(&beside, &self.host.trust, Want::File)?;
                if !self.host.present(models)? && !self.plan.file_binds.contains_key(models) {
                    self.insert_bind(models, &verified.path)?;
                }
                self.insert_bind(&syslib("nvoptix.bin"), &verified.path)?;
            }
        }
        Ok(())
    }

    /// AMD HIP / Radeon Vulkan user-space driver files from `/etc/vulkan/icd.d`
    /// or a NixOS-style driver tree, one verified file at a time.
    fn amd_hip(
        &mut self,
        chain: &[(PathBuf, Place)],
        startup_loaded: &BTreeSet<String>,
        startup_seen: &BTreeSet<(PathBuf, PathBuf)>,
        all_seen: &mut BTreeSet<(PathBuf, PathBuf)>,
    ) -> Result<()> {
        let driver = Path::new(OPENGL_DRIVER);
        let has_driver = if self.host.exists_nofollow(driver) {
            self.host
                .verify(driver, Want::Dir)
                .context("AMD driver tree is not verified root-owned")?;
            true
        } else {
            false
        };
        for name in RADEON_ICDS {
            let dest = Path::new(VULKAN_ICDS).join(name);
            let source = if self.host.exists_nofollow(&dest) {
                Some(dest.clone())
            } else if has_driver {
                let candidate = driver.join("share/vulkan/icd.d").join(name);
                self.host.exists_nofollow(&candidate).then_some(candidate)
            } else {
                None
            };
            if let Some(source) = source {
                self.walk_dlopen(startup_loaded, startup_seen, all_seen, |this| {
                    this.bind_vulkan_icd(&source, &dest, chain, false, true)
                })?;
            }
        }
        Ok(())
    }

    /// Binds verified `libdrm`'s `amdgpu.ids` for HIP workers: checks
    /// `/run/opengl-driver/share/libdrm/amdgpu.ids` and `../share/libdrm/amdgpu.ids`
    /// relative to verified `libdrm_amdgpu.so*` / `libdrm.so*` objects in the
    /// resolved closure. Never binds whole store directories.
    fn amd_hip_ids(&mut self, seen: &BTreeSet<(PathBuf, PathBuf)>) -> Result<()> {
        let dest = Path::new(AMDGPU_IDS);
        let host_has_dest = self.host.present(dest)?;
        let shared = Path::new(OPENGL_DRIVER).join("share/libdrm/amdgpu.ids");
        if self.host.exists_nofollow(&shared) {
            let verified = self
                .host
                .verify(&shared, Want::File)
                .context("libdrm amdgpu.ids is not verified root-owned")?;
            if !host_has_dest {
                self.insert_bind(dest, &verified.path)?;
            }
        }
        let mut candidates = Vec::new();
        for prefer_amdgpu in [true, false] {
            for (host, _) in seen {
                let Some(name) = host.file_name().and_then(OsStr::to_str) else {
                    continue;
                };
                let matches = if prefer_amdgpu {
                    name == "libdrm_amdgpu.so" || name.starts_with("libdrm_amdgpu.so.")
                } else {
                    name == "libdrm.so" || name.starts_with("libdrm.so.")
                };
                if !matches {
                    continue;
                }
                let Some(prefix) = host.parent().and_then(Path::parent) else {
                    continue;
                };
                let candidate = prefix.join("share/libdrm/amdgpu.ids");
                if let Some(sys_path) = self.host.system_path(&candidate)
                    && !candidates.contains(&sys_path)
                {
                    candidates.push(sys_path);
                }
            }
        }
        for candidate in candidates {
            if !self.host.exists_nofollow(&candidate) {
                continue;
            }
            if candidate == dest && host_has_dest {
                continue;
            }
            let verified = self
                .host
                .verify(&candidate, Want::File)
                .context("libdrm amdgpu.ids is not verified root-owned")?;
            if !host_has_dest && !self.plan.file_binds.contains_key(dest) {
                self.insert_bind(dest, &verified.path)?;
            }
            if candidate != dest && check_dest(&candidate).is_ok() && !self.blocked(&candidate) {
                self.insert_bind(&candidate, &verified.path)?;
            }
        }
        Ok(())
    }
}

/// Walks `rel` under `app` component by component until the first absolute
/// symlink whose target lies outside `app`, appending any remaining components
/// so both file symlinks and directory symlinks (such as `/app/lib/lib ->
/// /nix/store/.../lib`) resolve to the exact child-visible target file.
fn first_external_link_target(app: &Path, rel: &Path) -> Result<PathBuf> {
    let start = app.join(rel);
    let mut current = app.to_path_buf();
    let mut pending = VecDeque::new();
    push_components(&mut pending, rel);
    let mut hops = 0usize;
    while let Some(name) = pending.pop_front() {
        if name == ".." {
            if current == app {
                bail!(
                    "{} escapes the runtime root {}",
                    start.display(),
                    app.display()
                );
            }
            current.pop();
            continue;
        }
        let next = current.join(&name);
        let meta = std::fs::symlink_metadata(&next)
            .with_context(|| format!("inspecting {}", next.display()))?;
        if meta.file_type().is_symlink() {
            hops += 1;
            if hops > MAX_SYMLINK_HOPS {
                bail!("too many symbolic links resolving {}", start.display());
            }
            let target = std::fs::read_link(&next)
                .with_context(|| format!("reading link {}", next.display()))?;
            if target.is_absolute() {
                if let Ok(inside) = target.strip_prefix(app) {
                    current = app.to_path_buf();
                    push_components(&mut pending, inside);
                    continue;
                }
                let mut external = target;
                for rest in pending {
                    external.push(rest);
                }
                return Ok(external);
            }
            push_components(&mut pending, &target);
            continue;
        }
        current = next;
    }
    bail!(
        "{} escapes the runtime root {}",
        start.display(),
        app.display()
    )
}

fn is_nvidia_versioned_lib(name: &str) -> bool {
    NVIDIA_VERSIONED_PREFIXES.iter().any(|prefix| {
        name.strip_prefix(prefix).is_some_and(|version| {
            !version.is_empty()
                && !version.starts_with('.')
                && !version.ends_with('.')
                && !version.contains("..")
                && version
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || byte == b'.')
        })
    })
}

fn is_nvidia_driver_lib(name: &str) -> bool {
    NVIDIA_LIBS.contains(&name) || is_nvidia_versioned_lib(name)
}

fn collect_nvidia_libs(dir: &Path) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(names);
    };
    for (count, entry) in entries.enumerate() {
        if count >= MAX_NVIDIA_DIR_ENTRIES {
            break;
        }
        let Ok(entry) = entry else {
            continue;
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_nvidia_driver_lib(&name) {
            names.insert(name);
        }
    }
    Ok(names)
}

/// The absolute `ICD.library_path` of a Vulkan driver manifest, if any.
fn icd_library(manifest: &Path) -> Result<Option<PathBuf>> {
    let mut text = String::new();
    File::open(manifest)
        .with_context(|| format!("opening {}", manifest.display()))?
        .take(MAX_ICD_BYTES + 1)
        .read_to_string(&mut text)
        .with_context(|| format!("reading {}", manifest.display()))?;
    if text.len() as u64 > MAX_ICD_BYTES {
        bail!("{} is too large", manifest.display());
    }
    let value: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", manifest.display()))?;
    let path = value
        .get("ICD")
        .and_then(|icd| icd.get("library_path"))
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from);
    Ok(path.filter(|path| path.is_absolute()))
}

/// Emits the read-only runtime outside `/app` exactly as `plan` modelled it:
/// the host's usr-merge layout without exposing `/etc` as a whole, then the
/// individual closure files verified for hosts without a complete FHS runtime.
pub(super) fn push_runtime_args(args: &mut Vec<OsString>, plan: &RuntimePlan) -> Result<()> {
    if plan.fhs_usr {
        for path in USR_TREES {
            arg(args, "--ro-bind-try");
            arg(args, path);
            arg(args, path);
        }
    }
    for (name, suppressed) in [("lib", plan.suppress_lib), ("lib64", plan.suppress_lib64)] {
        if suppressed {
            continue;
        }
        let path = Path::new("/").join(name);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            let target = std::fs::read_link(&path)
                .with_context(|| format!("reading top-level link {}", path.display()))?;
            arg(args, "--symlink");
            arg(args, path_str(&target)?);
            arg(args, path_str(&path)?);
        } else if meta.is_dir() {
            arg(args, "--ro-bind");
            arg(args, path_str(&path)?);
            arg(args, path_str(&path)?);
        }
    }
    for source in ETC_FILES {
        arg(args, "--ro-bind-try");
        arg(args, source);
        arg(args, source);
    }
    for (dest, source) in &plan.file_binds {
        arg(args, "--ro-bind");
        arg(args, path_str(source)?);
        arg(args, path_str(dest)?);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn store_minimal(root: &str) -> bool {
    let root = Path::new(root);
    if !root.exists() {
        return true;
    }
    if std::fs::write(root.join("escape"), b"x").is_ok() {
        return false;
    }
    let mut pending = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return false;
        };
        for entry in entries.flatten() {
            visited += 1;
            if visited > 4096 {
                return false;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(kind) = entry.file_type() else {
                return false;
            };
            if kind.is_dir() {
                if matches!(name.as_str(), "bin" | "sbin" | "libexec") {
                    return false;
                }
                pending.push(entry.path());
            } else if !name.contains(".so") {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::elf::testing::Synth;
    use super::super::linux::check_scene;
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn uid() -> u32 {
        // SAFETY: getuid has no failure mode.
        unsafe { libc::getuid() }
    }

    /// A private tree whose directories and files have exact modes.
    struct Tree {
        _dir: tempfile::TempDir,
        root: PathBuf,
    }

    impl Tree {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let root = std::fs::canonicalize(dir.path()).expect("canonical tempdir");
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
            Self { _dir: dir, root }
        }

        fn path(&self, relative: &str) -> PathBuf {
            self.root.join(relative.trim_start_matches('/'))
        }

        /// Creates every missing directory down to `relative` with mode 0755.
        fn dir(&self, relative: &str) -> PathBuf {
            let mut path = self.root.clone();
            for part in Path::new(relative.trim_start_matches('/')).components() {
                path.push(part);
                if !path.exists() {
                    std::fs::create_dir(&path).unwrap();
                    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                        .unwrap();
                }
            }
            path
        }

        fn chmod(&self, relative: &str, mode: u32) {
            std::fs::set_permissions(self.path(relative), std::fs::Permissions::from_mode(mode))
                .unwrap();
        }

        fn file(&self, relative: &str, bytes: &[u8], mode: u32) -> PathBuf {
            let path = self.path(relative);
            self.dir(
                path.parent()
                    .unwrap()
                    .strip_prefix(&self.root)
                    .unwrap()
                    .to_str()
                    .unwrap(),
            );
            std::fs::write(&path, bytes).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            path
        }

        fn elf(&self, relative: &str, synth: Synth) -> PathBuf {
            self.file(relative, &synth.bytes(), 0o755)
        }

        fn link(&self, relative: &str, target: impl AsRef<Path>) -> PathBuf {
            let path = self.path(relative);
            self.dir(
                path.parent()
                    .unwrap()
                    .strip_prefix(&self.root)
                    .unwrap()
                    .to_str()
                    .unwrap(),
            );
            std::os::unix::fs::symlink(target, &path).unwrap();
            path
        }

        fn trust(&self) -> Trust {
            Trust {
                uid: uid(),
                anchor: self.root.clone(),
            }
        }

        /// A host whose system namespace is `<tree>/root`.
        fn host(&self) -> Host {
            self.dir("root");
            Host {
                trust: self.trust(),
                sysroot: self.path("root"),
                nix_ld: vec![PathBuf::from(NIX_LD_LOADER)],
                fallback: vec![PathBuf::from("/run/current-system/sw/share/nix-ld/lib")],
            }
        }
    }

    fn binds(pairs: &[(&str, &Path)]) -> BTreeMap<PathBuf, PathBuf> {
        pairs
            .iter()
            .map(|(dest, source)| (PathBuf::from(dest), source.to_path_buf()))
            .collect()
    }

    #[test]
    fn verification_follows_the_chain_and_owner() {
        let t = Tree::new();
        let trust = t.trust();
        let tool = t.file("bin/tool", b"x", 0o755);
        assert_eq!(verify(&tool, &trust, Want::Executable).unwrap().path, tool);

        // Intermediate directories.
        for (dir, mode, ok) in [
            ("world", 0o777, false),
            ("tmp-like", 0o1777, false),
            ("group", 0o775, false),
            ("store", 0o1775, true),
            ("plain", 0o555, true),
        ] {
            let path = t.file(&format!("{dir}/tool"), b"x", 0o755);
            t.chmod(dir, mode);
            assert_eq!(
                verify(&path, &trust, Want::Executable).is_ok(),
                ok,
                "{dir} {mode:o}"
            );
        }
        // Even a valid link inside an untrusted directory is refused.
        t.link("world/link", &tool);
        assert!(verify(&t.path("world/link"), &trust, Want::Executable).is_err());

        // Targets.
        for (name, mode) in [("gw", 0o775), ("ow", 0o757)] {
            let path = t.file(&format!("bin/{name}"), b"x", mode);
            assert!(verify(&path, &trust, Want::File).is_err(), "{name}");
        }
        let library = t.file("bin/libgcc_s.so.1", b"x", 0o444);
        assert!(verify(&library, &trust, Want::File).is_ok());
        assert!(verify(&library, &trust, Want::Executable).is_err());
        assert!(verify(&t.path("bin"), &trust, Want::File).is_err());
        assert!(verify(&tool, &trust, Want::Dir).is_err());
        assert!(verify(&t.path("bin"), &trust, Want::Dir).is_ok());

        // Links: relative, absolute, dangling, loops and hop limit.
        t.link("rel", "bin");
        assert_eq!(
            verify(&t.path("rel/tool"), &trust, Want::Executable)
                .unwrap()
                .path,
            tool
        );
        t.link("abs", &tool);
        assert_eq!(
            verify(&t.path("abs"), &trust, Want::File).unwrap().path,
            tool
        );
        t.link("dangling", t.path("bin/none"));
        assert!(verify(&t.path("dangling"), &trust, Want::File).is_err());
        t.link("loop-a", "loop-b");
        t.link("loop-b", "loop-a");
        assert!(verify(&t.path("loop-a"), &trust, Want::File).is_err());
        let mut target = tool.clone();
        for hop in 0..=MAX_SYMLINK_HOPS {
            target = t.link(&format!("hops/{hop}"), &target);
        }
        assert!(verify(&target, &trust, Want::File).is_err(), "41 hops");
        assert!(
            verify(&t.path("hops/39"), &trust, Want::File).is_ok(),
            "40 hops"
        );

        // Ownership.
        let stranger = Trust {
            uid: uid().wrapping_add(1),
            anchor: t.root.clone(),
        };
        assert!(verify(&tool, &stranger, Want::Executable).is_err());
        if uid() != 0 {
            assert!(verify(&tool, &Trust::root(), Want::Executable).is_err());
            assert!(verify(&library, &Trust::root(), Want::File).is_err());
        }
    }

    #[test]
    fn bwrap_discovery_fails_closed_on_an_invalid_candidate() {
        let t = Tree::new();
        let trust = t.trust();
        let bad = t.file("bad/bwrap", b"x", 0o775);
        let good = t.file("good/bwrap", b"x", 0o755);
        let on_path = t.file("path/bwrap", b"x", 0o755);
        let search = OsString::from(t.path("path"));
        let error = discover_bwrap_in(
            &[t.path("missing/bwrap"), bad.clone(), good.clone()],
            Some(&search),
            &trust,
        )
        .unwrap_err();
        assert!(
            format!("{error:#}").contains(bad.to_str().unwrap()),
            "{error:#}"
        );

        // A dangling fixed candidate exists and therefore also refuses.
        let dangling = t.link("dangling/bwrap", t.path("nowhere"));
        assert!(discover_bwrap_in(&[dangling, good.clone()], Some(&search), &trust).is_err());

        let found = discover_bwrap_in(
            &[t.path("missing/bwrap"), good.clone()],
            Some(&search),
            &trust,
        )
        .unwrap();
        assert_eq!(found.path, good);
        let found = discover_bwrap_in(&[t.path("missing/bwrap")], Some(&search), &trust).unwrap();
        assert_eq!(found.path, on_path);
        assert!(discover_bwrap_in(&[t.path("missing/bwrap")], None, &trust).is_err());
    }

    #[test]
    fn bwrap_discovery_skips_untrusted_path_entries() {
        let t = Tree::new();
        let trust = t.trust();
        t.file("world/bwrap", b"x", 0o755);
        t.chmod("world", 0o777);
        t.file("writable/bwrap", b"x", 0o775);
        let good = t.file("good/bwrap", b"x", 0o755);
        let search = std::env::join_paths([
            PathBuf::new(),
            PathBuf::from("relative/dir"),
            t.path("world"),
            t.path("absent"),
            t.path("writable"),
            t.path("good"),
        ])
        .unwrap();
        let found = discover_bwrap_in(&[t.path("none/bwrap")], Some(&search), &trust).unwrap();
        assert_eq!(found.path, good);
        let only_bad = std::env::join_paths([t.path("world"), t.path("writable")]).unwrap();
        assert!(discover_bwrap_in(&[], Some(&only_bad), &trust).is_err());
    }

    #[test]
    fn origin_paths_and_transitive_needs_resolve() {
        let t = Tree::new();
        let host = t.host();
        let zlib = t.elf(
            "root/nix/store/zzz-zlib/lib/libz.so.1",
            Synth::native().soname("libz.so.1"),
        );
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .needs(&["libbaku.so"])
                .runpath("$ORIGIN/../lib"),
        );
        let libbaku = t.elf(
            "app/lib/libbaku.so",
            Synth::native()
                .soname("libbaku.so")
                .needs(&["libfoo.so.1"])
                .runpath("$ORIGIN:$ORIGIN/lib/sub"),
        );
        t.elf(
            "app/lib/lib/sub/libfoo.so.1",
            Synth::native()
                .needs(&["libbar.so.2"])
                .runpath("${ORIGIN}/../../plugins"),
        );
        let bar = t.elf(
            "app/lib/plugins/libbar.so.2",
            Synth::native()
                .needs(&["libz.so.1"])
                .runpath("/nix/store/zzz-zlib/lib"),
        );
        let app = t.path("app/lib");
        let roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::new(&libbaku, "/app/lib/libbaku.so"),
        ];
        let plan = RuntimePlan::resolve(&host, &roots, Some(&app), Device::Cpu).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/nix/store/zzz-zlib/lib/libz.so.1", &zlib)])
        );
        assert!(!plan.use_syslib);

        // The walk really reaches the end of the $ORIGIN chain.
        std::fs::remove_file(&bar).unwrap();
        let error = RuntimePlan::resolve(&host, &roots, Some(&app), Device::Cpu).unwrap_err();
        assert!(format!("{error:#}").contains("libbar.so.2"), "{error:#}");
    }

    #[test]
    fn rpath_is_inherited_but_runpath_is_not() {
        let t = Tree::new();
        let host = t.host();
        let one = t.elf(
            "root/opt/a/libone.so.1",
            Synth::native().needs(&["libtwo.so.1"]),
        );
        let two = t.elf("root/opt/a/libtwo.so.1", Synth::native());
        let resolve = |synth: Synth| {
            let program = t.elf("app/bin/ba-daemon", synth);
            let result = RuntimePlan::resolve(
                &host,
                &[Root::new(&program, "/app/bin/ba-daemon")],
                None,
                Device::Cpu,
            );
            std::fs::remove_file(program).unwrap();
            result
        };

        let plan = resolve(Synth::native().needs(&["libone.so.1"]).rpath("/opt/a")).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/opt/a/libone.so.1", &one), ("/opt/a/libtwo.so.1", &two)])
        );

        let error = resolve(Synth::native().needs(&["libone.so.1"]).runpath("/opt/a")).unwrap_err();
        assert!(format!("{error:#}").contains("libtwo.so.1"), "{error:#}");

        // An object with its own DT_RUNPATH stops inheriting DT_RPATH.
        std::fs::remove_file(&one).unwrap();
        t.elf(
            "root/opt/a/libone.so.1",
            Synth::native()
                .needs(&["libtwo.so.1"])
                .runpath("/opt/empty"),
        );
        let error = resolve(Synth::native().needs(&["libone.so.1"]).rpath("/opt/a")).unwrap_err();
        assert!(format!("{error:#}").contains("libtwo.so.1"), "{error:#}");
    }

    #[test]
    fn closure_binds_single_files_never_store_roots() {
        let t = Tree::new();
        let host = t.host();
        let foo = t.elf(
            "root/nix/store/aaa-pkg/lib/libfoo.so.1",
            Synth::native().soname("libfoo.so.1"),
        );
        t.file("root/nix/store/aaa-pkg/lib/libunused.so.1", b"x", 0o444);
        t.file("root/nix/store/aaa-pkg/bin/sh", b"x", 0o555);
        t.file("root/nix/store/bbb-python/bin/python3", b"x", 0o555);
        t.chmod("root/nix/store", 0o1775);
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .needs(&["libfoo.so.1"])
                .runpath("/nix/store/aaa-pkg/lib"),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/nix/store/aaa-pkg/lib/libfoo.so.1", &foo)])
        );
        for (dest, source) in &plan.file_binds {
            assert!(
                source.is_file(),
                "{} is not a single file",
                source.display()
            );
            assert!(!dest.ends_with("sh") && !dest.to_string_lossy().contains("/bin/"));
        }
    }

    #[test]
    fn closure_rejects_untrusted_dependencies() {
        let t = Tree::new();
        let host = t.host();
        t.file(
            "root/opt/open/libopen.so.1",
            &Synth::native().bytes(),
            0o755,
        );
        t.chmod("root/opt/open", 0o777);
        t.file("root/opt/lib/libgw.so.1", &Synth::native().bytes(), 0o664);
        for (needed, dir) in [("libopen.so.1", "/opt/open"), ("libgw.so.1", "/opt/lib")] {
            let program = t.elf(
                "app/bin/ba-daemon",
                Synth::native().needs(&[needed]).runpath(dir),
            );
            assert!(
                RuntimePlan::resolve(
                    &host,
                    &[Root::new(&program, "/app/bin/ba-daemon")],
                    None,
                    Device::Cpu
                )
                .is_err(),
                "{needed}"
            );
            std::fs::remove_file(program).unwrap();
        }
    }

    #[test]
    fn closure_rejects_forbidden_and_conflicting_destinations() {
        let t = Tree::new();
        let host = t.host();
        let a = t.file("root/opt/x/liba.so", b"a", 0o444);
        let b = t.file("root/opt/x/libb.so", b"b", 0o444);
        let mut closure = Closure::new(&host, None, &[]);
        for dest in [
            "/run/x.so",
            "/var/run/x.so",
            "/home/user/x.so",
            "/root/x.so",
            "/app/lib/x.so",
            "/app/bin/x",
            "/app/syslib/nested/x.so",
            "/app/other.so",
            "/proc/x",
            "/tmp/x.so",
            "/jobs/x.so",
            "relative.so",
            "/opt/../etc/x.so",
            "/",
        ] {
            assert!(closure.insert_bind(Path::new(dest), &a).is_err(), "{dest}");
        }
        assert!(
            closure
                .insert_bind(Path::new("/opt/x/libq.so"), &a)
                .unwrap()
        );
        assert!(
            !closure
                .insert_bind(Path::new("/opt/x/libq.so"), &a)
                .unwrap()
        );
        assert!(
            closure
                .insert_bind(Path::new("/opt/x/libq.so"), &b)
                .is_err()
        );
        assert!(
            closure
                .insert_bind(Path::new("/opt/x/libq.so/inner"), &a)
                .is_err()
        );
        assert!(closure.insert_bind(Path::new("/opt/x"), &a).is_err());
        assert!(
            closure
                .insert_bind(Path::new("/app/syslib/liba.so"), &a)
                .unwrap()
        );

        // A search hit under /run lands in /app/syslib instead.
        let sw = t.elf("root/run/current-system/sw/lib/libsw.so.1", Synth::native());
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .needs(&["libsw.so.1"])
                .runpath("/run/current-system/sw/lib"),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(plan.file_binds, binds(&[("/app/syslib/libsw.so.1", &sw)]));
        assert!(plan.use_syslib);
        let mut args = Vec::new();
        push_runtime_args(&mut args, &plan).unwrap();
        assert!(args.windows(3).any(|bind| bind[0] == "--ro-bind"
            && bind[1] == sw.as_os_str()
            && bind[2] == "/app/syslib/libsw.so.1"));
    }

    #[test]
    fn runtime_root_links_must_stay_inside() {
        let t = Tree::new();
        let host = t.host();
        let outside = t.elf("outside/libfoo.so.1", Synth::native());
        t.elf("app/lib/libbaku.so", Synth::native());
        t.dir("app/lib/5.3");
        t.link("app/lib/libfoo.so.1", &outside);
        let program = t.elf("app/bin/ba-daemon", Synth::native().needs(&["libfoo.so.1"]));
        let app = t.path("app/lib");
        let error = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            Some(&app),
            Device::Cpu,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("escapes"), "{error:#}");

        // An in-tree link is fine.
        std::fs::remove_file(t.path("app/lib/libfoo.so.1")).unwrap();
        let inside = t.elf("app/lib/lib/libfoo.so.1.2", Synth::native());
        t.link("app/lib/libfoo.so.1", "lib/libfoo.so.1.2");
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            Some(&app),
            Device::Cpu,
        )
        .unwrap();
        assert!(plan.file_binds.is_empty());
        assert!(inside.is_file());

        // A Nix-packaged runtime may link bundled libraries (such as
        // `libvulkan.so.1`) into a separate verified root-owned store package.
        let vulkan_real = t.elf(
            "root/nix/store/vvv-vulkan/lib/libvulkan.so.1.4.304",
            Synth::native()
                .soname("libvulkan.so.1")
                .needs(&["libvkdep.so.1"])
                .runpath("/nix/store/ddd-vkdep/lib"),
        );
        let vulkan_link = t.link(
            "root/nix/store/vvv-vulkan/lib/libvulkan.so.1",
            "libvulkan.so.1.4.304",
        );
        let vkdep = t.elf(
            "root/nix/store/ddd-vkdep/lib/libvkdep.so.1",
            Synth::native().soname("libvkdep.so.1"),
        );
        t.link("app/lib/lib/libvulkan.so.1", &vulkan_link);
        let with_vulkan = t.elf(
            "app/bin/ba-daemon-vk",
            Synth::native().needs(&["libvulkan.so.1"]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&with_vulkan, "/app/bin/ba-daemon")],
            Some(&app),
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/nix/store/vvv-vulkan/lib/libvulkan.so.1", &vulkan_real),
                ("/nix/store/ddd-vkdep/lib/libvkdep.so.1", &vkdep),
            ])
        );

        // An external store link whose target is writable/untrusted still fails closed.
        let bad_target = t.file(
            "root/nix/store/bad/libbad.so.1",
            &Synth::native().bytes(),
            0o666,
        );
        t.link("app/lib/lib/libbad.so.1", &bad_target);
        let with_bad = t.elf(
            "app/bin/ba-daemon-bad",
            Synth::native().needs(&["libbad.so.1"]),
        );
        assert!(
            RuntimePlan::resolve(
                &host,
                &[Root::new(&with_bad, "/app/bin/ba-daemon")],
                Some(&app),
                Device::Cpu,
            )
            .is_err()
        );

        // A directory symlink inside `/app/lib` (e.g. `/app/lib/ext ->
        // /nix/store/.../lib`) resolves individual files inside the target
        // directory and preserves the searched `/app/lib/ext` `$ORIGIN`.
        let ext_real = t.elf(
            "root/nix/store/eee-ext/lib/libext.so.1.0",
            Synth::native()
                .soname("libext.so.1")
                .needs(&["libbundled.so.1"])
                .runpath("$ORIGIN/private"),
        );
        t.link("root/nix/store/eee-ext/lib/libext.so.1", "libext.so.1.0");
        let ext_priv = t.elf(
            "root/nix/store/eee-ext/lib/private/libbundled.so.1",
            Synth::native().soname("libbundled.so.1"),
        );
        t.link("app/lib/ext", t.path("root/nix/store/eee-ext/lib"));
        let with_ext_dir = t.elf(
            "app/bin/ba-daemon-ext",
            Synth::native()
                .needs(&["libext.so.1"])
                .runpath("/app/lib/ext"),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&with_ext_dir, "/app/bin/ba-daemon")],
            Some(&app),
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/nix/store/eee-ext/lib/libext.so.1", &ext_real),
                ("/nix/store/eee-ext/lib/private/libbundled.so.1", &ext_priv),
            ])
        );

        // libbaku.so itself may not escape either.
        std::fs::remove_file(t.path("app/lib/libbaku.so")).unwrap();
        t.link("app/lib/libbaku.so", &outside);
        assert!(check_lib(&app).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    const LOADER: &str = "ld-linux-x86-64.so.2";
    #[cfg(target_arch = "aarch64")]
    const LOADER: &str = "ld-linux-aarch64.so.1";

    #[test]
    fn nix_ld_interpreter_is_replaced_by_the_real_loader() {
        let t = Tree::new();
        let host = t.host();
        let shim = t.file("root/nix/store/sss-nix-ld/libexec/nix-ld", b"shim", 0o555);
        t.link(&format!("root/lib64/{LOADER}"), &shim);
        let loader = t.elf(
            &format!("root/nix/store/ggg-glibc/lib/{LOADER}"),
            Synth::native().soname(LOADER),
        );
        t.link("root/run/current-system/sw/share/nix-ld/lib/ld.so", &loader);
        let libc = t.elf(
            "root/nix/store/ggg-glibc/lib/libc.so.6",
            Synth::native().soname("libc.so.6").needs(&[LOADER]),
        );
        let stdcpp = t.elf(
            "root/nix/store/ccc-gcc/lib/libstdc++.so.6",
            Synth::native()
                .needs(&["libgcc_s.so.1", "libc.so.6"])
                .runpath("/nix/store/ccc-gcc/lib:/nix/store/ggg-glibc/lib"),
        );
        let gcc = t.file(
            "root/nix/store/ccc-gcc/lib/libgcc_s.so.1",
            &Synth::native().bytes(),
            0o444,
        );
        t.link(
            "root/run/current-system/sw/share/nix-ld/lib/libstdc++.so.6",
            &stdcpp,
        );
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native().interp(&format!("/lib64/{LOADER}")).needs(&[
                "libc.so.6",
                "libstdc++.so.6",
                LOADER,
            ]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        let interp = format!("/lib64/{LOADER}");
        assert_eq!(
            plan,
            RuntimePlan {
                fhs_usr: false,
                suppress_lib: false,
                suppress_lib64: true,
                file_binds: binds(&[
                    (&interp, &loader),
                    ("/app/syslib/libc.so.6", &libc),
                    ("/app/syslib/libstdc++.so.6", &stdcpp),
                    ("/nix/store/ccc-gcc/lib/libgcc_s.so.1", &gcc),
                ]),
                use_syslib: true,
            }
        );

        // Without a real loader the shim cannot be replaced: refuse.
        std::fs::remove_file(t.path("root/run/current-system/sw/share/nix-ld/lib/ld.so")).unwrap();
        assert!(
            RuntimePlan::resolve(
                &host,
                &[Root::new(&program, "/app/bin/ba-daemon")],
                None,
                Device::Cpu
            )
            .is_err()
        );
    }

    #[test]
    fn fhs_layout_needs_no_extra_binds() {
        let t = Tree::new();
        let host = t.host();
        t.elf(
            &format!("root/usr/lib/{LOADER}"),
            Synth::native().soname(LOADER),
        );
        t.link("root/lib64", "usr/lib");
        t.elf(
            "root/usr/lib/libc.so.6",
            Synth::native().soname("libc.so.6").needs(&[LOADER]),
        );
        t.elf(
            "root/usr/lib/libm.so.6",
            Synth::native().needs(&["libc.so.6"]),
        );
        // A 32-bit copy first in the search order is skipped like ld.so does.
        let mut old = Synth::native();
        old.class = 1;
        t.elf("root/usr/lib/libold.so.1", old);
        t.elf("root/usr/lib64/libold.so.1", Synth::native());
        t.file("root/etc/ld.so.cache", b"cache", 0o644);
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native().interp(&format!("/lib64/{LOADER}")).needs(&[
                "libc.so.6",
                "libm.so.6",
                "libold.so.1",
                "libvendor.so.1",
            ]),
        );
        let roots = [Root::new(&program, "/app/bin/ba-daemon")];
        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Cpu).unwrap();
        assert_eq!(
            plan,
            RuntimePlan {
                fhs_usr: true,
                ..RuntimePlan::default()
            }
        );

        // A mixed layout: an FHS name pointing out of the mounted trees is
        // bound as one verified file where the loader still finds it.
        let vendor = t.elf("root/opt/vendor/libvendor.so.1", Synth::native());
        t.link("root/usr/lib/libvendor.so.1", &vendor);
        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Cpu).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/app/syslib/libvendor.so.1", &vendor)])
        );

        // Without ld.so.cache an unresolved name is refused.
        std::fs::remove_file(t.path("root/usr/lib/libvendor.so.1")).unwrap();
        std::fs::remove_file(t.path("root/etc/ld.so.cache")).unwrap();
        let error = RuntimePlan::resolve(&host, &roots, None, Device::Cpu).unwrap_err();
        assert!(format!("{error:#}").contains("libvendor.so.1"), "{error:#}");
    }

    #[test]
    fn non_fhs_interpreter_is_bound_at_its_own_path() {
        let t = Tree::new();
        let host = t.host();
        let interp = "/gnu/store/ggg-glibc-2.41/lib/ld-linux.so";
        let loader = t.elf(&format!("root{interp}"), Synth::native().soname(LOADER));
        let libc = t.elf(
            "root/gnu/store/ggg-glibc-2.41/lib/libc.so.6",
            Synth::native().soname("libc.so.6"),
        );
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .interp(interp)
                .runpath("/gnu/store/ggg-glibc-2.41/lib")
                .needs(&["libc.so.6"]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                (interp, &loader),
                ("/gnu/store/ggg-glibc-2.41/lib/libc.so.6", &libc)
            ])
        );
        assert!(!plan.suppress_lib && !plan.suppress_lib64 && !plan.fhs_usr && !plan.use_syslib);

        // Without DT_RUNPATH pointing at the interpreter's directory (e.g., a
        // relocated loader), libc is placed in `/app/syslib` so LD_LIBRARY_PATH
        // reaches it regardless of compiled-in default search paths.
        let relocated = t.elf(
            "app/bin/relocated",
            Synth::native().interp(interp).needs(&["libc.so.6"]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&relocated, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[(interp, &loader), ("/app/syslib/libc.so.6", &libc)])
        );
        assert!(plan.use_syslib);
    }

    #[test]
    fn nvidia_files_are_bound_individually_for_nvidia_lanes_only() {
        let t = Tree::new();
        let host = t.host();
        let lib = "root/nix/store/ddd-graphics-drivers/lib";
        let cuda = t.elf(&format!("{lib}/libcuda.so.1"), Synth::native());
        let optix = t.elf(&format!("{lib}/libnvoptix.so.1"), Synth::native());
        let rtcore = t.elf(
            &format!("{lib}/libnvidia-rtcore.so.580.196.07"),
            Synth::native(),
        );
        let gpucomp = t.elf(
            &format!("{lib}/libnvidia-gpucomp.so.580.196.07"),
            Synth::native(),
        );
        let glvkspirv = t.elf(
            &format!("{lib}/libnvidia-glvkspirv.so.580.196.07"),
            Synth::native(),
        );
        let models = t.file(&format!("{lib}/nvoptix.bin"), b"models", 0o444);
        let glx = t.elf(
            "root/nix/store/eee-nvidia/lib/libGLX_nvidia.so.0",
            Synth::native(),
        );
        let icd = t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/nvidia_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/eee-nvidia/lib/libGLX_nvidia.so.0"}}"#,
            0o444,
        );
        // A dangling optional NVIDIA manifest alongside a valid one must be
        // skipped rather than aborting CUDA/OptiX resolution.
        t.link(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/nvidia_icd.json",
            t.path("root/nix/store/missing-nvidia/nvidia_icd.json"),
        );
        t.file(
            "root/nix/store/ddd-graphics-drivers/lib/libamdhip64.so",
            b"x",
            0o444,
        );
        t.file(
            "root/nix/store/ddd-graphics-drivers/lib/libnvidia-rtcore.so.bad",
            b"x",
            0o444,
        );
        t.link(
            "root/run/opengl-driver",
            t.path("root/nix/store/ddd-graphics-drivers"),
        );
        let program = t.elf("app/bin/ba-daemon", Synth::native());
        let roots = [Root::new(&program, "/app/bin/ba-daemon")];

        let cpu = RuntimePlan::resolve(&host, &roots, None, Device::Cpu).unwrap();
        assert!(cpu.file_binds.is_empty());

        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Optix).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/app/syslib/libcuda.so.1", &cuda),
                ("/app/syslib/libnvidia-glvkspirv.so.580.196.07", &glvkspirv),
                ("/app/syslib/libnvidia-gpucomp.so.580.196.07", &gpucomp),
                ("/app/syslib/libnvidia-rtcore.so.580.196.07", &rtcore),
                ("/app/syslib/libnvoptix.so.1", &optix),
                ("/app/syslib/nvoptix.bin", &models),
                ("/etc/vulkan/icd.d/nvidia_icd.x86_64.json", &icd),
                ("/nix/store/eee-nvidia/lib/libGLX_nvidia.so.0", &glx),
                (NVOPTIX_MODELS, &models),
            ])
        );
        let cuda_plan = RuntimePlan::resolve(&host, &roots, None, Device::Cuda).unwrap();
        assert!(!cuda_plan.file_binds.contains_key(Path::new(NVOPTIX_MODELS)));
        assert!(cuda_plan.use_syslib);
        assert!(
            plan.file_binds
                .keys()
                .chain(cuda_plan.file_binds.keys())
                .all(|dest| !dest.starts_with("/run") && !dest.to_string_lossy().contains("hip"))
        );

        // An NVIDIA ICD referencing `/run/opengl-driver/lib/libGLX_nvidia.so.0`
        // relocates to `/app/syslib` and preserves `$ORIGIN` host origin.
        let driver_glsi = t.elf(
            &format!("{lib}/libnvidia-glsi.so.580.196.07"),
            Synth::native().soname("libnvidia-glsi.so.580.196.07"),
        );
        let driver_glx = t.elf(
            &format!("{lib}/libGLX_nvidia.so.0"),
            Synth::native()
                .soname("libGLX_nvidia.so.0")
                .needs(&["libnvidia-glsi.so.580.196.07"])
                .runpath("$ORIGIN"),
        );
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/nvidia_icd.x86_64.json",
            0o644,
        );
        std::fs::write(
            &icd,
            br#"{"ICD":{"library_path":"/run/opengl-driver/lib/libGLX_nvidia.so.0"}}"#,
        )
        .unwrap();
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/nvidia_icd.x86_64.json",
            0o444,
        );
        let relocated_cuda = RuntimePlan::resolve(&host, &roots, None, Device::Cuda).unwrap();
        assert_eq!(
            relocated_cuda
                .file_binds
                .get(Path::new("/app/syslib/libGLX_nvidia.so.0")),
            Some(&driver_glx)
        );
        assert_eq!(
            relocated_cuda
                .file_binds
                .get(Path::new("/app/syslib/libnvidia-glsi.so.580.196.07")),
            Some(&driver_glsi)
        );
        assert!(
            relocated_cuda
                .file_binds
                .keys()
                .all(|dest| !dest.starts_with("/run"))
        );
    }

    #[test]
    fn amd_hip_files_are_bound_individually_for_hip_lane_only() {
        let t = Tree::new();
        let host = t.host();
        t.dir("root/nix/store");
        t.chmod("root/nix/store", 0o1775);

        let amdgpu_ids = t.file(
            "root/nix/store/lll-libdrm/share/libdrm/amdgpu.ids",
            b"73BF, C1, AMD Radeon RX 6900 XT\n",
            0o444,
        );
        let libdrm_amdgpu = t.elf(
            "root/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1.134.0",
            Synth::native().soname("libdrm_amdgpu.so.1"),
        );
        t.link(
            "root/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1",
            "libdrm_amdgpu.so.1.134.0",
        );
        let radv = t.elf(
            "root/nix/store/mmm-mesa/lib/libvulkan_radeon.so",
            Synth::native()
                .soname("libvulkan_radeon.so")
                .needs(&["libdrm_amdgpu.so.1"])
                .runpath("/nix/store/lll-libdrm/lib"),
        );
        // Unrelated store binaries and other ICDs must never be exposed.
        t.file("root/nix/store/mmm-mesa/bin/sh", b"x", 0o555);
        t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/intel_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/mmm-mesa/lib/libvulkan_intel.so"}}"#,
            0o444,
        );
        let radeon_icd = t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/mmm-mesa/lib/libvulkan_radeon.so"}}"#,
            0o444,
        );
        t.link(
            "root/run/opengl-driver",
            t.path("root/nix/store/ddd-graphics-drivers"),
        );

        let hsa = t.elf(
            "root/nix/store/hhh-rocm/lib/libhsa-runtime64.so.1",
            Synth::native()
                .soname("libhsa-runtime64.so.1")
                .needs(&["libdrm_amdgpu.so.1"])
                .runpath("/nix/store/lll-libdrm/lib"),
        );
        let hip = t.elf(
            "root/nix/store/ccc-clr/lib/libamdhip64.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["libhsa-runtime64.so.1"])
                .runpath("/nix/store/hhh-rocm/lib"),
        );
        let program = t.elf("app/bin/ba-daemon", Synth::native());
        let cpu_roots = [Root::new(&program, "/app/bin/ba-daemon")];
        let hip_roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::hip(&hip, None),
        ];

        // CPU lane must NOT bind Radeon Vulkan ICDs or amdgpu.ids.
        let cpu = RuntimePlan::resolve(&host, &cpu_roots, None, Device::Cpu).unwrap();
        assert!(cpu.file_binds.is_empty());

        // HIP lane binds the verified Radeon ICD, its ELF closure, HIP's ELF
        // closure, and amdgpu.ids one file at a time with zero store-root exposure.
        let plan = RuntimePlan::resolve(&host, &hip_roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/etc/vulkan/icd.d/radeon_icd.x86_64.json", &radeon_icd),
                ("/nix/store/hhh-rocm/lib/libhsa-runtime64.so.1", &hsa),
                (
                    "/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1",
                    &libdrm_amdgpu
                ),
                ("/nix/store/lll-libdrm/share/libdrm/amdgpu.ids", &amdgpu_ids),
                ("/nix/store/mmm-mesa/lib/libvulkan_radeon.so", &radv),
                (AMDGPU_IDS, &amdgpu_ids),
            ])
        );
        for (dest, source) in &plan.file_binds {
            assert!(source.is_file(), "{}", source.display());
            assert!(!dest.starts_with("/run"));
            assert!(!dest.to_string_lossy().contains("intel"));
            assert!(!dest.to_string_lossy().contains("/bin/"));
        }

        // `/run/opengl-driver/share/libdrm/amdgpu.ids` also works when present.
        let driver_ids = t.file(
            "root/nix/store/ddd-graphics-drivers/share/libdrm/amdgpu.ids",
            b"73BF, C1, Driver IDS\n",
            0o444,
        );
        let plan_with_driver_ids =
            RuntimePlan::resolve(&host, &hip_roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan_with_driver_ids.file_binds.get(Path::new(AMDGPU_IDS)),
            Some(&driver_ids)
        );
        assert_eq!(
            plan_with_driver_ids
                .file_binds
                .get(Path::new("/nix/store/lll-libdrm/share/libdrm/amdgpu.ids")),
            Some(&amdgpu_ids)
        );
    }

    #[test]
    fn tampered_radeon_icd_or_amdgpu_ids_fail_closed() {
        let t = Tree::new();
        let host = t.host();
        let amdgpu_ids = t.file(
            "root/nix/store/lll-libdrm/share/libdrm/amdgpu.ids",
            b"73BF, C1, AMD\n",
            0o444,
        );
        t.elf(
            "root/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1",
            Synth::native().soname("libdrm_amdgpu.so.1"),
        );
        t.elf(
            "root/nix/store/mmm-mesa/lib/libvulkan_radeon.so",
            Synth::native()
                .soname("libvulkan_radeon.so")
                .needs(&["libdrm_amdgpu.so.1"])
                .runpath("/nix/store/lll-libdrm/lib"),
        );
        let radeon_icd = t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/mmm-mesa/lib/libvulkan_radeon.so"}}"#,
            0o444,
        );
        t.link(
            "root/run/opengl-driver",
            t.path("root/nix/store/ddd-graphics-drivers"),
        );
        let program = t.elf("app/bin/ba-daemon", Synth::native());
        let roots = [Root::new(&program, "/app/bin/ba-daemon")];

        // Baseline succeeds.
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_ok());

        // Writable Radeon ICD manifest fails closed.
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o664,
        );
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o444,
        );

        // Writable ICD library target fails closed.
        t.chmod("root/nix/store/mmm-mesa/lib/libvulkan_radeon.so", 0o777);
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());
        t.chmod("root/nix/store/mmm-mesa/lib/libvulkan_radeon.so", 0o755);

        // Writable amdgpu.ids under libdrm prefix fails closed.
        t.chmod("root/nix/store/lll-libdrm/share/libdrm/amdgpu.ids", 0o666);
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());
        t.chmod("root/nix/store/lll-libdrm/share/libdrm/amdgpu.ids", 0o444);

        // Writable amdgpu.ids under /run/opengl-driver fails closed.
        let driver_ids = t.file(
            "root/nix/store/ddd-graphics-drivers/share/libdrm/amdgpu.ids",
            b"tampered",
            0o666,
        );
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());
        std::fs::remove_file(&driver_ids).unwrap();

        // Reserved absolute ICD library_path (cannot be bound in place) fails closed.
        t.elf(
            "root/nix/store/ddd-graphics-drivers/lib/libvulkan_radeon.so",
            Synth::native().soname("libvulkan_radeon.so"),
        );
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o644,
        );
        std::fs::write(
            &radeon_icd,
            br#"{"ICD":{"library_path":"/run/opengl-driver/lib/libvulkan_radeon.so"}}"#,
        )
        .unwrap();
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o444,
        );
        let reserved_err = RuntimePlan::resolve(&host, &roots, None, Device::Hip).unwrap_err();
        assert!(
            format!("{reserved_err:#}").contains("cannot be bound in place"),
            "{reserved_err:#}"
        );

        // Malformed Radeon ICD manifest fails closed.
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o644,
        );
        std::fs::write(&radeon_icd, b"not json").unwrap();
        t.chmod(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            0o444,
        );
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());

        // CPU lane stays unaffected even when HIP driver files are broken.
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Cpu).is_ok());
        assert!(amdgpu_ids.is_file());
    }

    #[test]
    fn relocated_hip_runtime_preserves_host_origin_and_models_rocm_lib() {
        let t = Tree::new();
        let host = t.host();
        let program = t.elf("app/bin/ba-daemon", Synth::native());

        // Non-FHS relocated HIP runtime keeps its canonical host parent as
        // `host_origin` so `$ORIGIN` RUNPATH siblings bind into `/app/syslib`.
        let hsa = t.elf(
            "root/nix/store/ccc-clr/lib/libhsa-runtime64.so.1",
            Synth::native()
                .soname("libhsa-runtime64.so.1")
                .needs(&["libamd_comgr.so.2"])
                .runpath("$ORIGIN/private"),
        );
        let comgr = t.elf(
            "root/nix/store/ccc-clr/lib/private/libamd_comgr.so.2",
            Synth::native().soname("libamd_comgr.so.2"),
        );
        let hip = t.elf(
            "root/nix/store/ccc-clr/lib/libamdhip64.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["libhsa-runtime64.so.1"])
                .runpath("$ORIGIN"),
        );
        let roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::hip(&hip, None),
        ];
        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/app/syslib/libamd_comgr.so.2", &comgr),
                ("/app/syslib/libhsa-runtime64.so.1", &hsa),
            ])
        );
        assert!(plan.use_syslib);

        // Untrusted `$ORIGIN` sibling fails closed.
        t.chmod("root/nix/store/ccc-clr/lib/libhsa-runtime64.so.1", 0o666);
        assert!(RuntimePlan::resolve(&host, &roots, None, Device::Hip).is_err());
        t.chmod("root/nix/store/ccc-clr/lib/libhsa-runtime64.so.1", 0o755);

        // FHS ROCm `/opt/rocm-7.2/lib` mounted at `/opt/rocm/lib` resolves
        // verified siblings without failing or double-binding.
        let rocm_hsa = t.elf(
            "root/opt/rocm-7.2/lib/libhsa-runtime64.so.1.14.0",
            Synth::native().soname("libhsa-runtime64.so.1"),
        );
        t.link(
            "root/opt/rocm-7.2/lib/libhsa-runtime64.so.1",
            "libhsa-runtime64.so.1.14.0",
        );
        t.elf(
            "root/opt/rocm-7.2/lib/libamd_comgr.so.2",
            Synth::native()
                .soname("libamd_comgr.so.2")
                .needs(&["libhelper.so.1"])
                .runpath("$ORIGIN"),
        );
        t.elf(
            "root/opt/rocm-7.2/lib/libhelper.so.1",
            Synth::native().soname("libhelper.so.1"),
        );
        let rocm_hip = t.elf(
            "root/opt/rocm-7.2/lib/libamdhip64.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["libhsa-runtime64.so.1", "libamd_comgr.so.2"])
                .runpath("$ORIGIN"),
        );
        let rocm_roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::hip(&rocm_hip, rocm_hip.parent()),
        ];
        let plan = RuntimePlan::resolve(&host, &rocm_roots, None, Device::Hip).unwrap();
        assert!(plan.file_binds.is_empty(), "{:?}", plan.file_binds);
        assert!(!plan.use_syslib);

        // `DT_RPATH = "$ORIGIN/../lib"` also resolves through `/opt/rocm/lib`
        // without double-binding.
        let rocm_hip_rpath = t.elf(
            "root/opt/rocm-7.2/lib/libamdhip64-rpath.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["libhsa-runtime64.so.1"])
                .rpath("$ORIGIN/../lib"),
        );
        let rpath_roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::hip(&rocm_hip_rpath, rocm_hip_rpath.parent()),
        ];
        let plan = RuntimePlan::resolve(&host, &rpath_roots, None, Device::Hip).unwrap();
        assert!(plan.file_binds.is_empty(), "{:?}", plan.file_binds);
        assert!(!plan.use_syslib);

        // An explicit absolute `DT_NEEDED` under `/opt/rocm-7.2/lib` respects
        // `Place::Exact` and binds the exact verified path rather than treating
        // `/opt/rocm/lib` as covering `/opt/rocm-7.2/lib`.
        let rocm_hip_exact = t.elf(
            "root/opt/rocm-7.2/lib/libamdhip64-exact.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["/opt/rocm-7.2/lib/libhsa-runtime64.so.1"]),
        );
        let exact_roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::hip(&rocm_hip_exact, rocm_hip_exact.parent()),
        ];
        let plan = RuntimePlan::resolve(&host, &exact_roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/opt/rocm-7.2/lib/libhsa-runtime64.so.1", &rocm_hsa)])
        );
        assert!(!plan.use_syslib);

        // Untrusted sibling inside `/opt/rocm-7.2/lib` still fails closed.
        t.chmod("root/opt/rocm-7.2/lib/libhelper.so.1", 0o666);
        assert!(RuntimePlan::resolve(&host, &rocm_roots, None, Device::Hip).is_err());
    }

    #[test]
    fn etc_radeon_vulkan_icd_binds_manifest_and_driver_closure() {
        let t = Tree::new();
        let host = t.host();
        let amdgpu_ids = t.file(
            "root/nix/store/lll-libdrm/share/libdrm/amdgpu.ids",
            b"73BF, C1, AMD\n",
            0o444,
        );
        let libdrm = t.elf(
            "root/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1",
            Synth::native().soname("libdrm_amdgpu.so.1"),
        );
        let radv = t.elf(
            "root/nix/store/mmm-mesa/lib/libvulkan_radeon.so",
            Synth::native()
                .soname("libvulkan_radeon.so")
                .needs(&["libdrm_amdgpu.so.1"])
                .runpath("/nix/store/lll-libdrm/lib"),
        );
        let store_icd = t.file(
            "root/nix/store/mmm-mesa/share/vulkan/icd.d/radeon_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/mmm-mesa/lib/libvulkan_radeon.so"}}"#,
            0o444,
        );
        t.link("root/etc/vulkan/icd.d/radeon_icd.x86_64.json", &store_icd);

        let program = t.elf("app/bin/ba-daemon", Synth::native());
        let roots = [Root::new(&program, "/app/bin/ba-daemon")];

        // Works even when `/run/opengl-driver` does not exist at all.
        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/etc/vulkan/icd.d/radeon_icd.x86_64.json", &store_icd),
                ("/nix/store/lll-libdrm/lib/libdrm_amdgpu.so.1", &libdrm),
                ("/nix/store/lll-libdrm/share/libdrm/amdgpu.ids", &amdgpu_ids),
                ("/nix/store/mmm-mesa/lib/libvulkan_radeon.so", &radv),
                (AMDGPU_IDS, &amdgpu_ids),
            ])
        );

        // When `/run/opengl-driver` also exists, the host `/etc/vulkan/icd.d`
        // manifest still takes precedence instead of being suppressed.
        t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/other/lib/libvulkan_radeon.so"}}"#,
            0o444,
        );
        t.link(
            "root/run/opengl-driver",
            t.path("root/nix/store/ddd-graphics-drivers"),
        );
        let plan = RuntimePlan::resolve(&host, &roots, None, Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds
                .get(Path::new("/etc/vulkan/icd.d/radeon_icd.x86_64.json")),
            Some(&store_icd)
        );
        assert_eq!(
            plan.file_binds
                .get(Path::new("/nix/store/mmm-mesa/lib/libvulkan_radeon.so")),
            Some(&radv)
        );
    }

    #[test]
    fn driver_dependencies_do_not_displace_startup_or_other_drivers() {
        let t = Tree::new();
        let host = t.host();

        // Startup depth-2 dependency on `libzstd.so.1` from prefix A.
        let startup_zstd = t.elf(
            "root/nix/store/aaa-zstd/lib/libzstd.so.1",
            Synth::native().soname("libzstd.so.1"),
        );
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .needs(&["libbaku.so"])
                .runpath("$ORIGIN/../lib"),
        );
        let libbaku = t.elf(
            "app/lib/libbaku.so",
            Synth::native()
                .soname("libbaku.so")
                .needs(&["libappdep.so.1"])
                .runpath("$ORIGIN"),
        );
        t.elf(
            "app/lib/libappdep.so.1",
            Synth::native()
                .soname("libappdep.so.1")
                .needs(&["libzstd.so.1"])
                .runpath("/nix/store/aaa-zstd/lib"),
        );

        // HIP driver needs `libzstd.so.1` (from prefix H) and a driver-only
        // SONAME `libshared.so.1` (from prefix H).
        t.elf(
            "root/nix/store/hhh-zstd/lib/libzstd.so.1",
            Synth::native().soname("libzstd.so.1"),
        );
        let hip_shared = t.elf(
            "root/nix/store/hhh-shared/lib/libshared.so.1",
            Synth::native().soname("libshared.so.1"),
        );
        let hip = t.elf(
            "root/nix/store/ccc-clr/lib/libamdhip64.so.7.2",
            Synth::native()
                .soname("libamdhip64.so.7")
                .needs(&["libzstd.so.1", "libshared.so.1"])
                .runpath("/nix/store/hhh-zstd/lib:/nix/store/hhh-shared/lib"),
        );

        // Radeon Vulkan ICD needs `libzstd.so.1` (from prefix M, depth 1) and
        // `libshared.so.1` (from prefix M).
        t.elf(
            "root/nix/store/mmm-zstd/lib/libzstd.so.1",
            Synth::native().soname("libzstd.so.1"),
        );
        let mesa_shared = t.elf(
            "root/nix/store/mmm-shared/lib/libshared.so.1",
            Synth::native().soname("libshared.so.1"),
        );
        let radv = t.elf(
            "root/nix/store/mmm-mesa/lib/libvulkan_radeon.so",
            Synth::native()
                .soname("libvulkan_radeon.so")
                .needs(&["libzstd.so.1", "libshared.so.1"])
                .runpath("/nix/store/mmm-zstd/lib:/nix/store/mmm-shared/lib"),
        );
        let radeon_icd = t.file(
            "root/nix/store/ddd-graphics-drivers/share/vulkan/icd.d/radeon_icd.x86_64.json",
            br#"{"ICD":{"library_path":"/nix/store/mmm-mesa/lib/libvulkan_radeon.so"}}"#,
            0o444,
        );
        t.link(
            "root/run/opengl-driver",
            t.path("root/nix/store/ddd-graphics-drivers"),
        );

        let app = t.path("app/lib");
        let roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::new(&libbaku, "/app/lib/libbaku.so"),
            Root::hip(&hip, None),
        ];
        let plan = RuntimePlan::resolve(&host, &roots, Some(&app), Device::Hip).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/etc/vulkan/icd.d/radeon_icd.x86_64.json", &radeon_icd),
                ("/nix/store/aaa-zstd/lib/libzstd.so.1", &startup_zstd),
                ("/nix/store/hhh-shared/lib/libshared.so.1", &hip_shared),
                ("/nix/store/mmm-mesa/lib/libvulkan_radeon.so", &radv),
                ("/nix/store/mmm-shared/lib/libshared.so.1", &mesa_shared),
            ])
        );
    }

    #[test]
    fn this_test_binary_has_a_verified_closure() {
        let exe = std::env::current_exe().unwrap();
        let plan = RuntimePlan::resolve(
            &Host::system(),
            &[Root::new(&exe, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        for (dest, source) in &plan.file_binds {
            assert!(check_dest(dest).is_ok(), "{}", dest.display());
            assert!(
                std::fs::symlink_metadata(source).unwrap().is_file(),
                "{}",
                source.display()
            );
        }
    }

    #[test]
    fn inputs_are_canonicalized_but_names_and_scenes_stay_strict() {
        let t = Tree::new();
        let daemon = t.elf("install/bin/ba-daemon", Synth::native());
        t.link("profile/bin/ba-daemon", &daemon);
        assert_eq!(
            check_program(&t.path("profile/bin/ba-daemon")).unwrap(),
            daemon
        );

        let wrapped = t.elf("install/bin/.ba-daemon-wrapped", Synth::native());
        t.link("wrapper/bin/ba-daemon", &wrapped);
        assert!(check_program(&t.path("wrapper/bin/ba-daemon")).is_err());
        assert!(check_program(&wrapped).is_err());
        let other = t.elf("install/bin/other", Synth::native());
        assert!(check_program(&other).is_err());
        t.link("named/other", &daemon);
        assert!(check_program(&t.path("named/other")).is_err());
        assert!(check_program(Path::new("bin/ba-daemon")).is_err());

        let lib = t.dir("install/lib");
        t.elf("install/lib/libbaku.so", Synth::native());
        t.dir("install/lib/5.3");
        t.link("profile/lib", &lib);
        assert_eq!(check_lib(&t.path("profile/lib")).unwrap(), lib);
        assert!(check_lib(Path::new("install/lib")).is_err());

        let scene = t.file("scene.blend", b"scene", 0o644);
        assert!(check_scene(&scene).is_ok());
        t.link("scene-link.blend", &scene);
        assert!(check_scene(&t.path("scene-link.blend")).is_err());
    }

    #[test]
    fn already_loaded_libraries_are_reused_by_downstream_objects() {
        let t = Tree::new();
        let host = t.host();
        let stdcpp = t.elf(
            "root/nix/store/ccc-gcc/lib/libstdc++.so.6",
            Synth::native().soname("libstdc++.so.6"),
        );
        let program = t.elf(
            "app/bin/ba-daemon",
            Synth::native()
                .needs(&["libbaku.so"])
                .runpath("$ORIGIN/../lib"),
        );
        let libbaku = t.elf(
            "app/lib/libbaku.so",
            Synth::native()
                .soname("libbaku.so")
                .needs(&["libstdc++.so.6", "libtbb.so.12"])
                .runpath("$ORIGIN:$ORIGIN/lib:/nix/store/ccc-gcc/lib"),
        );
        // Bundled library has only `$ORIGIN` RUNPATH, no GCC path, yet needs
        // `libstdc++.so.6` which `libbaku.so` already loaded.
        t.elf(
            "app/lib/lib/libtbb.so.12",
            Synth::native()
                .soname("libtbb.so.12")
                .needs(&["libstdc++.so.6"])
                .runpath("$ORIGIN"),
        );
        let app = t.path("app/lib");
        let roots = [
            Root::new(&program, "/app/bin/ba-daemon"),
            Root::new(&libbaku, "/app/lib/libbaku.so"),
        ];
        let plan = RuntimePlan::resolve(&host, &roots, Some(&app), Device::Cpu).unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[("/nix/store/ccc-gcc/lib/libstdc++.so.6", &stdcpp)])
        );
        assert!(!plan.use_syslib);
    }

    #[test]
    fn relocated_fallback_library_keeps_host_origin_for_transitive_needs() {
        let t = Tree::new();
        let mut host = t.host();
        host.fallback = vec![PathBuf::from("/opt/vendor/lib")];
        let foo = t.elf(
            "root/opt/vendor/lib/libfoo.so.1",
            Synth::native()
                .soname("libfoo.so.1")
                .needs(&["libbar.so.1"])
                .runpath("$ORIGIN/private"),
        );
        let bar = t.elf(
            "root/opt/vendor/lib/private/libbar.so.1",
            Synth::native()
                .soname("libbar.so.1")
                .needs(&["libbaz.so.1"])
                .runpath("${ORIGIN}/deep"),
        );
        let baz = t.elf(
            "root/opt/vendor/lib/private/deep/libbaz.so.1",
            Synth::native().soname("libbaz.so.1"),
        );
        let program = t.elf("app/bin/ba-daemon", Synth::native().needs(&["libfoo.so.1"]));
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&program, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/app/syslib/libfoo.so.1", &foo),
                ("/app/syslib/libbar.so.1", &bar),
                ("/app/syslib/libbaz.so.1", &baz),
            ])
        );
        assert!(plan.use_syslib);

        // A profile symlink into another prefix preserves the profile directory
        // for `$ORIGIN` (matching glibc `RTLD_DI_ORIGIN`), while still binding
        // the verified canonical target files.
        host.fallback = vec![PathBuf::from("/opt/profile/lib")];
        let store_foo = t.elf(
            "root/nix/store/aaa-foo/lib/libprof.so.1",
            Synth::native()
                .soname("libprof.so.1")
                .needs(&["libhelper.so.1"])
                .runpath("$ORIGIN/private"),
        );
        t.link("root/opt/profile/lib/libprof.so.1", &store_foo);
        let store_helper = t.elf(
            "root/nix/store/bbb-helper/lib/libhelper.so.1",
            Synth::native().soname("libhelper.so.1"),
        );
        t.link("root/opt/profile/lib/private/libhelper.so.1", &store_helper);
        let linked_prog = t.elf(
            "app/bin/ba-daemon-prof",
            Synth::native().needs(&["libprof.so.1"]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&linked_prog, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/app/syslib/libprof.so.1", &store_foo),
                ("/app/syslib/libhelper.so.1", &store_helper),
            ])
        );
        assert!(plan.use_syslib);

        // A directory symlink in the searched fallback path must be followed
        // before collapsing `..` in `$ORIGIN/../private` (matching glibc).
        host.fallback = vec![PathBuf::from("/opt/vendor-link/lib")];
        let rel_lib = t.elf(
            "root/opt/releases/v3/lib/libver.so.1",
            Synth::native()
                .soname("libver.so.1")
                .needs(&["libpriv.so.1"])
                .runpath("$ORIGIN/../private"),
        );
        let rel_priv = t.elf(
            "root/opt/releases/v3/private/libpriv.so.1",
            Synth::native().soname("libpriv.so.1"),
        );
        t.link(
            "root/opt/vendor-link/lib",
            t.path("root/opt/releases/v3/lib"),
        );
        let dirlink_prog = t.elf(
            "app/bin/ba-daemon-dirlink",
            Synth::native().needs(&["libver.so.1"]),
        );
        let plan = RuntimePlan::resolve(
            &host,
            &[Root::new(&dirlink_prog, "/app/bin/ba-daemon")],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(
            plan.file_binds,
            binds(&[
                ("/app/syslib/libver.so.1", &rel_lib),
                ("/app/syslib/libpriv.so.1", &rel_priv),
            ])
        );
        assert!(plan.use_syslib);
    }

    #[test]
    fn probe_cache_reprobes_when_launcher_changes_and_fails_closed() {
        use std::cell::Cell;
        let launcher = |ino| {
            ProbeOutcome::Bubblewrap(VerifiedLauncher {
                discovered: PathBuf::from("/usr/bin/bwrap"),
                path: PathBuf::from("/usr/bin/bwrap"),
                dev: 1,
                ino,
            })
        };
        let installed = Cell::new(100);
        let probes = Cell::new(0);
        let check = |launcher: &VerifiedLauncher| {
            if launcher.ino == installed.get() {
                Ok(())
            } else {
                bail!("replaced")
            }
        };
        let probe = |outcome: Result<ProbeOutcome>| {
            probes.set(probes.get() + 1);
            outcome
        };
        let cache = ProbeCache::new();
        let first = cache.get(check, || probe(Ok(launcher(100))));
        assert_eq!(first.unwrap(), launcher(100));
        // An unchanged inode reuses the cached probe.
        let cached = cache.get(check, || probe(Ok(launcher(999))));
        assert_eq!((cached.unwrap(), probes.get()), (launcher(100), 1));
        // A replaced launcher runs a fresh probe.
        installed.set(200);
        let fresh = cache.get(check, || probe(Ok(launcher(200))));
        assert_eq!((fresh.unwrap(), probes.get()), (launcher(200), 2));
        // A failing re-probe fails closed for good.
        installed.set(300);
        assert!(
            cache
                .get(check, || probe(Err(anyhow::anyhow!("refused"))))
                .is_err()
        );
        assert!(cache.get(|_| Ok(()), || probe(Ok(launcher(300)))).is_err());
        assert_eq!(probes.get(), 3);

        // A namespace denial needs no launcher and stays cached, keeping the
        // disposable container fallback.
        let denied = ProbeCache::new();
        for _ in 0..2 {
            let outcome = denied.get(
                |_| panic!("no launcher"),
                || probe(Ok(ProbeOutcome::NamespaceDenied)),
            );
            assert_eq!(outcome.unwrap(), ProbeOutcome::NamespaceDenied);
        }
        assert_eq!(probes.get(), 4);

        // Switching a profile symlink to a new generation while the old store
        // binary remains on disk must fail revalidation so the next check re-probes.
        let t = Tree::new();
        let trust = t.trust();
        let v1 = t.file("store/v1/bin/bwrap", b"v1", 0o555);
        let v2 = t.file("store/v2/bin/bwrap", b"v2", 0o555);
        let profile = t.link("profile/bin/bwrap", &v1);
        let discovered = discover_bwrap_in(std::slice::from_ref(&profile), None, &trust).unwrap();
        assert_eq!((&discovered.discovered, &discovered.path), (&profile, &v1));
        assert!(revalidate_with(&discovered, &trust).is_ok());
        std::fs::remove_file(&profile).unwrap();
        std::os::unix::fs::symlink(&v2, &profile).unwrap();
        assert!(revalidate_with(&discovered, &trust).is_err());
    }

    #[test]
    fn origin_expansion_is_strict() {
        let origin = Path::new("/app/bin");
        let entries = [
            "",
            "$ORIGIN/../lib",
            "${ORIGIN}/plugins",
            "$ORIGINAL/x",
            "$LIB/x",
            "relative/lib",
            "/opt/a/../b",
            "$ORIGIN/../lib",
        ]
        .map(String::from);
        assert_eq!(
            expand(&entries, origin),
            [
                PathBuf::from("/app/lib"),
                PathBuf::from("/app/bin/plugins"),
                PathBuf::from("/opt/b"),
            ]
        );
    }
}
