//! Shared on-disk GPU shader and kernel caches.
//!
//! Every daemon points XDG_CACHE_HOME at one root (`<runtime folder>/shader-cache` unless
//! config.cache_dir names another), so the caches GPU drivers and Blender keep there are shared by
//! all daemons on the machine and persist across reboots: NVIDIA's GL/Vulkan shader disk cache
//! (`nvidia/`), Blender's SPIR-V and static Vulkan pipeline caches (`blender/`) and Cycles' OptiX
//! and CUDA kernel caches (`optix/`, `cuda/`).
//!
//! config.shader_cache_size bounds the root: NVIDIA's driver keeps its cache within half of it,
//! and [`ShaderCache::trim`] drops Blender's least recently used SPIR-V entries until everything
//! fits. Each cache is keyed by what makes its entries valid (the driver by driver and GPU,
//! Blender's SPIR-V by shader source and Blender build, its pipeline cache by driver, GPU and
//! Blender build), so a stale entry is never used: it is only left behind until trimmed.

use crate::error::{Result, SupervisorError};
use crate::paths::ensure_private_dir;
use ba_protocol::BaConfig;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Buckets of the root, by path below it.
const KNOWN_BUCKETS: [&str; 5] = [
    "nvidia",
    "blender/vk-spirv-cache",
    "blender/vk-pipeline-cache",
    "optix",
    "cuda",
];

/// Blender's SPIR-V cache: `<hash>.spv` plus `<hash>.sidecar.bin` per shader stage. Blender
/// touches both files of an entry each time it reads it, so their mtime is the entry's last use.
const SPIRV_DIR: &str = "blender/vk-spirv-cache";
const SPIRV_EXTENSIONS: [&str; 2] = [".spv", ".sidecar.bin"];

/// Taken (without waiting) while trimming, so daemons starting together trim once.
const TRIM_LOCK: &str = ".trim.lock";

/// Resolved shared cache root.
#[derive(Debug, Clone)]
pub struct ShaderCache {
    pub root: PathBuf,
}

/// Serializable cache usage summary.
#[derive(Debug, Clone, Serialize)]
pub struct CacheStats {
    pub root: PathBuf,
    pub files: u64,
    pub bytes: u64,
    pub buckets: Vec<CacheBucket>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheBucket {
    pub name: String,
    pub exists: bool,
    pub files: u64,
    pub bytes: u64,
}

/// What one [`ShaderCache::trim`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrimReport {
    /// Bytes under the root before trimming.
    pub bytes_before: u64,
    /// SPIR-V entries removed, and their bytes.
    pub removed_entries: u64,
    pub removed_bytes: u64,
    /// Another process was trimming the same root: nothing was done.
    pub skipped: bool,
}

impl ShaderCache {
    /// config.cache_dir (BLENDER_AGENT_CACHE_DIR), else `<runtime_root>/shader-cache`.
    pub fn resolve(config: &BaConfig, runtime_root: &Path) -> Self {
        let root = match &config.cache_dir {
            Some(dir) => absolutize(dir.clone()),
            None => runtime_root.join("shader-cache"),
        };
        Self { root }
    }

    /// The share of `budget` NVIDIA's driver may use (__GL_SHADER_DISK_CACHE_SIZE): half.
    pub fn driver_budget(budget: u64) -> u64 {
        budget / 2
    }

    /// Create the cache root with 0700 so shader blobs are private to the user.
    pub fn ensure(&self) -> Result<()> {
        ensure_private_dir(&self.root).map_err(|e| {
            SupervisorError::io(format!("create shader cache {}", self.root.display()), e)
        })
    }

    /// Drop Blender's least recently used SPIR-V entries until everything under the root fits in
    /// `budget` bytes. Safe while other daemons use the cache: Blender takes an entry only when
    /// both of its files are there and the binary has the size its sidecar records, so an entry
    /// removed under a reader is a cache miss, compiled and written again.
    pub fn trim(&self, budget: u64) -> Result<TrimReport> {
        self.ensure()?;
        let lock_path = self.root.join(TRIM_LOCK);
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|e| SupervisorError::io(format!("open {}", lock_path.display()), e))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Ok(TrimReport {
                    skipped: true,
                    ..TrimReport::default()
                });
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(SupervisorError::io(
                    format!("lock {}", lock_path.display()),
                    e,
                ));
            }
        }
        let (mut files, mut bytes) = (0, 0);
        walk(&self.root, 0, &mut files, &mut bytes);
        let mut report = TrimReport {
            bytes_before: bytes,
            ..TrimReport::default()
        };
        if bytes <= budget {
            return Ok(report);
        }
        let mut entries = spirv_entries(&self.root.join(SPIRV_DIR));
        entries.sort_by_key(|entry| entry.used);
        let mut total = bytes;
        for entry in entries {
            if total <= budget {
                break;
            }
            let mut freed = 0;
            for path in &entry.files {
                let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                if std::fs::remove_file(path).is_ok() {
                    freed += len;
                }
            }
            total = total.saturating_sub(freed);
            report.removed_entries += 1;
            report.removed_bytes += freed;
        }
        Ok(report)
    }

    /// Recursively summarise cache usage.
    pub fn stats(&self) -> Result<CacheStats> {
        let mut files = 0;
        let mut bytes = 0;
        walk(&self.root, 0, &mut files, &mut bytes);
        let mut buckets = Vec::with_capacity(KNOWN_BUCKETS.len());
        for name in KNOWN_BUCKETS {
            let dir = self.root.join(name);
            let mut bucket_files = 0;
            let mut bucket_bytes = 0;
            walk(&dir, 0, &mut bucket_files, &mut bucket_bytes);
            buckets.push(CacheBucket {
                name: name.to_string(),
                exists: dir.is_dir(),
                files: bucket_files,
                bytes: bucket_bytes,
            });
        }
        Ok(CacheStats {
            root: self.root.clone(),
            files,
            bytes,
            buckets,
        })
    }

    /// Delete every cached shader blob (next render pays the cold compile).
    pub fn clear(&self) -> Result<()> {
        match std::fs::remove_dir_all(&self.root) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(SupervisorError::io(
                    format!("clear shader cache {}", self.root.display()),
                    e,
                ));
            }
        }
        self.ensure()
    }
}

/// One SPIR-V cache entry: its files and when it was last used (the newest mtime among them).
struct SpirvEntry {
    files: Vec<PathBuf>,
    used: SystemTime,
}

fn spirv_entries(dir: &Path) -> Vec<SpirvEntry> {
    let mut entries: std::collections::HashMap<String, SpirvEntry> =
        std::collections::HashMap::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    for item in read.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        let Some(stem) = SPIRV_EXTENSIONS
            .iter()
            .find_map(|ext| name.strip_suffix(ext))
        else {
            continue;
        };
        let Ok(meta) = item.metadata() else {
            continue;
        };
        let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let entry = entries.entry(stem.to_string()).or_insert(SpirvEntry {
            files: Vec::new(),
            used,
        });
        entry.files.push(item.path());
        entry.used = entry.used.max(used);
    }
    entries.into_values().collect()
}

fn walk(dir: &Path, depth: u32, files: &mut u64, bytes: &mut u64) {
    if depth > 16 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            walk(&entry.path(), depth + 1, files, bytes);
        } else if meta.is_file() {
            *files += 1;
            *bytes += meta.len();
        }
    }
}

fn absolutize(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}
