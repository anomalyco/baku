//! Shared on-disk Vulkan / Cycles shader cache.
//!
//! All daemons and pool workers are spawned with the same XDG_CACHE_HOME, so
//! Blender's vk-spirv-cache, vk-pipeline-cache and Cycles caches are shared.
//! This is what turns a cold 44.5 s first 1080p frame into a 1.55 s warm-cache
//! frame; a warm daemon pays 0 s because it compiled on its first render.

use crate::error::{Result, SupervisorError};
use crate::paths::ensure_private_dir;
use ba_protocol::BaConfig;
use serde::Serialize;
use std::path::{Path, PathBuf};

const KNOWN_BUCKETS: [&str; 3] = ["vk-spirv-cache", "vk-pipeline-cache", "cycles"];

/// Resolved shared cache root plus the environment assignments daemons need.
#[derive(Debug, Clone)]
pub struct ShaderCache {
    pub root: PathBuf,
}

/// Serializable cache usage summary for pool.status / config.get.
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

impl ShaderCache {
    /// config.cache_dir wins, then BLENDER_AGENT_CACHE_DIR, then
    /// XDG_CACHE_HOME/blender-agent, then ~/.cache/blender-agent.
    pub fn resolve(config: &BaConfig) -> Self {
        if let Some(dir) = &config.cache_dir {
            return Self {
                root: absolutize(dir.clone()),
            };
        }
        if let Some(dir) = std::env::var_os("BLENDER_AGENT_CACHE_DIR") {
            return Self {
                root: absolutize(PathBuf::from(dir)),
            };
        }
        if let Some(dir) = std::env::var_os("XDG_CACHE_HOME") {
            return Self {
                root: PathBuf::from(dir).join("blender-agent"),
            };
        }
        Self {
            root: ba_protocol::platform::home_dir()
                .unwrap_or_else(|| PathBuf::from("/"))
                .join(".cache")
                .join("blender-agent"),
        }
    }

    /// Create the cache root with 0700 so shader blobs are private to the user.
    pub fn ensure(&self) -> Result<()> {
        ensure_private_dir(&self.root).map_err(|e| {
            SupervisorError::io(format!("create shader cache {}", self.root.display()), e)
        })
    }

    /// The value for the child process XDG_CACHE_HOME.
    pub fn xdg_cache_home(&self) -> &Path {
        &self.root
    }

    /// Recursively summarise cache usage (called by pool.status).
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
