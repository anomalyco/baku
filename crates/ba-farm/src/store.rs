//! Bounded, durable content-addressed chunk store for exact farm payloads.
//!
//! The bytes live in a real [`iroh_blobs`] file store keyed by BLAKE3; SHA-256
//! is rechecked on every read and import as required by the farm contract. A
//! small append-only journal next to the blob store records the cached chunk
//! set, each chunk's length and its last use, so cache accounting, TTL expiry
//! and LRU eviction survive a restart without scanning or trusting blob
//! metadata.
//!
//! Lifecycle rules:
//!
//! - [`Store::put`] validates the chunk first, evicts unpinned LRU chunks until
//!   the next chunk fits, records it in the journal and imports it under a
//!   durable named tag. Re-importing a present chunk is a cheap hit.
//! - [`Store::get`] reads the blob, rehashes it with BLAKE3 and SHA-256 and
//!   returns `Ok(None)` after dropping a missing, truncated or corrupt entry,
//!   so the caller refetches exactly that chunk. It never returns bytes that do
//!   not match the requested [`Chunk`].
//! - [`Store::pin`] protects chunks of an active job from eviction until
//!   [`Store::unpin`]; [`Store::maintain`] expires idle chunks and trims to a
//!   low-water mark. Dropping tags makes the garbage collector reclaim the
//!   disk space; a short GC interval bounds how long reclamation may lag.
//! - [`Store::close`] compacts the journal, syncs the blob database and shuts
//!   the store down.
//!
//! There is no generic blob server here and no caller-supplied file path: the
//! only accepted input is a [`Chunk`] and exactly one chunk's bytes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use iroh_blobs::Hash as BlobHash;
use iroh_blobs::api::blobs::BlobStatus;
use iroh_blobs::store::GcConfig;
use iroh_blobs::store::fs::FsStore;
use iroh_blobs::store::fs::options::{CrashConsistency, Options};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Mutex, RwLock};

use crate::Hash;
use crate::manifest::{CHUNK_SIZE, Chunk};

pub(crate) const HEADROOM: u64 = 4 << 30;

pub(crate) fn disk_budget(limit: Option<u64>, free: u64, retained: u64) -> u64 {
    let space = free.saturating_add(retained);
    let dynamic = (space / 10 * 7).min(space.saturating_sub(HEADROOM));
    match limit {
        Some(cap) => cap.min(dynamic),
        None => dynamic,
    }
}

#[test]
fn retention_reserves_space_for_the_spool() {
    assert!(Config::default().budget.is_none());
    assert_eq!(disk_budget(None, 200 << 30, 0), 140 << 30);
    assert_eq!(disk_budget(None, 160 << 30, 40 << 30), 140 << 30);
    assert_eq!(disk_budget(None, 50 << 30, 0), 35 << 30);
    let b = disk_budget(None, 14 << 30, 0);
    assert_eq!(b, (14u64 << 30) / 10 * 7);
    assert!((14u64 << 30) - b >= HEADROOM);
    assert_eq!(disk_budget(None, 14 << 30, 6 << 30), 14 << 30);
    assert_eq!(disk_budget(None, 8 << 30, 0), 4 << 30);
    assert_eq!(disk_budget(None, 3 << 30, 0), 0);
    assert_eq!(disk_budget(Some(5 << 30), 50 << 30, 0), 5 << 30);
    assert_eq!(disk_budget(Some(32 << 30), 200 << 30, 0), 32 << 30);
    assert_eq!(disk_budget(Some(500 << 30), 200 << 30, 0), 140 << 30);
}

/// Journal file inside the store directory.
const INDEX_FILE: &str = "chunks.idx";

/// Temporary journal file used while compacting.
const INDEX_TMP: &str = "chunks.idx.tmp";

/// Named tag prefix that pins cached chunks against the blob store GC.
const TAG_PREFIX: &str = "baku/cas/v1/";

/// Fixed journal record size in bytes.
const RECORD: usize = 64;

const OP_PUT: u8 = 1;
const OP_DEL: u8 = 2;

/// Trim to this percentage of the budget on explicit maintenance.
const LOW_WATER_PERCENT: u64 = 80;

/// The last tick handed out, so accesses are strictly ordered in a process.
static LAST_TICK: AtomicU64 = AtomicU64::new(0);

/// Optional provider-agnostic shared-volume CAS directory environment variable.
pub const SHARED_CACHE_ENV: &str = "BAKU_SHARED_CACHE_DIR";

fn shared_cache_from_env() -> Option<PathBuf> {
    std::env::var_os(SHARED_CACHE_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Store tuning.
#[derive(Clone, Debug)]
pub struct Config {
    /// Maximum logical payload bytes kept on disk.
    ///
    /// `None` sizes dynamically from available disk space as
    /// `min(70% of available space, space - HEADROOM)`. `Some(bytes)` sets an
    /// explicit upper bound that is still clamped to that disk-aware limit.
    pub budget: Option<u64>,
    /// How often the blob store garbage collector reclaims dropped chunks.
    pub gc_interval: Duration,
    /// Drop chunks unused for this long during open and maintenance.
    pub idle_ttl: Option<Duration>,
    /// Optional lock-free POSIX shared-volume CAS directory (`BAKU_SHARED_CACHE_DIR`).
    pub shared_cache_dir: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            budget: None,
            gc_interval: Duration::from_secs(30),
            idle_ttl: Some(Duration::from_secs(7 * 24 * 60 * 60)),
            shared_cache_dir: shared_cache_from_env(),
        }
    }
}

impl Config {
    /// Explicitly configure (or disable) the lock-free shared-volume CAS directory.
    pub fn with_shared_cache_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.shared_cache_dir = dir;
        self
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        if let Some(budget) = self.budget
            && budget < u64::from(CHUNK_SIZE)
        {
            bail!("chunk store budget {budget} is smaller than one chunk");
        }
        if self.gc_interval < Duration::from_millis(1) {
            bail!("chunk store gc interval must be at least 1 ms");
        }
        Ok(())
    }
}

/// Current cache accounting.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// Logical payload bytes recorded in the journal.
    pub bytes: u64,
    /// Number of cached chunks.
    pub chunks: usize,
    /// Number of distinct pinned chunks.
    pub pinned: usize,
    /// Configured logical budget.
    pub budget: u64,
}

/// Result of an explicit maintenance pass.
#[derive(Clone, Copy, Debug)]
pub struct Maintenance {
    /// Number of chunks dropped.
    pub evicted: u32,
    /// Logical bytes dropped.
    pub freed: u64,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    len: u32,
    tick: u64,
}

struct Index {
    entries: std::collections::HashMap<Hash, Entry>,
    bytes: u64,
    pins: std::collections::HashMap<Hash, u32>,
    file: tokio::fs::File,
}

impl Index {
    fn touch(&mut self, hash: &Hash) {
        let tick = now_tick();
        if let Some(entry) = self.entries.get_mut(hash) {
            entry.tick = tick;
        }
    }

    /// Least recently used unpinned chunk, deterministic on ties.
    fn victim(&self) -> Option<Hash> {
        self.entries
            .iter()
            .filter(|(hash, _)| !self.pins.contains_key(*hash))
            .min_by(|a, b| a.1.tick.cmp(&b.1.tick).then_with(|| a.0.cmp(b.0)))
            .map(|(hash, _)| *hash)
    }
}

/// Maximum concurrent background shared-volume CAS publication tasks.
const MAX_SHARED_WRITES: usize = 8;

/// A bounded BLAKE3 content-addressed cache of verified farm chunks.
pub struct Store {
    dir: PathBuf,
    config: Config,
    effective_budget: u64,
    inner: FsStore,
    shared: Option<Arc<SharedCache>>,
    shared_sem: Arc<tokio::sync::Semaphore>,
    shared_tasks: Mutex<tokio::task::JoinSet<()>>,
    index: Mutex<Index>,
    write: RwLock<()>,
    closed: AtomicBool,
}

impl Store {
    /// Open or create the chunk store at `path` with default limits.
    pub async fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, Config::default()).await
    }

    /// Open or create the chunk store at `path` with explicit limits.
    pub async fn open_with(path: &Path, config: Config) -> Result<Self> {
        config.validate()?;
        prepare_dir(path)?;

        let mut options = Options::new(path);
        options.crash_consistency = CrashConsistency::PowerLoss;
        options.gc = Some(GcConfig {
            interval: config.gc_interval,
            add_protected: None,
        });
        let inner = FsStore::load_with_opts(path.join("blobs.db"), options)
            .await
            .map_err(|error| anyhow::anyhow!("open chunk store {}: {error}", path.display()))?;

        let index_path = path.join(INDEX_FILE);
        let replay = replay(&index_path).await?;
        let effective_budget =
            disk_budget(config.budget, fs2::available_space(path)?, replay.bytes);
        let mut index = Index {
            entries: replay.entries,
            bytes: replay.bytes,
            pins: std::collections::HashMap::new(),
            file: open_append(&index_path).await?,
        };
        trim(&inner, &mut index, config.idle_ttl, effective_budget).await?;
        compact(path, &mut index).await?;

        let shared = config.shared_cache_dir.as_deref().and_then(|dir| {
            let opened = SharedCache::open(dir);
            if opened.is_none() {
                eprintln!(
                    "warning: shared CAS directory {} could not be opened safely (missing, non-absolute, symlinked, or permission denied); falling back to P2P/local CAS",
                    dir.display()
                );
            }
            opened
        })
        .map(Arc::new);

        Ok(Self {
            dir: path.to_path_buf(),
            config,
            effective_budget,
            inner,
            shared,
            shared_sem: Arc::new(tokio::sync::Semaphore::new(MAX_SHARED_WRITES)),
            shared_tasks: Mutex::new(tokio::task::JoinSet::new()),
            index: Mutex::new(index),
            write: RwLock::new(()),
            closed: AtomicBool::new(false),
        })
    }

    pub(crate) fn budget(&self) -> u64 {
        self.effective_budget
    }

    /// True when a shared-volume CAS (`BAKU_SHARED_CACHE_DIR`) is open.
    pub(crate) fn has_shared(&self) -> bool {
        self.shared.is_some()
    }

    /// Return the indices (into `chunks`) whose exact-length regular file is
    /// currently visible in the shared-volume CAS, using `O(1)` anchored
    /// `fstatat` checks without reading bytes. Callers still fetch and
    /// dual-hash verify hits through [`Store::get_staged`].
    pub(crate) async fn find_shared_ready(&self, chunks: Vec<Chunk>) -> Vec<usize> {
        let Some(shared) = &self.shared else {
            return Vec::new();
        };
        if chunks.is_empty() {
            return Vec::new();
        }
        let shared = Arc::clone(shared);
        tokio::task::spawn_blocking(move || {
            chunks
                .iter()
                .enumerate()
                .filter_map(|(i, c)| shared.exists(c).then_some(i))
                .collect()
        })
        .await
        .unwrap_or_default()
    }

    pub(crate) fn export(&self, chunk: Chunk) -> iroh_blobs::api::blobs::ExportBaoProgress {
        self.inner.blobs().export_bao(
            BlobHash::from(chunk.blake3),
            iroh_blobs::protocol::ChunkRanges::all(),
        )
    }

    /// Fetch one chunk, rehashing it before returning.
    ///
    /// A missing, truncated or corrupt entry is dropped and reported as
    /// `Ok(None)`; the caller refetches exactly this chunk once. When a
    /// lock-free shared-volume CAS (`BAKU_SHARED_CACHE_DIR`) is configured,
    /// local misses fall through to it and re-verify BLAKE3 + SHA-256 on
    /// every read.
    pub async fn get(&self, chunk: &Chunk) -> Result<Option<Vec<u8>>> {
        Ok(self.get_staged(chunk).await?.map(|(bytes, _)| bytes))
    }

    /// Fetch one chunk and report whether it is present in the local `FsStore`
    /// (and therefore seedable via `export_bao` to P2P siblings).
    pub(crate) async fn get_staged(&self, chunk: &Chunk) -> Result<Option<(Vec<u8>, bool)>> {
        self.ensure_open()?;
        if chunk.len == 0 || chunk.len > CHUNK_SIZE {
            bail!("invalid chunk length {}", chunk.len);
        }
        let hash = chunk.blake3;
        let blob = BlobHash::from(hash);
        let mut needs_purge = false;
        {
            // Shared read fence: concurrent gets run in parallel while writers
            // hold the exclusive lock, so readers never observe an in-progress import.
            let _read = self.write.read().await;
            let stored = { self.index.lock().await.entries.get(&hash).copied() };
            if let Some(entry) = stored {
                if entry.len != chunk.len
                    || self.stored_size(blob).await? != Some(u64::from(chunk.len))
                {
                    needs_purge = true;
                } else {
                    let reader = self.inner.blobs().reader(blob);
                    let mut limited = reader.take(u64::from(chunk.len) + 1);
                    let mut data = Vec::with_capacity(chunk.len as usize);
                    if limited.read_to_end(&mut data).await.is_ok()
                        && data.len() == chunk.len as usize
                        && chunk.check(&data).is_ok()
                    {
                        self.index.lock().await.touch(&hash);
                        return Ok(Some((data, true)));
                    }
                    needs_purge = true;
                }
            }
        }
        if needs_purge {
            let _write = self.write.write().await;
            let _ = self.purge(&hash).await;
        }
        if let Some(shared) = &self.shared {
            let shared = Arc::clone(shared);
            let target = *chunk;
            if let Ok(Some(data)) = tokio::task::spawn_blocking(move || shared.get(&target)).await {
                // Best-effort promote into local FsStore; only advertise to P2P
                // siblings if local promotion actually succeeded.
                let seedable = self.put_inner(chunk, &data, false, false).await.is_ok();
                return Ok(Some((data, seedable)));
            }
        }
        Ok(None)
    }

    /// Cheap local CAS presence check without reading blob bytes.
    pub(crate) async fn has_local(&self, chunk: &Chunk) -> bool {
        if self.ensure_open().is_err() || chunk.len == 0 || chunk.len > CHUNK_SIZE {
            return false;
        }
        let hash = chunk.blake3;
        let blob = BlobHash::from(hash);
        let _read = self.write.read().await;
        let stored = { self.index.lock().await.entries.get(&hash).copied() };
        match stored {
            Some(entry) if entry.len == chunk.len => self
                .stored_size(blob)
                .await
                .ok()
                .flatten()
                == Some(u64::from(chunk.len)),
            _ => false,
        }
    }

    /// Verify and import exactly one chunk durably.
    ///
    /// Already-present chunks are a hit and are not rewritten. The journal
    /// record is synced before the import, and the import is durable: chunk
    /// bytes are synced and a named tag pins the blob before this returns.
    pub async fn put(&self, chunk: &Chunk, data: &[u8]) -> Result<()> {
        self.put_inner(chunk, data, true, true).await
    }

    /// Verify and import one chunk during bulk staging, deferring the final
    /// fsync/db-sync and bounded background shared-volume publication until
    /// [`Store::sync`] is called at the end of staging. Crash safety is
    /// preserved: on restart any incomplete blob fails size or dual-hash
    /// verification and is dropped on read.
    pub(crate) async fn put_staged(&self, chunk: &Chunk, data: &[u8]) -> Result<()> {
        self.put_inner(chunk, data, false, true).await
    }

    async fn drain_shared_writes(&self) {
        let mut tasks = self.shared_tasks.lock().await;
        while tasks.join_next().await.is_some() {}
    }

    /// Durably flush staged journal records, the underlying blob database,
    /// and any in-flight background shared-volume CAS writes.
    pub(crate) async fn sync(&self) -> Result<()> {
        self.ensure_open()?;
        self.drain_shared_writes().await;
        let _write = self.write.write().await;
        {
            let index = self.index.lock().await;
            index.file.sync_data().await.context("sync chunk index")?;
        }
        self.inner
            .sync_db()
            .await
            .map_err(|error| anyhow::anyhow!("sync chunk store: {error}"))?;
        Ok(())
    }

    async fn put_inner(
        &self,
        chunk: &Chunk,
        data: &[u8],
        sync_now: bool,
        publish_shared: bool,
    ) -> Result<()> {
        self.ensure_open()?;
        chunk.check(data)?;
        let hash = chunk.blake3;
        let blob = BlobHash::from(hash);
        let mut local_hit = false;
        {
            let _write = self.write.write().await;

            let existing = { self.index.lock().await.entries.get(&hash).copied() };
            if let Some(entry) = existing {
                if entry.len == chunk.len
                    && self.stored_size(blob).await? == Some(u64::from(chunk.len))
                {
                    self.index.lock().await.touch(&hash);
                    local_hit = true;
                } else {
                    self.purge(&hash).await?;
                }
            }

            if !local_hit {
                let need = u64::from(chunk.len);
                // Evicted tags can lag actual GC, and another tenant can consume space.
                if fs2::available_space(&self.dir)? < HEADROOM + need {
                    bail!("cache disk reserve reached");
                }
                if need > self.effective_budget {
                    bail!(
                        "chunk of {need} bytes exceeds the {} byte cache budget",
                        self.effective_budget
                    );
                }
                {
                    let mut index = self.index.lock().await;
                    while index.bytes + need > self.effective_budget {
                        let Some(victim) = index.victim() else {
                            bail!(
                                "chunk cache budget of {} bytes is full of pinned chunks",
                                self.effective_budget
                            );
                        };
                        evict(&self.inner, &mut index, victim, sync_now).await?;
                    }
                }

                // Record the chunk before importing it. A crash in between leaves
                // only a stale journal entry, which the next get or put drops and
                // repairs; it can never leave an untracked tag pinning bytes.
                let tick = now_tick();
                {
                    let mut index = self.index.lock().await;
                    if index
                        .entries
                        .insert(
                            hash,
                            Entry {
                                len: chunk.len,
                                tick,
                            },
                        )
                        .is_none()
                    {
                        index.bytes += need;
                    }
                    if let Err(error) =
                        append(&mut index, OP_PUT, &hash, chunk.len, tick, sync_now).await
                    {
                        index.entries.remove(&hash);
                        index.bytes = index.bytes.saturating_sub(need);
                        return Err(error);
                    }
                }

                let tag = tag_name(&hash);
                let imported = match self
                    .inner
                    .blobs()
                    .add_slice(data)
                    .with_named_tag(&tag)
                    .await
                    .map_err(|error| anyhow::anyhow!("import chunk: {error}"))
                {
                    Ok(imported) => imported,
                    Err(error) => {
                        let _ = self.purge(&hash).await;
                        return Err(error);
                    }
                };
                if imported.hash != blob {
                    let _ = self.purge(&hash).await;
                    bail!("imported chunk has an unexpected hash");
                }
                if sync_now && let Err(error) = self.inner.sync_db().await {
                    let _ = self.purge(&hash).await;
                    return Err(anyhow::anyhow!("sync chunk store: {error}"));
                }
            }
        }
        if publish_shared && let Some(shared) = &self.shared {
            let shared = Arc::clone(shared);
            let target = *chunk;
            let bytes = data.to_vec();
            if sync_now {
                let _ = tokio::task::spawn_blocking(move || shared.put(&target, &bytes)).await;
            } else {
                // Non-blocking bounded background publish so slow network-volume
                // fsync never stalls P2P seeding or Home DataAck during staging.
                let mut tasks = self.shared_tasks.lock().await;
                while tasks.try_join_next().is_some() {}
                if let Ok(permit) = self.shared_sem.clone().try_acquire_owned() {
                    tasks.spawn(async move {
                        let _permit = permit;
                        let _ =
                            tokio::task::spawn_blocking(move || shared.put(&target, &bytes)).await;
                    });
                } else {
                    drop(tasks);
                    let sem = self.shared_sem.clone();
                    let permit = sem.acquire_owned().await.ok();
                    let mut tasks = self.shared_tasks.lock().await;
                    while tasks.try_join_next().is_some() {}
                    tasks.spawn(async move {
                        let _permit = permit;
                        let _ =
                            tokio::task::spawn_blocking(move || shared.put(&target, &bytes)).await;
                    });
                }
            }
        }
        Ok(())
    }

    /// Pin a chunk against eviction for an active job.
    pub async fn pin(&self, chunk: &Chunk) -> Result<()> {
        self.ensure_open()?;
        let mut index = self.index.lock().await;
        let count = index.pins.entry(chunk.blake3).or_insert(0);
        *count = count.saturating_add(1);
        Ok(())
    }

    /// Drop one pin taken with [`Store::pin`].
    pub async fn unpin(&self, chunk: &Chunk) -> Result<()> {
        self.ensure_open()?;
        let mut index = self.index.lock().await;
        match index.pins.get(&chunk.blake3).copied().unwrap_or(0) {
            0 => {}
            1 => {
                index.pins.remove(&chunk.blake3);
            }
            count => {
                index.pins.insert(chunk.blake3, count - 1);
            }
        }
        Ok(())
    }

    /// Current cache accounting.
    pub async fn stats(&self) -> Stats {
        let index = self.index.lock().await;
        Stats {
            bytes: index.bytes,
            chunks: index.entries.len(),
            pinned: index.pins.len(),
            budget: self.effective_budget,
        }
    }

    /// Expire idle chunks and trim the cache to its low-water mark.
    ///
    /// Pinned chunks are never dropped. Disk reclamation happens on the blob
    /// store's GC schedule.
    pub async fn maintain(&self) -> Result<Maintenance> {
        self.ensure_open()?;
        let _write = self.write.write().await;
        let mut index = self.index.lock().await;
        let target = self
            .effective_budget
            .saturating_mul(LOW_WATER_PERCENT)
            .checked_div(100)
            .unwrap_or(0);
        let maintenance = trim(&self.inner, &mut index, self.config.idle_ttl, target).await?;
        if maintenance.evicted > 0 {
            compact(&self.dir, &mut index).await?;
        }
        drop(index);
        drop(_write);
        if let Some(shared) = &self.shared {
            let shared = Arc::clone(shared);
            let _ = tokio::task::spawn_blocking(move || shared.sweep_stale_tmps()).await;
        }
        Ok(maintenance)
    }

    /// Store an arbitrary-length raw binary payload keyed by its 32-byte BLAKE3 digest.
    /// Payloads within `1..=CHUNK_SIZE` also populate the farm chunk index; empty or
    /// multi-chunk payloads are stored directly in the underlying BLAKE3 blob store
    /// with zero artificial size cap.
    pub async fn put_raw(&self, data: &[u8]) -> Result<Hash> {
        self.ensure_open()?;
        let hash: Hash = *blake3::hash(data).as_bytes();
        if !data.is_empty() && data.len() <= CHUNK_SIZE as usize {
            let chunk = Chunk::new(data);
            self.put(&chunk, data).await?;
            return Ok(hash);
        }
        let blob = BlobHash::from(hash);
        let _write = self.write.write().await;
        if self.stored_size(blob).await? == Some(data.len() as u64) {
            return Ok(hash);
        }
        let tag = format!("baku/cas/raw/{}", hex::encode(hash));
        let imported = self
            .inner
            .blobs()
            .add_slice(data)
            .with_named_tag(&tag)
            .await
            .map_err(|error| anyhow::anyhow!("import raw CAS blob: {error}"))?;
        if imported.hash != blob {
            let _ = self.inner.tags().delete(&tag).await;
            bail!("imported raw CAS blob has an unexpected BLAKE3 digest");
        }
        self.inner
            .sync_db()
            .await
            .map_err(|error| anyhow::anyhow!("sync raw CAS store: {error}"))?;
        Ok(hash)
    }

    /// Check whether a raw BLAKE3-addressed payload is present and complete in the local store.
    pub async fn has_raw(&self, hash: &Hash) -> Result<bool> {
        self.ensure_open()?;
        let _read = self.write.read().await;
        Ok(self.stored_size(BlobHash::from(*hash)).await?.is_some())
    }

    /// Read and BLAKE3-verify an arbitrary-length raw payload from the local store.
    pub async fn get_raw(&self, hash: &Hash) -> Result<Option<Vec<u8>>> {
        self.ensure_open()?;
        let blob = BlobHash::from(*hash);
        let mut corrupt = false;
        {
            let _read = self.write.read().await;
            if let Some(size) = self.stored_size(blob).await? {
                let cap =
                    usize::try_from(size).context("CAS blob length exceeds host address space")?;
                let reader = self.inner.blobs().reader(blob);
                let mut limited = reader.take(size.saturating_add(1));
                let mut data = Vec::with_capacity(cap);
                if limited.read_to_end(&mut data).await.is_ok()
                    && data.len() == cap
                    && blake3::hash(&data).as_bytes() == hash
                {
                    self.index.lock().await.touch(hash);
                    return Ok(Some(data));
                }
                corrupt = true;
            }
        }
        if corrupt {
            let _write = self.write.write().await;
            let raw_tag = format!("baku/cas/raw/{}", hex::encode(hash));
            let _ = self.inner.tags().delete(&raw_tag).await;
            let _ = self.purge(hash).await;
        }
        Ok(None)
    }

    /// Compact the journal, sync the store and shut it down.
    pub async fn close(&self) -> Result<()> {
        self.drain_shared_writes().await;
        let _write = self.write.write().await;
        if self.closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        {
            let mut index = self.index.lock().await;
            compact(&self.dir, &mut index).await?;
        }
        self.inner
            .sync_db()
            .await
            .map_err(|error| anyhow::anyhow!("sync chunk store: {error}"))?;
        self.inner
            .shutdown()
            .await
            .map_err(|error| anyhow::anyhow!("shut down chunk store: {error}"))?;
        Ok(())
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            bail!("chunk store is closed");
        }
        Ok(())
    }

    async fn stored_size(&self, blob: BlobHash) -> Result<Option<u64>> {
        match self
            .inner
            .blobs()
            .status(blob)
            .await
            .map_err(|error| anyhow::anyhow!("inspect chunk: {error}"))?
        {
            BlobStatus::Complete { size } => Ok(Some(size)),
            _ => Ok(None),
        }
    }

    /// Drop a chunk from the index and unpin its blob; callers refetch it.
    ///
    /// The caller holds the write fence, so no import for this hash is running.
    async fn purge(&self, hash: &Hash) -> Result<()> {
        let tag = tag_name(hash);
        let tag_error = self.inner.tags().delete(&tag).await.err();
        let mut index = self.index.lock().await;
        if let Some(entry) = index.entries.remove(hash) {
            index.bytes = index.bytes.saturating_sub(u64::from(entry.len));
            append(&mut index, OP_DEL, hash, 0, 0, true).await?;
        }
        match tag_error {
            Some(error) => Err(anyhow::anyhow!("drop chunk tag: {error}")),
            None => Ok(()),
        }
    }
}

#[derive(Default)]
struct Replay {
    entries: std::collections::HashMap<Hash, Entry>,
    bytes: u64,
}

impl Replay {
    fn insert(&mut self, hash: Hash, entry: Entry) {
        if let Some(old) = self.entries.insert(hash, entry) {
            self.bytes = self.bytes.saturating_sub(u64::from(old.len));
        }
        self.bytes += u64::from(entry.len);
    }

    fn remove(&mut self, hash: &Hash) {
        if let Some(old) = self.entries.remove(hash) {
            self.bytes = self.bytes.saturating_sub(u64::from(old.len));
        }
    }
}

fn now_tick() -> u64 {
    let wall = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0);
    let mut previous = LAST_TICK.load(Ordering::Relaxed);
    loop {
        let next = previous.max(wall).saturating_add(1);
        match LAST_TICK.compare_exchange_weak(previous, next, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return next,
            Err(actual) => previous = actual,
        }
    }
}

fn tag_name(hash: &Hash) -> String {
    format!("{TAG_PREFIX}{}", hex::encode(hash))
}

fn prepare_dir(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        bail!("chunk store path is empty");
    }
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                bail!("chunk store path {} is a symlink", path.display());
            }
            if !metadata.is_dir() {
                bail!("chunk store path {} is not a directory", path.display());
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(path)
                .with_context(|| format!("create chunk store directory {}", path.display()))?;
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspect chunk store directory {}", path.display()));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let metadata = std::fs::symlink_metadata(path)
            .with_context(|| format!("inspect chunk store directory {}", path.display()))?;
        // SAFETY: geteuid has no preconditions and cannot fail.
        if metadata.uid() != unsafe { libc::geteuid() } {
            bail!(
                "chunk store {} is not owned by the current user",
                path.display()
            );
        }
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("restrict chunk store directory {}", path.display()))?;
    }
    Ok(())
}

async fn replay(path: &Path) -> Result<Replay> {
    let data = match tokio::fs::read(path).await {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Replay::default()),
        Err(error) => {
            return Err(error).with_context(|| format!("read chunk index {}", path.display()));
        }
    };
    let mut replay = Replay::default();
    let (records, _torn_tail) = data.as_chunks::<RECORD>();
    for record in records {
        let Some((op, hash, len, tick)) = decode_record(record) else {
            break;
        };
        if op == OP_DEL {
            replay.remove(&hash);
        } else {
            replay.insert(hash, Entry { len, tick });
        }
    }
    Ok(replay)
}

async fn open_append(path: &Path) -> Result<tokio::fs::File> {
    tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .with_context(|| format!("open chunk index {}", path.display()))
}

fn encode_record(op: u8, hash: &Hash, len: u32, tick: u64) -> [u8; RECORD] {
    let mut record = [0u8; RECORD];
    record[0] = op;
    record[4..36].copy_from_slice(hash);
    record[36..40].copy_from_slice(&len.to_le_bytes());
    record[40..48].copy_from_slice(&tick.to_le_bytes());
    let checksum = crate::sha256(&record[..48]);
    record[48..52].copy_from_slice(&checksum[..4]);
    record
}

fn decode_record(record: &[u8]) -> Option<(u8, Hash, u32, u64)> {
    if record.len() != RECORD {
        return None;
    }
    let checksum = crate::sha256(&record[..48]);
    if checksum[..4] != record[48..52] {
        return None;
    }
    if record[1..4].iter().any(|byte| *byte != 0) || record[52..64].iter().any(|byte| *byte != 0) {
        return None;
    }
    let op = record[0];
    let len = u32::from_le_bytes(record[36..40].try_into().ok()?);
    let tick = u64::from_le_bytes(record[40..48].try_into().ok()?);
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&record[4..36]);
    match op {
        OP_PUT if len > 0 && len <= CHUNK_SIZE => Some((OP_PUT, hash, len, tick)),
        OP_DEL if len == 0 => Some((OP_DEL, hash, 0, tick)),
        _ => None,
    }
}

async fn append(
    index: &mut Index,
    op: u8,
    hash: &Hash,
    len: u32,
    tick: u64,
    sync_now: bool,
) -> Result<()> {
    let record = encode_record(op, hash, len, tick);
    index
        .file
        .write_all(&record)
        .await
        .context("append chunk index")?;
    if sync_now {
        index.file.sync_data().await.context("sync chunk index")?;
    }
    Ok(())
}

async fn compact(dir: &Path, index: &mut Index) -> Result<()> {
    let path = dir.join(INDEX_FILE);
    let temporary = dir.join(INDEX_TMP);
    let mut hashes: Vec<Hash> = index.entries.keys().copied().collect();
    hashes.sort_unstable();

    let mut file = tokio::fs::File::create(&temporary)
        .await
        .with_context(|| format!("create chunk index {}", temporary.display()))?;
    let mut buffer = Vec::with_capacity(hashes.len().saturating_mul(RECORD));
    for hash in hashes {
        let Some(entry) = index.entries.get(&hash) else {
            continue;
        };
        buffer.extend_from_slice(&encode_record(OP_PUT, &hash, entry.len, entry.tick));
    }
    file.write_all(&buffer).await.context("write chunk index")?;
    file.sync_all().await.context("sync chunk index file")?;
    drop(file);

    tokio::fs::rename(&temporary, &path)
        .await
        .with_context(|| format!("replace chunk index {}", path.display()))?;
    sync_dir(dir)?;
    index.file = open_append(&path).await?;
    Ok(())
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> Result<()> {
    std::fs::File::open(dir)
        .and_then(|file| file.sync_all())
        .with_context(|| format!("sync chunk store directory {}", dir.display()))
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> Result<()> {
    Ok(())
}

async fn evict(inner: &FsStore, index: &mut Index, hash: Hash, sync_now: bool) -> Result<u64> {
    inner
        .tags()
        .delete(tag_name(&hash))
        .await
        .map_err(|error| anyhow::anyhow!("drop chunk tag: {error}"))?;
    let Some(entry) = index.entries.remove(&hash) else {
        return Ok(0);
    };
    index.bytes = index.bytes.saturating_sub(u64::from(entry.len));
    append(index, OP_DEL, &hash, 0, 0, sync_now).await?;
    Ok(u64::from(entry.len))
}

async fn trim(
    inner: &FsStore,
    index: &mut Index,
    idle_ttl: Option<Duration>,
    target: u64,
) -> Result<Maintenance> {
    let mut evicted = 0u32;
    let mut freed = 0u64;

    if let Some(ttl) = idle_ttl {
        let ttl = ttl.as_millis();
        let now = now_tick();
        let expired: Vec<Hash> = index
            .entries
            .iter()
            .filter(|(hash, entry)| {
                !index.pins.contains_key(*hash) && u128::from(now.saturating_sub(entry.tick)) >= ttl
            })
            .map(|(hash, _)| *hash)
            .collect();
        for hash in expired {
            let dropped = evict(inner, index, hash, true).await?;
            if dropped > 0 {
                evicted = evicted.saturating_add(1);
                freed = freed.saturating_add(dropped);
            }
        }
    }

    while index.bytes > target {
        let Some(victim) = index.victim() else {
            break;
        };
        let dropped = evict(inner, index, victim, true).await?;
        if dropped == 0 {
            break;
        }
        evicted = evicted.saturating_add(1);
        freed = freed.saturating_add(dropped);
    }

    Ok(Maintenance { evicted, freed })
}

/// Lock-free POSIX shared-volume CAS (`<dir>/<blake3[0..2]>/<blake3>.chunk`).
///
/// Zero SQLite/redb/flock contention across simultaneous Pods, resolved
/// component-by-component with `O_DIRECTORY | O_NOFOLLOW` on Unix so neither
/// ancestor nor leaf symlinks are ever followed, re-verified by BLAKE3 +
/// SHA-256 on every read, self-repairing on corrupt same-length chunks, and
/// gracefully ignored when absent, symlinked, read-only, or non-POSIX.
struct SharedCache {
    #[cfg(unix)]
    root_fd: std::os::fd::OwnedFd,
}

impl SharedCache {
    #[cfg(not(unix))]
    fn open(_path: &Path) -> Option<Self> {
        None
    }

    #[cfg(unix)]
    fn open(path: &Path) -> Option<Self> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;
        use std::path::Component;

        if path.as_os_str().is_empty() || !path.is_absolute() {
            return None;
        }
        let mut components = Vec::new();
        for comp in path.components() {
            match comp {
                Component::RootDir => {}
                Component::Normal(seg) => {
                    components.push(CString::new(seg.as_bytes()).ok()?);
                }
                Component::CurDir | Component::ParentDir | Component::Prefix(_) => return None,
            }
        }
        if components.is_empty() {
            return None;
        }
        // Walk every component from `/` using O_DIRECTORY | O_NOFOLLOW so no
        // ancestor or final symlink can ever redirect the shared CAS root.
        // SAFETY: static NUL-terminated path `/`.
        let root_raw = unsafe {
            libc::open(
                c"/".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if root_raw < 0 {
            return None;
        }
        // SAFETY: open returned a fresh descriptor.
        let mut dir_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };
        let last_idx = components.len() - 1;
        for (idx, seg) in components.iter().enumerate() {
            // SAFETY: dir_fd is live, seg is a single path component with no slashes.
            let mut next = unsafe {
                libc::openat(
                    dir_fd.as_raw_fd(),
                    seg.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if next < 0 && idx == last_idx {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    // Only create the final leaf cache directory if absent; never
                    // blindly mkdir arbitrary system ancestors.
                    // SAFETY: dir_fd is live and anchored without symlinks.
                    let _ = unsafe { libc::mkdirat(dir_fd.as_raw_fd(), seg.as_ptr(), 0o700) };
                    // SAFETY: reopen with O_DIRECTORY | O_NOFOLLOW.
                    next = unsafe {
                        libc::openat(
                            dir_fd.as_raw_fd(),
                            seg.as_ptr(),
                            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        )
                    };
                }
            }
            if next < 0 {
                return None;
            }
            // SAFETY: openat returned a fresh open descriptor.
            dir_fd = unsafe { OwnedFd::from_raw_fd(next) };
        }
        Some(Self { root_fd: dir_fd })
    }

    #[cfg(unix)]
    fn names(chunk: &Chunk) -> (String, String) {
        let hex = hex::encode(chunk.blake3);
        let bucket = hex[..2].to_owned();
        let file = format!("{hex}.chunk");
        (bucket, file)
    }

    #[cfg(unix)]
    fn open_bucket(&self, bucket: &str, create: bool) -> Option<std::os::fd::OwnedFd> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd};
        let c_bucket = CString::new(bucket).ok()?;
        if create {
            // SAFETY: root_fd is live, c_bucket is a 2-hex-char name without slashes.
            let _ = unsafe { libc::mkdirat(self.root_fd.as_raw_fd(), c_bucket.as_ptr(), 0o700) };
        }
        // SAFETY: openat with O_DIRECTORY | O_NOFOLLOW refuses any symlink bucket.
        let fd = unsafe {
            libc::openat(
                self.root_fd.as_raw_fd(),
                c_bucket.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: fd is a fresh open descriptor.
        Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
    }

    #[cfg(not(unix))]
    fn exists(&self, _chunk: &Chunk) -> bool {
        false
    }

    #[cfg(unix)]
    fn exists(&self, chunk: &Chunk) -> bool {
        use std::ffi::CString;
        use std::os::fd::AsRawFd;

        if chunk.len == 0 || chunk.len > CHUNK_SIZE {
            return false;
        }
        let (bucket, file_name) = Self::names(chunk);
        let Some(bucket_fd) = self.open_bucket(&bucket, false) else {
            return false;
        };
        let Ok(c_name) = CString::new(file_name) else {
            return false;
        };
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: bucket_fd is live, c_name is NUL-terminated, AT_SYMLINK_NOFOLLOW
        // inspects only the entry itself without following symlinks.
        let rc = unsafe {
            libc::fstatat(
                bucket_fd.as_raw_fd(),
                c_name.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            return false;
        }
        // SAFETY: fstatat succeeded and initialized `st`.
        let st = unsafe { st.assume_init() };
        (st.st_mode & libc::S_IFMT) == libc::S_IFREG && st.st_size == i64::from(chunk.len)
    }

    #[cfg(not(unix))]
    fn get(&self, _chunk: &Chunk) -> Option<Vec<u8>> {
        None
    }

    #[cfg(unix)]
    fn get(&self, chunk: &Chunk) -> Option<Vec<u8>> {
        use std::ffi::CString;
        use std::io::Read;
        use std::os::fd::{AsRawFd, FromRawFd};

        if chunk.len == 0 || chunk.len > CHUNK_SIZE {
            return None;
        }
        let (bucket, file_name) = Self::names(chunk);
        let bucket_fd = self.open_bucket(&bucket, false)?;
        let c_name = CString::new(file_name).ok()?;
        // SAFETY: anchored openat with O_NOFOLLOW | O_NONBLOCK prevents symlink/FIFO attacks.
        let fd = unsafe {
            libc::openat(
                bucket_fd.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: fd is a fresh open descriptor.
        let file = std::fs::File::from(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) });
        let meta = file.metadata().ok()?;
        if !meta.file_type().is_file() || meta.len() != u64::from(chunk.len) {
            return None;
        }
        let mut data = Vec::with_capacity(chunk.len as usize);
        file.take(u64::from(chunk.len) + 1)
            .read_to_end(&mut data)
            .ok()?;
        if data.len() != chunk.len as usize || chunk.check(&data).is_err() {
            return None;
        }
        Some(data)
    }

    #[cfg(not(unix))]
    fn put(&self, _chunk: &Chunk, _data: &[u8]) {}

    #[cfg(unix)]
    fn put(&self, chunk: &Chunk, data: &[u8]) {
        use std::ffi::CString;
        use std::io::Write;
        use std::os::fd::{AsRawFd, FromRawFd};

        if chunk.len == 0 || chunk.len > CHUNK_SIZE || data.len() != chunk.len as usize {
            return;
        }
        // Only skip writing if an anchored dual-hash verified copy already exists.
        // Same-length corrupt entries are atomically replaced and repaired.
        if self.get(chunk).is_some() {
            return;
        }
        let (bucket, file_name) = Self::names(chunk);
        let nonce: [u8; 8] = crate::random();
        let tmp_name = format!(".tmp.{}.{}", std::process::id(), hex::encode(nonce));
        let Some(bucket_fd) = self.open_bucket(&bucket, true) else {
            return;
        };
        let (Ok(c_final), Ok(c_tmp)) = (CString::new(file_name.as_str()), CString::new(tmp_name)) else {
            return;
        };
        // SAFETY: O_CREAT | O_EXCL | O_NOFOLLOW creates a fresh unlinked-free temp file.
        let fd = unsafe {
            libc::openat(
                bucket_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return;
        }
        // SAFETY: openat returned a fresh open descriptor.
        let mut file = std::fs::File::from(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) });
        let write_ok = match file.write_all(data) {
            Ok(()) => match file.sync_all() {
                Ok(()) => true,
                // Some network/FUSE shared volumes reject fsync with EINVAL/EOPNOTSUPP
                // even though the write succeeded; keep the atomic rename instead of
                // silently discarding every shared CAS chunk.
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
                    ) =>
                {
                    true
                }
                Err(e) => {
                    eprintln!("warning: shared CAS sync_all failed for {file_name}: {e}");
                    false
                }
            },
            Err(e) => {
                eprintln!("warning: shared CAS write failed for {file_name}: {e}");
                false
            }
        };
        drop(file);
        if !write_ok {
            // SAFETY: best-effort cleanup of incomplete temp file in bucket_fd.
            unsafe {
                libc::unlinkat(bucket_fd.as_raw_fd(), c_tmp.as_ptr(), 0);
            }
            return;
        }
        // SAFETY: atomic rename within the same anchored bucket directory.
        if unsafe {
            libc::renameat(
                bucket_fd.as_raw_fd(),
                c_tmp.as_ptr(),
                bucket_fd.as_raw_fd(),
                c_final.as_ptr(),
            )
        } != 0
        {
            // SAFETY: best-effort cleanup on rename failure (e.g. read-only mount).
            unsafe {
                libc::unlinkat(bucket_fd.as_raw_fd(), c_tmp.as_ptr(), 0);
            }
        }
    }

    #[cfg(not(unix))]
    fn sweep_stale_tmps(&self) {}

    /// Best-effort cleanup of orphaned `.tmp.*` files left by hard-killed pods
    /// (older than 15 minutes), strictly anchored via `openat`/`unlinkat`.
    #[cfg(unix)]
    fn sweep_stale_tmps(&self) {
        use std::ffi::{CStr, CString};
        use std::os::fd::AsRawFd;

        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let cutoff = now_secs.saturating_sub(15 * 60);

        for byte in 0u8..=255 {
            let bucket = format!("{byte:02x}");
            let Some(bucket_fd) = self.open_bucket(&bucket, false) else {
                continue;
            };
            // SAFETY: dup bucket_fd for fdopendir which takes ownership of the duped fd.
            let duped = unsafe { libc::fcntl(bucket_fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
            if duped < 0 {
                continue;
            }
            // SAFETY: duped is a valid directory fd owned by fdopendir.
            let dir = unsafe { libc::fdopendir(duped) };
            if dir.is_null() {
                unsafe { libc::close(duped) };
                continue;
            }
            loop {
                // SAFETY: dir is a valid open DIR stream.
                let ent = unsafe { libc::readdir(dir) };
                if ent.is_null() {
                    break;
                }
                // SAFETY: d_name is a NUL-terminated C string inside dirent.
                let name = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
                let Ok(name_str) = name.to_str() else {
                    continue;
                };
                if !name_str.starts_with(".tmp.") {
                    continue;
                }
                let Ok(c_name) = CString::new(name_str) else {
                    continue;
                };
                let mut st = std::mem::MaybeUninit::<libc::stat>::zeroed();
                // SAFETY: bucket_fd is live, c_name is NUL-terminated.
                if unsafe {
                    libc::fstatat(
                        bucket_fd.as_raw_fd(),
                        c_name.as_ptr(),
                        st.as_mut_ptr(),
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                {
                    // SAFETY: fstatat succeeded.
                    let st = unsafe { st.assume_init() };
                    let mtime = u64::try_from(st.st_mtime).unwrap_or(u64::MAX);
                    if (st.st_mode & libc::S_IFMT) == libc::S_IFREG && mtime < cutoff {
                        // SAFETY: remove stale orphaned temp file inside anchored bucket.
                        unsafe {
                            libc::unlinkat(bucket_fd.as_raw_fd(), c_name.as_ptr(), 0);
                        }
                    }
                }
            }
            // SAFETY: close DIR stream (also closes duped).
            unsafe { libc::closedir(dir) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn config(budget: u64) -> Config {
        Config {
            budget: Some(budget),
            gc_interval: Duration::from_millis(100),
            idle_ttl: None,
            shared_cache_dir: None,
        }
    }

    fn payload(seed: u32, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        while out.len() < len {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    async fn open(temp: &TempDir, config: Config) -> Store {
        Store::open_with(temp.path(), config)
            .await
            .expect("open store")
    }

    fn data_file(temp: &TempDir, hash: &Hash) -> PathBuf {
        temp.path()
            .join("data")
            .join(format!("{}.data", hex::encode(hash)))
    }

    fn dir_size(dir: &Path) -> u64 {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        entries
            .flatten()
            .filter_map(|entry| entry.metadata().ok())
            .filter(|metadata| metadata.is_file())
            .map(|metadata| metadata.len())
            .sum()
    }

    async fn wait_for(mut predicate: impl FnMut() -> bool) -> bool {
        for _ in 0..200 {
            if predicate() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        predicate()
    }

    #[test]
    fn store_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Store>();
    }

    #[tokio::test]
    async fn put_get_roundtrip() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = open(&temp, Config::default()).await;
        let data = payload(1, CHUNK_SIZE as usize);
        let chunk = Chunk::new(&data);

        assert!(store.get(&chunk).await.expect("miss").is_none());
        store.put(&chunk, &data).await.expect("put");
        assert_eq!(store.get(&chunk).await.expect("hit"), Some(data.clone()));
        let stats = store.stats().await;
        assert_eq!(stats.bytes, u64::from(CHUNK_SIZE));
        assert_eq!(stats.chunks, 1);
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn repeated_imports_and_hits() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = open(&temp, Config::default()).await;
        let data = payload(2, 4096);
        let chunk = Chunk::new(&data);

        store.put(&chunk, &data).await.expect("first");
        let before = store.stats().await;
        store.put(&chunk, &data).await.expect("repeat");
        let after = store.stats().await;
        assert_eq!(before.bytes, after.bytes);
        assert_eq!(before.chunks, after.chunks);
        assert_eq!(after.bytes, 4096);
        for _ in 0..3 {
            assert_eq!(store.get(&chunk).await.expect("hit"), Some(data.clone()));
        }
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn reopen_keeps_durable_chunks() {
        let temp = tempfile::tempdir().expect("tempdir");
        let data = payload(3, CHUNK_SIZE as usize + 99);
        let first = Chunk::new(&data[..CHUNK_SIZE as usize]);
        let second = Chunk::new(&data[CHUNK_SIZE as usize..]);
        {
            let store = open(&temp, Config::default()).await;
            store
                .put(&first, &data[..CHUNK_SIZE as usize])
                .await
                .expect("put first");
            store
                .put(&second, &data[CHUNK_SIZE as usize..])
                .await
                .expect("put second");
            store.close().await.expect("close");
        }
        let store = Store::open(temp.path()).await.expect("reopen");
        assert_eq!(store.stats().await.chunks, 2);
        assert_eq!(
            store.get(&first).await.expect("first"),
            Some(data[..CHUNK_SIZE as usize].to_vec())
        );
        assert_eq!(
            store.get(&second).await.expect("second"),
            Some(data[CHUNK_SIZE as usize..].to_vec())
        );
        let tag = store
            .inner
            .tags()
            .get(tag_name(&first.blake3))
            .await
            .expect("tag lookup");
        assert!(tag.is_some(), "chunk tag must survive a restart");
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn corruption_is_detected_and_repaired() {
        let temp = tempfile::tempdir().expect("tempdir");
        let data = payload(4, CHUNK_SIZE as usize);
        let chunk = Chunk::new(&data);
        {
            let store = open(&temp, Config::default()).await;
            store.put(&chunk, &data).await.expect("put");
            store.close().await.expect("close");
        }

        let path = data_file(&temp, &chunk.blake3);
        let mut corrupt = std::fs::read(&path).expect("read data file");
        corrupt[100] ^= 0xff;
        std::fs::write(&path, &corrupt).expect("corrupt data file");

        let store = Store::open(temp.path()).await.expect("reopen");
        assert!(store.get(&chunk).await.expect("corrupt").is_none());
        assert_eq!(store.stats().await.chunks, 0);

        store.put(&chunk, &data).await.expect("repair");
        assert_eq!(store.get(&chunk).await.expect("repaired"), Some(data));
        store.close().await.expect("close");
    }

    /// A chunk found corrupt is repaired by the next put even while the blob store still has the
    /// corrupt entry loaded in memory (here an observer holds it; otherwise only scheduling decides
    /// whether it was unloaded in between): the re-import replaces what the entry serves.
    #[tokio::test]
    async fn a_repair_replaces_a_corrupt_entry_still_loaded() {
        let temp = tempfile::tempdir().expect("tempdir");
        let data = payload(5, CHUNK_SIZE as usize);
        let chunk = Chunk::new(&data);
        {
            let store = open(&temp, Config::default()).await;
            store.put(&chunk, &data).await.expect("put");
            store.close().await.expect("close");
        }
        let path = data_file(&temp, &chunk.blake3);
        let mut corrupt = std::fs::read(&path).expect("read data file");
        corrupt[100] ^= 0xff;
        std::fs::write(&path, &corrupt).expect("corrupt data file");

        let store = Store::open(temp.path()).await.expect("reopen");
        // Load the entry and keep it loaded until the repair is read back.
        let observed = store
            .inner
            .blobs()
            .observe(BlobHash::from(chunk.blake3))
            .stream()
            .await
            .expect("observe");
        let mut observed = Box::pin(observed);
        assert!(futures_lite::StreamExt::next(&mut observed).await.is_some());

        assert!(store.get(&chunk).await.expect("corrupt").is_none());
        store.put(&chunk, &data).await.expect("repair");
        assert_eq!(store.get(&chunk).await.expect("repaired"), Some(data));
        drop(observed);
        store.close().await.expect("close");
    }
    #[tokio::test]
    async fn eviction_is_bounded_and_lru() {
        let temp = tempfile::tempdir().expect("tempdir");
        let budget = u64::from(CHUNK_SIZE) * 5 / 2;
        let store = open(&temp, config(budget)).await;
        let a = payload(10, CHUNK_SIZE as usize);
        let b = payload(11, CHUNK_SIZE as usize);
        let c = payload(12, CHUNK_SIZE as usize);
        let (ca, cb, cc) = (Chunk::new(&a), Chunk::new(&b), Chunk::new(&c));

        store.put(&ca, &a).await.expect("a");
        store.put(&cb, &b).await.expect("b");
        store.put(&cc, &c).await.expect("c");

        let stats = store.stats().await;
        assert_eq!(stats.chunks, 2);
        assert_eq!(stats.bytes, u64::from(CHUNK_SIZE) * 2);
        assert!(store.get(&ca).await.expect("a").is_none(), "a is LRU");
        assert_eq!(store.get(&cb).await.expect("b"), Some(b));
        assert_eq!(store.get(&cc).await.expect("c"), Some(c));

        let data_dir = temp.path().join("data");
        let limit = u64::from(CHUNK_SIZE) * 2 + 128 * 1024;
        assert!(
            wait_for(|| dir_size(&data_dir) <= limit).await,
            "data directory still holds {} bytes",
            dir_size(&data_dir)
        );
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn pinned_chunks_are_never_evicted() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = open(&temp, config(u64::from(CHUNK_SIZE))).await;
        let a = payload(20, CHUNK_SIZE as usize);
        let b = payload(21, CHUNK_SIZE as usize);
        let (ca, cb) = (Chunk::new(&a), Chunk::new(&b));

        store.put(&ca, &a).await.expect("a");
        store.pin(&ca).await.expect("pin");
        assert!(
            store.put(&cb, &b).await.is_err(),
            "pinned data does not make room"
        );
        assert_eq!(store.stats().await.bytes, u64::from(CHUNK_SIZE));

        store.unpin(&ca).await.expect("unpin");
        store.put(&cb, &b).await.expect("b");
        assert!(store.get(&ca).await.expect("a").is_none());
        assert_eq!(store.get(&cb).await.expect("b"), Some(b));
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn bad_chunks_are_rejected() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = open(&temp, Config::default()).await;
        let data = payload(30, 1000);
        let other = payload(31, 1000);
        let chunk = Chunk::new(&data);

        assert!(store.put(&chunk, &other).await.is_err());
        assert!(store.put(&chunk, &data[..999]).await.is_err());
        assert!(store.get(&chunk).await.expect("absent").is_none());

        let mut empty = chunk;
        empty.len = 0;
        assert!(store.get(&empty).await.is_err());
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn maintain_expires_and_trims() {
        let temp = tempfile::tempdir().expect("tempdir");
        let expiring = Config {
            budget: Some(u64::from(CHUNK_SIZE) * 8),
            gc_interval: Duration::from_millis(100),
            idle_ttl: Some(Duration::ZERO),
            shared_cache_dir: None,
        };
        let store = open(&temp, expiring).await;
        let a = payload(40, 1000);
        let b = payload(41, 2000);
        let (ca, cb) = (Chunk::new(&a), Chunk::new(&b));
        store.put(&ca, &a).await.expect("a");
        store.put(&cb, &b).await.expect("b");
        let maintenance = store.maintain().await.expect("maintain");
        assert_eq!(maintenance.evicted, 2);
        assert_eq!(maintenance.freed, 3000);
        assert_eq!(store.stats().await.chunks, 0);
        store.close().await.expect("close");

        let trimming = Config {
            budget: Some(u64::from(CHUNK_SIZE) * 7 / 2),
            gc_interval: Duration::from_millis(100),
            idle_ttl: None,
            shared_cache_dir: None,
        };
        let store = open(&temp, trimming).await;
        let a = payload(42, CHUNK_SIZE as usize);
        let b = payload(43, CHUNK_SIZE as usize);
        let c = payload(44, CHUNK_SIZE as usize);
        let (ca, cb, cc) = (Chunk::new(&a), Chunk::new(&b), Chunk::new(&c));
        store.put(&ca, &a).await.expect("a");
        store.put(&cb, &b).await.expect("b");
        store.put(&cc, &c).await.expect("c");
        assert_eq!(store.stats().await.chunks, 3);
        let maintenance = store.maintain().await.expect("maintain");
        assert_eq!(maintenance.evicted, 1);
        assert_eq!(store.stats().await.bytes, u64::from(CHUNK_SIZE) * 2);
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn stale_journal_entry_without_blob_is_dropped() {
        use std::io::Write as _;

        let temp = tempfile::tempdir().expect("tempdir");
        let data = payload(70, 4096);
        let chunk = Chunk::new(&data);
        {
            let store = open(&temp, Config::default()).await;
            store.close().await.expect("close");
        }

        // A crash between the journal write and the import leaves exactly this.
        let mut journal = std::fs::OpenOptions::new()
            .append(true)
            .open(temp.path().join(INDEX_FILE))
            .expect("open journal");
        journal
            .write_all(&encode_record(OP_PUT, &chunk.blake3, 4096, now_tick()))
            .expect("append record");
        journal.sync_all().expect("sync journal");
        drop(journal);

        let store = Store::open(temp.path()).await.expect("reopen");
        assert_eq!(store.stats().await.chunks, 1);
        assert!(store.get(&chunk).await.expect("stale").is_none());
        assert_eq!(store.stats().await.chunks, 0);
        store.put(&chunk, &data).await.expect("put");
        assert_eq!(store.get(&chunk).await.expect("hit"), Some(data));
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn torn_journal_tail_is_ignored() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(temp.path().join(INDEX_FILE), vec![0u8; 100]).expect("write junk");
        let store = Store::open(temp.path()).await.expect("open");
        assert_eq!(store.stats().await.chunks, 0);
        let data = payload(50, 512);
        let chunk = Chunk::new(&data);
        store.put(&chunk, &data).await.expect("put");
        assert_eq!(store.get(&chunk).await.expect("get"), Some(data));
        store.close().await.expect("close");

        let store = Store::open(temp.path()).await.expect("reopen");
        assert_eq!(store.stats().await.chunks, 1);
        store.close().await.expect("close");
    }

    #[tokio::test]
    async fn close_is_idempotent_and_fences_use() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = open(&temp, Config::default()).await;
        let data = payload(60, 32);
        let chunk = Chunk::new(&data);
        store.close().await.expect("close");
        store.close().await.expect("close again");
        assert!(store.get(&chunk).await.is_err());
        assert!(store.put(&chunk, &data).await.is_err());
        assert!(store.maintain().await.is_err());
        assert!(store.pin(&chunk).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shared_volume_cas_is_lock_free_verified_and_symlink_safe() {
        let shared_root = tempfile::tempdir().expect("shared");
        let shared_path = shared_root.path().canonicalize().expect("canonical");
        let w1_dir = tempfile::tempdir().expect("w1");
        let w2_dir = tempfile::tempdir().expect("w2");
        let w3_dir = tempfile::tempdir().expect("w3");

        let cfg = || Config::default().with_shared_cache_dir(Some(shared_path.clone()));
        let s1 = Arc::new(open(&w1_dir, cfg()).await);
        let s2 = Arc::new(open(&w2_dir, cfg()).await);

        // Concurrent lock-free puts of overlapping chunks from 2 stores.
        let mut chunks = Vec::new();
        for i in 0..16u32 {
            let bytes = payload(200 + i, 16 * 1024);
            chunks.push((Chunk::new(&bytes), bytes));
        }
        let c1 = chunks.clone();
        let c2 = chunks.clone();
        let (r1, r2) = tokio::join!(
            async {
                for (c, b) in &c1 {
                    s1.put_staged(c, b).await.expect("s1 put");
                }
                s1.sync().await.expect("s1 sync");
            },
            async {
                for (c, b) in c2.iter().rev() {
                    s2.put_staged(c, b).await.expect("s2 put");
                }
                s2.sync().await.expect("s2 sync");
            }
        );
        let _ = (r1, r2);

        // Fresh ephemeral store with empty local CAS hits 100% from shared volume.
        let s3 = open(&w3_dir, cfg()).await;
        for (c, b) in &chunks {
            assert_eq!(s3.get(c).await.expect("shared hit"), Some(b.clone()));
        }

        // Corrupt a shared chunk on disk -> fresh store MUST reject it (Ok(None)).
        let (bad_chunk, _) = &chunks[0];
        let hex = hex::encode(bad_chunk.blake3);
        let chunk_file = shared_path.join(&hex[..2]).join(format!("{hex}.chunk"));
        let mut tampered = std::fs::read(&chunk_file).expect("read chunk");
        tampered[0] ^= 0xff;
        std::fs::write(&chunk_file, tampered).expect("tamper");
        let w4_dir = tempfile::tempdir().expect("w4");
        let s4 = open(&w4_dir, cfg()).await;
        assert_eq!(s4.get(bad_chunk).await.expect("corrupt ignored"), None);
        // Publishing the authentic bytes must repair the same-length corrupt file!
        s4.put(bad_chunk, &chunks[0].1).await.expect("repair put");
        let w4b_dir = tempfile::tempdir().expect("w4b");
        let s4b = open(&w4b_dir, cfg()).await;
        assert_eq!(
            s4b.get(bad_chunk).await.expect("repaired hit"),
            Some(chunks[0].1.clone())
        );
        s4b.close().await.expect("close s4b");
        // Ancestor symlink must be rejected by component-by-component open.
        let anc_link = shared_root.path().join("ancestor-link");
        std::os::unix::fs::symlink(&shared_path, &anc_link).expect("ancestor symlink");
        let w_anc = tempfile::tempdir().expect("w_anc");
        let s_anc = open(
            &w_anc,
            Config::default().with_shared_cache_dir(Some(anc_link.join("nested"))),
        )
        .await;
        assert_eq!(
            s_anc
                .get(&chunks[1].0)
                .await
                .expect("ancestor symlink ignored"),
            None
        );
        s_anc.close().await.expect("close s_anc");

        // Symlinked root or symlinked chunk file MUST be rejected gracefully.
        #[cfg(unix)]
        {
            let link_root = shared_root.path().join("symlink-root");
            std::os::unix::fs::symlink(&shared_path, &link_root).expect("symlink root");
            let w5_dir = tempfile::tempdir().expect("w5");
            let s5 = open(
                &w5_dir,
                Config::default().with_shared_cache_dir(Some(link_root)),
            )
            .await;
            assert_eq!(
                s5.get(&chunks[1].0).await.expect("symlink root ignored"),
                None
            );
            s5.close().await.expect("close s5");

            let (sym_chunk, _) = &chunks[2];
            let shex = hex::encode(sym_chunk.blake3);
            let target_file = shared_path.join(&shex[..2]).join(format!("{shex}.chunk"));
            let decoy = shared_path.join("decoy");
            std::fs::copy(&target_file, &decoy).expect("copy decoy");
            std::fs::remove_file(&target_file).expect("rm target");
            std::os::unix::fs::symlink(&decoy, &target_file).expect("symlink chunk");
            let w6_dir = tempfile::tempdir().expect("w6");
            let s6 = open(&w6_dir, cfg()).await;
            assert_eq!(
                s6.get(sym_chunk).await.expect("symlink chunk ignored"),
                None
            );
            s6.close().await.expect("close s6");

            // Read-only shared dir must gracefully ignore writes without failing Store::put.
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = tempfile::tempdir().expect("ro");
            let ro_path = ro_dir.path().canonicalize().expect("ro canon");
            std::fs::set_permissions(&ro_path, std::fs::Permissions::from_mode(0o500))
                .expect("chmod ro");
            let w7_dir = tempfile::tempdir().expect("w7");
            let s7 = open(
                &w7_dir,
                Config::default().with_shared_cache_dir(Some(ro_path.clone())),
            )
            .await;
            let extra = payload(999, 4096);
            let extra_c = Chunk::new(&extra);
            s7.put(&extra_c, &extra)
                .await
                .expect("put succeeds despite read-only shared dir");
            s7.close().await.expect("close s7");
            std::fs::set_permissions(&ro_path, std::fs::Permissions::from_mode(0o700))
                .expect("restore perms");
        }

        s1.close().await.expect("close s1");
        s2.close().await.expect("close s2");
        s3.close().await.expect("close s3");
        s4.close().await.expect("close s4");
    }
}
