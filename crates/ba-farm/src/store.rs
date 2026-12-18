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
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use crate::Hash;
use crate::manifest::{CHUNK_SIZE, Chunk};

/// Default logical cache budget (32 GiB).
pub const DEFAULT_BUDGET: u64 = 32 << 30;
pub(crate) const HEADROOM: u64 = 4 << 30;

fn disk_budget(limit: u64, free: u64, retained: u64) -> u64 {
    let space = free.saturating_add(retained);
    limit
        .min(space / 10 * 7)
        .min(space.saturating_sub(HEADROOM))
}

#[test]
fn retention_reserves_space_for_the_spool() {
    let limit = Config::default().budget;
    assert_eq!(limit, 32 << 30);
    assert_eq!(disk_budget(limit, 50 << 30, 0), limit);
    assert_eq!(disk_budget(5 << 30, 50 << 30, 0), 5 << 30);
    assert_eq!(disk_budget(limit, 14 << 30, 6 << 30), 14 << 30);
    assert_eq!(disk_budget(limit, 8 << 30, 0), 4 << 30);
    assert_eq!(disk_budget(limit, 3 << 30, 0), 0);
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

/// Store tuning.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Maximum logical payload bytes kept on disk.
    pub budget: u64,
    /// How often the blob store garbage collector reclaims dropped chunks.
    pub gc_interval: Duration,
    /// Drop chunks unused for this long during open and maintenance.
    pub idle_ttl: Option<Duration>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            budget: DEFAULT_BUDGET,
            gc_interval: Duration::from_secs(30),
            idle_ttl: Some(Duration::from_secs(7 * 24 * 60 * 60)),
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        if self.budget < u64::from(CHUNK_SIZE) {
            bail!(
                "chunk store budget {} is smaller than one chunk",
                self.budget
            );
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

/// A bounded BLAKE3 content-addressed cache of verified farm chunks.
pub struct Store {
    dir: PathBuf,
    config: Config,
    inner: FsStore,
    index: Mutex<Index>,
    write: Mutex<()>,
    closed: AtomicBool,
}

impl Store {
    /// Open or create the chunk store at `path` with default limits.
    pub async fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, Config::default()).await
    }

    /// Open or create the chunk store at `path` with explicit limits.
    pub async fn open_with(path: &Path, mut config: Config) -> Result<Self> {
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
        config.budget = disk_budget(config.budget, fs2::available_space(path)?, replay.bytes);
        let mut index = Index {
            entries: replay.entries,
            bytes: replay.bytes,
            pins: std::collections::HashMap::new(),
            file: open_append(&index_path).await?,
        };
        trim(&inner, &mut index, config.idle_ttl, config.budget).await?;
        compact(path, &mut index).await?;

        Ok(Self {
            dir: path.to_path_buf(),
            config,
            inner,
            index: Mutex::new(index),
            write: Mutex::new(()),
            closed: AtomicBool::new(false),
        })
    }

    pub(crate) fn budget(&self) -> u64 {
        self.config.budget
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
    /// `Ok(None)`; the caller refetches exactly this chunk once.
    pub async fn get(&self, chunk: &Chunk) -> Result<Option<Vec<u8>>> {
        self.ensure_open()?;
        if chunk.len == 0 || chunk.len > CHUNK_SIZE {
            bail!("invalid chunk length {}", chunk.len);
        }
        // Reads and writes share this fence, so a reader never observes the
        // interim journal entry of an import that is still running.
        let _write = self.write.lock().await;
        let hash = chunk.blake3;
        let stored = { self.index.lock().await.entries.get(&hash).copied() };
        let Some(entry) = stored else {
            return Ok(None);
        };
        if entry.len != chunk.len {
            let _ = self.purge(&hash).await;
            return Ok(None);
        }
        let blob = BlobHash::from(hash);
        match self.stored_size(blob).await? {
            Some(size) if size == u64::from(chunk.len) => {}
            _ => {
                let _ = self.purge(&hash).await;
                return Ok(None);
            }
        }

        let reader = self.inner.blobs().reader(blob);
        let mut limited = reader.take(u64::from(chunk.len) + 1);
        let mut data = Vec::with_capacity(chunk.len as usize);
        if limited.read_to_end(&mut data).await.is_err() {
            let _ = self.purge(&hash).await;
            return Ok(None);
        }
        if data.len() != chunk.len as usize || chunk.check(&data).is_err() {
            let _ = self.purge(&hash).await;
            return Ok(None);
        }
        self.index.lock().await.touch(&hash);
        Ok(Some(data))
    }

    /// Verify and import exactly one chunk.
    ///
    /// Already-present chunks are a hit and are not rewritten. The journal
    /// record is synced before the import, and the import is durable: chunk
    /// bytes are synced and a named tag pins the blob before this returns.
    pub async fn put(&self, chunk: &Chunk, data: &[u8]) -> Result<()> {
        self.ensure_open()?;
        chunk.check(data)?;
        let hash = chunk.blake3;
        let blob = BlobHash::from(hash);
        let _write = self.write.lock().await;

        let existing = { self.index.lock().await.entries.get(&hash).copied() };
        if let Some(entry) = existing {
            if entry.len == chunk.len && self.stored_size(blob).await? == Some(u64::from(chunk.len))
            {
                self.index.lock().await.touch(&hash);
                return Ok(());
            }
            self.purge(&hash).await?;
        }

        let need = u64::from(chunk.len);
        // Evicted tags can lag actual GC, and another tenant can consume space.
        if fs2::available_space(&self.dir)? < HEADROOM + need {
            bail!("cache disk reserve reached");
        }
        if need > self.config.budget {
            bail!(
                "chunk of {need} bytes exceeds the {} byte cache budget",
                self.config.budget
            );
        }
        {
            let mut index = self.index.lock().await;
            while index.bytes + need > self.config.budget {
                let Some(victim) = index.victim() else {
                    bail!(
                        "chunk cache budget of {} bytes is full of pinned chunks",
                        self.config.budget
                    );
                };
                evict(&self.inner, &mut index, victim).await?;
            }
        }

        // Record the chunk durably before importing it. A crash in between
        // leaves only a stale journal entry, which the next get or put drops
        // and repairs; it can never leave an untracked tag pinning bytes.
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
            if let Err(error) = append(&mut index, OP_PUT, &hash, chunk.len, tick).await {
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
        if let Err(error) = self.inner.sync_db().await {
            let _ = self.purge(&hash).await;
            return Err(anyhow::anyhow!("sync chunk store: {error}"));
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
            budget: self.config.budget,
        }
    }

    /// Expire idle chunks and trim the cache to its low-water mark.
    ///
    /// Pinned chunks are never dropped. Disk reclamation happens on the blob
    /// store's GC schedule.
    pub async fn maintain(&self) -> Result<Maintenance> {
        self.ensure_open()?;
        let _write = self.write.lock().await;
        let mut index = self.index.lock().await;
        let target = self
            .config
            .budget
            .saturating_mul(LOW_WATER_PERCENT)
            .checked_div(100)
            .unwrap_or(0);
        let maintenance = trim(&self.inner, &mut index, self.config.idle_ttl, target).await?;
        if maintenance.evicted > 0 {
            compact(&self.dir, &mut index).await?;
        }
        Ok(maintenance)
    }

    /// Compact the journal, sync the store and shut it down.
    pub async fn close(&self) -> Result<()> {
        let _write = self.write.lock().await;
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
            append(&mut index, OP_DEL, hash, 0, 0).await?;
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

async fn append(index: &mut Index, op: u8, hash: &Hash, len: u32, tick: u64) -> Result<()> {
    let record = encode_record(op, hash, len, tick);
    index
        .file
        .write_all(&record)
        .await
        .context("append chunk index")?;
    index.file.sync_data().await.context("sync chunk index")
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

async fn evict(inner: &FsStore, index: &mut Index, hash: Hash) -> Result<u64> {
    inner
        .tags()
        .delete(tag_name(&hash))
        .await
        .map_err(|error| anyhow::anyhow!("drop chunk tag: {error}"))?;
    let Some(entry) = index.entries.remove(&hash) else {
        return Ok(0);
    };
    index.bytes = index.bytes.saturating_sub(u64::from(entry.len));
    append(index, OP_DEL, &hash, 0, 0).await?;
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
            let dropped = evict(inner, index, hash).await?;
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
        let dropped = evict(inner, index, victim).await?;
        if dropped == 0 {
            break;
        }
        evicted = evicted.saturating_add(1);
        freed = freed.saturating_add(dropped);
    }

    Ok(Maintenance { evicted, freed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn config(budget: u64) -> Config {
        Config {
            budget,
            gc_interval: Duration::from_millis(100),
            idle_ttl: None,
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
            budget: u64::from(CHUNK_SIZE) * 8,
            gc_interval: Duration::from_millis(100),
            idle_ttl: Some(Duration::ZERO),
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
            budget: u64::from(CHUNK_SIZE) * 7 / 2,
            gc_interval: Duration::from_millis(100),
            idle_ttl: None,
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
}
