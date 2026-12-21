//! Bounded, crash-safe local verified outbox for completed worker frames.
//!
//! When a worker's link to Home drops mid-render, Cycles finishes its leased
//! frame(s) and commits each verified PNG here atomically (temp + fsync +
//! rename). On reconnect (direct, relay or 1-hop mesh), every entry is
//! re-verified against its SHA-256 digest before flushing to Home, and removed
//! immediately upon `Committed`, `Cancel` or `Revoke`.
use crate::{Hash, Id, Recipe, leases::attempt_sequence, sha256, transfer::MAX_IMAGE};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform::{OwnerOnly, replace_file};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Maximum number of verified frames queued offline (matches max lease slice).
pub const MAX_OUTBOX_ENTRIES: usize = 64;

/// Maximum aggregate bytes stored in the local outbox (512 MiB).
pub const MAX_OUTBOX_BYTES: u64 = 512 << 20;

/// Maximum local lifetime for an unacknowledged outbox frame before pruning.
pub const OUTBOX_TTL: Duration = Duration::from_secs(900);

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const OUTBOX_DIR: &str = "outbox";
const MAX_META_BYTES: usize = 4096;
const MAX_CLEARED_RUNS: usize = 64;

/// Unique key identifying one leased unit's rendered frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutboxKey {
    pub run: Id,
    pub offer: Id,
    pub attempt: Id,
    pub ordinal: u32,
}

impl OutboxKey {
    fn stem(self) -> String {
        format!(
            "{}-{}-{}-{}",
            hex::encode(self.run),
            hex::encode(self.offer),
            hex::encode(self.attempt),
            self.ordinal
        )
    }
}

/// Durable metadata describing one verified frame in the outbox.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxMeta {
    pub key: OutboxKey,
    pub frame: i32,
    pub recipe: Recipe,
    pub profile: Hash,
    pub sha256: Hash,
    pub len: u64,
    pub timing_ms: u64,
    pub created_unix: u64,
}

struct Stored {
    meta: OutboxMeta,
    created: Instant,
}

struct Inner {
    entries: BTreeMap<OutboxKey, Stored>,
    order: VecDeque<OutboxKey>,
    total_bytes: u64,
    reserved_bytes: u64,
    reserved_entries: usize,
    in_flight_keys: BTreeSet<OutboxKey>,
    generation: u64,
    cleared_runs: VecDeque<Id>,
    max_entries: usize,
    max_bytes: u64,
}

/// Thread-safe, bounded, crash-safe local verified outbox.
///
/// Enforces strict entry and byte ceilings *before* staging to disk, uses
/// no-follow bounded file reads (`O_NOFOLLOW | O_NOCTTY | O_NONBLOCK` on Unix),
/// and fences concurrent `clear_all`/`clear_run` calls with a monotonic
/// generation counter so revoked frames can never reappear after revocation.
pub struct Outbox {
    dir: PathBuf,
    inner: Mutex<Inner>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn ensure_private_dir(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(meta.file_type().is_dir(), "outbox is not a real directory");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).context("creating outbox parent")?;
                }
                let mut builder = fs::DirBuilder::new();
                builder.mode(0o700);
                builder.create(path).context("creating outbox directory")?;
            }
            #[cfg(not(unix))]
            {
                fs::create_dir_all(path).context("creating outbox directory")?;
            }
            Ok(())
        }
        Err(err) => Err(err.into()),
    }
}

fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        if let Ok(dir) = fs::File::open(path) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Open a regular, non-symlink file with a hard byte bound (prevents symlink
/// traversal, FIFO blocking, and OOM reads).
fn read_regular_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NOCTTY | libc::O_NONBLOCK);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.file_type().is_file(),
        "outbox entry is not a regular file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.nlink() == 1, "outbox entry has multiple links");
    }
    ensure!(meta.len() <= max_bytes, "outbox file exceeds byte bound");
    let mut buf = Vec::with_capacity(meta.len().min(1 << 20) as usize);
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    ensure!(buf.len() as u64 <= max_bytes, "outbox file grew past bound");
    Ok(buf)
}

fn write_atomic_file(dir: &Path, dest: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp_name = String::from(".tmp-");
    tmp_name.push_str(&hex::encode(crate::random::<8>()));
    let tmp = dir.join(tmp_name);
    let write = || -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .owner_only()
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        replace_file(&tmp, dest)?;
        sync_dir(dir)?;
        Ok(())
    };
    if let Err(err) = write() {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

fn png_path(dir: &Path, key: OutboxKey) -> PathBuf {
    dir.join(format!("{}.png", key.stem()))
}

fn meta_path(dir: &Path, key: OutboxKey) -> PathBuf {
    dir.join(format!("{}.meta", key.stem()))
}

fn unlink_entry(dir: &Path, key: OutboxKey) {
    let _ = fs::remove_file(png_path(dir, key));
    let _ = fs::remove_file(meta_path(dir, key));
}

fn validate_png_header(png: &[u8], recipe: Recipe) -> Result<()> {
    ensure!(
        (PNG_MAGIC.len()..=MAX_IMAGE).contains(&png.len()) && png.starts_with(PNG_MAGIC),
        "invalid outbox PNG payload"
    );
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
    decoder.set_limits(png::Limits { bytes: 64 << 20 });
    let reader = decoder.read_info().context("malformed outbox PNG header")?;
    let info = reader.info();
    if let Some([w, h]) = recipe.dimensions() {
        ensure!(
            info.width == w && info.height == h,
            "outbox PNG dimensions mismatch"
        );
    }
    Ok(())
}

impl Outbox {
    /// Open or create the outbox directory under `spool`, sweeping any corrupt
    /// or leftover temporary files and recovering valid unexpired entries.
    pub fn open(spool: &Path) -> Result<Self> {
        Self::open_with_limits(spool, MAX_OUTBOX_ENTRIES, MAX_OUTBOX_BYTES)
    }

    pub fn open_with_limits(spool: &Path, max_entries: usize, max_bytes: u64) -> Result<Self> {
        ensure!(max_entries >= 1 && max_bytes >= 1024, "invalid outbox cap");
        let dir = spool.join(OUTBOX_DIR);
        ensure_private_dir(&dir)?;

        let mut inner = Inner {
            entries: BTreeMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            reserved_bytes: 0,
            reserved_entries: 0,
            in_flight_keys: BTreeSet::new(),
            generation: 0,
            cleared_runs: VecDeque::new(),
            max_entries,
            max_bytes,
        };

        let now_u = now_unix();
        let now_i = Instant::now();
        let mut recovered = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with(".tmp-") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(".meta") {
                continue;
            }
            let Ok(raw) = read_regular_bounded(&path, MAX_META_BYTES as u64) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            let Ok(meta) = postcard::from_bytes::<OutboxMeta>(&raw) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            if name != format!("{}.meta", meta.key.stem()) {
                let _ = fs::remove_file(&path);
                continue;
            }
            let age = now_u.saturating_sub(meta.created_unix);
            let expired = age >= OUTBOX_TTL.as_secs();
            let blob = png_path(&dir, meta.key);
            let intact = !expired
                && meta.len >= PNG_MAGIC.len() as u64
                && meta.len <= MAX_IMAGE as u64
                && fs::symlink_metadata(&blob)
                    .is_ok_and(|m| m.file_type().is_file() && m.len() == meta.len);
            if !intact {
                unlink_entry(&dir, meta.key);
                continue;
            }
            let created = now_i.checked_sub(Duration::from_secs(age)).unwrap_or(now_i);
            recovered.push((meta, created));
            if recovered.len() >= max_entries * 4 {
                break;
            }
        }
        recovered.sort_by_key(|(m, _)| (m.created_unix, m.key.ordinal));
        for (meta, created) in recovered {
            if inner.entries.len() >= inner.max_entries
                || inner.total_bytes.saturating_add(meta.len) > inner.max_bytes
            {
                unlink_entry(&dir, meta.key);
                continue;
            }
            inner.total_bytes += meta.len;
            inner.order.push_back(meta.key);
            inner.entries.insert(meta.key, Stored { meta, created });
        }
        // Remove any orphaned .png or extra .meta files not in the recovered set.
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(stem) = name.strip_suffix(".png") {
                    if !inner.entries.keys().any(|k| k.stem() == stem) {
                        let _ = fs::remove_file(&path);
                    }
                } else if let Some(stem) = name.strip_suffix(".meta")
                    && !inner.entries.keys().any(|k| k.stem() == stem)
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        Ok(Self {
            dir,
            inner: Mutex::new(inner),
        })
    }

    /// Persist a verified PNG frame into the bounded outbox.
    ///
    /// Validates PNG structure, reserves capacity and evicts oldest entries
    /// BEFORE writing to disk (never overshooting `max_bytes`), and checks a
    /// generation/cleared-run fence before committing so concurrent revocation
    /// or cancellation can never be resurrected.
    pub fn push(
        &self,
        key: OutboxKey,
        frame: i32,
        recipe: Recipe,
        profile: Hash,
        timing_ms: u64,
        png: &[u8],
    ) -> Result<OutboxMeta> {
        validate_png_header(png, recipe)?;
        let len = png.len() as u64;
        let digest = sha256(png);
        let meta = OutboxMeta {
            key,
            frame,
            recipe,
            profile,
            sha256: digest,
            len,
            timing_ms,
            created_unix: now_unix(),
        };
        let meta_bytes = postcard::to_allocvec(&meta)?;
        ensure!(meta_bytes.len() <= MAX_META_BYTES, "oversize outbox meta");

        // Reserve capacity and evict oldest entries BEFORE touching disk.
        let (snap_gen, evicted) = {
            let mut inner = self.inner.lock().unwrap();
            ensure!(len <= inner.max_bytes, "frame exceeds outbox byte cap");
            ensure!(
                !inner.cleared_runs.contains(&key.run),
                "outbox run was cancelled"
            );
            ensure!(
                inner.in_flight_keys.insert(key),
                "concurrent outbox write for same key"
            );
            let mut evicted = Vec::new();
            if let Some(old) = inner.entries.remove(&key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(old.meta.len);
                inner.order.retain(|k| *k != key);
                unlink_entry(&self.dir, key);
            }
            while inner.entries.len() + inner.reserved_entries >= inner.max_entries
                || inner
                    .total_bytes
                    .saturating_add(inner.reserved_bytes)
                    .saturating_add(len)
                    > inner.max_bytes
            {
                let Some(oldest) = inner.order.pop_front() else {
                    break;
                };
                if let Some(removed) = inner.entries.remove(&oldest) {
                    inner.total_bytes = inner.total_bytes.saturating_sub(removed.meta.len);
                    unlink_entry(&self.dir, oldest);
                    evicted.push(oldest);
                }
            }
            if inner.entries.len() + inner.reserved_entries >= inner.max_entries
                || inner
                    .total_bytes
                    .saturating_add(inner.reserved_bytes)
                    .saturating_add(len)
                    > inner.max_bytes
            {
                inner.in_flight_keys.remove(&key);
                bail!("outbox capacity busy");
            }
            inner.reserved_bytes += len;
            inner.reserved_entries += 1;
            (inner.generation, evicted)
        };
        let _ = evicted;

        // Write PNG and metadata atomically outside the mutex.
        let write_res = (|| -> Result<()> {
            write_atomic_file(&self.dir, &png_path(&self.dir, key), png)?;
            if let Err(err) = write_atomic_file(&self.dir, &meta_path(&self.dir, key), &meta_bytes)
            {
                let _ = fs::remove_file(png_path(&self.dir, key));
                return Err(err);
            }
            Ok(())
        })();

        let mut inner = self.inner.lock().unwrap();
        inner.reserved_bytes = inner.reserved_bytes.saturating_sub(len);
        inner.reserved_entries = inner.reserved_entries.saturating_sub(1);
        inner.in_flight_keys.remove(&key);
        write_res?;
        // Check generation and cleared-run fence before publishing into index.
        if inner.generation != snap_gen || inner.cleared_runs.contains(&key.run) {
            drop(inner);
            unlink_entry(&self.dir, key);
            bail!("outbox cleared during write");
        }
        inner.total_bytes += len;
        inner.order.push_back(key);
        inner.entries.insert(
            key,
            Stored {
                meta: meta.clone(),
                created: Instant::now(),
            },
        );
        Ok(meta)
    }

    /// Snapshot of all currently queued entries in FIFO order.
    pub fn entries(&self) -> Vec<OutboxMeta> {
        self.prune_expired();
        let inner = self.inner.lock().unwrap();
        inner
            .order
            .iter()
            .filter_map(|k| inner.entries.get(k).map(|s| s.meta.clone()))
            .collect()
    }

    /// Number of queued entries.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().entries.len()
    }

    /// True if no frames are queued.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current aggregate bytes stored.
    pub fn bytes(&self) -> u64 {
        self.inner.lock().unwrap().total_bytes
    }

    /// Read and cryptographically re-verify an outbox frame before sending.
    pub fn read_verified(&self, key: OutboxKey) -> Result<(OutboxMeta, Vec<u8>)> {
        let meta = {
            let inner = self.inner.lock().unwrap();
            inner
                .entries
                .get(&key)
                .context("outbox entry missing")?
                .meta
                .clone()
        };
        let bytes = read_regular_bounded(&png_path(&self.dir, key), MAX_IMAGE as u64)
            .context("reading outbox PNG")?;
        if bytes.len() as u64 != meta.len
            || !bytes.starts_with(PNG_MAGIC)
            || sha256(&bytes) != meta.sha256
        {
            self.remove(key);
            bail!("outbox PNG integrity mismatch");
        }
        Ok((meta, bytes))
    }

    /// Remove a single acknowledged or discarded entry from index and disk.
    pub fn remove(&self, key: OutboxKey) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let removed = if let Some(old) = inner.entries.remove(&key) {
            inner.total_bytes = inner.total_bytes.saturating_sub(old.meta.len);
            inner.order.retain(|k| *k != key);
            true
        } else {
            false
        };
        unlink_entry(&self.dir, key);
        removed
    }

    /// Remove all entries belonging to a specific run (on Cancel / completion)
    /// and record the run as cleared to fence concurrent in-flight writes.
    pub fn clear_run(&self, run: Id) -> usize {
        let mut inner = self.inner.lock().unwrap();
        if !inner.cleared_runs.contains(&run) {
            if inner.cleared_runs.len() >= MAX_CLEARED_RUNS {
                inner.cleared_runs.pop_front();
            }
            inner.cleared_runs.push_back(run);
        }
        let keys: Vec<_> = inner
            .order
            .iter()
            .copied()
            .filter(|k| k.run == run)
            .collect();
        for key in &keys {
            if let Some(old) = inner.entries.remove(key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(old.meta.len);
            }
            unlink_entry(&self.dir, *key);
        }
        inner.order.retain(|k| k.run != run);
        keys.len()
    }

    /// Wipe every entry (on worker revocation or clean shutdown) and advance
    /// the generation fence so no concurrent write can reappear.
    pub fn clear_all(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.generation = inner.generation.wrapping_add(1);
        inner.total_bytes = 0;
        inner.entries.clear();
        let keys: Vec<_> = inner.order.drain(..).collect();
        for key in keys {
            unlink_entry(&self.dir, key);
        }
    }

    /// Remove locally superseded attempts for the same leased unit.
    ///
    /// Attempt tokens carry a monotonic sequence, so when a reconnect finds
    /// two completed results for one `(run, offer, ordinal)`, the older
    /// attempt is stale. Returning the removed metadata lets the worker keep
    /// its local stale-rejection metric and structured log observable even
    /// when the frame never reaches Home.
    pub fn drop_superseded(&self) -> Vec<OutboxMeta> {
        let mut inner = self.inner.lock().unwrap();
        let mut newest: BTreeMap<(Id, Id, u32), (u64, Id)> = BTreeMap::new();
        for key in inner.entries.keys() {
            let sequence = attempt_sequence(key.attempt);
            let slot = (key.run, key.offer, key.ordinal);
            match newest.get(&slot) {
                Some((best, _)) if *best >= sequence => {}
                _ => {
                    newest.insert(slot, (sequence, key.attempt));
                }
            }
        }
        let mut removed = Vec::new();
        for key in inner.order.iter().copied().collect::<Vec<_>>() {
            let winner = newest
                .get(&(key.run, key.offer, key.ordinal))
                .map(|(_, attempt)| *attempt);
            if winner.is_some_and(|attempt| attempt != key.attempt)
                && let Some(old) = inner.entries.remove(&key)
            {
                inner.total_bytes = inner.total_bytes.saturating_sub(old.meta.len);
                unlink_entry(&self.dir, key);
                removed.push(old.meta);
            }
        }
        if !removed.is_empty() {
            let stale: BTreeSet<_> = removed.iter().map(|meta| meta.key).collect();
            inner.order.retain(|key| !stale.contains(key));
        }
        removed
    }

    /// Evict entries older than `OUTBOX_TTL`.
    pub fn prune_expired(&self) -> usize {
        let now = Instant::now();
        let mut inner = self.inner.lock().unwrap();
        let expired: Vec<_> = inner
            .entries
            .iter()
            .filter(|(_, s)| now.duration_since(s.created) >= OUTBOX_TTL)
            .map(|(k, _)| *k)
            .collect();
        for key in &expired {
            if let Some(old) = inner.entries.remove(key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(old.meta.len);
            }
            unlink_entry(&self.dir, *key);
        }
        if !expired.is_empty() {
            inner.order.retain(|k| !expired.contains(k));
        }
        expired.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Product};

    fn sample_recipe() -> Recipe {
        Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 8,
        }
    }

    fn valid_png(seed: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut e = png::Encoder::new(&mut bytes, 16, 16);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&[seed, 31, 37, 255].repeat(256))
            .unwrap();
        bytes
    }

    #[test]
    fn outbox_persists_verifies_and_recovers_across_reopen() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let outbox = Outbox::open(dir.path())?;
        let key = OutboxKey {
            run: [1; 16],
            offer: [2; 16],
            attempt: [3; 16],
            ordinal: 7,
        };
        let png = valid_png(42);
        let meta = outbox.push(key, 107, sample_recipe(), [9; 32], 55, &png)?;
        assert_eq!(outbox.len(), 1);
        assert_eq!(outbox.bytes(), png.len() as u64);
        assert_eq!(meta.sha256, sha256(&png));

        let reopened = Outbox::open(dir.path())?;
        assert_eq!(reopened.len(), 1);
        let (loaded_meta, loaded_bytes) = reopened.read_verified(key)?;
        assert_eq!(loaded_meta.sha256, meta.sha256);
        assert_eq!(loaded_bytes, png);
        assert!(reopened.remove(key));
        assert!(reopened.is_empty());
        Ok(())
    }

    #[test]
    fn outbox_enforces_entry_and_byte_caps_and_rejects_corruption() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let outbox = Outbox::open_with_limits(dir.path(), 2, 2048)?;
        let recipe = sample_recipe();
        let make_key = |ordinal| OutboxKey {
            run: [1; 16],
            offer: [2; 16],
            attempt: [3; 16],
            ordinal,
        };
        assert!(
            outbox
                .push(make_key(0), 1, recipe, [0; 32], 1, b"not a png")
                .is_err()
        );
        let mut fake = PNG_MAGIC.to_vec();
        fake.extend(std::iter::repeat_n(1u8, 32));
        assert!(
            outbox
                .push(make_key(0), 1, recipe, [0; 32], 1, &fake)
                .is_err()
        );
        outbox.push(make_key(0), 1, recipe, [0; 32], 1, &valid_png(1))?;
        outbox.push(make_key(1), 2, recipe, [0; 32], 1, &valid_png(2))?;
        outbox.push(make_key(2), 3, recipe, [0; 32], 1, &valid_png(3))?;
        assert_eq!(outbox.len(), 2);
        assert!(outbox.read_verified(make_key(0)).is_err());
        assert!(outbox.read_verified(make_key(1)).is_ok());
        assert!(outbox.read_verified(make_key(2)).is_ok());

        let corrupt_path = png_path(&dir.path().join(OUTBOX_DIR), make_key(2));
        let mut bytes = fs::read(&corrupt_path)?;
        bytes[10] ^= 0xff;
        fs::write(&corrupt_path, bytes)?;
        assert!(outbox.read_verified(make_key(2)).is_err());
        assert_eq!(outbox.len(), 1);

        outbox.clear_run([1; 16]);
        assert!(
            outbox
                .push(make_key(9), 9, recipe, [0; 32], 1, &valid_png(9))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn outbox_drops_only_superseded_attempts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let outbox = Outbox::open(dir.path())?;
        let older = crate::leases::attempt_token([1; 8], 10);
        let newer = crate::leases::attempt_token([1; 8], 11);
        let old_key = OutboxKey {
            run: [1; 16],
            offer: [2; 16],
            attempt: older,
            ordinal: 4,
        };
        let new_key = OutboxKey {
            attempt: newer,
            ..old_key
        };
        outbox.push(old_key, 7, sample_recipe(), [0; 32], 1, &valid_png(1))?;
        outbox.push(new_key, 7, sample_recipe(), [0; 32], 1, &valid_png(2))?;
        let removed = outbox.drop_superseded();
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].key, old_key);
        assert_eq!(outbox.len(), 1);
        assert!(outbox.read_verified(old_key).is_err());
        assert!(outbox.read_verified(new_key).is_ok());
        assert!(outbox.drop_superseded().is_empty());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn outbox_refuses_symlinks_on_read() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let outbox = Outbox::open(dir.path())?;
        let key = OutboxKey {
            run: [5; 16],
            offer: [2; 16],
            attempt: [3; 16],
            ordinal: 0,
        };
        let png = valid_png(7);
        outbox.push(key, 1, sample_recipe(), [0; 32], 1, &png)?;
        let target = dir.path().join("outside.png");
        fs::write(&target, &png)?;
        let p = png_path(&dir.path().join(OUTBOX_DIR), key);
        fs::remove_file(&p)?;
        std::os::unix::fs::symlink(&target, &p)?;
        assert!(
            outbox.read_verified(key).is_err(),
            "symlink in outbox MUST be refused"
        );
        Ok(())
    }
}
