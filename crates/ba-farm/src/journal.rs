//! One-writer append-only ledger for accepted render results, plus the
//! content-addressed bytes it names. Records are length-prefixed, checksummed
//! and synced before a commit returns, so an acknowledgement never describes
//! only page cache. Reopening only verifies existing history; it never
//! publishes work or invents a missing result.
use crate::{Hash, Id, random, sha256};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform::{OwnerOnly, replace_file};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const VERSION: u32 = 1;
const LOG_NAME: &str = "journal.log";
const BLOBS_NAME: &str = "blobs";
const TEMP_PREFIX: &str = ".tmp-";
/// A header or commit record is about 100 bytes. The bound leaves room for a
/// future version without letting a corrupt length allocate unbounded memory.
const MAX_RECORD_PAYLOAD: u32 = 1024;
const MAX_LOG_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECORDS: usize = 100_000;
/// Matches the farm's per-image cap; the journal never accepts a frame larger
/// than one result may be.
const MAX_BLOB_BYTES: u64 = 256 * 1024 * 1024;

/// Deterministic record of one accepted unit. `peer`, `epoch` and `attempt`
/// identify the lease authority; `ordinal`, `frame` and `sha256` identify the
/// result. The journal keeps the first accepted value for an ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub peer: Hash,
    pub epoch: u64,
    pub attempt: Id,
    pub ordinal: u32,
    pub frame: i32,
    pub sha256: Hash,
}

#[derive(Serialize, Deserialize)]
enum Record {
    Header {
        version: u32,
        run: Id,
        generation: Id,
        manifest: Hash,
        recipe: Hash,
    },
    Commit {
        receipt: Receipt,
        len: u64,
    },
}

#[derive(Clone, Copy)]
struct Header {
    run: Id,
    generation: Id,
    manifest: Hash,
    recipe: Hash,
}

#[derive(Clone, Copy)]
struct Committed {
    receipt: Receipt,
    len: u64,
}

pub struct Journal {
    dir: PathBuf,
    blobs: PathBuf,
    log: File,
    records: BTreeMap<u32, Committed>,
    log_len: u64,
    failed: bool,
}

impl Journal {
    /// Create a fresh generation. An existing directory for this run is never
    /// reused: reopening is `recover`, which cannot publish or replace history.
    pub fn create(
        dir: &Path,
        run: Id,
        generation: Id,
        manifest: Hash,
        recipe: Hash,
    ) -> Result<Self> {
        match fs::symlink_metadata(dir) {
            Ok(metadata) => ensure!(
                metadata.file_type().is_dir(),
                "the journal root is not a real directory"
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(dir).context("creating the journal root")?;
                restrict_dir(dir)?;
            }
            Err(error) => return Err(error).context("checking the journal root"),
        }
        let dir = dir.join(run_name(&run));
        fs::create_dir(&dir).with_context(|| {
            format!(
                "creating a fresh journal for run {}; an existing run is reopened with recover",
                hex::encode(run)
            )
        })?;
        restrict_dir(&dir)?;
        let blobs = dir.join(BLOBS_NAME);
        fs::create_dir(&blobs).context("creating the journal blob directory")?;
        restrict_dir(&blobs)?;
        if let Some(parent) = dir.parent() {
            sync_dir(parent).context("syncing the journal root")?;
        }
        let log = open_new(&dir.join(LOG_NAME))?;
        let mut journal = Self {
            dir,
            blobs,
            log,
            records: BTreeMap::new(),
            log_len: 0,
            failed: false,
        };
        journal.append(&Record::Header {
            version: VERSION,
            run,
            generation,
            manifest,
            recipe,
        })?;
        Ok(journal)
    }

    /// Called once under the broker's exclusive startup lock. A run ID is
    /// never resumed by a new Home. Require its own locked, checksummed
    /// header and validate the complete directory layout before unlinking.
    pub fn sweep_abandoned(root: &Path) -> Result<()> {
        require_real_dir(root, "journal root")?;
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(hex) = name.to_str().and_then(|n| n.strip_prefix("run-")) else {
                continue;
            };
            let mut run = [0; 16];
            if hex::decode_to_slice(hex, &mut run).is_err()
                || name != std::ffi::OsStr::new(&run_name(&run))
            {
                continue;
            }
            if let Err(e) = Self::reclaim(entry.path(), run) {
                eprintln!("ba-farm: leaving {}: {e:#}", entry.path().display());
            }
        }
        Ok(())
    }

    fn reclaim(dir: PathBuf, run: Id) -> Result<()> {
        require_real_dir(&dir, "journal run directory")?;
        let mut log = locked_log(&dir)?;
        let mut prefix = [0; 4];
        log.read_exact(&mut prefix)?;
        let len = u32::from_be_bytes(prefix);
        ensure!(
            (1..=MAX_RECORD_PAYLOAD).contains(&len),
            "invalid journal header"
        );
        let mut bytes = prefix.to_vec();
        bytes.resize(4 + len as usize, 0);
        log.read_exact(&mut bytes[4..])?;
        let mut digest = [0; 32];
        log.read_exact(&mut digest)?;
        ensure!(
            sha256(&bytes) == digest
                && matches!(postcard::from_bytes::<Record>(&bytes[4..])?,
            Record::Header{version:VERSION,run:id,..} if id==run),
            "wrong journal header"
        );
        let blobs = dir.join(BLOBS_NAME);
        Self::remove_layout(dir, blobs, log)
    }

    /// Reopen an existing generation and verify every record, checksum and
    /// stored blob. An incomplete trailing append (a crash before its sync and
    /// acknowledgement) is discarded; any other damage fails closed.
    pub fn recover(
        dir: &Path,
        run: Id,
        generation: Id,
        manifest: Hash,
        recipe: Hash,
    ) -> Result<Self> {
        let expected = Header {
            run,
            generation,
            manifest,
            recipe,
        };
        let dir = dir.join(run_name(&run));
        require_real_dir(&dir, "journal run directory")?;
        let blobs = dir.join(BLOBS_NAME);
        let mut log = locked_log(&dir)?;

        let mut data = Vec::new();
        (&mut log)
            .take(MAX_LOG_BYTES + 1)
            .read_to_end(&mut data)
            .context("reading the journal log")?;
        ensure!(
            data.len() as u64 <= MAX_LOG_BYTES,
            "journal log is too large"
        );

        let mut records = BTreeMap::new();
        let mut seen_header = false;
        let mut pos = 0usize;
        let mut tail = false;
        while pos < data.len() {
            let rest = data.len() - pos;
            if rest < 4 {
                tail = true;
                break;
            }
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().expect("four bytes"));
            ensure!(
                len > 0 && len <= MAX_RECORD_PAYLOAD,
                "journal record length is invalid at byte {pos}"
            );
            let frame_len = 4usize + len as usize + 32;
            if rest < frame_len {
                tail = true;
                break;
            }
            let payload = &data[pos + 4..pos + 4 + len as usize];
            let want = &data[pos + 4 + len as usize..pos + frame_len];
            let mut sum = Vec::with_capacity(4 + payload.len());
            sum.extend_from_slice(&data[pos..pos + 4]);
            sum.extend_from_slice(payload);
            ensure!(
                sha256(&sum).as_slice() == want,
                "journal record checksum mismatch at byte {pos}"
            );
            let record: Record = postcard::from_bytes(payload)
                .with_context(|| format!("decoding journal record at byte {pos}"))?;
            match record {
                Record::Header {
                    version,
                    run: stored_run,
                    generation: stored_generation,
                    manifest: stored_manifest,
                    recipe: stored_recipe,
                } => {
                    ensure!(pos == 0, "journal header is not the first record");
                    ensure!(version == VERSION, "unsupported journal version");
                    ensure!(
                        stored_run == expected.run
                            && stored_generation == expected.generation
                            && stored_manifest == expected.manifest
                            && stored_recipe == expected.recipe,
                        "journal belongs to a different run, generation, manifest or recipe"
                    );
                    seen_header = true;
                }
                Record::Commit { receipt, len } => {
                    ensure!(seen_header, "journal commit precedes its header");
                    ensure!(
                        records.len() < MAX_RECORDS,
                        "journal contains too many records"
                    );
                    ensure!(
                        len <= MAX_BLOB_BYTES,
                        "journal record content length is too large"
                    );
                    ensure!(
                        !records.contains_key(&receipt.ordinal),
                        "journal repeats ordinal {}",
                        receipt.ordinal
                    );
                    verify_file(&blob_path(&blobs, &receipt.sha256), len, &receipt.sha256)
                        .with_context(|| format!("verifying ordinal {}", receipt.ordinal))?;
                    records.insert(receipt.ordinal, Committed { receipt, len });
                }
            }
            pos += frame_len;
        }
        ensure!(seen_header, "journal has no header");

        if tail {
            log.set_len(pos as u64)
                .and_then(|()| log.sync_all())
                .context("removing an incomplete journal tail")?;
        }
        remove_unreferenced(&blobs, &records)?;
        log.seek(SeekFrom::End(0))
            .context("seeking the journal log")?;

        Ok(Self {
            dir,
            blobs,
            log,
            records,
            log_len: pos as u64,
            failed: false,
        })
    }

    /// Durably accept one result. True means this call published the bytes;
    /// false means an identical retransmission of the same attempt was already
    /// accepted. A different value for the ordinal is a conflict, never a
    /// replacement.
    pub fn commit(&mut self, receipt: Receipt, bytes: &[u8]) -> Result<bool> {
        ensure!(!self.failed, "journal is unusable after a failed append");
        ensure!(
            bytes.len() as u64 <= MAX_BLOB_BYTES,
            "journal content for ordinal {} is too large",
            receipt.ordinal
        );
        ensure!(
            sha256(bytes) == receipt.sha256,
            "journal content hash does not match ordinal {}",
            receipt.ordinal
        );

        if let Some(existing) = self.records.get(&receipt.ordinal) {
            if same_result(&existing.receipt, &receipt) {
                verify_file(
                    &blob_path(&self.blobs, &existing.receipt.sha256),
                    existing.len,
                    &existing.receipt.sha256,
                )
                .with_context(|| format!("verifying duplicate ordinal {}", receipt.ordinal))?;
                return Ok(false);
            }
            bail!(
                "journal ordinal {} already has a different accepted result",
                receipt.ordinal
            );
        }

        let len = bytes.len() as u64;
        let created = self.stage(bytes, &receipt.sha256)?;
        if let Err(error) = self.append(&Record::Commit { receipt, len }) {
            if created {
                let _ = fs::remove_file(blob_path(&self.blobs, &receipt.sha256));
            }
            return Err(error);
        }
        self.records
            .insert(receipt.ordinal, Committed { receipt, len });
        Ok(true)
    }

    /// The run's sole writer serializes sync and the final authority check.
    /// Revoke, expiry or cancellation during sync must leave the ordinal
    /// free for a different attempt. Blobs are shared by digest and are
    /// reclaimed with the run, not removed by ordinal.
    pub(crate) fn commit_checked<T>(
        &mut self,
        receipt: Receipt,
        bytes: &[u8],
        accept: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let before = self.log_len;
        let appended = self.commit(receipt, bytes)?;
        let result = accept();
        if appended && result.is_err() {
            self.failed = true;
            self.log.set_len(before)?;
            self.log.sync_all()?;
            self.log_len = before;
            self.records.remove(&receipt.ordinal);
            self.failed = false;
        }
        result
    }

    /// True when `ordinal` already has a durable accepted commit.
    pub fn contains(&self, ordinal: u32) -> bool {
        self.records.contains_key(&ordinal)
    }

    /// Re-read and re-hash one accepted result. A missing or altered blob is
    /// corruption, not a cache miss.
    pub fn read(&self, ordinal: u32) -> Result<Vec<u8>> {
        let committed = self
            .records
            .get(&ordinal)
            .with_context(|| format!("journal has no accepted result for ordinal {ordinal}"))?;
        read_file(
            &blob_path(&self.blobs, &committed.receipt.sha256),
            committed.len,
            &committed.receipt.sha256,
        )
    }

    /// Remove only this run's journal and blobs. Unknown entries in the run
    /// directory make cleanup fail rather than delete somebody else's data.
    pub fn cleanup(self) -> Result<()> {
        let Self {
            dir,
            blobs,
            log,
            records: _,
            log_len: _,
            failed: _,
        } = self;
        Self::remove_layout(dir, blobs, log)
    }

    fn remove_layout(dir: PathBuf, blobs: PathBuf, log: File) -> Result<()> {
        let mut blob_names = Vec::new();
        for entry in fs::read_dir(&blobs).context("listing the journal blob directory")? {
            let entry = entry.context("reading the journal blob directory")?;
            let name = entry_name(entry.file_name(), "journal blob name")?;
            ensure!(
                name.starts_with(TEMP_PREFIX) || is_blob_name(&name),
                "refusing to remove unexpected journal blob entry {name}"
            );
            ensure!(
                entry
                    .file_type()
                    .context("checking journal blob")?
                    .is_file(),
                "refusing to remove non-file journal blob entry {name}"
            );
            blob_names.push(entry.path());
        }
        for entry in fs::read_dir(&dir).context("listing the journal run directory")? {
            let entry = entry.context("reading the journal run directory")?;
            let name = entry_name(entry.file_name(), "journal entry name")?;
            ensure!(
                name == LOG_NAME || name == BLOBS_NAME,
                "refusing to remove unexpected journal entry {name}"
            );
        }
        for path in blob_names {
            remove_file_if_present(&path)?;
        }
        fs::remove_dir(&blobs).context("removing the journal blob directory")?;
        drop(log);
        remove_file_if_present(&dir.join(LOG_NAME))?;
        fs::remove_dir(&dir).context("removing the journal run directory")?;
        if let Some(parent) = dir.parent() {
            sync_dir(parent).context("syncing the journal root")?;
        }
        Ok(())
    }

    fn stage(&self, bytes: &[u8], digest: &Hash) -> Result<bool> {
        let path = blob_path(&self.blobs, digest);
        match fs::symlink_metadata(&path) {
            Ok(metadata) => {
                ensure!(
                    metadata.file_type().is_file(),
                    "journal blob {} is not a regular file",
                    hex::encode(digest)
                );
                verify_file(&path, bytes.len() as u64, digest)?;
                return Ok(false);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("checking a journal blob"),
        }

        let (temp, mut file) = loop {
            let temp = self
                .blobs
                .join(format!("{TEMP_PREFIX}{}", hex::encode(random::<16>())));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .owner_only()
                .open(&temp)
            {
                Ok(file) => break (temp, file),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error).context("creating a journal staging file"),
            }
        };
        let result = file
            .write_all(bytes)
            .and_then(|()| file.sync_all())
            .and_then(|()| {
                drop(file);
                replace_file(&temp, &path)
            })
            .and_then(|()| sync_dir(&self.blobs));
        if let Err(error) = result {
            let _ = fs::remove_file(&temp);
            return Err(error).context("staging journal content");
        }
        Ok(true)
    }

    fn append(&mut self, record: &Record) -> Result<()> {
        let payload = postcard::to_allocvec(record).context("encoding a journal record")?;
        ensure!(
            !payload.is_empty() && payload.len() <= MAX_RECORD_PAYLOAD as usize,
            "journal record is too large"
        );
        let mut frame = Vec::with_capacity(4 + payload.len() + 32);
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&payload);
        let sum = sha256(&frame);
        frame.extend_from_slice(&sum);

        let next = self
            .log_len
            .checked_add(frame.len() as u64)
            .context("journal log length overflow")?;
        ensure!(next <= MAX_LOG_BYTES, "journal log is full");

        let result = self
            .log
            .seek(SeekFrom::Start(self.log_len))
            .and_then(|_| self.log.write_all(&frame))
            .and_then(|()| self.log.sync_all());
        if let Err(error) = result {
            self.failed = true;
            let _ = self.log.set_len(self.log_len);
            let _ = self.log.seek(SeekFrom::End(0));
            return Err(error).context("appending a journal record");
        }
        self.log_len = next;
        Ok(())
    }
}

fn same_result(a: &Receipt, b: &Receipt) -> bool {
    a.ordinal == b.ordinal && a.attempt == b.attempt && a.frame == b.frame && a.sha256 == b.sha256
}

fn run_name(run: &Id) -> String {
    format!("run-{}", hex::encode(run))
}

fn blob_path(blobs: &Path, digest: &Hash) -> PathBuf {
    blobs.join(hex::encode(digest))
}

fn is_blob_name(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn entry_name(name: std::ffi::OsString, what: &str) -> Result<String> {
    name.into_string()
        .map_err(|_| anyhow::anyhow!("{what} is not UTF-8"))
}

fn require_real_dir(path: &Path, what: &str) -> Result<()> {
    let metadata = fs::symlink_metadata(path).with_context(|| format!("checking the {what}"))?;
    ensure!(
        metadata.file_type().is_dir(),
        "the {what} is not a real directory"
    );
    Ok(())
}

fn locked_log(dir: &Path) -> Result<File> {
    require_real_dir(&dir.join(BLOBS_NAME), "journal blob directory")?;
    let path = dir.join(LOG_NAME);
    ensure!(
        fs::symlink_metadata(&path)?.file_type().is_file(),
        "the journal log is not a regular file"
    );
    let log = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .context("opening the journal log")?;
    log.try_lock().context("the journal already has a writer")?;
    Ok(log)
}

fn open_new(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .owner_only()
        .open(path)
        .context("creating the journal log")?;
    file.try_lock().context("locking the journal log")?;
    Ok(file)
}

fn read_file(path: &Path, len: u64, digest: &Hash) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path).context("checking journal content")?;
    ensure!(
        metadata.file_type().is_file(),
        "journal content is not a regular file"
    );
    ensure!(
        metadata.len() == len && len <= MAX_BLOB_BYTES,
        "journal content length changed"
    );
    let mut file = File::open(path).context("opening journal content")?;
    let mut bytes = vec![0u8; len as usize];
    file.read_exact(&mut bytes)
        .context("reading journal content")?;
    ensure!(
        sha256(&bytes) == *digest,
        "journal content checksum mismatch"
    );
    Ok(bytes)
}

fn verify_file(path: &Path, len: u64, digest: &Hash) -> Result<()> {
    let metadata = fs::symlink_metadata(path).context("checking journal content")?;
    ensure!(
        metadata.file_type().is_file(),
        "journal content is not a regular file"
    );
    ensure!(
        metadata.len() == len && len <= MAX_BLOB_BYTES,
        "journal content length changed"
    );
    let mut file = File::open(path).context("opening journal content")?;
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buf).context("reading journal content")?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let found: Hash = hasher.finalize().into();
    ensure!(found == *digest, "journal content checksum mismatch");
    Ok(())
}

fn remove_unreferenced(blobs: &Path, records: &BTreeMap<u32, Committed>) -> Result<()> {
    let referenced: BTreeSet<Hash> = records.values().map(|c| c.receipt.sha256).collect();
    let mut remove = Vec::new();
    for entry in fs::read_dir(blobs).context("listing the journal blob directory")? {
        let entry = entry.context("reading the journal blob directory")?;
        let name = entry_name(entry.file_name(), "journal blob name")?;
        let file_type = entry.file_type().context("checking a journal blob")?;
        ensure!(file_type.is_file(), "journal blob entry is not a file");
        if name.starts_with(TEMP_PREFIX) {
            remove.push(entry.path());
            continue;
        }
        ensure!(is_blob_name(&name), "unexpected journal blob entry {name}");
        let mut digest = [0u8; 32];
        hex::decode_to_slice(&name, &mut digest).expect("checked hex blob name");
        if !referenced.contains(&digest) {
            remove.push(entry.path());
        }
    }
    for path in remove {
        remove_file_if_present(&path)?;
    }
    sync_dir(blobs).context("syncing the journal blob directory")
}

fn remove_file_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("removing {}", path.display())),
    }
}

#[cfg(unix)]
fn restrict_dir(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("restricting {}", path.display()))
}

#[cfg(not(unix))]
fn restrict_dir(_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn sync_dir(path: &Path) -> std::io::Result<()> {
    let file = File::open(path)?;
    match file.sync_all() {
        // Some local filesystems do not implement fsync for directories.
        Err(error) if matches!(error.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) => Ok(()),
        result => result,
    }
}

#[cfg(not(unix))]
fn sync_dir(_path: &Path) -> std::io::Result<()> {
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> (Id, Id, Hash, Hash) {
        ([0x11; 16], [0x22; 16], [0x33; 32], [0x44; 32])
    }

    fn receipt(ordinal: u32, attempt: u8, bytes: &[u8]) -> Receipt {
        Receipt {
            peer: [0x55; 32],
            epoch: 7,
            attempt: [attempt; 16],
            ordinal,
            frame: ordinal as i32 - 2,
            sha256: sha256(bytes),
        }
    }

    fn root() -> (tempfile::TempDir, PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("journal");
        (temp, root)
    }

    fn run_dir(root: &Path, run: Id) -> PathBuf {
        root.join(run_name(&run))
    }

    fn blobs(root: &Path, run: Id) -> Vec<PathBuf> {
        fs::read_dir(run_dir(root, run).join(BLOBS_NAME))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect()
    }

    #[test]
    fn authority_lost_during_sync_does_not_claim_ordinal() {
        let dir = tempfile::tempdir().unwrap();
        let mut journal = Journal::create(dir.path(), [1; 16], [2; 16], [3; 32], [4; 32]).unwrap();
        let old = b"obsolete";
        assert!(
            journal
                .commit_checked(receipt(0, 1, old), old, || Err::<(), _>(anyhow::anyhow!(
                    "revoked"
                )))
                .is_err()
        );
        assert!(journal.read(0).is_err());
        let next = b"new";
        journal.commit(receipt(0, 2, next), next).unwrap();
        drop(journal);
        let recovered = Journal::recover(dir.path(), [1; 16], [2; 16], [3; 32], [4; 32]).unwrap();
        assert_eq!(recovered.read(0).unwrap(), next);
    }

    #[test]
    fn commit_read_duplicate_conflict_and_recovery() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();

        let first = b"first frame";
        let first_receipt = receipt(3, 1, first);
        assert!(journal.commit(first_receipt, first).unwrap());
        assert_eq!(journal.read(3).unwrap().as_slice(), first.as_slice());
        assert!(!journal.commit(first_receipt, first).unwrap());

        let mut retransmit = first_receipt;
        retransmit.epoch = 99;
        assert!(!journal.commit(retransmit, first).unwrap());

        let mut different_attempt = first_receipt;
        different_attempt.attempt = [8; 16];
        assert!(journal.commit(different_attempt, first).is_err());

        let second = b"second frame";
        assert!(journal.commit(receipt(4, 1, second), second).unwrap());
        let conflicting = b"conflicting frame";
        assert!(
            journal
                .commit(receipt(3, 2, conflicting), conflicting)
                .is_err()
        );
        assert_eq!(journal.read(3).unwrap().as_slice(), first.as_slice());
        drop(journal);

        let mut journal = Journal::recover(&root, run, generation, manifest, recipe).unwrap();
        assert_eq!(journal.read(4).unwrap().as_slice(), second.as_slice());
        let third = b"third frame";
        assert!(journal.commit(receipt(5, 1, third), third).unwrap());
        assert_eq!(journal.read(5).unwrap().as_slice(), third.as_slice());
        journal.cleanup().unwrap();
        assert!(!run_dir(&root, run).exists());
    }

    #[test]
    fn rejects_wrong_hash_without_a_record() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"pixels";
        let mut bad = receipt(0, 1, bytes);
        bad.sha256 = [0; 32];
        assert!(journal.commit(bad, bytes).is_err());
        assert!(journal.read(0).is_err());
        drop(journal);
        let journal = Journal::recover(&root, run, generation, manifest, recipe).unwrap();
        assert!(journal.read(0).is_err());
    }

    #[test]
    fn create_never_reuses_existing_history() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        assert!(Journal::create(&root, run, generation, manifest, recipe).is_err());
        drop(journal);
        assert!(Journal::recover(&root, run, generation, manifest, recipe).is_ok());
    }

    #[test]
    fn recover_requires_the_same_identity() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        drop(journal);
        assert!(
            Journal::recover(&root, run, [9; 16], manifest, recipe).is_err(),
            "a different generation must not reopen the journal"
        );
        assert!(Journal::recover(&root, run, generation, [9; 32], recipe).is_err());
        assert!(Journal::recover(&root, run, generation, manifest, recipe).is_ok());
    }

    #[test]
    fn corrupt_blob_is_corruption_not_a_miss() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"payload";
        assert!(journal.commit(receipt(0, 1, bytes), bytes).unwrap());
        let paths = blobs(&root, run);
        assert_eq!(paths.len(), 1);
        let mut data = fs::read(&paths[0]).unwrap();
        data[0] ^= 0xff;
        fs::write(&paths[0], &data).unwrap();
        assert!(journal.read(0).is_err());
        drop(journal);
        assert!(Journal::recover(&root, run, generation, manifest, recipe).is_err());
    }

    #[test]
    fn corrupt_record_fails_closed() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"payload";
        assert!(journal.commit(receipt(0, 1, bytes), bytes).unwrap());
        drop(journal);
        let log = run_dir(&root, run).join(LOG_NAME);
        let mut data = fs::read(&log).unwrap();
        let last = data.len() - 1;
        data[last] ^= 0xff;
        fs::write(&log, &data).unwrap();
        assert!(Journal::recover(&root, run, generation, manifest, recipe).is_err());
    }

    #[test]
    fn incomplete_tail_is_discarded_but_commits_survive() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let first = b"one";
        let second = b"two";
        assert!(journal.commit(receipt(0, 1, first), first).unwrap());
        assert!(journal.commit(receipt(1, 1, second), second).unwrap());
        drop(journal);

        let log_path = run_dir(&root, run).join(LOG_NAME);
        let committed = fs::read(&log_path).unwrap();
        let mut torn = committed.clone();
        torn.extend_from_slice(&[0, 0, 0, 64, 1, 2, 3]);
        fs::write(&log_path, &torn).unwrap();

        let journal = Journal::recover(&root, run, generation, manifest, recipe).unwrap();
        assert_eq!(journal.read(0).unwrap().as_slice(), first.as_slice());
        assert_eq!(journal.read(1).unwrap().as_slice(), second.as_slice());
        drop(journal);
        assert_eq!(fs::read(&log_path).unwrap(), committed);
    }

    #[test]
    fn recovery_removes_only_unreferenced_staging() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"payload";
        assert!(journal.commit(receipt(0, 1, bytes), bytes).unwrap());
        drop(journal);

        let blob_dir = run_dir(&root, run).join(BLOBS_NAME);
        let orphan = blob_dir.join("aa".repeat(32));
        let temp = blob_dir.join(format!("{TEMP_PREFIX}dead"));
        fs::write(&orphan, b"orphan").unwrap();
        fs::write(&temp, b"partial").unwrap();
        assert_eq!(fs::read_dir(&blob_dir).unwrap().count(), 3);

        let journal = Journal::recover(&root, run, generation, manifest, recipe).unwrap();
        assert_eq!(journal.read(0).unwrap().as_slice(), bytes.as_slice());
        assert!(!orphan.exists());
        assert!(!temp.exists());
        assert_eq!(fs::read_dir(&blob_dir).unwrap().count(), 1);
    }

    #[test]
    fn startup_reclaims_only_inactive_recognized_png_journals() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        journal.commit(receipt(0, 1, b"png"), b"png").unwrap();
        Journal::sweep_abandoned(&root).unwrap();
        assert_eq!(journal.read(0).unwrap(), b"png");
        drop(journal);
        let dir = run_dir(&root, run);
        fs::write(dir.join("mine"), b"keep").unwrap();
        Journal::sweep_abandoned(&root).unwrap();
        assert_eq!(blobs(&root, run).len(), 1);
        fs::remove_file(dir.join("mine")).unwrap();
        Journal::sweep_abandoned(&root).unwrap();
        assert!(!dir.exists());
    }

    #[test]
    fn cleanup_refuses_unexpected_entries() {
        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"payload";
        assert!(journal.commit(receipt(0, 1, bytes), bytes).unwrap());
        let stray = run_dir(&root, run).join("someone-elses-file");
        fs::write(&stray, b"keep me").unwrap();
        assert!(journal.cleanup().is_err());
        assert!(stray.exists());
        assert_eq!(blobs(&root, run).len(), 1);

        fs::remove_file(&stray).unwrap();
        Journal::recover(&root, run, generation, manifest, recipe)
            .unwrap()
            .cleanup()
            .unwrap();
        assert!(!run_dir(&root, run).exists());
    }

    #[cfg(unix)]
    #[test]
    fn journal_files_and_directories_are_private() {
        use std::os::unix::fs::PermissionsExt;

        let (_temp, root) = root();
        let (run, generation, manifest, recipe) = parts();
        let mut journal = Journal::create(&root, run, generation, manifest, recipe).unwrap();
        let bytes = b"payload";
        assert!(journal.commit(receipt(0, 1, bytes), bytes).unwrap());
        let dir = run_dir(&root, run);
        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(dir.join(BLOBS_NAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(dir.join(LOG_NAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        let paths = blobs(&root, run);
        assert_eq!(
            fs::metadata(&paths[0]).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}
