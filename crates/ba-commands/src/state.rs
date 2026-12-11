use ba_protocol::platform::scratch_dir;
use ba_supervisor::liveness::{OwnedDir, remove_unowned_dir};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub name: String,
    pub path: PathBuf,
    pub parent: Option<String>,
    pub note: String,
    pub created_at: f64,
    pub bytes: u64,
    pub objects: usize,
    /// Hash of every datablock in the snapshot's uncompressed .blend, keyed by ID code and
    /// name (crate::blend_digest::digest_blend_ids).
    pub id_digest: BTreeMap<(String, String), u64>,
}

pub struct SessionState {
    pub session_id: String,
    pub started_at: Instant,
    pub shm_dir: PathBuf,
    /// This process's ownership of `shm_dir`; None when the dir could not be made (the commands
    /// that write there report it).
    shm_owner: Option<OwnedDir>,
    pub command_count: u64,
    pub dirty: bool,
    pub shutdown_requested: bool,
    pub snapshots: BTreeMap<String, SnapshotMeta>,
    pub snapshot_order: Vec<String>,
    pub current_snapshot: Option<String>,
    pub snapshot_seq: u64,
    pub oracle_cache: Option<serde_json::Value>,
    /// Per-shot contact-sheet tiles (render.contact_sheet shots=true).
    pub shot_tiles: crate::shots::TileCache,
    /// Depsgraph evaluation left for the next command that needs it (see `eval`).
    pub eval_pending: Option<crate::eval::Pending>,
}

/// This process's own dir for `session_id` in `scratch`: `<scratch>/<session>-<pid>`. It holds
/// the session's snapshots and auto-named renders, and Blender's session temp dir (ba-daemon points
/// TMPDIR here). The process owns it as an [`OwnedDir`]: removed at a clean exit; a killed
/// process's is removed by the next sweep of the session's scratch, never a live owner's.
pub fn session_dir(scratch: &std::path::Path, session_id: &str) -> PathBuf {
    scratch.join(format!("{}-{}", session_id, std::process::id()))
}

impl SessionState {
    /// A session whose snapshot dir is [`session_dir`] in this process's scratch folder
    /// (`ba_protocol::platform::scratch_dir`).
    pub fn new(session_id: impl Into<String>) -> Self {
        let session_id = session_id.into();
        let shm_dir = session_dir(&scratch_dir(), &session_id);
        let shm_owner = OwnedDir::create(&shm_dir).ok();
        Self::with_dir(session_id, shm_dir, shm_owner)
    }

    /// A session whose snapshot dir is `dir`, which this process already owns.
    pub fn in_dir(session_id: impl Into<String>, dir: OwnedDir) -> Self {
        Self::with_dir(session_id.into(), dir.path().to_path_buf(), Some(dir))
    }

    fn with_dir(session_id: String, shm_dir: PathBuf, shm_owner: Option<OwnedDir>) -> Self {
        Self {
            session_id,
            started_at: Instant::now(),
            shm_dir,
            shm_owner,
            command_count: 0,
            dirty: false,
            shutdown_requested: false,
            snapshots: BTreeMap::new(),
            snapshot_order: Vec::new(),
            current_snapshot: None,
            snapshot_seq: 0,
            oracle_cache: None,
            shot_tiles: Default::default(),
            eval_pending: None,
        }
    }

    pub fn clear_snapshots(&mut self) {
        for meta in self.snapshots.values() {
            let _ = std::fs::remove_file(&meta.path);
        }
        self.snapshots.clear();
        self.snapshot_order.clear();
        self.current_snapshot = None;
        self.snapshot_seq = 0;
    }
}

impl Drop for SessionState {
    fn drop(&mut self) {
        // The session ends with this process: the snapshot dirs its crashed predecessors
        // left for recovery go too, then its own (dropping its owner).
        remove_other_session_dirs(&self.session_id, &self.shm_dir);
        self.shm_owner.take();
    }
}

/// Remove every `<session>-<pid>` dir beside `own` except `own` whose owner is gone. A live
/// owner's (another process running a session of the same name) is never touched, nor is any
/// while another process holds the session's life lock: its daemon may hold no lock on its dir
/// (one built before scratch dirs were owned).
fn remove_other_session_dirs(session_id: &str, own: &std::path::Path) {
    let Some(scratch) = own.parent() else {
        return;
    };
    if let Some(runtime) = scratch.parent() {
        let life = ba_supervisor::liveness::probe(&ba_supervisor::liveness::life_lock_path(
            runtime, session_id,
        ));
        if life.is_alive() && life.pid() != Some(std::process::id()) {
            return;
        }
    }
    let Ok(entries) = std::fs::read_dir(scratch) else {
        return;
    };
    let prefix = format!("{session_id}-");
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|name| name.strip_prefix(&prefix)) else {
            continue;
        };
        if !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()) && entry.path() != own {
            remove_unowned_dir(&entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_removes_every_other_snapshot_dir_of_the_session() {
        let session = format!("teartest-fix-lifecycle-drop{}", std::process::id());
        let other = scratch_dir().join(format!("{session}-1"));
        let another = scratch_dir().join(format!("{session}-2"));
        let other_session = scratch_dir().join(format!("{session}x-1"));
        for dir in [&other, &another, &other_session] {
            std::fs::create_dir_all(dir).expect("create dir");
            std::fs::write(dir.join("snap-0001.blend"), b"BLENDER").expect("write");
        }

        let state = SessionState::new(&session);
        let own = state.shm_dir.clone();
        assert!(own.is_dir());
        drop(state);

        let (other_gone, another_gone, other_session_kept) =
            (!other.exists(), !another.exists(), other_session.exists());
        for dir in [&other, &another, &other_session] {
            let _ = std::fs::remove_dir_all(dir);
        }
        assert!(!own.exists(), "own dir removed");
        assert!(
            other_gone && another_gone,
            "the session's other dirs are removed"
        );
        assert!(other_session_kept, "another session's dir is kept");
    }
}
