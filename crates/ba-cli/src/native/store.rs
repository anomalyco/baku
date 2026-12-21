//! The one store of a named session and its single owner record.
//!
//! `<runtime>/native/session-<name>/` holds the session whichever process serves it:
//! `scene.bin` and `settings.json` are the document while this CLI serves it, and the
//! file named by the owner record is the same document once ba-daemon does.
//! `session.json` is that record. It is replaced atomically and only under `routing.lock`,
//! so there is never a second owner, and no copy of the document outlives its owner.
use super::write_atomic;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const STATE: &str = "session.json";
/// The checkpoint ba-daemon opens when no saved project file holds the same bytes.
pub(super) const DOCUMENT: &str = "document.blend";

/// ba-daemon serves the session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Daemon {
    /// The supervisor generation that took the session. A name may be reused by another
    /// CLI or MCP after shutdown, so the record is bound to it, never to the name alone.
    pub generation: Option<u64>,
    /// What the in-process host could not serve.
    pub reason: String,
    /// The file the daemon opened: the store's checkpoint or the saved project file.
    /// None for a session that started on the daemon.
    pub document: Option<PathBuf>,
}

#[derive(Debug, PartialEq)]
pub(super) enum Owner {
    /// The store holds no session.
    None,
    /// This CLI serves the document in process.
    Core,
    Daemon(Daemon),
}

fn state(dir: &Path) -> Result<Value> {
    let path = dir.join(STATE);
    if path.try_exists()? {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    } else {
        Ok(json!({}))
    }
}

pub(super) fn owner(dir: &Path) -> Result<Owner> {
    let state = state(dir)?;
    if state["owner"] == "ba-daemon" {
        return Ok(Owner::Daemon(serde_json::from_value(state)?));
    }
    let held = ["scene.bin", STATE, "renderer.json"]
        .iter()
        .any(|file| dir.join(file).is_file());
    Ok(if held { Owner::Core } else { Owner::None })
}

/// Makes ba-daemon the owner: the one step that moves a session. Until it returns, the
/// in-process document is the session; afterwards that document is obsolete.
pub(super) fn assign(dir: &Path, daemon: &Daemon) -> Result<()> {
    let mut state = serde_json::to_value(daemon)?;
    state["owner"] = json!("ba-daemon");
    write_atomic(&dir.join(STATE), &serde_json::to_vec(&state)?)
}

/// Ends the ownership recorded here, with the checkpoint a daemon opened.
pub(super) fn release(dir: &Path) -> Result<()> {
    for file in [STATE, DOCUMENT] {
        let file = dir.join(file);
        if file.try_exists()? {
            fs::remove_file(file)?;
        }
    }
    Ok(())
}

/// The command accounting of a document served in this process.
pub(super) fn accounting(dir: &Path) -> Result<Value> {
    state(dir)
}

pub(super) fn account(dir: &Path, mut counts: Value) -> Result<()> {
    counts["owner"] = json!("ba-core");
    write_atomic(&dir.join(STATE), &serde_json::to_vec(&counts)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_record_names_the_owner() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        assert_eq!(owner(dir)?, Owner::None);
        fs::write(dir.join("scene.bin"), b"document")?;
        assert_eq!(owner(dir)?, Owner::Core);
        account(dir, json!({"started": 1.0, "last": 2.0, "count": 3}))?;
        assert_eq!(owner(dir)?, Owner::Core);
        assert_eq!(accounting(dir)?["count"], 3);
        let daemon = Daemon {
            generation: Some(u64::MAX - 7),
            reason: "job.list requires ba-daemon".into(),
            document: Some(dir.join(DOCUMENT)),
        };
        fs::write(dir.join(DOCUMENT), b"checkpoint")?;
        assign(dir, &daemon)?;
        // The record alone decides, whatever else a crash left in the directory.
        assert_eq!(owner(dir)?, Owner::Daemon(daemon));
        assert!(accounting(dir)?.get("count").is_none());
        release(dir)?;
        assert!(!dir.join(DOCUMENT).exists());
        assert_eq!(owner(dir)?, Owner::Core);
        fs::remove_file(dir.join("scene.bin"))?;
        assert_eq!(owner(dir)?, Owner::None);
        Ok(())
    }
}