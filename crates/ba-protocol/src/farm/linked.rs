//! A linked input is an ordinary exact scene (including any fluid tracks),
//! then each distinct external file, a bounded index, its u32 length and MAGIC.
//! Only project-relative names cross the wire. The sandbox opens the scene at
//! its original depth, so Blender resolves even indirect // paths natively.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MAGIC: &[u8; 8] = b"BALINK01";
pub const MAX_FILES: usize = 8192;
const MAX_INDEX: usize = 2 << 20;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    pub scene: String,
    pub scene_len: usize,
    pub files: Vec<(String, usize)>,
}

/// A single, portable spelling. Reject aliases before touching the filesystem;
/// create-new on the worker also catches case and Unicode aliases on disk.
pub fn portable(name: &str) -> bool {
    name.len() <= 1024
        && name.split('/').count() <= 64
        && name.split('/').all(|part| {
            let stem = part
                .split('.')
                .next()
                .unwrap_or_default()
                .trim_end()
                .to_ascii_uppercase();
            !part.is_empty()
                && part.len() <= 255
                && !part.ends_with(['.', ' '])
                && !part.contains(['\\', ':', '<', '>', '"', '|', '?', '*'])
                && !part.chars().any(char::is_control)
                && !matches!(
                    stem.as_str(),
                    "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                )
                && !["COM", "LPT"].iter().any(|p| {
                    stem.strip_prefix(p)
                        .is_some_and(|n| n.chars().count() == 1 && "0123456789¹²³".contains(n))
                })
        })
}

impl Index {
    pub fn entries(&self) -> impl Iterator<Item = (&str, usize)> {
        std::iter::once((self.scene.as_str(), self.scene_len))
            .chain(self.files.iter().map(|(s, n)| (s.as_str(), *n)))
    }

    fn validate(&self, payload: usize) -> Result<(), &'static str> {
        if self.files.is_empty()
            || self.files.len() > MAX_FILES
            || payload as u64 > super::MAX_SCENE_BYTES
        {
            return Err("invalid asset count or size");
        }
        let mut names = BTreeSet::new();
        let mut remaining = payload;
        for (name, len) in self.entries() {
            if len == 0 || !portable(name) || !names.insert(name.to_lowercase()) {
                return Err("invalid or duplicate linked asset");
            }
            remaining = remaining
                .checked_sub(len)
                .ok_or("invalid linked asset extent")?;
        }
        if remaining != 0 {
            return Err("unindexed linked asset bytes");
        }
        Ok(())
    }

    pub fn footer(&self, payload: usize) -> Result<Vec<u8>, &'static str> {
        self.validate(payload)?;
        let mut buf = serde_json::to_vec(self).map_err(|_| "invalid linked index")?;
        if buf.len() > MAX_INDEX {
            return Err("linked index too large");
        }
        buf.extend_from_slice(&(buf.len() as u32).to_le_bytes());
        buf.extend_from_slice(MAGIC);
        Ok(buf)
    }

    pub fn parse(bytes: &[u8]) -> Result<Option<Self>, &'static str> {
        let Some(body) = bytes.strip_suffix(MAGIC) else {
            return Ok(None);
        };
        let (body, len) = body.split_last_chunk::<4>().ok_or("short linked footer")?;
        let len = u32::from_le_bytes(*len) as usize;
        if len > MAX_INDEX || len > body.len() {
            return Err("invalid linked index length");
        }
        let payload = body.len() - len;
        let index: Self =
            serde_json::from_slice(&body[payload..]).map_err(|_| "invalid linked index")?;
        index.validate(payload)?;
        Ok(Some(index))
    }
}
