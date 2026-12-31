//! Serialize each finding before peak suppression. Keep a bounded byte buffer,
//! never an additional owned key (and its strings) per triangle per frame.
use crate::native_core_ops::support::validation;
use ba_core::engine_abi::CommandError;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read, Write},
};

const MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_ENTRIES: usize = 262_144;

fn limit() -> CommandError {
    validation(
        "Lint baseline limit (32 MiB or 262144 findings) exceeded; reduce the frame range or object selection",
    )
}

#[derive(Clone, Serialize, Deserialize, Hash, Eq, PartialEq)]
#[serde(untagged)]
pub(super) enum Triangle {
    // Vertex membership survives polygon/loop permutations and UV edits.
    Face([usize; 3]),
    Ordinal(usize), // v1
}

#[derive(Clone, Serialize, Deserialize, Hash, Eq, PartialEq)]
pub(super) struct Key {
    pub frame: i64,
    pub objects: Vec<String>,
    pub kind: String,
    pub triangle: Option<Triangle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
}

pub(super) struct Writer {
    file: tempfile::NamedTempFile,
    buffer: Vec<u8>,
    written: usize,
    count: usize,
}

impl Writer {
    pub fn new(path: &str) -> Result<Self, CommandError> {
        Ok(Self {
            file: super::output::stage(path.as_ref())?,
            buffer: br#"{"version":2,"entries":["#.to_vec(),
            written: 0,
            count: 0,
        })
    }

    fn flush(&mut self) -> Result<(), CommandError> {
        self.file
            .write_all(&self.buffer)
            .map_err(|e| validation(format!("Writing lint baseline: {e}")))?;
        self.written += self.buffer.len();
        self.buffer.clear();
        Ok(())
    }

    pub fn push(&mut self, key: &Key, value: f64, error: bool) -> Result<(), CommandError> {
        // A measurement that is no number has no JSON form to read back, and
        // nothing later could be compared with it.
        if !value.is_finite() {
            return Ok(());
        }
        if self.count >= MAX_ENTRIES {
            return Err(limit());
        }
        if self.count > 0 {
            self.buffer.push(b',');
        }
        serde_json::to_writer(&mut self.buffer, &(key, value, error))
            .map_err(|e| validation(e.to_string()))?;
        if self.written + self.buffer.len() + 2 > MAX_BYTES {
            return Err(limit());
        }
        if self.buffer.len() >= 64 * 1024 {
            self.flush()?;
        }
        self.count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<tempfile::NamedTempFile, CommandError> {
        self.buffer.extend_from_slice(b"]}");
        self.flush()?;
        Ok(self.file)
    }
}

#[derive(Deserialize)]
struct Entry(Key, f64, #[serde(default)] Option<bool>);

#[derive(Deserialize)]
struct Snapshot {
    version: u32,
    entries: Vec<Entry>,
}

pub(super) struct Baseline {
    // Version 1 named a triangle by its position in the mesh.
    ordinal: bool,
    entries: HashMap<Key, (f64, bool)>,
}

impl Baseline {
    pub fn load(path: &str) -> Result<Self, CommandError> {
        let file = File::open(path).map_err(|e| validation(format!("{path}: {e}")))?;
        if file
            .metadata()
            .map_err(|e| validation(e.to_string()))?
            .len()
            > MAX_BYTES as u64
        {
            return Err(limit());
        }
        let snapshot: Snapshot =
            serde_json::from_reader(BufReader::new(file.take(MAX_BYTES as u64)))
                .map_err(|e| validation(format!("Invalid baseline {path}: {e}")))?;
        if !matches!(snapshot.version, 1 | 2) {
            return Err(validation("Unsupported lint baseline version"));
        }
        if snapshot.entries.len() > MAX_ENTRIES {
            return Err(limit());
        }
        let mut entries = HashMap::with_capacity(snapshot.entries.len());
        for Entry(mut key, value, error) in snapshot.entries {
            if key.kind == "seam" {
                "clipping".clone_into(&mut key.kind);
            }
            let error = error.unwrap_or(match key.kind.as_str() {
                "uv_anisotropy" => value - 2.5 > 32. * f64::EPSILON,
                "uv_density" => value - 2. > 32. * f64::EPSILON,
                "uv_flipped" => false,
                _ => true,
            });
            entries.insert(key, (value, error));
        }
        Ok(Self {
            ordinal: snapshot.version == 1,
            entries,
        })
    }

    pub fn get(
        &self,
        key: &mut Key,
        triangle: Option<(&super::mesh::Mesh, usize)>,
    ) -> Option<(f64, bool)> {
        if self.ordinal
            && let Some((_, i)) = triangle
        {
            let face = key.triangle.replace(Triangle::Ordinal(i));
            let old = self.entries.get(key).copied();
            key.triangle = face;
            return old;
        }
        let exact = self.entries.get(key).copied();
        if exact.is_some() || self.ordinal {
            return exact;
        }
        // A quad can be tessellated on either diagonal. Only give credit for
        // an issue present on BOTH old halves, up to the lesser measurement
        // and severity. Keep the actual triangle in any newly saved snapshot.
        let (mesh, i) = triangle?;
        let alternate = mesh.other_diagonal(i)?;
        let original = key.triangle.take();
        let [a, b] = alternate.map(|mut face| {
            face.sort_unstable();
            key.triangle = Some(Triangle::Face(face));
            self.entries.get(key).copied()
        });
        key.triangle = original;
        let ((x, e), (y, f)) = (a?, b?);
        Some((x.min(y), e && f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_holds_only_measurements_it_can_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("baseline.json");
        let key = |kind: &str| Key {
            frame: 1,
            objects: vec!["A".into(), "B".into()],
            kind: kind.into(),
            triangle: None,
            layer: None,
        };
        let mut writer = Writer::new(path.to_str().unwrap()).unwrap();
        writer.push(&key("clipping"), f64::NAN, true).unwrap();
        writer.push(&key("clipping"), 2.5, true).unwrap();
        writer.push(&key("near_gap"), f64::INFINITY, false).unwrap();
        writer.finish().unwrap().persist(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("null,"), "{text}");
        let old = Baseline::load(path.to_str().unwrap()).unwrap();
        assert_eq!(old.get(&mut key("clipping"), None), Some((2.5, true)));
        assert_eq!(old.get(&mut key("near_gap"), None), None);
        // A seam is the clipping it was saved as.
        assert_eq!(old.entries.len(), 1);
    }

    #[test]
    fn unreadable_snapshots_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("baseline.json");
        for (text, message) in [
            (
                r#"{"version":3,"entries":[]}"#,
                "Unsupported lint baseline version",
            ),
            (
                r#"{"version":2,"entries":[[{"frame":1},1.0]]}"#,
                "Invalid baseline",
            ),
            (
                r#"{"version":2,"entries":[[{"frame":1,"objects":[],"kind":"x","triangle":null},null]]}"#,
                "Invalid baseline",
            ),
            ("[", "Invalid baseline"),
        ] {
            std::fs::write(&path, text).unwrap();
            let error = Baseline::load(path.to_str().unwrap()).err().expect(text);
            assert!(error.message.starts_with(message), "{}", error.message);
        }
    }
}
