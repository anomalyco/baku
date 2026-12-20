//! Native authoring transactions. A script owns a private draft, never a live
//! SceneStore. Only a successful run may publish its validated BSG1 head and
//! release its file writes. A caught JS exception cannot clear a fallback.
#![forbid(unsafe_code)]
mod action_blocks;
mod boolean;
mod commands;
mod edit;
mod export;
mod extra;
mod fixed;
mod graph;
mod images;
mod imports;
mod modifiers;
mod polygons;
mod primitives;
mod ramp;
mod settings;
mod shader;
mod studio;
mod text;
mod topology;
mod vm;

use anyhow::{Context, Result, ensure};
use glam::{EulerRot, Mat4, Quat};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Debug, thiserror::Error)]
#[error("FallbackRequired: {reason}")]
pub struct FallbackRequired {
    pub reason: String,
}

impl FallbackRequired {
    /// Preserve source compatibility with CLI callers that construct this
    /// error with a single reason field.
    pub fn api(&self) -> &str {
        self.reason
            .split_once(": ")
            .map_or(&self.reason, |(api, _)| api)
    }
}

fn fallback(reason: impl Into<String>) -> anyhow::Error {
    FallbackRequired {
        reason: reason.into(),
    }
    .into()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Document {
    active: Option<String>,
    revision: u64,
    meshes: Vec<Object>,
    materials: Vec<Material>,
    camera: Option<Camera>,
    light: Option<Light>,
    // JSON-valued RNA metadata is encoded separately: postcard cannot
    // deserialize self-describing Values. Geometry stays in compact binary.
    #[serde(skip)]
    studio: Value,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Object {
    name: String,
    transform: Transform,
    geometry: Geometry,
    material: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Geometry {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
struct Transform {
    location: [f32; 3],
    #[serde(alias = "rotation_euler")]
    rotation: [f32; 3],
    scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            location: [0.; 3],
            rotation: [0.; 3],
            scale: [1.; 3],
        }
    }
}

impl Transform {
    fn matrix(&self) -> Mat4 {
        let [x, y, z] = self.rotation;
        Mat4::from_scale_rotation_translation(
            self.scale.into(),
            Quat::from_euler(EulerRot::ZYX, z, y, x),
            self.location.into(),
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Material {
    name: String,
    base_color: [f32; 4],
    roughness: f32,
    metallic: f32,
    noise_scale: f32,
    bump_strength: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "Material".into(),
            base_color: [0.8, 0.8, 0.8, 1.],
            roughness: 0.5,
            metallic: 0.,
            noise_scale: 5.,
            bump_strength: 0.,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Camera {
    transform: Transform,
    lens: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            transform: Transform::default(),
            lens: 50.,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Light {
    transform: Transform,
    kind: String,
    color: [f32; 3],
    energy: f32,
    size: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            transform: Transform::default(),
            kind: "POINT".into(),
            color: [1.; 3],
            energy: 1000.,
            size: 1.,
        }
    }
}

#[derive(Default)]
struct Draft {
    root: Option<PathBuf>,
    output_root: Option<PathBuf>,
    doc: Document,
    dirty: bool,
    writes: Vec<(PathBuf, Vec<u8>, bool)>,
}

pub fn lower_imports(source: &str) -> Result<String> {
    imports::lower(source)
}

fn stage(path: &Path, bytes: &[u8]) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(path.parent().context("missing output directory")?)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    Ok(file)
}

/// Execute one command under the named native document's exclusive writer
/// lock. `directory` is a private runtime directory selected by the host.
/// The authoring sidecar preserves names and Euler angles across invocations;
/// the evaluated snapshot is rebuilt because core mesh directories are immutable.
pub fn execute(directory: &Path, command: &str, params: &Value) -> Result<Value> {
    execute_staged(directory, None, command, params)
}

pub fn execute_staged(
    directory: &Path,
    output_root: Option<&Path>,
    command: &str,
    params: &Value,
) -> Result<Value> {
    let output_root = output_root.map(fs::canonicalize).transpose()?;
    fs::create_dir_all(directory)?;
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("writer.lock"))?;
    lock.lock()?;
    let path = directory.join("scene.bin");
    let doc = match fs::read(&path) {
        Ok(bytes) => {
            if let Some(data) = bytes.strip_prefix(b"BANS3") {
                let (mut doc, studio): (Document, &str) = postcard::from_bytes(data)
                    .map_err(|e| anyhow::anyhow!("native document: {e}"))?;
                doc.studio = serde_json::from_str(studio)?;
                doc
            } else {
                postcard::from_bytes(
                    bytes
                        .strip_prefix(b"BANS2")
                        .context("unknown native document version")?,
                )
                .map_err(|e| anyhow::anyhow!("native document: {e}"))?
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Document::default(),
        Err(e) => return Err(e.into()),
    };
    let mut draft = Draft {
        output_root,
        doc,
        ..Default::default()
    };
    let mut result = match command {
        "script.run" => vm::run(&mut draft, params)?,
        "session.info" | "session.ping" => json!({}),
        _ => draft.call(command, params)?,
    };
    if draft.dirty {
        draft.doc.revision = draft
            .doc
            .revision
            .checked_add(1)
            .context("revision exhausted")?;
    }
    let evaluated = studio::evaluated(&draft.doc)?;
    let session = graph::session(&evaluated)?;
    let head = session.head();
    let entities = evaluated.meshes.len() + studio::device_count(&evaluated);
    result["revision"] = json!(draft.doc.revision);
    if matches!(command, "session.info" | "session.ping" | "script.run") {
        result["engine"] = json!("ba-core");
        result["libbaku_loaded"] = json!(false);
        result["entities"] = json!(entities);
        // Process-local, one-shot sessions expose no subscription endpoint.
        result["subscribers"] = json!(0);
        result["root"] = json!(
            head.root()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
    }
    let mut files = Vec::new();
    for (dest, bytes, overwrite) in draft.writes {
        ensure!(!dest.is_dir(), "output is a directory");
        ensure!(
            overwrite || !dest.try_exists()?,
            "output exists: {}",
            dest.display()
        );
        files.push((stage(&dest, &bytes)?, dest, overwrite));
    }
    if draft.dirty {
        let bytes = postcard::to_extend(
            &(&draft.doc, serde_json::to_string(&draft.doc.studio)?),
            b"BANS3".to_vec(),
        )
        .map_err(|e| anyhow::anyhow!("native document: {e}"))?;
        files.push((stage(&path, &bytes)?, path, true));
    }
    for (file, dest, overwrite) in files {
        if overwrite {
            file.persist(dest)?;
        } else {
            file.persist_noclobber(dest)?;
        }
    }
    Ok(result)
}
