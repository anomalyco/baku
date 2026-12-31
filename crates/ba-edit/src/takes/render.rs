use super::*;
use crate::{Op, PROJECT_SCHEMA, blob::content_id};
use std::fs::File;

struct Target {
    project: Project,
    shot: String,
    name: String,
    dir: String,
}

// Look up the lexical project first. Canonicalizing an escaped output first
// could instead register a take in a different project behind a symlink.
fn target(dir: &Path, still: Option<&Path>) -> Result<Target> {
    ensure!(
        !dir.components().any(|c| matches!(c, Component::ParentDir)),
        "invalid output"
    );
    for root in dir.ancestors().skip(1).take(6) {
        let doc = root.join("project.json");
        if doc.is_file() {
            let project = Project::open(root)?;
            ensure!(
                !doc.metadata()?.permissions().readonly(),
                "read-only project"
            );
            let head = project.stored_head()?;
            ensure!(head.schema == PROJECT_SCHEMA, "not an edit project");
            let suffix = dir.strip_prefix(root)?;
            project.local(project.root.join(suffix))?;
            let dir = relative(suffix)?;
            let parts: Vec<_> = dir.split('/').collect();
            let (shot, name) = match parts.as_slice() {
                ["shots", shot, "frames"] | ["shots", shot] if still.is_some() => {
                    let stem = still
                        .and_then(Path::file_stem)
                        .and_then(|n| n.to_str())
                        .context("invalid still")?;
                    (*shot, stem)
                }
                ["shots", shot, "frames", take] | ["shots", shot, take] => (*shot, *take),
                [.., shot, "frames", take] | [.., shot, take]
                    if head.catalog.shots.contains_key(*shot) =>
                {
                    (*shot, *take)
                }
                _ => bail!("not a take directory"),
            };
            ensure!(
                component(shot)
                    && component(name)
                    && name != "frames"
                    && !parts.iter().any(|s| s.starts_with('.')),
                "invalid take directory"
            );
            return Ok(Target {
                project,
                shot: shot.into(),
                name: name.into(),
                dir,
            });
        }
        if root.join(".git").exists() {
            break;
        }
    }
    bail!("not an edit project")
}

/// Serialize publishers targeting the same mutable delivery directory. The
/// project journal lease is separate and is never held during a render.
pub fn render_lock(dir: &Path) -> Option<File> {
    let t = target(dir, None).ok()?;
    ba_data_abi::frames::lock(&t.project.delivery_lock(&t.dir).ok()?).ok()
}

/// Lock the parent of the resolved output (the caller may have supplied
/// either a directory hint or a filename).
pub fn frame_lock(file: &Path) -> Option<File> {
    let t = target(file.parent()?, Some(file)).ok()?;
    ba_data_abi::frames::lock(&t.project.delivery_lock(&t.dir).ok()?).ok()
}

/// Called only after final publication. Missing, read-only and unrelated
/// projects must never change the success of a render.
pub fn register_render(output: &Path, frames: &[i32]) -> Option<Value> {
    register(output, frames).ok()
}

/// A degraded delivery must not re-enter the edit via a subsequent sync.
/// Call with the same delivery lease used by register_render.
pub fn mark_delivery(output: &Path, degraded: bool) -> Result<()> {
    let still = output.is_file();
    let dir = if still {
        output.parent().context("missing parent")?
    } else {
        output
    };
    let Target { project, .. } = target(dir, still.then_some(output))?;
    let path = relative(output.canonicalize()?.strip_prefix(&project.root)?)?;
    let marker = project.degraded_marker(&path)?;
    if degraded {
        ba_data_abi::frames::atomic(&marker, b"source warnings")?;
    } else if marker.try_exists()? {
        std::fs::remove_file(marker)?;
    }
    Ok(())
}

fn register(output: &Path, frames: &[i32]) -> Result<Value> {
    let still = output.is_file();
    let parent = if still {
        output.parent().context("missing parent")?
    } else {
        output
    };
    let Target {
        project: p,
        shot,
        name,
        dir,
    } = target(parent, still.then_some(output))?;
    ensure!(
        p.media(&dir)? == parent.canonicalize()?,
        "wrong take directory"
    );
    let t = p.snapshot()?;
    let disk = if still {
        let file = output
            .file_name()
            .and_then(|f| f.to_str())
            .context("missing filename")?;
        ensure!(!file.starts_with('.') && component(file), "invalid still");
        let path = format!("{dir}/{file}");
        p.local(p.root.join(&path))?;
        p.probe(&t, &shot, Some(&name), &path, false)?
    } else {
        let a = *frames.first().context("empty render")?;
        let b = frames
            .last()
            .unwrap()
            .checked_add(1)
            .context("frame overflow")?;
        ensure!(frames.iter().copied().eq(a..b), "sparse delivery");
        let files = frames
            .iter()
            .map(|f| format!("{dir}/frame_{f:04}.png"))
            .collect();
        DiskTake {
            shot: shot.clone(),
            take: name.clone(),
            path: dir,
            available: [a, b],
            frames: frames.len().try_into()?,
            files,
            movie: false,
            registered: false,
            contiguous: true,
            complete: true,
            mtime_ms: 0,
        }
    };
    let media = p.seal_disk(&disk, t.canvas)?;
    let _guard = ba_data_abi::frames::lock(&p.local(p.state.join("auto-takes.lock"))?)?;
    loop {
        let t = p.snapshot()?;
        let slot = t.shots.get(&shot);
        let (take, new) = version(slot, Some(&name), &media)?;
        let mut takes: Vec<_> = slot
            .into_iter()
            .flat_map(|s| s.takes.keys().cloned())
            .collect();
        if new {
            let ops = vec![Op::Add {
                shot: shot.clone(),
                take: take.clone(),
                media: media.clone(),
            }];
            if !p.auto_apply(t.revision, ops)? {
                continue;
            }
            takes.push(take.clone());
        }
        let active = slot.map_or(&take, |s| &s.pick);
        return Ok(
            json!({"project":p.directory(),"shot":shot,"take":take,"frames":disk.frames,"active_pick":active,"takes":takes}),
        );
    }
}

impl Project {
    pub(super) fn degraded_marker(&self, path: &str) -> Result<std::path::PathBuf> {
        let key = blake3::hash(path.to_lowercase().as_bytes());
        self.local(self.state.join(format!("delivery-{key}.stale")))
    }

    fn delivery_lock(&self, dir: &str) -> Result<std::path::PathBuf> {
        let key = blake3::hash(dir.to_lowercase().as_bytes());
        self.local(self.state.join(format!("delivery-{key}.lock")))
    }

    // Sync and explicit imports must not ingest a mix of the previous
    // delivery and a render currently publishing into the same directory.
    pub(super) fn read_delivery(&self, path: &str) -> Result<File> {
        let file = self.media(path)?;
        let dir = if file.is_dir() {
            file.as_path()
        } else {
            file.parent().context("missing parent")?
        };
        let key = relative(dir.strip_prefix(&self.root)?)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.delivery_lock(&key)?)?;
        lock.try_lock_shared().context("render in progress")?;
        Ok(lock)
    }

    pub(super) fn auto_apply(&self, rev: u64, ops: Vec<Op>) -> Result<bool> {
        let id = format!("auto:{rev}:{}", content_id(&ops)?);
        match self.apply(rev, &id, ops) {
            Ok(_) => Ok(true),
            Err(e) if e.to_string().starts_with("REV_CONFLICT:") => Ok(false),
            Err(e) => Err(e),
        }
    }
}
