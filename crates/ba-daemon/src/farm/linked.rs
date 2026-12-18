//! Reconstruct the verified input under a fresh private job directory. This
//! parses only the bounded transfer index, never Blender data. No links,
//! permissions or directory records can be supplied by the sender.
use anyhow::{Context, Result};
use ba_protocol::farm::linked::Index;
use std::{collections::BTreeSet, fs, io::Write, path::Path};

fn extract(bytes: &[u8], root: &Path) -> Result<bool> {
    let Some(index) = Index::parse(bytes).map_err(anyhow::Error::msg)? else {
        return Ok(false);
    };
    fs::create_dir(root)?;
    let mut created = BTreeSet::new();
    let mut rest = bytes;
    for (name, len) in index.entries() {
        let mut path = root.to_owned();
        let mut parts = name.split('/').peekable();
        while let Some(part) = parts.next() {
            path.push(part);
            if parts.peek().is_some() && created.insert(path.clone()) {
                fs::create_dir(&path)?;
            }
        }
        let (file, tail) = rest.split_at(len);
        fs::File::create_new(path)?.write_all(file)?;
        rest = tail;
    }
    Ok(true)
}

// On Unix large masters can exceed the render child's hard output size
// limit. Stage before launch and expose only this read-only tree. A retained
// Metal child has access to it from the first sealed task, never for writes.
#[cfg(unix)]
pub(super) async fn stage(input: &Path, job: &Path) -> Result<bool> {
    let input = fs::File::open(input)?;
    let root = job.join("linked");
    tokio::task::spawn_blocking(move || {
        // SAFETY: broker-owned immutable input, held through extraction.
        let bytes = unsafe { memmap2::Mmap::map(&input)? };
        extract(&bytes, &root)
    })
    .await?
}

pub(super) fn open(
    engine: &blender_sys::BlenderEngine,
    bundle: &ba_commands::render_export::fluids::Bundle,
    input: &Path,
) -> Result<()> {
    use super::child::Failure;
    use ba_farm::wire::Reason;
    let index = Index::parse(&bundle.bytes).map_err(anyhow::Error::msg)?;
    let root = if let Some(index) = index {
        #[cfg(unix)]
        let root = input
            .parent()
            .context("missing sandbox input directory")?
            .join("linked");
        #[cfg(windows)]
        let root = {
            let (_, output) = ba_farm::sandbox::windows::child_paths()?;
            let root = output.join("linked");
            extract(&bundle.bytes, &root)?;
            root
        };
        // Ordinary open intentionally ignores the author's recovery path.
        engine
            .file_open(root.join(index.scene))
            .context(Failure(Reason::SceneOpen))?;
        Some(root)
    } else {
        engine
            .file_open_copy(input)
            .context(Failure(Reason::SceneOpen))?;
        None
    };
    bundle
        .recheck(engine, root.as_deref())
        .map_err(anyhow::Error::msg)
        .context(Failure(Reason::SceneIneligible))
}
