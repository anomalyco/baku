//! Blender has already traversed the library graph on open. Enumerate that
//! closure (including indirect IDs) rather than opening a second, possibly
//! different revision of every library or scanning unrelated files on disk.
use super::{ASSET_OUTSIDE_ROOT, MAX_EXPORT_BYTES, MISSING_DATA, TOO_LARGE};
use ba_protocol::farm::linked::{Index, MAX_FILES, portable};
use blender_sys::BlenderEngine;
use memmap2::Mmap;
use std::{
    io::Write,
    path::{Path, PathBuf},
};

pub fn resolve(raw: &str, base: &Path, root: Option<&Path>) -> Result<PathBuf, &'static str> {
    // Absolute paths would still name the author's machine in the worker.
    let tail = raw.strip_prefix("//").ok_or(ASSET_OUTSIDE_ROOT)?;
    if tail.is_empty() || tail.starts_with(['/', '\\']) {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    let mut path = base.parent().ok_or(ASSET_OUTSIDE_ROOT)?.to_owned();
    let root = root.ok_or(ASSET_OUTSIDE_ROOT)?;
    if !super::narrow_root(root)
        || !path.starts_with(root)
        || path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    for part in tail.split(['/', '\\']) {
        match part {
            "." | "" => (),
            ".." if path != root && path.pop() => (),
            _ if portable(part) => path.push(part),
            _ => return Err(ASSET_OUTSIDE_ROOT),
        }
    }
    if !path.starts_with(root) || path == root {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    Ok(path)
}

pub(super) struct Plan(Option<(ba_edit::Project, String, Vec<String>)>);

/// Match the *root* in Blender's spelling (/var vs /private/var, short
/// Windows paths or verbatim drive prefixes). Never canonicalize an asset
/// and strip away a symlink or junction before the scoped open.
fn grant(configured: &Path, blend: &Path) -> Option<(ba_edit::Project, PathBuf)> {
    if !super::narrow_root(configured) || !configured.is_dir() || !blend.is_absolute() {
        return None;
    }
    let project = ba_edit::Project::open(configured).ok()?;
    let canonical = project.directory();
    if !super::narrow_root(canonical) {
        return None;
    }
    let prefix = if blend.starts_with(configured) {
        configured
    } else if blend.starts_with(canonical) {
        canonical
    } else {
        blend
            .ancestors()
            .skip(1)
            .find(|p| p.canonicalize().is_ok_and(|real| real == canonical))?
    }
    .to_path_buf();
    Some((project, prefix))
}

impl Plan {
    pub(super) fn capture(engine: &BlenderEngine, volumes: &[&str]) -> Result<Self, &'static str> {
        // The operator grants the directory, never a path or common ancestor
        // chosen by a .blend. Without a grant keep the packed-only policy.
        let blend = PathBuf::from(engine.file_path());
        let grant = std::env::var_os("BAKU_FARM_ASSET_ROOT")
            .and_then(|root| grant(Path::new(&root), &blend));
        let files = super::eligible_rooted(
            engine,
            grant.as_ref().map(|(_, root)| root.as_path()),
            volumes,
        )?;
        if files.is_empty() {
            return Ok(Self(None));
        }
        if files.len() > MAX_FILES {
            return Err(TOO_LARGE);
        }
        let (project, root) = grant.ok_or(ASSET_OUTSIDE_ROOT)?;
        let relative = |path: &Path| {
            let name = path
                .strip_prefix(&root)
                .ok()
                .and_then(Path::to_str)
                .ok_or(ASSET_OUTSIDE_ROOT)?
                .replace(std::path::MAIN_SEPARATOR, "/");
            portable(&name).then_some(name).ok_or(ASSET_OUTSIDE_ROOT)
        };
        let scene = relative(&blend)?;
        let names = files
            .iter()
            .map(|p| relative(p))
            .collect::<Result<_, _>>()?;
        Ok(Self(Some((project, scene, names))))
    }

    pub(super) fn seal(self, bytes: Mmap, scratch: &Path) -> Result<Mmap, &'static str> {
        let Some((project, scene, names)) = self.0 else {
            return Ok(bytes);
        };
        let mut index = Index {
            scene,
            scene_len: bytes.len(),
            files: vec![],
        };
        let mut out = tempfile::tempfile_in(scratch).map_err(|_| "export_open_failed")?;
        out.write_all(&bytes).map_err(|_| "export_open_failed")?;
        let mut total = bytes.len();
        for name in names {
            let path = project.directory().join(&name);
            let len = project
                .with_file(&path, MAX_EXPORT_BYTES - total as u64, |input| {
                    std::io::copy(input, &mut out).map_err(Into::into)
                })
                .map_err(|_| MISSING_DATA)? as usize;
            total += len;
            index.files.push((name, len));
        }
        let footer = index.footer(total).map_err(|_| ASSET_OUTSIDE_ROOT)?;
        super::export_size((total + footer.len()) as u64)?;
        out.write_all(&footer).map_err(|_| "export_open_failed")?;
        // SAFETY: private anonymous file; sole writable handle dropped here.
        unsafe { Mmap::map(&out) }.map_err(|_| "export_map_failed")
    }
}

#[cfg(unix)]
#[test]
fn grant_accepts_an_alias_of_the_root_but_not_an_asset_link() {
    use std::{fs, os::unix::fs::symlink};
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().canonicalize().unwrap();
    let real = dir.join("studio");
    let alias = dir.join("alias");
    fs::create_dir(&real).unwrap();
    symlink(&real, &alias).unwrap();
    let (project, root) = grant(&alias, &real.join("shots/shot.blend")).unwrap();
    assert_eq!(root, real);
    assert_eq!(
        grant(&real, &alias.join("shots/shot.blend")).unwrap().1,
        alias
    );
    symlink(&dir, real.join("assets")).unwrap();
    fs::write(dir.join("escape.blend"), b"bytes").unwrap();
    assert!(project.read_scoped("assets/escape.blend", 32).is_err());
}
