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

pub(crate) struct Root {
    pub(super) path: PathBuf,
    discovered: bool,
}

impl Root {
    pub(super) fn explicit(path: PathBuf) -> Self {
        Self {
            path,
            discovered: false,
        }
    }

    /// Match the granted root in Blender's spelling (/var vs /private/var,
    /// short Windows names, verbatim prefixes). Only compare ancestors of
    /// the scene directory; never resolve through an asset symlink.
    pub(super) fn open(mut self, base: &Path) -> Option<(ba_edit::Project, Self)> {
        if !super::narrow_root(&self.path) || !self.path.is_dir() || !base.is_absolute() {
            return None;
        }
        let project = ba_edit::Project::open(&self.path).ok()?;
        let canonical = project.directory();
        if !super::narrow_root(canonical) {
            return None;
        }
        if !base.starts_with(&self.path) {
            if let Some(prefix) = base
                .ancestors()
                .find(|p| *p == canonical || p.canonicalize().is_ok_and(|real| real == canonical))
            {
                self.path = prefix.to_owned();
            } else if self.discovered {
                return None;
            }
            // An explicit fluid-only directory can be disjoint from the
            // shot. In that case require its exact spelling for every read.
        }
        Some((project, self))
    }

    pub(super) fn permits(&self, relative: &Path) -> bool {
        !self.discovered || studio_asset(relative)
    }
}

/// Only the location of a real studio shot can establish an implicit
/// boundary. Never climb in response to a missing asset or an asset path.
/// An explicit grant (even a stale or invalid one) always wins.
pub(crate) fn project_root(blend: &Path) -> Option<Root> {
    if let Some(root) = std::env::var_os("BAKU_FARM_ASSET_ROOT") {
        return Some(Root::explicit(root.into()));
    }
    studio_root(blend).map(|path| Root {
        path,
        discovered: true,
    })
}

fn marker(path: &Path, directory: bool) -> bool {
    let Ok(metadata) = path.symlink_metadata() else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    if directory {
        metadata.is_dir()
    } else {
        metadata.is_file()
    }
}

fn private_root(canonical: &Path) -> bool {
    let protected = |path: PathBuf| path.canonicalize().is_ok_and(|p| !p.starts_with(canonical));
    super::narrow_root(canonical)
        && ba_protocol::platform::home_dir().is_some_and(protected)
        && protected(std::env::temp_dir())
        && !matches!(
            canonical.to_str(),
            Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
        )
}

fn studio_root(blend: &Path) -> Option<PathBuf> {
    let shot = blend.parent()?;
    let shots = shot.parent()?;
    let root = shots.parent()?;
    if shots.file_name()? != "shots"
        || !super::narrow_root(root)
        || !blend.extension()?.eq_ignore_ascii_case("blend")
        || !blend.is_file()
    {
        return None;
    }
    let canonical = root.canonicalize().ok()?;
    if !private_root(&canonical)
        || !marker(root, true)
        || blend.canonicalize().ok()? != canonical.join(blend.strip_prefix(root).ok()?)
    {
        return None;
    }
    (marker(&root.join("project.json"), false)
        || (marker(&root.join("edit"), true) && marker(&root.join("edit/project.json"), false))
        || marker(&root.join(".git"), true)
        || marker(&root.join("assets"), true))
    .then(|| root.to_owned())
}

/// Discovery is narrower than an operator-supplied directory. Never export
/// arbitrary project metadata or hidden files just because a marker exists.
fn studio_asset(relative: &Path) -> bool {
    ["assets", "caches", "shots"]
        .iter()
        .any(|dir| relative.starts_with(dir))
        && relative
            .iter()
            .all(|part| !part.to_string_lossy().starts_with('.'))
}

impl Plan {
    pub(super) fn capture(engine: &BlenderEngine, volumes: &[&str]) -> Result<Self, &'static str> {
        let blend = PathBuf::from(engine.file_path());
        let grant = project_root(&blend)
            .and_then(|root| root.open(blend.parent()?))
            .filter(|(_, root)| blend.starts_with(&root.path));
        let files = super::eligible_rooted(
            engine,
            grant.as_ref().map(|(_, root)| root.path.as_path()),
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
                .strip_prefix(&root.path)
                .ok()
                .filter(|relative| root.permits(relative))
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
    let (project, root) = Root::explicit(alias.clone())
        .open(&real.join("shots"))
        .unwrap();
    assert_eq!(root.path, real);
    assert_eq!(
        Root::explicit(real.clone())
            .open(&alias.join("shots"))
            .unwrap()
            .1
            .path,
        alias
    );
    symlink(&dir, real.join("assets")).unwrap();
    fs::write(dir.join("escape.blend"), b"bytes").unwrap();
    assert!(project.read_scoped("assets/escape.blend", 32).is_err());
}

#[test]
fn studio_siblings_are_scoped_to_the_shot_project() {
    use std::fs;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("film");
    let shot = root.join("shots/s11/shot.blend");
    fs::create_dir_all(shot.parent().unwrap()).unwrap();
    fs::write(&shot, b"BLENDER").unwrap();
    assert!(studio_root(&shot).is_none());
    assert!(!private_root(&std::env::temp_dir().canonicalize().unwrap()));
    assert!(!private_root(
        &ba_protocol::platform::home_dir()
            .unwrap()
            .canonicalize()
            .unwrap()
    ));
    fs::create_dir(root.join("edit")).unwrap();
    fs::write(root.join("edit/project.json"), b"{}").unwrap();
    let found = studio_root(&shot).unwrap();
    assert_eq!(found, root);
    let (project, scope) = Root::explicit(found).open(shot.parent().unwrap()).unwrap();
    let prefix = scope.path;
    let resolve_shot = |path| resolve(path, &shot, Some(&prefix));
    fs::create_dir(root.join("assets")).unwrap();
    fs::write(root.join("assets/tex.png"), b"texture").unwrap();
    let asset = resolve_shot("//../../assets/tex.png").unwrap();
    assert_eq!(asset, root.join("assets/tex.png"));
    assert!(studio_asset(Path::new("caches/water/spray.bfluid")));
    assert!(!studio_asset(Path::new(".ssh/id_rsa")));
    assert!(!studio_asset(Path::new("assets/.git/config")));
    assert_eq!(
        project.read_scoped("assets/tex.png", 7).unwrap(),
        b"texture"
    );
    for bad in [
        "//../../../secret",
        "//../../../film/assets/tex.png",
        "/etc/passwd",
        "~/.ssh/id_rsa",
        r"//..\..\..\secret",
    ] {
        assert_eq!(resolve_shot(bad), Err(ASSET_OUTSIDE_ROOT), "{bad}");
    }
    let narrow = shot.parent().unwrap();
    assert_eq!(
        resolve("//../../assets/tex.png", &shot, Some(narrow)),
        Err(ASSET_OUTSIDE_ROOT)
    );
}
