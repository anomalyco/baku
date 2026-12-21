//! Only called while the broker owns both lifetime locks. The input may
//! live in the spool rather than in the render directory.
use std::{fs, io, path::Path};

const OWNER: &str = ".baku-farm-attempt";

pub(super) fn create(state: &Path) -> io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let dir = builder.prefix("render-").tempdir_in(state)?;
    fs::write(dir.path().join(OWNER), b"1")?;
    Ok(dir)
}

fn short(name: &str) -> bool {
    name.len() == 6 && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn remove(entry: fs::DirEntry, cache: bool) -> io::Result<()> {
    let name = entry.file_name();
    let Some(name) = name.to_str() else {
        return Ok(());
    };
    let path = entry.path();
    let kind = entry.file_type()?;
    if cache
        && kind.is_file()
        && name
            .strip_prefix("scene-")
            .and_then(|n| n.strip_suffix(".blend"))
            .is_some_and(short)
    {
        return fs::remove_file(path);
    }
    if !kind.is_dir() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if entry.metadata()?.file_attributes() & 0x400 != 0 {
            return Ok(());
        }
    }
    let attempt = !cache
        && name.strip_prefix("render-").is_some_and(short)
        && (path.join(OWNER).is_file() || path.join("scene.blend").is_file());
    // Before jobs lived in the marked attempt, Windows staged them beside
    // the scene spool. Only reclaim the exact legacy job namespace.
    let legacy = cache
        && name
            .strip_prefix("job-")
            .is_some_and(|id| id.len() == 16 && id.bytes().all(|c| c.is_ascii_hexdigit()));
    if attempt || legacy {
        fs::remove_dir_all(path)?;
    }
    Ok(())
}

pub(super) fn sweep(state: &Path) {
    for (path, cache) in [(state.to_path_buf(), false), (state.join("cache"), true)] {
        if path.is_symlink() {
            continue;
        }
        let entries = match fs::read_dir(path) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                eprintln!("ba: cannot inspect worker scratch: {e}");
                continue;
            }
        };
        for entry in entries {
            if let Err(error) = entry.and_then(|entry| remove(entry, cache)) {
                eprintln!("ba: skipping busy worker scratch: {error}");
            }
        }
    }
}

#[test]
fn production_scratch_without_a_scene_is_owned() {
    let state = tempfile::tempdir().unwrap();
    let root = state.path();
    let attempt = create(root).unwrap().keep();
    fs::create_dir(attempt.join("out")).unwrap();
    fs::write(attempt.join("out/frame.png"), b"partial").unwrap();
    let unrelated = root.join("render-ABC123");
    fs::create_dir(&unrelated).unwrap();
    sweep(root);
    assert!(!attempt.exists());
    assert!(unrelated.is_dir());
}

#[test]
fn legacy_windows_job_does_not_escape_cache_retention() {
    let state = tempfile::tempdir().unwrap();
    let cache = state.path().join("cache");
    let job = cache.join("job-badf00de01234567");
    fs::create_dir_all(job.join("runtime")).unwrap();
    fs::write(job.join("runtime/ba-cycles-worker.exe"), b"runtime").unwrap();
    let keep = cache.join("job-not-a-render-job");
    fs::create_dir(&keep).unwrap();
    sweep(state.path());
    assert!(!job.exists());
    assert!(keep.exists());
}
