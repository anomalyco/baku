//! The shared shader cache: where it lives and how it stays within config.shader_cache_size.

use ba_supervisor::ShaderCache;
use ba_supervisor::ba_protocol::BaConfig;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("ba-shader-cache-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A file of `len` bytes last modified `age` seconds before `now`.
fn file(path: &Path, len: usize, now: SystemTime, age: u64) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, vec![0u8; len]).unwrap();
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(now - Duration::from_secs(age)).unwrap();
}

/// A SPIR-V cache entry (binary and sidecar) last used `age` seconds ago.
fn spirv_entry(root: &Path, hash: &str, len: usize, now: SystemTime, age: u64) {
    let dir = root.join("blender/vk-spirv-cache");
    file(&dir.join(format!("{hash}.spv")), len, now, age);
    file(&dir.join(format!("{hash}.sidecar.bin")), 16, now, age);
}

fn exists(root: &Path, hash: &str) -> (bool, bool) {
    let dir = root.join("blender/vk-spirv-cache");
    (
        dir.join(format!("{hash}.spv")).exists(),
        dir.join(format!("{hash}.sidecar.bin")).exists(),
    )
}

#[test]
fn cache_lives_in_the_runtime_folder_unless_configured() {
    let runtime = Path::new("/runtime");
    let cache = ShaderCache::resolve(&BaConfig::default(), runtime);
    assert_eq!(cache.root, runtime.join("shader-cache"));
    let config = BaConfig {
        cache_dir: Some(PathBuf::from("/elsewhere")),
        ..BaConfig::default()
    };
    assert_eq!(
        ShaderCache::resolve(&config, runtime).root,
        Path::new("/elsewhere")
    );
}

#[test]
fn trim_drops_least_recently_used_spirv_entries_until_the_cache_fits() {
    let tmp = TempDir::new("trim");
    let cache = ShaderCache {
        root: tmp.0.join("cache"),
    };
    let now = SystemTime::now();
    // Three entries of 1016 bytes each, the oldest last used 300 s ago, and the driver's cache.
    spirv_entry(&cache.root, "old", 1000, now, 300);
    spirv_entry(&cache.root, "mid", 1000, now, 200);
    spirv_entry(&cache.root, "new", 1000, now, 100);
    file(&cache.root.join("nvidia/GLCache/a/b/blob"), 2000, now, 1000);

    // Within the bound: nothing is removed.
    let report = cache.trim(10_000).unwrap();
    assert_eq!(report.bytes_before, 5048);
    assert_eq!(report.removed_entries, 0);
    assert_eq!(exists(&cache.root, "old"), (true, true));

    // 1100 bytes over: the two least recently used entries go, both files of each.
    let report = cache.trim(5048 - 1100).unwrap();
    assert_eq!(report.removed_entries, 2);
    assert_eq!(report.removed_bytes, 2032);
    assert_eq!(exists(&cache.root, "old"), (false, false));
    assert_eq!(exists(&cache.root, "mid"), (false, false));
    assert_eq!(exists(&cache.root, "new"), (true, true));

    // The driver's own cache is counted, never removed: a bound below it empties Blender's.
    let report = cache.trim(0).unwrap();
    assert_eq!(report.removed_entries, 1);
    assert_eq!(exists(&cache.root, "new"), (false, false));
    assert!(cache.root.join("nvidia/GLCache/a/b/blob").exists());
}

#[test]
fn an_entry_read_again_is_kept_over_an_older_one() {
    let tmp = TempDir::new("touch");
    let cache = ShaderCache {
        root: tmp.0.join("cache"),
    };
    let now = SystemTime::now();
    spirv_entry(&cache.root, "first", 1000, now, 300);
    spirv_entry(&cache.root, "second", 1000, now, 200);
    // Blender touches both files of an entry it reads: "first" is now the most recently used.
    let dir = cache.root.join("blender/vk-spirv-cache");
    for name in ["first.spv", "first.sidecar.bin"] {
        let file = fs::File::options()
            .write(true)
            .open(dir.join(name))
            .unwrap();
        file.set_modified(now).unwrap();
    }
    cache.trim(1016).unwrap();
    assert_eq!(exists(&cache.root, "first"), (true, true));
    assert_eq!(exists(&cache.root, "second"), (false, false));
}

#[test]
fn a_trim_already_running_elsewhere_is_left_to_finish() {
    let tmp = TempDir::new("lock");
    let cache = ShaderCache {
        root: tmp.0.join("cache"),
    };
    let now = SystemTime::now();
    spirv_entry(&cache.root, "a", 1000, now, 100);
    let lock = fs::File::create(cache.root.join(".trim.lock")).unwrap();
    lock.lock().unwrap();
    let report = cache.trim(0).unwrap();
    assert!(report.skipped);
    assert_eq!(exists(&cache.root, "a"), (true, true));
    lock.unlock().unwrap();
    assert!(!cache.trim(0).unwrap().skipped);
    assert_eq!(exists(&cache.root, "a"), (false, false));
}
