//! script.run's modules: psychoscript-std's module system (static and dynamic imports, live
//! bindings, one instance of each module per run) over ba's [`Loader`]. The builtins "bpy",
//! "mathutils" and "bpy_extras.object_utils" are answered first, compiled once per process; every other specifier names a file
//! under the module paths, read through an [`FsLoader`] (read-only, confined to the paths, cached
//! by path, size and modification time) with ba's resolution: a relative import from a module
//! resolves next to it, one from the program against its file's directory or else each module
//! path in order, and a bare `kit/rig.js` under each module path. Absolute specifiers, `..` and
//! symlinks that leave the paths are refused.

use psychoscript::{CompiledModule, Limits};
use psychoscript_std::modules::{FsLoader, LoadedModule, ModuleLoader, Modules};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Canonical module roots.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Roots(pub Vec<PathBuf>);

impl Roots {
    /// Canonicalise configured roots; a missing one is an error naming it.
    pub fn new(paths: &[PathBuf]) -> Result<Self, String> {
        paths
            .iter()
            .map(|p| {
                std::fs::canonicalize(p)
                    .map_err(|e| format!("module path '{}' is not readable: {e}", p.display()))
                    .and_then(|c| {
                        if c.is_dir() {
                            Ok(c)
                        } else {
                            Err(format!("module path '{}' is not a directory", p.display()))
                        }
                    })
            })
            .collect::<Result<_, _>>()
            .map(Roots)
    }

    /// A module's name relative to the root that holds it, for errors and stack traces.
    pub fn display(&self, name: &str) -> String {
        let path = Path::new(name);
        self.0
            .iter()
            .find_map(|root| path.strip_prefix(root).ok())
            .map(|rel| rel.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| name.to_string())
    }
}

const NO_MODULE_PATHS: &str =
    "no module paths are configured (script.run module_paths or config.script_module_paths)";

fn append_ext(path: &Path, ext: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(ext);
    PathBuf::from(s)
}

fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// A specifier that names no path: a builtin, or a file under the module paths.
fn is_bare(spec: &str) -> bool {
    !spec.starts_with('.')
        && !spec.starts_with('/')
        && !spec.starts_with('\\')
        && !Path::new(spec).is_absolute()
}

/// Resolve `spec` imported from the file `from` (None: the program without a file). `Ok(None)`:
/// not a module file (a bare name such as `url`, left to psychoscript).
fn resolve(spec: &str, from: Option<&Path>, roots: &Roots) -> Result<Option<PathBuf>, String> {
    if !spec.starts_with('.') && !is_bare(spec) {
        return Err(format!(
            "import '{spec}': an absolute path is outside the module paths and refused; import relative to a module path"
        ));
    }
    let relative = !is_bare(spec);
    let bases: Vec<PathBuf> = match from {
        Some(file) if relative => vec![file.parent().unwrap_or(Path::new("")).to_path_buf()],
        // The program has no file of its own: a relative import from it resolves against each
        // module path in order, as a bare specifier does.
        _ => roots.0.clone(),
    };
    let mut escaped = false;
    for base in bases {
        let path = base.join(spec);
        let lex = lexical_normalize(&path);
        if !roots.0.iter().any(|root| lex.starts_with(root)) {
            escaped = true;
            continue;
        }
        let candidates = [
            path.clone(),
            append_ext(&path, ".js"),
            append_ext(&path, ".mjs"),
            path.join("index.js"),
        ];
        let Some(found) = candidates.iter().find(|c| c.is_file()) else {
            continue;
        };
        let canonical =
            std::fs::canonicalize(found).map_err(|e| format!("import '{spec}': {e}"))?;
        if !roots.0.iter().any(|root| canonical.starts_with(root)) {
            escaped = true;
            continue;
        }
        return Ok(Some(canonical));
    }
    if escaped {
        return Err(format!(
            "import '{spec}' resolves outside the module paths and is refused"
        ));
    }
    if relative {
        Err(format!("import '{spec}': module not found"))
    } else {
        Ok(None)
    }
}

/// What a run's file imports cost.
#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub loaded: u64,
    pub cache_hits: u64,
    pub compile_ms: f64,
}

#[derive(Default)]
struct RunStats {
    /// Each file module the run loaded, and whether its first load came from the cache.
    seen: HashMap<String, bool>,
    /// When each module given as source started compiling.
    compiling: HashMap<String, Instant>,
    compile_ms: f64,
}

/// ba's module loader: the builtins, then files under the module paths. Builtin sources are handed
/// to the module system to compile (once per module system), so `bl_ops`' table can be larger than
/// the 256 KiB a module defaults to; module files stay under `max_source_bytes`.
pub struct Loader {
    files: Option<FsLoader>,
    max_source_bytes: usize,
    stats: Mutex<RunStats>,
}

impl Loader {
    /// `entry` is the program's file, whose directory its own relative imports resolve against;
    /// `max_source_bytes` bounds each module file it reads.
    pub fn new(roots: &Roots, entry: Option<&Path>, max_source_bytes: usize) -> Self {
        let files = (!roots.0.is_empty()).then(|| {
            let roots_for = roots.clone();
            let entry = entry.map(Path::to_path_buf);
            FsLoader::in_roots(roots.0.clone())
                .with_bare_in_roots(true)
                .with_resolver(move |from, spec, _| {
                    resolve(spec, from.or(entry.as_deref()), &roots_for)
                })
        });
        Self {
            files,
            max_source_bytes,
            stats: Mutex::default(),
        }
    }

    /// Start counting a run's imports.
    pub fn begin(&self) {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = RunStats::default();
    }

    /// What the run's imports cost since [`Loader::begin`].
    pub fn stats(&self) -> Stats {
        let stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        Stats {
            loaded: stats.seen.len() as u64,
            cache_hits: stats.seen.values().filter(|hit| **hit).count() as u64,
            compile_ms: stats.compile_ms,
        }
    }
}

impl ModuleLoader for Loader {
    fn load(
        &self,
        referrer: Option<&str>,
        specifier: &str,
    ) -> Result<Option<LoadedModule>, String> {
        if let Some(source) = super::script::builtin_source(specifier) {
            return Ok(Some(LoadedModule::Source {
                id: specifier.to_string(),
                code: source.to_string(),
                typescript: false,
            }));
        }
        let Some(files) = &self.files else {
            return if is_bare(specifier) {
                Ok(None)
            } else {
                Err(format!("import '{specifier}': {NO_MODULE_PATHS}"))
            };
        };
        let loaded = files.load(referrer, specifier)?;
        if let Some(LoadedModule::Source { id, code, .. }) = &loaded
            && code.len() > self.max_source_bytes
        {
            return Err(format!(
                "module \"{id}\" is {} bytes, over config.script_max_source_bytes {}",
                code.len(),
                self.max_source_bytes
            ));
        }
        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        match &loaded {
            Some(LoadedModule::Source { id, .. }) => {
                stats.seen.entry(id.clone()).or_insert(false);
                stats.compiling.insert(id.clone(), Instant::now());
            }
            Some(LoadedModule::Compiled { id, .. }) => {
                stats.seen.entry(id.clone()).or_insert(true);
            }
            _ => {}
        }
        Ok(loaded)
    }

    fn on_compiled(&self, id: &str, module: &CompiledModule, has_tla: bool) {
        if let Some(files) = &self.files {
            files.on_compiled(id, module, has_tla);
        }
        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(started) = stats.compiling.remove(id) {
            stats.compile_ms += started.elapsed().as_secs_f64() * 1000.0;
        }
    }
}

/// The headroom the builtin modules compile with: they are Baku's own code, and the bl_ops
/// operator table alone is past the 256 KiB a module is compiled with by default. Module files are
/// still held to the caller's limit, by `Loader::new`.
const BUILTIN_SOURCE_BYTES: usize = 4 << 20;

/// The module system of runs with these module paths, program file and source limit: one per
/// process for each, so compiled modules outlive the run.
pub fn modules(
    roots: &Roots,
    entry: Option<&Path>,
    max_source_bytes: usize,
) -> (Modules, Arc<Loader>) {
    /// Module paths, the program file's directory, the source limit.
    type Key = (Vec<PathBuf>, Option<PathBuf>, usize);
    type Systems = HashMap<Key, (Modules, Arc<Loader>)>;
    static CACHE: OnceLock<Mutex<Systems>> = OnceLock::new();
    let entry_dir = entry.and_then(Path::parent).map(Path::to_path_buf);
    let key: Key = (roots.0.clone(), entry_dir, max_source_bytes);
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    cache
        .entry(key)
        .or_insert_with(|| {
            let loader = Arc::new(Loader::new(roots, entry, max_source_bytes));
            let modules = Modules::from_arc(loader.clone()).with_limits(Limits {
                // The builtins are compiled by this module system too (as sources): they get the
                // headroom; the loader keeps module files to `max_source_bytes`.
                max_source_bytes: Some(max_source_bytes.max(BUILTIN_SOURCE_BYTES)),
                ..Limits::default()
            });
            (modules, loader)
        })
        .clone()
}
