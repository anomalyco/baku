//! script.run's modules: psychoscript-std's module system (static and dynamic imports, live
//! bindings, one instance of each module per run) over ba's [`Loader`]. The builtins "bpy",
//! "mathutils", "bpy_extras.object_utils" and "bl_ops" are compiled once per process and shared by
//! every run (their compiled form is an immutable `Arc` in psychoscript); every other specifier
//! names a file under the module paths, read through [`Files`] (read-only, confined to the paths,
//! cached by path, size and modification time, and read with a hard byte bound) with ba's
//! resolution: a relative import from
//! a module resolves next to it, one from the program against its file's directory or else each
//! module path in order, and a bare `kit/rig.js` under each module path. Absolute specifiers, `..`
//! and symlinks that leave the paths are refused.
//!
//! `ext:<32hex>` and `ext-file:<32hex>/<rel>` specifiers (and every import made from an extension
//! module) are answered by the host-owned verified extension pin resolver instead: it never falls
//! back to the module paths, re-checks lock generation, BLAKE3 root, ABI and grants on every load,
//! and keys compiled bytecode by `(pkg_root, rel_path, blob_b3, abi)`.
//!
//! A module system is kept per (module paths, program directory, source limits) in a bounded LRU
//! cache: the compiled user modules outlive a run, and the cache cannot grow without bound (the
//! builtins are shared, so they are held once, whatever the number of systems).

use psychoscript::CompiledModule;
use psychoscript::Limits;
use psychoscript_std::modules::{LoadedModule, ModuleLoader, Modules};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

pub(super) fn is_typescript(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("ts" | "mts")
    )
}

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
        if name.starts_with("ext:") || name.starts_with(ba_ext::EXT_FILE_PREFIX) {
            return name.to_string();
        }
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

fn is_ext_id(s: &str) -> bool {
    s.starts_with("ext:") || s.starts_with(ba_ext::EXT_FILE_PREFIX)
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
    /// Each module the run loaded, and whether its first load came from the cache.
    seen: HashMap<String, bool>,
    /// When each module given as source started compiling.
    compiling: HashMap<String, Instant>,
    compile_ms: f64,
}

/// The source bounds a run's module system works under, kept apart so the stub `script.run`
/// prepends to a program does not raise the limit a module file gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceLimits {
    /// The program's entry (its own source plus the runner's stub).
    pub entry: usize,
    /// One module file under the module paths.
    pub module: usize,
}

/// The headroom the builtin modules compile with: they are Baku's own code, and the bl_ops
/// operator table alone is past the 256 KiB a psychoscript module is compiled with by default.
/// Module files are still held to the caller's limit, by [`Loader`].
const BUILTIN_SOURCE_BYTES: usize = 4 << 20;

/// The builtin modules in dependency order, compiled once per process: the specifier an import
/// names each by, with its source.
fn builtins() -> &'static [(&'static str, String)] {
    super::script::builtin_sources()
}

/// The builtin modules compiled once per process, by specifier. Preparing them on their own module
/// system, in dependency order, means each is lowered and compiled here rather than on every run:
/// a `CompiledModule` is immutable and cloned as a pointer, so runs share one compilation of ~400
/// KiB of `bl_ops` instead of re-parsing it before their first statement.
type CompiledBuiltins = HashMap<&'static str, (CompiledModule, bool)>;

fn compiled_builtins() -> &'static Result<CompiledBuiltins, String> {
    static COMPILED: OnceLock<Result<CompiledBuiltins, String>> = OnceLock::new();
    COMPILED.get_or_init(|| {
        struct BuiltinLoader {
            out: Mutex<CompiledBuiltins>,
        }
        impl ModuleLoader for BuiltinLoader {
            fn load(
                &self,
                _referrer: Option<&str>,
                specifier: &str,
            ) -> Result<Option<LoadedModule>, String> {
                let Some((id, source)) = builtins().iter().find(|(id, _)| *id == specifier) else {
                    return Ok(None);
                };
                Ok(Some(LoadedModule::Source {
                    id: (*id).to_string(),
                    code: source.clone(),
                    typescript: false,
                }))
            }

            fn on_compiled(&self, id: &str, module: &CompiledModule, has_tla: bool) {
                if let Some((static_id, _)) = builtins().iter().find(|(name, _)| *name == id) {
                    self.out
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(*static_id, (module.clone(), has_tla));
                }
            }
        }
        let loader = Arc::new(BuiltinLoader {
            out: Mutex::new(HashMap::new()),
        });
        let system = Modules::from_arc(loader.clone()).with_limits(Limits {
            max_source_bytes: Some(BUILTIN_SOURCE_BYTES),
            ..Limits::default()
        });
        let entry: String = builtins()
            .iter()
            .map(|(id, _)| format!("import {id:?};\n"))
            .collect();
        system
            .prepare_entry(&entry, "<baku-builtins>", false)
            .map_err(|error| format!("builtin modules: {error}"))?;
        let compiled = loader.out.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (id, _) in builtins() {
            if !compiled.contains_key(id) {
                return Err(format!("builtin module '{id}' was not compiled"));
            }
        }
        Ok(compiled)
    })
}

/// The most bytes a module's source may cost once compiled, for the accounting below: a compiled
/// module retains its bytecode and metadata beside the source's text, so one source byte costs
/// about one and a half.
fn retained_weight(source_bytes: usize) -> usize {
    source_bytes + source_bytes / 2
}

/// The file a referrer names: the module id's path when it is a known one, else the program's own
/// file. A builtin's id ("bpy") names no path, and its imports are the builtins the loader answers
/// before any file is looked for.
fn referrer_path(files: &Files, referrer: Option<&str>) -> Option<PathBuf> {
    referrer
        .map(|id| match files.path_of(id) {
            Some(path) => path,
            // An unknown referrer is still a path spelled relative to a module root, as the
            // standard loader treats it: `../x.js` resolves from there and is then refused for
            // leaving the roots, exactly like any other path outside them.
            None => files
                .roots
                .first()
                .map(|root| root.join(id))
                .unwrap_or_else(|| PathBuf::from(id)),
        })
        .or_else(|| files.entry.clone())
}

/// One file module's cached compilation: the file stamp it compiled from, and the module.
struct CachedModule {
    len: u64,
    modified: Option<std::time::SystemTime>,
    module: CompiledModule,
    has_tla: bool,
}

/// The files under the run's module paths: resolution, a capped read and a per-file compiled
/// cache. The read is bounded by a stream that stops one byte past the cap, so a file that grows
/// between its size check and its read (or a special file whose size lies) cannot be materialized
/// past the limit before the check.
struct Files {
    roots: Vec<PathBuf>,
    entry: Option<PathBuf>,
    /// Compiled modules by canonical path, replaced when the file they came from changes.
    cache: Mutex<HashMap<PathBuf, CachedModule>>,
    /// The path each module id (the path as a string) names, for resolution and `on_compiled`.
    ids: Mutex<HashMap<String, PathBuf>>,
}

impl Files {
    fn path_of(&self, id: &str) -> Option<PathBuf> {
        self.ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
    }

    /// Read a module file with a hard byte bound: at most `cap` bytes, and one more read that
    /// proves it was over rather than exactly at the limit.
    fn read_capped(path: &Path, cap: usize) -> Result<String, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(cap as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() > cap {
            return Err(format!(
                "module \"{}\" is over config.script_max_source_bytes {cap} bytes",
                path.display()
            ));
        }
        String::from_utf8(bytes).map_err(|_| {
            format!(
                "module \"{}\" is not UTF-8 text; a module is JavaScript source",
                path.display()
            )
        })
    }
}

/// Digest-keyed cache for compiled extension ESM modules.
/// Lock generation, canonical BLAKE3 root, ABI, and grants are STILL re-verified on every hit!
#[derive(Default)]
struct ExtCompileCache {
    /// `(pkg_root, rel_path, blob_b3, abi)` -> `(CompiledModule, has_tla)`.
    compiled: HashMap<String, (CompiledModule, bool)>,
    /// Psychoscript module id (`ext:...` / `ext-file:...`) -> digest cache key currently compiling.
    pending_keys: HashMap<String, String>,
}

/// ba's module loader: the builtins (compiled once, shared), then verified extension pins
/// (`ext:`), then files under the module paths.
pub struct Loader {
    registry: ba_ext::Registry,
    unbound_lockfile: Option<PathBuf>,
    ext_cache: Mutex<ExtCompileCache>,
    files: Option<Files>,
    max_source_bytes: usize,
    /// The bytes of the module files this system holds: the modules already compiled (their source
    /// plus an estimate of their compiled form), and this run's modules read but not yet compiled.
    /// A file read again replaces its own charge, so an edited file cannot accumulate bytes.
    retained: Mutex<HashMap<String, usize>>,
    pending: Mutex<HashMap<String, usize>>,
    stats: Mutex<RunStats>,
}

impl Loader {
    /// `entry` is the program's file, whose directory its own relative imports resolve against;
    /// `limits.module` bounds each module file it reads, before and while it is read.
    pub fn new(roots: &Roots, entry: Option<&Path>, limits: SourceLimits) -> Self {
        Self::with_extensions_and_unbound(roots, entry, limits, None, None)
    }

    /// Loader with an optional bound extension project directory for `ext:<32hex>` pins.
    pub fn with_extensions(
        roots: &Roots,
        entry: Option<&Path>,
        limits: SourceLimits,
        ext_project: Option<PathBuf>,
    ) -> Self {
        Self::with_extensions_and_unbound(roots, entry, limits, ext_project, None)
    }

    /// Loader with explicit bound project (never auto-bound) plus an optional unbound lockfile hint.
    pub fn with_extensions_and_unbound(
        roots: &Roots,
        entry: Option<&Path>,
        limits: SourceLimits,
        ext_project: Option<PathBuf>,
        unbound_lockfile: Option<PathBuf>,
    ) -> Self {
        Self::with_registry(
            roots,
            entry,
            limits,
            ba_ext::Registry {
                project: ext_project,
                policy: ba_ext::Policy::default(),
            },
            unbound_lockfile,
        )
    }
    fn with_registry(
        roots: &Roots,
        entry: Option<&Path>,
        limits: SourceLimits,
        registry: ba_ext::Registry,
        unbound_lockfile: Option<PathBuf>,
    ) -> Self {
        let max_source_bytes = limits.module;
        let files = (!roots.0.is_empty()).then(|| Files {
            roots: roots.0.clone(),
            entry: entry.map(Path::to_path_buf),
            cache: Mutex::default(),
            ids: Mutex::default(),
        });
        Self {
            registry,
            unbound_lockfile,
            ext_cache: Mutex::default(),
            files,
            max_source_bytes,
            retained: Mutex::default(),
            pending: Mutex::default(),
            stats: Mutex::default(),
        }
    }

    fn load_extension(
        &self,
        referrer: Option<&str>,
        specifier: &str,
    ) -> Result<Option<LoadedModule>, String> {
        // Bare bundled IDs are reserved even when disabled. Only translate
        // to a selector: evaluation still goes through the verified facade.
        let named;
        let specifier = if ba_ext::Registry::is_default(specifier) {
            named = self
                .registry
                .selector(specifier, None)
                .map_err(|e| e.to_string())?;
            named.as_str()
        } else {
            specifier
        };

        // Case 1: `ext:<32hex>` facade import from program or `ba.extensions.use`.
        // NEVER allow an extension module (`ext:` / `ext-file:`) to import another `ext:` selector!
        if specifier.starts_with("ext:") {
            if referrer.is_some_and(is_ext_id) {
                return Err(format!(
                    "{}: extension module cannot import '{specifier}' directly",
                    ba_ext::ExtErrorCode::UndeclaredImport
                ));
            }
            let resolved = self.registry.resolve(specifier).map_err(|error| {
                if error.code == ba_ext::ExtErrorCode::ExtNotInstalled
                    && let Some(unbound) = &self.unbound_lockfile
                {
                    return format!(
                        "{error}: found unbound {} in '{}'; opt in with --extensions or BAKU_EXTENSIONS",
                        ba_ext::LOCKFILE_NAME, unbound.display()
                    );
                }
                error.to_string()
            })?;
            let cache_key = resolved.facade_cache_key();
            let mut cache = self.ext_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((module, has_tla)) = cache.compiled.get(&cache_key) {
                return Ok(Some(LoadedModule::Compiled {
                    id: specifier.to_string(),
                    module: module.clone(),
                    has_tla: *has_tla,
                }));
            }
            cache.pending_keys.insert(specifier.to_string(), cache_key);
            return Ok(Some(LoadedModule::Source {
                id: specifier.to_string(),
                code: resolved.facade_source(),
                typescript: false,
            }));
        }

        // Case 2: `ext-file:<32hex>/<rel>` imported ONLY by the host-owned `ext:<32hex>` facade.
        if specifier.starts_with(ba_ext::EXT_FILE_PREFIX) {
            let (selector, rel_path) = ba_ext::parse_ext_file_id(specifier)
                .map_err(|e| format!("{}: {}", e.code, e.message))?;
            if referrer != Some(selector.as_str()) {
                return Err(format!(
                    "{}: direct import of internal extension file '{specifier}' is refused; import '{selector}' instead",
                    ba_ext::ExtErrorCode::UndeclaredImport
                ));
            }
            return self.load_ext_closure_file(&selector, &rel_path);
        }

        // Case 3: Package-local import from an already verified `ext-file:<32hex>/<rel>`.
        if let Some(ref_id) = referrer
            && ref_id.starts_with(ba_ext::EXT_FILE_PREFIX)
        {
            let (selector, target_rel) = ba_ext::resolve_ext_relative_import(ref_id, specifier)
                .map_err(|e| format!("{}: {}", e.code, e.message))?;
            return self.load_ext_closure_file(&selector, &target_rel);
        }

        Err(format!(
            "{}: import '{specifier}' is refused in extension context",
            ba_ext::ExtErrorCode::UndeclaredImport
        ))
    }

    fn load_ext_closure_file(
        &self,
        selector: &str,
        rel_path: &str,
    ) -> Result<Option<LoadedModule>, String> {
        // Always re-verify lock generation, BLAKE3 root, ABI, and grants before reading or
        // serving a compiled cache hit!
        let resolved = self
            .registry
            .resolve(selector)
            .map_err(|e| format!("{}: {}", e.code, e.message))?;
        let source = resolved
            .read_closure_source(rel_path)
            .map_err(|e| format!("{}: {}", e.code, e.message))?;
        let module_id = format!(
            "{}{}/{}",
            ba_ext::EXT_FILE_PREFIX,
            resolved.selector_hex(),
            rel_path
        );
        let cache_key = resolved.file_cache_key(rel_path).ok_or_else(|| {
            format!(
                "{}: missing integrity entry for '{rel_path}'",
                ba_ext::ExtErrorCode::HashMismatch
            )
        })?;
        let mut cache = self.ext_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((module, has_tla)) = cache.compiled.get(&cache_key) {
            return Ok(Some(LoadedModule::Compiled {
                id: module_id,
                module: module.clone(),
                has_tla: *has_tla,
            }));
        }
        cache.pending_keys.insert(module_id.clone(), cache_key);
        Ok(Some(LoadedModule::Source {
            id: module_id,
            code: source,
            typescript: false,
        }))
    }

    /// The bytes of module state this system holds: what it compiled, plus this run's reads that
    /// have not compiled yet.
    pub fn cached_bytes(&self) -> u64 {
        let retained = self.retained.lock().unwrap_or_else(|e| e.into_inner());
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        (retained.values().sum::<usize>() + pending.values().sum::<usize>()) as u64
    }

    /// Start counting a run's imports. A module the previous run read but never compiled (it
    /// failed to parse) stops being charged: it is not retained.
    pub fn begin(&self) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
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

    /// Charge one module's retained bytes, replacing its own earlier charge, and refuse it when
    /// the system would hold more than [`MAX_SYSTEM_BYTES`]. This runs on every module read, not
    /// only when a new module system is created: a hot root that keeps adding modules reaches the
    /// same ceiling as many roots.
    fn charge(&self, id: &str, source_bytes: usize) -> Result<(), String> {
        let weight = retained_weight(source_bytes);
        let retained = self.retained.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let already = retained
            .get(id)
            .copied()
            .or_else(|| pending.get(id).copied())
            .unwrap_or(0);
        let total: usize = retained
            .values()
            .sum::<usize>()
            .saturating_add(pending.values().sum::<usize>());
        let projected = total.saturating_sub(already).saturating_add(weight);
        if projected > MAX_SYSTEM_BYTES {
            return Err(format!(
                "module \"{id}\" would make this run's module cache hold {projected} bytes of compiled modules, over the {MAX_SYSTEM_BYTES}-byte bound; split the program's modules, or load fewer of them per run"
            ));
        }
        pending.insert(id.to_string(), weight);
        Ok(())
    }
}

impl ModuleLoader for Loader {
    fn load(
        &self,
        referrer: Option<&str>,
        specifier: &str,
    ) -> Result<Option<LoadedModule>, String> {
        if builtins().iter().any(|(id, _)| *id == specifier) {
            let compiled = compiled_builtins().as_ref().map_err(Clone::clone)?;
            let (module, has_tla) = compiled
                .get(specifier)
                .ok_or_else(|| format!("builtin module '{specifier}' was not compiled"))?;
            return Ok(Some(LoadedModule::Compiled {
                id: specifier.to_string(),
                module: module.clone(),
                has_tla: *has_tla,
            }));
        }
        // Reserved `ext:` / `ext-file:` specifiers and imports originating inside an extension
        // are ALWAYS handled by the verified pin resolver and NEVER fall back to `module_paths`.
        if is_ext_id(specifier)
            || referrer.is_some_and(is_ext_id)
            || ba_ext::Registry::is_default(specifier)
        {
            let loaded = self.load_extension(referrer, specifier)?;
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
            return Ok(loaded);
        }
        let Some(files) = &self.files else {
            return if is_bare(specifier) {
                Ok(None)
            } else {
                Err(format!("import '{specifier}': {NO_MODULE_PATHS}"))
            };
        };
        let from = referrer_path(files, referrer);
        let Some(path) = resolve(specifier, from.as_deref(), &Roots(files.roots.clone()))? else {
            return Ok(None);
        };
        let meta = std::fs::metadata(&path).map_err(|e| format!("import '{specifier}': {e}"))?;
        if !meta.is_file() {
            return Err(format!(
                "import '{specifier}': {} is not a file",
                path.display()
            ));
        }
        if meta.len() > self.max_source_bytes as u64 {
            return Err(format!(
                "module \"{}\" is {} bytes, over config.script_max_source_bytes {}",
                path.display(),
                meta.len(),
                self.max_source_bytes
            ));
        }
        let modified = meta.modified().ok();
        let id = files
            .roots
            .iter()
            .find_map(|root| path.strip_prefix(root).ok())
            .map(|rel| rel.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        files
            .ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), path.clone());
        // A compiled module of these same bytes answers without a read.
        let cached = {
            let cache = files.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache
                .get(&path)
                .filter(|entry| entry.len == meta.len() && entry.modified == modified)
                .map(|entry| (entry.module.clone(), entry.has_tla))
        };
        if let Some((module, has_tla)) = cached {
            let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            stats.seen.entry(id.clone()).or_insert(true);
            return Ok(Some(LoadedModule::Compiled {
                id,
                module,
                has_tla,
            }));
        }
        let code = Files::read_capped(&path, self.max_source_bytes)?;
        self.charge(&id, code.len())?;
        let typescript = is_typescript(&path);
        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        stats.seen.entry(id.clone()).or_insert(false);
        stats.compiling.insert(id.clone(), Instant::now());
        Ok(Some(LoadedModule::Source {
            id,
            code,
            typescript,
        }))
    }

    fn on_compiled(&self, id: &str, module: &CompiledModule, has_tla: bool) {
        if is_ext_id(id) {
            let mut cache = self.ext_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(key) = cache.pending_keys.remove(id) {
                cache.compiled.insert(key, (module.clone(), has_tla));
            }
            return;
        }
        let Some(files) = &self.files else {
            return;
        };
        let Some(path) = files.path_of(id) else {
            return;
        };
        if let Ok(meta) = std::fs::metadata(&path) {
            let mut cache = files.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.insert(
                path,
                CachedModule {
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    module: module.clone(),
                    has_tla,
                },
            );
        }
        // The module is retained now: its read charge becomes a compiled one.
        let weight = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        if let Some(weight) = weight {
            self.retained
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.to_string(), weight);
        }
        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(started) = stats.compiling.remove(id) {
            stats.compile_ms += started.elapsed().as_secs_f64() * 1000.0;
        }
    }
}
/// The most module systems kept (one per module paths, program directory and source limits).
const MAX_SYSTEMS: usize = 32;
/// The most bytes of compiled module state the cache holds across those systems. The builtins are
/// shared by all of them, so they are not counted per system.
const MAX_SYSTEM_BYTES: usize = 32 << 20;

/// Module paths, extension project, unbound lockfile hint, the program file's directory, the
/// source limits.
type Key = (
    Vec<PathBuf>,
    ba_ext::Registry,
    Option<PathBuf>,
    Option<PathBuf>,
    usize,
    usize,
);

struct Entry {
    key: Key,
    modules: Modules,
    loader: Arc<Loader>,
}

#[derive(Default)]
struct Systems {
    /// Most recently used first.
    entries: Vec<Entry>,
}

impl Systems {
    fn insert(&mut self, entry: Entry) {
        self.entries.insert(0, entry);
        // Bounded by entries, then by bytes, keeping the most recent one whatever it holds: the
        // run that asked for it is about to use it.
        while self.entries.len() > MAX_SYSTEMS {
            self.entries.pop();
        }
        let mut bytes: usize = self
            .entries
            .iter()
            .map(|entry| entry.loader.cached_bytes() as usize)
            .sum();
        while self.entries.len() > 1 && bytes > MAX_SYSTEM_BYTES {
            let Some(dropped) = self.entries.pop() else {
                break;
            };
            bytes = bytes.saturating_sub(dropped.loader.cached_bytes() as usize);
        }
    }
}

/// The module system of runs with these module paths, extension project, program file and source
/// limits: one per combination while it fits the bounded cache, so compiled modules outlive the run.
pub fn modules(
    roots: &Roots,
    entry: Option<&Path>,
    limits: SourceLimits,
    registry: &ba_ext::Registry,
    unbound_lockfile: Option<&Path>,
) -> (Modules, Arc<Loader>) {
    static CACHE: OnceLock<Mutex<Systems>> = OnceLock::new();
    let entry_dir = entry.and_then(Path::parent).map(Path::to_path_buf);
    let unbound_dir = unbound_lockfile.map(Path::to_path_buf);
    let key: Key = (
        roots.0.clone(),
        registry.clone(),
        unbound_dir.clone(),
        entry_dir,
        limits.entry,
        limits.module,
    );
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(index) = cache.entries.iter().position(|entry| entry.key == key) {
        let entry = cache.entries.remove(index);
        let out = (entry.modules.clone(), Arc::clone(&entry.loader));
        cache.entries.insert(0, entry);
        return out;
    }
    let loader = Arc::new(Loader::with_registry(
        roots,
        entry,
        limits,
        registry.clone(),
        unbound_dir,
    ));
    let modules = Modules::from_arc(loader.clone()).with_limits(Limits {
        // The entry is the program plus the runner's stub; a module file is bounded by
        // `limits.module` in the loader, before it is read, so this only has to admit the entry.
        max_source_bytes: Some(limits.entry),
        ..Limits::default()
    });
    cache.insert(Entry {
        key,
        modules: modules.clone(),
        loader: Arc::clone(&loader),
    });
    (modules, loader)
}
