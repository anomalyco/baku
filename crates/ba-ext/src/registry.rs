//! A read-only overlay. The project lock is authoritative for every ID it
//! contains, even if its package fails verification or lacks a grant.
use crate::{
    ExtError, ExtErrorCode, ExtResult, ExtensionIndex, LockedExtension, Lockfile, Policy,
    ResolvedOperation, SearchReply, index, lock, runtime, validate_selector_syntax,
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

include!(concat!(env!("OUT_DIR"), "/defaults.rs"));

fn load_default(pin: &LockedExtension) -> ExtResult<lock::LoadedPackage> {
    lock::load_package(pin, |hash, len, label| {
        let bytes = blob(hash).ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::HashMismatch,
                format!("missing bundled blob for {label}"),
            )
        })?;
        lock::verify_blob(bytes.to_vec(), hash, len, label)
    })
}

struct Store {
    lock: Lockfile,
    index: ExtensionIndex,
}

fn defaults() -> ExtResult<&'static Store> {
    static STORE: OnceLock<ExtResult<Store>> = OnceLock::new();
    STORE
        .get_or_init(|| {
            let lock: Lockfile = serde_json::from_str(LOCK)
                .map_err(|e| ExtError::new(ExtErrorCode::LockError, e.to_string()))?;
            let packages = lock
                .extensions
                .values()
                .map(load_default)
                .collect::<ExtResult<Vec<_>>>()?;
            let index = ExtensionIndex::build_with_key("baku:defaults/1".into(), &lock, &packages)?;
            Ok(Store { lock, index })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Only the binding and policy are cached by the VM. Every resolution reads
/// the current lock; stale selectors can never fall through to another store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registry {
    pub project: Option<PathBuf>,
    pub policy: Policy,
}

impl Registry {
    pub fn new(project: Option<PathBuf>, params: &Value) -> ExtResult<Self> {
        let policy = Policy::effective(project.as_deref(), params)?;
        Ok(Self { project, policy })
    }

    fn project_lock(&self) -> ExtResult<Option<Lockfile>> {
        self.project
            .as_deref()
            .map(lock::load_lockfile)
            .transpose()
            .map(Option::flatten)
    }

    /// Verify all embedded bytes, including disabled and shadowed packages.
    pub fn verify_defaults() -> ExtResult<usize> {
        let store = defaults()?;
        for pin in store.lock.extensions.values() {
            load_default(pin)?;
        }
        Ok(store.lock.extensions.len())
    }

    pub fn is_default(id: &str) -> bool {
        IDS.contains(&id)
    }

    pub fn list(&self) -> ExtResult<Value> {
        let bound = self.project_lock()?.unwrap_or_default();
        let store = defaults()?;
        let user = crate::user_config_extensions_project();
        let origin = if self.project.is_some() && self.project == user {
            "user"
        } else {
            "project"
        };
        let mut items = vec![];
        for pin in bound.extensions.values().chain(
            store
                .lock
                .extensions
                .values()
                .filter(|pin| !bound.extensions.contains_key(&pin.id)),
        ) {
            let bundled = !bound.extensions.contains_key(&pin.id);
            items.push(
                json!({"id":pin.id,"version":pin.version,"pkg":pin.pkg,"grants":pin.grants,
                "origin":if bundled{"default"}else{origin},
                "enabled":self.policy.enabled(&pin.id,bundled),
                "shadows_default":!bundled && store.lock.extensions.contains_key(&pin.id)}),
            );
        }
        Ok(json!({"items":items}))
    }

    /// A panel refresh only needs its own package, even in a large registry.
    pub fn panel(&self, id: &str) -> ExtResult<Option<crate::PanelSpec>> {
        crate::manifest::validate_extension_id(id)?;
        if let Some(dir) = &self.project
            && let Some(lock) = self.project_lock()?
            && let Some(pin) = lock.extensions.get(id)
        {
            self.policy.require(id, false)?;
            return Ok(lock::load_verified_package(dir, pin)?.manifest.panel);
        }
        self.policy.require(id, true)?;
        defaults()?
            .lock
            .extensions
            .get(id)
            .map(load_default)
            .transpose()
            .map(|p| p.and_then(|p| p.manifest.panel))
    }

    /// Only user-enabled, verified manifests, with the same shadowing as resolution.
    pub fn manifests(&self) -> ExtResult<Vec<crate::ExtensionManifest>> {
        let bound = self.project_lock()?.unwrap_or_default();
        let mut out = vec![];
        if let Some(dir) = &self.project {
            for pin in bound
                .extensions
                .values()
                .filter(|p| self.policy.enabled(&p.id, false))
            {
                out.push(lock::load_verified_package(dir, pin)?.manifest);
            }
        }
        for pin in defaults()?.lock.extensions.values() {
            if !bound.extensions.contains_key(&pin.id) && self.policy.enabled(&pin.id, true) {
                out.push(load_default(pin)?.manifest);
            }
        }
        Ok(out)
    }

    pub fn search(&self, query: &str, limit: usize) -> ExtResult<SearchReply> {
        crate::validate_query(query)?;
        let store = defaults()?;
        let Some(lock) = self.project_lock()? else {
            return store
                .index
                .search_filtered(query, limit, |op| self.policy.enabled(&op.id, true));
        };
        let mut index = project_index(self.project.as_deref().unwrap(), &lock)?;
        index.append(&store.index);
        index.search_filtered(query, limit, |op| {
            let bundled = store.index.selectors.contains_key(&op.selector);
            !(bundled && lock.extensions.contains_key(&op.id))
                && self.policy.enabled(&op.id, bundled)
        })
    }

    /// A named API is the 'api' operation, or the only operation of a
    /// single-operation package. Never guess among several operations.
    pub fn selector(&self, id: &str, operation: Option<&str>) -> ExtResult<String> {
        crate::manifest::validate_extension_id(id)?;
        let bound = self.project_lock()?;
        let project = bound
            .as_ref()
            .filter(|lock| lock.extensions.contains_key(id));
        self.policy
            .require(id, project.is_none() && Self::is_default(id))?;
        let index = match project {
            Some(lock) => &project_index(self.project.as_deref().unwrap(), lock)?,
            None => &defaults()?.index,
        };
        let names = index.by_id.get(id).ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::ExtNotInstalled,
                format!("extension '{id}' is not installed"),
            )
        })?;
        let name = operation.unwrap_or("api");
        names
            .iter()
            .filter_map(|&i| index.ops.get(i))
            .find(|op| op.id == id && ((operation.is_none() && names.len() == 1) || op.op == name))
            .map(|o| o.selector.clone())
            .ok_or_else(|| {
                ExtError::new(
                    ExtErrorCode::ExtNotInstalled,
                    format!("no operation '{id}#{name}'; select an operation explicitly"),
                )
            })
    }

    fn bundled(
        &self,
        selector: &str,
    ) -> ExtResult<Option<(&'static index::IndexedOperation, lock::LoadedPackage)>> {
        let store = defaults()?;
        let Some(&i) = store.index.selectors.get(selector) else {
            return Ok(None);
        };
        let op = &store.index.ops[i];
        if self
            .project_lock()?
            .is_some_and(|l| l.extensions.contains_key(&op.id))
        {
            return Err(ExtError::new(
                ExtErrorCode::IndexChanged,
                format!("project pin shadows default '{}'; re-run search", op.id),
            ));
        }
        self.policy.require(&op.id, true)?;
        Ok(Some((op, load_default(&store.lock.extensions[&op.id])?)))
    }

    pub fn resolve(&self, selector: &str) -> ExtResult<ResolvedOperation> {
        validate_selector_syntax(selector)?;
        if let Some((op, pkg)) = self.bundled(selector)? {
            return runtime::resolve_operation(defaults()?.lock.generation, op, pkg);
        }
        let dir = self.project.as_deref().ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::ExtNotInstalled,
                format!("cannot resolve '{selector}': no extension project bound"),
            )
        })?;
        let op = runtime::resolve_selector(dir, selector)?;
        self.policy.require(&op.id, false)?;
        Ok(op)
    }

    pub fn describe(&self, target: &str, operation: Option<&str>, full: bool) -> ExtResult<Value> {
        // Describing a multi-operation project package without --operation
        // still gives the overview. Named execution requires an explicit API.
        if !target.starts_with("ext:")
            && operation.is_none()
            && let Some(dir) = &self.project
            && self
                .project_lock()?
                .is_some_and(|l| l.extensions.contains_key(target))
        {
            self.policy.require(target, false)?;
            return index::describe_extension(dir, target, None, full);
        }
        let selector = if target.starts_with("ext:") {
            validate_selector_syntax(target)?;
            target.to_string()
        } else {
            self.selector(target, operation)?
        };
        if let Some((op, pkg)) = self.bundled(&selector)? {
            return index::describe_operation(&defaults()?.index, op, &pkg, full);
        }
        let dir = self.project.as_deref().ok_or_else(|| {
            ExtError::new(ExtErrorCode::IndexChanged, "no extension project bound")
        })?;
        let doc = index::describe_selector(dir, &selector, full)?;
        self.policy
            .require(doc["id"].as_str().unwrap_or_default(), false)?;
        Ok(doc)
    }
}

fn project_index(dir: &Path, lock: &Lockfile) -> ExtResult<ExtensionIndex> {
    let index = ExtensionIndex::load(dir, lock.generation)?;
    if index.lock_digest != lock::lockfile_digest(lock)? {
        return Err(ExtError::new(
            ExtErrorCode::IndexChanged,
            "extension index changed; re-run search",
        ));
    }
    Ok(index)
}

/// Per-VM name lookup. Only names are memoized; the loader still verifies the
/// selector, package and grants on every invocation, including compiled hits.
pub struct Names {
    registry: Registry,
    cache: std::sync::Mutex<NameCache>,
}
#[derive(Default)]
struct NameCache {
    lock: Option<crate::assets::Stamp>,
    selectors: std::collections::HashMap<String, String>,
}
impl Names {
    pub fn new(registry: Registry) -> Self {
        Self {
            registry,
            cache: Default::default(),
        }
    }
    pub fn lookup(&self, name: &str) -> ExtResult<String> {
        let mut cache = self.cache.lock().unwrap();
        let stamp = self
            .registry
            .project
            .as_deref()
            .and_then(|dir| crate::assets::Stamp::at(&lock::lockfile_path(dir)).ok());
        if cache.lock != stamp {
            cache.selectors.clear();
            cache.lock = stamp;
        }
        if let Some(selector) = cache.selectors.get(name) {
            return Ok(selector.clone());
        }
        let (id, op) = name
            .split_once('#')
            .map_or((name, None), |(id, op)| (id, Some(op)));
        let selector = self.registry.selector(id, op)?;
        cache.selectors.insert(name.to_owned(), selector.clone());
        Ok(selector)
    }
}
