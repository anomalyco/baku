//! Verified runtime pin resolver for Psychoscript ESM (`ext:<32hex>` and `ext-file:<32hex>/<rel>`).
//!
//! Enforces fail-closed guarantees on EVERY load and invocation:
//! - Selector must belong to the current lock generation (stale -> `INDEX_CHANGED`)
//! - Full BLAKE3 package root (`manifest_b3`, `integrity_b3`, `pkg`) is re-verified
//! - ABI compatibility and project grants are re-verified even on compiled cache hits
//! - Only the selected operation's closed import graph is loadable (lazy isolation)
//! - Package-local relative imports cannot escape the package root or load undeclared files

use crate::error::{ExtError, ExtErrorCode, ExtResult};
use crate::index::{ExtensionIndex, validate_selector_syntax};
use crate::jcs::parse_json_strict;
use crate::lock::{
    LoadedPackage, load_lockfile, load_verified_package, lockfile_digest, verify_asset_blob,
};
use crate::manifest::{parse_effect, parse_entry_spec, validate_json_schema};
use crate::path_hygiene::{resolve_package_relative, validate_rel_path};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Prefix for verified internal package file module IDs.
pub const EXT_FILE_PREFIX: &str = "ext-file:";

/// Verified operation handle resolved from an `ext:<32hex>` selector.
#[derive(Debug)]
pub struct ResolvedOperation {
    pub selector: String,
    pub generation: u64,
    pub id: String,
    pub version: String,
    pub pkg: String,
    pub op: String,
    pub entry_file: String,
    pub entry_export: String,
    pub schema_path: String,
    pub schema: Value,
    pub has_brief_adapter: bool,
    pub adapter: Option<(String, String)>,
    pub effects: Vec<String>,
    pub grants: Vec<String>,
    pub closure: BTreeSet<String>,
    pub package: LoadedPackage,
}

impl ResolvedOperation {
    /// Stable cache key for compiled bytecode: `(pkg_root, rel_path, blob_b3, abi)`.
    pub fn file_cache_key(&self, rel_path: &str) -> Option<String> {
        let entry = self.package.integrity.get(rel_path)?;
        Some(format!(
            "ext-cache:{}:{}:{}:{}",
            self.pkg, rel_path, entry.blake3, self.package.manifest.runtime.abi
        ))
    }

    /// Stable cache key for the synthesized single-export facade.
    /// Includes selector, generation, and grants digest so any re-lock or grant change
    /// immediately invalidates the baked selector/metadata inside cached facade bytecode.
    pub fn facade_cache_key(&self) -> String {
        let grants_digest = crate::jcs::blake3_hex(self.grants.join(",").as_bytes());
        format!(
            "ext-facade:{}:{}:{}:{}:{}:{}",
            self.pkg,
            self.op,
            self.selector,
            self.generation,
            grants_digest,
            self.package.manifest.runtime.abi
        )
    }

    /// Effective capabilities for this operation: intersection of operation-declared effects
    /// and the project lock's current grants.
    pub fn effective_effects(&self) -> BTreeSet<String> {
        let granted: BTreeSet<&str> = self.grants.iter().map(String::as_str).collect();
        let mut out = BTreeSet::new();
        for eff in &self.effects {
            if let Ok((base, _)) = parse_effect(eff)
                && granted.contains(base)
            {
                out.insert(base.to_string());
            }
        }
        out
    }

    /// Synthesize the host-owned single-export ESM facade for `ext:<32hex>`.
    ///
    /// Both `const {submit} = await import(params.module); return await submit(params.input)`
    /// and `return await ba.extensions.use(params)` execute through this exact facade.
    ///
    /// Trust model (explicit opt-in): extensions run inside `script.run`'s normal Psychoscript
    /// sandbox (no network, no processes, no native code, full `#182` atomic rollback) with the
    /// calling program's powers. `effects` and `grants` are declared metadata and pre-invocation
    /// opt-in gates checked before loading and on `plan`, not an in-realm JS sandbox.
    pub fn facade_source(&self) -> String {
        let entry_id = format!(
            "{EXT_FILE_PREFIX}{}/{}",
            self.selector_hex(),
            self.entry_file
        );
        let adapter_import = match &self.adapter {
            Some((file, export)) => format!(
                "import {{ {export} as __briefAdapter }} from \"{EXT_FILE_PREFIX}{}/{file}\";\n",
                self.selector_hex()
            ),
            None => "const __briefAdapter = null;\n".to_string(),
        };
        let meta_json = serde_json::to_string(&json!({
            "id": self.id,
            "version": self.version,
            "operation": self.op,
            "module": self.selector,
            "pkg": self.pkg,
            "effects": self.effects,
            "grants": self.grants,
        }))
        .unwrap_or_else(|_| "{}".to_string());
        format!(
            concat!(
                "import {{ {export} as __op }} from \"{entry_id}\";\n",
                "{adapter_import}",
                "export const meta = Object.freeze({meta_json});\n",
                "export async function submit(input) {{\n",
                "  let __normalized = input;\n",
                "  if (__briefAdapter !== null && input && typeof input === 'object' && typeof input.brief === 'string') {{\n",
                "    __normalized = await __briefAdapter(input);\n",
                "  }}\n",
                "  const __validated = __ext.validate(\"{selector}\", __normalized);\n",
                "  const __planCtx = Object.freeze({{\n",
                "    phase: 'plan',\n",
                "    input: __validated,\n",
                "    extension: meta,\n",
                "    grants: Object.freeze([...meta.grants]),\n",
                "    readOnly: true,\n",
                "    asset: (name) => __ext.asset(\"{selector}\", name),\n",
                "  }});\n",
                "  const __plan = await __op(__planCtx);\n",
                "  __ext.check_plan(\"{selector}\", __plan);\n",
                "  const __applyCtx = Object.freeze({{\n",
                "    phase: 'apply',\n",
                "    input: __validated,\n",
                "    plan: __plan,\n",
                "    extension: meta,\n",
                "    grants: Object.freeze([...meta.grants]),\n",
                "    readOnly: false,\n",
                "    asset: (name) => __ext.asset(\"{selector}\", name),\n",
                "  }});\n",
                "  const __output = await __op(__applyCtx);\n",
                "  return {{\n",
                "    selected: {{ id: meta.id, version: meta.version, operation: meta.operation }},\n",
                "    plan: __plan,\n",
                "    output: __output,\n",
                "  }};\n",
                "}}\n"
            ),
            export = self.entry_export,
            entry_id = entry_id,
            adapter_import = adapter_import,
            meta_json = meta_json,
            selector = self.selector,
        )
    }

    pub fn selector_hex(&self) -> &str {
        self.selector.strip_prefix("ext:").unwrap_or(&self.selector)
    }

    /// Read a verified UTF-8 JS source file inside this operation's closed import graph.
    pub fn read_closure_source(&self, rel_path: &str) -> ExtResult<String> {
        crate::manifest::validate_esm_rel_path(rel_path)?;
        if !self.closure.contains(rel_path) {
            return Err(ExtError::new(
                ExtErrorCode::UndeclaredImport,
                format!(
                    "file '{rel_path}' is outside the declared closure of {}#{}",
                    self.id, self.op
                ),
            ));
        }
        let bytes = self.package.files.get(rel_path).cloned().ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::HashMismatch,
                format!("missing verified file '{rel_path}'"),
            )
        })?;
        String::from_utf8(bytes).map_err(|_| {
            ExtError::new(
                ExtErrorCode::InvalidManifest,
                format!("module '{rel_path}' is not valid UTF-8"),
            )
        })
    }

    /// Validate runtime `input` against this operation's pinned JSON Schema.
    pub fn validate_input(&self, input: &Value) -> ExtResult<()> {
        let errs = validate_json_schema(input, &self.schema, "$");
        if !errs.is_empty() {
            return Err(ExtError::new(
                ExtErrorCode::ValidationError,
                format!(
                    "{}#{} input failed schema validation: {}",
                    self.id,
                    self.op,
                    errs.join("; ")
                ),
            )
            .with_details(json!({
                "id": self.id,
                "operation": self.op,
                "errors": errs,
            })));
        }
        Ok(())
    }

    /// Validate a plan object returned by `phase: "plan"`:
    /// - Any requested `effects` must be declared by the operation and granted in the project lock.
    /// - Any requested `assets` must be declared in `manifest.assets` and present in CAS.
    pub fn check_plan(&self, project_dir: &Path, plan: &Value) -> ExtResult<()> {
        self.check_plan_in(Some(project_dir), plan)
    }

    pub fn check_plan_in(&self, project_dir: Option<&Path>, plan: &Value) -> ExtResult<()> {
        let Some(obj) = plan.as_object() else {
            return Ok(());
        };
        let granted: BTreeSet<&str> = self.grants.iter().map(String::as_str).collect();
        let mut declared: BTreeSet<&str> = BTreeSet::new();
        for eff in &self.effects {
            let (base, _) = parse_effect(eff)?;
            declared.insert(base);
        }
        if let Some(Value::Array(req_effects)) = obj.get("effects") {
            for eff in req_effects.iter().filter_map(Value::as_str) {
                let (base, _) = parse_effect(eff)?;
                if !declared.contains(base) {
                    return Err(ExtError::new(
                        ExtErrorCode::CapabilityMissing,
                        format!(
                            "plan for {}#{} requested effect '{base}' not declared by operation",
                            self.id, self.op
                        ),
                    ));
                }
                if !granted.contains(base) {
                    return Err(ExtError::new(
                        ExtErrorCode::CapabilityMissing,
                        format!(
                            "plan for {}#{} requested ungranted effect '{base}'",
                            self.id, self.op
                        ),
                    ));
                }
            }
        }
        if let Some(Value::Array(req_assets)) = obj.get("assets") {
            for name in req_assets.iter().filter_map(Value::as_str) {
                let dir = project_dir.ok_or_else(|| {
                    ExtError::new(ExtErrorCode::PackMissing, "no project asset store bound")
                })?;
                self.resolve_asset(dir, name)?;
            }
        }
        Ok(())
    }

    /// Resolve a declared logical asset to a verified read-only local CAS path.
    pub fn resolve_asset(&self, project_dir: &Path, asset_name: &str) -> ExtResult<PathBuf> {
        verify_asset_blob(project_dir, asset_name, self.asset_spec(asset_name)?)
    }

    pub fn asset_spec(&self, asset_name: &str) -> ExtResult<&crate::manifest::AssetSpec> {
        self.package.manifest.assets.get(asset_name).ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::PackMissing,
                format!(
                    "asset '{asset_name}' is not declared by extension '{}'",
                    self.id
                ),
            )
        })
    }
}

/// Resolve and fully verify `ext:<32hex>` against the project's current lockfile, index
/// generation, canonical BLAKE3 root, ABI, grants, and operation closure.
pub fn resolve_selector(project_dir: &Path, selector: &str) -> ExtResult<ResolvedOperation> {
    validate_selector_syntax(selector)?;
    let lock = load_lockfile(project_dir)?.ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::ExtNotInstalled,
            format!("cannot resolve '{selector}': no baku.extensions.lock in project"),
        )
    })?;
    let index = ExtensionIndex::load(project_dir, lock.generation)?;
    if index.lock_digest != lockfile_digest(&lock)? {
        return Err(ExtError::new(
            ExtErrorCode::IndexChanged,
            "extension index does not match current lockfile; re-run search",
        ));
    }
    let &op_idx = index.selectors.get(selector).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::IndexChanged,
            format!(
                "selector '{selector}' is stale or unknown for lock generation {}",
                lock.generation
            ),
        )
    })?;
    let indexed = index
        .ops
        .get(op_idx)
        .filter(|op| op.selector == selector)
        .ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::IndexChanged,
                "inconsistent selector entry; re-run verification",
            )
        })?;
    let locked = lock.extensions.get(&indexed.id).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::IndexChanged,
            format!("extension '{}' was removed; re-run search", indexed.id),
        )
    })?;
    if locked.pkg != indexed.pkg {
        return Err(ExtError::new(
            ExtErrorCode::IndexChanged,
            format!(
                "extension '{}' package root changed; re-run search",
                indexed.id
            ),
        ));
    }

    // Re-verify full BLAKE3 package root, ABI, and integrity table.
    let package = load_verified_package(project_dir, locked)?;
    resolve_operation(lock.generation, indexed, package)
}

pub(crate) fn resolve_operation(
    generation: u64,
    indexed: &crate::index::IndexedOperation,
    package: LoadedPackage,
) -> ExtResult<ResolvedOperation> {
    let locked = &package.locked;
    let op_spec = package
        .manifest
        .operations
        .get(&indexed.op)
        .ok_or_else(|| {
            ExtError::new(
                ExtErrorCode::IndexChanged,
                format!("operation '{}' missing from manifest", indexed.op),
            )
        })?;

    // Check required effects against current project grants (checked even on cache hit!).
    let granted: BTreeSet<&str> = locked.grants.iter().map(String::as_str).collect();
    for eff in &op_spec.effects {
        let (base, optional) = parse_effect(eff)?;
        if !optional && !granted.contains(base) {
            return Err(ExtError::new(
                ExtErrorCode::CapabilityMissing,
                format!(
                    "operation {}#{} requires effect '{base}', which is not granted in the extension lock",
                    locked.id, indexed.op
                ),
            )
            .with_details(json!({
                "id": locked.id,
                "operation": indexed.op,
                "required_effect": base,
                "grants": locked.grants,
            })));
        }
    }

    let (entry_file, entry_export) = parse_entry_spec(&op_spec.entry)?;
    let adapter = match package
        .manifest
        .quickstart
        .get(&indexed.op)
        .and_then(|q| q.adapter.as_deref())
    {
        Some(spec) => {
            let (f, e) = parse_entry_spec(spec)?;
            Some((f.to_string(), e.to_string()))
        }
        None => None,
    };

    let closure = package
        .manifest
        .operation_closure(&indexed.op, &package.files)?;

    // Parse pinned JSON schema for input validation.
    let schema_bytes = package.files.get(&op_spec.schema).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::HashMismatch,
            format!("schema '{}' missing from verified files", op_spec.schema),
        )
    })?;
    let schema_str = std::str::from_utf8(schema_bytes).map_err(|_| {
        ExtError::new(
            ExtErrorCode::InvalidManifest,
            format!("schema '{}' is not valid UTF-8", op_spec.schema),
        )
    })?;
    let schema = parse_json_strict(schema_str)?;

    Ok(ResolvedOperation {
        selector: indexed.selector.clone(),
        generation,
        id: locked.id.clone(),
        version: locked.version.clone(),
        pkg: locked.pkg.clone(),
        op: indexed.op.clone(),
        entry_file: entry_file.to_string(),
        entry_export: entry_export.to_string(),
        schema_path: op_spec.schema.clone(),
        schema,
        has_brief_adapter: adapter.is_some(),
        adapter,
        effects: op_spec.effects.clone(),
        grants: locked.grants.clone(),
        closure,
        package,
    })
}

/// Parse an internal `ext-file:<32hex>/<rel_path>` module specifier into `(ext:<32hex>, rel_path)`.
pub fn parse_ext_file_id(id: &str) -> ExtResult<(String, String)> {
    let rest = id.strip_prefix(EXT_FILE_PREFIX).ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::UndeclaredImport,
            format!("not an extension file id: '{id}'"),
        )
    })?;
    let (hex, rel) = rest.split_once('/').ok_or_else(|| {
        ExtError::new(
            ExtErrorCode::PathEscape,
            format!("malformed extension file id '{id}'"),
        )
    })?;
    let selector = format!("ext:{hex}");
    validate_selector_syntax(&selector)?;
    validate_rel_path(rel)?;
    Ok((selector, rel.to_string()))
}

/// Resolve an import specifier made from an extension file `ext-file:<32hex>/<from_rel>`.
/// Returns `Ok(None)` if it is an allowed builtin (caller serves builtins first),
/// or `Ok(Some((selector, target_rel)))` for a verified relative import inside the package.
pub fn resolve_ext_relative_import(referrer: &str, specifier: &str) -> ExtResult<(String, String)> {
    let (selector, from_rel) = parse_ext_file_id(referrer)?;
    let target_rel = resolve_package_relative(&from_rel, specifier)?;
    Ok((selector, target_rel))
}

/// Convenience helper: map of all selectors in the current lock generation (for tests/CLI).
pub fn current_selectors(project_dir: &Path) -> ExtResult<BTreeMap<(String, String), String>> {
    let Some(lock) = load_lockfile(project_dir)? else {
        return Ok(BTreeMap::new());
    };
    let index = ExtensionIndex::load(project_dir, lock.generation)?;
    Ok(index
        .ops
        .into_iter()
        .map(|o| ((o.id, o.op), o.selector))
        .collect())
}
