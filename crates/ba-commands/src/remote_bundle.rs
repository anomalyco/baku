//! CLI-reusable `BRRB0001` input-bundle packing for remote `ba run` execution.
//!
//! Collects the Blood entry/modules, explicit `--in`/`--open` files, relative
//! asset references from the script and its args, transitive `.blend` external
//! dependencies, and required extension metadata into a streaming bundle.

use crate::farm_abi::ext::{ExtRequirement, ExtRunSpec};
use crate::farm_abi::remote_run::{EntryMode, RemoteRunSpec, write_input_bundle};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

pub struct PackInput<'a> {
    pub script: &'a str,
    pub inline_code: Option<&'a str>,
    pub work_cwd: &'a Path,
    pub asset_root: Option<&'a Path>,
    pub inputs: &'a [PathBuf],
    pub spec: RemoteRunSpec,
    pub out_path: &'a Path,
}

pub struct PackedInputSummary {
    pub spec: RemoteRunSpec,
    pub bundle_bytes: u64,
    pub file_count: usize,
    pub files: Vec<String>,
}

struct Collector {
    files: BTreeMap<String, (String, PathBuf)>,
}

impl Collector {
    fn new() -> Self {
        Self {
            files: BTreeMap::new(),
        }
    }

    fn add(&mut self, rel: String, source: PathBuf) -> Result<String, CommandError> {
        if !crate::farm_abi::linked::portable(&rel) {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("Non-portable remote bundle path '{rel}'"),
            )
            .with_hint("Use a portable relative path without reserved or control characters."));
        }
        let key = rel.to_lowercase();
        if let Some((existing_rel, existing_source)) = self.files.get(&key) {
            let same = fs::canonicalize(existing_source).ok() == fs::canonicalize(&source).ok();
            if same {
                return Ok(existing_rel.clone());
            }
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Remote bundle path collision at '{rel}' ({}) and '{}'",
                    existing_source.display(),
                    source.display()
                ),
            )
            .with_hint("Rename one of the colliding files or place them under distinct paths."));
        }
        self.files.insert(key, (rel.clone(), source));
        Ok(rel)
    }

    fn values(&self) -> impl Iterator<Item = &(String, PathBuf)> {
        self.files.values()
    }
}

fn map_export_error(err: crate::render_export::ExportError, context: &str) -> CommandError {
    let reason = err.reason;
    let detail = err.local_detail();
    let message = match &detail {
        Some(detail) => format!("{context}: {reason}: {detail}"),
        None => format!("{context}: {reason}"),
    };
    let hint = if reason == crate::render_export::ASSET_OUTSIDE_ROOT {
        "Sensitive credential, Baku state, or system paths cannot be shared with remote workers."
    } else if reason == crate::render_export::MISSING_DATA {
        "Restore the missing or unreadable asset, then retry."
    } else {
        "Resolve the asset path before packing the remote input bundle."
    };
    let mut details = json!({"reason": reason});
    if let Some(detail) = detail {
        details["detail"] = json!(detail);
    }
    CommandError::new(ErrorCode::InvalidState, message)
        .with_hint(hint)
        .with_details(details)
}

fn asset_outside_root_error(path: &Path, root: &Path, context: &str) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "{context}: '{}' resolves outside the remote bundle root '{}'",
            path.display(),
            root.display()
        ),
    )
    .with_hint(
        "Set BAKU_FARM_ASSET_ROOT (or pass --root) to the project root that contains both the script and every referenced asset, and reference files with paths relative to that root.",
    )
    .with_details(json!({
        "reason": "asset_outside_root",
        "path": path.display().to_string(),
        "root": root.display().to_string(),
    }))
}

fn normalize_abs(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn bundle_rel_path(path: &Path, root: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    if rel.as_os_str().is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

fn relative_cwd_string(work_cwd: &Path, root: &Path) -> Result<String, CommandError> {
    let rel = work_cwd.strip_prefix(root).map_err(|_| {
        asset_outside_root_error(work_cwd, root, "Working directory is outside the bundle root")
    })?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            _ => {
                return Err(asset_outside_root_error(
                    work_cwd,
                    root,
                    "Working directory is not a portable relative path",
                ));
            }
        }
    }
    Ok(parts.join("/"))
}

fn normalize_bundle_rel(parent: &str, tail: &str) -> Option<String> {
    let mut parts: Vec<String> = parent
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    for part in tail.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            p => {
                if p.contains('\0') || p.contains(':') {
                    return None;
                }
                parts.push(p.to_owned());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn common_ancestor(a: &Path, b: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for (ca, cb) in a.components().zip(b.components()) {
        if ca != cb {
            break;
        }
        out.push(ca.as_os_str());
    }
    out
}

fn safe_common_root(root: &Path) -> bool {
    if !root.is_absolute() || root.parent().is_none() {
        return false;
    }
    // Never use the filesystem root or the user's home directory as an
    // implicit project root.
    if root.parent().and_then(Path::parent).is_none() {
        return false;
    }
    if let Some(home) = std::env::var_os("HOME")
        .map(PathBuf::from)
        .and_then(|home| fs::canonicalize(home).ok())
        && root == home
    {
        return false;
    }
    if let Some(home) = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .and_then(|home| fs::canonicalize(home).ok())
        && root == home
    {
        return false;
    }
    true
}

fn extract_string_literals(source: &str) -> Vec<String> {
    let chars: Vec<char> = source.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        if c == '"' {
            i += 1;
            let mut s = String::new();
            while i < chars.len() {
                let ch = chars[i];
                if ch == '\\' && i + 1 < chars.len() {
                    let next = chars[i + 1];
                    match next {
                        'n' => s.push('\n'),
                        'r' => s.push('\r'),
                        't' => s.push('\t'),
                        '"' => s.push('"'),
                        '\\' => s.push('\\'),
                        other => s.push(other),
                    }
                    i += 2;
                    continue;
                }
                if ch == '"' {
                    i += 1;
                    break;
                }
                s.push(ch);
                i += 1;
            }
            out.push(s);
            continue;
        }
        i += 1;
    }
    out
}

fn collect_use_packages(source: &str, out: &mut BTreeSet<String>) {
    for raw in source.lines() {
        let trimmed = raw.trim();
        let Some(rest) = trimmed.strip_prefix("use ") else {
            continue;
        };
        let token = rest
            .trim_start()
            .split(|c: char| c.is_whitespace() || matches!(c, '{' | ';' | ',' | '('))
            .next()
            .unwrap_or("");
        if !token.is_empty() && token != "baku" {
            out.insert(token.to_owned());
        }
    }
}

fn is_skippable_literal(value: &str) -> bool {
    if value.is_empty() || value.trim().is_empty() || value.contains('\0') {
        return true;
    }
    let lower = value.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn is_skipped_dir_component(name: &str) -> bool {
    name.is_empty()
        || name.starts_with('.')
        || matches!(
            name,
            "target" | "node_modules" | "__pycache__" | "_inputs" | "_script"
        )
}

/// Compute the logical in-root bundle path for `candidate` when `candidate`
/// may be a relative symlink pointing to another file inside `root`.
/// Returns `None` when `candidate` itself does not lie inside `root`.
fn logical_in_root_rel(candidate: &Path, root: &Path) -> Option<String> {
    let parent = candidate.parent()?;
    let name = candidate.file_name()?;
    let canon_parent = fs::canonicalize(parent).ok()?;
    let logical = canon_parent.join(name);
    bundle_rel_path(&logical, root)
}

fn include_existing_file(
    candidate: &Path,
    root: &Path,
    collector: &mut Collector,
    context: &str,
) -> Result<bool, CommandError> {
    let Ok(meta) = fs::metadata(candidate) else {
        return Ok(false);
    };
    if !meta.is_file() {
        return Ok(false);
    }
    let checked = crate::render_export::check_home_asset(candidate, true)
        .map_err(|err| map_export_error(err, context))?;
    // Strictly require the dereferenced canonical target to stay inside `root`.
    if !checked.starts_with(root) {
        return Err(asset_outside_root_error(candidate, root, context));
    }
    // Preserve the symlink's own in-root logical path (e.g.
    // `assets/forest_mid/baby.blend` -> `../forest/baby.blend`) while bundling
    // the dereferenced file bytes from `checked`.
    let rel = logical_in_root_rel(candidate, root)
        .or_else(|| bundle_rel_path(&checked, root))
        .ok_or_else(|| asset_outside_root_error(candidate, root, context))?;
    collector.add(rel, checked)?;
    Ok(true)
}

fn include_existing_dir(
    candidate: &Path,
    root: &Path,
    collector: &mut Collector,
    context: &str,
    explicit: bool,
) -> Result<bool, CommandError> {
    let Ok(meta) = fs::metadata(candidate) else {
        return Ok(false);
    };
    if !meta.is_dir() {
        return Ok(false);
    }
    let checked = crate::render_export::check_home_asset(candidate, false)
        .map_err(|err| map_export_error(err, context))?;
    let Some(rel_dir) = bundle_rel_path(&checked, root) else {
        if explicit {
            return Err(asset_outside_root_error(candidate, root, context));
        }
        return Ok(false);
    };
    if !explicit
        && rel_dir
            .split('/')
            .any(is_skipped_dir_component)
    {
        return Ok(false);
    }
    let mut stack = vec![checked];
    let mut added = false;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            if explicit {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!("{context}: could not read directory '{}'", dir.display()),
                ));
            }
            continue;
        };
        let mut children: Vec<PathBuf> = Vec::new();
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with('.') || (!explicit && is_skipped_dir_component(&name_str)) {
                continue;
            }
            children.push(entry.path());
        }
        children.sort();
        for child in children {
            let Ok(sym) = fs::symlink_metadata(&child) else {
                continue;
            };
            if sym.file_type().is_symlink() {
                let target_meta = match fs::metadata(&child) {
                    Ok(meta) => meta,
                    Err(_) if !explicit => continue,
                    Err(_) => {
                        return Err(map_export_error(
                            crate::render_export::check_home_asset(&child, true).unwrap_err(),
                            context,
                        ));
                    }
                };
                if target_meta.is_file() {
                    let checked_file = crate::render_export::check_home_asset(&child, true)
                        .map_err(|err| map_export_error(err, context))?;
                    if !checked_file.starts_with(root) {
                        return Err(asset_outside_root_error(&child, root, context));
                    }
                    let rel = logical_in_root_rel(&child, root)
                        .or_else(|| bundle_rel_path(&checked_file, root))
                        .ok_or_else(|| asset_outside_root_error(&child, root, context))?;
                    collector.add(rel, checked_file)?;
                    added = true;
                } else if target_meta.is_dir() {
                    let checked_dir = crate::render_export::check_home_asset(&child, false)
                        .map_err(|err| map_export_error(err, context))?;
                    if !checked_dir.starts_with(root) {
                        return Err(asset_outside_root_error(&child, root, context));
                    }
                }
                continue;
            }
            if sym.is_dir() {
                stack.push(child);
            } else if sym.is_file() && sym.len() > 0 {
                let checked_file = crate::render_export::check_home_asset(&child, true)
                    .map_err(|err| map_export_error(err, context))?;
                let Some(rel) = bundle_rel_path(&checked_file, root) else {
                    if explicit {
                        return Err(asset_outside_root_error(&child, root, context));
                    }
                    continue;
                };
                collector.add(rel, checked_file)?;
                added = true;
            }
        }
    }
    Ok(added)
}

/// Extract static relative directory segments from an interpolated path literal
/// such as `"${DIR}/forest_tex/${name}_diff.jpg"`, `"forest_tex/${name}.png"`,
/// or `"{}/forest_tex/{}_diff.jpg"`.
fn extract_interpolated_dir_candidates(literal: &str) -> Vec<String> {
    let raw = literal.strip_prefix("//").unwrap_or(literal);
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0usize;
    let mut had_placeholder = false;
    while i < chars.len() {
        let is_dollar_brace = chars[i] == '$' && i + 1 < chars.len() && chars[i + 1] == '{';
        let is_brace = chars[i] == '{';
        if is_dollar_brace || is_brace {
            parts.push(std::mem::take(&mut cur));
            had_placeholder = true;
            i += if is_dollar_brace { 2 } else { 1 };
            let mut depth = 1usize;
            while i < chars.len() && depth > 0 {
                if chars[i] == '{' {
                    depth += 1;
                } else if chars[i] == '}' {
                    depth -= 1;
                }
                i += 1;
            }
            continue;
        }
        cur.push(chars[i]);
        i += 1;
    }
    if !had_placeholder {
        return Vec::new();
    }
    parts.push(cur);

    let mut out = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        let norm = part.replace('\\', "/");
        if idx == 0 {
            if let Some(slash) = norm.rfind('/') {
                let candidate = norm[..slash].trim_matches('/');
                if !candidate.is_empty() && candidate != "." && candidate != ".." {
                    out.push(candidate.to_owned());
                }
            }
        } else if norm.starts_with('/')
            && let Some(last) = norm.rfind('/')
            && last > 0
        {
            let candidate = norm[1..last].trim_matches('/');
            if !candidate.is_empty() && candidate != "." && candidate != ".." {
                out.push(candidate.to_owned());
            }
        }
    }
    out
}

fn scan_bases(work_cwd: &Path, entry_dir: Option<&Path>, root: &Path) -> Vec<PathBuf> {
    let mut bases: Vec<PathBuf> = vec![work_cwd.to_path_buf()];
    if let Some(entry_dir) = entry_dir
        && entry_dir != work_cwd
    {
        bases.push(entry_dir.to_path_buf());
    }
    if root != work_cwd {
        bases.push(root.to_path_buf());
    }
    bases
}

fn scan_literal(
    literal: &str,
    work_cwd: &Path,
    entry_dir: Option<&Path>,
    root: &Path,
    collector: &mut Collector,
    allow_bare_dir: bool,
) -> Result<(), CommandError> {
    if is_skippable_literal(literal) || literal == "/dev/null" {
        return Ok(());
    }
    let bases = scan_bases(work_cwd, entry_dir, root);
    if literal.contains("${") || literal.contains('{') {
        for cand in extract_interpolated_dir_candidates(literal) {
            for base in &bases {
                let abs = normalize_abs(&base.join(&cand));
                include_existing_dir(
                    &abs,
                    root,
                    collector,
                    "Blood script asset directory",
                    false,
                )?;
            }
        }
        return Ok(());
    }
    if let Some(rest) = literal.strip_prefix("//") {
        if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') {
            return Ok(());
        }
        for base in &bases {
            let candidate = normalize_abs(&base.join(rest));
            if !include_existing_file(&candidate, root, collector, "Blood script asset reference")? {
                include_existing_dir(
                    &candidate,
                    root,
                    collector,
                    "Blood script asset directory",
                    false,
                )?;
            }
        }
        return Ok(());
    }
    let path = Path::new(literal);
    if path.is_absolute() {
        if fs::metadata(path).is_ok_and(|meta| meta.is_file()) {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Blood script references absolute path '{}'; that host path will not exist on remote workers.",
                    path.display()
                ),
            )
            .with_hint(
                "Use a path relative to --root (BAKU_FARM_ASSET_ROOT), or pass the file with --in <path> so it is bundled and placed under _inputs/.",
            )
            .with_details(json!({
                "reason": "absolute_script_path",
                "path": path.display().to_string(),
            })));
        }
        // Handle concatenated relative path fragments like `"/forest_tex/"`.
        let norm = literal.replace('\\', "/");
        if norm.starts_with('/') && norm.ends_with('/') && norm.len() > 2 {
            let trimmed = norm.trim_matches('/');
            if !trimmed.is_empty() && !Path::new(trimmed).is_absolute() {
                for base in &bases {
                    let candidate = normalize_abs(&base.join(trimmed));
                    include_existing_dir(
                        &candidate,
                        root,
                        collector,
                        "Blood script asset directory",
                        false,
                    )?;
                }
            }
        }
        return Ok(());
    }
    let has_path_sep = literal.contains('/') || literal.contains('\\');
    if !has_path_sep && !literal.contains('.') && !allow_bare_dir {
        return Ok(());
    }
    for base in &bases {
        let candidate = normalize_abs(&base.join(literal));
        if !include_existing_file(&candidate, root, collector, "Blood script asset reference")?
            && (has_path_sep || allow_bare_dir)
        {
            include_existing_dir(
                &candidate,
                root,
                collector,
                "Blood script asset directory",
                false,
            )?;
        }
    }
    Ok(())
}

fn blend_external_refs(path: &Path) -> Result<Vec<String>, CommandError> {
    let bytes = fs::read(path).map_err(|e| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Could not read .blend asset {}: {e}", path.display()),
        )
    })?;
    let blend = ba_data_abi::blend::Blend::parse(&bytes).map_err(|e| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Could not inspect .blend asset {}: {e}", path.display()),
        )
    })?;
    let mut refs = Vec::new();
    for ext in blend.external_files() {
        if ext.packed.is_some()
            || ext.path.is_empty()
            || ext.path.starts_with('<')
            || ext.path == ".Bfont"
        {
            continue;
        }
        refs.push(ext.path);
    }
    for (code, ty) in [("VO", "Volume"), ("CF", "CacheFile"), ("MC", "MovieClip")] {
        for v in blend.ids(code) {
            if v.ty() != ty {
                continue;
            }
            if code == "VO" && v.ptr("packedfile") != 0 {
                continue;
            }
            let raw = if code == "MC" {
                if v.field("filepath").is_some() {
                    v.string("filepath")
                } else {
                    v.string("name")
                }
            } else {
                v.string("filepath")
            };
            if !raw.is_empty() && !raw.starts_with('<') {
                refs.push(raw.to_string());
            }
        }
    }
    Ok(refs)
}

fn scan_blend_dependencies(
    collector: &mut Collector,
    root: &Path,
    work_cwd: &Path,
) -> Result<(), CommandError> {
    let mut processed: BTreeSet<PathBuf> = BTreeSet::new();
    loop {
        let next = collector
            .values()
            .find(|(rel, source)| {
                rel.to_ascii_lowercase().ends_with(".blend")
                    && !processed.contains(source)
            })
            .cloned();
        let Some((blend_rel, blend_src)) = next else {
            break;
        };
        let canon = fs::canonicalize(&blend_src).unwrap_or(blend_src.clone());
        if !processed.insert(canon.clone()) {
            continue;
        }
        let refs = blend_external_refs(&canon)?;
        let parent_rel = Path::new(&blend_rel)
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let source_parent = canon.parent().unwrap_or(root);
        for raw in refs {
            if raw.is_empty() || raw.starts_with('<') || raw == ".Bfont" || raw == "/dev/null" {
                continue;
            }
            let lower = raw.to_ascii_lowercase();
            if lower.starts_with("http://") || lower.starts_with("https://") {
                continue;
            }
            let context = format!(
                ".blend asset '{}' external reference '{}'",
                blend_rel, raw
            );
            if let Some(tail) = raw.strip_prefix("//") {
                if tail.is_empty() || tail.starts_with('/') || tail.starts_with('\\') {
                    continue;
                }
                let Some(target_rel) = normalize_bundle_rel(&parent_rel, tail) else {
                    return Err(asset_outside_root_error(
                        Path::new(&raw),
                        root,
                        &context,
                    ));
                };
                let parent_candidate = normalize_abs(&source_parent.join(tail));
                let root_candidate = normalize_abs(&root.join(tail));
                let source = if parent_candidate.is_file() {
                    Some(parent_candidate)
                } else if root_candidate.is_file() {
                    Some(root_candidate)
                } else {
                    None
                };
                let Some(source) = source else {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "{}: referenced file is missing on Home",
                            context
                        ),
                    )
                    .with_hint(
                        "Restore the referenced asset or remove the stale reference before packing the remote bundle.",
                    )
                    .with_details(json!({
                        "reason": "missing_data",
                        "reference": raw,
                        "blend": blend_rel,
                    })));
                };
                let checked = crate::render_export::check_home_asset(&source, true)
                    .map_err(|err| map_export_error(err, &context))?;
                if !checked.starts_with(root) {
                    return Err(asset_outside_root_error(&source, root, &context));
                }
                collector.add(target_rel, checked)?;
                continue;
            }
            let raw_path = Path::new(&raw);
            if raw_path.is_absolute() {
                if fs::metadata(raw_path).is_ok_and(|meta| meta.is_file()) {
                    let checked = crate::render_export::check_home_asset(raw_path, true)
                        .map_err(|err| map_export_error(err, &context))?;
                    let Some(rel) = bundle_rel_path(&checked, root) else {
                        return Err(asset_outside_root_error(raw_path, root, &context));
                    };
                    collector.add(rel, checked)?;
                }
                continue;
            }
            let Some(target_rel) = normalize_bundle_rel("", &raw) else {
                return Err(asset_outside_root_error(Path::new(&raw), root, &context));
            };
            let candidates = [
                normalize_abs(&source_parent.join(&raw)),
                normalize_abs(&root.join(&raw)),
                normalize_abs(&work_cwd.join(&raw)),
            ];
            let Some(source) = candidates.into_iter().find(|cand| cand.is_file()) else {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!("{}: referenced file is missing on Home", context),
                )
                .with_hint(
                    "Restore the referenced asset or remove the stale reference before packing the remote bundle.",
                )
                .with_details(json!({
                    "reason": "missing_data",
                    "reference": raw,
                    "blend": blend_rel,
                })));
            };
            let checked = crate::render_export::check_home_asset(&source, true)
                .map_err(|err| map_export_error(err, &context))?;
            if !checked.starts_with(root) {
                return Err(asset_outside_root_error(&source, root, &context));
            }
            collector.add(target_rel, checked)?;
        }
    }
    Ok(())
}

/// Pack a `BRRB0001` input bundle for remote `ba run` execution.
pub fn pack_input_bundle(input: PackInput<'_>) -> Result<PackedInputSummary, CommandError> {
    let work_cwd = fs::canonicalize(input.work_cwd).map_err(|e| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Working directory '{}' is not accessible: {e}",
                input.work_cwd.display()
            ),
        )
        .with_hint("Run from an existing project directory or pass --root.")
    })?;
    if !work_cwd.is_dir() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Working directory '{}' is not a directory", work_cwd.display()),
        ));
    }
    let asset_root = match input.asset_root {
        Some(root) => {
            let canonical = fs::canonicalize(root).map_err(|e| {
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "Asset root '{}' (BAKU_FARM_ASSET_ROOT) is not accessible: {e}",
                        root.display()
                    ),
                )
                .with_hint("Point BAKU_FARM_ASSET_ROOT or --root at the project root directory.")
            })?;
            if !canonical.is_dir() {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!("Asset root '{}' is not a directory", canonical.display()),
                ));
            }
            if !work_cwd.starts_with(&canonical) {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "Working directory '{}' is outside BAKU_FARM_ASSET_ROOT '{}'",
                        work_cwd.display(),
                        canonical.display()
                    ),
                )
                .with_hint(
                    "Run inside BAKU_FARM_ASSET_ROOT, or pass --root with the project root that contains the working directory.",
                )
                .with_details(json!({
                    "reason": "asset_outside_root",
                    "work_cwd": work_cwd.display().to_string(),
                    "asset_root": canonical.display().to_string(),
                })));
            }
            Some(canonical)
        }
        None => None,
    };

    let script = input.script;
    let inline_mode = script.is_empty() || script == "-";
    let mut source_texts: Vec<String> = Vec::new();
    let mut entry_dir: Option<PathBuf> = None;
    let mut script_setup: Option<(bool, PathBuf, PathBuf, PathBuf)> = None; // (is_dir, script_path, entry_file, anchor)
    if !inline_mode {
        let raw = Path::new(script);
        let abs = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            work_cwd.join(raw)
        };
        let script_path = fs::canonicalize(&abs).map_err(|e| {
            CommandError::new(
                ErrorCode::NotFound,
                format!("Blood script '{}' not found: {e}", abs.display()),
            )
            .with_hint("Pass an existing .blood file or a directory containing main.blood.")
        })?;
        let is_dir = script_path.is_dir();
        let entry_file = if is_dir {
            script_path.join("main.blood")
        } else {
            script_path.clone()
        };
        if !entry_file.is_file() {
            return Err(CommandError::new(
                ErrorCode::NotFound,
                format!(
                    "Blood entry '{}' not found",
                    entry_file.display()
                ),
            )
            .with_hint("A directory script needs main.blood; otherwise pass a .blood file path."));
        }
        let anchor = if is_dir {
            script_path.clone()
        } else {
            script_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| work_cwd.clone())
        };
        script_setup = Some((is_dir, script_path, entry_file, anchor));
    }

    let root = if let Some(root) = asset_root.clone() {
        if let Some((_, script_path, entry_file, _)) = &script_setup
            && (!script_path.starts_with(&root) || !entry_file.starts_with(&root))
        {
            return Err(asset_outside_root_error(
                script_path,
                &root,
                "Blood script is outside BAKU_FARM_ASSET_ROOT",
            ));
        }
        root
    } else if let Some((_, script_path, _, anchor)) = &script_setup {
        if script_path.starts_with(&work_cwd) {
            work_cwd.clone()
        } else {
            let common = common_ancestor(&work_cwd, anchor);
            if safe_common_root(&common)
                && work_cwd.starts_with(&common)
                && anchor.starts_with(&common)
            {
                common
            } else {
                work_cwd.clone()
            }
        }
    } else {
        work_cwd.clone()
    };
    let rel_cwd = relative_cwd_string(&work_cwd, &root)?;
    let mut collector = Collector::new();
    let mut spec = input.spec;
    spec.rel_cwd = rel_cwd.clone();

    if inline_mode {
        let code = input.inline_code.unwrap_or("");
        spec.entry_mode = EntryMode::Code;
        spec.entry = code.to_owned();
        source_texts.push(code.to_owned());
    } else {
        let (is_dir, script_path, entry_file, anchor) = script_setup.expect("script setup");
        let script_inside_root = script_path.starts_with(&root);
        let entry_dir_canon = entry_file.parent().unwrap_or(&anchor).to_path_buf();
        entry_dir = Some(entry_dir_canon.clone());
        let entry_rel = if script_inside_root {
            bundle_rel_path(&entry_file, &root).ok_or_else(|| {
                asset_outside_root_error(&entry_file, &root, "Blood entry is outside bundle root")
            })?
        } else {
            if is_dir {
                "_script/main.blood".to_owned()
            } else {
                format!(
                    "_script/{}",
                    crate::render_export::sanitize_portable_filename(&entry_file)
                )
            }
        };
        let entry_text = fs::read_to_string(&entry_file).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Could not read Blood script '{}': {e}", entry_file.display()),
            )
        })?;
        source_texts.push(entry_text);
        collector.add(entry_rel.clone(), entry_file.clone())?;
        spec.entry_mode = EntryMode::Path;
        spec.entry = entry_rel;

        let modules = crate::blood_compile::collect_local_modules(&entry_file, is_dir)
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!("Could not collect local Blood modules: {e:#}"),
                )
            })?;
        for (rel, text) in modules {
            let actual = entry_dir_canon.join(&rel);
            if !actual.is_file() {
                continue;
            }
            let bundle_rel = if script_inside_root {
                bundle_rel_path(&actual, &root).ok_or_else(|| {
                    asset_outside_root_error(&actual, &root, "Blood module is outside bundle root")
                })?
            } else {
                let forward = rel.replace('\\', "/");
                format!("_script/{forward}")
            };
            collector.add(bundle_rel, actual)?;
            source_texts.push(text);
        }
        let package = entry_dir_canon.join("package.blood");
        if package.is_file() {
            let text = fs::read_to_string(&package).map_err(|e| {
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!("Could not read Blood package '{}': {e}", package.display()),
                )
            })?;
            let bundle_rel = if script_inside_root {
                bundle_rel_path(&package, &root).ok_or_else(|| {
                    asset_outside_root_error(&package, &root, "Blood package is outside bundle root")
                })?
            } else {
                "_script/package.blood".to_owned()
            };
            collector.add(bundle_rel, package)?;
            source_texts.push(text);
        }
    }

    let mut spec_inputs = Vec::new();
    for (index, raw) in input.inputs.iter().enumerate() {
        let abs = if raw.is_absolute() {
            raw.clone()
        } else {
            work_cwd.join(raw)
        };
        if fs::metadata(&abs).is_ok_and(|meta| meta.is_dir()) {
            include_existing_dir(&abs, &root, &mut collector, "Input directory", true)?;
            continue;
        }
        let checked = crate::render_export::check_home_asset(&abs, true)
            .map_err(|err| map_export_error(err, "Input asset"))?;
        let rel = if let Some(rel) = bundle_rel_path(&checked, &root) {
            rel
        } else {
            format!(
                "_inputs/{index}_{}",
                crate::render_export::sanitize_portable_filename(&checked)
            )
        };
        collector.add(rel.clone(), checked)?;
        if !spec_inputs.contains(&rel) {
            spec_inputs.push(rel);
        }
    }
    spec.inputs = spec_inputs;

    let mut script_literals: Vec<String> = Vec::new();
    for text in &source_texts {
        script_literals.extend(extract_string_literals(text));
    }
    for literal in dedup_strings(script_literals) {
        scan_literal(
            &literal,
            &work_cwd,
            entry_dir.as_deref(),
            &root,
            &mut collector,
            false,
        )?;
    }
    let arg_values: Vec<String> = spec.args.iter().map(|(_, v)| v.clone()).collect();
    for value in dedup_strings(arg_values) {
        scan_literal(
            &value,
            &work_cwd,
            entry_dir.as_deref(),
            &root,
            &mut collector,
            true,
        )?;
    }

    scan_blend_dependencies(&mut collector, &root, &work_cwd)?;

    let mut use_packages = BTreeSet::new();
    for text in &source_texts {
        collect_use_packages(text, &mut use_packages);
    }
    let mut manifests_by_id: BTreeMap<String, ba_data_abi::ext::native_v2::NativeExtManifest> =
        BTreeMap::new();
    for project in [Some(work_cwd.as_path()), Some(root.as_path())] {
        let (manifests, _) = ba_data_abi::ext::native_v2::discover_manifests(&[], project);
        for manifest in manifests {
            manifests_by_id.entry(manifest.id.clone()).or_insert(manifest);
        }
    }
    let mut required = spec.extensions.required.clone();
    let mut have_ids: BTreeSet<String> = required.iter().map(|r| r.id.clone()).collect();
    for manifest in manifests_by_id.values() {
        if let Some(package) = &manifest.blood_package
            && use_packages.contains(&package.package_name)
            && have_ids.insert(manifest.id.clone())
        {
            required.push(ExtRequirement {
                id: manifest.id.clone(),
                eval_ids: Vec::new(),
                provenance: None,
            });
        }
    }
    for source in &spec.extensions.sources {
        if have_ids.insert(source.id.clone()) {
            required.push(ExtRequirement {
                id: source.id.clone(),
                eval_ids: Vec::new(),
                provenance: None,
            });
        }
    }
    // Explicit `@source` overrides must stay source-tagged and not be shadowed
    // by a locally installed target binary discovered during session augmentation.
    let source_tagged: BTreeSet<&str> = spec
        .extensions
        .sources
        .iter()
        .filter(|s| s.target.as_deref() == Some("source"))
        .map(|s| s.id.as_str())
        .collect();
    let augment_required: Vec<ExtRequirement> = required
        .iter()
        .filter(|r| !source_tagged.contains(r.id.as_str()))
        .cloned()
        .collect();
    let sources = crate::handlers::render::farm::augment_ext_sources_from_session(
        &augment_required,
        &spec.extensions.sources,
        Some(root.as_path()),
    );
    spec.extensions = ExtRunSpec {
        required,
        sources,
        bake_actors: spec.bake_actors,
    };

    if let Some(parent) = input
        .out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "Could not create bundle output directory {}: {e}",
                    parent.display()
                ),
            )
        })?;
    }
    let files: Vec<(String, PathBuf)> = collector.values().cloned().collect();
    let bundle_bytes = write_input_bundle(input.out_path, &spec, &files).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!(
                "Could not write remote input bundle {}: {e}",
                input.out_path.display()
            ),
        )
        .with_hint("Check free space and permissions for the bundle output path.")
    })?;
    let mut file_names: Vec<String> = files.into_iter().map(|(rel, _)| rel).collect();
    file_names.sort();
    Ok(PackedInputSummary {
        spec,
        bundle_bytes,
        file_count: file_names.len(),
        files: file_names,
    })
}

fn dedup_strings(values: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for value in values {
        if seen.insert(value.clone()) {
            out.push(value);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &Path, data: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, data).unwrap();
    }

    #[test]
    fn bundles_interpolated_and_explicit_relative_asset_directories() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        write_file(&proj.join("forest_tex/bark_diff.jpg"), b"BARK_DIFF");
        write_file(&proj.join("forest_tex/sub/moss_rough.jpg"), b"MOSS_ROUGH");
        write_file(&proj.join("hdris/sky.exr"), b"SKY_EXR");
        write_file(&proj.join("extra_tex/leaf.png"), b"LEAF_PNG");
        write_file(&proj.join(".git/config"), b"SECRET_GIT");
        write_file(
            &proj.join("scene.blood"),
            br#"use baku;
pub fn run(s: baku.Scene) {
    let p = "${DIR}/forest_tex/${name}_diff.jpg"
    let h = "hdris/${env}.exr"
    let _ = (s, p, h)
}
"#,
        );
        let out = tmp.path().join("out.brrb");
        let packed = pack_input_bundle(PackInput {
            script: "scene.blood",
            inline_code: None,
            work_cwd: &proj,
            asset_root: Some(&proj),
            inputs: &[PathBuf::from("extra_tex")],
            spec: RemoteRunSpec::default(),
            out_path: &out,
        })
        .expect("pack bundle with interpolated and --in directories");

        for expected in [
            "scene.blood",
            "forest_tex/bark_diff.jpg",
            "forest_tex/sub/moss_rough.jpg",
            "hdris/sky.exr",
            "extra_tex/leaf.png",
        ] {
            assert!(
                packed.files.iter().any(|f| f == expected),
                "missing {expected} in {:?}",
                packed.files
            );
        }
        assert!(
            !packed.files.iter().any(|f| f.contains(".git")),
            "dot directory must not be bundled: {:?}",
            packed.files
        );
        assert!(
            packed.spec.inputs.is_empty(),
            "directory --in must not populate scene import inputs: {:?}",
            packed.spec.inputs
        );
    }

    #[test]
    fn rejects_in_directory_outside_root() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let outside = tmp.path().join("outside_tex");
        write_file(&proj.join("scene.blood"), b"use baku; pub fn run(s: baku.Scene) { let _ = s }
");
        write_file(&outside.join("a.jpg"), b"DATA");
        let out = tmp.path().join("out.brrb");
        let err = pack_input_bundle(PackInput {
            script: "scene.blood",
            inline_code: None,
            work_cwd: &proj,
            asset_root: Some(&proj),
            inputs: &[outside],
            spec: RemoteRunSpec::default(),
            out_path: &out,
        })
        .err()
        .expect("outside --in directory must fail closed");
        assert!(
            err.message.contains("outside the remote bundle root"),
            "unexpected error: {}",
            err.message
        );
    }

    #[cfg(unix)]
    #[test]
    fn dereferences_relative_in_root_symlinks_and_rejects_escaping_symlinks() {
        use crate::farm_abi::remote_run::unpack_input_bundle;
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        write_file(
            &proj.join("shot.blood"),
            br#"use baku
pub fn run(s: baku.Scene) {
  let a = "assets/forest_mid/baby.blend"
  let d = "assets/forest_mid/"
  let _ = (s, a, d)
}
"#,
        );
        // Real Blender 5.x fixture .blend payloads so scan_blend_dependencies
        // parses the dereferenced relative symlink targets end-to-end.
        let baby_blend = include_bytes!("native_physics_bake_ops/fixtures/rigid.blend").to_vec();
        let floor_blend = include_bytes!("native_physics_bake_ops/fixtures/soft.blend").to_vec();
        write_file(&proj.join("assets/forest/baby.blend"), &baby_blend);
        write_file(&proj.join("assets/forest/floor.blend"), &floor_blend);
        fs::create_dir_all(proj.join("assets/forest_mid")).unwrap();
        symlink("../forest/baby.blend", proj.join("assets/forest_mid/baby.blend")).unwrap();
        symlink("../forest/floor.blend", proj.join("assets/forest_mid/floor.blend")).unwrap();

        let out = tmp.path().join("in_root.brrb");
        let packed = pack_input_bundle(PackInput {
            script: "shot.blood",
            inline_code: None,
            work_cwd: &proj,
            asset_root: Some(&proj),
            inputs: &[],
            spec: RemoteRunSpec::default(),
            out_path: &out,
        })
        .expect("relative in-root symlinks must pack cleanly");
        assert!(
            packed.files.contains(&"assets/forest_mid/baby.blend".to_owned()),
            "direct symlink path must be preserved: {:?}",
            packed.files
        );
        assert!(
            packed.files.contains(&"assets/forest_mid/floor.blend".to_owned()),
            "directory-scanned symlink path must be preserved: {:?}",
            packed.files
        );

        let unpacked = tmp.path().join("unpacked");
        unpack_input_bundle(&out, &unpacked).expect("unpack bundle");
        assert_eq!(
            fs::read(unpacked.join("assets/forest_mid/baby.blend")).unwrap(),
            baby_blend
        );
        assert_eq!(
            fs::read(unpacked.join("assets/forest_mid/floor.blend")).unwrap(),
            floor_blend
        );

        // Escaping symlink outside asset_root MUST fail closed.
        let outside = tmp.path().join("outside");
        write_file(&outside.join("secret.blend"), b"SECRET");
        symlink(
            outside.join("secret.blend"),
            proj.join("assets/forest_mid/escape.blend"),
        )
        .unwrap();
        let out_bad = tmp.path().join("bad.brrb");
        let err = pack_input_bundle(PackInput {
            script: "shot.blood",
            inline_code: None,
            work_cwd: &proj,
            asset_root: Some(&proj),
            inputs: &[],
            spec: RemoteRunSpec::default(),
            out_path: &out_bad,
        })
        .err()
        .expect("escaping symlink must fail closed");
        assert!(
            err.message.contains("outside the remote bundle root"),
            "unexpected error: {}",
            err.message
        );
    }
}