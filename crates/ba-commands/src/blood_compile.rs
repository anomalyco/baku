//! Blood 0.0.28 hot-load compiler, ergonomic script trampoline, and BLAKE3 artifact cache.
//!
//! Compiles zero-boilerplate `.blood` scripts (`pub fn run(s: baku.Scene) ...`) into
//! compact C-ABI shared libraries (`<runtime>/blood-cache/<blake3>.<dll>`) exporting
//! `ba_blood_entry(const BaHostApi *api, BaScene scene)`. Unchanged scripts hit the
//! BLAKE3 cache in < 0.2 ms with zero subprocess spawns.

use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
    time::{Instant, UNIX_EPOCH},
};

const BAKU_H: &str = include_str!("../../ba-ffi/include/baku.h");
const HOTLOAD_SHIM_C: &str = include_str!("../../../bindings/blood/hotload/hotload_shim.c");
const HOTLOAD_BLOOD: &str = include_str!("../../../bindings/blood/hotload/hotload.blood");

pub const SDK_BLOOD_FILES: &[(&str, &str)] = &[
    ("baku.blood", include_str!("../../../bindings/blood/baku.blood")),
    ("ba_ext.blood", include_str!("../../../bindings/blood/ba_ext.blood")),
    ("actor.blood", include_str!("../../../bindings/blood/actor.blood")),
    ("bmot.blood", include_str!("../../../bindings/blood/bmot.blood")),
    ("film.blood", include_str!("../../../bindings/blood/film.blood")),
    ("model.blood", include_str!("../../../bindings/blood/model.blood")),
    ("assets.blood", include_str!("../../../bindings/blood/assets.blood")),
    ("fluid.blood", include_str!("../../../bindings/blood/fluid.blood")),
    ("shader.blood", include_str!("../../../bindings/blood/shader.blood")),
    ("texture.blood", include_str!("../../../bindings/blood/texture.blood")),
    ("vision.blood", include_str!("../../../bindings/blood/vision.blood")),
    ("objects.blood", include_str!("../../../bindings/blood/objects.blood")),
    ("snow.blood", include_str!("../../../bindings/blood/snow.blood")),
    ("bake.blood", include_str!("../../../bindings/blood/bake.blood")),
    ("cloth.blood", include_str!("../../../bindings/blood/cloth.blood")),
    ("links.blood", include_str!("../../../bindings/blood/links.blood")),
];

const WORKSPACE_MANIFEST: &str = "Workspace { members: [\"baku\", \"ba_script\"] }\n";

const BAKU_PACKAGE_MANIFEST: &str = "Package {\n\
    name: \"baku\"\n\
    version: \"0.1.0\"\n\
    ffi: .Some { value: Ffi {\n\
        symbols: [\n\
            \"ba_hotload_*\", \"ba_host_arg_*\",\n\
            \"ba_scene_*\", \"ba_edit_*\", \"ba_mesh_*\", \"ba_shader_*\", \"ba_object_*\",\n\
            \"ba_light_*\", \"ba_anim_*\", \"ba_material_*\", \"ba_collection_*\",\n\
            \"ba_image_*\", \"ba_texture_*\", \"ba_camera_*\", \"ba_spatial_*\", \"ba_visual_diff*\",\n\
            \"ba_ext_*\", \"ba_actor_*\", \"ba_curves_*\", \"ba_armature_*\", \"ba_cloth_*\", \"ba_hair_*\",\n\
            \"ba_last_error\", \"ba_set_last_error\", \"ba_bytes_free\",\n\
            \"ba_geonodes_eval\", \"ba_anim_eval_frame\", \"ba_fluid_create\", \"ba_snow_*\", \"ba_garment_*\", \"ba_links_*\",\n\
            \"ba_fluid_step_ns\", \"ba_fluid_read_mask\", \"ba_fluid_free\",\n\
            \"ba_render_bsg1\", \"ba_render_bsg1_with_options\"\n\
        ]\n\
        common: Link {\n\
            c_sources: [\"hotload_shim.c\"]\n\
            include_dirs: [\"include\"]\n\
        }\n\
    } }\n\
}\n";

const SCRIPT_PACKAGE_MANIFEST: &str = "Package {\n\
    name: \"ba_script\"\n\
    deps: [Dep { name: \"baku\", allow_ffi: true }]\n\
    ffi: .Some { value: Ffi {\n\
        symbols: [\"ba_blood_entry\"]\n\
    } }\n\
}\n";

pub const EXPECTED_BLOOD_VERSION: &str = "0.0.28";
pub const BLOOD_COMPILE_CACHE_SUBDIR: &str = "blood-compile-cache";

/// Create (if needed) and return a mode-`0700` compiler cache directory under
/// `<runtime_root>/blood-compile-cache` when the caller did not explicitly set
/// `BLOOD_CACHE_DIR`. Prevents `blood` from printing `ignoring cache directory
/// ".../.cache/blood" (writable by group or others)` on every compile.
pub fn ensure_private_blood_cache_dir(runtime_root: &Path) -> Option<PathBuf> {
    if std::env::var_os("BLOOD_CACHE_DIR").is_some_and(|v| !v.is_empty()) {
        return None;
    }
    let dir = runtime_root.join(BLOOD_COMPILE_CACHE_SUBDIR);
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&dir).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    }
    Some(dir)
}

const MISSING_EXT_FIX_HINT: &str = "Install the missing extension into ~/.local/share/baku/extensions/ or <project>/.baku/extensions/, or set BA_EXTENSIONS_DIR to its directory. Run `ba guide --list` to inspect installed extensions (or `ba farm ext add <id> --source <path|url>` for farm workers).";

/// Produce a concise, actionable `fix_hint` for a Blood 0.0.28 compile diagnostic.
pub fn compile_error_fix_hint(diagnostics: &str) -> String {
    let lower = diagnostics.to_ascii_lowercase();
    if lower.contains("is not installed") && lower.contains("extension") {
        return MISSING_EXT_FIX_HINT.to_string();
    }
    if lower.contains("let mut")
        || (lower.contains("unexpected") && lower.contains("mut"))
        || (lower.contains("expected pattern") && lower.contains("mut"))
    {
        return "Blood has no `let mut`; `let` bindings are mutable by default (write `let x = ...`, and use `mut` only on `mut` parameters and call-site arguments). See `ba guide blood` or the `blood` skill.".to_string();
    }
    if lower.contains("cannot find module")
        || lower.contains("unknown module")
        || lower.contains("unresolved import")
        || lower.contains("no module named")
        || lower.contains("unknown package")
    {
        return "Sibling `.blood` files in the same directory share the package namespace automatically (no `mod foo;` or `use ./foo`); keep `use baku;` at the top and call sibling functions directly. See `ba guide blood` or the `blood` skill.".to_string();
    }
    if lower.contains("arity")
        || lower.contains("too many arguments")
        || lower.contains("too few arguments")
        || (lower.contains("expected ") && lower.contains(" argument"))
        || (lower.contains("takes ") && lower.contains(" argument"))
    {
        return "Argument count mismatch: check the exact function/method signature in `bindings/blood/*.blood`, `ba guide blood`, or the `blood` skill.".to_string();
    }
    if lower.contains("unbound")
        || lower.contains("unknown name")
        || lower.contains("unknown identifier")
        || lower.contains("cannot find")
        || lower.contains("not found in")
        || lower.contains("no method")
        || lower.contains("no field")
        || lower.contains("undefined")
    {
        return "Unbound name, method, or field: verify spelling, the `baku.` prefix, and exact signatures in `bindings/blood/*.blood`, `ba guide blood`, or the `blood` skill.".to_string();
    }
    if lower.contains("unhandled")
        || lower.contains("missing effect")
        || lower.contains("needs {")
        || lower.contains("fails {")
    {
        return "Missing effect or error propagation: declare `pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError }` and append `?` to fallible calls. See `ba guide blood` or the `blood` skill.".to_string();
    }
    if lower.contains("type mismatch")
        || lower.contains("mismatched types")
        || (lower.contains("expected ") && lower.contains("found "))
    {
        return "Type mismatch: Blood requires explicit numeric suffixes (`0u32`, `1.0`) and conversions (`.to_f32()`, `.to_u32()`) with no implicit int/float coercion. See `ba guide blood` or the `blood` skill.".to_string();
    }
    "Fix the Blood compile error at the reported line and column; run `ba guide blood` or consult the `blood` skill for Blood 0.0.28 syntax and SDK signatures.".to_string()
}

#[derive(Debug)]
pub struct BloodCompileError {
    pub diagnostics: String,
    pub fix_hint: String,
}

impl std::fmt::Display for BloodCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.diagnostics)
    }
}

impl std::error::Error for BloodCompileError {}

#[derive(Debug)]
pub struct BloodToolchainError {
    pub message: String,
    pub fix_hint: String,
}

impl std::fmt::Display for BloodToolchainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BloodToolchainError {}

pub struct CompiledBlood {
    pub plugin_path: PathBuf,
    pub artifact_hash: String,
    pub compile_ms: f64,
    pub cache_hit: bool,
}

pub fn sdk_hash_hex() -> &'static str {
    static HEX: OnceLock<String> = OnceLock::new();
    HEX.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(b"baku-blood-hotload-sdk/v1\0");
        h.update(std::env::consts::OS.as_bytes());
        h.update(b"\0");
        h.update(std::env::consts::ARCH.as_bytes());
        h.update(b"\0");
        h.update(BAKU_H.as_bytes());
        h.update(b"\0");
        h.update(HOTLOAD_SHIM_C.as_bytes());
        h.update(b"\0");
        h.update(HOTLOAD_BLOOD.as_bytes());
        h.update(b"\0");
        h.update(WORKSPACE_MANIFEST.as_bytes());
        h.update(BAKU_PACKAGE_MANIFEST.as_bytes());
        h.update(SCRIPT_PACKAGE_MANIFEST.as_bytes());
        for (name, content) in SDK_BLOOD_FILES {
            h.update(name.as_bytes());
            h.update(b"\0");
            h.update(content.as_bytes());
            h.update(b"\0");
        }
        h.finalize().to_hex().to_string()
    })
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

fn blood_version_fix_hint() -> String {
    let exe = format!("blood{}", std::env::consts::EXE_SUFFIX);
    let default_dir = format!("~/.local/share/blood-{EXPECTED_BLOOD_VERSION}");
    if let Some(home) = std::env::home_dir() {
        let local_dir = home.join(format!(".local/share/blood-{EXPECTED_BLOOD_VERSION}"));
        let local_bin = local_dir.join(&exe);
        if is_executable(&local_bin) {
            return format!(
                "Expected blood {EXPECTED_BLOOD_VERSION}. Found a matching binary at '{}': set BLOOD='{}' (or BA_BLOOD_BIN='{}'), or prepend '{}' to PATH.",
                local_bin.display(),
                local_bin.display(),
                local_bin.display(),
                local_dir.display()
            );
        }
    }
    format!(
        "Expected blood {EXPECTED_BLOOD_VERSION}. Set BLOOD=/path/to/blood (or BA_BLOOD_BIN=/path/to/blood), or prepend {default_dir} to PATH."
    )
}

pub fn discover_blood() -> Result<PathBuf> {
    let exe = format!("blood{}", std::env::consts::EXE_SUFFIX);
    for env_key in ["BLOOD", "BA_BLOOD_BIN"] {
        if let Some(explicit) = std::env::var_os(env_key).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(explicit);
            if is_executable(&p) {
                return Ok(fs::canonicalize(&p).unwrap_or(p));
            }
            return Err(BloodToolchainError {
                message: format!(
                    "{env_key} points to '{}', which is not an executable Blood {EXPECTED_BLOOD_VERSION} binary",
                    p.display()
                ),
                fix_hint: blood_version_fix_hint(),
            }
            .into());
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        let cur = fs::canonicalize(&cur).unwrap_or(cur);
        if let Some(dir) = cur.parent() {
            let cand = dir.join(&exe);
            if is_executable(&cand) {
                return Ok(fs::canonicalize(&cand).unwrap_or(cand));
            }
        }
    }
    if let Some(home) = std::env::home_dir() {
        let pinned = home
            .join(format!(".local/share/blood-{EXPECTED_BLOOD_VERSION}"))
            .join(&exe);
        if is_executable(&pinned) {
            return Ok(fs::canonicalize(&pinned).unwrap_or(pinned));
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(&exe);
            if is_executable(&cand) {
                return Ok(fs::canonicalize(&cand).unwrap_or(cand));
            }
        }
    }
    if let Some(home) = std::env::home_dir() {
        let cand = home.join(".local/bin").join(&exe);
        if is_executable(&cand) {
            return Ok(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    Err(BloodToolchainError {
        message: format!(
            "Blood {EXPECTED_BLOOD_VERSION} compiler not found (searched $BLOOD, $BA_BLOOD_BIN, $PATH, and ~/.local/bin/blood)"
        ),
        fix_hint: blood_version_fix_hint(),
    }
    .into())
}

fn binary_stamp(path: &Path) -> (u64, u128) {
    let Ok(meta) = fs::metadata(path) else {
        return (0, 0);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    (meta.len(), mtime)
}

fn verify_blood_version(blood_bin: &Path) -> Result<()> {
    let out = Command::new(blood_bin).arg("--version").output().map_err(|e| {
        BloodToolchainError {
            message: format!("failed to execute '{} --version': {e}", blood_bin.display()),
            fix_hint: blood_version_fix_hint(),
        }
    })?;
    if !out.status.success() {
        return Err(BloodToolchainError {
            message: format!(
                "'{} --version' exited with {}",
                blood_bin.display(),
                out.status
            ),
            fix_hint: blood_version_fix_hint(),
        }
        .into());
    }
    let ver = String::from_utf8_lossy(&out.stdout);
    let expected_prefix = format!("blood {EXPECTED_BLOOD_VERSION}");
    if !ver.trim_start().starts_with(&expected_prefix) {
        let got = ver.trim();
        let got_display = if got.is_empty() {
            String::from_utf8_lossy(&out.stderr).trim().to_owned()
        } else {
            got.to_owned()
        };
        return Err(BloodToolchainError {
            message: format!(
                "incompatible Blood compiler at '{}': expected blood {EXPECTED_BLOOD_VERSION}, got '{}'",
                blood_bin.display(),
                got_display
            ),
            fix_hint: blood_version_fix_hint(),
        }
        .into());
    }
    Ok(())
}

/// Transform ergonomic Blood scripts (`use baku` and/or omitted `namespace`) into a
/// valid package file while preserving 100% exact 1-based line numbers for diagnostics.
#[cfg(test)]
pub fn prepare_user_source(source: &str) -> (String, String) {
    prepare_user_source_with_exts(source, &[])
}

pub fn prepare_user_source_with_exts(source: &str, ext_pkgs: &[String]) -> (String, String) {
    let mut existing_ns: Option<String> = None;
    let lines: Vec<&str> = source.split('\n').collect();

    for raw in &lines {
        let trimmed = raw.trim_start();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("namespace ") {
            let ns_token = rest
                .split(|c: char| c.is_whitespace() || c == ';')
                .next()
                .unwrap_or("")
                .trim();
            if !ns_token.is_empty() {
                existing_ns = Some(ns_token.to_owned());
                break;
            }
        }
    }

    let target_ns = existing_ns
        .clone()
        .unwrap_or_else(|| "ba_script".to_owned());
    let mut injected_ns = existing_ns.is_some();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());

    for raw in &lines {
        let cr = raw.ends_with('\r');
        let line = if cr { &raw[..raw.len() - 1] } else { *raw };
        let trimmed = line.trim();
        let is_use_pkg = |pkg: &str| -> bool {
            let prefix = format!("use {pkg}");
            trimmed == prefix
                || trimmed == format!("{prefix};")
                || trimmed.starts_with(&format!("{prefix} "))
                || trimmed.starts_with(&format!("{prefix};//"))
                || trimmed.starts_with(&format!("{prefix} //"))
        };
        let is_use_known = is_use_pkg("baku") || ext_pkgs.iter().any(|p| is_use_pkg(p));
        let rewritten = if is_use_known {
            if !injected_ns {
                injected_ns = true;
                format!("namespace {target_ns} // {trimmed}")
            } else {
                format!("// {trimmed}")
            }
        } else if !injected_ns && !trimmed.is_empty() && !trimmed.starts_with("//") {
            injected_ns = true;
            format!("namespace {target_ns}; {line}")
        } else {
            line.to_owned()
        };
        if cr {
            out_lines.push(format!("{rewritten}\r"));
        } else {
            out_lines.push(rewritten);
        }
    }

    if !injected_ns {
        out_lines.push(format!("namespace {target_ns}"));
    }

    (target_ns, out_lines.join("\n"))
}

fn generate_entry_trampoline(namespace: &str) -> String {
    format!(
        "namespace {namespace}\n\n\
         @export(\"ba_blood_entry\")\n\
         pub fn ba_blood_entry(api: u64, scene: u64) -> i32 {{\n\
             provide {{ baku.Baku, baku.BakuExt, baku.Hotload, std.sys.Host }} {{\n\
                 let status = try {{\n\
                     baku.hotload_begin(api)?\n\
                     run(baku.Scene {{ handle: scene }})?\n\
                     baku.BA_OK\n\
                 }} catch {{\n\
                     baku.BaError {{ status, said }} => {{\n\
                         if !said.is_empty() {{\n\
                             baku.set_last_error(said)\n\
                         }}\n\
                         status\n\
                     }}\n\
                 }}\n\
                 baku.hotload_end()\n\
                 status\n\
             }}\n\
         }}\n"
    )
}

fn is_ident_segment(seg: &str) -> bool {
    let mut chars = seg.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_use_package_name(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("use ")?;
    let without_comment = rest.split_once("//").map_or(rest, |(before, _)| before);
    let stmt = without_comment.trim();
    let name = stmt.strip_suffix(';').unwrap_or(stmt).trim();
    if name.is_empty() || !name.split('.').all(is_ident_segment) {
        return None;
    }
    Some(name)
}

fn collect_missing_use_imports(
    source: &str,
    file_label: &str,
    ext_pkg_names: &[String],
    local_mod_names: &[String],
    out: &mut Vec<(String, String, usize)>,
) {
    let mut in_block_comment = false;
    let mut in_string = false;
    let mut brace_depth: usize = 0;

    for (idx, raw) in source.split('\n').enumerate() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if !in_block_comment && !in_string && brace_depth == 0 {
            let trimmed = line.trim();
            if let Some(pkg) = parse_use_package_name(trimmed) {
                let root = pkg.split_once('.').map_or(pkg, |(head, _)| head);
                let is_known = root == "baku"
                    || root == "std"
                    || ext_pkg_names.iter().any(|p| p == pkg || p == root)
                    || local_mod_names.iter().any(|m| m == pkg || m == root);
                if !is_known {
                    out.push((pkg.to_owned(), file_label.to_owned(), idx + 1));
                }
            }
        }

        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block_comment {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
            } else if in_string {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    in_string = false;
                    i += 1;
                } else {
                    i += 1;
                }
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
            } else if bytes[i] == b'"' {
                in_string = true;
                i += 1;
            } else if bytes[i] == b'{' {
                brace_depth += 1;
                i += 1;
            } else if bytes[i] == b'}' {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            } else {
                i += 1;
            }
        }
    }
}

/// Check `source` and sibling `modules` for top-level `use <pkg>;` imports
/// referencing an extension Blood package that is not installed in the active
/// extension search directories. Returns a clear [`BloodCompileError`] instead
/// of letting the Blood compiler reject the unstripped directive with
/// `Blood has no \`use\``.
pub fn check_missing_extension_imports(
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
    ext_pkg_names: &[String],
    project_cwd: Option<&Path>,
) -> Option<BloodCompileError> {
    let local_mod_names: Vec<String> = modules
        .iter()
        .filter_map(|(rel, _)| {
            Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned)
        })
        .collect();
    let mut missing = Vec::new();
    collect_missing_use_imports(source, display_name, ext_pkg_names, &local_mod_names, &mut missing);
    for (rel, content) in modules {
        collect_missing_use_imports(content, rel, ext_pkg_names, &local_mod_names, &mut missing);
    }
    if missing.is_empty() {
        return None;
    }

    let fallback_cwd = if project_cwd.is_none() {
        std::env::current_dir().ok()
    } else {
        None
    };
    let cwd = project_cwd.or(fallback_cwd.as_deref());
    let searched = ba_data_abi::ext::native_v2::default_search_dirs(&[], cwd);

    let mut msg = String::new();
    for (pkg, file, line_no) in &missing {
        if !msg.is_empty() {
            msg.push('\n');
        }
        msg.push_str(&format!(
            "error: module/extension package '{pkg}' is not installed (imported at {file}:{line_no})"
        ));
    }
    if searched.is_empty() {
        msg.push_str("\nSearched extension directories: (none)");
    } else {
        msg.push_str("\nSearched extension directories:");
        for dir in &searched {
            msg.push_str(&format!("\n  - {}", dir.display()));
        }
    }
    msg.push_str("\nRun `ba guide --list` to list installed extension guides, or set BA_EXTENSIONS_DIR to the directory containing the extension.");

    Some(BloodCompileError {
        diagnostics: msg,
        fix_hint: MISSING_EXT_FIX_HINT.to_owned(),
    })
}

/// Discover installed extension Blood packages for `project_cwd` and run
/// [`check_missing_extension_imports`].
pub fn check_missing_extension_imports_in(
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
    project_cwd: Option<&Path>,
) -> Option<BloodCompileError> {
    let ext_pkg_names: Vec<String> = discover_blood_ext_packages(project_cwd)
        .into_iter()
        .map(|p| p.package_name)
        .collect();
    check_missing_extension_imports(source, display_name, modules, &ext_pkg_names, project_cwd)
}

fn discover_blood_ext_packages(project_cwd: Option<&Path>) -> Vec<ba_data_abi::ext::native_v2::BloodPackageSpec> {
    let fallback_cwd = if project_cwd.is_none() {
        std::env::current_dir().ok()
    } else {
        None
    };
    let cwd = project_cwd.or(fallback_cwd.as_deref());
    let (manifests, _errors) = ba_data_abi::ext::native_v2::discover_manifests(&[], cwd);
    let mut pkgs: Vec<_> = manifests
        .into_iter()
        .filter_map(|m| m.blood_package)
        .collect();
    pkgs.sort_by(|a, b| a.package_name.cmp(&b.package_name));
    pkgs.dedup_by(|a, b| a.package_name == b.package_name);
    pkgs
}

/// An extension's Blood package: every file by its path in the package.
struct BloodPackage {
    name: String,
    files: Vec<(String, Vec<u8>)>,
}

/// Read once, so that what is staged is what was hashed.
fn read_blood_package(name: &str, dir: &Path) -> Result<BloodPackage> {
    fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, Vec<u8>)>) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if path.is_dir() {
                walk(root, &path, files)?;
            } else if path.is_file() {
                let parts: Vec<_> = (path.strip_prefix(root)?.components())
                    .map(|part| part.as_os_str().to_string_lossy().into_owned())
                    .collect();
                files.push((parts.join("/"), fs::read(&path)?));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    walk(dir, dir, &mut files)
        .with_context(|| format!("reading Blood package '{name}' in '{}'", dir.display()))?;
    files.sort();
    Ok(BloodPackage {
        name: name.to_owned(),
        files,
    })
}

/// What a script is compiled against: this build's SDK and the extension packages.
fn combined_hash(sdk_hex: &str, packages: &[BloodPackage]) -> String {
    let mut h = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    part(sdk_hex.as_bytes());
    for package in packages {
        part(b"ext");
        part(package.name.as_bytes());
        for (path, bytes) in &package.files {
            part(path.as_bytes());
            part(bytes);
        }
    }
    h.finalize().to_hex().to_string()
}

/// The folder a build compiles in. Builds that share a runtime folder bring different SDK
/// files, so each SDK has its own.
fn workspace_dir(cache_dir: &Path, sdk_hex: &str) -> PathBuf {
    cache_dir.join(format!("workspace-{}", &sdk_hex[..16]))
}

/// Make the workspace hold exactly this SDK and these packages. Only the compiler's own
/// store stays.
fn ensure_workspace_staged(
    ws_dir: &Path,
    combined_sdk_hex: &str,
    packages: &[BloodPackage],
) -> Result<()> {
    let stamp_file = ws_dir.join(".sdk-hash");
    if fs::read_to_string(&stamp_file).ok().as_deref() == Some(combined_sdk_hex)
        && ws_dir.join("baku/package.blood").is_file()
        && ws_dir.join("ba_script/package.blood").is_file()
    {
        return Ok(());
    }
    fs::create_dir_all(ws_dir)?;
    // The stamp goes first: a staging that is cut short must not pass for a finished one.
    if stamp_file.exists() {
        fs::remove_file(&stamp_file)?;
    }
    for entry in fs::read_dir(ws_dir)? {
        let entry = entry?;
        if entry.file_name() == ".blood" {
            continue;
        }
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    let baku_dir = ws_dir.join("baku");
    let inc_dir = baku_dir.join("include");
    let script_dir = ws_dir.join("ba_script");
    fs::create_dir_all(&inc_dir)?;
    fs::create_dir_all(&script_dir)?;

    let mut members = vec![r#""baku""#.to_owned(), r#""ba_script""#.to_owned()];
    let mut deps = vec![r#"Dep { name: "baku", allow_ffi: true }"#.to_owned()];
    for package in packages {
        for (path, bytes) in &package.files {
            let dst = ws_dir.join(&package.name).join(path);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(dst, bytes)?;
        }
        members.push(format!(r#""{}""#, package.name));
        deps.push(format!(
            r#"Dep {{ name: "{}", allow_ffi: true }}"#,
            package.name
        ));
    }
    let ws_manifest = format!("Workspace {{ members: [{}] }}\n", members.join(", "));
    let script_manifest = format!(
        "Package {{\n    name: \"ba_script\"\n    deps: [{}]\n    ffi: .Some {{ value: Ffi {{\n        symbols: [\"ba_blood_entry\"]\n    }} }}\n}}\n",
        deps.join(", ")
    );

    fs::write(ws_dir.join("workspace.blood"), ws_manifest)?;
    fs::write(baku_dir.join("package.blood"), BAKU_PACKAGE_MANIFEST)?;
    fs::write(inc_dir.join("baku.h"), BAKU_H)?;
    fs::write(baku_dir.join("hotload_shim.c"), HOTLOAD_SHIM_C)?;
    fs::write(baku_dir.join("hotload.blood"), HOTLOAD_BLOOD)?;
    for (name, content) in SDK_BLOOD_FILES {
        fs::write(baku_dir.join(name), content)?;
    }
    fs::write(script_dir.join("package.blood"), script_manifest)?;
    fs::write(&stamp_file, combined_sdk_hex)?;
    Ok(())
}

fn clean_diagnostics(raw: &str, ws_dir: &Path, display_name: &str) -> String {
    let full_user = ws_dir
        .join("ba_script/user_script.blood")
        .display()
        .to_string();
    raw.replace(&full_user, display_name)
        .replace("ba_script/user_script.blood", display_name)
        .replace("namespace ba_script; ", "")
        .trim()
        .to_owned()
}

/// Discover the bundled Blood SDK directory in priority order:
/// 1. `$BAKU_BLOOD_SDK`
/// 2. `<current_exe>/../bindings/blood`
/// 3. `~/.local/share/baku/current/bindings/blood`
#[allow(dead_code)]
pub fn discover_blood_sdk() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BAKU_BLOOD_SDK").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.join("baku.blood").is_file() {
            return Some(fs::canonicalize(&p).unwrap_or(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(prefix) = exe.parent().and_then(Path::parent) {
            let cand = prefix.join("bindings/blood");
            if cand.join("baku.blood").is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = std::env::home_dir() {
        let cand = home.join(".local/share/baku/current/bindings/blood");
        if cand.join("baku.blood").is_file() {
            return Some(cand);
        }
    }
    None
}

fn has_pub_fn_run(source: &str) -> bool {
    source.lines().any(|line| {
        let t = line.trim_start();
        !t.starts_with("//") && (t.starts_with("pub fn run(") || t.starts_with("pub fn run ("))
    })
}

fn walk_blood_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            walk_blood_files(root, &path, out)?;
        } else if path.is_file()
            && name.ends_with(".blood")
            && name != "package.blood"
            && name != "workspace.blood"
            && let Ok(rel) = path.strip_prefix(root)
        {
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_str, path));
        }
    }
    Ok(())
}

/// Collect sibling/nested `.blood` module files belonging to `entry_path`'s
/// local directory. When `entry_dir` contains `package.blood` or the caller
/// passed a directory (`is_dir_entry`), every `.blood` file is included;
/// otherwise sibling files declaring their own `pub fn run(` are skipped so
/// folders of standalone scripts (such as `examples/`) never collide.
pub fn collect_local_modules(
    entry_path: &Path,
    is_dir_entry: bool,
) -> Result<Vec<(String, String)>> {
    let canonical_entry = fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    let Some(dir) = canonical_entry.parent() else {
        return Ok(Vec::new());
    };
    let is_package = is_dir_entry || dir.join("package.blood").is_file();
    let mut files = Vec::new();
    walk_blood_files(dir, dir, &mut files)?;
    let mut modules = Vec::new();
    for (rel, path) in files {
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if canon == canonical_entry {
            continue;
        }
        let text = fs::read_to_string(&path)
            .with_context(|| format!("reading local Blood module '{}'", path.display()))?;
        if !is_package && has_pub_fn_run(&text) {
            continue;
        }
        modules.push((rel, text));
    }
    modules.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(modules)
}

fn prepare_module_source(
    source: &str,
    default_ns: &str,
    ext_pkgs: &[String],
    local_mod_names: &[String],
) -> String {
    let mut has_ns = false;
    let lines: Vec<&str> = source.split('\n').collect();
    for raw in &lines {
        let t = raw.trim_start();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.starts_with("namespace ") {
            has_ns = true;
            break;
        }
    }
    let mut injected = has_ns;
    let mut out = Vec::with_capacity(lines.len());
    for raw in &lines {
        let cr = raw.ends_with('\r');
        let line = if cr { &raw[..raw.len() - 1] } else { *raw };
        let trimmed = line.trim();
        let is_use_pkg = |pkg: &str| -> bool {
            let prefix = format!("use {pkg}");
            trimmed == prefix
                || trimmed == format!("{prefix};")
                || trimmed.starts_with(&format!("{prefix} "))
                || trimmed.starts_with(&format!("{prefix};//"))
                || trimmed.starts_with(&format!("{prefix} //"))
        };
        let is_mod_local = local_mod_names.iter().any(|m| {
            let prefix = format!("mod {m}");
            trimmed == prefix
                || trimmed == format!("{prefix};")
                || trimmed.starts_with(&format!("{prefix};//"))
                || trimmed.starts_with(&format!("{prefix} //"))
        });
        let is_stripped = is_use_pkg("baku")
            || ext_pkgs.iter().any(|p| is_use_pkg(p))
            || is_mod_local;
        let rewritten = if is_stripped {
            if !injected {
                injected = true;
                format!("namespace {default_ns} // {trimmed}")
            } else {
                format!("// {trimmed}")
            }
        } else if !injected && !trimmed.is_empty() && !trimmed.starts_with("//") {
            injected = true;
            format!("namespace {default_ns}; {line}")
        } else {
            line.to_owned()
        };
        if cr {
            out.push(format!("{rewritten}\r"));
        } else {
            out.push(rewritten);
        }
    }
    if !injected {
        out.push(format!("namespace {default_ns}"));
    }
    out.join("\n")
}

fn clean_script_dir(script_dir: &Path) -> Result<()> {
    if !script_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(script_dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_name() == "package.blood" {
            continue;
        }
        if path.is_dir() {
            let _ = fs::remove_dir_all(&path);
        } else {
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

pub fn compile_or_cached(
    runtime_root: &Path,
    source: &str,
    display_name: &str,
) -> Result<CompiledBlood> {
    compile_or_cached_with_modules(runtime_root, source, display_name, &[])
}

/// Parse a single `key=value` script argument (used by `ba run --arg` and `--`).
pub fn parse_script_kv(raw: &str) -> Result<(String, String)> {
    let (k, v) = raw
        .split_once('=')
        .with_context(|| format!("the script argument is '{raw}' | fix: write it as name=value"))?;
    let key = k.trim();
    ensure!(!key.is_empty(), "the script argument '{raw}' has no name before the = | fix: write it as name=value");
    Ok((key.to_owned(), v.to_owned()))
}

/// Parse trailing `ba run ... -- ...` script arguments (`key=val`, `--k=v`, `--k v`, `--flag`).
pub fn parse_trailing_script_args(tokens: &[String], out: &mut Vec<(String, String)>) -> Result<()> {
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if let Some(rest) = tok.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                ensure!(!k.is_empty(), "the script argument '{tok}' has no name before the = | fix: write it as name=value");
                out.push((k.to_owned(), v.to_owned()));
            } else {
                ensure!(!rest.is_empty(), "there is a second -- among the script arguments | fix: keep one -- and write each argument as name=value");
                let next_is_val = tokens.get(i + 1).is_some_and(|n| !n.starts_with("--"));
                if next_is_val {
                    i += 1;
                    out.push((rest.to_owned(), tokens[i].clone()));
                } else {
                    out.push((rest.to_owned(), "true".to_owned()));
                }
            }
        } else {
            out.push(parse_script_kv(tok)?);
        }
        i += 1;
    }
    Ok(())
}

/// Prepare user + sibling module sources and compute the BLAKE3 artifact cache key.
/// Script CLI arguments are intentionally absent from this key so `ba run -- k=v`
/// never triggers a recompile.
pub fn prepare_and_hash_artifact(
    combined_sdk_hex: &str,
    bin_size: u64,
    bin_mtime: u128,
    source: &str,
    ext_pkg_names: &[String],
    modules: &[(String, String)],
) -> (String, String, Vec<(String, String)>, String) {
    let local_mod_names: Vec<String> = modules
        .iter()
        .filter_map(|(rel, _)| {
            Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned)
        })
        .collect();
    let (ns, raw_prepared) = prepare_user_source_with_exts(source, ext_pkg_names);
    let prepared_source = if local_mod_names.is_empty() {
        raw_prepared
    } else {
        prepare_module_source(&raw_prepared, &ns, ext_pkg_names, &local_mod_names)
    };
    let prepared_modules: Vec<(String, String)> = modules
        .iter()
        .map(|(rel, content)| {
            (
                rel.clone(),
                prepare_module_source(content, &ns, ext_pkg_names, &local_mod_names),
            )
        })
        .collect();
    let entry_source = generate_entry_trampoline(&ns);

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"baku-blood-artifact/v2\0");
    hasher.update(combined_sdk_hex.as_bytes());
    hasher.update(&bin_size.to_le_bytes());
    hasher.update(&bin_mtime.to_le_bytes());
    hasher.update(prepared_source.as_bytes());
    hasher.update(b"\0");
    hasher.update(entry_source.as_bytes());
    for (rel, content) in &prepared_modules {
        hasher.update(b"\0mod:");
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(content.as_bytes());
    }
    let artifact_hash = hasher.finalize().to_hex().to_string();
    (prepared_source, entry_source, prepared_modules, artifact_hash)
}

pub fn compile_or_cached_with_modules(
    runtime_root: &Path,
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
) -> Result<CompiledBlood> {
    compile_or_cached_with_modules_in(runtime_root, source, display_name, modules, None)
}

pub fn compile_or_cached_with_modules_in(
    runtime_root: &Path,
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
    project_cwd: Option<&Path>,
) -> Result<CompiledBlood> {
    let blood_bin = discover_blood()?;
    compile_or_cached_with_bin_and_modules(
        runtime_root,
        &blood_bin,
        source,
        display_name,
        modules,
        project_cwd,
    )
}

#[cfg(test)]
fn compile_or_cached_with_bin(
    runtime_root: &Path,
    blood_bin: &Path,
    source: &str,
    display_name: &str,
) -> Result<CompiledBlood> {
    compile_or_cached_with_bin_and_modules(runtime_root, blood_bin, source, display_name, &[], None)
}

fn compile_or_cached_with_bin_and_modules(
    runtime_root: &Path,
    blood_bin: &Path,
    source: &str,
    display_name: &str,
    modules: &[(String, String)],
    project_cwd: Option<&Path>,
) -> Result<CompiledBlood> {
    let t0 = Instant::now();
    let (bin_size, bin_mtime) = binary_stamp(blood_bin);

    let cache_dir = runtime_root.join(crate::handlers::blood::BLOOD_CACHE_SUBDIR);
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(&cache_dir)?;

    // Fail fast on a mismatched Blood binary before hashing SDK/extensions or staging workspace.
    // Cache the verified (path, size, mtime, version) stamp so warm cache hits still pay zero spawns.
    let ver_stamp_path = cache_dir.join(".verified-blood");
    let expected_stamp = format!(
        "{}|{bin_size}|{bin_mtime}|{EXPECTED_BLOOD_VERSION}",
        blood_bin.display()
    );
    if fs::read_to_string(&ver_stamp_path).ok().as_deref() != Some(expected_stamp.as_str()) {
        verify_blood_version(blood_bin)?;
        let _ = fs::write(&ver_stamp_path, &expected_stamp);
    }

    let base_sdk_hex = sdk_hash_hex();
    let ext_pkgs = discover_blood_ext_packages(project_cwd)
        .iter()
        .map(|pkg| read_blood_package(&pkg.package_name, &pkg.package_dir))
        .collect::<Result<Vec<_>>>()?;
    let ext_pkg_names: Vec<String> = ext_pkgs.iter().map(|p| p.name.clone()).collect();
    if let Some(err) = check_missing_extension_imports(
        source,
        display_name,
        modules,
        &ext_pkg_names,
        project_cwd,
    ) {
        return Err(err.into());
    }
    let combined_sdk_hex = combined_hash(base_sdk_hex, &ext_pkgs);

    let (prepared_source, entry_source, prepared_modules, artifact_hash) =
        prepare_and_hash_artifact(
            &combined_sdk_hex,
            bin_size,
            bin_mtime,
            source,
            &ext_pkg_names,
            modules,
        );

    let ext = std::env::consts::DLL_EXTENSION;
    let artifact_path = cache_dir.join(format!("{artifact_hash}.{ext}"));
    if artifact_path.is_file() {
        let compile_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        return Ok(CompiledBlood {
            plugin_path: artifact_path,
            artifact_hash,
            compile_ms,
            cache_hit: true,
        });
    }

    let lock_file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache_dir.join("compiler.lock"))?;
    lock_file.lock()?;

    // Re-check after acquiring lock in case a concurrent invocation just built the same hash.
    if artifact_path.is_file() {
        let compile_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        return Ok(CompiledBlood {
            plugin_path: artifact_path,
            artifact_hash,
            compile_ms,
            cache_hit: true,
        });
    }

    let ws_dir = workspace_dir(&cache_dir, base_sdk_hex);
    ensure_workspace_staged(&ws_dir, &combined_sdk_hex, &ext_pkgs)?;
    let script_dir = ws_dir.join("ba_script");
    clean_script_dir(&script_dir)?;
    fs::write(script_dir.join("user_script.blood"), &prepared_source)?;
    fs::write(script_dir.join("__ba_entry.blood"), &entry_source)?;
    for (rel, content) in &prepared_modules {
        let safe_rel = if rel == "user_script.blood" || rel == "__ba_entry.blood" {
            format!("__mod_{rel}")
        } else {
            rel.clone()
        };
        let dst = script_dir.join(&safe_rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(dst, content)?;
    }

    let tmp_build_dir = tempfile::Builder::new()
        .prefix(".tmp-blood-")
        .tempdir_in(&cache_dir)?;
    let tmp_so = tmp_build_dir.path().join(format!("plugin.{ext}"));
    let tmp_hdr = tmp_build_dir.path().join("plugin.h");

    let mut cmd = Command::new(blood_bin);
    cmd.current_dir(&ws_dir)
        // A caller's BLOOD_DB is bound to a single workspace path; unset it so
        // this staged workspace keeps its own store under BLOOD_CACHE_DIR.
        .env_remove("BLOOD_DB")
        // Line tables let a failed run name the script line.
        .args(["--no-color", "build", "ba_script", "--dev", "--symbols", "--emit", "cdylib"])
        .arg("--emit-header")
        .arg(&tmp_hdr)
        .arg("-o")
        .arg(&tmp_so);
    if let Some(compile_cache) = ensure_private_blood_cache_dir(runtime_root) {
        cmd.env("BLOOD_CACHE_DIR", compile_cache);
    }
    let output = cmd
        .output()
        .with_context(|| format!("spawning '{}'", blood_bin.display()))?;

    if !output.status.success() || !tmp_so.is_file() {
        let mut combined = String::new();
        let out_str = String::from_utf8_lossy(&output.stdout);
        let err_str = String::from_utf8_lossy(&output.stderr);
        if !out_str.trim().is_empty() {
            combined.push_str(out_str.trim());
        }
        if !err_str.trim().is_empty() {
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(err_str.trim());
        }
        if combined.is_empty() {
            combined = format!("blood build exited with {}", output.status);
        }
        let cleaned = clean_diagnostics(&combined, &ws_dir, display_name);
        let fix_hint = compile_error_fix_hint(&cleaned);
        return Err(BloodCompileError {
            diagnostics: cleaned,
            fix_hint,
        }
        .into());
    }

    // Atomically publish `<blake3>.<ext>` into `<runtime>/blood-cache/`.
    let mut staged = tempfile::NamedTempFile::new_in(&cache_dir)?;
    let bytes = fs::read(&tmp_so)?;
    staged.write_all(&bytes)?;
    staged.as_file().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = staged
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o755));
    }
    staged.persist(&artifact_path)?;

    let compile_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    Ok(CompiledBlood {
        plugin_path: artifact_path,
        artifact_hash,
        compile_ms,
        cache_hit: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_error_fix_hints_are_actionable_and_nonempty() {
        assert!(compile_error_fix_hint("syntax error: let mut x = 1").contains("no `let mut`"));
        assert!(compile_error_fix_hint("unknown module foo").contains("Sibling"));
        assert!(compile_error_fix_hint("expected 3 arguments, found 2").contains("Argument count"));
        assert!(compile_error_fix_hint("rejected unbound_name: foo is not bound").contains("Unbound"));
        assert!(compile_error_fix_hint("unhandled effect baku.Baku").contains("needs {"));
        assert!(compile_error_fix_hint("type mismatch: expected f32, found i32").contains("Type mismatch"));
        let fallback = compile_error_fix_hint("some obscure error");
        assert!(fallback.contains("ba guide blood") && fallback.contains("blood"));
    }

    #[cfg(unix)]
    #[test]
    fn private_blood_cache_dir_is_mode_0700() {
        use std::os::unix::fs::PermissionsExt;
        if std::env::var_os("BLOOD_CACHE_DIR").is_some_and(|v| !v.is_empty()) {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = ensure_private_blood_cache_dir(tmp.path()).expect("cache dir");
        assert_eq!(dir, tmp.path().join(BLOOD_COMPILE_CACHE_SUBDIR));
        let mode = fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "expected 0700, got {mode:o}");
    }

    #[test]
    fn delta_script_with_new_direct_scene_apis_keeps_line_numbers() {
        let delta = concat!(
            "use baku\n",
            "\n",
            "pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
            "    let steel = s.object(\"Steel\")?\n",
            "    let _ = steel.set_metallic(0.96)?.set_roughness(0.14)?\n",
            "    let key = s.find_light(\"Key\")?\n",
            "    let _ = key.set_energy(260.0)?.look_at(0.0, 0.0, 0.45)?.set_temperature(3400.0)?\n",
            "    let ped = s.object(\"Pedestal\")?\n",
            "    let _ = ped.rotate_by(0.0, 0.0, 0.35)?\n",
            "    s.save_blend_current(\"shot.blend\")?\n",
            "}\n",
        );
        let (ns, prepared) = prepare_user_source(delta);
        assert_eq!(ns, "ba_script");
        assert_eq!(prepared.lines().count(), delta.lines().count());
        assert!(prepared.contains("namespace ba_script // use baku"));
        assert!(prepared.contains("steel.set_metallic(0.96)?.set_roughness(0.14)?"));
        assert!(prepared.contains("key.set_energy(260.0)?.look_at(0.0, 0.0, 0.45)?.set_temperature(3400.0)?"));
        assert!(prepared.contains("ped.rotate_by(0.0, 0.0, 0.35)?"));
        assert!(prepared.contains("s.save_blend_current(\"shot.blend\")?"));
    }

    #[test]
    fn line_numbers_stay_exact_across_use_baku_and_bare_scripts() {
        let s1 = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    s.lint()?\n}\n";
        let (ns1, out1) = prepare_user_source(s1);
        assert_eq!(ns1, "ba_script");
        assert_eq!(out1.lines().count(), s1.lines().count());

        let s2 = "// header comment\npub fn run(s: baku.Scene) {\n}\n";
        let (ns2, out2) = prepare_user_source(s2);
        assert_eq!(ns2, "ba_script");
        assert_eq!(out2.lines().count(), s2.lines().count());

        let s3 = "namespace custom_shot\npub fn run(s: baku.Scene) {\n}\n";
        let (ns3, out3) = prepare_user_source(s3);
        assert_eq!(ns3, "custom_shot");
        assert_eq!(out3.lines().count(), s3.lines().count());
    }

    #[cfg(unix)]
    #[test]
    fn version_mismatch_fails_fast_with_actionable_fix_hint() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("temp dir");
        let fake_blood = dir.path().join("blood");
        fs::write(&fake_blood, "#!/bin/sh\necho 'blood 0.0.21 (mock)'\n").unwrap();
        fs::set_permissions(&fake_blood, fs::Permissions::from_mode(0o755)).unwrap();

        let runtime = tempfile::tempdir().expect("temp runtime");
        let t0 = Instant::now();
        let err = compile_or_cached_with_bin(
            runtime.path(),
            &fake_blood,
            "use baku\npub fn run(s: baku.Scene) { let _ = s }\n",
            "scene.blood",
        )
        .err()
        .expect("mismatched blood version must fail");
        assert!(t0.elapsed().as_secs() < 5, "version check should fail fast");
        let te = err
            .downcast_ref::<BloodToolchainError>()
            .expect("should return structured BloodToolchainError");
        assert!(te.message.contains("0.0.28"), "{}", te.message);
        assert!(te.message.contains("blood 0.0.21"), "{}", te.message);
        assert!(te.fix_hint.contains("BLOOD"), "{}", te.fix_hint);
        assert!(te.fix_hint.contains("BA_BLOOD_BIN"), "{}", te.fix_hint);
        assert!(te.fix_hint.contains("PATH"), "{}", te.fix_hint);
        assert!(
            te.fix_hint.contains("blood-0.0.28"),
            "{}",
            te.fix_hint
        );
        // Workspace must never be staged when version check fails.
        assert!(
            !workspace_dir(
                &runtime
                    .path()
                    .join(crate::handlers::blood::BLOOD_CACHE_SUBDIR),
                sdk_hash_hex()
            )
            .exists(),
            "workspace should not be staged on version mismatch"
        );
    }

    fn files_in(dir: &Path) -> Vec<String> {
        let package = read_blood_package("all", dir).unwrap();
        package.files.into_iter().map(|(path, _)| path).collect()
    }

    /// Another build that shares the runtime folder may bring SDK files this one does not
    /// know. They must not get into its compilation, nor its files into theirs.
    #[test]
    fn builds_that_share_a_runtime_folder_do_not_share_a_workspace() {
        let cache = tempfile::tempdir().unwrap();
        let other = "f".repeat(64);
        assert_ne!(
            workspace_dir(cache.path(), sdk_hash_hex()),
            workspace_dir(cache.path(), &other)
        );
        if discover_blood().is_err() {
            return;
        }
        let cache = cache
            .path()
            .join(crate::handlers::blood::BLOOD_CACHE_SUBDIR);
        // A second home for something `objects.blood` declares, where builds up to now
        // staged and where another build stages now.
        let declared = "namespace baku\npub struct MeshCounts { pub verts: u64 }\n";
        let foreign = [cache.join("workspace"), workspace_dir(&cache, &other)];
        for dir in &foreign {
            fs::create_dir_all(dir.join("baku")).unwrap();
            fs::write(dir.join("baku/newer.blood"), declared).unwrap();
        }
        let source = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } \
                      fails { baku.BaError } {\n    s.lint()?\n}\n";
        compile_or_cached(cache.parent().unwrap(), source, "scene.blood").unwrap();
        for dir in &foreign {
            assert_eq!(files_in(dir), ["baku/newer.blood"]);
        }
    }

    #[test]
    fn a_workspace_holds_exactly_what_its_stamp_says() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let ws = dir.path().join("ws");
        fs::create_dir_all(source.join("deep")).unwrap();
        fs::write(source.join("a.blood"), "namespace pack\n").unwrap();
        fs::write(source.join("deep/b.blood"), "namespace pack\n").unwrap();
        fs::write(source.join(".hidden"), "").unwrap();
        let stage = || {
            let packages = [read_blood_package("pack", &source).unwrap()];
            let hash = combined_hash(sdk_hash_hex(), &packages);
            ensure_workspace_staged(&ws, &hash, &packages).unwrap();
            hash
        };
        let first = stage();
        assert_eq!(files_in(&ws.join("pack")), ["a.blood", "deep/b.blood"]);
        let sdk = files_in(&ws.join("baku"));
        assert!(sdk.contains(&"objects.blood".to_owned()) && sdk.contains(&"include/baku.h".to_owned()));

        // Moving a file changes what is compiled, so it changes the hash.
        fs::rename(source.join("deep/b.blood"), source.join("b.blood")).unwrap();
        let second = stage();
        assert_ne!(first, second);
        assert_eq!(files_in(&ws.join("pack")), ["a.blood", "b.blood"]);

        // What is left of a staging that was cut short, or of a package that is gone, does
        // not survive the next one. The compiler's store does.
        fs::remove_file(ws.join(".sdk-hash")).unwrap();
        fs::write(ws.join("baku/stray.blood"), "").unwrap();
        fs::create_dir_all(ws.join("gone")).unwrap();
        fs::create_dir_all(ws.join(".blood")).unwrap();
        fs::write(ws.join(".blood/store"), "kept").unwrap();
        assert_eq!(stage(), second);
        assert_eq!(files_in(&ws.join("baku")), sdk);
        assert!(!ws.join("gone").exists());
        assert!(ws.join(".blood/store").is_file());
    }

    #[test]
    fn bundled_blood_examples_compile_for_ba_run() {
        if discover_blood().is_err() {
            return;
        }
        let runtime = tempfile::tempdir().expect("temp runtime");
        let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bindings/blood/examples");
        for name in [
            "demo_blood_rig.blood",
            "diagnostics.blood",
            "inspection.blood",
            "shader_decal.blood",
        ] {
            let path = examples_dir.join(name);
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let compiled = compile_or_cached(runtime.path(), &source, name)
                .unwrap_or_else(|e| panic!("compile {name} for ba run failed:
{e}"));
            assert!(compiled.plugin_path.is_file(), "{name} plugin missing");
        }
    }

    #[test]
    fn expected_blood_version_matches_toolchain_toml() {
        let toml = include_str!("../../../tools/blood-toolchain.toml");
        let pinned = toml
            .lines()
            .filter_map(|line| line.split_once('='))
            .find(|(k, _)| k.trim() == "version")
            .map(|(_, v)| v.trim().trim_matches('"'))
            .expect("version key in tools/blood-toolchain.toml");
        assert_eq!(
            EXPECTED_BLOOD_VERSION, pinned,
            "crates/ba-commands/src/blood_compile.rs drifted from tools/blood-toolchain.toml"
        );

        let blood_src = include_str!("../../../blood/ba/blood_compile.blood");
        let expected_line = format!("pub const EXPECTED_BLOOD_VERSION: str = \"{pinned}\"");
        assert!(
            blood_src.lines().any(|line| line.trim() == expected_line),
            "blood/ba/blood_compile.blood drifted from tools/blood-toolchain.toml (expected `{expected_line}`)"
        );
    }
}