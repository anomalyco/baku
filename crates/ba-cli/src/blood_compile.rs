//! Blood 0.0.19 hot-load compiler, ergonomic script trampoline, and BLAKE3 artifact cache.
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

const SDK_BLOOD_FILES: &[(&str, &str)] = &[
    ("baku.blood", include_str!("../../../bindings/blood/baku.blood")),
    ("film.blood", include_str!("../../../bindings/blood/film.blood")),
    ("model.blood", include_str!("../../../bindings/blood/model.blood")),
    ("assets.blood", include_str!("../../../bindings/blood/assets.blood")),
    ("fluid.blood", include_str!("../../../bindings/blood/fluid.blood")),
    ("shader.blood", include_str!("../../../bindings/blood/shader.blood")),
    ("texture.blood", include_str!("../../../bindings/blood/texture.blood")),
    ("vision.blood", include_str!("../../../bindings/blood/vision.blood")),
    ("objects.blood", include_str!("../../../bindings/blood/objects.blood")),
];

const WORKSPACE_MANIFEST: &str = "Workspace { members: [\"baku\", \"ba_script\"] }\n";

const BAKU_PACKAGE_MANIFEST: &str = "Package {\n\
    name: \"baku\"\n\
    version: \"0.1.0\"\n\
    ffi: .Some { value: Ffi {\n\
        symbols: [\n\
            \"ba_hotload_*\",\n\
            \"ba_scene_*\", \"ba_mesh_*\", \"ba_shader_*\", \"ba_object_*\",\n\
            \"ba_image_*\", \"ba_texture_*\", \"ba_camera_*\", \"ba_spatial_*\", \"ba_visual_diff*\",\n\
            \"ba_last_error\",\n\
            \"ba_geonodes_eval\", \"ba_anim_eval_frame\", \"ba_fluid_create\",\n\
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

#[derive(Debug)]
pub struct BloodCompileError {
    pub diagnostics: String,
}

impl std::fmt::Display for BloodCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.diagnostics)
    }
}

impl std::error::Error for BloodCompileError {}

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

pub fn discover_blood() -> Result<PathBuf> {
    let exe = format!("blood{}", std::env::consts::EXE_SUFFIX);
    if let Some(explicit) = std::env::var_os("BLOOD").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(explicit);
        if is_executable(&p) {
            return Ok(fs::canonicalize(&p).unwrap_or(p));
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
    anyhow::bail!(
        "Blood 0.0.19 compiler not found (searched $BLOOD, $PATH, and ~/.local/bin/blood)"
    )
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
    let out = Command::new(blood_bin)
        .arg("--version")
        .output()
        .with_context(|| format!("failed to execute '{}'", blood_bin.display()))?;
    ensure!(
        out.status.success(),
        "'{} --version' exited with {}",
        blood_bin.display(),
        out.status
    );
    let ver = String::from_utf8_lossy(&out.stdout);
    ensure!(
        ver.trim_start().starts_with("blood 0.0.19"),
        "expected Blood 0.0.19, got '{}'",
        ver.trim()
    );
    Ok(())
}

/// Transform ergonomic Blood scripts (`use baku` and/or omitted `namespace`) into a
/// valid package file while preserving 100% exact 1-based line numbers for diagnostics.
pub fn prepare_user_source(source: &str) -> (String, String) {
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
        let is_use_baku = trimmed == "use baku"
            || trimmed == "use baku;"
            || trimmed.starts_with("use baku ")
            || trimmed.starts_with("use baku;//")
            || trimmed.starts_with("use baku //");
        let rewritten = if is_use_baku {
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
             provide {{ baku.Baku, baku.Hotload, std.sys.Host }} {{\n\
                 let status = try {{\n\
                     baku.hotload_begin(api)?\n\
                     run(baku.Scene {{ handle: scene }})?\n\
                     baku.BA_OK\n\
                 }} catch {{\n\
                     baku.BaError {{ status }} => status\n\
                 }}\n\
                 baku.hotload_end()\n\
                 status\n\
             }}\n\
         }}\n"
    )
}

fn ensure_workspace_staged(ws_dir: &Path, sdk_hex: &str) -> Result<()> {
    let stamp_file = ws_dir.join(".sdk-hash");
    if fs::read_to_string(&stamp_file).ok().as_deref() == Some(sdk_hex)
        && ws_dir.join("baku/package.blood").is_file()
        && ws_dir.join("ba_script/package.blood").is_file()
    {
        return Ok(());
    }
    let baku_dir = ws_dir.join("baku");
    let inc_dir = baku_dir.join("include");
    let script_dir = ws_dir.join("ba_script");
    fs::create_dir_all(&inc_dir)?;
    fs::create_dir_all(&script_dir)?;

    fs::write(ws_dir.join("workspace.blood"), WORKSPACE_MANIFEST)?;
    fs::write(baku_dir.join("package.blood"), BAKU_PACKAGE_MANIFEST)?;
    fs::write(inc_dir.join("baku.h"), BAKU_H)?;
    fs::write(baku_dir.join("hotload_shim.c"), HOTLOAD_SHIM_C)?;
    fs::write(baku_dir.join("hotload.blood"), HOTLOAD_BLOOD)?;
    for (name, content) in SDK_BLOOD_FILES {
        fs::write(baku_dir.join(name), content)?;
    }
    fs::write(script_dir.join("package.blood"), SCRIPT_PACKAGE_MANIFEST)?;
    fs::write(&stamp_file, sdk_hex)?;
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

pub fn compile_or_cached(
    runtime_root: &Path,
    source: &str,
    display_name: &str,
) -> Result<CompiledBlood> {
    let t0 = Instant::now();
    let blood_bin = discover_blood()?;
    let (bin_size, bin_mtime) = binary_stamp(&blood_bin);
    let sdk_hex = sdk_hash_hex();

    let (ns, prepared_source) = prepare_user_source(source);
    let entry_source = generate_entry_trampoline(&ns);

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"baku-blood-artifact/v1\0");
    hasher.update(sdk_hex.as_bytes());
    hasher.update(&bin_size.to_le_bytes());
    hasher.update(&bin_mtime.to_le_bytes());
    hasher.update(prepared_source.as_bytes());
    hasher.update(b"\0");
    hasher.update(entry_source.as_bytes());
    let artifact_hash = hasher.finalize().to_hex().to_string();

    let cache_dir = runtime_root.join(ba_commands::handlers::blood::BLOOD_CACHE_SUBDIR);
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(&cache_dir)?;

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

    verify_blood_version(&blood_bin)?;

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

    let ws_dir = cache_dir.join("workspace");
    ensure_workspace_staged(&ws_dir, sdk_hex)?;
    let script_dir = ws_dir.join("ba_script");
    fs::write(script_dir.join("user_script.blood"), &prepared_source)?;
    fs::write(script_dir.join("__ba_entry.blood"), &entry_source)?;

    let tmp_build_dir = tempfile::Builder::new()
        .prefix(".tmp-blood-")
        .tempdir_in(&cache_dir)?;
    let tmp_so = tmp_build_dir.path().join(format!("plugin.{ext}"));
    let tmp_hdr = tmp_build_dir.path().join("plugin.h");

    let output = Command::new(&blood_bin)
        .current_dir(&ws_dir)
        .args(["--no-color", "build", "ba_script", "--dev", "--emit", "cdylib"])
        .arg("--emit-header")
        .arg(&tmp_hdr)
        .arg("-o")
        .arg(&tmp_so)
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
        return Err(BloodCompileError {
            diagnostics: cleaned,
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
}