use super::*;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read};

#[test]
fn windows_shims_must_forward_to_this_install_and_command() {
    let prefix = r"C:\Users\rootk\AppData\Local\baku";
    let relative = "@echo off\n\"%~dp0..\\current\\bin\\ba.exe\" %*\nexit /b %ERRORLEVEL%\n";
    let absolute = relative.replace("%~dp0..", prefix);
    let verbatim = relative.replace("%~dp0..", &format!(r"\\?\{prefix}"));
    for eol in ["\n", "\r\n"] {
        let relative = relative.replace('\n', eol);
        assert!(matches_shim(&relative, prefix, "ba", true));
        assert!(!matches_shim(&relative, prefix, "ba", false));
        for shim in [&absolute, &verbatim] {
            let text = shim.replace('\n', eol);
            assert!(matches_shim(&text, prefix, "ba", true));
            assert!(matches_shim(&text, prefix, "ba", false));
            assert!(!matches_shim(&text, prefix, "ba-daemon", true));
            assert!(!matches_shim(&text, r"C:\other", "ba", true));
        }
    }
    let extra = format!("{relative}echo unrelated\n");
    assert!(!matches_shim(&extra, prefix, "ba", true));
}

#[cfg(windows)]
#[test]
fn canonical_prefix_and_plain_receipt_bin_keep_installer_shim() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = dir.path().canonicalize().unwrap();
    let bin = PathBuf::from(ba_supervisor::paths::display_path(&prefix)).join("bin");
    fs::create_dir(&bin).unwrap();
    let options = Options {
        prefix,
        bin,
        channel: "stable".into(),
        check: false,
        force: false,
        notes: false,
    };
    let path = options.bin.join("ba.cmd");
    fs::write(&path, windows_shim(r"%~dp0..", "ba")).unwrap();
    assert!(command_link(&options, "ba", dir.path()).unwrap().is_none());
    fs::write(&path, "@echo off\r\nother.exe %*\r\n").unwrap();
    let err = command_link(&options, "ba", dir.path()).unwrap_err();
    assert!(err.to_string().starts_with("Unrelated command:"));
}

// Public checksums and signature from dev-39. Use the installed trust anchor
// in tests too: a forged manifest can change *every* unsigned hash.
const SUMS: &str = include_str!("dev39.sums");
const SIGNATURE: &str = "5850a53fb436e58c1a95f8cf7ab159c2afcf6404bb2d3c89a00a0b00cd26f6128c9a6eae1551949f581eed031f31056c49e3ad3627e0922b90358f571949f60c";

fn source(bad_signature: bool) -> impl Fn(&str) -> Result<Box<dyn Read>> {
    let mut sig: Vec<_> = (0..SIGNATURE.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&SIGNATURE[i..i + 2], 16).unwrap())
        .collect();
    if bad_signature {
        sig[0] ^= 1;
    }
    let entry = |name: &str, hash: String, size: usize| json!({"size":size,"sha256":hash,"url":format!("/release/baku/files/{hash}/{name}")});
    let mut targets = json!({
        "sha256sums":entry("SHA256SUMS",format!("{:x}",Sha256::digest(SUMS)),SUMS.len()),
        "sha256sums-sig":entry("SHA256SUMS.sig",format!("{:x}",Sha256::digest(&sig)),sig.len())
    });
    let corrupt = b"not the signed archive";
    for line in SUMS.lines().take(3) {
        let (hash, name) = line.split_once("  ").unwrap();
        let platform = name
            .strip_prefix("baku-0.0.0-dev-39-")
            .unwrap()
            .split('.')
            .next()
            .unwrap();
        targets[platform] = entry(name, hash.to_string(), corrupt.len());
    }
    let manifest = json!({"schema":1,"app":"baku","artifact":"cli","channel":"dev","release":{"version":"0.0.0-dev-39","targets":targets}});
    move |url: &str| -> Result<Box<dyn Read>> {
        let bytes = if url.ends_with("dev.json") {
            serde_json::to_vec(&manifest)?
        } else if url.ends_with("SHA256SUMS") {
            SUMS.as_bytes().to_vec()
        } else if url.ends_with("SHA256SUMS.sig") {
            sig.clone()
        } else {
            corrupt.to_vec()
        };
        Ok(Box::new(Cursor::new(bytes)))
    }
}

#[test]
fn signature_and_archive_tampering_leave_the_install_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = dir.path().join("baku");
    let bin = dir.path().join("links");
    let versions = prefix.join("versions");
    let original = versions.join("0.6.1/bin");
    fs::create_dir_all(&original).unwrap();
    let cli = original.join(binary("ba"));
    fs::write(&cli, b"previous").unwrap();
    let receipt = br#"{"app":"baku","artifact":"cli","method":"direct","channel":"stable"}"#;
    fs::write(prefix.join("install.json"), receipt).unwrap();
    point(&prefix, "0.6.1", dir.path()).unwrap();
    let options = Options {
        prefix: prefix.clone(),
        bin: bin.clone(),
        channel: "dev".into(),
        check: false,
        force: true,
        notes: false,
    };
    for (bad_sig, message) in [
        (true, "Invalid SHA256SUMS signature"),
        (false, "SHA-256 or size mismatch"),
    ] {
        let error = options.execute(&source(bad_sig)).unwrap_err();
        assert!(error.to_string().contains(message), "{error:#}");
        assert_eq!(fs::read(prefix.join("install.json")).unwrap(), receipt);
        assert_eq!(current(&prefix).unwrap().as_deref(), Some("0.6.1"));
        assert_eq!(fs::read(&cli).unwrap(), b"previous");
        assert_eq!(versions.read_dir().unwrap().count(), 1);
        assert!(!bin.exists());
    }
}

#[test]
fn check_only_reads_and_verifies_signed_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let options = Options {
        prefix: dir.path().join("prefix"),
        bin: dir.path().join("bin"),
        channel: "dev".into(),
        check: true,
        force: false,
        notes: false,
    };
    let fetch = source(false);
    let checked = options
        .execute(&|url| {
            assert!(!url.contains("baku-0.0.0-dev-39-"));
            fetch(url)
        })
        .unwrap();
    assert_eq!(checked["latest"], "0.0.0-dev-39");
    assert_eq!(checked["signature_verified"], true);
    assert!(checked.get("new_versions").is_none());
    assert!(checked.get("changelog_cmd").is_none());
    assert!(checked.get("changelog").is_none());
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[test]
fn updated_receipt_bounds_notes_and_keeps_markdown_opt_in() {
    use super::super::{add_notes, release_notes};
    // A release without a changelog command uses the updater's own catalog.
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("ba");
    let changes = |prev: Option<&str>, installed: &str, notes| {
        let mut result = json!({"previous": prev, "installed": installed, "updated": true});
        add_notes(&mut result, release_notes(&missing, prev, installed), notes);
        result
    };
    let compact = changes(Some("0.6.0"), "0.6.1", false);
    assert_eq!(compact["new_versions"], json!(["0.6.1"]));
    assert_eq!(compact["changelog_cmd"], "ba changelog --since 0.6.0");
    assert!(compact.get("changelog").is_none());
    let detailed = changes(Some("0.6.1"), "0.7.0", true);
    assert_eq!(detailed["new_versions"], json!(["0.7.0"]));
    assert_eq!(detailed["changelog"][0]["version"], "0.7.0");
    assert!(
        detailed["changelog"][0]["markdown"]
            .as_str()
            .unwrap()
            .starts_with("# Baku 0.7.0")
    );
    let dev = changes(Some("0.6.1"), "0.0.0-dev-42", false);
    assert!(
        dev["new_versions"]
            .as_array()
            .unwrap()
            .contains(&json!("0.7.0"))
    );
    for prev in [None, Some("0.7.0"), Some("1.0.0"), Some("unknown")] {
        let unchanged = changes(prev, "0.7.0", false);
        assert_eq!(unchanged["new_versions"], json!([]));
        assert!(unchanged.get("changelog_cmd").is_none());
    }
}

#[test]
fn notes_option_is_accepted_in_json_mode() {
    let dir = tempfile::tempdir().unwrap();
    let options = Options::parse(&[
        "--prefix".into(),
        dir.path().display().to_string(),
        "--install-dir".into(),
        dir.path().join("bin").display().to_string(),
        "--notes".into(),
        "--json".into(),
    ])
    .unwrap();
    assert!(options.notes);
}

#[cfg(unix)]
#[test]
fn staged_cli_supplies_releases_newer_than_the_updater_knows() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let cli = dir.path().join("ba");
    fs::write(
        &cli,
        r#"#!/bin/sh
[ "$*" = "changelog --since 12.0.0 --json" ] || exit 1
echo '{"entries":[{"version":"12.2.0","markdown":"Next"},{"version":"12.1.0","markdown":"New"}]}'
"#,
    )
    .unwrap();
    fs::set_permissions(&cli, fs::Permissions::from_mode(0o755)).unwrap();
    let stable = super::super::release_notes(&cli, Some("12.0.0"), "12.1.0");
    assert_eq!(stable.len(), 1);
    assert_eq!(stable[0].markdown, "New");
    let dev = super::super::release_notes(&cli, Some("12.0.0"), "0.0.0-dev-44");
    assert_eq!(dev.len(), 2);
    assert_eq!(dev[0].version, "12.2.0");
}

#[cfg(all(unix, feature = "farm"))]
#[test]
fn farm_receipt_requires_ready_replacement_or_reports_drain() {
    use super::super::add_farm_receipt;
    use ba_supervisor::farm::upgrade;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let farm = ba_supervisor::farm::private_dir(&root).unwrap();
    let _lock = ba_supervisor::FileLock::acquire(&farm.join("broker.lock")).unwrap();
    let ready = |version: &str, draining: bool| {
        let exe = root.join("versions").join(version).join("bin/ba-daemon");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, b"fixture").unwrap();
        fs::write(
            farm.join("broker-ready.json"),
            json!({"exe":exe,"draining":draining}).to_string(),
        )
        .unwrap();
    };
    ready("old", false);
    let before = upgrade::watch(&root).unwrap();
    point(&root, "new", dir.path()).unwrap();
    ready("new", false);
    let mut result = json!({"updated":true});
    add_farm_receipt(&mut result, Ok(before.clone()), &root, &root);
    assert_eq!(result["farm_restarted"], true);
    assert!(result.get("farm_deferred").is_none());
    ready("old", true);
    add_farm_receipt(&mut result, Ok(before), &root, &root);
    assert_eq!(result["farm_restarted"], false);
    assert_eq!(result["farm_deferred"], "draining active render");
}

#[cfg(windows)]
#[test]
fn skills_junction_accepts_the_installed_prefix_after_an_aliased_install() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("install");
    fs::create_dir(&root)?;
    let alias = dir.path().join("alias");
    junction::create(&root, &alias)?;
    skills_link(&alias)?;
    skills_link(&root.canonicalize()?)
}

#[test]
fn bundled_skill_follows_current_on_install_and_update() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let versions = root.join("versions");
    fs::create_dir(&versions)?;
    for version in ["0.7.1", "0.7.2"] {
        let stage = tempfile::tempdir_in(&versions)?;
        let new = stage.path().join("new");
        fs::create_dir_all(new.join("skills/baku"))?;
        fs::write(new.join("skills/baku/SKILL.md"), version)?;
        activate(&root, version, version != "0.7.1", &new, stage.path())?;
        drop(stage);
        for path in ["skills/baku/SKILL.md", "current/skills/baku/SKILL.md"] {
            assert_eq!(fs::read_to_string(root.join(path))?, version);
        }
    }
    Ok(())
}

#[test]
fn same_version_repair_keeps_live_generation_and_switches_current() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let versions = root.join("versions");
    fs::create_dir(&versions)?;
    let mut old = None;
    for generation in 0..3 {
        let stage = tempfile::Builder::new()
            .prefix(".update-")
            .tempdir_in(&versions)?;
        let new = stage.path().join("new");
        fs::create_dir_all(new.join("bin"))?;
        for name in ["ba", "ba-daemon"] {
            fs::write(new.join("bin").join(binary(name)), [generation])?;
        }
        activate(&root, "0.7.2", generation > 0, &new, stage.path())?;
        drop(stage);
        let active = root
            .join("current/bin")
            .join(binary("ba-daemon"))
            .canonicalize()?;
        assert_eq!(current(&root)?.as_deref(), Some("0.7.2"));
        assert_eq!(fs::read(&active)?, [generation]);
        if let Some(previous) = old {
            assert_ne!(active, previous);
            assert_eq!(fs::read(previous)?, [generation - 1]);
        }
        old = Some(active);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn packages_validate_require_the_cycles_worker() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let package = |worker: Option<(u32, &'static [u8])>| -> Result<tempfile::TempDir> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::create_dir_all(root.join("skills/baku"))?;
        fs::write(root.join("LICENSE"), "license")?;
        fs::write(root.join("skills/baku/SKILL.md"), "skill")?;
        fs::write(
            root.join("bin/ba"),
            "#!/bin/sh\necho 'ba 9.9.9 (0000000 2026-01-01)'\n",
        )?;
        fs::write(root.join("bin/ba-daemon"), "#!/bin/sh\n")?;
        for name in ["ba", "ba-daemon"] {
            fs::set_permissions(
                root.join("bin").join(name),
                fs::Permissions::from_mode(0o755),
            )?;
        }
        if let Some((mode, body)) = worker {
            let path = root.join("lib/cycles/ba-cycles-worker");
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(&path, body)?;
            fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
        }
        Ok(dir)
    };
    let valid = package(Some((0o755, b"#!/bin/sh\n")))?;
    validate(valid.path(), "9.9.9")?;

    let bare = package(None)?;
    let error = validate(bare.path(), "9.9.9").unwrap_err();
    assert!(format!("{error:#}").contains("lib"), "{error:#}");

    let missing_worker = package(None)?;
    fs::create_dir_all(missing_worker.path().join("lib/cycles"))?;
    let error = validate(missing_worker.path(), "9.9.9").unwrap_err();
    assert!(
        format!("{error:#}").contains("ba-cycles-worker"),
        "{error:#}"
    );

    let empty = package(Some((0o755, b"")))?;
    let error = validate(empty.path(), "9.9.9").unwrap_err();
    assert!(
        error.to_string().contains("Invalid") && error.to_string().contains("ba-cycles-worker"),
        "{error:#}"
    );

    let inert = package(Some((0o644, b"#!/bin/sh\n")))?;
    let error = validate(inert.path(), "9.9.9").unwrap_err();
    assert!(
        error.to_string().contains("Not executable")
            && error.to_string().contains("ba-cycles-worker"),
        "{error:#}"
    );

    let linked = package(Some((0o755, b"#!/bin/sh\n")))?;
    let elsewhere = tempfile::tempdir()?;
    fs::rename(
        linked.path().join("lib/cycles"),
        elsewhere.path().join("cycles"),
    )?;
    std::os::unix::fs::symlink(
        elsewhere.path().join("cycles"),
        linked.path().join("lib/cycles"),
    )?;
    assert!(validate(linked.path(), "9.9.9").is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn user_skill_links_create_update_and_preserve_real_dirs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let prefix = dir.path().join("prefix");
    let home = dir.path().join("home");
    let config = home.join(".config");
    let skill_target = prefix.join("current/skills/baku");
    fs::create_dir_all(&skill_target)?;
    fs::write(skill_target.join("SKILL.md"), "v1")?;
    fs::create_dir_all(&home)?;

    let oc_link = config.join("opencode/skills/baku");
    let alt_root = home.join(".claude");
    let alt_link = alt_root.join("skills/baku");

    // 1. Creates opencode symlink; skips optional dot-dir when absent.
    link_user_skills(&prefix, &config, &home)?;
    assert_eq!(fs::read_link(&oc_link)?, skill_target);
    assert_eq!(fs::read_to_string(oc_link.join("SKILL.md"))?, "v1");
    assert!(!alt_root.exists());

    // 2. Creates optional dot-dir symlink once the dot-dir exists, and updates stale symlinks.
    fs::create_dir_all(&alt_root)?;
    let stale = dir.path().join("stale-skill");
    fs::create_dir_all(&stale)?;
    fs::remove_file(&oc_link)?;
    std::os::unix::fs::symlink(&stale, &oc_link)?;
    fs::create_dir_all(alt_link.parent().unwrap())?;
    std::os::unix::fs::symlink(&stale, &alt_link)?;

    link_user_skills(&prefix, &config, &home)?;
    assert_eq!(fs::read_link(&oc_link)?, skill_target);
    assert_eq!(fs::read_link(&alt_link)?, skill_target);

    // 3. Leaves a real non-symlink user directory completely untouched.
    fs::remove_file(&oc_link)?;
    fs::create_dir_all(&oc_link)?;
    fs::write(oc_link.join("SKILL.md"), "user-custom")?;
    link_user_skills(&prefix, &config, &home)?;
    let meta = oc_link.symlink_metadata()?;
    assert!(meta.is_dir() && !meta.is_symlink());
    assert_eq!(fs::read_to_string(oc_link.join("SKILL.md"))?, "user-custom");
    Ok(())
}
