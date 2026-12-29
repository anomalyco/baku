//! `ba farm ext add|list|rm` — TOML-backed extension source registry for
//! automatic farm extension resolution (LAN, cloud, and mixed farms).

use anyhow::{Context, Result, bail, ensure};
use ba_protocol::farm::ext::{ExtSource, ExtSourcesConfig, parse_ext_source_flag};
use serde_json::{Value, json};
use std::path::Path;

pub(super) const HELP: &str = "\
ba farm ext add <ID> --source <PATH|URL> [--target <TRIPLE|source>] [--sha256 <HEX>] [--blake3 <HEX>]
ba farm ext list
ba farm ext rm <ID> [--target <TRIPLE|source>]

URL sources (.baext, .tar, .tar.gz, .tar.zst, .git) are fetched directly by ONE worker pod
per target triple (0 bytes through Home), verified against optional #sha256=/--sha256 or
#blake3=/--blake3 digests (exactly 64 hex chars), compiled natively with Blood on the pod
when source-only, and shared pod-to-pod via P2P to all sibling pods. Local PATH sources are
chunked on file boundaries and uploaded at most once from Home, then shared via BLAKE3 P2P.
";

const USAGE_ADD: &str = "usage: ba farm ext add <ID> --source <PATH|URL> [--target <TRIPLE|source>] [--sha256 <HEX>] [--blake3 <HEX>]";

pub(super) fn manage(args: &[String]) -> Result<Value> {
    manage_at(&ExtSourcesConfig::default_path(), args)
}

fn is_http_url(source: &str) -> bool {
    source.starts_with("http://") || source.starts_with("https://")
}

fn parse_digest(flag: &str, raw: &str) -> Result<String> {
    ensure!(
        raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit()),
        "{flag} expects exactly 64 ASCII hex characters (got {} characters)",
        raw.len()
    );
    Ok(raw.to_ascii_lowercase())
}

fn attach_digests(source: String, sha256: Option<&str>, blake3: Option<&str>) -> Result<String> {
    if sha256.is_none() && blake3.is_none() {
        return Ok(source);
    }
    if sha256.is_some() {
        ensure!(
            is_http_url(&source),
            "--sha256 requires --source to be an http:// or https:// URL (got '{source}')"
        );
    }
    if blake3.is_some() {
        ensure!(
            is_http_url(&source),
            "--blake3 requires --source to be an http:// or https:// URL (got '{source}')"
        );
    }
    let (base, fragment) = match source.split_once('#') {
        Some((base, fragment)) => (base.to_owned(), Some(fragment)),
        None => (source, None),
    };
    let mut parts: Vec<String> = fragment
        .filter(|f| !f.is_empty())
        .map(|f| f.split('&').map(str::to_owned).collect())
        .unwrap_or_default();
    for (key, supplied) in [("sha256", sha256), ("blake3", blake3)] {
        let Some(value) = supplied else { continue };
        let prefix = format!("{key}=");
        let existing: Vec<String> = parts
            .iter()
            .filter_map(|part| part.strip_prefix(&prefix).map(str::to_owned))
            .collect();
        if let Some(conflict) = existing.iter().find(|v| v.as_str() != value) {
            bail!(
                "URL fragment already contains {key}={conflict}, conflicting with --{key} {value}"
            );
        }
        if existing.is_empty() {
            parts.push(format!("{key}={value}"));
        }
    }
    if parts.is_empty() {
        Ok(base)
    } else {
        Ok(format!("{base}#{}", parts.join("&")))
    }
}

pub(super) fn manage_at(path: &Path, args: &[String]) -> Result<Value> {
    let Some((verb, rest)) = args.split_first() else {
        bail!("expected `ba farm ext add|list|rm`; see `ba farm --help`");
    };
    match verb.as_str() {
        "list" => {
            ensure!(rest.is_empty(), "usage: ba farm ext list");
            let cfg = ExtSourcesConfig::load_from(path).map_err(anyhow::Error::msg)?;
            Ok(json!({
                "config": path.display().to_string(),
                "sources": cfg.sources,
            }))
        }
        "add" => {
            let Some((id, flags)) = rest.split_first() else {
                bail!("{USAGE_ADD}");
            };
            ensure!(
                !id.trim().is_empty() && !id.starts_with("--"),
                "{USAGE_ADD}"
            );
            let mut source: Option<String> = None;
            let mut target: Option<String> = None;
            let mut sha256: Option<String> = None;
            let mut blake3: Option<String> = None;
            let mut iter = flags.iter();
            while let Some(arg) = iter.next() {
                let (name, inline) = arg
                    .split_once('=')
                    .map_or((arg.as_str(), None), |(n, v)| (n, Some(v)));
                let mut val = || {
                    inline
                        .or_else(|| iter.next().map(String::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .with_context(|| format!("missing value for {name}"))
                };
                match name {
                    "--source" => {
                        ensure!(source.is_none(), "duplicate --source");
                        source = Some(val()?.to_owned());
                    }
                    "--target" => {
                        ensure!(target.is_none(), "duplicate --target");
                        target = Some(val()?.to_owned());
                    }
                    "--sha256" => {
                        ensure!(sha256.is_none(), "duplicate --sha256");
                        sha256 = Some(parse_digest("--sha256", val()?)?);
                    }
                    "--blake3" => {
                        ensure!(blake3.is_none(), "duplicate --blake3");
                        blake3 = Some(parse_digest("--blake3", val()?)?);
                    }
                    other => bail!("unknown flag '{other}' for `ba farm ext add`\n  {}", USAGE_ADD),
                }
            }
            let source = source.with_context(|| format!("missing --source; {}", USAGE_ADD))?;
            let source = attach_digests(source, sha256.as_deref(), blake3.as_deref())?;
            let entry = ExtSource {
                id: id.trim().to_owned(),
                source,
                target,
            };
            let mut cfg = ExtSourcesConfig::load_from(path).map_err(anyhow::Error::msg)?;
            cfg.upsert(entry.clone());
            cfg.save_to(path).map_err(anyhow::Error::msg)?;
            Ok(json!({
                "ok": true,
                "config": path.display().to_string(),
                "source": entry,
            }))
        }
        "rm" | "remove" => {
            let Some((id, flags)) = rest.split_first() else {
                bail!("usage: ba farm ext rm <ID> [--target <TRIPLE|source>]");
            };
            ensure!(
                !id.trim().is_empty() && !id.starts_with("--"),
                "usage: ba farm ext rm <ID> [--target <TRIPLE|source>]"
            );
            let mut target: Option<String> = None;
            let mut iter = flags.iter();
            while let Some(arg) = iter.next() {
                let (name, inline) = arg
                    .split_once('=')
                    .map_or((arg.as_str(), None), |(n, v)| (n, Some(v)));
                match name {
                    "--target" => {
                        ensure!(target.is_none(), "duplicate --target");
                        let v = inline
                            .or_else(|| iter.next().map(String::as_str))
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .context("missing value for --target")?;
                        target = Some(v.to_owned());
                    }
                    other => bail!("unknown flag '{other}' for `ba farm ext rm`"),
                }
            }
            let mut cfg = ExtSourcesConfig::load_from(path).map_err(anyhow::Error::msg)?;
            let removed = cfg.remove(id.trim(), target.as_deref());
            cfg.save_to(path).map_err(anyhow::Error::msg)?;
            Ok(json!({
                "ok": true,
                "removed": removed,
                "config": path.display().to_string(),
            }))
        }
        other => bail!("unknown `ba farm ext` subcommand '{other}'; expected add, list or rm"),
    }
}

pub(super) fn register_inline(specs: &[String]) -> Result<()> {
    let path = ExtSourcesConfig::default_path();
    let mut cfg = ExtSourcesConfig::load_from(&path).map_err(anyhow::Error::msg)?;
    for spec in specs {
        let entry = parse_ext_source_flag(spec).map_err(anyhow::Error::msg)?;
        cfg.upsert(entry);
    }
    cfg.save_to(&path).map_err(anyhow::Error::msg)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEX_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const HEX_A_UPPER: &str = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const HEX_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn farm_ext_add_list_rm_roundtrips_toml() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("farm-extensions.toml");

        let empty = manage_at(&cfg_path, &s(&["list"])).unwrap();
        assert_eq!(empty["sources"].as_array().unwrap().len(), 0);

        manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.humanoid",
                "--source",
                "/opt/exts/humanoid-linux",
                "--target",
                "linux-x86_64",
            ]),
        )
        .unwrap();
        manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.humanoid",
                "--source=https://example.com/humanoid-src.tar.gz",
                "--target=source",
            ]),
        )
        .unwrap();
        manage_at(
            &cfg_path,
            &s(&["add", "baku.snow", "--source", "/opt/exts/snow"]),
        )
        .unwrap();

        let raw = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(raw.contains("[[source]]"), "{raw}");
        assert!(raw.contains("baku.humanoid"), "{raw}");
        assert!(!raw.trim_start().starts_with('{'), "must be TOML, not JSON");

        let listed = manage_at(&cfg_path, &s(&["list"])).unwrap();
        assert_eq!(listed["sources"].as_array().unwrap().len(), 3);

        // Update in place for same (id, target).
        manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.humanoid",
                "--source",
                "/opt/exts/humanoid-linux-v2",
                "--target",
                "linux-x86_64",
            ]),
        )
        .unwrap();
        let listed = manage_at(&cfg_path, &s(&["list"])).unwrap();
        assert_eq!(listed["sources"].as_array().unwrap().len(), 3);

        let rm_one = manage_at(
            &cfg_path,
            &s(&["rm", "baku.humanoid", "--target", "source"]),
        )
        .unwrap();
        assert_eq!(rm_one["removed"], 1);

        let rm_all = manage_at(&cfg_path, &s(&["rm", "baku.humanoid"])).unwrap();
        assert_eq!(rm_all["removed"], 1);

        let listed = manage_at(&cfg_path, &s(&["list"])).unwrap();
        assert_eq!(listed["sources"].as_array().unwrap().len(), 1);
        assert_eq!(listed["sources"][0]["id"], "baku.snow");
    }

    #[test]
    fn farm_ext_add_url_digest_flags_merge_into_fragment() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("farm-extensions.toml");

        let added = manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.humanoid",
                "--source",
                "https://example.com/humanoid.tar.zst",
                "--sha256",
                HEX_A_UPPER,
                "--blake3",
                HEX_B,
            ]),
        )
        .unwrap();
        assert_eq!(
            added["source"]["source"],
            format!("https://example.com/humanoid.tar.zst#sha256={HEX_A}&blake3={HEX_B}")
        );

        // Existing matching fragment is kept and not duplicated.
        let matching_source = format!("https://example.com/snow.baext#sha256={HEX_A}");
        let matching = manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.snow",
                "--source",
                &matching_source,
                "--sha256",
                HEX_A,
            ]),
        )
        .unwrap();
        assert_eq!(
            matching["source"]["source"],
            format!("https://example.com/snow.baext#sha256={HEX_A}")
        );

        // Existing unrelated fragment entries are preserved when merging.
        let blake_flag = format!("--blake3={HEX_B}");
        let merged = manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.tree",
                "--source=https://example.com/tree.git#ref=main",
                &blake_flag,
            ]),
        )
        .unwrap();
        assert_eq!(
            merged["source"]["source"],
            format!("https://example.com/tree.git#ref=main&blake3={HEX_B}")
        );

        // Conflicting fragments are rejected.
        let conflict_sha = format!("https://example.com/snow.baext#sha256={HEX_B}");
        let err = manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.snow",
                "--source",
                &conflict_sha,
                "--sha256",
                HEX_A,
            ]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicting"), "{err:#}");
        let conflict_blake = format!("https://example.com/snow.baext#blake3={HEX_A}");
        let err = manage_at(
            &cfg_path,
            &s(&[
                "add",
                "baku.snow",
                "--source",
                &conflict_blake,
                "--blake3",
                HEX_B,
            ]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicting"), "{err:#}");
    }

    #[test]
    fn farm_ext_add_rejects_bad_digests_and_non_urls() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("farm-extensions.toml");

        let short = "a".repeat(63);
        let long = "a".repeat(65);
        let non_hex = "a".repeat(63) + "g";
        for (flag, bad) in [
            ("--sha256", short.as_str()),
            ("--sha256", long.as_str()),
            ("--sha256", non_hex.as_str()),
            ("--blake3", short.as_str()),
            ("--blake3", non_hex.as_str()),
        ] {
            let err = manage_at(
                &cfg_path,
                &s(&[
                    "add",
                    "baku.humanoid",
                    "--source",
                    "https://example.com/humanoid.tar.zst",
                    flag,
                    bad,
                ]),
            )
            .unwrap_err();
            assert!(err.to_string().contains("64"), "{err:#}");
        }

        for (flag, source) in [
            ("--sha256", "/opt/exts/humanoid"),
            ("--blake3", "/opt/exts/humanoid"),
            ("--sha256", "file:///opt/exts/humanoid"),
            ("--blake3", "ftp://example.com/humanoid.tar.zst"),
        ] {
            let err = manage_at(
                &cfg_path,
                &s(&[
                    "add",
                    "baku.humanoid",
                    "--source",
                    source,
                    flag,
                    HEX_A,
                ]),
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("http:// or https://"),
                "{err:#}"
            );
        }
    }

    #[test]
    fn render_sequence_ext_source_and_flags_coerce_cleanly() {
        let spec = ba_spec::SpecRegistry::find_command("render.sequence").unwrap();
        let tokens = s(&[
            "--out_dir",
            "/tmp/out",
            "--ext-source",
            "baku.humanoid=/opt/h",
            "--ext-source=baku.snow@linux-x86_64=https://example.com/snow.baext",
            "--require-extensions",
        ]);
        let params = crate::params::coerce_params(&spec, &tokens).unwrap();
        assert_eq!(
            params["ext_sources"],
            json!([
                "baku.humanoid=/opt/h",
                "baku.snow@linux-x86_64=https://example.com/snow.baext"
            ])
        );
        assert_eq!(params["require_extensions"], true);

        let tokens_bake = s(&["--out_dir", "/tmp/out", "--bake-actors"]);
        let params_bake = crate::params::coerce_params(&spec, &tokens_bake).unwrap();
        assert_eq!(params_bake["bake_actors"], true);
    }
}
