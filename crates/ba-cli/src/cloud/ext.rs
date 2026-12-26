//! `ba farm ext add|list|rm` — TOML-backed extension source registry for
//! automatic farm extension resolution (LAN, cloud, and mixed farms).

use anyhow::{Context, Result, bail, ensure};
use ba_protocol::farm::ext::{ExtSource, ExtSourcesConfig, parse_ext_source_flag};
use serde_json::{Value, json};
use std::path::Path;

pub(super) fn manage(args: &[String]) -> Result<Value> {
    manage_at(&ExtSourcesConfig::default_path(), args)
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
                bail!("usage: ba farm ext add <ID> --source <PATH|URL> [--target <TRIPLE|source>]");
            };
            ensure!(
                !id.trim().is_empty() && !id.starts_with("--"),
                "usage: ba farm ext add <ID> --source <PATH|URL> [--target <TRIPLE|source>]"
            );
            let mut source: Option<String> = None;
            let mut target: Option<String> = None;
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
                    other => bail!("unknown flag '{other}' for `ba farm ext add`"),
                }
            }
            let source = source.context(
                "missing --source; usage: ba farm ext add <ID> --source <PATH|URL> [--target <TRIPLE|source>]",
            )?;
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
