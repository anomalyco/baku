//! CLI-only signed update. No installer scripts, shell commands or daemon calls.
pub mod install;
mod release;

use crate::args::Globals;
use crate::changelog::Entry;
use crate::{error::CliError, output};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform::expand_home;
#[cfg(unix)]
use ba_protocol::platform::home_dir;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    time::Duration,
};

pub struct Options {
    prefix: PathBuf,
    bin: PathBuf,
    channel: String,
    check: bool,
    force: bool,
    notes: bool,
}

fn variable(key: &str) -> Option<String> {
    env::var(key).ok().filter(|s| !s.is_empty())
}

fn receipt(prefix: &Path) -> Result<Option<Value>> {
    let file = prefix.join("install.json");
    if !file.try_exists()? {
        return Ok(None);
    }
    let value: Value = serde_json::from_slice(&fs::read(&file)?)
        .with_context(|| format!("Invalid {}", file.display()))?;
    ensure!(
        value["app"] == "baku" && value["artifact"] == "cli" && value["method"] == "direct",
        "Not a direct Baku CLI installation: {}",
        prefix.display()
    );
    Ok(Some(value))
}

fn installed_prefix() -> Option<PathBuf> {
    let exe = env::current_exe().ok()?.canonicalize().ok()?;
    let versions = exe.parent()?.parent()?.parent()?;
    let prefix = versions.parent()?;
    (versions.ends_with("versions") && prefix.join("install.json").is_file())
        .then(|| prefix.to_owned())
}

fn default_prefix() -> Result<PathBuf> {
    if let Some(dir) = installed_prefix() {
        return Ok(dir);
    }
    #[cfg(windows)]
    let data = PathBuf::from(variable("LOCALAPPDATA").context("Set BAKU_PREFIX or LOCALAPPDATA")?);
    #[cfg(unix)]
    let data = match variable("XDG_DATA_HOME") {
        Some(path) => PathBuf::from(path),
        None => home_dir()
            .context("Set BAKU_PREFIX or HOME")?
            .join(".local/share"),
    };
    Ok(data.join("baku"))
}

impl Options {
    pub fn parse(args: &[String]) -> Result<Self> {
        let (mut check, mut force) = (false, false);
        let mut notes = false;
        let (mut channel, mut prefix, mut bin) = (None, None, None);
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            let (flag, inline) = arg
                .split_once('=')
                .map_or((arg.as_str(), None), |(a, b)| (a, Some(b)));
            let option = match flag {
                "--json" if inline.is_none() => continue,
                "--notes" if inline.is_none() => {
                    notes = true;
                    continue;
                }
                "--check" if inline.is_none() => {
                    check = true;
                    continue;
                }
                "--force" if inline.is_none() => {
                    force = true;
                    continue;
                }
                "--channel" => &mut channel,
                "--prefix" => &mut prefix,
                "--install-dir" => &mut bin,
                _ => bail!("Unknown update option: {arg}"),
            };
            let value = inline
                .or_else(|| iter.next().map(String::as_str))
                .filter(|v| !v.is_empty() && !v.starts_with("--"))
                .with_context(|| format!("{flag} needs a value"))?;
            ensure!(
                option.replace(value.to_owned()).is_none(),
                "Repeated {flag}"
            );
        }
        ensure!(!(check && force), "Use either --check or --force");
        let prefix = match prefix.or_else(|| variable("BAKU_PREFIX")) {
            Some(s) => expand_home(&s),
            None => default_prefix()?,
        };
        let prefix = std::path::absolute(prefix)?;
        ensure!(
            prefix.parent().is_some(),
            "Cannot install at a filesystem root"
        );
        let receipt = receipt(&prefix)?;
        let bin = match bin.or_else(|| variable("BAKU_INSTALL")) {
            Some(s) => expand_home(&s),
            None => match receipt.as_ref().and_then(|r| r["install_dir"].as_str()) {
                Some(s) => PathBuf::from(s),
                #[cfg(windows)]
                None => prefix.join("bin"),
                #[cfg(unix)]
                None => home_dir()
                    .context("Set BAKU_INSTALL or HOME")?
                    .join(".local/bin"),
            },
        };
        let bin = std::path::absolute(bin)?;
        ensure!(
            !bin.starts_with(prefix.join("versions")) && !bin.starts_with(prefix.join("current")),
            "The command directory must be outside current and versions"
        );
        let channel = channel
            .or_else(|| variable("BAKU_CHANNEL"))
            .or_else(|| {
                receipt
                    .as_ref()?
                    .get("channel")?
                    .as_str()
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "stable".into());
        ensure!(
            matches!(channel.as_str(), "stable" | "dev"),
            "Channel must be stable or dev"
        );
        Ok(Self {
            prefix,
            bin,
            channel,
            check,
            force,
            notes,
        })
    }

    pub fn execute(&self, fetch: &release::Fetch<'_>) -> Result<Value> {
        self.execute_at(fetch, None)
    }

    fn execute_at(&self, fetch: &release::Fetch<'_>, _runtime: Option<&Path>) -> Result<Value> {
        let latest = release::resolve(&self.channel, fetch)?;
        let current = install::current(&self.prefix)?;
        let required = current.as_deref() != Some(&latest.version);
        let install = !self.check && (required || self.force);
        let mut result = json!({"channel":self.channel,"platform":latest.platform,"previous":current,
            "installed":if install{Some(&latest.version)}else{current.as_ref()},
            "latest":latest.version,"signature_verified":true,"update_available":required && !install,
            "updated":install,"prefix":self.prefix,"install_dir":self.bin});
        if install {
            #[cfg(feature = "farm")]
            let runtime = ba_supervisor::resolve_runtime_root(_runtime);
            #[cfg(feature = "farm")]
            let broker = ba_supervisor::farm::upgrade::watch(&runtime);
            let entries = install::apply(self, &latest, fetch, current.as_deref())?;
            #[cfg(feature = "farm")]
            add_farm_receipt(&mut result, broker, &runtime, &self.prefix);
            add_notes(&mut result, entries, self.notes);
        } else if !self.check {
            install::cleanup(&self.prefix)?;
        }
        Ok(result)
    }
}

// The running updater predates the release it is installing. Ask the verified
// staged CLI for its notes, falling back to our own for pre-changelog builds.
fn release_notes(cli: &Path, previous: Option<&str>, installed: &str) -> Vec<Entry<String>> {
    use crate::changelog::{parse_version, since};
    let Some(previous) = previous.and_then(|s| parse_version(s).ok()) else {
        return vec![];
    };
    let Ok(upper) = parse_version(installed) else {
        return vec![];
    };
    if upper == previous {
        return vec![];
    }
    #[derive(serde::Deserialize)]
    struct Notes {
        entries: Vec<Entry<String>>,
    }
    let mut entries = std::process::Command::new(cli)
        .args(["changelog", "--since", &previous.to_string(), "--json"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| serde_json::from_slice::<Notes>(&out.stdout).ok())
        .map(|notes| notes.entries)
        .unwrap_or_else(|| {
            since(&previous)
                .iter()
                .map(|e| Entry {
                    version: e.version.to_owned(),
                    markdown: e.markdown.to_owned(),
                })
                .collect()
        });
    entries.retain(|e| {
        parse_version(&e.version).is_ok_and(|v| {
            v.cmp_precedence(&previous).is_gt()
                && (installed.starts_with("0.0.0-dev-") || !v.cmp_precedence(&upper).is_gt())
        })
    });
    entries
}

fn add_notes(receipt: &mut Value, entries: Vec<Entry<String>>, notes: bool) {
    receipt["new_versions"] = entries.iter().map(|entry| json!(entry.version)).collect();
    if !entries.is_empty()
        && let Some(prev) = receipt["previous"].as_str()
    {
        receipt["changelog_cmd"] = json!(format!("ba changelog --since {prev}"));
    }
    if notes {
        receipt["changelog"] = json!(entries);
    }
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    let options = match Options::parse(args) {
        Ok(options) => options,
        Err(e) => {
            let err = CliError::validation(format!("{e:#}")).with_hint("Run ba update --help.");
            output::print_error(&err, globals.pretty);
            return err.exit;
        }
    };
    let client = ureq::Agent::config_builder()
        .https_only(true)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(900)))
        .build()
        .new_agent();
    let fetch = move |path: &str| -> Result<Box<dyn Read>> {
        let response = client
            .get(format!("https://anoma.ly{path}"))
            .call()
            .with_context(|| format!("Downloading {path}"))?;
        ensure!(
            response.status() == 200,
            "Unexpected HTTP status {}",
            response.status()
        );
        Ok(Box::new(response.into_body().into_reader()))
    };
    let result = match globals.runtime_dir.as_deref() {
        Some(root) => options.execute_at(&fetch, Some(root)),
        None => options.execute(&fetch),
    };
    match result {
        Ok(value) => {
            output::print_json(&value, globals.pretty);
            0
        }
        Err(e) => {
            let err = CliError::internal(format!("Update failed: {e:#}"));
            output::print_error(&err, globals.pretty);
            err.exit
        }
    }
}

#[cfg(feature = "farm")]
fn add_farm_receipt(
    result: &mut Value,
    broker: std::io::Result<Option<ba_supervisor::farm::upgrade::Broker>>,
    runtime: &Path,
    prefix: &Path,
) {
    let status = match broker {
        Ok(Some(broker)) => broker.wait_for_update(runtime, prefix),
        Ok(None) => Ok(false),
        Err(_) => Err("unconfirmed broker; restart legacy farm manually when idle"),
    };
    result["farm_restarted"] = json!(status == Ok(true));
    if let Err(reason) = status {
        result["farm_deferred"] = json!(reason);
    }
}
