//! Local-only capacity management. Provider options never enter a render request or the
//! MCP schema. Only the broker can turn live invitations into an operation permit.
mod adapter;
mod http;
mod pool;
mod registry;

use crate::{client, error::CliError, output, params, session};
use adapter::Adapter;
use anyhow::{Context, Result, bail, ensure};
use ba_cli::args::Globals;
use ba_supervisor::farm::cloud as billing;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::OnceLock};

const HELP: &str = "\
ba farm provider list | show NAME | rm NAME | preset NAME PRESET [FILE] [--volume-id ID --volume-mount PATH]
ba farm provider add NAME (--builtin runpod|shadeform|huggingface | --file FILE --origin HTTPS_ORIGIN)
  --api-key-env BAKU_NAME_API_KEY --image REGISTRY/IMAGE@sha256:DIGEST
  --funding-project PROJECT --funding-cap-usd USD --sandbox-ready [--namespace NAME]
  [--volume-id ID --volume-mount PATH]
  [--max-instances N --max-usd-per-hour USD --max-total-usd USD --idle-shutdown-s S --max-lifetime-s S]
ba farm up --provider NAME --preset PRESET --count N [--keep-warm 10m] [--max-usd USD] [--dry-run]
ba farm status|reconcile|down --provider NAME
ba render.sequence --provider NAME --preset PRESET --count N [--keep-warm 10m] [--max-usd USD] [--dry-run] --out_dir DIR
Use a dedicated capped project without automatic recharge. Set relay:true in farm-policy.json.
--sandbox-ready confirms a compatible contained runtime; see docker/baku-worker/README.md.
";

static KEYS: OnceLock<BTreeMap<String, String>> = OnceLock::new();

fn key_name(s: &str) -> bool {
    s.starts_with("BAKU_")
        && s.ends_with("_API_KEY")
        && (14..=96).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Called before CLI dispatch, including commands which only spawn a session or extension.
/// The reaper is the sole child explicitly given one of these variables.
pub(super) fn capture_keys() {
    let mut keys = BTreeMap::new();
    for (name, value) in std::env::vars_os() {
        let Some(name) = name.to_str() else { continue };
        if key_name(name) {
            // SAFETY: first operation of main, before spawning threads or reading config.
            unsafe { std::env::remove_var(name) };
            if let Ok(value) = value.into_string() {
                keys.insert(name.to_owned(), value);
            }
        }
    }
    let _ = KEYS.set(keys);
}

fn key(name: &str) -> Result<&'static str> {
    KEYS.get()
        .and_then(|k| k.get(name))
        .map(String::as_str)
        .filter(|s| (1..=4096).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_graphic()))
        .context("set the registered BAKU_*_API_KEY environment variable")
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    version: u8,
    adapter: Adapter,
    presets: BTreeMap<String, Preset>,
    limits: Limits,
    #[serde(default)]
    namespace: String,
    #[serde(default)]
    api_key_env: String,
    #[serde(default)]
    image: String,
    #[serde(default)]
    funding_cap_usd: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Preset {
    gpu: String,
    vram_gb: u32,
    disk_gb: u32,
    #[serde(default)]
    region: String,
    #[serde(default)]
    cloud: String,
    max_usd_per_hour: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    volume_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    volume_mount: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Limits {
    max_instances: u32,
    max_usd_per_hour: String,
    max_total_usd: String,
    idle_shutdown_s: u64,
    max_lifetime_s: u64,
}

struct Launch<'a> {
    namespace: &'a str,
    preset: &'a Preset,
    image: &'a str,
    tag: &'a str,
    token: &'a str,
    expires_at: u64,
    lifetime_s: u64,
    budget_micro: u64,
}

fn micro(s: &str) -> Result<u64> {
    let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
    ensure!(
        whole.len() <= 9
            && !whole.is_empty()
            && fraction.len() <= 6
            && !s.ends_with('.')
            && whole
                .bytes()
                .chain(fraction.bytes())
                .all(|c| c.is_ascii_digit()),
        "expected decimal USD with at most six fractional digits"
    );
    let n = whole.parse::<u64>()? * 1_000_000 + format!("{fraction:0<6}").parse::<u64>()?;
    ensure!(n != 0, "USD amount must be positive");
    Ok(n)
}

fn duration(s: &str) -> Result<u64> {
    let (n, scale) = match s.as_bytes().last() {
        Some(b's') => (&s[..s.len() - 1], 1),
        Some(b'm') => (&s[..s.len() - 1], 60),
        Some(b'h') => (&s[..s.len() - 1], 3600),
        _ => (s, 1),
    };
    n.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(scale))
        .context("expected duration, e.g. 30s, 10m or 1h")
}

#[derive(Default)]
struct Flags(BTreeMap<String, String>);

impl Flags {
    fn split(args: &[String], render: bool) -> Result<(Self, Vec<String>)> {
        let mut flags = Self::default();
        let mut rest = Vec::new();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            if render && matches!(arg.as_str(), "--json" | "--params") {
                rest.push(arg.clone());
                rest.push(iter.next().context("missing JSON argument")?.clone());
                continue;
            }
            if render && arg == "--" {
                rest.push(arg.clone());
                rest.extend(iter.cloned());
                break;
            }
            let (name, inline) = arg
                .split_once('=')
                .map_or((arg.as_str(), None), |(n, v)| (n, Some(v)));
            if render
                && !matches!(
                    name,
                    "--provider"
                        | "--preset"
                        | "--count"
                        | "--keep-warm"
                        | "--max-usd"
                        | "--dry-run"
                        | "--invite"
                )
            {
                rest.push(arg.clone());
                continue;
            }
            ensure!(name.starts_with("--"), "expected a farm flag");
            let value = if matches!(name, "--dry-run" | "--sandbox-ready") {
                ensure!(inline.is_none(), "unexpected value on boolean flag");
                "true"
            } else {
                inline
                    .or_else(|| iter.next().map(String::as_str))
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .context("missing farm flag value")?
            };
            ensure!(
                flags.0.insert(name.to_owned(), value.to_owned()).is_none(),
                "duplicate farm flag"
            );
        }
        Ok((flags, rest))
    }
    fn take(&mut self, name: &str) -> Option<String> {
        self.0.remove(name)
    }
    fn need(&mut self, name: &str) -> Result<String> {
        self.take(name)
            .with_context(|| format!("missing {name}; see ba farm --help"))
    }
    fn finish(self) -> Result<()> {
        ensure!(
            self.0.is_empty(),
            "unknown or misplaced farm flag; see ba farm --help"
        );
        Ok(())
    }
}

struct Selection {
    provider: String,
    preset: String,
    count: u32,
    keep: Option<u64>,
    cap: Option<u64>,
    dry: bool,
}

impl Selection {
    fn parse(mut f: Flags) -> Result<Self> {
        let result = Self {
            provider: f.need("--provider")?,
            preset: f.need("--preset")?,
            count: f.need("--count")?.parse().context("invalid count")?,
            keep: f.take("--keep-warm").as_deref().map(duration).transpose()?,
            cap: f.take("--max-usd").as_deref().map(micro).transpose()?,
            dry: f.take("--dry-run").is_some(),
        };
        f.finish()?;
        ensure!(
            (1..=ba_protocol::farm::MAX_PEERS as u32).contains(&result.count),
            "expected 1 to {} machines",
            ba_protocol::farm::MAX_PEERS
        );
        Ok(result)
    }
}

pub(super) fn selected(args: &[String]) -> bool {
    args.iter()
        .any(|a| matches!(a.split('=').next(), Some("--provider" | "--invite")))
}

fn local(g: &Globals) -> Result<()> {
    ensure!(
        g.socket.is_none()
            && g.token.is_none()
            && g.request_key.is_none()
            && std::env::var_os("BAKU_SOCKET").is_none(),
        "cloud operations require a named local session"
    );
    ba_supervisor::validate_session_id(&g.session_name())?;
    Ok(())
}

fn farm(g: &Globals, args: &[String]) -> Result<Option<Value>> {
    local(g)?;
    match args {
        [] => {
            output::print_text(HELP);
            Ok(None)
        }
        [verb, ..] if matches!(verb.as_str(), "-h" | "--help") => {
            output::print_text(HELP);
            Ok(None)
        }
        [verb, rest @ ..] if verb == "provider" => registry::manage(g, rest).map(Some),
        [verb, rest @ ..] => {
            let (mut f, _) = Flags::split(rest, false)?;
            if verb == "up" {
                let selection = Selection::parse(f)?;
                if selection.dry {
                    return pool::estimate(g, &selection).map(Some);
                }
                return pool::acquire(g, &selection, false).map(|lease| Some(lease.summary()));
            }
            let name = f.need("--provider")?;
            f.finish()?;
            match verb.as_str() {
                "status" | "reconcile" | "down" => pool::control(g, &name, verb).map(Some),
                "__reap" => pool::watch(g, &name).map(|()| None),
                _ => bail!("unknown farm operation; see ba farm --help"),
            }
        }
    }
}

fn fail(g: &Globals, err: impl std::fmt::Display) -> i32 {
    let error = CliError::validation(err.to_string());
    output::print_error(&error, g.pretty);
    error.exit
}

pub(super) fn run(g: &Globals, args: &[String]) -> i32 {
    match farm(g, args) {
        Ok(Some(value)) => {
            output::print_json(&value, g.pretty);
            0
        }
        Ok(None) => 0,
        Err(e) => fail(g, e),
    }
}

/// Complete parameter validation and wake a parked logical session before reserving GPUs.
/// This path intentionally cannot retry a render with a consumed operation permit.
pub(super) fn sequence(g: &Globals, args: &[String]) -> i32 {
    match render(g, args) {
        Ok(code) => code,
        Err(e) => fail(g, e),
    }
}

fn render(g: &Globals, args: &[String]) -> Result<i32> {
    local(g)?;
    if args.iter().any(|a| a == "--help" || a == "-h") {
        output::print_text(HELP);
        return Ok(0);
    }
    let (mut flags, tokens) = Flags::split(args, true)?;
    let manual = flags.take("--invite");
    let selection = if manual.is_some() {
        flags.finish()?;
        None
    } else {
        Some(Selection::parse(flags)?)
    };
    let cmd = "render.sequence";
    let spec = ba_spec::SpecRegistry::find_command(cmd).context("render.sequence unavailable")?;
    let mut params = match params::coerce_params(&spec, &tokens) {
        Ok(params) => params,
        Err(error) => {
            output::print_error(&error, g.pretty);
            return Ok(error.exit);
        }
    };
    // Validate the same effective flags the daemon sees. `--json` may
    // contain values the registry coerces (e.g. background: "true").
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    ensure!(
        params.get("worker").is_none()
            && !params["background"].as_bool().unwrap_or(false)
            && params["farm_calibration"] != "off",
        "cloud renders require automatic worker selection, calibration and foreground execution"
    );
    if let Some(s) = &selection
        && s.dry
    {
        output::print_json(&pool::estimate(g, s)?, g.pretty);
        return Ok(0);
    }
    if std::env::var_os("BAKU_NO_AUTO_BAKE").is_some_and(|v| v == "1") {
        params["auto_bake"] = false.into();
    }
    ba_ext::Policy::forward(cmd, &mut params);
    let resolved = (|| {
        session::logical_dispatch(g, "session.info", &json!({}))?;
        let s = session::resolve_for_call(g, session::Start::for_command(cmd, g.no_start))?;
        session::check_protocol(g, &s)?;
        Ok::<_, CliError>(s)
    })();
    let session = match resolved {
        Ok(s) => s,
        Err(e) => {
            output::print_error(&e, g.pretty);
            return Ok(e.exit);
        }
    };
    // Fail-fast farm eligibility preflight on the active session BEFORE renting
    // any cloud pods or consuming a one-shot permit.
    let mut preflight_params = params.clone();
    if let Some(s) = &selection {
        let mock_http =
            cfg!(feature = "test-hooks") && std::env::var_os("BAKU_FARM_MOCK_HTTP").is_some();
        // Mock fleets may use CPU-only fixtures with no device request.
        // Explicit device selections always exercise real GPU eligibility.
        if pool::preset_is_gpu(g, s)?
            && (params["device"].is_string() || !mock_http)
            && let Some(obj) = preflight_params.as_object_mut()
        {
            obj.insert("_cloud_require_gpu".to_owned(), Value::Bool(true));
        }
    }
    let preflight_req = ba_protocol::Request {
        id: None,
        cmd: "render.farm_preflight".to_owned(),
        params: preflight_params,
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: ba_ext::env_extensions_project().map(|p| p.display().to_string()),
    };
    match client::Client::connect(&session.socket_path).and_then(|mut c| c.call(&preflight_req)) {
        Ok(r) if r.ok => {}
        Ok(r) => {
            output::print_response_error(&r, &session.session_id, g.pretty);
            return Ok(ba_mcp::result::EXIT_FAILURE);
        }
        Err(e) => {
            output::print_error(&e, g.pretty);
            return Ok(e.exit);
        }
    }
    let lease = selection
        .as_ref()
        .map(|s| pool::acquire(g, s, true))
        .transpose()?;
    let ids = if let Some(l) = &lease {
        l.ids.join(",")
    } else {
        manual.context("missing invite")?
    };
    let permit = pool::permit(g, &ids, lease.is_none())?;
    let req = ba_protocol::Request {
        id: Some(format!("cloud:{permit}")),
        cmd: cmd.to_owned(),
        params,
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: ba_ext::env_extensions_project().map(|p| p.display().to_string()),
    };
    let response = client::Client::connect(&session.socket_path).and_then(|mut c| c.call(&req));
    drop(lease);
    Ok(match response {
        Ok(r) if r.ok => {
            let mut value =
                crate::attach_recovery(r.result.unwrap_or(Value::Null), session.recovery);
            output::attach_daemon_stale(&mut value, r.build.as_deref(), &session.session_id);
            output::print_json(&value, g.pretty);
            if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Ok(r) => {
            output::print_response_error(&r, &session.session_id, g.pretty);
            ba_mcp::result::EXIT_FAILURE
        }
        Err(e) => {
            output::print_error(&e, g.pretty);
            e.exit
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_numbers_do_not_round_down_or_accept_nonfinite_values() {
        assert_eq!(micro("0.000001").unwrap(), 1);
        assert_eq!(micro("1.97").unwrap(), 1_970_000);
        for v in [
            "0",
            "0.0000001",
            "1.",
            "1e4",
            "inf",
            "NaN",
            "-10",
            "+1",
            "999999999999",
        ] {
            assert!(micro(v).is_err())
        }
        assert!(duration("18446744073709551615h").is_err());
    }
    #[test]
    fn render_values_cannot_select_a_provider() {
        let args = ["--json", "--provider", "--", "--provider", "x"].map(String::from);
        let (f, t) = Flags::split(&args, true).unwrap();
        assert!(f.0.is_empty());
        assert_eq!(t, args);
    }
}
