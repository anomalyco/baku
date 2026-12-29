use anyhow::{Context, Result, bail, ensure};
use ba_chaos::config::{Config, Profile};
use std::{
    env, fs,
    io::{Read, Write},
    process::{Command, Stdio},
};

const USAGE: &str = "ba-chaos (--local-only | --config FILE) [--profile quick|standard|nightmare] [--only F2,F5,G1..G9,H1..H4] [--validate]\nRequires ba and its sibling ba-daemon. Use an isolated, capped cloud project for provider scenarios.";

fn main() -> Result<()> {
    let mut scenarios = None;
    let mut args = env::args().skip(1);
    let (mut config, mut profile, mut validate, mut local_only) = (None, None, false, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--local-only" if config.is_none() => {
                local_only = true;
                config = Some(Config::local_only());
            }
            "--config" if config.is_none() => {
                let path = args.next().context(USAGE)?;
                let mut text = String::new();
                if path == "-" {
                    std::io::stdin().take(1 << 20).read_to_string(&mut text)?;
                } else {
                    text = fs::read_to_string(path)?;
                }
                config = Some(Config::parse(&text)?)
            }
            "--profile" => profile = Some(Profile::parse(&args.next().context(USAGE)?)?),
            "--validate" => validate = true,
            "--only" => scenarios = Some(args.next().context(USAGE)?),
            _ => bail!("{USAGE}"),
        }
    }
    let mut cfg = config.context(USAGE)?;
    if let Some(profile) = profile {
        cfg.run.profile = profile;
        if local_only {
            // `local-only.toml` defaults `timeout_s = 900` for `quick`; scale
            // the overall run budget for `standard` and `nightmare` (which runs
            // 1080p@256spp F10 endurance + 183s G3 TTL renewal on CPU).
            cfg.run.timeout_s = match profile {
                Profile::Quick => cfg.run.timeout_s,
                Profile::Standard => cfg.run.timeout_s.max(3600),
                Profile::Nightmare => cfg.run.timeout_s.max(7200),
            };
        }
    }
    if let Some(names) = scenarios {
        cfg.run.scenarios = names.split(',').map(str::to_owned).collect();
    }
    cfg.validate()?;
    if validate {
        println!("Configuration valid");
        return Ok(());
    }
    if cfg.home.host != "local" {
        let host = std::mem::replace(&mut cfg.home.host, "local".into());
        let mut child = Command::new("ssh")
            .args([
                "-T",
                "-o",
                "BatchMode=yes",
                "--",
                &host,
                "ba-chaos",
                "--config",
                "-",
            ])
            .stdin(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&cfg)?)?;
        ensure!(child.wait()?.success(), "remote run failed");
    } else {
        ctrlc::set_handler(ba_chaos::interrupt)?;
        let root = ba_chaos::run(cfg)?;
        println!("PASS {}", root.join("report.json").display());
    }
    Ok(())
}
