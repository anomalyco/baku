//! Argument parsing for `ba-bench`. Pure Rust, no external parser dependency.

use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    pub json: bool,
    pub markdown: bool,
    pub toy_only: bool,
    pub scene_only: bool,
    pub heavy: bool,
    pub cycles: bool,
    pub strict: bool,
    pub keep: bool,
    pub no_probe: bool,
    /// Enable GPU init and render benchmarks (default: GPU-free).
    pub gpu: bool,
    pub repeat: usize,
    pub scene: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    /// Set by the internal child-process init probe.
    pub init_probe: Option<bool>,
    pub help: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            json: false,
            markdown: false,
            toy_only: false,
            scene_only: false,
            heavy: false,
            cycles: false,
            strict: false,
            keep: false,
            no_probe: false,
            gpu: false,
            repeat: 5,
            scene: None,
            out_dir: None,
            init_probe: None,
            help: false,
        }
    }
}

pub fn parse(raw: &[String]) -> Result<Args, String> {
    let mut args = Args::default();
    let mut i = 0usize;
    while i < raw.len() {
        let arg = raw[i].as_str();
        match arg {
            "--json" => args.json = true,
            "--md" | "--markdown" => args.markdown = true,
            "--toy-only" => args.toy_only = true,
            "--scene-only" => args.scene_only = true,
            "--clay-only" => {
                eprintln!("[ba-bench] warning: --clay-only is deprecated; use --scene-only");
                args.scene_only = true;
            }
            "--heavy" => args.heavy = true,
            "--cycles" => args.cycles = true,
            "--strict" => args.strict = true,
            "--keep" => args.keep = true,
            "--no-probe" => args.no_probe = true,
            "--gpu" => args.gpu = true,
            "--no-gpu" => args.gpu = false,
            "--help" | "-h" => args.help = true,
            "--repeat" => {
                let value = raw
                    .get(i + 1)
                    .ok_or_else(|| "--repeat needs a value".to_string())?;
                args.repeat = parse_repeat(value)?;
                i += 1;
            }
            "--scene" | "--clay" => {
                if arg == "--clay" {
                    eprintln!("[ba-bench] warning: --clay is deprecated; use --scene");
                }
                let value = raw
                    .get(i + 1)
                    .ok_or_else(|| format!("{arg} needs a path"))?;
                args.scene = Some(PathBuf::from(value));
                i += 1;
            }
            "--out-dir" => {
                let value = raw
                    .get(i + 1)
                    .ok_or_else(|| "--out-dir needs a path".to_string())?;
                args.out_dir = Some(PathBuf::from(value));
                i += 1;
            }
            "--init-probe" => {
                let value = raw
                    .get(i + 1)
                    .ok_or_else(|| "--init-probe needs gpu or nogpu".to_string())?;
                args.init_probe = Some(match value.as_str() {
                    "gpu" => true,
                    "nogpu" => false,
                    other => {
                        return Err(format!("--init-probe expects gpu or nogpu, got {other:?}"));
                    }
                });
                i += 1;
            }
            other if other.starts_with("--repeat=") => {
                args.repeat = parse_repeat(&other["--repeat=".len()..])?;
            }
            other if other.starts_with("--scene=") => {
                args.scene = Some(PathBuf::from(&other["--scene=".len()..]));
            }
            other if other.starts_with("--out-dir=") => {
                args.out_dir = Some(PathBuf::from(&other["--out-dir=".len()..]));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag {other:?}; run with --help"));
            }
            other => {
                return Err(format!(
                    "unexpected positional argument {other:?}; run with --help"
                ));
            }
        }
        i += 1;
    }
    if args.toy_only && args.scene_only {
        return Err("--toy-only and --scene-only are mutually exclusive".to_string());
    }
    if args.json && args.markdown {
        return Err("--json and --md are mutually exclusive".to_string());
    }
    Ok(args)
}

fn parse_repeat(value: &str) -> Result<usize, String> {
    let n: usize = value
        .parse()
        .map_err(|_| format!("--repeat expects an integer, got {value:?}"))?;
    if n == 0 || n > 100 {
        return Err("--repeat must be between 1 and 100".to_string());
    }
    Ok(n)
}

pub fn usage() -> &'static str {
    "\
ba-bench - reproducible Baku benchmarks (toy scene + any .blend)

USAGE:
    ba-bench [OPTIONS]

By default the benchmark is GPU-free: no GPU context is created and no renders
run. Pass --gpu when the GPU is free to add Workbench, EEVEE and optional Cycles
measurements.

OPTIONS:
    --json             machine-readable report (one JSON object) and nothing else
    --md               Markdown table instead of the ASCII table
    --gpu              enable GPU init and render benchmarks (default: off)
    --no-gpu           explicit GPU-free mode (the default)
    --toy-only         skip the external scene
    --scene-only       skip the synthetic toy scene
    --heavy            with --gpu, add the 16-frame 1080p 12spp sequence
    --cycles           with --gpu, also measure each available Cycles GPU backend at 320x180
    --repeat N         timing repetitions for medians (1..100, default 5)
    --scene PATH       any .blend to measure (default: $BA_BENCH_SCENE; skipped when unset)
    --out-dir DIR      keep renders here (default: a temp dir removed afterwards)
    --keep             do not remove the default output directory
    --no-probe         skip the child-process init probes
    --strict           exit 2 if any measured metric misses its target
    -h, --help         show this help

Targets come from REWRITE.md section 3. Renders are tiny (320x180, 4 samples)
except with --heavy. GPU metrics are skipped, not failed, in GPU-free mode.

"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn defaults_are_sane() {
        let args = parse(&[]).unwrap();
        assert_eq!(args, Args::default());
        assert_eq!(args.repeat, 5);
        assert!(!args.json && !args.heavy);
        assert!(!args.gpu, "GPU benchmarks are opt-in");
    }

    #[test]
    fn gpu_is_opt_in_and_can_be_disabled_again() {
        assert!(parse(&argv(&["--gpu"])).unwrap().gpu);
        assert!(!parse(&argv(&["--gpu", "--no-gpu"])).unwrap().gpu);
        assert!(!parse(&argv(&["--no-gpu"])).unwrap().gpu);
    }

    #[test]
    fn flags_and_values_parse() {
        let args = parse(&argv(&[
            "--json",
            "--heavy",
            "--cycles",
            "--repeat",
            "9",
            "--scene",
            "/tmp/scene.blend",
            "--out-dir=/tmp/out",
            "--keep",
        ]))
        .unwrap();
        assert!(args.json && args.heavy && args.cycles && args.keep);
        assert_eq!(args.repeat, 9);
        assert_eq!(
            args.scene.as_deref(),
            Some(std::path::Path::new("/tmp/scene.blend"))
        );
        assert_eq!(
            args.out_dir.as_deref(),
            Some(std::path::Path::new("/tmp/out"))
        );
    }

    #[test]
    fn equals_forms_work() {
        let args = parse(&argv(&["--repeat=2", "--scene=/x.blend", "--out-dir=/y"])).unwrap();
        assert_eq!(args.repeat, 2);
        assert_eq!(
            args.scene.as_deref(),
            Some(std::path::Path::new("/x.blend"))
        );
        assert_eq!(args.out_dir.as_deref(), Some(std::path::Path::new("/y")));
    }

    #[test]
    fn internal_probe_parses() {
        assert_eq!(
            parse(&argv(&["--init-probe", "gpu"])).unwrap().init_probe,
            Some(true)
        );
        assert_eq!(
            parse(&argv(&["--init-probe", "nogpu"])).unwrap().init_probe,
            Some(false)
        );
        assert!(parse(&argv(&["--init-probe", "maybe"])).is_err());
        assert!(parse(&argv(&["--init-probe"])).is_err());
    }

    #[test]
    fn invalid_input_is_rejected() {
        assert!(parse(&argv(&["--nope"])).is_err());
        assert!(parse(&argv(&["extra"])).is_err());
        assert!(parse(&argv(&["--repeat", "0"])).is_err());
        assert!(parse(&argv(&["--repeat", "101"])).is_err());
        assert!(parse(&argv(&["--repeat", "x"])).is_err());
        assert!(parse(&argv(&["--toy-only", "--scene-only"])).is_err());
        assert_eq!(
            parse(&argv(&["--clay", "/old.blend"]))
                .unwrap()
                .scene
                .as_deref(),
            Some(std::path::Path::new("/old.blend")),
            "deprecated alias"
        );
        assert!(parse(&argv(&["--json", "--md"])).is_err());
        assert!(parse(&argv(&["--scene"])).is_err());
    }
}
