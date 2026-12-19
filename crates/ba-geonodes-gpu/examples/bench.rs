//! Warm-host benchmarks for resident geometry evaluation and skinning.
//! Usage: `cargo run --release -p ba-geonodes-gpu --example bench -- [options] [cases...]`
use ba_geonodes_gpu::{
    Armature, Direction, Displace, DistributePoints, Engine, Mat4, Mesh, MeshPrimitive, Mirror,
    Result, Subsurf, Texture, Topology, Vec2, Vec3, anyhow, bail, ensure, instance_on_points,
    realize,
};
use std::{env, time::Instant};

const DEFAULT_ITERS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Subsurf2,
    Subsurf3,
    Chain,
    Scatter,
    Lbs,
    Dqs,
}

const ALL_CASES: [Case; 6] = [
    Case::Subsurf2,
    Case::Subsurf3,
    Case::Chain,
    Case::Scatter,
    Case::Lbs,
    Case::Dqs,
];

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Subsurf2 => "subsurf2",
            Self::Subsurf3 => "subsurf3",
            Self::Chain => "chain",
            Self::Scatter => "scatter",
            Self::Lbs => "lbs",
            Self::Dqs => "dqs",
        }
    }

    fn run(self, e: &Engine, iters: usize) -> Result<()> {
        match self {
            Self::Subsurf2 => bench_subsurf(e, self, 2, iters),
            Self::Subsurf3 => bench_subsurf(e, self, 3, iters),
            Self::Chain => bench_chain(e, iters),
            Self::Scatter => bench_scatter(e, iters),
            Self::Lbs => bench_armature(e, false, iters),
            Self::Dqs => bench_armature(e, true, iters),
        }
    }
}

fn measure<F>(e: &Engine, case: Case, iters: usize, run: F) -> Result<()>
where
    F: Fn() -> Result<()>,
{
    run()?;
    e.wait()?;
    let start = Instant::now();
    for _ in 0..iters {
        run()?;
    }
    e.wait()?;
    let avg_ms = start.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let device = if e.is_gpu() { "gpu" } else { "cpu" };
    let peak = peak_rss_mib().map_or_else(|| "n/a".to_owned(), |mib| format!("{mib:.1}"));
    println!(
        "device={device} case={} iters={iters} avg_ms={avg_ms:.3} peak_rss_mib={peak}",
        case.name()
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

#[cfg(not(target_os = "linux"))]
fn peak_rss_mib() -> Option<f64> {
    None
}

fn grid(e: &Engine, n: u32) -> Result<Mesh> {
    MeshPrimitive::Grid {
        vertices: [n, n],
        size: Vec2::splat(2.),
    }
    .build(e)
}

fn bench_subsurf(e: &Engine, case: Case, levels: u32, iters: usize) -> Result<()> {
    let base = grid(e, 101)?;
    let subsurf = Subsurf {
        levels,
        simple: false,
    };
    measure(e, case, iters, || {
        let out = subsurf.apply(e, &base)?;
        let _ = out.vertex_count();
        Ok(())
    })
}

fn bench_chain(e: &Engine, iters: usize) -> Result<()> {
    let base = grid(e, 101)?;
    let subsurf = Subsurf {
        levels: 3,
        simple: false,
    };
    let displace = Displace {
        texture: Texture::Noise {
            scale: 2.,
            detail: 2,
            roughness: 0.5,
        },
        direction: Direction::Z,
        strength: 0.5,
        midlevel: 0.5,
    };
    let mirror = Mirror {
        axes: [true, false, false],
        bisect: false,
        merge: None,
    };
    measure(e, Case::Chain, iters, || {
        let subdivided = subsurf.apply(e, &base)?;
        let displaced = displace.apply(e, &subdivided)?;
        let mirrored = mirror.apply(e, &displaced)?;
        let _ = mirrored.vertex_count();
        Ok(())
    })
}

fn bench_scatter(e: &Engine, iters: usize) -> Result<()> {
    let plane = grid(e, 32)?;
    let displaced = Displace {
        texture: Texture::Noise {
            scale: 2.,
            detail: 2,
            roughness: 0.5,
        },
        direction: Direction::Z,
        strength: 0.5,
        midlevel: 0.5,
    }
    .apply(e, &plane)?;
    let cube = MeshPrimitive::Cube {
        size: Vec3::splat(0.1),
    }
    .build(e)?;
    let distribute = DistributePoints {
        count: 100_000,
        seed: 0,
        min_distance: 0.,
    };
    measure(e, Case::Scatter, iters, || {
        let points = distribute.apply(e, &displaced)?;
        let instances = instance_on_points(e, &points, &cube, Mat4::IDENTITY)?;
        let realized = realize(e, &instances)?;
        let _ = realized.vertex_count();
        Ok(())
    })
}

fn bench_armature(e: &Engine, dual_quaternion: bool, iters: usize) -> Result<()> {
    let (base, skin) = rig(e, dual_quaternion)?;
    let case = if dual_quaternion {
        Case::Dqs
    } else {
        Case::Lbs
    };
    measure(e, case, iters, || {
        let skinned = skin.apply(e, &base)?;
        let _ = skinned.vertex_count();
        Ok(())
    })
}

fn rig(e: &Engine, dual_quaternion: bool) -> Result<(Mesh, Armature)> {
    const N: usize = 500;
    const M: usize = 400;
    let mut p = Vec::with_capacity(N * M);
    let mut weights: Vec<Vec<(u32, f32)>> = Vec::with_capacity(N * M);
    let mut topology = Topology::default();
    for k in 0..M {
        let v = std::f64::consts::TAU * k as f64 / M as f64;
        for j in 0..N {
            let u = std::f64::consts::TAU * j as f64 / N as f64;
            let radius = 1. + 0.25 * v.cos();
            p.push(Vec3::new(
                (radius * u.cos()) as f32,
                (radius * u.sin()) as f32,
                (0.25 * v.sin()) as f32,
            ));
            let w = 0.5 + 0.5 * u.cos();
            weights.push(vec![(0, w as f32), (1, (1. - w) as f32)]);
            let index = |row: usize, col: usize| ((row % M) * N + col % N) as u32;
            topology.push(&[
                index(k, j),
                index(k, j + 1),
                index(k + 1, j + 1),
                index(k + 1, j),
            ]);
        }
    }
    let base = Mesh::new(e, &p, topology, &[])?;
    let skin = Armature {
        bones: vec![Mat4::from_rotation_y(-0.35), Mat4::from_rotation_y(0.35)],
        weights,
        dual_quaternion,
    };
    Ok((base, skin))
}

struct Options {
    iters: usize,
    device: String,
    cases: Vec<Case>,
}

fn main() -> Result<()> {
    let Some(options) = parse_args()? else {
        return Ok(());
    };
    let both = options.device == "both";
    let modes: Vec<&str> = if both {
        vec!["gpu", "cpu"]
    } else {
        vec![options.device.as_str()]
    };
    let mut ran = false;
    for mode in modes {
        match mode {
            "gpu" => match Engine::gpu() {
                Ok(e) => {
                    run_engine(&e, &options)?;
                    ran = true;
                }
                Err(err) if both => eprintln!("GPU unavailable ({err:#}); running CPU only"),
                Err(err) => bail!("GPU unavailable: {err:#}"),
            },
            "cpu" => {
                run_engine(&Engine::cpu(), &options)?;
                ran = true;
            }
            "auto" => {
                let e = Engine::auto();
                run_engine(&e, &options)?;
                ran = true;
            }
            _ => bail!("unknown device {mode}"),
        }
    }
    ensure!(ran, "no backend was run");
    Ok(())
}

fn run_engine(e: &Engine, options: &Options) -> Result<()> {
    let backend = if e.is_gpu() { "gpu" } else { "cpu" };
    println!("adapter=\"{}\" backend={backend}", e.adapter_name());
    for &case in &options.cases {
        case.run(e, options.iters)?;
    }
    Ok(())
}

fn parse_args() -> Result<Option<Options>> {
    let mut iters = DEFAULT_ITERS;
    let mut device = String::from("both");
    let mut requested = Vec::new();
    let mut show_list = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if let Some(value) = arg.strip_prefix("--iters=") {
            iters = parse_iters(value)?;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--iterations=") {
            iters = parse_iters(value)?;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--device=") {
            device = parse_device(value)?;
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--list" => show_list = true,
            "--iters" | "--iterations" | "-n" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow!("{arg} requires a value"))?;
                iters = parse_iters(&value)?;
            }
            "--device" | "-d" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow!("{arg} requires a value"))?;
                device = parse_device(&value)?;
            }
            _ if arg.starts_with('-') => bail!("unknown option {arg}"),
            _ => requested.push(arg.clone()),
        }
    }
    if show_list {
        for case in ALL_CASES {
            println!("{}", case.name());
        }
        return Ok(None);
    }
    let cases = select_cases(&requested)?;
    Ok(Some(Options {
        iters,
        device,
        cases,
    }))
}

fn parse_iters(value: &str) -> Result<usize> {
    let iters: usize = value
        .parse()
        .map_err(|_| anyhow!("invalid iteration count: {value}"))?;
    ensure!(iters > 0, "iterations must be at least 1");
    Ok(iters)
}

fn parse_device(value: &str) -> Result<String> {
    match value {
        "gpu" | "cpu" | "both" | "auto" => Ok(value.to_owned()),
        _ => bail!("unknown device {value}; expected gpu, cpu, both or auto"),
    }
}

fn select_cases(requested: &[String]) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    if requested.is_empty() {
        for case in ALL_CASES {
            push_case(&mut cases, case);
        }
    }
    for token in requested {
        for name in token.split(',').map(str::trim) {
            match name {
                "all" => {
                    for case in ALL_CASES {
                        push_case(&mut cases, case);
                    }
                }
                "subsurf" => {
                    push_case(&mut cases, Case::Subsurf2);
                    push_case(&mut cases, Case::Subsurf3);
                }
                "subsurf2" | "subsurf-l2" | "subsurf_l2" => push_case(&mut cases, Case::Subsurf2),
                "subsurf3" | "subsurf-l3" | "subsurf_l3" => push_case(&mut cases, Case::Subsurf3),
                "chain" | "heavy" => push_case(&mut cases, Case::Chain),
                "scatter" | "scatter100" => push_case(&mut cases, Case::Scatter),
                "rig" | "armature" => {
                    push_case(&mut cases, Case::Lbs);
                    push_case(&mut cases, Case::Dqs);
                }
                "lbs" | "lbs200" => push_case(&mut cases, Case::Lbs),
                "dqs" | "dqs200" => push_case(&mut cases, Case::Dqs),
                "" => bail!("empty case name"),
                other => bail!(
                    "unknown case {other}; valid: subsurf2, subsurf3, chain, scatter, lbs, dqs (aliases: subsurf, rig, heavy, all)"
                ),
            }
        }
    }
    ensure!(!cases.is_empty(), "no benchmark cases selected");
    Ok(cases)
}

fn push_case(cases: &mut Vec<Case>, case: Case) {
    if !cases.contains(&case) {
        cases.push(case);
    }
}

fn print_usage() {
    println!(
        "Usage: bench [options] [cases...]

Options:
  -n, --iters N       Timed iterations per case after one warmup (default {DEFAULT_ITERS})
  -d, --device NAME   gpu, cpu, both (default) or auto
      --list          List benchmark cases
  -h, --help          Show this help

Cases: subsurf2, subsurf3, chain, scatter, lbs, dqs
Aliases: subsurf (levels 2 and 3), heavy (chain), rig (lbs and dqs), all"
    );
}
