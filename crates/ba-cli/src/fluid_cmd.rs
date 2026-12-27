//! Standalone GPU fluid CLI: "ba fluid presets|solve|bench".
//!
//! Every verb is local: it drives "ba_fluid_gpu" in this process, so no daemon
//! and no Python are involved.
//!   * "presets" formats the crate's preset table and never touches "wgpu".
//!   * "solve" runs a "FluidSession" scene or bakes a precipitation cache,
//!     then prints a JSON summary.
//!   * "bench" runs the canonical benchmark scene and prints its "BenchReport".
//!
//! Only "solve" and "bench" initialize the GPU; parsing, help and "presets" stay GPU-free.

use crate::output;
use ba_cli::args::Globals;
use ba_cli::error::CliError;
use ba_fluid_gpu::bench_scene;
use ba_fluid_gpu::config::{GasConfig, GasPreset, LiquidPreset};
use ba_fluid_gpu::precipitation::{RAIN_MANIFEST, RainConfig, RainSequence};
use ba_fluid_gpu::sequence::{Layer, MANIFEST, Output, Sequence, Sidecar};
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::{DomainConfig, FluidError, LiquidRecipe, MAX_GRID_RES, MIN_GRID_RES};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "Usage: ba fluid <presets|solve|bench> [OPTIONS] (see `ba fluid --help`).";

/// Frames "ba fluid solve" simulates when --frames is absent.
const DEFAULT_SOLVE_FRAMES: u32 = 24;
/// Frames "ba fluid bench" simulates when --frames is absent (the Mantaflow baseline).
const DEFAULT_BENCH_FRAMES: u32 = 100;
/// Cubic grid edge "solve"/"bench" use when --res is absent.
const DEFAULT_RESOLUTION: [u32; 3] = [128, 128, 128];
/// Liquid particle budget the canonical scenes use when --particles is absent.
const DEFAULT_PARTICLES: u32 = ba_fluid_gpu::DEFAULT_PARTICLES;

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    let Some((sub, rest)) = args.split_first() else {
        let error = CliError::parse("ba fluid needs a subcommand: presets, solve, or bench")
            .with_hint(USAGE);
        output::print_error(&error, globals.pretty);
        return error.exit;
    };

    let result = match sub.as_str() {
        "presets" => run_presets(rest),
        "solve" => run_solve(globals, rest),
        "bench" => run_bench(globals, rest),
        other => {
            Err(CliError::parse(format!("unknown fluid subcommand '{other}'")).with_hint(USAGE))
        }
    };

    match result {
        Ok(value) => {
            output::print_json(&value, globals.pretty);
            0
        }
        Err(error) => {
            output::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

/// "ba fluid presets": the crate's preset table, with zero GPU initialization.
fn run_presets(rest: &[String]) -> Result<serde_json::Value, CliError> {
    if let Some(arg) = rest.iter().find(|arg| arg.as_str() != "--json") {
        return Err(CliError::parse(format!(
            "unexpected argument '{arg}' for 'ba fluid presets'"
        ))
        .with_hint("Usage: ba fluid presets (it always prints JSON)"));
    }
    Ok(ba_fluid_gpu::list_presets_json())
}

// ---------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scene {
    Scenario(bench_scene::ScenarioPreset),
    Blood,
    Adhesion,
}

impl Scene {
    fn parse(value: &str) -> Result<Self, CliError> {
        if let Some(preset) = bench_scene::ScenarioPreset::parse(value) {
            return Ok(Self::Scenario(preset));
        }
        match value {
            "blood" => Ok(Self::Blood),
            "adhesion" => Ok(Self::Adhesion),
            other => Err(CliError::parse(format!(
                "unknown fluid scene '{other}': expected rain, wall_splat_rivulets, lake_splash, swamp_plunge, blood_spray, fireball, smoke_plume (or legacy blood, adhesion)"
            ))
            .with_hint("Example: ba fluid solve --scene wall_splat_rivulets")),
        }
    }

    fn is_gas(self) -> bool {
        matches!(self, Self::Scenario(s) if s.is_gas())
    }

    fn label(self) -> &'static str {
        match self {
            Self::Scenario(s) => s.name(),
            Self::Blood => "blood",
            Self::Adhesion => "adhesion",
        }
    }
}

/// One fully configured scene, ready to be handed to a lazy "FluidSession".
struct ScenePlan {
    domain: DomainConfig,
    liquid: Vec<ba_fluid_gpu::emitter::LiquidEmitter>,
    gas: Vec<ba_fluid_gpu::emitter::GasEmitter>,
    colliders: Vec<ba_fluid_gpu::collider::Collider>,
    thin_film: Option<ba_fluid_gpu::thin_film::ThinFilmConfig>,
    shallow_water: Option<ba_fluid_gpu::shallow_water::ShallowWaterConfig>,
    preset: serde_json::Value,
}

impl ScenePlan {
    fn build(
        scene: Scene,
        resolution: Option<[u32; 3]>,
        particles: Option<u32>,
        preset: Option<&str>,
    ) -> Result<Self, CliError> {
        let mut plan = match scene {
            Scene::Scenario(s) => {
                let res = resolution.unwrap_or(DEFAULT_RESOLUTION);
                let parts = particles.unwrap_or(DEFAULT_PARTICLES);
                let b = bench_scene::build_scenario(s, res, parts);
                Self {
                    domain: b.domain,
                    liquid: b.liquid_emitters,
                    gas: b.gas_emitters,
                    colliders: b.colliders,
                    thin_film: b.thin_film,
                    shallow_water: b.shallow_water,
                    preset: serde_json::Value::Null,
                }
            }
            Scene::Blood => {
                let resolution = resolution.unwrap_or(DEFAULT_RESOLUTION);
                let particles = particles.unwrap_or(DEFAULT_PARTICLES);
                let (domain, liquid, colliders) =
                    bench_scene::blood_wall_splat_and_crown_splash(resolution, particles);
                Self {
                    domain,
                    liquid,
                    gas: Vec::new(),
                    colliders,
                    thin_film: None,
                    shallow_water: None,
                    preset: serde_json::Value::Null,
                }
            }
            Scene::Adhesion => {
                let (domain, liquid, colliders) = bench_scene::vertical_wall_adhesion_probe(true);
                Self {
                    domain,
                    liquid,
                    gas: Vec::new(),
                    colliders,
                    thin_film: None,
                    shallow_water: None,
                    preset: serde_json::Value::Null,
                }
            }
        };

        if let Some(res) = resolution {
            plan.domain.resolution = res;
        }
        if !scene.is_gas() {
            if let Some(parts) = particles {
                plan.domain.liquid.max_particles = parts;
            }
            if let Some(name) = preset {
                let p = parse_liquid_preset(name)?;
                let mut recipe = LiquidRecipe::from_preset(p);
                recipe.physics.max_particles = plan.domain.liquid.max_particles;
                recipe.apply(&mut plan.domain);
            }
            plan.preset = serde_json::json!(plan.domain.liquid.preset);
        } else {
            if let Some(name) = preset {
                plan.domain.gas = GasConfig::from_preset(parse_gas_preset(name)?);
            }
            plan.preset = serde_json::json!(plan.domain.gas.preset);
        }

        plan.domain.validate().map_err(fluid_to_cli)?;
        Ok(plan)
    }
}

/// One liquid preset name (snake_case, as "ba fluid presets" reports it).
fn parse_liquid_preset(name: &str) -> Result<LiquidPreset, CliError> {
    LiquidPreset::parse(name).ok_or_else(||CliError::parse(format!("unknown liquid preset '{name}' for a liquid scene"))
        .with_hint("Use water, blood (arterial_blood), thick_blood, slime, goo (ooze), honey, oil, milk, mercury or custom (ba fluid presets)."))
}

/// One gas preset name (snake_case, as "ba fluid presets" reports it).
fn parse_gas_preset(name: &str) -> Result<GasPreset, CliError> {
    Ok(match name {
        "smoke" => GasPreset::Smoke,
        "fire" => GasPreset::Fire,
        "explosion" => GasPreset::Explosion,
        "steam" => GasPreset::Steam,
        "custom" => GasPreset::Custom,
        other => {
            return Err(CliError::parse(format!(
                "unknown gas preset '{other}' for the fireball scene"
            ))
            .with_hint("Gas presets: smoke, fire, explosion, steam, custom (ba fluid presets)."));
        }
    })
}

// ---------------------------------------------------------------------------
// Flags
// ---------------------------------------------------------------------------

/// The value of "--flag VALUE" or "--flag=VALUE"; advances "i" past both.
fn take_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, CliError> {
    let token = &args[*i];
    if let Some((_, value)) = token.split_once('=') {
        *i += 1;
        return Ok(value.to_string());
    }
    let value = args
        .get(*i + 1)
        .filter(|value| !value.starts_with("--"))
        .ok_or_else(|| CliError::parse(format!("{flag} expects a value")).with_hint(USAGE))?;
    *i += 2;
    Ok(value.clone())
}

fn parse_count(value: &str, flag: &str) -> Result<u32, CliError> {
    let parsed: u32 = value.parse().map_err(|_| {
        CliError::parse(format!("{flag} expects a positive integer, got '{value}'"))
            .with_hint(USAGE)
    })?;
    if parsed == 0 {
        return Err(
            CliError::parse(format!("{flag} expects a positive integer, got 0")).with_hint(USAGE),
        );
    }
    Ok(parsed)
}

/// "[N]" as a cubic grid edge, or "[NX,NY,NZ]" joined by "x", "," or spaces.
fn parse_resolution(value: &str) -> Result<[u32; 3], CliError> {
    let parts: Vec<&str> = value
        .split(['x', ',', ' '])
        .filter(|part| !part.is_empty())
        .collect();
    let dimensions = match parts.as_slice() {
        [edge] => {
            let edge = parse_dimension(edge, value)?;
            [edge, edge, edge]
        }
        [x, y, z] => [
            parse_dimension(x, value)?,
            parse_dimension(y, value)?,
            parse_dimension(z, value)?,
        ],
        _ => {
            return Err(
                CliError::parse(format!("--res expects N or NxNxN, got '{value}'"))
                    .with_hint("Example: --res 128 or --res 128x64x128"),
            );
        }
    };
    Ok(dimensions)
}

fn parse_dimension(value: &str, whole: &str) -> Result<u32, CliError> {
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| (MIN_GRID_RES..=MAX_GRID_RES).contains(&n))
        .ok_or_else(|| {
            CliError::parse(format!(
                "--res '{whole}': each axis must be in {MIN_GRID_RES}..={MAX_GRID_RES}"
            ))
            .with_hint("Example: --res 128")
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Bfluid,
    Ply,
    Obj,
    Vdb,
}

impl OutputFormat {
    fn parse(value: &str) -> Result<Self, CliError> {
        Ok(match value {
            "bfluid" => Self::Bfluid,
            "ply" => Self::Ply,
            "obj" => Self::Obj,
            "vdb" => Self::Vdb,
            other => {
                return Err(CliError::parse(format!(
                    "unknown --format '{other}': expected bfluid, ply, obj or vdb"
                ))
                .with_hint(USAGE));
            }
        })
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Bfluid => "bfluid",
            Self::Ply => "ply",
            Self::Obj => "obj",
            Self::Vdb => "vdb",
        }
    }
}

fn absolute(path: &str) -> PathBuf {
    let path = ba_protocol::platform::expand_home(path);
    if path.is_absolute() {
        path
    } else {
        std::path::absolute(&path).unwrap_or(path)
    }
}

fn resolve_out_dir(value: &str) -> Result<PathBuf, CliError> {
    let value = value.trim();
    if value.is_empty() {
        return Err(CliError::parse("--out-dir expects a directory").with_hint(USAGE));
    }
    Ok(absolute(value))
}

// ---------------------------------------------------------------------------
// "ba fluid solve"
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum SolveScene {
    Session(Scene),
    Rain,
}

struct SolveOptions {
    scene: SolveScene,
    preset: Option<String>,
    rain: Option<serde_json::Map<String, serde_json::Value>>,
    resolution: Option<[u32; 3]>,
    frames: u32,
    particles: Option<u32>,
    out_dir: Option<PathBuf>,
    format: OutputFormat,
    frame_start: u32,
    output: Output,
    thin_film: bool,
    shallow_water: bool,
    surface_scale: Option<u32>,
    recipe: Option<serde_json::Value>,
    allow_coarse: bool,
    auto_receivers: bool,
}

impl SolveOptions {
    fn parse(args: &[String]) -> Result<Self, CliError> {
        let mut options = Self {
            scene: SolveScene::Session(Scene::Blood),
            preset: None,
            rain: None,
            resolution: None,
            frames: DEFAULT_SOLVE_FRAMES,
            particles: None,
            out_dir: None,
            format: OutputFormat::Bfluid,
            frame_start: 1,
            output: Output::default(),
            thin_film: false,
            shallow_water: false,
            surface_scale: None,
            recipe: None,
            allow_coarse: false,
            auto_receivers: true,
        };
        let mut format: Option<OutputFormat> = None;
        // --scene can come last. Keep explicit flags, including values equal to
        // session defaults, so a rain bake never silently ignores one.
        let mut flags = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let token = args[i].as_str();
            let flag = token.split_once('=').map_or(token, |(name, _)| name);
            if flag == "--scene" && flags.contains(&flag) {
                return Err(CliError::parse("supply --scene only once"));
            }
            flags.push(flag);
            if token == "--scene" || token.starts_with("--scene=") {
                let name = take_flag_value(args, &mut i, "--scene")?;
                options.scene = match name.as_str() {
                    "rain" => SolveScene::Rain,
                    _ => SolveScene::Session(Scene::parse(&name)?),
                };
            } else if token == "--preset" || token.starts_with("--preset=") {
                options.preset = Some(take_flag_value(args, &mut i, "--preset")?);
            } else if token == "--rain" || token.starts_with("--rain=") {
                let raw = take_flag_value(args, &mut i, "--rain")?;
                options.rain =
                    Some(serde_json::from_str(&raw).map_err(|e| {
                        CliError::parse(format!("--rain expects a JSON object: {e}"))
                    })?);
            } else if token == "--res" || token.starts_with("--res=") {
                options.resolution =
                    Some(parse_resolution(&take_flag_value(args, &mut i, "--res")?)?);
            } else if token == "--frames" || token.starts_with("--frames=") {
                options.frames =
                    parse_count(&take_flag_value(args, &mut i, "--frames")?, "--frames")?;
            } else if token == "--layers" || token.starts_with("--layers=") {
                let raw = take_flag_value(args, &mut i, "--layers")?;
                let layers = raw.split(',').map(str::trim).collect::<Vec<_>>();
                options.output.layers = Some(
                    serde_json::from_value(serde_json::json!(layers))
                        .map_err(|e| CliError::parse(format!("--layers: {e}")))?,
                );
            } else if token == "--stride" || token.starts_with("--stride=") {
                options.output.stride =
                    parse_count(&take_flag_value(args, &mut i, "--stride")?, "--stride")?;
            } else if token == "--preroll" || token.starts_with("--preroll=") {
                options.output.preroll = take_flag_value(args, &mut i, "--preroll")?
                    .parse()
                    .map_err(|_| CliError::parse("--preroll expects a nonnegative integer"))?;
            } else if token == "--frame-start" || token.starts_with("--frame-start=") {
                options.frame_start = take_flag_value(args, &mut i, "--frame-start")?
                    .parse()
                    .map_err(|_| CliError::parse("--frame-start expects a nonnegative integer"))?;
            } else if token == "--receivers" || token.starts_with("--receivers=") {
                options.auto_receivers =
                    match take_flag_value(args, &mut i, "--receivers")?.as_str() {
                        "auto" => true,
                        "none" => false,
                        _ => return Err(CliError::parse("--receivers expects auto or none")),
                    };
            } else if token == "--allow-coarse" {
                options.allow_coarse = true;
                i += 1;
            } else if token == "--surface-scale" || token.starts_with("--surface-scale=") {
                let scale = parse_count(
                    &take_flag_value(args, &mut i, "--surface-scale")?,
                    "--surface-scale",
                )?;
                options.surface_scale = Some(scale);
                if scale > 2 {
                    return Err(CliError::parse("--surface-scale expects 1 or 2"));
                }
            } else if token == "--recipe" || token.starts_with("--recipe=") {
                let raw = take_flag_value(args, &mut i, "--recipe")?;
                options.recipe =
                    Some(serde_json::from_str(&raw).map_err(|e| {
                        CliError::parse(format!("--recipe expects liquid JSON: {e}"))
                    })?);
            } else if token == "--thin-film" {
                options.thin_film = true;
                i += 1;
            } else if token == "--shallow-water" {
                options.shallow_water = true;
                i += 1;
            } else if token == "--particles" || token.starts_with("--particles=") {
                options.particles = Some(parse_count(
                    &take_flag_value(args, &mut i, "--particles")?,
                    "--particles",
                )?);
            } else if token == "--out-dir" || token.starts_with("--out-dir=") {
                options.out_dir = Some(resolve_out_dir(&take_flag_value(
                    args,
                    &mut i,
                    "--out-dir",
                )?)?);
            } else if token == "--format" || token.starts_with("--format=") {
                format = Some(OutputFormat::parse(&take_flag_value(
                    args, &mut i, "--format",
                )?)?);
            } else if token == "--no-mesh" {
                options.output.no_mesh = true;
                i += 1;
            } else if token == "--json" || token == "--pretty" {
                i += 1;
            } else if token.starts_with('-') {
                return Err(CliError::parse(format!(
                    "unknown flag '{token}' for 'ba fluid solve'"
                ))
                .with_hint(USAGE));
            } else {
                return Err(CliError::parse(format!(
                    "unexpected argument '{token}' for 'ba fluid solve'"
                ))
                .with_hint(USAGE));
            }
        }

        let SolveScene::Session(scene) = options.scene else {
            for (index, &flag) in flags.iter().enumerate() {
                match flag {
                    "--json" | "--pretty" => continue,
                    "--scene" | "--preset" | "--rain" | "--particles" | "--frames"
                    | "--frame-start" | "--out-dir" => {}
                    _ => return Err(CliError::parse(format!(
                        "{flag} is not supported with --scene rain"
                    ))
                    .with_hint(
                        "Use --rain JSON for rain settings, including shallow_water and thin_film.",
                    )),
                }
                if flags[..index].contains(&flag) {
                    return Err(CliError::parse(format!("supply {flag} only once")));
                }
            }
            return Ok(options);
        };
        if options.rain.is_some() {
            return Err(CliError::parse("--rain requires --scene rain"));
        }

        // The default format follows the scene: gas volumes are .vdb, liquid surfaces
        // are .bfluid. An explicit format must match the scene, and a skipped mesh
        // cannot be written as a surface format.
        options.format = match (scene.is_gas(), format) {
            (true, None | Some(OutputFormat::Vdb)) => OutputFormat::Vdb,
            (true, Some(other)) => {
                return Err(CliError::parse(format!(
                    "--format {} is not a gas format: the fireball scene exports .vdb only",
                    other.extension()
                ))
                .with_hint(
                    "Pipe the fireball scene through --format vdb, or pick --scene blood.",
                ));
            }
            (false, None) => OutputFormat::Bfluid,
            (false, Some(OutputFormat::Vdb)) => {
                return Err(CliError::parse(
                    "--format vdb needs a gas scene: blood and adhesion are liquid scenes",
                )
                .with_hint("Use --format bfluid, ply or obj, or --scene fireball for .vdb."));
            }
            (false, Some(other)) => other,
        };
        options.output.sidecar = match options.format {
            OutputFormat::Ply => Some(Sidecar::Ply),
            OutputFormat::Obj => Some(Sidecar::Obj),
            _ => None,
        };
        if options.output.no_mesh && options.output.sidecar.is_some() {
            return Err(CliError::parse(format!(
                "--no-mesh cannot write .{}: it is the surface mesh itself",
                options.format.extension()
            ))
            .with_hint("Drop --no-mesh or use --format bfluid."));
        }
        if (options.thin_film || options.shallow_water) && scene.is_gas() {
            return Err(CliError::parse(
                "--thin-film and --shallow-water require a liquid scene",
            ));
        }
        Ok(options)
    }
}

fn run_rain(
    globals: &Globals,
    options: SolveOptions,
    end: u32,
) -> Result<serde_json::Value, CliError> {
    if options.frame_start == 0 {
        return Err(CliError::parse("--frame-start must be at least 1 for rain"));
    }
    let mut fields = options.rain.unwrap_or_default();
    if let Some(name) = options.preset
        && fields.insert("preset".into(), name.into()).is_some()
    {
        return Err(CliError::parse(
            "supply the preset once with --preset or in --rain",
        ));
    }
    if let Some(drops) = options.particles
        && fields.insert("drops".into(), drops.into()).is_some()
    {
        return Err(CliError::parse(
            "supply drops once with --particles or in --rain",
        ));
    }
    let config = RainConfig::resolve(&serde_json::Value::Object(fields)).map_err(fluid_to_cli)?;
    let dir = options.out_dir.ok_or_else(|| {
        CliError::parse("--scene rain requires --out-dir")
            .with_hint("Choose a new or empty directory for the rain cache.")
    })?;
    let admission = crate::gpu_cmd::acquire(globals, "fluid.solve")?;
    let started = Instant::now();
    let sequence = RainSequence::bake(&config, options.frame_start, end, &dir, || false)
        .map_err(fluid_to_cli)?;
    let total_s = started.elapsed().as_secs_f64();
    Ok(serde_json::json!({
        "ok": true,
        "command": "fluid.solve",
        "scene": "rain",
        "preset": config.preset,
        "particles": config.drops,
        "frames": options.frames,
        "gpu_wait_ms": crate::gpu_cmd::wait_ms(&admission),
        "total_s": total_s,
        "avg_frame_ms": total_s * 1000.0 / f64::from(options.frames),
        "export": {
            "format": "rain",
            "out_dir": dir,
            "manifest": dir.join(RAIN_MANIFEST),
            "frame_start": sequence.first,
            "frame_end": sequence.last,
            "layers": sequence.summary(),
        },
    }))
}

fn run_solve(globals: &Globals, args: &[String]) -> Result<serde_json::Value, CliError> {
    let options = SolveOptions::parse(args)?;
    let end = options
        .frame_start
        .checked_add(options.frames - 1)
        .ok_or_else(|| CliError::parse("fluid frame range exceeds u32"))?;
    let SolveScene::Session(scene) = options.scene else {
        return run_rain(globals, options, end);
    };
    let gas = scene.is_gas();
    let mut plan = ScenePlan::build(
        scene,
        options.resolution,
        options.particles,
        options.preset.as_deref(),
    )?;
    let resolution = plan.domain.resolution;
    if let Some(fields) = options.recipe {
        if gas {
            return Err(CliError::parse("--recipe requires a liquid scene"));
        }
        if options.preset.is_some()
            && (fields.get("preset").is_some() || fields.pointer("/physics/preset").is_some())
        {
            return Err(CliError::parse(
                "supply the preset once with --preset or in --recipe",
            ));
        }
        let base = options
            .preset
            .as_ref()
            .map(|_| LiquidRecipe::from_domain(&plan.domain));
        LiquidRecipe::resolve(base, fields)
            .map_err(fluid_to_cli)?
            .apply(&mut plan.domain);
        plan.preset = serde_json::json!(plan.domain.liquid.preset);
        if let Some(n) = options.particles {
            plan.domain.liquid.max_particles = n;
        }
    }
    if let Some(scale) = options.surface_scale {
        plan.domain.meshing.surface_scale = scale;
    }
    let requested_scale = plan.domain.meshing.surface_scale;
    plan.domain.validate().map_err(fluid_to_cli)?;
    let voxel_mm = 1000.0 * plan.domain.voxel_size();
    let warning = plan.domain.resolution_warning();
    if let Some(issue) = &warning {
        if !options.allow_coarse {
            return Err(
                CliError::parse(format!("{}: {}", issue.code, issue.message))
                    .with_hint(issue.fix_hint.clone()),
            );
        }
        eprintln!("{}: {}. {}", issue.code, issue.message, issue.fix_hint);
    }
    let preset = plan.preset.clone();
    if options.thin_film {
        plan.thin_film.get_or_insert_default();
    }
    if options.shallow_water {
        plan.shallow_water.get_or_insert_default();
    }

    // The session is lazy: this acquires no GPU until the first stepped frame.
    let mut session = FluidSession::new();
    session.init_domain(plan.domain).map_err(fluid_to_cli)?;
    for emitter in plan.liquid {
        session.add_emitter(emitter).map_err(fluid_to_cli)?;
    }
    for emitter in plan.gas {
        session.add_gas_emitter(emitter).map_err(fluid_to_cli)?;
    }
    for collider in plan.colliders {
        session.add_obstacle(collider).map_err(fluid_to_cli)?;
    }
    if !gas
        && (!options.auto_receivers
            || options.output.no_mesh
            || options
                .output
                .layers
                .as_ref()
                .is_some_and(|layers| !layers.contains(&Layer::Wetting)))
    {
        session.set_receivers(&[]).map_err(fluid_to_cli)?;
    }
    if let Some(film) = plan.thin_film {
        session.attach_thin_film(film).map_err(fluid_to_cli)?;
    }
    if let Some(sw) = plan.shallow_water {
        session.attach_shallow_water(sw).map_err(fluid_to_cli)?;
    }
    // Overlapping emitters are projected outside solid collider SDFs during step_frame;
    // surface any preflight overlap findings as warnings instead of aborting the solve.
    let overlap_warnings = session.validate_scene().map_err(fluid_to_cli)?.issues;
    let mut sequence =
        Sequence::new(&session, options.frame_start, end, options.output).map_err(fluid_to_cli)?;
    let layers: Vec<_> = sequence.layers.keys().copied().collect();

    if let Some(dir) = &options.out_dir {
        std::fs::create_dir_all(dir).map_err(|error| {
            CliError::internal(format!(
                "cannot create --out-dir '{}': {error}",
                dir.display()
            ))
        })?;
    }

    let admission = crate::gpu_cmd::acquire(globals, "fluid.solve")?;
    let started = Instant::now();
    let mut step_ms_sum = 0.0f64;
    let mut mesh_ms_sum = 0.0f64;
    let mut peak_particles = 0u32;
    let mut peak_whitewater = 0u32;
    let mut speed_peak = 0f32;
    let mut speed_clamps = 0u64;
    let mut cfl_limited = 0u32;
    let mut rejected = 0u64;
    let mut peak_triangles = 0usize;
    let mut stuck_particles = 0u32;
    let mut peak_bricks = 0u32;
    let mut max_temp_k = 0.0f32;
    let steps = sequence.steps().map_err(fluid_to_cli)?;
    for step in 0..steps {
        let telemetry = session.step_frame().map_err(fluid_to_cli)?;
        if let Some(liquid) = &telemetry.liquid {
            step_ms_sum += liquid.step_ms;
            peak_particles = peak_particles.max(liquid.particle_count);
            peak_whitewater = peak_whitewater.max(liquid.whitewater_count);
            speed_peak = speed_peak.max(liquid.max_speed);
            speed_clamps += u64::from(liquid.primary_speed_clamps);
            cfl_limited += u32::from(liquid.requested_substeps > liquid.substeps);
            rejected += u64::from(liquid.whitewater_rejected);
            stuck_particles = liquid.stuck_particles;
        }
        if let Some(sw) = &telemetry.shallow_water {
            step_ms_sum += sw.step_ms;
        }
        if let Some(film) = &telemetry.thin_film {
            step_ms_sum += film.step_ms;
        }
        if let Some(gas) = &telemetry.gas {
            step_ms_sum += gas.step_ms;
            peak_bricks = peak_bricks.max(gas.active_bricks);
            max_temp_k = max_temp_k.max(gas.max_temp_k);
        }

        let Some(frame) = sequence.frame_at(step) else {
            continue;
        };
        for &layer in &layers {
            if let Some(surface) = sequence
                .capture(&mut session, layer, frame, options.out_dir.as_deref())
                .map_err(fluid_to_cli)?
            {
                mesh_ms_sum += surface.mesh.extract_ms;
                if layer == Layer::Liquid {
                    peak_triangles = peak_triangles.max(surface.mesh.triangle_count());
                }
            }
        }
    }
    if let Some(dir) = &options.out_dir {
        sequence.seal(dir).map_err(fluid_to_cli)?;
    }

    let total_s = started.elapsed().as_secs_f64();
    let frame_count = f64::from(steps);
    let adapter = session.adapter_summary();
    let liquid_summary = (!gas).then(|| {
        serde_json::json!({
            "particles_peak": peak_particles,
            "narrow_band":session.band_summary(),"reserved_bytes":session.liquid_buffer_bytes(),"live_buffer_bytes":session.liquid_live_bytes(),
            "whitewater_peak": peak_whitewater,
            "max_speed_m_s": speed_peak,
            "primary_speed_clamps": speed_clamps,
            "cfl_limited_frames": cfl_limited,
            "rejected_births": rejected,
            "triangles_peak": peak_triangles,
            "stuck_particles": stuck_particles,
        })
    });
    let gas_summary = gas.then(|| {
        serde_json::json!({
            "active_bricks_peak": peak_bricks,
            "max_temp_k": max_temp_k,
        })
    });
    let export_summary = options.out_dir.as_ref().map(|dir| {
        let (files, bytes) = sequence.file_totals();
        serde_json::json!({
            "format": options.format.extension(),
            "out_dir": dir.display().to_string(),
            "files": files,
            "bytes": bytes,
            "manifest": dir.join(MANIFEST),
            "layers": sequence.summary(),
            "frame_start": sequence.frame_start,
            "frame_end": sequence.frame_end,
            "stride": sequence.output.stride,
            "preroll": sequence.output.preroll,
        })
    });

    Ok(serde_json::json!({
        "ok": true,
        "command": "fluid.solve",
        "voxel_mm": voxel_mm,
        "surface_mm": voxel_mm / session.surface_scale() as f32,
        "requested_surface_scale":requested_scale,"surface_scale":session.surface_scale(), "optics":sequence.optics,
        "warnings": warning
            .iter()
            .chain(overlap_warnings.iter())
            .map(|issue| serde_json::json!(issue))
            .chain((session.surface_scale() < requested_scale).then(|| serde_json::json!({
                "code": "SURFACE_SCALE_FALLBACK",
                "message": format!(
                    "meshing.surface_scale {requested_scale} did not fit the memory budget: the surface was built at scale {}",
                    session.surface_scale()
                ),
                "fix_hint": "Lower the resolution or raise memory_budget.max_vram_bytes.",
            })))
            .collect::<Vec<_>>(),
        "gpu_wait_ms": crate::gpu_cmd::wait_ms(&admission),
        "scene": scene.label(),
        "preset": preset,
        "resolution": resolution,
        "frames": options.frames,
        "meshing": !gas && !sequence.output.no_mesh,
        "adapter": adapter.map(|summary| serde_json::json!({
            "name": summary.name,
            "backend": summary.backend,
            "device_type": summary.device_type,
        })),
        "liquid": liquid_summary,
        "gas": gas_summary,
        "total_s": total_s,
        "avg_frame_ms": (total_s * 1000.0) / frame_count,
        "avg_step_ms": step_ms_sum / frame_count,
        "avg_mesh_ms": mesh_ms_sum / frame_count,
        "export": export_summary,
    }))
}

// ---------------------------------------------------------------------------
// "ba fluid bench"
// ---------------------------------------------------------------------------

struct BenchOptions {
    scene: Scene,
    resolution: [u32; 3],
    frames: u32,
    particles: u32,
    mesh: bool,
}

impl BenchOptions {
    fn parse(args: &[String]) -> Result<Self, CliError> {
        let mut scene = Scene::Blood;
        let mut resolution = DEFAULT_RESOLUTION;
        let mut frames = DEFAULT_BENCH_FRAMES;
        let mut particles = DEFAULT_PARTICLES;
        let mut mesh = true;
        let mut i = 0;
        while i < args.len() {
            let token = args[i].as_str();
            if token == "--scene" || token.starts_with("--scene=") {
                let name = take_flag_value(args, &mut i, "--scene")?;
                if name == "rain" {
                    return Err(CliError::parse("--scene rain requires ba fluid solve"));
                }
                scene = Scene::parse(&name)?;
            } else if token == "--res" || token.starts_with("--res=") {
                resolution = parse_resolution(&take_flag_value(args, &mut i, "--res")?)?;
            } else if token == "--frames" || token.starts_with("--frames=") {
                frames = parse_count(&take_flag_value(args, &mut i, "--frames")?, "--frames")?;
            } else if token == "--particles" || token.starts_with("--particles=") {
                particles = parse_count(
                    &take_flag_value(args, &mut i, "--particles")?,
                    "--particles",
                )?;
            } else if token == "--no-mesh" {
                mesh = false;
                i += 1;
            } else if token == "--json" || token == "--pretty" {
                i += 1;
            } else if token.starts_with('-') {
                return Err(CliError::parse(format!(
                    "unknown flag '{token}' for 'ba fluid bench'"
                ))
                .with_hint(USAGE));
            } else {
                return Err(CliError::parse(format!(
                    "unexpected argument '{token}' for 'ba fluid bench'"
                ))
                .with_hint(USAGE));
            }
        }
        if scene == Scene::Adhesion {
            return Err(CliError::parse(
                "--scene adhesion is a solve scene: ba fluid bench runs blood or fireball",
            )
            .with_hint(
                "Use --scene blood or --scene fireball (see ba fluid solve --scene adhesion).",
            ));
        }
        Ok(Self {
            scene,
            resolution,
            frames,
            particles,
            mesh,
        })
    }
}

fn run_bench(globals: &Globals, args: &[String]) -> Result<serde_json::Value, CliError> {
    let options = BenchOptions::parse(args)?;
    let admission = crate::gpu_cmd::acquire(globals, "fluid.bench")?;
    let report = if options.scene.is_gas() {
        bench_scene::run_gas_benchmark(options.resolution, options.frames)
    } else {
        bench_scene::run_liquid_benchmark(
            options.resolution,
            options.frames,
            options.particles,
            options.mesh,
        )
    }
    .map_err(fluid_to_cli)?;
    let mut value =
        serde_json::to_value(report).map_err(|error| CliError::internal(error.to_string()))?;
    value["gpu_wait_ms"] = crate::gpu_cmd::wait_ms(&admission).into();
    Ok(value)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

fn fluid_to_cli(error: FluidError) -> CliError {
    let (code, hint): (&'static str, Option<&'static str>) = match &error {
        FluidError::InvalidConfig(_) | FluidError::InvalidGeometry(_) => ("VALIDATION_ERROR", None),
        FluidError::InvalidState(_) | FluidError::Cancelled => ("INTERNAL_ERROR", None),
        FluidError::MemoryBudgetExceeded { .. } => (
            "INTERNAL_ERROR",
            Some("Lower --res or --particles, or raise the domain's memory budget."),
        ),
        FluidError::GpuUnavailable(_) => (
            "INTERNAL_ERROR",
            Some("Run it on the machine with a working Vulkan, Metal or DX12 adapter."),
        ),
        FluidError::GpuExecution(_) => ("INTERNAL_ERROR", None),
        FluidError::BufferOverflow { .. } => (
            "INTERNAL_ERROR",
            Some("Lower --res or --particles so the buffers fit the adapter."),
        ),
        FluidError::Io(_) => ("INTERNAL_ERROR", None),
    };
    let mut cli = CliError::new(code, error.to_string()).with_details(serde_json::json!({
        "source": "ba-fluid-gpu",
        "kind": fluid_error_kind(&error),
    }));
    if let Some(hint) = hint {
        cli = cli.with_hint(hint);
    }
    cli
}

/// The variant name, so a script can branch on the failure without parsing prose.
fn fluid_error_kind(error: &FluidError) -> &'static str {
    match error {
        FluidError::InvalidConfig(_) => "invalid_config",
        FluidError::InvalidState(_) => "invalid_state",
        FluidError::MemoryBudgetExceeded { .. } => "memory_budget_exceeded",
        FluidError::GpuUnavailable(_) => "gpu_unavailable",
        FluidError::GpuExecution(_) => "gpu_execution",
        FluidError::BufferOverflow { .. } => "buffer_overflow",
        FluidError::InvalidGeometry(_) => "invalid_geometry",
        FluidError::Cancelled => "cancelled",
        FluidError::Io(_) => "io",
    }
}
