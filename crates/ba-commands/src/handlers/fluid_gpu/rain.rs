//! One absolute cache clock for native bakes, keyed imports and single-frame seeks.
mod geometry;

use super::{
    CacheDirs, MapBatch, Playback, count, directory, fluid_error, get,
    material::rain::RainMaterials, option, output_name, playback, round_ms, staging_parent,
    validation,
};
use crate::{
    CommandContext,
    handlers::{gpu, jobs},
};
use ba_fluid_gpu::{
    FluidError,
    precipitation::{RAIN_MANIFEST, RainConfig, RainSequence},
    sequence::Layer,
};
use ba_protocol::CommandError;
use blender_sys::BlenderEngine;
use serde_json::{Map, Value, json};
use std::{
    path::Path,
    time::{Duration, Instant},
};

fn ms(time: Duration) -> f64 {
    round_ms(time.as_secs_f64() * 1000.)
}

fn is_rain(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("rain"))
}

pub(super) fn requested(map: &Map<String, Value>) -> bool {
    map.contains_key("rain")
        || ["scenario", "scene"]
            .iter()
            .any(|k| get(map, k).is_some_and(is_rain))
}

fn config(map: &Map<String, Value>) -> Result<RainConfig, CommandError> {
    for (key, value) in map {
        match key.as_str() {
            "rain" | "playback" | "sequence_dir" | "output_object" | "overwrite" => {}
            "scenario" | "scene"
                if is_rain(value)
                    && !(map.contains_key("scenario") && map.contains_key("scene")) => {}
            _ => {
                return Err(validation(
                    format!("Invalid gpu_fluid.{key} for rain"),
                    "Use scenario: \"rain\" and put the preset and physical settings inside rain: {...}.",
                ));
            }
        }
    }
    RainConfig::resolve(map.get("rain").unwrap_or(&json!({}))).map_err(fluid_error)
}

#[derive(Default)]
struct Upload {
    names: Vec<String>,
    vertices: usize,
    triangles: usize,
    streaks: usize,
    bounds: Option<[[f32; 3]; 2]>,
    decode_ms: f64,
    upload_ms: f64,
}

fn publish(
    engine: &BlenderEngine,
    dir: &Path,
    seq: &RainSequence,
    base: &str,
    playback: Playback,
    seek: Option<(u32, &str)>,
) -> Result<Upload, CommandError> {
    let mut out = Upload::default();
    if playback == Playback::None {
        return Ok(out);
    }
    let keyed = playback == Playback::Keyed;
    let last = seek.map_or(seq.last, |(frame, _)| frame);
    let first = if keyed { seq.first } else { last };
    let cfg = &seq.config;
    let started = Instant::now();
    let mut decoded = Duration::ZERO;
    out.names = playback::stage(engine, base, last, |track| {
        if seek.is_some() {
            track.require_single()?;
        }
        let mut materials = None;
        for frame in first..=last {
            if jobs::is_cancelled() {
                return Err("cancelled".into());
            }
            let before = Instant::now();
            let sample = seq.load(dir, frame).map_err(|e| e.to_string())?;
            decoded += before.elapsed();
            for layer in ["rain", "shallow_water", "thin_film"] {
                if seek.is_some_and(|(_, target)| target != layer) {
                    continue;
                }
                let surface = match layer {
                    "shallow_water" => sample.water_surface(cfg),
                    "thin_film" => sample.film_surface(cfg),
                    _ => None,
                };
                let empty = match &surface {
                    Some(s) => s.mesh.positions.is_empty(),
                    None if layer == "rain" => sample.streaks.is_empty(),
                    None => continue,
                };
                if keyed && empty {
                    continue;
                }
                let name = if keyed {
                    format!("{base}.{layer}.{frame:04}")
                } else if seek.is_some() || layer == "rain" {
                    base.to_owned()
                } else {
                    format!("{base}.{layer}")
                };
                let (staged, _) = track.mesh(name)?;
                let name = staged.string("name")?;
                let ob = if let Some(surface) = surface {
                    playback::upload(
                        engine,
                        &name,
                        surface,
                        frame as f32 / cfg.fps,
                        false,
                        false,
                        false,
                    )?
                } else {
                    out.streaks += sample.streaks.len();
                    geometry::upload(engine, &name, cfg, &sample.streaks)?
                };
                // A corrupt first frame or a name collision must not create
                // materials in the caller's file.
                let look = match &mut materials {
                    Some(look) => look,
                    empty @ None => empty.insert(RainMaterials::new(cfg)?),
                };
                look.bind(ob, layer)?;
                if keyed {
                    playback::visibility(ob, frame, frame + 1)?;
                }
                let mesh = ob.ptr("data")?;
                out.vertices += mesh.ptr("vertices")?.len()?;
                out.triangles += mesh.ptr("polygons")?.len()?;
                if seek.is_some() && out.vertices > 0 {
                    out.bounds = playback::bounds(ob.array("bound_box")?.as_chunks::<3>().0);
                }
            }
        }
        Ok(())
    })?;
    out.decode_ms = ms(decoded);
    out.upload_ms = ms(started.elapsed() - decoded);
    Ok(out)
}

pub(super) fn load(
    engine: &BlenderEngine,
    map: &Map<String, Value>,
    dir: &Path,
    import: bool,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let seq = RainSequence::open(dir).map_err(fluid_error)?;
    if import {
        let base = output_name(map, "output_object")?;
        let result = publish(engine, dir, &seq, &base, Playback::Keyed, None)?;
        return Ok(json!({
            "collection": base, "uploads": result.names.len(), "layers": seq.summary(),
            "frame_start": seq.first, "frame_end": seq.last, "stride": 1,
            "vertices": result.vertices, "triangles": result.triangles, "streaks": result.streaks,
            "upload_ms": result.upload_ms, "elapsed_ms": ms(started.elapsed()),
        }));
    }
    let frame = count(get(map, "frame").unwrap_or(&Value::Null), "frame")?;
    if !(seq.first..=seq.last).contains(&frame) || get(map, "object").is_none() {
        return Err(validation(
            "Missing target object or frame outside the rain sequence",
            format!("Pass object and a frame in {}..={}.", seq.first, seq.last),
        ));
    }
    let object = output_name(map, "object")?;
    let layer = option::<String>(map, "layer")?.unwrap_or_else(|| "rain".into());
    let attributes: &[&str] = match layer.as_str() {
        "rain" => &["rain_weight", "rain_kind"],
        "shallow_water" if seq.config.shallow_water.is_some() => Layer::ShallowWater.attributes(),
        "thin_film" if seq.config.thin_film.is_some() => Layer::ThinFilm.attributes(),
        _ => {
            return Err(validation(
                format!("Unavailable rain layer '{layer}'"),
                "Choose rain, shallow_water or thin_film from the baked layers.",
            ));
        }
    };
    let result = publish(
        engine,
        dir,
        &seq,
        &object,
        Playback::Last,
        Some((frame, &layer)),
    )?;
    Ok(json!({
        "object": object, "frame": frame, "layer": layer, "attributes": attributes,
        "bounds": result.bounds, "uploads": result.names.len(), "vertices": result.vertices,
        "triangles": result.triangles, "streaks": result.streaks, "decode_ms": result.decode_ms,
        "upload_ms": result.upload_ms, "elapsed_ms": ms(started.elapsed()),
    }))
}

// The scratch tree is on the output volume, possibly inside an existing
// empty destination. Refuse any other entry, including another writer.
fn check_empty(dir: &Path, scratch: Option<&Path>) -> Result<(), CommandError> {
    let conflict = || {
        validation(
            format!("Rain cache directory '{}' is in use", dir.display()),
            "Use a new or empty sequence_dir.",
        )
    };
    match dir.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(fluid_error(e.into())),
        Ok(meta) if !meta.is_dir() => return Err(conflict()),
        Ok(_) => {}
    }
    for entry in std::fs::read_dir(dir).map_err(|e| fluid_error(e.into()))? {
        let entry = entry.map_err(|e| fluid_error(e.into()))?;
        if Some(entry.path().as_path()) != scratch {
            return Err(conflict());
        }
    }
    Ok(())
}

pub(super) fn bake(
    ctx: &mut CommandContext<'_>,
    objects: &[String],
    first: u32,
    last: u32,
    map: &Map<String, Value>,
    overwrite: bool,
    dirs: &CacheDirs,
) -> Result<Value, CommandError> {
    if first == 0 {
        return Err(validation(
            "Rain starts at frame 1",
            "Use frame_start >= 1.",
        ));
    }
    let cfg = config(map)?;
    let base = output_name(map, "output_object")?;
    let playback = option(map, "playback")?.unwrap_or(if first == last {
        Playback::Last
    } else {
        Playback::Keyed
    });
    if playback != Playback::None {
        playback::check_limits(&base, last)?;
    }
    let root = match &dirs.sequence_dir {
        Some(path) => Some(path.clone()),
        None => directory(&ctx.engine.file_path(), map, "sequence_dir")?,
    }
    .map(std::path::absolute)
    .transpose()
    .map_err(|e| fluid_error(e.into()))?;
    let started = Instant::now();
    if !overwrite
        && let Some(dir) = &root
        && dir.join(RAIN_MANIFEST).exists()
    {
        let seq = RainSequence::open(dir).map_err(fluid_error)?;
        if seq.first != first || seq.last != last || seq.config != cfg {
            return Err(validation(
                "Rain cache does not match this solve",
                "Choose a new sequence_dir.",
            ));
        }
        for frame in first..=last {
            if jobs::is_cancelled() {
                return Err(fluid_error(FluidError::Cancelled));
            }
            seq.load(dir, frame).map_err(fluid_error)?;
        }
        return Ok(json!({
            "count": 0, "baked": [], "skipped": [{"object": base, "kind": "FLUID", "reason": "already_baked"}],
            "errors": [], "frame_start": first, "frame_end": last, "frame_step": 1, "total_frames": 0,
            "types": ["fluid"], "requested_objects": objects, "solver": "GPU",
            "gpu_fluid": {"mode": "rain", "output_object": base, "overwrite": false,
                "manifest": dir.join(RAIN_MANIFEST), "sequence_dir": dir, "layers": seq.summary(), "upload_ms": 0.0},
            "elapsed_ms": ms(started.elapsed()),
        }));
    }
    let scratch = match &root {
        Some(dir) => {
            check_empty(dir, None)?;
            staging_parent(dir).and_then(tempfile::tempdir_in)
        }
        None => tempfile::tempdir(),
    }
    .map_err(|e| fluid_error(e.into()))?;
    let seq = {
        let _slot = gpu::solver_slot(ctx.config)?;
        RainSequence::bake(&cfg, first, last, scratch.path(), jobs::is_cancelled)
            .map_err(fluid_error)?
    };
    let mut batch = MapBatch::default();
    if let Some(dir) = &root {
        check_empty(dir, Some(scratch.path()))?;
        batch
            .stage_cache(scratch.path(), dir)
            .map_err(|e| fluid_error(e.into()))?;
    }
    let dir = root.as_deref().unwrap_or(scratch.path());
    let result = batch.publish(ctx, dirs, false, |ctx| {
        if jobs::is_cancelled() {
            return Err(fluid_error(FluidError::Cancelled));
        }
        publish(ctx.engine, dir, &seq, &base, playback, None)
    })?;
    let elapsed = ms(started.elapsed());
    let frames = last - first + 1;
    let layers = seq.summary();
    Ok(json!({
        "count": 1, "baked": [{"object": base, "objects": result.names, "kind": "FLUID",
            "frame_start": first, "frame_end": last, "frame_count": frames, "elapsed_ms": elapsed}],
        "skipped": [], "errors": [], "frame_start": first, "frame_end": last, "frame_step": 1,
        "total_frames": frames, "types": ["fluid"], "requested_objects": objects, "solver": "GPU",
        "gpu_fluid": {
            "mode": "rain", "preset": cfg.preset, "rain": cfg, "fps": cfg.fps, "drops": cfg.drops,
            "output_object": base, "collection": (playback == Playback::Keyed).then_some(&base),
            "playback": playback, "steps": frames, "stride": 1, "sequence_dir": root,
            "manifest": root.as_ref().map(|d| d.join(RAIN_MANIFEST)), "layers": layers,
            "streaks": layers["rain"]["streaks"], "upload_ms": result.upload_ms, "decode_ms": result.decode_ms,
            "publish_ms": result.upload_ms + result.decode_ms, "avg_frame_ms": elapsed / f64::from(frames),
            "mesh": {"frames": frames, "uploads": result.names.len(), "vertices": result.vertices,
                "triangles": result.triangles, "streaks": result.streaks, "overflow": false},
        },
        "elapsed_ms": elapsed,
    }))
}
