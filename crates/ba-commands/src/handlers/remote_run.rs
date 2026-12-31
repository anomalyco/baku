//! Worker-side remote `ba run` execution and scene sealing, plus the
//! Home-side helpers shared by the remote dispatch paths.

use crate::CommandContext;
use crate::handlers::render::{
    self, farm, persist_live_sim_sources, rna_bool, rna_f64, rna_i32, rna_str,
};
use crate::farm_abi::remote_run::{
    EntryMode, RemoteRunSpec, RemoteRunStage, RemoteSceneMeta,
};
use crate::farm_abi::Device;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Result of executing a remote Blood program and sealing its scene/sim on a
/// farm worker.
#[derive(Debug)]
pub struct RemoteRunDone {
    pub meta: RemoteSceneMeta,
    pub stdout: String,
    pub artifact_hash: String,
    pub cache_hit: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub pack_ms: u64,
    pub qa_summary: String,
}

fn reset_worker_session(ctx: &mut CommandContext<'_>) -> Result<(), CommandError> {
    let defaults = crate::spec_abi::ResetSpec::default();
    ctx.engine
        .file_reset(
            defaults.width,
            defaults.height,
            defaults.samples,
            defaults.fps,
        )
        .map_err(|e| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not reset worker scene: {e}"),
            )
        })?;
    crate::render_executor::reset();
    ba_core::engine_abi::gpu_hook::release_idle();
    ba_eval_gpu::release_idle();
    ba_core::preview_raster::release_idle();
    ctx.state.metal_tile_cap = None;
    ctx.state.digest_cache = Default::default();
    ctx.state.replica_sync = None;
    ctx.state.blood_scene = None;
    ctx.state.loaded_source = None;
    ctx.state.access = Default::default();
    ctx.state.inputs = Default::default();
    ctx.state.dirty = false;
    ctx.state.clear_remote_scene();
    crate::set_dirty_override(Some(false));
    Ok(())
}

fn qa_summary_from(qa: &Value) -> String {
    if qa.is_null() {
        return String::new();
    }
    if let Some(text) = qa.as_str() {
        return text.to_owned();
    }
    if let Some(summary) = qa.get("summary").and_then(Value::as_str) {
        return summary.to_owned();
    }
    if let Some(ok) = qa.get("ok").and_then(Value::as_bool) {
        let issues = qa
            .get("issues")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        return if ok && issues == 0 {
            "ok".to_owned()
        } else {
            format!("ok={ok} issues={issues}")
        };
    }
    String::new()
}

/// Execute a `BRRB0001` remote-run specification locally in the worker's warm
/// session and stream the sealed scene to `out_scene_path`.
pub fn execute_remote_run_local(
    ctx: &mut CommandContext<'_>,
    spec: &RemoteRunSpec,
    project_root: &Path,
    out_scene_path: &Path,
    runtime_root: Option<&Path>,
    mut on_stage: impl FnMut(u8),
) -> Result<RemoteRunDone, CommandError> {
    if spec.reset {
        reset_worker_session(ctx)?;
    }
    let work_cwd = if spec.rel_cwd.is_empty() {
        project_root.to_path_buf()
    } else {
        project_root.join(&spec.rel_cwd)
    };

    let mut params = serde_json::Map::new();
    match spec.entry_mode {
        EntryMode::Path => {
            let path = if spec.entry.is_empty() {
                project_root.to_path_buf()
            } else {
                project_root.join(&spec.entry)
            };
            params.insert(
                "path".into(),
                Value::String(path.to_string_lossy().into_owned()),
            );
        }
        EntryMode::Code => {
            params.insert("code".into(), Value::String(spec.entry.clone()));
        }
    }
    params.insert(
        "cwd".into(),
        Value::String(work_cwd.to_string_lossy().into_owned()),
    );
    params.insert(
        "inputs".into(),
        Value::Array(
            spec.inputs
                .iter()
                .map(|p| {
                    Value::String(
                        project_root
                            .join(p)
                            .to_string_lossy()
                            .into_owned(),
                    )
                })
                .collect(),
        ),
    );
    params.insert(
        "args".into(),
        Value::Array(
            spec.args
                .iter()
                .map(|(k, v)| json!([k, v]))
                .collect(),
        ),
    );
    params.insert("denoise".into(), json!(spec.denoise));
    params.insert("include_qa".into(), json!(spec.include_qa));
    let params = Value::Object(params);

    on_stage(RemoteRunStage::Compiling.code());
    on_stage(RemoteRunStage::Executing.code());
    let res = crate::handlers::blood::handle_with_runtime(ctx, &params, runtime_root)?;

    let stdout = res
        .get("stdout")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let artifact_hash = res
        .get("artifact_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let cache_hit = res
        .get("cache_hit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let compile_ms = res
        .get("compile_ms")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(0.0) as u64;
    let exec_ms = res
        .get("dlopen_exec_ms")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(0.0) as u64;
    let qa_summary = qa_summary_from(&res["qa"]);

    on_stage(RemoteRunStage::Packing.code());
    let started = Instant::now();
    let meta = pack_remote_scene(ctx, spec, out_scene_path)?;
    let pack_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(RemoteRunDone {
        meta,
        stdout,
        artifact_hash,
        cache_hit,
        compile_ms,
        exec_ms,
        pack_ms,
        qa_summary,
    })
}

/// Seal the current worker scene (blend + BASIM001/BALINK01 payload) and
/// stream it to `out_scene_path`, returning its metadata and raw SHA-256.
pub fn pack_remote_scene(
    ctx: &mut CommandContext<'_>,
    spec: &RemoteRunSpec,
    out_scene_path: &Path,
) -> Result<RemoteSceneMeta, CommandError> {
    let original_engine = rna_str(ctx.engine, "scene.render.engine");
    let original_format = rna_str(ctx.engine, "scene.render.image_settings.file_format");
    let original_film = rna_bool(ctx.engine, "scene.render.film_transparent");

    let result = pack_remote_scene_inner(ctx, spec, out_scene_path);

    // Restore temporary render overrides so a warm worker keeps the scene's
    // own settings for the next edit while the sealed bytes hold the request.
    if let Some(engine) = original_engine {
        let _ = ctx.engine.rna_set_str("scene.render.engine", &engine);
    }
    if let Some(format) = original_format {
        let _ = render::set_format(ctx.engine, &format);
    }
    if let Some(film) = original_film {
        let _ = ctx.engine.rna_set_bool("scene.render.film_transparent", film);
    }
    result
}

fn pack_remote_scene_inner(
    ctx: &mut CommandContext<'_>,
    spec: &RemoteRunSpec,
    out_scene_path: &Path,
) -> Result<RemoteSceneMeta, CommandError> {
    let target_engine = spec.engine.as_deref().unwrap_or("CYCLES");
    if spec.engine.is_some()
        || rna_str(ctx.engine, "scene.render.engine").as_deref() != Some(target_engine)
    {
        ctx.engine
            .rna_set_str("scene.render.engine", target_engine)
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not set render engine to {target_engine}: {e}"),
                )
            })?;
    }
    if let Some(format) = spec.file_format.as_deref() {
        render::set_format(ctx.engine, format)?;
    }
    if let Some(film) = spec.film_transparent {
        ctx.engine
            .rna_set_bool("scene.render.film_transparent", film)
            .map_err(|e| {
                CommandError::new(
                    ErrorCode::BlenderError,
                    format!("Could not set film_transparent: {e}"),
                )
            })?;
    }

    let frames = if !spec.frames.is_empty() {
        spec.frames.clone()
    } else {
        let start = rna_i32(ctx.engine, "scene.frame_start").unwrap_or(1);
        let end = rna_i32(ctx.engine, "scene.frame_end").unwrap_or(250);
        if end >= start {
            (start..=end).collect()
        } else {
            vec![ctx.engine.frame()]
        }
    };

    render::refuse_unplayable_sims(ctx)?;
    render::ensure_live_sim_frames(ctx, &frames)?;
    persist_live_sim_sources(ctx)?;
    let _ = ba_ffi::actor::record_scene_extensions(ctx.engine);
    farm::prepare_export(ctx)?;

    if let Some(reason) = farm::unsupported_scene(ctx.engine) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Scene cannot be sealed for farm rendering ({reason})"),
        )
        .with_hint("Resolve the unsupported scene setting before sealing a remote scene.")
        .with_details(json!({"reason": reason})));
    }
    let profile = farm::sequence_profile(ctx.engine).map_err(|reason| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Scene cannot be sealed for farm rendering ({reason})"),
        )
        .with_hint(
            "Set scene.render.image_settings.file_format to PNG, OPEN_EXR or OPEN_EXR_MULTILAYER with supported color settings.",
        )
        .with_details(json!({"reason": reason}))
    })?;

    let width = spec
        .width
        .or_else(|| {
            rna_i32(ctx.engine, "scene.render.resolution_x")
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(1920);
    let height = spec
        .height
        .or_else(|| {
            rna_i32(ctx.engine, "scene.render.resolution_y")
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(1080);
    let percentage = if spec.width.is_some() || spec.height.is_some() {
        100
    } else {
        rna_i32(ctx.engine, "scene.render.resolution_percentage")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(100)
    };
    let samples = spec
        .samples
        .or_else(|| {
            rna_i32(ctx.engine, "scene.cycles.samples")
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(1)
        .max(1);
    let device = farm::effective_device(ctx.engine).unwrap_or(Device::Cpu);
    let frame_start = rna_i32(ctx.engine, "scene.frame_start").unwrap_or(1);
    let frame_end = rna_i32(ctx.engine, "scene.frame_end").unwrap_or(250);
    let fps_num = rna_i32(ctx.engine, "scene.render.fps").unwrap_or(24).max(1) as f32;
    let fps_base = rna_f64(ctx.engine, "scene.render.fps_base")
        .unwrap_or(1.0)
        .max(1e-3) as f32;
    let mut fps = fps_num / fps_base;
    if !fps.is_finite() || fps <= 0.0 {
        fps = 24.0;
    }
    let engine = rna_str(ctx.engine, "scene.render.engine")
        .unwrap_or_else(|| target_engine.to_owned());
    let file_format = profile.format().as_str().to_owned();
    let color_mode = profile.color_mode().to_owned();
    let color_depth = profile.color_depth().to_owned();
    let film_transparent =
        rna_bool(ctx.engine, "scene.render.film_transparent").unwrap_or(false);

    let required_extensions = if spec.bake_actors {
        Vec::new()
    } else {
        ba_ffi::actor::required_extensions(ctx.engine)
    };
    let mut warnings = crate::render_export::metal_texture_warnings(ctx.engine);
    // The submitter never has this scene's materials, so check them here.
    if let Ok(worker) = ba_core::cycles_live::discover_worker(&[]) {
        warnings.extend(ctx.engine.remote_shader_limit_warnings(&worker));
    }
    let scratch = ctx.state.scratch_dir.clone();
    let bundle = crate::render_export::fluids::Bundle::capture_reporting_with_actors_compressed(
        ctx.engine,
        &scratch,
        &frames,
        true,
        spec.bake_actors,
        &mut warnings,
    )
    .map_err(|err| {
        let detail = err.local_detail();
        let warning = crate::render_plan::export_warning_detail(err.reason, detail.as_deref());
        let mut details = json!({"reason": err.reason});
        if let Some(detail) = &detail {
            details["detail"] = json!(detail);
        }
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Could not seal scene for remote execution ({}): {warning}", err.reason),
        )
        .with_hint("Resolve the ineligible scene dependency before sealing a remote scene.")
        .with_details(details)
    })?;
    let Some(bundle) = bundle else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "Scene could not be sealed for remote execution",
        )
        .with_hint("Check the open scene and try again.")
        .with_details(json!({"reason": "scene_unavailable"})));
    };

    let unlinked_len = match crate::farm_abi::linked::Index::parse(&bundle.bytes) {
        Ok(Some(index)) => index.scene_len.min(bundle.bytes.len()),
        Ok(None) | Err(_) => bundle.bytes.len(),
    };
    let blend_bytes = bundle.blend().len() as u64;
    let has_sim_index = matches!(
        crate::farm_abi::sim_bundle::SimIndex::parse_from_scene(&bundle.bytes[..unlinked_len]),
        Ok(Some((index, _))) if !index.is_empty()
    );
    let has_sim_bundle = bundle.external() || has_sim_index;
    let sim_bytes = if has_sim_bundle {
        (unlinked_len as u64).saturating_sub(blend_bytes)
    } else {
        0
    };

    if let Some(parent) = out_scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "Could not create output directory {}: {e}",
                    parent.display()
                ),
            )
        })?;
    }
    let file = std::fs::File::create(out_scene_path).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not create sealed scene {}: {e}", out_scene_path.display()),
        )
    })?;
    let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
    let mut hasher = Sha256::new();
    let mut raw_scene_len = 0u64;
    for chunk in bundle.bytes.chunks(256 * 1024) {
        hasher.update(chunk);
        writer.write_all(chunk).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("Could not write sealed scene {}: {e}", out_scene_path.display()),
            )
        })?;
        raw_scene_len += chunk.len() as u64;
    }
    writer.flush().map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not flush sealed scene {}: {e}", out_scene_path.display()),
        )
    })?;
    let file = writer.into_inner().map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not finish sealed scene {}: {e}", out_scene_path.display()),
        )
    })?;
    file.sync_data().map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not sync sealed scene {}: {e}", out_scene_path.display()),
        )
    })?;
    let mut raw_scene_sha256 = [0u8; 32];
    raw_scene_sha256.copy_from_slice(&hasher.finalize());

    Ok(RemoteSceneMeta {
        width,
        height,
        percentage,
        samples,
        device,
        frame_start,
        frame_end,
        fps,
        engine,
        file_format,
        color_mode,
        color_depth,
        film_transparent,
        packed_frames: frames,
        has_sim_bundle,
        sim_bytes,
        blend_bytes,
        raw_scene_len,
        raw_scene_sha256,
        has_ext_envelope: false,
        required_extensions,
        warnings,
    })
}
