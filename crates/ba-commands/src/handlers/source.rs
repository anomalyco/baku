//! Main-thread bridge to the edit project's source guard. Never inspect RNA for
//! an unrelated file, a render replica, or a sheet made from existing images.
use super::{
    asset::{Handles, rna::R},
    fluid_gpu::playback,
};
use crate::{CommandContext, state::SceneAccess};
use ba_edit::lineage::{Fluid, Inputs, Save, Scene};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

pub(super) fn error(err: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, format!("Edit source: {err}")).with_hint(
        "Use session.open --path SHOT_ID or ba edit verify to check the project's sources.",
    )
}

#[cfg(feature = "farm")]
pub(super) fn local(
    engine: &blender_sys::BlenderEngine,
    params: &Value,
) -> Result<Option<crate::render_export::fluids::Local>, CommandError> {
    if BakePolicy::from(params) == BakePolicy::Blocking {
        return Ok(None);
    }
    if Scene::find(Path::new(&engine.file_path()))
        .map_err(error)?
        .is_none()
    {
        return Ok(None);
    }
    crate::render_export::fluids::Local::discover(engine).map_err(error)
}

fn library_path(lib: R, base: &Path, depth: usize) -> Result<PathBuf, String> {
    if depth > 32 {
        return Err("circular library chain".into());
    }
    let raw = lib.string("filepath")?;
    if let Some(parent) = lib.opt("parent")? {
        let owner = library_path(parent, base, depth + 1)?;
        return Ok(owner
            .parent()
            .unwrap_or(base)
            .join(raw.trim_start_matches("//")));
    }
    Ok(base.join(raw.trim_start_matches("//")))
}

fn inputs(path: &Path, requested: Option<&[i32]>) -> Result<Inputs, String> {
    let _handles = Handles::acquire()?;
    let mut inputs = Inputs::default();
    let base = path.parent().ok_or("missing scene directory")?;
    for lib in R::data()?.ptr("libraries")?.items()? {
        if lib.opt("packed_file")?.is_none() {
            inputs.libraries.push(library_path(lib, base, 0)?);
        }
    }
    let scene = R::context()?.ptr("scene")?;
    let mut objects = scene.ptr("objects")?.items()?;
    let mut seen = BTreeSet::new();
    while let Some(ob) = objects.pop() {
        if !seen.insert(ob.string("name_full")?) {
            continue;
        }
        if ob.string("instance_type")? == "COLLECTION"
            && let Some(group) = ob.opt("instance_collection")?
        {
            objects.extend(group.ptr("all_objects")?.items()?);
        }
        let kind = ob.string("type")?;
        if !matches!(kind.as_str(), "MESH" | "POINTCLOUD") {
            continue;
        }
        let Some(raw) = playback::external_path(ob)? else {
            continue;
        };
        let prop = |key| {
            blender_sys::rna::idprop_get(ob.0, key)
                .ok()
                .filter(|v| v.tag == blender_sys::rna::STRING)
                .map(|v| v.text().into_owned())
        };
        let spray = match prop("baku_fluid_layer").as_deref() {
            Some("foam" | "spray" | "pointcloud") => true,
            Some("liquid") => false,
            None => kind == "POINTCLOUD",
            _ => continue,
        };
        let frames = match prop("baku_fluid_frames") {
            Some(raw) => {
                let map = serde_json::from_str::<Vec<i32>>(&raw)
                    .map_err(|e| format!("baku_fluid_frames: {e}"))?;
                if let Some(requested) = requested {
                    requested
                        .iter()
                        .map(|&f| {
                            usize::try_from(f)
                                .ok()
                                .and_then(|n| n.checked_sub(1))
                                .and_then(|i| map.get(i).copied())
                                .ok_or("frame outside baku_fluid_frames")
                        })
                        .collect::<Result<_, _>>()?
                } else {
                    map
                }
            }
            None if requested.is_some() => requested.unwrap_or_default().to_vec(),
            None => (scene.int("frame_start")?..=scene.int("frame_end")?).collect(),
        };
        inputs.caches.push(Fluid {
            path: if let Some(relative) = raw.strip_prefix("//") {
                crate::normalize_path(&base.join(relative))
            } else {
                base.join(raw)
            },
            frames,
            spray,
        });
    }
    Ok(inputs)
}

pub(super) fn attach(result: &mut Value, report: Value) {
    if let (Some(out), Value::Object(fields)) = (result.as_object_mut(), report) {
        out.extend(fields);
    }
}

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum BakePolicy {
    Automatic,
    Blocking,
    Disabled,
}

impl From<&Value> for BakePolicy {
    fn from(p: &Value) -> Self {
        match (p["preset"].as_str(), p["auto_bake"].as_bool()) {
            (Some("wireframe" | "workbench"), None | Some(false)) => Self::Blocking,
            (_, Some(false)) => Self::Disabled,
            _ => Self::Automatic,
        }
    }
}

fn enforce(scene: &Scene, report: &Value, render: Option<BakePolicy>) -> Result<(), CommandError> {
    if scene.strict
        && let Some(stale) = report.get("stale_scene")
    {
        return Err(error(format!(
            "stale scene {}. Reopen {} with session.open --path {}",
            scene.path().display(),
            stale["canonical"],
            scene.shot
        ))
        .with_details(report.clone()));
    }
    if let Some(policy) = render
        && let Some(issues) = report["source_warnings"].as_array()
        && let Some(issue) = issues.iter().find(|v| {
            let reason = v["reason"].as_str().unwrap_or_default();
            if reason == "changed_bfluid_cache" && !scene.strict && v["auto_bake"] != true {
                return false;
            }
            if reason.contains("bfluid") {
                return policy != BakePolicy::Blocking;
            }
            scene.strict || reason != "changed_library"
        })
    {
        return Err(error(format!(
            "{}: {} at {}. {}",
            scene.shot, issue["reason"], issue["path"], issue["fix_hint"]
        ))
        .with_details(report.clone()));
    }
    Ok(())
}

fn checkout_error(err: anyhow::Error) -> CommandError {
    if let Some(owner) = err.downcast_ref::<ba_edit::lineage::CheckedOut>() {
        return CommandError::new(
            ErrorCode::InvalidState,
            format!("SCENE_CHECKED_OUT: {owner}"),
        )
        .with_hint(owner.to_string())
        .with_details(owner.0.clone());
    }
    error(err)
}

pub(super) fn open(
    ctx: &CommandContext<'_>,
    path: &str,
    read_only: bool,
) -> Result<(String, Value, SceneAccess), CommandError> {
    let read_only = read_only || ctx.state.render_replica;
    let Some(scene) =
        Scene::open(Path::new(path), Path::new(&ctx.engine.file_path())).map_err(error)?
    else {
        let report = if read_only {
            json!({"read_only":true})
        } else {
            Value::Null
        };
        return Ok((
            path.into(),
            report,
            SceneAccess {
                read_only,
                ..Default::default()
            },
        ));
    };
    let (report, lease) = scene
        .checkout(
            &ctx.state.session_id,
            ctx.state.access.lease.as_ref(),
            read_only,
        )
        .map_err(checkout_error)?;
    enforce(&scene, &report, None)?;
    let access = SceneAccess {
        lease,
        read_only: report["read_only"] == true,
        stale: report["stale_scene"]["canonical"]
            .as_str()
            .map(PathBuf::from),
    };
    Ok((
        ba_supervisor::paths::display_path(&scene.path()),
        report,
        access,
    ))
}

pub(super) fn loaded(ctx: &mut CommandContext<'_>, report: &Value) {
    let file = PathBuf::from(ctx.engine.file_path());
    ctx.state.loaded_source = report["blake3"]
        .as_str()
        .map(|hash| crate::state::LoadedSource {
            source: file.clone(),
            file,
            hash: hash.into(),
        });
}

fn active(ctx: &CommandContext<'_>) -> (PathBuf, Option<String>) {
    let file = PathBuf::from(ctx.engine.file_path());
    if let Some(source) = ctx.state.loaded_source.as_ref().filter(|s| s.file == file) {
        (source.source.clone(), Some(source.hash.clone()))
    } else {
        (file, None)
    }
}

pub(super) fn before_save(
    ctx: &CommandContext<'_>,
    path: &Path,
) -> Result<Option<(Save, PathBuf)>, CommandError> {
    if let Some(canonical) = &ctx.state.access.stale {
        return Err(error(format!(
            "stale scene: reopen {} before saving",
            canonical.display()
        )));
    }
    if ctx.state.access.read_only {
        return Err(error("read_only session: reopen for editing before saving"));
    }
    if ctx.state.staging_save {
        return Ok(None);
    }
    let Some(scene) = Scene::find(path).map_err(error)? else {
        return Ok(None);
    };
    ctx.state.inputs.verify_libraries()?;
    let dest = scene.path();
    let (origin, hash) = active(ctx);
    let save = scene
        .begin_save_for(
            &origin,
            hash.as_deref(),
            &ctx.state.session_id,
            ctx.state.access.lease.as_ref(),
        )
        .map_err(checkout_error)?;
    save.validate(&inputs(&dest, None).map_err(error)?)
        .map_err(error)?;
    Ok(Some((save, dest)))
}

pub(super) fn saved(
    ctx: &mut CommandContext<'_>,
    save: Option<(Save, PathBuf)>,
    copy: bool,
    result: &mut Value,
) {
    let Some((save, path)) = save else {
        if !copy && !ctx.state.staging_save {
            ctx.state.loaded_source = None;
            ctx.state.access = SceneAccess::default();
        }
        return;
    };
    // The .blend is already committed. Never report the save itself as
    // rolled back if publishing the independent sidecar failed.
    if !copy {
        ctx.state.access.lease = Some(save.checkout.clone());
    }
    match inputs(&path, None)
        .and_then(|refs| save.publish_as(&refs, copy).map_err(|e| format!("{e:#}")))
    {
        Ok(report) => {
            if !copy {
                loaded(ctx, &report);
                if let Some(source) = &mut ctx.state.loaded_source {
                    source.source = path;
                }
            }
            attach(result, report);
        }
        Err(e) => result["source_warnings"] = json!([{"reason":"lineage_not_recorded","detail":e}]),
    }
}

pub(super) struct Render {
    read_only: bool,
    policy: BakePolicy,
    scene: Scene,
    inputs: Inputs,
    report: Value,
}

impl Render {
    pub(super) fn before(
        ctx: &mut CommandContext<'_>,
        params: &Value,
        frames: impl FnOnce(&blender_sys::BlenderEngine) -> Result<Vec<i32>, CommandError>,
    ) -> Result<Option<Self>, CommandError> {
        let (path, hash) = active(ctx);
        let Some(scene) = Scene::find(&path).map_err(error)? else {
            return Ok(None);
        };
        let inputs = inputs(&scene.path(), Some(&frames(ctx.engine)?)).map_err(error)?;
        let mut report = scene.check(hash.as_deref(), Some(&inputs)).map_err(error)?;
        // The dispatcher's load receipts prove the live IDs are current.
        // A changed master makes the previous delivery stale, not this render.
        current_libraries(&mut report);
        let policy = BakePolicy::from(params);
        if policy == BakePolicy::Disabled
            && let Some(warnings) = report["source_warnings"].as_array_mut()
        {
            for warning in warnings.iter_mut().filter(|w| w["auto_bake"] == true) {
                warning["auto_bake"] = json!(false);
                warning["fix_hint"] = json!(
                    "Auto-bake is paused for this render. Restore the frames or enable auto_bake."
                );
            }
        }
        enforce(&scene, &report, None)?;
        if policy == BakePolicy::Automatic
            && !ctx.state.access.read_only
            && report.get("stale_scene").is_none()
            && let Some(warnings) = report["source_warnings"].as_array()
            && !warnings.iter().any(|w| {
                w["reason"] == "missing_library"
                    || (scene.strict && w["reason"] == "changed_library")
            })
        {
            let mut baked = vec![];
            let dirs: BTreeSet<_> = warnings
                .iter()
                .filter(|w| w["auto_bake"] == true)
                .filter_map(|w| w["path"].as_str())
                .collect();
            for dir in dirs {
                let Some(repair) = scene.repair(dir, &inputs).map_err(error)? else {
                    continue;
                };
                let start = std::time::Instant::now();
                let end = repair.end;
                let mut recipe = repair.config().clone();
                recipe["playback"] = json!("none");
                let dirs = super::fluid_gpu::CacheDirs {
                    bfluid_dir: Some(repair.destination().to_owned()),
                    repair: Some(repair.target(&scene)),
                    ..Default::default()
                };
                let result = super::fluid_gpu::run_gpu_fluid_bake(
                    ctx,
                    &[],
                    1,
                    i64::from(end),
                    &recipe,
                    true,
                    &dirs,
                )
                .map_err(|e| {
                    error(format!("auto-bake {dir}: {}", e.message)).with_details(report.clone())
                })?;
                let baked_sequence =
                    ba_fluid_gpu::sequence::Sequence::open(repair.destination()).map_err(error)?;
                for layer in baked_sequence.layers.keys() {
                    for frame in (1..=end as u32).step_by(baked_sequence.output.stride as usize) {
                        baked_sequence
                            .load(repair.destination(), *layer, frame)
                            .map_err(error)?;
                    }
                }
                repair.publish(&scene, &inputs).map_err(error)?;
                baked.push(json!({"cache_dir":dir,"frames":end,"elapsed_ms":start.elapsed().as_millis(),"bytes":result["gpu_fluid"]["bfluid"]["bytes"]}));
            }
            if !baked.is_empty() {
                report = scene.check(hash.as_deref(), Some(&inputs)).map_err(error)?;
                current_libraries(&mut report);
                report["auto_baked"] = json!(baked);
            }
        }
        if policy == BakePolicy::Blocking
            && report["source_warnings"]
                .as_array()
                .is_some_and(|warnings| {
                    warnings
                        .iter()
                        .any(|w| w["reason"].as_str().is_some_and(|s| s.contains("bfluid")))
                })
        {
            report["auto_bake_skipped"] = json!("blocking_preset");
            report["stale_dependencies"] = report["source_warnings"].clone();
        }
        enforce(&scene, &report, Some(policy))?;
        Ok(Some(Self {
            read_only: ctx.state.access.read_only,
            policy,
            scene,
            inputs,
            report,
        }))
    }

    pub(super) fn finish(self, result: &mut Value, complete: bool) -> Result<(), CommandError> {
        let hash = self.report["blake3"].as_str().unwrap_or_default();
        if !self.read_only && self.report.get("stale_scene").is_none() {
            self.scene.rendered(&self.inputs, hash).map_err(error)?;
            if complete && !self.inputs.libraries.is_empty() {
                self.scene
                    .refresh_libraries(&self.inputs, hash)
                    .map_err(error)?;
            }
        }
        let mut current = self
            .scene
            .check(Some(hash), Some(&self.inputs))
            .map_err(error)?;
        current_libraries(&mut current);
        enforce(&self.scene, &current, Some(self.policy))?;
        attach(result, self.report);
        attach(result, current);
        Ok(())
    }
}

fn current_libraries(report: &mut Value) {
    if let Some(warnings) = report
        .get_mut("source_warnings")
        .and_then(Value::as_array_mut)
    {
        warnings.retain(|issue| issue["reason"] != "changed_library");
        if warnings.is_empty() {
            report.as_object_mut().unwrap().remove("source_warnings");
        }
    }
}

#[cfg(test)]
#[test]
fn only_blocking_presets_skip_by_default() {
    for preset in ["wireframe", "workbench"] {
        assert_eq!(
            BakePolicy::from(&json!({"preset":preset})),
            BakePolicy::Blocking
        );
        assert_eq!(
            BakePolicy::from(&json!({"preset":preset,"auto_bake":true})),
            BakePolicy::Automatic
        );
    }
    for params in [
        json!({}),
        json!({"engine":"CYCLES"}),
        json!({"preset":"eevee_fast"}),
        json!({"preset":"scene"}),
    ] {
        assert_eq!(BakePolicy::from(&params), BakePolicy::Automatic);
    }
    assert_eq!(
        BakePolicy::from(&json!({"auto_bake":false})),
        BakePolicy::Disabled
    );
}
