//! Bridge to the edit project's source guard during rendering.
use crate::CommandContext;
use ba_core::dom::NativeEngine;
use ba_edit::lineage::{Fluid, Inputs, Scene};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const CACHE_PATH_KEYS: [&str; 5] = [
    "baku_fluid_sequence_dir",
    "baku_fluid_path",
    "baku_fluid_bfluid_dir",
    "baku_fluid_dir",
    "baku_fluid_sequence_path",
];

pub(super) fn error(err: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, format!("Edit source: {err:#}")).with_hint(
        "Use session.open --path SHOT_ID or ba edit verify to check the project's sources.",
    )
}

#[cfg(feature = "farm")]
pub(super) fn local(
    engine: &NativeEngine,
    params: &Value,
) -> Result<Option<crate::render_export::fluids::Local>, CommandError> {
    if BakePolicy::from(params) == BakePolicy::Blocking
        || Scene::find(Path::new(&engine.file_path()))
            .map_err(error)?
            .is_none()
    {
        return crate::render_export::fluids::Local::discover_sim_only(engine).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Baku simulation playback: {e:#}"),
            )
        });
    }
    crate::render_export::fluids::Local::discover(engine).map_err(error)
}

fn inputs(engine: &NativeEngine, path: &Path, requested: Option<&[i32]>) -> Result<Inputs, String> {
    let mut inputs = Inputs::default();
    let base = path.parent().ok_or("missing scene directory")?;
    let live = engine.file_path();
    let owner = if live.is_empty() {
        path
    } else {
        Path::new(&live)
    };
    let owner_base = owner.parent().unwrap_or(base);
    let file = engine.document();
    for lib in file.ids("LI") {
        if lib.ptr("packedfile") != 0 {
            continue;
        }
        let raw = {
            let fp = lib.string("filepath");
            if fp.is_empty() { lib.string("name") } else { fp }
        };
        if raw.is_empty() {
            continue;
        }
        let resolved = if let Some(rel) = raw.strip_prefix("//") {
            crate::normalize_path(&owner_base.join(rel))
        } else {
            crate::normalize_path(Path::new(raw))
        };
        inputs.libraries.push(resolved);
    }
    let scene_range = engine
        .active_scene()
        .ok()
        .and_then(|h| engine.value(h).ok())
        .map(|s| (s.int("r.sfra") as i32, s.int("r.efra") as i32))
        .unwrap_or((1, 250));
    for handle in engine.items(ba_core::dom::Kind::Object) {
        let Ok(ob) = engine.value(handle) else {
            continue;
        };
        let ty = ob.int("type");
        if ty != 1 && ty != 28 {
            continue;
        }
        let prop = |key: &str| {
            engine
                .idprop_get(handle, key)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .filter(|s| !s.is_empty())
        };
        let Some(raw) = CACHE_PATH_KEYS.iter().find_map(|k| prop(k)) else {
            continue;
        };
        let spray = ty == 28 || matches!(prop("baku_fluid_layer").as_deref(), Some("spray" | "foam" | "pointcloud"));
        let frames = match prop("baku_fluid_frames") {
            Some(raw_map) => {
                let map = serde_json::from_str::<Vec<i32>>(&raw_map)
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
            None => (scene_range.0..=scene_range.1).collect(),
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

fn attach(result: &mut Value, report: Value) {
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
            true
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

fn active(ctx: &CommandContext<'_>) -> (PathBuf, Option<String>) {
    let file = PathBuf::from(ctx.engine.file_path());
    if let Some(source) = ctx.state.loaded_source.as_ref().filter(|s| s.file == file) {
        (source.source.clone(), Some(source.hash.clone()))
    } else {
        (file, None)
    }
}

pub(super) struct Render {
    read_only: bool,
    policy: BakePolicy,
    scene: Scene,
    inputs: Inputs,
    report: Value,
    receipts: BTreeMap<PathBuf, Option<String>>,
}

impl Render {
    pub(super) fn before(
        ctx: &mut CommandContext<'_>,
        params: &Value,
        frames: impl FnOnce(&NativeEngine) -> Result<Vec<i32>, CommandError>,
    ) -> Result<Option<Self>, CommandError> {
        let (path, hash) = active(ctx);
        let Some(scene) = Scene::find(&path).map_err(error)? else {
            return Ok(None);
        };
        let requested = frames(ctx.engine)?;
        let inputs = inputs(ctx.engine, &scene.path(), Some(&requested)).map_err(error)?;
        let receipts = ctx.state.inputs.library_receipts().clone();
        let mut report = scene
            .check_render(hash.as_deref(), &inputs, &receipts)
            .map_err(error)?;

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
            receipts,
            scene,
            inputs,
            report,
        }))
    }

    pub(super) fn finish(self, result: &mut Value, complete: bool) -> Result<(), CommandError> {
        let hash = self.report["blake3"].as_str().unwrap_or_default();
        let current = self
            .scene
            .check_render(Some(hash), &self.inputs, &self.receipts)
            .map_err(error)?;
        enforce(&self.scene, &current, Some(self.policy))?;
        if !self.read_only
            && self.report.get("stale_scene").is_none()
            && current.get("stale_scene").is_none()
        {
            self.scene.rendered(&self.inputs, hash).map_err(error)?;
            if complete && !self.inputs.libraries.is_empty() {
                self.scene
                    .refresh_libraries(&self.inputs, hash, &self.receipts)
                    .map_err(error)?;
            }
        }
        attach(result, self.report);
        attach(result, current);
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn only_blocking_presets_skip_by_default() {
    for preset in ["wireframe", "workbench"] {
        assert_eq!(
            BakePolicy::from(&json!({"preset": preset})),
            BakePolicy::Blocking
        );
        assert_eq!(
            BakePolicy::from(&json!({"preset": preset, "auto_bake": true})),
            BakePolicy::Automatic
        );
    }
    for params in [
        json!({}),
        json!({"engine": "CYCLES"}),
        json!({"preset": "eevee_fast"}),
        json!({"preset": "scene"}),
    ] {
        assert_eq!(BakePolicy::from(&params), BakePolicy::Automatic);
    }
    assert_eq!(
        BakePolicy::from(&json!({"auto_bake": false})),
        BakePolicy::Disabled
    );
}