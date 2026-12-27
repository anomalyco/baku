//! Host preflight facts must describe this exact request on its pinned scene.
//! They are not supplied by a client. Missing evidence for a stack, device,
//! pass, or frame takes the exact lane before any effect.
use ba_protocol::Request;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown Baku command: {0}")]
pub struct UnknownCommand(pub String);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    NativeCore,
    CompilerFallback { reason: Requirement },
}

/// Only the host can attest the full dependency closure for a split row.
/// A verified job includes every shot, output and explicit device policy.
#[derive(Default)]
pub struct Capabilities {
    pub verified: Option<Requirement>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requirement {
    Control,
    Lifecycle,
    NativeDocument,
    NativeSnapshot,
    StaticSchema,
    EvaluatedScene,
    MeshStack,
    SampledGeometry,
    BlenderEdit,
    NativeSolver,
    NativeBake,
    CyclesJob,
    AssetReader,
    AssetWriter,
    FilePixels,
    PureScript,
    NativeColumns,
}

use Requirement::*;

// A helper is an input to script preflight, never a standalone wire command.
const COMMANDS: &[(&str, Requirement)] = &[
    ("session.ping", Lifecycle),
    ("session.info", Lifecycle),
    ("session.shutdown", Control),
    ("session.reset", Lifecycle),
    ("session.open", NativeDocument),
    ("session.save", NativeDocument),
    ("snapshot.save", NativeSnapshot),
    ("snapshot.restore", NativeSnapshot),
    ("snapshot.diff", NativeSnapshot),
    ("config.get", Control),
    ("config.set", Control),
    ("job.list", Control),
    ("job.status", Control),
    ("job.wait", Control),
    ("job.cancel", Control),
    ("schema.search", StaticSchema),
    ("schema.describe", StaticSchema),
    ("scene.inspect", EvaluatedScene),
    ("scene.object_inspect", EvaluatedScene),
    ("scene.validate", EvaluatedScene),
    ("scene.lint", EvaluatedScene),
    ("scene.overlaps", EvaluatedScene),
    ("spatial.clearance", EvaluatedScene),
    ("spatial.section", EvaluatedScene),
    ("spatial.lasso", EvaluatedScene),
    ("camera.project", EvaluatedScene),
    ("camera.fit", EvaluatedScene),
    ("mesh.from_buffers", MeshStack),
    ("mesh.evaluate", MeshStack),
    ("mesh.compare", MeshStack),
    ("mesh.inspect", EvaluatedScene),
    ("mesh.sculpt_strokes", MeshStack),
    ("mesh.boolean", SampledGeometry),
    ("mesh.remesh", SampledGeometry),
    ("mesh.decimate", SampledGeometry),
    ("mesh.bmesh_ops", BlenderEdit),
    ("bake.physics", NativeSolver),
    ("bake.clear", NativeSolver),
    ("rigid.solve", NativeSolver),
    ("rigid.presets", Control),
    ("snow.solve", NativeSolver),
    ("bake.cycles", CyclesJob),
    ("bake.maps", NativeBake),
    ("bake.snow", NativeBake),
    ("render.frame", CyclesJob),
    ("render.contact_sheet", CyclesJob),
    ("render.sequence", CyclesJob),
    ("asset.catalog", AssetReader),
    ("asset.library", AssetReader),
    ("asset.load", AssetReader),
    ("asset.import", AssetReader),
    ("asset.export", AssetWriter),
    ("export.glb", AssetWriter),
    ("image.stats", FilePixels),
    ("image.diff", FilePixels),
    ("image.resize", FilePixels),
    ("image.save", FilePixels),
    ("texture.extract", FilePixels),
    ("texture.delight", FilePixels),
    ("texture.project", FilePixels),
    ("anim.clip.set_length", BlenderEdit),
    ("anim.clip.set_loop", BlenderEdit),
    ("anim.fullbody_ik", BlenderEdit),
    ("anim.keys.delete", BlenderEdit),
    ("anim.keys.list", BlenderEdit),
    ("anim.keys.set", BlenderEdit),
    ("anim.track.add", BlenderEdit),
    ("mocap.apply_bmot", BlenderEdit),
    ("mocap.export_bmot", AssetWriter),
    ("mocap.import_bvh", AssetReader),
    ("mocap.import_smpl", AssetReader),
    ("mocap.info", EvaluatedScene),
    ("rig.check_poke_through", EvaluatedScene),
    ("rig.reduce_game_rig", BlenderEdit),
    ("rig.transfer_weights", BlenderEdit),
    ("program.run", PureScript),
];

const HELPERS: &[(&str, Requirement)] = &[
    ("bulk.mesh_upload", NativeColumns),
    ("bulk.mesh_read", NativeColumns),
    ("bulk.mesh_distance", NativeColumns),
    ("bulk.vertex_groups", NativeColumns),
    ("bulk.vertex_group_weights", NativeColumns),
    ("cloth.presets", Control),
    ("softbody.presets", Control),
    ("cloth.solve", NativeSolver),
    ("softbody.solve", NativeSolver),
];

fn lookup(table: &[(&str, Requirement)], name: &str) -> Result<Requirement, UnknownCommand> {
    table
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, v)| *v)
        .ok_or_else(|| UnknownCommand(name.into()))
}

pub fn helper(name: &str, caps: &Capabilities) -> Result<Route, UnknownCommand> {
    let reason = lookup(HELPERS, name)?;
    Ok(if reason == Control || caps.verified == Some(reason) {
        Route::NativeCore
    } else {
        Route::CompilerFallback { reason }
    })
}

pub fn classify(request: &Request, caps: &Capabilities) -> Result<Route, UnknownCommand> {
    let reason = lookup(COMMANDS, &request.cmd)?;
    let p = &request.params;
    // Explicit legacy effects override even an optimistic host preflight.
    // Merely naming CYCLES or providing a path proves no parity.
    let blocked = match reason {
        Control => return Ok(Route::NativeCore),
        BlenderEdit => true,
        Lifecycle => p["digest"] == true || p["producer"] == true,
        NativeDocument => {
            !p["path"].as_str().is_some_and(|s| {
                s.ends_with(".bsg1") || s.to_ascii_lowercase().ends_with(".blend")
            })
        }
        EvaluatedScene => p["rig"] == true,
        CyclesJob => {
            (!p["engine"].is_null() && p["engine"] != "CYCLES")
                || (!p["preset"].is_null() && p["preset"] != "scene")
                || p["compositor"] == true
        }
        AssetReader => p["path"]
            .as_str()
            .is_some_and(|s| s.to_ascii_lowercase().ends_with(".blend")),
        PureScript => true,
        _ => false,
    };
    Ok(
        if !blocked && caps.verified == Some(reason) && p.is_object() {
            Route::NativeCore
        } else {
            Route::CompilerFallback { reason }
        },
    )
}

pub(crate) fn render(name: &str) -> bool {
    lookup(COMMANDS, name) == Ok(CyclesJob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_spec::specs;
    use serde_json::json;

    #[test]
    fn exact_registry() {
        for (rows, specs, count) in [
            (COMMANDS, specs::all_specs(), 75),
            (HELPERS, specs::script_functions(), 9),
        ] {
            let mut registered: Vec<_> = specs.iter().map(|s| s.name.as_str()).collect();
            let mut mapped: Vec<_> = rows.iter().map(|r| r.0).collect();
            registered.sort_unstable();
            mapped.sort_unstable();
            mapped.dedup();
            assert_eq!(rows.len(), count);
            assert_eq!(mapped.len(), count);
            assert_eq!(registered, mapped);
        }
        for (name, _) in COMMANDS {
            assert!(classify(&Request::new(*name, json!({})), &Capabilities::default()).is_ok());
        }
        for (name, _) in HELPERS {
            assert!(helper(name, &Capabilities::default()).is_ok());
            assert!(classify(&Request::new(*name, json!({})), &Capabilities::default()).is_err());
        }
    }

    #[test]
    fn exact_effects_win() {
        for (name, params, reason) in [
            (
                "session.open",
                json!({"path":"a.fbx"}),
                NativeDocument,
            ),
            ("session.info", json!({"digest":true}), Lifecycle),
            ("scene.lint", json!({"rig":true}), EvaluatedScene),
            ("render.frame", json!({"engine":"BLENDER_EEVEE"}), CyclesJob),
            ("mesh.bmesh_ops", json!({}), BlenderEdit),
        ] {
            let req = Request::new(name, params);
            assert_eq!(
                classify(
                    &req,
                    &Capabilities {
                        verified: Some(reason)
                    }
                ),
                Ok(Route::CompilerFallback { reason })
            );
        }
        let req = Request::new("render.frame", json!({"engine":"CYCLES"}));
        assert_eq!(
            classify(&req, &Capabilities::default()),
            Ok(Route::CompilerFallback { reason: CyclesJob })
        );
        assert_eq!(
            classify(
                &req,
                &Capabilities {
                    verified: Some(CyclesJob)
                }
            ),
            Ok(Route::NativeCore)
        );
    }
}
