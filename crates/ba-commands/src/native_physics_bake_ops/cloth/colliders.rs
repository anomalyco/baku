//! Collision objects of a cloth or soft-body bake. Each collider keeps one GPU buffer that every
//! layer's solver reads; its world positions are uploaded from the evaluated scene once per
//! frame, so animation, rigs and authored modifiers all reach the solver.

use super::super::scene;
use super::sim::{self, Mesh, Result, failed, ms};
use ba_cloth_gpu::{Collider, Face, Point};
use ba_core::dom::NativeEngine;
use serde_json::{Value, json};
use std::time::Instant;

/// Outer collision thickness of an object without collision settings.
const DEFAULT_THICKNESS_OUTER: f32 = 0.02;

#[derive(Default)]
pub(crate) struct Colliders {
    tracks: Vec<Mesh>,
    pub sources: Vec<Collider>,
    /// One row per collider: its object, vertex count and how it is sampled.
    pub receipt: Vec<Value>,
    pub bytes: u64,
    /// The largest outer thickness of any collider, in metres.
    pub margin: f32,
    setup_ms: f64,
    submit_ms: f64,
    reads: usize,
}

/// Whether `name` collides at all: it is shown in the viewport and has a collision modifier
/// that is.
pub(crate) fn active(engine: &NativeEngine, name: &str) -> Result<bool> {
    let object = scene::object(engine, name)?;
    let hidden = engine
        .get_json(object, "hide_viewport")
        .map_err(|error| scene::shim("reading an object's visibility", error))?;
    if hidden.as_bool() == Some(true) {
        return Ok(false);
    }
    Ok(scene::modifiers(engine, object)?
        .iter()
        .any(|modifier| modifier.kind == "COLLISION" && modifier.show_viewport))
}

/// Fail-closed validation of an active collider's modifier stack. Every active non-COLLISION
/// modifier must be supported by the native evaluator (`sim::input_supported`) and must not
/// decline in `mesh_stack_decline`, preventing silent fallback to unposed/raw geometry.
pub(crate) fn validate(engine: &NativeEngine, name: &str) -> Result<()> {
    let object = scene::object(engine, name)?;
    let modifiers = scene::modifiers(engine, object)?;
    let mut position = 0usize;
    for m in &modifiers {
        if m.kind == "COLLISION" {
            continue;
        }
        if !m.show_viewport && !m.show_render {
            continue;
        }
        if m.show_viewport && !m.show_render {
            return Err(failed(format!(
                "{name}: collider modifier '{}' ({}) is enabled in viewport but disabled for render",
                m.name, m.kind
            ))
            .with_hint(
                "Enable show_render on the collider modifier or apply/remove it so the native evaluator deforms the collider.",
            ));
        }
        if !sim::input_supported(engine, m, position)? {
            return Err(failed(format!(
                "{name}: unsupported collider modifier '{}' ({}) cannot be evaluated natively and would fall back to unposed geometry",
                m.name, m.kind
            ))
            .with_hint(
                "Apply, bake, or remove the unsupported collider modifier (such as bone-envelope or secondary ARMATURE, HOOK, SURFACE_DEFORM, or LATTICE) before solving.",
            ));
        }
        position += 1;
    }
    if let Some(ba_core::dom::StackDecline::Modifier {
        name: mod_name,
        kind,
        ..
    }) = engine
        .mesh_stack_decline(object)
        .map_err(|error| scene::shim("checking collider modifier stack", error))?
    {
        return Err(failed(format!(
            "{name}: collider modifier '{mod_name}' ({kind}) could not be evaluated natively"
        ))
        .with_hint("Apply, bake, or remove the unsupported collider modifier before solving."));
    }
    Ok(())
}

pub(crate) fn thickness_outer(engine: &NativeEngine, name: &str) -> Result<f32> {
    let object = scene::object(engine, name)?;
    let settings = sim::value(engine, object, "reading collision settings")?.follow("pd");
    Ok(settings.map_or(DEFAULT_THICKNESS_OUTER, |settings| {
        settings.float("pdef_sboft")
    }))
}

impl Colliders {
    /// Allocate a collider for each active object in `objects` at the current frame and upload
    /// its first pose. The colliders' triangles are appended to `faces`, and one position slot
    /// per vertex to `positions`; with `classify_shells` the slots hold the current world
    /// positions, which a cloth solver uses to tell closed shells from open surfaces.
    pub(crate) fn read(
        engine: &NativeEngine,
        objects: &[String],
        positions: &mut Vec<Point>,
        faces: &mut Vec<Face>,
        budget_mb: Option<u32>,
        classify_shells: bool,
    ) -> Result<Self> {
        let begin = Instant::now();
        let budget = u64::from(budget_mb.unwrap_or(512).min(2048)) << 20;
        let mut result = Self::default();
        for name in objects {
            if !active(engine, name)? {
                continue;
            }
            validate(engine, name)?;
            let mesh = Mesh::read(engine, name)?;
            if mesh.n == 0 || mesh.triangles.is_empty() {
                continue;
            }
            result.margin = result.margin.max(thickness_outer(engine, name)?);
            let first = positions.len();
            mesh.append(faces, first, false);
            let mirrored = classify_shells && mesh.sample(engine, positions)?.determinant() < 0.;
            let remaining = budget.saturating_sub(result.bytes);
            let source = Collider::new(mesh.n, None, remaining).map_err(failed)?;
            // The solver corrects reflected winding while it runs. Undo the reflection for the
            // shell classification only.
            if mirrored {
                for point in &mut positions[first..] {
                    point[0] = -point[0];
                }
            }
            positions.resize(first + mesh.n, [0.; 3]);
            result.bytes += source.bytes();
            result.receipt.push(json!({
                "object": name,
                "sampling": "EVALUATED",
                "reason": "collider stacks are evaluated by the scene engine",
                "vertices": mesh.n,
            }));
            result.sources.push(source);
            result.tracks.push(mesh);
        }
        result.setup_ms = ms(begin);
        result.sample(engine)?;
        Ok(result)
    }

    /// Upload every collider's pose at the current frame.
    pub(crate) fn sample(&mut self, engine: &NativeEngine) -> Result<()> {
        for (mesh, source) in self.tracks.iter().zip(&mut self.sources) {
            let begin = Instant::now();
            if !active(engine, &mesh.name)? {
                source.hide().map_err(failed)?;
                self.submit_ms += ms(begin);
                continue;
            }
            let (local, world) = mesh.sample_local(engine)?;
            source.upload(&local, world, true).map_err(failed)?;
            self.reads += 1;
            self.submit_ms += ms(begin);
        }
        Ok(())
    }

    pub(crate) fn statistics(&self) -> Value {
        json!({
            "gpu": 0, "muted_stacks": 0, "cpu_fallback": self.tracks.len(),
            "cpu_mesh_reads": self.reads, "setup_ms": self.setup_ms, "pose_capture_ms": 0.,
            "gpu_submit_ms": 0., "fallback_ms": self.submit_ms,
            "allocated_bytes": self.bytes, "total_ms": self.setup_ms + self.submit_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::{Kind, ResetSpec};

    fn scene_with_collider() -> (NativeEngine, ba_core::dom::Handle) {
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine.create_modifier(cube, "COLLISION", "Collision").unwrap();
        (engine, cube)
    }

    #[test]
    fn plain_collider_validates() {
        let (engine, _) = scene_with_collider();
        assert!(validate(&engine, "Cube").is_ok());
    }

    #[test]
    fn unsupported_collider_modifiers_fail_closed() {
        for kind in ["HOOK", "SURFACE_DEFORM", "LATTICE"] {
            let (mut engine, cube) = scene_with_collider();
            engine.create_modifier(cube, kind, "BadMod").unwrap();
            let err = validate(&engine, "Cube").unwrap_err();
            assert!(
                err.message.contains(kind),
                "expected {kind} in error: {}",
                err.message
            );
        }
    }

    #[test]
    fn bone_envelope_and_second_armature_colliders_fail_closed() {
        let (mut engine, cube) = scene_with_collider();
        let arm_data = engine.create(Kind::Armature, "Rig").unwrap();
        let rig = engine.create_object("Rig", Some(arm_data)).unwrap();
        let m1 = engine.create_modifier(cube, "ARMATURE", "Arm1").unwrap();
        engine.set_ptr(m1, "object", Some(rig)).unwrap();
        // Leading vertex-group ARMATURE without envelopes is supported.
        assert!(validate(&engine, "Cube").is_ok());

        // Enabling bone envelopes must fail closed.
        engine.set_bool(m1, "use_bone_envelopes", true).unwrap();
        let env_err = validate(&engine, "Cube").unwrap_err();
        assert!(
            env_err.message.contains("ARMATURE"),
            "expected ARMATURE error for bone envelopes: {}",
            env_err.message
        );
        engine.set_bool(m1, "use_bone_envelopes", false).unwrap();
        assert!(validate(&engine, "Cube").is_ok());

        // Adding a second active ARMATURE modifier must fail closed.
        let m2 = engine.create_modifier(cube, "ARMATURE", "Arm2").unwrap();
        engine.set_ptr(m2, "object", Some(rig)).unwrap();
        let second_err = validate(&engine, "Cube").unwrap_err();
        assert!(
            second_err.message.contains("ARMATURE"),
            "expected ARMATURE error for 2nd armature: {}",
            second_err.message
        );
    }
}
