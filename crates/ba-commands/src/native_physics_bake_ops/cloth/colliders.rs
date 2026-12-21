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
fn active(engine: &NativeEngine, name: &str) -> Result<bool> {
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

fn thickness_outer(engine: &NativeEngine, name: &str) -> Result<f32> {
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
