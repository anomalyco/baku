//! Cloth baked with the garment engine: `method: "GARMENT"` of `cloth.solve` and `bake.physics`.
//!
//! All selected garments are one solve, so layers push each other both ways. The request's
//! order is the worn order, inner first. Around the solve everything is as for the layered
//! solver: which objects take part, their evaluated input and the point caches they get.

use super::super::{NativeContext, scene};
use super::colliders;
use super::sim::{self, CLOTH, Layer, Mesh, Outcome, Result, Selection, Timings, failed, ms};
use super::{COLLISION_SELF, Options, collides, pin_weights};
use ba_cloth_gpu::garment::{
    Body, Config, Garment, Material, Wind,
    cache::{Session, Shot, Track},
    measure,
};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::time::Instant;

/// Strain of a layer in the last frame.
pub(super) struct Solved(measure::Strain);

fn mesh_poses(engine: &NativeEngine, meshes: &[Mesh], tracks: &mut [Track]) -> Result<()> {
    for (mesh, track) in meshes.iter().zip(tracks) {
        let (local, world) = mesh.sample_local(engine)?;
        track
            .push(world, local)
            .map_err(|e| failed(format!("{}: {e}", mesh.name)))?;
    }
    Ok(())
}

fn check(options: &Options) -> Result<()> {
    let foreign = [
        ("relax_pins", options.relax_pins.is_some()),
        ("iterations", options.iterations.is_some()),
        ("self_distance", options.self_distance.is_some()),
        ("budget_mb", options.budget_mb.is_some()),
    ];
    if let Some((name, _)) = foreign.iter().find(|(_, given)| *given) {
        return Err(super::super::invalid(
            format!("'{name}' belongs to the layered solver, not to method GARMENT"),
            "Leave it out; the garment engine takes preset, substeps, wind and thickness.",
        ));
    }
    Ok(())
}

pub(super) fn solve(
    ctx: &mut NativeContext<'_>,
    selection: &Selection,
    options: &Options,
    start: i32,
    end: i32,
) -> Result<Outcome<Solved>> {
    check(options)?;
    let name = options.preset.as_deref().unwrap_or("cotton_poplin");
    let fabric = Material::named(name)
        .map_err(|e| super::super::invalid(e, "Name one of the garment fabrics."))?;
    sim::expose_inputs(ctx.engine, CLOTH, &selection.subjects)?;
    sim::seek(ctx.engine, start)?;
    let engine: &NativeEngine = ctx.engine;
    let mut contact = vec![];
    let mut self_collision = false;
    let mut cloth = vec![];
    let mut pins = vec![];
    for subject in &selection.subjects {
        contact.push(collides(engine, subject)?);
        let modifier = sim::modifier(engine, &subject.name, subject.modifier())?;
        let record = sim::value(engine, modifier, "reading a cloth modifier")?;
        let flags = record.follow("coll_parms").map_or(0, |c| c.int("flags"));
        self_collision |= flags & COLLISION_SELF != 0;
        let group = (record.follow("sim_parms")).map_or(0, |s| s.int("vgroup_mass"));
        let object = scene::object(engine, &subject.name)?;
        let group = sim::vertex_group(engine, object, group)?;
        let mesh = Mesh::simulated(engine, &subject.name, CLOTH)?;
        pins.push(pin_weights(engine, object, group, mesh.n)?);
        cloth.push(mesh);
    }
    let hit = contact.contains(&true);
    if hit && contact.contains(&false) {
        return Err(failed(
            "Garments that are solved together all collide or none does: check their Object Collisions",
        ));
    }
    let mut solid = vec![];
    let mut gaps = vec![];
    for name in selection.colliders.iter().filter(|_| hit) {
        if colliders::active(engine, name)? {
            colliders::validate(engine, name)?;
            solid.push(Mesh::read(engine, name)?);
            gaps.push(match options.thickness {
                Some(gap) => gap,
                None => colliders::thickness_outer(engine, name)?,
            });
        }
    }
    // A kept layer plays its cache and is a body of the others.
    for kept in &selection.kept {
        solid.push(Mesh::read(engine, &kept.name)?);
        gaps.push(options.thickness.unwrap_or(fabric.thickness));
    }

    let mut timings = Timings::default();
    let mut cloth_tracks = vec![Track::default(); cloth.len()];
    let mut solid_tracks = vec![Track::default(); solid.len()];
    for frame in start..=end {
        let begin = Instant::now();
        sim::seek(ctx.engine, frame)?;
        timings.evaluate_ms += ms(begin);
        let begin = Instant::now();
        for mesh in &solid {
            let shown = !selection.colliders.contains(&mesh.name)
                || colliders::active(ctx.engine, &mesh.name)?;
            if !shown {
                return Err(failed(format!(
                    "{}: method GARMENT needs a collider in every frame, it is hidden in {frame}",
                    mesh.name
                )));
            }
        }
        mesh_poses(ctx.engine, &cloth, &mut cloth_tracks)?;
        mesh_poses(ctx.engine, &solid, &mut solid_tracks)?;
        timings.inputs_ms += ms(begin);
    }
    let engine: &NativeEngine = ctx.engine;
    let faces = |mesh: &Mesh, track: &Track| {
        let mut faces = vec![];
        mesh.append(&mut faces, 0, track.mirrored());
        faces
    };
    let garments: Vec<Garment> = (cloth.iter().zip(&cloth_tracks).zip(&pins).enumerate())
        .map(|(layer, ((mesh, track), pins))| {
            let world = track.world(0);
            let mut g = Garment::new(&mesh.name, world, faces(mesh, track), fabric.clone());
            g.layer = layer as u32;
            g.pins = pins.clone();
            g
        })
        .collect();
    let bodies = (solid.iter().zip(&solid_tracks).zip(gaps))
        .map(|((mesh, track), gap)| Body {
            name: mesh.name.clone(),
            positions: track.world(0),
            triangles: faces(mesh, track),
            friction: 1.,
            gap,
        })
        .collect();
    let ruler = measure::Cloth::new(&garments).map_err(failed)?;
    let shot = Shot {
        config: Config {
            fps: scene::fps(engine) as f32,
            gravity: scene::gravity(engine),
            wind: Wind {
                velocity: options.wind.unwrap_or_default(),
                ..Default::default()
            },
            substeps: options.substeps,
            self_collision,
            ..Default::default()
        },
        garments,
        bodies,
        cloth: cloth_tracks,
        body: solid_tracks,
        settle: 0,
    };
    let mut session = Session::new(shot, None).map_err(failed)?;
    let mut layers: Vec<Layer<Option<Solved>>> = vec![];
    for ((subject, mesh), pins) in selection.subjects.iter().zip(cloth).zip(pins) {
        let rest = session.shot().cloth[layers.len()].world(0);
        layers.push(Layer::new(CLOTH, subject, mesh, None, hit, rest, pins));
    }
    for frame in 1..=(end - start) as u32 {
        if ctx.host.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Cloth bake cancelled",
            ));
        }
        let begin = Instant::now();
        let points = session.frame(frame).map_err(failed)?;
        let spent = ms(begin) / layers.len() as f64;
        let mut first = 0;
        for (layer, track) in layers.iter_mut().zip(&session.shot().cloth) {
            let own = points[first..first + layer.mesh.n].to_vec();
            first += layer.mesh.n;
            layer.store(own, track.world(frame));
            layer.ms += spent;
        }
    }
    let points = session.frame((end - start) as u32).map_err(failed)?;
    let mut first = 0;
    let layers = layers
        .into_iter()
        .map(|layer| {
            let count = layer.mesh.triangles.len();
            let own = first..first + count;
            first += count;
            let strain =
                measure::strain(&points, &ruler.triangles[own.clone()], &ruler.corners[own]);
            layer.with_solver(Solved(strain))
        })
        .collect();
    let mut bodies = colliders::Colliders::default();
    bodies.receipt = (solid.iter())
        .map(|m| json!({"object": m.name, "sampling": "EVALUATED", "vertices": m.n}))
        .collect();
    Ok(Outcome {
        layers,
        bodies,
        timings,
        bytes: 0,
        adapter: session.adapter().unwrap_or_default(),
    })
}

pub(super) fn metrics(layer: &Layer<Solved>) -> Value {
    let mut row = layer.metrics();
    let strain = &layer.solver.0;
    row.insert("method".into(), json!("GARMENT"));
    row.insert(
        "warp_strain".into(),
        json!([strain.warp.p01, strain.warp.p99]),
    );
    row.insert(
        "weft_strain".into(),
        json!([strain.weft.p01, strain.weft.p99]),
    );
    Value::Object(row)
}

#[cfg(test)]
mod tests {
    use super::super::super::testing;
    use super::super::sim::check;
    use super::*;

    #[test]
    fn both_layers_are_solved_together_and_play_back() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut session = check::saved_layers(dir.path());
        let params = json!({
            "objects": ["Inner", "Outer"], "frames": 6, "method": "GARMENT",
            "preset": "wool_suiting", "substeps": 10, "thickness": 0.002,
        });
        let result = session.run("cloth.solve", params.clone()).unwrap();
        testing::assert_contract("cloth.solve", &params, &result);
        assert_eq!(result["count"], 2);
        let rows = result["gpu_cloth"]["layers"].as_array().unwrap();
        assert_eq!((rows.len(), &rows[1]["method"]), (2, &json!("GARMENT")));
        assert_eq!(result["gpu_cloth"]["playback"], "point_cache");
        for name in ["Inner", "Outer"] {
            let frames = check::recorded_frames(&session.engine, CLOTH, name);
            assert_eq!(frames.len(), 6);
            assert!(
                check::distance(&frames[0], &frames[5]) > 0.01,
                "{name} did not move"
            );
            session.engine.frame_set(4).unwrap();
            let played = check::played(&session.engine, name);
            assert!(check::distance(&played, &frames[3]) < 1e-4, "{name}");
        }
        assert_eq!(rows[0]["max_pin_displacement_m"], 0.0);
    }

    #[test]
    fn options_of_the_other_solver_and_unknown_fabrics_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = check::saved_layers(dir.path());
        if !testing::gpu() {
            return;
        }
        for (extra, word) in [
            (json!({"iterations": 2}), "iterations"),
            (json!({"relax_pins": true}), "relax_pins"),
            (json!({"preset": "denim"}), "denim"),
        ] {
            let mut params = json!({"objects": ["Outer"], "frames": 2, "method": "GARMENT"});
            params
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let error = session.run("cloth.solve", params).unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{}", error.message);
            assert!(error.message.contains(word), "{}", error.message);
            assert!(check::cache_files(dir.path()).is_empty());
        }
    }
}
