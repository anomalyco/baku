//! `hair.solve` drives a mesh carrier whose points are consecutive root-to-tip guides.
//! The GPU integrates in world space and the PC2 track stores carrier-local coordinates.
//! A relative mesh-cache modifier lets both the document and a saved copy play the take.

use super::{NativeContext, invalid, scene, state};
use ba_hair_gpu::{Guide, MAX_GUIDES, POINTS, PointCache, Pose, SEGMENTS, Settings, Solver};
use ba_protocol::{CommandError, ErrorCode};
use glam::Mat4;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    object: String,
    frames: u32,
    frame_start: Option<i32>,
    #[serde(default)]
    wind: [f32; 3],
    #[serde(default)]
    spheres: Vec<[f32; 4]>,
    substeps: Option<u32>,
    iterations: Option<u32>,
}

const MODIFIER: &str = "BA Hair Guides";

fn failed(error: impl std::fmt::Display) -> CommandError {
    state(
        format!("Hair bake: {error}"),
        "Check the carrier, GPU adapter and writable document folder.",
    )
}

/// A translation and rotation only. Stretching the attachment would alter the rest lengths.
fn pose(matrix: Mat4, request: &Request) -> Result<Pose, CommandError> {
    if !matrix.is_finite() || (matrix.determinant() - 1.).abs() > 1e-4 {
        return Err(failed("apply carrier scale before solving"));
    }
    let (_, rotation, origin) = matrix.to_scale_rotation_translation();
    if !matrix.abs_diff_eq(Mat4::from_rotation_translation(rotation, origin), 1e-4) {
        return Err(failed("guide motion must be rigid"));
    }
    let pose = Pose {
        origin: origin.to_array(),
        rotation: rotation.to_array(),
        wind: request.wind,
        spheres: request.spheres.clone(),
    };
    pose.validate().map_err(failed)?;
    Ok(pose)
}

pub fn handle_solve(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let request: Request = serde_json::from_value(params.clone()).map_err(|e| {
        invalid(
            format!("Invalid hair.solve request: {e}"),
            "Pass a guide mesh object and frames: 1..10000.",
        )
    })?;
    let start = request.frame_start.unwrap_or(ctx.engine.frame());
    let end = i64::from(start) + i64::from(request.frames) - 1;
    if !(1..=10000).contains(&request.frames) || start < -1048574 || end > 1048574 {
        return Err(invalid(
            "Invalid hair frame range",
            "Use 1..10000 frames within the scene limits.",
        ));
    }
    let name = &request.object;
    let object = scene::object(ctx.engine, name)?;
    let mesh = ctx.engine.mesh_geometry(object)?;
    let (blocks, tail) = mesh.positions.as_chunks::<POINTS>();
    if blocks.is_empty()
        || !tail.is_empty()
        || blocks.len() > MAX_GUIDES
        || !mesh.corner_verts.is_empty()
    {
        return Err(failed(format!(
            "a carrier needs 1..{MAX_GUIDES} guides of {POINTS} points each and no faces"
        )));
    }
    if mesh.positions.len() * request.frames as usize > 40_000_000 {
        return Err(failed("guide playback exceeds 40M point samples"));
    }
    if !ctx.engine.modifiers(object)?.is_empty() || ctx.hooks.is_installed(name) {
        return Err(failed("use a carrier without modifiers or resident stacks"));
    }
    let path = ctx.engine.file_path();
    let parent = Path::new(&path)
        .parent()
        .ok_or_else(|| failed("save the document first"))?;
    let directory = ctx.host.resolve(
        if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        },
        true,
    )?;
    let guides = blocks
        .iter()
        .map(|points| Guide {
            points: *points,
            roll: [0.; SEGMENTS],
        })
        .collect::<Vec<_>>();
    for guide in &guides {
        guide.validate().map_err(failed)?;
    }
    let mut settings = Settings {
        fps: scene::fps(ctx.engine) as f32,
        gravity: scene::gravity(ctx.engine),
        ..Default::default()
    };
    if let Some(n) = request.substeps {
        settings.substeps = n;
    }
    if let Some(n) = request.iterations {
        settings.iterations = n;
    }
    settings.validate().map_err(failed)?;
    if !ctx.host.gpu_enabled() {
        return Err(failed("GPU disabled"));
    }
    let frames: Vec<_> = (i64::from(start)..=end).collect();
    let poses = scene::at_frames(ctx.engine, &frames, |engine, _| {
        let m = super::xform::to_glam(scene::world_matrix(engine, object)?).as_mat4();
        pose(m, &request)
    })?;
    let slot = ctx.host.gpu_slot()?;
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(failed)?;
    let mut solver =
        Solver::new(&gpu.device, &gpu.queue, &guides, &poses[0], settings).map_err(failed)?;
    let mut cache = PointCache::new(Vec::new(), guides.len(), request.frames).map_err(failed)?;
    cache.write_frame(&mesh.positions).map_err(failed)?;
    for p in &poses[1..] {
        if ctx.host.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "Hair solve cancelled",
            ));
        }
        let frame = solver.advance(p).map_err(failed)?;
        let points = frame
            .vertices
            .iter()
            .map(|&[x, y, z, _]| p.local_point([x, y, z]))
            .collect::<Vec<_>>();
        cache.write_frame(&points).map_err(failed)?;
    }
    drop(solver);
    drop(gpu);
    drop(slot);
    let data = cache.finish().map_err(failed)?;
    let filename = format!("ba-hair-{}.pc2", blake3::hash(&data).to_hex());
    let target = directory.join(&filename);
    if ctx.host.resolve(&target, true)? != target
        || std::fs::symlink_metadata(&target).is_ok_and(|meta| !meta.is_file())
    {
        return Err(failed("the PC2 destination must be a regular file"));
    }
    let publish = !target.try_exists().map_err(failed)?;
    if !publish
        && (std::fs::metadata(&target).map_err(failed)?.len() != data.len() as u64
            || std::fs::read(&target).map_err(failed)? != data)
    {
        return Err(failed(
            "an existing cache at the target path has different contents",
        ));
    }
    let modifier = ctx.engine.create_modifier(object, "MESH_CACHE", MODIFIER)?;
    let mut patches = ctx.engine.field_edits();
    let value = ctx.engine.value(modifier)?;
    let field = |key| {
        value
            .field(key)
            .ok_or_else(|| failed(format!("missing mesh-cache field {key}")))
    };
    patches.text(field("filepath")?, &format!("//{filename}"))?;
    for (key, v) in [
        ("type", 2),
        ("interp", 1),
        ("forward_axis", 1),
        ("up_axis", 2),
    ] {
        patches.int(field(key)?, v)?;
    }
    for (key, v) in [
        ("frame_start", start as f32),
        ("frame_scale", 1.),
        ("factor", 1.),
    ] {
        patches.float(field(key)?, v)?;
    }
    if publish {
        ctx.host.before_write(&target)?;
        let result = (|| {
            use std::io::Write;
            let mut temp = tempfile::NamedTempFile::new_in(&directory).map_err(failed)?;
            temp.write_all(&data).map_err(failed)?;
            let file = temp.persist_noclobber(&target).map_err(failed)?;
            drop(file);
            let result = ctx.engine.apply_fields(patches).map_err(CommandError::from);
            if result.is_err() {
                let _ = std::fs::remove_file(&target);
            }
            result
        })();
        ctx.host.after_write(&target);
        result?;
    } else {
        ctx.engine.apply_fields(patches)?;
    }
    Ok(
        json!({"object": name, "path":target,"guides":guides.len(),"frames":request.frames,"frame_start":start,"frame_end":end}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_physics_bake_ops::testing;
    use glam::Vec3;
    #[test]
    fn a_guide_take_follows_its_root_and_reopens() {
        if !testing::gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut engine = testing::factory();
        let rest: Vec<_> = (0..POINTS)
            .map(|i| Vec3::new(i as f32 * 0.01, 0., 0.).to_array())
            .collect();
        engine
            .mesh_upload("Guides", rest.as_flattened(), &[], &[], false)
            .unwrap();
        let path = dir.path().join("guides.blend");
        engine.save(&path).unwrap();
        let mut session = testing::Session::rooted(engine, dir.path());
        let result = session
            .run(
                "hair.solve",
                json!({"object":"Guides","frames":4,"frame_start":2}),
            )
            .unwrap();
        let data = std::fs::read(result["path"].as_str().unwrap()).unwrap();
        let expected = ba_blend::mesh::cache::pc2_positions(&data, POINTS, 1, 3., 24., 0).unwrap();
        assert!(Vec3::from(expected[0]).length() < 1e-5);
        assert!(expected[SEGMENTS][2] < 0.);
        session.engine.save(&path).unwrap();
        let mut reopened = super::super::NativeEngine::open(path).unwrap();
        for (frame, points) in [(2, rest), (5, expected)] {
            reopened.frame_set(frame).unwrap();
            assert_eq!(
                reopened.evaluated_mesh_named("Guides").unwrap().positions,
                points
            );
        }
    }
}
