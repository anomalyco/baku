//! Optional private-scene diagnostic. Only object counts, timings and
//! aggregate errors are printed. Run with BA_EVAL_SCENE set to a .blend.
use super::*;
use ba_eval_gpu::Evaluator;
use std::time::{Duration, Instant};

#[test]
#[ignore = "needs Blender, hardware compute and BA_EVAL_SCENE"]
fn scene_batch() -> Result<()> {
    let engine = blender_sys::BlenderEngine::init_default(false).map_err(|e| e.message)?;
    engine
        .file_open_copy(std::env::var("BA_EVAL_SCENE").unwrap())
        .map_err(|e| e.message)?;
    let _handles = crate::handlers::asset::Handles::acquire()?;
    let context = R::context()?;
    let scene = context.ptr("scene")?;
    let start = scene.int("frame_start")?;
    scene.frame_set(start, 0.)?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let mut candidates = Vec::new();
    let mut skipped = 0;
    let mut types = std::collections::BTreeMap::new();
    for obj in scene.ptr("objects")?.items()? {
        if obj.string("type")? != "MESH" {
            continue;
        }
        let mut enabled = vec![];
        for m in obj.ptr("modifiers")?.items()? {
            if m.boolean("show_viewport")? {
                enabled.push(m.string("type")?);
            }
        }
        if !enabled
            .iter()
            .any(|t| matches!(t.as_str(), "ARMATURE" | "SUBSURF" | "WEIGHTED_NORMAL"))
        {
            continue;
        }
        let Ok(Stack {
            modifiers,
            bindings,
            ..
        }) = stack(obj, graph, Mode::Evaluate)
        else {
            skipped += 1;
            continue;
        };
        if modifiers.is_empty()
            || obj.opt("animation_data")?.is_some()
            || modifiers
                .iter()
                .any(|m| matches!(m, Modifier::Shrinkwrap { .. }))
        {
            skipped += 1;
            continue;
        }
        let mesh = geometry(obj.ptr("data")?)?;
        if Evaluator::new(&mesh, &modifiers, 1, DEFAULT_BUDGET).is_err() {
            skipped += 1;
            continue;
        }
        for ty in enabled {
            *types.entry(ty).or_insert(0) += 1;
        }
        candidates.push((obj, mesh, modifiers, bindings));
    }
    println!(
        "eligible={} skipped={skipped} types={types:?}",
        candidates.len()
    );
    assert!(!candidates.is_empty());
    let mut cpu = Duration::ZERO;
    let mut samples = Vec::new();
    for f in 0..30 {
        let begin = Instant::now();
        scene.frame_set(start + f, 0.)?;
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        for (obj, ..) in &candidates {
            let eval = obj.call("evaluated_get", &[graph])?;
            let data = eval.evaluated_mesh(graph)?;
            std::hint::black_box(data.ptr("vertices")?.len()?);
            eval.invoke("to_mesh_clear")?;
        }
        cpu += begin.elapsed();
        for (obj, _, modifiers, bindings) in &mut candidates {
            if f == 0 {
                samples.push(
                    obj.call("evaluated_get", &[graph])?
                        .ptr("data")?
                        .ptr("vertices")?
                        .floats("co", 3)?,
                );
            } else {
                for (index, binding) in bindings {
                    if let Modifier::Armature {
                        poses, rig_to_mesh, ..
                    } = &mut modifiers[*index]
                    {
                        let (palette, space) = binding.palette(*obj, graph)?;
                        poses.push(palette);
                        rig_to_mesh.push(space);
                    }
                }
            }
        }
    }
    println!("CPU 30 frames {cpu:?}");
    let mut single = Duration::ZERO;
    let mut batch = Duration::ZERO;
    let mut setup = Duration::ZERO;
    let mut max_mm = 0f32;
    let mut rejected = 0;
    for ((_, mesh, modifiers, _), sample) in candidates.into_iter().zip(samples) {
        let now = Instant::now();
        let Ok(mut multi) = Evaluator::new(&mesh, &modifiers, 30, DEFAULT_BUDGET) else {
            rejected += 1;
            continue;
        };
        setup += now.elapsed();
        let now = Instant::now();
        let out = multi.run().map_err(|e| e.to_string())?;
        batch += now.elapsed();
        if out.positions.len() / 30 * 3 != sample.len() {
            rejected += 1;
            continue;
        }
        for (&p, &q) in out.positions.iter().zip(sample.as_chunks::<3>().0) {
            max_mm = max_mm.max(Vec3::from_array(p).distance(Vec3::from_array(q)) * 1000.);
        }
        let now = Instant::now();
        for i in 0..30 {
            std::hint::black_box(multi.run_frame(i).map_err(|e| e.to_string())?);
        }
        single += now.elapsed();
    }
    println!(
        "single×30={single:?} batch setup={setup:?} batch={batch:?} first-frame max_mm={max_mm} rejected={rejected}"
    );
    Ok(())
}
