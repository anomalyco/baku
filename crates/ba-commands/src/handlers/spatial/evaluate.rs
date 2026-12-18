//! Capture owned, local-space inputs while the depsgraph handles are valid.
//! AUTO fallback re-evaluates the whole stack, never an unsupported suffix.
mod armature;
#[cfg(test)]
mod bench;
mod collider;

pub(crate) use collider::Collider;
pub(super) use collider::check_mesh;

use super::{
    lint::mesh::{Sweep, with_sweep},
    validation,
};
use crate::{
    CommandContext,
    handlers::asset::rna::{Arg, R},
};
use ba_eval_gpu::{DEFAULT_BUDGET, Mesh, Modifier, Output};
use ba_protocol::{CommandError, ErrorCode};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, String>;
const MAX_ELEMENTS: usize = 8_000_000;

fn object(name: &str) -> Result<R> {
    let obj = R::context()?
        .ptr("scene")?
        .ptr("objects")?
        .named(name)?
        .ok_or_else(|| format!("missing object {name}"))?;
    if obj.string("type")? != "MESH" || obj.ptr("data")?.boolean("is_editmode")? {
        return Err(format!("{name} must be a mesh outside edit mode"));
    }
    Ok(obj)
}

fn geometry(data: R) -> Result<Mesh> {
    let vertices = data.ptr("vertices")?;
    let loops = data.ptr("loops")?;
    if vertices.len()? * 2 + loops.len()? > MAX_ELEMENTS {
        return Err("mesh exceeds evaluation limit".into());
    }
    let positions = vertices.floats("co", 3)?.as_chunks::<3>().0.to_vec();
    let corners = loops.ints("vertex_index", 1)?;
    let mut rest = corners.as_slice();
    let mut faces = Vec::new();
    for size in data.ptr("polygons")?.ints("loop_total", 1)? {
        let (face, tail) = rest
            .split_at_checked(size as usize)
            .ok_or("invalid face offsets")?;
        faces.push(face.iter().map(|&i| i as u32).collect());
        rest = tail;
    }
    let edges = data
        .ptr("edges")?
        .ints("vertices", 2)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|e| e.map(|i| i as u32))
        .collect();
    Ok(Mesh {
        positions,
        faces,
        edges,
    })
}

fn relative_transform(obj: R, target: R, graph: R) -> Result<Mat4> {
    let relative = obj
        .call("evaluated_get", &[graph])?
        .matrix("matrix_world")?
        .inverse()
        * target.matrix("matrix_world")?;
    let axes = [
        relative.x_axis.truncate(),
        relative.y_axis.truncate(),
        relative.z_axis.truncate(),
    ];
    if !relative.is_finite()
        || axes.iter().any(|a| (a.length_squared() - 1.).abs() > 1e-5)
        || (0..3).any(|i| axes[i].dot(axes[(i + 1) % 3]).abs() > 1e-5)
    {
        return Err("SHRINKWRAP needs a rigid relative transform".into());
    }
    Ok(relative)
}

fn shrinkwrap(obj: R, m: R, graph: R, mode: Mode) -> Result<Option<(Modifier, Mat4)>> {
    let Some(target) = m.opt("target")? else {
        return Ok(None);
    };
    if target.string("type")? != "MESH" || target.string("name_full")? == obj.string("name_full")? {
        return Ok(None);
    }
    if m.string("wrap_method")? != "NEAREST_SURFACEPOINT" || m.string("wrap_mode")? != "ON_SURFACE"
    {
        return Err("SHRINKWRAP requires nearest surface / on surface".into());
    }
    let target = target.call("evaluated_get", &[graph])?;
    let relative = relative_transform(obj, target, graph)?;
    let mesh = target.ptr("data")?;
    mesh.invoke("calc_loop_triangles")?;
    let count = mesh.ptr("loop_triangles")?.len()?;
    if count == 0 {
        return Ok(None);
    }
    if count > 1_000_000 {
        return Err("SHRINKWRAP target too large".into());
    }
    let xyz = mesh.ptr("vertices")?.floats("co", 3)?;
    let coords = xyz.as_chunks::<3>().0;
    // The resident BVH must preserve Blender's target-space bounds and
    // looptri winding, including for reflected object transforms.
    let mirrored = mode == Mode::Evaluate && relative.determinant() < 0.;
    let triangles = mesh
        .ptr("loop_triangles")?
        .ints("vertices", 3)?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&indices| {
            if mode == Mode::Collider {
                return indices.map(|i| coords[i as usize]);
            }
            // Keep target-space normal orientation for the near-contact offset blend.
            let mut tri = indices;
            if mirrored {
                tri.swap(1, 2);
            }
            tri.map(|i| {
                relative
                    .transform_point3(Vec3::from_array(coords[i as usize]))
                    .to_array()
            })
        })
        .collect();
    Ok(Some((
        Modifier::Shrinkwrap {
            triangles,
            offset: m.num("offset")?,
        },
        relative,
    )))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Evaluate,
    Collider,
}

#[derive(Default)]
struct Stack {
    modifiers: Vec<Modifier>,
    bindings: Vec<(usize, armature::Binding)>,
    targets: Vec<(R, Mat4)>,
    mute: Vec<R>,
}

fn stack(obj: R, graph: R, mode: Mode) -> Result<Stack> {
    let data = obj.ptr("data")?;
    if data.boolean("has_custom_normals")? {
        return Err("existing custom normals require Blender".into());
    }
    if data.opt("shape_keys")?.is_some() {
        return Err("shape keys require Blender".into());
    }
    let mut out = Stack::default();
    // For a single evaluation, sample animated settings from the graph. Streaming
    // has already ruled those out and must retain only original RNA handles.
    let source = match mode {
        Mode::Evaluate => obj.call("evaluated_get", &[graph])?,
        Mode::Collider => obj,
    };
    for m in source.ptr("modifiers")?.items()? {
        if !m.boolean("show_viewport")? {
            continue;
        }
        let kind = m.string("type")?;
        if mode == Mode::Collider {
            if kind == "COLLISION" {
                continue;
            }
            if collider::can_mute(m, &kind)? {
                out.mute.push(m);
            }
        }
        if matches!(
            kind.as_str(),
            "SMOOTH" | "DISPLACE" | "SHRINKWRAP" | "CORRECTIVE_SMOOTH" | "WEIGHTED_NORMAL"
        ) && !m.string("vertex_group")?.is_empty()
        {
            return Err(format!("{kind} vertex mask requires Blender"));
        }
        let modifier = match kind.as_str() {
            "ARMATURE" => {
                let (weights, binding, preserve_volume) = armature::read(obj, m, graph)?;
                if binding.bones.is_empty() {
                    continue;
                }
                let (palette, space) = binding.palette(obj, graph)?;
                out.bindings.push((out.modifiers.len(), binding));
                Modifier::Armature {
                    weights,
                    poses: vec![palette],
                    rig_to_mesh: vec![space],
                    preserve_volume,
                }
            }
            "SUBSURF" => {
                let levels = m.int("levels")? as u32;
                if levels == 0 {
                    continue;
                }
                let attrs = data.ptr("attributes")?;
                if m.boolean("use_limit_surface")? && m.int("quality")? != 3 {
                    return Err("SUBSURF requires default limit quality".into());
                }
                if R::context()?
                    .ptr("scene")?
                    .ptr("render")?
                    .boolean("use_simplify")?
                {
                    return Err("scene subdivision simplification requires Blender".into());
                }
                if m.string("subdivision_type")? != "CATMULL_CLARK"
                    || (m.boolean("use_creases")?
                        && (attrs.named("crease_edge")?.is_some()
                            || attrs.named("crease_vert")?.is_some()))
                {
                    return Err("SUBSURF needs uncreased Catmull-Clark".into());
                }
                Modifier::Subsurf {
                    levels,
                    keep_corners: m.string("boundary_smooth")? == "PRESERVE_CORNERS",
                    limit: m.boolean("use_limit_surface")?,
                }
            }
            "DISPLACE" => {
                if m.opt("texture")?.is_some() || m.string("space")? != "LOCAL" {
                    return Err("textured or global DISPLACE requires Blender".into());
                }
                let axis = match m.string("direction")?.as_str() {
                    "X" => Some(Vec3::X.to_array()),
                    "Y" => Some(Vec3::Y.to_array()),
                    "Z" => Some(Vec3::Z.to_array()),
                    "NORMAL" => None,
                    _ => return Err("unsupported DISPLACE direction".into()),
                };
                Modifier::Displace {
                    axis,
                    distance: ((1. - m.num("mid_level")?) * m.num("strength")?)
                        .clamp(-10000., 10000.),
                }
            }
            "SHRINKWRAP" => {
                let Some((sw, initial)) = shrinkwrap(obj, m, graph, mode)? else {
                    continue;
                };
                if mode == Mode::Collider {
                    out.targets.push((m.ptr("target")?, initial));
                }
                sw
            }
            "SMOOTH" => Modifier::Smooth {
                factor: m.num("factor")?,
                iterations: m.int("iterations")? as u32,
                axes: [
                    m.boolean("use_x")?,
                    m.boolean("use_y")?,
                    m.boolean("use_z")?,
                ],
                corrective: false,
                only_smooth: false,
            },
            "CORRECTIVE_SMOOTH" => {
                if m.boolean("use_pin_boundary")?
                    || m.string("smooth_type")? != "SIMPLE"
                    || m.string("rest_source")? != "ORCO"
                    || m.num("scale")? != 1.
                {
                    return Err("unsupported CORRECTIVE_SMOOTH settings".into());
                }
                Modifier::Smooth {
                    factor: m.num("factor")?,
                    iterations: m.int("iterations")? as u32,
                    axes: [true; 3],
                    corrective: true,
                    only_smooth: m.boolean("use_only_smooth")?,
                }
            }
            "WEIGHTED_NORMAL" => {
                if m.boolean("keep_sharp")? || m.boolean("use_face_influence")? {
                    return Err(
                        "WEIGHTED_NORMAL sharp fans or face influence require Blender".into(),
                    );
                }
                let mode = match m.string("mode")?.as_str() {
                    "FACE_AREA" => 0,
                    "CORNER_ANGLE" => 1,
                    "FACE_AREA_WITH_ANGLE" => 2,
                    _ => return Err("unknown weight mode".into()),
                };
                Modifier::WeightedNormal {
                    weight: m.int("weight")? as u32,
                    threshold: m.num("thresh")?,
                    mode,
                }
            }
            _ => {
                return Err(format!(
                    "unsupported {kind} modifier: {}",
                    m.string("name")?
                ));
            }
        };
        out.modifiers.push(modifier);
    }
    Ok(out)
}

fn seek(sweep: &mut Sweep, frame: i64, explicit: bool) -> Result<R> {
    if explicit {
        sweep.seek(frame)?;
    }
    R::context()?.call("evaluated_depsgraph_get", &[])
}

enum BatchError {
    Fallback(String),
    Restore(String),
}

impl From<String> for BatchError {
    fn from(error: String) -> Self {
        Self::Fallback(error)
    }
}

fn batch(
    engine: &blender_sys::BlenderEngine,
    sweep: &mut Sweep,
    name: &str,
    frames: &[i64],
    explicit: bool,
) -> std::result::Result<Output, BatchError> {
    let graph = seek(sweep, frames[0], explicit)?;
    let obj = object(name)?;
    let mesh = geometry(obj.ptr("data")?)?;
    let Stack {
        modifiers: mut stack0,
        bindings,
        ..
    } = stack(obj, graph, Mode::Evaluate)?;
    if frames.len() > 1 {
        // A pose-only sweep can reuse playback's restore transaction. Never mute
        // driven visibility, linked data or a stack with scene-space targets.
        if obj.opt("animation_data")?.is_some()
            || obj.ptr("data")?.opt("animation_data")?.is_some()
            || stack0
                .iter()
                .any(|m| matches!(m, Modifier::Shrinkwrap { .. }))
        {
            return Err(BatchError::Fallback(
                "animated settings or target-dependent stack require Blender for frame ranges"
                    .into(),
            ));
        }
        if !bindings.is_empty() {
            let mut restore =
                crate::handlers::playback::Restore::capture(engine, R::context()?.ptr("scene")?)?;
            let sampled = (|| -> Result<()> {
                // Hidden rigs can depend on the Armature modifier for depsgraph
                // visibility. Keep that relation live throughout the sweep.
                let mute_armature = bindings.iter().all(|(_, b)| b.visible().unwrap_or(false));
                for m in obj.ptr("modifiers")?.items()? {
                    if obj.opt("library")?.is_none()
                        && obj.opt("override_library")?.is_none()
                        && m.boolean("show_viewport")?
                        && (mute_armature || m.string("type")? != "ARMATURE")
                    {
                        restore.mute(m)?;
                    }
                }
                for &frame in &frames[1..] {
                    let graph = seek(sweep, frame, true)?;
                    for (index, binding) in &bindings {
                        if let Modifier::Armature {
                            poses, rig_to_mesh, ..
                        } = &mut stack0[*index]
                        {
                            let (palette, space) = binding.palette(obj, graph)?;
                            poses.push(palette);
                            rig_to_mesh.push(space);
                        }
                    }
                }
                Ok(())
            })();
            restore.finish().map_err(BatchError::Restore)?;
            sampled?;
        }
    }
    ba_eval_gpu::evaluate(&mesh, &stack0, frames.len(), DEFAULT_BUDGET)
        .map_err(|e| BatchError::Fallback(e.to_string()))
}

fn blender(name: &str, graph: R) -> Result<(Output, Option<Vec<f32>>)> {
    let eval = object(name)?.call("evaluated_get", &[graph])?;
    // Borrow the evaluated mesh. Never clear a caller's temporary to_mesh().
    let data = eval.ptr("data")?;
    let Mesh {
        positions, faces, ..
    } = geometry(data)?;
    let mut normals = data
        .ptr("vertex_normals")?
        .floats("vector", 3)?
        .as_chunks::<3>()
        .0
        .to_vec();
    // A single smooth fan has a well-defined custom normal per vertex.
    // When the loops disagree, retain Blender's geometric vertex normal and
    // return the original corner column rather than choosing the last loop.
    let mut corner_normals = None;
    if data.boolean("has_custom_normals")? {
        let split = data.ptr("corner_normals")?.floats("vector", 3)?;
        let mut first = vec![None; positions.len()];
        let mut different = vec![false; positions.len()];
        for (&i, &normal) in faces.iter().flatten().zip(split.as_chunks::<3>().0) {
            let vertex = i as usize;
            let reference = first[vertex].get_or_insert(normal);
            different[vertex] |= *reference != normal;
        }
        for (i, normal) in first.into_iter().enumerate() {
            if let Some(normal) = normal
                && !different[i]
            {
                normals[i] = normal;
            }
        }
        if different.contains(&true) {
            corner_normals = Some(split);
        }
    }
    Ok((
        Output {
            positions,
            normals,
            faces,
            adapter: String::new(),
        },
        corner_normals,
    ))
}

fn snapshot(
    ctx: &mut CommandContext<'_>,
    name: &str,
    out: &Output,
    split: Option<&[f32]>,
) -> Result<String> {
    let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
    let matrix = object(name)?
        .call("evaluated_get", &[graph])?
        .array("matrix_world")?;
    let root = R::data()?;
    let meshes = root.ptr("meshes")?;
    let objects = root.ptr("objects")?;
    let label = format!("{name}.Evaluated");
    let data = meshes.make("new", &[Arg::Str(&label)])?;
    let mut temporary = None;
    let result = (|| {
        let obj = objects.make("new", &[Arg::Str(&label), Arg::Ptr(data)])?;
        temporary = Some(obj);
        let actual = obj.string("name")?;
        let corners = out
            .faces
            .iter()
            .flatten()
            .map(|&i| i as i32)
            .collect::<Vec<_>>();
        let sizes = out.faces.iter().map(|f| f.len() as i32).collect::<Vec<_>>();
        ctx.engine
            .mesh_upload(
                &actual,
                out.positions.as_flattened(),
                &corners,
                &sizes,
                true,
            )
            .map_err(|e| e.message)?;
        if let Some(normals) = split {
            data.exec("normals_split_custom_set", &[Arg::Array(normals)])?;
        } else {
            data.exec(
                "normals_split_custom_set_from_vertices",
                &[Arg::Array(out.normals.as_flattened())],
            )?;
        }
        obj.write("matrix_world", Arg::Array(&matrix))?;
        R::context()?
            .ptr("scene")?
            .ptr("collection")?
            .ptr("objects")?
            .exec("link", &[Arg::Ptr(obj)])?;
        Ok(actual)
    })();
    if result.is_err() {
        if let Some(obj) = temporary {
            let _ = objects.exec("remove", &[Arg::Ptr(obj), Arg::Bool(true)]);
        }
        let _ = meshes.exec("remove", &[Arg::Ptr(data), Arg::Bool(true)]);
    } else {
        ctx.state.dirty = true;
    }
    result
}

pub(super) fn handle(
    ctx: &mut CommandContext<'_>,
    p: &Value,
) -> std::result::Result<Value, CommandError> {
    let names = p["objects"]
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| validation("objects required"))?;
    let solver = p["solver"].as_str().unwrap_or("AUTO");
    let apply = p["apply"] == true;
    let explicit = p["frames"].is_array();
    let requested = names
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| validation("invalid mesh name"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    crate::handlers::scene::with_viewport_enabled(ctx.engine, &requested, || {
        with_sweep(|sweep| {
            let current = R::context()
                .and_then(|c| c.ptr("scene")?.int("frame_current"))
                .map_err(validation)? as i64;
            let frames = if let Some(f) = p["frames"].as_array() {
                f.iter()
                    .map(|x| {
                        x.as_i64()
                            .filter(|v| (-1048574..=1048574).contains(v))
                            .ok_or_else(|| validation("invalid frame"))
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                vec![current]
            };
            if !(1..=256).contains(&frames.len())
                || (apply && (frames != [current] || names.len() != 1))
            {
                return Err(validation(
                    "expected 1-256 frames; apply requires one object at the current frame",
                ));
            }
            let mut results = Vec::new();
            let mut remaining = MAX_ELEMENTS;
            for name in &requested {
                let mut fallback = None;
                let gpu = if solver == "BLENDER" {
                    None
                } else {
                    match batch(ctx.engine, sweep, name, &frames, explicit) {
                        Ok(out) => Some(out),
                        Err(BatchError::Fallback(reason)) if solver == "AUTO" => {
                            fallback = Some(reason);
                            None
                        }
                        Err(BatchError::Restore(reason)) => {
                            return Err(CommandError::new(
                                ErrorCode::BlenderError,
                                format!("Restoring {name}: {reason}"),
                            ));
                        }
                        Err(BatchError::Fallback(reason)) => {
                            return Err(CommandError::new(
                                ErrorCode::InvalidState,
                                format!("{name}: {reason}"),
                            ));
                        }
                    }
                };
                for (index, &frame) in frames.iter().enumerate() {
                    let cpu;
                    let (out, n, start, split) = if let Some(out) = &gpu {
                        let n = out.positions.len() / frames.len();
                        (out, n, index * n, None)
                    } else {
                        let graph = seek(sweep, frame, explicit).map_err(validation)?;
                        cpu = blender(name, graph).map_err(validation)?;
                        (&cpu.0, cpu.0.positions.len(), 0, cpu.1.as_deref())
                    };
                    remaining = remaining
                        .checked_sub(
                            2 * n
                                + split.map_or(0, |s| s.len() / 3)
                                + out.faces.iter().map(Vec::len).sum::<usize>(),
                        )
                        .ok_or_else(|| {
                            validation(
                                "mesh.evaluate result too large; request fewer objects or frames",
                            )
                        })?;
                    let mut row = json!({"object":name,"frame":frame,"solver":if gpu.is_some(){"GPU"}else{"BLENDER"},"positions":out.positions[start..start+n],"normals":out.normals[start..start+n],"faces":out.faces});
                    if let Some(values) = split {
                        row["corner_normals"] = json!(values.as_chunks::<3>().0);
                    }
                    if let Some(reason) = &fallback {
                        row["fallback"] = json!(reason);
                    }
                    if apply {
                        row["created"] =
                            json!(snapshot(ctx, name, out, split).map_err(validation)?);
                    }
                    results.push(row);
                }
            }
            Ok(Value::Object(serde_json::Map::from_iter([(
                "results".into(),
                Value::Array(results),
            )])))
        })
    })
}
