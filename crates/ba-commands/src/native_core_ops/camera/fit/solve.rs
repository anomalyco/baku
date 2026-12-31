//! camera.fit from 2D-3D correspondences (`points`) or from a reference image and a render
//! of the current camera (`reference`).

use super::object::Own;
use super::pose;
use crate::native_core_ops::NativeCommandContext;
use crate::native_core_ops::camera::project::gather::{
    self, Frame, Gathered, Hold, Plan, current_frame, marker_cameras,
};
use crate::native_core_ops::camera::project::surfaces::{Shown, shown};
use crate::native_core_ops::camera::project::view::{Camera, r5, rounded};
use crate::native_core_ops::geom::TriBvh;
use crate::native_core_ops::geom::author::read_mesh;
use crate::native_core_ops::geom::math::{V3, add, scale, transform_point, translation, v3};
use crate::native_core_ops::geom::select::frames_param;
use crate::native_core_ops::support::{
    bool_param, i64_param, invalid_state, not_found, shim, validation, vec3_param,
};
use ba_core::dom::NativeEngine;
use ba_imaging::align::{self, Luma};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};

/// Parameters that frame objects, which a correspondence solve does not take.
const FRAMING_PARAMS: [&str; 11] = [
    "objects",
    "include_children",
    "fill",
    "fill_axis",
    "fill_mode",
    "mode",
    "center",
    "exact",
    "frame_start",
    "frame_end",
    "frame_step",
];

/// A correspondence as given: a world point or an object's origin or mesh vertex.
enum PointRef {
    World(V3),
    Object(String, Option<usize>),
}

fn parse_points(params: &Value) -> Result<Vec<(PointRef, [f64; 2])>, CommandError> {
    let list = params
        .get("points")
        .and_then(Value::as_array)
        .ok_or_else(|| validation("points must be a list of {world | object, vertex, pixel}"))?;
    list.iter()
        .enumerate()
        .map(|(i, p)| {
            let pixel = p
                .get("pixel")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]))
                .ok_or_else(|| validation(format!("points[{i}].pixel must be [x, y] in pixels")))?;
            let point = match (p.get("world"), p.get("object").and_then(Value::as_str)) {
                (Some(_), None) => {
                    PointRef::World(vec3_param(p, "world").ok().flatten().ok_or_else(|| {
                        validation(format!("points[{i}].world must be [x, y, z]"))
                    })?)
                }
                (None, Some(object)) => {
                    let vertex = match p.get("vertex") {
                        None => None,
                        Some(_) => Some(
                            i64_param(p, "vertex")
                                .and_then(|v| usize::try_from(v).ok())
                                .ok_or_else(|| {
                                    validation(format!("points[{i}].vertex must be a vertex index"))
                                })?,
                        ),
                    };
                    PointRef::Object(object.to_string(), vertex)
                }
                _ => {
                    return Err(validation(format!(
                        "points[{i}] needs either world or object (with an optional vertex)"
                    )));
                }
            };
            Ok((point, pixel))
        })
        .collect()
}

fn solve_param(params: &Value, mode: &str) -> Result<pose::Solve, CommandError> {
    if let Some(key) = FRAMING_PARAMS.iter().find(|k| params.get(**k).is_some()) {
        return Err(validation(format!(
            "'{key}' frames objects; a {mode} solve takes {mode}, solve, camera, frame and apply"
        )));
    }
    match params.get("solve").and_then(Value::as_str) {
        None => Ok(pose::Solve::Pose),
        Some(name) => pose::Solve::parse(name).ok_or_else(|| {
            validation(format!(
                "solve must be pose, pose_lens or lens (got '{name}')"
            ))
        }),
    }
}

/// The camera (perspective), its own transform and `objects` at the one frame a solve works
/// at; `at_frame` runs while the scene stands at that frame.
fn gather_solve_camera(
    engine: &mut NativeEngine,
    params: &Value,
    objects: &[String],
    mut at_frame: impl FnMut(&NativeEngine) -> Result<(), CommandError>,
) -> Result<(Gathered, Own), CommandError> {
    let frames = frames_param(engine, params)?;
    // 'camera', or the one the frame renders with.
    let evaluated = frames
        .clone()
        .unwrap_or_else(|| vec![current_frame(engine)]);
    let camera = match marker_cameras(engine, params, &evaluated) {
        Some(groups) => groups.into_iter().next().map(|(camera, _)| camera),
        None => params
            .get("camera")
            .and_then(Value::as_str)
            .map(str::to_string),
    };
    let plan = Plan::single(engine, camera.as_deref(), frames.as_deref());
    let mut own = None;
    let hold = Hold::Bounds;
    let g = gather::gather(
        engine,
        &plan,
        Some(objects),
        false,
        hold,
        |engine, frame| {
            frame.camera.check_flat(&frame.camera_name)?;
            own = Some(Own::read(engine, &frame.camera_name, &frame.camera.matrix)?);
            at_frame(engine)
        },
    )?;
    let own = own.ok_or_else(|| validation("no frame to evaluate"))?;
    let frame = g
        .frames
        .first()
        .ok_or_else(|| validation("no frame to evaluate"))?;
    frame.camera.check_flat(&g.camera)?;
    if !frame.camera.perspective() {
        return Err(invalid_state(format!(
            "Camera '{}' is orthographic; a pose solve fits perspective cameras",
            g.camera
        ))
        .with_hint("Use a perspective camera, or frame with objects and mode \"lens\"."));
    }
    Ok((g, own))
}

fn render_image(g: &Gathered) -> pose::Image {
    pose::Image {
        width: g.width as f64,
        height: g.height as f64,
    }
}

/// camera.fit with points: the least-squares camera (pose, pose and lens, or lens) for 2D-3D
/// correspondences, starting from the current camera.
pub(super) fn handle_fit_points(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let solve = solve_param(params, "points")?;
    let points = parse_points(params)?;
    let apply = bool_param(params, "apply", false);
    let mut names: Vec<String> = Vec::new();
    for (p, _) in &points {
        if let PointRef::Object(name, _) = p
            && !names.contains(name)
        {
            names.push(name.clone());
        }
    }
    let (g, own) = gather_solve_camera(ctx.engine, params, &names, |_| Ok(()))?;
    let frame = &g.frames[0];
    let cam = &frame.camera;
    let mut pairs = Vec::with_capacity(points.len());
    for (i, (point, pixel)) in points.iter().enumerate() {
        let world = match point {
            PointRef::World(w) => *w,
            PointRef::Object(name, vertex) => {
                let obj = frame
                    .objects
                    .iter()
                    .find(|o| &o.name == name)
                    .ok_or_else(|| not_found(format!("Object '{name}' not found")))?;
                match vertex {
                    None => translation(&obj.matrix),
                    Some(v) => {
                        // A vertex of the mesh data before modifiers, in object space.
                        let co = read_mesh(ctx.engine, name)
                            .ok()
                            .and_then(|mesh| mesh.positions.get(*v).copied())
                            .ok_or_else(|| {
                                validation(format!("points[{i}]: '{name}' has no mesh vertex {v}"))
                            })?;
                        transform_point(&obj.matrix, v3(co))
                    }
                }
            }
        };
        pairs.push(pose::Pair {
            world,
            pixel: *pixel,
        });
    }
    let image = render_image(&g);
    let before = pose::residuals_px(cam, image, &pairs);
    let solution = pose::solve(cam, image, &pairs, solve).map_err(|pose::Refusal(reason)| {
        invalid_state(format!("camera.fit points: {reason}"))
            .with_hint("Check each pixel against its point (camera.project reports where points land now), or change the points.")
    })?;
    let mut out = solved_camera(ctx, &own, &g.camera, frame, &solution, solve, apply)?;
    out["points"] = json!(pairs.len());
    out["rms_px_before"] = json!(before.as_deref().map(|r| r5(pose::rms(r))));
    out["residual_px"] = rounded(solution.residual_px.iter().copied());
    Ok(out)
}

/// The matching patch, in pyramid-level pixels: each level searches half a patch around the
/// shift the coarser level's pose predicts.
const REFERENCE_PATCH: u32 = 32;
/// The coarsest pyramid level keeps at least this many pixels on its long side (4 patches).
const REFERENCE_LEVEL_MIN: u32 = 128;
/// Cells along a level's long side: one per patch, at most 16 (256 on a square render).
const REFERENCE_CELLS_MAX: u32 = 16;

/// The surfaces the camera sees in a render, for ray casts: render-visible objects and
/// their instances, faces whose material renders only as a volume left out.
fn rendered_surfaces(engine: &NativeEngine) -> Result<Vec<TriBvh>, CommandError> {
    Ok(shown(engine)?
        .iter()
        .filter(|surface| surface.camera)
        .map(Shown::bvh)
        .collect())
}

/// camera.fit with reference: block-match a render of the current camera against a reference
/// image, ray-cast the matched cells from the camera's near clip plane for their world points,
/// and solve the camera that shows those points where the reference does; coarse to fine over
/// an image pyramid, each level matched where the coarser level's pose predicts.
pub(super) fn handle_fit_reference(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let solve = solve_param(params, "reference")?;
    let apply = bool_param(params, "apply", false);
    let load = |key: &str| {
        let path = params.get(key).and_then(Value::as_str).ok_or_else(|| {
            validation(format!(
                "camera.fit reference needs '{key}', the path of an image"
            ))
        })?;
        align::read_reference(std::path::Path::new(path)).map_err(|e| {
            not_found(format!("{key} '{path}': {e}"))
                .with_hint("Pass the path of a PNG or JPEG image.")
        })
    };
    let reference = load("reference")?;
    let render = load("render")?;
    let mut surfaces = Vec::new();
    let (g, own) = gather_solve_camera(ctx.engine, params, &[], |engine| {
        surfaces = rendered_surfaces(engine)?;
        Ok(())
    })?;
    let camera = g.camera.clone();
    let frame = &g.frames[0];
    let cam = &frame.camera;
    let image = render_image(&g);
    if render.width() == 0 || render.height() == 0 {
        return Err(validation("render is an empty image"));
    }
    // The render is the camera's frame: the scene's render size, or that size scaled.
    let (rw, rh) = (f64::from(render.width()), f64::from(render.height()));
    let factor = image.width / rw;
    if (rh * factor - image.height).abs() > factor.max(1.0) {
        return Err(validation(format!(
            "render is {}x{}, but camera '{camera}' renders {}x{}: pass a render of this camera",
            render.width(),
            render.height(),
            g.width,
            g.height
        )));
    }
    let (fitted, fit) = align::fit_reference(&reference, render.width(), render.height());
    let (render_l, reference_l) = (Luma::from_rgb8(&render), Luma::from_rgb8(&fitted));
    let refuse = |reason: String| {
        invalid_state(format!("camera.fit reference: {reason}"))
            .with_hint("Pass a render of the current camera and a reference of the same scene, or solve from points.")
    };
    // Pyramid levels, coarsest first: the images box-filtered by 2^k while the long side keeps
    // at least REFERENCE_LEVEL_MIN pixels.
    let long = render.width().max(render.height());
    let mut factors = vec![1u32];
    while long / (factors[factors.len() - 1] * 2) >= REFERENCE_LEVEL_MIN {
        factors.push(factors[factors.len() - 1] * 2);
    }
    factors.reverse();
    let depth_range = cam.clip_end - cam.clip_start;
    // World points of render pixels (in the scene's image): the rays cover the depths the
    // render draws, from the near clip plane (the direction has unit depth, so the ray
    // parameter is depth) to the far one.
    let cast = |pixels: &[[f64; 2]]| -> Vec<Option<V3>> {
        pixels
            .iter()
            .map(|p| {
                let (o, d) = pose::ray_px(cam, image, *p);
                let o = add(o, scale(d, cam.clip_start));
                surfaces
                    .iter()
                    .filter_map(|bvh| bvh.raycast(o, d, depth_range))
                    .min_by(|a, b| a.t.total_cmp(&b.t))
                    .map(|hit| hit.point)
            })
            .collect()
    };
    let quarter = f64::from(REFERENCE_PATCH) / 4.0;
    let offsets = [
        [0.0, 0.0],
        [-quarter, 0.0],
        [quarter, 0.0],
        [0.0, -quarter],
        [0.0, quarter],
    ];
    let mut estimate = cam.clone();
    let mut levels = Vec::new();
    let mut last = None;
    let mut index = 0;
    while index < factors.len() {
        let f = factors[index];
        let finest = index + 1 == factors.len();
        let (r, b) = (render_l.box_down(f), reference_l.box_down(f));
        let level_long = r.width.max(r.height);
        let cells_long = (level_long / REFERENCE_PATCH).clamp(1, REFERENCE_CELLS_MAX);
        let cols = ((cells_long * r.width) as f64 / level_long as f64)
            .round()
            .max(1.0) as u32;
        let rows = ((cells_long * r.height) as f64 / level_long as f64)
            .round()
            .max(1.0) as u32;
        // Level pixels to the scene image's pixels.
        let to_image = f64::from(f) * factor;
        let candidates_of = |center: [f64; 2]| -> Vec<[f64; 2]> {
            offsets
                .iter()
                .map(|o| [(center[0] + o[0]) * to_image, (center[1] + o[1]) * to_image])
                .collect()
        };
        // The cells where match_cells puts them, their points, and each cell's expected shift:
        // at the coarsest level the images' gross shift, at a finer one where the pose solved
        // at a coarser level puts the cell's point.
        let centers = grid_centers(r.width, r.height, cols, rows, REFERENCE_PATCH);
        let pixels: Vec<[f64; 2]> = centers.iter().flat_map(|c| candidates_of(*c)).collect();
        let points = cast(&pixels);
        let fallback;
        let predicted: Vec<Option<[f64; 2]>> = if index == 0 {
            let gross = align::coarse_shift(&r, &b);
            fallback = [gross[0].round(), gross[1].round()];
            vec![None; centers.len()]
        } else {
            let predicted: Vec<Option<[f64; 2]>> = centers
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let p = points[i * offsets.len()]?;
                    let q = pose::project_px(&estimate, image, p)?;
                    Some([q[0] / to_image - c[0], q[1] / to_image - c[1]])
                })
                .collect();
            // A cell without a point (sky) is expected to move as the median cell does.
            let median = |k: usize| {
                let mut v: Vec<f64> = predicted.iter().flatten().map(|s| s[k]).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(0.0)
            };
            fallback = [median(0), median(1)];
            predicted
        };
        let priors: Vec<align::CellPrior> = centers
            .iter()
            .zip(&predicted)
            .enumerate()
            .map(|(i, (c, s))| align::CellPrior {
                cell: [i as u32 % cols, i as u32 / cols],
                center: *c,
                shift: s.unwrap_or(fallback),
            })
            .collect();
        let matches = align::match_cells(&r, &b, &priors, REFERENCE_PATCH);
        // A cell stands for the candidates with a surface behind them, its centre first; one
        // without a centre point, or without correlation (a weight of zero), carries nothing.
        let correlated = matches.iter().filter(|m| m.response > 0.0).count();
        let mut cells = Vec::new();
        let mut shifts = Vec::new();
        for (i, m) in matches.iter().enumerate() {
            let pts = &points[i * offsets.len()..(i + 1) * offsets.len()];
            if m.response <= 0.0 || pts[0].is_none() {
                continue;
            }
            let candidates: Vec<pose::Pair> = pts
                .iter()
                .zip(&offsets)
                .filter_map(|(p, o)| {
                    Some(pose::Pair {
                        world: (*p)?,
                        pixel: [
                            (m.center[0] + o[0] + m.shift[0]) * to_image,
                            (m.center[1] + o[1] + m.shift[1]) * to_image,
                        ],
                    })
                })
                .collect();
            cells.push(pose::Cell {
                candidates,
                weight: m.response,
            });
            shifts.push(m.shift[0].hypot(m.shift[1]) * to_image);
        }
        // The lens trades off against the distance; the few cells of a coarse level do not
        // determine both, so the coarse levels solve the pose and the finest one the lens too.
        let level_solve = if finest || solve != pose::Solve::PoseLens {
            solve
        } else {
            pose::Solve::Pose
        };
        let solved = if cells.is_empty() {
            Err(pose::Refusal(if correlated == 0 {
                format!(
                    "no cell of the {cols}x{rows} grid correlates with the reference (it has no texture to match)"
                )
            } else {
                "no matched cell has a surface behind it in the scene".to_string()
            }))
        } else {
            pose::solve_cells(&estimate, image, &cells, level_solve)
        };
        // A level's pose replaces the estimate only when it explains the level's matches better
        // than the estimate does: a lower median residual over the cells' chosen points. Else
        // the level keeps the camera it started from (at the optimum, or when the views differ
        // too much to match), and its rms_px says which.
        let solved = solved.and_then(|(solution, chosen, outlier)| {
            let median = |cam: &Camera| {
                let mut r: Vec<f64> = cells
                    .iter()
                    .zip(&chosen)
                    .map(|(c, &k)| {
                        let p = c.candidates[k];
                        pose::project_px(cam, image, p.world).map_or(f64::INFINITY, |q| {
                            (q[0] - p.pixel[0]).hypot(q[1] - p.pixel[1])
                        })
                    })
                    .collect();
                r.sort_by(f64::total_cmp);
                r[r.len() / 2]
            };
            let (before, after) = (median(&estimate), median(&solution.camera));
            if after < before {
                return Ok((solution, chosen, outlier));
            }
            let pairs: Vec<pose::Pair> = cells
                .iter()
                .zip(&chosen)
                .map(|(c, &k)| c.candidates[k])
                .collect();
            let (kept, outlier) = pose::evaluate(&estimate, image, &pairs, solution.converged)
                .ok_or_else(|| {
                    pose::Refusal("a matched point is behind the current camera".to_string())
                })?;
            Ok((kept, chosen, outlier))
        });
        match solved {
            Ok((solution, _, outlier)) => {
                let used: Vec<usize> = (0..cells.len()).filter(|&i| !outlier[i]).collect();
                levels.push(json!({
                    "scale": f,
                    "cells": matches.len(),
                    "used": used.len(),
                    "rms_px": r5(pose::rms(&used.iter().map(|&i| solution.residual_px[i]).collect::<Vec<_>>())),
                }));
                estimate = solution.camera.clone();
                // The level's inliers lie within its outlier limit of where its pose puts them,
                // so its pose predicts the finer levels' cells to that limit (in full-resolution
                // pixels, times its factor). The next level is the finest whose matcher reaches
                // that far (MATCH_REACH of a patch at its scale), so a start near the reference
                // skips the levels between.
                let off =
                    pose::outlier_limit(pose::robust_sigma(&solution.residual_px), cells.len())
                        * f64::from(f);
                index = (index + 1..factors.len())
                    .rev()
                    .find(|&k| off <= f64::from(factors[k] * REFERENCE_PATCH) * align::MATCH_REACH)
                    .unwrap_or(index + 1);
                if finest {
                    last = Some((
                        solution,
                        used,
                        shifts,
                        matches.len(),
                        correlated,
                        cells.len(),
                    ));
                }
            }
            // A coarse level that cannot solve leaves the estimate to the finer ones.
            Err(pose::Refusal(reason)) if finest => {
                return Err(refuse(format!(
                    "{reason} ({} cells matched with a surface behind them)",
                    cells.len()
                )));
            }
            Err(_) => index += 1,
        }
    }
    let Some((solution, used, shifts, cell_count, correlated, surface)) = last else {
        return Err(refuse("the finest level was not solved".to_string()));
    };
    let mut out = solved_camera(ctx, &own, &camera, frame, &solution, solve, apply)?;
    let rms_of = |v: Vec<f64>| r5(pose::rms(&v));
    out["rms_px_before"] = json!(rms_of(used.iter().map(|&i| shifts[i]).collect()));
    out["rms_px"] = json!(rms_of(
        used.iter().map(|&i| solution.residual_px[i]).collect()
    ));
    out["matches"] = json!({
        "cells": cell_count,
        "correlated": correlated,
        "surface": surface,
        "used": used.len(),
        "rejected": surface - used.len(),
    });
    out["levels"] = json!(levels);
    if fit.aspect_differs {
        out["reference_crop"] = json!(fit.crop);
    }
    Ok(out)
}

/// The centres of a cols x rows grid's patches as ba_imaging::align puts them: the cell centre,
/// moved inward so a patch x patch patch stays inside the image.
fn grid_centers(width: u32, height: u32, cols: u32, rows: u32, patch: u32) -> Vec<[f64; 2]> {
    let place = |c: f64, extent: u32| {
        let p = f64::from(patch.min(extent));
        let o = (c - p / 2.0)
            .round()
            .clamp(0.0, (f64::from(extent) - p).max(0.0));
        o + p / 2.0
    };
    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (col, row)))
        .map(|(col, row)| {
            let cx = f64::from(col * width / cols + (col + 1) * width / cols) / 2.0;
            let cy = f64::from(row * height / rows + (row + 1) * height / rows) / 2.0;
            [place(cx, width), place(cy, height)]
        })
        .collect()
}

/// The solved camera as camera.fit reports it (the camera object's own properties as setting
/// its world matrix writes them, and data.lens), written to the camera with apply.
fn solved_camera(
    ctx: &mut NativeCommandContext<'_>,
    own: &Own,
    camera: &str,
    frame: &Frame,
    solution: &pose::Solution,
    solve: pose::Solve,
    apply: bool,
) -> Result<Value, CommandError> {
    let solved = &solution.camera;
    if !(solved.matrix.iter().flatten().all(|x| x.is_finite())
        && solved.lens.is_finite()
        && solution.rms_px.is_finite())
    {
        return Err(invalid_state(format!(
            "camera.fit: the solve for camera '{camera}' is not finite"
        ))
        .with_hint("Check the points: coordinates this large cannot be solved."));
    }
    let local = own.local(&solved.matrix);
    let solves_lens = solve != pose::Solve::Pose;
    let solves_pose = solve != pose::Solve::Lens;

    let mut warnings = Vec::new();
    // What sets the solved values on the object: its own channels, the deltas added to
    // them, and the lens when it is keyed through the object.
    let mut channels: Vec<&str> = Vec::new();
    if solves_pose {
        channels.extend(["location", local.rotation.0, "delta_location"]);
        channels.push(if local.rotation.0 == "rotation_quaternion" {
            "delta_rotation_quaternion"
        } else {
            "delta_rotation_euler"
        });
    }
    if solves_lens {
        channels.push("data.lens");
    }
    let on_data: &[&str] = if solves_lens { &["lens"] } else { &[] };
    let animated = own.animated(ctx.engine, &channels, on_data);
    if !animated.is_empty() {
        warnings.push(format!(
            "Camera '{camera}' is animated ({}): the next frame change re-evaluates it and loses the fit. Key the solved values at the frames you need, or remove the animation.",
            animated.join(", ")
        ));
    }
    let constraints = own.constraints(ctx.engine);
    if solves_pose && !constraints.is_empty() {
        warnings.push(format!(
            "Camera '{camera}' has constraints ({}) that recompute its transform: the solved pose holds only without them.",
            constraints.join(", ")
        ));
    }
    if apply {
        if solves_pose {
            own.set_pose(ctx.engine, &local)?;
        }
        if solves_lens {
            own.set_optics(ctx.engine, "lens", solution.camera.lens)?;
        }
        ctx.engine.flush_deferred_eval().map_err(shim)?;
    }
    let matrix: Vec<Value> = solution
        .camera
        .matrix
        .iter()
        .map(|row| rounded(row.iter().copied()))
        .collect();
    let mut out = json!({
        "camera": camera,
        "solve": solve.name(),
        "frame": frame.frame,
        "applied": apply,
        "converged": solution.converged,
        "rms_px": r5(solution.rms_px),
        "location": rounded(local.location),
        "rotation_mode": own.mode,
        "lens": r5(solution.camera.lens),
        "matrix_world": matrix,
    });
    out[local.rotation.0] = rounded(local.rotation.1.iter().copied());
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    Ok(out)
}
