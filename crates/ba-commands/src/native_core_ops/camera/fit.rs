//! camera.fit: frame objects by moving or zooming a camera, or solve its pose and lens from
//! 2D-3D correspondences or a reference image.

mod object;
mod pose;
mod solve;

use super::project::gather::{self, Frame, Hold, Plan, current_frame, marker_cameras};
use super::project::somewhere;
use super::project::view::{Camera, EPS, Projection, measure, r5, rounded};
use crate::native_core_ops::geom::math::{
    V3, aabb_of, add, column, dot, length, normalize, scale, sub,
};
use crate::native_core_ops::geom::select::{Hierarchy, expand_members, frames_param};
use crate::native_core_ops::support::{bool_param, invalid_state, shim, str_list, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};

pub fn register(reg: &mut NativeRegistry) {
    reg.register("camera.fit", handle_fit);
}

/// What fill measures: the group's share of the frame width, of its height, or the larger of
/// the two.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FillAxis {
    Width,
    Height,
    Max,
}

impl FillAxis {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        match params.get("fill_axis").and_then(Value::as_str) {
            None | Some("max") => Ok(Self::Max),
            Some("width") => Ok(Self::Width),
            Some("height") => Ok(Self::Height),
            Some(other) => Err(validation(format!(
                "fill_axis must be width, height or max (got '{other}')"
            ))),
        }
    }

    fn extent(self, [u0, v0, u1, v1]: [f64; 4]) -> f64 {
        match self {
            Self::Width => u1 - u0,
            Self::Height => v1 - v0,
            Self::Max => (u1 - u0).max(v1 - v0),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Width => "width",
            Self::Height => "height",
            Self::Max => "max",
        }
    }
}

/// What fill applies to over several frames: the union of the frames, or every frame on its
/// own (min_frame: the smallest frame reaches fill while the union stays in frame).
#[derive(Clone, Copy, PartialEq, Debug)]
enum FillMode {
    Union,
    MinFrame,
}

impl FillMode {
    fn parse(params: &Value) -> Result<Self, CommandError> {
        match params.get("fill_mode").and_then(Value::as_str) {
            None | Some("union") => Ok(Self::Union),
            Some("min_frame") => Ok(Self::MinFrame),
            Some(other) => Err(validation(format!(
                "fill_mode must be union or min_frame (got '{other}')"
            ))),
        }
    }

    /// The extent the fit drives to `fill`: the union's along `axis`, or (min_frame) the
    /// smallest frame's, raised so that reaching fill never pushes the union past the frame
    /// (its larger side above 1). None when a frame has nothing in front of the camera.
    fn extent(
        self,
        axis: FillAxis,
        fill: f64,
        union: &Projection,
        per_frame: &[Projection],
    ) -> Option<f64> {
        let outer = union.bounds?;
        match self {
            Self::Union => Some(axis.extent(outer)),
            Self::MinFrame => {
                Some(least_extent(axis, per_frame)?.max(FillAxis::Max.extent(outer) * fill))
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Union => "union",
            Self::MinFrame => "min_frame",
        }
    }
}

/// The smallest frame's extent along `axis`; None when a frame has nothing in front of the camera.
fn least_extent(axis: FillAxis, per_frame: &[Projection]) -> Option<f64> {
    per_frame
        .iter()
        .map(|p| p.bounds.map(|b| axis.extent(b)))
        .try_fold(f64::INFINITY, |least, e| Some(least.min(e?)))
}

/// The largest zoom about the principal point that keeps `bounds` inside the frame.
fn in_frame_zoom(cam: &Camera, [u0, v0, u1, v1]: [f64; 4]) -> f64 {
    let (cu, cv) = cam.to_frame(0.0, 0.0);
    let limit = |lo: f64, hi: f64, c: f64| {
        let low = if lo < c - EPS {
            c / (c - lo)
        } else {
            f64::INFINITY
        };
        let high = if hi > c + EPS {
            (1.0 - c) / (hi - c)
        } else {
            f64::INFINITY
        };
        low.min(high)
    };
    limit(u0, u1, cu).min(limit(v0, v1, cv))
}

fn fit_state(cam: &Camera, p: &Projection, axis: FillAxis) -> Value {
    json!({
        "location": rounded(cam.location()),
        "lens": r5(cam.lens),
        "ortho_scale": r5(cam.ortho_scale),
        "fill": p.bounds.map(|b| r5(axis.extent(b))),
        "bounds": p.bounds.map(rounded),
        "cropped": p.cropped(),
        "near_clipped": p.near_clipped,
    })
}

/// The group's projection at every frame, through that frame's camera moved by `offset` and
/// zoomed by `k`, and the union over the frames. `exact` measures the evaluated meshes the
/// frames carry instead of bounding boxes.
fn fit_measure(frames: &[Frame], offset: V3, k: f64, exact: bool) -> (Projection, Vec<Projection>) {
    let mut per_frame = Vec::with_capacity(frames.len());
    let mut first = None;
    for f in frames {
        let cam = f
            .camera
            .moved_to(add(f.camera.location(), offset))
            .zoomed(k);
        let parts: Vec<Projection> = f
            .objects
            .iter()
            .map(|o| measure(&cam, o, exact).0)
            .collect();
        per_frame.push(Projection::union(&cam, &parts));
        first.get_or_insert(cam);
    }
    let union = match &first {
        Some(cam) => Projection::union(cam, &per_frame),
        None => Projection::behind_camera(),
    };
    (union, per_frame)
}

/// The group's world bounds: their centre and half diagonal.
struct Ball {
    centre: V3,
    radius: f64,
}

impl Ball {
    fn around(corners: &[V3]) -> Option<Self> {
        let (lo, hi) = aabb_of(corners)?;
        Some(Ball {
            centre: scale(add(lo, hi), 0.5),
            radius: (length(sub(hi, lo)) * 0.5).max(1e-6),
        })
    }
}

/// Where the distance solve starts: on the view axis through the group centre, far enough to
/// see all of it (`center`), or at the camera.
fn fit_start(cam: &Camera, group: &Ball, fill: f64, center: bool) -> V3 {
    if !center {
        return cam.location();
    }
    let [x0, x1, y0, y1] = cam.plane;
    let d0 = group.radius / (fill * 0.5 * (x1 - x0).min(y1 - y0)).max(EPS)
        + group.radius
        + cam.clip_start;
    sub(group.centre, scale(cam.forward(), d0))
}

/// How the distance solve iterates.
struct Descent {
    fill: f64,
    center: bool,
    iterations: usize,
    tolerance: f64,
}

/// Move a perspective camera along its own axes (direction unchanged) from `start` until
/// `measure` (the group's projection with the camera at a location, and the extent to drive:
/// [`FillMode::extent`]) reaches the fill, centred when asked, within the tolerance.
/// Fixed-point iteration on the depth of the group's centre.
fn fit_distance(
    cam: &Camera,
    start: V3,
    group: &Ball,
    how: &Descent,
    measure: impl Fn(V3) -> (Projection, Option<f64>),
) -> (V3, bool) {
    let forward = cam.forward();
    let right = normalize(column(&cam.matrix, 0));
    let up = normalize(column(&cam.matrix, 1));
    let [x0, x1, y0, y1] = cam.plane;
    let (pw, ph) = (x1 - x0, y1 - y0);
    let mut loc = start;
    let min_depth = cam.clip_start + group.radius * 1e-3;
    for _ in 0..how.iterations {
        let (p, e) = measure(loc);
        let (Some([u0, v0, u1, v1]), Some(e)) = (p.bounds.filter(|_| !p.near_clipped), e) else {
            loc = sub(loc, scale(forward, group.radius));
            continue;
        };
        let (du, dv) = ((u0 + u1) * 0.5 - 0.5, (v0 + v1) * 0.5 - 0.5);
        if (e - how.fill).abs() < how.tolerance
            && (!how.center || (du.abs() < how.tolerance && dv.abs() < how.tolerance))
        {
            return (loc, true);
        }
        let depth = dot(sub(group.centre, loc), forward).max(min_depth);
        if how.center {
            loc = add(
                loc,
                add(scale(right, du * pw * depth), scale(up, dv * ph * depth)),
            );
        }
        let target = (depth * e / how.fill).max(min_depth);
        loc = add(loc, scale(forward, depth - target));
    }
    (loc, false)
}

fn not_in_front(hint: &str) -> CommandError {
    invalid_state(
        "The objects are not entirely in front of the camera, so a lens change cannot frame them",
    )
    .with_hint(hint)
}

/// No camera frames the objects: nothing of them is anywhere, or the fit is not a number.
fn unusable(camera: &str) -> CommandError {
    invalid_state(format!(
        "No finite position or lens of camera '{camera}' frames the objects"
    ))
    .with_hint("Check the objects' bounds and the camera's lens (camera.project reports them).")
}

fn handle_fit(ctx: &mut NativeCommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    match (params.get("points"), params.get("reference")) {
        (Some(_), Some(_)) => {
            return Err(validation("pass either points or reference, not both"));
        }
        (Some(_), None) => return solve::handle_fit_points(ctx, params),
        (None, Some(_)) => return solve::handle_fit_reference(ctx, params),
        (None, None) => {}
    }
    for key in ["solve", "render"] {
        if params.get(key).is_some() {
            return Err(validation(format!(
                "{key} applies to a points or reference solve; pass points or reference"
            )));
        }
    }
    let mut objects = str_list(params, "objects").unwrap_or_default();
    if objects.is_empty() {
        return Err(validation(
            "camera.fit needs at least one name in 'objects'",
        ));
    }
    if bool_param(params, "include_children", false) {
        objects = expand_members(&Hierarchy::gather(ctx.engine)?, &objects);
    }
    let fill = params.get("fill").and_then(Value::as_f64).unwrap_or(0.8);
    if !(fill > 0.0 && fill <= 10.0) {
        return Err(validation(format!(
            "fill must be above 0 and at most 10 (got {fill})"
        )));
    }
    let axis = FillAxis::parse(params)?;
    let fill_mode = FillMode::parse(params)?;
    // None: distance for a perspective camera, lens for an orthographic one (decided below).
    let mode = match params.get("mode").and_then(Value::as_str) {
        None => None,
        Some("distance") => Some(false),
        Some("lens") => Some(true),
        Some(other) => {
            return Err(validation(format!(
                "mode must be distance or lens (got '{other}')"
            )));
        }
    };
    let center = bool_param(params, "center", true);
    let apply = bool_param(params, "apply", false);
    let frames = frames_param(ctx.engine, params)?;
    // One camera for every frame: 'camera', or the one the frames render with.
    let mut through = params
        .get("camera")
        .and_then(Value::as_str)
        .map(str::to_string);
    let evaluated = frames
        .clone()
        .unwrap_or_else(|| vec![current_frame(ctx.engine)]);
    if let Some(groups) = marker_cameras(ctx.engine, params, &evaluated) {
        if groups.len() > 1 {
            let used: Vec<String> = groups
                .iter()
                .map(|(c, fs)| format!("{c} at frames {}-{}", fs[0], fs[fs.len() - 1]))
                .collect();
            return Err(validation(format!(
                "Timeline markers switch cameras over these frames ({}); camera.fit frames one camera",
                used.join(", ")
            ))
            .with_hint("Pass 'camera', or fit each shot's frames separately (scene.inspect lists the objects)."));
        }
        through = groups.into_iter().next().map(|(camera, _)| camera);
    }
    let plan = Plan::single(ctx.engine, through.as_deref(), frames.as_deref());
    let exact = bool_param(params, "exact", false);
    // The camera's own transform, read where its first world matrix is.
    let mut own = None;
    let g = gather::gather(
        ctx.engine,
        &plan,
        Some(&objects),
        exact,
        if exact { Hold::Meshes } else { Hold::Bounds },
        |engine, frame| {
            frame.camera.check_flat(&frame.camera_name)?;
            if own.is_none() {
                own = Some(object::Own::read(
                    engine,
                    &frame.camera_name,
                    &frame.camera.matrix,
                )?);
            }
            Ok(())
        },
    )?;
    let own = own.ok_or_else(|| validation("no frames to evaluate"))?;
    let camera = g.camera.clone();
    for frame in &g.frames {
        frame.camera.check_flat(&camera)?;
    }
    let cam = g
        .frames
        .first()
        .map(|f| f.camera.clone())
        .ok_or_else(|| validation("no frames to evaluate"))?;
    // An orthographic camera cannot frame by distance, so an omitted mode means lens there.
    let lens_mode = mode.unwrap_or(!cam.perspective());
    // Objects without a mesh are measured by their bounds whatever was asked.
    let exact = g
        .frames
        .iter()
        .any(|f| f.objects.iter().any(|o| o.mesh.is_some()));
    let (before, _) = fit_measure(&g.frames, [0.0; 3], 1.0, exact);

    let (fitted, converged, after, per_frame) = if lens_mode {
        // A zoom scales every frame's extent about the principal point, so one factor fits
        // the union exactly (exact silhouettes too: they are measured as view ratios); min_frame
        // zooms until the smallest frame reaches fill, at most until the union meets an edge.
        // An orthographic zoom keeps the camera where it is, so centring shifts it sideways
        // first (direction unchanged: an isometric angle stays), in scene units equal
        // to the union's frame midpoint distance from the axes.
        let shift = if center && !cam.perspective() {
            let Some(bounds) = before
                .bounds
                .filter(|_| !before.near_clipped && !before.behind)
            else {
                return Err(not_in_front(
                    "Aim the camera at the objects first, or use mode \"distance\" on a perspective camera.",
                ));
            };
            let [x0, x1, y0, y1] = cam.plane;
            let (cu, cv) = cam.to_frame(0.0, 0.0);
            let dx = ((bounds[0] + bounds[2]) * 0.5 - cu) * (x1 - x0);
            let dy = ((bounds[1] + bounds[3]) * 0.5 - cv) * (y1 - y0);
            let right = normalize(column(&cam.matrix, 0));
            let up = normalize(column(&cam.matrix, 1));
            add(scale(right, dx), scale(up, dy))
        } else {
            [0.0; 3]
        };
        let shifted_cam = cam.moved_to(add(cam.location(), shift));
        let (aligned, aligned_frames) = fit_measure(&g.frames, shift, 1.0, exact);
        let current = match fill_mode {
            FillMode::Union => aligned.bounds.map(|b| axis.extent(b)),
            FillMode::MinFrame => least_extent(axis, &aligned_frames)
                .zip(aligned.bounds)
                .map(|(least, b)| least.max(fill / in_frame_zoom(&shifted_cam, b))),
        }
        .filter(|e| e.is_finite() && *e > EPS && !aligned.near_clipped && !aligned.behind);
        let Some(current) = current else {
            return Err(not_in_front(
                "Use mode \"distance\" (moves the camera along its view axis) or aim the camera at the objects first.",
            ));
        };
        let k = fill / current;
        let (after, per_frame) = fit_measure(&g.frames, shift, k, exact);
        (shifted_cam.zoomed(k), true, after, per_frame)
    } else {
        if !cam.perspective() {
            return Err(invalid_state(format!(
                "Camera '{camera}' is orthographic; distance does not change its framing"
            ))
            .with_hint("Use mode \"lens\", which sets ortho_scale for orthographic cameras."));
        }
        let corners = somewhere(
            g.frames
                .iter()
                .flat_map(|f| f.objects.iter().flat_map(|o| o.corners()))
                .collect(),
        );
        let group = Ball::around(&corners).ok_or_else(|| unusable(&camera))?;
        let origin = cam.location();
        let start = fit_start(&cam, &group, fill, center);
        let measured = |location: V3, exact: bool| {
            let (union, frames) = fit_measure(&g.frames, sub(location, origin), 1.0, exact);
            let extent = fill_mode.extent(axis, fill, &union, &frames);
            (union, extent)
        };
        let bounds = Descent {
            fill,
            center,
            iterations: 200,
            tolerance: 1e-7,
        };
        let (mut loc, mut converged) =
            fit_distance(&cam, start, &group, &bounds, |l| measured(l, false));
        if exact {
            // Silhouette extents change with the camera position: refine from the bounds
            // solution, re-measuring the vertices from each candidate position.
            let silhouette = Descent {
                iterations: 12,
                tolerance: 1e-5,
                ..bounds
            };
            (loc, converged) = fit_distance(&cam, loc, &group, &silhouette, |l| measured(l, true));
        }
        let (after, per_frame) = fit_measure(&g.frames, sub(loc, origin), 1.0, exact);
        (cam.moved_to(loc), converged, after, per_frame)
    };

    // min_frame: the frame with the smallest fill after the fit, and whether it falls short.
    let binding = (fill_mode == FillMode::MinFrame && g.frames.len() > 1)
        .then(|| {
            g.frames
                .iter()
                .zip(&per_frame)
                .filter_map(|(f, p)| p.bounds.map(|b| (f.frame, axis.extent(b))))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        })
        .flatten();
    let short_of_fill = binding.is_some_and(|(_, least)| least < fill - 1e-4);

    // Animation re-evaluates fitted channels on the next frame change, replacing the fit.
    let fitted_props: Vec<&str> = match (lens_mode, cam.perspective()) {
        (false, _) => vec!["location"],
        (true, true) => vec!["lens"],
        // An orthographic lens fit that centres writes the location too.
        (true, false) if center => vec!["ortho_scale", "location"],
        (true, false) => vec!["ortho_scale"],
    };
    let data_paths: Vec<String> = fitted_props.iter().map(|p| format!("data.{p}")).collect();
    let mut paths: Vec<&str> = fitted_props.clone();
    paths.extend(data_paths.iter().map(String::as_str));
    if fitted_props.contains(&"location") {
        // The delta is added to the location, so a key on it moves the camera as well.
        paths.push("delta_location");
    }
    let on_data: &[&str] = if lens_mode { &fitted_props } else { &[] };
    let animated = own.animated(ctx.engine, &paths, on_data);
    // A zoom may leave a lens or a view plane no number holds.
    if !(fitted.location().iter().all(|x| x.is_finite())
        && fitted.lens.is_finite()
        && fitted.ortho_scale.is_finite()
        && fitted.check_flat(&camera).is_ok())
    {
        return Err(unusable(&camera));
    }
    if apply {
        if !lens_mode || (!cam.perspective() && center) {
            let local = own.local(&fitted.matrix);
            own.set_location(ctx.engine, local.location)?;
        }
        if lens_mode {
            let (property, value) = if cam.perspective() {
                ("lens", fitted.lens)
            } else {
                ("ortho_scale", fitted.ortho_scale)
            };
            own.set_optics(ctx.engine, property, value)?;
        }
        ctx.engine.flush_deferred_eval().map_err(shim)?;
    }
    let mut out = json!({
        "camera": camera,
        "mode": if lens_mode { "lens" } else { "distance" },
        "frame": g.frames[0].frame,
        "frame_count": g.frames.len(),
        "source": if exact { "mesh" } else { "bounds" },
        "fill_target": r5(fill),
        "fill_axis": axis.name(),
        "fill_mode": fill_mode.name(),
        "applied": apply,
        "converged": converged && !short_of_fill,
        "before": fit_state(&cam, &before, axis),
        "after": fit_state(&fitted, &after, axis),
    });
    let mut warnings = Vec::new();
    if !animated.is_empty() {
        let names = fitted_props.join(" and ");
        let verb = if fitted_props.len() > 1 { "are" } else { "is" };
        warnings.push(format!(
            "Camera '{camera}' {names} {verb} animated ({}): the next frame change re-evaluates it and loses the fit. Key the fitted value at the frames you need, or remove the animation.",
            animated.join(", ")
        ));
    }
    if let Some((frame, least)) = binding.filter(|_| short_of_fill) {
        warnings.push(format!(
            "fill_mode min_frame: frame {frame} reaches only {} of fill {}; more would push the group out of the frame.",
            r5(least),
            r5(fill)
        ));
    }
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    if let Some((frame, _)) = binding {
        out["binding_frame"] = json!(frame);
    }
    if g.frames.len() > 1 {
        out["per_frame"] = g
            .frames
            .iter()
            .zip(&per_frame)
            .map(|(f, p)| {
                json!({
                    "frame": f.frame,
                    "fill": p.bounds.map(|b| r5(axis.extent(b))),
                    "visible_fraction": r5(p.visible_fraction()),
                    "cropped": p.cropped(),
                })
            })
            .collect();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::camera::project::fixtures;
    use crate::native_core_ops::geom::math::{distance, transform_point};
    use crate::native_core_ops::geom::{CameraView, author, capture};
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::Kind;
    use ba_core::engine_abi::ErrorCode;

    fn floats(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("not an array: {value}"))
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    }

    fn close(actual: &Value, expected: &[f64], tolerance: f64) {
        let actual = floats(actual);
        assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= tolerance, "{actual:?} vs {expected:?}");
        }
    }

    fn camera_data(h: &Harness) -> author::Handle {
        let object = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.ptr(object, "data").unwrap().unwrap()
    }

    /// The share of the frame the projected bounds span along each axis, and their centre.
    fn framing(h: &mut Harness, params: Value) -> ([f64; 2], [f64; 2]) {
        let out = h.ok("camera.project", params);
        let b = floats(&out["objects"][0]["bounds"]);
        (
            [b[2] - b[0], b[3] - b[1]],
            [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5],
        )
    }

    #[test]
    fn distance_fit_fills_and_centres() {
        for (axis, fill, exact) in [
            ("max", 0.5, false),
            ("width", 0.3, false),
            ("height", 0.9, false),
            ("max", 0.6, true),
        ] {
            let mut h = Harness::factory();
            let before = h.engine.exact_save().to_vec();
            let params =
                json!({"objects": ["Cube"], "fill": fill, "fill_axis": axis, "exact": exact});
            let dry = h.ok("camera.fit", params.clone());
            assert_eq!(h.engine.exact_save(), before.as_slice());
            assert!(!h.state.dirty);
            assert_eq!(dry["applied"], false);
            assert_eq!(dry["mode"], "distance");
            assert_eq!(dry["converged"], true);
            assert_eq!(dry["source"], if exact { "mesh" } else { "bounds" });
            assert_eq!(dry["fill_axis"], axis);
            assert_eq!(dry["fill_mode"], "union");
            assert_eq!(dry["frame_count"], 1);
            assert!(dry.get("warnings").is_none() && dry.get("per_frame").is_none());
            assert!((dry["after"]["fill"].as_f64().unwrap() - fill).abs() < 1e-4);
            assert_ne!(dry["before"]["location"], dry["after"]["location"]);
            assert_eq!(dry["before"]["lens"], dry["after"]["lens"]);

            let mut with_apply = params.clone();
            with_apply["apply"] = json!(true);
            let applied = h.ok("camera.fit", with_apply);
            assert_eq!(applied["applied"], true);
            assert_eq!(applied["after"], dry["after"]);
            assert!(h.state.dirty);
            assert_ne!(h.engine.exact_save(), before.as_slice());
            let cam = capture::camera(&h.engine, None).unwrap();
            assert!(
                distance(cam.location(), {
                    let l = floats(&applied["after"]["location"]);
                    [l[0], l[1], l[2]]
                }) < 1e-4
            );

            let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"], "exact": exact}));
            let measured = match axis {
                "width" => extent[0],
                "height" => extent[1],
                _ => extent[0].max(extent[1]),
            };
            assert!(
                (measured - fill).abs() < 0.01 * fill,
                "{axis} {measured} vs {fill}"
            );
            assert!(
                (centre[0] - 0.5).abs() < 1e-3 && (centre[1] - 0.5).abs() < 1e-3,
                "{centre:?}"
            );
            // The camera kept its direction.
            let rotated = capture::camera(&Harness::factory().engine, None).unwrap();
            assert!(distance(cam.forward(), rotated.forward()) < 1e-6);
        }
    }

    #[test]
    fn distance_fit_without_centring_moves_along_the_view_axis() {
        let mut h = Harness::factory();
        author::set_location(&mut h.engine, "Cube", [0.5, 0.5, 0.0]).unwrap();
        let start = capture::camera(&h.engine, None).unwrap();
        let (_, off_centre) = framing(&mut h, json!({"objects": ["Cube"]}));
        h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "fill": 0.4, "center": false, "apply": true}),
        );
        let cam = capture::camera(&h.engine, None).unwrap();
        let moved = sub(cam.location(), start.location());
        assert!(length(moved) > 0.5);
        assert!(distance(normalize(moved), scale(start.forward(), -1.0)) < 1e-4);
        let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"]}));
        assert!((extent[0].max(extent[1]) - 0.4).abs() < 0.004);
        assert!((centre[0] - 0.5).abs() > 0.01 && (off_centre[0] - 0.5).abs() > 0.01);
    }

    #[test]
    fn lens_fit_zooms_a_perspective_camera() {
        let mut h = Harness::factory();
        let start = capture::camera(&h.engine, None).unwrap();
        let (extent, _) = framing(&mut h, json!({"objects": ["Cube"]}));
        let out = h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "fill": 0.25, "mode": "lens", "apply": true}),
        );
        assert_eq!(out["mode"], "lens");
        assert_eq!(out["before"]["location"], out["after"]["location"]);
        let cam = capture::camera(&h.engine, None).unwrap();
        assert!(distance(cam.location(), start.location()) < 1e-9);
        let expected = start.lens_mm * 0.25 / extent[0].max(extent[1]);
        assert!(
            (cam.lens_mm - expected).abs() < 1e-2,
            "{} vs {expected}",
            cam.lens_mm
        );
        assert!((out["after"]["lens"].as_f64().unwrap() - expected).abs() < 1e-2);
        let (extent, _) = framing(&mut h, json!({"objects": ["Cube"]}));
        assert!(
            (extent[0].max(extent[1]) - 0.25).abs() < 0.0025,
            "{extent:?}"
        );

        // Behind the camera a zoom cannot frame anything.
        author::set_location(&mut h.engine, "Cube", scale(start.location(), 2.0)).unwrap();
        let before = h.engine.exact_save().to_vec();
        let err = h.err(
            "camera.fit",
            json!({"objects": ["Cube"], "mode": "lens", "apply": true}),
        );
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn an_orthographic_camera_is_fitted_by_its_scale() {
        for exact in [false, true] {
            let mut h = Harness::factory();
            let data = camera_data(&h);
            h.engine.set_json(data, "type", json!("ORTHO")).unwrap();
            h.engine.set_json(data, "ortho_scale", json!(20.0)).unwrap();
            author::set_location(&mut h.engine, "Cube", [1.0, 2.0, 0.5]).unwrap();
            let start = capture::camera(&h.engine, None).unwrap();
            let before = h.engine.exact_save().to_vec();
            let params =
                json!({"objects": ["Cube"], "fill": 0.7, "fill_axis": "height", "exact": exact});
            let dry = h.ok("camera.fit", params.clone());
            assert_eq!(h.engine.exact_save(), before.as_slice());
            assert_eq!(dry["mode"], "lens");
            let mut with_apply = params;
            with_apply["apply"] = json!(true);
            let applied = h.ok("camera.fit", with_apply);
            assert_eq!(applied["after"], dry["after"]);
            let cam = capture::camera(&h.engine, None).unwrap();
            assert!(
                (cam.ortho_scale - applied["after"]["ortho_scale"].as_f64().unwrap()).abs() < 1e-4
            );
            assert!(cam.ortho_scale < 20.0);
            // Centring slid the camera sideways, not along its view axis.
            let moved = sub(cam.location(), start.location());
            assert!(length(moved) > 0.1 && dot(moved, start.forward()).abs() < 1e-5);
            let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"], "exact": exact}));
            assert!((extent[1] - 0.7).abs() < 0.007, "{extent:?}");
            assert!(
                (centre[0] - 0.5).abs() < 1e-3 && (centre[1] - 0.5).abs() < 1e-3,
                "{centre:?}"
            );

            // Without centring only the scale changes.
            let at = cam.location();
            h.ok(
                "camera.fit",
                json!({"objects": ["Cube"], "fill": 0.2, "center": false, "apply": true}),
            );
            let cam = capture::camera(&h.engine, None).unwrap();
            assert!(distance(cam.location(), at) < 1e-9);
            let (extent, _) = framing(&mut h, json!({"objects": ["Cube"]}));
            assert!((extent[0].max(extent[1]) - 0.2).abs() < 0.002, "{extent:?}");

            let err = h.err(
                "camera.fit",
                json!({"objects": ["Cube"], "mode": "distance"}),
            );
            assert_eq!(err.code, ErrorCode::InvalidState);
        }
    }

    #[test]
    fn a_parented_camera_with_deltas_is_written_in_its_own_space() {
        let mut h = Harness::factory();
        let rig = h.engine.create_object("Rig", None).unwrap();
        h.engine
            .set_json(rig, "location", json!([1.0, -2.0, 0.5]))
            .unwrap();
        h.engine
            .set_json(rig, "rotation_euler", json!([0.2, -0.3, 0.9]))
            .unwrap();
        h.engine
            .set_json(rig, "scale", json!([2.0, 2.0, 2.0]))
            .unwrap();
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.set_ptr(camera, "parent", Some(rig)).unwrap();
        // A parent inverse that turns a quarter about Z and moves, column by column.
        let inverse = [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, -1.5, 2.0, 1.0,
        ];
        h.engine
            .set_json(camera, "matrix_parent_inverse", json!(inverse))
            .unwrap();
        h.engine
            .set_json(camera, "delta_location", json!([0.4, 0.1, -0.2]))
            .unwrap();
        let start = capture::camera(&h.engine, None).unwrap();
        let out = h.ok(
            "camera.fit",
            json!({"objects": ["Cube", "Light"], "fill": 0.6, "apply": true}),
        );
        assert_eq!(out["converged"], true);
        let cam = capture::camera(&h.engine, None).unwrap();
        let l = floats(&out["after"]["location"]);
        assert!(
            distance(cam.location(), [l[0], l[1], l[2]]) < 1e-4,
            "{:?} {l:?}",
            cam.location()
        );
        assert!(distance(cam.forward(), start.forward()) < 1e-5);
        let out = h.ok("camera.project", json!({"objects": ["Cube", "Light"]}));
        let rows = out["objects"].as_array().unwrap();
        let (a, b) = (floats(&rows[0]["bounds"]), floats(&rows[1]["bounds"]));
        let union = [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ];
        let extent = (union[2] - union[0]).max(union[3] - union[1]);
        assert!((extent - 0.6).abs() < 0.006, "{extent}");
        assert!(
            (union[0] + union[2] - 1.0).abs() < 2e-3 && (union[1] + union[3] - 1.0).abs() < 2e-3
        );
    }

    #[test]
    fn a_range_is_fitted_as_one_group_or_frame_by_frame() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [0.0, 6.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let range = json!({"objects": ["Cube"], "frame_start": 1, "frame_end": 11, "frame_step": 10, "fill": 0.8});
        let union = h.ok("camera.fit", range.clone());
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(
            (&union["frame"], &union["frame_count"]),
            (&json!(1), &json!(2))
        );
        assert!((union["after"]["fill"].as_f64().unwrap() - 0.8).abs() < 1e-4);
        let frames = union["per_frame"].as_array().unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1]["frame"], 11);
        assert!(
            frames
                .iter()
                .all(|f| f["fill"].as_f64().unwrap() < 0.8 && f["visible_fraction"] == 1.0)
        );
        assert!(union.get("binding_frame").is_none());

        // Each frame cannot reach 0.8 while both stay in frame: the fit reports how far it got.
        let mut each = range;
        each["fill_mode"] = json!("min_frame");
        each["fill"] = json!(0.3);
        let least = h.ok("camera.fit", each);
        assert_eq!(least["fill_mode"], "min_frame");
        let fills: Vec<f64> = least["per_frame"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["fill"].as_f64().unwrap())
            .collect();
        let smallest = fills.iter().copied().fold(f64::INFINITY, f64::min);
        let binding = least["binding_frame"].as_i64().unwrap();
        assert_eq!(fills[if binding == 1 { 0 } else { 1 }], smallest);
        if least["converged"] == true {
            assert!((smallest - 0.3).abs() < 1e-3, "{fills:?}");
        } else {
            assert!(smallest < 0.3 && least["warnings"][0].as_str().unwrap().contains("min_frame"));
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // A fit at another frame is written where the scene stands.
        let out = h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "frame": 11, "fill": 0.5, "apply": true}),
        );
        assert_eq!(
            (&out["frame"], &out["frame_count"]),
            (&json!(11), &json!(1))
        );
        assert_eq!(h.engine.frame(), 1);
        let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"], "frame": 11}));
        assert!((extent[0].max(extent[1]) - 0.5).abs() < 0.005, "{extent:?}");
        assert!((centre[0] - 0.5).abs() < 1e-3 && (centre[1] - 0.5).abs() < 1e-3);
        let (_, elsewhere) = framing(&mut h, json!({"objects": ["Cube"]}));
        assert!((elsewhere[0] - 0.5).abs() > 0.05 || (elsewhere[1] - 0.5).abs() > 0.05);
    }

    #[test]
    fn animation_on_a_fitted_channel_is_named() {
        let mut h = Harness::factory();
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine
            .keyframe_insert(camera, "location", 1, Some(1.0))
            .unwrap();
        let out = h.ok("camera.fit", json!({"objects": ["Cube"]}));
        let warning = out["warnings"][0].as_str().unwrap();
        assert!(
            warning.contains("location is animated (location[1] F-curve)"),
            "{warning}"
        );
        let out = h.ok("camera.fit", json!({"objects": ["Cube"], "mode": "lens"}));
        assert!(out.get("warnings").is_none());
        let data = camera_data(&h);
        h.engine
            .keyframe_insert(data, "lens", -1, Some(1.0))
            .unwrap();
        let out = h.ok("camera.fit", json!({"objects": ["Cube"], "mode": "lens"}));
        let warning = out["warnings"][0].as_str().unwrap();
        assert!(
            warning.contains("lens is animated (lens[0] F-curve)"),
            "{warning}"
        );
    }

    #[test]
    fn a_failed_write_leaves_the_camera_alone() {
        let mut h = Harness::factory();
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.driver_add(camera, "location", 2).unwrap();
        let before = h.engine.exact_save().to_vec();
        let dry = h.ok("camera.fit", json!({"objects": ["Cube"]}));
        let warning = dry["warnings"][0].as_str().unwrap();
        assert!(warning.contains("location[2] driver"), "{warning}");
        let err = h.err("camera.fit", json!({"objects": ["Cube"], "apply": true}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert!(err.message.contains("driver"), "{}", err.message);
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert!(!h.state.dirty);
    }

    #[test]
    fn framing_requests_are_validated() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        for (params, code) in [
            (json!({}), ErrorCode::ValidationError),
            (json!({"objects": []}), ErrorCode::ValidationError),
            (
                json!({"objects": ["Cube"], "fill": 0.0}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"objects": ["Cube"], "fill_axis": "depth"}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"objects": ["Cube"], "solve": "pose"}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"objects": ["Cube"], "render": "/x.png"}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"objects": ["Cube"], "frame": 1, "frame_end": 4}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"objects": ["Cube"], "camera": "Cube"}),
                ErrorCode::ValidationError,
            ),
            (json!({"objects": ["Nope"]}), ErrorCode::NotFound),
            (
                json!({"objects": ["Cube"], "camera": "Nope"}),
                ErrorCode::NotFound,
            ),
            (
                json!({"points": [], "reference": "/x.png"}),
                ErrorCode::ValidationError,
            ),
        ] {
            let err = h.err("camera.fit", params.clone());
            assert_eq!(err.code, code, "{params}: {}", err.message);
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
        let err = Harness::empty().err("camera.fit", json!({"objects": ["Cube"]}));
        assert_eq!(err.code, ErrorCode::NotFound);
    }

    /// The pixel a world point shows at, as the points of a solve give it.
    fn pixel(cam: &CameraView, p: V3) -> [f64; 2] {
        let [u, v, _] = cam.project(p).unwrap();
        [
            u * f64::from(cam.resolution[0]),
            (1.0 - v) * f64::from(cam.resolution[1]),
        ]
    }

    const CLOUD: [V3; 8] = [
        [1.0, 1.0, 1.0],
        [-1.0, 1.2, 0.4],
        [1.5, -1.0, -0.6],
        [-1.2, -0.8, 1.1],
        [0.2, 0.3, -1.4],
        [2.0, 0.4, 0.2],
        [-0.4, 2.1, -0.3],
        [0.6, -1.9, 0.9],
    ];

    fn pose_error(a: &CameraView, b: &CameraView) -> f64 {
        (0..3)
            .map(|c| {
                distance(
                    normalize(column(&a.matrix_world, c)),
                    normalize(column(&b.matrix_world, c)),
                )
            })
            .fold(distance(a.location(), b.location()), f64::max)
    }

    #[test]
    fn points_recover_a_known_pose_and_lens() {
        for (solve, mode) in [
            ("pose", "XYZ"),
            ("pose", "QUATERNION"),
            ("pose_lens", "ZXY"),
        ] {
            let mut h = Harness::factory();
            let camera = author::object_handle(&h.engine, "Camera").unwrap();
            let data = camera_data(&h);
            if solve == "pose_lens" {
                h.engine.set_json(data, "lens", json!(35.0)).unwrap();
            }
            let truth = capture::camera(&h.engine, None).unwrap();
            let mut points: Vec<Value> = CLOUD
                .iter()
                .map(|p| json!({"world": p, "pixel": pixel(&truth, *p)}))
                .collect();
            // An object's origin and a vertex of its mesh stand for their world points.
            author::set_transform(
                &mut h.engine,
                "Cube",
                Some([0.5, -0.5, 0.25]),
                Some([0.1, 0.2, 0.3]),
                None,
            )
            .unwrap();
            let cube = capture::object(&h.engine, "Cube").unwrap();
            let corner = author::read_mesh(&h.engine, "Cube").unwrap().positions[5];
            let corner = transform_point(
                &cube.matrix_world,
                [corner[0], corner[1], corner[2]].map(f64::from),
            );
            points.push(json!({"object": "Cube", "pixel": pixel(&truth, cube.location_world())}));
            points.push(json!({"object": "Cube", "vertex": 5, "pixel": pixel(&truth, corner)}));

            // Start from somewhere else, in another rotation mode.
            h.engine
                .set_json(camera, "rotation_mode", json!(mode))
                .unwrap();
            h.engine
                .set_json(camera, "location", json!([5.5, -8.0, 3.0]))
                .unwrap();
            if mode == "QUATERNION" {
                h.engine
                    .set_json(
                        camera,
                        "rotation_quaternion",
                        json!([0.75, 0.45, 0.25, 0.4]),
                    )
                    .unwrap();
            } else {
                h.engine
                    .set_json(camera, "rotation_euler", json!([1.0, 0.1, 0.6]))
                    .unwrap();
            }
            if solve == "pose_lens" {
                h.engine.set_json(data, "lens", json!(60.0)).unwrap();
            }
            let before = h.engine.exact_save().to_vec();
            let params = json!({"points": points, "solve": solve});
            let dry = h.ok("camera.fit", params.clone());
            assert_eq!(h.engine.exact_save(), before.as_slice());
            assert_eq!(
                (&dry["solve"], &dry["applied"]),
                (&json!(solve), &json!(false))
            );
            assert_eq!(dry["converged"], true);
            assert_eq!(dry["points"], 10);
            assert_eq!(dry["rotation_mode"], mode);
            assert!(dry["rms_px_before"].as_f64().unwrap() > 50.0);
            assert!(dry["rms_px"].as_f64().unwrap() < 1e-3, "{}", dry["rms_px"]);
            assert_eq!(dry["residual_px"].as_array().unwrap().len(), 10);
            assert!((dry["lens"].as_f64().unwrap() - truth.lens_mm).abs() < 1e-3);
            let solved: Vec<Vec<f64>> = dry["matrix_world"]
                .as_array()
                .unwrap()
                .iter()
                .map(floats)
                .collect();
            for (r, row) in solved.iter().enumerate().take(3) {
                for (c, cell) in row.iter().enumerate() {
                    assert!((cell - truth.matrix_world[r][c]).abs() < 1e-4, "{solved:?}");
                }
            }

            let mut with_apply = params;
            with_apply["apply"] = json!(true);
            let applied = h.ok("camera.fit", with_apply);
            assert_eq!(applied["location"], dry["location"]);
            let cam = capture::camera(&h.engine, None).unwrap();
            assert!(
                pose_error(&cam, &truth) < 1e-4,
                "{solve} {mode}: {}",
                pose_error(&cam, &truth)
            );
            assert!((cam.lens_mm - truth.lens_mm).abs() < 1e-3);
            let key = if mode == "QUATERNION" {
                "rotation_quaternion"
            } else {
                "rotation_euler"
            };
            let written = floats(&h.engine.get_json(camera, key).unwrap());
            for (w, r) in written.iter().zip(floats(&applied[key])) {
                assert!((w - r).abs() < 1e-5, "{written:?} vs {}", applied[key]);
            }
        }
    }

    #[test]
    fn the_lens_alone_is_solved_from_points() {
        let mut h = Harness::factory();
        let data = camera_data(&h);
        h.engine.set_json(data, "lens", json!(85.0)).unwrap();
        let truth = capture::camera(&h.engine, None).unwrap();
        let points: Vec<Value> = CLOUD[..3]
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&truth, *p)}))
            .collect();
        h.engine.set_json(data, "lens", json!(30.0)).unwrap();
        let out = h.ok(
            "camera.fit",
            json!({"points": points, "solve": "lens", "apply": true}),
        );
        assert!((out["lens"].as_f64().unwrap() - 85.0).abs() < 1e-3);
        assert!(out.get("warnings").is_none());
        let cam = capture::camera(&h.engine, None).unwrap();
        assert!((cam.lens_mm - 85.0).abs() < 1e-3);
        assert!(pose_error(&cam, &truth) < 1e-9);

        // A key on the lens is named, on the camera data or through the object.
        let object = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine
            .keyframe_insert(object, "data.lens", -1, Some(1.0))
            .unwrap();
        h.engine
            .keyframe_insert(data, "lens", -1, Some(1.0))
            .unwrap();
        let out = h.ok("camera.fit", json!({"points": points, "solve": "lens"}));
        let warning = out["warnings"][0].as_str().unwrap();
        assert!(
            warning.contains("(data.lens[0] F-curve, lens[0] F-curve)"),
            "{warning}"
        );
    }

    #[test]
    fn solves_that_points_do_not_determine_are_refused() {
        let mut h = Harness::factory();
        let cam = capture::camera(&h.engine, None).unwrap();
        let pair = |p: V3| json!({"world": p, "pixel": pixel(&cam, p)});
        let before = h.engine.exact_save().to_vec();
        let few: Vec<Value> = CLOUD[..3].iter().map(|p| pair(*p)).collect();
        let line: Vec<Value> = (0..6)
            .map(|i| pair([f64::from(i) * 0.3, 0.0, 0.0]))
            .collect();
        let plane: Vec<Value> = (0..8)
            .map(|i| pair([f64::from(i % 3), f64::from(i / 3), 0.0]))
            .collect();
        for (params, code) in [
            (
                json!({"points": few, "apply": true}),
                ErrorCode::InvalidState,
            ),
            (
                json!({"points": line, "apply": true}),
                ErrorCode::InvalidState,
            ),
            (
                json!({"points": plane, "solve": "pose_lens"}),
                ErrorCode::InvalidState,
            ),
            (
                json!({"points": [{"pixel": [1, 2]}]}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"points": [{"world": [0, 0, 0], "object": "Cube", "pixel": [1, 2]}]}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"points": few, "fill": 0.5}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"points": few, "frame_start": 1}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"points": few, "solve": "focus"}),
                ErrorCode::ValidationError,
            ),
        ] {
            let err = h.err("camera.fit", params.clone());
            assert_eq!(err.code, code, "{params}: {}", err.message);
        }
        let mut named: Vec<Value> = CLOUD[..5].iter().map(|p| pair(*p)).collect();
        named.push(json!({"object": "Nope", "pixel": [3, 4]}));
        assert_eq!(
            h.err("camera.fit", json!({"points": named})).code,
            ErrorCode::NotFound
        );
        let mut vertex: Vec<Value> = CLOUD[..5].iter().map(|p| pair(*p)).collect();
        vertex.push(json!({"object": "Cube", "vertex": 99, "pixel": [3, 4]}));
        let err = h.err("camera.fit", json!({"points": vertex}));
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(err.message, "points[5]: 'Cube' has no mesh vertex 99");
        assert_eq!(h.engine.exact_save(), before.as_slice());

        // The engine takes no axis and angle: such a camera reports its solved pose and, until
        // the engine does, refuses to have it written, keeping nothing of it.
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine
            .set_json(camera, "rotation_mode", json!("AXIS_ANGLE"))
            .unwrap();
        let all: Vec<Value> = CLOUD.iter().map(|p| pair(*p)).collect();
        let before = h.engine.exact_save().to_vec();
        let dry = h.ok("camera.fit", json!({"points": all}));
        assert_eq!(dry["rotation_mode"], "AXIS_ANGLE");
        assert_eq!(dry["rotation_axis_angle"].as_array().unwrap().len(), 4);
        match h.call("camera.fit", json!({"points": all, "apply": true})) {
            Ok(applied) => {
                assert_eq!(applied["rotation_axis_angle"], dry["rotation_axis_angle"]);
                let moved = capture::camera(&h.engine, None).unwrap();
                assert!(pose_error(&moved, &cam) < 1e-4);
            }
            Err(err) => {
                assert_eq!(err.code, ErrorCode::InvalidState);
                assert!(err.message.contains("AXIS_ANGLE"), "{}", err.message);
                assert_eq!(h.engine.exact_save(), before.as_slice());
                assert!(!h.state.dirty);
            }
        }

        let data = camera_data(&h);
        h.engine.set_json(data, "type", json!("ORTHO")).unwrap();
        let err = h.err("camera.fit", json!({"points": all}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        let other = h.engine.create(Kind::Camera, "Other").unwrap();
        h.engine.create_object("Other", Some(other)).unwrap();
        assert!(
            h.call("camera.fit", json!({"points": all, "camera": "Other"}))
                .is_ok()
        );
    }

    /// A picture of the scene through `cam`: every pixel's surface point shaded by a pattern
    /// fixed in world space, so two views of the scene show the same texture.
    fn picture(h: &Harness, cam: &CameraView, path: &str) {
        let surfaces: Vec<_> = capture::surfaces(&h.engine)
            .unwrap()
            .iter()
            .map(|s| s.bvh())
            .collect();
        let [width, height] = cam.resolution;
        let shade = |p: V3| {
            let waves = (7.0 * p[0] + 2.0 * p[1]).sin()
                + (3.0 * p[1] - 5.0 * p[2] + p[0]).sin()
                + (11.0 * p[0] - 9.0 * p[1] + 4.0 * p[2]).sin() * 0.5
                + (1.7 * p[0] + 2.3 * p[1] + 1.1 * p[2]).sin();
            (127.0 + 36.0 * waves).clamp(0.0, 255.0) as u8
        };
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            let u = (f64::from(x) + 0.5) / f64::from(width);
            let v = 1.0 - (f64::from(y) + 0.5) / f64::from(height);
            let (origin, direction) = cam.ray(u, v);
            let hit = surfaces
                .iter()
                .filter_map(|bvh| bvh.raycast(origin, direction, 1000.0))
                .min_by(|a, b| a.t.total_cmp(&b.t));
            image::Rgb([hit.map_or(127, |hit| shade(hit.point)); 3])
        });
        image.save(path).unwrap();
    }

    #[test]
    fn a_reference_image_pulls_the_camera_to_its_view() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        h.engine
            .set_json(scene, "render.resolution_x", json!(320))
            .unwrap();
        h.engine
            .set_json(scene, "render.resolution_y", json!(200))
            .unwrap();
        author::create_mesh_object(
            &mut h.engine,
            "Floor",
            &author::cube(1.0),
            Some([0.0, 0.0, -1.2]),
        )
        .unwrap();
        author::set_transform(&mut h.engine, "Floor", None, None, Some([9.0, 9.0, 0.2])).unwrap();
        author::create_mesh_object(
            &mut h.engine,
            "Ball",
            &author::uv_sphere(1.0, 24, 12),
            Some([-2.5, 1.0, 0.0]),
        )
        .unwrap();
        let (reference, render) = (h.path("reference.png"), h.path("render.png"));
        let truth = capture::camera(&h.engine, None).unwrap();
        picture(&h, &truth, &reference);
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        let there = floats(&h.engine.get_json(camera, "location").unwrap());
        let turned = floats(&h.engine.get_json(camera, "rotation_euler").unwrap());
        h.engine
            .set_json(
                camera,
                "location",
                json!([there[0] + 0.25, there[1] - 0.15, there[2] + 0.2]),
            )
            .unwrap();
        h.engine
            .set_json(
                camera,
                "rotation_euler",
                json!([turned[0] + 0.012, turned[1], turned[2] - 0.015]),
            )
            .unwrap();
        let start = capture::camera(&h.engine, None).unwrap();
        picture(&h, &start, &render);
        let before = h.engine.exact_save().to_vec();
        let params = json!({"reference": reference, "render": render});
        let dry = h.ok("camera.fit", params.clone());
        assert_eq!(h.engine.exact_save(), before.as_slice());
        assert_eq!(
            (&dry["solve"], &dry["applied"]),
            (&json!("pose"), &json!(false))
        );
        assert!(dry.get("reference_crop").is_none() && dry.get("residual_px").is_none());
        let matches = &dry["matches"];
        assert_eq!(matches["cells"], 60);
        assert!(matches["used"].as_u64().unwrap() >= 20, "{matches}");
        assert_eq!(
            matches["surface"].as_u64().unwrap(),
            matches["used"].as_u64().unwrap() + matches["rejected"].as_u64().unwrap()
        );
        let levels = dry["levels"].as_array().unwrap();
        assert!(
            !levels.is_empty() && levels[levels.len() - 1]["scale"] == 1,
            "{levels:?}"
        );
        let (shift, left) = (
            dry["rms_px_before"].as_f64().unwrap(),
            dry["rms_px"].as_f64().unwrap(),
        );
        assert!(shift > 2.0 && left < 0.5 * shift, "{shift} -> {left}");

        let mut with_apply = params;
        with_apply["apply"] = json!(true);
        let applied = h.ok("camera.fit", with_apply);
        assert_eq!(applied["location"], dry["location"]);
        let cam = capture::camera(&h.engine, None).unwrap();
        let (was, now) = (pose_error(&start, &truth), pose_error(&cam, &truth));
        assert!(now < 0.25 * was, "{was} -> {now}");
        assert_eq!(cam.lens_mm, start.lens_mm);
    }

    #[test]
    fn reference_images_are_checked() {
        let mut h = Harness::factory();
        let cam = capture::camera(&h.engine, None).unwrap();
        let (small, flat) = (h.path("small.png"), h.path("flat.png"));
        image::RgbImage::new(64, 64).save(&small).unwrap();
        image::RgbImage::new(cam.resolution[0] / 4, cam.resolution[1] / 4)
            .save(&flat)
            .unwrap();
        let before = h.engine.exact_save().to_vec();
        for (params, code) in [
            (json!({"reference": flat}), ErrorCode::ValidationError),
            (
                json!({"reference": flat, "render": h.path("none.png")}),
                ErrorCode::NotFound,
            ),
            (
                json!({"reference": h.path("none.png"), "render": flat}),
                ErrorCode::NotFound,
            ),
            (
                json!({"reference": flat, "render": small}),
                ErrorCode::ValidationError,
            ),
            (
                json!({"reference": flat, "render": flat, "exact": true}),
                ErrorCode::ValidationError,
            ),
            // Nothing to match in an image without texture.
            (
                json!({"reference": flat, "render": flat, "apply": true}),
                ErrorCode::InvalidState,
            ),
        ] {
            let err = h.err("camera.fit", params.clone());
            assert_eq!(err.code, code, "{params}: {}", err.message);
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// Keys the camera's location and rotation at frame 1 as they are and at frame 11 moved
    /// and turned, and leaves the scene at frame 1: the stored values are frame 11's.
    fn keyframed_camera(h: &mut Harness) -> ([f64; 3], [f64; 3]) {
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        let read = |h: &Harness, path: &str| {
            let v = floats(&h.engine.get_json(camera, path).unwrap());
            [v[0], v[1], v[2]]
        };
        let (location, rotation) = (read(h, "location"), read(h, "rotation_euler"));
        for path in ["location", "rotation_euler"] {
            h.engine
                .keyframe_insert(camera, path, -1, Some(1.0))
                .unwrap();
        }
        h.engine
            .set_json(
                camera,
                "location",
                json!([location[0], location[1] + 10.0, location[2] - 2.0]),
            )
            .unwrap();
        h.engine
            .set_json(
                camera,
                "rotation_euler",
                json!([rotation[0] - 0.4, rotation[1] + 0.3, rotation[2] + 0.9]),
            )
            .unwrap();
        for path in ["location", "rotation_euler"] {
            h.engine
                .keyframe_insert(camera, path, -1, Some(11.0))
                .unwrap();
        }
        h.engine.frame_set(1).unwrap();
        assert!((read(h, "location")[1] - location[1] - 10.0).abs() < 1e-5);
        (location, rotation)
    }

    #[test]
    fn a_keyframed_camera_is_solved_in_its_own_space_at_the_frame() {
        let mut h = Harness::factory();
        let (location, rotation) = keyframed_camera(&mut h);
        let truth = capture::camera(&h.engine, None).unwrap();
        assert!(distance(truth.location(), location) < 1e-5);
        let points: Vec<Value> = CLOUD
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&truth, *p)}))
            .collect();
        // The camera already shows the points where they are: its own values at this frame.
        let out = h.ok("camera.fit", json!({"points": points}));
        assert!(out["rms_px_before"].as_f64().unwrap() < 1e-3);
        close(&out["location"], &location, 1e-4);
        close(&out["rotation_euler"], &rotation, 1e-4);
        let warning = out["warnings"][0].as_str().unwrap();
        assert!(warning.contains("location[0] F-curve"), "{warning}");
        assert!(warning.contains("rotation_euler[2] F-curve"), "{warning}");

        // A fit that moves it reports and writes where it moves to, not that plus the key's
        // offset.
        let out = h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "fill": 0.5, "apply": true}),
        );
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        let written = floats(&h.engine.get_json(camera, "location").unwrap());
        close(&out["after"]["location"], &written, 1e-4);
        assert!(distance([written[0], written[1], written[2]], location) > 0.5);
    }

    #[test]
    fn a_parented_keyframed_camera_is_solved_in_its_parents_space() {
        let mut h = Harness::factory();
        let (location, rotation) = keyframed_camera(&mut h);
        let rig = h.engine.create_object("Rig", None).unwrap();
        h.engine
            .set_json(rig, "location", json!([1.0, -2.0, 0.5]))
            .unwrap();
        h.engine
            .set_json(rig, "rotation_euler", json!([0.2, -0.3, 0.9]))
            .unwrap();
        h.engine
            .set_json(rig, "scale", json!([2.0, 2.0, 2.0]))
            .unwrap();
        let camera = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.set_ptr(camera, "parent", Some(rig)).unwrap();
        h.engine
            .set_json(camera, "delta_location", json!([0.4, 0.1, -0.2]))
            .unwrap();
        let truth = capture::camera(&h.engine, None).unwrap();
        let points: Vec<Value> = CLOUD
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&truth, *p)}))
            .collect();
        let out = h.ok("camera.fit", json!({"points": points}));
        close(&out["location"], &location, 1e-4);
        close(&out["rotation_euler"], &rotation, 1e-4);
    }

    fn side_camera(h: &mut Harness) {
        let data = h.engine.create(Kind::Camera, "Side").unwrap();
        let side = h.engine.create_object("Side", Some(data)).unwrap();
        h.engine
            .set_json(side, "location", json!([0.0, -8.0, 0.0]))
            .unwrap();
        h.engine
            .set_json(
                side,
                "rotation_euler",
                json!([std::f64::consts::FRAC_PI_2, 0.0, 0.0]),
            )
            .unwrap();
    }

    #[test]
    fn a_fit_follows_the_marker_camera_and_refuses_a_switch() {
        let mut h = Harness::factory();
        side_camera(&mut h);
        h.engine = fixtures::with_markers(
            &h.engine,
            &[(1, "A", Some("Camera")), (5, "B", Some("Side"))],
        );
        let before = h.engine.exact_save().to_vec();
        let err = h.err(
            "camera.fit",
            json!({"objects": ["Cube"], "frame_start": 3, "frame_end": 6}),
        );
        assert_eq!(err.code, ErrorCode::ValidationError);
        assert_eq!(
            err.message,
            "Timeline markers switch cameras over these frames (Camera at frames 3-4, Side at frames 5-6); camera.fit frames one camera"
        );
        for (params, camera) in [
            (json!({"frame_start": 5, "frame_end": 6}), "Side"),
            (json!({"frame": 2}), "Camera"),
            (json!({"frame": 7}), "Side"),
            (json!({"frame": 7, "camera": "Camera"}), "Camera"),
            (
                json!({"frame_start": 3, "frame_end": 6, "camera": "Side"}),
                "Side",
            ),
        ] {
            let mut params = params;
            params["objects"] = json!(["Cube"]);
            assert_eq!(
                h.ok("camera.fit", params.clone())["camera"],
                camera,
                "{params}"
            );
        }

        // A solve works on the camera its frame renders with too.
        let side = capture::camera(&h.engine, Some("Side")).unwrap();
        let points: Vec<Value> = CLOUD
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&side, *p)}))
            .collect();
        let out = h.ok("camera.fit", json!({"points": points, "frame": 7}));
        assert_eq!(out["camera"], "Side");
        assert!(out["rms_px_before"].as_f64().unwrap() < 1e-3);
        let out = h.ok("camera.fit", json!({"points": points, "frame": 2}));
        assert_eq!(out["camera"], "Camera");
        assert!(out["rms_px_before"].is_null() || out["rms_px_before"].as_f64().unwrap() > 10.0);
        let out = h.ok(
            "camera.fit",
            json!({"points": points, "frame": 2, "camera": "Side"}),
        );
        assert_eq!(out["camera"], "Side");
        assert_eq!(h.engine.exact_save(), before.as_slice());

        let (flat, none) = (h.path("flat.png"), h.path("none.png"));
        image::RgbImage::new(side.resolution[0] / 4, side.resolution[1] / 4)
            .save(&flat)
            .unwrap();
        let _ = none;
        h.engine = fixtures::with_markers(&h.engine, &[(1, "Only", Some("Side"))]);
        let side_data = {
            let object = author::object_handle(&h.engine, "Side").unwrap();
            h.engine.ptr(object, "data").unwrap().unwrap()
        };
        h.engine
            .set_json(side_data, "type", json!("ORTHO"))
            .unwrap();
        // The marker's camera is the one checked: an orthographic one is not solved.
        let err = h.err("camera.fit", json!({"reference": flat, "render": flat}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(
            err.message.contains("Camera 'Side' is orthographic"),
            "{}",
            err.message
        );
    }

    #[test]
    fn requests_past_admission_are_refused() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let cam = capture::camera(&h.engine, None).unwrap();
        let run = |h: &mut Harness, params: Value| {
            h.reg.run(
                "camera.fit",
                &params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            )
        };
        for fill in [json!(0), json!(-0.5), json!(10.5), json!(1e300)] {
            for mode in ["distance", "lens"] {
                let err = run(
                    &mut h,
                    json!({"objects": ["Cube"], "fill": fill, "mode": mode, "apply": true}),
                )
                .unwrap_err();
                assert_eq!(
                    err.code,
                    ErrorCode::ValidationError,
                    "{fill}: {}",
                    err.message
                );
            }
        }
        let mut points: Vec<Value> = CLOUD
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&cam, *p)}))
            .collect();
        for vertex in [json!(-1), json!(2.5), json!("3"), json!(1e30)] {
            points.push(json!({"object": "Cube", "vertex": vertex, "pixel": [1, 2]}));
            let err = run(&mut h, json!({"points": points})).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError, "{vertex}");
            assert_eq!(err.message, "points[8].vertex must be a vertex index");
            points.pop();
        }
        points.push(json!({"object": "Cube", "vertex": 5.0, "pixel": [1, 2]}));
        assert!(run(&mut h, json!({"points": points})).is_ok());

        // Points too far to compute with are refused, not answered with zeros.
        let far: Vec<Value> = CLOUD
            .iter()
            .enumerate()
            .map(|(i, p)| {
                json!({"world": [p[0] * 1e200, p[1] * 1e200, p[2] * 1e200], "pixel": [100 * i, 50 * i]})
            })
            .collect();
        for solve in ["pose", "pose_lens", "lens"] {
            let err = run(
                &mut h,
                json!({"points": far, "solve": solve, "apply": true}),
            )
            .unwrap_err();
            assert_eq!(
                err.code,
                ErrorCode::InvalidState,
                "{solve}: {}",
                err.message
            );
        }
        let wide: Vec<Value> = (0..8)
            .map(|i| json!({"world": CLOUD[i], "pixel": [1e300 * i as f64, -1e300]}))
            .collect();
        for solve in ["pose", "pose_lens", "lens"] {
            match run(&mut h, json!({"points": wide, "solve": solve})) {
                Err(err) => assert_eq!(err.code, ErrorCode::InvalidState, "{}", err.message),
                Ok(out) => {
                    let lens = out["lens"].as_f64().unwrap();
                    assert!(lens.is_finite() && lens > 0.0, "{out}");
                    assert!(out["matrix_world"][0][0].as_f64().unwrap().abs() <= 1.0 + 1e-6);
                }
            }
        }
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn a_fit_frames_the_scenes_object_of_a_shared_name() {
        let build = |namesake: bool| {
            let mut h = Harness::factory();
            author::set_transform(
                &mut h.engine,
                "Cube",
                Some([0.5, -1.0, 0.25]),
                Some([0.1, 0.2, 0.3]),
                None,
            )
            .unwrap();
            if namesake {
                let decoy = author::create_mesh_object(
                    &mut h.engine,
                    "Decoy",
                    &author::cube(3.0),
                    Some([-4.0, 6.0, 1.0]),
                )
                .unwrap();
                let scene = h.engine.active_scene().unwrap();
                let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
                let object = author::object_handle(&h.engine, &decoy).unwrap();
                h.engine.unlink_object(root, object).unwrap();
                h.engine = fixtures::with_object_renamed(&h.engine, "Decoy", "Cube");
            }
            h
        };
        let (mut alone, mut h) = (build(false), build(true));
        for params in [
            json!({"objects": ["Cube"], "fill": 0.5}),
            json!({"objects": ["Cube"], "fill": 0.5, "exact": true}),
            json!({"objects": ["Cube"], "fill": 0.5, "mode": "lens"}),
            json!({"objects": ["Cube"], "fill": 0.5, "include_children": true}),
        ] {
            let (expected, out) = (
                alone.ok("camera.fit", params.clone()),
                h.ok("camera.fit", params.clone()),
            );
            assert_eq!(out["before"], expected["before"], "{params}");
            assert_eq!(out["after"], expected["after"], "{params}");
        }
        h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "fill": 0.5, "apply": true}),
        );
        let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"]}));
        assert!((extent[0].max(extent[1]) - 0.5).abs() < 0.005, "{extent:?}");
        assert!((centre[0] - 0.5).abs() < 1e-3 && (centre[1] - 0.5).abs() < 1e-3);

        // A point named by the object is the scene's object's origin or vertex.
        let cam = capture::camera(&h.engine, None).unwrap();
        let cube = capture::object(&h.engine, "Cube").unwrap();
        assert!(distance(cube.location_world(), [0.5, -1.0, 0.25]) < 1e-6);
        let corner = author::read_mesh(&h.engine, "Cube").unwrap().positions[5];
        let corner = transform_point(
            &cube.matrix_world,
            [corner[0], corner[1], corner[2]].map(f64::from),
        );
        let mut points: Vec<Value> = CLOUD
            .iter()
            .map(|p| json!({"world": p, "pixel": pixel(&cam, *p)}))
            .collect();
        points.push(json!({"object": "Cube", "pixel": pixel(&cam, cube.location_world())}));
        points.push(json!({"object": "Cube", "vertex": 5, "pixel": pixel(&cam, corner)}));
        let out = h.ok("camera.fit", json!({"points": points}));
        assert!(out["rms_px_before"].as_f64().unwrap() < 1e-3, "{out}");
    }

    /// An empty whose parent scales its place out of all numbers, beside the cube. The
    /// engine takes no such place in the scene, so both are outside it, where the file's
    /// own values stand.
    fn with_an_object_nowhere() -> Harness {
        let mut h = Harness::factory();
        let wild = h.engine.create_object("Wild", None).unwrap();
        let lost = h.engine.create_object("Lost", None).unwrap();
        h.engine.set_ptr(lost, "parent", Some(wild)).unwrap();
        h.engine
            .set_json(lost, "location", json!([1.0, 0.0, 0.0]))
            .unwrap();
        let scale = if h.engine.value(wild).unwrap().field("scale").is_some() {
            "scale"
        } else {
            "size"
        };
        let scene = h.engine.active_scene().unwrap();
        let root = h.engine.ptr(scene, "collection").unwrap().unwrap();
        for object in [wild, lost] {
            h.engine.unlink_object(root, object).unwrap();
        }
        h.engine = fixtures::with_id_floats(&h.engine, "OB", "Wild", scale, &[f32::INFINITY]);
        let at = capture::object(&h.engine, "Lost").unwrap().location_world();
        assert!(!at[0].is_finite(), "{at:?}");
        h
    }

    #[test]
    fn a_distance_fit_leaves_out_what_is_nowhere() {
        let mut alone = Harness::factory();
        let mut h = with_an_object_nowhere();
        let before = h.engine.exact_save().to_vec();
        for mode in ["distance", "lens"] {
            for exact in [false, true] {
                let params = |objects: Value| json!({"objects": objects, "mode": mode, "exact": exact, "fill": 0.6});
                let expected = alone.ok("camera.fit", params(json!(["Cube"])));
                let out = h.ok("camera.fit", params(json!(["Lost", "Cube"])));
                assert_eq!(out["converged"], true);
                assert_eq!(out["before"], expected["before"], "{mode} {exact}");
                assert_eq!(out["after"], expected["after"], "{mode} {exact}");
                // With nothing anywhere there is nothing to frame, whatever the mode.
                let err = h.err("camera.fit", params(json!(["Lost"])));
                assert_eq!(err.code, ErrorCode::InvalidState, "{mode}: {}", err.message);
            }
        }
        let err = h.err("camera.fit", json!({"objects": ["Lost"], "apply": true}));
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert_eq!(
            err.message,
            "No finite position or lens of camera 'Camera' frames the objects"
        );
        assert_eq!(h.engine.exact_save(), before.as_slice());
        h.ok(
            "camera.fit",
            json!({"objects": ["Lost", "Cube"], "fill": 0.6, "apply": true}),
        );
        let (extent, centre) = framing(&mut h, json!({"objects": ["Cube"]}));
        assert!((extent[0].max(extent[1]) - 0.6).abs() < 0.006, "{extent:?}");
        assert!((centre[0] - 0.5).abs() < 1e-3 && (centre[1] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn a_zoom_no_number_holds_is_not_a_fit() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        for fill in [1e-310, 5e-324] {
            for (exact, apply) in [(false, false), (true, false), (false, true), (true, true)] {
                let err = h.err(
                    "camera.fit",
                    json!({"objects": ["Cube"], "mode": "lens", "fill": fill, "exact": exact, "apply": apply}),
                );
                assert_eq!(err.code, ErrorCode::InvalidState, "{fill} {exact}");
                assert_eq!(
                    err.message,
                    "No finite position or lens of camera 'Camera' frames the objects"
                );
            }
        }
        let data = camera_data(&h);
        h.engine.set_json(data, "type", json!("ORTHO")).unwrap();
        let ortho = h.engine.exact_save().to_vec();
        for fill in [1e-310, 5e-324] {
            for exact in [false, true] {
                let err = h.err(
                    "camera.fit",
                    json!({"objects": ["Cube"], "fill": fill, "exact": exact, "apply": true}),
                );
                assert_eq!(err.code, ErrorCode::InvalidState, "{fill} {exact}");
            }
        }
        assert_eq!(h.engine.exact_save(), ortho.as_slice());
        assert_ne!(ortho, before);
        // A small fill that numbers do hold is fitted as before.
        let out = h.ok(
            "camera.fit",
            json!({"objects": ["Cube"], "mode": "lens", "fill": 1e-6}),
        );
        assert_eq!(out["converged"], true);
        assert!((out["after"]["fill"].as_f64().unwrap() - 1e-6).abs() < 1e-5);
    }
}
