//! Spatial queries, direct render snapshot preparation, asset I/O, extension state
//! and armature pose helpers shared by the direct-engine C ABI.
use super::EngineCtx;
use crate::passes::{BaColorConfig, BaGlareConfig, BaRenderSettings, apply_glare_rgba8};
use crate::spatial::{BaClearance, BaOverlap, BaSegment};
use crate::{BaStatus, Failure, Result, invalid};
use ba_core::dom::eval::{EvaluatedMesh, evaluated_mesh, evaluated_meshes};
use ba_core::dom::geom::solid::{self, Solid, Welder};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_data_abi::scene_graph::{Id, Snapshot};
use glam::{DVec3, EulerRot, Mat4, Quat, Vec2, Vec3};
use image::{Rgb, RgbImage};
use serde_json::json;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

const ASSET_COUNT_KEY: &str = "ba_asset_count";

pub(super) fn engine_err(e: impl std::fmt::Display) -> Failure {
    (BaStatus::Engine, format!("{e:#}"))
}
pub(super) fn dom<T>(r: ba_core::dom::Result<T>) -> Result<T> {
    r.map_err(super::shim_err)
}
fn anyhow_err(e: anyhow::Error) -> Failure {
    engine_err(e)
}

// ---------------------------------------------------------------------------
// Evaluated world-space geometry helpers
// ---------------------------------------------------------------------------

/// Transform a local point through a BSG1 affine (row-major 3x4).
fn affine_point(a: &[f32; 12], p: [f32; 3]) -> [f64; 3] {
    let x = f64::from(p[0]);
    let y = f64::from(p[1]);
    let z = f64::from(p[2]);
    let f = |v: f32| f64::from(v);
    [
        f(a[0]) * x + f(a[1]) * y + f(a[2]) * z + f(a[3]),
        f(a[4]) * x + f(a[5]) * y + f(a[6]) * z + f(a[7]),
        f(a[8]) * x + f(a[9]) * y + f(a[10]) * z + f(a[11]),
    ]
}

fn affine_det(a: &[f32; 12]) -> f64 {
    let f = |v: f32| f64::from(v);
    let (m00, m01, m02) = (f(a[0]), f(a[1]), f(a[2]));
    let (m10, m11, m12) = (f(a[4]), f(a[5]), f(a[6]));
    let (m20, m21, m22) = (f(a[8]), f(a[9]), f(a[10]));
    m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20) + m02 * (m10 * m21 - m11 * m20)
}

fn affine_mat4(a: &[f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        a[0], a[4], a[8], 0.0, a[1], a[5], a[9], 0.0, a[2], a[6], a[10], 0.0, a[3], a[7], a[11],
        1.0,
    ])
}

fn object_hidden(ctx: &EngineCtx<'_>, obj: Handle) -> bool {
    let flag = |key: &str| {
        ctx.engine
            .get_json(obj, key)
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    };
    flag("hide_viewport") || flag("hide_render")
}

fn eval_mesh_for(ctx: &EngineCtx<'_>, obj: Handle, snapshot: &Snapshot) -> Result<EvaluatedMesh> {
    let name = ctx.object_name_str(obj);
    match ctx.engine.object_entity_id(&name) {
        Some(entity) => evaluated_mesh(snapshot, entity).map_err(super::shim_err),
        None => ba_core::dom::eval::evaluated_mesh_named(snapshot, &name).map_err(super::shim_err),
    }
}

fn world_triangles_for(
    ctx: &EngineCtx<'_>,
    obj: Handle,
    snapshot: &Snapshot,
) -> Result<(Vec<DVec3>, Vec<[u32; 3]>)> {
    let em = eval_mesh_for(ctx, obj, snapshot)?;
    let positions = em
        .positions
        .iter()
        .map(|&p| DVec3::from_array(affine_point(&em.transform, p)))
        .collect();
    let mut triangles = em.triangles;
    if affine_det(&em.transform) < 0.0 {
        for tri in &mut triangles {
            tri.swap(0, 1);
        }
    }
    Ok((positions, triangles))
}

fn not_in_library(path: &str, name: &str, names: &[String]) -> Failure {
    let all: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut close = ba_shape::shape::diag::nearest(name, &all, 3);
    if close.is_empty() {
        close = all.into_iter().take(12).collect();
    }
    invalid(&if close.is_empty() {
        format!("'{path}' holds no object or collection | fix: save one into that file first")
    } else {
        format!(
            "'{path}' has no object or collection named \"{name}\" | fix: use one it has, such as \"{}\"",
            close.join("\", \"")
        )
    })
}

fn hidden_or_repeated(ctx: &EngineCtx<'_>, id: u32) -> Failure {
    match ctx.resolve_object(id) {
        Ok(obj) => invalid(&format!(
            "'{}' is hidden or listed twice | fix: pass visible objects once each",
            ctx.object_name_str(obj)
        )),
        Err(gone) => gone,
    }
}

fn world_solid_handle(ctx: &EngineCtx<'_>, obj: Handle, snapshot: &Snapshot) -> Result<Solid> {
    let (positions, triangles) = world_triangles_for(ctx, obj, snapshot)?;
    let points: Vec<[f64; 3]> = positions.iter().map(|p| p.to_array()).collect();
    let mut welder = Welder::default();
    if !welder.add(&points, &triangles) {
        return Err(invalid("bad mesh indices"));
    }
    welder
        .finish()
        .and_then(Solid::new)
        .ok_or_else(|| {
            invalid(&format!(
                "'{}' has no surface to measure | fix: pass a mesh with faces and a size above 0",
                ctx.object_name_str(obj)
            ))
        })
}

fn measure_pair(a: &Solid, b: &Solid) -> BaClearance {
    let (signed_distance, p, q, hit) = solid::measure(a, b);
    BaClearance {
        signed_distance,
        surface_distance: p.distance(q),
        p_a: p.to_array(),
        p_b: q.to_array(),
        intersects: hit.into(),
    }
}

fn aabb_gap(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> f32 {
    let a0 = Vec3::from_array(a_min);
    let a1 = Vec3::from_array(a_max);
    let b0 = Vec3::from_array(b_min);
    let b1 = Vec3::from_array(b_max);
    let sep = (a0 - b1).max(b0 - a1);
    let outside = sep.max(Vec3::ZERO);
    if outside.length_squared() > 0.0 {
        outside.length()
    } else {
        sep.max_element()
    }
}

// ---------------------------------------------------------------------------
// Spatial queries
// ---------------------------------------------------------------------------

pub(crate) fn clearance(ctx: &mut EngineCtx<'_>, a: u32, b: u32) -> Result<f32> {
    let (a_obj, _) = ctx.resolve_mesh_object(a)?;
    let (b_obj, _) = ctx.resolve_mesh_object(b)?;
    let a_bounds = ctx.world_bounds(a_obj, true)?;
    let b_bounds = ctx.world_bounds(b_obj, true)?;
    Ok(aabb_gap(
        a_bounds.min,
        a_bounds.max,
        b_bounds.min,
        b_bounds.max,
    ))
}

pub(crate) fn clearance_exact(ctx: &mut EngineCtx<'_>, a: u32, b: u32) -> Result<BaClearance> {
    let (a_obj, _) = ctx.resolve_mesh_object(a)?;
    let (b_obj, _) = ctx.resolve_mesh_object(b)?;
    let snapshot = ctx.engine.snapshot();
    let a_solid = world_solid_handle(ctx, a_obj, &snapshot)?;
    let b_solid = world_solid_handle(ctx, b_obj, &snapshot)?;
    Ok(measure_pair(&a_solid, &b_solid))
}

pub(crate) fn overlaps(ctx: &mut EngineCtx<'_>, ids: &[u32]) -> Result<Vec<BaOverlap>> {
    let mut selected: Vec<(u32, Handle)> = Vec::new();
    let mut seen = HashSet::new();
    if ids.is_empty() {
        for obj in ctx.engine.items(Kind::Object) {
            let is_mesh = ctx
                .engine
                .get_json(obj, "type")
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .is_some_and(|t| t == "MESH");
            if !is_mesh || object_hidden(ctx, obj) {
                continue;
            }
            let id = ctx.intern_object(obj);
            selected.push((id, obj));
        }
    } else {
        for &id in ids {
            if !seen.insert(id) {
                return Err(hidden_or_repeated(ctx, id));
            }
            let (obj, _) = ctx.resolve_mesh_object(id)?;
            if object_hidden(ctx, obj) {
                return Err(hidden_or_repeated(ctx, id));
            }
            selected.push((id, obj));
        }
    }
    let snapshot = ctx.engine.snapshot();
    let solids = selected
        .iter()
        .map(|&(_, obj)| world_solid_handle(ctx, obj, &snapshot))
        .collect::<Result<Vec<_>>>()?;
    let mut pairs = Vec::new();
    for (i, a) in solids.iter().enumerate() {
        for (j, b) in solids.iter().enumerate().skip(i + 1) {
            if !a.bounds_overlap(b) {
                continue;
            }
            let contact = measure_pair(a, b);
            if contact.intersects != 0 {
                pairs.push(BaOverlap {
                    a: selected[i].0,
                    b: selected[j].0,
                    contact,
                });
            }
        }
    }
    Ok(pairs)
}

pub(crate) fn section(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    origin: [f64; 3],
    normal: [f64; 3],
) -> Result<Vec<BaSegment>> {
    let (origin, normal_in) = (DVec3::from_array(origin), normal);
    let normal = DVec3::from_array(normal)
        .try_normalize()
        .filter(|_| origin.is_finite())
        .ok_or_else(|| invalid(&format!("the section plane passes through {origin} with normal {normal_in:?} | fix: pass finite numbers and a normal other than [0, 0, 0]")))?;
    let (obj, _) = ctx.resolve_mesh_object(id)?;
    let snapshot = ctx.engine.snapshot();
    let (positions, triangles) = world_triangles_for(ctx, obj, &snapshot)?;
    let mut segments = Vec::new();
    let mut seen = HashSet::new();
    for face in triangles {
        let p = [
            positions[face[0] as usize],
            positions[face[1] as usize],
            positions[face[2] as usize],
        ];
        let s = p.map(|p| (p - origin).dot(normal));
        if s == [0.0; 3] {
            continue;
        }
        let mut ends = Vec::with_capacity(2);
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            if s[i] == 0.0 {
                ends.push(p[i]);
            }
            if s[i] * s[j] < 0.0 {
                let (a, b) = if face[i] < face[j] { (i, j) } else { (j, i) };
                ends.push(p[a].lerp(p[b], s[a] / (s[a] - s[b])));
            }
        }
        if let [a, b] = ends.as_slice()
            && a != b
        {
            let mut key = [a.to_array(), b.to_array()].map(|p| p.map(f64::to_bits));
            key.sort_unstable();
            if seen.insert(key) {
                segments.push(BaSegment {
                    a: a.to_array(),
                    b: b.to_array(),
                });
            }
        }
    }
    Ok(segments)
}

// ---------------------------------------------------------------------------
// Render settings (color / glare) and frame snapshots
// ---------------------------------------------------------------------------

pub(crate) fn snapshot_at_frame(ctx: &mut EngineCtx<'_>, frame: u32) -> Result<Arc<Snapshot>> {
    ctx.snapshot_for_render(Some(frame))
}

pub(crate) fn color_config(ctx: &mut EngineCtx<'_>, cfg: &BaColorConfig) -> Result {
    let view = unsafe { super::optional_cstr(cfg.view_transform)? }
        .ok_or_else(|| invalid("view_transform is required"))?
        .to_owned();
    if !matches!(
        view.as_str(),
        "AgX" | "Filmic" | "Khronos PBR Neutral" | "ACES" | "Standard" | "Raw" | "False Color"
    ) {
        return Err(invalid(
            &format!("view transform \"{view}\" does not exist | fix: use AgX, Filmic, Khronos PBR Neutral, ACES, Standard, Raw or False Color"),
        ));
    }
    let look = unsafe { super::optional_cstr(cfg.look)? }
        .filter(|s| !s.is_empty() && *s != "None")
        .unwrap_or("")
        .to_owned();
    if !cfg.exposure.is_finite() || !cfg.gamma.is_finite() || cfg.gamma <= 0.0 {
        return Err(invalid(&format!("color config has exposure {} and gamma {} | fix: pass a finite exposure and a gamma above 0", cfg.exposure, cfg.gamma)));
    }
    let settings = crate::passes::ColorSettings {
        view_transform: view,
        look,
        exposure: cfg.exposure,
        gamma: cfg.gamma,
    };
    // The file keeps the same settings, so other programs show the picture alike.
    let scene = ctx.engine.active_scene().map_err(super::shim_err)?;
    write_view(ctx.engine, scene, &settings).map_err(super::shim_err)?;
    ctx.overlay.ensure_doc().film.color_config = Some(settings);
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn write_view(
    engine: &mut NativeEngine,
    scene: Handle,
    view: &crate::passes::ColorSettings,
) -> ba_core::dom::Result<()> {
    let look = if view.look.is_empty() { "None" } else { &view.look };
    engine.set_str(scene, "view_settings.view_transform", &view.view_transform)?;
    engine.set_str(scene, "view_settings.look", look)?;
    let exposure = f64::from(view.exposure.clamp(-32.0, 32.0));
    engine.set_f64(scene, "view_settings.exposure", exposure)?;
    engine.set_f64(scene, "view_settings.gamma", f64::from(view.gamma.min(5.0)))
}

const PREFILTERS: [&str; 3] = ["NONE", "FAST", "ACCURATE"];

pub(crate) fn render_settings(ctx: &mut EngineCtx<'_>) -> Result<BaRenderSettings> {
    let scene = ctx.engine.active_scene().map_err(super::shim_err)?;
    let read = |name: &str| {
        ctx.engine
            .get_json(scene, &format!("cycles.{name}"))
            .map_err(super::shim_err)
    };
    let count = |name| {
        let value = read(name)?;
        let count = value.as_u64().and_then(|n| u32::try_from(n).ok());
        count.ok_or_else(|| invalid(&format!("cycles.{name} is {value}")))
    };
    let number = |name| {
        let value = read(name)?;
        let number = value.as_f64().map(|n| n as f32).filter(|n| n.is_finite());
        number.ok_or_else(|| invalid(&format!("cycles.{name} is {value}")))
    };
    let prefilter = read("denoising_prefilter")?;
    let prefilter = PREFILTERS.iter().position(|name| prefilter == *name);
    Ok(BaRenderSettings {
        struct_size: size_of::<BaRenderSettings>() as u32,
        max_bounces: count("max_bounces")?,
        diffuse_bounces: count("diffuse_bounces")?,
        glossy_bounces: count("glossy_bounces")?,
        transmission_bounces: count("transmission_bounces")?,
        transparent_max_bounces: count("transparent_max_bounces")?,
        clamp_direct: number("sample_clamp_direct")?,
        clamp_indirect: number("sample_clamp_indirect")?,
        adaptive_threshold: number("adaptive_threshold")?,
        denoise_prefilter: prefilter.ok_or_else(|| invalid("unknown denoising prefilter"))? as u32
            + 1,
    })
}

/// Write what differs, so that settings read and written back leave the scene as it is.
pub(crate) fn set_render_settings(ctx: &mut EngineCtx<'_>, new: &BaRenderSettings) -> Result {
    let old = render_settings(ctx)?;
    let mut changes: Vec<(&str, serde_json::Value)> = Vec::new();
    for (name, old, new) in [
        ("max_bounces", old.max_bounces, new.max_bounces),
        ("diffuse_bounces", old.diffuse_bounces, new.diffuse_bounces),
        ("glossy_bounces", old.glossy_bounces, new.glossy_bounces),
        ("transmission_bounces", old.transmission_bounces, new.transmission_bounces),
        ("transparent_max_bounces", old.transparent_max_bounces, new.transparent_max_bounces),
    ] {
        if new != old {
            if new > 1024 {
                return Err(invalid(&format!("{name} is {new} | fix: pass 0 to 1024")));
            }
            changes.push((name, new.into()));
        }
    }
    for (name, old, new, most) in [
        ("sample_clamp_direct", old.clamp_direct, new.clamp_direct, f32::MAX),
        ("sample_clamp_indirect", old.clamp_indirect, new.clamp_indirect, f32::MAX),
        ("adaptive_threshold", old.adaptive_threshold, new.adaptive_threshold, 1.),
    ] {
        if new != old {
            if !(0. ..=most).contains(&new) {
                return Err(invalid(&format!("{name} is {new} | fix: pass {}", if most == 1. { "0 to 1" } else { "0 or more" })));
            }
            changes.push((name, new.into()));
        }
    }
    if new.denoise_prefilter != old.denoise_prefilter {
        let name = (new.denoise_prefilter as usize)
            .checked_sub(1)
            .and_then(|i| PREFILTERS.get(i))
            .ok_or_else(|| invalid("expected a BA_PREFILTER_* value"))?;
        changes.push(("denoising_prefilter", (*name).into()));
    }
    let scene = ctx.engine.active_scene().map_err(super::shim_err)?;
    for (name, value) in changes {
        ctx.engine
            .set_json(scene, &format!("cycles.{name}"), value)
            .map_err(super::shim_err)?;
        ctx.mark_edited();
    }
    Ok(())
}

pub(crate) fn glare(ctx: &mut EngineCtx<'_>, cfg: &BaGlareConfig) -> Result {
    if cfg.enabled > 1
        || ![cfg.threshold, cfg.mix, cfg.intensity]
            .into_iter()
            .chain(cfg.tint)
            .all(f32::is_finite)
        || cfg.threshold < 0.0
        || cfg.intensity < 0.0
        || !(-1.0..=1.0).contains(&cfg.mix)
        || cfg.tint.iter().any(|&v| v < 0.0)
    {
        return Err(invalid("a glare setting is out of range | fix: keep threshold, intensity and tint at 0 or more, and mix from -1 to 1"));
    }
    let value = if cfg.enabled != 0 { Some(*cfg) } else { None };
    ctx.map.glare = value;
    if ctx.borrowed {
        ctx.overlay.ensure_doc().film.glare = value;
    }
    ctx.mark_edited();
    Ok(())
}

fn marker_label(ctx: &EngineCtx<'_>, frame: u32) -> Option<String> {
    let scene = ctx.engine.active_scene().ok()?;
    let value = ctx.engine.value(scene).ok()?;
    let f = i64::from(frame);
    for marker in value.list("timeline_markers") {
        if marker.int("frame") == f {
            let name = marker.string("name");
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
    }
    None
}

#[allow(clippy::type_complexity)]
pub(crate) fn prepare_render_frames(
    ctx: &mut EngineCtx<'_>,
    frames: &[u32],
) -> Result<(Vec<(Arc<Snapshot>, String)>, Option<BaGlareConfig>)> {
    if frames.is_empty() {
        return Err(invalid("the frame list is empty, or lists several frames without a sheet layout | fix: pass at least one frame, and set `columns` to 1 or more for several"));
    }
    let glare_cfg = ctx
        .map
        .glare
        .or_else(|| ctx.overlay.doc.as_ref().and_then(|doc| doc.film.glare));
    let checkpoint = ctx.engine.checkpoint();
    let prev_mat = ctx.overlay.save_materialized_state();
    let outcome = (|| -> Result<Vec<(Arc<Snapshot>, String)>> {
        let mut snapshots = Vec::with_capacity(frames.len());
        for &frame in frames {
            let snapshot = ctx.snapshot_for_render(Some(frame))?;
            let mut label = format!("F{frame:03}");
            if let Some(name) = marker_label(ctx, frame) {
                label.push_str("  ");
                label.push_str(&name);
            }
            snapshots.push((snapshot, label));
        }
        Ok(snapshots)
    })();
    let restored = dom(ctx.engine.restore(&checkpoint));
    ctx.overlay.restore_materialized_state(prev_mat);
    match outcome {
        Ok(snapshots) => {
            restored?;
            Ok((snapshots, glare_cfg))
        }
        Err(err) => {
            let _ = restored;
            Err(err)
        }
    }
}

// ---------------------------------------------------------------------------
// View snapshots + render-to-PNG
// ---------------------------------------------------------------------------

struct GridSpec {
    center: Vec3,
    back: Vec3,
    span: f32,
}

struct PreparedViews {
    frames: Vec<(Arc<Snapshot>, String)>,
    grids: Vec<Option<GridSpec>>,
    views: u32,
}

fn collect_view_points(
    ctx: &EngineCtx<'_>,
    snapshot: &Snapshot,
    targets: &[u32],
    selected: &mut HashSet<Id>,
) -> Result<Vec<Vec3>> {
    let mut points = Vec::new();
    if targets.is_empty() {
        for em in evaluated_meshes(snapshot).map_err(super::shim_err)? {
            if em.visibility == 0 {
                continue;
            }
            let matrix = affine_mat4(&em.transform);
            for &p in &em.positions {
                points.push(matrix.transform_point3(Vec3::from_array(p)));
            }
        }
    } else {
        let mut seen = HashSet::new();
        for &id in targets {
            if !seen.insert(id) {
                return Err(hidden_or_repeated(ctx, id));
            }
            let (obj, _) = ctx.resolve_mesh_object(id)?;
            if object_hidden(ctx, obj) {
                return Err(hidden_or_repeated(ctx, id));
            }
            let em = eval_mesh_for(ctx, obj, snapshot)?;
            selected.insert(em.entity);
            let matrix = affine_mat4(&em.transform);
            for &p in &em.positions {
                points.push(matrix.transform_point3(Vec3::from_array(p)));
            }
        }
    }
    if points.is_empty() || points.iter().any(|p| !p.is_finite()) {
        return Err(invalid("there is no visible object to frame | fix: add or show an object first"));
    }
    Ok(points)
}

fn configure_view_snapshot(
    snapshot: Arc<Snapshot>,
    selected: &HashSet<Id>,
) -> Result<Arc<Snapshot>> {
    let mut scene = ba_core::scene::rebuild(&snapshot).map_err(anyhow_err)?;
    let light_ids: HashSet<Id> = scene.lights.keys().copied().collect();
    let camera_id = scene.render.camera;
    let isolate = !selected.is_empty();
    for (id, entity) in &mut scene.entities {
        if light_ids.contains(id) {
            entity.visibility &= !1;
        } else if isolate && !selected.contains(id) && *id != camera_id {
            entity.visibility = 0;
        }
    }
    scene.build().map(Arc::new).map_err(engine_err)
}

#[allow(clippy::too_many_arguments)]
fn prepare_views_impl(
    ctx: &mut EngineCtx<'_>,
    preset: &str,
    width: u32,
    height: u32,
    _samples: u32,
    frame: u32,
    targets: &[u32],
    steps: u32,
    rulers: bool,
) -> Result<PreparedViews> {
    if width == 0 || height == 0 {
        return Err(invalid(&format!("the view size is {width} x {height} pixels | fix: set width and height to 1 or more")));
    }
    let is_orbit = matches!(preset, "turntable" | "orbit");
    let views = match preset {
        "four_angles" => 4u32,
        "six_angles" => 6u32,
        "turntable" if steps > 0 => steps,
        "orbit" => steps.max(8),
        "ortho3" => 3u32,
        _ => {
            return Err(invalid(&format!(
                "view preset \"{preset}\" with {steps} steps does not exist | fix: pass \"four_angles\", \"six_angles\", \"ortho3\", \"orbit\", or \"turntable\" with 1 or more steps"
            )));
        }
    };
    let checkpoint = ctx.engine.checkpoint();
    let prev_mat = ctx.overlay.save_materialized_state();
    let outcome = (|| -> Result<PreparedViews> {
        let target_snapshot = ctx.snapshot_for_render(Some(frame))?;
        let mut selected = HashSet::new();
        let points = collect_view_points(ctx, &target_snapshot, targets, &mut selected)?;
        let (lo, hi) = crate::spatial::bounds(&points);
        let center = (lo + hi) * 0.5;
        let size = (hi - lo).max_element();
        if size <= 0.0 {
            return Err(invalid("the target has no size to frame | fix: pass an object with a size above 0"));
        }
        let dims = Vec2::new(width as f32, height as f32);
        let span =
            size * dims.max_element() / dims.min_element() / if rulers { 0.72 } else { 0.86 };
        let orbit_radius = if is_orbit {
            let mut radius = 0f32;
            for i in 0..views {
                let az = std::f32::consts::TAU * i as f32 / views as f32;
                let cam = crate::spatial::fit(
                    &points,
                    crate::spatial::orbit(az, 0.32),
                    0.83,
                    55.0,
                    dims,
                )?;
                radius = radius.max(Vec3::from(cam.eye).distance(center));
            }
            Some(radius)
        } else {
            None
        };

        let cam_data = dom(ctx.engine.create(Kind::Camera, "BakuViewCamera"))?;
        let cam_obj = dom(ctx.engine.create_object("BakuViewCamera", Some(cam_data)))?;
        let scene = dom(ctx.engine.active_scene())?;
        dom(ctx.engine.set_ptr(scene, "camera", Some(cam_obj)))?;
        dom(ctx.engine.set_json(cam_data, "dof.use_dof", json!(false)))?;
        dom(ctx.engine.set_json(cam_data, "shift_x", json!(0.0)))?;
        dom(ctx.engine.set_json(cam_data, "shift_y", json!(0.0)))?;
        dom(ctx.engine.set_json(cam_obj, "rotation_mode", json!("XYZ")))?;

        let mut frames = Vec::with_capacity(views as usize);
        let mut grids = Vec::with_capacity(views as usize);
        for i in 0..views {
            let (back, title, ortho) = if is_orbit {
                let az = std::f32::consts::TAU * i as f32 / views as f32;
                (
                    crate::spatial::orbit(az, 0.32),
                    format!("{:.1} deg", az.to_degrees()),
                    false,
                )
            } else if preset == "four_angles" && i == 3 {
                (
                    crate::spatial::orbit(0.69, 0.48),
                    "Three-quarter".to_owned(),
                    false,
                )
            } else {
                let (dir, name, axes) = [
                    (-Vec3::Y, "Front", "X, Z"),
                    (Vec3::X, "Right", "Y, Z"),
                    (Vec3::Z, "Top", "X, Y"),
                    (Vec3::Y, "Back", "X, Z"),
                    (-Vec3::X, "Left", "Y, Z"),
                    (-Vec3::Z, "Bottom", "X, Y"),
                ][i as usize];
                (
                    dir,
                    if rulers {
                        format!("{name}   ({axes} m)")
                    } else {
                        name.to_owned()
                    },
                    true,
                )
            };
            let mut camera = crate::spatial::fit(&points, back, 0.83, 55.0, dims)?;
            if ortho {
                camera.eye = (center + back * (size * 2.0 + 1.0)).to_array();
            } else if let Some(radius) = orbit_radius {
                camera.eye = (center + back * radius).to_array();
            }
            let pose = crate::film::aim(camera.eye, camera.target)?;
            dom(ctx
                .engine
                .set_json(cam_obj, "location", json!(pose.location)))?;
            dom(ctx
                .engine
                .set_json(cam_obj, "rotation_euler", json!(pose.rotation)))?;
            dom(ctx
                .engine
                .set_json(cam_obj, "scale", json!([1.0, 1.0, 1.0])))?;
            dom(ctx.engine.set_json(cam_data, "lens", json!(camera.lens_mm)))?;
            dom(ctx.engine.set_json(
                cam_data,
                "type",
                json!(if ortho { "ORTHO" } else { "PERSP" }),
            ))?;
            if ortho {
                dom(ctx.engine.set_json(cam_data, "ortho_scale", json!(span)))?;
            }
            let distance = Vec3::from_array(camera.eye).distance(Vec3::from_array(camera.target));
            let near = (distance * f32::EPSILON.sqrt() * 0.25).clamp(1e-7, 0.1);
            let far = (distance * 4.0).max(100.0);
            dom(ctx.engine.set_json(cam_data, "clip_start", json!(near)))?;
            dom(ctx.engine.set_json(cam_data, "clip_end", json!(far)))?;

            let snapshot = ctx.snapshot_for_render(Some(frame))?;
            let snapshot = configure_view_snapshot(snapshot, &selected)?;
            frames.push((snapshot, title));
            grids.push(if ortho && rulers {
                Some(GridSpec { center, back, span })
            } else {
                None
            });
        }
        Ok(PreparedViews {
            frames,
            grids,
            views,
        })
    })();
    let restored = dom(ctx.engine.restore(&checkpoint));
    ctx.overlay.restore_materialized_state(prev_mat);
    match outcome {
        Ok(prepared) => {
            restored?;
            Ok(prepared)
        }
        Err(err) => {
            let _ = restored;
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prepare_views_frames(
    ctx: &mut EngineCtx<'_>,
    preset: &str,
    width: u32,
    height: u32,
    samples: u32,
    frame: u32,
    targets: &[u32],
    steps: u32,
) -> Result<(Vec<(Arc<Snapshot>, String)>, u32)> {
    let prepared = prepare_views_impl(
        ctx, preset, width, height, samples, frame, targets, steps, false,
    )?;
    Ok((prepared.frames, prepared.views))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_frames_to_png(
    snapshots: Vec<(Arc<Snapshot>, String)>,
    glare: Option<BaGlareConfig>,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    out_png: &str,
) -> Result {
    render_frames_to_png_ex(
        snapshots, glare, width, height, samples, columns, device, false, out_png,
    )
}

pub(crate) fn engine_film_transparent(engine: &NativeEngine) -> bool {
    let Ok(scene) = engine.active_scene() else {
        return false;
    };
    engine
        .get_json(scene, "render.film_transparent")
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_preview_engine_frames_to_png(
    ctx: &mut EngineCtx<'_>,
    frames: &[u32],
    preset: ba_core::preview_raster::Preset,
    width: u32,
    height: u32,
    columns: u32,
    device: &str,
    out_png: &str,
) -> Result {
    if frames.is_empty() || (columns == 0 && frames.len() != 1) {
        return Err(invalid("the frame list is empty, or lists several frames without a sheet layout | fix: pass at least one frame, and set `columns` to 1 or more for several"));
    }
    let dev = crate::parse_preview_device(device)?;
    let glare = ctx
        .map
        .glare
        .or_else(|| ctx.overlay.doc.as_ref().and_then(|doc| doc.film.glare));
    let path = Path::new(out_png);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
    }
    let dir = if columns > 0 {
        Some(crate::worker::scratch()?)
    } else {
        None
    };
    let mut tiles = Vec::new();
    for (i, &frame) in frames.iter().enumerate() {
        let out =
            ctx.render_preview_at_frame(Some(frame), preset, width, height, dev, false, false)?;
        let mut img = crate::preview_output_to_rgba(out)?;
        if let Some(cfg) = glare {
            apply_glare_rgba8(&mut img, cfg);
        }
        if columns == 0 {
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(engine_err)?;
            return Ok(());
        }
        let mut label = format!("F{frame:03}");
        if let Some(name) = marker_label(ctx, frame) {
            label.push_str("  ");
            label.push_str(&name);
        }
        let dir = dir.as_ref().expect("scratch directory for contact sheet");
        let tile = dir.path().join(format!("{i}.png"));
        img.save_with_format(&tile, image::ImageFormat::Png)
            .map_err(engine_err)?;
        tiles.push(ba_imaging::ContactSheetTile::with_label(tile, label));
    }
    ba_imaging::compose_contact_sheet(&tiles, columns as usize, 4, 0, path).map_err(engine_err)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_frames_to_png_ex(
    snapshots: Vec<(Arc<Snapshot>, String)>,
    glare: Option<BaGlareConfig>,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    denoise: bool,
    out_png: &str,
) -> Result {
    render_frames_to_png_opts(
        snapshots, glare, width, height, samples, columns, device, denoise, false, out_png,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_frames_to_png_opts(
    snapshots: Vec<(Arc<Snapshot>, String)>,
    glare: Option<BaGlareConfig>,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    denoise: bool,
    transparent: bool,
    out_png: &str,
) -> Result {
    if snapshots.is_empty() || (columns == 0 && snapshots.len() != 1) {
        return Err(invalid("the frame list is empty, or lists several frames without a sheet layout | fix: pass at least one frame, and set `columns` to 1 or more for several"));
    }
    let preview = match crate::active_preview_preset() {
        Some(preset) => Some((preset, crate::parse_preview_device(device)?)),
        None => None,
    };
    let cycles_device = if preview.is_none() {
        Some(crate::worker::normalize_device(device)?)
    } else {
        None
    };
    let path = Path::new(out_png);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
    }
    let dir = if columns > 0 {
        Some(crate::worker::scratch()?)
    } else {
        None
    };
    let mut tiles = Vec::new();
    for (i, (snapshot, label)) in snapshots.into_iter().enumerate() {
        let mut img = if let Some((preset, dev)) = preview {
            let out = crate::render_preview_snapshot(
                &snapshot,
                preset,
                width,
                height,
                dev,
                transparent,
                false,
            )?;
            crate::preview_output_to_rgba(out)?
        } else {
            crate::worker::render_snapshot_opts(
                snapshot.as_ref().clone(),
                width,
                height,
                samples,
                cycles_device.as_deref().expect("cycles device"),
                denoise,
            )?
        };
        if let Some(cfg) = glare {
            apply_glare_rgba8(&mut img, cfg);
        }
        if columns == 0 {
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(engine_err)?;
            return Ok(());
        }
        let dir = dir.as_ref().expect("scratch directory for contact sheet");
        let tile = dir.path().join(format!("{i}.png"));
        img.save_with_format(&tile, image::ImageFormat::Png)
            .map_err(engine_err)?;
        tiles.push(ba_imaging::ContactSheetTile::with_label(tile, label));
    }
    ba_imaging::compose_contact_sheet(&tiles, columns as usize, 4, 0, path).map_err(engine_err)?;
    Ok(())
}

// ---- Rulers overlay for orthographic inspection views ----

fn draw_label(img: &mut RgbImage, text: &str, left: i32, top: i32, scale: i32) {
    for y in top - 3..top + 7 * scale + 3 {
        for x in left - 3..left + text.len() as i32 * 6 * scale + 2 {
            if let Some(p) = img.get_pixel_mut_checked(x as u32, y as u32) {
                *p = Rgb([23, 37, 50]);
            }
        }
    }
    for (i, ch) in text.chars().enumerate() {
        let Some(bits) = ba_imaging::glyph(ch) else {
            continue;
        };
        for y in 0..7 * scale {
            for x in 0..6 * scale {
                let px = left + i as i32 * 6 * scale + x;
                let py = top + y;
                if let Some(p) = img.get_pixel_mut_checked(px as u32, py as u32) {
                    *p = if x < 5 * scale
                        && bits[(y / scale) as usize] & (1 << (4 - x / scale)) != 0
                    {
                        Rgb([204, 239, 255])
                    } else {
                        Rgb([23, 37, 50])
                    }
                }
            }
        }
    }
}

fn draw_grid(img: &mut RgbImage, center: Vec3, back: Vec3, span: f32) {
    let (u, v) = crate::spatial::basis(back);
    let (w, h) = img.dimensions();
    let scale = (w.min(h) / 254).max(1) as i32;
    let ppm = w.max(h) as f64 / span as f64;
    let wanted = 46.0 * f64::from(scale) / ppm;
    let unit = 10f64.powf(wanted.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .map(|s| s * unit)
        .find(|s| *s >= wanted)
        .unwrap_or(10.0 * unit);
    let decimals = (1.0 - step.log10().floor()).max(0.0) as usize;
    let mut labels = Vec::new();
    for (axis, length, cross, horizontal) in [(u, w, h, true), (-v, h, w, false)] {
        let idx = axis.abs().max_position();
        let mid = f64::from(center[idx]);
        let sign = axis[idx].signum() as f64;
        let pitch = step / 5.0;
        let first = (mid / pitch).round();
        let r = (f64::from(length) * 0.5 / (ppm * pitch)).ceil() as i64 + 1;
        for i in -r..=r {
            let tick = first + i as f64;
            let value = tick * pitch;
            let pos = (f64::from(length) * 0.5 + (value - mid) * sign * ppm).round() as i32;
            if !(0..length as i32).contains(&pos) {
                continue;
            }
            let major = tick % 5.0 == 0.0;
            for j in 0..cross {
                let (x, y) = if horizontal {
                    (pos as u32, j)
                } else {
                    (j, pos as u32)
                };
                let pixel = img.get_pixel_mut(x, y);
                let amount = if j < if major { 10 } else { 5 } {
                    0.95
                } else if tick == 0.0 {
                    0.55
                } else if major {
                    0.29
                } else {
                    0.10
                };
                let ink = if tick == 0.0 {
                    [247.0, 152.0, 70.0]
                } else if pixel[1] > 145 {
                    [15.0, 53.0, 75.0]
                } else {
                    [146.0, 219.0, 246.0]
                };
                for k in 0..3 {
                    pixel[k] = (pixel[k] as f32 * (1.0 - amount) + ink[k] * amount) as u8;
                }
            }
            if major {
                let text = if value == 0.0 {
                    "0".to_string()
                } else {
                    let s = format!("{value:.decimals$}");
                    if decimals > 0 {
                        s.trim_end_matches('0').trim_end_matches('.').to_owned()
                    } else {
                        s
                    }
                };
                let width = text.len() as i32 * 6 * scale;
                let (x, y) = if horizontal {
                    (pos - width / 2, 12)
                } else {
                    (12, pos - 3 * scale)
                };
                if x >= 0
                    && x + width < w as i32
                    && y >= 0
                    && y + 7 * scale < h as i32
                    && (horizontal || y > 14 + 7 * scale)
                {
                    labels.push((text, x, y));
                }
            }
        }
    }
    for (text, x, y) in labels {
        draw_label(img, &text, x, y, scale);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_still_direct(
    engine: &mut NativeEngine,
    overlay: &mut super::EngineOverlay,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
    frame: u32,
    out_png: &Path,
) -> std::result::Result<f64, String> {
    let started = std::time::Instant::now();
    let out = out_png.to_string_lossy().into_owned();
    if let Some(preset) = crate::active_preview_preset() {
        let (rendered, _) = super::with_engine_scene_overlay(engine, overlay, |scene| {
            super::with_engine(scene, |ctx| {
                render_preview_engine_frames_to_png(
                    ctx, &[frame], preset, width, height, 0, device, &out,
                )
            })
        });
        rendered.map_err(|(_, msg)| msg)?;
        return Ok(started.elapsed().as_secs_f64() * 1000.0);
    }
    let (prepared, _) = super::with_engine_scene_overlay(engine, overlay, |scene| {
        super::with_engine(scene, |ctx| prepare_render_frames(ctx, &[frame]))
    });
    let (snapshots, glare_cfg) = prepared.map_err(|(_, msg)| msg)?;
    render_frames_to_png(
        snapshots, glare_cfg, width, height, samples, 0, device, &out,
    )
    .map_err(|(_, msg)| msg)?;
    Ok(started.elapsed().as_secs_f64() * 1000.0)
}

fn render_ruler_views(
    prepared: PreparedViews,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    out_png: &Path,
) -> std::result::Result<(), String> {
    let preview = match crate::active_preview_preset() {
        Some(preset) => Some((
            preset,
            crate::parse_preview_device(device).map_err(|(_, m)| m)?,
        )),
        None => None,
    };
    let cycles_device = if preview.is_none() {
        Some(crate::worker::normalize_device(device).map_err(|(_, m)| m)?)
    } else {
        None
    };
    if prepared.frames.is_empty() || columns == 0 {
        return Err("invalid device or view list".into());
    }
    if let Some(parent) = out_png.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let dir = crate::worker::scratch().map_err(|(_, m)| m)?;
    let mut tiles = Vec::with_capacity(prepared.frames.len());
    for (i, ((snapshot, label), grid)) in
        prepared.frames.into_iter().zip(prepared.grids).enumerate()
    {
        let img = if let Some((preset, dev)) = preview {
            let out = crate::render_preview_snapshot(
                &snapshot, preset, width, height, dev, false, false,
            )
            .map_err(|(_, m)| m)?;
            crate::preview_output_to_rgba(out).map_err(|(_, m)| m)?
        } else {
            crate::worker::render_snapshot(
                snapshot.as_ref().clone(),
                width,
                height,
                samples,
                cycles_device.as_deref().expect("cycles device"),
            )
            .map_err(|(_, m)| m)?
        };
        let mut rgb = image::DynamicImage::ImageRgba8(img).into_rgb8();
        if let Some(spec) = grid {
            draw_grid(&mut rgb, spec.center, spec.back, spec.span);
        }
        let tile = dir.path().join(format!("{i}.png"));
        rgb.save_with_format(&tile, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        tiles.push(ba_imaging::ContactSheetTile::with_label(tile, label));
    }
    ba_imaging::compose_contact_sheet(&tiles, columns as usize, 4, 0, out_png)
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_views_direct(
    engine: &mut NativeEngine,
    overlay: &mut super::EngineOverlay,
    preset: &str,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    frame: u32,
    rulers: bool,
    steps: u32,
    targets: &[String],
    out_png: &Path,
) -> std::result::Result<(), String> {
    let (prepared, _) = super::with_engine_scene_overlay(engine, overlay, |scene| {
        super::with_engine(scene, |ctx| -> Result<PreparedViews> {
            let mut target_ids = Vec::with_capacity(targets.len());
            for name in targets {
                let obj = dom(ctx.engine.find(Kind::Object, name))?;
                target_ids.push(ctx.intern_object(obj));
            }
            prepare_views_impl(
                ctx,
                preset,
                width,
                height,
                samples,
                frame,
                &target_ids,
                steps,
                rulers,
            )
        })
    });
    let prepared = prepared.map_err(|(_, msg)| msg)?;
    let columns = if columns == 0
        && (prepared.frames.len() > 1 || (rulers && !prepared.frames.is_empty()))
    {
        u32::try_from(ba_imaging::auto_cols(prepared.frames.len()))
            .map_err(|_| "view count overflow".to_owned())?
    } else {
        columns
    };
    if rulers {
        return render_ruler_views(prepared, width, height, samples, columns, device, out_png);
    }
    let transparent = engine_film_transparent(engine);
    let out = out_png.to_string_lossy().into_owned();
    render_frames_to_png_opts(
        prepared.frames,
        None,
        width,
        height,
        samples,
        columns,
        device,
        false,
        transparent,
        &out,
    )
    .map_err(|(_, msg)| msg)
}

// ---------------------------------------------------------------------------
// Asset I/O, linking, state slots and armature pose
// ---------------------------------------------------------------------------

fn scene_asset_meta_count(ctx: &EngineCtx<'_>) -> u64 {
    let Ok(scene) = ctx.engine.active_scene() else {
        return 0;
    };
    ctx.engine
        .idprop_get(scene, ASSET_COUNT_KEY)
        .ok()
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
}

fn set_asset_count(ctx: &mut EngineCtx<'_>, count: u64) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    dom(ctx.engine.idprop_set(scene, ASSET_COUNT_KEY, json!(count)))
}

fn names_key(asset_id: u32) -> String {
    format!("ba_asset_{asset_id}_names")
}
fn base_key(asset_id: u32) -> String {
    format!("ba_asset_{asset_id}_base")
}
fn placed_key(asset_id: u32) -> String {
    format!("ba_asset_{asset_id}_placed")
}
fn pose_key(asset_id: u32) -> String {
    format!("ba_asset_{asset_id}_pose")
}

/// Location, rotation and scale.
type Placement = [[f32; 3]; 3];
const UNPLACED: Placement = [[0.0; 3], [0.0; 3], [1.0; 3]];

/// Placements in a custom property, nine numbers each: those hold numbers, not lists.
fn store_placements(
    ctx: &mut EngineCtx<'_>,
    scene: Handle,
    key: &str,
    placements: &[Placement],
) -> Result {
    let flat = placements.as_flattened().as_flattened();
    dom(ctx.engine.idprop_set(scene, key, json!(flat)))
}

pub(super) fn push_len_str(out: &mut Vec<u8>, s: &str) -> Result {
    let len = u32::try_from(s.len()).map_err(|_| invalid("asset metadata string too long"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

pub(super) fn take_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| invalid("corrupt asset metadata"))?;
    let chunk: [u8; 4] = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("corrupt asset metadata"))?
        .try_into()
        .map_err(|_| invalid("corrupt asset metadata"))?;
    *pos = end;
    Ok(u32::from_le_bytes(chunk))
}

pub(super) fn take_len_str(bytes: &[u8], pos: &mut usize) -> Result<String> {
    let len = take_u32(bytes, pos)? as usize;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| invalid("corrupt asset metadata"))?;
    let slice = bytes
        .get(*pos..end)
        .ok_or_else(|| invalid("corrupt asset metadata"))?;
    *pos = end;
    std::str::from_utf8(slice)
        .map(str::to_owned)
        .map_err(|_| invalid("corrupt asset metadata utf8"))
}

fn store_strings(ctx: &mut EngineCtx<'_>, scene: Handle, key: &str, items: &[String]) -> Result {
    let count = u32::try_from(items.len()).map_err(|_| invalid("too many asset entries"))?;
    let mut buf = Vec::with_capacity(4 + items.iter().map(|s| 4 + s.len()).sum::<usize>());
    buf.extend_from_slice(&count.to_le_bytes());
    for item in items {
        push_len_str(&mut buf, item)?;
    }
    dom(ctx.engine.idprop_set_bytes(scene, key, &buf))
}

fn read_strings(ctx: &EngineCtx<'_>, scene: Handle, key: &str) -> Result<Vec<String>> {
    let Ok(bytes) = ctx.engine.idprop_get_bytes(scene, key) else {
        return Ok(Vec::new());
    };
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let count = take_u32(&bytes, &mut pos)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(take_len_str(&bytes, &mut pos)?);
    }
    Ok(out)
}

fn store_string_pairs(
    ctx: &mut EngineCtx<'_>,
    scene: Handle,
    key: &str,
    pairs: &[(&str, String)],
) -> Result {
    let count = u32::try_from(pairs.len()).map_err(|_| invalid("too many asset entries"))?;
    let mut buf = Vec::with_capacity(
        4 + pairs
            .iter()
            .map(|(a, b)| 8 + a.len() + b.len())
            .sum::<usize>(),
    );
    buf.extend_from_slice(&count.to_le_bytes());
    for (a, b) in pairs {
        push_len_str(&mut buf, a)?;
        push_len_str(&mut buf, b)?;
    }
    dom(ctx.engine.idprop_set_bytes(scene, key, &buf))
}

fn read_string_pairs(
    ctx: &EngineCtx<'_>,
    scene: Handle,
    key: &str,
) -> Result<Vec<(String, String)>> {
    let Ok(bytes) = ctx.engine.idprop_get_bytes(scene, key) else {
        return Ok(Vec::new());
    };
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let count = take_u32(&bytes, &mut pos)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let a = take_len_str(&bytes, &mut pos)?;
        let b = take_len_str(&bytes, &mut pos)?;
        out.push((a, b));
    }
    Ok(out)
}

fn read_placements(ctx: &EngineCtx<'_>, scene: Handle, key: &str) -> Vec<Placement> {
    let stored = ctx.engine.idprop_get(scene, key).unwrap_or_default();
    let flat: Vec<f32> = (stored.as_array().into_iter().flatten())
        .filter_map(|value| value.as_f64().map(|value| value as f32))
        .collect();
    let rows = flat.as_chunks::<3>().0;
    rows.as_chunks::<3>().0.to_vec()
}

fn extract_mesh_names(path: &Path) -> Vec<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Mesh".into());
    match ext.as_str() {
        "glb" | "gltf" => {
            let Ok(file) = gltf::Gltf::open(path) else {
                return Vec::new();
            };
            let Some(main) = file.default_scene().or_else(|| file.scenes().next()) else {
                return Vec::new();
            };
            let mut names = Vec::new();
            let mut stack: Vec<_> = main.nodes().collect();
            while let Some(node) = stack.pop() {
                stack.extend(node.children());
                let Some(mesh) = node.mesh() else {
                    continue;
                };
                for p in mesh.primitives() {
                    let base = node.name().or(mesh.name()).unwrap_or("Mesh");
                    names.push(if p.index() == 0 {
                        base.to_owned()
                    } else {
                        format!("{base}.{}", p.index())
                    });
                }
            }
            names
        }
        "obj" => {
            let Ok(text) = std::fs::read_to_string(path) else {
                return Vec::new();
            };
            let mut names: Vec<String> = text
                .lines()
                .filter_map(|line| {
                    let rest = line.trim_start();
                    rest.strip_prefix("o ")
                        .or_else(|| rest.strip_prefix("g "))
                        .map(|s| s.trim().to_owned())
                })
                .filter(|s| !s.is_empty())
                .collect();
            if names.is_empty() {
                names.push(stem);
            }
            names
        }
        _ => vec![stem],
    }
}

/// Keeps what an import added: its parts by name, and where the objects that stand on their
/// own were, so that the asset can be placed as a whole.
fn store_imported_asset_meta(
    ctx: &mut EngineCtx<'_>,
    asset_id: u32,
    imported: crate::HostImport,
) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    let (mut placed, mut bases) = (Vec::new(), Vec::new());
    for &object in (imported.parts.iter().map(|(_, object)| object)).chain(&imported.others) {
        if dom(ctx.engine.ptr(object, "parent"))?.is_none() {
            let (scale, rotation, location) = ctx.local_matrix(object).to_scale_rotation_translation();
            let (z, y, x) = rotation.to_euler(EulerRot::ZYX);
            bases.push([location.to_array(), [x, y, z], scale.to_array()]);
            placed.push(ctx.object_name_str(object));
        }
    }
    let names: Vec<(&str, String)> = (imported.parts.iter())
        .map(|(name, object)| (name.as_str(), ctx.object_name_str(*object)))
        .collect();
    // Store asset part and root-object tables as packed LE binary bytes (zero JSON).
    store_string_pairs(ctx, scene, &names_key(asset_id), &names)?;
    store_strings(ctx, scene, &placed_key(asset_id), &placed)?;
    store_placements(ctx, scene, &base_key(asset_id), &bases)?;
    store_placements(ctx, scene, &pose_key(asset_id), &[UNPLACED])?;
    for (rig, joints) in imported.joints {
        super::rigs::store_joints(ctx.engine, rig, joints)?;
    }
    let entries = (imported.parts.into_iter())
        .map(|(name, object)| (name, ctx.intern_object(object)))
        .collect();
    let slot = asset_id as usize;
    if ctx.map.assets.len() <= slot {
        ctx.map.assets.resize(slot + 1, Vec::new());
    }
    ctx.map.assets[slot] = entries;
    let total = scene_asset_meta_count(ctx).max(u64::from(asset_id) + 1);
    set_asset_count(ctx, total)?;
    Ok(())
}

/// Appends the visible meshes of a `.blend` as they are, with their parents and armatures.
fn append_blend_objects(ctx: &mut EngineCtx<'_>, path: &Path) -> Result<crate::HostImport> {
    let bytes = std::fs::read(path).map_err(crate::io_at(path))?;
    let source = ba_data_abi::blend::Blend::parse(&bytes).map_err(engine_err)?;
    let objects: Vec<_> = source.objects().collect();
    let find = |old: u64| objects.iter().find(|object| object.old == old);
    let mut names = Vec::new();
    let mut roots = Vec::new();
    for object in objects.iter().filter(|o| o.visible && o.kind == "MESH") {
        if (source.mesh(object.data).map_err(engine_err)?).face_count() > 0 {
            names.push(object.name.clone());
            roots.push(object.old);
        }
    }
    let mut next = 0;
    while let Some(object) = roots.get(next).and_then(|&old| find(old)) {
        let rigs = object.modifiers.iter().filter(|m| m.kind == "ARMATURE");
        for old in rigs.filter_map(|m| m.target).chain(object.parent) {
            if !roots.contains(&old) && find(old).is_some() {
                roots.push(old);
            }
        }
        next += 1;
    }
    if names.is_empty() {
        return Err(invalid("no visible mesh"));
    }
    let mode = ba_data_abi::blend::linker::Mode::Append;
    let path_str = path.to_string_lossy();
    let mut handles = dom(ctx
        .engine
        .load_ids_with_source_path(&source, &path_str, &path_str, &roots, mode))?;
    let scene = dom(ctx.engine.active_scene())?;
    let master = dom(ctx.engine.ptr(scene, "master_collection"))?
        .ok_or_else(|| invalid("scene has no master collection"))?;
    let linked = dom(ctx.engine.collection_items(master, "objects"))?;
    for &object in handles.iter().filter(|object| !linked.contains(object)) {
        dom(ctx.engine.link_object(master, object))?;
    }
    let others = handles.split_off(names.len());
    Ok(crate::HostImport {
        parts: names.into_iter().zip(handles).collect(),
        others,
        joints: Vec::new(),
    })
}

/// Imports a file as objects of the scene. `kind` is that of `ba_scene_import`; without one,
/// the extension tells.
fn import_objects(ctx: &mut EngineCtx<'_>, path: &str, kind: Option<u32>) -> Result<u32> {
    let resolved = std::fs::canonicalize(path).map_err(crate::io_at(path))?;
    let blend = match kind {
        Some(kind) => kind % 2 == 0,
        None => (resolved.extension()).is_some_and(|ext| ext.eq_ignore_ascii_case("blend")),
    };
    let checkpoint = ctx.engine.checkpoint();
    let imported = (|| {
        let imported = if blend {
            Some(append_blend_objects(ctx, &resolved)?)
        } else {
            crate::host::try_host_import(ctx.engine, &resolved).map_err(engine_err)?
        };
        let Some(imported) = imported else {
            return legacy_import_asset(ctx, &resolved, kind);
        };
        let mut rigged = false;
        for &(_, object) in &imported.parts {
            rigged |= super::rigs::rig_of(ctx.engine, object)?.is_some();
        }
        if kind.is_some_and(|kind| kind >= 2) && !rigged {
            return Err(invalid("no bound skin"));
        }
        let asset_id = u32::try_from(scene_asset_meta_count(ctx))
            .map_err(|_| invalid("asset index overflow"))?;
        store_imported_asset_meta(ctx, asset_id, imported)?;
        ctx.mark_edited();
        Ok(asset_id)
    })();
    if imported.is_err() {
        dom(ctx.engine.restore(&checkpoint))?;
    }
    imported
}

/// The small importer, for programs that have no other: it makes meshes and materials only.
fn legacy_import_asset(ctx: &mut EngineCtx<'_>, path: &Path, kind: Option<u32>) -> Result<u32> {
    let import = crate::asset::import_source(path, kind).map_err(engine_err)?;
    import
        .validate_for_install(kind.is_some_and(|kind| kind >= 2))
        .map_err(engine_err)?;
    let count = scene_asset_meta_count(ctx);
    let asset_id = u32::try_from(count).map_err(|_| invalid("asset index overflow"))?;

    let nonnegative = |value: f32| {
        if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        }
    };
    let mut material_handles = Vec::with_capacity(import.materials.len());
    let mut images = super::shader_ops::GraphImages {
        name: format!("Asset.{asset_id}.Image"),
        files: &import.graph.assets,
        made: std::collections::HashMap::new(),
    };
    for (i, shader) in import.materials.into_iter().enumerate() {
        let name = format!("Asset.{asset_id}.Mat.{i}");
        let material = crate::film::BaMaterial {
            rgb: [
                nonnegative(shader.base_color[0]),
                nonnegative(shader.base_color[1]),
                nonnegative(shader.base_color[2]),
            ],
            metallic: nonnegative(shader.metallic),
            roughness: nonnegative(shader.roughness),
            emission: [
                nonnegative(shader.emission_color[0]),
                nonnegative(shader.emission_color[1]),
                nonnegative(shader.emission_color[2]),
            ],
            strength: nonnegative(shader.emission_strength),
            transmission: nonnegative(shader.transmission),
            bump: nonnegative(shader.bump_strength),
            noise_scale: nonnegative(shader.noise_scale),
        };
        let id = super::shader_ops::create_material(ctx, &name, &material)?;
        let handle = ctx.resolve_material(id)?;
        if let Some(graph) = import.graph.materials.get(&crate::scene::id(5, i))
            && graph.nodes.values().any(|node| node.ty == "image_texture")
        {
            super::shader_ops::install_textured_graph(ctx.engine, handle, graph, &mut images)?;
        }
        material_handles.push(handle);
    }

    let names = extract_mesh_names(path);
    let mut parts = Vec::with_capacity(import.objects.len());
    for (i, obj) in import.objects.into_iter().enumerate() {
        let mesh_name = format!("Asset.{asset_id}.Mesh.{i}");
        let mesh_h = dom(ctx.engine.create(Kind::Mesh, &mesh_name))?;
        dom(ctx.engine.clear_materials(mesh_h))?;
        let mut geometry = super::mesh_ops::writer_geo_to_dom(&obj.geometry);
        let mut slot_remap: std::collections::HashMap<i32, i32> =
            std::collections::HashMap::new();
        let mut next_slot = 0i32;
        let mut face_slots = Vec::with_capacity(geometry.material_indices.len());
        for &mat_idx in &geometry.material_indices {
            if let Some(&mat_h) = material_handles.get(mat_idx.max(0) as usize) {
                let slot = match slot_remap.get(&mat_idx) {
                    Some(&slot) => slot,
                    None => {
                        dom(ctx.engine.append_material(mesh_h, mat_h))?;
                        let slot = next_slot;
                        next_slot += 1;
                        slot_remap.insert(mat_idx, slot);
                        slot
                    }
                };
                face_slots.push(slot);
            } else {
                face_slots.push(0);
            }
        }
        let face_count = geometry.face_offsets.len().saturating_sub(1);
        geometry.sharp_face = vec![false; face_count];
        geometry.material_indices = if next_slot > 0 {
            face_slots
        } else {
            Vec::new()
        };
        dom(ctx.engine.mesh_replace(mesh_h, &geometry))?;
        let object = match dom(ctx.engine.create_object(&mesh_name, Some(mesh_h))) {
            Ok(object) => object,
            Err(error) => {
                let _ = ctx.engine.remove(mesh_h);
                return Err(error);
            }
        };
        dom(ctx
            .engine
            .set_vec(object, "location", &obj.transform.location))?;
        dom(ctx
            .engine
            .set_vec(object, "rotation_euler", &obj.transform.rotation))?;
        dom(ctx.engine.set_vec(object, "scale", &obj.transform.scale))?;
        let id = ctx.intern_object(object);
        super::mesh_ops::shading(ctx, id, crate::model::AUTO)?;
        parts.push((names.get(i).unwrap_or(&mesh_name).clone(), object));
    }

    let (others, joints) = (Vec::new(), Vec::new());
    store_imported_asset_meta(ctx, asset_id, crate::HostImport { parts, others, joints })?;
    ctx.mark_edited();
    Ok(asset_id)
}

pub(crate) fn import_blend_or_glb(ctx: &mut EngineCtx<'_>, path: &str, kind: u32) -> Result<u32> {
    if kind > 3 {
        return Err(invalid("import format"));
    }
    import_objects(ctx, path, Some(kind))
}

pub(crate) fn import_asset(ctx: &mut EngineCtx<'_>, path: &str) -> Result<u32> {
    import_objects(ctx, path, None)
}

pub(crate) fn export_asset(ctx: &mut EngineCtx<'_>, frame: u32, path: &str) -> Result {
    dom(ctx.engine.flush_deferred())?;
    let live = crate::host::LiveScene::new().map_err(engine_err)?;
    live.sync_from_engine(&*ctx.engine).map_err(engine_err)?;
    live.set_frame(frame).map_err(engine_err)?;
    let eval_scene = crate::with(&crate::SCENES, live.handle(), |d| {
        let mut snapshot = d.film.sample(&d.scene, frame)?.scene.into_owned();
        let mut idx = 0u32;
        snapshot.meshes.retain(|_| {
            let keep = !d.film.hidden.contains(&idx);
            idx += 1;
            keep
        });
        Ok(snapshot)
    })?;
    crate::asset::export_writer_scene(&eval_scene, Path::new(path)).map_err(engine_err)
}

pub(crate) fn asset_part(ctx: &mut EngineCtx<'_>, asset_id: u32, name: &str) -> Result<u32> {
    if let Some(entries) = ctx.map.assets.get(asset_id as usize)
        && let Some(&(_, id)) = entries.iter().find(|(entry, _)| entry == name)
    {
        ctx.resolve_mesh_object(id)?;
        return Ok(id);
    }
    let scene = dom(ctx.engine.active_scene())?;
    let obj = (read_string_pairs(ctx, scene, &names_key(asset_id))?.into_iter())
        .find(|(part, _)| part == name)
        .and_then(|(_, object)| ctx.engine.find(Kind::Object, &object).ok())
        .ok_or_else(|| invalid("unknown asset mesh"))?;
    let id = ctx.intern_object(obj);
    ctx.resolve_mesh_object(id)?;
    Ok(id)
}

fn mat4_from_trs(loc: [f32; 3], rot: [f32; 3], scale: [f32; 3]) -> Mat4 {
    let rotation = Quat::from_euler(EulerRot::ZYX, rot[2], rot[1], rot[0]);
    Mat4::from_scale_rotation_translation(Vec3::from_array(scale), rotation, Vec3::from_array(loc))
}

fn apply_asset_placement(ctx: &mut EngineCtx<'_>, asset_id: u32) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    let pose = read_placements(ctx, scene, &pose_key(asset_id));
    let [loc, rot, scale] = pose.first().copied().unwrap_or(UNPLACED);
    let placement = mat4_from_trs(loc, rot, scale);
    let bases = read_placements(ctx, scene, &base_key(asset_id));
    let placed = read_strings(ctx, scene, &placed_key(asset_id))?;
    if ctx.engine.find(Kind::Object, &mover_name(asset_id)).is_ok() {
        let holder = holder(ctx, asset_id)?;
        return place(ctx, holder, placement);
    }
    for (name, [base_loc, base_rot, base_scale]) in placed.iter().zip(bases) {
        let Ok(object) = ctx.engine.find(Kind::Object, name) else {
            continue;
        };
        if moves_by_keys(ctx, object)? {
            // Its keys would undo a placement of its own.
            let holder = holder(ctx, asset_id)?;
            place(ctx, holder, placement)?;
            dom(ctx.engine.set_ptr(object, "parent", Some(holder)))?;
        } else {
            place(ctx, object, placement * mat4_from_trs(base_loc, base_rot, base_scale))?;
        }
    }
    Ok(())
}

fn mover_name(asset_id: u32) -> String {
    format!("Asset.{asset_id}.Motion")
}

/// The empty that carries an asset where its objects cannot be placed themselves.
fn holder(ctx: &mut EngineCtx<'_>, asset_id: u32) -> Result<Handle> {
    let name = format!("Asset.{asset_id}");
    match ctx.engine.find(Kind::Object, &name) {
        Ok(holder) => Ok(holder),
        Err(_) => dom(ctx.engine.create_object(&name, None)),
    }
}

/// The empty that moves an asset as a whole, within the one that places it.
fn mover(ctx: &mut EngineCtx<'_>, asset_id: u32) -> Result<Handle> {
    let name = mover_name(asset_id);
    if let Ok(mover) = ctx.engine.find(Kind::Object, &name) {
        return Ok(mover);
    }
    let holder = holder(ctx, asset_id)?;
    let mover = dom(ctx.engine.create_object(&name, None))?;
    dom(ctx.engine.set_ptr(mover, "parent", Some(holder)))?;
    let scene = dom(ctx.engine.active_scene())?;
    let bases = read_placements(ctx, scene, &base_key(asset_id));
    let placed = read_strings(ctx, scene, &placed_key(asset_id))?;
    for (name, [loc, rot, scale]) in placed.iter().zip(bases) {
        if let Ok(object) = ctx.engine.find(Kind::Object, name) {
            if !moves_by_keys(ctx, object)? {
                place(ctx, object, mat4_from_trs(loc, rot, scale))?;
            }
            dom(ctx.engine.set_ptr(object, "parent", Some(mover)))?;
        }
    }
    apply_asset_placement(ctx, asset_id)?;
    Ok(mover)
}

/// The mesh objects of an asset.
fn asset_parts(ctx: &EngineCtx<'_>, asset_id: u32) -> Result<Vec<Handle>> {
    if let Some(entries) = ctx.map.assets.get(asset_id as usize).filter(|e| !e.is_empty()) {
        return entries.iter().map(|&(_, id)| ctx.resolve_object(id)).collect();
    }
    let scene = dom(ctx.engine.active_scene())?;
    let names = read_string_pairs(ctx, scene, &names_key(asset_id))?;
    if names.is_empty() {
        return Err(invalid("unknown asset"));
    }
    let found = names.iter().filter_map(|(_, name)| ctx.engine.find(Kind::Object, name).ok());
    Ok(found.collect())
}

fn held_key(asset_id: u32) -> String {
    format!("ba_asset_{asset_id}_joints")
}

/// Play a motion clip on an asset from frame `start` on. Before it the first frame of the
/// clip stands.
pub(crate) fn asset_motion(
    ctx: &mut EngineCtx<'_>,
    asset_id: u32,
    clip: &ba_anim::bmot::BmotClip,
    start: u32,
) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    let parts = asset_parts(ctx, asset_id)?;
    let held = super::rigs::read_held(ctx, scene, &held_key(asset_id))?;
    let path = super::rigs::play(ctx, &parts, &held, clip, start)?;
    let moved = ctx.engine.find(Kind::Object, &mover_name(asset_id)).is_ok();
    if path.is_some() || moved {
        let path = path.unwrap_or_else(|| vec![(f64::from(start), vec![0.0; 3])]);
        let mover = mover(ctx, asset_id)?;
        dom(ctx.engine.keyframes_replace(mover, &[("location".to_owned(), path)], clip.looping))?;
    }
    ctx.mark_edited();
    Ok(())
}

fn place(ctx: &mut EngineCtx<'_>, object: Handle, matrix: Mat4) -> Result {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    let (z, y, x) = rotation.to_euler(EulerRot::ZYX);
    dom(ctx.engine.set_str(object, "rotation_mode", "XYZ"))?;
    dom(ctx.engine.set_vec(object, "location", &translation.to_array()))?;
    dom(ctx.engine.set_vec(object, "rotation_euler", &[x, y, z]))?;
    dom(ctx.engine.set_vec(object, "scale", &scale.to_array()))
}

/// Whether an action moves the object itself, not only its bones.
fn moves_by_keys(ctx: &EngineCtx<'_>, object: Handle) -> Result<bool> {
    super::rigs::animates(ctx.engine, object, &|path| {
        path == "location" || path == "scale" || path.starts_with("rotation_")
    })
}

pub(crate) fn asset_pose(
    ctx: &mut EngineCtx<'_>,
    asset_id: u32,
    channel: u32,
    name: &str,
    x: f32,
    y: f32,
    z: f32,
) -> Result {
    let v = [x, y, z];
    if !v.into_iter().all(f32::is_finite) {
        return Err(invalid("nonfinite pose"));
    }
    match channel {
        0..=2 => {
            if channel == 2 && v.contains(&0.0) {
                return Err(invalid("invalid pose channel or scale"));
            }
            let scene = dom(ctx.engine.active_scene())?;
            let key = pose_key(asset_id);
            let pose = read_placements(ctx, scene, &key);
            let mut pose = pose.first().copied().unwrap_or(UNPLACED);
            pose[channel as usize] = v;
            store_placements(ctx, scene, &key, &[pose])?;
            apply_asset_placement(ctx, asset_id)?;
        }
        3 => {
            let scene = dom(ctx.engine.active_scene())?;
            let parts = asset_parts(ctx, asset_id)?;
            let mut held = super::rigs::read_held(ctx, scene, &held_key(asset_id))?;
            let turn = Quat::from_euler(EulerRot::ZYX, z, y, x);
            super::rigs::pose_joint(ctx, &parts, &mut held, name, turn)?;
            super::rigs::store_held(ctx, scene, &held_key(asset_id), &held)?;
        }
        _ => return Err(invalid("invalid pose channel or scale")),
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn link_asset(
    ctx: &mut EngineCtx<'_>,
    blend_path: &str,
    name: &str,
    make_override: bool,
) -> Result<Vec<u32>> {
    let bytes = std::fs::read(blend_path).map_err(crate::io_at(blend_path))?;
    let source = ba_data_abi::blend::Blend::parse(&bytes).map_err(engine_err)?;
    let entries = ba_data_abi::blend::linker::inspect(&source, false);
    let mut local_objects = Vec::new();
    let mut linked_objects = Vec::new();
    let mut local_collections = Vec::new();
    let mut linked_collections = Vec::new();
    for entry in &entries {
        if entry.name != name {
            continue;
        }
        match entry.code.trim_end_matches('\0') {
            "OB" if !entry.linked => local_objects.push(entry.old),
            "OB" => linked_objects.push(entry.old),
            "GR" if !entry.linked => local_collections.push(entry.old),
            "GR" => linked_collections.push(entry.old),
            _ => {}
        }
    }
    let objects = if !local_objects.is_empty() {
        local_objects
    } else {
        linked_objects
    };
    let collections = if !local_collections.is_empty() {
        local_collections
    } else {
        linked_collections
    };

    // Build parent -> children map from all Object datablocks in `source` so linking a
    // parented root object (character, vehicle, prop assembly) brings its entire child
    // hierarchy intact while keeping the requested root(s) first.
    let mut children_by_parent: std::collections::HashMap<u64, Vec<u64>> =
        std::collections::HashMap::new();
    for ob in source.ids("OB") {
        let parent = ob.ptr("parent");
        if parent != 0 {
            children_by_parent.entry(parent).or_default().push(ob.old());
        }
    }
    let collect_descendants = |seeds: &[u64]| -> Vec<u64> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        for &seed in seeds {
            if seen.insert(seed) {
                out.push(seed);
                queue.push_back(seed);
            }
        }
        while let Some(parent) = queue.pop_front() {
            if let Some(children) = children_by_parent.get(&parent) {
                for &child in children {
                    if seen.insert(child) {
                        out.push(child);
                        queue.push_back(child);
                    }
                }
            }
        }
        out
    };

    let collect_collection_tree = |cols: &[u64]| -> (Vec<u64>, Vec<u64>) {
        let mut col_objs = Vec::new();
        let mut visited_cols = HashSet::new();
        let mut col_queue: std::collections::VecDeque<u64> = cols.iter().copied().collect();
        while let Some(col_old) = col_queue.pop_front() {
            if !visited_cols.insert(col_old) {
                continue;
            }
            if let Some(col_val) = source.get(col_old) {
                for gobj in col_val.list("gobject") {
                    let ob = gobj.ptr("ob");
                    if ob != 0 && !col_objs.contains(&ob) {
                        col_objs.push(ob);
                    }
                }
                for child_col in col_val.list("children") {
                    let sub = child_col.ptr("collection");
                    if sub != 0 {
                        col_queue.push_back(sub);
                    }
                }
            }
        }
        let col_obj_set: HashSet<u64> = col_objs.iter().copied().collect();
        let mut all_roots = cols.to_vec();
        for desc in collect_descendants(&col_objs) {
            if !col_obj_set.contains(&desc) && !all_roots.contains(&desc) {
                all_roots.push(desc);
            }
        }
        (all_roots, col_objs)
    };

    let mut roots: Vec<u64> = if !objects.is_empty() {
        let ob_tree = collect_descendants(&objects);
        if !collections.is_empty() {
            let (col_roots, col_objs) = collect_collection_tree(&collections);
            if col_objs.len() > ob_tree.len() {
                col_roots
            } else {
                ob_tree
            }
        } else {
            ob_tree
        }
    } else if !collections.is_empty() {
        collect_collection_tree(&collections).0
    } else {
        {
        let named = |code: &str| {
            let of_kind = entries.iter().filter(|entry| entry.code == code);
            of_kind.map(|entry| entry.name.clone()).collect::<Vec<_>>()
        };
        let mut names = named("OB");
        names.extend(named("GR"));
        return Err(not_in_library(blend_path, name, &names));
    }
    };
    // Actor part meshes/curves are mutable per-frame evaluator output. Keep their
    // data blocks as explicit local override roots so link_asset of an actor with
    // override can still edit attributes/material slots and update vertices.
    if make_override {
        let mut candidates = Vec::new();
        for &old in &roots {
            let Some(value) = source.get(old) else { continue };
            match value.ty() {
                "Object" => candidates.push(old),
                "Collection" => {
                    let (col_roots, col_objs) = collect_collection_tree(&[old]);
                    candidates.extend(col_objs);
                    candidates.extend(col_roots.into_iter().filter(|&candidate| {
                        source
                            .get(candidate)
                            .is_some_and(|value| value.ty() == "Object")
                    }));
                }
                _ => {}
            }
        }
        let mut seen: HashSet<u64> = roots.iter().copied().collect();
        let mut part_data = Vec::new();
        for old in candidates {
            let Some(object) = source.get(old) else { continue };
            if object.ty() != "Object" {
                continue;
            }
            let parent = object.ptr("parent");
            let parent_actor = parent != 0
                && source.get(parent).is_some_and(|parent| {
                    parent.ty() == "Object"
                        && ba_core::dom::frame_data::binding(parent).is_some()
                });
            let is_part = crate::actor::is_actor_part_object(object) || parent_actor;
            if !is_part {
                continue;
            }
            let data = object.ptr("data");
            if data != 0
                && object
                    .follow("data")
                    .is_some_and(|value| matches!(value.ty(), "Mesh" | "Curves"))
                && seen.insert(data)
            {
                part_data.push(data);
            }
        }
        roots.extend(part_data);
    }
    if !ctx.engine.file_path().is_empty() {
        let current = std::path::Path::new(&ctx.engine.file_path()).to_path_buf();
        let candidate = std::path::Path::new(blend_path);
        if let (Ok(a), Ok(b)) = (
            std::fs::canonicalize(current),
            std::fs::canonicalize(candidate),
        ) && a == b
        {
            return Err(invalid(&format!("'{blend_path}' is the scene being edited | fix: link a different .blend file")));
        }
    }
    let mode = if make_override {
        ba_data_abi::blend::linker::Mode::Override
    } else {
        ba_data_abi::blend::linker::Mode::Link
    };
    let stored_path = if blend_path.starts_with("//") || std::path::Path::new(blend_path).is_absolute()
    {
        blend_path.to_owned()
    } else if ctx.engine.file_path().is_empty() {
        // An unsaved session has no `.blend` directory for `//` to resolve against;
        // store the canonical absolute path (matching `library_load`'s `storage_path`).
        std::fs::canonicalize(blend_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| blend_path.to_owned())
    } else {
        let normalized = blend_path.replace('\\', "/");
        let trimmed = normalized.strip_prefix("./").unwrap_or(&normalized);
        format!("//{trimmed}")
    };
    let handles = dom(ctx
        .engine
        .load_ids_with_source_path(&source, blend_path, &stored_path, &roots, mode))?;
    let scene_h = dom(ctx.engine.active_scene())?;
    let master = dom(ctx.engine.ptr(scene_h, "master_collection"))?
        .ok_or_else(|| invalid("scene has no master collection"))?;
    let mut out_objects = Vec::new();
    for handle in handles {
        match dom(ctx.engine.kind(handle))? {
            Kind::Object => {
                if make_override
                    && ctx
                        .engine
                        .value(handle)
                        .is_ok_and(|v| v.ptr("id.lib") != 0)
                {
                    return Err(engine_err(format!(
                        "link_asset override returned read-only linked object {:?}",
                        ctx.object_name_str(handle)
                    )));
                }
                let linked = dom(ctx.engine.collection_items(master, "objects"))?.contains(&handle);
                if !linked {
                    dom(ctx.engine.link_object(master, handle))?;
                }
                out_objects.push(handle);
            }
            Kind::Collection => {
                let linked = dom(ctx.engine.collection_items(master, "children"))?.contains(&handle);
                if !linked {
                    dom(ctx.engine.link_child(master, handle))?;
                }
                for child in dom(ctx.engine.collection_items(handle, "all_objects"))? {
                    if dom(ctx.engine.kind(child))? == Kind::Object {
                        if make_override
                            && ctx
                                .engine
                                .value(child)
                                .is_ok_and(|v| v.ptr("id.lib") != 0)
                        {
                            return Err(engine_err(format!(
                                "link_asset override returned read-only linked collection object {:?}",
                                ctx.object_name_str(child)
                            )));
                        }
                        out_objects.push(child);
                    }
                }
            }
            _ => {}
        }
    }
    // Keep any object matching the requested root name first in the returned list.
    if let Some(pos) = out_objects
        .iter()
        .position(|&h| ctx.object_name_str(h) == name)
        && pos > 0
    {
        let root_h = out_objects.remove(pos);
        out_objects.insert(0, root_h);
    }
    let mut ids = Vec::new();
    for handle in out_objects {
        let id = ctx.intern_object(handle);
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ctx.mark_edited();
    Ok(ids)
}

pub(crate) fn ext_state_get(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    slot_id: &str,
) -> Result<Option<Vec<u8>>> {
    if slot_id.is_empty() {
        return Err(invalid("empty string"));
    }
    let scene = dom(ctx.engine.active_scene())?;
    let target = if entity.is_empty() {
        scene
    } else {
        ctx.engine.find(Kind::Object, entity).unwrap_or(scene)
    };
    let key = crate::host::ext_state_idprop_key(slot_id);
    match ctx.engine.idprop_get_bytes(target, &key) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.code == ba_core::dom::BA_ERR_NOT_FOUND => Ok(None),
        Err(e) => Err(super::shim_err(e)),
    }
}

pub(crate) fn ext_state_set(
    ctx: &mut EngineCtx<'_>,
    entity: &str,
    slot_id: &str,
    bytes: &[u8],
) -> Result {
    if slot_id.is_empty() {
        return Err(invalid("empty string"));
    }
    match crate::ext::native_ext_registry().validate_state(slot_id, bytes) {
        Ok(()) => {}
        Err(ba_data_abi::ext::native_v2::NativeExtError::NotFound { .. }) => {}
        Err(err) => return Err(engine_err(err)),
    }
    let scene = dom(ctx.engine.active_scene())?;
    let target = if entity.is_empty() {
        scene
    } else {
        ctx.engine.find(Kind::Object, entity).unwrap_or(scene)
    };
    let key = crate::host::ext_state_idprop_key(slot_id);
    dom(ctx.engine.idprop_set_bytes(target, &key, bytes))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn armature_set_bone_pose(
    ctx: &mut EngineCtx<'_>,
    obj_id: u32,
    bone_name: &str,
    frame: u32,
    quat_xyzw: [f32; 4],
    loc_xyz: Option<[f32; 3]>,
) -> Result {
    if bone_name.is_empty() {
        return Err(invalid("bone_name must not be empty"));
    }
    if !quat_xyzw.into_iter().all(f32::is_finite) {
        return Err(invalid("non-finite bone quaternion"));
    }
    if let Some(loc) = loc_xyz
        && !loc.into_iter().all(f32::is_finite)
    {
        return Err(invalid("non-finite bone location"));
    }
    let raw = Quat::from_xyzw(quat_xyzw[0], quat_xyzw[1], quat_xyzw[2], quat_xyzw[3]);
    let q = if raw.length_squared() > 1e-12 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    };
    let obj = ctx.resolve_object(obj_id)?;
    super::rigs::key_bone(ctx, obj, bone_name, frame, q, loc_xyz)?;
    ctx.mark_edited();
    Ok(())
}