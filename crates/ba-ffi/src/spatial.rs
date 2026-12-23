//! Evaluated, world-space queries. Use the same welded BVH as spatial.clearance.
use super::*;
use ba_core::dom::geom::solid::{self, Solid, Welder};
use glam::{DVec3, Vec2, Vec3};
use std::collections::HashSet;

pub(super) fn selection(d: &Document, ids: &[u32]) -> Result<Vec<u32>> {
    if ids.is_empty() {
        return Ok((0..d.scene.meshes.len() as u32)
            .filter(|i| !d.film.hidden.contains(i))
            .collect());
    }
    let mut seen = HashSet::new();
    if ids.iter().any(|i| {
        *i as usize >= d.scene.meshes.len() || d.film.hidden.contains(i) || !seen.insert(*i)
    }) {
        return Err(invalid("unknown, hidden or duplicate target"));
    }
    Ok(ids.to_vec())
}
/// # Safety
/// name and out as in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_find_mesh(
    scene: u64,
    name: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let name = unsafe { text(name)? };
            let id = engine::with_engine(scene, |ctx| engine::scene_ops::find_mesh(ctx, &name))?;
            unsafe { pointer(out)?.write(id) };
            return Ok(());
        }
        with(&SCENES, scene, |d| unsafe {
            let name = text(name)?;
            let id = d
                .scene
                .meshes
                .iter()
                .enumerate()
                .find(|(i, o)| !d.film.hidden.contains(&(*i as u32)) && o.name == name)
                .map(|(i, _)| i)
                .ok_or_else(|| invalid("unknown object name"))?;
            pointer(out)?.write(id as u32);
            Ok(())
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaClearance {
    pub signed_distance: f64,
    pub surface_distance: f64,
    pub p_a: [f64; 3],
    pub p_b: [f64; 3],
    pub intersects: u32,
}

fn solid(scene: &Scene, id: u32) -> Result<Solid> {
    let (mesh, _) = model::world_in(scene, id)?;
    let mut w = Welder::default();
    let points: Vec<_> = mesh
        .positions
        .into_iter()
        .map(|p| p.map(f64::from))
        .collect();
    if !w.add(&points, &mesh.indices) {
        return Err(invalid("bad mesh indices"));
    }
    w.finish()
        .and_then(Solid::new)
        .ok_or_else(|| invalid("no measurable surface"))
}
fn measure(a: &Solid, b: &Solid) -> BaClearance {
    let (signed_distance, p, q, hit) = solid::measure(a, b);
    BaClearance {
        signed_distance,
        surface_distance: p.distance(q),
        p_a: p.to_array(),
        p_b: q.to_array(),
        intersects: hit.into(),
    }
}
/// # Safety
/// out points to one BaClearance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_spatial_clearance_exact(
    scene: u64,
    a: u32,
    b: u32,
    out: *mut BaClearance,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let clearance = engine::with_engine(scene, |ctx| {
                engine::spatial_render::clearance_exact(ctx, a, b)
            })?;
            unsafe { pointer(out)?.write(clearance) };
            return Ok(());
        }
        with(&SCENES, scene, |d| unsafe {
            let sample = d.film.geometry(&d.scene, d.film.frame)?;
            pointer(out)?.write(measure(&solid(&sample, a)?, &solid(&sample, b)?));
            Ok(())
        })
    })
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaOverlap {
    pub a: u32,
    pub b: u32,
    pub contact: BaClearance,
}
pub(crate) unsafe fn output<T: Copy>(values: &[T], out: *mut T, cap: usize, n: *mut usize) -> Result {
    unsafe {
        pointer(n)?.write(values.len());
        if out.is_null() && cap == 0 {
            return Ok(());
        }
        if cap < values.len() {
            return Err((
                BaStatus::BufferTooSmall,
                "result grew; resize and retry".into(),
            ));
        }
        if !values.is_empty() {
            std::ptr::copy_nonoverlapping(values.as_ptr(), pointer(out)?.as_ptr(), values.len());
        }
    }
    Ok(())
}
/// # Safety
/// ids contains count mesh IDs; out contains cap pairs or is null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_spatial_overlaps(
    scene: u64,
    ids: *const u32,
    count: usize,
    out: *mut BaOverlap,
    cap: usize,
    n: *mut usize,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let requested = unsafe { slice(ids, count)? };
            let pairs = engine::with_engine(scene, |ctx| {
                engine::spatial_render::overlaps(ctx, requested)
            })?;
            return unsafe { output(&pairs, out, cap, n) };
        }
        with(&SCENES, scene, |d| unsafe {
            let ids = selection(d, slice(ids, count)?)?;
            let sample = d.film.geometry(&d.scene, d.film.frame)?;
            let solids = ids
                .iter()
                .map(|&id| solid(&sample, id))
                .collect::<Result<Vec<_>>>()?;
            let mut pairs = Vec::new();
            for (i, a) in solids.iter().enumerate() {
                for (j, b) in solids.iter().enumerate().skip(i + 1) {
                    if !a.bounds_overlap(b) {
                        continue;
                    }
                    let contact = measure(a, b);
                    if contact.intersects != 0 {
                        pairs.push(BaOverlap {
                            a: ids[i],
                            b: ids[j],
                            contact,
                        })
                    }
                }
            }
            output(&pairs, out, cap, n)
        })
    })
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaSegment {
    pub a: [f64; 3],
    pub b: [f64; 3],
}

/// # Safety
/// origin and normal point to triples. out contains cap segments or is null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_spatial_section(
    scene: u64,
    id: u32,
    origin: *const f64,
    normal: *const f64,
    out: *mut BaSegment,
    cap: usize,
    n: *mut usize,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let origin = unsafe { pointer(origin.cast_mut().cast::<[f64; 3]>())?.read() };
            let normal = unsafe { pointer(normal.cast_mut().cast::<[f64; 3]>())?.read() };
            let segments = engine::with_engine(scene, |ctx| {
                engine::spatial_render::section(ctx, id, origin, normal)
            })?;
            return unsafe { output(&segments, out, cap, n) };
        }
        with(&SCENES, scene, |d| unsafe {
            let origin = DVec3::from_array(pointer(origin.cast_mut().cast())?.read());
            let normal = DVec3::from_array(pointer(normal.cast_mut().cast())?.read())
                .try_normalize()
                .filter(|_| origin.is_finite())
                .ok_or_else(|| invalid("invalid section plane"))?;
            let (mesh, _) = model::world(d, id)?;
            let mut segments = Vec::new();
            let mut seen = HashSet::new();
            for face in mesh.indices {
                let p = face.map(|i| DVec3::from_array(mesh.positions[i as usize].map(f64::from)));
                let s = p.map(|p| (p - origin).dot(normal));
                if s == [0.; 3] {
                    continue;
                }
                let mut ends = Vec::with_capacity(2);
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    if s[i] == 0. {
                        ends.push(p[i]);
                    }
                    if s[i] * s[j] < 0. {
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
            output(&segments, out, cap, n)
        })
    })
}

pub(super) fn points(d: &mut Document, ids: &[u32], frame: u32) -> Result<Vec<Vec3>> {
    let mut selected = selection(d, ids)?;
    let scene = d.film.sample(&d.scene, frame)?.scene;
    let mut points = Vec::new();
    if ids.is_empty() {
        selected.extend(d.scene.meshes.len() as u32..scene.meshes.len() as u32);
        for smoke in &d.film.smoke {
            let guard = smoke.lock().map_err(|_| engine("smoke lock poisoned"))?;
            if let Some([lo, hi]) = guard.bounds(frame) {
                for i in 0..8 {
                    points.push(Vec3::from_array(std::array::from_fn(|j| {
                        if i & (1 << j) == 0 { lo[j] } else { hi[j] }
                    })));
                }
            }
        }
    }
    for id in selected {
        let obj = &scene.meshes[id as usize];
        let m = scene::mat4_from_transform(&obj.transform).map_err(engine)?;
        points.extend(
            obj.geometry
                .positions
                .iter()
                .map(|p| m.transform_point3((*p).into())),
        );
    }
    if points.is_empty() || points.iter().any(|p| !p.is_finite()) {
        return Err(invalid("empty or invalid target"));
    }
    Ok(points)
}
pub(super) fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| {
        (lo.min(p), hi.max(p))
    })
}
pub(super) fn basis(back: Vec3) -> (Vec3, Vec3) {
    let up = if back.z.abs() > 0.99999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = up.cross(back).normalize();
    (right, back.cross(right))
}
pub(super) fn orbit(az: f32, el: f32) -> Vec3 {
    Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize()
}
pub(super) fn fit(
    points: &[Vec3],
    back: Vec3,
    fill: f32,
    lens: f32,
    dims: Vec2,
) -> Result<BaCamera> {
    if !back.is_finite()
        || !(0.0..=1.).contains(&fill)
        || fill == 0.
        || !lens.is_finite()
        || lens <= 0.
        || dims.min_element() <= 0.
    {
        return Err(invalid("invalid camera parameters"));
    }
    let (lo, hi) = bounds(points);
    let center = (lo + hi) * 0.5;
    let (u, v) = basis(back);
    let multiplier = 2. * lens * dims.max_element() / (36. * fill);
    // Reserve depth relative to the subject, so a millimetre-scale prop can
    // fill the same fraction of the frame as a building.
    let min_depth = (hi - lo).length() * f32::EPSILON.sqrt();
    let mut distance = 0f32;
    for &p in points {
        let q = p - center;
        let extent = (Vec2::new(q.dot(u), q.dot(v)).abs() / dims).max_element();
        distance = distance.max(q.dot(back) + (extent * multiplier).max(min_depth));
    }
    let eye = center + back * distance;
    if !eye.is_finite() || eye == center {
        return Err(invalid("unrepresentable camera"));
    }
    Ok(BaCamera {
        eye: eye.into(),
        target: center.into(),
        lens_mm: lens,
        focus_m: 0.,
        fstop: 0.,
        shutter: 0.,
        shutter_open: 0.,
        shutter_close: 0.,
        continuous: 0,
    })
}
/// # Safety
/// ids contains n mesh IDs; out points to one BaCamera.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_fit(
    scene: u64,
    ids: *const u32,
    n: usize,
    w: u32,
    h: u32,
    az: f32,
    el: f32,
    fill: f32,
    lens: f32,
    out: *mut BaCamera,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let targets = unsafe { slice(ids, n)? };
            let camera = engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_fit(ctx, targets, w, h, az, el, fill, lens)
            })?;
            unsafe { pointer(out)?.write(camera) };
            return Ok(());
        }
        with(&SCENES, scene, |d| unsafe {
            let p = points(d, slice(ids, n)?, d.film.frame)?;
            pointer(out)?.write(fit(
                &p,
                orbit(az, el),
                fill,
                lens,
                Vec2::new(w as f32, h as f32),
            )?);
            Ok(())
        })
    })
}
/// # Safety
/// camera is readable; input and output point to three floats each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_camera_project(
    camera: *const BaCamera,
    w: u32,
    h: u32,
    input: *const f32,
    inverse: u32,
    out: *mut f32,
) -> BaStatus {
    boundary(|| unsafe {
        let c = pointer(camera.cast_mut())?.read();
        let p = Vec3::from_array(pointer(input.cast_mut().cast())?.read());
        let eye = Vec3::from(c.eye);
        let back = (eye - Vec3::from(c.target))
            .try_normalize()
            .ok_or_else(|| invalid("camera direction"))?;
        let (u, v) = basis(back);
        let f = c.lens_mm * w.max(h) as f32 / 36.;
        if w == 0 || h == 0 || f <= 0. || !f.is_finite() || inverse > 1 {
            return Err(invalid("invalid lens or dimensions"));
        }
        let (x, y) = (w as f32 * 0.5, h as f32 * 0.5);
        let q = if inverse == 1 {
            eye + ((p.x - x) * u / f + (y - p.y) * v / f - back) * p.z
        } else {
            let q = p - eye;
            let z = -q.dot(back);
            Vec3::new(x + q.dot(u) * f / z, y - q.dot(v) * f / z, z)
        };
        if !q.is_finite() {
            return Err(invalid("invalid projection"));
        }
        pointer(out.cast::<[f32; 3]>())?.write(q.into());
        Ok(())
    })
}
