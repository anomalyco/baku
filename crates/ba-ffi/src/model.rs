//! Geometry edits are evaluated in local space; operands and measurements
//! use the same resolved world matrices as a rendered frame.
use super::*;
use ba_native_script::{Geometry as Triangles, model};
use glam::Mat4;

pub(super) const AUTO: f32 = 60.;

pub(super) fn unpack(g: &Geometry) -> Triangles {
    let mut indices = vec![];
    for f in g.face_offsets.windows(2) {
        let face = &g.corner_verts[f[0] as usize..f[1] as usize];
        for bc in face[1..].windows(2) {
            indices.push([face[0] as u32, bc[0] as u32, bc[1] as u32]);
        }
    }
    Triangles {
        positions: g.positions.clone(),
        indices,
    }
}

pub(super) fn world(d: &mut Document, id: u32) -> Result<(Triangles, Mat4)> {
    let scene = if d.film.objects.bound(id)
        || d.film.objects.rigid.contains_key(&id)
        || d.film.assets.iter().any(|a| a.contains(id))
        || d.film.has_tracks(id)
    {
        d.film.geometry(&d.scene, d.film.frame)?
    } else {
        std::borrow::Cow::Borrowed(&d.scene)
    };
    world_in(&scene, id)
}

// Batch queries resolve the animated scene once, then transform each mesh.
pub(super) fn world_in(scene: &Scene, id: u32) -> Result<(Triangles, Mat4)> {
    let obj = scene
        .meshes
        .get(id as usize)
        .ok_or_else(|| invalid("mesh index"))?;
    let mut g = unpack(&obj.geometry);
    let matrix = scene::mat4_from_transform(&obj.transform).map_err(engine)?;
    for p in &mut g.positions {
        *p = matrix.transform_point3((*p).into()).into();
    }
    if matrix.determinant() < 0. {
        for t in &mut g.indices {
            t.swap(0, 1);
        }
    }
    Ok((g, matrix))
}

fn pack(g: Triangles) -> Result<Geometry> {
    film::triangles(g.positions, g.indices.into_flattened())
}

unsafe fn points<'a, const N: usize>(p: *const f32, n: usize) -> Result<&'a [[f32; N]]> {
    if n == 0 || n > isize::MAX as usize / (4 * N) {
        return Err(invalid("point count"));
    }
    let data = unsafe {
        std::slice::from_raw_parts(pointer(p.cast_mut())?.as_ptr().cast::<[f32; N]>(), n)
    };
    if !data.iter().flatten().all(|v| v.is_finite()) {
        return Err(invalid("nonfinite profile or path"));
    }
    Ok(data)
}

/// # Safety
/// name and out are valid for the call. Commit only after bevel succeeds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_rounded_box(
    scene: u64,
    name: *const c_char,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
    segments: u32,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let base = unpack(&film::primitive(0, x, y, z, 0)?);
        let geometry = pack(model::bevel(&base, radius, segments as usize).map_err(engine)?)?;
        let id = film::insert_mesh(d, unsafe { text(name)? }, geometry, true)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// Profile contains np pairs; path contains nt triples (ignored for lathe).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_profile(
    scene: u64,
    name: *const c_char,
    profile: *const f32,
    np: usize,
    path: *const f32,
    nt: usize,
    segments: u32,
    closed: u32,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let (name, out, p) = unsafe { (text(name)?, pointer(out)?, points::<2>(profile, np)?) };
        let g = if segments == 0 {
            model::sweep(p, unsafe { points::<3>(path, nt)? })
        } else {
            model::lathe(p, segments as usize, closed != 0)
        }
        .map_err(engine)?;
        let id = film::insert_mesh(d, name, pack(g)?, true)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_shading(scene: u64, id: u32, angle: f32) -> BaStatus {
    film::edit(scene, |d| {
        film::mesh(d, id)?;
        if angle == -1. {
            d.film.smooth.remove(&id);
        } else if (0.0..=180.).contains(&angle) {
            d.film.smooth.insert(id, angle);
        } else {
            return Err(invalid(
                "smooth angle must be 0..180 degrees or -1 for flat",
            ));
        }
        Ok(())
    })
}

fn replace(d: &mut Document, id: u32, g: Triangles) -> Result {
    if d.film.objects.bound(id) {
        return Err(invalid(
            "model before binding attributes, morphs, curves or cloth",
        ));
    }
    let geo = &mut film::mesh(d, id)?.geometry;
    let mut new = pack(g)?;
    if let Some(&mat) = geo.material_indices.first() {
        if geo.material_indices.iter().any(|&m| m != mat) {
            return Err(invalid("model before assigning multiple materials"));
        }
        new.material_indices = vec![mat; new.face_offsets.len() - 1];
    }
    if geo.corner_verts == new.corner_verts && geo.face_offsets == new.face_offsets {
        new.uvs = std::mem::take(&mut geo.uvs);
    }
    *geo = new;
    Ok(())
}

/// # Safety
/// Operation is a NUL-terminated UTF-8 name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_modify(
    scene: u64,
    id: u32,
    op: *const c_char,
    x: f32,
    y: f32,
    n: u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let op = unsafe { text(op)? };
        if !(x.is_finite() && y.is_finite()) {
            return Err(invalid("nonfinite modifier"));
        }
        let base = unpack(&film::mesh(d, id)?.geometry);
        let result = match op.as_str() {
            "bevel" => model::bevel(&base, x, n as usize),
            "subsurf" => model::subsurf(&base, n),
            "displace" => model::displace(base, x, y, n),
            "x" | "y" | "z" | "X" | "Y" | "Z" => model::mirror(&base, &op, x),
            _ => return Err(invalid("unknown modifier or axis")),
        }
        .map_err(engine)?;
        replace(d, id, result)?;
        if matches!(op.as_str(), "bevel" | "subsurf") {
            d.film.smooth.insert(id, AUTO);
        }
        Ok(())
    })
}

/// # Safety
/// op is a NUL-terminated UTF-8 name. The cutter is consumed for rendering.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_boolean(
    scene: u64,
    id: u32,
    other: u32,
    op: *const c_char,
) -> BaStatus {
    film::edit(scene, |d| {
        if id == other {
            return Err(invalid("self boolean"));
        }
        let (a, m) = world(d, id)?;
        let (b, _) = world(d, other)?;
        let mut out = model::boolean(&a, &b, &unsafe { text(op)? }).map_err(engine)?;
        let inverse = m.inverse();
        for p in &mut out.positions {
            *p = inverse.transform_point3((*p).into()).into();
        }
        if m.determinant() < 0. {
            for t in &mut out.indices {
                t.swap(0, 1);
            }
        }
        replace(d, id, out)?;
        d.film.hidden.insert(other);
        Ok(())
    })
}

/// # Safety
/// out points to one writable float.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_clearance(scene: u64, a: u32, b: u32, out: *mut f32) -> BaStatus {
    boundary(|| {
        with(&SCENES, scene, |d| {
            let gap = model::clearance(&world(d, a)?.0, &world(d, b)?.0);
            unsafe { pointer(out)?.write(gap) };
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_lint(scene: u64) -> BaStatus {
    boundary(|| {
        with(&SCENES, scene, |d| {
            if d.scene.meshes.is_empty() && d.film.liquids.is_empty() && d.film.smoke.is_empty() {
                return Err(invalid("empty scene"));
            }
            d.export(d.film.frame, 1, 1, 1)?;
            Ok(())
        })
    })
}

/// # Safety
/// path names a readable image; out receives 1 for a blank frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_blank(path: *const c_char, out: *mut u32) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path)? };
        let stats = ba_imaging::compute_image_stats(std::path::Path::new(&path)).map_err(engine)?;
        unsafe { pointer(out)?.write(u32::from(stats.is_blank)) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_uses_the_beveled_mesh_and_animated_parent() {
        let (mut s, mut base, mut lift, mut part, mut gap) = (0, 0, 0, 0, 0.);
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            for (name, out) in [
                (c"Base", &mut base),
                (c"Lift", &mut lift),
                (c"Part", &mut part),
            ] {
                assert_eq!(
                    ba_scene_primitive(s, name.as_ptr(), 0, 1., 1., 1., 0, out),
                    BaStatus::Ok
                );
            }
            assert_eq!(
                ba_scene_modify(s, part, c"bevel".as_ptr(), 0.08, 0., 3),
                BaStatus::Ok
            );
            assert_eq!(ba_scene_parent(s, part, lift), BaStatus::Ok);
            assert_eq!(ba_scene_pose(s, lift, 3, 0, 0., 0., 2.), BaStatus::Ok);
            assert_eq!(ba_scene_pose(s, lift, 3, 8, 0., 0., 1.), BaStatus::Ok);
            for (frame, expected) in [(0, 1.), (4, 0.5), (8, 0.)] {
                assert_eq!(ba_scene_frame(s, frame), BaStatus::Ok);
                assert_eq!(ba_scene_clearance(s, base, part, &mut gap), BaStatus::Ok);
                assert!((gap - expected).abs() < 1e-5);
            }
            assert_eq!(ba_scene_lint(s), BaStatus::Ok);
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
    }
}
