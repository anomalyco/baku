//! Camera and light lowering helpers with Blender's evaluated semantics.
use ba_data_abi::blend::scene::{Camera, Light, LightType};
use glam::Mat4;

/// The focus object's distance is measured parallel to the optical axis.
pub(super) fn focus_distance(camera: &Camera, world: Mat4, focus: Option<Mat4>) -> f32 {
    if camera.use_dof
        && let Some(target) = focus
        && let Some(axis) = world.z_axis.truncate().try_normalize()
    {
        return (world.w_axis - target.w_axis).truncate().dot(axis).abs();
    }
    camera.focus_distance.max(0.)
}

/// The BSG1 importer normalizes emitter strength by the
/// emitter area. Fold that divisor into the power for unnormalized lights
/// (Cycles PointLight, SunLight and AreaLight::area, including delta lights).
pub(super) fn power(light: &Light, pose: Mat4) -> f32 {
    use std::f32::consts::PI;
    let energy = light.energy.max(0.) * light.exposure.exp2();
    if light.normalized {
        return energy;
    }
    let area = match light.ty {
        LightType::Sun if light.sun_angle > 0. => {
            PI * (0.5 * light.sun_angle.min(PI)).sin().powi(2)
        }
        LightType::Sun => 1.,
        LightType::Area => {
            let y = if matches!(light.area_shape_id, 1 | 5) {
                light.area_size_y
            } else {
                light.area_size_x
            };
            let u = pose.x_axis.truncate() * light.area_size_x;
            let v = pose.y_axis.truncate() * y;
            let area = u.length() * v.length();
            // Cycles AreaLight::area applies the ellipse factor for disks and ellipses.
            let area = if matches!(light.area_shape_id, 4 | 5) {
                area * std::f32::consts::FRAC_PI_4
            } else {
                area
            };
            if area == 0. { 1. } else { area }
        }
        _ if light.radius == 0. => 4.,
        _ => 4. * PI * light.radius.powi(2),
    };
    energy * area
}

/// A static Track To on the render camera is evaluated by the depsgraph
/// even when the saved Euler transform is already close to the target.
/// Preserve Blender's project/normalize order (constraint.cc::vectomat).
/// Returns `(owner_old, BACAM001_payload)`.
fn track_to(file: &ba_data_abi::blend::Blend<'_>) -> Option<(u64, Vec<u8>)> {
    use glam::Vec3;
    let scene = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .or_else(|| file.ids("SC").next())?;
    let camera = scene.follow("camera")?;
    let mut constraints = camera.list("constraints");
    let c = constraints.next()?;
    if constraints.next().is_some()
        || c.int("type") != 2
        || c.int("flag") & (4 | 512) != 0
        || c.int("ownspace") != 0
        || c.int("tarspace") != 0
        || c.float("enforce") != 1.
    {
        return None;
    }
    let data = c
        .follow("data")
        .filter(|v| v.ty() == "bTrackToConstraint")?;
    if !data.string("subtarget").is_empty() {
        return None;
    }
    let target = data.follow("tar")?;
    if target.old() == camera.old()
        || target.ptr("constraints.first") != 0
        || [camera, target]
            .iter()
            .any(|v| v.ptr("parent") != 0 || v.ptr("adt") != 0)
    {
        return None;
    }
    let owner = file.objects().find(|o| o.old == camera.old())?;
    let aim = file.objects().find(|o| o.old == target.old())?;
    let world = Mat4::from_cols_array_2d(&owner.matrix_world);
    let target = Mat4::from_cols_array_2d(&aim.matrix_world);
    let axis = usize::try_from(data.int("reserved1")).ok()?;
    let up = usize::try_from(data.int("reserved2")).ok()?;
    if axis > 5 || up > 2 || axis % 3 == up {
        return None;
    }
    let mut n = (world.w_axis - target.w_axis).truncate().try_normalize()?;
    if axis < 3 {
        n = -n;
    }
    let axis = axis % 3;
    let u = if data.int("flags") & 1 != 0 {
        target.z_axis.truncate()
    } else {
        Vec3::Z
    };
    let proj = (u - n * (u.dot(n) / n.dot(n))).try_normalize()?;
    let right = proj.cross(n).try_normalize()?;
    let mut basis = [Vec3::ZERO; 3];
    basis[axis] = n;
    basis[up] = proj;
    basis[3 - axis - up] = if (axis + 2) % 3 == up { right } else { -right };
    let mut evaluated = world;
    for (i, v) in basis.into_iter().enumerate() {
        *evaluated.col_mut(i) = (v * world.col(i).truncate().length()).extend(0.);
    }
    if owner.name.is_empty() {
        return None;
    }
    let mut record = b"BACAM001".to_vec();
    record.extend((owner.name.len() as u32).to_le_bytes());
    record.extend(owner.name.as_bytes());
    for m in [world, evaluated] {
        if !m.is_finite()
            || m.determinant().abs() < 1e-6
            || m.to_cols_array().iter().any(|v| v.abs() > 1e4)
        {
            return None;
        }
        for i in 0..12 {
            record.extend(super::geometry::color_bytes(m.col(i % 4)[i / 4]));
        }
    }
    Some((owner.old, record))
}

/// The active render camera whose static Track To is staged as `BACAM001`.
/// `constraints::solve` leaves its authored scene transform untouched so the
/// native worker keeps applying the staged evaluated pose.
pub(super) fn tracked_camera(file: &ba_data_abi::blend::Blend<'_>) -> Option<u64> {
    track_to(file).map(|(old, _)| old)
}

pub(super) fn stage_camera(file: &ba_data_abi::blend::Blend<'_>, scene: &mut ba_data_abi::scene_graph::Scene) {
    if let Some((_, bytes)) = track_to(file) {
        let hash = ba_data_abi::scene_graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
        scene.assets.0.insert(hash[..16].try_into().unwrap(), bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::{Blend, Compression, writer};
    use glam::Vec3;

    #[test]
    fn focus_axis_and_emitter_radiance() -> anyhow::Result<()> {
        let bytes = writer::Scene::default().encode(Compression::Raw)?;
        let blend = Blend::parse(&bytes)?;
        let mut c = blend.cameras().next().unwrap();
        c.use_dof = true;
        let world = Mat4::from_translation(Vec3::new(0., 0., 10.));
        let target = Mat4::from_translation(Vec3::new(3., 0., 5.));
        assert_eq!(focus_distance(&c, world, Some(target)), 5.);
        assert_eq!(focus_distance(&c, world, None), c.focus_distance);

        let mut light = blend.lights().next().unwrap();
        light.ty = LightType::Area;
        light.area_size_x = 2.;
        light.area_size_y = 1.;
        light.energy = 40.;
        light.exposure = 1.;
        let pose = Mat4::from_scale(Vec3::new(-2., 3., 1.));
        for (shape, y, ellipse) in [
            (0, 2., 1.),
            (1, 1., 1.),
            (4, 2., std::f32::consts::FRAC_PI_4),
            (5, 1., std::f32::consts::FRAC_PI_4),
        ] {
            light.area_shape_id = shape;
            for normalized in [true, false] {
                light.normalized = normalized;
                let out = super::super::light([1; 16], &light, pose);
                assert_eq!(out.flags, u32::from(matches!(shape, 4 | 5)));
                assert_eq!(out.size_y, y);
                // The pose scales the light axes to lengths 2 * size_x and 3 * size_y.
                let expected = if normalized {
                    80.
                } else {
                    80. * (2. * light.area_size_x) * (3. * y) * ellipse
                };
                assert!((out.energy - expected).abs() <= 1e-4 * expected);
            }
        }
        Ok(())
    }
}
