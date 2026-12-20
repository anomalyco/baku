//! Camera and light lowering helpers with Blender's evaluated semantics.
use ba_blend::scene::{Camera, Light, LightType};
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

/// BSG1 v1 requires zero flags, so its worker always divides by the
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
            if area == 0. { 1. } else { area }
        }
        _ if light.radius == 0. => 4.,
        _ => 4. * PI * light.radius.powi(2),
    };
    energy * area
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::{Blend, Compression, writer};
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
        for (shape, y) in [(0, 2.), (1, 1.), (4, 2.), (5, 1.)] {
            light.area_shape_id = shape;
            for normalized in [true, false] {
                light.normalized = normalized;
                let out = super::super::light([1; 16], &light, pose);
                assert_eq!(out.flags, 0);
                assert_eq!(out.size_y, y);
                assert_eq!(out.energy, if normalized { 80. } else { 80. * 12. * y });
            }
        }
        Ok(())
    }
}
