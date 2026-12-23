//! Frame-relative shutter, sampled from absolute timeline poses. The BSG1
//! time stream is in seconds; Cycles expects the exposure itself in frames.
use super::*;
use ba_scene_graph::{H, Motion, Resources};
use glam::{EulerRot, Quat, Vec3};

pub(super) fn interval(duration: f32, open: f32, close: f32) -> Result<[f32; 2]> {
    if ![duration, open, close].into_iter().all(f32::is_finite)
        || duration < 0.
        || open > 0.
        || close < 0.
        || (open != 0. && close != 0. && open != -close)
        || !(close - open).is_finite()
    {
        return Err(invalid("shutter must be centered, leading or trailing"));
    }
    Ok(if open == close {
        [-duration / 2., duration / 2.]
    } else {
        [open, close]
    })
}

pub(super) fn interpolate(a: &Transform, b: &Transform, t: f32) -> Transform {
    if a.location == b.location && a.scale == b.scale && a.rotation == b.rotation {
        return a.clone();
    }
    let mix = |x: [f32; 3], y: [f32; 3]| Vec3::from(x).lerp(y.into(), t).to_array();
    let rot = |[x, y, z]: [f32; 3]| Quat::from_euler(EulerRot::XYZ, x, y, z);
    Transform {
        location: mix(a.location, b.location),
        scale: mix(a.scale, b.scale),
        rotation: rot(a.rotation)
            .slerp(rot(b.rotation), t)
            .to_euler(EulerRot::XYZ)
            .into(),
    }
}

pub(super) struct Exposure {
    frames: [f32; 3],
    poses: Vec<Scene>,
}
impl Exposure {
    pub fn sample(
        film: &mut film::Timeline,
        base: &Scene,
        frame: u32,
        [open, close]: [f32; 2],
    ) -> Result<Option<Self>> {
        if open == close {
            return Ok(None);
        }
        let frames = [open, open + (close - open) * 0.5, close];
        let mut poses = Vec::new();
        for dt in frames {
            let time = (frame as f64 + dt as f64).clamp(0., u32::MAX as f64);
            let mut a = film.geometry(base, time.floor() as u32)?.into_owned();
            let t = time.fract() as f32;
            if t != 0. {
                let b = film.geometry(base, time.ceil() as u32)?;
                a.camera = interpolate(&a.camera, &b.camera, t);
                for (a, b) in a.meshes.iter_mut().zip(&b.meshes) {
                    a.transform = interpolate(&a.transform, &b.transform, t);
                    for (p, q) in a.geometry.positions.iter_mut().zip(&b.geometry.positions) {
                        *p = Vec3::from(*p).lerp((*q).into(), t).into();
                    }
                }
            }
            // Never interpolate through an editorial cut.
            if let Some(c) = film.camera_at(frame, time) {
                a.camera = c;
            }
            poses.push(a);
        }
        Ok(Some(Self { frames, poses }))
    }
    pub fn export(
        &self,
        g: &mut ba_scene_graph::Scene,
        sample: &film::Sample<'_>,
        objects: &objects::Objects,
    ) -> anyhow::Result<()> {
        let [open, _, close] = self.frames;
        g.render.shutter = [open, close];
        let seconds = self.frames.map(|t| t * g.fps[1] as f32 / g.fps[0] as f32);
        let times = g.resources.raw(
            5,
            seconds.into_iter().flat_map(scene::color_bytes).collect(),
        )?;
        let motion = |r: &mut Resources, mode, values| {
            r.motion(&Motion {
                mode,
                n: 3,
                open: seconds[0],
                close: seconds[2],
                times,
                values,
            })
        };
        let mut transform = |id, poses: [&Transform; 3]| -> anyhow::Result<()> {
            let Some(e) = g.entities.get_mut(&id) else {
                return Ok(());
            };
            let values = poses
                .map(|t| scene::affine_from_transform(t, "motion"))
                .into_iter()
                .collect::<anyhow::Result<Vec<_>>>()?;
            if values.windows(2).any(|w| w[0] != w[1]) {
                let stream = g.resources.raw(
                    10,
                    values
                        .into_iter()
                        .flatten()
                        .flat_map(scene::color_bytes)
                        .collect(),
                )?;
                e.motion = motion(&mut g.resources, 1, stream)?;
            }
            Ok(())
        };
        transform(
            g.render.camera,
            std::array::from_fn(|k| &self.poses[k].camera),
        )?;
        for (i, _) in self.poses[0].meshes.iter().enumerate() {
            transform(
                scene::id(3, i),
                std::array::from_fn(|k| &self.poses[k].meshes[i].transform),
            )?;
        }
        for (i, object) in sample.scene.meshes.iter().enumerate() {
            // BAHAIR01 consumes keys instead of the proxy vertices. Cycles
            // accepts transform motion but no deform stream on this proxy.
            if objects.curves.contains_key(&(i as u32)) {
                continue;
            }
            let Some(mesh) = g.meshes.get_mut(&scene::id(4, i)) else {
                continue;
            };
            let stream = |r: &mut Resources, data: &[[f32; 3]]| {
                r.raw(
                    7,
                    data.iter()
                        .flatten()
                        .copied()
                        .flat_map(scene::color_bytes)
                        .collect(),
                )
            };
            let mut hashes: Vec<H> = vec![];
            if let Some((fps, velocity)) = sample.velocity.get(&i) {
                for dt in self.frames {
                    let points: Vec<_> = mesh
                        .positions
                        .iter()
                        .zip(velocity)
                        .map(|(&p, &v)| (Vec3::from(p) + Vec3::from(v) * (dt / fps)).to_array())
                        .collect();
                    hashes.push(stream(&mut g.resources, &points)?);
                }
            } else if i < self.poses[0].meshes.len()
                && self
                    .poses
                    .iter()
                    .any(|s| s.meshes[i].geometry.positions != object.geometry.positions)
            {
                for pose in &self.poses {
                    hashes.push(stream(
                        &mut g.resources,
                        &pose.meshes[i].geometry.positions,
                    )?);
                }
            }
            if !hashes.is_empty() {
                let values = g.resources.raw(1, hashes.into_flattened())?;
                mesh.deform = motion(&mut g.resources, 2, values)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_scene_graph::{NULL, Validated};
    #[test]
    fn worker_snapshot_contains_camera_pose_and_deformation_samples() {
        let mut s = 0;
        let mut m = 0;
        let mut key = 0;
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            assert_eq!(
                ba_scene_primitive(s, c"Flag".as_ptr(), 1, 2., 2., 0., 0, &mut m),
                BaStatus::Ok
            );
            let xyz = [-1., -1., 0., 1., -1., 0., 1., 1., 1., -1., 1., 1.];
            assert_eq!(
                ba_mesh_add_shape_key(s, m, c"Lift".as_ptr(), xyz.as_ptr(), 4, &mut key),
                BaStatus::Ok
            );
            for frame in [0, 2] {
                let x = frame as f32;
                let c = BaCamera {
                    eye: [x, -4., 2.],
                    target: [x, 0., 0.],
                    lens_mm: 50.,
                    focus_m: 0.,
                    fstop: 0.,
                    shutter: 0.5,
                    shutter_open: 0.,
                    shutter_close: 0.,
                    continuous: 1,
                };
                assert_eq!(ba_scene_shot(s, frame, c"Glide".as_ptr(), &c), BaStatus::Ok);
                assert_eq!(ba_scene_pose(s, m, 3, frame, x, 0., 0.), BaStatus::Ok);
                assert_eq!(
                    ba_mesh_key_shape_key(s, m, key, frame, x / 2.),
                    BaStatus::Ok
                );
            }
            assert_eq!(ba_object_set_visibility(s, m, 31, 1, 0), BaStatus::Ok);
            let (desc, data) = with(&SCENES, s, |doc| doc.export(1, 64, 64, 1)).unwrap();
            let view = Validated::new(&desc, scene::arena_payloads(&desc, &data).unwrap()).unwrap();
            assert_eq!(view.render_settings().shutter, [-0.25, 0.25]);
            assert_ne!(
                view.entity(view.render_settings().camera).unwrap().motion,
                NULL
            );
            let e = view.entity(scene::id(3, 0)).unwrap();
            assert_eq!(e.visibility, 31);
            assert_eq!(e.transform[3], 1.);
            assert_ne!(e.motion, NULL);
            assert_ne!(view.mesh(e.geometry).unwrap().deform, NULL);
            assert_eq!(
                view.mesh_view(e.geometry).unwrap().position(2).unwrap()[2],
                0.5
            );
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
    }
}
