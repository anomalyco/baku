//! Frame-relative shutter, sampled from absolute timeline poses. The BSG1
//! time stream is in seconds; Cycles expects the exposure itself in frames.
use super::*;
use ba_data_abi::scene_graph::{H, Motion, Resources};
use glam::Vec3;
use std::borrow::Cow;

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
    Transform {
        location: mix(a.location, b.location),
        scale: mix(a.scale, b.scale),
        rotation: scene::angles(scene::turn(a.rotation).slerp(scene::turn(b.rotation), t)),
    }
}

struct Pose {
    camera: Transform,
    transforms: Vec<Transform>,
    positions: Vec<Option<Vec<[f32; 3]>>>,
}

pub(super) struct Exposure {
    frames: [f32; 3],
    poses: Vec<Pose>,
}
impl Exposure {
    pub fn sample(
        film: &mut film::Timeline,
        base: &Scene,
        frame: u32,
        [open, close]: [f32; 2],
        velocity: &HashMap<usize, (f32, Vec<[f32; 3]>)>,
    ) -> Result<Option<Self>> {
        if open == close {
            return Ok(None);
        }
        let frames = [open, open + (close - open) * 0.5, close];
        let mut poses = Vec::with_capacity(3);
        for dt in frames {
            let time = (frame as f64 + dt as f64).clamp(0., u32::MAX as f64);
            let mut a = film.geometry(base, time.floor() as u32)?;
            let t = time.fract() as f32;
            let pose = if t == 0. {
                let camera = a.camera.clone();
                let transforms = a.meshes.iter().map(|m| m.transform.clone()).collect();
                let mut positions = Vec::with_capacity(a.meshes.len());
                match &mut a {
                    Cow::Borrowed(_) => positions.resize_with(a.meshes.len(), || None),
                    Cow::Owned(scene) => {
                        for (index, mesh) in scene.meshes.iter_mut().enumerate() {
                            if velocity.contains_key(&index) {
                                positions.push(None);
                            } else {
                                positions.push(Some(std::mem::take(&mut mesh.geometry.positions)));
                            }
                        }
                    }
                }
                Pose {
                    camera,
                    transforms,
                    positions,
                }
            } else {
                let b = film.geometry(base, time.ceil() as u32)?;
                let camera = interpolate(&a.camera, &b.camera, t);
                let count = a.meshes.len().min(b.meshes.len());
                let transforms = (0..count)
                    .map(|i| interpolate(&a.meshes[i].transform, &b.meshes[i].transform, t))
                    .collect();
                let borrowed = matches!(a, Cow::Borrowed(_)) && matches!(b, Cow::Borrowed(_));
                let mut positions = Vec::with_capacity(count);
                for i in 0..count {
                    if borrowed || velocity.contains_key(&i) {
                        positions.push(None);
                        continue;
                    }
                    let ap = &a.meshes[i].geometry.positions;
                    let bp = &b.meshes[i].geometry.positions;
                    if ap == bp {
                        positions.push(Some(ap.clone()));
                        continue;
                    }
                    let len = ap.len().min(bp.len());
                    let mut points = ap.clone();
                    if size_of_val(points.as_mut_slice()) >= scene::PARALLEL_BYTES {
                        use rayon::prelude::*;
                        let chunk = scene::par_chunk_size(len);
                        points[..len]
                            .par_chunks_mut(chunk)
                            .enumerate()
                            .for_each(|(ci, out)| {
                                let base = ci * chunk;
                                for (j, point) in out.iter_mut().enumerate() {
                                    let p = ap[base + j];
                                    let q = bp[base + j];
                                    *point = Vec3::from(p).lerp(q.into(), t).to_array();
                                }
                            });
                    } else {
                        for index in 0..len {
                            points[index] =
                                Vec3::from(ap[index]).lerp(bp[index].into(), t).to_array();
                        }
                    }
                    positions.push(Some(points));
                }
                Pose {
                    camera,
                    transforms,
                    positions,
                }
            };
            poses.push(pose);
        }
        // Never interpolate through an editorial cut.
        for (pose, &dt) in poses.iter_mut().zip(&frames) {
            let time = (frame as f64 + dt as f64).clamp(0., u32::MAX as f64);
            if let Some(c) = film.camera_at(frame, time) {
                pose.camera = c;
            }
        }
        Ok(Some(Self { frames, poses }))
    }
    pub fn export(
        &self,
        g: &mut ba_data_abi::scene_graph::Scene,
        sample: &film::Sample<'_>,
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
        for (i, first) in self.poses[0].transforms.iter().enumerate() {
            transform(
                scene::id(3, i),
                std::array::from_fn(|k| {
                    if k == 0 {
                        first
                    } else {
                        &self.poses[k].transforms[i]
                    }
                }),
            )?;
        }
        for (i, object) in sample.scene.meshes.iter().enumerate() {
            let Some(mesh) = g.meshes.get_mut(&scene::id(4, i)) else {
                continue;
            };
            let stream = |r: &mut Resources, data: &[[f32; 3]]| {
                let mut bytes = Vec::with_capacity(data.len() * 12);
                scene::append_f32_array_bytes(&mut bytes, data);
                r.raw(7, bytes)
            };
            let mut hashes: Vec<H> = vec![];
            if let Some((fps, velocity)) = sample.velocity.get(&i) {
                let len = mesh.positions.len().min(velocity.len());
                for dt in self.frames {
                    let factor = dt / fps;
                    let mut points = vec![[0f32; 3]; len];
                    if size_of_val(points.as_slice()) >= scene::PARALLEL_BYTES {
                        use rayon::prelude::*;
                        let chunk = scene::par_chunk_size(len);
                        points
                            .par_chunks_mut(chunk)
                            .enumerate()
                            .for_each(|(ci, out)| {
                                let base = ci * chunk;
                                for (j, point) in out.iter_mut().enumerate() {
                                    let position = mesh.positions[base + j];
                                    let delta = velocity[base + j];
                                    let value = (Vec3::from(position) + Vec3::from(delta) * factor)
                                        .to_array();
                                    *point = value.map(scene::canonical_zero);
                                }
                            });
                    } else {
                        for (index, point) in points.iter_mut().enumerate() {
                            let value = (Vec3::from(mesh.positions[index])
                                + Vec3::from(velocity[index]) * factor)
                                .to_array();
                            *point = value.map(scene::canonical_zero);
                        }
                    }
                    hashes.push(stream(&mut g.resources, &points)?);
                }
            } else if i < self.poses[0].positions.len()
                && self.poses.iter().any(|pose| {
                    pose.positions[i]
                        .as_ref()
                        .is_some_and(|positions| positions != &object.geometry.positions)
                })
            {
                for pose in &self.poses {
                    let positions = pose.positions[i]
                        .as_deref()
                        .unwrap_or(&object.geometry.positions);
                    hashes.push(stream(&mut g.resources, positions)?);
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
    use ba_data_abi::scene_graph::{NULL, Validated};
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

    /// Between two poses that are the same or turn about one axis of the world, an object
    /// stays on the way from one to the other.
    #[test]
    fn a_tilted_object_turns_the_short_way_between_two_frames() {
        let pose = |turn: glam::Quat| Transform {
            location: [0.0; 3],
            rotation: scene::angles(turn),
            scale: [1.0; 3],
        };
        let tilt = scene::turn([0.7, -0.4, 1.1]);
        let step = glam::Quat::from_rotation_z(0.5);
        let between = interpolate(&pose(tilt), &pose(step * tilt), 0.5);
        let wanted = glam::Quat::from_rotation_z(0.25) * tilt;
        let off = scene::turn(between.rotation).angle_between(wanted);
        assert!(off < 1e-3, "{off} off");
    }
}
