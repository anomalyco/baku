//! Synchronous GPU bakes. Publish complete, seekable tracks only on success.
use super::*;
use ba_cloth_gpu::{self as cloth, softbody};
use ba_hair_gpu as hair;
use ba_rigid_gpu as rigid;
use glam::{EulerRot, Quat, Vec3};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaCloth {
    pub frames: u32,
    pub fps: f32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub damping: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub thickness: f32,
    pub self_distance: f32,
    pub pin_compliance: f32,
    pub speed_limit: f32,
    pub budget_mb: u32,
    pub relax_pins: u32,
    pub fabric: u32,
    pub kg_m2: f32,
    pub stretch: f32,
    pub shear: f32,
    pub bend: f32,
    pub drag: f32,
    pub lift: f32,
    pub friction: f32,
}

fn collider_frame(scene: &Scene, ids: &[u32]) -> Result<(Vec<cloth::Point>, Vec<cloth::Face>)> {
    let mut points = Vec::new();
    let mut faces = vec![];
    for &id in ids {
        let o = scene
            .meshes
            .get(id as usize)
            .ok_or_else(|| invalid("cloth collider mesh"))?;
        let t = scene::mat4_from_transform(&o.transform).map_err(engine)?;
        let g = model::unpack(&o.geometry);
        let base = u32::try_from(points.len()).map_err(|_| invalid("collider index overflow"))?;
        if points.len() + g.positions.len() > u32::MAX as usize {
            return Err(invalid("collider vertex count"));
        }
        points.extend(
            g.positions
                .into_iter()
                .map(|p| t.transform_point3(p.into()).to_array()),
        );
        faces.extend(g.indices.into_iter().map(|f| f.map(|i| base + i)));
    }
    Ok((points, faces))
}

/// # Safety
/// cfg, pin weights and collider ordinals are readable as specified in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_cloth(
    scene: u64,
    id: u32,
    cfg: *const BaCloth,
    pins: *const f32,
    n: usize,
    colliders: *const u32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| unsafe {
        deform(
            d,
            id,
            *pointer(cfg.cast_mut())?.as_ref(),
            slice(pins, n)?,
            slice(colliders, count)?,
            None,
        )
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaSoftBody {
    pub resolution: u32,
    pub material: u32,
    pub density: f32,
    pub young: f32,
    pub poisson: f32,
    pub damping: f32,
    pub friction: f32,
}

/// # Safety
/// cfg, physical material, pin weights and collider IDs must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_soft_body(
    scene: u64,
    id: u32,
    cfg: *const BaCloth,
    solid: *const BaSoftBody,
    pins: *const f32,
    n: usize,
    colliders: *const u32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| unsafe {
        deform(
            d,
            id,
            pointer(cfg.cast_mut())?.read(),
            slice(pins, n)?,
            slice(colliders, count)?,
            Some(pointer(solid.cast_mut())?.read()),
        )
    })
}

fn deform(
    d: &mut Document,
    id: u32,
    c: BaCloth,
    pins: &[f32],
    colliders: &[u32],
    solid: Option<BaSoftBody>,
) -> Result {
    if c.frames == 0
        || c.relax_pins > 1
        || colliders.contains(&id)
        || d.film.objects.shapes.contains_key(&id)
        || d.film.objects.curves.contains_key(&id)
        || d.film.objects.rigid.contains_key(&id)
        || d.film.objects.cloth.contains_key(&id)
    {
        return Err(invalid("cloth needs frames and an unbaked mesh"));
    }
    let settings = cloth::Settings {
        fps: c.fps,
        gravity: c.gravity,
        wind: c.wind,
        damping: c.damping,
        substeps: c.substeps,
        iterations: c.iterations,
        thickness: c.thickness,
        self_distance: c.self_distance,
        pin_compliance: c.pin_compliance,
        speed_limit: c.speed_limit,
        budget_mb: c.budget_mb,
        relax_pins: c.relax_pins != 0,
    };
    let geo = &film::mesh(d, id)?.geometry;
    let mut structural = vec![];
    for w in geo.face_offsets.windows(2) {
        let corners = &geo.corner_verts[w[0] as usize..w[1] as usize];
        structural.extend(
            corners
                .iter()
                .zip(corners.iter().cycle().skip(1))
                .map(|(&a, &b)| [a as u32, b as u32]),
        );
    }
    let mut solver = None;
    let mut soft_solver = None;
    let mut output = vec![];
    for f in 0..c.frames {
        let s = d.film.geometry(&d.scene, f)?;
        let (targets, tri) = collider_frame(&s, &[id])?;
        let (body, faces) = collider_frame(&s, colliders)?;
        let points = if let Some(solver) = &mut soft_solver {
            softbody::SoftSolver::advance(solver, &targets, &body).map_err(engine)?
        } else if let Some(b) = solid {
            let material = if b.material == u32::MAX {
                softbody::Material {
                    name: "custom",
                    density: b.density,
                    youngs_modulus: b.young,
                    poisson_ratio: b.poisson,
                    damping: b.damping,
                    friction: b.friction,
                }
            } else {
                *softbody::PRESETS
                    .get(b.material as usize)
                    .ok_or_else(|| invalid("soft-body material"))?
            };
            let cage =
                softbody::Cage::generate(&targets, &tri, b.resolution).map_err(|e| invalid(&e))?;
            soft_solver = Some(
                softbody::SoftSolver::new(cage, &targets, pins, material, settings, &body, &faces)
                    .map_err(engine)?,
            );
            targets
        } else if let Some(solver) = &mut solver {
            cloth::Solver::advance(solver, &targets, &body).map_err(engine)?
        } else {
            let fabric = if c.fabric == u32::MAX {
                cloth::Fabric {
                    name: "custom",
                    kg_m2: c.kg_m2,
                    stretch: c.stretch,
                    shear: c.shear,
                    bend: c.bend,
                    drag: c.drag,
                    lift: c.lift,
                    friction: c.friction,
                }
            } else {
                *cloth::PRESETS
                    .get(c.fabric as usize)
                    .ok_or_else(|| invalid("cloth fabric"))?
            };
            let topology = cloth::Topology::new(&targets, &tri, &structural, pins, fabric)
                .map_err(|e| invalid(&e))?;
            solver = Some(cloth::Solver::new(topology, settings, &body, &faces).map_err(engine)?);
            targets
        };
        let to_local = scene::mat4_from_transform(&s.meshes[id as usize].transform)
            .map_err(engine)?
            .inverse();
        output.push(
            points
                .into_iter()
                .map(|p| to_local.transform_point3(p.into()).to_array())
                .collect(),
        );
    }
    d.film.objects.cloth.insert(id, output);
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaRigid {
    pub frames: u32,
    pub fps: f32,
    pub gravity: [f32; 3],
    pub substeps: u32,
    pub iterations: u32,
    pub budget_bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaBody {
    pub scene: u64,
    pub id: u32,
    pub shape: u32,
    pub half: [f32; 3],
    pub mass: f32,
    pub velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
}
fn pose(t: &Transform) -> rigid::Pose {
    let [x, y, z] = t.rotation;
    rigid::Pose {
        position: t.location.into(),
        rotation: Quat::from_euler(EulerRot::XYZ, x, y, z),
    }
}

/// # Safety
/// cfg and count body records are readable throughout this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_rigid(
    scene: u64,
    cfg: *const BaRigid,
    bodies: *const BaBody,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| {
        let (c, specs) = unsafe { (pointer(cfg.cast_mut())?.read(), slice(bodies, count)?) };
        if specs.is_empty() || c.frames == 0 {
            return Err(invalid("rigid bake needs bodies and frames"));
        }
        let settings = rigid::Settings {
            frames: c.frames,
            fps: c.fps,
            gravity: c.gravity.into(),
            substeps: c.substeps,
            iterations: c.iterations,
            budget_bytes: c.budget_bytes,
        };
        let mut ids = std::collections::HashSet::new();
        let mut bodies = vec![];
        let s = d.film.geometry(&d.scene, 0)?;
        for b in specs {
            if b.scene != scene {
                return Err(bad_handle());
            }
            if !ids.insert(b.id)
                || b.mass != 0.
                    && (d.film.has_tracks(b.id) || d.film.objects.cloth.contains_key(&b.id))
            {
                return Err(invalid(
                    "dynamic bodies require distinct unparented meshes without pose keys",
                ));
            }
            let o = s
                .meshes
                .get(b.id as usize)
                .ok_or_else(|| invalid("rigid mesh"))?;
            let shape = match b.shape {
                0 => rigid::Shape::Box {
                    half: b.half.into(),
                },
                1 => rigid::Shape::Sphere { radius: b.half[0] },
                2 => rigid::Shape::Capsule {
                    radius: b.half[0],
                    half_segment: b.half[1],
                },
                3 | 4 => {
                    let g = model::unpack(&o.geometry);
                    let vertices = g
                        .positions
                        .into_iter()
                        .map(|p| Vec3::from(p) * Vec3::from(o.transform.scale))
                        .collect();
                    if b.shape == 3 {
                        rigid::Shape::Hull {
                            vertices,
                            faces: g.indices,
                        }
                    } else {
                        rigid::Shape::Mesh {
                            vertices,
                            faces: g.indices,
                        }
                    }
                }
                _ => return Err(invalid("rigid shape")),
            };
            let init = pose(&o.transform);
            bodies.push(rigid::Body {
                shape,
                position: init.position,
                rotation: init.rotation,
                mass: b.mass,
                velocity: b.velocity.into(),
                angular_velocity: b.angular_velocity.into(),
                friction: b.friction,
                restitution: b.restitution,
                linear_damping: b.linear_damping,
                angular_damping: b.angular_damping,
                keyframes: vec![],
            });
        }
        if specs
            .iter()
            .any(|b| b.mass == 0. && d.film.has_tracks(b.id))
        {
            for f in 0..c.frames {
                let s = d.film.geometry(&d.scene, f)?;
                for (b, body) in specs.iter().zip(&mut bodies) {
                    if b.mass == 0. && d.film.has_tracks(b.id) {
                        body.keyframes
                            .push(pose(&s.meshes[b.id as usize].transform))
                    }
                }
            }
        }
        rigid::estimate_bytes(&bodies, settings).map_err(engine)?;
        let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(engine)?;
        let frames = rigid::solve(&gpu.device, &gpu.queue, &bodies, settings).map_err(engine)?;
        for (index, b) in specs.iter().enumerate() {
            if b.mass > 0. {
                d.film
                    .objects
                    .rigid
                    .insert(b.id, frames.iter().map(|f| f[index]).collect());
            }
        }
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaHair {
    pub frames: u32,
    pub fps: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub diameter: f32,
    pub young: f32,
    pub density: f32,
    pub poisson: f32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub tip_force: [f32; 3],
    pub end_torque: f32,
    pub viscosity: f32,
    pub air_density: f32,
    pub cross_drag: f32,
    pub axial_drag: f32,
    pub exposure: f32,
    pub friction: f32,
    pub kinetic: f32,
    pub margin: f32,
    pub elastic: u32,
    pub coupling: f32,
    pub pressure: f32,
    pub pitch: f32,
}

/// # Safety
/// cfg and count world-space collider spheres (XYZR) are readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_hair(
    scene: u64,
    id: u32,
    cfg: *const BaHair,
    spheres: *const f32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let spheres = unsafe { slice(spheres.cast::<[f32; 4]>(), count)? };
        if c.frames == 0 || c.elastic > 1 {
            return Err(invalid("hair frames or elasticity"));
        }
        let curves = d
            .film
            .objects
            .curves
            .get(&id)
            .ok_or_else(|| invalid("hair needs a curves object"))?;
        let mut rods = vec![];
        for w in curves.offsets.windows(2) {
            let mut rod = hair::Rod::straight(curves.rest[w[0] as usize..w[1] as usize].to_vec());
            rod.rest = rod
                .points
                .windows(2)
                .map(|p| {
                    (Vec3::from(p[1]) - Vec3::from(p[0]))
                        .normalize_or_zero()
                        .to_array()
                })
                .collect();
            rod.validate().map_err(|e| invalid(&e.to_string()))?;
            rods.push(rod);
        }
        let settings = hair::Settings {
            fps: c.fps,
            substeps: c.substeps,
            iterations: c.iterations,
            fibre: hair::Fibre {
                diameter: c.diameter.into(),
                young: c.young.into(),
                density: c.density.into(),
                poisson: c.poisson.into(),
            },
            gravity: c.gravity,
            tip_force: c.tip_force,
            end_torque: c.end_torque.into(),
            viscosity: c.viscosity,
            air_density: c.air_density,
            cross_drag: c.cross_drag,
            axial_drag: c.axial_drag,
            exposure: c.exposure,
            friction: c.friction,
            kinetic: c.kinetic,
            margin: c.margin,
            elastic: c.elastic != 0,
            coupling: c.coupling,
            pressure: c.pressure,
            pitch: c.pitch,
        };
        settings.validate().map_err(|e| invalid(&e.to_string()))?;
        let mut frames = vec![curves.rest.clone()];
        let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(engine)?;
        let mut solver = None;
        for frame in 0..c.frames {
            let s = d.film.geometry(&d.scene, frame)?;
            let transform = &s.meshes[id as usize].transform;
            if transform.scale.iter().any(|x| (x - 1.).abs() > 1e-5) {
                return Err(invalid("hair dynamics require unit world scale"));
            }
            let anchor = hair::Pose {
                origin: transform.location,
                rotation: pose(transform).rotation.into(),
                wind: c.wind,
                spheres: spheres.to_vec(),
            };
            if let Some(solver) = &mut solver {
                let f = hair::Solver::advance(solver, &anchor).map_err(engine)?;
                let offsets = f.offsets(&rods, &anchor, 1.).map_err(engine)?;
                let points = frames[0]
                    .iter()
                    .zip(offsets)
                    .map(|(&p, v)| (Vec3::from(p) + Vec3::from(v)).into())
                    .collect();
                frames.push(points);
            } else {
                solver = Some(
                    hair::Solver::new_rods(
                        &gpu.device,
                        &gpu.queue,
                        &rods,
                        &anchor,
                        settings,
                        None,
                        None,
                    )
                    .map_err(engine)?,
                );
            }
        }
        d.film.objects.curves.get_mut(&id).unwrap().frames = frames;
        Ok(())
    })
}
