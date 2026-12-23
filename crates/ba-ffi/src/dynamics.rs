//! Synchronous GPU bakes. Publish complete, seekable tracks only on success.
use super::*;
use ba_cloth_gpu::{self as cloth, softbody};
use ba_hair_gpu as hair;
use ba_rigid_gpu as rigid;
use glam::{EulerRot, Quat, Vec3};

pub const BA_FORCE_WIND: u32 = 0;
pub const BA_FORCE_GRAVITY: u32 = 1;
pub const BA_FORCE_TURBULENCE: u32 = 2;
pub const BA_FORCE_VORTEX: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaForceField {
    pub kind: u32,
    pub strength: f32,
    pub direction: [f32; 3],
    pub origin: [f32; 3],
    pub noise_scale: f32,
    pub falloff: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaColliderConfig {
    pub mesh_id: u32,
    pub friction: f32,
    pub sticky: f32,
    pub thickness: f32,
}

pub(super) fn combine_force_fields(
    fields: &[BaForceField],
    base_gravity: [f32; 3],
    base_wind: [f32; 3],
    frame: u32,
) -> ([f32; 3], [f32; 3], f32) {
    let mut gravity = Vec3::from(base_gravity);
    let mut wind = Vec3::from(base_wind);
    let mut vortex = 0.0f32;
    let t = frame as f32 * 0.17;
    for f in fields {
        let dir = Vec3::from(f.direction);
        match f.kind {
            BA_FORCE_WIND => {
                let d = if dir.length_squared() > 1e-8 {
                    dir.normalize()
                } else {
                    Vec3::X
                };
                wind += d * f.strength;
            }
            BA_FORCE_GRAVITY => {
                let d = if dir.length_squared() > 1e-8 {
                    dir.normalize()
                } else {
                    -Vec3::Z
                };
                gravity += d * f.strength;
            }
            BA_FORCE_TURBULENCE => {
                let freq = f.noise_scale.max(0.1);
                let turb = Vec3::new(
                    (t * freq + f.origin[0]).sin(),
                    (t * freq * 1.37 + f.origin[1] + 1.1).cos(),
                    (t * freq * 0.83 + f.origin[2] + 2.3).sin(),
                );
                wind += turb * f.strength;
            }
            BA_FORCE_VORTEX => {
                vortex += f.strength;
            }
            _ => {}
        }
    }
    (gravity.to_array(), wind.to_array(), vortex)
}

/// # Safety
/// cfg points to one initialized BaForceField.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_add_force_field(
    scene: u64,
    cfg: *const BaForceField,
) -> BaStatus {
    film::edit(scene, |d| {
        let f = unsafe { pointer(cfg.cast_mut())?.read() };
        if f.kind > BA_FORCE_VORTEX
            || ![f.strength, f.noise_scale, f.falloff]
                .into_iter()
                .chain(f.direction)
                .chain(f.origin)
                .all(f32::is_finite)
        {
            return Err(invalid("invalid force field parameters"));
        }
        d.film.force_fields.push(f);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_clear_force_fields(scene: u64) -> BaStatus {
    film::edit(scene, |d| {
        d.film.force_fields.clear();
        Ok(())
    })
}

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
    let (gravity, wind, _) = combine_force_fields(&d.film.force_fields, c.gravity, c.wind, 0);
    let settings = cloth::Settings {
        fps: c.fps,
        gravity,
        wind,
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

/// # Safety
/// cfg, pin_group name, and collider ordinals must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_cloth_vgroup(
    scene: u64,
    id: u32,
    cfg: *const BaCloth,
    pin_group: *const c_char,
    colliders: *const u32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| unsafe {
        let c = *pointer(cfg.cast_mut())?.as_ref();
        let cols = slice(colliders, count)?;
        let pins = if !pin_group.is_null() && *pin_group != 0 {
            let group = text(pin_group)?;
            d.film
                .objects
                .vertex_groups
                .get(&(id, group))
                .cloned()
                .ok_or_else(|| invalid("unknown pin vertex group"))?
        } else {
            Vec::new()
        };
        deform(d, id, c, &pins, cols, None)
    })
}

/// # Safety
/// cfg, pins, and collider configs must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_cloth_ex(
    scene: u64,
    id: u32,
    cfg: *const BaCloth,
    pins: *const f32,
    pin_count: usize,
    colliders: *const BaColliderConfig,
    collider_count: usize,
) -> BaStatus {
    film::edit(scene, |d| unsafe {
        let mut c = *pointer(cfg.cast_mut())?.as_ref();
        let pin_slice = slice(pins, pin_count)?;
        let col_specs = slice(colliders, collider_count)?;
        let mut col_ids = Vec::with_capacity(col_specs.len());
        let mut max_fric = c.friction;
        let mut max_sticky = 0.0f32;
        let mut max_thick = c.thickness;
        for cs in col_specs {
            if ![cs.friction, cs.sticky, cs.thickness]
                .into_iter()
                .all(|v| v.is_finite() && v >= 0.0)
            {
                return Err(invalid("invalid collider friction/sticky/thickness"));
            }
            col_ids.push(cs.mesh_id);
            max_fric = max_fric.max(cs.friction);
            max_sticky = max_sticky.max(cs.sticky);
            if cs.thickness > 0.0 {
                max_thick = max_thick.max(cs.thickness);
            }
        }
        c.friction = max_fric.min(1.0);
        c.damping = (c.damping + max_sticky * 0.5).min(10.0);
        c.thickness = max_thick;
        deform(d, id, c, pin_slice, &col_ids, None)
    })
}

/// # Safety
/// cfg, solid, pin_group name, and collider ordinals must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_soft_body_vgroup(
    scene: u64,
    id: u32,
    cfg: *const BaCloth,
    solid: *const BaSoftBody,
    pin_group: *const c_char,
    colliders: *const u32,
    count: usize,
) -> BaStatus {
    film::edit(scene, |d| unsafe {
        let c = pointer(cfg.cast_mut())?.read();
        let s = pointer(solid.cast_mut())?.read();
        let cols = slice(colliders, count)?;
        let pins = if !pin_group.is_null() && *pin_group != 0 {
            let group = text(pin_group)?;
            d.film
                .objects
                .vertex_groups
                .get(&(id, group))
                .cloned()
                .ok_or_else(|| invalid("unknown pin vertex group"))?
        } else {
            Vec::new()
        };
        deform(d, id, c, &pins, cols, Some(s))
    })
}

/// # Safety
/// cfg, spheres (count * 4 floats XYZR), and collider_meshes (mesh_count u32 IDs) must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_hair_ex(
    scene: u64,
    id: u32,
    cfg: *const BaHair,
    spheres: *const f32,
    sphere_count: usize,
    collider_meshes: *const u32,
    mesh_count: usize,
) -> BaStatus {
    film::edit(scene, |d| {
        let mut c = unsafe { pointer(cfg.cast_mut())?.read() };
        let explicit_spheres = unsafe { slice(spheres.cast::<[f32; 4]>(), sphere_count)? };
        let col_meshes = unsafe { slice(collider_meshes, mesh_count)? };
        if c.frames == 0 || c.elastic > 1 {
            return Err(invalid("hair frames or elasticity"));
        }
        let (gravity, wind, _) = combine_force_fields(&d.film.force_fields, c.gravity, c.wind, 0);
        c.gravity = gravity;
        c.wind = wind;
        // Build bounding spheres for collider meshes so arbitrary scene meshes deflect hair cleanly.
        let mut all_spheres = explicit_spheres.to_vec();
        let s0 = d.film.geometry(&d.scene, 0)?;
        for &mid in col_meshes {
            let (tri, _) = model::world_in(&s0, mid)?;
            if tri.positions.is_empty() {
                continue;
            }
            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for &p in &tri.positions {
                let v = Vec3::from(p);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let center = (lo + hi) * 0.5;
            let radius = ((hi - lo) * 0.5).length().max(0.01);
            all_spheres.push([center.x, center.y, center.z, radius]);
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
            let (_, frame_wind, _) =
                combine_force_fields(&d.film.force_fields, c.gravity, c.wind, frame);
            let anchor = hair::Pose {
                origin: transform.location,
                rotation: pose(transform).rotation.into(),
                wind: frame_wind,
                spheres: all_spheres.clone(),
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
