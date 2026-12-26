//! Synchronous GPU bakes. Publish complete, seekable tracks only on success.
use super::*;
use ba_cloth_gpu::{self as cloth, softbody};
use ba_core::dom::Handle;
use ba_hair_gpu as hair;
use ba_rigid_gpu as rigid;
use glam::Vec3;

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

/// The mesh of an object with its modifiers applied, as the document has it.
fn evaluated_geometry(
    ctx: &mut engine::EngineCtx<'_>,
    obj: Handle,
    mesh_h: Handle,
) -> Result<ba_core::dom::mesh::MeshGeometry> {
    let has_modifiers = !ctx
        .engine
        .modifiers(obj)
        .map_err(engine::shim_err)?
        .is_empty();
    if !has_modifiers {
        return ctx.engine.mesh_geometry(mesh_h).map_err(engine::shim_err);
    }
    ctx.engine.flush_deferred().map_err(engine::shim_err)?;
    mesh_or_raw(ctx, mesh_h, ctx.engine.evaluated_polygon_mesh(obj))
}

fn evaluated_geometry_at(
    ctx: &engine::EngineCtx<'_>,
    obj: Handle,
    mesh_h: Handle,
    frame: f32,
) -> Result<ba_core::dom::mesh::MeshGeometry> {
    let has_modifiers = !ctx
        .engine
        .modifiers(obj)
        .map_err(engine::shim_err)?
        .is_empty();
    if !has_modifiers {
        return ctx.engine.mesh_geometry(mesh_h).map_err(engine::shim_err);
    }
    mesh_or_raw(ctx, mesh_h, ctx.engine.evaluated_polygon_mesh_at(obj, frame))
}

fn mesh_or_raw(
    ctx: &engine::EngineCtx<'_>,
    mesh_h: Handle,
    evaluated: std::result::Result<Option<ba_blend::mesh::Mesh>, ba_core::dom::ShimError>,
) -> Result<ba_core::dom::mesh::MeshGeometry> {
    match evaluated {
        Ok(Some(mesh)) => Ok(ba_core::dom::mesh::MeshGeometry {
            positions: mesh.positions,
            edges: mesh.edges,
            face_offsets: mesh.face_offsets,
            corner_verts: mesh.corner_verts,
            uvs: mesh.uvs.as_ref().to_vec(),
            material_indices: mesh.material_indices,
            sharp_face: mesh.sharp_face,
            sharp_edge: mesh.sharp_edge,
        }),
        Ok(None) | Err(_) => ctx.engine.mesh_geometry(mesh_h).map_err(engine::shim_err),
    }
}

pub(super) fn ensure_overlay_mesh(ctx: &mut engine::EngineCtx<'_>, id: u32) -> Result<u32> {
    let (obj, mesh_h) = ctx.resolve_mesh_object(id)?;
    let dom_geo = evaluated_geometry(ctx, obj, mesh_h)?;
    let name = ctx.object_name_str(obj);
    if dom_geo.positions.is_empty() || dom_geo.face_offsets.len() <= 1 {
        return Err(invalid(&format!(
            "fluid collider/emitter mesh '{name}' is empty"
        )));
    }
    let geometry = engine::mesh_ops::dom_to_writer_geo(&dom_geo);
    let matrix = ctx.evaluated_world_matrix(obj)?;
    let transform = scene::transform_from_mat4(matrix).map_err(engine)?;
    if let Some(&mapped) = ctx.overlay.obj_map.get(&obj) {
        let doc = ctx.overlay.ensure_doc();
        let slot = doc
            .scene
            .meshes
            .get_mut(mapped as usize)
            .ok_or_else(|| invalid("overlay mesh mapping is stale"))?;
        slot.name = name;
        slot.geometry = geometry;
        slot.transform = transform;
        doc.edited = true;
        return Ok(mapped);
    }
    let mapped;
    {
        let doc = ctx.overlay.ensure_doc();
        mapped = u32::try_from(doc.scene.meshes.len())
            .map_err(|_| invalid("too many overlay meshes"))?;
        doc.film.smooth.insert(mapped, model::AUTO);
        doc.scene.meshes.push(MeshObject {
            name,
            geometry,
            transform,
        });
        doc.edited = true;
    }
    ctx.overlay.obj_map.insert(obj, mapped);
    Ok(mapped)
}

pub(super) fn ensure_overlay_material(
    ctx: &mut engine::EngineCtx<'_>,
    mat_id: u32,
) -> Result<u32> {
    if mat_id == u32::MAX {
        return Ok(u32::MAX);
    }
    let mat_h = ctx.resolve_material(mat_id)?;
    if let Some(&mapped) = ctx.overlay.mat_map.get(&mat_h) {
        return Ok(mapped);
    }
    let mat_name = engine::read_id_name(ctx.engine, mat_h);
    let idx = {
        let doc = ctx.overlay.ensure_doc();
        let idx = u32::try_from(doc.scene.materials.len())
            .map_err(|_| invalid("too many overlay materials"))?;
        doc.scene.materials.push(ba_blend::writer::Shader {
            name: mat_name.clone(),
            ..Default::default()
        });
        doc.edited = true;
        idx
    };
    ctx.overlay.mat_map.insert(mat_h, idx);
    ctx.overlay.overlay_to_engine_mat.insert(idx, mat_name);
    Ok(idx)
}

pub(super) fn edit_liquid_document(
    scene: u64,
    refs: &[u32],
    material: u32,
    f: impl FnOnce(
        &mut Document,
        &std::collections::HashMap<u32, u32>,
        u32,
        &[Arc<Mutex<crate::liquid::Source>>],
    ) -> Result,
) -> Result {
    if engine::is_engine_scene(scene) {
        engine::with_engine(scene, |ctx| {
            let mut map = std::collections::HashMap::new();
            for &id in refs {
                let local = ensure_overlay_mesh(ctx, id)?;
                map.insert(id, local);
            }
            let local_mat = ensure_overlay_material(ctx, material)?;
            let prepared_now = !ctx.overlay.liquid_turn_prepared;
            if prepared_now {
                ctx.overlay.prepare_liquid_turn();
            }
            let saved_liquids = if prepared_now {
                ctx.overlay.prev_liquids.clone()
            } else {
                ctx.overlay
                    .doc
                    .as_ref()
                    .map(|doc| doc.film.liquids.clone())
                    .unwrap_or_default()
            };
            let prev_liquids = ctx.overlay.prev_liquids.clone();
            let outcome = {
                let doc = ctx.overlay.ensure_doc();
                f(doc, &map, local_mat, &prev_liquids)
            };
            match outcome {
                Ok(()) => {
                    let doc = ctx.overlay.ensure_doc();
                    doc.edited = true;
                    ctx.overlay.liquid_sources_gen =
                        ctx.overlay.liquid_sources_gen.wrapping_add(1);
                    ctx.overlay.materialized_key = None;
                    ctx.mark_edited();
                    Ok(())
                }
                Err(error) => {
                    let doc = ctx.overlay.ensure_doc();
                    doc.film.liquids = saved_liquids;
                    if prepared_now {
                        ctx.overlay.liquid_turn_prepared = false;
                        ctx.overlay.prev_liquids.clear();
                    }
                    Err(error)
                }
            }
        })
    } else {
        with(&SCENES, scene, |doc| {
            f(doc, &std::collections::HashMap::new(), material, &[])?;
            doc.edited = true;
            Ok(())
        })
    }
}

pub(super) fn edit_document(
    scene: u64,
    refs: &[u32],
    f: impl FnOnce(&mut Document, &std::collections::HashMap<u32, u32>) -> Result,
) -> Result {
    if engine::is_engine_scene(scene) {
        engine::with_engine(scene, |ctx| {
            let mut map = std::collections::HashMap::new();
            for &id in refs {
                let local = ensure_overlay_mesh(ctx, id)?;
                map.insert(id, local);
            }
            let doc = ctx.overlay.ensure_doc();
            f(doc, &map)?;
            doc.edited = true;
            ctx.mark_edited();
            Ok(())
        })
    } else {
        with(&SCENES, scene, |doc| {
            f(doc, &std::collections::HashMap::new())?;
            doc.edited = true;
            Ok(())
        })
    }
}

pub(super) fn edit_scene(
    scene: u64,
    refs: &[u32],
    f: impl FnOnce(&mut Document, &std::collections::HashMap<u32, u32>) -> Result,
) -> BaStatus {
    boundary(|| edit_document(scene, refs, f))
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
    edit_scene(scene, &[], |d, _| {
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
    edit_scene(scene, &[], |d, _| {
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
    boundary(|| {
        let c = unsafe { *pointer(cfg.cast_mut())?.as_ref() };
        let pins = unsafe { slice(pins, n)? };
        let colliders = unsafe { slice(colliders, count)? };
        bake_cloth(scene, id, c, Pins::Weights(pins), colliders, None)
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
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let solid = unsafe { pointer(solid.cast_mut())?.read() };
        let pins = unsafe { slice(pins, n)? };
        let colliders = unsafe { slice(colliders, count)? };
        bake_cloth(scene, id, c, Pins::Weights(pins), colliders, Some(solid))
    })
}

enum Pins<'a> {
    Weights(&'a [f32]),
    /// A vertex group, or nothing pinned.
    Group(Option<String>),
}

/// What the solver needs to know of a frame, in world space.
struct ClothFrame {
    points: Vec<cloth::Point>,
    matrix: glam::Mat4,
    body: (Vec<cloth::Point>, Vec<cloth::Face>),
}

fn bake_cloth(
    scene: u64,
    id: u32,
    c: BaCloth,
    pins: Pins<'_>,
    colliders: &[u32],
    solid: Option<BaSoftBody>,
) -> Result {
    if c.frames == 0 || c.relax_pins > 1 || colliders.contains(&id) {
        return Err(invalid("cloth needs frames and a mesh that is no collider"));
    }
    if engine::is_engine_scene(scene) {
        return engine::with_engine(scene, |ctx| {
            cloth_in_engine(ctx, id, &c, pins, colliders, solid)
        });
    }
    with(&SCENES, scene, |d| {
        if d.film.objects.shapes.contains_key(&id)
            || d.film.objects.curves.contains_key(&id)
            || d.film.objects.rigid.contains_key(&id)
            || d.film.objects.cloth.contains_key(&id)
        {
            return Err(invalid("cloth needs an unbaked mesh"));
        }
        let geometry = film::mesh(d, id)?.geometry.clone();
        let pins = match pins {
            Pins::Weights(weights) => weights.to_vec(),
            Pins::Group(None) => vec![0.; geometry.positions.len()],
            Pins::Group(Some(group)) => d
                .film
                .objects
                .vertex_groups
                .get(&(id, group))
                .cloned()
                .ok_or_else(|| invalid("unknown pin vertex group"))?,
        };
        let fields = d.film.force_fields.clone();
        let frames = solve_cloth(&c, &fields, &geometry, &pins, solid, |frame| {
            let s = d.film.geometry(&d.scene, frame)?;
            let (points, _) = collider_frame(&s, &[id])?;
            Ok(ClothFrame {
                points,
                matrix: scene::mat4_from_transform(&s.meshes[id as usize].transform)
                    .map_err(engine)?,
                body: collider_frame(&s, colliders)?,
            })
        })?;
        d.film.objects.cloth.insert(id, frames);
        d.edited = true;
        Ok(())
    })
}

/// Solves cloth or a soft body of an engine scene. The mesh stays as it is in
/// the document; the solved points take its place in every frame that is read.
fn cloth_in_engine(
    ctx: &mut engine::EngineCtx<'_>,
    id: u32,
    c: &BaCloth,
    pins: Pins<'_>,
    colliders: &[u32],
    solid: Option<BaSoftBody>,
) -> Result {
    let shim = engine::shim_err;
    let (object, mesh) = ctx.resolve_mesh_object(id)?;
    let name = ctx.object_name_str(object);
    let mut worn = ctx.overlay.dressing();
    if garment::wears(&worn.garments, object)? {
        return Err(invalid(&format!("'{name}' is already a garment")));
    }
    worn.cloths.retain(|cloth| cloth.object != object);
    let bodies = colliders
        .iter()
        .map(|&id| Ok(ctx.object_name_str(ctx.resolve_mesh_object(id)?.0)))
        .collect::<Result<Vec<_>>>()?;
    let geometry = ctx.engine.mesh_geometry(mesh).map_err(shim)?;
    let geometry = engine::mesh_ops::dom_to_writer_geo(&geometry);
    let count = geometry.positions.len();
    let pins = match pins {
        Pins::Weights(weights) => weights.to_vec(),
        Pins::Group(None) => vec![0.; count],
        Pins::Group(Some(group)) => {
            let names = ctx.engine.mesh_vertex_group_names(object).map_err(shim)?;
            if !names.contains(&group) {
                return Err(invalid(&format!("'{name}' has no vertex group '{group}'")));
            }
            ctx.engine
                .mesh_vertex_group_weights(object, &group)
                .map_err(shim)?
        }
    };
    let fields = ctx.overlay.ensure_doc().film.force_fields.clone();
    let checkpoint = ctx.engine.checkpoint();
    let eng = &mut *ctx.engine;
    let solved = garment::mute(eng, object, false).and_then(|()| {
        solve_cloth(c, &fields, &geometry, &pins, solid, |frame| {
            let at = i32::try_from(frame).map_err(|_| invalid("too many cloth frames"))?;
            eng.frame_set(at).map_err(shim)?;
            garment::dress(eng, &worn, frame)?;
            eng.flush_deferred_eval().map_err(shim)?;
            eng.flush_deferred().map_err(shim)?;
            let snapshot = eng.snapshot();
            let (_, matrix, points) = garment::evaluated(eng, &snapshot, &name)?
                .ok_or_else(|| invalid(&format!("'{name}' is not in the scene")))?;
            if points.len() != count {
                return Err(invalid(&format!(
                    "a modifier before the cloth of '{name}' changes its vertices"
                )));
            }
            let world = |matrix: glam::Mat4, points: Vec<[f32; 3]>| {
                points
                    .into_iter()
                    .map(move |p| matrix.transform_point3(p.into()).to_array())
            };
            let mut body = (vec![], vec![]);
            for name in &bodies {
                let (mesh, matrix, points) = garment::evaluated(eng, &snapshot, name)?
                    .ok_or_else(|| invalid(&format!("collider '{name}' is not in the scene")))?;
                let base = u32::try_from(body.0.len() + points.len())
                    .map_err(|_| invalid("collider vertex count"))?
                    - points.len() as u32;
                body.0.extend(world(matrix, points));
                let triangles = garment::mesh_triangles(&snapshot, mesh);
                body.1.extend(triangles.map(|t| t.map(|i| base + i)));
            }
            Ok(ClothFrame {
                points: world(matrix, points).collect(),
                matrix,
                body,
            })
        })
    });
    ctx.engine.restore(&checkpoint).map_err(shim)?;
    let frames = Arc::new(solved?);
    let doc = ctx.overlay.ensure_doc();
    doc.film.cloths.retain(|cloth| cloth.object != object);
    doc.film.cloths.push(garment::Baked { object, frames });
    doc.edited = true;
    ctx.mark_edited();
    Ok(())
}

/// Points of the cloth in its own space, frame by frame.
fn solve_cloth(
    c: &BaCloth,
    fields: &[BaForceField],
    geometry: &ba_blend::writer::Geometry,
    pins: &[f32],
    solid: Option<BaSoftBody>,
    mut at: impl FnMut(u32) -> Result<ClothFrame>,
) -> Result<Vec<Vec<[f32; 3]>>> {
    let (gravity, wind, _) = combine_force_fields(fields, c.gravity, c.wind, 0);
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
        follow: if solid.is_some() { 1. } else { 0. },
    };
    let tri = model::unpack(geometry).indices;
    let mut structural = vec![];
    for w in geometry.face_offsets.windows(2) {
        let corners = &geometry.corner_verts[w[0] as usize..w[1] as usize];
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
        let ClothFrame {
            points: targets,
            matrix,
            body: (body, faces),
        } = at(f)?;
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
        let to_local = matrix.inverse();
        output.push(
            points
                .into_iter()
                .map(|p| to_local.transform_point3(p.into()).to_array())
                .collect(),
        );
    }
    Ok(output)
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
    rigid::Pose {
        position: t.location.into(),
        rotation: scene::turn(t.rotation),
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
    boundary(|| {
        let (c, specs) = unsafe { (pointer(cfg.cast_mut())?.read(), slice(bodies, count)?) };
        if specs.is_empty() || c.frames == 0 {
            return Err(invalid("rigid bake needs bodies and frames"));
        }
        if engine::is_engine_scene(scene) {
            if specs.iter().any(|b| b.scene != scene) {
                return Err(bad_handle());
            }
            return engine::with_engine(scene, |ctx| rigid_in_engine(ctx, &c, specs));
        }
        with(&SCENES, scene, |d| {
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
                bodies.push(rigid_body(
                    b,
                    pose(&o.transform),
                    o.transform.scale.into(),
                    || Ok(model::unpack(&o.geometry)),
                )?);
            }
            if specs.iter().any(|b| b.mass == 0. && d.film.has_tracks(b.id)) {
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
            let frames = solve_rigid(&c, &bodies)?;
            for (index, b) in specs.iter().enumerate() {
                if b.mass > 0. {
                    let track = frames.iter().map(|f| f[index]).collect();
                    d.film.objects.rigid.insert(b.id, track);
                }
            }
            d.edited = true;
            Ok(())
        })
    })
}

fn rigid_body(
    b: &BaBody,
    start: rigid::Pose,
    scale: Vec3,
    mesh: impl FnOnce() -> Result<ba_shape::Geometry>,
) -> Result<rigid::Body> {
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
            let g = mesh()?;
            let vertices = g
                .positions
                .into_iter()
                .map(|p| Vec3::from(p) * scale)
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
    Ok(rigid::Body {
        shape,
        position: start.position,
        rotation: start.rotation,
        mass: b.mass,
        velocity: b.velocity.into(),
        angular_velocity: b.angular_velocity.into(),
        friction: b.friction,
        restitution: b.restitution,
        linear_damping: b.linear_damping,
        angular_damping: b.angular_damping,
        keyframes: vec![],
    })
}

/// Poses of all bodies, frame by frame.
fn solve_rigid(c: &BaRigid, bodies: &[rigid::Body]) -> Result<Vec<Vec<rigid::Pose>>> {
    let settings = rigid::Settings {
        frames: c.frames,
        fps: c.fps,
        gravity: c.gravity.into(),
        substeps: c.substeps,
        iterations: c.iterations,
        budget_bytes: c.budget_bytes,
    };
    rigid::estimate_bytes(bodies, settings).map_err(engine)?;
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().map_err(engine)?;
    rigid::solve(&gpu.device, &gpu.queue, bodies, settings).map_err(engine)
}

/// Marks the action a bake wrote, so that the next bake may replace it.
const RIGID_BAKE_PROP: &str = "baku_rigid_bake";

/// Solves the bodies of an engine scene and writes the dynamic ones back as
/// location and rotation keys, one per frame.
fn rigid_in_engine(ctx: &mut engine::EngineCtx<'_>, c: &BaRigid, specs: &[BaBody]) -> Result {
    let shim = engine::shim_err;
    let mut objects = vec![];
    let mut moving = vec![];
    let mut baked = vec![];
    for b in specs {
        let (object, _) = ctx.resolve_mesh_object(b.id)?;
        let name = ctx.object_name_str(object);
        if objects.contains(&object) {
            return Err(invalid(&format!("rigid body '{name}' is given twice")));
        }
        let value = ctx.engine.value(object).map_err(shim)?;
        let bound = value.ptr("parent") != 0 || value.list("constraints").next().is_some();
        let animated = value.ptr("adt") != 0;
        let action = ctx.engine.bound_action(object).map_err(shim)?;
        let mut earlier = None;
        if b.mass != 0. {
            if let Some((action, _)) = action {
                let marks = ctx.engine.idprop_keys(action).map_err(shim)?;
                earlier = marks
                    .iter()
                    .any(|k| k == RIGID_BAKE_PROP)
                    .then_some(action);
            }
            if bound || action.is_some() && earlier.is_none() {
                return Err(invalid(&format!(
                    "dynamic rigid body '{name}' must have no parent, constraints or keys"
                )));
            }
        }
        moving.push(b.mass == 0. && (bound || animated));
        baked.push(earlier);
        objects.push(object);
    }
    let bodies = sample_bodies(ctx, c, specs, &objects, &moving)?;
    let frames = solve_rigid(c, &bodies)?;
    for (i, &object) in objects.iter().enumerate() {
        if specs[i].mass == 0. {
            continue;
        }
        if let Some(action) = baked[i] {
            ctx.engine.bind_action(object, None).map_err(shim)?;
            ctx.engine.remove(action).map_err(shim)?;
        }
        let mut last = Vec3::from(ctx.euler(object));
        let mut location = vec![];
        let mut rotation = vec![];
        for (frame, poses) in frames.iter().enumerate() {
            last = nearest_euler(poses[i].rotation, last);
            location.push((frame as f64, poses[i].position.to_array().to_vec()));
            rotation.push((frame as f64, last.to_array().to_vec()));
        }
        ctx.engine
            .set_str(object, "rotation_mode", "XYZ")
            .map_err(shim)?;
        ctx.engine
            .keyframes_insert_batch(
                object,
                &[
                    ("location".to_owned(), location),
                    ("rotation_euler".to_owned(), rotation),
                ],
            )
            .map_err(shim)?;
        let (action, _) = ctx
            .engine
            .bound_action(object)
            .map_err(shim)?
            .ok_or_else(|| engine("the rigid bake left no action"))?;
        ctx.engine
            .idprop_set_bytes(action, RIGID_BAKE_PROP, &[1])
            .map_err(shim)?;
    }
    ctx.mark_edited();
    Ok(())
}

/// The bodies as they stand at frame 0, with the path of those that move by
/// themselves. Evaluates transforms (including parent chains, constraints, and
/// referenced armature poses) directly in memory without flushing or building a
/// BSG1 snapshot.
fn sample_bodies(
    ctx: &mut engine::EngineCtx<'_>,
    c: &BaRigid,
    specs: &[BaBody],
    objects: &[Handle],
    moving: &[bool],
) -> Result<Vec<rigid::Body>> {
    let shim = engine::shim_err;
    let last = if moving.contains(&true) { c.frames } else { 1 };
    if last == 0 {
        return Ok(vec![]);
    }
    let _ = i32::try_from(last - 1).map_err(|_| invalid("too many rigid frames"))?;

    let mut per_body: Vec<Option<Vec<glam::Mat4>>> = vec![None; objects.len()];
    let mut moving_idx = Vec::new();
    let mut static_idx = Vec::new();
    for (i, &is_moving) in moving.iter().enumerate() {
        if last > 1 && is_moving {
            moving_idx.push(i);
        } else {
            static_idx.push(i);
        }
    }
    let mut fill = |indices: &[usize], frames: &[f32]| -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let targets: Vec<_> = indices.iter().map(|&i| objects[i]).collect();
        let sampled = ctx.engine.sample_world_matrices(&targets, frames).map_err(shim)?;
        for (&i, poses) in indices.iter().zip(sampled) {
            let poses = poses.ok_or_else(|| {
                let name = ctx.object_name_str(objects[i]);
                invalid(&format!("rigid body '{name}' is not in the scene"))
            })?;
            per_body[i] = Some(poses);
        }
        Ok(())
    };
    fill(&static_idx, &[0.0])?;
    if !moving_idx.is_empty() {
        let frames: Vec<f32> = (0..last).map(|f| f as f32).collect();
        fill(&moving_idx, &frames)?;
    }

    let mut bodies: Vec<rigid::Body> = Vec::with_capacity(objects.len());
    for (i, &object) in objects.iter().enumerate() {
        let poses = per_body[i].as_deref().ok_or_else(|| {
            let name = ctx.object_name_str(object);
            invalid(&format!("rigid body '{name}' is not in the scene"))
        })?;
        let first = *poses.first().ok_or_else(|| {
            let name = ctx.object_name_str(object);
            invalid(&format!("rigid body '{name}' is not in the scene"))
        })?;
        let (scale, rotation, position) = first.to_scale_rotation_translation();
        let start = rigid::Pose { position, rotation };
        let mut body = rigid_body(&specs[i], start, scale, || {
            let (_, mesh) = ctx.resolve_mesh_object(specs[i].id)?;
            let geometry = evaluated_geometry_at(ctx, object, mesh, 0.0)?;
            Ok(model::unpack(&engine::mesh_ops::dom_to_writer_geo(&geometry)))
        })?;
        if moving[i] {
            body.keyframes.reserve(poses.len());
            for matrix in poses {
                let (_, rotation, position) = matrix.to_scale_rotation_translation();
                body.keyframes.push(rigid::Pose { position, rotation });
            }
        }
        bodies.push(body);
    }
    Ok(bodies)
}

/// XYZ angles of a rotation, of all that mean the same those closest to `last`.
fn nearest_euler(rotation: glam::Quat, last: Vec3) -> Vec3 {
    let (z, y, x) = rotation.to_euler(glam::EulerRot::ZYX);
    let pi = std::f32::consts::PI;
    [Vec3::new(x, y, z), Vec3::new(x + pi, pi - y, z + pi)]
        .map(|e| e - ((e - last) / (2. * pi)).round() * 2. * pi)
        .into_iter()
        .min_by(|a, b| a.distance(last).total_cmp(&b.distance(last)))
        .unwrap()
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
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let spheres = unsafe { slice(spheres.cast::<[f32; 4]>(), count)? };
        if c.frames == 0 || c.elastic > 1 {
            return Err(invalid("hair frames or elasticity"));
        }
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                hair_in_engine(ctx, id, &c, spheres, &[])
            });
        }
        edit_document(scene, &[id], |d, map| {
        let local_id = map.get(&id).copied().unwrap_or(id);
        let curves = d
            .film
            .objects
            .curves
            .get(&local_id)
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
            let transform = &s.meshes[local_id as usize].transform;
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
        d.film.objects.curves.get_mut(&local_id).unwrap().frames = frames;
        Ok(())
        })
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
    boundary(|| {
        let c = unsafe { *pointer(cfg.cast_mut())?.as_ref() };
        let cols = unsafe { slice(colliders, count)? };
        let group = if !pin_group.is_null() && unsafe { *pin_group } != 0 {
            Some(unsafe { text(pin_group)? })
        } else {
            None
        };
        bake_cloth(scene, id, c, Pins::Group(group), cols, None)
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
    boundary(|| {
        let mut c = unsafe { *pointer(cfg.cast_mut())?.as_ref() };
        let pin_slice = unsafe { slice(pins, pin_count)? };
        let col_specs = unsafe { slice(colliders, collider_count)? };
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
        bake_cloth(scene, id, c, Pins::Weights(pin_slice), &col_ids, None)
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
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let s = unsafe { pointer(solid.cast_mut())?.read() };
        let cols = unsafe { slice(colliders, count)? };
        let group = if !pin_group.is_null() && unsafe { *pin_group } != 0 {
            Some(unsafe { text(pin_group)? })
        } else {
            None
        };
        bake_cloth(scene, id, c, Pins::Group(group), cols, Some(s))
    })
}

fn mat4_to_row3x4(m: glam::Mat4) -> [f32; 12] {
    let c = m.to_cols_array_2d();
    [
        c[0][0], c[1][0], c[2][0], c[3][0],
        c[0][1], c[1][1], c[2][1], c[3][1],
        c[0][2], c[1][2], c[2][2], c[3][2],
    ]
}

fn append_uv_sphere(
    verts: &mut Vec<[f32; 3]>,
    tris: &mut Vec<[u32; 3]>,
    center: [f32; 3],
    radius: f32,
) {
    let rings = 10u32;
    let sectors = 16u32;
    let base = verts.len() as u32;
    let r = radius.max(1e-4);
    for i in 0..=rings {
        let phi = std::f32::consts::PI * (i as f32) / (rings as f32);
        let (sp, cp) = phi.sin_cos();
        for j in 0..sectors {
            let theta = std::f32::consts::TAU * (j as f32) / (sectors as f32);
            let (st, ct) = theta.sin_cos();
            verts.push([
                center[0] + r * sp * ct,
                center[1] + r * sp * st,
                center[2] + r * cp,
            ]);
        }
    }
    for i in 0..rings {
        for j in 0..sectors {
            let jn = (j + 1) % sectors;
            let a = base + i * sectors + j;
            let b = base + (i + 1) * sectors + j;
            let c = base + (i + 1) * sectors + jn;
            let d = base + i * sectors + jn;
            if i > 0 {
                tris.push([a, b, d]);
            }
            if i + 1 < rings {
                tris.push([d, b, c]);
            }
        }
    }
}

/// Solve hair/strand dynamics using `ba-links` (CPU, real animated mesh colliders,
/// no bounding-sphere collapse, works in both engine and writer scenes).
fn solve_hair_with_links(
    c: &BaHair,
    fields: &[BaForceField],
    rest: &[[f32; 3]],
    offsets: &[u32],
    spheres: &[[f32; 4]],
    mut at: impl FnMut(u32) -> Result<(glam::Mat4, Vec<[f32; 3]>, Vec<[u32; 3]>)>,
) -> Result<Vec<Vec<[f32; 3]>>> {
    if !c.fps.is_finite() || c.fps <= 0.0 {
        return Err(invalid("hair fps must be positive"));
    }
    if offsets.len() < 2 || rest.len() < 2 {
        return Err(invalid("hair needs at least one strand"));
    }
    let radius = (c.diameter * 0.5).max(1e-5);
    let area = std::f32::consts::PI * radius * radius;
    let density = if c.density > 0.0 { c.density } else { 1300.0 };
    let young = if c.young > 0.0 { c.young } else { 4.0e9 };
    let kg_m = (area * density).max(1e-9);
    let stretch_n = (young * area).clamp(1e-2, 1e8);
    let i_area = 0.25 * std::f32::consts::PI * radius.powi(4);
    let bend = (young * i_area).max(0.0);
    let friction = [c.friction.max(0.0), c.kinetic.max(0.0)];
    let damping = (c.viscosity.max(0.0) * 10.0 + c.cross_drag.max(0.0) * 0.5).min(50.0);

    let (m0, mut v0, mut t0) = at(0)?;
    let (scale0, _, _) = m0.to_scale_rotation_translation();
    if [scale0.x, scale0.y, scale0.z].iter().any(|x| (x - 1.0).abs() > 1e-4) {
        return Err(invalid("hair dynamics require unit world scale"));
    }
    let mut sphere_verts = Vec::new();
    let mut sphere_tris = Vec::new();
    for &sp in spheres {
        if sp[3] > 0.0 {
            append_uv_sphere(&mut sphere_verts, &mut sphere_tris, [sp[0], sp[1], sp[2]], sp[3]);
        }
    }
    let mesh_v_count = v0.len();
    let mesh_t_count = t0.len();
    let mut colliders = Vec::new();
    if mesh_t_count > 0 {
        colliders.push(ba_links::LinksCollider {
            first_vertex: 0,
            vertex_count: mesh_v_count as u32,
            first_triangle: 0,
            triangle_count: mesh_t_count as u32,
            group: 1,
            layer: 0,
            thickness: c.margin.max(0.0),
            friction: c.friction.max(0.0),
            depth: 0.0,
            face_groups: u32::MAX,
        });
    }
    if !sphere_tris.is_empty() {
        let fv = v0.len() as u32;
        let ft = t0.len() as u32;
        v0.extend_from_slice(&sphere_verts);
        t0.extend(sphere_tris.iter().map(|tri| tri.map(|i| i + fv)));
        colliders.push(ba_links::LinksCollider {
            first_vertex: fv,
            vertex_count: sphere_verts.len() as u32,
            first_triangle: ft,
            triangle_count: sphere_tris.len() as u32,
            group: 1,
            layer: 0,
            thickness: c.margin.max(0.0),
            friction: c.friction.max(0.0),
            depth: 0.0,
            face_groups: u32::MAX,
        });
    }

    let world_nodes: Vec<[f32; 3]> = rest
        .iter()
        .map(|&p| m0.transform_point3(Vec3::from(p)).to_array())
        .collect();
    let mut rods = Vec::with_capacity(offsets.len() - 1);
    let mut joints = Vec::with_capacity(offsets.len() - 1);
    for w in offsets.windows(2) {
        let first = w[0];
        let count = w[1] - w[0];
        if count < 2 {
            return Err(invalid("every hair strand needs at least 2 points"));
        }
        rods.push(ba_links::LinksRod {
            first,
            count,
            closed: 0,
            collide: if colliders.is_empty() { 0 } else { 1 },
            radius,
            half_width: 0.0,
            bridge: 0.0,
            kg_m,
            stretch_n,
            bend,
            bend_flat: bend,
            twist: 0.0,
            friction,
            damping,
            layer: 0,
        });
        let p0 = Vec3::from(rest[first as usize]);
        let p1 = Vec3::from(rest[first as usize + 1]);
        let dir = (p1 - p0).normalize_or_zero();
        joints.push(ba_links::LinksJoint {
            kind: if count >= 3 {
                ba_links::JOINT_WELD
            } else {
                ba_links::JOINT_POINT
            },
            a_kind: ba_links::LINK_WORLD,
            a: 0,
            b_kind: ba_links::LINK_NODE,
            b: first,
            a_at: p0.to_array(),
            b_at: [0.0; 3],
            a_axis: dir.to_array(),
            b_axis: [0.0; 3],
            limit: [0.0; 2],
            compliance: 0.0,
            damping: 0.0,
        });
    }

    let mut sim = ba_links::Links::new(&world_nodes, &rods, &[], &[], &joints, &colliders, &t0, &[])
        .map_err(|e| invalid(&e.to_string()))?;
    let mut frames = Vec::with_capacity(c.frames as usize);
    frames.push(rest.to_vec());
    let mut read_buf = vec![[0.0f32; 3]; rest.len()];
    let substeps = c.substeps.max(1);
    for frame in 1..c.frames {
        let (mf, mut vf, tf) = at(frame)?;
        if vf.len() != mesh_v_count || tf.len() != mesh_t_count {
            return Err(invalid("hair collider mesh topology changed during simulation"));
        }
        if !sphere_verts.is_empty() {
            vf.extend_from_slice(&sphere_verts);
        }
        let (gravity, wind, _) = combine_force_fields(fields, c.gravity, c.wind, frame);
        let step = ba_links::LinksStep {
            struct_size: size_of::<ba_links::LinksStep>() as u32,
            substeps,
            settle: 0,
            dt: 1.0 / c.fps,
            gravity,
            wind,
        };
        let target = [mat4_to_row3x4(mf)];
        sim.step(&step, &vf, &target)
            .map_err(|e| invalid(&e.to_string()))?;
        sim.read(Some(&mut read_buf), None, None)
            .map_err(|e| invalid(&e.to_string()))?;
        let inv = mf.inverse();
        let local: Vec<[f32; 3]> = read_buf
            .iter()
            .map(|&p| inv.transform_point3(Vec3::from(p)).to_array())
            .collect();
        frames.push(local);
    }
    Ok(frames)
}

fn hair_in_engine(
    ctx: &mut engine::EngineCtx<'_>,
    id: u32,
    c: &BaHair,
    spheres: &[[f32; 4]],
    col_meshes: &[u32],
) -> Result {
    let shim = engine::shim_err;
    let (object, curves_h, rest, offsets) = engine::curve_ops::read(ctx, id)?;
    let bodies = col_meshes
        .iter()
        .map(|&mid| Ok(ctx.object_name_str(ctx.resolve_mesh_object(mid)?.0)))
        .collect::<Result<Vec<_>>>()?;
    let mut worn = ctx.overlay.dressing();
    worn.cloths.retain(|b| b.object != object);
    let fields = ctx.overlay.ensure_doc().film.force_fields.clone();
    let cur_frame = ctx.engine.frame();
    let checkpoint = ctx.engine.checkpoint();
    let solved = solve_hair_with_links(c, &fields, &rest, &offsets, spheres, |frame| {
        let at = i32::try_from(frame).map_err(|_| invalid("too many hair frames"))?;
        ctx.engine.frame_set(at).map_err(shim)?;
        garment::dress(ctx.engine, &worn, frame)?;
        ctx.engine.flush_deferred_eval().map_err(shim)?;
        ctx.engine.flush_deferred().map_err(shim)?;
        let matrix = ctx.evaluated_world_matrix(object).unwrap_or_else(|_| ctx.world_matrix(object));
        let snapshot = ctx.engine.snapshot();
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for name in &bodies {
            let (mesh, m, pts) = garment::evaluated(ctx.engine, &snapshot, name)?
                .ok_or_else(|| invalid(&format!("collider '{name}' is not in the scene")))?;
            let base = u32::try_from(verts.len())
                .map_err(|_| invalid("collider vertex count overflow"))?;
            verts.extend(
                pts.into_iter()
                    .map(|p| m.transform_point3(Vec3::from(p)).to_array()),
            );
            tris.extend(garment::mesh_triangles(&snapshot, mesh).map(|t| t.map(|i| i + base)));
        }
        Ok((matrix, verts, tris))
    });
    ctx.engine.restore(&checkpoint).map_err(shim)?;
    let frames = Arc::new(solved?);
    let idx = (cur_frame.max(0) as usize).min(frames.len().saturating_sub(1));
    if idx > 0 {
        engine::curve_ops::write_points(ctx.engine, curves_h, &frames[idx], None)?;
    }
    let doc = ctx.overlay.ensure_doc();
    doc.film.cloths.retain(|b| b.object != object);
    doc.film.cloths.push(garment::Baked { object, frames });
    doc.edited = true;
    ctx.mark_edited();
    Ok(())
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
    boundary(|| {
        let mut c = unsafe { pointer(cfg.cast_mut())?.read() };
        let explicit_spheres = unsafe { slice(spheres.cast::<[f32; 4]>(), sphere_count)? };
        let col_meshes = unsafe { slice(collider_meshes, mesh_count)? };
        if c.frames == 0 || c.elastic > 1 {
            return Err(invalid("hair frames or elasticity"));
        }
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                hair_in_engine(ctx, id, &c, explicit_spheres, col_meshes)
            });
        }
        let mut refs = Vec::with_capacity(1 + col_meshes.len());
        refs.push(id);
        refs.extend_from_slice(col_meshes);
        edit_document(scene, &refs, |d, map| {
        let local_id = map.get(&id).copied().unwrap_or(id);
        let curves = d
            .film
            .objects
            .curves
            .get(&local_id)
            .ok_or_else(|| invalid("hair needs a curves object"))?;
        if !col_meshes.is_empty() || !ba_fluid_gpu::gpu_context::gpu_available() {
            let rest = curves.rest.clone();
            let offsets = curves.offsets.clone();
            let fields = d.film.force_fields.clone();
            let frames = solve_hair_with_links(&c, &fields, &rest, &offsets, explicit_spheres, |frame| {
                let s = d.film.geometry(&d.scene, frame)?;
                let transform = &s.meshes[local_id as usize].transform;
                let p = pose(transform);
                let matrix = glam::Mat4::from_scale_rotation_translation(
                    Vec3::from(transform.scale),
                    p.rotation,
                    Vec3::from(transform.location),
                );
                let mut verts = Vec::new();
                let mut tris = Vec::new();
                for &mid in col_meshes {
                    let local_mid = map.get(&mid).copied().unwrap_or(mid);
                    let (tri, _) = model::world_in(&s, local_mid)?;
                    let base = verts.len() as u32;
                    verts.extend_from_slice(&tri.positions);
                    tris.extend(tri.indices.iter().map(|t| t.map(|i| i + base)));
                }
                Ok((matrix, verts, tris))
            })?;
            d.film.objects.curves.get_mut(&local_id).unwrap().frames = frames;
            return Ok(());
        }
        let (gravity, wind, _) = combine_force_fields(&d.film.force_fields, c.gravity, c.wind, 0);
        c.gravity = gravity;
        c.wind = wind;
        let all_spheres = explicit_spheres.to_vec();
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
            let transform = &s.meshes[local_id as usize].transform;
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
        d.film.objects.curves.get_mut(&local_id).unwrap().frames = frames;
        Ok(())
        })
    })
}

/// Variable-length CSR XPBD-Cosserat hair & fur simulation configuration.
/// Pass `struct_size = sizeof(BaHairGroom)` (or `0` to accept the current layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaHairGroom {
    pub struct_size: u32,
    pub frames: u32,
    pub fps: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub wind_turbulence: f32,
    pub wind_frequency: f32,
    pub wind_speed: f32,
    pub bend_compliance: f32,
    pub twist_compliance: f32,
    pub root_stiffness: f32,
    pub stiffness_taper: f32,
    pub damping: f32,
    pub angular_damping: f32,
    pub air_density: f32,
    pub normal_drag: f32,
    pub tangent_drag: f32,
    pub density: f32,
    pub margin: f32,
    pub static_friction: f32,
    pub kinetic_friction: f32,
    pub cell_size: f32,
    pub repulsion: f32,
    pub target_density: f32,
    pub inter_friction: f32,
    pub clump: f32,
    pub cohesion: f32,
    /// Optional pre-settle steps before dynamics (or `max_steps` for `ba_scene_hair_settle`).
    pub settle_steps: u32,
    /// Convergence displacement tolerance in metres for settling.
    pub settle_tol: f32,
    /// `1` to treat collider triangle meshes as double-sided thin shells (cloth).
    pub double_sided: u32,
}

impl Default for BaHairGroom {
    fn default() -> Self {
        let d = hair::GroomSettings::default();
        Self {
            struct_size: size_of::<Self>() as u32,
            frames: 1,
            fps: d.fps,
            substeps: d.substeps,
            iterations: d.iterations,
            gravity: d.gravity,
            wind: d.wind,
            wind_turbulence: d.wind_turbulence,
            wind_frequency: d.wind_frequency,
            wind_speed: d.wind_speed,
            bend_compliance: d.bend_compliance,
            twist_compliance: d.twist_compliance,
            root_stiffness: d.root_stiffness,
            stiffness_taper: d.stiffness_taper,
            damping: d.damping,
            angular_damping: d.angular_damping,
            air_density: d.air_density,
            normal_drag: d.normal_drag,
            tangent_drag: d.tangent_drag,
            density: d.density,
            margin: d.margin,
            static_friction: d.static_friction,
            kinetic_friction: d.kinetic_friction,
            cell_size: d.interaction.cell_size,
            repulsion: d.interaction.repulsion,
            target_density: d.interaction.target_density,
            inter_friction: d.interaction.friction,
            clump: d.interaction.clump,
            cohesion: d.interaction.cohesion,
            settle_steps: 0,
            settle_tol: 1e-4,
            double_sided: 0,
        }
    }
}

impl BaHairGroom {
    fn to_settings(self) -> Result<hair::GroomSettings> {
        if self.struct_size != 0 && self.struct_size as usize != size_of::<Self>() {
            return Err(invalid("BaHairGroom struct_size mismatch"));
        }
        if self.double_sided > 1 {
            return Err(invalid("BaHairGroom double_sided must be 0 or 1"));
        }
        let s = hair::GroomSettings {
            fps: if self.fps == 0.0 { 24.0 } else { self.fps },
            substeps: self.substeps.max(1),
            iterations: self.iterations.max(1),
            gravity: self.gravity,
            wind: self.wind,
            wind_turbulence: self.wind_turbulence,
            wind_frequency: self.wind_frequency,
            wind_speed: self.wind_speed,
            bend_compliance: self.bend_compliance,
            twist_compliance: self.twist_compliance,
            root_stiffness: self.root_stiffness,
            stiffness_taper: self.stiffness_taper,
            damping: self.damping,
            angular_damping: self.angular_damping,
            air_density: self.air_density,
            normal_drag: self.normal_drag,
            tangent_drag: self.tangent_drag,
            density: if self.density == 0.0 { 1300.0 } else { self.density },
            margin: self.margin,
            static_friction: self.static_friction,
            kinetic_friction: self.kinetic_friction,
            interaction: hair::InteractionParams {
                cell_size: if self.cell_size == 0.0 { 0.015 } else { self.cell_size },
                grid_buckets: 0,
                repulsion: self.repulsion,
                target_density: self.target_density,
                friction: self.inter_friction,
                clump: self.clump,
                cohesion: self.cohesion,
            },
        };
        s.validate().map_err(|e| invalid(&e.to_string()))?;
        Ok(s)
    }

    fn to_settle_params(self) -> Result<hair::SettleParams> {
        let p = hair::SettleParams {
            max_steps: if self.settle_steps == 0 { 400 } else { self.settle_steps },
            substeps: self.substeps.max(1),
            iterations: self.iterations.max(1),
            dt: 1.0 / (if self.fps > 0.0 { self.fps } else { 30.0 }),
            damping: if self.damping > 0.0 {
                self.damping.clamp(6.0, 14.0)
            } else {
                10.0
            },
            tolerance: if self.settle_tol > 0.0 { self.settle_tol } else { 1e-4 },
            velocity_reset: false,
        };
        p.validate().map_err(|e| invalid(&e.to_string()))?;
        Ok(p)
    }
}

/// Output diagnostics from [`ba_scene_hair_settle`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaHairSettleStats {
    pub steps: u32,
    pub converged: u32,
    pub max_disp: f32,
    pub peak_strain: f32,
    pub max_penetration: f32,
    pub elapsed_ms: f32,
}

/// One multi-layer fur or hair child-strand layer for [`ba_scene_fur_children`].
/// `kind`: `0` = undercoat, `1` = guard, `2` = whisker (single-guide exact), `3` = hair.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaFurLayer {
    pub kind: u32,
    pub count: u32,
    pub segments: u32,
    pub max_guides: u32,
    pub length_scale: f32,
    pub length_jitter: f32,
    pub root_radius: f32,
    pub tip_radius: f32,
    pub taper_power: f32,
    pub clump: f32,
    pub clump_power: f32,
    pub curl_amplitude: f32,
    pub curl_frequency: f32,
    pub kink_amplitude: f32,
    pub kink_frequency: f32,
    pub frizz: f32,
    pub seed: u64,
}

impl BaFurLayer {
    fn to_layer(self) -> Result<hair::FurLayer> {
        let kind = match self.kind {
            0 => hair::FurLayerKind::Undercoat,
            1 => hair::FurLayerKind::Guard,
            2 => hair::FurLayerKind::Whisker,
            3 => hair::FurLayerKind::Hair,
            _ => return Err(invalid("BaFurLayer kind must be 0..=3")),
        };
        let l = hair::FurLayer {
            kind,
            count: self.count,
            segments: self.segments,
            length_scale: self.length_scale,
            length_jitter: self.length_jitter,
            root_radius: self.root_radius,
            tip_radius: self.tip_radius,
            taper_power: self.taper_power,
            clump: self.clump,
            clump_power: self.clump_power,
            curl_amplitude: self.curl_amplitude,
            curl_frequency: self.curl_frequency,
            kink_amplitude: self.kink_amplitude,
            kink_frequency: self.kink_frequency,
            frizz: self.frizz,
            max_guides: if self.max_guides == 0 { 3 } else { self.max_guides },
            seed: self.seed,
        };
        l.validate().map_err(|e| invalid(&e.to_string()))?;
        Ok(l)
    }
}

type PrimColliders = (Vec<hair::SphereCollider>, Vec<hair::CapsuleCollider>);
type TriMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

fn build_prim_colliders(spheres: &[[f32; 4]], capsules: &[[f32; 7]]) -> Result<PrimColliders> {
    let mut sp = Vec::with_capacity(spheres.len());
    for &s in spheres {
        let sc = hair::SphereCollider::stationary([s[0], s[1], s[2]], s[3]);
        sc.validate().map_err(|e| invalid(&e.to_string()))?;
        sp.push(sc);
    }
    let mut cp = Vec::with_capacity(capsules.len());
    for &c in capsules {
        let cc = hair::CapsuleCollider::stationary([c[0], c[1], c[2]], [c[3], c[4], c[5]], c[6]);
        cc.validate().map_err(|e| invalid(&e.to_string()))?;
        cp.push(cc);
    }
    Ok((sp, cp))
}

fn rigid_from_mat4(m: glam::Mat4) -> Result<hair::RigidFrame> {
    let (scale, rot, pos) = m.to_scale_rotation_translation();
    if [scale.x, scale.y, scale.z]
        .iter()
        .any(|x| !x.is_finite() || (x - 1.0).abs() > 1e-4)
    {
        return Err(invalid("hair groom dynamics require unit world scale"));
    }
    let rf = hair::RigidFrame {
        origin: pos.to_array(),
        rotation: rot.normalize().to_array(),
    };
    rf.validate().map_err(|e| invalid(&e.to_string()))?;
    Ok(rf)
}

fn sample_engine_mesh(
    ctx: &engine::EngineCtx<'_>,
    snapshot: &ba_scene_graph::Snapshot,
    name: &str,
) -> Result<TriMesh> {
    let (mesh, m, pts) = garment::evaluated(ctx.engine, snapshot, name)?
        .ok_or_else(|| invalid(&format!("mesh '{name}' is not in the scene")))?;
    let verts = pts
        .into_iter()
        .map(|p| m.transform_point3(Vec3::from(p)).to_array())
        .collect();
    let tris = garment::mesh_triangles(snapshot, mesh).collect();
    Ok((verts, tris))
}

fn sample_engine_colliders(
    ctx: &engine::EngineCtx<'_>,
    snapshot: &ba_scene_graph::Snapshot,
    names: &[String],
) -> Result<TriMesh> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for name in names {
        let (v, t) = sample_engine_mesh(ctx, snapshot, name)?;
        let base = u32::try_from(verts.len())
            .map_err(|_| invalid("collider vertex count overflow"))?;
        verts.extend(v);
        tris.extend(t.into_iter().map(|tri| tri.map(|i| i + base)));
    }
    Ok((verts, tris))
}

fn read_engine_radii(
    ctx: &engine::EngineCtx<'_>,
    curves_h: ba_core::dom::Handle,
    n: usize,
) -> Vec<f32> {
    ctx.engine
        .curves_attribute_get_floats(curves_h, "radius", 1)
        .ok()
        .filter(|r| r.len() == n && r.iter().all(|&v| v.is_finite() && v > 0.0))
        .unwrap_or_else(|| vec![35e-6; n])
}

struct GroomSample {
    matrix: glam::Mat4,
    skin: Option<TriMesh>,
    col_verts: Vec<[f32; 3]>,
    col_tris: Vec<[u32; 3]>,
}

enum AnyGroomSolver {
    Gpu(Box<hair::GroomSolver>),
    Cpu(Box<hair::CpuGroomSolver>),
}

impl AnyGroomSolver {
    fn new(
        groom: &hair::Groom,
        settings: hair::GroomSettings,
        rigid: hair::RigidFrame,
        skin: Option<&hair::SkinMesh>,
    ) -> Result<Self> {
        if ba_fluid_gpu::gpu_context::gpu_available()
            && let Ok(gpu) = ba_fluid_gpu::gpu_context::GpuContext::acquire()
        {
            let s = hair::GroomSolver::new(&gpu.device, &gpu.queue, groom, settings, rigid, skin)
                .map_err(engine)?;
            return Ok(Self::Gpu(Box::new(s)));
        }
        let s = hair::CpuGroomSolver::new(groom, settings, rigid, skin).map_err(engine)?;
        Ok(Self::Cpu(Box::new(s)))
    }

    fn step(&mut self, input: &hair::StepInput<'_>) -> Result<hair::GroomFrame> {
        match self {
            Self::Gpu(s) => s.step(input).map_err(engine),
            Self::Cpu(s) => s.step(input).map_err(engine),
        }
    }

    fn settle(
        &mut self,
        input: &hair::StepInput<'_>,
        params: hair::SettleParams,
    ) -> Result<hair::SettleReport> {
        match self {
            Self::Gpu(s) => s.settle(input, params).map_err(engine),
            Self::Cpu(s) => s.settle(input, params).map_err(engine),
        }
    }
}

type GroomRun = (Vec<Vec<[f32; 3]>>, BaHairSettleStats);

#[allow(clippy::too_many_arguments)]
fn run_groom_sequence(
    cfg: &BaHairGroom,
    rest: &[[f32; 3]],
    radii: &[f32],
    offsets: &[u32],
    spheres: &[[f32; 4]],
    capsules: &[[f32; 7]],
    settle_only: bool,
    mut sample_at: impl FnMut(u32) -> Result<GroomSample>,
) -> Result<GroomRun> {
    let settings = cfg.to_settings()?;
    let (sp, cp) = build_prim_colliders(spheres, capsules)?;
    let double_sided = cfg.double_sided != 0;

    let s0 = sample_at(0)?;
    let rigid0 = rigid_from_mat4(s0.matrix)?;
    let has_skin = s0.skin.is_some();
    let groom_pts: Vec<[f32; 3]> = if has_skin {
        rest.iter()
            .map(|&p| s0.matrix.transform_point3(Vec3::from(p)).to_array())
            .collect()
    } else {
        rest.to_vec()
    };
    let mut groom = hair::Groom::new(offsets.to_vec(), groom_pts, radii.to_vec())
        .map_err(|e| invalid(&e.to_string()))?;
    let mut skin = match s0.skin {
        Some((v, t)) => {
            let sm = hair::SkinMesh::new(v, t).map_err(|e| invalid(&e.to_string()))?;
            groom.bind_to_mesh(&sm).map_err(|e| invalid(&e.to_string()))?;
            Some(sm)
        }
        None => None,
    };
    let mesh_col = if s0.col_tris.is_empty() {
        None
    } else {
        Some(
            hair::MeshCollider::new(s0.col_verts, s0.col_tris, double_sided)
                .map_err(|e| invalid(&e.to_string()))?,
        )
    };
    let mut colliders = hair::Colliders {
        spheres: sp,
        capsules: cp,
        mesh: mesh_col,
    };

    let mut solver = AnyGroomSolver::new(&groom, settings, rigid0, skin.as_ref())?;
    let mut stats = BaHairSettleStats::default();
    let inv0 = s0.matrix.inverse();
    let mut first_local = rest.to_vec();

    if settle_only || cfg.settle_steps > 0 {
        let sp_cfg = cfg.to_settle_params()?;
        let input = hair::StepInput {
            rigid: rigid0,
            skin: skin.as_ref(),
            colliders: &colliders,
            force_fields: &[],
            wind: None,
        };
        let rep = solver.settle(&input, sp_cfg)?;
        stats = BaHairSettleStats {
            steps: rep.steps,
            converged: u32::from(rep.converged),
            max_disp: rep.max_disp,
            peak_strain: rep.peak_strain,
            max_penetration: rep.max_penetration,
            elapsed_ms: rep.elapsed_ms as f32,
        };
        first_local = rep
            .points
            .iter()
            .map(|&p| inv0.transform_point3(Vec3::from(p)).to_array())
            .collect();
        if settle_only {
            return Ok((vec![first_local], stats));
        }
    }

    let mut frames = Vec::with_capacity(cfg.frames as usize);
    frames.push(first_local);
    for frame in 1..cfg.frames {
        let sf = sample_at(frame)?;
        let rigid = rigid_from_mat4(sf.matrix)?;
        if let (Some(sm), Some((v, _))) = (skin.as_mut(), sf.skin) {
            sm.advance_positions(&v).map_err(|e| invalid(&e.to_string()))?;
        }
        if let Some(mc) = colliders.mesh.as_mut() {
            if sf.col_verts.len() != mc.positions.len() || sf.col_tris.len() != mc.triangles.len()
            {
                return Err(invalid(
                    "hair collider mesh topology changed during simulation",
                ));
            }
            mc.advance_positions(&sf.col_verts)
                .map_err(|e| invalid(&e.to_string()))?;
        }
        let input = hair::StepInput {
            rigid,
            skin: skin.as_ref(),
            colliders: &colliders,
            force_fields: &[],
            wind: None,
        };
        let out = solver.step(&input)?;
        let inv = sf.matrix.inverse();
        let local = out
            .points
            .iter()
            .map(|&p| inv.transform_point3(Vec3::from(p)).to_array())
            .collect();
        frames.push(local);
    }
    Ok((frames, stats))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_hair_groom(
    scene: u64,
    id: u32,
    cfg: &BaHairGroom,
    skin_mesh_id: u32,
    spheres: &[[f32; 4]],
    capsules: &[[f32; 7]],
    col_meshes: &[u32],
    settle_only: bool,
) -> Result<BaHairSettleStats> {
    if !settle_only && cfg.frames == 0 {
        return Err(invalid("hair groom frames must be >= 1"));
    }
    let skin_opt = (skin_mesh_id != u32::MAX).then_some(skin_mesh_id);

    if engine::is_engine_scene(scene) {
        return engine::with_engine(scene, |ctx| {
            let shim = engine::shim_err;
            let (object, curves_h, rest, offsets) = engine::curve_ops::read(ctx, id)?;
            let radii = read_engine_radii(ctx, curves_h, rest.len());
            let skin_name = skin_opt
                .map(|sid| Ok(ctx.object_name_str(ctx.resolve_mesh_object(sid)?.0)))
                .transpose()?;
            let col_names = col_meshes
                .iter()
                .map(|&mid| Ok(ctx.object_name_str(ctx.resolve_mesh_object(mid)?.0)))
                .collect::<Result<Vec<_>>>()?;
            let mut worn = ctx.overlay.dressing();
            worn.cloths.retain(|b| b.object != object);
            let cur_frame = ctx.engine.frame();
            let checkpoint = ctx.engine.checkpoint();
            let solved = run_groom_sequence(
                cfg,
                &rest,
                &radii,
                &offsets,
                spheres,
                capsules,
                settle_only,
                |frame| {
                    if !settle_only {
                        let at = i32::try_from(frame)
                            .map_err(|_| invalid("too many hair frames"))?;
                        ctx.engine.frame_set(at).map_err(shim)?;
                        garment::dress(ctx.engine, &worn, frame)?;
                    }
                    ctx.engine.flush_deferred_eval().map_err(shim)?;
                    ctx.engine.flush_deferred().map_err(shim)?;
                    let matrix = ctx
                        .evaluated_world_matrix(object)
                        .unwrap_or_else(|_| ctx.world_matrix(object));
                    let snapshot = ctx.engine.snapshot();
                    let skin = skin_name
                        .as_deref()
                        .map(|n| sample_engine_mesh(ctx, &snapshot, n))
                        .transpose()?;
                    let (col_verts, col_tris) =
                        sample_engine_colliders(ctx, &snapshot, &col_names)?;
                    Ok(GroomSample {
                        matrix,
                        skin,
                        col_verts,
                        col_tris,
                    })
                },
            );
            ctx.engine.restore(&checkpoint).map_err(shim)?;
            let (frames, stats) = solved?;
            if settle_only {
                engine::curve_ops::write_points(ctx.engine, curves_h, &frames[0], None)?;
            } else {
                let frames = Arc::new(frames);
                let idx = (cur_frame.max(0) as usize).min(frames.len().saturating_sub(1));
                engine::curve_ops::write_points(ctx.engine, curves_h, &frames[idx], None)?;
                let doc = ctx.overlay.ensure_doc();
                doc.film.cloths.retain(|b| b.object != object);
                doc.film.cloths.push(garment::Baked { object, frames });
                doc.edited = true;
            }
            ctx.mark_edited();
            Ok(stats)
        });
    }

    let mut refs = Vec::with_capacity(2 + col_meshes.len());
    refs.push(id);
    if let Some(sid) = skin_opt {
        refs.push(sid);
    }
    refs.extend_from_slice(col_meshes);
    let mut out_stats = BaHairSettleStats::default();
    edit_document(scene, &refs, |d, map| {
        let local_id = map.get(&id).copied().unwrap_or(id);
        let curves = d
            .film
            .objects
            .curves
            .get(&local_id)
            .ok_or_else(|| invalid("hair groom needs a curves object"))?;
        let rest = curves.rest.clone();
        let radii = curves.radii.clone();
        let offsets = curves.offsets.clone();
        let (frames, stats) = run_groom_sequence(
            cfg,
            &rest,
            &radii,
            &offsets,
            spheres,
            capsules,
            settle_only,
            |frame| {
                let f = if settle_only { d.film.frame } else { frame };
                let s = d.film.geometry(&d.scene, f)?;
                let transform = &s.meshes[local_id as usize].transform;
                let p = pose(transform);
                let matrix = glam::Mat4::from_scale_rotation_translation(
                    Vec3::from(transform.scale),
                    p.rotation,
                    Vec3::from(transform.location),
                );
                let skin = skin_opt
                    .map(|sid| {
                        let lsid = map.get(&sid).copied().unwrap_or(sid);
                        let (tri, _) = model::world_in(&s, lsid)?;
                        Ok((tri.positions, tri.indices))
                    })
                    .transpose()?;
                let mut col_verts = Vec::new();
                let mut col_tris = Vec::new();
                for &mid in col_meshes {
                    let lmid = map.get(&mid).copied().unwrap_or(mid);
                    let (tri, _) = model::world_in(&s, lmid)?;
                    let base = u32::try_from(col_verts.len())
                        .map_err(|_| invalid("collider vertex count overflow"))?;
                    col_verts.extend_from_slice(&tri.positions);
                    col_tris.extend(tri.indices.iter().map(|t| t.map(|i| i + base)));
                }
                Ok(GroomSample {
                    matrix,
                    skin,
                    col_verts,
                    col_tris,
                })
            },
        )?;
        let entry = d.film.objects.curves.get_mut(&local_id).unwrap();
        if settle_only {
            entry.rest = frames[0].clone();
            entry.frames.clear();
        } else {
            entry.frames = frames;
        }
        out_stats = stats;
        Ok(())
    })?;
    Ok(out_stats)
}

/// Simulate variable-length CSR hair & fur dynamics with optional deforming-mesh
/// root binding (`skin_mesh_id = UINT32_MAX` for rigid attachment), unlimited
/// spheres (`XYZR`), capsules (`AX AY AZ BX BY BZ R`), and deforming triangle-mesh colliders.
///
/// # Safety
/// `cfg`, `spheres`, `capsules`, and `collider_meshes` must be readable for their counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_hair_groom(
    scene: u64,
    id: u32,
    cfg: *const BaHairGroom,
    skin_mesh_id: u32,
    spheres: *const f32,
    sphere_count: usize,
    capsules: *const f32,
    capsule_count: usize,
    collider_meshes: *const u32,
    mesh_count: usize,
) -> BaStatus {
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let sp = unsafe { slice(spheres.cast::<[f32; 4]>(), sphere_count)? };
        let cp = unsafe { slice(capsules.cast::<[f32; 7]>(), capsule_count)? };
        let cm = unsafe { slice(collider_meshes, mesh_count)? };
        dispatch_hair_groom(scene, id, &c, skin_mesh_id, sp, cp, cm, false)?;
        Ok(())
    })
}

/// One-shot quasi-static equilibrium settle for a hair or fur curves object.
/// Updates the curves' points in place and writes diagnostics to `out_stats` (if non-null).
///
/// # Safety
/// `cfg`, `spheres`, `capsules`, `collider_meshes` must be readable; `out_stats` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_hair_settle(
    scene: u64,
    id: u32,
    cfg: *const BaHairGroom,
    skin_mesh_id: u32,
    spheres: *const f32,
    sphere_count: usize,
    capsules: *const f32,
    capsule_count: usize,
    collider_meshes: *const u32,
    mesh_count: usize,
    out_stats: *mut BaHairSettleStats,
) -> BaStatus {
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let sp = unsafe { slice(spheres.cast::<[f32; 4]>(), sphere_count)? };
        let cp = unsafe { slice(capsules.cast::<[f32; 7]>(), capsule_count)? };
        let cm = unsafe { slice(collider_meshes, mesh_count)? };
        let stats = dispatch_hair_groom(scene, id, &c, skin_mesh_id, sp, cp, cm, true)?;
        if !out_stats.is_null() {
            unsafe { pointer(out_stats)?.write(stats) };
        }
        Ok(())
    })
}

/// Generate a dense multi-layer fur/hair child `Curves` object from simulated
/// guide curves and a scalp/body mesh, propagating tapered radii, `surface_uv_coordinate`,
/// `fur_layer`, and `fur_random` attributes for Cycles `Principled Hair BSDF`.
///
/// # Safety
/// `name`, `layers`, `density_weights`, `part_ids` must be readable for their counts; `out_id` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_fur_children(
    scene: u64,
    guides_id: u32,
    skin_mesh_id: u32,
    material_id: u32,
    name: *const c_char,
    layers: *const BaFurLayer,
    layer_count: usize,
    density_weights: *const f32,
    density_count: usize,
    part_ids: *const u32,
    part_count: usize,
    out_id: *mut u32,
) -> BaStatus {
    boundary(|| {
        let out_ptr = pointer(out_id)?;
        let obj_name = unsafe { text(name)? };
        let raw_layers = unsafe { slice(layers, layer_count)? };
        let density = unsafe { slice(density_weights, density_count)? };
        let parts = unsafe { slice(part_ids, part_count)? };
        let fur_layers = raw_layers
            .iter()
            .map(|l| l.to_layer())
            .collect::<Result<Vec<_>>>()?;
        let maps = hair::SurfaceMaps {
            density: density.to_vec(),
            part_ids: parts.to_vec(),
            ..Default::default()
        };

        let eval = |groom: &hair::Groom, skin: &hair::SkinMesh| -> Result<hair::ChildCurves> {
            if ba_fluid_gpu::gpu_context::gpu_available()
                && let Ok(gpu) = ba_fluid_gpu::gpu_context::GpuContext::acquire()
            {
                return hair::interpolate_children_gpu(
                    &gpu.device,
                    &gpu.queue,
                    groom,
                    &groom.points,
                    skin,
                    &maps,
                    &fur_layers,
                )
                .map_err(|e| invalid(&e.to_string()));
            }
            hair::interpolate_children_cpu(groom, &groom.points, skin, &maps, &fur_layers)
                .map_err(|e| invalid(&e.to_string()))
        };

        if engine::is_engine_scene(scene) {
            let new_id = engine::with_engine(scene, |ctx| {
                let (g_obj, curves_h, rest, offsets) = engine::curve_ops::read(ctx, guides_id)?;
                let radii = read_engine_radii(ctx, curves_h, rest.len());
                let g_mat = ctx
                    .evaluated_world_matrix(g_obj)
                    .unwrap_or_else(|_| ctx.world_matrix(g_obj));
                let world_pts: Vec<[f32; 3]> = rest
                    .iter()
                    .map(|&p| g_mat.transform_point3(Vec3::from(p)).to_array())
                    .collect();
                let skin_name = ctx.object_name_str(ctx.resolve_mesh_object(skin_mesh_id)?.0);
                let snapshot = ctx.engine.snapshot();
                let (sv, st) = sample_engine_mesh(ctx, &snapshot, &skin_name)?;
                let skin = hair::SkinMesh::new(sv, st).map_err(|e| invalid(&e.to_string()))?;
                let groom = hair::Groom::new(offsets, world_pts, radii)
                    .map_err(|e| invalid(&e.to_string()))?;
                let child = eval(&groom, &skin)?;
                let geom = crate::objects::StrandGeometry::new(
                    &child.points,
                    &child.radii,
                    &child.offsets,
                    Some(&child.surface_uv),
                )?;
                let cid = engine::curve_ops::add(ctx, &obj_name, material_id, &geom)?;
                let layer_f: Vec<f32> = child.layer_ids.iter().map(|&v| v as f32).collect();
                engine::curve_ops::set_attribute(ctx, cid, "fur_layer", true, 1, &layer_f)?;
                engine::curve_ops::set_attribute(ctx, cid, "fur_random", true, 1, &child.random)?;
                Ok(cid)
            })?;
            unsafe { out_ptr.write(new_id) };
            return Ok(());
        }

        let child = {
            let mut result = None;
            edit_document(scene, &[guides_id, skin_mesh_id], |d, map| {
                let lg = map.get(&guides_id).copied().unwrap_or(guides_id);
                let ls = map.get(&skin_mesh_id).copied().unwrap_or(skin_mesh_id);
                let frame = d.film.frame;
                let s = d.film.geometry(&d.scene, frame)?;
                let curves = d
                    .film
                    .objects
                    .curves
                    .get(&lg)
                    .ok_or_else(|| invalid("fur_children needs a guide curves object"))?;
                let gt = &s.meshes[lg as usize].transform;
                let gp = pose(gt);
                let gm = glam::Mat4::from_scale_rotation_translation(
                    Vec3::from(gt.scale),
                    gp.rotation,
                    Vec3::from(gt.location),
                );
                let src = curves
                    .frames
                    .get((d.film.frame as usize).min(curves.frames.len().saturating_sub(1)))
                    .unwrap_or(&curves.rest);
                let world_pts: Vec<[f32; 3]> = src
                    .iter()
                    .map(|&p| gm.transform_point3(Vec3::from(p)).to_array())
                    .collect();
                let (tri, _) = model::world_in(&s, ls)?;
                let skin = hair::SkinMesh::new(tri.positions, tri.indices)
                    .map_err(|e| invalid(&e.to_string()))?;
                let groom =
                    hair::Groom::new(curves.offsets.clone(), world_pts, curves.radii.clone())
                        .map_err(|e| invalid(&e.to_string()))?;
                result = Some(eval(&groom, &skin)?);
                Ok(())
            })?;
            result.unwrap()
        };
        let mut new_id = 0u32;
        let status = unsafe {
            crate::ba_scene_curves_uv(
                scene,
                name,
                material_id,
                child.points.as_ptr().cast::<f32>(),
                child.radii.as_ptr(),
                child.points.len(),
                child.offsets.as_ptr(),
                child.strand_count(),
                child.surface_uv.as_ptr().cast::<f32>(),
                &mut new_id,
            )
        };
        if status != BaStatus::Ok {
            return Err(invalid("failed to create fur child curves object"));
        }
        unsafe { out_ptr.write(new_id) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_bodies_keyframed_and_constrained_zero_bsg1_and_zero_actor_eval() {
        let mut eng = ba_core::dom::NativeEngine::init_default(false).unwrap();
        let tri = ba_core::dom::mesh::MeshGeometry {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            uvs: vec![],
            material_indices: vec![0],
            sharp_face: vec![true],
            sharp_edge: vec![false, false, false],
        };
        let ((), _) = crate::engine::with_engine_scene(&mut eng, |scene| {
            crate::engine::with_engine(scene, |ctx| {
                let id = ctx.make_mesh_object("Pusher", &tri, false)?;
                let fol_id = ctx.make_mesh_object("Follower", &tri, false)?;
                let obj = ctx.resolve_object(id)?;
                let fol = ctx.resolve_object(fol_id)?;
                ctx.engine
                    .keyframes_insert_batch(
                        obj,
                        &[(
                            "location".to_owned(),
                            vec![(0.0, vec![0.0, 0.0, 0.0]), (119.0, vec![8.0, 0.0, 0.0])],
                        )],
                    )
                    .map_err(engine::shim_err)?;
                let con = ctx
                    .engine
                    .create_constraint(fol, "COPY_LOCATION", "Follow")
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .set_ptr(con, "target", Some(obj))
                    .map_err(engine::shim_err)?;
                ctx.engine.frame_set(2).map_err(engine::shim_err)?;
                let sentinel = ctx
                    .engine
                    .create_object("ActorSentinel", None)
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .idprop_set_bytes(
                        sentinel,
                        ba_core::dom::frame_data::BINDING_KEY,
                        b"invalid-actor-binding",
                    )
                    .map_err(engine::shim_err)?;
                let cfg = BaRigid {
                    frames: 120,
                    fps: 24.0,
                    gravity: [0.0, 0.0, -9.81],
                    substeps: 1,
                    iterations: 1,
                    budget_bytes: 0,
                };
                let mk = |body_id: u32| BaBody {
                    scene,
                    id: body_id,
                    shape: 0,
                    half: [0.5, 0.5, 0.5],
                    mass: 0.0,
                    velocity: [0.0; 3],
                    angular_velocity: [0.0; 3],
                    friction: 0.5,
                    restitution: 0.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                };
                let lower_before = ba_core::dom::eval::bsg_lower_calls();
                let bodies = sample_bodies(
                    ctx,
                    &cfg,
                    &[mk(id), mk(fol_id)],
                    &[obj, fol],
                    &[true, true],
                )
                .expect(
                    "keyframed and constrained rigid bodies must not evaluate unrelated actors",
                );
                assert_eq!(ba_core::dom::eval::bsg_lower_calls(), lower_before);
                assert_eq!(ctx.engine.frame(), 2);
                assert_eq!(bodies.len(), 2);
                assert_eq!(bodies[0].keyframes.len(), 120);
                assert_eq!(bodies[1].keyframes.len(), 120);
                assert!((bodies[0].keyframes[0].position.x - 0.0).abs() < 1e-4);
                assert!((bodies[0].keyframes[119].position.x - 8.0).abs() < 1e-4);
                assert!((bodies[1].keyframes[119].position.x - 8.0).abs() < 1e-4);
                Ok(())
            })
            .unwrap();
        });
    }
}
