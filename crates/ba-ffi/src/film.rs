//! Frame-local authoring over the writer scene. The edit graph stays intact
//! when a caller seeks backwards, changes a pose or saves a snapshot.
use super::*;
use ba_blend::writer::Shader;
use ba_imaging::{ContactSheetTile, compose_contact_sheet};
use ba_scene_graph::{Entity, Light, NULL};
use glam::{Mat4, Vec3};
use manifold_rust::{linalg::Vec3 as Size, manifold::Manifold};
use std::{borrow::Cow, collections::BTreeMap, path::Path};

type Keys = BTreeMap<u32, [f32; 3]>;

#[derive(Clone, Default)]
pub(super) struct Timeline {
    pub frame: u32,
    pub smooth: HashMap<u32, f32>,
    pub hidden: std::collections::HashSet<u32>,
    pub objects: objects::Objects,
    pub parents: HashMap<u32, u32>,
    pub(super) locations: HashMap<u32, Keys>,
    pub(super) rotations: HashMap<u32, Keys>,
    pub(super) shots: BTreeMap<u32, (String, Transform, BaCamera)>,
    pub(super) beats: BTreeMap<u32, String>,
    pub(super) lights: Vec<(Transform, BaLight)>,
    pub hdri: Option<ba_scene_graph::MaterialGraph>,
    pub atmosphere: Option<[f32; 4]>,
    pub smoke: Vec<Arc<Mutex<smoke::Smoke>>>,
    pub assets: Vec<asset::Asset>,
    pub liquids: Vec<Arc<Mutex<liquid::Source>>>,
}

pub(super) struct Sample<'a> {
    pub scene: Cow<'a, Scene>,
    pub(super) normals: Vec<(usize, Vec<[f32; 3]>)>,
    pub rain: Vec<(usize, &'static str, Vec<f32>)>,
    pub velocity: HashMap<usize, (f32, Vec<[f32; 3]>)>,
}

fn value(keys: &Keys, frame: u32) -> [f32; 3] {
    match (keys.range(..=frame).next_back(), keys.range(frame..).next()) {
        (Some((&a, &lo)), Some((&b, &hi))) if a != b => Vec3::from(lo)
            .lerp(hi.into(), (frame - a) as f32 / (b - a) as f32)
            .into(),
        (Some((_, &p)), _) | (_, Some((_, &p))) => p,
        _ => unreachable!("only populated tracks are stored"),
    }
}

impl Timeline {
    pub fn camera_at(&self, frame: u32, time: f64) -> Option<Transform> {
        let (&start, (_, pose, _)) = self.shots.range(..=frame).next_back()?;
        if let Some((&end, (_, next, c))) = self
            .shots
            .range((std::ops::Bound::Excluded(start), std::ops::Bound::Unbounded))
            .next()
            && c.continuous == 1
        {
            return Some(motion::interpolate(
                pose,
                next,
                ((time - start as f64) / (end - start) as f64).clamp(0., 1.) as f32,
            ));
        }
        Some(pose.clone())
    }
    pub fn has_tracks(&self, id: u32) -> bool {
        self.parents.contains_key(&id)
            || self.locations.contains_key(&id)
            || self.rotations.contains_key(&id)
    }
    pub fn geometry<'a>(&mut self, base: &'a Scene, frame: u32) -> Result<Cow<'a, Scene>> {
        let mut scene = Cow::Borrowed(base);
        for asset in &mut self.assets {
            asset.sample(scene.to_mut(), frame).map_err(engine)?;
        }
        if let Some((_, (_, _, camera))) = self.shots.range(..=frame).next_back() {
            scene.to_mut().camera = self.camera_at(frame, frame as f64).unwrap();
            scene.to_mut().lens = camera.lens_mm;
        }
        for (id, keys) in &self.locations {
            scene.to_mut().meshes[*id as usize].transform.location = value(keys, frame);
        }
        for (id, keys) in &self.rotations {
            scene.to_mut().meshes[*id as usize].transform.rotation = value(keys, frame);
        }
        if !self.objects.shapes.is_empty()
            || !self.objects.cloth.is_empty()
            || !self.objects.rigid.is_empty()
            || self.objects.curves.values().any(|c| !c.frames.is_empty())
        {
            self.objects.sample(scene.to_mut(), frame)?;
        }
        // Resolve each chain once, without recursing on caller-controlled depth.
        let mut world = HashMap::new();
        for &child in self.parents.keys() {
            let mut path = Vec::new();
            let mut node = child;
            while !world.contains_key(&node) {
                path.push(node);
                let Some(&parent) = self.parents.get(&node) else {
                    break;
                };
                node = parent;
            }
            let mut matrix = world.get(&node).copied().unwrap_or(Mat4::IDENTITY);
            for id in path.into_iter().rev() {
                let pose = &mut scene.to_mut().meshes[id as usize].transform;
                matrix *= scene::mat4_from_transform(pose).map_err(engine)?;
                world.insert(id, matrix);
                if self.parents.contains_key(&id) {
                    *pose = scene::transform_from_mat4(matrix).map_err(engine)?;
                }
            }
        }
        Ok(scene)
    }

    pub(super) fn sample<'a>(&mut self, base: &'a Scene, frame: u32) -> Result<Sample<'a>> {
        let scene = self.geometry(base, frame)?;
        let mut sample = Sample {
            scene,
            normals: vec![],
            rain: vec![],
            velocity: HashMap::new(),
        };
        for (i, source) in self.liquids.iter().enumerate() {
            let mut guard = source.lock().map_err(|_| engine("fluid source poisoned"))?;
            guard.append(frame, i, &mut sample).map_err(engine)?;
        }
        Ok(sample)
    }
}

impl Document {
    pub(super) fn export(
        &mut self,
        frame: u32,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.export_with(frame, width, height, samples, None, None)
    }
    pub(super) fn export_with(
        &mut self,
        frame: u32,
        width: u32,
        height: u32,
        samples: u32,
        shutter: Option<[f32; 2]>,
        diagnostic: Option<&str>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.export_configured(frame, [width, height, samples], shutter, |graph| {
            if let Some(pass) = diagnostic {
                passes::override_materials(graph, pass)?;
            }
            Ok(())
        })
    }
    pub(super) fn export_configured(
        &mut self,
        frame: u32,
        dims: [u32; 3],
        shutter: Option<[f32; 2]>,
        configure: impl FnOnce(&mut ba_scene_graph::Scene) -> anyhow::Result<()>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let snapshot = self.export_snapshot_configured(frame, dims, shutter, configure)?;
        scene::encode_snapshot(&snapshot).map_err(engine)
    }
    pub(super) fn export_snapshot_configured(
        &mut self,
        frame: u32,
        [width, height, samples]: [u32; 3],
        shutter: Option<[f32; 2]>,
        configure: impl FnOnce(&mut ba_scene_graph::Scene) -> anyhow::Result<()>,
    ) -> Result<ba_scene_graph::Snapshot> {
        let interval = match (shutter, self.film.shots.range(..=frame).next_back()) {
            (Some(v), _) => v,
            (_, Some((_, (_, _, c)))) => {
                motion::interval(c.shutter, c.shutter_open, c.shutter_close)?
            }
            _ => [0.; 2],
        };
        let exposure = motion::Exposure::sample(&mut self.film, &self.scene, frame, interval)?;
        let mut sample = self.film.sample(&self.scene, frame)?;
        let rain = std::mem::take(&mut sample.rain);
        let normals = std::mem::take(&mut sample.normals);
        scene::export_snapshot(
            &sample.scene,
            &self.textures,
            width,
            height,
            samples,
            |graph| {
                if let Some(sky) = &self.film.hdri {
                    graph.world.shader = graph.resources.material(sky)?;
                }
                if let Some(params) = self.film.atmosphere {
                    scene::atmosphere(graph, params)?;
                }
                if let Some((_, (_, _, shot))) = self.film.shots.range(..=frame).next_back() {
                    let camera = graph.cameras.get_mut(&graph.render.camera).unwrap();
                    camera.focus_m = shot.focus_m;
                    camera.fstop = shot.fstop;
                    shot.clip(camera);
                }
                for (i, (pose, lamp)) in self.film.lights.iter().enumerate() {
                    let id = scene::id(2, i);
                    let mut entity = Entity::new(id);
                    entity.name = graph.resources.string(&format!("Light.{i}"))?;
                    entity.transform = scene::affine_from_transform(pose, "light")?;
                    graph.entities.insert(id, entity);
                    let area = if lamp.kind == 4 { lamp.size } else { 0. };
                    graph.lights.insert(
                        id,
                        Light {
                            entity: id,
                            kind: lamp.kind,
                            flags: 0,
                            rgb: lamp.rgb,
                            energy: lamp.energy,
                            size_x: area,
                            size_y: area,
                            radius: if matches!(lamp.kind, 1 | 3) {
                                lamp.size
                            } else {
                                0.
                            },
                            spot_angle: lamp.angle,
                            blend: lamp.blend,
                            sun_angle: if lamp.kind == 2 { lamp.size } else { 0. },
                            shader: NULL,
                            options: NULL,
                        },
                    );
                }
                for (&id, &angle) in &self.film.smooth {
                    if let Some(mesh) = graph.meshes.get_mut(&scene::id(4, id as usize)) {
                        ba_core::blend_bridge::smooth_by_angle(mesh, angle)?;
                    }
                }
                for &id in &self.film.hidden {
                    graph.entities.remove(&scene::id(3, id as usize));
                    graph.meshes.remove(&scene::id(4, id as usize));
                }
                for (i, source) in self.film.smoke.iter().enumerate() {
                    let mut guard = source
                        .lock()
                        .map_err(|_| anyhow::anyhow!("smoke source poisoned"))?;
                    guard.append(graph, i, frame)?;
                }
                graph.frame = i32::try_from(frame)?;
                self.film.objects.export(graph)?;
                if let Some(exposure) = exposure {
                    exposure.export(graph, &sample, &self.film.objects)?;
                }
                for (i, label, weights) in rain {
                    liquid::rain_attribute(graph, i, label, weights)?;
                }
                for (index, values) in normals {
                    let mesh = graph.meshes.get_mut(&scene::id(4, index)).unwrap();
                    mesh.normals = values;
                    mesh.tri_flags.fill(1);
                }
                configure(graph)
            },
        )
        .map_err(engine)
    }
}

pub(super) fn edit(scene: u64, f: impl FnOnce(&mut Document) -> Result) -> BaStatus {
    boundary(|| {
        with(&SCENES, scene, |doc| {
            f(doc)?;
            doc.edited = true;
            Ok(())
        })
    })
}

pub(super) fn triangles(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Result<Geometry> {
    let end = i32::try_from(indices.len()).map_err(|_| invalid("too many corners"))?;
    if end == 0
        || end % 3 != 0
        || indices
            .iter()
            .any(|&v| v as usize >= positions.len() || v > i32::MAX as u32)
        || positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid geometry"));
    }
    Ok(Geometry {
        positions,
        corner_verts: indices.into_iter().map(|x| x as i32).collect(),
        face_offsets: (0..=end).step_by(3).collect(),
        ..Default::default()
    })
}

pub(super) fn primitive(kind: u32, a: f32, b: f32, c: f32, segments: u32) -> Result<Geometry> {
    if ![a, b, c].into_iter().all(f32::is_finite) || a <= 0. || (kind != 2 && b <= 0.) {
        return Err(invalid("invalid primitive dimensions"));
    }
    if kind == 1 {
        let (x, y) = (a / 2., b / 2.);
        return Ok(Geometry {
            positions: vec![[-x, -y, 0.], [x, -y, 0.], [x, y, 0.], [-x, y, 0.]],
            corner_verts: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            ..Default::default()
        });
    }
    let n = i32::try_from(segments).map_err(|_| invalid("segment count"))?;
    // Check the tessellation against the writer corner index range before allocation.
    let count = u64::from(segments);
    let triangles_needed = match kind {
        2 => count.div_ceil(4).pow(2) * 8,
        3 => (count * 4).saturating_sub(4),
        4 => (count * 2).saturating_sub(2),
        5 => count * 8,
        _ => 0,
    };
    if kind != 0 && (segments < 3 || triangles_needed > MAX_TRIANGLES as u64) {
        return Err(invalid(
            "invalid segment count or unrepresentable corner count",
        ));
    }
    let (x, y, z) = (a as f64, b as f64, c as f64);
    let cylinder = |r, top| Manifold::cylinder_centered(y, r, top, n, true);
    let solid = match kind {
        0 if c > 0. => Manifold::cube(Size::new(x, y, z), true),
        2 => Manifold::sphere(x, n),
        3 => cylinder(x, x),
        4 => cylinder(x, 0.),
        5 if c > 0. && c < a => cylinder(x, x).difference(&cylinder(z, z)),
        _ => return Err(invalid("invalid primitive or inner radius")),
    };
    let mesh = solid.get_mesh_gl(-1);
    triangles(
        mesh.vert_properties.as_chunks::<3>().0.to_vec(),
        mesh.tri_verts,
    )
}

/// # Safety
/// See baku.h for string and output lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_primitive(
    scene: u64,
    name: *const c_char,
    kind: u32,
    a: f32,
    b: f32,
    c: f32,
    segments: u32,
    out: *mut u32,
) -> BaStatus {
    edit(scene, |d| {
        let name = unsafe { text(name)? };
        let out = pointer(out)?;
        let id = insert_mesh(d, name, primitive(kind, a, b, c, segments)?, kind >= 2)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

pub(super) fn insert_mesh(
    d: &mut Document,
    name: String,
    geometry: Geometry,
    smooth: bool,
) -> Result<u32> {
    if matches!(name.as_str(), "Camera" | "Light") || d.scene.meshes.iter().any(|m| m.name == name)
    {
        return Err(invalid("invalid or duplicate mesh name"));
    }
    let id = u32::try_from(d.scene.meshes.len()).map_err(|_| invalid("mesh count"))?;
    d.scene.meshes.push(MeshObject {
        name,
        geometry,
        ..Default::default()
    });
    if smooth {
        d.film.smooth.insert(id, model::AUTO);
    }
    Ok(id)
}

pub(super) fn mesh(d: &mut Document, id: u32) -> Result<&mut MeshObject> {
    d.scene
        .meshes
        .get_mut(id as usize)
        .ok_or_else(|| invalid("mesh index"))
}

/// # Safety
/// uv points to two floats per corner.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_uv(
    scene: u64,
    id: u32,
    uv: *const f32,
    corners: usize,
) -> BaStatus {
    edit(scene, |d| {
        let geo = &mut mesh(d, id)?.geometry;
        if corners != geo.corner_verts.len() {
            return Err(invalid("expected one UV per corner"));
        }
        let data = unsafe {
            std::slice::from_raw_parts(pointer(uv.cast_mut())?.as_ptr().cast::<[f32; 2]>(), corners)
        };
        if !data.iter().flatten().all(|x| x.is_finite()) {
            return Err(invalid("non-finite UV"));
        }
        geo.uvs = data.to_vec();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_pose(
    scene: u64,
    id: u32,
    channel: u32,
    frame: u32,
    x: f32,
    y: f32,
    z: f32,
) -> BaStatus {
    edit(scene, |d| {
        let v = [x, y, z];
        if !v.into_iter().all(f32::is_finite) {
            return Err(invalid("non-finite pose"));
        }
        let t = &mut mesh(d, id)?.transform;
        match channel {
            0 => t.location = v,
            1 => t.rotation = v,
            2 if !v.contains(&0.) => t.scale = v,
            3 => {
                d.film.locations.entry(id).or_default().insert(frame, v);
            }
            4 => {
                d.film.rotations.entry(id).or_default().insert(frame, v);
            }
            _ => return Err(invalid("unknown pose channel or zero scale")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_parent(scene: u64, child: u32, parent: u32) -> BaStatus {
    edit(scene, |d| {
        mesh(d, child)?;
        mesh(d, parent)?;
        let mut node = parent;
        loop {
            if node == child {
                return Err(invalid("cyclic parenting"));
            }
            let Some(&next) = d.film.parents.get(&node) else {
                break;
            };
            node = next;
        }
        d.film.parents.insert(child, parent);
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaMaterial {
    pub rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emission: [f32; 3],
    pub strength: f32,
    pub transmission: f32,
    pub bump: f32,
    pub noise_scale: f32,
}

fn nonnegative(xs: impl IntoIterator<Item = f32>) -> bool {
    xs.into_iter().all(|x| x.is_finite() && x >= 0.)
}

/// # Safety
/// name, mat and out must be valid for the call as specified in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_material(
    scene: u64,
    name: *const c_char,
    mat: *const BaMaterial,
    out: *mut u32,
) -> BaStatus {
    edit(scene, |d| {
        let name = unsafe { text(name)? };
        let m = unsafe { pointer(mat.cast_mut())?.read() };
        let out = pointer(out)?;
        if d.scene.materials.iter().any(|s| s.name == name)
            || !nonnegative(m.rgb)
            || !nonnegative(m.emission)
            || !nonnegative([m.strength, m.noise_scale])
            || ![m.metallic, m.roughness, m.transmission, m.bump]
                .into_iter()
                .all(|v| (0.0..=1.0).contains(&v))
        {
            return Err(invalid("invalid or duplicate material"));
        }
        let id = i32::try_from(d.scene.materials.len()).map_err(|_| invalid("material count"))?;
        let [r, g, b] = m.rgb;
        d.scene.materials.push(Shader {
            name,
            base_color: [r, g, b, 1.],
            metallic: m.metallic,
            roughness: m.roughness,
            emission_color: m.emission,
            emission_strength: m.strength,
            transmission: m.transmission,
            bump_strength: m.bump,
            noise_scale: m.noise_scale,
        });
        unsafe { out.write(id as u32) };
        Ok(())
    })
}

pub(super) fn check_material(d: &Document, mat: u32) -> Result {
    d.scene
        .materials
        .get(mat as usize)
        .ok_or_else(|| invalid("material index"))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_assign(scene: u64, id: u32, mat: u32) -> BaStatus {
    edit(scene, |d| {
        check_material(d, mat)?;
        let geo = &mut mesh(d, id)?.geometry;
        geo.material_indices = vec![mat as i32; geo.face_offsets.len().saturating_sub(1)];
        Ok(())
    })
}

/// # Safety
/// path is a NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_texture(scene: u64, mat: u32, path: *const c_char) -> BaStatus {
    edit(scene, |d| {
        check_material(d, mat)?;
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        d.textures.base_color(mat as usize, bytes).map_err(engine)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_sky(scene: u64, r: f32, g: f32, b: f32) -> BaStatus {
    edit(scene, |d| {
        if !nonnegative([r, g, b]) {
            return Err(invalid("invalid sky radiance"));
        }
        d.scene.world_color = [r, g, b];
        d.film.hdri = None;
        d.film.atmosphere = None;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_atmosphere(
    scene: u64,
    elevation: f32,
    rotation: f32,
    aerosol: f32,
    strength: f32,
) -> BaStatus {
    edit(scene, |d| {
        if !elevation.is_finite() || !rotation.is_finite() || !nonnegative([aerosol, strength]) {
            return Err(invalid("invalid sky parameters"));
        }
        d.film.hdri = None;
        d.film.atmosphere = Some([elevation, rotation, aerosol, strength]);
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaCamera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub lens_mm: f32,
    pub focus_m: f32,
    pub fstop: f32,
    pub shutter: f32,
    pub shutter_open: f32,
    pub shutter_close: f32,
    pub continuous: u32,
}

impl BaCamera {
    pub(super) fn clip(&self, camera: &mut ba_scene_graph::Camera) {
        let distance = Vec3::from(self.eye).distance(self.target.into());
        camera.near = camera.near.min(distance * f32::EPSILON.sqrt() * 0.25);
        camera.far = camera.far.max(distance * 4.);
    }
}

pub(super) fn aim(eye: [f32; 3], target: [f32; 3]) -> Result<Transform> {
    let eye = Vec3::from(eye);
    let dir = (Vec3::from(target) - eye)
        .try_normalize()
        .ok_or_else(|| invalid("invalid look_at direction"))?;
    let up = if dir.z.abs() > 0.99999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    scene::transform_from_mat4(Mat4::look_to_rh(eye, dir, up).inverse()).map_err(engine)
}

/// # Safety
/// name and camera are readable for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_shot(
    scene: u64,
    frame: u32,
    name: *const c_char,
    camera: *const BaCamera,
) -> BaStatus {
    edit(scene, |d| {
        let name = unsafe { text(name)? };
        let c = unsafe { pointer(camera.cast_mut())?.read() };
        motion::interval(c.shutter, c.shutter_open, c.shutter_close)?;
        if c.continuous > 1
            || !nonnegative([c.lens_mm, c.focus_m, c.fstop])
            || c.lens_mm == 0.
            || (c.focus_m == 0.) != (c.fstop == 0.)
        {
            return Err(invalid("invalid lens or DOF"));
        }
        d.film.shots.insert(frame, (name, aim(c.eye, c.target)?, c));
        Ok(())
    })
}

/// # Safety
/// name is a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_beat(scene: u64, frame: u32, name: *const c_char) -> BaStatus {
    edit(scene, |d| {
        d.film.beats.insert(frame, unsafe { text(name)? });
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaLight {
    pub kind: u32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub rgb: [f32; 3],
    pub energy: f32,
    pub size: f32,
    pub kelvin: f32,
    pub angle: f32,
    pub blend: f32,
}

/// # Safety
/// light points to one initialized BaLight.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_light(scene: u64, light: *const BaLight) -> BaStatus {
    edit(scene, |d| {
        let mut l = unsafe { pointer(light.cast_mut())?.read() };
        if !(1..=4).contains(&l.kind)
            || !nonnegative(l.rgb)
            || !nonnegative([l.energy, l.size, l.kelvin])
            || !l.eye.into_iter().all(f32::is_finite)
            || !(0.0..=std::f32::consts::PI).contains(&l.angle)
            || !(0.0..=1.0).contains(&l.blend)
            || l.kind == 4 && l.size == 0.
            || l.kind == 2 && l.size > std::f32::consts::PI
        {
            return Err(invalid("invalid light"));
        }
        if l.kelvin > 0. {
            let tint = ba_fluid_gpu::materials::blackbody_color(l.kelvin);
            l.rgb = std::array::from_fn(|i| l.rgb[i] * tint[i]);
        }
        let pose = if l.kind == 1 {
            Transform {
                location: l.eye,
                ..Default::default()
            }
        } else {
            aim(l.eye, l.target)?
        };
        if d.film.lights.is_empty() {
            d.scene.light = pose.clone();
            d.scene.light_color = l.rgb;
            d.scene.energy = l.energy;
        }
        d.film.lights.push((pose, l));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_frame(scene: u64, frame: u32) -> BaStatus {
    boundary(|| {
        with(&SCENES, scene, |d| {
            if d.film.frame != frame {
                d.film.frame = frame;
                d.edited = true;
            }
            Ok(())
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFilm {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub columns: u32,
    pub shutter: f32,
}

impl BaFilm {
    pub(super) fn interval(&self) -> Result<Option<[f32; 2]>> {
        Ok(if self.shutter == 0. {
            None
        } else {
            Some(motion::interval(self.shutter, 0., 0.)?)
        })
    }
}
/// # Safety
/// See baku.h. frames borrows count consecutive u32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frames: *const u32,
    count: usize,
    png: *const c_char,
) -> BaStatus {
    boundary(|| {
        let cfg = unsafe { pointer(film.cast_mut())?.read() };
        let (raw_device, path) = unsafe { (text(device)?, path_text(png)?) };
        let device = worker::normalize_device(&raw_device)?;
        if count == 0
            || count > isize::MAX as usize / 4
            || cfg.columns == 0 && count != 1
        {
            return Err(invalid("invalid device or frame list"));
        }
        let frames =
            unsafe { std::slice::from_raw_parts(pointer(frames.cast_mut())?.as_ptr(), count) };
        if let Some(parent) = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(io)?;
        }
        let dir = worker::scratch()?;
        let mut tiles = Vec::new();
        let mut snapshots = Vec::with_capacity(frames.len());
        with(&SCENES, scene, |d| {
            for &frame in frames {
                let snapshot = d.export_snapshot_configured(
                    frame,
                    [cfg.width, cfg.height, cfg.samples],
                    cfg.interval()?,
                    |_| Ok(()),
                )?;
                let mut label = format!("F{frame:03}");
                if let Some((_, (name, _, _))) = d.film.shots.range(..=frame).next_back() {
                    label.push_str(&format!("  {name}"));
                }
                if let Some(name) = d.film.beats.get(&frame) {
                    label.push_str(&format!("  {name}"));
                }
                snapshots.push((snapshot, label));
            }
            Ok(())
        })?;
        for (i, (snapshot, label)) in snapshots.into_iter().enumerate() {
            let img = worker::render_snapshot(snapshot, cfg.width, cfg.height, cfg.samples, &device)?;
            if cfg.columns == 0 {
                img.save_with_format(&path, image::ImageFormat::Png).map_err(engine)?;
                return Ok(());
            }
            let tile = dir.path().join(format!("{i}.png"));
            img.save_with_format(&tile, image::ImageFormat::Png).map_err(engine)?;
            tiles.push(ContactSheetTile::with_label(tile, label));
        }
        compose_contact_sheet(&tiles, cfg.columns as usize, 4, 0, Path::new(&path))
            .map_err(engine)?;
        Ok(())
    })
}

pub(super) fn parse_light(mut l: BaLight) -> Result<(Transform, BaLight)> {
    if !(1..=4).contains(&l.kind)
        || !nonnegative(l.rgb)
        || !nonnegative([l.energy, l.size, l.kelvin])
        || !l.eye.into_iter().all(f32::is_finite)
        || !(0.0..=std::f32::consts::PI).contains(&l.angle)
        || !(0.0..=1.0).contains(&l.blend)
        || l.kind == 4 && l.size == 0.
        || l.kind == 2 && l.size > std::f32::consts::PI
    {
        return Err(invalid("invalid light"));
    }
    if l.kelvin > 0. {
        let tint = ba_fluid_gpu::materials::blackbody_color(l.kelvin);
        l.rgb = std::array::from_fn(|i| l.rgb[i] * tint[i]);
    }
    let pose = if l.kind == 1 {
        Transform {
            location: l.eye,
            ..Default::default()
        }
    } else {
        aim(l.eye, l.target)?
    };
    Ok((pose, l))
}

/// # Safety
/// name and out must be valid for the call as specified in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_find_material(
    scene: u64,
    name: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let out = pointer(out)?;
        with(&SCENES, scene, |d| {
            let id = d
                .scene
                .materials
                .iter()
                .position(|m| m.name == name)
                .ok_or_else(|| invalid("unknown material name"))?;
            unsafe { out.write(id as u32) };
            Ok(())
        })
    })
}

/// # Safety
/// spec points to one initialized BaPbr.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_pbr(
    scene: u64,
    material: u32,
    spec: *const BaPbr,
) -> BaStatus {
    edit(scene, |d| {
        check_material(d, material)?;
        let p = unsafe { pointer(spec.cast_mut())?.read() };
        let idx = material as usize;
        let graph = p
            .graph(&mut d.textures.assets)
            .map_err(|e| invalid(&e.to_string()))?;
        let name = d.scene.materials[idx].name.clone();
        d.textures.graphs.insert(idx, graph);
        d.scene.materials[idx] = p.shader(name);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_clear_lights(scene: u64) -> BaStatus {
    edit(scene, |d| {
        d.film.lights.clear();
        d.scene.energy = 0.;
        Ok(())
    })
}

/// # Safety
/// light points to one initialized BaLight.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_light(
    scene: u64,
    index: u32,
    light: *const BaLight,
) -> BaStatus {
    edit(scene, |d| {
        let raw = unsafe { pointer(light.cast_mut())?.read() };
        let (pose, l) = parse_light(raw)?;
        let idx = index as usize;
        if idx > d.film.lights.len() {
            return Err(invalid("light index out of range"));
        }
        if idx == 0 {
            d.scene.light = pose.clone();
            d.scene.light_color = l.rgb;
            d.scene.energy = l.energy;
        }
        if idx == d.film.lights.len() {
            d.film.lights.push((pose, l));
        } else {
            d.film.lights[idx] = (pose, l);
        }
        Ok(())
    })
}

/// # Safety
/// count points to one writable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_light_count(scene: u64, count: *mut u32) -> BaStatus {
    boundary(|| {
        let count = pointer(count)?;
        with(&SCENES, scene, |d| {
            unsafe { count.write(d.film.lights.len() as u32) };
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_remove_mesh(scene: u64, id: u32) -> BaStatus {
    edit(scene, |d| {
        mesh(d, id)?;
        d.film.hidden.insert(id);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_snapshots_flatten_parent_keys_and_select_the_active_cut() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("take.blend");
        let dest = CString::new(path.to_str().unwrap()).unwrap();
        let (mut s, mut base, mut part) = (0, 0, 0);
        // SAFETY: all C inputs are initialized and outlive the synchronous calls.
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            assert_eq!(
                ba_scene_primitive(s, c"Arm".as_ptr(), 0, 1., 1., 1., 0, &mut base),
                BaStatus::Ok
            );
            assert_eq!(
                ba_scene_primitive(s, c"Tip".as_ptr(), 4, 0.2, 1., 0., 12, &mut part),
                BaStatus::Ok
            );
            assert_eq!(ba_scene_parent(s, part, base), BaStatus::Ok);
            assert_eq!(ba_scene_pose(s, part, 0, 0, 1., 0., 0.), BaStatus::Ok);
            for (f, x, angle) in [(0, 0., 0.), (10, 4., std::f32::consts::PI)] {
                assert_eq!(ba_scene_pose(s, base, 3, f, x, 0., 0.), BaStatus::Ok);
                assert_eq!(ba_scene_pose(s, base, 4, f, 0., 0., angle), BaStatus::Ok);
            }
            for (f, lens_mm) in [(0, 35.), (5, 75.)] {
                let c = BaCamera {
                    eye: [1., -3., 1.],
                    target: [0.; 3],
                    lens_mm,
                    focus_m: 2.,
                    fstop: 8.,
                    shutter: 0.,
                    shutter_open: 0.,
                    shutter_close: 0.,
                    continuous: 0,
                };
                assert_eq!(ba_scene_shot(s, f, c"Cut".as_ptr(), &c), BaStatus::Ok);
            }
            for (f, lens, x, y) in [(12, 75., 3., 0.), (0, 35., 1., 0.), (5, 75., 2., 1.)] {
                assert_eq!(ba_scene_frame(s, f), BaStatus::Ok);
                assert_eq!(ba_scene_save_blend(s, dest.as_ptr()), BaStatus::Ok);
                let bytes = fs::read(&path).unwrap();
                let decoded = scene::import_with_textures(
                    &bytes,
                    dir.path(),
                    &mut scene::Textures::default(),
                )
                .unwrap();
                let tip = decoded.meshes.iter().find(|m| m.name == "Tip").unwrap();
                assert_eq!(decoded.lens, lens);
                assert!(Vec3::from(tip.transform.location).distance(Vec3::new(x, y, 0.)) < 1e-5);
            }
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }
    }
}
