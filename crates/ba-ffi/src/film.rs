//! Frame-local authoring over the writer scene. The edit graph stays intact
//! when a caller seeks backwards, changes a pose or saves a snapshot.
use super::*;
use ba_blend::writer::Shader;
use ba_imaging::{ContactSheetTile, compose_contact_sheet};
use ba_scene_graph::{Entity, Light, NULL, shader::Value as ShaderValue};
use glam::{Mat4, Quat, Vec3};
use manifold_rust::{linalg::Vec3 as Size, manifold::Manifold};
use std::{borrow::Cow, collections::BTreeMap, path::Path};

type Keys = BTreeMap<u32, [f32; 3]>;

pub const BA_INTERP_LINEAR: u32 = 0;
pub const BA_INTERP_BEZIER: u32 = 1;
pub const BA_INTERP_STEP: u32 = 2;

pub const BA_CONSTRAINT_TRACK_TO: u32 = 0;
pub const BA_CONSTRAINT_COPY_TRANSFORMS: u32 = 1;
pub const BA_CONSTRAINT_CHILD_OF: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaWorldFog {
    pub density: f32,
    pub anisotropy: f32,
    pub tint: [f32; 3],
    pub emission_color: [f32; 3],
    pub emission_strength: f32,
    pub start_m: f32,
    pub falloff_m: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaWorldSky {
    pub elevation: f32,
    pub rotation: f32,
    pub altitude: f32,
    pub air_density: f32,
    pub aerosol_density: f32,
    pub ozone_density: f32,
    pub sun_size: f32,
    pub sun_intensity: f32,
    pub sun_disc: u32,
    pub strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaCameraEx {
    pub projection: u32,
    pub sensor_fit: u32,
    pub sensor_x_mm: f32,
    pub sensor_y_mm: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub ortho_scale: f32,
    pub near: f32,
    pub far: f32,
    pub blades: u32,
    pub blade_rotation: f32,
    pub aperture_ratio: f32,
}

#[derive(Clone, Default)]
pub(super) struct LightTrack {
    pub energy: BTreeMap<u32, f32>,
    pub color: BTreeMap<u32, [f32; 3]>,
    pub temperature: BTreeMap<u32, f32>,
    pub spread: Option<f32>,
    pub visibility: Option<u32>,
    pub interp: u8,
}

#[derive(Clone, Default)]
pub(super) struct CameraTrack {
    pub loc: Keys,
    pub target: Keys,
    pub lens: BTreeMap<u32, f32>,
    pub dof: BTreeMap<u32, [f32; 2]>,
    pub shutter: Option<f32>,
    pub interp: u8,
}

#[derive(Clone, Copy)]
pub(super) struct ConstraintSpec {
    pub kind: u32,
    pub target_id: u32,
    pub influence: f32,
    pub track_axis: u32,
    pub up_axis: u32,
    /// What undoes the place of the target when the object was put on it.
    pub inverse: Mat4,
}

#[derive(Clone, Default)]
pub(super) struct Timeline {
    pub frame: u32,
    pub smooth: HashMap<u32, f32>,
    pub custom_normals: HashMap<u32, (bool, Vec<[f32; 3]>)>,
    pub hidden: std::collections::HashSet<u32>,
    pub objects: objects::Objects,
    pub parents: HashMap<u32, u32>,
    pub(super) locations: HashMap<u32, Keys>,
    pub(super) rotations: HashMap<u32, Keys>,
    pub(super) scales: HashMap<u32, Keys>,
    pub(super) interp: HashMap<(u32, u32), u8>,
    pub(super) constraints: HashMap<u32, Vec<ConstraintSpec>>,
    pub(super) shots: BTreeMap<u32, (String, Transform, BaCamera)>,
    pub(super) beats: BTreeMap<u32, String>,
    pub(super) lights: Vec<(Transform, BaLight)>,
    pub(super) light_tracks: HashMap<u32, LightTrack>,
    pub hdri: Option<ba_scene_graph::MaterialGraph>,
    pub atmosphere: Option<[f32; 4]>,
    pub world_sky: Option<BaWorldSky>,
    pub world_fog: Option<BaWorldFog>,
    pub camera_ex: Option<BaCameraEx>,
    pub(super) camera_tracks: CameraTrack,
    pub(super) modifiers: HashMap<u32, Vec<model::ModifierEntry>>,
    pub(super) force_fields: Vec<dynamics::BaForceField>,
    pub(super) color_config: Option<passes::ColorSettings>,
    pub(super) view_curves: Option<ba_core::blend_bridge::ViewCurves>,
    pub(super) glare: Option<passes::BaGlareConfig>,
    pub smoke: Vec<Arc<Mutex<smoke::Smoke>>>,
    pub assets: Vec<asset::Asset>,
    pub liquids: Vec<Arc<Mutex<liquid::Source>>>,
    pub snow: Vec<Arc<Mutex<snow::Source>>>,
    pub snow_liquid_coupling: Option<ba_snow_gpu::SnowLiquidCoupling>,
    pub garments: Vec<Arc<Mutex<garment::Source>>>,
    /// Solved cloth and soft bodies of an engine scene.
    pub cloths: Vec<garment::Baked>,
}

pub(super) struct BallisticCloud {
    pub name: String,
    pub material: u32,
    pub spheres: Vec<ba_fluid_gpu::mesher::BallisticSphere>,
    pub scalars: ba_fluid_gpu::sequence::PointFields,
    pub mixed: bool,
    pub foam: bool,
}

pub(super) struct Sample<'a> {
    pub scene: Cow<'a, Scene>,
    pub(super) normals: Vec<(usize, Vec<[f32; 3]>)>,
    pub rain: Vec<(usize, &'static str, Vec<[f32; 4]>)>,
    pub velocity: HashMap<usize, (f32, Vec<[f32; 3]>)>,
    pub snow_mist: Vec<snow::MistVolume>,
    pub split_ballistic: bool,
    pub ballistic_clouds: Vec<BallisticCloud>,
}

fn hermite_t(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn eval_scalar(keys: &BTreeMap<u32, f32>, frame: u32, mode: u8) -> f32 {
    match (keys.range(..=frame).next_back(), keys.range(frame..).next()) {
        (Some((&a, &lo)), Some((&b, &hi))) if a != b => match mode as u32 {
            BA_INTERP_STEP => lo,
            BA_INTERP_BEZIER => {
                let u = hermite_t((frame - a) as f32 / (b - a) as f32);
                lo + (hi - lo) * u
            }
            _ => {
                let u = (frame - a) as f32 / (b - a) as f32;
                lo + (hi - lo) * u
            }
        },
        (Some((_, &p)), _) | (_, Some((_, &p))) => p,
        _ => 0.0,
    }
}

fn eval_vec3(keys: &Keys, frame: u32, mode: u8) -> [f32; 3] {
    match (keys.range(..=frame).next_back(), keys.range(frame..).next()) {
        (Some((&a, &lo)), Some((&b, &hi))) if a != b => match mode as u32 {
            BA_INTERP_STEP => lo,
            BA_INTERP_BEZIER => {
                let u = hermite_t((frame - a) as f32 / (b - a) as f32);
                Vec3::from(lo).lerp(hi.into(), u).into()
            }
            _ => {
                let u = (frame - a) as f32 / (b - a) as f32;
                Vec3::from(lo).lerp(hi.into(), u).into()
            }
        },
        (Some((_, &p)), _) | (_, Some((_, &p))) => p,
        _ => unreachable!("only populated tracks are stored"),
    }
}

fn eval_vec2(keys: &BTreeMap<u32, [f32; 2]>, frame: u32, mode: u8) -> [f32; 2] {
    match (keys.range(..=frame).next_back(), keys.range(frame..).next()) {
        (Some((&a, &lo)), Some((&b, &hi))) if a != b => {
            let raw = (frame - a) as f32 / (b - a) as f32;
            let u = match mode as u32 {
                BA_INTERP_STEP => 0.0,
                BA_INTERP_BEZIER => hermite_t(raw),
                _ => raw,
            };
            [lo[0] + (hi[0] - lo[0]) * u, lo[1] + (hi[1] - lo[1]) * u]
        }
        (Some((_, &p)), _) | (_, Some((_, &p))) => p,
        _ => [0.0, 0.0],
    }
}

fn axis_vec(axis: u32) -> Vec3 {
    match axis {
        0 => -Vec3::Z, // -Z (Blender default track)
        1 => Vec3::Z,  // +Z
        2 => Vec3::Y,  // +Y
        3 => -Vec3::Y, // -Y
        4 => Vec3::X,  // +X
        5 => -Vec3::X, // -X
        _ => -Vec3::Z,
    }
}

fn build_track_to_rotation(dir: Vec3, track_axis: u32, up_axis: u32) -> Quat {
    let target_dir = dir.normalize_or_zero();
    if target_dir.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let up_ref = match up_axis {
        0 => Vec3::Y,
        1 => Vec3::Z,
        2 => Vec3::X,
        _ => Vec3::Z,
    };
    let local_track = axis_vec(track_axis);
    let q_align = Quat::from_rotation_arc(local_track, target_dir);
    let cur_up = q_align * up_ref;
    let proj_cur = (cur_up - target_dir * cur_up.dot(target_dir)).normalize_or_zero();
    let world_up = if target_dir.z.abs() > 0.999 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let proj_want = (world_up - target_dir * world_up.dot(target_dir)).normalize_or_zero();
    if proj_cur.length_squared() > 1e-6 && proj_want.length_squared() > 1e-6 {
        let q_roll = Quat::from_rotation_arc(proj_cur, proj_want);
        (q_roll * q_align).normalize()
    } else {
        q_align.normalize()
    }
}

fn attach_world_fog(
    world_graph: &mut ba_scene_graph::MaterialGraph,
    fog: BaWorldFog,
) -> Result {
    if fog.density <= 0.0 {
        return Ok(());
    }
    let vol = shader::add(world_graph, "principled_volume")?;
    shader::set(world_graph, vol, "color", ShaderValue::F3(fog.tint))?;
    shader::set(world_graph, vol, "density", ShaderValue::F32(fog.density))?;
    shader::set(
        world_graph,
        vol,
        "anisotropy",
        ShaderValue::F32(fog.anisotropy),
    )?;
    shader::set(
        world_graph,
        vol,
        "emission_color",
        ShaderValue::F3(fog.emission_color),
    )?;
    shader::set(
        world_graph,
        vol,
        "emission_strength",
        ShaderValue::F32(fog.emission_strength),
    )?;
    if fog.start_m > 0.0 || fog.falloff_m > 0.0 {
        let cam = shader::add(world_graph, "camera_info")?;
        let map = shader::add(world_graph, "map_range")?;
        let from_min = fog.start_m.max(0.0);
        let from_max = if fog.falloff_m > 0.0 {
            from_min + fog.falloff_m
        } else {
            from_min + 10.0
        };
        shader::set(world_graph, map, "from_min", ShaderValue::F32(from_min))?;
        shader::set(world_graph, map, "from_max", ShaderValue::F32(from_max))?;
        shader::set(
            world_graph,
            map,
            "to_min",
            ShaderValue::F32(if fog.start_m > 0.0 { 0.0 } else { fog.density }),
        )?;
        shader::set(
            world_graph,
            map,
            "to_max",
            ShaderValue::F32(if fog.falloff_m > 0.0 && fog.start_m == 0.0 {
                0.0
            } else {
                fog.density
            }),
        )?;
        shader::set(world_graph, map, "clamp", ShaderValue::Bool(true))?;
        shader::link(world_graph, cam, "view_distance", map, "value")?;
        shader::link(world_graph, map, "result", vol, "density")?;
    }
    shader::link(world_graph, vol, "volume", 0, "volume")?;
    Ok(())
}

fn world_sky_graph(sky: BaWorldSky) -> Result<ba_scene_graph::MaterialGraph> {
    let mut g = scene::background_graph([1.0; 3]);
    let bg = g.nodes.get_mut(&1).unwrap();
    bg.params.remove("color");
    bg.params
        .insert("strength", ShaderValue::F32(sky.strength));
    let tex = shader::add(&mut g, "sky_texture")?;
    shader::set(
        &mut g,
        tex,
        "sky_type",
        ShaderValue::Enum("multiple_scattering".into()),
    )?;
    shader::set(&mut g, tex, "sun_elevation", ShaderValue::F32(sky.elevation))?;
    shader::set(&mut g, tex, "sun_rotation", ShaderValue::F32(sky.rotation))?;
    shader::set(&mut g, tex, "altitude", ShaderValue::F32(sky.altitude))?;
    shader::set(
        &mut g,
        tex,
        "air_density",
        ShaderValue::F32(sky.air_density),
    )?;
    shader::set(
        &mut g,
        tex,
        "aerosol_density",
        ShaderValue::F32(sky.aerosol_density),
    )?;
    shader::set(
        &mut g,
        tex,
        "ozone_density",
        ShaderValue::F32(sky.ozone_density),
    )?;
    shader::set(&mut g, tex, "sun_size", ShaderValue::F32(sky.sun_size))?;
    shader::set(
        &mut g,
        tex,
        "sun_intensity",
        ShaderValue::F32(sky.sun_intensity),
    )?;
    shader::set(&mut g, tex, "sun_disc", ShaderValue::Bool(sky.sun_disc != 0))?;
    shader::link(&mut g, tex, "color", 1, "color")?;
    Ok(g)
}

impl Timeline {
    fn channel_interp(&self, id: u32, channel: u32) -> u8 {
        self.interp
            .get(&(id, channel))
            .or_else(|| self.interp.get(&(id, 0)))
            .copied()
            .unwrap_or(0)
    }

    pub fn camera_at(&self, frame: u32, time: f64) -> Option<Transform> {
        if !self.camera_tracks.loc.is_empty() || !self.camera_tracks.target.is_empty() {
            let base_shot = self.shots.range(..=frame).next_back().map(|(_, (_, _, c))| *c);
            let eye = if !self.camera_tracks.loc.is_empty() {
                eval_vec3(&self.camera_tracks.loc, frame, self.camera_tracks.interp)
            } else {
                base_shot.map_or([0.0, -4.0, 1.0], |c| c.eye)
            };
            let target = if !self.camera_tracks.target.is_empty() {
                eval_vec3(&self.camera_tracks.target, frame, self.camera_tracks.interp)
            } else {
                base_shot.map_or([0.0, 0.0, 0.0], |c| c.target)
            };
            if let Ok(pose) = aim(eye, target) {
                return Some(pose);
            }
        }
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

    pub(super) fn camera_optics(&self, frame: u32, fallback_lens: f32) -> (f32, f32, f32) {
        let shot = self.shots.range(..=frame).next_back().map(|(_, (_, _, c))| *c);
        let lens_mm = if !self.camera_tracks.lens.is_empty() {
            eval_scalar(&self.camera_tracks.lens, frame, self.camera_tracks.interp)
        } else {
            shot.map_or(fallback_lens, |c| c.lens_mm)
        };
        let (mut focus_m, mut fstop) = shot.map_or((0.0, 0.0), |c| (c.focus_m, c.fstop));
        if !self.camera_tracks.dof.is_empty() {
            let [focus, stop] =
                eval_vec2(&self.camera_tracks.dof, frame, self.camera_tracks.interp);
            focus_m = focus;
            fstop = stop;
        }
        (lens_mm, focus_m, fstop)
    }

    pub fn has_tracks(&self, id: u32) -> bool {
        self.parents.contains_key(&id)
            || self.locations.contains_key(&id)
            || self.rotations.contains_key(&id)
            || self.scales.contains_key(&id)
            || self.constraints.contains_key(&id)
    }

    pub fn geometry<'a>(&mut self, base: &'a Scene, frame: u32) -> Result<Cow<'a, Scene>> {
        let mut scene = Cow::Borrowed(base);
        for asset in &mut self.assets {
            asset.sample(scene.to_mut(), frame).map_err(engine)?;
        }
        if let Some(cam_pose) = self.camera_at(frame, frame as f64) {
            scene.to_mut().camera = cam_pose;
        }
        if !self.camera_tracks.lens.is_empty() {
            scene.to_mut().lens =
                eval_scalar(&self.camera_tracks.lens, frame, self.camera_tracks.interp);
        } else if let Some((_, (_, _, camera))) = self.shots.range(..=frame).next_back() {
            scene.to_mut().lens = camera.lens_mm;
        }
        for (&id, keys) in &self.locations {
            let mode = self.channel_interp(id, 1);
            scene.to_mut().meshes[id as usize].transform.location = eval_vec3(keys, frame, mode);
        }
        for (&id, keys) in &self.rotations {
            let mode = self.channel_interp(id, 2);
            scene.to_mut().meshes[id as usize].transform.rotation = eval_vec3(keys, frame, mode);
        }
        for (&id, keys) in &self.scales {
            let mode = self.channel_interp(id, 3);
            scene.to_mut().meshes[id as usize].transform.scale = eval_vec3(keys, frame, mode);
        }
        if !self.objects.shapes.is_empty()
            || !self.objects.cloth.is_empty()
            || !self.objects.rigid.is_empty()
            || self.objects.curves.values().any(|c| !c.frames.is_empty())
        {
            self.objects.sample(scene.to_mut(), frame, &self.interp)?;
        }
        for source in &self.garments {
            let mut guard = source
                .lock()
                .map_err(|_| engine("garment source poisoned"))?;
            guard.dress(scene.to_mut(), frame)?;
        }
        if !self.modifiers.is_empty() {
            model::evaluate_modifiers(
                scene.to_mut(),
                frame,
                &self.modifiers,
                &self.objects,
                &mut self.smooth,
            )?;
        }
        // Resolve each parent chain once, without recursing on caller-controlled depth.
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
        // Evaluate object constraints in deterministic ID order.
        if !self.constraints.is_empty() {
            let mut cids: Vec<u32> = self.constraints.keys().copied().collect();
            cids.sort_unstable();
            for id in cids {
                let Some(list) = self.constraints.get(&id) else {
                    continue;
                };
                for c in list {
                    let t_pose = scene
                        .meshes
                        .get(c.target_id as usize)
                        .ok_or_else(|| invalid("constraint target mesh"))?
                        .transform
                        .clone();
                    let t_mat = scene::mat4_from_transform(&t_pose).map_err(engine)?;
                    let cur_pose = scene.meshes[id as usize].transform.clone();
                    let cur_mat = scene::mat4_from_transform(&cur_pose).map_err(engine)?;
                    let (cur_scale, cur_rot, cur_pos) = cur_mat.to_scale_rotation_translation();
                    let (t_scale, t_rot, t_pos) = t_mat.to_scale_rotation_translation();
                    let inf = c.influence.clamp(0.0, 1.0);
                    let next_mat = match c.kind {
                        BA_CONSTRAINT_TRACK_TO => {
                            let target_rot =
                                build_track_to_rotation(t_pos - cur_pos, c.track_axis, c.up_axis);
                            let blended_rot = cur_rot.slerp(target_rot, inf);
                            Mat4::from_scale_rotation_translation(cur_scale, blended_rot, cur_pos)
                        }
                        BA_CONSTRAINT_COPY_TRANSFORMS => Mat4::from_scale_rotation_translation(
                            cur_scale.lerp(t_scale, inf),
                            cur_rot.slerp(t_rot, inf),
                            cur_pos.lerp(t_pos, inf),
                        ),
                        BA_CONSTRAINT_CHILD_OF => {
                            let combined = t_mat * c.inverse * cur_mat;
                            let (cs, cr, cp) = combined.to_scale_rotation_translation();
                            Mat4::from_scale_rotation_translation(
                                cur_scale.lerp(cs, inf),
                                cur_rot.slerp(cr, inf),
                                cur_pos.lerp(cp, inf),
                            )
                        }
                        _ => cur_mat,
                    };
                    scene.to_mut().meshes[id as usize].transform =
                        scene::transform_from_mat4(next_mat).map_err(engine)?;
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
            snow_mist: vec![],
            split_ballistic: false,
            ballistic_clouds: vec![],
        };
        if !self.liquids.is_empty() && !self.snow.is_empty() {
            // Run lockstep two-way GPU coupling when overlapping snow & liquid coexist.
            let tmp = Document {
                film: self.clone(),
                ..Default::default()
            };
            coupling::prepare_coupled_frame(&tmp, frame).map_err(engine)?;
        }
        for (i, source) in self.liquids.iter().enumerate() {
            let mut guard = source.lock().map_err(|_| engine("fluid source poisoned"))?;
            guard.append(frame, i, &mut sample).map_err(engine)?;
        }
        for (i, source) in self.snow.iter().enumerate() {
            let mut guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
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
        let interval = match (
            shutter,
            self.film.camera_tracks.shutter,
            self.film.shots.range(..=frame).next_back(),
        ) {
            (Some(v), _, _) => v,
            (None, Some(sh), _) if sh > 0.0 => motion::interval(sh, 0.0, 0.0)?,
            (_, _, Some((_, (_, _, c)))) => {
                motion::interval(c.shutter, c.shutter_open, c.shutter_close)?
            }
            _ => [0.; 2],
        };
        let mut sample = self.film.sample(&self.scene, frame)?;
        let exposure = motion::Exposure::sample(
            &mut self.film,
            &self.scene,
            frame,
            interval,
            &sample.velocity,
        )?;
        let rain = std::mem::take(&mut sample.rain);
        let snow_mist = std::mem::take(&mut sample.snow_mist);
        let normals = std::mem::take(&mut sample.normals);
        scene::export_snapshot_prepared(
            &sample.scene,
            &self.textures,
            width,
            height,
            samples,
            |graph, mesh_hashes| {
                // World surface + optional volumetric world fog.
                let mut world_shader = if let Some(sky) = &self.film.hdri {
                    Some(sky.clone())
                } else if let Some(sky_cfg) = self.film.world_sky {
                    Some(world_sky_graph(sky_cfg).map_err(|(_, e)| anyhow::anyhow!(e))?)
                } else if let Some(params) = self.film.atmosphere {
                    scene::atmosphere(graph, params)?;
                    None
                } else {
                    None
                };
                if let Some(fog) = self.film.world_fog {
                    let mut wg = match world_shader.take() {
                        Some(g) => g,
                        None if self.film.atmosphere.is_some() => {
                            let [elevation, rotation, aerosol, strength] =
                                self.film.atmosphere.unwrap();
                            world_sky_graph(BaWorldSky {
                                elevation,
                                rotation,
                                altitude: 0.0,
                                air_density: 1.0,
                                aerosol_density: aerosol,
                                ozone_density: 1.0,
                                sun_size: 0.545_f32.to_radians(),
                                sun_intensity: 1.0,
                                sun_disc: 1,
                                strength,
                            })
                            .map_err(|(_, e)| anyhow::anyhow!(e))?
                        }
                        None => scene::background_graph(sample.scene.world_color),
                    };
                    attach_world_fog(&mut wg, fog).map_err(|(_, e)| anyhow::anyhow!(e))?;
                    world_shader = Some(wg);
                }
                if let Some(wg) = world_shader {
                    graph.world.shader = graph.resources.material(&wg)?;
                }

                // Camera optics & keyframed DOF/lens/ex settings.
                {
                    let camera = graph.cameras.get_mut(&graph.render.camera).unwrap();
                    if let Some((_, (_, _, shot))) = self.film.shots.range(..=frame).next_back() {
                        camera.focus_m = shot.focus_m;
                        camera.fstop = shot.fstop;
                        shot.clip(camera);
                    }
                    if !self.film.camera_tracks.dof.is_empty() {
                        let [focus, fstop] = eval_vec2(
                            &self.film.camera_tracks.dof,
                            frame,
                            self.film.camera_tracks.interp,
                        );
                        camera.focus_m = focus;
                        camera.fstop = fstop;
                    }
                    if let Some(ex) = self.film.camera_ex {
                        // BSG1 uses 1 = Perspective, 2 = Orthographic.
                        camera.projection = if ex.projection == 1 { 2 } else { 1 };
                        camera.fit = ex.sensor_fit;
                        if ex.sensor_x_mm > 0.0 {
                            camera.sensor_x_mm = ex.sensor_x_mm;
                        }
                        if ex.sensor_y_mm > 0.0 {
                            camera.sensor_y_mm = ex.sensor_y_mm;
                        }
                        camera.shift_x = ex.shift_x;
                        camera.shift_y = ex.shift_y;
                        if ex.ortho_scale > 0.0 {
                            camera.ortho_scale = ex.ortho_scale;
                        }
                        if ex.near > 0.0 {
                            camera.near = ex.near;
                        }
                        if ex.far > 0.0 {
                            camera.far = ex.far;
                        }
                        camera.blades = ex.blades;
                        camera.blade_rotation = ex.blade_rotation;
                        if ex.aperture_ratio > 0.0 {
                            camera.aperture_ratio = ex.aperture_ratio;
                        }
                    }
                }

                // Lights + keyframed energy/color/temperature + spread + ray visibility.
                let mut light_spreads = Vec::new();
                for (i, (pose, lamp)) in self.film.lights.iter().enumerate() {
                    let id = scene::id(2, i);
                    let mut entity = Entity::new(id);
                    entity.name = graph.resources.string(&format!("Light.{i}"))?;
                    entity.transform = scene::affine_from_transform(pose, "light")?;
                    let mut energy = lamp.energy;
                    let mut rgb = lamp.rgb;
                    if let Some(track) = self.film.light_tracks.get(&(i as u32)) {
                        if !track.energy.is_empty() {
                            energy = eval_scalar(&track.energy, frame, track.interp).max(0.0);
                        }
                        if !track.color.is_empty() {
                            rgb = eval_vec3(&track.color, frame, track.interp)
                                .map(|v| v.max(0.0));
                        }
                        if !track.temperature.is_empty() {
                            let kelvin =
                                eval_scalar(&track.temperature, frame, track.interp).max(100.0);
                            let tint = ba_fluid_gpu::materials::blackbody_color(kelvin);
                            rgb = std::array::from_fn(|k| rgb[k] * tint[k]);
                        }
                        if let Some(vis) = track.visibility {
                            entity.visibility = vis;
                        }
                        if let Some(spread) = track.spread {
                            light_spreads.push((id, spread));
                        }
                    }
                    graph.entities.insert(id, entity);
                    let area = if lamp.kind == 4 { lamp.size } else { 0. };
                    graph.lights.insert(
                        id,
                        Light {
                            entity: id,
                            kind: lamp.kind,
                            flags: 0,
                            rgb,
                            energy,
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

                // OCIO ColorConfig.
                if let Some(cc) = &self.film.color_config {
                    graph.color.view = graph.resources.string(&cc.view_transform)?;
                    graph.color.look = if cc.look.is_empty() || cc.look == "None" {
                        NULL
                    } else {
                        graph.resources.string(&cc.look)?
                    };
                    graph.color.exposure = cc.exposure;
                    graph.color.gamma = cc.gamma;
                }
                if let Some(curves) = &self.film.view_curves {
                    let baked = curves.bake().map_err(anyhow::Error::msg)?;
                    ba_core::blend_bridge::set_view_curves(graph, baked);
                }

                for (&id, &angle) in &self.film.smooth {
                    if !self.film.custom_normals.contains_key(&id)
                        && let Some(mesh) = graph.meshes.get_mut(&scene::id(4, id as usize))
                    {
                        ba_core::blend_bridge::smooth_by_angle(mesh, angle)?;
                    }
                }
                for (&id, (is_corner, norms)) in &self.film.custom_normals {
                    if let Some(mesh) = graph.meshes.get_mut(&scene::id(4, id as usize)) {
                        mesh.normals = norms.clone();
                        mesh.corner_normals = *is_corner;
                        mesh.tri_flags.fill(1);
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
                let mist_base = self.film.smoke.len();
                for mist in &snow_mist {
                    snow::emit_mist(graph, mist_base + mist.index, mist)?;
                }
                graph.frame = i32::try_from(frame)?;
                self.film.objects.export(graph, &light_spreads)?;
                if let Some(exposure) = exposure {
                    exposure.export(graph, &sample)?;
                }
                for (i, label, weights) in rain {
                    liquid::rain_attribute(graph, i, label, weights, mesh_hashes)?;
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
    if end == 0 || end % 3 != 0 {
        return Err(invalid("invalid geometry"));
    }
    if !scene::all_parallel(&indices, |&v| {
        (v as usize) < positions.len() && v <= i32::MAX as u32
    }) || !scene::all_parallel(&positions, |p| p.iter().all(|v| v.is_finite()))
    {
        return Err(invalid("invalid geometry"));
    }
    let corner_verts = if size_of_val(&indices) >= scene::PARALLEL_BYTES {
        use rayon::prelude::*;
        indices.into_par_iter().map(|x| x as i32).collect()
    } else {
        indices.into_iter().map(|x| x as i32).collect()
    };
    let faces = end as usize / 3;
    let face_offsets = if faces >= scene::PARALLEL_BYTES / 4 {
        use rayon::prelude::*;
        (0..=faces as i32).into_par_iter().map(|i| i * 3).collect()
    } else {
        (0..=faces as i32).map(|i| i * 3).collect()
    };
    Ok(Geometry {
        positions,
        corner_verts,
        face_offsets,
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let out = pointer(out)?;
            let id = engine::with_engine(scene, |ctx| {
                engine::mesh_ops::primitive(ctx, &name, kind, a, b, c, segments)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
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
    if matches!(name.as_str(), "Camera" | "Light")
        || d.scene
            .meshes
            .iter()
            .enumerate()
            .any(|(i, m)| !d.film.hidden.contains(&(i as u32)) && m.name == name)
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            pointer(uv.cast_mut())?;
            let data = unsafe { slice(uv.cast::<[f32; 2]>(), corners)? };
            if !data.iter().flatten().all(|x| x.is_finite()) {
                return Err(invalid("non-finite UV"));
            }
            engine::with_engine(scene, |ctx| engine::mesh_ops::set_uv(ctx, id, data))
        });
    }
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::object_ops::set_pose(ctx, id, channel, frame, x, y, z)
            })
        });
    }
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
            5 if !v.contains(&0.) => {
                d.film.scales.entry(id).or_default().insert(frame, v);
            }
            _ => return Err(invalid("unknown pose channel or zero scale")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_parent(scene: u64, child: u32, parent: u32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| engine::object_ops::set_parent(ctx, child, parent))
        });
    }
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

#[unsafe(no_mangle)]
pub extern "C" fn ba_anim_set_interpolation(
    scene: u64,
    id: u32,
    channel: u32,
    mode: u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::object_ops::anim_set_interpolation(ctx, id, channel, mode)
            })
        });
    }
    edit(scene, |d| {
        if mode > BA_INTERP_STEP || channel > 6 {
            return Err(invalid("interpolation mode (0..=2) or channel (0..=6) out of range"));
        }
        match channel {
            5 => {
                if (id as usize) >= d.film.lights.len() {
                    return Err(invalid("light index"));
                }
                d.film.light_tracks.entry(id).or_default().interp = mode as u8;
            }
            6 => {
                d.film.camera_tracks.interp = mode as u8;
            }
            _ => {
                mesh(d, id)?;
                d.film.interp.insert((id, channel), mode as u8);
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_add_constraint(
    scene: u64,
    id: u32,
    kind: u32,
    target_id: u32,
    influence: f32,
    track_axis: u32,
    up_axis: u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::object_ops::add_constraint(
                    ctx,
                    id,
                    kind,
                    target_id,
                    influence,
                    track_axis,
                    up_axis,
                )
            })
        });
    }
    edit(scene, |d| {
        mesh(d, id)?;
        mesh(d, target_id)?;
        if id == target_id
            || kind > BA_CONSTRAINT_CHILD_OF
            || !influence.is_finite()
            || !(0.0..=1.0).contains(&influence)
            || track_axis > 5
            || up_axis > 2
        {
            return Err(invalid("invalid constraint parameters"));
        }
        let mut inverse = Mat4::IDENTITY;
        if kind == BA_CONSTRAINT_CHILD_OF {
            let now = d.film.geometry(&d.scene, d.film.frame)?;
            let target = &now.meshes[target_id as usize];
            inverse = scene::mat4_from_transform(&target.transform).map_err(engine)?.inverse();
            if !inverse.is_finite() {
                let name = &target.name;
                return Err(invalid(&format!("'{name}' is flat and cannot carry an object")));
            }
        }
        d.film
            .constraints
            .entry(id)
            .or_default()
            .push(ConstraintSpec {
                kind,
                target_id,
                influence,
                track_axis,
                up_axis,
                inverse,
            });
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_object_clear_constraints(scene: u64, id: u32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| engine::object_ops::clear_constraints(ctx, id))
        });
    }
    edit(scene, |d| {
        mesh(d, id)?;
        d.film.constraints.remove(&id);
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let m = unsafe { pointer(mat.cast_mut())?.read() };
            let out = pointer(out)?;
            let id = engine::with_engine(scene, |ctx| {
                engine::shader_ops::create_material(ctx, &name, &m)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    edit(scene, |d| {
        let name = unsafe { text(name)? };
        let m = unsafe { pointer(mat.cast_mut())?.read() };
        let out = pointer(out)?;
        if name.is_empty() || name.contains('\0') {
            return Err(invalid("the material name is empty | fix: pass a non-empty name"));
        }
        if d.scene.materials.iter().any(|s| s.name == name) {
            return Err(invalid(&format!(
                "duplicate material name '{name}': this scene already has it | fix: edit it with s.find_material(\"{name}\")?.update(...), or start from an empty scene with `ba run --reset`"
            )));
        }
        if !nonnegative(m.rgb)
            || !nonnegative(m.emission)
            || !nonnegative([m.strength, m.noise_scale])
            || ![m.metallic, m.roughness, m.transmission, m.bump]
                .into_iter()
                .all(|v| (0.0..=1.0).contains(&v))
        {
            return Err(invalid(&format!(
                "invalid material parameters for '{name}': rgb/emission/strength/noise_scale must be finite and >= 0, and metallic/roughness/transmission/bump must be in 0..=1"
            )));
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::object_ops::assign_material(ctx, id, mat)
            })
        });
    }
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let path = unsafe { text(path)? };
            engine::with_engine(scene, |ctx| {
                engine::shader_ops::scene_texture(ctx, mat, &path)
            })
        });
    }
    edit(scene, |d| {
        check_material(d, mat)?;
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        d.textures.base_color(mat as usize, bytes).map_err(engine)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_sky(scene: u64, r: f32, g: f32, b: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::scene_ops::world_sky_color(ctx, r, g, b)
            })
        });
    }
    edit(scene, |d| {
        if !nonnegative([r, g, b]) {
            return Err(invalid("invalid sky radiance"));
        }
        d.scene.world_color = [r, g, b];
        d.film.hdri = None;
        d.film.atmosphere = None;
        d.film.world_sky = None;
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::scene_ops::world_atmosphere(ctx, elevation, rotation, aerosol, strength)
            })
        });
    }
    edit(scene, |d| {
        if !elevation.is_finite() || !rotation.is_finite() || !nonnegative([aerosol, strength]) {
            return Err(invalid("invalid sky parameters"));
        }
        d.film.hdri = None;
        d.film.world_sky = None;
        d.film.atmosphere = Some([elevation, rotation, aerosol, strength]);
        Ok(())
    })
}

/// # Safety
/// cfg points to an initialized BaWorldFog.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_world_fog(scene: u64, cfg: *const BaWorldFog) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let c = unsafe { pointer(cfg.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| engine::scene_ops::world_fog(ctx, &c))
        });
    }
    edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        if !nonnegative([c.density, c.emission_strength, c.start_m, c.falloff_m])
            || !nonnegative(c.tint)
            || !nonnegative(c.emission_color)
            || !(-1.0..=1.0).contains(&c.anisotropy)
        {
            return Err(invalid("invalid world fog parameters"));
        }
        d.film.world_fog = if c.density > 0.0 { Some(c) } else { None };
        Ok(())
    })
}

/// # Safety
/// cfg points to an initialized BaWorldSky.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_world_sky(scene: u64, cfg: *const BaWorldSky) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let c = unsafe { pointer(cfg.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| engine::scene_ops::world_sky(ctx, &c))
        });
    }
    edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        if !c.elevation.is_finite()
            || !c.rotation.is_finite()
            || !nonnegative([
                c.altitude,
                c.air_density,
                c.aerosol_density,
                c.ozone_density,
                c.sun_size,
                c.sun_intensity,
                c.strength,
            ])
            || c.sun_disc > 1
        {
            return Err(invalid("invalid world sky parameters"));
        }
        d.film.hdri = None;
        d.film.atmosphere = None;
        d.film.world_sky = Some(c);
        Ok(())
    })
}

/// # Safety
/// path is a UTF-8 environment map path; tint_rgb points to 3 finite non-negative floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_world_hdri_ex(
    scene: u64,
    path: *const c_char,
    strength: f32,
    rotation: f32,
    tint_rgb: *const f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let tint = if !tint_rgb.is_null() {
                unsafe { pointer(tint_rgb.cast_mut().cast::<[f32; 3]>())?.read() }
            } else {
                [1.0; 3]
            };
            let path = unsafe { path_text(path)? };
            engine::with_engine(scene, |ctx| {
                engine::scene_ops::world_hdri(ctx, &path, strength, rotation, tint)
            })
        });
    }
    edit(scene, |d| {
        let tint = if !tint_rgb.is_null() {
            unsafe { pointer(tint_rgb.cast_mut().cast::<[f32; 3]>())?.read() }
        } else {
            [1.0; 3]
        };
        if !rotation.is_finite() || !nonnegative([strength]) || !nonnegative(tint) {
            return Err(invalid("invalid HDRI parameters"));
        }
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        let hash = d
            .textures
            .assets
            .intern_encoded(vec![bytes.into()])
            .map_err(engine)?;
        let mut sky = scene::background_graph([1.0; 3]);
        let bg = &mut sky.nodes.get_mut(&1).unwrap().params;
        bg.remove("color");
        bg.insert("strength", ShaderValue::F32(strength));
        let env = shader::add(&mut sky, "environment_texture")?;
        shader::set(&mut sky, env, "filename", ShaderValue::Asset(hash))?;
        shader::set(
            &mut sky,
            env,
            "colorspace",
            ShaderValue::Str("Linear Rec.709".into()),
        )?;
        let map = shader::add(&mut sky, "mapping")?;
        shader::set(&mut sky, map, "rotation", ShaderValue::F3([0.0, 0.0, rotation]))?;
        shader::set(
            &mut sky,
            map,
            "mapping_type",
            ShaderValue::Enum("vector".into()),
        )?;
        let tc = shader::add(&mut sky, "tex_coord")?;
        shader::link(&mut sky, tc, "generated", map, "vector")?;
        shader::link(&mut sky, map, "vector", env, "vector")?;
        if tint != [1.0, 1.0, 1.0] {
            let mul = shader::add(&mut sky, "mix_color")?;
            shader::set(
                &mut sky,
                mul,
                "blend_type",
                ShaderValue::Enum("multiply".into()),
            )?;
            shader::set(&mut sky, mul, "fac", ShaderValue::F32(1.0))?;
            shader::set(&mut sky, mul, "b", ShaderValue::F3(tint))?;
            shader::link(&mut sky, env, "color", mul, "a")?;
            shader::link(&mut sky, mul, "result", 1, "color")?;
        } else {
            shader::link(&mut sky, env, "color", 1, "color")?;
        }
        d.film.hdri = Some(sky);
        d.film.atmosphere = None;
        d.film.world_sky = None;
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
    let dir = (Vec3::from(target) - eye).try_normalize().ok_or_else(|| {
        invalid(&format!(
            "the look_at target {target:?} is the position itself, so there is no direction to face | fix: move the position or the target"
        ))
    })?;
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let c = unsafe { pointer(camera.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::light_cam::shot(ctx, frame, &name, &c)
            })
        });
    }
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
/// cfg points to an initialized BaCameraEx.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_camera_set_ex(scene: u64, cfg: *const BaCameraEx) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let c = unsafe { pointer(cfg.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| engine::light_cam::camera_set_ex(ctx, &c))
        });
    }
    edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        if c.projection > 1
            || c.sensor_fit > 2
            || ![
                c.sensor_x_mm,
                c.sensor_y_mm,
                c.shift_x,
                c.shift_y,
                c.ortho_scale,
                c.near,
                c.far,
                c.blade_rotation,
                c.aperture_ratio,
            ]
            .into_iter()
            .all(f32::is_finite)
            || c.sensor_x_mm < 0.0
            || c.sensor_y_mm < 0.0
            || c.ortho_scale < 0.0
            || c.near < 0.0
            || c.far < 0.0
            || c.aperture_ratio < 0.0
        {
            return Err(invalid("invalid extended camera optics"));
        }
        d.film.camera_ex = Some(c);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_key_loc(scene: u64, frame: u32, x: f32, y: f32, z: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_key_loc(ctx, frame, x, y, z)
            })
        });
    }
    edit(scene, |d| {
        let v = [x, y, z];
        if !v.into_iter().all(f32::is_finite) {
            return Err(invalid("nonfinite camera location"));
        }
        d.film.camera_tracks.loc.insert(frame, v);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_key_target(
    scene: u64,
    frame: u32,
    x: f32,
    y: f32,
    z: f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_key_target(ctx, frame, x, y, z)
            })
        });
    }
    edit(scene, |d| {
        let v = [x, y, z];
        if !v.into_iter().all(f32::is_finite) {
            return Err(invalid("nonfinite camera target"));
        }
        d.film.camera_tracks.target.insert(frame, v);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_key_lens(scene: u64, frame: u32, lens_mm: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_key_lens(ctx, frame, lens_mm)
            })
        });
    }
    edit(scene, |d| {
        if !lens_mm.is_finite() || lens_mm <= 0.0 {
            return Err(invalid("camera lens_mm must be positive"));
        }
        d.film.camera_tracks.lens.insert(frame, lens_mm);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_key_dof(
    scene: u64,
    frame: u32,
    focus_m: f32,
    fstop: f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_key_dof(ctx, frame, focus_m, fstop)
            })
        });
    }
    edit(scene, |d| {
        if !nonnegative([focus_m, fstop]) || (focus_m == 0.0) != (fstop == 0.0) {
            return Err(invalid("invalid camera DOF keyframe"));
        }
        d.film.camera_tracks.dof.insert(frame, [focus_m, fstop]);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_camera_set_shutter(scene: u64, shutter: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::camera_set_shutter(ctx, shutter)
            })
        });
    }
    edit(scene, |d| {
        if !shutter.is_finite() || shutter < 0.0 {
            return Err(invalid("camera shutter must be non-negative"));
        }
        d.film.camera_tracks.shutter = if shutter > 0.0 { Some(shutter) } else { None };
        Ok(())
    })
}

/// # Safety
/// name is a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_beat(scene: u64, frame: u32, name: *const c_char) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            engine::with_engine(scene, |ctx| engine::scene_ops::beat(ctx, frame, &name))
        });
    }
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

fn push_light(d: &mut Document, raw: BaLight) -> Result<u32> {
    let (pose, l) = parse_light(raw)?;
    let id = u32::try_from(d.film.lights.len()).map_err(|_| invalid("light count overflow"))?;
    if d.film.lights.is_empty() {
        d.scene.light = pose.clone();
        d.scene.light_color = l.rgb;
        d.scene.energy = l.energy;
    }
    d.film.lights.push((pose, l));
    Ok(id)
}

/// # Safety
/// light points to one initialized BaLight.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_light(scene: u64, light: *const BaLight) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let raw = unsafe { pointer(light.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::light_cam::add_light(ctx, &raw).map(|_| ())
            })
        });
    }
    edit(scene, |d| {
        let raw = unsafe { pointer(light.cast_mut())?.read() };
        push_light(d, raw)?;
        Ok(())
    })
}

/// # Safety
/// light points to one initialized BaLight; out_id receives its handle index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_add_light(
    scene: u64,
    light: *const BaLight,
    out_id: *mut u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let raw = unsafe { pointer(light.cast_mut())?.read() };
            let out = pointer(out_id)?;
            let id = engine::with_engine(scene, |ctx| {
                engine::light_cam::add_light(ctx, &raw)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    edit(scene, |d| {
        let raw = unsafe { pointer(light.cast_mut())?.read() };
        let out = pointer(out_id)?;
        let id = push_light(d, raw)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_key_energy(scene: u64, id: u32, frame: u32, watts: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::light_key_energy(ctx, id, frame, watts)
            })
        });
    }
    edit(scene, |d| {
        if (id as usize) >= d.film.lights.len() || !watts.is_finite() || watts < 0.0 {
            return Err(invalid("invalid light id or negative energy"));
        }
        d.film
            .light_tracks
            .entry(id)
            .or_default()
            .energy
            .insert(frame, watts);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_key_color(
    scene: u64,
    id: u32,
    frame: u32,
    r: f32,
    g: f32,
    b: f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::light_key_color(ctx, id, frame, r, g, b)
            })
        });
    }
    edit(scene, |d| {
        if (id as usize) >= d.film.lights.len() || !nonnegative([r, g, b]) {
            return Err(invalid("invalid light id or color"));
        }
        d.film
            .light_tracks
            .entry(id)
            .or_default()
            .color
            .insert(frame, [r, g, b]);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_key_temperature(
    scene: u64,
    id: u32,
    frame: u32,
    kelvin: f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::light_key_temperature(ctx, id, frame, kelvin)
            })
        });
    }
    edit(scene, |d| {
        if (id as usize) >= d.film.lights.len() || !kelvin.is_finite() || kelvin <= 0.0 {
            return Err(invalid("invalid light id or temperature"));
        }
        d.film
            .light_tracks
            .entry(id)
            .or_default()
            .temperature
            .insert(frame, kelvin);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_spread(scene: u64, id: u32, radians: f32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::light_set_spread(ctx, id, radians)
            })
        });
    }
    edit(scene, |d| {
        if (id as usize) >= d.film.lights.len()
            || !radians.is_finite()
            || !(0.0..=std::f32::consts::PI).contains(&radians)
        {
            return Err(invalid("invalid light id or spread angle (0..=PI)"));
        }
        d.film.light_tracks.entry(id).or_default().spread = Some(radians);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_light_set_visibility(scene: u64, id: u32, mask: u32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| {
                engine::light_cam::light_set_visibility(ctx, id, mask)
            })
        });
    }
    edit(scene, |d| {
        if (id as usize) >= d.film.lights.len() || mask > 63 {
            return Err(invalid("invalid light id or ray visibility mask (0..=63)"));
        }
        d.film.light_tracks.entry(id).or_default().visibility = Some(mask);
        Ok(())
    })
}

pub const BA_LINK_LIGHT: u32 = 1;
pub const BA_LINK_SHADOW: u32 = 2;

/// # Safety
/// See baku.h. objects borrows count consecutive u32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_light_link(
    scene: u64,
    id: u32,
    links: u32,
    objects: *const u32,
    count: usize,
    exclude: u32,
) -> BaStatus {
    boundary(|| {
        if !engine::is_engine_scene(scene) {
            return Err(invalid(
                "light links need an engine-backed scene: use `ba run` or ba_scene_open_native",
            ));
        }
        if links == 0 || links > (BA_LINK_LIGHT | BA_LINK_SHADOW) || exclude > 1 {
            return Err(invalid("expected BA_LINK_* flags and exclude 0 or 1"));
        }
        let objects = unsafe { slice(objects, count)? };
        engine::with_engine(scene, |ctx| {
            engine::light_cam::light_link(ctx, id, links, objects, exclude == 1)
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_frame(scene: u64, frame: u32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| engine::scene_ops::set_frame(ctx, frame))
        });
    }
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
    unsafe { ba_scene_render_ex(scene, film, device, frames, count, 0, png) }
}

/// # Safety
/// See baku.h. frames borrows count consecutive u32 values. `denoise` must be 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_ex(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frames: *const u32,
    count: usize,
    denoise: u32,
    png: *const c_char,
) -> BaStatus {
    boundary(|| {
        if denoise > 1 {
            return Err(invalid("expected denoise 0 or 1"));
        }
        let denoise = denoise != 0;
        let cfg = unsafe { pointer(film.cast_mut())?.read() };
        let preview_preset = crate::active_preview_preset();
        let (raw_device, path) = unsafe {
            let dev = if preview_preset.is_some() {
                crate::raw_cstr(device)?
            } else {
                text(device)?
            };
            (dev, path_text(png)?)
        };
        let preview = match preview_preset {
            Some(preset) => Some((preset, crate::parse_preview_device(&raw_device)?)),
            None => None,
        };
        let cycles_device = if preview.is_none() {
            Some(worker::normalize_device(&raw_device)?)
        } else {
            None
        };
        if count == 0
            || count > isize::MAX as usize / 4
            || cfg.columns == 0 && count != 1
        {
            return Err(invalid(if count == 0 {
                "the frame list is empty | fix: pass at least one frame"
            } else {
                "several frames need a sheet layout | fix: set `columns` to 1 or more"
            }));
        }
        let frames =
            unsafe { std::slice::from_raw_parts(pointer(frames.cast_mut())?.as_ptr(), count) };
        if engine::is_engine_scene(scene) {
            if let Some((preset, _)) = preview {
                return engine::with_engine(scene, |ctx| {
                    engine::spatial_render::render_preview_engine_frames_to_png(
                        ctx,
                        frames,
                        preset,
                        cfg.width,
                        cfg.height,
                        cfg.columns,
                        &raw_device,
                        &path,
                    )
                });
            }
            let (snapshots, glare_cfg) = engine::with_engine(scene, |ctx| {
                engine::spatial_render::prepare_render_frames(ctx, frames)
            })?;
            return engine::spatial_render::render_frames_to_png_ex(
                snapshots,
                glare_cfg,
                cfg.width,
                cfg.height,
                cfg.samples,
                cfg.columns,
                cycles_device.as_deref().expect("cycles device"),
                denoise,
                &path,
            );
        }
        if let Some(parent) = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
        }
        let dir = worker::scratch()?;
        let mut tiles = Vec::new();
        let mut snapshots = Vec::with_capacity(frames.len());
        let mut glare_cfg = None;
        let mut standalone_warm = None;
        with(&SCENES, scene, |d| {
            glare_cfg = d.film.glare;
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
            if preview.is_none() && !worker::has_live_hook() {
                standalone_warm = Some(d.warm.0.take().unwrap_or_else(worker::WarmCycles::new));
            }
            Ok(())
        })?;
        let render_res = (|| -> Result {
            for (i, (snapshot, label)) in snapshots.into_iter().enumerate() {
                let mut img = if let Some((preset, dev)) = preview {
                    let out = crate::render_preview_snapshot(
                        &snapshot, preset, cfg.width, cfg.height, dev, false, false,
                    )?;
                    crate::preview_output_to_rgba(out)?
                } else if let Some(warm) = standalone_warm.as_mut() {
                    let frame = warm.render(
                        std::sync::Arc::new(snapshot),
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        cycles_device.as_deref().expect("cycles device"),
                        denoise,
                    )?;
                    image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8).ok_or_else(
                        || engine("malformed RGBA8 framebuffer from warm Cycles worker"),
                    )?
                } else {
                    worker::render_snapshot_opts(
                        snapshot,
                        cfg.width,
                        cfg.height,
                        cfg.samples,
                        cycles_device.as_deref().expect("cycles device"),
                        denoise,
                    )?
                };
                if let Some(gc) = glare_cfg {
                    passes::apply_glare_rgba8(&mut img, gc);
                }
                if cfg.columns == 0 {
                    img.save_with_format(&path, image::ImageFormat::Png)
                        .map_err(engine)?;
                    return Ok(());
                }
                let tile = dir.path().join(format!("{i}.png"));
                img.save_with_format(&tile, image::ImageFormat::Png)
                    .map_err(engine)?;
                tiles.push(ContactSheetTile::with_label(tile, label));
            }
            compose_contact_sheet(&tiles, cfg.columns as usize, 4, 0, Path::new(&path))
                .map_err(engine)?;
            Ok(())
        })();
        if let Some(warm) = standalone_warm.take() {
            let _ = with(&SCENES, scene, |d| {
                d.warm.0 = Some(warm);
                Ok(())
            });
        }
        render_res
    })
}

pub(super) fn parse_light(mut l: BaLight) -> Result<(Transform, BaLight)> {
    engine::light_cam::validate_light(&l)?;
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
        if engine::is_engine_scene(scene) {
            let id = engine::with_engine(scene, |ctx| {
                engine::shader_ops::find_material(ctx, &name)
            })?;
            unsafe { out.write(id) };
            return Ok(());
        }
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let p = unsafe { pointer(spec.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::shader_ops::set_pbr(ctx, material, &p)
            })
        });
    }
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, engine::light_cam::clear_lights)
        });
    }
    edit(scene, |d| {
        d.film.lights.clear();
        d.film.light_tracks.clear();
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
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let raw = unsafe { pointer(light.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::light_cam::set_light(ctx, index, &raw)
            })
        });
    }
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
        if engine::is_engine_scene(scene) {
            let total = engine::with_engine(scene, |ctx| {
                engine::light_cam::light_count(ctx)
            })?;
            unsafe { count.write(total) };
            return Ok(());
        }
        with(&SCENES, scene, |d| {
            unsafe { count.write(d.film.lights.len() as u32) };
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_remove_mesh(scene: u64, id: u32) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            engine::with_engine(scene, |ctx| engine::object_ops::delete(ctx, id))
        });
    }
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