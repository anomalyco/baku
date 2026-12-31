//! An import owns one contiguous range of mesh handles. Motion changes a
//! sampled copy, never the bind pose. All paths are resolved at import.
use super::*;
use anyhow::{Context, bail, ensure};
use ba_anim::{bmot::BmotClip, rig::Rig};
use ba_data_abi::blend::writer::Shader;
use ba_geonodes_gpu::{AnimatedRig, Engine};
use glam::{Mat4, Quat, Vec3};
use std::path::Path;

pub(crate) mod formats;
mod glb;

pub(super) fn load_mesh_geometry_from_file(path: &Path) -> anyhow::Result<Geometry> {
    formats::load_mesh_geometry_from_file(path)
}

pub(crate) fn import_source(path: &Path, kind: Option<u32>) -> anyhow::Result<Import> {
    match kind {
        Some(0 | 2) => Import::blend(path),
        Some(1 | 3) => Import::glb(path),
        Some(_) => bail!("import format"),
        None => formats::import_any(path),
    }
}

pub(crate) fn export_writer_scene(scene: &Scene, path: &Path) -> anyhow::Result<()> {
    formats::export_any(scene, path)
}

impl Import {
    pub(crate) fn validate_for_install(&self, require_rig: bool) -> anyhow::Result<()> {
        ensure!(!self.objects.is_empty(), "no visible mesh");
        ensure!(
            !require_rig
                || self.asset.has_rigs()
                || self.asset.glb.as_ref().is_some_and(|g| g.rigged()),
            "no bound skin"
        );
        Ok(())
    }
}

struct Player {
    engine: Engine,
    rig: AnimatedRig,
    targets: Vec<usize>,
}

#[derive(Clone, Default)]
pub(crate) struct Asset {
    first: usize,
    names: Vec<String>,
    placement: Transform,
    rigs: Arc<Mutex<Vec<Player>>>,
    glb: Option<glb::Skeleton>,
    pose: HashMap<String, Quat>,
    clip: Option<(u32, BmotClip)>,
}

impl Asset {
    pub fn contains(&self, id: u32) -> bool {
        (self.first..self.first + self.names.len()).contains(&(id as usize))
    }
    fn has_rigs(&self) -> bool {
        self.rigs.lock().is_ok_and(|r| !r.is_empty())
    }
    pub(super) fn has_joint(&self, name: &str) -> bool {
        self.joint(name)
    }
    pub(super) fn set_joint_quat(&mut self, name: &str, q: Quat) {
        self.pose.insert(name.to_owned(), q);
    }
    pub(super) fn solve_chain_ik(
        &self,
        end_bone: &str,
        chain_len: usize,
        target: Vec3,
        pole: Option<Vec3>,
        iterations: u32,
    ) -> super::Result<Vec<(String, Quat)>> {
        let rigs = self
            .rigs
            .lock()
            .map_err(|_| engine("rig table poisoned"))?;
        for p in rigs.iter() {
            let pose = p.rig.rig().pose();
            let Some(&end_idx) = pose.names().get(end_bone) else {
                continue;
            };
            let arm = pose.armature();
            let mut chain_indices = vec![end_idx];
            let mut cur = end_idx;
            while chain_indices.len() < chain_len {
                let Some(parent) = arm.bones[cur].parent else {
                    break;
                };
                chain_indices.push(parent);
                cur = parent;
            }
            chain_indices.reverse();
            if chain_indices.is_empty() {
                continue;
            }
            let mut pts: Vec<Vec3> = chain_indices
                .iter()
                .map(|&i| Vec3::from(arm.bones[i].head))
                .collect();
            pts.push(Vec3::from(arm.bones[end_idx].tail));
            let rest_pts = pts.clone();
            let lens: Vec<f32> = pts.windows(2).map(|w| (w[1] - w[0]).length().max(1e-5)).collect();
            let root = pts[0];
            let n = pts.len();
            for _ in 0..iterations.max(1) {
                pts[n - 1] = target;
                for i in (0..n - 1).rev() {
                    let d = (pts[i] - pts[i + 1]).normalize_or_zero();
                    let dir = if d.length_squared() > 1e-8 { d } else { Vec3::Y };
                    pts[i] = pts[i + 1] + dir * lens[i];
                }
                pts[0] = root;
                for i in 0..n - 1 {
                    let d = (pts[i + 1] - pts[i]).normalize_or_zero();
                    let dir = if d.length_squared() > 1e-8 { d } else { Vec3::Y };
                    pts[i + 1] = pts[i] + dir * lens[i];
                }
                if let Some(pole_pt) = pole
                    && n >= 3
                {
                    let axis = (pts[n - 1] - pts[0]).normalize_or_zero();
                    if axis.length_squared() > 1e-6 {
                        let mid = pts[1] - pts[0];
                        let cur_perp = (mid - axis * mid.dot(axis)).normalize_or_zero();
                        let want = pole_pt - pts[0];
                        let want_perp = (want - axis * want.dot(axis)).normalize_or_zero();
                        if cur_perp.length_squared() > 1e-6 && want_perp.length_squared() > 1e-6 {
                            let rot = Quat::from_rotation_arc(cur_perp, want_perp);
                            let p0 = pts[0];
                            for pt in &mut pts[1..n - 1] {
                                *pt = p0 + rot * (*pt - p0);
                            }
                        }
                    }
                }
            }
            let mut out = Vec::with_capacity(chain_indices.len());
            let mut acc_rot = Quat::IDENTITY;
            for (ci, &bone_idx) in chain_indices.iter().enumerate() {
                let rest_dir = (rest_pts[ci + 1] - rest_pts[ci]).normalize_or_zero();
                let solved_dir = (pts[ci + 1] - pts[ci]).normalize_or_zero();
                let local_rest = acc_rot * rest_dir;
                let delta = if local_rest.length_squared() > 1e-6 && solved_dir.length_squared() > 1e-6 {
                    Quat::from_rotation_arc(local_rest, solved_dir)
                } else {
                    Quat::IDENTITY
                };
                acc_rot = (delta * acc_rot).normalize();
                out.push((arm.bones[bone_idx].name.clone(), delta.normalize()));
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }
    fn joint(&self, name: &str) -> bool {
        self.rigs
            .lock()
            .is_ok_and(|rigs| rigs.iter().any(|p| p.rig.rig().pose().names().contains_key(name)))
            || self.glb.as_ref().is_some_and(|g| g.joint(name))
    }
    pub fn sample(&mut self, scene: &mut Scene, frame: u32) -> anyhow::Result<()> {
        let meshes = &mut scene.meshes[self.first..self.first + self.names.len()];
        let mut rotations = HashMap::new();
        let mut placement = scene::mat4_from_transform(&self.placement)?;
        if let Some((start, clip)) = &self.clip
            && frame >= *start
        {
            let t = (frame - start) as usize;
            let f = if clip.looping {
                t % clip.frame_count()
            } else {
                t.min(clip.frame_count() - 1)
            };
            for (i, name) in clip.joint_names.iter().enumerate() {
                rotations.insert(
                    name.as_str(),
                    Quat::from_array(clip.joint_quat(f, i)).normalize(),
                );
            }
            placement *=
                Mat4::from_translation(Vec3::from(clip.root_pos[f]) - Vec3::from(clip.root_pos[0]));
        }
        rotations.extend(self.pose.iter().map(|(k, &q)| (k.as_str(), q)));
        let mut rigs = self
            .rigs
            .lock()
            .map_err(|_| anyhow::anyhow!("rig table poisoned"))?;
        for p in rigs.iter_mut() {
            let rig = p.rig.rig();
            let local: Vec<_> = rotations
                .iter()
                .filter_map(|(name, q)| rig.pose().names().get(*name).map(|i| (*i, *q)))
                .collect();
            let pose = rig.evaluate_pose(frame as f32, &local)?;
            let (pose, evaluated) = p.rig.deform(pose)?;
            for ((&slot, mesh), skin) in p.targets.iter().zip(evaluated).zip(pose.skins) {
                let obj = &mut meshes[slot];
                let data = p.engine.download(&mesh.positions)?;
                ensure!(
                    data.len() == obj.geometry.positions.len(),
                    "skin topology changed"
                );
                obj.geometry.positions =
                    data.into_iter().map(|v| v.truncate().to_array()).collect();
                obj.transform = scene::transform_from_mat4(pose.world * skin.to_armature)?;
            }
            p.engine.wait()?;
        }
        if let Some(g) = &self.glb {
            g.sample(meshes, &rotations)?;
        }
        for obj in meshes {
            obj.transform = scene::transform_from_mat4(
                placement * scene::mat4_from_transform(&obj.transform)?,
            )?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Import {
    asset: Asset,
    pub(crate) objects: Vec<MeshObject>,
    pub(crate) materials: Vec<Shader>,
    pub(crate) graph: ba_data_abi::scene_graph::Scene,
}

impl Import {
    fn blend(path: &Path) -> anyhow::Result<Self> {
        let file = ba_data_abi::blend::Blend::from_reader(fs::File::open(path)?, usize::MAX)?;
        let mut out = Self::default();
        let mut ids = HashMap::new();
        for m in file.materials() {
            let id = out.materials.len();
            let graph = ba_core::blend_bridge::material_graph(
                &file,
                &m,
                &mut out.graph,
                path.parent().unwrap(),
            )?;
            out.graph.materials.insert(scene::id(5, id), graph);
            out.materials.push(Shader {
                name: m.name,
                base_color: m.base_color,
                roughness: m.roughness,
                metallic: m.metallic,
                bump_strength: 0.,
                ..Default::default()
            });
            ids.insert(m.old, id);
        }
        let mut skins: HashMap<u64, Vec<usize>> = HashMap::new();
        for o in file.objects().filter(|o| o.visible && o.kind == "MESH") {
            let mesh = file.mesh(o.data)?;
            if mesh.face_count() == 0 {
                continue;
            }
            let mut geometry = scene::import_geometry(&file, &o, &mesh, &ids, &out.materials)
                .with_context(|| o.name.clone())?;
            if geometry.material_indices.is_empty() {
                let fallback = *ids.entry(0).or_insert_with(|| {
                    out.materials.push(Shader {
                        bump_strength: 0.,
                        ..Default::default()
                    });
                    out.materials.len() - 1
                });
                geometry.material_indices = vec![fallback as i32; mesh.face_count()];
            }
            for m in o.modifiers.iter().filter(|m| m.kind == "ARMATURE") {
                if let Some(id) = m.target {
                    skins.entry(id).or_default().push(out.objects.len());
                }
            }
            out.objects.push(MeshObject {
                name: o.name,
                geometry,
                transform: scene::transform_from_blend_matrix(o.matrix_world)?,
            });
        }
        for o in file.objects().filter(|o| o.kind == "ARMATURE") {
            let Some(targets) = skins.remove(&o.old) else {
                continue;
            };
            let names: Vec<_> = targets
                .iter()
                .map(|&i| out.objects[i].name.as_str())
                .collect();
            let rig =
                Rig::read(&file, &o.name, &names).with_context(|| format!("binding {}", o.name))?;
            let engine = Engine::auto();
            out.asset
                .rigs
                .lock()
                .map_err(|_| anyhow::anyhow!("rig table poisoned"))?
                .push(Player {
                    rig: AnimatedRig::prepare(&engine, rig)?,
                    engine,
                    targets,
                });
        }
        ensure!(skins.is_empty(), "unresolved armature");
        Ok(out)
    }

    fn install(mut self, d: &mut Document, require_rig: bool) -> anyhow::Result<u32> {
        ensure!(!self.objects.is_empty(), "no visible mesh");
        ensure!(
            !require_rig
                || self.asset.has_rigs()
                || self.asset.glb.as_ref().is_some_and(|g| g.rigged()),
            "no bound skin"
        );
        let id = d.film.assets.len() as u32;
        self.asset.first = d.scene.meshes.len();
        let offset = d.scene.materials.len();
        for graph in self.graph.materials.values() {
            for value in graph.nodes.values().flat_map(|node| node.params.values()) {
                if let ba_data_abi::scene_graph::shader::Value::Array(hash) = value {
                    let bytes = self
                        .graph
                        .resources
                        .bytes(*hash)
                        .context("shader lookup table")?;
                    d.textures
                        .arrays
                        .entry(*hash)
                        .or_insert_with(|| bytes.to_vec());
                }
            }
        }
        for (i, mut mat) in self.materials.into_iter().enumerate() {
            if let Some(graph) = self.graph.materials.remove(&scene::id(5, i)) {
                d.textures.graphs.insert(offset + i, graph);
            }
            mat.name = format!("Asset.{id}.Mat.{i}");
            d.scene.materials.push(mat);
        }
        // Imported point and corner layers reference the original object by
        // name and bind-position hash. Rebind to the actor on every sample.
        for (key, data) in self.graph.assets.0 {
            if data.starts_with(b"BAATTR01") {
                let n = u32::from_le_bytes(
                    data.get(72..76)
                        .context("invalid mesh attribute")?
                        .try_into()?,
                ) as usize;
                let name =
                    std::str::from_utf8(data.get(76..76 + n).context("invalid attribute owner")?)?;
                if let Some(i) = self.objects.iter().position(|o| o.name == name) {
                    d.textures
                        .attributes
                        .entry(self.asset.first + i)
                        .or_default()
                        .push(data[76 + n..].to_vec());
                }
            } else {
                d.textures.assets.0.insert(key, data);
            }
        }
        for (i, mut obj) in self.objects.into_iter().enumerate() {
            self.asset.names.push(obj.name);
            obj.name = format!("Asset.{id}.Mesh.{i}");
            for slot in &mut obj.geometry.material_indices {
                *slot += offset as i32;
            }
            d.film
                .smooth
                .insert(d.scene.meshes.len() as u32, model::AUTO);
            d.scene.meshes.push(obj);
        }
        d.film.assets.push(self.asset);
        Ok(id)
    }
}

/// # Safety
/// path is a UTF-8 C string. out receives a scene-local asset index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_import(
    scene: u64,
    path: *const c_char,
    kind: u32,
    out: *mut u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let raw = unsafe { path_text(path)? };
            let id = engine::with_engine(scene, |ctx| {
                engine::spatial_render::import_blend_or_glb(ctx, &raw, kind)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let path = fs::canonicalize(unsafe { path_text(path)? }).map_err(io)?;
        let data = match kind {
            0 | 2 => Import::blend(&path),
            1 | 3 => Import::glb(&path),
            _ => return Err(invalid("import format")),
        }
        .map_err(engine)?;
        let id = data.install(d, kind >= 2).map_err(engine)?;
        unsafe { out.write(id) };
        Ok(())
    })
}
fn asset(d: &mut Document, id: u32) -> Result<&mut Asset> {
    d.film
        .assets
        .get_mut(id as usize)
        .ok_or_else(|| invalid("asset index"))
}

/// # Safety
/// name is an original mesh name. out receives an ordinary mesh handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_part(
    scene: u64,
    id: u32,
    name: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            let name = unsafe { text(name)? };
            let part = engine::with_engine(scene, |ctx| {
                engine::spatial_render::asset_part(ctx, id, &name)
            })?;
            unsafe { pointer(out)?.write(part) };
            return Ok(());
        }
        with(&SCENES, scene, |d| {
            let a = asset(d, id)?;
            let name = unsafe { text(name)? };
            let i = a
                .names
                .iter()
                .position(|s| *s == name)
                .ok_or_else(|| invalid("unknown asset mesh"))?;
            unsafe { pointer(out)?.write((a.first + i) as u32) };
            Ok(())
        })
    })
}

/// # Safety
/// name is a bone name for channel 3, otherwise ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_asset_pose(
    scene: u64,
    id: u32,
    channel: u32,
    name: *const c_char,
    x: f32,
    y: f32,
    z: f32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let bone = if channel == 3 {
                unsafe { text(name)? }
            } else {
                String::new()
            };
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::asset_pose(ctx, id, channel, &bone, x, y, z)
            })
        });
    }
    film::edit(scene, |d| {
        let a = asset(d, id)?;
        let v = [x, y, z];
        if !v.into_iter().all(f32::is_finite) {
            return Err(invalid("nonfinite pose"));
        }
        match channel {
            0 => a.placement.location = v,
            1 => a.placement.rotation = v,
            2 if !v.contains(&0.) => a.placement.scale = v,
            3 => {
                let bone = unsafe { text(name)? };
                if !a.joint(&bone) {
                    return Err(invalid("unknown joint"));
                }
                a.pose
                    .insert(bone, Quat::from_euler(glam::EulerRot::ZYX, z, y, x));
            }
            _ => return Err(invalid("invalid pose channel or scale")),
        }
        Ok(())
    })
}

/// # Safety
/// path is a readable UTF-8 C string naming a native motion clip.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_motion(
    scene: u64,
    id: u32,
    path: *const c_char,
    start: u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let clip = BmotClip::read_from_file(unsafe { path_text(path)? }).map_err(engine)?;
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::asset_motion(ctx, id, &clip, start)
            })
        });
    }
    film::edit(scene, |d| {
        let a = asset(d, id)?;
        let clip = BmotClip::read_from_file(unsafe { path_text(path)? }).map_err(engine)?;
        if clip.frame_count() == 0 || !clip.joint_names.iter().all(|s| a.joint(s)) {
            return Err(invalid("motion must target this rig's joint names"));
        }
        a.clip = Some((start, clip));
        Ok(())
    })
}

/// # Safety
/// path is a UTF-8 C string naming a BLEND, GLB/GLTF, FBX, OBJ, STL, PLY, USD/USDA, or BVH file.
/// out receives a scene-local asset index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_import_asset(
    scene: u64,
    path: *const c_char,
    out: *mut u32,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let raw = unsafe { path_text(path)? };
            let id = engine::with_engine(scene, |ctx| {
                engine::spatial_render::import_asset(ctx, &raw)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| {
        let out = pointer(out)?;
        let path = fs::canonicalize(unsafe { path_text(path)? }).map_err(io)?;
        let data = formats::import_any(&path).map_err(engine)?;
        let id = data.install(d, false).map_err(engine)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// path is a UTF-8 output path (.blend, .glb, .fbx, .obj, .stl, .ply, .usd, .usda, or .bvh).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_export_asset(
    scene: u64,
    frame: u32,
    path: *const c_char,
) -> BaStatus {
    boundary(|| {
        let out_path = unsafe { path_text(path)? };
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                engine::spatial_render::export_asset(ctx, frame, &out_path)
            });
        }
        let eval_scene = with(&SCENES, scene, |d| {
            let mut snapshot = d.film.sample(&d.scene, frame)?.scene.into_owned();
            let mut idx = 0u32;
            snapshot.meshes.retain(|_| {
                let keep = !d.film.hidden.contains(&idx);
                idx += 1;
                keep
            });
            Ok(snapshot)
        })?;
        formats::export_any(&eval_scene, Path::new(&out_path)).map_err(engine)
    })
}
