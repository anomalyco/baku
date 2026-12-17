use super::atlas::Atlas;
use super::geometry::{Bounds, Surface, Tri};
use super::{Frame, parallel_mut, uv};
use crate::handlers::asset::{Handles, rna::R, shader, unit_scale_cm};
use ba_protocol::{CommandError, ErrorCode};
use glam::{DVec2, DVec3};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, OnceLock},
};

pub(super) struct Mesh {
    pub part: Option<super::fitted::Part>,
    pub name: String,
    // Index in the immutable sweep selection. Only set on a verified cache entry.
    pub static_id: Option<usize>,
    pub bounds: Bounds,
    pub animated: bool,
    pub signature: Option<blake3::Hash>,
    pub missing: bool,
    pub issues: Vec<(Option<String>, Vec<uv::Issue>)>,
    pub(super) points: Vec<DVec3>,
    pub faces: Arc<Vec<[usize; 3]>>,
    quad_first: Vec<bool>,
    surface: OnceLock<Surface>,
}

impl Mesh {
    pub fn surface(&self) -> &Surface {
        self.surface
            .get_or_init(|| Surface::new(&self.points, &self.faces))
    }

    pub fn triangle(&self, i: usize) -> Tri {
        self.faces[i].map(|j| self.points[j])
    }

    // Only a real quad can swap its diagonal on a cyclic loop rotation.
    // Never pair two independent triangular polygons that happen to share an edge.
    pub fn other_diagonal(&self, i: usize) -> Option<[[usize; 3]; 2]> {
        let first = if *self.quad_first.get(i)? {
            i
        } else {
            i.checked_sub(1)?
        };
        if !self.quad_first[first] {
            return None;
        }
        let [a, b] = [self.faces[first], *self.faces.get(first + 1)?];
        let u = a.into_iter().find(|j| !b.contains(j))?;
        let v = b.into_iter().find(|j| !a.contains(j))?;
        let mut common = a.into_iter().filter(|j| b.contains(j));
        Some([[u, v, common.next()?], [u, v, common.next()?]])
    }
}

// Reuse bulk buffers for adjacent instances of the same evaluated
// datablock. The RNA handle identifies the actual mesh, not its original
// (which can evaluate differently per object). Drop it before each seek.
pub(super) struct Local {
    mesh: R,
    coords: Vec<f32>,
    indices: Vec<i32>,
    corners: Arc<Vec<i32>>,
    faces: Arc<Vec<[usize; 3]>>,
    active: Option<(R, Arc<Vec<f32>>)>,
}

impl Local {
    fn read(mesh: R, rig: bool) -> Result<Option<Self>, String> {
        mesh.invoke("calc_loop_triangles")?;
        let corners = mesh.ptr("loop_triangles")?.ints("loops", 3)?;
        if corners.is_empty() {
            return Ok(None);
        }
        let coords = mesh.ptr("vertices")?.floats("co", 3)?;
        let indices = mesh.ptr("loops")?.ints("vertex_index", 1)?;
        if rig
            && (corners.iter().any(|&i| i as usize >= indices.len())
                || indices.iter().any(|&i| i as usize >= coords.len() / 3))
        {
            return Err("Invalid evaluated loop or vertex index; repair mesh topology".into());
        }
        let faces = corners
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| indices[i as usize] as usize))
            .collect();
        let active = mesh
            .ptr("uv_layers")?
            .opt("active")?
            .map(|layer| {
                layer
                    .ptr("uv")?
                    .floats("vector", 2)
                    .map(|uv| (layer, Arc::new(uv)))
            })
            .transpose()?;
        Ok(Some(Self {
            mesh,
            coords,
            indices,
            corners: Arc::new(corners),
            faces: Arc::new(faces),
            active,
        }))
    }
}

struct Pending {
    mesh: Mesh,
    corners: Arc<Vec<i32>>,
    layers: Vec<(Option<String>, Arc<Vec<f32>>)>,
    reflected: bool,
    exemptions: Vec<Vec<bool>>,
    material_indices: Vec<i32>,
    textured: Vec<bool>,
}

impl Pending {
    fn read(
        src: &Source,
        evaluated: R,
        local: &Local,
        world: glam::Mat4,
        comparing: bool,
        multiple: bool,
        materials: &mut Materials,
    ) -> Result<Self, String> {
        let mesh = local.mesh;
        let transform = world.as_dmat4();
        let points: Vec<_> = local
            .coords
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| transform.transform_point3(glam::Vec3::from_slice(v).as_dvec3()))
            .collect();
        // A single pose uses the animation hint only. A sweep determines
        // motion solely by comparing the evaluated geometry digests.
        let signature = multiple.then(|| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(bytemuck::cast_slice(&world.to_cols_array()));
            hasher.update(bytemuck::cast_slice(&local.coords));
            hasher.update(bytemuck::cast_slice(&local.indices));
            hasher.update(bytemuck::cast_slice(&local.corners));
            hasher.finalize()
        });
        let mut out = Mesh {
            part: None,
            static_id: None,
            name: src.name.clone(),
            bounds: Bounds::of(&points),
            points,
            faces: Arc::clone(&local.faces),
            animated: !multiple && animated(src.object)?,
            signature,
            quad_first: vec![],
            surface: OnceLock::new(),
            missing: false,
            issues: vec![],
        };
        let (mut required, mut bindings) = required_uvs(evaluated, mesh, materials)?;
        if !bindings.slots.is_empty()
            && let Some((layer, _)) = &local.active
        {
            bindings.active = layer.string("name")?;
        }
        if required.remove("") {
            if let Some(layer) = mesh
                .ptr("uv_layers")?
                .items()?
                .into_iter()
                .find(|l| l.boolean("active_render").unwrap_or(false))
            {
                bindings.render = layer.string("name")?;
                required.insert(bindings.render.clone());
            } else {
                out.missing = true;
            }
        }
        let mut layers = Vec::with_capacity(usize::from(local.active.is_some()) + required.len());
        if let Some((_, uv)) = &local.active {
            layers.push((None, Arc::clone(uv)));
        }
        for name in required.into_iter().filter(|s| !s.is_empty()) {
            match mesh.ptr("uv_layers")?.named(&name)? {
                None => out.missing = true,
                Some(layer)
                    if Some(layer.0) != local.active.as_ref().map(|(active, _)| active.0) =>
                {
                    layers.push((Some(name), Arc::new(layer.ptr("uv")?.floats("vector", 2)?)))
                }
                _ => {}
            }
        }
        if comparing && !layers.is_empty() {
            // Blender emits n-2 consecutive loop triangles per polygon.
            out.quad_first.reserve(out.faces.len());
            for n in mesh.ptr("polygons")?.ints("loop_total", 1)? {
                out.quad_first
                    .extend((2..n).map(|corner| n == 4 && corner == 2));
            }
        }
        // Resolve lazily per referenced image, before sending any geometry
        // to worker threads. No RNA handle or float atlas crosses this point.
        let mut exemptions = Vec::with_capacity(layers.len());
        for (name, uv) in &layers {
            let mask = if bindings.slots.is_empty() {
                Vec::new()
            } else {
                local
                    .corners
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, tri)| {
                        let tex = tri.map(|j| {
                            let k = j as usize * 2;
                            DVec2::new(uv[k] as f64, uv[k + 1] as f64)
                        });
                        bindings.exempt(i, name.as_deref(), tex, &mut materials.images)
                    })
                    .collect()
            };
            exemptions.push(mask);
        }
        Ok(Self {
            mesh: out,
            corners: Arc::clone(&local.corners),
            layers,
            exemptions,
            material_indices: bindings.indices,
            textured: bindings
                .slots
                .iter()
                .map(|s| s.as_ref().is_some_and(|m| !m.textures.is_empty()))
                .collect(),
            reflected: world.determinant() < 0.,
        })
    }

    // No RNA handles cross into worker threads.
    fn analyze(&mut self, compact: bool) {
        let out = &mut self.mesh;
        for ((name, uv), mask) in self.layers.drain(..).zip(self.exemptions.drain(..)) {
            if !mask.is_empty() && mask.iter().all(|&skip| skip) {
                continue;
            }
            let corners = self.corners.as_chunks::<3>().0;
            let tex = |i: usize| {
                corners[i].map(|j| {
                    let k = j as usize * 2;
                    DVec2::new(uv[k] as f64, uv[k + 1] as f64)
                })
            };
            let get = |i| (out.triangle(i), tex(i));
            // Specialize the unassigned fast path: no shader branch per distorted face.
            let issues = if mask.is_empty() {
                uv::analyze(corners.len(), get, compact, &[], |_| false)
            } else {
                let groups = uv::islands(
                    &out.faces,
                    tex,
                    &self.material_indices,
                    &self.textured,
                    &mask,
                );
                uv::analyze(corners.len(), get, compact, &groups, |i| mask[i])
            };
            if !issues.is_empty() {
                out.issues.push((name, issues));
            }
        }
        // A reflected object transform reverses world winding, not the
        // authored solid. Preserve loop order until after the UV checks.
        if self.reflected {
            for face in Arc::make_mut(&mut out.faces) {
                face.swap(1, 2);
            }
        }
    }
}

fn has_animation(id: R) -> Result<bool, String> {
    let Some(data) = id.opt("animation_data")? else {
        return Ok(false);
    };
    Ok(data.opt("action")?.is_some()
        || data.ptr("drivers")?.len()? > 0
        || data.ptr("nla_tracks")?.len()? > 0)
}

// Single-pose hint. Follow dependencies, including parents of modifier
// targets, without looping on mutually constrained objects.
fn animated(ob: R) -> Result<bool, String> {
    let mut pending = vec![ob];
    let mut seen = HashSet::new();
    while let Some(ob) = pending.pop() {
        if !seen.insert(ob.0.to_bits()) {
            continue;
        }
        if has_animation(ob)? || ob.ptr("constraints")?.len()? > 0 {
            return Ok(true);
        }
        if let Some(data) = ob.opt("data")? {
            if has_animation(data)? {
                return Ok(true);
            }
            if matches!(ob.string("type")?.as_str(), "MESH" | "CURVE" | "LATTICE")
                && let Some(keys) = data.opt("shape_keys")?
                && has_animation(keys)?
            {
                return Ok(true);
            }
        }
        pending.extend(ob.opt("parent")?);
        for m in ob.ptr("modifiers")?.items()? {
            if !m.boolean("show_render")? || !m.boolean("show_viewport")? {
                continue;
            }
            match m.string("type")?.as_str() {
                "CLOTH" | "SOFT_BODY" | "WAVE" | "OCEAN" => return Ok(true),
                "NODES" if m.opt("node_group")?.is_some() => return Ok(true),
                "MESH_CACHE" if !m.string("filepath")?.is_empty() => return Ok(true),
                "MESH_SEQUENCE_CACHE" if m.opt("cache_file")?.is_some() => return Ok(true),
                "ARMATURE" | "LATTICE" | "CURVE" => pending.extend(m.opt("object")?),
                "HOOK" if m.num("strength")? != 0. => pending.extend(m.opt("object")?),
                "MESH_DEFORM" if m.boolean("is_bound")? => pending.extend(m.opt("object")?),
                "SURFACE_DEFORM" if m.boolean("is_bound")? => pending.extend(m.opt("target")?),
                "SHRINKWRAP" => {
                    pending.extend(m.opt("target")?);
                    pending.extend(m.opt("auxiliary_target")?);
                }
                "SIMPLE_DEFORM" => pending.extend(m.opt("origin")?),
                "WARP" if m.opt("object_from")?.is_some() && m.opt("object_to")?.is_some() => {
                    pending.extend(m.opt("object_from")?);
                    pending.extend(m.opt("object_to")?);
                }
                _ => {}
            }
        }
    }
    Ok(false)
}

// Two instances of the same group can bind different vector sources.
fn socket_path(socket: R, groups: &[R]) -> (u64, Vec<u64>) {
    (
        socket.0.to_bits(),
        groups.iter().map(|g| g.0.to_bits()).collect(),
    )
}

// The empty name denotes the default UV. Track sockets, not just nodes:
// Generated and UV may both come from the same Texture Coordinate node.
fn vector_sources(vector: R, groups: &[R], required: &mut BTreeSet<String>) -> Result<(), String> {
    if !shader::is_linked(vector) {
        required.insert(String::new());
        return Ok(());
    }
    let mut pending = vec![(vector, groups.to_vec())];
    let mut seen = HashSet::new();
    while let Some((input, mut groups)) = pending.pop() {
        let Some(feed) = shader::trace_in(input, &mut groups) else {
            continue;
        };
        if !seen.insert(socket_path(feed.socket, &groups)) {
            continue;
        }
        match shader::node_kind(feed.node).as_str() {
            "ShaderNodeUVMap" => {
                required.insert(feed.node.string("uv_map")?);
            }
            "ShaderNodeTexCoord" => {
                if feed.socket.string("name")? == "UV" {
                    required.insert(String::new());
                }
            }
            _ => pending.extend(
                shader::sockets(feed.node, "inputs")
                    .into_iter()
                    .filter(|&s| shader::is_linked(s) && shader::sock_type(s) != "SHADER")
                    .map(|s| (s, groups.clone())),
            ),
        }
    }
    Ok(())
}

/// Per-pose cache. Keep RNA on the caller thread and share one readback
/// across instances, material slots and image nodes.
#[derive(Default)]
struct Materials {
    trees: HashMap<u64, Arc<Shader>>,
    images: HashMap<u64, Option<Atlas>>,
}

#[derive(Default)]
struct Shader {
    required: BTreeSet<String>,
    // Unknown coordinate transforms retain geometric diagnostics.
    textures: Vec<(String, Option<R>, bool)>,
    uv_procedural: bool,
    attributes: Vec<String>,
}

#[derive(Default)]
struct Bindings {
    indices: Vec<i32>,
    slots: Vec<Option<Arc<Shader>>>,
    active: String,
    render: String,
}

impl Bindings {
    fn exempt(
        &self,
        i: usize,
        layer: Option<&str>,
        uv: [DVec2; 3],
        images: &mut HashMap<u64, Option<Atlas>>,
    ) -> bool {
        let index = self.indices.get(i).copied().unwrap_or(0) as usize;
        let Some(Some(shader)) = self.slots.get(index) else {
            return false;
        };
        if shader.uv_procedural {
            return false;
        }
        if shader.textures.is_empty() {
            return true;
        }
        let mut sampled = false;
        for (name, image, nearest) in &shader.textures {
            let used = if name.is_empty() { &self.render } else { name };
            if used != layer.unwrap_or(&self.active) {
                continue;
            }
            let Some(image) = image else {
                return false;
            };
            if uv
                .iter()
                .any(|p| !p.is_finite() || p.min_element() < 0. || p.max_element() >= 1.)
            {
                return false;
            }
            let atlas = images
                .entry(image.0.to_bits())
                .or_insert_with(|| Atlas::read(*image));
            if !atlas.as_ref().is_some_and(|a| a.uniform(uv, *nearest)) {
                return false;
            }
            sampled = true;
        }
        sampled
    }
}

fn required_uvs(
    ob: R,
    mesh: R,
    materials: &mut Materials,
) -> Result<(BTreeSet<String>, Bindings), String> {
    let mut required = BTreeSet::new();
    let mut bindings = Bindings::default();
    let slots = ob.ptr("material_slots")?;
    if slots.len()? == 0 {
        return Ok((required, bindings));
    }
    let slots = slots.items()?;
    // Every triangle of a single-slot mesh shares one binding.
    let indices = if slots.len() == 1 {
        Vec::new()
    } else {
        mesh.ptr("loop_triangles")?.ints("material_index", 1)?
    };
    let mut used = vec![slots.len() == 1; slots.len()];
    for &i in &indices {
        if let Some(v) = used.get_mut(i as usize) {
            *v = true;
        }
    }
    bindings.indices = indices;
    for (i, slot) in slots.into_iter().enumerate() {
        let Some(mat) = slot.opt("material")?.filter(|_| used[i]) else {
            bindings.slots.push(None);
            continue;
        };
        let shader = if let Some(tree) = mat.opt("node_tree")? {
            match materials.trees.entry(tree.0.to_bits()) {
                std::collections::hash_map::Entry::Occupied(e) => Arc::clone(e.get()),
                std::collections::hash_map::Entry::Vacant(e) => {
                    Arc::clone(e.insert(Arc::new(shader_uvs(tree)?)))
                }
            }
        } else {
            Arc::default()
        };
        required.extend(shader.required.iter().cloned());
        // A shared tree can read a color layer on one mesh and a UV attribute on another.
        let mut known = true;
        for name in &shader.attributes {
            if mesh.ptr("color_attributes")?.named(name)?.is_none() {
                known = false;
                break;
            }
        }
        bindings.slots.push(known.then_some(shader));
    }
    Ok((required, bindings))
}

// Coordinates are atlas coordinates only for the identity transform.
fn identity_mapping(node: R) -> Result<bool, String> {
    let mapping = node.ptr("texture_mapping")?;
    Ok(mapping.string("vector_type")? == "POINT"
        && mapping.string("mapping")? == "FLAT"
        && mapping.array("scale")? == [1.; 3]
        && mapping.array("translation")? == [0.; 3]
        && mapping.array("rotation")? == [0.; 3]
        && !mapping.boolean("use_min")?
        && !mapping.boolean("use_max")?
        && mapping.string("mapping_x")? == "X"
        && mapping.string("mapping_y")? == "Y"
        && mapping.string("mapping_z")? == "Z")
}

fn shader_uvs(tree: R) -> Result<Shader, String> {
    let mut shader = Shader::default();
    let mut pending: Vec<_> = shader::sockets(tree, "nodes")
        .into_iter()
        .filter(|&n| {
            shader::node_kind(n) == "ShaderNodeOutputMaterial"
                && n.boolean("is_active_output").unwrap_or(false)
        })
        .flat_map(|n| shader::sockets(n, "inputs"))
        .map(|s| (s, Vec::new()))
        .collect();
    let mut seen = std::collections::HashSet::new();
    while let Some((socket, mut groups)) = pending.pop() {
        let Some(feed) = shader::trace_in(socket, &mut groups) else {
            continue;
        };
        let node = feed.node;
        if !seen.insert(socket_path(feed.socket, &groups)) || node.boolean("mute").unwrap_or(false)
        {
            continue;
        }
        let kind = shader::node_kind(node);
        if kind == "ShaderNodeUVMap"
            || (kind == "ShaderNodeTexCoord" && feed.socket.string("name")? == "UV")
        {
            shader.uv_procedural = true;
        } else if kind == "ShaderNodeAttribute" {
            shader.attributes.push(node.string("attribute_name")?);
        }
        if kind == "ShaderNodeTexImage"
            && let Some(image) = node.opt("image")?
            && let Some(v) = shader::input(node, "Vector")
        {
            let mut names = BTreeSet::new();
            vector_sources(v, &groups, &mut names)?;
            let direct = !shader::is_linked(v)
                || shader::trace_in(v, &mut groups.clone()).is_some_and(|f| {
                    matches!(
                        shader::node_kind(f.node).as_str(),
                        "ShaderNodeUVMap" | "ShaderNodeTexCoord"
                    )
                });
            let interpolation = node.string("interpolation")?;
            let can_sample = direct
                && node.string("projection")? == "FLAT"
                && identity_mapping(node)?
                && matches!(interpolation.as_str(), "Closest" | "Linear");
            for name in names {
                let atlas = can_sample.then_some(image);
                shader.required.insert(name.clone());
                shader
                    .textures
                    .push((name, atlas, interpolation == "Closest"));
            }
            if direct {
                continue;
            }
        }
        pending.extend(
            shader::sockets(node, "inputs")
                .into_iter()
                .map(|s| (s, groups.clone())),
        );
    }
    Ok(shader)
}

// The mesh digest can be reused without copying its buffers only if there
// is no path for frame evaluation to edit those buffers or UV requirements.
// Never infer immutability from equal bounds or two identical poses.
fn immutable(ob: R) -> Result<bool, String> {
    if ob.opt("parent")?.is_some()
        || ob.ptr("modifiers")?.len()? != 0
        || ob.opt("rigid_body")?.is_some()
        || ob.ptr("data")?.opt("shape_keys")?.is_some()
        || animated(ob)?
    {
        return Ok(false);
    }
    for slot in ob.ptr("material_slots")?.items()? {
        if let Some(mat) = slot.opt("material")?
            && (has_animation(mat)?
                || match mat.opt("node_tree")? {
                    Some(tree) => has_animation(tree)?,
                    None => false,
                })
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(PartialEq)]
struct Stamp {
    data: i32,
    world: [u32; 16],
    vertices: usize,
    loops: usize,
    polygons: usize,
    layers: usize,
}

impl Stamp {
    fn read(ob: R, mesh: R, world: glam::Mat4) -> Result<Self, String> {
        Ok(Self {
            data: ob.ptr("data")?.int("session_uid")?,
            world: world.to_cols_array().map(f32::to_bits),
            vertices: mesh.ptr("vertices")?.len()?,
            loops: mesh.ptr("loops")?.len()?,
            polygons: mesh.ptr("polygons")?.len()?,
            layers: mesh.ptr("uv_layers")?.len()?,
        })
    }
}

struct Source {
    rigid_skin: OnceLock<bool>,
    name: String,
    object: R,
    immutable: bool,
    cached: Option<(Stamp, Arc<Mesh>)>,
}

pub(in crate::handlers::spatial) struct Sweep {
    scene: R,
    original: (i32, f32),
    camera: Option<R>,
    restore: bool,
    multiple: bool,
    sources: Vec<Source>,
}

impl Sweep {
    pub fn select(&mut self, frame: &Frame, multiple: bool) -> Result<(), String> {
        self.multiple = multiple;
        let objects = self.scene.ptr("objects")?;
        for obj in frame.objects.iter().filter(|o| o.kind == "MESH") {
            let object = objects
                .named(&obj.name)?
                .ok_or_else(|| format!("Missing mesh {}", obj.name))?;
            self.sources.push(Source {
                rigid_skin: OnceLock::new(),
                name: obj.name.clone(),
                object,
                immutable: multiple && immutable(object)?,
                cached: None,
            });
        }
        self.sources.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(())
    }

    pub fn seek(&mut self, frame: i64) -> Result<(), String> {
        if !self.restore && (frame as i32, 0.) == self.original {
            return Ok(());
        }
        self.restore = true;
        self.scene.frame_set(frame as i32, 0.)
    }

    fn finish(&mut self) -> Result<(), String> {
        if self.restore {
            let result = self.scene.frame_set(self.original.0, self.original.1);
            let camera = self.scene.opt("camera")?;
            if camera.map(|c| c.0) != self.camera.map(|c| c.0) {
                self.scene.set_ptr("camera", self.camera)?;
            }
            result?;
            self.restore = false;
        }
        Ok(())
    }

    pub(super) fn read(
        &mut self,
        engine: &blender_sys::BlenderEngine,
        comparing: bool,
        compact: bool,
        rig: bool,
    ) -> Result<(Vec<Arc<Mesh>>, f64), String> {
        let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
        let mut meshes = Vec::with_capacity(self.sources.len());
        let mut pending = Vec::with_capacity(self.sources.len());
        let mut local: Option<Local> = None;
        let mut materials = Materials::default();
        for (id, src) in self.sources.iter().enumerate() {
            let evaluated = src.object.call("evaluated_get", &[graph])?;
            if evaluated.boolean("hide_render")? || !evaluated.boolean("visible_camera")? {
                continue;
            }
            let mesh = evaluated.ptr("data")?;
            let world = evaluated.matrix("matrix_world")?;
            let stamp = src
                .immutable
                .then(|| Stamp::read(src.object, mesh, world))
                .transpose()?;
            if let Some((old, cached)) = &src.cached
                && Some(old) == stamp.as_ref()
            {
                meshes.push(Arc::clone(cached));
                continue;
            }
            if local.as_ref().is_none_or(|l| l.mesh.0 != mesh.0) {
                local = Local::read(mesh, rig)?;
            }
            if let Some(local) = &local {
                let mut data = Pending::read(
                    src,
                    evaluated,
                    local,
                    world,
                    comparing,
                    self.multiple,
                    &mut materials,
                )?;
                data.mesh.part = super::fitted::Part::read(
                    engine,
                    src.object,
                    evaluated,
                    &src.name,
                    world,
                    local,
                    &src.rigid_skin,
                )
                .ok()
                .flatten();
                pending.push((id, stamp, data));
            }
        }
        drop(local);
        drop(materials);
        let total = pending
            .iter()
            .map(|(_, _, p)| p.mesh.faces.len())
            .sum::<usize>();
        // A large single layer parallelizes its own triangles. Do not nest
        // another set of workers for a batch containing such layers.
        let grain = if total >= 16384 && pending.iter().all(|(_, _, p)| p.mesh.faces.len() <= 16384)
        {
            1
        } else {
            usize::MAX
        };
        parallel_mut(&mut pending, grain, |_, (_, _, p)| p.analyze(compact));
        for (id, stamp, mut data) in pending {
            // If an unexpected transform or topology change is seen, do
            // not reuse the old pair id for a different signature.
            if let Some(stamp) = stamp
                && self.sources[id].cached.is_none()
            {
                data.mesh.static_id = Some(id);
                let mesh = Arc::new(data.mesh);
                self.sources[id].cached = Some((stamp, Arc::clone(&mesh)));
                meshes.push(mesh);
            } else {
                meshes.push(Arc::new(data.mesh));
            }
        }
        meshes.sort_by(|a, b| a.name.cmp(&b.name));
        Ok((meshes, unit_scale_cm(self.scene) * 10.))
    }
}

impl Drop for Sweep {
    fn drop(&mut self) {
        let _ = self.finish();
        // Frame seeks, mesh evaluation and restoration can all set the RNA
        // write bit. The script boundary has already recorded caller writes.
        // Drain only our temporary writes while the binding is still alive,
        // including on an early error or unwind.
        if crate::handlers::script::rna_active() {
            blender_sys::rna::sync(false);
        }
    }
}

pub(super) fn failed(e: String) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, format!("Lint: {e}"))
}

pub(in crate::handlers::spatial) fn with_sweep<T>(
    scan: impl FnOnce(&mut Sweep) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let _handles = Handles::acquire().map_err(failed)?;
    let scene = R::context().and_then(|c| c.ptr("scene")).map_err(failed)?;
    let mut sweep = Sweep {
        scene,
        original: (
            scene.int("frame_current").map_err(failed)?,
            scene.num("frame_subframe").map_err(failed)?,
        ),
        camera: scene.opt("camera").map_err(failed)?,
        restore: false,
        multiple: false,
        sources: vec![],
    };
    let result = scan(&mut sweep);
    sweep.finish().map_err(failed)?;
    result
}

impl Local {
    pub(super) fn unchanged_shape(&self, ob: R) -> Result<bool, String> {
        Ok(self.coords == ob.ptr("data")?.ptr("vertices")?.floats("co", 3)?)
    }

    // Procedural overlays may subdivide the head and append open strands.
    // Require every original vertex in-place in ONE closed evaluated
    // component. A global bound alone could mistake an open neck for skin.
    pub(super) fn preserved_cage(&self, ob: R) -> Result<Option<std::ops::Range<usize>>, String> {
        let base = ob.ptr("data")?;
        let coords = base.ptr("vertices")?.floats("co", 3)?;
        let Some(first) = coords.first_chunk::<3>() else {
            return Ok(None);
        };
        let Some(start) = self
            .coords
            .as_chunks::<3>()
            .0
            .iter()
            .position(|p| p == first)
        else {
            return Ok(None);
        };
        if !self.coords[3 * start..].starts_with(&coords) {
            return Ok(None);
        }
        base.invoke("calc_loop_triangles")?;
        let indices = base.ptr("loop_triangles")?.ints("vertices", 3)?;
        let faces = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|f| f.map(|i| i as usize))
            .collect::<Vec<_>>();
        if faces.is_empty() || !super::geometry::closed(coords.len() / 3, &faces) {
            return Ok(None);
        }
        let range = start..start + coords.len() / 3;
        let n = self.coords.len() / 3;
        if n > 4_000_000 || self.faces.len() > 8_000_000 {
            return Ok(None);
        }

        fn root(parents: &mut [usize], mut v: usize) -> usize {
            while parents[v] != v {
                parents[v] = parents[parents[v]];
                v = parents[v];
            }
            v
        }
        let mut parents: Vec<_> = (0..n).collect();
        for &[a, b, c] in self.faces.iter() {
            let r = root(&mut parents, a);
            for v in [b, c] {
                let other = root(&mut parents, v);
                parents[other] = r;
            }
        }
        let r = root(&mut parents, start);
        if !range.clone().all(|v| root(&mut parents, v) == r) {
            return Ok(None);
        }
        let shell: Vec<_> = self
            .faces
            .iter()
            .copied()
            .filter(|f| root(&mut parents, f[0]) == r)
            .collect();
        Ok((!shell.is_empty() && super::geometry::closed(n, &shell)).then_some(range))
    }
}
