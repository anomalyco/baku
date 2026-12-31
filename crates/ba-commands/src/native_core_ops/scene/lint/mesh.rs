//! The evaluated meshes of one pose, with the UV maps their materials read.
use super::atlas::Atlas;
use super::geometry::{Bounds, Surface, Tri};
use super::shader::{Graph, Shader};
use super::{fitted, parallel_mut, triangulate, uv};
use crate::native_core_ops::geom::{self, TriBvh};
use ba_data_abi::blend::{Blend, Value, scene::Object};
use ba_core::dom::NativeEngine;
use glam::{DMat4, DVec2, DVec3};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, OnceLock},
};

pub(super) struct Mesh {
    pub part: Option<fitted::Part>,
    pub name: String,
    pub bounds: Bounds,
    pub animated: bool,
    pub signature: Option<blake3::Hash>,
    pub missing: bool,
    pub issues: Vec<(Option<String>, Vec<uv::Issue>)>,
    pub points: Vec<DVec3>,
    pub faces: Arc<Vec<[usize; 3]>>,
    quad_first: Vec<bool>,
    surface: OnceLock<Surface>,
    hierarchy: OnceLock<TriBvh>,
}

impl Mesh {
    pub fn surface(&self) -> &Surface {
        self.surface
            .get_or_init(|| Surface::new(&self.points, &self.faces))
    }

    /// The same triangles for the exact crossing and distance queries.
    pub fn hierarchy(&self) -> &TriBvh {
        self.hierarchy.get_or_init(|| {
            let points: Vec<_> = self.points.iter().map(|p| p.to_array()).collect();
            let faces: Vec<_> = self.faces.iter().map(|f| f.map(|i| i as u32)).collect();
            TriBvh::build(&points, &faces)
        })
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

/// The authored mesh behind an object, for what evaluation does not carry:
/// named UV maps, polygon sizes, vertex groups and shape keys.
pub(super) struct Authored {
    pub mesh: ba_data_abi::blend::mesh::Mesh,
    pub shape_keys: bool,
    active: String,
    render: String,
}

impl Authored {
    fn read(file: &Blend<'_>, data: u64) -> Option<Self> {
        let record = file.get(data).filter(|data| data.ty() == "Mesh")?;
        let mesh = file.mesh(data).ok()?;
        let layer = |name: &str| {
            mesh.uv_map(name)
                .filter(|_| !name.is_empty())
                .or_else(|| mesh.uv_map("UVMap"))
                .or_else(|| mesh.uv_maps.first())
                .map(|layer| layer.name.clone())
                .unwrap_or_default()
        };
        let active = layer(record.string("active_uv_map_attribute"));
        let render = mesh
            .uv_map(record.string("default_uv_map_attribute"))
            .map_or_else(|| active.clone(), |layer| layer.name.clone());
        Some(Self {
            shape_keys: record.ptr("key") != 0,
            mesh,
            active,
            render,
        })
    }

    /// The authored loop behind each corner of each evaluated triangle, and
    /// which triangles open a quad. Only for an evaluated mesh that kept the
    /// authored vertices and polygons: each polygon gives consecutive
    /// triangles that split it, on whichever diagonals.
    pub fn corners(&self, triangles: &[[u32; 3]], vertices: usize) -> Option<Corners> {
        if vertices != self.mesh.positions.len() {
            return None;
        }
        let mut loops = Vec::with_capacity(triangles.len());
        let mut quad_first = Vec::with_capacity(triangles.len());
        let mut place = HashMap::new();
        let mut split: Vec<[usize; 3]> = vec![];
        let mut used = vec![];
        for span in self.mesh.face_offsets.windows(2) {
            let start = usize::try_from(span[0]).ok()?;
            let verts = self
                .mesh
                .corner_verts
                .get(start..usize::try_from(span[1]).ok()?)?;
            let count = verts.len().saturating_sub(2);
            let found = triangles.get(loops.len()..loops.len().checked_add(count)?)?;
            // A long ring is looked up by vertex, a short one searched.
            let large = verts.len() > 8;
            if large {
                place.clear();
                for (corner, &vertex) in verts.iter().enumerate() {
                    place.entry(i64::from(vertex)).or_insert(corner);
                }
            }
            let corner = |vertex: u32| {
                if large {
                    place.get(&i64::from(vertex)).copied()
                } else {
                    verts
                        .iter()
                        .position(|&v| i64::from(v) == i64::from(vertex))
                }
            };
            split.clear();
            used.clear();
            used.resize(verts.len(), false);
            for (k, triangle) in found.iter().enumerate() {
                let [a, b, c] = [
                    corner(triangle[0])?,
                    corner(triangle[1])?,
                    corner(triangle[2])?,
                ];
                if a == b || b == c || a == c {
                    return None;
                }
                let mut sorted = [a, b, c];
                sorted.sort_unstable();
                split.push(sorted);
                for corner in sorted {
                    used[corner] = true;
                }
                loops.push([start + a, start + b, start + c]);
                quad_first.push(verts.len() == 4 && k == 0);
            }
            // A split names no triangle twice and leaves no corner out.
            split.sort_unstable();
            if split.windows(2).any(|pair| pair[0] == pair[1])
                || (count > 0 && used.contains(&false))
            {
                return None;
            }
        }
        (loops.len() == triangles.len()).then_some(Corners { loops, quad_first })
    }

    /// The triangles of the authored polygons as they evaluate at rest, by
    /// vertex. `None` when a polygon names a vertex the mesh does not have.
    pub fn rest_triangles(&self) -> Option<Vec<[usize; 3]>> {
        let positions = &self.mesh.positions;
        let mut out = vec![];
        let mut split = vec![];
        for span in self.mesh.face_offsets.windows(2) {
            let verts = self
                .mesh
                .corner_verts
                .get(usize::try_from(span[0]).ok()?..usize::try_from(span[1]).ok()?)?;
            let verts: Vec<usize> = verts
                .iter()
                .map(|&v| usize::try_from(v).ok().filter(|&v| v < positions.len()))
                .collect::<Option<_>>()?;
            split.clear();
            triangulate::polygon(
                verts.len(),
                |corner| DVec3::from(positions[verts[corner]].map(f64::from)),
                &mut split,
            );
            out.extend(split.iter().map(|t| t.map(|corner| verts[corner])));
        }
        Some(out)
    }
}
pub(super) struct Corners {
    loops: Vec<[usize; 3]>,
    quad_first: Vec<bool>,
}

/// One object's evaluated triangles as the checks index them.
pub(super) struct Local<'a> {
    pub surface: &'a geom::Surface,
    pub faces: Arc<Vec<[usize; 3]>>,
}

impl<'a> Local<'a> {
    // Evaluation may split a vertex along a seam. A mesh that no longer has
    // the authored vertex count is welded by exact position, so that shared
    // edges are shared again. `None` when a triangle names a missing vertex.
    fn new(surface: &'a geom::Surface, kept: bool) -> Option<Self> {
        let count = surface.local_positions.len();
        if surface.positions.len() != count
            || surface
                .triangles
                .as_flattened()
                .iter()
                .any(|&v| v as usize >= count)
        {
            return None;
        }
        let mut ids: Vec<usize> = (0..count).collect();
        if !kept {
            let mut first = HashMap::with_capacity(ids.len());
            for (i, p) in surface.local_positions.iter().enumerate() {
                ids[i] = *first.entry(p.map(f64::to_bits)).or_insert(i);
            }
        }
        let faces = surface
            .triangles
            .iter()
            .map(|t| t.map(|v| ids[v as usize]))
            .collect();
        Some(Self {
            surface,
            faces: Arc::new(faces),
        })
    }

    pub fn unchanged_shape(&self, authored: &Authored) -> bool {
        let rest = &authored.mesh.positions;
        rest.len() == self.surface.local_positions.len()
            && rest
                .iter()
                .zip(&self.surface.local_positions)
                .all(|(a, b)| a.map(f64::from) == *b)
    }

    // Procedural overlays may subdivide the head and append open strands.
    // Require every original vertex in-place in ONE closed evaluated
    // component. A global bound alone could mistake an open neck for skin.
    pub fn preserved_cage(&self, authored: &Authored) -> Option<std::ops::Range<usize>> {
        let rest: Vec<_> = authored
            .mesh
            .positions
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        let coords = &self.surface.local_positions;
        let start = coords.iter().position(|p| Some(p) == rest.first())?;
        if !coords[start..].starts_with(&rest) {
            return None;
        }
        let corners = authored.rest_triangles()?;
        if corners.is_empty() || !super::geometry::closed(rest.len(), &corners) {
            return None;
        }
        let range = start..start + rest.len();
        let n = coords.len();
        if n > 4_000_000 || self.faces.len() > 8_000_000 {
            return None;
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
            return None;
        }
        let shell: Vec<_> = self
            .faces
            .iter()
            .copied()
            .filter(|f| root(&mut parents, f[0]) == r)
            .collect();
        (!shell.is_empty() && super::geometry::closed(n, &shell)).then_some(range)
    }
}

type Layer = (Option<String>, Arc<Vec<[DVec2; 3]>>);

struct Pending {
    mesh: Mesh,
    layers: Vec<Layer>,
    reflected: bool,
    exemptions: Vec<Vec<bool>>,
    material_indices: Vec<i32>,
    textured: Vec<bool>,
}

impl Pending {
    // Nothing of the document crosses into worker threads.
    fn analyze(&mut self, compact: bool) {
        let out = &mut self.mesh;
        for ((name, uv), mask) in self.layers.drain(..).zip(self.exemptions.drain(..)) {
            if !mask.is_empty() && mask.iter().all(|&skip| skip) {
                continue;
            }
            let tex = |i: usize| uv[i];
            let get = |i| (out.triangle(i), tex(i));
            // Specialize the unassigned fast path: no shader branch per distorted face.
            let issues = if mask.is_empty() {
                uv::analyze(uv.len(), get, compact, &[], |_| false)
            } else {
                let groups = uv::islands(
                    &out.faces,
                    tex,
                    &self.material_indices,
                    &self.textured,
                    &mask,
                );
                uv::analyze(uv.len(), get, compact, &groups, |i| mask[i])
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

fn has_animation(id: Value<'_>) -> bool {
    id.follow("adt").is_some_and(|data| {
        data.ptr("action") != 0
            || data.list("drivers").next().is_some()
            || data.list("nla_tracks").next().is_some()
    })
}

// Single-pose hint. Follow dependencies, including parents of modifier
// targets, without looping on mutually constrained objects.
fn animated(file: &Blend<'_>, object: u64) -> bool {
    let mut pending = vec![object];
    let mut seen = HashSet::new();
    while let Some(old) = pending.pop() {
        if old == 0 || !seen.insert(old) {
            continue;
        }
        let (Some(record), Some(object)) = (file.get(old), file.object(old)) else {
            continue;
        };
        if has_animation(record) || record.list("constraints").next().is_some() {
            return true;
        }
        if let Some(data) = record.follow("data") {
            if has_animation(data) {
                return true;
            }
            if matches!(object.kind.as_str(), "MESH" | "CURVE" | "LATTICE")
                && data.follow("key").is_some_and(has_animation)
            {
                return true;
            }
        }
        pending.push(object.parent_old);
        for m in &object.modifiers {
            if !m.show_render || !m.show_viewport {
                continue;
            }
            let raw = file.get(m.old);
            let target = |key: &str| raw.map_or(0, |raw| raw.ptr(key));
            match m.kind.as_str() {
                "CLOTH" | "SOFT_BODY" | "WAVE" | "OCEAN" => return true,
                "NODES" if m.node_group.is_some() => return true,
                "MESH_CACHE" if raw.is_some_and(|raw| !raw.string("filepath").is_empty()) => {
                    return true;
                }
                "MESH_SEQUENCE_CACHE" if target("cache_file") != 0 => return true,
                "ARMATURE" | "LATTICE" | "CURVE" => pending.push(target("object")),
                "HOOK" if raw.is_some_and(|raw| raw.float("force") != 0.) => {
                    pending.push(target("object"))
                }
                "MESH_DEFORM" if target("bindcagecos") != 0 => pending.push(target("object")),
                "SURFACE_DEFORM" if raw.is_some_and(|raw| raw.int("flags") & 1 != 0) => {
                    pending.push(target("target"))
                }
                "SHRINKWRAP" => pending.extend([target("target"), target("auxTarget")]),
                "SIMPLE_DEFORM" => pending.push(target("origin")),
                "WARP" if target("object_from") != 0 && target("object_to") != 0 => {
                    pending.extend([target("object_from"), target("object_to")])
                }
                _ => {}
            }
        }
    }
    false
}

/// Per-pose cache: one analysis per material and one readback per image,
/// shared across instances and material slots.
struct Materials<'a> {
    engine: &'a NativeEngine,
    graph: Graph<'a>,
    shaders: HashMap<u64, Arc<Shader>>,
    images: HashMap<u64, Option<Atlas>>,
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
        materials: &mut Materials<'_>,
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
            let engine = materials.engine;
            let atlas = materials
                .images
                .entry(*image)
                .or_insert_with(|| Atlas::read(engine, *image));
            if !atlas.as_ref().is_some_and(|a| a.uniform(uv, *nearest)) {
                return false;
            }
            sampled = true;
        }
        sampled
    }
}

fn required_uvs(
    object: &Object,
    surface: &geom::Surface,
    authored: Option<&Authored>,
    materials: &mut Materials<'_>,
) -> (BTreeSet<String>, Bindings) {
    let mut required = BTreeSet::new();
    let mut bindings = Bindings::default();
    let slots = &object.material_slots;
    if slots.is_empty() {
        return (required, bindings);
    }
    // Every triangle of a single-slot mesh shares one binding.
    let indices: Vec<i32> = if slots.len() == 1 {
        Vec::new()
    } else {
        surface.tri_material.iter().map(|&i| i as i32).collect()
    };
    let mut used = vec![slots.len() == 1; slots.len()];
    for &i in &indices {
        if let Some(v) = used.get_mut(i as usize) {
            *v = true;
        }
    }
    bindings.indices = indices;
    for (i, slot) in slots.iter().enumerate() {
        if slot.material == 0 || !used[i] {
            bindings.slots.push(None);
            continue;
        }
        let shader = match materials.shaders.get(&slot.material) {
            Some(shader) => Arc::clone(shader),
            None => {
                let shader = Arc::new(materials.graph.shader(slot.material));
                materials.shaders.insert(slot.material, Arc::clone(&shader));
                shader
            }
        };
        required.extend(shader.required.iter().cloned());
        // A shared tree can read a color layer on one mesh and a UV attribute on another.
        let known = shader.attributes.iter().all(|name| {
            authored.is_some_and(|a| a.mesh.colors.iter().any(|color| color.name == *name))
        });
        bindings.slots.push(known.then_some(shader));
    }
    (required, bindings)
}

/// A mesh the sweep was asked to scan.
pub(super) struct Source {
    pub name: String,
    pub object: u64,
}

/// What a sweep keeps between poses.
#[derive(Default)]
pub(super) struct Sweep {
    sources: Vec<Source>,
    multiple: bool,
    authored: HashMap<u64, Option<Arc<Authored>>>,
    rigid: HashMap<u64, bool>,
}

impl Sweep {
    pub fn new(sources: Vec<Source>, multiple: bool) -> Self {
        Self {
            sources,
            multiple,
            ..Default::default()
        }
    }

    pub fn authored(&mut self, file: &Blend<'_>, data: u64) -> Option<Arc<Authored>> {
        self.authored
            .entry(data)
            .or_insert_with(|| Authored::read(file, data).map(Arc::new))
            .clone()
    }

    /// The scanned meshes at the current pose, in name order, with their UV
    /// findings. Objects hidden from renders or from the camera are left out.
    pub fn read(
        &mut self,
        engine: &NativeEngine,
        surfaces: &HashMap<&str, &geom::Surface>,
        worlds: &HashMap<&str, DMat4>,
        comparing: bool,
        compact: bool,
    ) -> Vec<Mesh> {
        let file = engine.document();
        let mut materials = Materials {
            engine,
            graph: Graph::new(file),
            shaders: HashMap::new(),
            images: HashMap::new(),
        };
        let mut pending = Vec::with_capacity(self.sources.len());
        for i in 0..self.sources.len() {
            let Some(object) = file.object(self.sources[i].object) else {
                continue;
            };
            if object.hide_render || object.hide_camera {
                continue;
            }
            let Some(&surface) = surfaces.get(object.name.as_str()) else {
                continue;
            };
            let authored = self.authored(file, object.data);
            let corners = authored
                .as_ref()
                .and_then(|a| a.corners(&surface.triangles, surface.positions.len()));
            let Some(local) = Local::new(surface, corners.is_some()) else {
                continue;
            };
            let points: Vec<_> = surface.positions.iter().map(|&p| DVec3::from(p)).collect();
            // A single pose uses the animation hint only. A sweep determines
            // motion solely by comparing the evaluated geometry digests.
            let signature = self.multiple.then(|| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(bytemuck::cast_slice(surface.matrix_world.as_flattened()));
                hasher.update(bytemuck::cast_slice(surface.local_positions.as_flattened()));
                hasher.update(bytemuck::cast_slice(surface.triangles.as_flattened()));
                hasher.finalize()
            });
            let mut out = Mesh {
                part: None,
                name: object.name.clone(),
                bounds: Bounds::of(&points),
                points,
                faces: Arc::clone(&local.faces),
                animated: !self.multiple && animated(file, object.old),
                signature,
                quad_first: vec![],
                surface: OnceLock::new(),
                hierarchy: OnceLock::new(),
                missing: false,
                issues: vec![],
            };
            let (mut required, mut bindings) =
                required_uvs(&object, surface, authored.as_deref(), &mut materials);
            // Evaluation fills in coordinates for a material that asks for a
            // map the mesh never had; those are not an unwrap to judge. Only
            // geometry nodes give a mesh a map its datablock does not hold.
            let unmapped = authored.as_ref().is_some_and(|a| a.mesh.uv_maps.is_empty())
                && !object
                    .modifiers
                    .iter()
                    .any(|m| m.show_render && m.kind == "NODES");
            let has_active = !unmapped
                && !surface.uvs.is_empty()
                && surface.uvs.len() == 3 * surface.triangles.len();
            if !bindings.slots.is_empty()
                && has_active
                && let Some(authored) = &authored
            {
                bindings.active.clone_from(&authored.active);
            }
            if required.remove("") {
                match authored.as_ref().filter(|a| !a.render.is_empty()) {
                    Some(authored) => {
                        bindings.render.clone_from(&authored.render);
                        required.insert(authored.render.clone());
                    }
                    None if has_active => {}
                    None => out.missing = true,
                }
            }
            let mut layers: Vec<Layer> =
                Vec::with_capacity(usize::from(has_active) + required.len());
            if has_active {
                let uv = surface
                    .uvs
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(DVec2::from))
                    .collect();
                layers.push((None, Arc::new(uv)));
            }
            for name in required.into_iter().filter(|s| !s.is_empty()) {
                let Some(authored) = &authored else {
                    continue;
                };
                match authored.mesh.uv_map(&name) {
                    None => out.missing = true,
                    Some(layer) if !has_active || name != authored.active => {
                        // A named map follows the authored loops, which only a
                        // mesh that kept its topology still has.
                        if let Some(corners) = &corners
                            && let Some(uv) = corners
                                .loops
                                .iter()
                                .map(|t| {
                                    let [a, b, c] = t.map(|i| layer.values.get(i).copied());
                                    Some([a?, b?, c?].map(|uv| DVec2::from(uv.map(f64::from))))
                                })
                                .collect::<Option<Vec<_>>>()
                        {
                            layers.push((Some(name), Arc::new(uv)));
                        }
                    }
                    _ => {}
                }
            }
            if comparing
                && !layers.is_empty()
                && let Some(corners) = &corners
            {
                out.quad_first.clone_from(&corners.quad_first);
            }
            // Resolve lazily per referenced image, before sending any geometry
            // to worker threads.
            let mut exemptions = Vec::with_capacity(layers.len());
            for (name, uv) in &layers {
                let mask = if bindings.slots.is_empty() {
                    Vec::new()
                } else {
                    uv.iter()
                        .enumerate()
                        .map(|(i, &tex)| bindings.exempt(i, name.as_deref(), tex, &mut materials))
                        .collect()
                };
                exemptions.push(mask);
            }
            let world = worlds
                .get(object.name.as_str())
                .copied()
                .unwrap_or(DMat4::IDENTITY);
            out.part = fitted::Part::read(
                file,
                &object,
                world,
                &local,
                authored.as_deref(),
                &mut self.rigid,
            );
            pending.push(Pending {
                mesh: out,
                layers,
                exemptions,
                material_indices: bindings.indices,
                textured: bindings
                    .slots
                    .iter()
                    .map(|s| s.as_ref().is_some_and(|m| !m.textures.is_empty()))
                    .collect(),
                reflected: surface.mirrored(),
            });
        }
        drop(materials);
        let total = pending.iter().map(|p| p.mesh.faces.len()).sum::<usize>();
        // A large single layer parallelizes its own triangles. Do not nest
        // another set of workers for a batch containing such layers.
        let grain = if total >= 16384 && pending.iter().all(|p| p.mesh.faces.len() <= 16384) {
            1
        } else {
            usize::MAX
        };
        parallel_mut(&mut pending, grain, |_, p| p.analyze(compact));
        let mut meshes: Vec<_> = pending.into_iter().map(|p| p.mesh).collect();
        meshes.sort_by(|a, b| a.name.cmp(&b.name));
        meshes
    }
}
