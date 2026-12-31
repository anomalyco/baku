//! Objects, cameras and evaluated triangle surfaces read from the engine.
//!
//! Everything here is the scene as evaluated at the current frame: world matrices after
//! parenting, constraints and animation, and meshes after modifiers and rigs. Nothing here
//! changes the scene: [`at_frame`] and [`at_frames`] read other frames on a private copy.

use super::super::support::{not_found, shim, validation};
use super::author;
use super::bvh::TriBvh;
use super::math::{
    M4, V3, aabb_of, add, box_corners, column, cross, dot, from_affine, identity, invert, length,
    normalize, normalized_axes, scale, sub, transform_dir, transform_point, translation, v3,
    with_translation,
};
use ba_data_abi::blend::strands::{PointAttrValues, read_pointcloud_data};
use ba_data_abi::blend::{Blend, Value};
use ba_core::dom::eval::{EvaluatedMesh, evaluated_mesh_named, evaluated_meshes};
use ba_core::dom::{NativeEngine, ShimError};
use ba_core::engine_abi::{CommandError, ErrorCode};
use ba_data_abi::scene_graph::{Affine, Entity, Snapshot};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The evaluated triangles of one object.
#[derive(Clone, Debug)]
pub struct Surface {
    /// The object's name.
    pub name: String,
    /// The object's evaluated world matrix.
    pub matrix_world: M4,
    /// Vertex positions in world space.
    pub positions: Vec<V3>,
    /// The same vertices in object space, as the evaluated mesh stores them.
    pub local_positions: Vec<V3>,
    /// Vertex indices of each triangle. Vertices are split along UV and normal seams, so two
    /// triangles of one smooth sheet may not share indices.
    pub triangles: Vec<[u32; 3]>,
    /// Object-space shading normals: one per triangle corner (`3 * triangle + corner`) when
    /// `corner_normals`, otherwise one per vertex. Empty when the mesh carries none.
    pub normals: Vec<V3>,
    /// Whether `normals` is indexed by corner rather than by vertex.
    pub corner_normals: bool,
    /// Active UV map coordinates, one per triangle corner (`3 * triangle + corner`). Empty
    /// when the mesh has no UV map.
    pub uvs: Vec<[f64; 2]>,
    /// Material slot index of each triangle.
    pub tri_material: Vec<u32>,
}

/// What the document says of an object's world matrix.
struct Authored {
    /// From the stored location, rotation and scale, through the parents.
    matrix: M4,
    /// Whether evaluation leaves it at that: nothing animates, drives or constrains the
    /// object or an ancestor.
    fixed: bool,
}

impl Authored {
    fn of(file: &Blend<'_>, object: u64) -> Option<Self> {
        Some(Self {
            matrix: mat4_of(&file.object(object)?.matrix_world),
            fixed: file.object_world(object).is_some(),
        })
    }
}

/// A scale of zero on every axis: an affine matrix that sends everything to the origin.
const ZERO_SCALE: M4 = [[0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];

/// Whether the axes are exactly the identity's.
fn unit_axes(m: &M4) -> bool {
    (0..3).all(|r| (0..3).all(|c| m[r][c] == if r == c { 1.0 } else { 0.0 }))
}

/// The evaluated world matrix of an entity. An object collapsed by a zero scale is stored
/// hidden, at its location and with unit axes, since it has nothing to render; it gets a
/// collapsing matrix back, at the evaluated location: the document's axes when those are
/// singular, else (collapsed by animation, a parent or a constraint only) a zero scale on
/// every axis, which is all the entity says. An entity hidden the same way whose document
/// rules a collapse out, or which kept axes of its own, is an instancing emitter and keeps
/// its matrix.
fn entity_matrix(
    transform: &Affine,
    visibility: u32,
    flags: u32,
    authored: impl FnOnce() -> Option<Authored>,
) -> M4 {
    let matrix = from_affine(transform);
    if visibility != 0 || flags & Entity::AUTHORED_HIDDEN != 0 || !unit_axes(&matrix) {
        return matrix;
    }
    match authored() {
        Some(authored) if determinant(&authored.matrix) == 0.0 => {
            with_translation(&authored.matrix, translation(&matrix))
        }
        Some(authored) if authored.fixed => matrix,
        _ => with_translation(&ZERO_SCALE, translation(&matrix)),
    }
}

/// The determinant of the upper 3x3: zero for a collapsed object, negative for a mirrored one.
fn determinant(m: &M4) -> f64 {
    dot(column(m, 0), cross(column(m, 1), column(m, 2)))
}

impl Surface {
    fn from_evaluated(mesh: EvaluatedMesh, authored: impl FnOnce() -> Option<Authored>) -> Self {
        let matrix_world = entity_matrix(&mesh.transform, mesh.visibility, mesh.flags, authored);
        let local_positions: Vec<V3> = mesh.positions.iter().map(|&p| v3(p)).collect();
        Self {
            name: mesh.name,
            positions: local_positions
                .iter()
                .map(|&p| transform_point(&matrix_world, p))
                .collect(),
            local_positions,
            matrix_world,
            triangles: mesh.triangles,
            normals: mesh.normals.iter().map(|&n| v3(n)).collect(),
            corner_normals: mesh.corner_normals,
            uvs: mesh
                .uvs
                .iter()
                .map(|uv| [f64::from(uv[0]), f64::from(uv[1])])
                .collect(),
            tri_material: mesh.tri_material,
        }
    }

    /// Whether the surface has no triangles.
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// The world-space corners of triangle `i`.
    pub fn tri(&self, i: usize) -> [V3; 3] {
        self.triangles[i].map(|v| self.positions[v as usize])
    }

    /// Whether the world matrix mirrors the object (a negative scale), which reverses the
    /// winding of the world-space triangles.
    pub fn mirrored(&self) -> bool {
        determinant(&self.matrix_world) < 0.0
    }

    /// The world-space unit normal of triangle `i`, on the side its object-space winding
    /// faces (outwards for an outward-wound mesh, mirrored or not); zero for a degenerate
    /// triangle.
    pub fn tri_normal(&self, i: usize) -> V3 {
        let [a, b, c] = self.tri(i);
        let normal = normalize(cross(sub(b, a), sub(c, a)));
        if self.mirrored() {
            scale(normal, -1.0)
        } else {
            normal
        }
    }

    /// The world-space bounding box; `None` without vertices.
    pub fn aabb(&self) -> Option<(V3, V3)> {
        aabb_of(&self.positions)
    }

    /// The world-space surface area.
    pub fn area(&self) -> f64 {
        (0..self.triangles.len())
            .map(|i| {
                let [a, b, c] = self.tri(i);
                0.5 * length(cross(sub(b, a), sub(c, a)))
            })
            .sum()
    }

    /// The world-space volume enclosed by a closed surface whose mesh is wound outwards
    /// (negative when it is wound inwards; meaningless for an open one).
    pub fn volume(&self) -> f64 {
        let signed: f64 = (0..self.triangles.len())
            .map(|i| {
                let [a, b, c] = self.tri(i);
                dot(a, cross(b, c)) / 6.0
            })
            .sum();
        if self.mirrored() { -signed } else { signed }
    }

    /// A hierarchy over the world-space triangles; hits name indices into `triangles`.
    pub fn bvh(&self) -> TriBvh {
        TriBvh::build(&self.positions, &self.triangles)
    }
}

fn object_missing(name: &str) -> CommandError {
    not_found(format!("Object '{name}' not found"))
        .with_hint("Run scene.inspect to list object names.")
}

/// The evaluated surface of the object named `name`: `NotFound` for an unknown object,
/// `ValidationError` when the object has no evaluated mesh geometry (a camera, an empty, an
/// object outside the scene). A mesh without faces gives a surface without triangles.
///
/// An object hidden in viewports or in renders is evaluated like a visible one. One hidden
/// in both is disabled: the engine evaluates no modifiers for it, so its surface is its base
/// mesh at its evaluated world matrix.
pub fn surface(engine: &NativeEngine, name: &str) -> Result<Surface, CommandError> {
    let object = author::object_handle(engine, name)?;
    let snapshot = engine.snapshot();
    let mesh = match engine.object_entity_id(name) {
        Some(id) => ba_core::dom::eval::evaluated_mesh(&snapshot, id),
        None => evaluated_mesh_named(&snapshot, name),
    };
    mesh.map(|mesh| Surface::from_evaluated(mesh, || Authored::of(engine.document(), object.old())))
        .map_err(|_| {
            validation(format!("Object '{name}' has no mesh geometry"))
                .with_hint("Use an object with evaluated mesh geometry in the active scene.")
        })
}

/// The surface of every object with evaluated triangles, in name order. Hidden objects are
/// included, as [`surface`] reads them; [`objects`] tells which they are.
pub fn surfaces(engine: &NativeEngine) -> Result<Vec<Surface>, CommandError> {
    let snapshot = engine.snapshot();
    let file = engine.document();
    let known = named_objects(engine);
    let mut seen = HashSet::new();
    let mut out: Vec<Surface> = evaluated_meshes(&snapshot)
        .map_err(shim)?
        .into_iter()
        .filter(|mesh| {
            !mesh.triangles.is_empty()
                && engine
                    .object_entity_id(&mesh.name)
                    .is_none_or(|direct| direct == mesh.entity)
                && seen.insert(mesh.name.clone())
        })
        .filter_map(|mesh| {
            let object = *known.get(mesh.name.as_str())?;
            Some(Surface::from_evaluated(mesh, || Authored::of(file, object)))
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// What the scene knows about one object.
#[derive(Clone, Debug)]
pub struct ObjectInfo {
    /// The object's name.
    pub name: String,
    /// Blender's object type: `MESH`, `CAMERA`, `LIGHT`, `EMPTY`, `ARMATURE`, `CURVE`, ...
    pub kind: String,
    /// The name of the object's data-block, if it has one.
    pub data: Option<String>,
    /// The parent object's name.
    pub parent: Option<String>,
    /// The evaluated world matrix.
    pub matrix_world: M4,
    /// The authored local location.
    pub location: V3,
    /// The authored local Euler rotation, in radians. It is the object's rotation only in
    /// an Euler rotation mode, in that mode's axis order.
    pub rotation_euler: V3,
    /// The authored local scale.
    pub scale: V3,
    /// The object-space bounding box of the evaluated mesh (the base mesh for a mesh object
    /// outside the scene), or of an instance cloud's placed prototypes; `None` for an object
    /// without geometry.
    pub bounds_local: Option<(V3, V3)>,
    /// The world-space bounding box when it is not the `bounds_local` corners under
    /// `matrix_world` (an instance cloud's placed prototypes); `None` otherwise.
    pub world_bounds: Option<(V3, V3)>,
    /// Hidden in viewports.
    pub hide_viewport: bool,
    /// Hidden in renders.
    pub hide_render: bool,
    /// Takes part in a render: in the scene, not hidden from renders, and linked by a
    /// collection of the view layer that is neither excluded nor render-restricted.
    pub renders: bool,
    /// Whether the active scene holds the object: in its collections, or among its bases
    /// in a file from before collections. True when the file does not say.
    pub in_scene: bool,
    /// The collections that link the object directly; the scene's own is `Scene Collection`.
    pub collections: Vec<String>,
    /// The material of each slot; `None` for an empty slot.
    pub materials: Vec<Option<String>>,
}

impl ObjectInfo {
    /// The world-space bounding box of the transformed `bounds_local` corners, or an instance
    /// cloud's placed prototypes.
    pub fn bounds_world(&self) -> Option<(V3, V3)> {
        self.world_bounds.or_else(|| {
            let (min, max) = self.bounds_local?;
            aabb_of(&box_corners(min, max).map(|p| transform_point(&self.matrix_world, p)))
        })
    }

    /// The evaluated world location.
    pub fn location_world(&self) -> V3 {
        translation(&self.matrix_world)
    }
}

/// Entity names are stored as one length-prefixed string.
fn entity_name(snapshot: &Snapshot, entity: &Entity) -> Option<String> {
    let bytes = snapshot.bytes(entity.name)?;
    let text = bytes.get(8..)?;
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    (len == text.len())
        .then(|| std::str::from_utf8(text).ok().map(str::to_string))
        .flatten()
        .filter(|name| !name.is_empty())
}

fn entities_by_name(engine: &NativeEngine, snapshot: &Snapshot) -> HashMap<String, Entity> {
    let mut out = HashMap::new();
    for entity in ba_core::scene::entities(snapshot) {
        if let Some(name) = entity_name(snapshot, &entity)
            && engine
                .object_entity_id(&name)
                .is_none_or(|direct| direct == entity.id)
        {
            out.entry(name).or_insert(entity);
        }
    }
    out
}

fn active_scene<'a>(engine: &'a NativeEngine) -> Option<Value<'a>> {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
}

/// The addresses of the objects in the scene: those in its collection tree, or its bases in
/// a file from before collections. `None` when the file does not say (no scene, or a
/// collection that is a library placeholder); the engine then evaluates every object.
fn scene_members(scene: Option<Value<'_>>) -> Option<HashSet<u64>> {
    let scene = scene?;
    let mut out = HashSet::new();
    if scene.field("master_collection").is_none() {
        scene.field("base")?;
        out.extend(scene.list("base").map(|base| base.ptr("object")));
    } else {
        let mut pending = vec![scene.follow("master_collection")?];
        let mut visited = HashSet::new();
        while let Some(collection) = pending.pop() {
            if !visited.insert(collection.old()) {
                continue;
            }
            if collection.ty() != "Collection" {
                return None;
            }
            out.extend(collection.list("gobject").map(|link| link.ptr("ob")));
            // A child link that leads nowhere leaves the membership unknown, as the
            // engine's own evaluation treats it.
            for child in collection.list("children") {
                pending.push(child.follow("collection")?);
            }
        }
    }
    (!out.contains(&0)).then_some(out)
}

/// Where an object stands among those that share its name; the least stands for the name.
/// Several objects can carry one name (a local override and its linked reference, an object
/// outside the scene, two libraries). The engine evaluates the scene's, so that one comes
/// first, then a local one, then the first in the file.
fn name_rank(members: &Option<HashSet<u64>>, object: Value<'_>) -> (bool, bool) {
    (
        members
            .as_ref()
            .is_some_and(|members| !members.contains(&object.old())),
        object.ptr("id.lib") != 0,
    )
}

/// The address of the object each name stands for ([`name_rank`]).
fn named_objects(engine: &NativeEngine) -> HashMap<&str, u64> {
    let members = scene_members(active_scene(engine));
    let mut best: HashMap<&str, ((bool, bool), u64)> = HashMap::new();
    for object in engine.document().ids("OB") {
        let rank = name_rank(&members, object);
        let held = best.entry(object.id_name()).or_insert((rank, object.old()));
        if rank < held.0 {
            *held = (rank, object.old());
        }
    }
    best.into_iter()
        .map(|(name, (_, object))| (name, object))
        .collect()
}

/// The address of the object `name` stands for ([`name_rank`]); `None` for an unknown name.
pub(super) fn named_object(engine: &NativeEngine, name: &str) -> Option<u64> {
    let mut same = engine
        .document()
        .ids("OB")
        .filter(|object| object.id_name() == name);
    let first = same.next()?;
    let Some(second) = same.next() else {
        return Some(first.old());
    };
    let members = scene_members(active_scene(engine));
    [first, second]
        .into_iter()
        .chain(same)
        .min_by_key(|object| name_rank(&members, *object))
        .map(|object| object.old())
}

/// The names that more than one object of the active scene carries (of the file, when it
/// does not say which objects the scene holds). The engine evaluates each of them, and what
/// is read by such a name (a surface, a camera's evaluated optics) may be any one's.
pub fn shared_scene_names(engine: &NativeEngine) -> HashSet<String> {
    let members = scene_members(active_scene(engine));
    let mut seen = HashSet::new();
    engine
        .document()
        .ids("OB")
        .filter(|object| !name_rank(&members, *object).0)
        .map(|object| object.id_name())
        .filter(|name| !seen.insert(*name))
        .map(str::to_string)
        .collect()
}

/// One object per name, in the document's order: the object each name stands for.
pub fn objects_by_name(engine: &NativeEngine) -> Result<Vec<ObjectInfo>, CommandError> {
    let file = engine.document();
    let index = SceneIndex::new(engine);
    let named = named_objects(engine);
    Ok(file
        .objects()
        .filter(|object| named.get(object.name.as_str()) == Some(&object.old))
        .map(|object| object_info(file, &index, &object))
        .collect())
}

/// The names of the collections that link each object directly, the scene's own first.
fn collections_by_object(file: &Blend<'_>, scene: Option<Value<'_>>) -> HashMap<u64, Vec<String>> {
    let mut out: HashMap<u64, Vec<String>> = HashMap::new();
    let master = scene.and_then(|scene| scene.follow("master_collection"));
    let named = file
        .ids("GR")
        .map(|collection| (collection, collection.id_name()));
    for (collection, name) in master
        .map(|master| (master, "Scene Collection"))
        .into_iter()
        .chain(named)
    {
        for link in collection.list("gobject") {
            let names = out.entry(link.ptr("ob")).or_default();
            if names.last().is_none_or(|last| last != name) {
                names.push(name.to_string());
            }
        }
    }
    out
}

fn mat4_of(m: &ba_data_abi::blend::scene::Mat4) -> M4 {
    let mut out = identity();
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = f64::from(m[c][r]);
        }
    }
    out
}

/// What describing objects needs of the scene, gathered once.
struct SceneIndex {
    snapshot: Arc<Snapshot>,
    entities: HashMap<String, Entity>,
    /// `None` when the file does not say which objects the scene holds.
    members: Option<HashSet<u64>>,
    /// `None` when the file has no view layer to read.
    render_enabled: Option<HashSet<u64>>,
    collections: HashMap<u64, Vec<String>>,
}

const COLLECTION_HIDE_RENDER: i64 = 1 << 3;
const LAYER_COLLECTION_EXCLUDE: i64 = 1 << 4;

/// The objects of the view layer's collections that are enabled for render: a layer
/// collection's exclusion applies to itself only, a collection's render restriction to its
/// children too.
fn render_enabled(engine: &NativeEngine) -> Option<HashSet<u64>> {
    // The scene's own collection is the one the scene points at, whatever its flags say.
    let master = active_scene(engine)?.ptr("master_collection");
    let layer = engine.value(engine.view_layer().ok()?).ok()?;
    let mut enabled = HashSet::new();
    let mut seen = HashSet::new();
    let mut pending: Vec<_> = layer
        .list("layer_collections")
        .map(|node| (node, false))
        .collect();
    while let Some((node, restricted)) = pending.pop() {
        if !seen.insert(node.old()) {
            continue;
        }
        let Some(collection) = node.follow("collection") else {
            continue;
        };
        let restricted = restricted
            || (collection.old() != master && collection.int("flag") & COLLECTION_HIDE_RENDER != 0);
        if !restricted && node.int("flag") & LAYER_COLLECTION_EXCLUDE == 0 {
            enabled.extend(collection.list("gobject").map(|member| member.ptr("ob")));
        }
        pending.extend(
            node.list("layer_collections")
                .map(|child| (child, restricted)),
        );
    }
    Some(enabled)
}

impl SceneIndex {
    fn new(engine: &NativeEngine) -> Self {
        let (file, scene) = (engine.document(), active_scene(engine));
        let snapshot = engine.snapshot();
        Self {
            entities: entities_by_name(engine, &snapshot),
            snapshot,
            members: scene_members(scene),
            render_enabled: render_enabled(engine),
            collections: collections_by_object(file, scene),
        }
    }
}

/// The prototype name stored on an instance-cloud `PointCloud` datablock, when it is one.
fn instance_proto_name(file: &Blend<'_>, data_old: u64) -> Option<String> {
    let id = file.get(data_old)?;
    if id.ty() != "PointCloud" {
        return None;
    }
    let root = ["id.properties", "id_properties", "properties", "prop"]
        .into_iter()
        .find_map(|path| id.follow(path))?;
    if root.ty() != "IDProperty" || root.int("type") != 6 {
        return None;
    }
    for child in root.list("data.group") {
        if child.ty() != "IDProperty" || child.string("name") != NativeEngine::INSTANCE_PROTO_PROP {
            continue;
        }
        if child.int("type") != 0 || !matches!(child.int("subtype"), 0 | 1) {
            return None;
        }
        let len = usize::try_from(child.int("len")).ok()?;
        if len == 0 {
            return Some(String::new());
        }
        let bytes = child.data("data.pointer")?.get(..len)?;
        let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
        return std::str::from_utf8(&bytes[..end]).ok().map(str::to_owned);
    }
    None
}

/// Bounds computed for an instance cloud: `Empty` for an instance cloud with no placed
/// instances (or missing prototype/axis data), `Bounds` otherwise.
enum CloudBounds {
    Empty,
    Bounds { local: (V3, V3), world: (V3, V3) },
}

/// Local-space and world-space bounds of an instance cloud's placed prototypes. Each of the
/// prototype's 8 local-bound corners is transformed by every instance TRS and then by the
/// cloud object's evaluated world matrix. `None` when the object is not an instance cloud.
fn instance_cloud_bounds(
    file: &Blend<'_>,
    data_old: u64,
    proto_bounds: Option<(V3, V3)>,
    matrix_world: &M4,
) -> Option<CloudBounds> {
    if instance_proto_name(file, data_old)?.is_empty() {
        return None;
    }
    let Some((min, max)) = proto_bounds else {
        return Some(CloudBounds::Empty);
    };
    let Some(cloud) = read_pointcloud_data(file, data_old) else {
        return Some(CloudBounds::Empty);
    };
    let axis = |wanted: &str| {
        cloud.attrs.iter().find_map(|(name, values)| {
            if name == wanted
                && let PointAttrValues::Float3(values) = values
            {
                Some(values.as_slice())
            } else {
                None
            }
        })
    };
    let (Some(xs), Some(ys), Some(zs)) = (
        axis(".baku_inst_x"),
        axis(".baku_inst_y"),
        axis(".baku_inst_z"),
    ) else {
        return Some(CloudBounds::Empty);
    };
    let count = cloud
        .positions
        .len()
        .min(xs.len())
        .min(ys.len())
        .min(zs.len());
    if count == 0 {
        return Some(CloudBounds::Empty);
    }
    let corners = box_corners(min, max);
    let mut local_min = [f64::INFINITY; 3];
    let mut local_max = [f64::NEG_INFINITY; 3];
    let mut world_min = [f64::INFINITY; 3];
    let mut world_max = [f64::NEG_INFINITY; 3];
    for (((position, x), y), z) in cloud.positions.iter().zip(xs).zip(ys).zip(zs) {
        // PointCloud stores the instance's row-major 3x4 affine as position + 3 basis columns.
        let affine: Affine = [
            x[0], y[0], z[0], position[0],
            x[1], y[1], z[1], position[1],
            x[2], y[2], z[2], position[2],
        ];
        let instance = from_affine(&affine);
        for corner in corners {
            let local = transform_point(&instance, corner);
            let world = transform_point(matrix_world, local);
            for (axis, value) in local.into_iter().enumerate() {
                local_min[axis] = local_min[axis].min(value);
                local_max[axis] = local_max[axis].max(value);
            }
            for (axis, value) in world.into_iter().enumerate() {
                world_min[axis] = world_min[axis].min(value);
                world_max[axis] = world_max[axis].max(value);
            }
        }
    }
    Some(CloudBounds::Bounds {
        local: (local_min, local_max),
        world: (world_min, world_max),
    })
}

fn object_info(
    file: &Blend<'_>,
    index: &SceneIndex,
    object: &ba_data_abi::blend::scene::Object,
) -> ObjectInfo {
    let in_scene = index
        .members
        .as_ref()
        .is_none_or(|members| members.contains(&object.old));
    let entity = index.entities.get(&object.name).filter(|_| in_scene);
    let evaluated_bounds = entity
        .and_then(|entity| index.snapshot.mesh_view(entity.geometry))
        .and_then(|view| {
            let points: Vec<V3> = (0..view.positions.len())
                .filter_map(|i| view.position(i))
                .map(v3)
                .collect();
            aabb_of(&points)
        });
    let base_bounds = || {
        let mesh = file.mesh(object.data).ok()?;
        let points: Vec<V3> = mesh.positions.iter().map(|&p| v3(p)).collect();
        aabb_of(&points)
    };
    let matrix_world = entity.map_or_else(
        || mat4_of(&object.matrix_world),
        |entity| {
            entity_matrix(&entity.transform, entity.visibility, entity.flags, || {
                Authored::of(file, object.old)
            })
        },
    );
    // For an instance cloud, `evaluated_bounds` comes from the prototype mesh geometry the
    // cloud entity references; the placements live in the PointCloud datablock.
    let cloud_bounds = if object.kind == "POINTCLOUD" {
        instance_cloud_bounds(file, object.data, evaluated_bounds, &matrix_world)
    } else {
        None
    };
    let (bounds_local, world_bounds) = match cloud_bounds {
        Some(CloudBounds::Bounds { local, world }) => (Some(local), Some(world)),
        Some(CloudBounds::Empty) => (None, None),
        None => (
            evaluated_bounds
                .or_else(|| (object.kind == "MESH" && entity.is_none()).then(base_bounds)?),
            None,
        ),
    };
    ObjectInfo {
        name: object.name.clone(),
        kind: object.kind.clone(),
        data: object.data_name.clone().filter(|name| !name.is_empty()),
        parent: object
            .parent
            .and_then(|old| file.get(old))
            .map(|parent| parent.id_name().to_string()),
        matrix_world,
        location: v3(object.loc),
        rotation_euler: v3(object.rot),
        scale: v3(object.scale),
        bounds_local,
        world_bounds,
        hide_viewport: object.hide_viewport,
        hide_render: object.hide_render,
        renders: in_scene
            && !object.hide_render
            && index
                .render_enabled
                .as_ref()
                .is_none_or(|enabled| enabled.contains(&object.old)),
        in_scene,
        collections: index
            .collections
            .get(&object.old)
            .cloned()
            .unwrap_or_default(),
        materials: object
            .material_slots
            .iter()
            .map(|slot| (slot.material != 0 && !slot.name.is_empty()).then(|| slot.name.clone()))
            .collect(),
    }
}

/// Every object in the file, in the document's order. Names can repeat: [`object`] and
/// [`objects_by_name`] say which object a name stands for.
pub fn objects(engine: &NativeEngine) -> Result<Vec<ObjectInfo>, CommandError> {
    let file = engine.document();
    let index = SceneIndex::new(engine);
    Ok(file
        .objects()
        .map(|object| object_info(file, &index, &object))
        .collect())
}

/// The object `name` stands for, or `NotFound`. Each call reads the whole scene's
/// structure: use [`objects`] to describe many.
pub fn object(engine: &NativeEngine, name: &str) -> Result<ObjectInfo, CommandError> {
    let handle = author::object_handle(engine, name)?;
    let file = engine.document();
    let object = file
        .object(handle.old())
        .ok_or_else(|| object_missing(name))?;
    Ok(object_info(file, &SceneIndex::new(engine), &object))
}

/// Which side of the frame the sensor size applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorFit {
    /// The wider side of the frame.
    Auto,
    /// The frame's width.
    Horizontal,
    /// The frame's height.
    Vertical,
}

impl SensorFit {
    /// Blender's name for the mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Horizontal => "HORIZONTAL",
            Self::Vertical => "VERTICAL",
        }
    }
}

/// A camera object as it projects the scene at the current frame.
#[derive(Clone, Debug)]
pub struct CameraView {
    /// The camera object's name.
    pub name: String,
    /// The evaluated world matrix. Change it through [`CameraView::with_matrix`] so that
    /// `view` follows.
    pub matrix_world: M4,
    /// World to camera space: the inverse of `matrix_world` with unit-length axes, since a
    /// camera's scale does not change what it sees. The camera looks down its -Z axis.
    pub view: M4,
    /// The camera data's type: `PERSP`, `ORTHO`, `PANO` or `CUSTOM`.
    pub kind: String,
    /// False for an orthographic camera.
    pub perspective: bool,
    /// Focal length in millimetres.
    pub lens_mm: f64,
    /// Sensor width in millimetres.
    pub sensor_x_mm: f64,
    /// Sensor height in millimetres; it applies only to a vertical sensor fit.
    pub sensor_y_mm: f64,
    /// Which side of the frame the sensor size spans.
    pub sensor_fit: SensorFit,
    /// Horizontal lens shift, in units of the fitted frame side.
    pub shift_x: f64,
    /// Vertical lens shift, in units of the fitted frame side.
    pub shift_y: f64,
    /// Near clipping distance.
    pub clip_start: f64,
    /// Far clipping distance.
    pub clip_end: f64,
    /// Size of the fitted frame side of an orthographic camera, in scene units.
    pub ortho_scale: f64,
    /// Render width and height in pixels after the resolution percentage.
    pub resolution: [u32; 2],
    /// Render width and height at 100 percent, which decide the frame's aspect ratio.
    pub resolution_base: [u32; 2],
    /// Pixel aspect ratio x and y.
    pub pixel_aspect: [f64; 2],
}

impl CameraView {
    /// The view plane as xmin, xmax, ymin, ymax in camera space: at depth 1 for a perspective
    /// camera, in scene units for an orthographic one. This is Blender's
    /// `BKE_camera_params_compute_viewplane`: AUTO fit follows the wider side of the
    /// pixel-aspect-corrected frame, the sensor height applies only to VERTICAL fit, and the
    /// shift is in units of the fitted side.
    pub fn view_plane(&self) -> [f64; 4] {
        let aspect_x = f64::from(self.resolution_base[0]) * self.pixel_aspect[0];
        let aspect_y = f64::from(self.resolution_base[1]) * self.pixel_aspect[1];
        let horizontal = match self.sensor_fit {
            SensorFit::Horizontal => true,
            SensorFit::Vertical => false,
            SensorFit::Auto => aspect_x >= aspect_y,
        };
        let sensor = if self.sensor_fit == SensorFit::Vertical {
            self.sensor_y_mm
        } else {
            self.sensor_x_mm
        };
        let size = if self.perspective {
            sensor / self.lens_mm.max(1e-9)
        } else {
            self.ortho_scale
        };
        let (half_x, half_y) = if horizontal {
            (0.5 * size, 0.5 * size * aspect_y / aspect_x)
        } else {
            (0.5 * size * aspect_x / aspect_y, 0.5 * size)
        };
        let (sx, sy) = (self.shift_x * size, self.shift_y * size);
        [sx - half_x, sx + half_x, sy - half_y, sy + half_y]
    }

    /// A world point in camera space (x right, y up, the view along -z).
    pub fn to_camera(&self, p: V3) -> V3 {
        transform_point(&self.view, p)
    }

    /// A world point in the frame: `u` and `v` run 0..1 from the bottom-left corner (values
    /// outside are off-frame) and the third value is the depth along the view axis. `None`
    /// for a point at or behind a perspective camera; an orthographic camera projects every
    /// point, with a negative depth behind it.
    pub fn project(&self, p: V3) -> Option<[f64; 3]> {
        let c = self.to_camera(p);
        let depth = -c[2];
        let (rx, ry) = if self.perspective {
            if depth <= 1e-9 {
                return None;
            }
            (c[0] / depth, c[1] / depth)
        } else {
            (c[0], c[1])
        };
        let [x0, x1, y0, y1] = self.view_plane();
        Some([(rx - x0) / (x1 - x0), (ry - y0) / (y1 - y0), depth])
    }

    /// The world-space ray through frame position (`u`, `v`): its origin (the camera for a
    /// perspective view, a point on the camera plane for an orthographic one) and its unit
    /// direction.
    pub fn ray(&self, u: f64, v: f64) -> (V3, V3) {
        let [x0, x1, y0, y1] = self.view_plane();
        let (x, y) = (x0 + u * (x1 - x0), y0 + v * (y1 - y0));
        let pose = normalized_axes(&self.matrix_world);
        if self.perspective {
            (
                translation(&pose),
                normalize(transform_dir(&pose, [x, y, -1.0])),
            )
        } else {
            (transform_point(&pose, [x, y, 0.0]), self.forward())
        }
    }

    /// The camera's world location.
    pub fn location(&self) -> V3 {
        translation(&self.matrix_world)
    }

    /// The unit world direction the camera looks along.
    pub fn forward(&self) -> V3 {
        scale(normalize(column(&self.matrix_world, 2)), -1.0)
    }

    /// The same camera with another world matrix.
    pub fn with_matrix(&self, matrix_world: M4) -> Self {
        Self {
            view: invert(&normalized_axes(&matrix_world)).unwrap_or_else(identity),
            matrix_world,
            ..self.clone()
        }
    }

    /// The same camera at `location`, rotation and scale unchanged.
    pub fn moved_to(&self, location: V3) -> Self {
        self.with_matrix(with_translation(&self.matrix_world, location))
    }

    /// The same camera moved by `offset` in world space.
    pub fn moved_by(&self, offset: V3) -> Self {
        self.moved_to(add(self.location(), offset))
    }

    /// The same camera with every projected offset from the principal point scaled by `k`:
    /// the focal length times `k`, or the orthographic scale divided by `k`.
    pub fn zoomed(&self, k: f64) -> Self {
        Self {
            lens_mm: if self.perspective {
                self.lens_mm * k
            } else {
                self.lens_mm
            },
            ortho_scale: if self.perspective {
                self.ortho_scale
            } else {
                self.ortho_scale / k
            },
            ..self.clone()
        }
    }
}

/// The view of the camera object named `name`, or of the scene's camera without a name.
/// `NotFound` when the scene has no camera or the name is unknown; `ValidationError` when the
/// named object is not a camera.
pub fn camera(engine: &NativeEngine, name: Option<&str>) -> Result<CameraView, CommandError> {
    let file = engine.document();
    let scene = active_scene(engine);
    let object = match name {
        Some(name) => {
            let object = named_object(engine, name).ok_or_else(|| {
                not_found(format!("Camera '{name}' not found"))
                    .with_hint("Pass an existing camera object in 'camera' (scene.inspect lists objects), or omit it to use the scene camera.")
                    .with_details(serde_json::json!({"camera": name}))
            })?;
            file.object(object)
        }
        None => scene.and_then(|scene| file.object(scene.ptr("camera"))),
    }
    .ok_or_else(|| {
        not_found("Scene has no active camera").with_hint("Pass 'camera', or name the camera object.")
    })?;
    let data = file
        .cameras()
        .find(|data| object.kind == "CAMERA" && data.old == object.data)
        .ok_or_else(|| {
            validation(format!(
                "Object '{}' is a {} object, not a camera",
                object.name, object.kind
            ))
            .with_hint("Pass a camera object, or omit 'camera' to use the scene camera.")
        })?;
    let snapshot = engine.snapshot();
    // A camera outside the scene has no entity; one of its name belongs to another object.
    let in_scene = scene_members(scene).is_none_or(|members| members.contains(&object.old));
    let entity = entities_by_name(engine, &snapshot)
        .remove(&object.name)
        .filter(|_| in_scene);
    let evaluated = entity
        .as_ref()
        .and_then(|entity| snapshot.camera(entity.id));
    let matrix_world = entity.as_ref().map_or_else(
        || mat4_of(&object.matrix_world),
        |entity| {
            entity_matrix(&entity.transform, entity.visibility, entity.flags, || {
                Authored::of(file, object.old)
            })
        },
    );
    let render = |key: &str| scene.map_or(0, |scene| scene.int(key));
    let base = [
        render("r.xsch").clamp(1, i64::from(u32::MAX)) as u32,
        render("r.ysch").clamp(1, i64::from(u32::MAX)) as u32,
    ];
    let percent = render("r.size");
    let aspect = |key: &str| {
        scene
            .map(|scene| f64::from(scene.float(key)))
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(1.0)
    };
    // Animated optics are in the evaluated record; the document has the authored values.
    let optics = |evaluated: Option<f32>, authored: f32| f64::from(evaluated.unwrap_or(authored));
    let view = CameraView {
        name: object.name.clone(),
        matrix_world,
        view: identity(),
        kind: data.kind.clone(),
        perspective: evaluated
            .as_ref()
            .map_or(!data.is_ortho(), |camera| camera.projection != 2),
        lens_mm: optics(evaluated.as_ref().map(|c| c.lens_mm), data.lens),
        sensor_x_mm: optics(evaluated.as_ref().map(|c| c.sensor_x_mm), data.sensor_x),
        sensor_y_mm: optics(evaluated.as_ref().map(|c| c.sensor_y_mm), data.sensor_y),
        sensor_fit: match evaluated.as_ref().map(|c| c.fit) {
            Some(1) => SensorFit::Horizontal,
            Some(2) => SensorFit::Vertical,
            Some(_) => SensorFit::Auto,
            None => match data.sensor_fit.as_str() {
                "HORIZONTAL" => SensorFit::Horizontal,
                "VERTICAL" => SensorFit::Vertical,
                _ => SensorFit::Auto,
            },
        },
        shift_x: optics(evaluated.as_ref().map(|c| c.shift_x), data.shift_x),
        shift_y: optics(evaluated.as_ref().map(|c| c.shift_y), data.shift_y),
        clip_start: optics(evaluated.as_ref().map(|c| c.near), data.clip_start),
        clip_end: optics(evaluated.as_ref().map(|c| c.far), data.clip_end),
        ortho_scale: optics(evaluated.as_ref().map(|c| c.ortho_scale), data.ortho_scale),
        resolution: base.map(|side| render_side(side, percent)),
        resolution_base: base,
        pixel_aspect: [aspect("r.xasp"), aspect("r.yasp")],
    };
    Ok(view.with_matrix(matrix_world))
}

/// The scene's current frame.
pub fn scene_frame(engine: &NativeEngine) -> i32 {
    engine.frame()
}

/// A render side of `side` pixels at `percent`; a percentage that is not positive counts as
/// the whole. The document's integers can be any: they are widened before they multiply,
/// and the product is brought into the pixel range before it narrows.
fn render_side(side: u32, percent: i64) -> u32 {
    let percent = u128::try_from(percent)
        .ok()
        .filter(|&percent| percent > 0)
        .unwrap_or(100);
    let pixels = (u128::from(side) * percent / 100).clamp(1, u128::from(u32::MAX));
    u32::try_from(pixels).unwrap_or(u32::MAX)
}

/// A document integer as a frame number: the nearest `i32` when it is beyond the type.
fn frame_number(value: i64) -> i32 {
    i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
}

/// The scene's first and last frame.
pub fn frame_range(engine: &NativeEngine) -> (i32, i32) {
    active_scene(engine).map_or((1, 1), |scene| {
        (
            frame_number(scene.int("r.sfra")),
            frame_number(scene.int("r.efra")),
        )
    })
}

/// Whether the scene is evaluated at exactly `frame` already.
fn is_at(engine: &NativeEngine, frame: i32) -> bool {
    engine.frame() == frame
        && active_scene(engine).is_none_or(|scene| scene.float("r.subframe") == 0.0)
}

/// Runs `read` on a private copy of the session and drops the copy, also when `read` fails
/// or unwinds: frames it seeks never reach the scene, its revisions, anything subscribed to
/// it or its renderer.
fn on_scratch<T>(
    engine: &mut NativeEngine,
    read: impl FnOnce(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let mut out = None;
    // An error is how a transaction discards its candidate.
    let _ = engine.transaction(|scratch| -> Result<(), ShimError> {
        out = Some(read(scratch));
        Err(ShimError::invalid("read-only"))
    });
    out.unwrap_or_else(|| {
        Err(CommandError::new(
            ErrorCode::InternalError,
            "the session could not be copied for a read",
        ))
    })
}

/// Runs `f` with the scene evaluated at `frame`. The frame is sought on a private copy, so
/// the scene itself stays as it is: nothing is published and nothing has to be put back.
/// Without a frame, or at the frame the scene is at, `f` sees the scene itself.
pub fn at_frame<T>(
    engine: &mut NativeEngine,
    frame: Option<i32>,
    f: impl FnOnce(&NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let Some(frame) = frame.filter(|&frame| !is_at(engine, frame)) else {
        return f(engine);
    };
    on_scratch(engine, |scratch| {
        scratch.frame_set(frame).map_err(shim)?;
        f(scratch)
    })
}

/// Runs `f` at each of `frames` in turn, stopping at the first failure. As [`at_frame`],
/// the frames are sought on a private copy and the scene itself stays as it is.
pub fn at_frames(
    engine: &mut NativeEngine,
    frames: &[i32],
    mut f: impl FnMut(&NativeEngine, i32) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    if frames.iter().all(|&frame| is_at(engine, frame)) {
        return frames.iter().try_for_each(|&frame| f(engine, frame));
    }
    on_scratch(engine, |scratch| {
        for &frame in frames {
            if !is_at(scratch, frame) {
                scratch.frame_set(frame).map_err(shim)?;
            }
            f(scratch, frame)?;
        }
        Ok(())
    })
}

/// As [`at_frames`], with every object of `show` that is hidden from both viewports and
/// renders shown for the read. Such an object is otherwise kept as its base mesh, without
/// its modifiers; showing it happens on the private copy too.
pub fn at_frames_showing(
    engine: &mut NativeEngine,
    frames: &[i32],
    show: &[String],
    mut f: impl FnMut(&NativeEngine, i32) -> Result<(), CommandError>,
) -> Result<(), CommandError> {
    let disabled = disabled(engine, show);
    if disabled.is_empty() {
        return at_frames(engine, frames, f);
    }
    on_scratch(engine, |scratch| {
        enable(scratch, &disabled);
        for &frame in frames {
            if !is_at(scratch, frame) {
                scratch.frame_set(frame).map_err(shim)?;
            }
            f(scratch, frame)?;
        }
        Ok(())
    })
}

/// Runs `f` on the scene exactly as it stands, its frame and subframe included, with every
/// object of `show` that is hidden from both viewports and renders shown for the read, as
/// [`at_frames_showing`] shows it. Nothing is sought; without such an object `f` sees the
/// scene itself.
pub fn as_it_stands_showing<T>(
    engine: &mut NativeEngine,
    show: &[String],
    f: impl FnOnce(&NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let disabled = disabled(engine, show);
    if disabled.is_empty() {
        return f(engine);
    }
    on_scratch(engine, |scratch| {
        enable(scratch, &disabled);
        f(scratch)
    })
}

/// The objects of `names` that are hidden from both viewports and renders.
fn disabled(engine: &NativeEngine, names: &[String]) -> Vec<author::Handle> {
    let file = engine.document();
    names
        .iter()
        .filter_map(|name| author::object_handle(engine, name).ok())
        .filter(|handle| {
            file.object(handle.old())
                .is_some_and(|object| object.hide_viewport && object.hide_render)
        })
        .collect()
}

/// Shows `objects` in viewports, which has the engine evaluate them again.
fn enable(scratch: &mut NativeEngine, objects: &[author::Handle]) {
    for &object in objects {
        // A linked or driven flag cannot be cleared: that object stays its base mesh.
        let _ = scratch.set_json(object, "hide_viewport", serde_json::json!(false));
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::{distance, mat_mul};
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;
    use serde_json::json;

    #[test]
    fn a_disabled_object_is_evaluated_when_shown_for_a_read() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        h.engine
            .set_json(cube, "hide_viewport", json!(true))
            .unwrap();
        h.engine.set_json(cube, "hide_render", json!(true)).unwrap();
        let before = h.engine.document().as_bytes().to_vec();
        let revision = h.engine.snapshot().revision();
        assert_eq!(surface(&h.engine, "Cube").unwrap().triangles.len(), 12);
        let frame = h.engine.frame();
        let mut seen = 0;
        at_frames_showing(
            &mut h.engine,
            &[frame],
            &["Cube".to_string()],
            |engine, _| {
                seen = surface(engine, "Cube")?.triangles.len();
                Ok(())
            },
        )
        .unwrap();
        assert!(seen > 12, "modifiers were not evaluated: {seen} triangles");
        assert!(h.engine.document().as_bytes() == before.as_slice());
        assert_eq!(h.engine.snapshot().revision(), revision);
        assert!(!object(&h.engine, "Cube").unwrap().renders);
    }

    #[test]
    fn a_collection_hidden_from_renders_takes_its_objects_out() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let helpers = h
            .engine
            .create(ba_core::dom::Kind::Collection, "Helpers")
            .unwrap();
        h.engine.link_child(scene, helpers).unwrap();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine.link_object(helpers, cube).unwrap();
        h.engine.unlink_object(scene, cube).unwrap();
        assert!(object(&h.engine, "Cube").unwrap().renders);
        h.engine
            .set_json(helpers, "hide_render", json!(true))
            .unwrap();
        let cube = object(&h.engine, "Cube").unwrap();
        assert!(cube.in_scene && !cube.hide_render && !cube.renders);
    }

    #[test]
    fn the_factory_objects_all_render() {
        let h = Harness::factory();
        for info in objects(&h.engine).unwrap() {
            assert!(info.renders, "{} should render", info.name);
        }
    }

    #[test]
    fn factory_cube_surface() {
        let h = Harness::factory();
        let cube = surface(&h.engine, "Cube").unwrap();
        assert_eq!(cube.name, "Cube");
        assert_eq!(cube.triangles.len(), 12);
        assert_eq!(cube.aabb().unwrap(), ([-1.0; 3], [1.0; 3]));
        assert!((cube.area() - 24.0).abs() < 1e-9);
        assert!((cube.volume() - 8.0).abs() < 1e-9);
        assert_eq!(cube.positions, cube.local_positions);
        assert_eq!(cube.tri_material.len(), 12);
        assert!(cube.uvs.is_empty() || cube.uvs.len() == 36);
        let per = if cube.corner_normals {
            36
        } else {
            cube.positions.len()
        };
        assert!(cube.normals.is_empty() || cube.normals.len() == per);
        for i in 0..12 {
            let centre = scale(
                cube.tri(i).iter().fold([0.0; 3], |sum, p| add(sum, *p)),
                1.0 / 3.0,
            );
            assert!(dot(cube.tri_normal(i), centre) > 0.0, "inward triangle {i}");
        }
        let bvh = cube.bvh();
        assert_eq!(bvh.len(), 12);
        assert_eq!(bvh.bounds(), cube.aabb());

        let names: Vec<String> = surfaces(&h.engine)
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, ["Cube"]);
    }

    #[test]
    fn surfaces_are_evaluated() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let smooth = surface(&h.engine, "Cube").unwrap();
        assert!(smooth.triangles.len() > 12, "{}", smooth.triangles.len());
        let (min, max) = smooth.aabb().unwrap();
        assert!(min[0] > -1.0 && max[0] < 1.0 && max[0] > 0.5);
        assert!(smooth.volume() > 2.0 && smooth.volume() < 8.0);
        assert_eq!(smooth.uvs.len() % 3, 0);
        assert!(smooth.uvs.is_empty() || smooth.uvs.len() == 3 * smooth.triangles.len());
        let per = if smooth.corner_normals {
            3 * smooth.triangles.len()
        } else {
            smooth.positions.len()
        };
        assert!(smooth.normals.is_empty() || smooth.normals.len() == per);
        assert_eq!(smooth.tri_material.len(), smooth.triangles.len());
        assert_eq!(
            surfaces(&h.engine).unwrap()[0].triangles.len(),
            smooth.triangles.len()
        );
        assert_eq!(
            author::read_mesh(&h.engine, "Cube")
                .unwrap()
                .positions
                .len(),
            8
        );
        let bounds = object(&h.engine, "Cube").unwrap().bounds_local.unwrap();
        assert!(distance(bounds.0, min) < 1e-12 && distance(bounds.1, max) < 1e-12);
    }

    #[test]
    fn hidden_mirrored_and_collapsed_objects() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        for flag in ["hide_render", "hide_viewport"] {
            h.engine.set_json(cube, flag, json!(true)).unwrap();
        }
        let hidden = object(&h.engine, "Cube").unwrap();
        assert!(hidden.hide_render && hidden.hide_viewport);
        assert_eq!(surfaces(&h.engine).unwrap().len(), 1);
        assert_eq!(
            surface(&h.engine, "Cube").unwrap().aabb().unwrap(),
            ([-1.0; 3], [1.0; 3])
        );

        let place = |engine: &mut NativeEngine, size: V3| {
            author::set_transform(engine, "Cube", Some([1.0, 2.0, 3.0]), None, Some(size)).unwrap();
            surface(engine, "Cube").unwrap()
        };
        let mirrored = place(&mut h.engine, [-2.0, 1.0, 1.0]);
        assert!(mirrored.mirrored());
        assert_eq!(
            mirrored.aabb().unwrap(),
            ([-1.0, 1.0, 2.0], [3.0, 3.0, 4.0])
        );
        assert!((mirrored.volume() - 16.0).abs() < 1e-9);
        for i in 0..12 {
            let centre = scale(
                mirrored.tri(i).iter().fold([0.0; 3], |sum, p| add(sum, *p)),
                1.0 / 3.0,
            );
            assert!(dot(mirrored.tri_normal(i), sub(centre, [1.0, 2.0, 3.0])) > 0.0);
        }

        // A zero scale collapses the surface instead of leaving it at full size.
        let flat = place(&mut h.engine, [1.0, 1.0, 0.0]);
        assert_eq!(flat.aabb().unwrap(), ([0.0, 1.0, 3.0], [2.0, 3.0, 3.0]));
        assert!((flat.area() - 8.0).abs() < 1e-9);
        let point = place(&mut h.engine, [0.0; 3]);
        assert_eq!(point.aabb().unwrap(), ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]));
        assert_eq!(point.area(), 0.0);
        assert!(point.bvh().is_empty());
        let info = object(&h.engine, "Cube").unwrap();
        assert_eq!(
            info.bounds_world(),
            Some(([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]))
        );
        assert_eq!(surfaces(&h.engine).unwrap()[0].area(), 0.0);
    }

    #[test]
    fn surface_errors() {
        let h = Harness::factory();
        let missing = surface(&h.engine, "Nope").unwrap_err();
        assert_eq!(missing.code, ErrorCode::NotFound);
        assert_eq!(missing.message, "Object 'Nope' not found");
        let camera = surface(&h.engine, "Camera").unwrap_err();
        assert_eq!(camera.code, ErrorCode::ValidationError);
        assert_eq!(camera.message, "Object 'Camera' has no mesh geometry");
        assert!(surfaces(&Harness::empty().engine).unwrap().is_empty());
    }

    #[test]
    fn factory_objects() {
        let h = Harness::factory();
        let all = objects(&h.engine).unwrap();
        let kind = |name: &str| all.iter().find(|o| o.name == name).map(|o| o.kind.as_str());
        assert_eq!(all.len(), 3);
        assert_eq!(kind("Cube"), Some("MESH"));
        assert_eq!(kind("Camera"), Some("CAMERA"));
        assert_eq!(kind("Light"), Some("LIGHT"));

        let cube = object(&h.engine, "Cube").unwrap();
        assert_eq!(cube.data.as_deref(), Some("Cube"));
        assert_eq!(cube.parent, None);
        assert_eq!(cube.bounds_local, Some(([-1.0; 3], [1.0; 3])));
        assert_eq!(cube.bounds_world(), Some(([-1.0; 3], [1.0; 3])));
        assert_eq!(cube.matrix_world, identity());
        assert!(cube.in_scene && !cube.hide_viewport && !cube.hide_render);
        assert!(!cube.collections.is_empty(), "{:?}", cube.collections);
        assert_eq!(cube.scale, [1.0; 3]);

        let camera = object(&h.engine, "Camera").unwrap();
        assert_eq!(camera.bounds_local, None);
        assert!(distance(camera.location_world(), camera.location) < 1e-6);
        assert!(length(camera.location) > 1.0);
        assert_eq!(
            object(&h.engine, "Nope").unwrap_err().code,
            ErrorCode::NotFound
        );
    }

    #[test]
    fn parented_objects_report_evaluated_matrices() {
        let mut h = Harness::factory();
        let child = author::create_mesh_object(
            &mut h.engine,
            "Child",
            &author::cube(0.5),
            Some([0.0, 0.0, 2.0]),
        )
        .unwrap();
        let (child_handle, parent) = (
            author::object_handle(&h.engine, &child).unwrap(),
            author::object_handle(&h.engine, "Cube").unwrap(),
        );
        h.engine
            .set_ptr(child_handle, "parent", Some(parent))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        let info = object(&h.engine, &child).unwrap();
        assert_eq!(info.parent.as_deref(), Some("Cube"));
        assert_eq!(info.location, [0.0, 0.0, 2.0]);
        assert!(distance(info.location_world(), [10.0, 0.0, 2.0]) < 1e-6);
        let (min, max) = surface(&h.engine, &child).unwrap().aabb().unwrap();
        assert!(distance(min, [9.5, -0.5, 1.5]) < 1e-6 && distance(max, [10.5, 0.5, 2.5]) < 1e-6);
    }

    fn add_instance_cloud(engine: &mut NativeEngine, name: &str, transforms: &[[f32; 12]]) {
        let cloud = engine.create(ba_core::dom::Kind::PointCloud, name).unwrap();
        engine
            .instance_cloud_upload(cloud, "Cube", Some("Cube"), transforms)
            .unwrap();
        let _ = engine.create_object(name, Some(cloud)).unwrap();
    }

    #[test]
    fn instance_cloud_bounds_follow_instances_and_world_matrix() {
        let mut h = Harness::factory();
        // 45-degree instance rotation under a 45-degree cloud rotation: exact placed bounds
        // are the unit cube [-1,1]^3; a local-AABB round trip would inflate them to ~±2.
        let angle = std::f32::consts::FRAC_PI_4;
        let (sin, cos) = angle.sin_cos();
        let rotated = [
            cos, -sin, 0.0, 0.0,
            sin, cos, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ];
        add_instance_cloud(&mut h.engine, "Cloud", &[rotated]);
        author::set_transform(
            &mut h.engine,
            "Cloud",
            None,
            Some([0.0, 0.0, f64::from(angle)]),
            None,
        )
        .unwrap();
        let info = object(&h.engine, "Cloud").unwrap();
        let (lo, hi) = info.bounds_world().unwrap();
        for (low, high) in lo.into_iter().zip(hi) {
            assert!((low + 1.0).abs() < 1e-5, "{lo:?}");
            assert!((high - 1.0).abs() < 1e-5, "{hi:?}");
        }
        // Negative X scale and translation: image of [-1,1]^3 is x in [2,6], y/z in [-1,1].
        let mirrored = [-2.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        add_instance_cloud(&mut h.engine, "Mirror", &[mirrored]);
        let mirror = object(&h.engine, "Mirror").unwrap();
        let (lo, hi) = mirror.bounds_world().unwrap();
        assert!((lo[0] - 2.0).abs() < 1e-5 && (hi[0] - 6.0).abs() < 1e-5);
        assert!((lo[1] + 1.0).abs() < 1e-5 && (hi[1] - 1.0).abs() < 1e-5);
        // Empty instance list has no extent.
        add_instance_cloud(&mut h.engine, "EmptyCloud", &[]);
        let empty = object(&h.engine, "EmptyCloud").unwrap();
        assert_eq!(empty.bounds_local, None);
        assert_eq!(empty.bounds_world(), None);
    }

    #[test]
    fn scene_camera_projects() {
        let h = Harness::factory();
        let cam = camera(&h.engine, None).unwrap();
        assert_eq!(cam.name, "Camera");
        assert!(cam.perspective);
        assert_eq!(cam.kind, "PERSP");
        assert_eq!(cam.resolution_base, [1920, 1080]);
        assert_eq!(cam.pixel_aspect, [1.0, 1.0]);
        assert!((cam.lens_mm - 50.0).abs() < 1e-6 && (cam.sensor_x_mm - 36.0).abs() < 1e-6);

        let [x0, x1, y0, y1] = cam.view_plane();
        assert!((x1 - 0.36).abs() < 1e-6 && (x0 + 0.36).abs() < 1e-6);
        assert!((y1 - 0.36 * 1080.0 / 1920.0).abs() < 1e-6 && (y0 + y1).abs() < 1e-12);

        let [u, v, depth] = cam.project([0.0; 3]).unwrap();
        assert!(
            (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
            "{u} {v}"
        );
        assert!((depth - dot(sub([0.0; 3], cam.location()), cam.forward())).abs() < 1e-9);
        let behind = add(cam.location(), scale(cam.forward(), -5.0));
        assert_eq!(cam.project(behind), None);

        // A ray through a frame position projects back onto it.
        for (u, v) in [(0.5, 0.5), (0.0, 0.0), (1.0, 0.25), (0.3, 0.9)] {
            let (origin, direction) = cam.ray(u, v);
            assert!((length(direction) - 1.0).abs() < 1e-12);
            let [pu, pv, depth] = cam.project(add(origin, scale(direction, 7.0))).unwrap();
            assert!((pu - u).abs() < 1e-9 && (pv - v).abs() < 1e-9 && depth > 0.0);
        }
        assert!(distance(cam.ray(0.5, 0.5).1, cam.forward()) < 1e-9);

        let same = camera(&h.engine, Some("Camera")).unwrap();
        assert_eq!(same.matrix_world, cam.matrix_world);
        let near = cam.moved_by(scale(cam.forward(), 1.0));
        assert!((near.project([0.0; 3]).unwrap()[2] - (depth_of(&cam) - 1.0)).abs() < 1e-9);
        let zoomed = cam.zoomed(2.0);
        assert!((zoomed.view_plane()[1] - 0.18).abs() < 1e-6);
    }

    fn depth_of(cam: &CameraView) -> f64 {
        cam.project([0.0; 3]).unwrap()[2]
    }

    #[test]
    fn view_plane_follows_sensor_fit_shift_and_pixel_aspect() {
        let h = Harness::factory();
        let base = camera(&h.engine, None).unwrap();
        let tall = CameraView {
            resolution_base: [1080, 1920],
            ..base.clone()
        };
        let [x0, x1, y0, y1] = tall.view_plane();
        assert!((y1 - y0 - 0.72).abs() < 1e-6 && (x1 - x0 - 0.72 * 1080.0 / 1920.0).abs() < 1e-6);
        let horizontal = CameraView {
            sensor_fit: SensorFit::Horizontal,
            ..tall.clone()
        };
        let [x0, x1, y0, y1] = horizontal.view_plane();
        assert!((x1 - x0 - 0.72).abs() < 1e-6 && (y1 - y0 - 0.72 * 1920.0 / 1080.0).abs() < 1e-6);
        let vertical = CameraView {
            sensor_fit: SensorFit::Vertical,
            sensor_y_mm: 24.0,
            shift_x: 0.1,
            shift_y: -0.25,
            ..base.clone()
        };
        let [x0, x1, y0, y1] = vertical.view_plane();
        assert!((y1 - y0 - 0.48).abs() < 1e-6 && (x1 - x0 - 0.48 * 1920.0 / 1080.0).abs() < 1e-6);
        assert!(
            (x0 + x1 - 2.0 * 0.1 * 0.48).abs() < 1e-6 && (y0 + y1 + 2.0 * 0.25 * 0.48).abs() < 1e-6
        );
        let anamorphic = CameraView {
            pixel_aspect: [2.0, 1.0],
            ..base.clone()
        };
        let [_, x1, _, y1] = anamorphic.view_plane();
        assert!((x1 - 0.36).abs() < 1e-6 && (y1 - 0.36 * 1080.0 / 3840.0).abs() < 1e-6);
        let ortho = CameraView {
            perspective: false,
            ortho_scale: 6.0,
            ..base
        };
        assert!((ortho.view_plane()[1] - 3.0).abs() < 1e-12);
        let [u, v, _] = ortho.project(ortho.location()).unwrap();
        assert!((u - 0.5).abs() < 1e-9 && (v - 0.5).abs() < 1e-9);
        let (origin, direction) = ortho.ray(1.0, 0.5);
        assert!((distance(origin, ortho.location()) - 3.0).abs() < 1e-9);
        assert!(distance(direction, ortho.forward()) < 1e-12);
        assert!(
            ortho
                .project(add(ortho.location(), scale(ortho.forward(), -2.0)))
                .unwrap()[2]
                < 0.0
        );
    }

    #[test]
    fn projection_agrees_with_the_engine_camera() {
        let mut h = Harness::factory();
        let object = author::object_handle(&h.engine, "Camera").unwrap();
        let data = h.engine.ptr(object, "data").unwrap().unwrap();
        let scene = h.engine.active_scene().unwrap();
        let steps: [&[(bool, &str, serde_json::Value)]; 5] = [
            &[],
            &[
                (true, "render.resolution_x", json!(1080)),
                (true, "render.resolution_y", json!(1920)),
                (false, "shift_x", json!(0.15)),
            ],
            &[
                (false, "sensor_fit", json!("VERTICAL")),
                (false, "sensor_height", json!(20.0)),
                (false, "shift_y", json!(-0.3)),
                (false, "lens", json!(35.0)),
            ],
            &[
                (false, "sensor_fit", json!("HORIZONTAL")),
                (true, "render.pixel_aspect_x", json!(2.0)),
                (true, "render.resolution_percentage", json!(50)),
            ],
            &[
                (false, "type", json!("ORTHO")),
                (false, "ortho_scale", json!(7.0)),
                (false, "sensor_fit", json!("AUTO")),
            ],
        ];
        for (round, step) in steps.iter().enumerate() {
            for (on_scene, path, value) in step.iter() {
                let target = if *on_scene { scene } else { data };
                h.engine.set_json(target, path, value.clone()).unwrap();
            }
            let cam = camera(&h.engine, None).unwrap();
            assert_eq!(cam.perspective, round < 4);
            assert_eq!(cam.kind, if round < 4 { "PERSP" } else { "ORTHO" });
            if round == 3 {
                assert_eq!(
                    (cam.resolution, cam.resolution_base),
                    ([540, 960], [1080, 1920])
                );
                assert_eq!(cam.pixel_aspect, [2.0, 1.0]);
                assert_eq!(cam.sensor_fit, SensorFit::Horizontal);
                assert_eq!(cam.sensor_fit.as_str(), "HORIZONTAL");
            }
            let aspect = cam.pixel_aspect.map(|a| a as f32);
            let clip = h
                .engine
                .camera_projection(object, cam.resolution_base, aspect)
                .unwrap()
                .to_cols_array()
                .map(f64::from);
            let pose = normalized_axes(&cam.matrix_world);
            for local in [
                [0.0, 0.0, -4.0],
                [0.6, -0.4, -5.0],
                [-1.5, 0.9, -2.5],
                [2.0, 2.0, -30.0],
            ] {
                let row = |r: usize| {
                    clip[r] * local[0]
                        + clip[4 + r] * local[1]
                        + clip[8 + r] * local[2]
                        + clip[12 + r]
                };
                let expected = [0.5 * (row(0) / row(3) + 1.0), 0.5 * (row(1) / row(3) + 1.0)];
                let [u, v, depth] = cam.project(transform_point(&pose, local)).unwrap();
                assert!(
                    (u - expected[0]).abs() < 1e-5 && (v - expected[1]).abs() < 1e-5,
                    "round {round} {local:?}: {u} {v} != {expected:?}"
                );
                assert!((depth + local[2]).abs() < 1e-9);
                assert!(distance(cam.to_camera(transform_point(&pose, local)), local) < 1e-9);
            }
        }
    }

    #[test]
    fn camera_errors() {
        let h = Harness::factory();
        let missing = camera(&h.engine, Some("Nope")).unwrap_err();
        assert_eq!(missing.code, ErrorCode::NotFound);
        assert_eq!(missing.message, "Camera 'Nope' not found");
        let cube = camera(&h.engine, Some("Cube")).unwrap_err();
        assert_eq!(cube.code, ErrorCode::ValidationError);
        let none = camera(&Harness::empty().engine, None).unwrap_err();
        assert_eq!(none.code, ErrorCode::NotFound);
        assert_eq!(none.message, "Scene has no active camera");
    }

    #[test]
    fn created_objects_appear_translated() {
        let mut h = Harness::factory();
        let name = author::create_mesh_object(
            &mut h.engine,
            "Ball",
            &author::uv_sphere(0.5, 16, 8),
            Some([3.0, -2.0, 1.0]),
        )
        .unwrap();
        let all = surfaces(&h.engine).unwrap();
        let names: Vec<&str> = all.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["Ball", "Cube"]);
        let ball = &all[0];
        assert_eq!(ball.name, name);
        assert_eq!(ball.triangles.len(), 16 * 2 + 16 * 6 * 2);
        let (min, max) = ball.aabb().unwrap();
        assert!(distance(min, [2.5, -2.5, 0.5]) < 1e-6 && distance(max, [3.5, -1.5, 1.5]) < 1e-6);
        assert_eq!(translation(&ball.matrix_world), [3.0, -2.0, 1.0]);
        for (world, local) in ball.positions.iter().zip(&ball.local_positions) {
            assert!(distance(*world, add(*local, [3.0, -2.0, 1.0])) < 1e-12);
            assert!((length(*local) - 0.5).abs() < 1e-6);
        }
        let sphere = 4.0 / 3.0 * std::f64::consts::PI * 0.125;
        assert!(ball.volume() > 0.9 * sphere && ball.volume() < sphere);
        let info = object(&h.engine, &name).unwrap();
        assert_eq!(info.kind, "MESH");
        assert!(info.in_scene);
        assert_eq!(info.collections, ["Scene Collection"]);
    }

    #[test]
    fn frames_are_visited_and_the_document_is_put_back() {
        let mut h = Harness::factory();
        let before = h.engine.exact_save().to_vec();
        let (start, frame) = (h.engine.frame(), h.engine.frame() + 9);
        assert_eq!(scene_frame(&h.engine), start);
        assert!(frame_range(&h.engine).0 <= frame_range(&h.engine).1);

        let seen = at_frame(&mut h.engine, Some(frame), |engine| {
            Ok((engine.frame(), surface(engine, "Cube")?.triangles.len()))
        })
        .unwrap();
        assert_eq!(seen, (frame, 12));
        assert_eq!(h.engine.frame(), start);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        let failed = at_frame(&mut h.engine, Some(frame), |engine| {
            assert_eq!(engine.frame(), frame);
            Err::<(), _>(validation("stop"))
        })
        .unwrap_err();
        assert_eq!(failed.message, "stop");
        assert_eq!(h.engine.frame(), start);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        assert_eq!(
            at_frame(&mut h.engine, None, |engine| Ok(engine.frame())).unwrap(),
            start
        );
        assert_eq!(
            at_frame(&mut h.engine, Some(start), |engine| Ok(engine.frame())).unwrap(),
            start
        );

        let mut visited = Vec::new();
        at_frames(
            &mut h.engine,
            &[start, frame, frame + 1],
            |engine, frame| {
                visited.push((engine.frame(), frame));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            visited,
            [(start, start), (frame, frame), (frame + 1, frame + 1)]
        );
        assert_eq!(h.engine.frame(), start);
        assert_eq!(h.engine.exact_save(), before.as_slice());

        let mut calls = 0;
        let failed = at_frames(&mut h.engine, &[frame, frame + 1], |_, _| {
            calls += 1;
            Err(validation("stop"))
        })
        .unwrap_err();
        assert_eq!((failed.message.as_str(), calls), ("stop", 1));
        assert_eq!(h.engine.frame(), start);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    #[test]
    fn animated_objects_are_captured_at_the_requested_frame() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let before = h.engine.exact_save().to_vec();
        let x_at = |engine: &mut NativeEngine, frame| {
            at_frame(engine, Some(frame), |engine| {
                Ok(surface(engine, "Cube")?.aabb().unwrap().1[0])
            })
            .unwrap()
        };
        assert!((x_at(&mut h.engine, 1) - 1.0).abs() < 1e-6);
        assert!((x_at(&mut h.engine, 11) - 11.0).abs() < 1e-6);
        let middle = x_at(&mut h.engine, 6);
        assert!(middle > 1.5 && middle < 10.5, "{middle}");
        assert_eq!(h.engine.frame(), 1);
        assert_eq!(h.engine.exact_save(), before.as_slice());
    }

    /// [`entity_matrix`] of an entity whose document matrix is `document`, which evaluation
    /// leaves alone when `fixed`.
    fn evaluated(
        transform: &Affine,
        visibility: u32,
        flags: u32,
        document: Option<M4>,
        fixed: bool,
    ) -> M4 {
        entity_matrix(transform, visibility, flags, || {
            document.map(|matrix| Authored { matrix, fixed })
        })
    }
    #[test]
    fn seeking_a_frame_leaves_the_live_scene_alone() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine.frame_set(1).unwrap();
        let mut reader = h.engine.subscribe("test");
        while reader.try_recv().is_some() {}
        let revision = h.engine.snapshot().revision();
        let bytes = h.engine.exact_save().to_vec();
        let mut untouched = |engine: &NativeEngine, what: &str| {
            assert_eq!(engine.snapshot().revision(), revision, "{what}");
            assert_eq!(engine.exact_save(), bytes.as_slice(), "{what}");
            assert_eq!(engine.frame(), 1, "{what}");
            assert!(reader.try_recv().is_none(), "{what}: a reader was told");
        };

        let x = at_frame(&mut h.engine, Some(11), |engine| {
            Ok(surface(engine, "Cube")?.aabb().unwrap().1[0])
        })
        .unwrap();
        assert!((x - 11.0).abs() < 1e-6, "{x}");
        untouched(&h.engine, "a frame");

        let failed = at_frame(&mut h.engine, Some(6), |engine| {
            assert_eq!(engine.frame(), 6);
            Err::<(), _>(validation("stop"))
        })
        .unwrap_err();
        assert_eq!(failed.message, "stop");
        untouched(&h.engine, "a failed read");

        // A frame the scene cannot be at fails before the read.
        let mut ran = false;
        let beyond = at_frame(&mut h.engine, Some(2_000_000), |_| {
            ran = true;
            Ok(())
        });
        assert!(beyond.is_err() && !ran);
        untouched(&h.engine, "a frame off the timeline");

        let mut seen = Vec::new();
        at_frames(&mut h.engine, &[1, 6, 11], |engine, frame| {
            seen.push((
                engine.frame(),
                frame,
                surface(engine, "Cube")?.aabb().unwrap().1[0],
            ));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen.iter().all(|&(at, frame, _)| at == frame));
        assert!((seen[0].2 - 1.0).abs() < 1e-6 && (seen[2].2 - 11.0).abs() < 1e-6);
        assert!(seen[1].2 > 1.5 && seen[1].2 < 10.5, "{}", seen[1].2);
        untouched(&h.engine, "frames");

        let mut calls = 0;
        let failed = at_frames(&mut h.engine, &[6, 11], |_, frame| {
            calls += 1;
            if frame == 11 {
                Err(validation("stop"))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!((failed.message.as_str(), calls), ("stop", 2));
        untouched(&h.engine, "failed frames");

        let beyond = at_frames(&mut h.engine, &[6, 2_000_000, 7], |_, _| Ok(()));
        assert!(beyond.is_err());
        untouched(&h.engine, "frames off the timeline");

        // The current frame needs no copy and is read from the scene itself.
        at_frames(&mut h.engine, &[1, 1], |engine, _| {
            assert_eq!(engine.snapshot().revision(), revision);
            Ok(())
        })
        .unwrap();
        untouched(&h.engine, "the current frame");
    }

    fn affine(axes: [[f32; 3]; 3], at: [f32; 3]) -> Affine {
        std::array::from_fn(|i| {
            if i % 4 == 3 {
                at[i / 4]
            } else {
                axes[i / 4][i % 4]
            }
        })
    }

    const UNIT: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn only_a_collapsed_entity_gets_a_collapsing_matrix() {
        let at = [1.0, 2.0, 3.0];
        let turned = affine([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.5]], at);
        let unit = affine(UNIT, at);
        let world = |a: &Affine| from_affine(a);
        let flat = {
            let mut m = world(&turned);
            for row in &mut m[..3] {
                row[2] = 0.0;
            }
            m
        };
        let point = [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let hidden = Entity::AUTHORED_HIDDEN;

        // A visible entity and one its object hides keep their matrix.
        assert_eq!(evaluated(&unit, 63, 0, Some(flat), true), world(&unit));
        assert_eq!(evaluated(&unit, 0, hidden, Some(flat), true), world(&unit));
        // An instancing emitter is hidden without the flag and is not collapsed.
        assert_eq!(
            evaluated(&turned, 0, 0, Some(world(&turned)), true),
            world(&turned)
        );
        assert_eq!(
            evaluated(&turned, 0, 0, Some(world(&turned)), false),
            world(&turned)
        );
        assert_eq!(evaluated(&turned, 0, 0, None, false), world(&turned));
        assert_eq!(
            evaluated(&unit, 0, 0, Some(world(&unit)), true),
            world(&unit)
        );
        // A scale of zero in the document.
        assert_eq!(evaluated(&unit, 0, 0, Some(flat), true), flat);
        assert_eq!(evaluated(&unit, 0, 0, Some(point), true), point);
        // Its axes are the document's wherever evaluation moved it.
        let moved = affine(UNIT, [7.0, 8.0, 9.0]);
        assert_eq!(
            evaluated(&moved, 0, 0, Some(flat), false),
            with_translation(&flat, [7.0, 8.0, 9.0])
        );
        // Collapsed by evaluation only: a zero scale that is still an affine matrix.
        assert_eq!(evaluated(&unit, 0, 0, Some(world(&turned)), false), point);
        assert_eq!(evaluated(&unit, 0, 0, None, false), point);
        assert_eq!(
            translation(&mat_mul(
                &with_translation(&identity(), [10.0, 0.0, 0.0]),
                &evaluated(&unit, 0, 0, Some(world(&unit)), false)
            )),
            [11.0, 2.0, 3.0]
        );
    }

    #[test]
    fn an_object_collapsed_by_animation_keeps_an_affine_matrix() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        author::set_transform(
            &mut h.engine,
            "Cube",
            Some([1.0, 2.0, 3.0]),
            None,
            Some([0.0; 3]),
        )
        .unwrap();
        h.engine
            .keyframe_insert(cube, "scale", -1, Some(11.0))
            .unwrap();
        author::set_transform(&mut h.engine, "Cube", None, None, Some([1.0; 3])).unwrap();
        h.engine
            .keyframe_insert(cube, "scale", -1, Some(1.0))
            .unwrap();
        h.engine.frame_set(11).unwrap();

        // The document keeps the authored scale; only the evaluation collapses.
        let info = object(&h.engine, "Cube").unwrap();
        assert_eq!(info.scale, [1.0; 3]);
        let point = [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(info.matrix_world, point);
        assert_eq!(
            info.bounds_world(),
            Some(([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]))
        );
        let lifted = mat_mul(
            &with_translation(&identity(), [10.0, 0.0, 0.0]),
            &info.matrix_world,
        );
        assert_eq!(translation(&lifted), [11.0, 2.0, 3.0]);
        let collapsed = surface(&h.engine, "Cube").unwrap();
        assert_eq!(collapsed.matrix_world, point);
        assert_eq!(
            collapsed.aabb().unwrap(),
            ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        );
        assert_eq!(surfaces(&h.engine).unwrap()[0].matrix_world, point);

        h.engine.frame_set(1).unwrap();
        let whole = surface(&h.engine, "Cube").unwrap();
        assert_eq!(whole.aabb().unwrap(), ([0.0, 1.0, 2.0], [2.0, 3.0, 4.0]));
    }

    #[test]
    fn a_disabled_object_is_its_base_mesh() {
        let subdivided = |render: bool, viewport: bool| {
            let mut h = Harness::factory();
            let cube = author::object_handle(&h.engine, "Cube").unwrap();
            h.engine
                .create_modifier(cube, "SUBSURF", "Subdivision")
                .unwrap();
            h.engine
                .set_json(cube, "hide_render", json!(render))
                .unwrap();
            h.engine
                .set_json(cube, "hide_viewport", json!(viewport))
                .unwrap();
            author::set_location(&mut h.engine, "Cube", [0.0, 0.0, 5.0]).unwrap();
            let one = surface(&h.engine, "Cube").unwrap();
            let all = surfaces(&h.engine).unwrap();
            assert_eq!(all.len(), 1);
            assert_eq!(all[0].triangles.len(), one.triangles.len());
            assert_eq!(translation(&one.matrix_world), [0.0, 0.0, 5.0]);
            one.triangles.len()
        };
        // Hidden one way, the modifiers still apply.
        let evaluated = subdivided(false, false);
        assert!(evaluated > 12, "{evaluated}");
        assert_eq!(subdivided(true, false), evaluated);
        assert_eq!(subdivided(false, true), evaluated);
        // Hidden both ways, the engine evaluates none.
        assert_eq!(subdivided(true, true), 12);
    }

    /// The document with the object `from` renamed `to`, which must not be the longer name.
    /// A file can hold several objects of one name; the engine itself never writes one.
    fn renamed(engine: &NativeEngine, from: &str, to: &str) -> NativeEngine {
        assert!(to.len() <= from.len());
        let mut bytes = engine.document().as_bytes().to_vec();
        let old = format!("OB{from}\0").into_bytes();
        let mut new = format!("OB{to}").into_bytes();
        new.resize(old.len(), 0);
        let at: Vec<usize> = bytes
            .windows(old.len())
            .enumerate()
            .filter(|(_, window)| *window == old.as_slice())
            .map(|(at, _)| at)
            .collect();
        assert_eq!(at.len(), 1, "{from} is named in {} places", at.len());
        bytes[at[0]..at[0] + old.len()].copy_from_slice(&new);
        NativeEngine::from_bytes(&bytes).expect("renamed document")
    }

    /// The document with the integer scene field `path` holding `value`, whatever range the
    /// engine keeps it in.
    fn with_scene_int(engine: &NativeEngine, path: &str, value: i64) -> NativeEngine {
        let mut bytes = engine.document().as_bytes().to_vec();
        let field = active_scene(engine).unwrap().field(path).unwrap().bytes();
        let at = field.as_ptr() as usize - engine.document().as_bytes().as_ptr() as usize;
        assert!(at + field.len() <= bytes.len());
        bytes[at..at + field.len()].copy_from_slice(&value.to_le_bytes()[..field.len()]);
        let patched = NativeEngine::from_bytes(&bytes).expect("patched document");
        assert_eq!(active_scene(&patched).unwrap().int(path), value, "{path}");
        patched
    }

    #[test]
    fn a_render_size_beyond_the_pixel_range_is_clamped() {
        assert_eq!(render_side(1920, 100), 1920);
        assert_eq!(render_side(1920, 50), 960);
        assert_eq!(render_side(4, 1), 1);
        // A size that is not a percentage is taken as the whole.
        assert_eq!(render_side(1920, 0), 1920);
        assert_eq!(render_side(1920, -5), 1920);
        assert_eq!(render_side(1920, i64::MIN), 1920);
        // 2^27 pixels at 3200 percent is 2^32.
        assert_eq!(render_side(1 << 27, 3200), u32::MAX);
        assert_eq!(render_side(10, i64::MAX), u32::MAX);
        assert_eq!(render_side(u32::MAX, i64::MAX), u32::MAX);
        assert_eq!(render_side(u32::MAX, 100), u32::MAX);
        assert_eq!(render_side(u32::MAX, 99), 4_252_017_622);

        assert_eq!(frame_number(250), 250);
        assert_eq!(frame_number(-3), -3);
        assert_eq!(frame_number(1 << 32), i32::MAX);
        assert_eq!(frame_number(i64::MAX), i32::MAX);
        assert_eq!(frame_number(i64::MIN), i32::MIN);
        assert_eq!(frame_number(i64::from(i32::MIN) - 1), i32::MIN);

        // What a document of the stock layout can hold reads through unchanged.
        let h = Harness::factory();
        for size in [0, -5] {
            let odd = with_scene_int(&h.engine, "r.size", size);
            assert_eq!(camera(&odd, None).unwrap().resolution, [1920, 1080]);
        }
        let small = with_scene_int(&h.engine, "r.size", 1);
        let small = with_scene_int(&small, "r.xsch", 4);
        assert_eq!(camera(&small, None).unwrap().resolution, [1, 10]);
        let large = with_scene_int(&h.engine, "r.ysch", 100);
        let large = with_scene_int(&large, "r.xsch", 1 << 20);
        let large = with_scene_int(&large, "r.size", 200);
        let cam = camera(&large, None).unwrap();
        assert_eq!(
            (cam.resolution_base, cam.resolution),
            ([1 << 20, 100], [1 << 21, 200])
        );
        let ends = with_scene_int(&h.engine, "r.sfra", i64::from(i32::MIN));
        let ends = with_scene_int(&ends, "r.efra", i64::from(i32::MAX));
        assert_eq!(frame_range(&ends), (i32::MIN, i32::MAX));
    }

    /// The factory scene with the Light taken out of the scene and renamed `Cube`: it
    /// precedes the scene's own Cube in the file.
    fn two_cubes() -> NativeEngine {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let light = author::object_handle(&h.engine, "Light").unwrap();
        h.engine.unlink_object(scene, light).unwrap();
        renamed(&h.engine, "Light", "Cube")
    }

    #[test]
    fn a_shared_name_stands_for_the_object_of_the_scene() {
        let mut engine = two_cubes();
        let first = engine.document().objects().find(|o| o.name == "Cube");
        assert_eq!(first.unwrap().kind, "LIGHT");

        let info = object(&engine, "Cube").unwrap();
        assert_eq!((info.kind.as_str(), info.in_scene), ("MESH", true));
        assert_eq!(info.bounds_world(), Some(([-1.0; 3], [1.0; 3])));
        assert!(author::mesh_handle(&engine, "Cube").is_ok());
        assert_eq!(
            author::read_mesh(&engine, "Cube").unwrap().positions.len(),
            8
        );
        assert_eq!(surface(&engine, "Cube").unwrap().triangles.len(), 12);

        // The scene's Cube collapses; the Light of the same name does not.
        author::set_transform(
            &mut engine,
            "Cube",
            Some([1.0, 2.0, 3.0]),
            None,
            Some([0.0; 3]),
        )
        .unwrap();
        let all = objects(&engine).unwrap();
        let scales: Vec<(&str, V3)> = all
            .iter()
            .filter(|o| o.name == "Cube")
            .map(|o| (o.kind.as_str(), o.scale))
            .collect();
        assert_eq!(scales, [("LIGHT", [1.0; 3]), ("MESH", [0.0; 3])]);
        assert_eq!(surface(&engine, "Cube").unwrap().area(), 0.0);
        let every = surfaces(&engine).unwrap();
        assert_eq!(every.len(), 1);
        assert_eq!(every[0].area(), 0.0);
        assert_eq!(every[0].aabb().unwrap(), ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]));
    }

    #[test]
    fn a_named_camera_is_the_one_in_the_scene() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let light = author::object_handle(&h.engine, "Light").unwrap();
        h.engine.unlink_object(scene, light).unwrap();
        let lens = h.engine.create(ba_core::dom::Kind::Camera, "Lens").unwrap();
        let cam = h.engine.create_object("Cam", Some(lens)).unwrap();
        h.engine
            .set_json(cam, "location", json!([0.0, -9.0, 0.0]))
            .unwrap();
        assert!(object(&h.engine, "Cam").unwrap().in_scene);
        let engine = renamed(&h.engine, "Light", "Cam");
        let kinds: Vec<String> = engine
            .document()
            .objects()
            .filter(|o| o.name == "Cam")
            .map(|o| o.kind)
            .collect();
        assert_eq!(kinds, ["LIGHT", "CAMERA"]);
        let view = camera(&engine, Some("Cam")).unwrap();
        assert_eq!(view.location(), [0.0, -9.0, 0.0]);
        assert_eq!(camera(&engine, None).unwrap().name, "Camera");
    }

    #[test]
    fn a_camera_outside_the_scene_keeps_its_own_matrix() {
        let mut h = Harness::factory();
        let scene = h.engine.active_scene().unwrap();
        let cam = author::object_handle(&h.engine, "Camera").unwrap();
        h.engine.unlink_object(scene, cam).unwrap();
        let outside = camera(&h.engine, None).unwrap();
        assert!(length(outside.location()) > 1.0);
        // An object of the scene takes the camera's name.
        let decoy =
            author::create_mesh_object(&mut h.engine, "Decoys", &author::cube(0.5), None).unwrap();
        author::set_location(&mut h.engine, &decoy, [50.0, 0.0, 0.0]).unwrap();
        let engine = renamed(&h.engine, &decoy, "Camera");
        let view = camera(&engine, None).unwrap();
        assert_eq!(view.matrix_world, outside.matrix_world);
        // By name, the scene's object is meant, and it is no camera.
        let named = camera(&engine, Some("Camera")).unwrap_err();
        assert_eq!(named.code, ErrorCode::ValidationError);
        assert_eq!(
            named.message,
            "Object 'Camera' is a MESH object, not a camera"
        );
    }

    #[test]
    fn names_shared_within_the_scene_are_told() {
        let h = Harness::factory();
        assert!(shared_scene_names(&h.engine).is_empty());
        // Outside the scene, a namesake shares nothing.
        assert!(shared_scene_names(&two_cubes()).is_empty());
        let names = |engine: &NativeEngine| -> Vec<String> {
            objects_by_name(engine)
                .unwrap()
                .into_iter()
                .map(|o| format!("{} {}", o.name, o.kind))
                .collect()
        };
        assert_eq!(names(&two_cubes()), ["Camera CAMERA", "Cube MESH"]);
        // Both in the scene: either may be the one evaluated under the name.
        let both = renamed(&h.engine, "Light", "Cube");
        assert_eq!(
            shared_scene_names(&both),
            HashSet::from(["Cube".to_string()])
        );
        assert_eq!(names(&both), ["Camera CAMERA", "Cube LIGHT"]);
        assert_eq!(objects(&both).unwrap().len(), 3);
    }

    #[test]
    fn a_scene_on_a_subframe_is_read_where_it_stands() {
        let mut h = Harness::factory();
        let cube = author::object_handle(&h.engine, "Cube").unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut h.engine, "Cube", [10.0, 0.0, 0.0]).unwrap();
        h.engine
            .keyframe_insert(cube, "location", -1, Some(11.0))
            .unwrap();
        h.engine
            .create_modifier(cube, "SUBSURF", "Subdivision")
            .unwrap();
        let centre = |engine: &NativeEngine| -> Result<(f64, usize), CommandError> {
            let cube = surface(engine, "Cube")?;
            let (min, max) = cube.aabb().unwrap();
            Ok((0.5 * (min[0] + max[0]), cube.triangles.len()))
        };
        h.engine.frame_set(5).unwrap();
        let (whole, evaluated) = centre(&h.engine).unwrap();
        h.engine.frame_set_subframe(5, 0.5).unwrap();
        let (between, _) = centre(&h.engine).unwrap();
        assert!(evaluated > 12 && between > whole + 0.1, "{whole} {between}");
        let none: [String; 0] = [];
        let shown = ["Cube".to_string()];

        // Nothing to show: the scene itself, where it stands.
        let revision = h.engine.snapshot().revision();
        let seen = as_it_stands_showing(&mut h.engine, &shown, |engine| {
            assert_eq!(engine.snapshot().revision(), revision);
            centre(engine)
        })
        .unwrap();
        assert_eq!(seen, (between, evaluated));

        // Hidden both ways, the cube is its base mesh until it is shown for the read.
        h.engine
            .set_json(cube, "hide_viewport", json!(true))
            .unwrap();
        h.engine.set_json(cube, "hide_render", json!(true)).unwrap();
        let (revision, bytes) = (
            h.engine.snapshot().revision(),
            h.engine.exact_save().to_vec(),
        );
        let hidden = as_it_stands_showing(&mut h.engine, &none, centre).unwrap();
        assert_eq!(hidden.1, 12);
        let seen = as_it_stands_showing(&mut h.engine, &shown, |engine| {
            assert_eq!(engine.frame(), 5);
            centre(engine)
        })
        .unwrap();
        assert_eq!(seen.1, evaluated);
        assert!((seen.0 - between).abs() < 1e-6, "{} != {between}", seen.0);
        let failed =
            as_it_stands_showing(&mut h.engine, &shown, |_| Err::<(), _>(validation("stop")))
                .unwrap_err();
        assert_eq!(failed.message, "stop");
        // The scene is as it was: on its subframe, the cube hidden.
        assert_eq!(h.engine.snapshot().revision(), revision);
        assert_eq!(h.engine.exact_save(), bytes.as_slice());
        assert_eq!(surface(&h.engine, "Cube").unwrap().triangles.len(), 12);
    }
}
