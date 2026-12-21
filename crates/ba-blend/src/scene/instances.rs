//! Resolve Empty collection instances, including nested Empties and collections.
//!
//! Blender expands an Empty with `OB_DUPLICOLLECTION` and an `instance_collection`
//! pointer into transformed copies of every object reachable from that collection.
//! Direct members precede child collections; an object listed more than once in
//! the same collection tree appears once. Collection `instance_offset` is applied
//! in the Empty's local space before the Empty's world transform. Nested Empties
//! compose their collection transform with the enclosing collection transform.
//! Collection members stored in linked libraries are resolved through the same
//! SDNA address/override graph as other linked IDs.
//!
//! This is an opt-in view over authored records: the direct `Blend::objects()`
//! iterator still returns each authored object once.

use super::{Mat4, Object, Visibility, mat4_identity, mat4_mul};
use crate::linked::LinkedGraph;
use crate::{Blend, Error, Result, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Collection flags from `Collection.flag`.
pub const COLLECTION_HIDE_VIEWPORT: i64 = 1 << 0;
pub const COLLECTION_HIDE_SELECT: i64 = 1 << 1;
pub const COLLECTION_HIDE_RENDER: i64 = 1 << 3;

/// `Object.transflag` bit enabling collection instancing.
pub const OB_DUPLICOLLECTION: i16 = 1 << 8;

/// Which visibility flags select instanced objects, as in Blender's dupli pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceMode {
    Render,
    Viewport,
}

/// Resource bounds for malformed or pathologically nested instance graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceLimits {
    /// Maximum nesting of Empty collection instances (Blender `MAX_DUPLI_RECUR`).
    pub max_depth: usize,
    /// Maximum emitted instance records.
    pub max_instances: usize,
    /// Maximum collection links and objects inspected during expansion.
    pub max_work: usize,
}

impl Default for InstanceLimits {
    fn default() -> Self {
        Self {
            max_depth: 8,
            max_instances: usize::MAX,
            max_work: usize::MAX,
        }
    }
}

/// Typed `Collection` record (`GR` ID).
#[derive(Debug, Clone)]
pub struct Collection {
    pub old: u64,
    pub name: String,
    pub flag: i64,
    /// Instance origin offset in file coordinates.
    pub instance_offset: [f32; 3],
}

impl Collection {
    pub(crate) fn from_value(v: Value<'_>) -> Self {
        let offset = v.floats::<3>(if v.field("instance_offset").is_some() {
            "instance_offset"
        } else {
            "dupli_ofs"
        });
        let instance_offset = if offset.iter().all(|x| x.is_finite()) {
            offset
        } else {
            [0.0; 3]
        };
        Self {
            old: v.old(),
            name: v.id_name().to_string(),
            flag: v.int("flag"),
            instance_offset,
        }
    }

    pub fn hide_viewport(&self) -> bool {
        self.flag & COLLECTION_HIDE_VIEWPORT != 0
    }

    pub fn hide_render(&self) -> bool {
        self.flag & COLLECTION_HIDE_RENDER != 0
    }

    pub fn hide_select(&self) -> bool {
        self.flag & COLLECTION_HIDE_SELECT != 0
    }
}

/// One resolved object instance produced by an Empty collection instance.
#[derive(Debug, Clone)]
pub struct Instance {
    /// Authored object metadata. `matrix_world` is replaced by `matrix`.
    pub object: Object,
    /// Complete world transform, including every enclosing Empty and collection offset.
    pub matrix: Mat4,
    /// Stable address path: each Empty/collection step followed by the object address.
    /// Distinct instances of one source object have distinct paths.
    pub path: Vec<u64>,
    /// File ordinal for each entry in path. Addresses are only unique within one file.
    pub path_files: Vec<usize>,
    /// Visibility after combining the source object, collection flags and enclosing Empties.
    pub visibility: Visibility,
    /// Index of the linked blend file that defines the source object (0 = root).
    pub file: usize,
    /// Collection-cache positions from the root Empty to the member, one per level.
    /// Blender hashes them innermost first into `DupliObject.random_id`.
    pub indices: Vec<u32>,
}

impl Instance {
    /// The source object address these copies came from.
    pub fn object_old(&self) -> u64 {
        self.object.old
    }
}

fn translate_neg(offset: [f32; 3]) -> Mat4 {
    let mut m = mat4_identity();
    m[3][0] = -offset[0];
    m[3][1] = -offset[1];
    m[3][2] = -offset[2];
    m
}

/// File-backed collection view. The root stays borrowed; linked files
/// reuse the same confined loader and decompression budget as rig imports.
pub struct LinkedFiles<'a> {
    root: &'a Blend<'a>,
    libraries: Option<(LinkedGraph, Vec<Blend<'a>>)>,
}

impl<'a> LinkedFiles<'a> {
    /// Borrow a document by its graph ordinal.
    pub fn blend(&self, index: usize) -> Option<&Blend<'a>> {
        if index == 0 {
            Some(self.root)
        } else {
            self.libraries.as_ref()?.1.get(index)
        }
    }

    /// Only ID placeholders cross a file boundary. Keep a local library
    /// override's own evaluated properties and mesh bindings.
    pub fn resolve(&self, file: usize, old: u64) -> Option<(usize, u64)> {
        if old == 0 {
            return None;
        }
        if self.blend(file)?.get(old)?.ty() != "ID" {
            return Some((file, old));
        }
        let loc = self
            .libraries
            .as_ref()?
            .0
            .id(file, old)?
            .original
            .as_ref()?;
        Some((loc.file, loc.old))
    }

    /// Lexically resolved path of a graph file, relative to the root document directory.
    pub fn path(&self, index: usize) -> Option<&str> {
        self.libraries
            .as_ref()?
            .0
            .file(index)
            .map(|file| file.path.as_str())
    }

    /// Number of documents in this view (root plus loaded libraries).
    pub fn document_count(&self) -> usize {
        self.libraries.as_ref().map_or(1, |(_, files)| files.len())
    }

    /// Resolve nested collection instances over this root and its linked files.
    pub fn collection_instances_with(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
        mode: InstanceMode,
        limits: InstanceLimits,
    ) -> Result<Vec<Instance>> {
        resolve_all(self, objects, roots, mode, limits)
    }
}

#[derive(Debug, Clone, Copy)]
struct Member {
    file: usize,
    old: u64,
    hidden_render: bool,
    hidden_viewport: bool,
    hidden_select: bool,
}

impl Member {
    fn merge(&mut self, hidden_render: bool, hidden_viewport: bool, hidden_select: bool) {
        // Blender's collection cache enables an object when any path is visible.
        self.hidden_render &= hidden_render;
        self.hidden_viewport &= hidden_viewport;
        self.hidden_select &= hidden_select;
    }
}

struct CollectionReader<'a, 'r> {
    files: &'r LinkedFiles<'a>,
    budget: usize,
    /// Object addresses in Blender's collection object-cache order.
    order: Vec<Member>,
    index: HashMap<(usize, u64), usize>,
    path: HashSet<(usize, u64)>,
}

impl<'a, 'r> CollectionReader<'a, 'r> {
    fn visit(
        &mut self,
        file: usize,
        old: u64,
        hidden_render: bool,
        hidden_viewport: bool,
        hidden_select: bool,
    ) -> Result<()> {
        enum Task {
            Enter(usize, u64, bool, bool, bool),
            Exit((usize, u64)),
        }
        let mut tasks = vec![Task::Enter(
            file,
            old,
            hidden_render,
            hidden_viewport,
            hidden_select,
        )];
        while let Some(task) = tasks.pop() {
            match task {
                Task::Exit(key) => {
                    self.path.remove(&key);
                }
                Task::Enter(file, old, hidden_render, hidden_viewport, hidden_select) => {
                    let key = (file, old);
                    if old == 0 || self.path.contains(&key) {
                        continue;
                    }
                    self.path.insert(key);
                    let files = self.files;
                    let Some(collection) = files
                        .blend(file)
                        .and_then(|blend| blend.get(old))
                        .filter(|v| matches!(v.ty(), "Collection" | "Group"))
                    else {
                        self.path.remove(&key);
                        continue;
                    };
                    let flag = collection.int("flag");
                    let hidden_render = hidden_render || (flag & COLLECTION_HIDE_RENDER != 0);
                    let hidden_viewport = hidden_viewport || (flag & COLLECTION_HIDE_VIEWPORT != 0);
                    let hidden_select = hidden_select || (flag & COLLECTION_HIDE_SELECT != 0);

                    for link in collection.list("gobject") {
                        self.tick()?;
                        if !matches!(link.ty(), "CollectionObject" | "GroupObject") {
                            continue;
                        }
                        let object = link.ptr("ob");
                        if object == 0 {
                            continue;
                        }
                        let Some(resolved) = files.resolve(file, object) else {
                            continue;
                        };
                        if let Some(&index) = self.index.get(&resolved) {
                            self.order[index].merge(hidden_render, hidden_viewport, hidden_select);
                        } else {
                            self.index.insert(resolved, self.order.len());
                            self.order.push(Member {
                                file: resolved.0,
                                old: resolved.1,
                                hidden_render,
                                hidden_viewport,
                                hidden_select,
                            });
                        }
                    }

                    let mut children = Vec::new();
                    for link in collection.list("children") {
                        self.tick()?;
                        if link.ty() != "CollectionChild" {
                            continue;
                        }
                        let child = link.ptr("collection");
                        if child != 0
                            && let Some(resolved) = files.resolve(file, child)
                        {
                            children.push(resolved);
                        }
                    }
                    tasks.push(Task::Exit(key));
                    for (child_file, child) in children.into_iter().rev() {
                        tasks.push(Task::Enter(
                            child_file,
                            child,
                            hidden_render,
                            hidden_viewport,
                            hidden_select,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<()> {
        self.budget = self
            .budget
            .checked_sub(1)
            .ok_or(Error::Invalid("collection instance work limit exceeded"))?;
        Ok(())
    }
}

struct Walk {
    path: Vec<u64>,
    indices: Vec<u32>,
}

struct InstancePath {
    path: Vec<u64>,
    files: Vec<usize>,
    indices: Vec<u32>,
}

struct Resolver<'a, 'r> {
    files: &'r LinkedFiles<'a>,
    objects: HashMap<(usize, u64), Object>,
    mode: InstanceMode,
    limits: InstanceLimits,
    work: usize,
    instances: Vec<Instance>,
}

impl<'a, 'r> Resolver<'a, 'r> {
    fn object_at(&mut self, file: usize, old: u64) -> Option<Object> {
        if let Some(object) = self.objects.get(&(file, old)) {
            return Some(object.clone());
        }
        if file == 0 {
            return None;
        }
        let object = self.files.blend(file)?.object(old)?;
        self.objects.insert((file, old), object.clone());
        Some(object)
    }

    fn tick_work(&mut self) -> Result<()> {
        self.work = self
            .work
            .checked_sub(1)
            .ok_or(Error::Invalid("collection instance work limit exceeded"))?;
        Ok(())
    }

    fn push(
        &mut self,
        object: &Object,
        file: usize,
        matrix: Mat4,
        path: InstancePath,
        visibility: Visibility,
    ) -> Result<()> {
        if self.instances.len() >= self.limits.max_instances {
            return Err(Error::Invalid("collection instance count limit exceeded"));
        }
        self.work = self
            .work
            .checked_sub(object.material_slots.len() + object.modifiers.len())
            .ok_or(Error::Invalid("instance metadata limit"))?;
        let mut object = object.clone();
        object.matrix_world = matrix;
        object.visibility = visibility;
        object.hide_viewport = visibility.hide_viewport;
        object.hide_select = visibility.hide_select;
        object.hide_render = visibility.hide_render;
        object.hide_camera = visibility.hide_camera;
        object.holdout = visibility.holdout;
        object.shadow_catcher = visibility.shadow_catcher;
        object.visible = visibility.viewport() && visibility.render();
        self.instances.push(Instance {
            object,
            matrix,
            path: path.path,
            path_files: path.files,
            visibility,
            file,
            indices: path.indices,
        });
        Ok(())
    }

    fn visible(&self, member: Member, object: &Object) -> bool {
        match self.mode {
            InstanceMode::Render => !member.hidden_render && !object.hide_render,
            InstanceMode::Viewport => !member.hidden_viewport && !object.hide_viewport,
        }
    }

    fn effective_visibility(
        &self,
        object: &Object,
        member: Member,
        inherited: &Visibility,
    ) -> Visibility {
        let mut v = object.visibility;
        v.hide_viewport |= inherited.hide_viewport || member.hidden_viewport;
        v.hide_select |= inherited.hide_select || member.hidden_select;
        v.hide_render |= inherited.hide_render || member.hidden_render;
        v.hide_camera |= inherited.hide_camera;
        v.hide_diffuse |= inherited.hide_diffuse;
        v.hide_glossy |= inherited.hide_glossy;
        v.hide_transmission |= inherited.hide_transmission;
        v.hide_volume_scatter |= inherited.hide_volume_scatter;
        v.hide_shadow |= inherited.hide_shadow;
        v.holdout |= inherited.holdout;
        v.shadow_catcher |= inherited.shadow_catcher;
        v.hide_probe_volume |= inherited.hide_probe_volume;
        v.hide_probe_cubemap |= inherited.hide_probe_cubemap;
        v.hide_probe_planar |= inherited.hide_probe_planar;
        v.hide_surface_pick |= inherited.hide_surface_pick;
        v.hide_raycast |= inherited.hide_raycast;
        v
    }

    fn expand_empty(
        &mut self,
        empty: &Object,
        file: usize,
        prefix: &Mat4,
        walk: &mut Walk,
        stack: &mut Vec<(usize, u64)>,
        inherited: Visibility,
    ) -> Result<()> {
        if !empty.is_collection_instance() || stack.contains(&(file, empty.old)) {
            return Ok(());
        }
        if stack.len() >= self.limits.max_depth {
            return Ok(());
        }
        let collection_raw = empty.instance_collection;
        let files = self.files;
        let Some((collection_file, collection_old)) = files.resolve(file, collection_raw) else {
            return Ok(());
        };
        let Some(collection) = files
            .blend(collection_file)
            .and_then(|blend| blend.get(collection_old))
            .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        else {
            return Ok(());
        };
        let collection = Collection::from_value(collection);
        // Row-vector equivalent of Blender's collection_mat * object_to_world:
        // object_world * T(-collection_offset) * empty_world * enclosing_space.
        let offset = translate_neg(collection.instance_offset);
        let space = mat4_mul(&mat4_mul(&offset, &empty.matrix_world), prefix);

        let mut reader = CollectionReader {
            files,
            budget: self.work,
            order: Vec::new(),
            index: HashMap::new(),
            path: HashSet::new(),
        };
        reader.visit(collection_file, collection_old, false, false, false)?;
        self.work = reader.budget;

        stack.push((file, empty.old));
        walk.path.push(empty.old);
        walk.path.push(collection_raw);
        for (member_index, member) in reader.order.into_iter().enumerate() {
            self.tick_work()?;
            let Some(source) = self.object_at(member.file, member.old) else {
                continue;
            };
            if !self.visible(member, &source) {
                continue;
            }
            // Blender's collection dupli skips the instancing Empty itself.
            if member.file == file && member.old == empty.old {
                continue;
            }
            let visibility = self.effective_visibility(&source, member, &inherited);
            let matrix = mat4_mul(&source.matrix_world, &space);
            let mut instance_path = walk.path.clone();
            instance_path.push(source.old);
            let path_files = stack
                .iter()
                .flat_map(|&(f, _)| [f, f])
                .chain(std::iter::once(member.file))
                .collect();
            let index = u32::try_from(member_index).unwrap_or(u32::MAX);
            walk.indices.push(index);
            self.push(
                &source,
                member.file,
                matrix,
                InstancePath {
                    path: instance_path,
                    files: path_files,
                    indices: walk.indices.clone(),
                },
                visibility,
            )?;
            if source.is_collection_instance() {
                self.expand_empty(&source, member.file, &space, walk, stack, visibility)?;
            }
            walk.indices.pop();
        }
        walk.path.truncate(walk.path.len().saturating_sub(2));
        stack.pop();
        Ok(())
    }
}

fn resolve_all(
    files: &LinkedFiles<'_>,
    objects: &[Object],
    roots: &HashSet<u64>,
    mode: InstanceMode,
    limits: InstanceLimits,
) -> Result<Vec<Instance>> {
    let mut resolver = Resolver {
        files,
        objects: objects
            .iter()
            .map(|object| ((0usize, object.old), object.clone()))
            .collect(),
        mode,
        limits,
        work: limits.max_work,
        instances: Vec::new(),
    };
    let mut walk = Walk {
        path: Vec::new(),
        indices: Vec::new(),
    };
    let mut stack = Vec::new();
    let root_objects: Vec<(u64, Visibility, bool)> = objects
        .iter()
        .filter(|object| roots.contains(&object.old) && object.is_collection_instance())
        .map(|object| {
            let hidden = match mode {
                InstanceMode::Render => object.hide_render,
                InstanceMode::Viewport => object.hide_viewport,
            };
            (object.old, object.visibility, hidden)
        })
        .collect();
    for (old, visibility, hidden) in root_objects {
        if hidden {
            continue;
        }
        let Some(object) = resolver.object_at(0, old) else {
            continue;
        };
        resolver.expand_empty(
            &object,
            0,
            &mat4_identity(),
            &mut walk,
            &mut stack,
            visibility,
        )?;
    }
    Ok(resolver.instances)
}

impl<'a> Blend<'a> {
    /// Expand linked collection IDs relative to this document's location.
    pub fn open_linked_files(&self, location: &Path) -> LinkedFiles<'_> {
        LinkedFiles {
            root: self,
            libraries: self
                .libraries()
                .next()
                .and_then(|_| crate::library::resolve_file_libraries(self, location)),
        }
    }

    /// Iterate typed collections (`GR` IDs) in file order.
    pub fn collections(&self) -> impl Iterator<Item = Collection> + '_ {
        self.ids("GR").map(Collection::from_value)
    }

    /// Resolve nested Empty collection instances reachable from `roots`.
    ///
    /// `objects` must contain every `OB` record (as from [`Blend::objects`]),
    /// optionally with animation/constraint-evaluated `matrix_world` values.
    /// `roots` contains the addresses of objects belonging to the scene; only
    /// Empties in this set start new collection instances. Existing direct
    /// objects are not returned, only their instances.
    pub fn collection_instances(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
    ) -> Result<Vec<Instance>> {
        self.collection_instances_with(
            objects,
            roots,
            InstanceMode::Render,
            InstanceLimits::default(),
        )
    }

    /// Like [`Self::collection_instances`] with an explicit visibility mode and bounds.
    pub fn collection_instances_with(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
        mode: InstanceMode,
        limits: InstanceLimits,
    ) -> Result<Vec<Instance>> {
        resolve_all(
            &LinkedFiles {
                root: self,
                libraries: None,
            },
            objects,
            roots,
            mode,
            limits,
        )
    }
}
