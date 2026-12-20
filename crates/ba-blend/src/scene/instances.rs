//! Resolve Empty collection instances, including nested Empties and collections.
//!
//! Blender expands an Empty with `OB_DUPLICOLLECTION` and an `instance_collection`
//! pointer into transformed copies of every object reachable from that collection.
//! Direct members precede child collections; an object listed more than once in
//! the same collection tree appears once. Collection `instance_offset` is applied
//! in the Empty's local space before the Empty's world transform. Nested Empties
//! compose their collection transform with the enclosing collection transform.
//!
//! This is an opt-in view over authored records: the direct `Blend::objects()`
//! iterator, object edit sidecar and unfaithful save paths are unchanged.

use super::{Mat4, Object, Visibility, mat4_identity, mat4_mul};
use crate::{Blend, Error, Result, Value};
use std::collections::{HashMap, HashSet};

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
            max_instances: 1_000_000,
            max_work: 4_000_000,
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
    /// Visibility after combining the source object, collection flags and enclosing Empties.
    pub visibility: Visibility,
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

#[derive(Debug, Clone, Copy)]
struct Member {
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

struct CollectionReader<'a> {
    blend: &'a Blend<'a>,
    budget: usize,
    /// Object addresses in Blender's collection object-cache order.
    order: Vec<Member>,
    index: HashMap<u64, usize>,
    path: HashSet<u64>,
}

impl<'a> CollectionReader<'a> {
    fn visit(
        &mut self,
        old: u64,
        hidden_render: bool,
        hidden_viewport: bool,
        hidden_select: bool,
    ) -> Result<()> {
        if self.path.len() >= 64 {
            return Err(Error::Invalid("collection nesting limit"));
        }
        if old == 0 || !self.path.insert(old) {
            return Ok(());
        }
        let blend = self.blend;
        let Some(collection) = blend
            .get(old)
            .filter(|v| matches!(v.ty(), "Collection" | "Group"))
        else {
            self.path.remove(&old);
            return Ok(());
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
            if let Some(&index) = self.index.get(&object) {
                self.order[index].merge(hidden_render, hidden_viewport, hidden_select);
            } else {
                self.index.insert(object, self.order.len());
                self.order.push(Member {
                    old: object,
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
            if child != 0 {
                children.push(child);
            }
        }
        for child in children {
            self.visit(child, hidden_render, hidden_viewport, hidden_select)?;
        }
        self.path.remove(&old);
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

struct Resolver<'a> {
    blend: &'a Blend<'a>,
    objects: HashMap<u64, &'a Object>,
    mode: InstanceMode,
    limits: InstanceLimits,
    work: usize,
    instances: Vec<Instance>,
}

impl<'a> Resolver<'a> {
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
        matrix: Mat4,
        path: Vec<u64>,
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
            path,
            visibility,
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
        prefix: &Mat4,
        path: &mut Vec<u64>,
        stack: &mut Vec<u64>,
        inherited: Visibility,
        depth: usize,
    ) -> Result<()> {
        if !empty.is_collection_instance() || stack.contains(&empty.old) {
            return Ok(());
        }
        if depth >= self.limits.max_depth {
            return Ok(());
        }
        let collection_old = empty.instance_collection;
        let Some(collection) = self
            .blend
            .get(collection_old)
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
            blend: self.blend,
            budget: self.work,
            order: Vec::new(),
            index: HashMap::new(),
            path: HashSet::new(),
        };
        reader.visit(collection_old, false, false, false)?;
        self.work = reader.budget;

        stack.push(empty.old);
        path.push(empty.old);
        path.push(collection_old);
        for member in reader.order {
            self.tick_work()?;
            let Some(&source) = self.objects.get(&member.old) else {
                continue;
            };
            if !self.visible(member, source) {
                continue;
            }
            // Blender's collection dupli skips the instancing Empty itself.
            if source.old == empty.old {
                continue;
            }
            let visibility = self.effective_visibility(source, member, &inherited);
            let matrix = mat4_mul(&source.matrix_world, &space);
            let mut instance_path = path.clone();
            instance_path.push(source.old);
            self.push(source, matrix, instance_path, visibility)?;
            if source.is_collection_instance() {
                self.expand_empty(source, &space, path, stack, visibility, depth + 1)?;
            }
        }
        path.truncate(path.len().saturating_sub(2));
        stack.pop();
        Ok(())
    }
}

impl<'a> Blend<'a> {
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
        let mut resolver = Resolver {
            blend: self,
            objects: objects.iter().map(|o| (o.old, o)).collect(),
            mode,
            limits,
            work: limits.max_work,
            instances: Vec::new(),
        };
        let mut path = Vec::new();
        let mut stack = Vec::new();
        for object in objects {
            if !roots.contains(&object.old) || !object.is_collection_instance() {
                continue;
            }
            let hidden = match mode {
                InstanceMode::Render => object.hide_render,
                InstanceMode::Viewport => object.hide_viewport,
            };
            if hidden {
                continue;
            }
            resolver.expand_empty(
                object,
                &mat4_identity(),
                &mut path,
                &mut stack,
                Visibility::default(),
                0,
            )?;
        }
        Ok(resolver.instances)
    }
}
