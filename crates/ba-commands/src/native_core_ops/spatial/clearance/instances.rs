//! The mesh objects an empty places in the scene by instancing a collection, and what the
//! scene has to hold for them to be evaluated.

use crate::native_core_ops::geom::math::{identity, mat_mul, with_translation};
use crate::native_core_ops::geom::{M4, ObjectInfo, capture};
use ba_data_abi::blend::scene::Object;
use ba_data_abi::blend::{Blend, Value};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{CommandError, ErrorCode};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Object.transflag bit of an object that instances a collection.
const INSTANCES_COLLECTION: i16 = 1 << 8;
/// How deep instancers may nest inside instanced collections.
const MAX_DEPTH: usize = 32;
/// How an expansion that meets a name two objects of the scene have begins its refusal.
pub(super) const SHARED_NAME: &str = "more than one object of the scene is named";

/// Whether an object is an empty set to instance a collection, with or without one.
pub(super) fn instances_collection(object: &Object) -> bool {
    object.object_type == 0
        && object.transflag & INSTANCES_COLLECTION != 0
        && (object.instance_type < 0 || object.instance_type == 3)
}

/// Every object of the file with what the scene knows of it, joined by the object itself:
/// a linked object and a local one can share a name.
pub(super) fn described(engine: &NativeEngine) -> Result<Vec<(Object, ObjectInfo)>, CommandError> {
    let mut infos = capture::objects(engine)?.into_iter();
    let mut out = Vec::with_capacity(infos.len());
    // The scene is described object by object in the file's order.
    for object in engine.document().objects() {
        let Some(info) = infos.next().filter(|info| info.name == object.name) else {
            return Err(CommandError::new(
                ErrorCode::InternalError,
                "the scene's objects could not be told apart",
            ));
        };
        out.push((object, info));
    }
    Ok(out)
}

/// One mesh object as an instancer places it.
pub(super) struct Member {
    pub name: String,
    /// Where the instance puts the object's own space in the world.
    pub world: M4,
}

/// A datablock by name and by the address that tells it from others of that name.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Named {
    pub name: String,
    pub old: u64,
}

struct Entry {
    name: String,
    /// The evaluated world matrix in the scene, the stored one outside it.
    world: M4,
    in_scene: bool,
    mesh: bool,
    hide_render: bool,
    instancer: bool,
    collection: u64,
}

/// What instancing a collection places.
struct Instanced {
    /// Every object of the collection and of the collections below it, each once: its own
    /// objects first, then each child collection's in turn.
    objects: Vec<u64>,
    /// The point an instancer puts at its own origin.
    offset: [f64; 3],
}

/// The file's objects as collection instances read them, at the frame the scene is at.
pub(super) struct Instances<'a> {
    file: &'a Blend<'static>,
    objects: HashMap<u64, Entry>,
    /// Names more than one object of the scene has: a surface is read by name.
    shared: HashSet<String>,
    /// The collections read so far.
    collections: RefCell<HashMap<u64, Rc<Instanced>>>,
}

/// What an instancer places and what it reads to place it.
#[derive(Default)]
pub(super) struct Placed {
    pub members: Vec<Member>,
    /// The members and nested instancers the scene does not hold. Nothing evaluates them:
    /// their transforms and meshes are the stored ones, of whichever frame they were
    /// written at.
    pub outside: Vec<Named>,
    /// Every member and nested instancer, each once.
    read: Vec<u64>,
    /// The collections instanced, outermost first.
    collections: Vec<u64>,
}

struct Walk<'a> {
    scene: &'a Instances<'a>,
    /// The instancers being expanded, outermost first: one met again instances itself.
    expanding: Vec<u64>,
    seen: HashSet<u64>,
    out: Placed,
}

impl<'a> Instances<'a> {
    pub(super) fn read(engine: &'a NativeEngine) -> Result<Self, CommandError> {
        let mut objects = HashMap::new();
        let mut names = HashSet::new();
        let mut shared = HashSet::new();
        for (object, info) in described(engine)? {
            if info.in_scene && !names.insert(object.name.clone()) {
                shared.insert(object.name.clone());
            }
            objects.insert(
                object.old,
                Entry {
                    world: info.matrix_world,
                    in_scene: info.in_scene,
                    mesh: object.kind == "MESH",
                    hide_render: object.hide_render,
                    instancer: instances_collection(&object),
                    collection: object.instance_collection,
                    name: object.name,
                },
            );
        }
        Ok(Self {
            file: engine.document(),
            objects,
            shared,
            collections: RefCell::default(),
        })
    }

    /// Whether more than one object of the scene has this name.
    pub(super) fn shared(&self, name: &str) -> bool {
        self.shared.contains(name)
    }

    /// The mesh objects the instancer at `root` places, nested instancers followed, or why
    /// they cannot be told. Objects hidden from renders are left out, as are their own
    /// instances.
    pub(super) fn members(&self, root: u64) -> Result<Placed, String> {
        let mut walk = Walk {
            scene: self,
            expanding: Vec::new(),
            seen: HashSet::new(),
            out: Placed::default(),
        };
        walk.object(root, &identity(), 0)?;
        Ok(walk.out)
    }

    /// What instancing the collection at `old` places; None when there is no collection
    /// there. A collection is read once, however often it is instanced, and each of the
    /// collections below it once, however they link to each other.
    fn collection(&self, old: u64) -> Option<Rc<Instanced>> {
        if let Some(known) = self.collections.borrow().get(&old) {
            return Some(Rc::clone(known));
        }
        let collection = |old: u64| self.file.get(old).filter(|c| is_collection(*c));
        let root = collection(old).filter(|_| old != 0)?;
        let mut objects = Vec::new();
        let (mut visited, mut listed) = (HashSet::new(), HashSet::new());
        let mut pending = vec![old];
        while let Some(old) = pending.pop() {
            let Some(collection) = collection(old).filter(|_| visited.insert(old)) else {
                continue;
            };
            for link in collection.list("gobject") {
                let object = link.ptr("ob");
                if object != 0 && listed.insert(object) {
                    objects.push(object);
                }
            }
            let first = pending.len();
            pending.extend(
                collection
                    .list("children")
                    .map(|child| child.ptr("collection")),
            );
            pending[first..].reverse();
        }
        let instanced = Rc::new(Instanced {
            objects,
            offset: instance_offset(root),
        });
        self.collections
            .borrow_mut()
            .insert(old, Rc::clone(&instanced));
        Some(instanced)
    }

    /// The objects outside the scene that the instancers at `roots` read, with all that
    /// those in turn follow: their parents, the targets of their constraints and the
    /// objects their modifiers use. As collections to link below the scene's own where one
    /// holds them, the instanced ones first, else one by one.
    fn linking(&self, roots: &[u64]) -> Linking {
        let mut outside: Vec<u64> = Vec::new();
        let mut listed = HashSet::new();
        let mut collections = Vec::new();
        let mut pending = Vec::new();
        for &root in roots {
            // What cannot be expanded is reported when the instancer is read.
            let Ok(placed) = self.members(root) else {
                continue;
            };
            for collection in placed.collections {
                if !collections.contains(&collection) {
                    collections.push(collection);
                }
            }
            pending.extend(placed.read);
        }
        // Each object is followed once, so objects that follow each other end the search.
        let mut followed = HashSet::new();
        while let Some(old) = pending.pop() {
            let Some(entry) = self.objects.get(&old).filter(|_| followed.insert(old)) else {
                continue;
            };
            if !entry.in_scene && listed.insert(old) {
                outside.push(old);
            }
            // What the scene holds is evaluated with all it follows already.
            pending.extend(
                self.follows(old)
                    .into_iter()
                    .filter(|target| self.objects.get(target).is_some_and(|t| !t.in_scene)),
            );
        }
        // By address, whatever order they were followed in.
        outside.sort_unstable();
        let named = |old: u64, name: &str| Named {
            name: name.to_string(),
            old,
        };
        // A collection joins the scene with all it holds. One that would bring a name the
        // scene has, or one name twice, would make that name ambiguous for the read, so
        // what is needed of it joins one by one instead.
        let scene_names: HashSet<&str> = self
            .objects
            .values()
            .filter(|entry| entry.in_scene)
            .map(|entry| entry.name.as_str())
            .collect();
        let clashes = |instanced: &Instanced| {
            let mut brought = HashSet::new();
            instanced
                .objects
                .iter()
                .filter_map(|old| self.objects.get(old))
                .filter(|entry| !entry.in_scene)
                .any(|entry| {
                    scene_names.contains(entry.name.as_str())
                        || !brought.insert(entry.name.as_str())
                })
        };
        let mut covered = HashSet::new();
        let mut linking = Linking::default();
        let mut cover = |collection: u64, linking: &mut Linking| {
            let (Some(instanced), Some(value)) =
                (self.collection(collection), self.file.get(collection))
            else {
                return;
            };
            if clashes(&instanced) {
                return;
            }
            let needs: Vec<Named> = instanced
                .objects
                .iter()
                .filter(|old| listed.contains(*old) && covered.insert(**old))
                .filter_map(|old| Some(named(*old, &self.objects.get(old)?.name)))
                .collect();
            if !needs.is_empty() {
                linking
                    .collections
                    .push((named(collection, value.id_name()), needs));
            }
        };
        for collection in collections {
            cover(collection, &mut linking);
        }
        // What the instanced collections leave out joins with any collection that holds
        // it: one edit of the scene brings in all a collection holds.
        let brought: usize = linking.collections.iter().map(|c| c.1.len()).sum();
        if outside.len() > brought {
            let mut holders: HashMap<u64, u64> = HashMap::new();
            for collection in self.file.ids("GR").filter(|c| is_collection(*c)) {
                for link in collection.list("gobject") {
                    holders.entry(link.ptr("ob")).or_insert(collection.old());
                }
            }
            let held: Vec<u64> = outside
                .iter()
                .filter_map(|old| holders.get(old).copied())
                .collect();
            for collection in held {
                cover(collection, &mut linking);
            }
        }
        linking.objects = outside
            .iter()
            .filter(|old| !covered.contains(*old))
            .filter_map(|old| Some(named(*old, &self.objects.get(old)?.name)))
            .collect();
        linking
    }

    /// The objects the object at `old` points at: from its own record, from its
    /// constraints and their targets and from its modifiers.
    fn follows(&self, old: u64) -> Vec<u64> {
        let Some(object) = self.file.get(old) else {
            return Vec::new();
        };
        let mut records = vec![object];
        for constraint in object.list("constraints") {
            records.extend(constraint.follow("data"));
            records.push(constraint);
        }
        records.extend(object.list("modifiers"));
        let mut out = Vec::new();
        let dna = self.file.dna();
        for record in records {
            let mut parts = vec![record];
            parts.extend(record.list("targets"));
            for part in parts {
                let Some(structure) = dna.find(part.ty()).and_then(|sdna| dna.structure(sdna))
                else {
                    continue;
                };
                for field in structure
                    .fields
                    .iter()
                    .filter(|f| f.pointer && f.count == 1)
                {
                    let target = part.ptr(dna.field_name(field));
                    if target != old && self.objects.contains_key(&target) {
                        out.push(target);
                    }
                }
            }
        }
        out
    }
}

impl Walk<'_> {
    fn object(&mut self, old: u64, parent: &M4, depth: usize) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("Recursive collection instance".into());
        }
        let scene = self.scene;
        let Some(entry) = scene.objects.get(&old) else {
            return Err("an object of the instanced collection is not in this file".into());
        };
        if depth > 0 && (entry.instancer || entry.mesh) && self.seen.insert(old) {
            self.out.read.push(old);
            if !entry.in_scene {
                self.out.outside.push(Named {
                    name: entry.name.clone(),
                    old,
                });
            }
        }
        // What the scene evaluates is read by name: of two objects with one name, either
        // could be the one whose transform or mesh comes back.
        if (entry.instancer || entry.mesh) && entry.in_scene && scene.shared.contains(&entry.name) {
            return Err(format!("{SHARED_NAME} '{}'", entry.name));
        }
        let world = mat_mul(parent, &entry.world);
        if entry.instancer {
            // An instancer inside what it instances would place itself without end.
            if self.expanding.contains(&old) {
                return Err("Recursive collection instance".into());
            }
            let instanced = scene
                .collection(entry.collection)
                .ok_or_else(|| format!("collection instance '{}' has no collection", entry.name))?;
            if !self.out.collections.contains(&entry.collection) {
                self.out.collections.push(entry.collection);
            }
            let offset = instanced.offset.map(|x| -x);
            let space = mat_mul(&world, &with_translation(&identity(), offset));
            self.expanding.push(old);
            for &child in &instanced.objects {
                let hidden = scene.objects.get(&child).is_some_and(|c| c.hide_render);
                if !hidden {
                    self.object(child, &space, depth + 1)?;
                }
            }
            self.expanding.pop();
        } else if entry.mesh {
            self.out.members.push(Member {
                name: entry.name.clone(),
                world,
            });
        } else if depth == 0 {
            return Err("Expected a mesh or collection instance".into());
        }
        Ok(())
    }
}

fn is_collection(value: Value<'_>) -> bool {
    matches!(value.ty(), "Collection" | "Group")
}

fn instance_offset(collection: Value<'_>) -> [f64; 3] {
    let field = if collection.field("instance_offset").is_some() {
        "instance_offset"
    } else {
        "dupli_ofs"
    };
    let offset = collection.floats::<3>(field);
    if offset.iter().all(|x| x.is_finite()) {
        offset.map(f64::from)
    } else {
        [0.0; 3]
    }
}

/// What has to join the scene for instancers to be evaluated: the engine evaluates only
/// the objects its scene holds.
#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct Linking {
    /// Collections to link below the scene's own, each with the objects that is for.
    pub collections: Vec<(Named, Vec<Named>)>,
    /// Objects no collection holds, to link one by one.
    pub objects: Vec<Named>,
}

impl Linking {
    pub(super) fn is_empty(&self) -> bool {
        self.collections.is_empty() && self.objects.is_empty()
    }
}

/// What has to join the scene for the instancers at `roots` to be evaluated.
pub(super) fn linking(engine: &NativeEngine, roots: &[u64]) -> Result<Linking, CommandError> {
    Ok(Instances::read(engine)?.linking(roots))
}
