//! Drivers and F-curves read from the document: what scene.object_inspect lists and what
//! scene.validate checks.
//!
//! Whether a driver can run is decided here, against the document, the same way for both
//! commands: its driven property and each variable's target must name something that exists.
//! The validity flags a file stores are not kept up to date by edits, so they only speak for
//! a path nothing here can judge.

use super::props;
use ba_data_abi::blend::{Blend, Value as Record};
use ba_core::dom::NativeEngine;
use ba_core::dom::drivers::driver_expression_is_simple_with_self;
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub(in crate::native_core_ops::scene) const FCURVE_MUTED: i64 = 1 << 4;
pub(in crate::native_core_ops::scene) const FCURVE_DISABLED: i64 = 1 << 10;
const DRIVER_SCRIPTED: i64 = 1;
const DRIVER_FLAG_USE_SELF: i64 = 1 << 6;
const SINGLE_PROP: i64 = 0;
const ROTATION_DIFF: i64 = 1;
const LOC_DIFF: i64 = 2;
pub(in crate::native_core_ops::scene) const TRANSFORMS: i64 = 3;
const CONTEXT_PROP: i64 = 4;
const TARGET_LOCAL_SPACE: i64 = 1 << 2;
const TARGET_LOCAL_CONSTRAINTS: i64 = 1 << 3;
const TARGET_INVALID: i64 = 1 << 4;

/// The `bpy.data` collection a datablock of this two-letter code lives in: the collections
/// the engine's property paths start from, and the ones only a file's blocks name.
fn data_collection(code: &str) -> Option<&'static str> {
    const COLLECTIONS: [(&str, &str); 41] = [
        ("SC", "scenes"),
        ("OB", "objects"),
        ("ME", "meshes"),
        ("CU", "curves"),
        ("CV", "hair_curves"),
        ("MB", "metaballs"),
        ("LA", "lights"),
        ("CA", "cameras"),
        ("TE", "textures"),
        ("IM", "images"),
        ("BR", "brushes"),
        ("LT", "lattices"),
        ("AR", "armatures"),
        ("AC", "actions"),
        ("NT", "node_groups"),
        ("MA", "materials"),
        ("WO", "worlds"),
        ("GR", "collections"),
        ("SR", "screens"),
        ("SN", "screens"),
        ("WS", "workspaces"),
        ("PL", "palettes"),
        ("PC", "paint_curves"),
        ("CF", "cache_files"),
        ("TX", "texts"),
        ("SO", "sounds"),
        ("SP", "speakers"),
        ("MC", "movieclips"),
        ("MS", "masks"),
        ("LS", "freestyle_lines"),
        ("PS", "particles"),
        ("PA", "particles"),
        ("LP", "lightprobes"),
        ("GP", "grease_pencils"),
        ("GD", "grease_pencils"),
        ("VS", "volumes"),
        ("VO", "volumes"),
        ("VF", "fonts"),
        ("LI", "libraries"),
        ("PT", "pointclouds"),
        ("KE", "shape_keys"),
    ];
    COLLECTIONS
        .iter()
        .find_map(|(known, collection)| (*known == code).then_some(*collection))
}
/// The datablock's path from `bpy.data`, e.g. `objects["Crate"]`.
pub(in crate::native_core_ops::scene) fn data_path(id: Record<'_>) -> Option<String> {
    let full = id.string("id.name");
    let collection = data_collection(full.get(..2)?)?;
    Some(format!(
        "{collection}[{}]",
        Value::String(id.id_name().to_string())
    ))
}

/// The datablock's path as the engine's property paths reach it. Shape keys are no collection
/// of their own there: they are reached through the mesh, curve or lattice they belong to.
fn engine_path(id: Record<'_>) -> Option<String> {
    if id.ty() != "Key" {
        return data_path(id);
    }
    let owner = id.follow("from").filter(|owner| owner.ty() != "ID")?;
    Some(format!("{}.shape_keys", data_path(owner)?))
}

/// The drivers of a datablock: each F-curve with its driver, at its position in the list.
pub(in crate::native_core_ops::scene) fn drivers(
    id: Record<'_>,
) -> impl Iterator<Item = (usize, Record<'_>, Record<'_>)> {
    id.follow("adt")
        .filter(|adt| adt.ty() == "AnimData")
        .into_iter()
        .flat_map(|adt| adt.list("drivers").enumerate())
        .filter_map(|(position, curve)| {
            let driver = curve
                .follow("driver")
                .filter(|driver| driver.ty() == "ChannelDriver")?;
            Some((position, curve, driver))
        })
}

/// Whether the driver computes an expression rather than a sum, average or extreme of its
/// variables.
pub(in crate::native_core_ops::scene) fn scripted(driver: Record<'_>) -> bool {
    driver.int("type") == DRIVER_SCRIPTED
}

pub(in crate::native_core_ops::scene) fn variables(driver: Record<'_>) -> Vec<Record<'_>> {
    driver
        .list("variables")
        .filter(|var| var.ty() == "DriverVar")
        .collect()
}

pub(in crate::native_core_ops::scene) fn targets(variable: Record<'_>) -> Vec<Record<'_>> {
    let count = usize::try_from(variable.int("num_targets")).unwrap_or(0);
    let Some(field) = variable.field("targets") else {
        return Vec::new();
    };
    // No more than the variable has room for.
    (0..count).map_while(|index| field.at(index)).collect()
}

/// Whether a target reads the object's own channels rather than its place in the world.
pub(in crate::native_core_ops::scene) fn reads_local_space(target: Record<'_>) -> bool {
    target.int("flag") & (TARGET_LOCAL_SPACE | TARGET_LOCAL_CONSTRAINTS) != 0
}

/// Whether a variable reads a transform (of an object or a bone) rather than a property.
pub(in crate::native_core_ops::scene) fn reads_transform(variable: Record<'_>) -> bool {
    matches!(variable.int("type"), TRANSFORMS | ROTATION_DIFF | LOC_DIFF)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// What the document says of a property path.
enum Resolution {
    /// The path leads to a property; an array comes with its length.
    Found(Option<usize>),
    /// The document shows the path leads nowhere.
    Missing,
    /// Nothing here can tell.
    Unknown,
}

/// One step of a property path, with where it ends in the path's text.
struct Step {
    part: Part,
    end: usize,
}

enum Part {
    /// `.name`: a property of the record the path has reached.
    Field(String),
    /// `["name"]` or `['name']`: an item of a collection by name, or a custom property.
    Key(String),
    /// `[3]`: an item of a collection, or an element of an array.
    Index(i64),
}

/// A leading `["key"]` or `['key']`: the key and what follows it.
fn quoted_key(path: &str) -> Option<(String, &str)> {
    let rest = path.strip_prefix('[')?;
    let quote = rest.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let rest = &rest[1..];
    let mut key = String::new();
    let mut chars = rest.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' => key.push(chars.next()?.1),
            c if c == quote => return rest[at + 1..].strip_prefix(']').map(|rest| (key, rest)),
            _ => key.push(c),
        }
    }
    None
}

/// The steps of a path, or None when the text is not a path: an empty name, an unclosed or
/// unreadable subscript, nothing at all.
fn steps(path: &str) -> Option<Vec<Step>> {
    let mut out = Vec::new();
    let mut rest = path;
    while !rest.is_empty() {
        let part;
        if rest.starts_with('[') {
            if let Some((key, after)) = quoted_key(rest) {
                (part, rest) = (Part::Key(key), after);
            } else {
                let close = rest.find(']')?;
                let index = rest[1..close].trim().parse().ok()?;
                (part, rest) = (Part::Index(index), &rest[close + 1..]);
            }
        } else {
            // The first name stands alone; every later one follows a dot.
            let name = if out.is_empty() {
                rest
            } else {
                rest.strip_prefix('.')?
            };
            let end = name.find(['.', '[']).unwrap_or(name.len());
            if end == 0 {
                return None;
            }
            (part, rest) = (Part::Field(name[..end].to_string()), &name[end..]);
        }
        out.push(Step {
            part,
            end: path.len() - rest.len(),
        });
    }
    (!out.is_empty()).then_some(out)
}

/// Where a record keeps its custom properties: `Some(None)` when it has none set, None when
/// this kind of record keeps them somewhere this reader does not know.
fn property_group(record: Record<'_>) -> Option<Option<Record<'_>>> {
    let pointer = match record.ty() {
        // A geometry-nodes modifier's inputs are properties of its settings.
        "NodesModifierData" => "settings.properties",
        "Bone" | "bPoseChannel" | "bNode" => "prop",
        _ if record.field("id.name").is_some() => "id.properties",
        _ => return None,
    };
    Some(
        record
            .follow(pointer)
            .filter(|group| group.ty() == "IDProperty"),
    )
}

/// What following a step did.
enum Walk<'a> {
    /// The path went on into another record, using this many steps.
    Into(Record<'a>, usize),
    /// The document has decided the path.
    Done(Resolution),
    /// The step names a property of the record: the engine reads it, if it can.
    Property,
}

/// Records of one owner by name: the first of each name.
type Named<'a> = HashMap<&'a str, Record<'a>>;

/// Reads property paths against the document, for one command. The bones of each armature
/// and the pose channels of each object are read once, however many paths name one.
pub(in crate::native_core_ops::scene) struct Paths<'a> {
    pub engine: &'a NativeEngine,
    bones: RefCell<HashMap<u64, Rc<Named<'a>>>>,
    channels: RefCell<HashMap<u64, Rc<Named<'a>>>>,
}

impl<'a> Paths<'a> {
    pub(in crate::native_core_ops::scene) fn new(engine: &'a NativeEngine) -> Self {
        Self {
            engine,
            bones: RefCell::default(),
            channels: RefCell::default(),
        }
    }

    /// The bones of an armature, anywhere in its tree. A file's tree can lead back into
    /// itself or share branches: a list is read up to the first record already read, whose
    /// own reading went on from there, so each record is read once however the lists are
    /// tied.
    fn bones(&self, armature: Record<'a>) -> Rc<Named<'a>> {
        if let Some(known) = self.bones.borrow().get(&armature.old()) {
            return known.clone();
        }
        let mut seen = HashSet::new();
        let mut named = Named::new();
        let mut pending = vec![(armature, "bonebase")];
        while let Some((owner, list)) = pending.pop() {
            for bone in owner.list(list) {
                if !seen.insert((bone.old(), bone.offset())) {
                    break;
                }
                if bone.ty() == "Bone" {
                    named.entry(bone.string("name")).or_insert(bone);
                    pending.push((bone, "childbase"));
                }
            }
        }
        let named = Rc::new(named);
        self.bones
            .borrow_mut()
            .insert(armature.old(), named.clone());
        named
    }

    /// The pose channel of a bone, which holds the bone's custom properties.
    fn pose_channel(&self, object: Record<'a>, bone: &str) -> Option<Record<'a>> {
        let known = self.channels.borrow().get(&object.old()).cloned();
        let channels = known.unwrap_or_else(|| {
            let mut named = Named::new();
            for channel in object
                .follow("pose")
                .into_iter()
                .flat_map(|pose| pose.list("chanbase"))
            {
                named.entry(channel.string("name")).or_insert(channel);
            }
            let named = Rc::new(named);
            self.channels
                .borrow_mut()
                .insert(object.old(), named.clone());
            named
        });
        channels.get(bone).copied()
    }

    /// Whether an object has a bone of this name. The armature decides: a pose channel can
    /// outlive its bone, and a bone can exist before the object has a pose. Only an object
    /// whose armature is not in the file (a library's) is judged by its pose.
    pub(in crate::native_core_ops::scene) fn object_bone(
        &self,
        object: Record<'a>,
        bone: &str,
    ) -> bool {
        match object.follow("data") {
            Some(armature) if armature.ty() == "bArmature" => {
                self.bones(armature).contains_key(bone)
            }
            Some(other) if other.ty() != "ID" => false,
            _ => self.pose_channel(object, bone).is_some(),
        }
    }

    /// Where `path` leads from the datablock `id`, whose own path from `bpy.data` is `base`.
    ///
    /// The path is broken only when the document shows it: text that is no path, a name no
    /// collection has, an index past what is there, a pointer to nothing on the way, a custom
    /// property that is not set. It is found when the document holds the property, or the
    /// engine reads it. A property the engine does not model, on a record whose properties
    /// this reader cannot enumerate, is unknown: what the file last recorded then stands.
    fn resolve(&self, id: Record<'a>, base: Option<&str>, path: &str) -> Resolution {
        let Some(steps) = steps(path) else {
            return Resolution::Missing;
        };
        // Items and elements are counted from the start.
        if steps
            .iter()
            .any(|step| matches!(step.part, Part::Index(index) if index < 0))
        {
            return Resolution::Missing;
        }
        let mut record = id;
        let mut at = 0;
        while at < steps.len() {
            let here = base.map(|base| match at {
                0 => base.to_string(),
                _ => format!("{base}.{}", &path[..steps[at - 1].end]),
            });
            match self.step(record, here.as_deref(), &steps[at..]) {
                Walk::Into(next, used) => (record, at) = (next, at + used),
                Walk::Done(resolution) => return resolution,
                Walk::Property => return self.property(base, path, &steps),
            }
        }
        if at < steps.len() {
            return Resolution::Unknown;
        }
        // The path names a record or a pointer, which is something, though no number.
        Resolution::Found(None)
    }

    /// Follow the first of `steps` from `record`, which the engine knows as `here`.
    fn step(&self, record: Record<'a>, here: Option<&str>, steps: &[Step]) -> Walk<'a> {
        let name = match &steps[0].part {
            Part::Key(_) => return Walk::Done(self.custom(record, steps)),
            // A record is not an array.
            Part::Index(_) => return Walk::Done(Resolution::Missing),
            Part::Field(name) => name.as_str(),
        };
        let more = steps.len() > 1;
        // Pointers the document holds, by the name a path uses and the member that stores it.
        let pointer = match (record.ty(), name) {
            ("Object", "data") => Some("data"),
            ("Object", "parent") => Some("parent"),
            ("Scene", "camera") => Some("camera"),
            ("Scene", "world") => Some("world"),
            (_, "node_tree") if record.field("nodetree").is_some() => Some("nodetree"),
            (_, "shape_keys") if record.field("key").is_some() => Some("key"),
            _ => None,
        };
        if let Some(pointer) = pointer {
            return match (record.ptr(pointer), record.follow(pointer)) {
                // A pointer to nothing is a value; anything past it is nowhere.
                (0, _) | (_, None) if more => Walk::Done(Resolution::Missing),
                (0, _) | (_, None) => Walk::Done(Resolution::Found(None)),
                // A library's datablock that is not in this file.
                (_, Some(next)) if next.ty() == "ID" => Walk::Done(Resolution::Unknown),
                (_, Some(next)) => Walk::Into(next, 1),
            };
        }
        if let Some(walk) = self.listed(record, name, steps) {
            return walk;
        }
        self.engine_step(here, name, steps)
    }

    /// A step into a collection the document lists: an item by name or by position.
    fn listed(&self, record: Record<'a>, name: &str, steps: &[Step]) -> Option<Walk<'a>> {
        let pick = steps.get(1).map(|step| &step.part);
        let missing = Walk::Done(Resolution::Missing);
        // An item of a list, by the member that names it.
        let item = |list: &'static str, named: &str| -> Walk<'a> {
            let mut items = record.list(list);
            let found = match pick {
                Some(Part::Key(key)) => items.find(|item| item.string(named) == key),
                Some(Part::Index(index)) => {
                    items.nth(usize::try_from(*index).unwrap_or(usize::MAX))
                }
                // The collection itself: many things, not one.
                _ => return Walk::Done(Resolution::Found(Some(items.count()))),
            };
            found.map_or(Walk::Done(Resolution::Missing), |item| Walk::Into(item, 2))
        };
        Some(match (record.ty(), name) {
            ("Object", "modifiers") => item("modifiers", "modifier.name"),
            ("Object", "constraints") => item("constraints", "name"),
            ("Key", "key_blocks") => item("block", "name"),
            ("bNodeTree", "nodes") => item("nodes", "name"),
            ("bNode", "inputs") => item("inputs", "name"),
            ("bNode", "outputs") => item("outputs", "name"),
            ("bArmature", "bones") => match pick {
                Some(Part::Key(bone)) => self
                    .bones(record)
                    .get(bone.as_str())
                    .map_or(missing, |bone| Walk::Into(*bone, 2)),
                // Bones are numbered in an order this reader does not keep.
                _ => Walk::Done(Resolution::Unknown),
            },
            ("Object", "pose") => {
                let (Some(Part::Field(bones)), Some(Part::Key(bone))) =
                    (pick, steps.get(2).map(|step| &step.part))
                else {
                    return None;
                };
                if bones != "bones" {
                    return None;
                }
                if !self.object_bone(record, bone) {
                    return Some(missing);
                }
                let custom = matches!(steps.get(3).map(|step| &step.part), Some(Part::Key(_)));
                match self.pose_channel(record, bone) {
                    Some(channel) => Walk::Into(channel, 3),
                    // A bone's own properties live on its pose channel: without one it has
                    // none. Its other properties are there once the object is posed.
                    None if custom => missing,
                    None => Walk::Done(Resolution::Unknown),
                }
            }
            ("Object", "material_slots") => {
                let slots = record
                    .file()
                    .object(record.old())
                    .map(|object| object.material_slots)
                    .unwrap_or_default();
                let slot = match pick {
                    Some(Part::Key(name)) => slots.iter().find(|slot| &slot.name == name),
                    Some(Part::Index(index)) => {
                        slots.get(usize::try_from(*index).unwrap_or(usize::MAX))
                    }
                    _ => return Some(Walk::Done(Resolution::Found(Some(slots.len())))),
                };
                let Some(slot) = slot else {
                    return Some(missing);
                };
                let material = record.get(slot.material).filter(|_| slot.material != 0);
                match (steps.get(2).map(|step| &step.part), material) {
                    (None, _) => Walk::Done(Resolution::Found(None)),
                    (Some(Part::Field(field)), Some(material)) if field == "material" => {
                        Walk::Into(material, 3)
                    }
                    // The slot's own few properties are there with or without a material.
                    (Some(Part::Field(field)), _)
                        if steps.len() == 3
                            && matches!(
                                field.as_str(),
                                "name" | "link" | "slot_index" | "material"
                            ) =>
                    {
                        Walk::Done(Resolution::Found(None))
                    }
                    (Some(_), None) => missing,
                    (Some(_), Some(_)) => Walk::Done(Resolution::Unknown),
                }
            }
            _ => return None,
        })
    }

    /// A step the document does not list, asked of the engine's typed readers: a pointer it
    /// follows, a collection it lists, or else a property.
    fn engine_step(&self, here: Option<&str>, name: &str, steps: &[Step]) -> Walk<'a> {
        let engine = self.engine;
        let Some(handle) = here.and_then(|here| engine.resolve(here).ok()) else {
            return Walk::Property;
        };
        let record = |handle| engine.value(handle).ok();
        match engine.ptr(handle, name) {
            Ok(None) if steps.len() > 1 => return Walk::Done(Resolution::Missing),
            Ok(None) => return Walk::Done(Resolution::Found(None)),
            Ok(Some(next)) => {
                return record(next)
                    .map_or(Walk::Done(Resolution::Unknown), |next| Walk::Into(next, 1));
            }
            Err(_) => {}
        }
        let Ok(items) = engine.collection_items(handle, name) else {
            return Walk::Property;
        };
        let named = |item: &ba_core::dom::Handle| {
            engine
                .get_json(*item, "name")
                .ok()
                .and_then(|name| name.as_str().map(str::to_string))
        };
        let found = match steps.get(1).map(|step| &step.part) {
            Some(Part::Key(key)) => items
                .iter()
                .find(|item| named(item).as_deref() == Some(key.as_str())),
            Some(Part::Index(index)) => items.get(usize::try_from(*index).unwrap_or(usize::MAX)),
            _ => return Walk::Done(Resolution::Found(Some(items.len()))),
        };
        match found.and_then(|item| record(*item)) {
            Some(item) => Walk::Into(item, 2),
            None => Walk::Done(Resolution::Missing),
        }
    }

    /// A custom property of `record`: `["key"]`, through nested groups, with an element index
    /// at most.
    fn custom(&self, record: Record<'a>, steps: &[Step]) -> Resolution {
        let Some(group) = property_group(record) else {
            return Resolution::Unknown;
        };
        let mut steps = steps.iter().map(|step| &step.part).peekable();
        let mut prop = group;
        while let Some(Part::Key(key)) = steps.peek() {
            prop = prop.and_then(|group| props::child(group, key));
            if prop.is_none() {
                return Resolution::Missing;
            }
            steps.next();
        }
        let len = prop.and_then(props::array_len);
        match (steps.next(), steps.next(), len) {
            (None, _, len) => Resolution::Found(len),
            (Some(Part::Index(index)), None, Some(len))
                if usize::try_from(*index).is_ok_and(|index| index < len) =>
            {
                Resolution::Found(None)
            }
            _ => Resolution::Missing,
        }
    }

    /// A property read through the engine. What the engine reads is there, and says how many
    /// elements it has: an element past them, or of what is no array, is not. What the engine
    /// does not read is unknown, whatever it says of why.
    fn property(&self, base: Option<&str>, path: &str, steps: &[Step]) -> Resolution {
        let Some(base) = base else {
            return Resolution::Unknown;
        };
        let read = |end: usize| {
            self.engine
                .rna_get_json(&format!("{base}.{}", &path[..end]))
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        };
        let len = |value: &Value| value.as_array().map(Vec::len);
        if let [.., before, last] = steps
            && let Part::Index(index) = last.part
            && let Some(whole) = read(before.end)
        {
            return match len(&whole) {
                Some(len) if usize::try_from(index).is_ok_and(|index| index < len) => {
                    Resolution::Found(None)
                }
                _ => Resolution::Missing,
            };
        }
        read(path.len()).map_or(Resolution::Unknown, |value| Resolution::Found(len(&value)))
    }
}
// ---------------------------------------------------------------------------
// Validity
// ---------------------------------------------------------------------------

/// Why a driver cannot run, with the variable and target at fault when one is.
pub(in crate::native_core_ops::scene) struct Broken {
    pub reason: &'static str,
    pub variable: Option<usize>,
    pub target: Option<usize>,
}

/// A variable's name is used as an identifier in the expression.
fn valid_variable_name(name: &str) -> bool {
    const KEYWORDS: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
        "try", "while", "with", "yield",
    ];
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
        && chars.all(|c| c == '_' || c.is_alphanumeric())
        && !KEYWORDS.contains(&name)
}

/// An expression that is not a simple one needs an interpreter, which this engine has not.
fn needs_interpreter(driver: Record<'_>, vars: &[Record<'_>]) -> bool {
    let names: Vec<String> = vars
        .iter()
        .map(|var| var.string("name").to_string())
        .collect();
    driver.int("type") == DRIVER_SCRIPTED
        && !driver_expression_is_simple_with_self(
            driver.string("expression"),
            &names,
            driver.int("flag") & DRIVER_FLAG_USE_SELF != 0,
        )
}

/// Whether a variable's target names something to read: a datablock that is in the file,
/// with a path that leads to one number for a property, an existing bone when one is named
/// for a transform. A path the document cannot decide is as valid as the file last recorded.
fn target_valid<'a>(paths: &Paths<'a>, kind: i64, target: Record<'a>) -> bool {
    let engine = paths.engine;
    let path = target.string("rna_path");
    // A variable reads one number: a whole array is not one.
    let judged = |resolution: Resolution| match resolution {
        Resolution::Found(elements) => elements.is_none(),
        Resolution::Missing => false,
        Resolution::Unknown => target.int("flag") & TARGET_INVALID == 0,
    };
    if kind == CONTEXT_PROP {
        // The active scene or, for the other choice, its view layer.
        let scene = engine
            .active_scene()
            .ok()
            .and_then(|scene| engine.value(scene).ok());
        let layer = engine
            .view_layer()
            .ok()
            .and_then(|layer| engine.value(layer).ok());
        return match (target.int("context_property"), scene, layer) {
            (0, Some(scene), _) => {
                judged(paths.resolve(scene, engine_path(scene).as_deref(), path))
            }
            (1, _, Some(layer)) => judged(paths.resolve(layer, None, path)),
            _ => false,
        };
    }
    let Some(id) = target
        .follow("id")
        .filter(|id| id.field("id.name").is_some())
    else {
        return false;
    };
    if kind == SINGLE_PROP {
        return judged(paths.resolve(id, engine_path(id).as_deref(), path));
    }
    let bone = target.string("pchan_name");
    id.ty() == "Object" && (bone.is_empty() || paths.object_bone(id, bone))
}

/// Why the driver of `curve` cannot run, or None when it can. `owner` is the datablock that
/// holds the driver and `base` its path from `bpy.data`, when it has one.
pub(in crate::native_core_ops::scene) fn driver_error<'a>(
    paths: &Paths<'a>,
    owner: Record<'a>,
    base: Option<&str>,
    curve: Record<'a>,
    driver: Record<'a>,
) -> Option<Broken> {
    let broken = |reason, variable, target| {
        Some(Broken {
            reason,
            variable,
            target,
        })
    };
    let index = curve.int("array_index");
    match paths.resolve(owner, base, curve.string("rna_path")) {
        Resolution::Missing => return broken("invalid_data_path", None, None),
        Resolution::Unknown if curve.int("flag") & FCURVE_DISABLED != 0 => {
            return broken("invalid_data_path", None, None);
        }
        Resolution::Found(len) => {
            let inside = match len {
                Some(len) => usize::try_from(index).is_ok_and(|index| index < len),
                None => index == 0,
            };
            if !inside {
                return broken("invalid_array_index", None, None);
            }
        }
        Resolution::Unknown => {}
    }
    let vars = variables(driver);
    if needs_interpreter(driver, &vars) {
        return broken("python_blocked", None, None);
    }
    for (index, var) in vars.iter().enumerate() {
        if !valid_variable_name(var.string("name")) {
            return broken("invalid_variable", Some(index), None);
        }
        let kind = var.int("type");
        for (at, target) in targets(*var).into_iter().enumerate() {
            if !target_valid(paths, kind, target) {
                return broken("invalid_target", Some(index), Some(at));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// scene.object_inspect's lists
// ---------------------------------------------------------------------------

fn variable_type(kind: i64) -> &'static str {
    match kind {
        ROTATION_DIFF => "ROTATION_DIFF",
        LOC_DIFF => "LOC_DIFF",
        TRANSFORMS => "TRANSFORMS",
        CONTEXT_PROP => "CONTEXT_PROP",
        _ => "SINGLE_PROP",
    }
}

/// The type of datablock a target expects, from the two-letter code it stores.
fn target_id_type(code: i64) -> &'static str {
    let bytes = (code as u16).to_le_bytes();
    match &bytes {
        b"ME" => "MESH",
        b"CU" => "CURVE",
        b"MB" => "META",
        b"MA" => "MATERIAL",
        b"TE" => "TEXTURE",
        b"IM" => "IMAGE",
        b"LT" => "LATTICE",
        b"LA" => "LIGHT",
        b"CA" => "CAMERA",
        b"KE" => "KEY",
        b"WO" => "WORLD",
        b"SC" => "SCENE",
        b"AR" => "ARMATURE",
        b"AC" => "ACTION",
        b"GR" => "COLLECTION",
        b"NT" => "NODETREE",
        b"PA" | b"PS" => "PARTICLE",
        b"LS" => "LINESTYLE",
        b"MC" => "MOVIECLIP",
        b"MS" => "MASK",
        b"CF" => "CACHEFILE",
        b"SP" => "SPEAKER",
        b"LP" => "LIGHT_PROBE",
        b"VO" | b"VS" => "VOLUME",
        b"CV" => "CURVES",
        b"PT" => "POINTCLOUD",
        b"GP" => "GREASEPENCIL_V3",
        b"GD" => "GREASEPENCIL",
        b"SO" => "SOUND",
        b"VF" => "FONT",
        b"TX" => "TEXT",
        b"BR" => "BRUSH",
        b"PL" => "PALETTE",
        b"PC" => "PAINTCURVE",
        b"WS" => "WORKSPACE",
        b"SR" | b"SN" => "SCREEN",
        b"LI" => "LIBRARY",
        _ => "OBJECT",
    }
}

fn transform_type(channel: i64) -> &'static str {
    const NAMES: [&str; 11] = [
        "LOC_X",
        "LOC_Y",
        "LOC_Z",
        "ROT_X",
        "ROT_Y",
        "ROT_Z",
        "SCALE_X",
        "SCALE_Y",
        "SCALE_Z",
        "SCALE_AVG",
        "ROT_W",
    ];
    usize::try_from(channel)
        .ok()
        .and_then(|channel| NAMES.get(channel))
        .copied()
        .unwrap_or("LOC_X")
}

fn transform_space(target: Record<'_>) -> &'static str {
    let flag = target.int("flag");
    if flag & TARGET_LOCAL_SPACE == 0 {
        "WORLD_SPACE"
    } else if flag & TARGET_LOCAL_CONSTRAINTS == 0 {
        "TRANSFORM_SPACE"
    } else {
        "LOCAL_SPACE"
    }
}

fn rotation_mode(mode: i64) -> &'static str {
    const NAMES: [&str; 11] = [
        "AUTO",
        "XYZ",
        "XZY",
        "YXZ",
        "YZX",
        "ZXY",
        "ZYX",
        "QUATERNION",
        "SWING_TWIST_X",
        "SWING_TWIST_Y",
        "SWING_TWIST_Z",
    ];
    usize::try_from(mode)
        .ok()
        .and_then(|mode| NAMES.get(mode))
        .copied()
        .unwrap_or("AUTO")
}

/// One target with the settings its variable type uses.
fn target_summary<'a>(paths: &Paths<'a>, kind: i64, target: Record<'a>) -> Value {
    let mut out = Map::new();
    out.insert(
        "id_type".into(),
        json!(target_id_type(target.int("idtype"))),
    );
    let id = target
        .follow("id")
        .map(|id| id.id_name())
        .filter(|name| !name.is_empty());
    out.insert("id".into(), json!(id));
    let bone = json!(target.string("pchan_name"));
    match kind {
        CONTEXT_PROP => {
            let property = match target.int("context_property") {
                1 => "ACTIVE_VIEW_LAYER",
                _ => "ACTIVE_SCENE",
            };
            out.insert("context_property".into(), json!(property));
            out.insert("data_path".into(), json!(target.string("rna_path")));
        }
        SINGLE_PROP => {
            out.insert("data_path".into(), json!(target.string("rna_path")));
        }
        TRANSFORMS => {
            let channel = target.int("transChan");
            out.insert("bone_target".into(), bone);
            out.insert("transform_type".into(), json!(transform_type(channel)));
            out.insert("transform_space".into(), json!(transform_space(target)));
            // The rotation channels: X, Y, Z and W.
            if matches!(channel, 3..=5 | 10) {
                out.insert(
                    "rotation_mode".into(),
                    json!(rotation_mode(target.int("rotation_mode"))),
                );
            }
        }
        LOC_DIFF => {
            out.insert("bone_target".into(), bone);
            out.insert("transform_space".into(), json!(transform_space(target)));
        }
        _ => {
            out.insert("bone_target".into(), bone);
        }
    }
    out.insert("is_valid".into(), json!(target_valid(paths, kind, target)));
    Value::Object(out)
}

/// Every driver of a datablock: its channel, expression, variables and targets, and whether
/// it can run. `source` says which of an object's datablocks it is.
pub(in crate::native_core_ops::scene) fn summaries<'a>(
    paths: &Paths<'a>,
    id: Option<Record<'a>>,
    source: &str,
) -> Vec<Value> {
    let Some(id) = id else {
        return Vec::new();
    };
    let base = data_path(id);
    let reached = engine_path(id);
    drivers(id)
        .map(|(position, curve, driver)| {
            let vars = variables(driver);
            let scripted = driver.int("type") == DRIVER_SCRIPTED;
            let variables: Vec<Value> = vars
                .iter()
                .map(|var| {
                    let kind = var.int("type");
                    json!({
                        "name": var.string("name"),
                        "type": variable_type(kind),
                        "is_valid": valid_variable_name(var.string("name")),
                        "targets": targets(*var)
                            .into_iter()
                            .map(|target| target_summary(paths, kind, target))
                            .collect::<Vec<_>>(),
                    })
                })
                .collect();
            json!({
                "source": source,
                "data_path": curve.string("rna_path"),
                "index": curve.int("array_index"),
                "rna_path": base
                    .as_ref()
                    .map(|base| format!("{base}.animation_data.drivers[{position}]"))
                    .unwrap_or_default(),
                "expression": driver.string("expression"),
                "is_simple_expression": scripted && !needs_interpreter(driver, &vars),
                "is_valid": driver_error(paths, id, reached.as_deref(), curve, driver).is_none(),
                "variables": variables,
            })
        })
        .collect()
}

/// The modifiers of one F-curve, each with its type and what that type is set to.
fn curve_modifiers(curve: Record<'_>) -> Vec<Value> {
    const MUTED: i64 = 1 << 3;
    let number = |value: f32| {
        let value = f64::from(value);
        json!(if value.is_finite() { value } else { 0.0 })
    };
    curve
        .list("modifiers")
        .map(|modifier| {
            let kind = match modifier.int("type") {
                1 => "GENERATOR",
                2 => "FNGENERATOR",
                3 => "ENVELOPE",
                4 => "CYCLES",
                5 => "NOISE",
                8 => "LIMITS",
                9 => "STEPPED",
                _ => "OTHER",
            };
            let mut out = Map::new();
            out.insert("type".into(), json!(kind));
            out.insert("mute".into(), json!(modifier.int("flag") & MUTED != 0));
            let data = modifier.follow("data");
            match (kind, data) {
                ("STEPPED", Some(data)) if data.ty() == "FMod_Stepped" => {
                    out.insert("frame_step".into(), number(data.float("step_size")));
                    out.insert("frame_offset".into(), number(data.float("offset")));
                }
                ("NOISE", Some(data)) if data.ty() == "FMod_Noise" => {
                    out.insert("strength".into(), number(data.float("strength")));
                    out.insert("scale".into(), number(data.float("size")));
                    out.insert("phase".into(), number(data.float("phase")));
                }
                _ => {}
            }
            Value::Object(out)
        })
        .collect()
}

/// The F-curves that animate an object: those of its action's slot, and the curves an
/// unlayered action lists itself. Curves of other slots animate other datablocks.
pub(in crate::native_core_ops::scene) fn fcurves(
    file: &Blend<'_>,
    object: Record<'_>,
) -> Vec<Value> {
    let Some(data) = ba_data_abi::blend::rig::anim_data(object).filter(|data| data.action != 0) else {
        return Vec::new();
    };
    let Some(record) = file.get(data.action) else {
        return Vec::new();
    };
    let Some(action) = ba_data_abi::blend::rig::action(record) else {
        return Vec::new();
    };
    action
        .fcurves
        .iter()
        .chain(action.slot_fcurves(data.slot_handle))
        .map(|curve| {
            // The curve's own record, for the modifiers its decoded form leaves out.
            let modifiers = record
                .get(curve.old)
                .filter(|raw| {
                    raw.ty() == "FCurve"
                        && raw.string("rna_path") == curve.rna_path
                        && raw.int("array_index") == i64::from(curve.array_index)
                })
                .map(curve_modifiers)
                .unwrap_or_default();
            json!({
                "data_path": curve.rna_path,
                "index": curve.array_index,
                "keyframe_count": curve.keyframes.len(),
                "modifiers": modifiers,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_datablock_kind_has_its_collection() {
        for (code, collection) in [
            ("OB", "objects"),
            ("SP", "speakers"),
            ("GP", "grease_pencils"),
            ("GD", "grease_pencils"),
            ("TX", "texts"),
            ("SO", "sounds"),
            ("VF", "fonts"),
            ("BR", "brushes"),
            ("KE", "shape_keys"),
            ("PA", "particles"),
            ("VO", "volumes"),
        ] {
            assert_eq!(data_collection(code), Some(collection), "{code}");
        }
        assert_eq!(data_collection("SK"), None);
        assert_eq!(data_collection("??"), None);
    }

    #[test]
    fn a_target_names_the_kind_of_datablock_it_expects() {
        let code = |text: &[u8; 2]| i64::from(u16::from_le_bytes(*text));
        for (stored, kind) in [
            (b"OB", "OBJECT"),
            (b"SP", "SPEAKER"),
            (b"GP", "GREASEPENCIL_V3"),
            (b"TX", "TEXT"),
            (b"BR", "BRUSH"),
            (b"VO", "VOLUME"),
            (b"PA", "PARTICLE"),
        ] {
            assert_eq!(target_id_type(code(stored)), kind);
        }
        // No code, or one no datablock has, is the default a new variable gets.
        assert_eq!(target_id_type(0), "OBJECT");
        assert_eq!(target_id_type(i64::MIN), "OBJECT");
    }

    #[test]
    fn a_key_is_quoted_either_way() {
        assert_eq!(quoted_key("[\"a b\"].x"), Some(("a b".to_string(), ".x")));
        assert_eq!(quoted_key("['a b'].x"), Some(("a b".to_string(), ".x")));
        assert_eq!(quoted_key("['it\\'s']"), Some(("it's".to_string(), "")));
        assert_eq!(
            quoted_key("[\"say \\\"hi\\\"\"]"),
            Some(("say \"hi\"".to_string(), ""))
        );
        // A quote of the other kind is part of the key; an unclosed key is no key.
        assert_eq!(quoted_key("['a\"b']"), Some(("a\"b".to_string(), "")));
        assert_eq!(quoted_key("[\"a']"), None);
        assert_eq!(quoted_key("[0]"), None);
    }

    #[test]
    fn a_path_is_read_as_steps_or_not_at_all() {
        let read = |path: &str| {
            steps(path).map(|steps| {
                steps
                    .iter()
                    .map(|step| match &step.part {
                        Part::Field(name) => format!(".{name}"),
                        Part::Key(key) => format!("[{key}]"),
                        Part::Index(index) => format!("#{index}"),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        };
        assert_eq!(read("location[2]").as_deref(), Some(".location #2"));
        assert_eq!(
            read("modifiers[\"a.b[0]\"]['c'].x[-1]").as_deref(),
            Some(".modifiers [a.b[0]] [c] .x #-1")
        );
        assert_eq!(read("[\"lift\"][ 3 ]").as_deref(), Some("[lift] #3"));
        assert_eq!(
            read("data.shape_keys.key_blocks[1].value").as_deref(),
            Some(".data .shape_keys .key_blocks #1 .value")
        );
        for broken in [
            "", ".", "a.", "a..b", ".a", "a[", "a[]", "a[x]", "a[\"b]", "a[1]b", "[\"a\"",
        ] {
            assert_eq!(read(broken), None, "{broken}");
        }
        // Each step knows where it ends, so the path up to it can be read back.
        let path = "nodes[\"Mix\"].inputs[0]";
        let ends: Vec<&str> = steps(path)
            .expect("steps")
            .iter()
            .map(|step| &path[..step.end])
            .collect();
        assert_eq!(
            ends,
            ["nodes", "nodes[\"Mix\"]", "nodes[\"Mix\"].inputs", path]
        );
    }
}
