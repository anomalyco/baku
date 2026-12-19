//! Typed armature and action views.
//!
//! Armatures expose bones in depth-first hierarchy order with their local and
//! armature-space rest data. Actions expose legacy `bAction.curves` F-Curves and
//! the layered Blender 4.4+/5.3 model (layers, strips, strip data, channel bags,
//! slots and per-slot channel bags). Everything is an owned snapshot.
//!
//! Malformed files are contained: shared/cyclic links are expanded once, and
//! traversal and keyframe allocation are capped (see the `MAX_*` constants).

use crate::{Blend, Value};
use std::collections::HashSet;

const MAX_BONES: usize = 16_384;
const MAX_SLOTS: usize = 4_096;
const MAX_LAYERS: usize = 1_024;
const MAX_STRIPS: usize = 4_096;
const MAX_STRIP_DATA: usize = 4_096;
const MAX_CHANNELBAGS: usize = 8_192;
const MAX_GROUPS: usize = 16_384;
const MAX_FCURVES: usize = 65_536;
const MAX_KEYS_PER_FCURVE: usize = 262_144;
const MAX_KEYS_PER_ACTION: usize = 262_144;

fn as_i32(v: Value<'_>, name: &str) -> i32 {
    i32::try_from(v.int(name)).unwrap_or(0)
}

fn as_i16(v: Value<'_>, name: &str) -> i16 {
    i16::try_from(v.int(name)).unwrap_or(0)
}

fn as_i8(v: Value<'_>, name: &str) -> i8 {
    i8::try_from(v.int(name)).unwrap_or(0)
}

fn as_u8(v: Value<'_>, name: &str) -> u8 {
    u8::try_from(v.int(name)).unwrap_or(0)
}

fn as_usize(v: Value<'_>, name: &str, cap: usize) -> usize {
    usize::try_from(v.int(name)).unwrap_or(0).min(cap)
}

fn mat4(v: Value<'_>, name: &str) -> [[f32; 4]; 4] {
    let f = v.floats::<16>(name);
    std::array::from_fn(|col| std::array::from_fn(|row| f[col * 4 + row]))
}

fn mat3(v: Value<'_>, name: &str) -> [[f32; 3]; 3] {
    let f = v.floats::<9>(name);
    std::array::from_fn(|col| std::array::from_fn(|row| f[col * 3 + row]))
}

fn field_string(v: Value<'_>, names: &[&str]) -> String {
    for name in names {
        if v.field(name).is_some() {
            return v.string(name).to_owned();
        }
    }
    String::new()
}

/// Follow a raw pointer array block using its sibling count field. Iteration is
/// limited both by the declared count and by the caller's cap.
fn pointer_values<'a>(
    owner: Value<'a>,
    field: &str,
    count_field: &str,
    cap: usize,
) -> Vec<Value<'a>> {
    owner
        .pointers(field)
        .take(as_usize(owner, count_field, cap))
        .filter_map(|old| owner.get(old))
        .collect()
}

fn layered_items<'a>(
    owner: Value<'a>,
    array_field: &str,
    count_field: &str,
    list_field: &str,
    cap: usize,
) -> Vec<Value<'a>> {
    if owner.field(array_field).is_some() {
        pointer_values(owner, array_field, count_field, cap)
    } else {
        owner.list(list_field).take(cap).collect()
    }
}

/// One armature datablock (`AR`).
#[derive(Debug, Clone)]
pub struct Armature {
    /// Address of the armature block.
    pub old: u64,
    /// ID name without the `AR` prefix.
    pub name: String,
    /// All bones in depth-first order: roots and children follow their ListBase order.
    pub bones: Vec<Bone>,
    /// Indices into [`Self::bones`] for the root bones.
    pub roots: Vec<usize>,
}

impl Armature {
    /// Find a bone by its (unique, within an armature) name.
    pub fn bone(&self, name: &str) -> Option<&Bone> {
        self.bones.iter().find(|bone| bone.name == name)
    }

    /// Iterate root bones in `bArmature.bonebase` order.
    pub fn root_bones(&self) -> impl Iterator<Item = &Bone> + '_ {
        self.roots.iter().filter_map(|&i| self.bones.get(i))
    }
}

/// One armature bone with local and rest-pose data.
#[derive(Debug, Clone)]
pub struct Bone {
    /// Address of the serialized `Bone` block.
    pub old: u64,
    /// Bone name (`Bone.name`).
    pub name: String,
    /// Index of the parent in [`Armature::bones`], or `None` for roots.
    pub parent: Option<usize>,
    /// Serialized `Bone.parent` address.
    pub parent_old: u64,
    /// Indices of the child bones in [`Armature::bones`].
    pub children: Vec<usize>,
    /// Head in edit/bone space.
    pub head: [f32; 3],
    /// Tail in edit/bone space.
    pub tail: [f32; 3],
    /// Roll in edit/bone space.
    pub roll: f32,
    /// Head in armature space (rest pose).
    pub arm_head: [f32; 3],
    /// Tail in armature space (rest pose).
    pub arm_tail: [f32; 3],
    /// Roll in armature space (rest pose).
    pub arm_roll: f32,
    /// Rest pose matrix in armature space (`Bone.arm_mat`) in Blender's
    /// column-major DNA order: `rest[3][0..3]` is the head translation.
    pub rest: [[f32; 4]; 4],
    /// Local bone-space orientation matrix (`Bone.bone_mat`).
    pub bone_mat: [[f32; 3]; 3],
    /// Bone length.
    pub length: f32,
    /// Raw `eBone_Flag` value.
    pub flag: i32,
    /// Number of B-Bone segments.
    pub segments: i16,
}

impl Bone {
    /// Alias for [`Self::rest`].
    pub const fn rest_matrix(&self) -> [[f32; 4]; 4] {
        self.rest
    }

    /// Resolve the parent bone in the owning armature.
    pub fn parent_bone<'a>(&self, armature: &'a Armature) -> Option<&'a Bone> {
        self.parent.and_then(|i| armature.bones.get(i))
    }

    /// Resolve the child bones in the owning armature.
    pub fn child_bones<'a>(&'a self, armature: &'a Armature) -> impl Iterator<Item = &'a Bone> {
        self.children.iter().filter_map(|&i| armature.bones.get(i))
    }
}

/// One action datablock (`AC`).
#[derive(Debug, Clone)]
pub struct Action {
    /// Address of the action block.
    pub old: u64,
    /// ID name without the `AC` prefix.
    pub name: String,
    /// Manually set playback range start (`frame_start`).
    pub frame_start: f32,
    /// Manually set playback range end (`frame_end`).
    pub frame_end: f32,
    /// `bAction.idroot` (ID type code, 0 if assigned lazily).
    pub idroot: i32,
    /// Legacy non-layered F-Curves (`bAction.curves`).
    pub fcurves: Vec<FCurve>,
    /// Slots declared by the action (Blender 4.4+).
    pub slots: Vec<ActionSlot>,
    /// Animation layers and their strips/channel bags (Blender 4.4+).
    pub layers: Vec<ActionLayer>,
}

impl Action {
    /// Find a slot by its numeric handle.
    pub fn slot(&self, handle: i32) -> Option<&ActionSlot> {
        self.slots.iter().find(|slot| slot.handle == handle)
    }

    /// Find a slot by its identifier string.
    pub fn slot_named(&self, name: &str) -> Option<&ActionSlot> {
        self.slots.iter().find(|slot| slot.name == name)
    }

    /// Iterate every channel bag in layer/strip order.
    pub fn channelbags(&self) -> impl Iterator<Item = &ActionChannelBag> {
        self.layers
            .iter()
            .flat_map(|layer| layer.strips.iter())
            .flat_map(|strip| strip.channelbags.iter())
    }

    /// Iterate layered F-Curves belonging to the slot with `handle`.
    pub fn slot_fcurves(&self, handle: i32) -> impl Iterator<Item = &FCurve> {
        self.channelbags()
            .filter(move |bag| bag.slot_handle == handle)
            .flat_map(|bag| bag.fcurves.iter())
    }

    /// Iterate legacy F-Curves followed by all layered channel-bag F-Curves.
    pub fn all_fcurves(&self) -> impl Iterator<Item = &FCurve> {
        self.fcurves
            .iter()
            .chain(self.channelbags().flat_map(|bag| bag.fcurves.iter()))
    }
}

/// An action slot (`ActionSlot`, Blender 4.4+). The identifier starts with the
/// two-letter ID code, e.g. `OBObject`.
#[derive(Debug, Clone)]
pub struct ActionSlot {
    /// Address of the slot block.
    pub old: u64,
    /// Slot identifier (`identifier` in 5.4, `name` in the 5.3 seed SDNA).
    pub name: String,
    /// Intended ID type code (0 if not set).
    pub idtype: i16,
    /// Stable numeric identifier used by channel bags and `AnimData`.
    pub handle: i32,
    /// Raw `eActionSlot_Flag` value.
    pub flag: i32,
}

impl ActionSlot {
    /// Alias for [`Self::name`] matching Blender's field name.
    pub fn identifier(&self) -> &str {
        &self.name
    }

    /// Borrow the channels in this slot without copying their keyframes.
    pub fn channels<'a>(&self, action: &'a Action) -> impl Iterator<Item = &'a FCurve> + 'a {
        action.slot_fcurves(self.handle)
    }
}

/// An animation layer in a layered action.
#[derive(Debug, Clone)]
pub struct ActionLayer {
    /// Address of the layer block.
    pub old: u64,
    /// User-visible layer name.
    pub name: String,
    /// Layer influence (0..=1).
    pub influence: f32,
    /// Raw `layer_flags`.
    pub flags: i32,
    /// `layer_mix_mode` value.
    pub mix_mode: i32,
    /// Strips in this layer.
    pub strips: Vec<ActionStrip>,
}

/// A strip inside an action layer. Keyframe strips reference an entry of
/// `bAction.strip_keyframe_data_array` through [`Self::data_index`].
#[derive(Debug, Clone)]
pub struct ActionStrip {
    /// Address of the strip data block (strips are stored in arrays).
    pub old: u64,
    /// `int8_t strip_type` (0 = keyframe).
    pub strip_type: i8,
    /// Index into the action's strip keyframe data array (-1 = no data).
    pub data_index: i32,
    /// Start frame in animation time.
    pub frame_start: f32,
    /// End frame in animation time.
    pub frame_end: f32,
    /// Offset applied to the strip's contents in frames.
    pub frame_offset: f32,
    /// Channel bags attached to this strip's keyframe data.
    pub channelbags: Vec<ActionChannelBag>,
}

/// Keyframe channel bag (`ActionChannelBag`) for one slot in a strip.
#[derive(Debug, Clone)]
pub struct ActionChannelBag {
    /// Address of the channel bag block.
    pub old: u64,
    /// Resolved slot identifier, or empty if the handle has no declared slot.
    pub name: String,
    /// Slot handle this bag belongs to.
    pub slot_handle: i32,
    /// Channel groups indexing into `fcurves`.
    pub groups: Vec<ActionGroup>,
    /// F-Curves in this bag.
    pub fcurves: Vec<FCurve>,
}

/// A channel group (`bActionGroup`) in a channel bag.
#[derive(Debug, Clone)]
pub struct ActionGroup {
    /// Address of the group block.
    pub old: u64,
    /// Group name.
    pub name: String,
    /// Start index of this group's range in the channel bag's F-Curve array.
    pub fcurve_range_start: i32,
    /// Number of F-Curves in this group's range.
    pub fcurve_range_length: i32,
}

/// An F-Curve with its RNA path, array index and keyframes.
#[derive(Debug, Clone)]
pub struct FCurve {
    /// Address of the F-Curve block (all array elements share their block).
    pub old: u64,
    /// Alias of [`Self::rna_path`] following the crate's `name` convention.
    pub name: String,
    /// RNA data path (`rna_path`; also accepts 5.4+ `rna_path_ptr`).
    pub rna_path: String,
    /// Array index within the RNA property.
    pub array_index: i32,
    /// Resolved group name from `FCurve.grp`, if present.
    pub group: String,
    /// Raw `eFCurve_Flags` value.
    pub flag: i32,
    /// Keyframes (or sampled points) in curve order.
    pub keyframes: Vec<Keyframe>,
}

impl FCurve {
    /// Alias for [`Self::keyframes`].
    pub fn keys(&self) -> &[Keyframe] {
        &self.keyframes
    }

    /// Alias for [`Self::rna_path`].
    pub fn path(&self) -> &str {
        &self.rna_path
    }
}

/// One keyframe (BezTriple) or sampled point (FPoint).
#[derive(Debug, Clone, Copy)]
pub struct Keyframe {
    /// Frame/time coordinate.
    pub frame: f32,
    /// Curve value at [`Self::frame`].
    pub value: f32,
    /// `(frame, value)` pair matching Blender's `BezTriple.vec[1]`.
    pub co: [f32; 2],
    /// Left handle `(frame, value)`.
    pub handle_left: [f32; 2],
    /// Right handle `(frame, value)`.
    pub handle_right: [f32; 2],
    /// `eBezTriple_Interpolation` for a BezTriple; 0 for sampled FPoints.
    pub interpolation: u8,
    /// Left handle type (`h1`).
    pub handle_left_type: u8,
    /// Right handle type (`h2`).
    pub handle_right_type: u8,
    /// `eBezTriple_Easing` value.
    pub easing: u8,
    /// True when produced from a sampled `FPoint` array rather than `BezTriple`.
    pub sampled: bool,
}

fn parse_armature(v: Value<'_>) -> Armature {
    let mut bones: Vec<Bone> = Vec::new();
    let mut roots: Vec<usize> = Vec::new();
    let mut seen: HashSet<(u64, usize)> = HashSet::new();
    let mut stack: Vec<(Value<'_>, Option<usize>)> = v
        .list("bonebase")
        .take(MAX_BONES)
        .map(|bone| (bone, None))
        .collect();
    stack.reverse();
    let mut scans_left = MAX_BONES.saturating_mul(2);
    while let Some((bv, parent)) = stack.pop() {
        if bones.len() >= MAX_BONES || scans_left == 0 {
            break;
        }
        if !seen.insert((bv.old(), bv.offset())) {
            continue;
        }
        let index = bones.len();
        if let Some(parent_index) = parent {
            if let Some(parent_bone) = bones.get_mut(parent_index) {
                parent_bone.children.push(index);
            }
        } else {
            roots.push(index);
        }
        let remaining = MAX_BONES.saturating_sub(bones.len() + stack.len() + 1);
        let child_limit = remaining.min(scans_left);
        if child_limit > 0 {
            let mut children: Vec<Value<'_>> = Vec::new();
            for child in bv.list("childbase").take(child_limit) {
                scans_left = scans_left.saturating_sub(1);
                children.push(child);
            }
            for child in children.into_iter().rev() {
                stack.push((child, Some(index)));
            }
        }
        bones.push(Bone {
            old: bv.old(),
            name: bv.string("name").to_owned(),
            parent,
            parent_old: bv.ptr("parent"),
            children: Vec::new(),
            head: bv.floats::<3>("head"),
            tail: bv.floats::<3>("tail"),
            roll: bv.float("roll"),
            arm_head: bv.floats::<3>("arm_head"),
            arm_tail: bv.floats::<3>("arm_tail"),
            arm_roll: bv.float("arm_roll"),
            rest: mat4(bv, "arm_mat"),
            bone_mat: mat3(bv, "bone_mat"),
            length: bv.float("length"),
            flag: as_i32(bv, "flag"),
            segments: as_i16(bv, "segments"),
        });
    }
    Armature {
        old: v.old(),
        name: v.id_name().to_owned(),
        bones,
        roots,
    }
}

struct ParseState {
    seen: HashSet<(u64, usize)>,
    seen_curves: HashSet<(u64, usize)>,
    seen_key_arrays: HashSet<u64>,
    fcurve_count: usize,
    keys_left: usize,
}

impl ParseState {
    fn new() -> Self {
        Self {
            seen: HashSet::new(),
            seen_curves: HashSet::new(),
            seen_key_arrays: HashSet::new(),
            fcurve_count: 0,
            keys_left: MAX_KEYS_PER_ACTION,
        }
    }

    fn mark(&mut self, v: Value<'_>) -> bool {
        self.seen.insert((v.old(), v.offset()))
    }
}

fn parse_fcurve(v: Value<'_>, state: &mut ParseState) -> Option<FCurve> {
    if v.ty() != "FCurve" {
        return None;
    }
    if !state.seen_curves.insert((v.old(), v.offset())) {
        return None;
    }
    if state.fcurve_count >= MAX_FCURVES {
        return None;
    }
    state.fcurve_count += 1;

    let rna_path = field_string(v, &["rna_path", "rna_path_ptr"]);
    let group = match v.follow("grp") {
        Some(group) => group.string("name").to_owned(),
        None => String::new(),
    };
    let mut keyframes = Vec::new();
    let total = as_usize(v, "totvert", MAX_KEYS_PER_FCURVE);
    let want = total.min(MAX_KEYS_PER_FCURVE).min(state.keys_left);
    if want > 0 {
        let bezt_old = v.ptr("bezt");
        if bezt_old != 0 {
            let valid = matches!(v.follow("bezt"), Some(b) if b.ty() == "BezTriple");
            if valid && state.seen_key_arrays.insert(bezt_old) {
                for point in v.array("bezt").take(want) {
                    if point.ty() != "BezTriple" {
                        break;
                    }
                    let m = point.floats::<9>("vec");
                    let co = [m[3], m[4]];
                    keyframes.push(Keyframe {
                        frame: co[0],
                        value: co[1],
                        co,
                        handle_left: [m[0], m[1]],
                        handle_right: [m[6], m[7]],
                        interpolation: as_u8(point, "ipo"),
                        handle_left_type: as_u8(point, "h1"),
                        handle_right_type: as_u8(point, "h2"),
                        easing: as_u8(point, "easing"),
                        sampled: false,
                    });
                }
            }
        } else {
            let fpt_old = v.ptr("fpt");
            if fpt_old != 0 {
                let valid = matches!(v.follow("fpt"), Some(p) if p.ty() == "FPoint");
                if valid && state.seen_key_arrays.insert(fpt_old) {
                    for point in v.array("fpt").take(want) {
                        if point.ty() != "FPoint" {
                            break;
                        }
                        let co = point.floats::<2>("vec");
                        keyframes.push(Keyframe {
                            frame: co[0],
                            value: co[1],
                            co,
                            handle_left: [0.0; 2],
                            handle_right: [0.0; 2],
                            interpolation: 0,
                            handle_left_type: 0,
                            handle_right_type: 0,
                            easing: 0,
                            sampled: true,
                        });
                    }
                }
            }
        }
    }
    state.keys_left = state.keys_left.saturating_sub(keyframes.len());

    Some(FCurve {
        old: v.old(),
        name: rna_path.clone(),
        rna_path,
        array_index: as_i32(v, "array_index"),
        group,
        flag: as_i32(v, "flag"),
        keyframes,
    })
}

fn parse_slot(v: Value<'_>) -> ActionSlot {
    ActionSlot {
        old: v.old(),
        name: field_string(v, &["identifier", "name"]),
        idtype: as_i16(v, "idtype"),
        handle: as_i32(v, "handle"),
        flag: as_i32(v, "slot_flags"),
    }
}

fn parse_group(v: Value<'_>, state: &mut ParseState) -> Option<ActionGroup> {
    if !state.mark(v) {
        return None;
    }
    Some(ActionGroup {
        old: v.old(),
        name: v.string("name").to_owned(),
        fcurve_range_start: as_i32(v, "fcurve_range_start"),
        fcurve_range_length: as_i32(v, "fcurve_range_length"),
    })
}

fn parse_channelbag(
    v: Value<'_>,
    slots: &[ActionSlot],
    state: &mut ParseState,
) -> Option<ActionChannelBag> {
    if !state.mark(v) {
        return None;
    }
    let slot_handle = as_i32(v, "slot_handle");
    let name = slots
        .iter()
        .find(|slot| slot.handle == slot_handle)
        .map(|slot| slot.name.clone())
        .unwrap_or_default();
    let mut groups = Vec::new();
    for group in layered_items(v, "group_array", "group_array_num", "groups", MAX_GROUPS) {
        if groups.len() >= MAX_GROUPS {
            break;
        }
        if let Some(group) = parse_group(group, state) {
            groups.push(group);
        }
    }
    let mut fcurves = Vec::new();
    for fcurve in layered_items(
        v,
        "fcurve_array",
        "fcurve_array_num",
        "fcurves",
        MAX_FCURVES,
    ) {
        if fcurves.len() >= MAX_FCURVES {
            break;
        }
        if let Some(fcurve) = parse_fcurve(fcurve, state) {
            fcurves.push(fcurve);
        }
    }
    Some(ActionChannelBag {
        old: v.old(),
        name,
        slot_handle,
        groups,
        fcurves,
    })
}

fn parse_strip_data(
    v: Value<'_>,
    slots: &[ActionSlot],
    state: &mut ParseState,
) -> Vec<ActionChannelBag> {
    let mut bags = Vec::new();
    for bag in layered_items(
        v,
        "channelbag_array",
        "channelbag_array_num",
        "channelbags",
        MAX_CHANNELBAGS,
    ) {
        if bags.len() >= MAX_CHANNELBAGS {
            break;
        }
        if let Some(bag) = parse_channelbag(bag, slots, state) {
            bags.push(bag);
        }
    }
    bags
}

fn parse_action(v: Value<'_>) -> Action {
    let mut state = ParseState::new();
    let mut slots = Vec::new();
    for slot in layered_items(v, "slot_array", "slot_array_num", "slots", MAX_SLOTS) {
        if slots.len() >= MAX_SLOTS {
            break;
        }
        if state.mark(slot) {
            slots.push(parse_slot(slot));
        }
    }

    let strip_data = layered_items(
        v,
        "strip_keyframe_data_array",
        "strip_keyframe_data_array_num",
        "strip_keyframe_data",
        MAX_STRIP_DATA,
    );
    let mut layers = Vec::new();
    for layer in layered_items(v, "layer_array", "layer_array_num", "layers", MAX_LAYERS) {
        if layers.len() >= MAX_LAYERS {
            break;
        }
        if !state.mark(layer) {
            continue;
        }
        let mut strips = Vec::new();
        for strip in layered_items(
            layer,
            "strip_array",
            "strip_array_num",
            "strips",
            MAX_STRIPS,
        ) {
            if strips.len() >= MAX_STRIPS {
                break;
            }
            if !state.mark(strip) {
                continue;
            }
            let strip_type = as_i8(strip, "strip_type");
            let data_index = as_i32(strip, "data_index");
            let mut channelbags = Vec::new();
            if let Ok(index) = usize::try_from(data_index)
                && let Some(data) = strip_data.get(index).copied()
            {
                channelbags = parse_strip_data(data, &slots, &mut state);
            }
            strips.push(ActionStrip {
                old: strip.old(),
                strip_type,
                data_index,
                frame_start: strip.float("frame_start"),
                frame_end: strip.float("frame_end"),
                frame_offset: strip.float("frame_offset"),
                channelbags,
            });
        }
        layers.push(ActionLayer {
            old: layer.old(),
            name: layer.string("name").to_owned(),
            influence: layer.float("influence"),
            flags: as_i32(layer, "layer_flags"),
            mix_mode: as_i32(layer, "layer_mix_mode"),
            strips,
        });
    }

    // Blender 4.4+ can also expose the first slot via the legacy curves
    // list for compatibility. Let the authoritative channel bags claim
    // those pointers first so the fallback never steals a slot's curves.
    let fcurves = v
        .list("curves")
        .take(MAX_FCURVES)
        .filter_map(|curve| parse_fcurve(curve, &mut state))
        .collect();
    Action {
        old: v.old(),
        name: v.id_name().to_owned(),
        frame_start: v.float("frame_start"),
        frame_end: v.float("frame_end"),
        idroot: as_i32(v, "idroot"),
        fcurves,
        slots,
        layers,
    }
}

impl Blend<'_> {
    /// Iterate armature datablocks (`AR`) as owned snapshots.
    pub fn armatures(&self) -> impl Iterator<Item = Armature> + '_ {
        self.ids("AR")
            .filter(|v| v.ty() == "bArmature")
            .map(parse_armature)
    }

    /// Iterate action datablocks (`AC`) as owned snapshots, including both
    /// legacy F-Curve lists and layered 4.4+/5.3 slot/channel-bag channels.
    pub fn actions(&self) -> impl Iterator<Item = Action> + '_ {
        self.ids("AC")
            .filter(|v| v.ty() == "bAction")
            .map(parse_action)
    }
}
