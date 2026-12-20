//! Typed armature and action views.
//!
//! Armatures expose bones in depth-first hierarchy order with their local and
//! armature-space rest data. Actions expose legacy `bAction.curves` F-Curves and
//! the layered Blender 4.4+/5.3 model (layers, strips, strip data, channel bags,
//! slots and per-slot channel bags). Animation data exposes the active action,
//! slot, action influence and NLA tracks/strips; F-Curves expose extrapolation,
//! easing and their first cyclic F-Modifier. Everything is an owned snapshot.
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
const MAX_MODIFIERS: usize = 1_024;
const MAX_NLA_TRACKS: usize = 4_096;
const MAX_NLA_STRIPS: usize = 65_536;
const FMODIFIER_TYPE_CYCLES: i32 = 4;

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

fn field_i32(v: Value<'_>, names: &[&str]) -> i32 {
    for name in names {
        if v.field(name).is_some() {
            return as_i32(v, name);
        }
    }
    0
}

fn field_f32(v: Value<'_>, names: &[&str]) -> f32 {
    for name in names {
        if v.field(name).is_some() {
            return v.float(name);
        }
    }
    0.0
}

fn field_ptr(v: Value<'_>, names: &[&str]) -> u64 {
    for name in names {
        if v.field(name).is_some() {
            return v.ptr(name);
        }
    }
    0
}

/// Follow a pointer field and verify the target's SDNA structure. This also
/// handles untyped `void *` fields such as `FModifier.data`.
fn follow_typed<'a>(v: Value<'a>, field: &str, ty: &str) -> Option<Value<'a>> {
    let old = v.ptr(field);
    if old == 0 {
        return None;
    }
    let target = v.follow(field).or_else(|| v.get(old))?;
    (target.ty() == ty).then_some(target)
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
    /// Blender scale inheritance mode (full, fix shear, aligned, average or none).
    pub inherit_scale_mode: i32,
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

/// Settings of the first cycles F-Modifier on an F-Curve (`FMod_Cycles`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cycles {
    /// Extrapolation before the keyframe range (`eFMod_Cycles_Mode`).
    pub before_mode: i32,
    /// Extrapolation after the keyframe range (`eFMod_Cycles_Mode`).
    pub after_mode: i32,
    /// Repeat count before the range (0 = unlimited).
    pub before_cycles: i32,
    /// Repeat count after the range (0 = unlimited).
    pub after_cycles: i32,
}

/// An F-Curve with its RNA path, array index and keyframes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FCurve {
    /// Address of the F-Curve block (all array elements share their block).
    pub old: u64,
    /// RNA data path (`rna_path`; also accepts 5.4+ `rna_path_ptr`).
    pub rna_path: String,
    /// Array index within the RNA property.
    pub array_index: i32,
    /// Resolved group name from `FCurve.grp`, if present.
    pub group: String,
    /// Raw `eFCurve_Flags` value.
    pub flag: i32,
    /// Value extrapolation mode (`eFCurve_Extend`).
    pub extend: i32,
    /// First cycles F-Modifier settings, if the curve has one.
    pub cycles: Option<Cycles>,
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
#[derive(Debug, Clone, Copy, Default, PartialEq)]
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
    /// `BEZT_IPO_BACK` overshoot.
    pub back: f32,
    /// `BEZT_IPO_ELASTIC` amplitude.
    pub amplitude: f32,
    /// `BEZT_IPO_ELASTIC` period.
    pub period: f32,
    /// True when produced from a sampled `FPoint` array rather than `BezTriple`.
    pub sampled: bool,
}

/// Animation data for an ID block (`AnimData`) with its NLA stack.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimData {
    /// Active action address (`AnimData.action`), or 0.
    pub action: u64,
    /// Active action slot handle (`AnimData.slot_handle`).
    pub slot_handle: i32,
    /// Influence of the active action (`act_influence`).
    pub influence: f32,
    /// Blend mode of the active action (`act_blendmode`).
    pub blend_mode: i32,
    /// Extrapolation mode of the active action (`act_extendmode`).
    pub extend_mode: i32,
    /// Raw `eAnimData_Flag` value.
    pub flags: i32,
    /// NLA tracks in list order.
    pub tracks: Vec<NlaTrack>,
}

/// One NLA track (`NlaTrack`) containing its strips in list order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NlaTrack {
    /// Raw `eNlaTrack_Flag` value.
    pub flags: i32,
    /// Non-linear animation strips in list order.
    pub strips: Vec<NlaStrip>,
}

/// One NLA strip (`NlaStrip`) reusing an action over a frame range.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NlaStrip {
    /// Referenced action address (`NlaStrip.act`), or 0.
    pub action: u64,
    /// Action slot handle used by this strip (`action_slot_handle`).
    pub slot_handle: i32,
    /// Start frame on the NLA timeline.
    pub start: f32,
    /// End frame on the NLA timeline.
    pub end: f32,
    /// Start frame inside the action.
    pub actstart: f32,
    /// End frame inside the action.
    pub actend: f32,
    /// Number of repeats of the action range.
    pub repeat: f32,
    /// Scale applied to the action range.
    pub scale: f32,
    /// Strip influence.
    pub influence: f32,
    /// Blend mode (`eNlaStrip_Blend_Mode`).
    pub blend_mode: i32,
    /// Extrapolation mode (`eNlaStrip_Extrapolate_Mode`).
    pub extend_mode: i32,
    /// Raw `eNlaStrip_Flag` value.
    pub flags: i32,
    /// Blend-in length in frames.
    pub blend_in: f32,
    /// Blend-out length in frames.
    pub blend_out: f32,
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
            inherit_scale_mode: as_i32(bv, "inherit_scale_mode"),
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
    groups_left: usize,
    bags_left: usize,
}

impl ParseState {
    fn new() -> Self {
        Self {
            seen: HashSet::new(),
            seen_curves: HashSet::new(),
            seen_key_arrays: HashSet::new(),
            fcurve_count: 0,
            keys_left: MAX_KEYS_PER_ACTION,
            groups_left: MAX_GROUPS,
            bags_left: MAX_CHANNELBAGS,
        }
    }

    fn mark(&mut self, v: Value<'_>) -> bool {
        self.seen.insert((v.old(), v.offset()))
    }
}

/// Decode a driver F-Curve's optional mapping of driver output to property value.
pub fn driver_curve(value: Value<'_>) -> Option<FCurve> {
    let curve = parse_fcurve(value, &mut ParseState::new())?;
    (usize::try_from(value.int("totvert")).ok()? == curve.keyframes.len()).then_some(curve)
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
                        back: point.float("back"),
                        amplitude: point.float("amplitude"),
                        period: point.float("period"),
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
                            back: 0.0,
                            amplitude: 0.0,
                            period: 0.0,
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
        rna_path,
        array_index: as_i32(v, "array_index"),
        group,
        flag: as_i32(v, "flag"),
        extend: as_i32(v, "extend"),
        cycles: parse_cycles(v),
        keyframes,
    })
}

fn parse_cycles(v: Value<'_>) -> Option<Cycles> {
    for modifier in v.list("modifiers").take(MAX_MODIFIERS) {
        if modifier.ty() != "FModifier"
            || as_i32(modifier, "type") != FMODIFIER_TYPE_CYCLES
            || modifier.int("flag") & 9 != 0
        {
            continue;
        }
        let old = modifier.ptr("data");
        if old == 0 {
            continue;
        }
        let Some(data) = modifier.get(old) else {
            continue;
        };
        // `FModifier.data` is a void pointer; accept the 5.3 block type or a
        // layout that visibly contains the cycles fields.
        if data.ty() != "FMod_Cycles"
            && (data.field("before_mode").is_none() || data.field("after_mode").is_none())
        {
            continue;
        }
        return Some(Cycles {
            before_mode: as_i32(data, "before_mode"),
            after_mode: as_i32(data, "after_mode"),
            before_cycles: as_i32(data, "before_cycles"),
            after_cycles: as_i32(data, "after_cycles"),
        });
    }
    None
}

fn parse_slot(v: Value<'_>) -> ActionSlot {
    ActionSlot {
        old: v.old(),
        name: field_string(v, &["identifier", "name"]),
        idtype: as_i16(v, "idtype"),
        handle: as_i32(v, "handle"),
        flag: field_i32(v, &["slot_flags", "flag"]),
    }
}

fn parse_nla_strip(v: Value<'_>) -> Option<NlaStrip> {
    if v.ty() != "NlaStrip" {
        return None;
    }
    Some(NlaStrip {
        action: field_ptr(v, &["act", "action"]),
        slot_handle: field_i32(v, &["action_slot_handle", "slot_handle"]),
        start: v.float("start"),
        end: v.float("end"),
        actstart: v.float("actstart"),
        actend: v.float("actend"),
        repeat: v.float("repeat"),
        scale: v.float("scale"),
        influence: v.float("influence"),
        blend_mode: field_i32(v, &["blendmode", "blend_mode"]),
        extend_mode: field_i32(v, &["extendmode", "extend_mode"]),
        flags: field_i32(v, &["flag", "flags"]),
        blend_in: field_f32(v, &["blendin", "blend_in"]),
        blend_out: field_f32(v, &["blendout", "blend_out"]),
    })
}

fn parse_nla_track(v: Value<'_>, strips_left: &mut usize) -> Option<NlaTrack> {
    if v.ty() != "NlaTrack" {
        return None;
    }
    let mut strips = Vec::new();
    for strip in layered_items(v, "strip_array", "strip_array_num", "strips", *strips_left) {
        if let Some(strip) = parse_nla_strip(strip) {
            *strips_left -= 1;
            strips.push(strip);
        }
    }
    Some(NlaTrack {
        flags: field_i32(v, &["flag", "flags"]),
        strips,
    })
}

fn parse_nla_tracks(v: Value<'_>, strips_left: &mut usize) -> Vec<NlaTrack> {
    let mut tracks = Vec::new();
    for track in layered_items(
        v,
        "track_array",
        "track_array_num",
        "nla_tracks",
        MAX_NLA_TRACKS,
    ) {
        if tracks.len() >= MAX_NLA_TRACKS {
            break;
        }
        if let Some(track) = parse_nla_track(track, strips_left) {
            tracks.push(track);
        }
    }
    tracks
}

fn parse_anim_data(v: Value<'_>) -> AnimData {
    let mut strips_left = MAX_NLA_STRIPS;
    AnimData {
        action: field_ptr(v, &["action"]),
        slot_handle: field_i32(v, &["slot_handle", "action_slot_handle"]),
        influence: field_f32(v, &["act_influence", "influence"]),
        blend_mode: field_i32(v, &["act_blendmode", "blend_mode", "blendmode"]),
        extend_mode: field_i32(v, &["act_extendmode", "extend_mode", "extendmode"]),
        flags: field_i32(v, &["flag", "flags"]),
        tracks: parse_nla_tracks(v, &mut strips_left),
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
        if state.groups_left == 0 {
            break;
        }
        if let Some(group) = parse_group(group, state) {
            state.groups_left -= 1;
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
        if state.bags_left == 0 {
            break;
        }
        if let Some(bag) = parse_channelbag(bag, slots, state) {
            state.bags_left -= 1;
            bags.push(bag);
        }
    }
    bags
}

/// Read a resolved action without decoding unrelated actions in the file.
pub fn action(value: Value<'_>) -> Option<Action> {
    (value.ty() == "bAction").then(|| parse_action(value))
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
    // Strips can refer to the same data index. Copy the previously decoded
    // bags only within the same action-wide allocation limits.
    let mut sources = std::collections::HashMap::<usize, (usize, usize)>::new();
    let mut layers: Vec<ActionLayer> = Vec::new();
    for layer in layered_items(v, "layer_array", "layer_array_num", "layers", MAX_LAYERS) {
        if layers.len() >= MAX_LAYERS {
            break;
        }
        if !state.mark(layer) {
            continue;
        }
        let mut strips: Vec<ActionStrip> = Vec::new();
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
                if let Some(&(layer_idx, strip_idx)) = sources.get(&index) {
                    let source = if layer_idx == layers.len() {
                        &strips[strip_idx]
                    } else {
                        &layers[layer_idx].strips[strip_idx]
                    };
                    let bags = &source.channelbags;
                    let curves: usize = bags.iter().map(|bag| bag.fcurves.len()).sum();
                    let keys: usize = bags
                        .iter()
                        .flat_map(|bag| &bag.fcurves)
                        .map(|c| c.keys().len())
                        .sum();
                    let groups: usize = bags.iter().map(|bag| bag.groups.len()).sum();
                    if bags.len() <= state.bags_left
                        && groups <= state.groups_left
                        && curves <= MAX_FCURVES - state.fcurve_count
                        && keys <= state.keys_left
                    {
                        state.bags_left -= bags.len();
                        state.groups_left -= groups;
                        state.fcurve_count += curves;
                        state.keys_left -= keys;
                        channelbags = bags.clone();
                    }
                } else {
                    sources.insert(index, (layers.len(), strips.len()));
                    channelbags = parse_strip_data(data, &slots, &mut state);
                }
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

/// Read the animation data attached to an ID block such as `Object` or `Key`.
///
/// Returns `None` when the ID has no `AnimData` pointer. Passing an
/// `AnimData` value directly is also accepted.
pub fn anim_data(owner: Value<'_>) -> Option<AnimData> {
    let adt = if owner.ty() == "AnimData" {
        owner
    } else {
        follow_typed(owner, "adt", "AnimData")?
    };
    Some(parse_anim_data(adt))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Blend, Block, Dna, Header};

    type FixtureBlock = ([u8; 4], u64, usize, usize, Vec<u8>);
    struct Fixture {
        header: Header,
        dna: Dna,
        blocks: Vec<FixtureBlock>,
        next: u64,
    }

    impl Fixture {
        fn new() -> Self {
            let header = Header::parse(b"BLENDER17-01v0503").unwrap();
            let bytes = crate::compression::decode(include_bytes!("dna.bin.gz"), 1 << 20).unwrap();
            let dna = Dna::parse(&bytes, header).unwrap();
            Self {
                header,
                dna,
                blocks: Vec::new(),
                next: 0x10000,
            }
        }

        fn alloc(&mut self) -> u64 {
            self.next += 0x100;
            self.next
        }

        fn structure(&self, ty: &str) -> usize {
            self.dna
                .find(ty)
                .unwrap_or_else(|| panic!("missing DNA {ty}"))
        }

        fn record(&self, ty: &str) -> Vec<u8> {
            let index = self.structure(ty);
            vec![0u8; self.dna.structure(index).unwrap().size]
        }

        fn offset(&self, ty: &str, path: &str) -> usize {
            let mut index = self.structure(ty);
            let mut offset = 0;
            for part in path.split('.') {
                let field = self
                    .dna
                    .field(index, part)
                    .unwrap_or_else(|| panic!("missing field {ty}.{part}"));
                offset += field.offset;
                index = self
                    .dna
                    .find(self.dna.type_name(field.ty))
                    .unwrap_or(usize::MAX);
            }
            offset
        }

        fn pointer(&self, ty: &str, rec: &mut [u8], path: &str, value: u64) {
            let offset = self.offset(ty, path);
            rec[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn list(&self, ty: &str, rec: &mut [u8], path: &str, first: u64, last: u64) {
            let offset = self.offset(ty, path);
            rec[offset..offset + 8].copy_from_slice(&first.to_le_bytes());
            rec[offset + 8..offset + 16].copy_from_slice(&last.to_le_bytes());
        }

        fn int32(&self, ty: &str, rec: &mut [u8], path: &str, value: i32) {
            let offset = self.offset(ty, path);
            rec[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn int16(&self, ty: &str, rec: &mut [u8], path: &str, value: i16) {
            let offset = self.offset(ty, path);
            rec[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        }

        fn byte(&self, ty: &str, rec: &mut [u8], path: &str, value: u8) {
            let offset = self.offset(ty, path);
            rec[offset] = value;
        }

        fn float(&self, ty: &str, rec: &mut [u8], path: &str, value: f32) {
            let offset = self.offset(ty, path);
            rec[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn floats(&self, ty: &str, rec: &mut [u8], path: &str, values: &[f32]) {
            let offset = self.offset(ty, path);
            for (i, value) in values.iter().enumerate() {
                let start = offset + i * 4;
                rec[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
        }

        fn text(&self, ty: &str, rec: &mut [u8], path: &str, value: &str) {
            let offset = self.offset(ty, path);
            let bytes = value.as_bytes();
            rec[offset..offset + bytes.len()].copy_from_slice(bytes);
            rec[offset + bytes.len()] = 0;
        }

        fn id(&mut self, code: &str, old: u64, ty: &str, rec: Vec<u8>) {
            let sdna = self.structure(ty);
            let mut bytes = [0u8; 4];
            bytes[..code.len()].copy_from_slice(code.as_bytes());
            self.blocks.push((bytes, old, sdna, 1, rec));
        }

        fn data(&mut self, old: u64, ty: &str, count: usize, rec: Vec<u8>) {
            let sdna = self.structure(ty);
            self.blocks.push((*b"DATA", old, sdna, count, rec));
        }

        fn raw(&mut self, old: u64, bytes: Vec<u8>) {
            self.blocks.push((*b"DATA", old, 0, 1, bytes));
        }

        fn pointers(values: &[u64]) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(values.len() * 8);
            for &value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes
        }

        fn bytes(self) -> Vec<u8> {
            let mut out = self.header.encode().unwrap();
            for (code, old, sdna, count, payload) in self.blocks {
                let block = Block {
                    code,
                    old,
                    sdna,
                    count,
                    len: payload.len(),
                    start: 0,
                };
                out.extend(block.encode(self.header).unwrap());
                out.extend(payload);
            }
            let dna = self.dna.encode().unwrap();
            let dna_block = Block {
                code: *b"DNA1",
                old: 0x7000_0000,
                sdna: 0,
                count: 1,
                len: dna.len(),
                start: 0,
            };
            out.extend(dna_block.encode(self.header).unwrap());
            out.extend(dna);
            let end = Block {
                code: *b"ENDB",
                old: 0,
                sdna: 0,
                count: 0,
                len: 0,
                start: 0,
            };
            out.extend(end.encode(self.header).unwrap());
            out
        }
    }

    #[test]
    fn defaults_match_zeroed_animation() {
        let curve = FCurve::default();
        assert_eq!(curve.old, 0);
        assert_eq!(curve.rna_path, "");
        assert_eq!(curve.extend, 0);
        assert!(curve.cycles.is_none());
        assert!(curve.keyframes.is_empty());
        let key = Keyframe::default();
        assert_eq!(key.frame, 0.0);
        assert_eq!(key.back, 0.0);
        assert_eq!(key.amplitude, 0.0);
        assert_eq!(key.period, 0.0);
        assert!(!key.sampled);
        let cycles = Cycles::default();
        assert_eq!((cycles.before_mode, cycles.after_mode), (0, 0));
        assert_eq!((cycles.before_cycles, cycles.after_cycles), (0, 0));
        let data = AnimData::default();
        assert_eq!(data.action, 0);
        assert!(data.tracks.is_empty());
    }

    #[test]
    fn animation_data_and_nla_cycle_and_reuse() {
        let mut fx = Fixture::new();
        let object_old = fx.alloc();
        let static_old = fx.alloc();
        let adt_old = fx.alloc();
        let track1_old = fx.alloc();
        let track2_old = fx.alloc();
        let strip1_old = fx.alloc();
        let strip2_old = fx.alloc();
        let action_old = 0x9000_0040;

        let mut object = fx.record("Object");
        fx.text("Object", &mut object, "id.name", "OBAnimated");
        fx.pointer("Object", &mut object, "adt", adt_old);
        let mut static_object = fx.record("Object");
        fx.text("Object", &mut static_object, "id.name", "OBStatic");

        let mut adt = fx.record("AnimData");
        fx.pointer("AnimData", &mut adt, "action", action_old);
        fx.int32("AnimData", &mut adt, "slot_handle", 7);
        fx.float("AnimData", &mut adt, "act_influence", 0.75);
        fx.int16("AnimData", &mut adt, "act_blendmode", 2);
        fx.int16("AnimData", &mut adt, "act_extendmode", 3);
        fx.int32("AnimData", &mut adt, "flag", 0x55);
        fx.list("AnimData", &mut adt, "nla_tracks", track1_old, track2_old);

        // Cyclic track and strip links must terminate, and the same strip
        // blocks reused by both tracks must still be present in each track.
        let mut track1 = fx.record("NlaTrack");
        fx.pointer("NlaTrack", &mut track1, "next", track2_old);
        fx.int32("NlaTrack", &mut track1, "flag", 0x11);
        fx.list("NlaTrack", &mut track1, "strips", strip1_old, strip2_old);
        let mut track2 = fx.record("NlaTrack");
        fx.pointer("NlaTrack", &mut track2, "next", track1_old);
        fx.int32("NlaTrack", &mut track2, "flag", 0x22);
        fx.list("NlaTrack", &mut track2, "strips", strip1_old, strip2_old);

        let mut strip1 = fx.record("NlaStrip");
        fx.pointer("NlaStrip", &mut strip1, "next", strip2_old);
        fx.pointer("NlaStrip", &mut strip1, "act", action_old);
        fx.int32("NlaStrip", &mut strip1, "action_slot_handle", 7);
        fx.float("NlaStrip", &mut strip1, "influence", 0.9);
        fx.float("NlaStrip", &mut strip1, "start", 1.0);
        fx.float("NlaStrip", &mut strip1, "end", 10.0);
        fx.float("NlaStrip", &mut strip1, "actstart", 2.0);
        fx.float("NlaStrip", &mut strip1, "actend", 8.0);
        fx.float("NlaStrip", &mut strip1, "repeat", 2.5);
        fx.float("NlaStrip", &mut strip1, "scale", 0.5);
        fx.int16("NlaStrip", &mut strip1, "blendmode", 1);
        fx.int16("NlaStrip", &mut strip1, "extendmode", 4);
        fx.int32("NlaStrip", &mut strip1, "flag", 0x33);
        fx.float("NlaStrip", &mut strip1, "blendin", 0.25);
        fx.float("NlaStrip", &mut strip1, "blendout", 0.5);

        let mut strip2 = fx.record("NlaStrip");
        fx.pointer("NlaStrip", &mut strip2, "next", strip1_old);
        fx.pointer("NlaStrip", &mut strip2, "act", action_old);
        fx.int32("NlaStrip", &mut strip2, "action_slot_handle", 9);
        fx.float("NlaStrip", &mut strip2, "influence", 0.4);
        fx.float("NlaStrip", &mut strip2, "start", 20.0);
        fx.float("NlaStrip", &mut strip2, "end", 30.0);
        fx.float("NlaStrip", &mut strip2, "actstart", 21.0);
        fx.float("NlaStrip", &mut strip2, "actend", 29.0);
        fx.float("NlaStrip", &mut strip2, "repeat", 3.0);
        fx.float("NlaStrip", &mut strip2, "scale", 0.5);
        fx.int16("NlaStrip", &mut strip2, "blendmode", 2);
        fx.int16("NlaStrip", &mut strip2, "extendmode", 1);
        fx.int32("NlaStrip", &mut strip2, "flag", 0x44);
        fx.float("NlaStrip", &mut strip2, "blendin", 0.1);
        fx.float("NlaStrip", &mut strip2, "blendout", 0.2);

        fx.id("OB", object_old, "Object", object);
        fx.data(adt_old, "AnimData", 1, adt);
        fx.data(track1_old, "NlaTrack", 1, track1);
        fx.data(track2_old, "NlaTrack", 1, track2);
        fx.data(strip1_old, "NlaStrip", 1, strip1);
        fx.data(strip2_old, "NlaStrip", 1, strip2);
        fx.id("OB", static_old, "Object", static_object);

        let bytes = fx.bytes();
        let file = Blend::parse(&bytes).unwrap();
        let object = file
            .ids("OB")
            .find(|v| v.id_name() == "Animated")
            .expect("animated object");
        let data = anim_data(object).expect("animation data");
        assert_eq!(data.action, action_old);
        assert_eq!(data.slot_handle, 7);
        assert_eq!(data.influence, 0.75);
        assert_eq!(data.blend_mode, 2);
        assert_eq!(data.extend_mode, 3);
        assert_eq!(data.flags, 0x55);
        assert_eq!(data.tracks.len(), 2);
        assert_eq!(data.tracks[0].flags, 0x11);
        assert_eq!(data.tracks[1].flags, 0x22);
        assert_eq!(data.tracks[0].strips.len(), 2);
        assert_eq!(data.tracks[0].strips, data.tracks[1].strips);

        let strip = &data.tracks[0].strips[0];
        assert_eq!(strip.action, action_old);
        assert_eq!(strip.slot_handle, 7);
        assert_eq!(strip.start, 1.0);
        assert_eq!(strip.end, 10.0);
        assert_eq!(strip.actstart, 2.0);
        assert_eq!(strip.actend, 8.0);
        assert_eq!(strip.repeat, 2.5);
        assert_eq!(strip.scale, 0.5);
        assert_eq!(strip.influence, 0.9);
        assert_eq!(strip.blend_mode, 1);
        assert_eq!(strip.extend_mode, 4);
        assert_eq!(strip.flags, 0x33);
        assert_eq!(strip.blend_in, 0.25);
        assert_eq!(strip.blend_out, 0.5);
        assert_eq!(data.tracks[0].strips[1].slot_handle, 9);
        assert_eq!(data.tracks[0].strips[1].start, 20.0);

        let static_object = file
            .ids("OB")
            .find(|v| v.id_name() == "Static")
            .expect("static object");
        assert!(anim_data(static_object).is_none());
    }

    #[test]
    fn action_slots_fcurve_cycles_and_easing() {
        let mut fx = Fixture::new();
        let action_old = fx.alloc();
        let slot1_old = fx.alloc();
        let slot2_old = fx.alloc();
        let slot_array_old = fx.alloc();
        let group_old = fx.alloc();
        let group_array_old = fx.alloc();
        let fcurve_old = fx.alloc();
        let fcurve_array_old = fx.alloc();
        let bezt_old = fx.alloc();
        let path_old = fx.alloc();
        let noise_old = fx.alloc();
        let cycles_modifier_old = fx.alloc();
        let cycles_data_old = fx.alloc();
        let bag_old = fx.alloc();
        let bag_array_old = fx.alloc();
        let strip_data_old = fx.alloc();
        let strip_data_array_old = fx.alloc();
        let strip_old = fx.alloc();
        let strip_array_old = fx.alloc();
        let layer_old = fx.alloc();
        let layer_array_old = fx.alloc();

        let mut action = fx.record("bAction");
        fx.text("bAction", &mut action, "id.name", "ACAction");
        fx.pointer("bAction", &mut action, "slot_array", slot_array_old);
        fx.int32("bAction", &mut action, "slot_array_num", 2);
        fx.pointer("bAction", &mut action, "layer_array", layer_array_old);
        fx.int32("bAction", &mut action, "layer_array_num", 1);
        fx.pointer(
            "bAction",
            &mut action,
            "strip_keyframe_data_array",
            strip_data_array_old,
        );
        fx.int32("bAction", &mut action, "strip_keyframe_data_array_num", 1);
        fx.list("bAction", &mut action, "curves", fcurve_old, fcurve_old);
        fx.int32("bAction", &mut action, "idroot", 1);
        fx.float("bAction", &mut action, "frame_start", 1.0);
        fx.float("bAction", &mut action, "frame_end", 20.0);

        let mut slot1 = fx.record("ActionSlot");
        fx.text("ActionSlot", &mut slot1, "name", "OBAnimated");
        fx.int16("ActionSlot", &mut slot1, "idtype", 1);
        fx.int32("ActionSlot", &mut slot1, "handle", 7);
        fx.byte("ActionSlot", &mut slot1, "slot_flags", 1);
        let mut slot2 = fx.record("ActionSlot");
        fx.text("ActionSlot", &mut slot2, "name", "S2");
        fx.int16("ActionSlot", &mut slot2, "idtype", 1);
        fx.int32("ActionSlot", &mut slot2, "handle", 9);

        let mut layer = fx.record("ActionLayer");
        fx.text("ActionLayer", &mut layer, "name", "Base");
        fx.float("ActionLayer", &mut layer, "influence", 0.8);
        fx.byte("ActionLayer", &mut layer, "layer_flags", 3);
        fx.byte("ActionLayer", &mut layer, "layer_mix_mode", 1);
        fx.pointer("ActionLayer", &mut layer, "strip_array", strip_array_old);
        fx.int32("ActionLayer", &mut layer, "strip_array_num", 1);

        let mut strip = fx.record("ActionStrip");
        fx.byte("ActionStrip", &mut strip, "strip_type", 0);
        fx.int32("ActionStrip", &mut strip, "data_index", 0);
        fx.float("ActionStrip", &mut strip, "frame_start", 0.0);
        fx.float("ActionStrip", &mut strip, "frame_end", 10.0);
        fx.float("ActionStrip", &mut strip, "frame_offset", 0.25);

        let mut strip_data = fx.record("ActionStripKeyframeData");
        fx.pointer(
            "ActionStripKeyframeData",
            &mut strip_data,
            "channelbag_array",
            bag_array_old,
        );
        fx.int32(
            "ActionStripKeyframeData",
            &mut strip_data,
            "channelbag_array_num",
            1,
        );

        let mut bag = fx.record("ActionChannelBag");
        fx.int32("ActionChannelBag", &mut bag, "slot_handle", 7);
        fx.int32("ActionChannelBag", &mut bag, "group_array_num", 1);
        fx.pointer("ActionChannelBag", &mut bag, "group_array", group_array_old);
        fx.int32("ActionChannelBag", &mut bag, "fcurve_array_num", 1);
        fx.pointer(
            "ActionChannelBag",
            &mut bag,
            "fcurve_array",
            fcurve_array_old,
        );

        let mut group = fx.record("bActionGroup");
        fx.text("bActionGroup", &mut group, "name", "Group");
        fx.int32("bActionGroup", &mut group, "fcurve_range_start", 0);
        fx.int32("bActionGroup", &mut group, "fcurve_range_length", 1);

        let mut fcurve = fx.record("FCurve");
        fx.pointer("FCurve", &mut fcurve, "grp", group_old);
        fx.list(
            "FCurve",
            &mut fcurve,
            "modifiers",
            noise_old,
            cycles_modifier_old,
        );
        fx.pointer("FCurve", &mut fcurve, "bezt", bezt_old);
        fx.int32("FCurve", &mut fcurve, "totvert", 2);
        fx.int32("FCurve", &mut fcurve, "flag", 0x123);
        fx.int16("FCurve", &mut fcurve, "extend", 2);
        fx.int32("FCurve", &mut fcurve, "array_index", 1);
        fx.pointer("FCurve", &mut fcurve, "rna_path", path_old);

        let mut bezt1 = fx.record("BezTriple");
        fx.floats(
            "BezTriple",
            &mut bezt1,
            "vec",
            &[-1.0, -0.5, 0.0, 2.0, 3.0, 0.0, 3.5, 4.0, 0.0],
        );
        fx.byte("BezTriple", &mut bezt1, "ipo", 2);
        fx.byte("BezTriple", &mut bezt1, "h1", 1);
        fx.byte("BezTriple", &mut bezt1, "h2", 2);
        fx.byte("BezTriple", &mut bezt1, "easing", 3);
        fx.float("BezTriple", &mut bezt1, "back", 1.5);
        fx.float("BezTriple", &mut bezt1, "amplitude", 2.5);
        fx.float("BezTriple", &mut bezt1, "period", 4.5);
        let mut bezt2 = fx.record("BezTriple");
        fx.floats(
            "BezTriple",
            &mut bezt2,
            "vec",
            &[0.0, 0.0, 0.0, 5.0, 6.0, 0.0, 6.0, 7.0, 0.0],
        );
        fx.byte("BezTriple", &mut bezt2, "ipo", 3);
        fx.byte("BezTriple", &mut bezt2, "h1", 2);
        fx.byte("BezTriple", &mut bezt2, "h2", 1);
        fx.byte("BezTriple", &mut bezt2, "easing", 4);
        fx.float("BezTriple", &mut bezt2, "back", -0.25);
        fx.float("BezTriple", &mut bezt2, "amplitude", 0.5);
        fx.float("BezTriple", &mut bezt2, "period", 2.0);
        let mut bezt = bezt1;
        bezt.extend_from_slice(&bezt2);

        let mut noise = fx.record("FModifier");
        fx.pointer("FModifier", &mut noise, "next", cycles_modifier_old);
        fx.int16("FModifier", &mut noise, "type", 5);
        let mut cycles_modifier = fx.record("FModifier");
        fx.pointer("FModifier", &mut cycles_modifier, "data", cycles_data_old);
        fx.int16("FModifier", &mut cycles_modifier, "type", 4);
        fx.float("FModifier", &mut cycles_modifier, "influence", 1.0);
        let mut cycles_data = fx.record("FMod_Cycles");
        fx.int16("FMod_Cycles", &mut cycles_data, "before_mode", 2);
        fx.int16("FMod_Cycles", &mut cycles_data, "after_mode", 3);
        fx.int16("FMod_Cycles", &mut cycles_data, "before_cycles", 4);
        fx.int16("FMod_Cycles", &mut cycles_data, "after_cycles", 5);

        fx.id("AC", action_old, "bAction", action);
        fx.raw(slot_array_old, Fixture::pointers(&[slot1_old, slot2_old]));
        fx.data(slot1_old, "ActionSlot", 1, slot1);
        fx.data(slot2_old, "ActionSlot", 1, slot2);
        fx.raw(layer_array_old, Fixture::pointers(&[layer_old]));
        fx.data(layer_old, "ActionLayer", 1, layer);
        fx.raw(strip_array_old, Fixture::pointers(&[strip_old]));
        fx.data(strip_old, "ActionStrip", 1, strip);
        fx.raw(strip_data_array_old, Fixture::pointers(&[strip_data_old]));
        fx.data(strip_data_old, "ActionStripKeyframeData", 1, strip_data);
        fx.raw(bag_array_old, Fixture::pointers(&[bag_old]));
        fx.data(bag_old, "ActionChannelBag", 1, bag);
        fx.raw(group_array_old, Fixture::pointers(&[group_old]));
        fx.data(group_old, "bActionGroup", 1, group);
        fx.raw(fcurve_array_old, Fixture::pointers(&[fcurve_old]));
        fx.data(fcurve_old, "FCurve", 1, fcurve);
        fx.raw(path_old, b"location\0".to_vec());
        fx.data(bezt_old, "BezTriple", 2, bezt);
        fx.data(noise_old, "FModifier", 1, noise);
        fx.data(cycles_modifier_old, "FModifier", 1, cycles_modifier);
        fx.data(cycles_data_old, "FMod_Cycles", 1, cycles_data);

        let bytes = fx.bytes();
        let file = Blend::parse(&bytes).unwrap();
        let action = file.actions().next().expect("action");
        assert_eq!(action.name, "Action");
        assert_eq!(action.idroot, 1);
        assert_eq!(action.frame_start, 1.0);
        assert_eq!(action.frame_end, 20.0);
        assert_eq!(action.slots.len(), 2);
        assert_eq!(action.slots[0].name, "OBAnimated");
        assert_eq!(action.slots[0].identifier(), "OBAnimated");
        assert_eq!(action.slots[0].idtype, 1);
        assert_eq!(action.slots[0].handle, 7);
        assert_eq!(action.slots[0].flag, 1);
        assert_eq!(action.slot(9).unwrap().name, "S2");
        assert_eq!(action.slot_named("S2").unwrap().handle, 9);
        assert_eq!(action.layers.len(), 1);
        assert_eq!(action.layers[0].name, "Base");
        assert_eq!(action.layers[0].influence, 0.8);
        assert_eq!(action.layers[0].flags, 3);
        assert_eq!(action.layers[0].mix_mode, 1);
        assert_eq!(action.layers[0].strips.len(), 1);
        assert_eq!(action.layers[0].strips[0].data_index, 0);
        assert_eq!(action.layers[0].strips[0].frame_offset, 0.25);
        assert_eq!(action.channelbags().count(), 1);

        let channels: Vec<_> = action.slot_fcurves(7).collect();
        assert_eq!(channels.len(), 1);
        let curve = channels[0];
        assert_eq!(curve.rna_path, "location");
        assert_eq!(curve.path(), "location");
        assert_eq!(curve.array_index, 1);
        assert_eq!(curve.group, "Group");
        assert_eq!(curve.flag, 0x123);
        assert_eq!(curve.extend, 2);
        assert_eq!(
            curve.cycles,
            Some(Cycles {
                before_mode: 2,
                after_mode: 3,
                before_cycles: 4,
                after_cycles: 5,
            })
        );
        assert_eq!(curve.keys().len(), 2);
        let key = &curve.keyframes[0];
        assert_eq!(key.frame, 2.0);
        assert_eq!(key.value, 3.0);
        assert_eq!(key.co, [2.0, 3.0]);
        assert_eq!(key.handle_left, [-1.0, -0.5]);
        assert_eq!(key.handle_right, [3.5, 4.0]);
        assert_eq!(key.interpolation, 2);
        assert_eq!(key.handle_left_type, 1);
        assert_eq!(key.handle_right_type, 2);
        assert_eq!(key.easing, 3);
        assert_eq!(key.back, 1.5);
        assert_eq!(key.amplitude, 2.5);
        assert_eq!(key.period, 4.5);
        assert!(!key.sampled);
        let key2 = &curve.keyframes[1];
        assert_eq!(key2.frame, 5.0);
        assert_eq!(key2.value, 6.0);
        assert_eq!(key2.easing, 4);
        assert_eq!(key2.back, -0.25);
        assert_eq!(key2.amplitude, 0.5);
        assert_eq!(key2.period, 2.0);
        // The legacy curves list aliases the channel bag's curve.
        assert_eq!(action.all_fcurves().count(), 1);
        assert!(action.fcurves.is_empty());
    }
}
