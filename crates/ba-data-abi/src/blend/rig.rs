//! Typed armature and action views.

use super::{Blend, Value};
use crate::wire::{R, W};

const OP_DRIVER_CURVE: u32 = 0x0282;
const OP_ACTION: u32 = 0x0283;
const OP_ANIM_DATA: u32 = 0x0284;
const OP_ARMATURES: u32 = 0x0285;
const OP_ACTIONS: u32 = 0x0286;

fn to_usize(v: u64) -> std::result::Result<usize, String> {
    usize::try_from(v).map_err(|_| "ba_data integer exceeds usize".to_owned())
}

/// One armature datablock (`AR`).
#[derive(Debug, Clone)]
pub struct Armature {
    /// Address of the armature block.
    pub old: u64,
    /// ID name without the `AR` prefix.
    pub name: String,
    /// Raw `bArmature.flag` bitfield (bit 0 = `ARM_RESTPOS`).
    pub flag: i32,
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

/// An action slot (`ActionSlot`, Blender 4.4+).
#[derive(Debug, Clone)]
pub struct ActionSlot {
    /// Address of the slot block.
    pub old: u64,
    /// Slot identifier.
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

/// A strip inside an action layer.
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
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cycles {
    /// Extrapolation before the keyframe range (`eFMod_Cycles_Mode`).
    pub before_mode: i32,
    /// Extrapolation after the keyframe range (`eFMod_Cycles_Mode`).
    pub after_mode: i32,
    /// Repeat count before the range (0 = unlimited).
    pub before_cycles: i32,
    /// Repeat count after the range (0 = unlimited).
    pub after_cycles: i32,
    /// Raw `FModifier.flag` bitfield.
    pub flag: i32,
    /// Modifier influence when `FMODIFIER_FLAG_USEINFLUENCE` is set.
    pub influence: f32,
    /// Restricted range start frame.
    pub sfra: f32,
    /// Restricted range end frame.
    pub efra: f32,
    /// Restricted range blend-in length.
    pub blendin: f32,
    /// Restricted range blend-out length.
    pub blendout: f32,
}

/// An F-Curve with its RNA path, array index and keyframes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FCurve {
    /// Address of the F-Curve block (all array elements share their block).
    pub old: u64,
    /// RNA data path.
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

fn read_cycles(r: &mut R<'_>) -> std::result::Result<Cycles, String> {
    Ok(Cycles {
        before_mode: r.i32()?,
        after_mode: r.i32()?,
        before_cycles: r.i32()?,
        after_cycles: r.i32()?,
        flag: r.i32()?,
        influence: r.f32()?,
        sfra: r.f32()?,
        efra: r.f32()?,
        blendin: r.f32()?,
        blendout: r.f32()?,
    })
}

fn read_keyframe(r: &mut R<'_>) -> std::result::Result<Keyframe, String> {
    Ok(Keyframe {
        frame: r.f32()?,
        value: r.f32()?,
        co: r.f32_2()?,
        handle_left: r.f32_2()?,
        handle_right: r.f32_2()?,
        interpolation: r.u8()?,
        handle_left_type: r.u8()?,
        handle_right_type: r.u8()?,
        easing: r.u8()?,
        back: r.f32()?,
        amplitude: r.f32()?,
        period: r.f32()?,
        sampled: r.bool()?,
    })
}

fn read_fcurve(r: &mut R<'_>) -> std::result::Result<FCurve, String> {
    let old = r.u64()?;
    let rna_path = r.str()?;
    let array_index = r.i32()?;
    let group = r.str()?;
    let flag = r.i32()?;
    let extend = r.i32()?;
    let cycles = if r.bool()? {
        Some(read_cycles(r)?)
    } else {
        None
    };
    let n = r.usize()?;
    let mut keyframes = Vec::with_capacity(n);
    for _ in 0..n {
        keyframes.push(read_keyframe(r)?);
    }
    Ok(FCurve {
        old,
        rna_path,
        array_index,
        group,
        flag,
        extend,
        cycles,
        keyframes,
    })
}

fn read_fcurve_list(r: &mut R<'_>) -> std::result::Result<Vec<FCurve>, String> {
    let n = r.usize()?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_fcurve(r)?);
    }
    Ok(out)
}

fn read_action_group(r: &mut R<'_>) -> std::result::Result<ActionGroup, String> {
    Ok(ActionGroup {
        old: r.u64()?,
        name: r.str()?,
        fcurve_range_start: r.i32()?,
        fcurve_range_length: r.i32()?,
    })
}

fn read_channelbag(r: &mut R<'_>) -> std::result::Result<ActionChannelBag, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let slot_handle = r.i32()?;
    let gn = r.usize()?;
    let mut groups = Vec::with_capacity(gn);
    for _ in 0..gn {
        groups.push(read_action_group(r)?);
    }
    let fcurves = read_fcurve_list(r)?;
    Ok(ActionChannelBag {
        old,
        name,
        slot_handle,
        groups,
        fcurves,
    })
}

fn read_strip(r: &mut R<'_>) -> std::result::Result<ActionStrip, String> {
    let old = r.u64()?;
    let strip_type = r.i8()?;
    let data_index = r.i32()?;
    let frame_start = r.f32()?;
    let frame_end = r.f32()?;
    let frame_offset = r.f32()?;
    let n = r.usize()?;
    let mut channelbags = Vec::with_capacity(n);
    for _ in 0..n {
        channelbags.push(read_channelbag(r)?);
    }
    Ok(ActionStrip {
        old,
        strip_type,
        data_index,
        frame_start,
        frame_end,
        frame_offset,
        channelbags,
    })
}

fn read_layer(r: &mut R<'_>) -> std::result::Result<ActionLayer, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let influence = r.f32()?;
    let flags = r.i32()?;
    let mix_mode = r.i32()?;
    let n = r.usize()?;
    let mut strips = Vec::with_capacity(n);
    for _ in 0..n {
        strips.push(read_strip(r)?);
    }
    Ok(ActionLayer {
        old,
        name,
        influence,
        flags,
        mix_mode,
        strips,
    })
}

fn read_slot(r: &mut R<'_>) -> std::result::Result<ActionSlot, String> {
    Ok(ActionSlot {
        old: r.u64()?,
        name: r.str()?,
        idtype: r.i16()?,
        handle: r.i32()?,
        flag: r.i32()?,
    })
}

fn read_action(r: &mut R<'_>) -> std::result::Result<Action, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let frame_start = r.f32()?;
    let frame_end = r.f32()?;
    let idroot = r.i32()?;
    let fcurves = read_fcurve_list(r)?;
    let sn = r.usize()?;
    let mut slots = Vec::with_capacity(sn);
    for _ in 0..sn {
        slots.push(read_slot(r)?);
    }
    let ln = r.usize()?;
    let mut layers = Vec::with_capacity(ln);
    for _ in 0..ln {
        layers.push(read_layer(r)?);
    }
    Ok(Action {
        old,
        name,
        frame_start,
        frame_end,
        idroot,
        fcurves,
        slots,
        layers,
    })
}

fn read_u64s_as_usize(r: &mut R<'_>) -> std::result::Result<Vec<usize>, String> {
    let raw = r.u64s()?;
    let mut out = Vec::with_capacity(raw.len());
    for v in raw {
        out.push(to_usize(v)?);
    }
    Ok(out)
}

fn read_bone(r: &mut R<'_>) -> std::result::Result<Bone, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let parent = match r.opt_u64()? {
        Some(v) => Some(to_usize(v)?),
        None => None,
    };
    let parent_old = r.u64()?;
    let children = read_u64s_as_usize(r)?;
    let head = r.f32_3()?;
    let tail = r.f32_3()?;
    let roll = r.f32()?;
    let arm_head = r.f32_3()?;
    let arm_tail = r.f32_3()?;
    let arm_roll = r.f32()?;
    let rest = r.mat4()?;
    let bone_mat = r.mat3()?;
    let length = r.f32()?;
    let flag = r.i32()?;
    let segments = r.i16()?;
    let inherit_scale_mode = r.i32()?;
    Ok(Bone {
        old,
        name,
        parent,
        parent_old,
        children,
        head,
        tail,
        roll,
        arm_head,
        arm_tail,
        arm_roll,
        rest,
        bone_mat,
        length,
        flag,
        segments,
        inherit_scale_mode,
    })
}

fn read_armature(r: &mut R<'_>) -> std::result::Result<Armature, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let flag = r.i32()?;
    let n = r.usize()?;
    let mut bones = Vec::with_capacity(n);
    for _ in 0..n {
        bones.push(read_bone(r)?);
    }
    let roots = read_u64s_as_usize(r)?;
    Ok(Armature {
        old,
        name,
        flag,
        bones,
        roots,
    })
}

fn read_anim_data(r: &mut R<'_>) -> std::result::Result<AnimData, String> {
    let action = r.u64()?;
    let slot_handle = r.i32()?;
    let influence = r.f32()?;
    let blend_mode = r.i32()?;
    let extend_mode = r.i32()?;
    let flags = r.i32()?;
    let tn = r.usize()?;
    let mut tracks = Vec::with_capacity(tn);
    for _ in 0..tn {
        let tflags = r.i32()?;
        let sn = r.usize()?;
        let mut strips = Vec::with_capacity(sn);
        for _ in 0..sn {
            strips.push(NlaStrip {
                action: r.u64()?,
                slot_handle: r.i32()?,
                start: r.f32()?,
                end: r.f32()?,
                actstart: r.f32()?,
                actend: r.f32()?,
                repeat: r.f32()?,
                scale: r.f32()?,
                influence: r.f32()?,
                blend_mode: r.i32()?,
                extend_mode: r.i32()?,
                flags: r.i32()?,
                blend_in: r.f32()?,
                blend_out: r.f32()?,
            });
        }
        tracks.push(NlaTrack {
            flags: tflags,
            strips,
        });
    }
    Ok(AnimData {
        action,
        slot_handle,
        influence,
        blend_mode,
        extend_mode,
        flags,
        tracks,
    })
}

/// Decode a driver F-Curve's optional mapping of driver output to property value.
pub fn driver_curve(value: Value<'_>) -> Option<FCurve> {
    let mut w = W::new();
    let file = value.file();
    w.u64(file.handle());
    value.write_ref(&mut w);
    let (rc, out) = file.call(OP_DRIVER_CURVE, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    read_fcurve(&mut r).ok()
}

/// Parse one action datablock from a `Value`.
pub fn action(value: Value<'_>) -> Option<Action> {
    let mut w = W::new();
    let file = value.file();
    w.u64(file.handle());
    value.write_ref(&mut w);
    let (rc, out) = file.call(OP_ACTION, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    read_action(&mut r).ok()
}

/// Read the animation data attached to an ID block such as `Object` or `Key`.
pub fn anim_data(owner: Value<'_>) -> Option<AnimData> {
    let mut w = W::new();
    let file = owner.file();
    w.u64(file.handle());
    owner.write_ref(&mut w);
    let (rc, out) = file.call(OP_ANIM_DATA, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    read_anim_data(&mut r).ok()
}

impl Blend<'_> {
    /// Iterate armature datablocks (`AR`) as owned snapshots.
    pub fn armatures(&self) -> impl Iterator<Item = Armature> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = match self.call(OP_ARMATURES, &w.buf) {
            (0, out) => {
                let mut r = R::new(&out);
                let n = r.usize().unwrap_or(0);
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    match read_armature(&mut r) {
                        Ok(v) => items.push(v),
                        Err(_) => break,
                    }
                }
                items
            }
            _ => Vec::new(),
        };
        items.into_iter()
    }

    /// Iterate action datablocks (`AC`) as owned snapshots.
    pub fn actions(&self) -> impl Iterator<Item = Action> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = match self.call(OP_ACTIONS, &w.buf) {
            (0, out) => {
                let mut r = R::new(&out);
                let n = r.usize().unwrap_or(0);
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    match read_action(&mut r) {
                        Ok(v) => items.push(v),
                        Err(_) => break,
                    }
                }
                items
            }
            _ => Vec::new(),
        };
        items.into_iter()
    }
}
