//! glTF animation export: action, active-action, NLA-track and scene sampling.
//!
//! The exporter reads animation curves directly from the engine's actions and
//! evaluates them per channel instead of rebuilding the evaluated scene each
//! frame. Object/world matrices, bone pose basis transforms and morph weights
//! are converted into glTF node TRS and weights channels.
use super::{
    failed,
    gltf_rig::{ExportedMorph, RigExports},
    scene::resource_name,
};
use ba_data_abi::blend::Value;
use ba_data_abi::blend::rig::{Action, NlaStrip, FCurve};
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_core::engine_abi::CommandError;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value as JsonValue, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) type Affine = [f32; 12];

fn dom(e: ba_core::dom::ShimError) -> CommandError {
    failed(format!("glTF animation export failed: {}", e.message))
}

/// Each named entity's world transform in the evaluated frame.
pub(super) fn transforms(engine: &NativeEngine) -> Result<HashMap<String, Affine>, CommandError> {
    let snapshot = engine.snapshot();
    let mut out = HashMap::new();
    for entity in ba_core::scene::entities(&snapshot) {
        if entity.name == ba_data_abi::scene_graph::NULL {
            continue;
        }
        if let Some(name) = resource_name(snapshot.bytes(entity.name)) {
            out.insert(name, entity.transform);
        }
    }
    Ok(out)
}

fn affine_matrix(t: &Affine) -> DMat4 {
    let t = t.map(f64::from);
    DMat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}

/// World transforms by exported entity name.
pub(super) fn named_world_matrices(
    engine: &NativeEngine,
) -> Result<HashMap<String, DMat4>, CommandError> {
    Ok(transforms(engine)?
        .into_iter()
        .map(|(name, affine)| (name, affine_matrix(&affine)))
        .collect())
}

fn z_to_y() -> DMat4 {
    DMat4::from_cols_array(&[
        1., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
    ])
}

/// Exact nearest-neighbour 3D k-d tree with no external dependencies.
pub(super) struct KdTree3 {
    points: Vec<[f32; 3]>,
    nodes: Vec<KdNode>,
}

#[derive(Clone, Copy)]
struct KdNode {
    point: u32,
    axis: u8,
    left: u32,
    right: u32,
}

const NO_NODE: u32 = u32::MAX;

impl KdTree3 {
    pub(super) fn new(points: &[[f32; 3]]) -> Self {
        let mut order: Vec<u32> = (0..points.len() as u32).collect();
        let mut nodes = Vec::with_capacity(points.len());
        if !order.is_empty() {
            build_kd(points, &mut order, 0, &mut nodes);
        }
        Self {
            points: points.to_vec(),
            nodes,
        }
    }

    pub(super) fn nearest(&self, p: [f32; 3]) -> Option<usize> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best = (NO_NODE, f32::INFINITY);
        self.search(0, p, &mut best);
        (best.0 != NO_NODE).then_some(best.0 as usize)
    }

    fn search(&self, node: u32, p: [f32; 3], best: &mut (u32, f32)) {
        if node == NO_NODE {
            return;
        }
        let n = self.nodes[node as usize];
        let pt = self.points[n.point as usize];
        let dx = p[0] - pt[0];
        let dy = p[1] - pt[1];
        let dz = p[2] - pt[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best.1 {
            *best = (n.point, d2);
        }
        let axis = n.axis as usize;
        let diff = p[axis] - pt[axis];
        let (near, far) = if diff <= 0.0 {
            (n.left, n.right)
        } else {
            (n.right, n.left)
        };
        self.search(near, p, best);
        if diff * diff < best.1 {
            self.search(far, p, best);
        }
    }
}

fn build_kd(points: &[[f32; 3]], order: &mut [u32], depth: usize, nodes: &mut Vec<KdNode>) -> u32 {
    if order.is_empty() {
        return NO_NODE;
    }
    let axis = depth % 3;
    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        points[a as usize][axis].total_cmp(&points[b as usize][axis])
    });
    let point = order[mid];
    let id = nodes.len() as u32;
    nodes.push(KdNode {
        point,
        axis: axis as u8,
        left: NO_NODE,
        right: NO_NODE,
    });
    let (left, tail) = order.split_at_mut(mid);
    let right = &mut tail[1..];
    let l = build_kd(points, left, depth + 1, nodes);
    let r = build_kd(points, right, depth + 1, nodes);
    nodes[id as usize].left = l;
    nodes[id as usize].right = r;
    id
}

/// Animation export mode, matching Blender 5.3 io_scene_gltf2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationMode {
    Actions,
    ActiveActions,
    NlaTracks,
    Scene,
}

/// Sample frames first..=last and add the motion found to the document as
/// one animation. Returns what could not be animated; Ok(None) when nothing
/// moves. The engine is left at the frame it was on.
pub fn write(
    engine: &mut NativeEngine,
    json: &mut JsonValue,
    bin: &mut Vec<u8>,
    span: (i64, i64),
) -> Result<Option<Vec<String>>, CommandError> {
    write_with(engine, json, bin, span, true)
}

/// [write], with explicit export_yup coordinate basis.
pub fn write_with(
    engine: &mut NativeEngine,
    json: &mut JsonValue,
    bin: &mut Vec<u8>,
    span: (i64, i64),
    export_yup: bool,
) -> Result<Option<Vec<String>>, CommandError> {
    let rig = RigExports::default();
    let (wrote, warnings) = write_gltf_with_span(
        engine,
        json,
        bin,
        &rig,
        span,
        export_yup,
        AnimationMode::Scene,
        false,
    )?;
    Ok(wrote.then_some(warnings))
}

/// Every named entity's world transform at each frame of first..=last. The
/// engine is left at the frame it was on.
pub(super) fn sample(
    engine: &mut NativeEngine,
    (first, last): (i64, i64),
) -> Result<Vec<HashMap<String, Affine>>, CommandError> {
    let frame = |f: i64| {
        i32::try_from(f).map_err(|_| failed(format!("frame {f} is outside the frame range")))
    };
    let checkpoint = engine.checkpoint();
    let mut samples = Vec::new();
    let sampled: Result<(), CommandError> = (first..=last).try_for_each(|f| {
        engine.frame_set(frame(f)?).map_err(dom)?;
        samples.push(transforms(engine)?);
        Ok(())
    });
    engine.restore(&checkpoint).map_err(dom)?;
    sampled?;
    Ok(samples)
}

/// Write glTF animations in the requested mode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_gltf(
    engine: &mut NativeEngine,
    json: &mut JsonValue,
    bin: &mut Vec<u8>,
    rig: &RigExports,
    span: (i64, i64),
    export_yup: bool,
    mode: AnimationMode,
    ranged: bool,
) -> Result<(bool, Vec<String>), CommandError> {
    write_gltf_with_span(engine, json, bin, rig, span, export_yup, mode, ranged)
}

#[allow(clippy::too_many_arguments)]
fn write_gltf_with_span(
    engine: &mut NativeEngine,
    json: &mut JsonValue,
    bin: &mut Vec<u8>,
    rig: &RigExports,
    span: (i64, i64),
    export_yup: bool,
    mode: AnimationMode,
    ranged: bool,
) -> Result<(bool, Vec<String>), CommandError> {
    let scene = engine.active_scene().map_err(dom)?;
    let number = |key: &str, fallback: f64| {
        let stored = engine.get_json(scene, key).ok();
        stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
    };
    let fps = number("render.fps", 24.) / number("render.fps_base", 1.);
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let ctx = build_context(engine, json, rig, export_yup)?;
    let actions = parse_all_actions(engine)?;
    let explicit_range = ranged.then_some((span.0 as f32, span.1 as f32));
    let mut builder = Builder::new(json, bin);
    let mut animations: Vec<JsonValue> = Vec::new();
    match mode {
        AnimationMode::Actions => {
            let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
            let mut labels: HashMap<String, usize> = HashMap::new();
            for (index, action) in actions.iter().enumerate() {
                let label = action_label(&action.parsed.name, &ctx);
                let group = match labels.get(&label).copied() {
                    Some(group) => group,
                    None => {
                        let group = groups.len();
                        groups.push((label.clone(), Vec::new()));
                        labels.insert(label, group);
                        group
                    }
                };
                groups[group].1.push(index);
            }
            for (label, indices) in groups {
                let mut anim = RawAnim::new(label);
                for index in indices {
                    let action = &actions[index];
                    let origin = explicit_range
                        .map(|range| range.0.min(0.0))
                        .unwrap_or(action.parsed.min_frame.min(0.0));
                    let timing = Timing::Action {
                        range: explicit_range,
                        origin,
                        fps,
                    };
                    emit_action(
                        engine,
                        &ctx,
                        &mut builder,
                        &mut anim,
                        action.old,
                        &action.parsed,
                        &timing,
                    )?;
                }
                if !anim.channels.is_empty() {
                    animations.push(anim.into_json());
                }
            }
        }
        AnimationMode::ActiveActions => {
            emit_active(
                engine,
                &ctx,
                &actions,
                &mut builder,
                &mut animations,
                explicit_range,
                fps,
            )?;
        }
        AnimationMode::NlaTracks => {
            emit_nla(engine, &ctx, &actions, &mut builder, &mut animations, fps)?;
        }
        AnimationMode::Scene => {
            let mut anim = RawAnim::new("Animation".into());
            let timing = Timing::Scene { span, fps };
            for (ni, node) in ctx.nodes.iter().enumerate() {
                let Some(handle) = node.handle else {
                    continue;
                };
                let Some(slot) = bound_slot(engine, handle, &actions)? else {
                    continue;
                };
                if !slot.object.any_keyed() {
                    continue;
                }
                emit_object(engine, &ctx, &mut builder, &mut anim, ni, slot, &timing)?;
            }
            for (si, skin) in ctx.skins.iter().enumerate() {
                let Some(slot) = bound_slot(engine, skin.handle, &actions)? else {
                    continue;
                };
                if slot.bones.is_empty() {
                    continue;
                }
                emit_bones(&ctx, &mut builder, &mut anim, si, slot, &timing)?;
            }
            for (mi, morph) in ctx.morphs.iter().enumerate() {
                let Some(key) = morph.key_handle else {
                    continue;
                };
                let Some(slot) = bound_slot(engine, key, &actions)? else {
                    continue;
                };
                if slot.morphs.is_empty() {
                    continue;
                }
                emit_morph(&ctx, &mut builder, &mut anim, mi, slot, &timing)?;
            }
            if !anim.channels.is_empty() {
                animations.push(anim.into_json());
            }
        }
    }
    let wrote = builder.finish(animations);
    Ok((wrote, builder.warnings))
}

struct ActionEntry {
    old: u64,
    parsed: ParsedAction,
}

fn parse_all_actions(engine: &NativeEngine) -> Result<Vec<ActionEntry>, CommandError> {
    let mut out = Vec::new();
    for handle in engine.items(Kind::Action) {
        let value = engine.value(handle).map_err(dom)?;
        let Some(action) = ba_data_abi::blend::rig::action(value) else {
            continue;
        };
        out.push(ActionEntry {
            old: handle.old(),
            parsed: parse_action(action),
        });
    }
    Ok(out)
}

#[derive(Default)]
struct CurveSet {
    components: [Option<FCurve>; 4],
}

impl CurveSet {
    fn keyed(&self) -> bool {
        self.components
            .iter()
            .any(|curve| curve.as_ref().is_some_and(|c| !c.keyframes.is_empty()))
    }

    fn curves(&self) -> Vec<&FCurve> {
        self.components
            .iter()
            .filter_map(|curve| curve.as_ref())
            .filter(|curve| !curve.keyframes.is_empty())
            .collect()
    }

    fn eval(&self, component: usize, frame: f32, default: f32) -> f32 {
        self.components
            .get(component)
            .and_then(|curve| curve.as_ref())
            .filter(|curve| !curve.keyframes.is_empty())
            .map_or(default, |curve| eval_fcurve(curve, frame))
    }
}

#[derive(Default)]
struct TrsChannels {
    location: CurveSet,
    rotation_euler: CurveSet,
    rotation_quaternion: CurveSet,
    scale: CurveSet,
}

impl TrsChannels {
    fn any_keyed(&self) -> bool {
        self.location.keyed()
            || self.rotation_euler.keyed()
            || self.rotation_quaternion.keyed()
            || self.scale.keyed()
    }
}

#[derive(Default)]
struct ParsedSlot {
    handle: i32,
    name: String,
    bones: BTreeMap<String, TrsChannels>,
    object: TrsChannels,
    morphs: BTreeMap<String, FCurve>,
}

struct ParsedAction {
    name: String,
    slots: Vec<ParsedSlot>,
    min_frame: f32,
}

fn parse_action(action: Action) -> ParsedAction {
    let mut slots: BTreeMap<i32, ParsedSlot> = BTreeMap::new();
    let mut min_frame: Option<f32> = None;
    let slot_name = |handle: i32, fallback: &str| -> String {
        action
            .slots
            .iter()
            .find(|slot| slot.handle == handle)
            .map(|slot| slot.identifier().to_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| fallback.to_owned())
    };
    if !action.fcurves.is_empty() {
        let slot = slots.entry(0).or_insert_with(|| ParsedSlot {
            handle: 0,
            name: String::new(),
            ..Default::default()
        });
        for curve in &action.fcurves {
            add_fcurve(slot, curve.clone(), &mut min_frame);
        }
    }
    for bag in action.channelbags() {
        let slot = slots.entry(bag.slot_handle).or_insert_with(|| ParsedSlot {
            handle: bag.slot_handle,
            name: slot_name(bag.slot_handle, &bag.name),
            ..Default::default()
        });
        if slot.name.is_empty() && !bag.name.is_empty() {
            slot.name = bag.name.clone();
        }
        for curve in &bag.fcurves {
            add_fcurve(slot, curve.clone(), &mut min_frame);
        }
    }
    let _ = slot_name;
    ParsedAction {
        name: action.name,
        slots: slots.into_values().collect(),
        min_frame: min_frame.unwrap_or(0.0),
    }
}

fn add_fcurve(slot: &mut ParsedSlot, curve: FCurve, min_frame: &mut Option<f32>) {
    for key in &curve.keyframes {
        if key.frame.is_finite() {
            *min_frame = Some(min_frame.map_or(key.frame, |min| min.min(key.frame)));
        }
    }
    let path = curve.rna_path.clone();
    let index = curve.array_index;
    if let Some(rest) = path.strip_prefix("pose.bones[\"") {
        let Some(end) = rest.find("\"].") else {
            return;
        };
        let bone = rest[..end].to_owned();
        let prop = &rest[end + 3..];
        let channels = slot.bones.entry(bone).or_default();
        let set = match prop {
            "location" => Some(&mut channels.location),
            "rotation_euler" => Some(&mut channels.rotation_euler),
            "rotation_quaternion" => Some(&mut channels.rotation_quaternion),
            "scale" => Some(&mut channels.scale),
            _ => None,
        };
        if let Some(set) = set {
            set_component(set, index, curve);
        }
        return;
    }
    if let Some(rest) = path.strip_prefix("key_blocks[\"") {
        let Some(name) = rest.strip_suffix("\"].value") else {
            return;
        };
        if index == 0 {
            slot.morphs.insert(name.to_owned(), curve);
        }
        return;
    }
    let set = match path.as_str() {
        "location" => Some(&mut slot.object.location),
        "rotation_euler" => Some(&mut slot.object.rotation_euler),
        "rotation_quaternion" => Some(&mut slot.object.rotation_quaternion),
        "scale" => Some(&mut slot.object.scale),
        _ => None,
    };
    if let Some(set) = set {
        set_component(set, index, curve);
    }
}

fn set_component(set: &mut CurveSet, index: i32, curve: FCurve) {
    if let Ok(index) = usize::try_from(index)
        && index < set.components.len()
    {
        set.components[index] = Some(curve);
    }
}

fn eval_fcurve(curve: &FCurve, frame: f32) -> f32 {
    let keys = &curve.keyframes;
    if keys.is_empty() {
        return 0.0;
    }
    if frame <= keys[0].frame {
        return keys[0].value;
    }
    let last = keys.len() - 1;
    if frame >= keys[last].frame {
        return keys[last].value;
    }
    let index = keys.partition_point(|key| key.frame <= frame);
    if index == 0 {
        return keys[0].value;
    }
    let a = &keys[index - 1];
    let b = &keys[index];
    let duration = b.frame - a.frame;
    if duration <= 0.0 {
        return b.value;
    }
    if a.sampled {
        let t = (frame - a.frame) / duration;
        return a.value + (b.value - a.value) * t;
    }
    match a.interpolation {
        0 => a.value,
        1 => {
            let t = (frame - a.frame) / duration;
            a.value + (b.value - a.value) * t
        }
        2 => eval_bezier(a, b, frame),
        _ => {
            let t = (frame - a.frame) / duration;
            a.value + (b.value - a.value) * t
        }
    }
}

fn eval_bezier(a: &ba_data_abi::blend::rig::Keyframe, b: &ba_data_abi::blend::rig::Keyframe, frame: f32) -> f32 {
    let x0 = a.frame;
    let x3 = b.frame;
    let len = x3 - x0;
    if len <= 0.0 {
        return a.value;
    }
    let (mut x1, mut y1) = (a.handle_right[0], a.handle_right[1]);
    let (mut x2, mut y2) = (b.handle_left[0], b.handle_left[1]);
    let len1 = (x0 - x1).abs();
    if len1 > len {
        let fac = len / len1;
        x1 = x0 - fac * (x0 - x1);
        y1 = a.value - fac * (a.value - y1);
    }
    let len2 = (x3 - x2).abs();
    if len2 > len {
        let fac = len / len2;
        x2 = x3 - fac * (x3 - x2);
        y2 = b.value - fac * (b.value - y2);
    }
    let (y0, y3) = (a.value, b.value);
    let monotonic = x1 >= x0 - 1e-4 && x2 >= x1 - 1e-4 && x3 >= x2 - 1e-4;
    if !monotonic || !x0.is_finite() || !x3.is_finite() {
        let t = ((frame - x0) / len).clamp(0.0, 1.0);
        return bezier_value(y0, y1, y2, y3, t);
    }
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..32 {
        let mid = (lo + hi) * 0.5;
        let x = bezier_value(x0, x1, x2, x3, mid);
        if x < frame {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    bezier_value(y0, y1, y2, y3, (lo + hi) * 0.5)
}

fn bezier_value(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    let u = 1.0 - t;
    u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyInterp {
    Step,
    Linear,
    Bake,
}

fn curves_interp(curves: &[&FCurve]) -> KeyInterp {
    let mut any_segment = false;
    let mut all_step = true;
    let mut all_linear = true;
    for curve in curves {
        for pair in curve.keyframes.windows(2) {
            any_segment = true;
            let a = &pair[0];
            let linear = a.sampled || a.interpolation == 1;
            let step = !a.sampled && a.interpolation == 0;
            all_linear &= linear;
            all_step &= step;
        }
    }
    if !any_segment {
        KeyInterp::Linear
    } else if all_step {
        KeyInterp::Step
    } else if all_linear {
        KeyInterp::Linear
    } else {
        KeyInterp::Bake
    }
}

fn union_key_frames(curves: &[&FCurve]) -> Vec<f32> {
    let mut frames = Vec::new();
    for curve in curves {
        for key in &curve.keyframes {
            if key.frame.is_finite() {
                frames.push(key.frame);
            }
        }
    }
    frames.sort_by(|a, b| a.total_cmp(b));
    frames.dedup_by(|a, b| (*a - *b).abs() <= 1e-5);
    frames
}

fn clipped_key_frames(union: &[f32], range: Option<(f32, f32)>) -> Vec<f32> {
    let Some((start, end)) = range else {
        return union.to_vec();
    };
    let mut frames: Vec<f32> = union
        .iter()
        .copied()
        .filter(|frame| *frame >= start - 1e-5 && *frame <= end + 1e-5)
        .collect();
    if frames.is_empty() {
        if (end - start).abs() > 1e-5 {
            frames.push(start);
            frames.push(end);
        } else {
            frames.push(start);
        }
    }
    frames
}

fn bake_frames(min: f32, max: f32, range: Option<(f32, f32)>) -> Vec<f32> {
    let (lo, hi) = range.unwrap_or((min, max));
    let start = lo.ceil();
    let end = hi.floor();
    let mut frames = Vec::new();
    if end >= start {
        let mut frame = start;
        while frame <= end {
            frames.push(frame);
            frame += 1.0;
        }
    }
    if frames.is_empty() {
        frames.push(lo);
        if (hi - lo).abs() > 1e-5 {
            frames.push(hi);
        }
    } else if range.is_some() {
        for edge in [lo, hi] {
            if edge.is_finite() && !frames.iter().any(|frame| (*frame - edge).abs() <= 1e-5) {
                frames.push(edge);
            }
        }
    } else {
        for edge in [min, max] {
            if edge.is_finite() && !frames.iter().any(|frame| (*frame - edge).abs() <= 1e-5) {
                frames.push(edge);
            }
        }
    }
    frames.sort_by(|a, b| a.total_cmp(b));
    frames.dedup_by(|a, b| (*a - *b).abs() <= 1e-5);
    frames
}

struct NlaMap {
    start: f32,
    end: f32,
    actstart: f32,
    actend: f32,
    scale: f32,
    reverse: bool,
}

impl NlaMap {
    fn from_strip(strip: &NlaStrip) -> Self {
        let scale = if strip.scale != 0.0 && strip.scale.is_finite() {
            strip.scale.abs()
        } else if strip.actend > strip.actstart && strip.end > strip.start {
            (strip.end - strip.start) / (strip.actend - strip.actstart)
        } else {
            1.0
        };
        Self {
            start: strip.start,
            end: strip.end,
            actstart: strip.actstart,
            actend: strip.actend,
            scale,
            reverse: strip.flags & (1 << 11) != 0,
        }
    }

    fn action_range(&self) -> (f32, f32) {
        if self.actend > self.actstart {
            (self.actstart, self.actend)
        } else {
            (0.0, self.actend.max(self.actstart))
        }
    }

    fn map(&self, action_frame: f32) -> f32 {
        let span = (action_frame - self.actstart) * self.scale;
        if self.reverse {
            self.end - span
        } else {
            self.start + span
        }
    }
}

enum Timing {
    Action {
        range: Option<(f32, f32)>,
        origin: f32,
        fps: f64,
    },
    Nla {
        map: NlaMap,
        origin: f32,
        fps: f64,
    },
    Scene {
        span: (i64, i64),
        fps: f64,
    },
}

impl Timing {
    fn is_scene(&self) -> bool {
        matches!(self, Self::Scene { .. })
    }

    fn scene_frames(&self) -> Vec<f32> {
        match self {
            Self::Scene { span, .. } => {
                if span.0 > span.1 {
                    Vec::new()
                } else {
                    (span.0..=span.1).map(|frame| frame as f32).collect()
                }
            }
            _ => Vec::new(),
        }
    }

    fn channel_frames(&self, curves: &[&FCurve], force_bake: bool) -> (Vec<f32>, KeyInterp) {
        match self {
            Self::Scene { .. } => (self.scene_frames(), KeyInterp::Linear),
            Self::Action { range, .. } => channel_frames_common(curves, force_bake, *range),
            Self::Nla { map, .. } => {
                channel_frames_common(curves, force_bake, Some(map.action_range()))
            }
        }
    }

    fn seconds(&self, frames: &[f32]) -> Vec<f32> {
        match self {
            Self::Action { origin, fps, .. } => frames
                .iter()
                .map(|frame| ((*frame - *origin) as f64 / *fps) as f32)
                .collect(),
            Self::Nla { map, origin, fps } => frames
                .iter()
                .map(|frame| ((map.map(*frame) - *origin) as f64 / *fps) as f32)
                .collect(),
            Self::Scene { span, fps } => {
                let origin = span.0.min(0) as f32;
                frames
                    .iter()
                    .map(|frame| ((*frame - origin) as f64 / *fps) as f32)
                    .collect()
            }
        }
    }
}

fn channel_frames_common(
    curves: &[&FCurve],
    force_bake: bool,
    range: Option<(f32, f32)>,
) -> (Vec<f32>, KeyInterp) {
    let interp = curves_interp(curves);
    let union = union_key_frames(curves);
    if union.is_empty() {
        return (Vec::new(), interp);
    }
    if force_bake || interp == KeyInterp::Bake {
        let min = union[0];
        let max = union[union.len() - 1];
        return (bake_frames(min, max, range), KeyInterp::Linear);
    }
    let frames = clipped_key_frames(&union, range);
    let out = if interp == KeyInterp::Step {
        KeyInterp::Step
    } else {
        KeyInterp::Linear
    };
    (frames, out)
}

// ---- Writer -----------------------------------------------------------------

struct Builder<'a> {
    json: &'a mut JsonValue,
    bin: &'a mut Vec<u8>,
    time_cache: HashMap<Vec<u32>, usize>,
    warnings: Vec<String>,
}

impl<'a> Builder<'a> {
    fn new(json: &'a mut JsonValue, bin: &'a mut Vec<u8>) -> Self {
        Self {
            json,
            bin,
            time_cache: HashMap::new(),
            warnings: Vec::new(),
        }
    }

    fn accessor(&mut self, values: &[f32], kind: &str, width: usize, bounds: bool) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        let offset = self.bin.len();
        self.bin.reserve(values.len() * 4);
        for value in values {
            self.bin.extend_from_slice(&value.to_le_bytes());
        }
        let byte_length = values.len() * 4;
        let view = push_array(
            self.json,
            "bufferViews",
            json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": byte_length
            }),
        );
        let count = values.len() / width;
        let mut accessor = json!({
            "bufferView": view,
            "componentType": 5126,
            "count": count,
            "type": kind
        });
        if bounds && count > 0 {
            let mut min = vec![f32::INFINITY; width];
            let mut max = vec![f32::NEG_INFINITY; width];
            for chunk in values.chunks_exact(width) {
                for (component, &value) in chunk.iter().enumerate() {
                    if value.is_finite() {
                        min[component] = min[component].min(value);
                        max[component] = max[component].max(value);
                    }
                }
            }
            accessor["min"] = json!(min);
            accessor["max"] = json!(max);
        }
        push_array(self.json, "accessors", accessor)
    }

    fn input_accessor(&mut self, times: &[f32]) -> usize {
        let key: Vec<u32> = times.iter().map(|value| value.to_bits()).collect();
        if let Some(&accessor) = self.time_cache.get(&key) {
            return accessor;
        }
        let accessor = self.accessor(times, "SCALAR", 1, true);
        self.time_cache.insert(key, accessor);
        accessor
    }

    fn finish(&mut self, animations: Vec<JsonValue>) -> bool {
        if animations.is_empty() {
            return false;
        }
        self.json["animations"] = JsonValue::Array(animations);
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        if !self.json["buffers"].is_array() {
            self.json["buffers"] = json!([{}]);
        }
        let byte_length = self.bin.len();
        self.json["buffers"][0]["byteLength"] = json!(byte_length);
        true
    }
}

fn push_array(root: &mut JsonValue, key: &str, item: JsonValue) -> usize {
    if !root[key].is_array() {
        root[key] = json!([]);
    }
    let list = root[key].as_array_mut().expect("an array was just ensured");
    list.push(item);
    list.len() - 1
}

struct RawAnim {
    name: String,
    channels: Vec<JsonValue>,
    samplers: Vec<JsonValue>,
}

impl RawAnim {
    fn new(name: String) -> Self {
        Self {
            name,
            channels: Vec::new(),
            samplers: Vec::new(),
        }
    }

    fn into_json(self) -> JsonValue {
        json!({
            "name": self.name,
            "channels": self.channels,
            "samplers": self.samplers
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn add_channel(
    builder: &mut Builder,
    anim: &mut RawAnim,
    node: usize,
    path: &str,
    times: &[f32],
    values: &[f32],
    kind: &str,
    width: usize,
    interpolation: &str,
) -> Result<(), CommandError> {
    if times.is_empty() {
        return Ok(());
    }
    if values.len() != times.len() * width {
        return Err(failed(format!(
            "glTF animation channel {path} has {} values for {} keys of width {width}",
            values.len(),
            times.len()
        )));
    }
    let input = builder.input_accessor(times);
    let output = builder.accessor(values, kind, width, false);
    let sampler = anim.samplers.len();
    anim.samplers.push(json!({
        "input": input,
        "output": output,
        "interpolation": interpolation
    }));
    anim.channels.push(json!({
        "sampler": sampler,
        "target": {"node": node, "path": path}
    }));
    Ok(())
}

// ---- Context ----------------------------------------------------------------

struct NodeTarget {
    name: String,
    gltf_node: usize,
    handle: Option<Handle>,
    mesh: bool,
    rest_trs: ([f64; 3], [f64; 4], [f64; 3]),
    rest_world: DMat4,
}

struct BoneOut {
    node: usize,
    rest_local: DMat4,
}

struct SkinTarget {
    handle: Handle,
    name: String,
    data_name: String,
    bones: HashMap<String, BoneOut>,
}

struct MorphTarget {
    key_handle: Option<Handle>,
    key_name: String,
    mesh_name: String,
    gltf_node: usize,
    target_names: Vec<String>,
    base: Vec<f32>,
}

struct Ctx {
    to_gltf: DMat4,
    nodes: Vec<NodeTarget>,
    skins: Vec<SkinTarget>,
    morphs: Vec<MorphTarget>,
    world: HashMap<String, DMat4>,
}

fn node_f64<const N: usize>(value: &JsonValue, fallback: [f64; N]) -> [f64; N] {
    value
        .as_array()
        .map(|list| {
            let mut out = fallback;
            for (slot, item) in out.iter_mut().zip(list) {
                if let Some(number) = item.as_f64() {
                    *slot = number;
                }
            }
            out
        })
        .unwrap_or(fallback)
}

fn build_context(
    engine: &NativeEngine,
    json: &JsonValue,
    rig: &RigExports,
    y_up: bool,
) -> Result<Ctx, CommandError> {
    let to_gltf = if y_up { z_to_y() } else { DMat4::IDENTITY };
    let world = named_world_matrices(engine)?;
    let mut joint_nodes: HashSet<usize> = HashSet::new();
    for skin in &rig.skins {
        for (_, node, _, _) in &skin.joints {
            joint_nodes.insert(*node);
        }
    }
    let mut nodes = Vec::new();
    for (index, node) in json["nodes"].as_array().into_iter().flatten().enumerate() {
        if joint_nodes.contains(&index) {
            continue;
        }
        let Some(name) = node["name"].as_str() else {
            continue;
        };
        let Ok(handle) = engine.find(Kind::Object, name) else {
            continue;
        };
        let rest_trs = (
            node_f64::<3>(&node["translation"], [0.0; 3]),
            node_f64::<4>(&node["rotation"], [0.0, 0.0, 0.0, 1.0]),
            node_f64::<3>(&node["scale"], [1.0; 3]),
        );
        let rest_world = world.get(name).copied().unwrap_or_else(|| {
            DMat4::from_scale_rotation_translation(
                DVec3::from_array(rest_trs.2),
                DQuat::from_xyzw(rest_trs.1[0], rest_trs.1[1], rest_trs.1[2], rest_trs.1[3]),
                DVec3::from_array(rest_trs.0),
            )
        });
        nodes.push(NodeTarget {
            name: name.to_owned(),
            gltf_node: index,
            handle: Some(handle),
            mesh: node.get("mesh").is_some(),
            rest_trs,
            rest_world,
        });
    }
    let mut skins = Vec::new();
    for skin in &rig.skins {
        let name = skin.armature_name.clone();
        let data_name = match engine.ptr(skin.armature_obj, "data").map_err(dom)? {
            Some(data) => engine.value(data).map_err(dom)?.id_name().to_owned(),
            None => String::new(),
        };
        let mut bones = HashMap::new();
        for (ji, node, bone_name, _) in &skin.joints {
            let Some(&rest_local) = skin.rest_local.get(*ji) else {
                continue;
            };
            bones.insert(
                bone_name.clone(),
                BoneOut {
                    node: *node,
                    rest_local,
                },
            );
        }
        skins.push(SkinTarget {
            handle: skin.armature_obj,
            name,
            data_name,
            bones,
        });
    }
    let mut morphs = Vec::new();
    for morph in &rig.morphs {
        let key_handle = engine.ptr(morph.mesh_data, "key").map_err(dom)?;
        let key_name = match key_handle {
            Some(key) => engine.value(key).map_err(dom)?.id_name().to_owned(),
            None => String::new(),
        };
        let mut mesh_name = String::new();
        for object in engine.items(Kind::Object) {
            if engine.ptr(object, "data").map_err(dom)? == Some(morph.mesh_data) {
                mesh_name = engine.value(object).map_err(dom)?.id_name().to_owned();
                break;
            }
        }
        let base = read_base_weights(engine, morph)?;
        morphs.push(MorphTarget {
            key_handle,
            key_name,
            mesh_name,
            gltf_node: morph.gltf_node,
            target_names: morph.target_names.clone(),
            base,
        });
    }
    Ok(Ctx {
        to_gltf,
        nodes,
        skins,
        morphs,
        world,
    })
}

fn read_base_weights(
    engine: &NativeEngine,
    morph: &ExportedMorph,
) -> Result<Vec<f32>, CommandError> {
    let mut out = vec![0.0_f32; morph.target_names.len()];
    let value = engine.value(morph.mesh_data).map_err(dom)?;
    let Some(key) = value.follow("key") else {
        return Ok(out);
    };
    let mut by_name = HashMap::new();
    for block in key.list("block") {
        by_name.insert(block.string("name").to_owned(), block.float("curval"));
    }
    for (index, name) in morph.target_names.iter().enumerate() {
        if let Some(&value) = by_name.get(name) {
            out[index] = value;
        }
    }
    Ok(out)
}

// ---- Matching ---------------------------------------------------------------

fn slot_owner(slot: &ParsedSlot) -> &str {
    let name = slot.name.as_str();
    let bytes = name.as_bytes();
    if bytes.len() > 2 && bytes[0].is_ascii_uppercase() && bytes[1].is_ascii_uppercase() {
        &name[2..]
    } else {
        name
    }
}

fn bound_matches(
    engine: &NativeEngine,
    owner: Handle,
    action_old: u64,
    slot_handle: i32,
) -> Result<bool, CommandError> {
    let bound = engine.bound_action(owner).map_err(dom)?;
    Ok(bound.is_some_and(|(action, slot)| {
        action.old() == action_old && (slot_handle == 0 || slot == slot_handle)
    }))
}

fn resolve_skin(
    ctx: &Ctx,
    engine: &NativeEngine,
    action_old: u64,
    action_name: &str,
    slot: &ParsedSlot,
) -> Result<Option<usize>, CommandError> {
    let owner = slot_owner(slot);
    let mut best: Option<(i32, usize)> = None;
    for (index, skin) in ctx.skins.iter().enumerate() {
        if !slot
            .bones
            .keys()
            .any(|bone| skin.bones.contains_key(bone.as_str()))
        {
            continue;
        }
        let mut score = 10;
        if bound_matches(engine, skin.handle, action_old, slot.handle)? {
            score += 100;
        }
        if !owner.is_empty() && (owner == skin.name || owner == skin.data_name) {
            score += 50;
        }
        if !action_name.is_empty() && action_name.ends_with(&format!("_{}", skin.name)) {
            score += 30;
        }
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, index));
        }
    }
    Ok(best.map(|(_, index)| index))
}

fn resolve_node(
    ctx: &Ctx,
    engine: &NativeEngine,
    action_old: u64,
    action_name: &str,
    slot: &ParsedSlot,
) -> Result<Option<usize>, CommandError> {
    let owner = slot_owner(slot);
    let mut best: Option<(i32, usize)> = None;
    for (index, node) in ctx.nodes.iter().enumerate() {
        let Some(handle) = node.handle else {
            continue;
        };
        let mut score = 0;
        if bound_matches(engine, handle, action_old, slot.handle)? {
            score += 100;
        }
        if !owner.is_empty() && owner == node.name {
            score += 80;
        }
        if !action_name.is_empty() && action_name.ends_with(&format!("_{}", node.name)) {
            score += 30;
        }
        if score > 0 && best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, index));
        }
    }
    if best.is_none() && owner.is_empty() && ctx.nodes.len() == 1 {
        return Ok(Some(0));
    }
    Ok(best.map(|(_, index)| index))
}

fn resolve_morph(
    ctx: &Ctx,
    engine: &NativeEngine,
    action_old: u64,
    action_name: &str,
    slot: &ParsedSlot,
) -> Result<Option<usize>, CommandError> {
    let owner = slot_owner(slot);
    let mut best: Option<(i32, usize)> = None;
    for (index, morph) in ctx.morphs.iter().enumerate() {
        if !slot
            .morphs
            .keys()
            .any(|name| morph.target_names.iter().any(|target| target == name))
        {
            continue;
        }
        let mut score = 10;
        if let Some(key) = morph.key_handle
            && bound_matches(engine, key, action_old, slot.handle)?
        {
            score += 100;
        }
        if !owner.is_empty() && (owner == morph.key_name || owner == morph.mesh_name) {
            score += 50;
        }
        if !action_name.is_empty()
            && (action_name.ends_with("_Key")
                || action_name.ends_with(&format!("_{}", morph.mesh_name)))
        {
            score += 20;
        }
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, index));
        }
    }
    Ok(best.map(|(_, index)| index))
}

fn action_label(action_name: &str, ctx: &Ctx) -> String {
    let mut owners: Vec<String> = Vec::new();
    for node in &ctx.nodes {
        owners.push(node.name.clone());
    }
    for skin in &ctx.skins {
        owners.push(skin.name.clone());
        if !skin.data_name.is_empty() {
            owners.push(skin.data_name.clone());
        }
    }
    for morph in &ctx.morphs {
        if !morph.mesh_name.is_empty() {
            owners.push(morph.mesh_name.clone());
        }
        if !morph.key_name.is_empty() {
            owners.push(morph.key_name.clone());
        }
    }
    owners.sort();
    owners.dedup();
    let mut best_suffix: Option<String> = None;
    for owner in &owners {
        if owner.is_empty() {
            continue;
        }
        let suffix = format!("_{owner}");
        if action_name.ends_with(&suffix)
            && action_name.len() > suffix.len()
            && best_suffix
                .as_ref()
                .is_none_or(|best| suffix.len() > best.len())
        {
            best_suffix = Some(suffix);
        }
    }
    for morph in &ctx.morphs {
        if morph.mesh_name.is_empty() {
            continue;
        }
        let suffix = format!("_{}_Key", morph.mesh_name);
        if action_name.ends_with(&suffix)
            && action_name.len() > suffix.len()
            && best_suffix
                .as_ref()
                .is_none_or(|best| suffix.len() > best.len())
        {
            best_suffix = Some(suffix);
        }
    }
    if let Some(suffix) = best_suffix {
        return action_name[..action_name.len() - suffix.len()].to_owned();
    }
    for owner in &owners {
        if owner.is_empty() {
            continue;
        }
        let auto = format!("{owner}Action");
        if action_name == auto
            || action_name
                .strip_prefix(&auto)
                .is_some_and(|rest| rest.starts_with('.'))
        {
            return "Animation".into();
        }
    }
    if action_name.is_empty() {
        "Animation".into()
    } else {
        action_name.to_owned()
    }
}

fn slot_for_handle(parsed: &ParsedAction, handle: i32) -> Option<&ParsedSlot> {
    parsed
        .slots
        .iter()
        .find(|slot| slot.handle == handle)
        .or_else(|| {
            if parsed.slots.len() == 1 {
                parsed.slots.first()
            } else {
                None
            }
        })
}

fn bound_slot<'a>(
    engine: &NativeEngine,
    owner: Handle,
    actions: &'a [ActionEntry],
) -> Result<Option<&'a ParsedSlot>, CommandError> {
    let Some((action, slot)) = engine.bound_action(owner).map_err(dom)? else {
        return Ok(None);
    };
    let Some(entry) = actions.iter().find(|entry| entry.old == action.old()) else {
        return Ok(None);
    };
    Ok(slot_for_handle(&entry.parsed, slot))
}

// ---- Modes ------------------------------------------------------------------

fn emit_action(
    engine: &NativeEngine,
    ctx: &Ctx,
    builder: &mut Builder,
    anim: &mut RawAnim,
    action_old: u64,
    action: &ParsedAction,
    timing: &Timing,
) -> Result<(), CommandError> {
    for slot in &action.slots {
        if !slot.bones.is_empty()
            && let Some(index) = resolve_skin(ctx, engine, action_old, &action.name, slot)?
        {
            emit_bones(ctx, builder, anim, index, slot, timing)?;
        }
        if slot.object.any_keyed()
            && let Some(index) = resolve_node(ctx, engine, action_old, &action.name, slot)?
        {
            emit_object(engine, ctx, builder, anim, index, slot, timing)?;
        }
        if !slot.morphs.is_empty()
            && let Some(index) = resolve_morph(ctx, engine, action_old, &action.name, slot)?
        {
            emit_morph(ctx, builder, anim, index, slot, timing)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Binding {
    Node(usize),
    Skin(usize),
    Morph(usize),
}

fn emit_active(
    engine: &NativeEngine,
    ctx: &Ctx,
    actions: &[ActionEntry],
    builder: &mut Builder,
    animations: &mut Vec<JsonValue>,
    explicit_range: Option<(f32, f32)>,
    fps: f64,
) -> Result<(), CommandError> {
    let mut order: Vec<u64> = Vec::new();
    let mut bindings: HashMap<u64, Vec<(Binding, i32)>> = HashMap::new();
    let mut push = |action: Handle, slot: i32, binding: Binding| {
        let old = action.old();
        if !bindings.contains_key(&old) {
            order.push(old);
        }
        bindings.entry(old).or_default().push((binding, slot));
    };
    for (index, node) in ctx.nodes.iter().enumerate() {
        if let Some(handle) = node.handle
            && let Some((action, slot)) = engine.bound_action(handle).map_err(dom)?
        {
            push(action, slot, Binding::Node(index));
        }
    }
    for (index, skin) in ctx.skins.iter().enumerate() {
        if let Some((action, slot)) = engine.bound_action(skin.handle).map_err(dom)? {
            push(action, slot, Binding::Skin(index));
        }
    }
    for (index, morph) in ctx.morphs.iter().enumerate() {
        if let Some(key) = morph.key_handle
            && let Some((action, slot)) = engine.bound_action(key).map_err(dom)?
        {
            push(action, slot, Binding::Morph(index));
        }
    }
    drop(push);
    for old in order {
        let Some(entry) = actions.iter().find(|entry| entry.old == old) else {
            continue;
        };
        let mut anim = RawAnim::new(entry.parsed.name.clone());
        let origin = explicit_range
            .map(|range| range.0.min(0.0))
            .unwrap_or(entry.parsed.min_frame.min(0.0));
        let timing = Timing::Action {
            range: explicit_range,
            origin,
            fps,
        };
        for (binding, slot_handle) in bindings.remove(&old).unwrap_or_default() {
            let Some(slot) = slot_for_handle(&entry.parsed, slot_handle) else {
                continue;
            };
            match binding {
                Binding::Node(index) => {
                    if slot.object.any_keyed() {
                        emit_object(engine, ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
                Binding::Skin(index) => {
                    if !slot.bones.is_empty() {
                        emit_bones(ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
                Binding::Morph(index) => {
                    if !slot.morphs.is_empty() {
                        emit_morph(ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
            }
        }
        if !anim.channels.is_empty() {
            animations.push(anim.into_json());
        }
    }
    Ok(())
}

struct NlaEntry {
    binding: Binding,
    action_index: usize,
    strip: NlaStrip,
}

fn emit_nla(
    engine: &NativeEngine,
    ctx: &Ctx,
    actions: &[ActionEntry],
    builder: &mut Builder,
    animations: &mut Vec<JsonValue>,
    fps: f64,
) -> Result<(), CommandError> {
    let by_old: HashMap<u64, usize> = actions
        .iter()
        .enumerate()
        .map(|(index, entry)| (entry.old, index))
        .collect();
    let mut groups: Vec<(String, Vec<NlaEntry>)> = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    let collect = |owner: Handle,
                   binding: Binding,
                   result: &mut Vec<(String, Vec<NlaEntry>)>,
                   names: &mut HashMap<String, usize>|
     -> Result<(), CommandError> {
        let value = engine.value(owner).map_err(dom)?;
        let Some(adt_value) = value.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
            return Ok(());
        };
        let Some(adt) = ba_data_abi::blend::rig::anim_data(value) else {
            return Ok(());
        };
        let track_values: Vec<Value> = if adt_value.field("track_array").is_some() {
            adt_value
                .pointers("track_array")
                .filter_map(|pointer| engine.document().get(pointer))
                .filter(|track| track.ty() == "NlaTrack")
                .collect()
        } else {
            adt_value
                .list("nla_tracks")
                .filter(|track| track.ty() == "NlaTrack")
                .collect()
        };
        for (track_index, track) in adt.tracks.iter().enumerate() {
            if track.flags & (1 << 2) != 0 {
                continue;
            }
            let track_name = track_values
                .get(track_index)
                .and_then(|value| value.field("name").map(|_| value.string("name").to_owned()))
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| format!("NlaTrack_{track_index}"));
            for strip in &track.strips {
                if strip.action == 0 || strip.flags & (1 << 12) != 0 {
                    continue;
                }
                let Some(&action_index) = by_old.get(&strip.action) else {
                    continue;
                };
                let group = match names.get(&track_name).copied() {
                    Some(group) => group,
                    None => {
                        let group = result.len();
                        result.push((track_name.clone(), Vec::new()));
                        names.insert(track_name.clone(), group);
                        group
                    }
                };
                result[group].1.push(NlaEntry {
                    binding,
                    action_index,
                    strip: strip.clone(),
                });
            }
        }
        Ok(())
    };
    for (index, node) in ctx.nodes.iter().enumerate() {
        if let Some(handle) = node.handle {
            collect(handle, Binding::Node(index), &mut groups, &mut names)?;
        }
    }
    for (index, skin) in ctx.skins.iter().enumerate() {
        collect(skin.handle, Binding::Skin(index), &mut groups, &mut names)?;
    }
    for (index, morph) in ctx.morphs.iter().enumerate() {
        if let Some(key) = morph.key_handle {
            collect(key, Binding::Morph(index), &mut groups, &mut names)?;
        }
    }
    for (name, entries) in groups {
        let mut anim = RawAnim::new(name);
        let origin = entries
            .iter()
            .map(|entry| entry.strip.start)
            .fold(0.0_f32, f32::min)
            .min(0.0);
        for entry in entries {
            let action = &actions[entry.action_index];
            let map = NlaMap::from_strip(&entry.strip);
            let timing = Timing::Nla { map, origin, fps };
            let Some(slot) = slot_for_handle(&action.parsed, entry.strip.slot_handle) else {
                continue;
            };
            match entry.binding {
                Binding::Node(index) => {
                    if slot.object.any_keyed() {
                        emit_object(engine, ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
                Binding::Skin(index) => {
                    if !slot.bones.is_empty() {
                        emit_bones(ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
                Binding::Morph(index) => {
                    if !slot.morphs.is_empty() {
                        emit_morph(ctx, builder, &mut anim, index, slot, &timing)?;
                    }
                }
            }
        }
        if !anim.channels.is_empty() {
            animations.push(anim.into_json());
        }
    }
    Ok(())
}

// ---- Channel generation -----------------------------------------------------

fn decompose(m: DMat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let rotation = if rotation.is_finite() && rotation.length_squared() > 0.0 {
        rotation.normalize()
    } else {
        DQuat::IDENTITY
    };
    let translation = if translation.is_finite() {
        translation
    } else {
        DVec3::ZERO
    };
    let scale = if scale.is_finite() { scale } else { DVec3::ONE };
    (
        translation.to_array(),
        rotation.to_array(),
        scale.to_array(),
    )
}

fn checked_decompose(m: DMat4) -> Option<([f64; 3], [f64; 4], [f64; 3])> {
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    let rebuilt = DMat4::from_scale_rotation_translation(scale, rotation, translation);
    let size = m
        .to_cols_array()
        .iter()
        .fold(1.0_f64, |acc, value| acc.max(value.abs()));
    let close = rebuilt
        .to_cols_array()
        .iter()
        .zip(m.to_cols_array())
        .all(|(a, b)| (a - b).abs() <= 1e-5 * size);
    (close && rotation.is_finite() && scale.is_finite() && translation.is_finite()).then_some((
        translation.to_array(),
        rotation.to_array(),
        scale.to_array(),
    ))
}

fn quat_wxyz(value: [f32; 4]) -> DQuat {
    let q = DQuat::from_xyzw(
        f64::from(value[1]),
        f64::from(value[2]),
        f64::from(value[3]),
        f64::from(value[0]),
    );
    if q.is_finite() && q.length_squared() > 0.0 {
        q.normalize()
    } else {
        DQuat::IDENTITY
    }
}

fn axis_angle(axis: [f32; 3], angle: f32) -> DQuat {
    let axis = DVec3::from_array(axis.map(f64::from));
    if axis.length_squared() > 1e-20 && angle.is_finite() {
        DQuat::from_axis_angle(axis.normalize(), f64::from(angle))
    } else {
        DQuat::IDENTITY
    }
}

fn euler_quat(euler: [f32; 3], mode: i32) -> DQuat {
    let x = DQuat::from_rotation_x(f64::from(euler[0]));
    let y = DQuat::from_rotation_y(f64::from(euler[1]));
    let z = DQuat::from_rotation_z(f64::from(euler[2]));
    match mode {
        2 => y * z * x,
        3 => z * x * y,
        4 => x * z * y,
        5 => y * x * z,
        6 => x * y * z,
        _ => z * y * x,
    }
}

fn value_vec<const N: usize>(value: &Value, field: &str, fallback: [f32; N]) -> [f32; N] {
    if value.field(field).is_some() {
        value.floats::<N>(field)
    } else {
        fallback
    }
}

fn object_local(
    engine: &NativeEngine,
    handle: Handle,
    channels: &TrsChannels,
    frame: f32,
) -> Result<DMat4, CommandError> {
    let value = engine.value(handle).map_err(dom)?;
    let mut loc = value_vec::<3>(&value, "loc", [0.0; 3]);
    let mut scale = if value.field("scale").is_some() {
        value.floats::<3>("scale")
    } else {
        value_vec::<3>(&value, "size", [1.0; 3])
    };
    let mode = if value.field("rotmode").is_some() {
        value.int("rotmode") as i32
    } else {
        1
    };
    let base_rot = if mode == 0 {
        quat_wxyz(value_vec::<4>(&value, "quat", [1.0, 0.0, 0.0, 0.0]))
    } else if mode < 0 {
        axis_angle(
            value_vec::<3>(&value, "rotAxis", [0.0, 1.0, 0.0]),
            value.float("rotAngle"),
        )
    } else {
        euler_quat(value_vec::<3>(&value, "rot", [0.0; 3]), mode)
    };
    if channels.location.keyed() {
        for (index, slot) in loc.iter_mut().enumerate() {
            *slot = channels.location.eval(index, frame, *slot);
        }
    }
    if channels.scale.keyed() {
        for (index, slot) in scale.iter_mut().enumerate() {
            *slot = channels.scale.eval(index, frame, *slot);
        }
    }
    let euler_keyed = channels.rotation_euler.keyed();
    let quat_keyed = channels.rotation_quaternion.keyed();
    let rotation = if euler_keyed {
        let base = value_vec::<3>(&value, "rot", [0.0; 3]);
        euler_quat(
            [
                channels.rotation_euler.eval(0, frame, base[0]),
                channels.rotation_euler.eval(1, frame, base[1]),
                channels.rotation_euler.eval(2, frame, base[2]),
            ],
            mode,
        )
    } else if quat_keyed {
        let base = value_vec::<4>(&value, "quat", [1.0, 0.0, 0.0, 0.0]);
        let w = channels.rotation_quaternion.eval(0, frame, base[0]);
        let x = channels.rotation_quaternion.eval(1, frame, base[1]);
        let y = channels.rotation_quaternion.eval(2, frame, base[2]);
        let z = channels.rotation_quaternion.eval(3, frame, base[3]);
        quat_wxyz([w, x, y, z])
    } else {
        base_rot
    };
    let dloc = value_vec::<3>(&value, "dloc", [0.0; 3]);
    let dscale = value_vec::<3>(&value, "dscale", [1.0; 3]);
    for index in 0..3 {
        loc[index] += dloc[index];
        scale[index] *= dscale[index];
    }
    let delta_rot = if mode == 0 && value.field("dquat").is_some() {
        quat_wxyz(value.floats::<4>("dquat"))
    } else if mode < 0 && value.field("drotAxis").is_some() && value.field("drotAngle").is_some() {
        axis_angle(value.floats::<3>("drotAxis"), value.float("drotAngle"))
    } else if value.field("drot").is_some() {
        euler_quat(value.floats::<3>("drot"), mode)
    } else {
        DQuat::IDENTITY
    };
    let rotation = (delta_rot * rotation).normalize();
    let rotation = if rotation.is_finite() {
        rotation
    } else {
        DQuat::IDENTITY
    };
    Ok(DMat4::from_scale_rotation_translation(
        DVec3::from_array(scale.map(f64::from)),
        rotation,
        DVec3::from_array(loc.map(f64::from)),
    ))
}

fn object_world(
    engine: &NativeEngine,
    ctx: &Ctx,
    handle: Handle,
    channels: &TrsChannels,
    frame: f32,
    visited: &mut Vec<u64>,
) -> Result<DMat4, CommandError> {
    if visited.contains(&handle.old()) {
        return Err(failed(
            "glTF animation export failed: object parent cycle in scene",
        ));
    }
    let local = object_local(engine, handle, channels, frame)?;
    let parent = engine.ptr(handle, "parent").map_err(dom)?;
    let Some(parent) = parent else {
        return Ok(local);
    };
    visited.push(handle.old());
    let parent_name = engine.value(parent).map_err(dom)?.id_name().to_owned();
    let parent_world = if let Some(&world) = ctx.world.get(&parent_name) {
        world
    } else {
        let empty = TrsChannels::default();
        object_world(engine, ctx, parent, &empty, frame, visited)?
    };
    visited.pop();
    let inverse = if let Some(value) = engine.value(handle).map_err(dom)?.field("parentinv") {
        let values = value.floats::<16>("");
        if values.iter().all(|v| *v == 0.0) {
            DMat4::IDENTITY
        } else {
            DMat4::from_cols_array(&values.map(f64::from))
        }
    } else {
        DMat4::IDENTITY
    };
    Ok(parent_world * inverse * local)
}

type TrsTuple = ([f64; 3], [f64; 4], [f64; 3]);

fn node_trs_at(
    engine: &NativeEngine,
    ctx: &Ctx,
    node: &NodeTarget,
    channels: &TrsChannels,
    frame: f32,
) -> Result<Option<TrsTuple>, CommandError> {
    let Some(handle) = node.handle else {
        return Ok(None);
    };
    let mut visited = Vec::new();
    let world = object_world(engine, ctx, handle, channels, frame, &mut visited)?;
    let transform = if node.mesh {
        let rest = ctx.to_gltf * node.rest_world;
        ctx.to_gltf * world * rest.inverse()
    } else {
        ctx.to_gltf * world
    };
    Ok(checked_decompose(transform))
}

fn normalize_quat4(q: [f64; 4], previous: &mut Option<[f64; 4]>) -> [f64; 4] {
    let mut q = q;
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 0.0 && len.is_finite() {
        for value in &mut q {
            *value /= len;
        }
    } else {
        q = [0.0, 0.0, 0.0, 1.0];
    }
    if let Some(prev) = previous {
        let dot = prev[0] * q[0] + prev[1] * q[1] + prev[2] * q[2] + prev[3] * q[3];
        if dot < 0.0 {
            for value in &mut q {
                *value = -*value;
            }
        }
    }
    *previous = Some(q);
    q
}

fn emit_object(
    engine: &NativeEngine,
    ctx: &Ctx,
    builder: &mut Builder,
    anim: &mut RawAnim,
    node_index: usize,
    slot: &ParsedSlot,
    timing: &Timing,
) -> Result<(), CommandError> {
    let node = &ctx.nodes[node_index];
    if node.handle.is_none() {
        return Ok(());
    }
    let channels = &slot.object;
    if timing.is_scene() {
        let frames = timing.scene_frames();
        if frames.is_empty() {
            return Ok(());
        }
        let times = timing.seconds(&frames);
        let mut series = Vec::with_capacity(frames.len());
        for &frame in &frames {
            match node_trs_at(engine, ctx, node, channels, frame)? {
                Some(value) => series.push(value),
                None => {
                    builder.warnings.push(format!(
                        "'{}': its motion shears and is exported at the current frame only",
                        node.name
                    ));
                    return Ok(());
                }
            }
        }
        let rest_rotation = DQuat::from_array(node.rest_trs.1);
        let mut rotations = Vec::with_capacity(series.len() * 4);
        let mut translations = Vec::with_capacity(series.len() * 3);
        let mut scales = Vec::with_capacity(series.len() * 3);
        let mut prev = None;
        for (translation, rotation, scale) in &series {
            let rotation = normalize_quat4(*rotation, &mut prev);
            translations.extend((*translation).map(|value| value as f32));
            rotations.extend(rotation.map(|value| value as f32));
            scales.extend((*scale).map(|value| value as f32));
        }
        let moved_t = series.iter().any(|(t, _, _)| {
            t.iter()
                .zip(node.rest_trs.0)
                .any(|(a, b)| (a - b).abs() > 1e-6)
        });
        let rotated = series.iter().any(|(_, rotation, _)| {
            let q = DQuat::from_array(*rotation);
            q.dot(rest_rotation).abs() < 1.0 - 1e-9
        });
        let moved_s = series.iter().any(|(_, _, s)| {
            s.iter()
                .zip(node.rest_trs.2)
                .any(|(a, b)| (a - b).abs() > 1e-6)
        });
        if moved_t {
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "translation",
                &times,
                &translations,
                "VEC3",
                3,
                "LINEAR",
            )?;
        }
        if rotated {
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "rotation",
                &times,
                &rotations,
                "VEC4",
                4,
                "LINEAR",
            )?;
        }
        if moved_s {
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "scale",
                &times,
                &scales,
                "VEC3",
                3,
                "LINEAR",
            )?;
        }
        return Ok(());
    }

    let location_keyed = channels.location.keyed();
    let scale_keyed = channels.scale.keyed();
    let euler_keyed = channels.rotation_euler.keyed();
    let quat_keyed = channels.rotation_quaternion.keyed();
    let rotation_keyed = euler_keyed || quat_keyed;
    if !location_keyed && !scale_keyed && !rotation_keyed {
        return Ok(());
    }
    if location_keyed {
        let curves = channels.location.curves();
        let (frames, interp) = timing.channel_frames(&curves, false);
        let mut samples = Vec::with_capacity(frames.len());
        for &frame in &frames {
            let Some(value) = node_trs_at(engine, ctx, node, channels, frame)? else {
                samples.clear();
                break;
            };
            samples.push(value);
        }
        if !frames.is_empty() && samples.len() == frames.len() {
            let times = timing.seconds(&frames);
            let mut values = Vec::with_capacity(frames.len() * 3);
            for (translation, _, _) in &samples {
                values.extend((*translation).map(|value| value as f32));
            }
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "translation",
                &times,
                &values,
                "VEC3",
                3,
                if interp == KeyInterp::Step {
                    "STEP"
                } else {
                    "LINEAR"
                },
            )?;
        }
    }
    if rotation_keyed {
        let (curves, force_bake) = if euler_keyed {
            (channels.rotation_euler.curves(), true)
        } else {
            (channels.rotation_quaternion.curves(), false)
        };
        let (frames, interp) = timing.channel_frames(&curves, force_bake);
        let mut samples = Vec::with_capacity(frames.len());
        for &frame in &frames {
            let Some(value) = node_trs_at(engine, ctx, node, channels, frame)? else {
                samples.clear();
                break;
            };
            samples.push(value);
        }
        if !frames.is_empty() && samples.len() == frames.len() {
            let times = timing.seconds(&frames);
            let mut values = Vec::with_capacity(frames.len() * 4);
            let mut previous = None;
            for (_, rotation, _) in &samples {
                let rotation = normalize_quat4(*rotation, &mut previous);
                values.extend(rotation.map(|value| value as f32));
            }
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "rotation",
                &times,
                &values,
                "VEC4",
                4,
                if interp == KeyInterp::Step {
                    "STEP"
                } else {
                    "LINEAR"
                },
            )?;
        }
    }
    if scale_keyed {
        let curves = channels.scale.curves();
        let (frames, interp) = timing.channel_frames(&curves, false);
        let mut samples = Vec::with_capacity(frames.len());
        for &frame in &frames {
            let Some(value) = node_trs_at(engine, ctx, node, channels, frame)? else {
                samples.clear();
                break;
            };
            samples.push(value);
        }
        if !frames.is_empty() && samples.len() == frames.len() {
            let times = timing.seconds(&frames);
            let mut values = Vec::with_capacity(frames.len() * 3);
            for (_, _, scale) in &samples {
                values.extend((*scale).map(|value| value as f32));
            }
            add_channel(
                builder,
                anim,
                node.gltf_node,
                "scale",
                &times,
                &values,
                "VEC3",
                3,
                if interp == KeyInterp::Step {
                    "STEP"
                } else {
                    "LINEAR"
                },
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum BoneProp {
    Translation,
    Rotation,
    Scale,
}

fn bone_trs_at(
    channels: &TrsChannels,
    rest_local: DMat4,
    frame: f32,
) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let location = [
        channels.location.eval(0, frame, 0.0),
        channels.location.eval(1, frame, 0.0),
        channels.location.eval(2, frame, 0.0),
    ];
    let rotation = if channels.rotation_euler.keyed() {
        euler_quat(
            [
                channels.rotation_euler.eval(0, frame, 0.0),
                channels.rotation_euler.eval(1, frame, 0.0),
                channels.rotation_euler.eval(2, frame, 0.0),
            ],
            1,
        )
    } else {
        let w = channels.rotation_quaternion.eval(0, frame, 1.0);
        let x = channels.rotation_quaternion.eval(1, frame, 0.0);
        let y = channels.rotation_quaternion.eval(2, frame, 0.0);
        let z = channels.rotation_quaternion.eval(3, frame, 0.0);
        let q = DQuat::from_xyzw(f64::from(x), f64::from(y), f64::from(z), f64::from(w));
        if q.is_finite() && q.length_squared() > 0.0 {
            q.normalize()
        } else {
            DQuat::IDENTITY
        }
    };
    let scale = [
        channels.scale.eval(0, frame, 1.0),
        channels.scale.eval(1, frame, 1.0),
        channels.scale.eval(2, frame, 1.0),
    ];
    let basis = DMat4::from_scale_rotation_translation(
        DVec3::from_array(scale.map(f64::from)),
        rotation,
        DVec3::from_array(location.map(f64::from)),
    );
    decompose(rest_local * basis)
}

fn emit_bones(
    ctx: &Ctx,
    builder: &mut Builder,
    anim: &mut RawAnim,
    skin_index: usize,
    slot: &ParsedSlot,
    timing: &Timing,
) -> Result<(), CommandError> {
    let skin = &ctx.skins[skin_index];
    for (bone_name, channels) in &slot.bones {
        let Some(bone) = skin.bones.get(bone_name) else {
            continue;
        };
        let location_keyed = channels.location.keyed();
        let scale_keyed = channels.scale.keyed();
        let euler_keyed = channels.rotation_euler.keyed();
        let quat_keyed = channels.rotation_quaternion.keyed();
        if !location_keyed && !scale_keyed && !euler_keyed && !quat_keyed {
            continue;
        }
        let emit = |prop: BoneProp,
                    curves: &[&FCurve],
                    force_bake: bool,
                    builder: &mut Builder,
                    anim: &mut RawAnim|
         -> Result<(), CommandError> {
            let (frames, interp) = timing.channel_frames(curves, force_bake);
            if frames.is_empty() {
                return Ok(());
            }
            let times = timing.seconds(&frames);
            let mut values = Vec::new();
            let mut previous = None;
            let mut first: Option<[f64; 4]> = None;
            let mut changed = false;
            for &frame in &frames {
                let (translation, rotation, scale) = bone_trs_at(channels, bone.rest_local, frame);
                match prop {
                    BoneProp::Translation => {
                        let sample = [translation[0], translation[1], translation[2], 0.0];
                        if let Some(prev) = first {
                            changed |= (sample[0] - prev[0]).abs() > 1e-5
                                || (sample[1] - prev[1]).abs() > 1e-5
                                || (sample[2] - prev[2]).abs() > 1e-5;
                        } else {
                            first = Some(sample);
                        }
                        values.extend(translation.map(|value| value as f32));
                    }
                    BoneProp::Rotation => {
                        let rotation = normalize_quat4(rotation, &mut previous);
                        if let Some(prev) = first {
                            let dot = rotation[0] * prev[0]
                                + rotation[1] * prev[1]
                                + rotation[2] * prev[2]
                                + rotation[3] * prev[3];
                            changed |= dot.abs() < 1.0 - 1e-7;
                        } else {
                            first = Some(rotation);
                        }
                        values.extend(rotation.map(|value| value as f32));
                    }
                    BoneProp::Scale => {
                        let sample = [scale[0], scale[1], scale[2], 0.0];
                        if let Some(prev) = first {
                            changed |= (sample[0] - prev[0]).abs() > 1e-5
                                || (sample[1] - prev[1]).abs() > 1e-5
                                || (sample[2] - prev[2]).abs() > 1e-5;
                        } else {
                            first = Some(sample);
                        }
                        values.extend(scale.map(|value| value as f32));
                    }
                }
            }
            if timing.is_scene() && !changed {
                return Ok(());
            }
            let (path, kind, width) = match prop {
                BoneProp::Translation => ("translation", "VEC3", 3),
                BoneProp::Rotation => ("rotation", "VEC4", 4),
                BoneProp::Scale => ("scale", "VEC3", 3),
            };
            let interpolation = if interp == KeyInterp::Step && !timing.is_scene() {
                "STEP"
            } else {
                "LINEAR"
            };
            add_channel(
                builder,
                anim,
                bone.node,
                path,
                &times,
                &values,
                kind,
                width,
                interpolation,
            )
        };
        if location_keyed {
            let curves = channels.location.curves();
            emit(BoneProp::Translation, &curves, false, builder, anim)?;
        }
        if euler_keyed {
            let curves = channels.rotation_euler.curves();
            emit(BoneProp::Rotation, &curves, true, builder, anim)?;
        } else if quat_keyed {
            let curves = channels.rotation_quaternion.curves();
            emit(BoneProp::Rotation, &curves, false, builder, anim)?;
        }
        if scale_keyed {
            let curves = channels.scale.curves();
            emit(BoneProp::Scale, &curves, false, builder, anim)?;
        }
    }
    Ok(())
}

fn emit_morph(
    ctx: &Ctx,
    builder: &mut Builder,
    anim: &mut RawAnim,
    morph_index: usize,
    slot: &ParsedSlot,
    timing: &Timing,
) -> Result<(), CommandError> {
    let morph = &ctx.morphs[morph_index];
    let mut matched: Vec<(usize, &FCurve)> = Vec::new();
    for (index, name) in morph.target_names.iter().enumerate() {
        if let Some(curve) = slot.morphs.get(name)
            && !curve.keyframes.is_empty()
        {
            matched.push((index, curve));
        }
    }
    if matched.is_empty() {
        return Ok(());
    }
    let curves: Vec<&FCurve> = matched.iter().map(|(_, curve)| *curve).collect();
    let (frames, interp) = timing.channel_frames(&curves, false);
    if frames.is_empty() {
        return Ok(());
    }
    let times = timing.seconds(&frames);
    let count = morph.target_names.len();
    let mut flat = Vec::with_capacity(frames.len() * count);
    let mut per_frame = Vec::with_capacity(frames.len());
    for &frame in &frames {
        let mut weights = morph.base.clone();
        for (index, curve) in &matched {
            weights[*index] = eval_fcurve(curve, frame);
        }
        flat.extend_from_slice(&weights);
        per_frame.push(weights);
    }
    if timing.is_scene() {
        let first = &per_frame[0];
        let changed = per_frame
            .iter()
            .skip(1)
            .any(|weights| weights.iter().zip(first).any(|(a, b)| (a - b).abs() > 1e-5));
        if !changed {
            return Ok(());
        }
    }
    let interpolation = if interp == KeyInterp::Step && !timing.is_scene() {
        "STEP"
    } else {
        "LINEAR"
    };
    add_channel(
        builder,
        anim,
        morph.gltf_node,
        "weights",
        &times,
        &flat,
        "SCALAR",
        1,
        interpolation,
    )
}

/// Evaluate shape key weights at frame frame (reading evaluated KeyBlock curval and
/// Key datablock FCurves if present).
pub fn sample_morph_weights_at(
    engine: &NativeEngine,
    mesh_data: Handle,
    target_names: &[String],
    frame: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; target_names.len()];
    let Ok(data_rec) = engine.value(mesh_data) else {
        return out;
    };
    let Some(key_rec) = data_rec.follow("key") else {
        return out;
    };
    let mut by_name: HashMap<String, f32> = HashMap::new();
    for block in key_rec.list("block") {
        by_name.insert(block.string("name").to_owned(), block.float("curval"));
    }
    for (index, name) in target_names.iter().enumerate() {
        if let Some(&value) = by_name.get(name) {
            out[index] = value;
        }
    }
    let key_old = data_rec.ptr("key");
    if key_old != 0
        && let Ok(Some(key_h)) = engine.ptr(mesh_data, "key")
        && let Ok(Some((action, _))) = engine.bound_action(key_h)
        && let Ok(act_rec) = engine.value(action)
        && let Some(parsed) = ba_data_abi::blend::rig::action(act_rec)
    {
        for fcu in parsed
            .layers
            .iter()
            .flat_map(|layer| layer.strips.iter())
            .flat_map(|strip| strip.channelbags.iter())
            .flat_map(|bag| bag.fcurves.iter())
            .chain(parsed.fcurves.iter())
        {
            let Some(rest) = fcu.rna_path.strip_prefix("key_blocks[\"") else {
                continue;
            };
            let Some(tname) = rest.strip_suffix("\"].value") else {
                continue;
            };
            let Some(ti) = target_names.iter().position(|name| name == tname) else {
                continue;
            };
            out[ti] = eval_fcurve(fcu, frame as f32);
        }
    }
    out
}
