//! Shared animation action discovery, state restoration, and fcurve inspection.

use std::collections::HashSet;

use super::{Result, rna::R};

/// The data block an action drives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Object,
    Shape,
}

impl Target {
    pub fn key(self) -> u8 {
        match self {
            Self::Object => 0,
            Self::Shape => 1,
        }
    }
}

/// One action, its slot and the animation data it is sampled through.
pub struct Plan {
    pub data: R,
    pub action: R,
    pub slot: Option<R>,
    pub target: Target,
    pub name: String,
}

/// Saved animation state per animation data block; restored on drop.
pub struct Saved {
    data: R,
    action: Option<R>,
    slot: Option<R>,
    use_nla: Option<bool>,
    tweak: Option<bool>,
}

impl Saved {
    pub fn capture(data: R) -> Self {
        Self {
            data,
            action: data.opt("action").ok().flatten(),
            slot: data.opt("action_slot").ok().flatten(),
            use_nla: data.boolean("use_nla").ok(),
            tweak: data.boolean("use_tweak_mode").ok(),
        }
    }

    fn restore(&self) {
        let _ = self.data.set_ptr("action_slot", None);
        let _ = self.data.set_ptr("action", self.action);
        if self.action.is_some() {
            let _ = self.data.set_ptr("action_slot", self.slot);
        }
        if let Some(use_nla) = self.use_nla {
            let _ = self.data.set_bool("use_nla", use_nla);
        }
        if let Some(tweak) = self.tweak {
            let _ = self.data.set_bool("use_tweak_mode", tweak);
        }
    }
}

/// Restores every action and NLA setting when sampling ends, including on error.
pub struct Restore(pub Vec<Saved>);

impl Drop for Restore {
    fn drop(&mut self) {
        for saved in self.0.iter().rev() {
            saved.restore();
        }
    }
}

/// Inclusive frame range to sample.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub start: i64,
    pub end: i64,
}

/// Minimal view of an exported object needed for shared action discovery.
pub struct AnimTarget {
    pub ob: R,
    pub is_armature: bool,
    pub has_morphs: bool,
}

pub type CollectedPlans = (Vec<(usize, Plan)>, Vec<Saved>);

/// Collects the actions of every exported object, remembering state to restore.
pub fn collect_plans(warnings: &mut Vec<String>, objects: &[AnimTarget]) -> Result<CollectedPlans> {
    let armatures: Vec<usize> = objects
        .iter()
        .enumerate()
        .filter(|(_, o)| o.is_armature)
        .map(|(i, _)| i)
        .collect();
    let single_armature = if armatures.len() == 1 {
        Some(armatures[0])
    } else {
        None
    };

    let mut plans = Vec::new();
    let mut saved = Vec::new();

    for (index, object) in objects.iter().enumerate() {
        let mut seen = HashSet::new();
        let mut actions = HashSet::new();

        if let Some(data) = object.ob.opt("animation_data")? {
            saved.push(Saved::capture(data));
            add_active(
                &mut plans,
                index,
                data,
                Target::Object,
                &mut seen,
                &mut actions,
            )?;
            add_tracks(
                warnings,
                &mut plans,
                index,
                data,
                Target::Object,
                &mut seen,
                &mut actions,
            )?;
            if single_armature == Some(index) {
                add_armature_actions(&mut plans, index, data, &mut seen, &mut actions)?;
            }
        }

        if object.has_morphs
            && let Some(data) = shape_animation(object.ob)?
        {
            saved.push(Saved::capture(data));
            add_active(
                &mut plans,
                index,
                data,
                Target::Shape,
                &mut seen,
                &mut actions,
            )?;
            add_tracks(
                warnings,
                &mut plans,
                index,
                data,
                Target::Shape,
                &mut seen,
                &mut actions,
            )?;
        }
    }
    Ok((plans, saved))
}

fn shape_animation(ob: R) -> Result<Option<R>> {
    let Some(shape_keys) = ob.ptr("data")?.opt("shape_keys")? else {
        return Ok(None);
    };
    shape_keys.opt("animation_data")
}

fn add_active(
    plans: &mut Vec<(usize, Plan)>,
    index: usize,
    data: R,
    default: Target,
    seen: &mut HashSet<(u64, u8, String)>,
    actions: &mut HashSet<u64>,
) -> Result<()> {
    let Some(action) = data.opt("action")? else {
        return Ok(());
    };
    let slot = data.opt("action_slot").ok().flatten();
    let Some(target) = target_kind(slot, default) else {
        return Ok(());
    };
    let name = action.string("name")?;
    let bits = action.0.to_bits();
    if seen.insert((bits, target.key(), identifier(slot))) {
        actions.insert(bits);
        plans.push((
            index,
            Plan {
                data,
                action,
                slot,
                target,
                name,
            },
        ));
    }
    Ok(())
}

fn add_tracks(
    warnings: &mut Vec<String>,
    plans: &mut Vec<(usize, Plan)>,
    index: usize,
    data: R,
    default: Target,
    seen: &mut HashSet<(u64, u8, String)>,
    actions: &mut HashSet<u64>,
) -> Result<()> {
    let Some(tracks) = data.opt("nla_tracks")? else {
        return Ok(());
    };
    for track in tracks.items()? {
        let mut strips = Vec::new();
        for strip in children(track, "strips") {
            if strip.boolean("mute").unwrap_or(false) {
                continue;
            }
            if let Some(action) = strip.opt("action")? {
                strips.push((strip, action));
            }
        }
        if strips.len() > 1 {
            let name = track.string("name").unwrap_or_default();
            warnings.push(format!(
                "NLA track '{name}' has {} strips; only single-strip tracks are exported in action mode",
                strips.len()
            ));
            continue;
        }
        for (strip, action) in strips {
            let slot = strip.opt("action_slot").ok().flatten();
            let Some(target) = target_kind(slot, default) else {
                continue;
            };
            let name = action.string("name")?;
            let bits = action.0.to_bits();
            if seen.insert((bits, target.key(), identifier(slot))) {
                actions.insert(bits);
                plans.push((
                    index,
                    Plan {
                        data,
                        action,
                        slot,
                        target,
                        name,
                    },
                ));
            }
        }
    }
    Ok(())
}

fn add_armature_actions(
    plans: &mut Vec<(usize, Plan)>,
    index: usize,
    data: R,
    seen: &mut HashSet<(u64, u8, String)>,
    actions: &mut HashSet<u64>,
) -> Result<()> {
    let library = R::data()?.ptr("actions")?;
    for action in library.items()? {
        let bits = action.0.to_bits();
        if actions.contains(&bits) {
            continue;
        }
        for slot in children(action, "slots") {
            if slot.string("target_id_type").ok().as_deref() != Some("OBJECT") {
                continue;
            }
            let Some(paths) = fcurves(action, Some(slot)) else {
                continue;
            };
            if !paths.iter().any(|path| path.starts_with("pose.bones")) {
                continue;
            }
            let name = action.string("name")?;
            if seen.insert((bits, Target::Object.key(), identifier(Some(slot)))) {
                actions.insert(bits);
                plans.push((
                    index,
                    Plan {
                        data,
                        action,
                        slot: Some(slot),
                        target: Target::Object,
                        name,
                    },
                ));
            }
            break;
        }
    }
    Ok(())
}

fn target_kind(slot: Option<R>, default: Target) -> Option<Target> {
    match slot.and_then(|slot| slot.string("target_id_type").ok()) {
        Some(kind) if kind == "OBJECT" => Some(Target::Object),
        Some(kind) if kind == "KEY" => Some(Target::Shape),
        Some(_) => None,
        None => Some(default),
    }
}

fn identifier(slot: Option<R>) -> String {
    slot.and_then(|slot| slot.string("identifier").ok())
        .unwrap_or_default()
}

pub fn activate(plan: &Plan) -> Result<()> {
    if plan.data.boolean("use_tweak_mode").is_ok() {
        let _ = plan.data.set_bool("use_tweak_mode", false);
    }
    if plan.data.boolean("use_nla").is_ok() {
        let _ = plan.data.set_bool("use_nla", false);
    }
    let _ = plan.data.set_ptr("action_slot", None);
    plan.data.set_ptr("action", Some(plan.action))?;
    if let Some(slot) = plan.slot {
        let _ = plan.data.set_ptr("action_slot", Some(slot));
    }
    Ok(())
}

pub fn action_range(action: R, limit: Option<(i64, i64)>) -> Result<Option<Range>> {
    let bounds = action.array("frame_range")?;
    if bounds.len() < 2 {
        return Ok(None);
    }
    let mut start = bounds[0].trunc() as i64;
    let mut end = bounds[1].trunc() as i64;
    if let Some((first, last)) = limit {
        start = start.max(first);
        end = end.min(last);
    }
    Ok((start <= end).then_some(Range { start, end }))
}

#[derive(Clone, Copy)]
pub struct Flags {
    pub translation: bool,
    pub rotation: bool,
    pub scale: bool,
}

impl Default for Flags {
    fn default() -> Self {
        Self {
            translation: true,
            rotation: true,
            scale: true,
        }
    }
}

pub fn object_flags(action: R, slot: Option<R>) -> Flags {
    let Some(paths) = fcurves(action, slot) else {
        return Flags::default();
    };
    let animated = |names: &[&str]| paths.iter().any(|path| names.contains(&path.as_str()));
    Flags {
        translation: animated(&["location", "delta_location"]),
        rotation: animated(&[
            "rotation_quaternion",
            "rotation_euler",
            "rotation_axis_angle",
            "delta_rotation_quaternion",
            "delta_rotation_euler",
        ]),
        scale: animated(&["scale", "delta_scale"]),
    }
}

/// Returns all F-curve handles for `action` (filtered by `slot` when given).
pub fn action_fcurves(action: R, slot: Option<R>) -> Option<Vec<R>> {
    let layers = action.ptr("layers").ok()?;
    let mut out = Vec::new();
    let mut found = false;
    for layer in layers.items().ok()? {
        let strips = layer.ptr("strips").ok()?.items().ok()?;
        for strip in strips {
            for bag in children(strip, "channelbags") {
                if let Some(slot) = slot {
                    match (bag.int("slot_handle"), slot.int("handle")) {
                        (Ok(bag_slot), Ok(handle)) if bag_slot != handle => continue,
                        _ => {}
                    }
                }
                let Ok(curves) = bag.ptr("fcurves") else {
                    continue;
                };
                found = true;
                out.extend(curves.items().ok()?);
            }
        }
    }
    if found {
        return Some(out);
    }
    let curves = action.ptr("fcurves").ok()?;
    out.extend(curves.items().ok()?);
    Some(out)
}

pub fn fcurves(action: R, slot: Option<R>) -> Option<Vec<String>> {
    let curves = action_fcurves(action, slot)?;
    let mut paths = Vec::with_capacity(curves.len());
    for curve in curves {
        paths.push(curve.string("data_path").ok()?);
    }
    Some(paths)
}

pub fn children(parent: R, key: &str) -> Vec<R> {
    parent
        .ptr(key)
        .and_then(|collection| collection.items())
        .unwrap_or_default()
}
