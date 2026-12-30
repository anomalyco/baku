//! Sample action slots at the saved frame before constraint targets, camera
//! focus and instance transforms are resolved. Keep the SDNA sidecar authored.
#[path = "layer_geometry.rs"]
mod layer_geometry;
use ba_anim::{action, armature::Transform, binding, fmodifier};
use ba_blend::{Blend, Value, scene::Object};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;

// Store only animated influences, not the full sampled action for each object.
pub(super) type Influences = HashMap<u64, HashMap<String, f32>>;

fn constraint_influence_name(path: &str) -> Option<String> {
    let mut input = path.strip_prefix("constraints[\"")?;
    let mut name = String::new();
    loop {
        let mut chars = input.char_indices();
        let (at, ch) = chars.next()?;
        match ch {
            '\\' => {
                let (_, escaped) = chars.next()?;
                name.push(escaped);
                input = &input[at + 1 + escaped.len_utf8()..];
            }
            '"' => {
                let after = input[at + 1..].strip_prefix("].")?;
                return (after == "influence").then_some(name);
            }
            _ => {
                name.push(ch);
                input = &input[at + ch.len_utf8()..];
            }
        }
    }
}

fn local_matrix(
    raw: Value<'_>,
    o: &Object,
    values: Option<&action::Values>,
) -> Option<(Mat4, bool)> {
    let [w, x, y, z] = o.quat;
    let mut t = Transform {
        location: o.loc.into(),
        rotation_mode: o.rotmode,
        rotation_euler: o.rot.into(),
        rotation_quaternion: Quat::from_xyzw(x, y, z, w),
        axis: raw.floats::<3>("rotAxis").into(),
        angle: raw.float("rotAngle"),
        scale: o.scale.into(),
    };
    let mut changed = false;
    if let Some(values) = values {
        for ((name, index), &v) in values {
            changed |= binding::apply_transform(&mut t, name, *index, v).ok()?;
        }
    }
    let [w, x, y, z] = raw.floats("dquat");
    let mut delta = Transform {
        location: raw.floats::<3>("dloc").into(),
        rotation_mode: t.rotation_mode,
        rotation_euler: raw.floats::<3>("drot").into(),
        rotation_quaternion: Quat::from_xyzw(x, y, z, w),
        axis: raw.floats::<3>("drotAxis").into(),
        angle: raw.float("drotAngle"),
        scale: if raw.field("dscale").is_some() {
            raw.floats::<3>("dscale").into()
        } else {
            Vec3::ONE
        },
    };
    if let Some(values) = values {
        for ((name, index), &v) in values {
            if let Some(rest) = name.strip_prefix("delta_") {
                changed |= binding::apply_transform(&mut delta, rest, *index, v).ok()?;
            }
        }
    }
    t.location += delta.location;
    t.scale *= delta.scale;
    delta.location = Vec3::ZERO;
    delta.scale = Vec3::ONE;
    let m = t.matrix().ok()?;
    let local = Mat4 {
        w_axis: m.w_axis,
        ..delta.matrix().ok()? * m
    };
    let inv = raw.floats("parentinv");
    let out = if o.parent.is_some() && inv != [0.; 16] {
        Mat4::from_cols_array(&inv) * local
    } else {
        local
    };
    Some((out, changed))
}

fn local(raw: Value<'_>, o: &Object, values: &action::Values) -> Option<Mat4> {
    let (m, changed) = local_matrix(raw, o, Some(values))?;
    changed.then_some(m)
}

/// Sampled `parentinv * BKE_object_to_mat4(ob)` at `frame`, used by bone and
/// vertex parenting so saved `obmat` poses are never applied twice.
/// Decode only the actions `data` refers to (its active action and its NLA strips' actions),
/// sorted by address. Decoding every action in the file for each object made each frame of a
/// scene with many animated, constrained objects O(objects x actions).
fn referenced_actions<'a>(file: &Blend<'_>, data: impl IntoIterator<Item = &'a ba_blend::rig::AnimData>) -> Vec<ba_blend::rig::Action> {
    let mut olds: Vec<u64> = Vec::new();
    for d in data {
        olds.push(d.action);
        olds.extend(d.tracks.iter().flat_map(|t| t.strips.iter().map(|s| s.action)));
    }
    olds.retain(|&o| o != 0);
    olds.sort_unstable();
    olds.dedup();
    olds.into_iter()
        .filter_map(|o| file.get(o).and_then(ba_blend::rig::action))
        .collect()
}

pub(super) fn parent_local(file: &Blend<'_>, raw: Value<'_>, frame: f32) -> Option<Mat4> {
    let o = file.object(raw.old())?;
    if let Some(data) = action::anim_data(raw)
        && (data.action != 0 || !data.tracks.is_empty())
    {
        let actions = referenced_actions(file, [&data]);
        let stacks = fmodifier::stacks(file, &actions);
        if let Ok(values) =
            action::evaluate_with(&data, &actions, frame, &action::Values::new(), &stacks)
            && let Some((m, _)) = local_matrix(raw, &o, Some(&values))
            && m.is_finite()
            && m.determinant().abs() > 1e-20
        {
            return Some(m);
        }
    }
    let (m, _) = local_matrix(raw, &o, None)?;
    (m.is_finite() && m.determinant().abs() > 1e-20).then_some(m)
}

/// Sample an object's world matrix (including animated parent chain) at each
/// integer frame in `start_frame..=end_frame`. Returns `None` when neither the
/// object nor any ancestor carries animation data.
pub(in crate::blend_bridge) fn object_world_samples(
    file: &Blend<'_>,
    old: u64,
    start_frame: i32,
    end_frame: i32,
    fallback: Mat4,
) -> Option<Vec<Mat4>> {
    let mut chain = Vec::new();
    let mut cur = old;
    let mut any_anim = false;
    let mut seen = std::collections::HashSet::new();
    while cur != 0 && seen.insert(cur) {
        let raw = file.get(cur)?;
        let obj = file.object(cur)?;
        let adt = action::anim_data(raw).filter(|d| d.action != 0 || !d.tracks.is_empty());
        if adt.is_some() {
            any_anim = true;
        }
        let parent = obj.parent.unwrap_or(0);
        chain.push((raw, obj, adt));
        if parent == cur {
            break;
        }
        cur = parent;
    }
    if !any_anim || chain.is_empty() {
        return None;
    }
    chain.reverse();
    let actions = referenced_actions(file, chain.iter().filter_map(|(_, _, adt)| adt.as_ref()));
    let stacks = fmodifier::stacks(file, &actions);
    let empty = action::Values::new();
    let count = usize::try_from((i64::from(end_frame) - i64::from(start_frame) + 1).max(0)).ok()?;
    let mut out = Vec::with_capacity(count);
    for f in start_frame..=end_frame {
        let frame = f as f32;
        let mut world = Mat4::IDENTITY;
        let mut ok = true;
        for (raw, obj, adt) in &chain {
            let mat = if let Some(data) = adt
                && let Ok(values) = action::evaluate_with(data, &actions, frame, &empty, &stacks)
            {
                local_matrix(*raw, obj, Some(&values)).map(|(m, _)| m)
            } else {
                local_matrix(*raw, obj, None).map(|(m, _)| m)
            };
            match mat {
                Some(m) if m.is_finite() => world *= m,
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        out.push(if ok && world.is_finite() { world } else { fallback });
    }
    Some(out)
}

#[allow(dead_code)]
pub(super) fn eval_owner_channels(
    file: &Blend<'_>,
    owner: Value<'_>,
    frame: f32,
) -> Option<(action::Values, action::Values)> {
    eval_owner_channels_with_actions(file, owner, frame, None)
}

pub(super) fn eval_owner_channels_with_actions(
    file: &Blend<'_>,
    owner: Value<'_>,
    frame: f32,
    cached_actions: Option<(&[ba_blend::rig::Action], &fmodifier::Stacks)>,
) -> Option<(action::Values, action::Values)> {
    let adt = owner.follow("adt")?;
    let mut action_vals = action::Values::new();
    if let Some(data) = action::anim_data(owner)
        && (data.action != 0 || !data.tracks.is_empty())
    {
        let owned;
        let (actions, stacks) = if let Some(pair) = cached_actions {
            pair
        } else {
            let acts: Vec<_> = file.actions().collect();
            let st = fmodifier::stacks(file, &acts);
            owned = (acts, st);
            (owned.0.as_slice(), &owned.1)
        };
        if let Ok(sampled) =
            action::evaluate_with(&data, actions, frame, &action::Values::new(), stacks)
        {
            action_vals = sampled;
        }
    }
    let mut driver_vals = action::Values::new();
    if adt.ptr("drivers.first") != 0
        && let Ok(drivers) = ba_anim::driver::Drivers::read_at(owner, frame)
    {
        let mut driven = action_vals.clone();
        if drivers.evaluate(frame, &mut driven).is_ok() {
            for (dpath, dindex) in drivers.driven_channels() {
                if let Some(&val) = driven.get(&(dpath.to_owned(), dindex)) {
                    driver_vals.insert((dpath.to_owned(), dindex), val);
                }
            }
        }
    }
    Some((action_vals, driver_vals))
}

pub(super) fn sample_node_tree(
    file: &Blend<'_>,
    tree_val: Value<'_>,
    frame: f32,
    tree: &mut ba_blend::material::NodeTree,
) {
    sample_node_tree_with_actions(file, tree_val, frame, tree, None);
}

pub(super) fn sample_node_tree_with_actions(
    file: &Blend<'_>,
    tree_val: Value<'_>,
    frame: f32,
    tree: &mut ba_blend::material::NodeTree,
    cached_actions: Option<(&[ba_blend::rig::Action], &fmodifier::Stacks)>,
) {
    if let Some((action_vals, driver_vals)) =
        eval_owner_channels_with_actions(file, tree_val, frame, cached_actions)
    {
        for values in [action_vals, driver_vals] {
            for ((path, index), value) in values {
                let _ = binding::apply_node_tree(tree, &path, index, value);
            }
        }
    }
}

pub(super) fn sample_material(
    file: &Blend<'_>,
    mat_val: Value<'_>,
    frame: f32,
    mat: &mut ba_blend::material::Material,
) {
    sample_material_with_actions(file, mat_val, frame, mat, None);
}

pub(super) fn sample_material_with_actions(
    file: &Blend<'_>,
    mat_val: Value<'_>,
    frame: f32,
    mat: &mut ba_blend::material::Material,
    cached_actions: Option<(&[ba_blend::rig::Action], &fmodifier::Stacks)>,
) {
    if let Some((action_vals, driver_vals)) =
        eval_owner_channels_with_actions(file, mat_val, frame, cached_actions)
    {
        for values in [action_vals, driver_vals] {
            for ((path, index), value) in values {
                let _ = binding::apply_material(mat, &path, index, value);
            }
        }
    }
    if let Some(tree_val) = mat_val.follow("nodetree").filter(|t| t.ty() == "bNodeTree")
        && let Some(tree) = mat.node_tree.as_mut()
    {
        sample_node_tree_with_actions(file, tree_val, frame, tree, cached_actions);
    }
}

pub(super) fn sample(file: &Blend<'_>, objects: &mut [Object], frame: f32) -> Influences {
    sample_with_actions(file, objects, frame, None)
}

pub(super) fn sample_with_actions(
    file: &Blend<'_>,
    objects: &mut [Object],
    frame: f32,
    cached_actions: Option<(&[ba_blend::rig::Action], &fmodifier::Stacks)>,
) -> Influences {
    let influences = sample_actions(file, objects, frame, cached_actions);
    if file.evaluation() == ba_blend::scene::InstanceMode::Viewport {
        for object in objects.iter_mut() {
            viewport_stack(object);
        }
    }
    super::eval::nonmesh::prepare(file, objects);
    super::eval::surface_geometry::bind(file, objects);
    layer_geometry::apply(file, objects);
    influences
}

// Bind the selected graph once on the sampled copy. This must happen
// before mesh-user keys, armature groups and modifier budgets are assigned.
// Particle paths are a separate component in the viewport mesh domain.
pub(super) fn viewport_stack(object: &mut Object) {
    object.visibility.hide_render = object.hide_viewport;
    object.visible = !object.hide_viewport;
    for modifier in &mut object.modifiers {
        modifier.show_render = modifier.show_viewport && modifier.kind != "PARTICLE_SYSTEM";
        if modifier.kind == "SUBSURF" {
            modifier.render_levels = modifier.levels;
            if modifier.levels == Some(0) {
                modifier.show_render = false;
            }
        }
    }
}

pub(super) fn sample_actions(
    file: &Blend<'_>,
    objects: &mut [Object],
    frame: f32,
    cached_actions: Option<(&[ba_blend::rig::Action], &fmodifier::Stacks)>,
) -> Influences {
    let mut influences = Influences::new();
    let mut owned_actions = None;
    let mut animated = HashMap::new();
    for o in objects.iter() {
        let Some(raw) = file.get(o.old) else { continue };
        let has_drivers = raw
            .follow("adt")
            .is_some_and(|adt| adt.ptr("drivers.first") != 0);
        let data = action::anim_data(raw);
        let has_action = data
            .as_ref()
            .is_some_and(|d| d.action != 0 || !d.tracks.is_empty());
        if !has_action && !has_drivers {
            continue;
        }
        let mut values = action::Values::new();
        if has_action && let Some(data) = &data {
            let (actions, stacks): (&[ba_blend::rig::Action], &fmodifier::Stacks) =
                if let Some(pair) = cached_actions {
                    pair
                } else {
                    let (acts, st) = owned_actions.get_or_insert_with(|| {
                        let actions: Vec<_> = file.actions().collect();
                        let stacks = fmodifier::stacks(file, &actions);
                        (actions, stacks)
                    });
                    (acts.as_slice(), st)
                };
            if let Ok(sampled) =
                action::evaluate_with(data, actions, frame, &action::Values::new(), stacks)
            {
                values = sampled;
            }
        }
        if has_drivers
            && let Ok(drivers) = ba_anim::driver::Drivers::read_at(raw, frame)
        {
            let mut driven = values.clone();
            if drivers.evaluate(frame, &mut driven).is_ok() {
                values = driven;
            }
        }
        if values.is_empty() {
            continue;
        }
        if raw.ptr("constraints.first") != 0 {
            for ((path, index), &value) in &values {
                if matches!(*index, 0 | -1)
                    && let Some(name) = constraint_influence_name(path)
                {
                    influences.entry(o.old).or_default().insert(name, value);
                }
            }
        }
        if let Some(m) = local(raw, o, &values)
            && m.is_finite()
        {
            animated.insert(o.old, m);
        }
    }
    if animated.is_empty() {
        return influences;
    }
    // Walk parent before child, skipping cycles. Descendants without an
    // action inherit just the parent's change of world space.
    let mut children = HashMap::<u64, Vec<usize>>::new();
    let mut stack = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        if let Some(parent) = o.parent {
            children.entry(parent).or_default().push(i)
        } else {
            stack.push((i, Mat4::IDENTITY, None));
        }
    }
    while let Some((index, parent, change)) = stack.pop() {
        let o = &mut objects[index];
        let old = Mat4::from_cols_array_2d(&o.matrix_world);
        let pose = if let Some(local) = animated.get(&o.old) {
            parent * *local
        } else if let Some(delta) = change {
            delta * old
        } else {
            old
        };
        let pose = if pose.is_finite() { pose } else { old };
        o.matrix_world = pose.to_cols_array_2d();
        if let Some(indices) = children.remove(&o.old) {
            let change =
                (pose != old && old.determinant().abs() > 1e-20).then(|| pose * old.inverse());
            stack.extend(indices.into_iter().map(|i| (i, pose, change)));
        }
    }
    influences
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constraint_influence_paths_unescape_quoted_names() {
        assert_eq!(
            constraint_influence_name("constraints[\"ChildOf_A\"].influence"),
            Some("ChildOf_A".into())
        );
        assert_eq!(
            constraint_influence_name("constraints[\"A\\\"B\"].influence"),
            Some("A\"B".into())
        );
        assert_eq!(
            constraint_influence_name("constraints[\"A\"].owner_space"),
            None
        );
        assert_eq!(
            constraint_influence_name("pose.bones[\"Bone\"].location"),
            None
        );
    }
}
