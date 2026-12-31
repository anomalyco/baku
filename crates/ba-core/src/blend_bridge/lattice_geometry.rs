//! Native Lattice modifier deformation over stored SDNA lattice data.
//!
//! The control cage, interpolation types and modifier options are read from the
//! saved file records. Only options whose effect is fully represented by the
//! authored lattice are accepted; unsupported features return `None` instead of
//! applying a partial or different deformation.

use super::super::rigs::Pose;
use ba_data_abi::blend::{
    Blend, Value,
    mesh::Mesh,
    scene::{ModifierSummary, Object},
};
use glam::{Mat3, Mat4, Vec3, Vec4};

const OB_LATTICE: i64 = 22;
const LATTICE_INVERT_VGROUP: i64 = 1;
const KEY_LINEAR: i64 = 0;
const KEY_CARDINAL: i64 = 1;
const KEY_BSPLINE: i64 = 2;
const KEY_CATMULL_ROM: i64 = 3;
const OB_ARMATURE: i64 = 25;
const OB_CURVES_LEGACY: i64 = 2;
const PARBONE: i64 = 7;
const BONE_RELATIVE_PARENTING: i64 = 1 << 23;
const MODIFIER_REALTIME: i64 = 1;
const MOD_HOOK_UNIFORM_SPACE: i64 = 1 << 0;
const MOD_HOOK_INVERT_VGROUP: i64 = 1 << 1;
const HOOK_FALLOFF_NONE: i64 = 0;
const HOOK_FALLOFF_CURVE: i64 = 1;
const HOOK_FALLOFF_SHARP: i64 = 2;
const HOOK_FALLOFF_SMOOTH: i64 = 3;
const HOOK_FALLOFF_ROOT: i64 = 4;
const HOOK_FALLOFF_LINEAR: i64 = 5;
const HOOK_FALLOFF_CONST: i64 = 6;
const HOOK_FALLOFF_SPHERE: i64 = 7;
const HOOK_FALLOFF_INV_SQUARE: i64 = 8;

/// The armature a lattice object follows: the one it is bone parented to
/// and the one its Hook modifiers target. `None` for a lattice without
/// such a binding or with bindings to more than one object.
fn armature_of(lattice_object: Value<'_>) -> Option<u64> {
    let mut armature = None;
    let mut bind = |pointer: u64| {
        let target = lattice_object.get(pointer).filter(|v| v.ty() == "Object")?;
        (target.int("type") == OB_ARMATURE && *armature.get_or_insert(pointer) == pointer)
            .then_some(())
    };
    if lattice_object.int("partype") & 15 == PARBONE && lattice_object.ptr("parent") != 0 {
        bind(lattice_object.ptr("parent"))?;
    }
    for modifier in lattice_object.list("modifiers") {
        if modifier.ty() == "HookModifierData" && modifier.ptr("object") != 0 {
            bind(modifier.ptr("object"))?;
        }
    }
    armature
}

/// Lattice modifiers that directly follow the Armature modifier of `object`
/// and whose lattice objects follow that armature. The rig stage deforms
/// through them with the evaluated pose; the stack then starts after them.
pub(in crate::blend_bridge) fn following<'a>(
    file: &Blend<'_>,
    object: &'a Object,
) -> impl Iterator<Item = &'a ModifierSummary> {
    let mut active = object
        .modifiers
        .iter()
        .filter(|m| m.show_render && m.kind != "COLLISION");
    let armature = active
        .next()
        .filter(|m| m.kind == "ARMATURE")
        .and_then(|m| m.target);
    let bound = move |m: &ModifierSummary| {
        m.kind == "LATTICE"
            && armature.is_some()
            && file
                .get(m.old)
                .filter(|v| v.ty() == "LatticeModifierData")
                .and_then(|v| v.follow("object"))
                .filter(|v| v.ty() == "Object" && v.int("type") == OB_LATTICE)
                .and_then(armature_of)
                == armature
    };
    let bound: Vec<bool> = active.clone().map(bound).collect();
    active
        .zip(bound)
        .take_while(|&(_, bound)| bound)
        .map(|(m, _)| m)
}

/// Deform `positions` of `owner` through a Lattice modifier whose lattice
/// object follows the armature `rig`, evaluated as `pose`. `world` gives
/// the authored world matrix of an object.
pub(in crate::blend_bridge) fn posed(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    positions: &mut Vec<[f32; 3]>,
    (rig, pose): (u64, &Pose),
    world: impl Fn(u64) -> Option<Mat4>,
) -> Option<()> {
    let value = file.get(old).filter(|v| v.ty() == "LatticeModifierData")?;
    let lattice_object = value.follow("object").filter(|v| v.ty() == "Object")?;
    if lattice_object.int("type") != OB_LATTICE || armature_of(lattice_object) != Some(rig) {
        return None;
    }
    if lattice_object.ptr("id.lib") != 0
        || lattice_object.ptr("constraints.first") != 0
        || transform_driven(lattice_object)
    {
        return None;
    }
    // The pose carries the armature's world matrix from its own transform
    // and object parents only: no curve path and no driven transform.
    let mut parent = file.get(rig)?;
    let mut seen = std::collections::HashSet::new();
    loop {
        let above = parent.follow("parent").filter(|v| v.ty() == "Object");
        // A parent that comes back is a parenting cycle.
        if !seen.insert(parent.old())
            || (parent.ptr("parent") != 0 && parent.int("partype") & 15 != 0)
            || above.is_some_and(|p| p.int("type") == OB_CURVES_LEGACY)
            || parent.list("constraints").any(constrains)
            || parent.ptr("id.lib") != 0
            || transform_driven(parent)
        {
            return None;
        }
        if parent.ptr("parent") == 0 {
            break;
        }
        parent = above?;
    }
    let authored = world(lattice_object.old())?;
    let lattice_world = match lattice_object.int("partype") & 15 {
        0 if lattice_object.ptr("parent") == 0 => authored,
        PARBONE if lattice_object.ptr("parent") == rig => {
            // ob_parbone: the child sits at the tail of the posed bone, or
            // follows the bone's deformation with relative parenting.
            let name = lattice_object.string("parsubstr");
            let (bone, length) = pose.bones.get(name)?;
            let data = file.get(rig)?.ptr("data");
            let armature = file.armatures().find(|a| a.old == data)?;
            let rest = armature.bones.iter().find(|b| b.name == name)?;
            let offset = if i64::from(rest.flag) & BONE_RELATIVE_PARENTING != 0 {
                invert(Mat4::from_cols_array_2d(&rest.rest))?
            } else {
                // Files before 5.2 subversion 35 are versioned to the tail.
                let subversion = file.ids("GLOB").next().map_or(0, |v| v.int("subversion"));
                let factor = if (file.header().version, subversion) >= (502, 35)
                    && lattice_object
                        .field("parent_bone_head_tail_factor")
                        .is_some()
                {
                    lattice_object.float("parent_bone_head_tail_factor")
                } else {
                    1.0
                };
                if !factor.is_finite() {
                    return None;
                }
                Mat4::from_translation(Vec3::new(0., *length * factor, 0.))
            };
            let parent = invert(world(rig)?)?;
            pose.world * *bone * offset * parent * authored
        }
        _ => return None,
    };
    let hooks = Hooks {
        rig,
        pose,
        world: lattice_world,
    };
    *positions = deform(
        file,
        owner,
        value,
        lattice_object,
        mesh,
        positions,
        lattice_world,
        Some(&hooks),
    )?;
    Some(())
}

struct Hooks<'a> {
    rig: u64,
    pose: &'a Pose,
    /// World matrix of the lattice object.
    world: Mat4,
}

impl Hooks<'_> {
    /// `BKE_lattice_modifiers_calc` for the deform-only modifiers a lattice
    /// object can carry here: Hook modifiers targeting the armature
    /// (`MOD_hook.cc`). Only the viewport flag enables a lattice modifier.
    fn apply(
        &self,
        lattice_object: Value<'_>,
        lattice: Value<'_>,
        control: &mut [[f32; 3]],
    ) -> Option<()> {
        let groups: Vec<&str> = if lattice.field("vertex_group_names").is_some() {
            lattice
                .list("vertex_group_names")
                .map(|g| g.string("name"))
                .collect()
        } else {
            lattice_object
                .list("defbase")
                .map(|g| g.string("name"))
                .collect()
        };
        let mut weights: Option<Vec<Vec<(i64, f32)>>> = None;
        for modifier in lattice_object.list("modifiers") {
            if modifier.int("modifier.mode") & MODIFIER_REALTIME == 0 {
                continue;
            }
            if modifier.ty() != "HookModifierData" {
                return None;
            }
            let target = modifier.ptr("object");
            if target == 0 {
                continue;
            }
            if target != self.rig {
                return None;
            }
            let flag = modifier.int("flag");
            let falloff_type = modifier.int("falloff_type");
            let force = modifier.float("force");
            let falloff = if falloff_type == HOOK_FALLOFF_NONE {
                0.0
            } else {
                modifier.float("falloff")
            };
            let parentinv = Mat4::from_cols_array(&modifier.floats("parentinv"));
            let cent = Vec3::from_array(modifier.floats("cent"));
            if !force.is_finite()
                || !falloff.is_finite()
                || !parentinv.is_finite()
                || !cent.is_finite()
            {
                return None;
            }
            let falloff_sq = falloff * falloff;
            let use_falloff = falloff_sq != 0.0;
            if use_falloff && falloff_type == HOOK_FALLOFF_CURVE {
                return None;
            }
            let uniform = (flag & MOD_HOOK_UNIFORM_SPACE != 0).then(|| Mat3::from_mat4(parentinv));
            let center = uniform.map_or(cent, |m| m * cent);
            let subtarget = modifier.string("subtarget");
            let target_world = match self.pose.bones.get(subtarget) {
                Some((bone, _)) if !subtarget.is_empty() => self.pose.world * *bone,
                _ => self.pose.world,
            };
            let matrix = invert(self.world)? * target_world * parentinv;
            if !matrix.is_finite() {
                return None;
            }
            let name = modifier.string("name");
            let group = (!name.is_empty())
                .then(|| groups.iter().position(|g| *g == name))
                .flatten();
            if group.is_some() && weights.is_none() {
                weights = Some(vertex_weights(lattice, control.len())?);
            }
            // Without stored weights the group is ignored.
            let group = group
                .filter(|_| lattice.ptr("dvert") != 0)
                .map(|g| g as i64);
            let invert_group = flag & MOD_HOOK_INVERT_VGROUP != 0;
            let points = control.len();
            let mut hook = |j: usize| -> Option<()> {
                let co = Vec3::from_array(*control.get(j)?);
                let mut fac = if use_falloff {
                    let len_sq = (center - uniform.map_or(co, |m| m * co)).length_squared();
                    hook_falloff(falloff_type, falloff, falloff_sq, force, len_sq)
                } else {
                    force
                };
                if fac != 0.0
                    && let Some(group) = group
                {
                    let weight = weights.as_ref()?[j]
                        .iter()
                        .find(|&&(index, _)| index == group)
                        .map_or(0.0, |&(_, w)| w);
                    fac *= if invert_group { 1.0 - weight } else { weight };
                }
                if fac != 0.0 {
                    let moved = matrix.transform_point3(co);
                    let out = co * (1.0 - fac) + moved * fac;
                    if !out.is_finite() {
                        return None;
                    }
                    control[j] = out.to_array();
                }
                Some(())
            };
            if force == 0.0 {
                continue;
            }
            if modifier.ptr("indexar") != 0 {
                // Files keep the member name from before its rename.
                let count = if modifier.field("totindex").is_some() {
                    modifier.int("totindex")
                } else {
                    modifier.int("indexar_num")
                };
                let count = usize::try_from(count).ok()?;
                let raw = modifier.data("indexar")?;
                if raw.len() < count.checked_mul(4)? {
                    return None;
                }
                let endian = modifier.header().endian;
                for chunk in raw.as_chunks::<4>().0.iter().take(count) {
                    let index = endian.u32(*chunk) as i32;
                    if index < 0 {
                        return None;
                    }
                    if (index as usize) < points {
                        hook(index as usize)?;
                    }
                }
            } else if group.is_some() {
                for j in 0..points {
                    hook(j)?;
                }
            }
        }
        Some(())
    }
}

/// Whether an object constraint can move its owner at some frame. Blender
/// skips one that is disabled or lacks the target its type needs; a muted
/// one or one without influence can get either back from animation or a
/// driver, so it counts.
pub(in crate::blend_bridge) fn constrains(constraint: Value<'_>) -> bool {
    const CONSTRAINT_DISABLE: i64 = 1 << 2;
    // Child Of, Track To, Copy Rotation/Location/Scale, Locked Track,
    // Limit Distance, Stretch To, Floor, Transformation, Damped Track and
    // Copy Transforms only act with a target.
    const TARGETED: [i64; 12] = [1, 2, 8, 9, 10, 13, 14, 15, 16, 19, 21, 23];
    if constraint.int("flag") & CONSTRAINT_DISABLE != 0 {
        return false;
    }
    !(TARGETED.contains(&constraint.int("type"))
        && constraint
            .follow("data")
            .is_some_and(|data| data.field("tar").is_some() && data.ptr("tar") == 0))
}

/// Whether a driver writes a transform channel of `object`. The stored
/// channel then only holds the value of the saved frame.
fn transform_driven(object: Value<'_>) -> bool {
    const CHANNELS: [&str; 10] = [
        "location",
        "rotation_euler",
        "rotation_quaternion",
        "rotation_axis_angle",
        "rotation_mode",
        "scale",
        "delta_location",
        "delta_rotation_euler",
        "delta_rotation_quaternion",
        "delta_scale",
    ];
    let driven = |curve: Value<'_>| {
        let name = if curve.field("rna_path").is_some() {
            "rna_path"
        } else {
            "rna_path_ptr"
        };
        CHANNELS.contains(&curve.string(name))
    };
    object
        .follow("adt")
        .is_some_and(|adt| adt.list("drivers").any(driven))
}

/// `MDeformVert` weights of the lattice control points.
fn vertex_weights(lattice: Value<'_>, points: usize) -> Option<Vec<Vec<(i64, f32)>>> {
    if lattice.ptr("dvert") == 0 {
        return Some(vec![Vec::new(); points]);
    }
    let mut out = Vec::with_capacity(points);
    for vertex in lattice.array("dvert").take(points) {
        if vertex.ty() != "MDeformVert" {
            return None;
        }
        let count = usize::try_from(vertex.int("totweight")).ok()?;
        let weights: Vec<(i64, f32)> = vertex
            .array("dw")
            .take(count)
            .map(|w| (w.int("def_nr"), w.float("weight")))
            .collect();
        if weights.len() != count || weights.iter().any(|(_, w)| !w.is_finite()) {
            return None;
        }
        out.push(weights);
    }
    (out.len() == points).then_some(out)
}

fn hook_falloff(falloff_type: i64, falloff: f32, falloff_sq: f32, force: f32, len_sq: f32) -> f32 {
    if len_sq > falloff_sq {
        return 0.0;
    }
    if len_sq <= 0.0 {
        return force;
    }
    let fac = match falloff_type {
        HOOK_FALLOFF_CONST => 1.0,
        HOOK_FALLOFF_INV_SQUARE => 1.0 - len_sq / falloff_sq,
        other => {
            let fac = 1.0 - len_sq.sqrt() / falloff;
            match other {
                HOOK_FALLOFF_SHARP => fac * fac,
                HOOK_FALLOFF_SMOOTH => 3.0 * fac * fac - 2.0 * fac * fac * fac,
                HOOK_FALLOFF_ROOT => fac.sqrt(),
                HOOK_FALLOFF_SPHERE => (2.0 * fac - fac * fac).sqrt(),
                HOOK_FALLOFF_LINEAR => fac,
                _ => fac,
            }
        }
    };
    fac * force
}

/// Apply a Lattice modifier inside a modifier stack, using evaluated pose and world matrices.
pub(super) fn apply_in_stack(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    if nodes.poses.is_empty() && nodes.worlds.is_empty() {
        return apply(file, owner, old, mesh);
    }
    let value = file.get(old).filter(|v| v.ty() == "LatticeModifierData")?;
    let flags = value.int("flag");
    if flags & !LATTICE_INVERT_VGROUP != 0 {
        return None;
    }
    let object_ptr = value.ptr("object");
    if object_ptr == 0 {
        return Some(mesh.clone());
    }
    let lattice_object = file.get(object_ptr).filter(|v| v.ty() == "Object")?;
    if lattice_object.int("type") != OB_LATTICE {
        return Some(mesh.clone());
    }
    let owner_world = nodes
        .worlds
        .get(&owner.old)
        .copied()
        .filter(|m| affine_mat4(*m))
        .or_else(|| affine_matrix(&owner.matrix_world))?;
    let lattice_world = nodes
        .worlds
        .get(&object_ptr)
        .copied()
        .filter(|m| affine_mat4(*m))
        .or_else(|| {
            file.object_world(object_ptr)
                .and_then(|m| affine_matrix(&m))
        })?;

    let positions = if let Some(rig) = armature_of(lattice_object) {
        let pose = nodes.poses.get(&rig)?;
        let hooks = Hooks {
            rig,
            pose,
            world: lattice_world,
        };
        deform_with_owner_world(
            file,
            value,
            lattice_object,
            mesh,
            &mesh.positions,
            owner_world,
            lattice_world,
            Some(&hooks),
        )?
    } else {
        if lattice_object.list("modifiers").next().is_some() {
            return None;
        }
        deform_with_owner_world(
            file,
            value,
            lattice_object,
            mesh,
            &mesh.positions,
            owner_world,
            lattice_world,
            None,
        )?
    };
    let mut out = mesh.clone();
    out.positions = positions;
    out.custom_normals = None;
    out.normals.clear();
    Some(out)
}

pub(super) fn apply(file: &Blend<'_>, owner: &Object, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let value = file.get(old)?;
    if value.ty() != "LatticeModifierData" {
        return None;
    }
    let flags = value.int("flag");
    if flags & !LATTICE_INVERT_VGROUP != 0 {
        return None;
    }
    let object_ptr = value.ptr("object");
    if object_ptr == 0 {
        return Some(mesh.clone());
    }
    let lattice_object = file.get(object_ptr).filter(|v| v.ty() == "Object")?;
    if lattice_object.int("type") != OB_LATTICE {
        return Some(mesh.clone());
    }
    if lattice_object.list("modifiers").next().is_some() {
        return None;
    }
    let lattice_world = affine_matrix(&file.object_world(object_ptr)?)?;
    let positions = deform(
        file,
        owner,
        value,
        lattice_object,
        mesh,
        &mesh.positions,
        lattice_world,
        None,
    )?;
    let mut out = mesh.clone();
    out.positions = positions;
    out.custom_normals = None;
    out.normals.clear();
    Some(out)
}

/// Deform `positions`, the current vertex positions of `mesh`, through the
/// lattice of `lattice_object` placed at `lattice_world`.
#[allow(clippy::too_many_arguments)]
fn deform(
    file: &Blend<'_>,
    owner: &Object,
    value: Value<'_>,
    lattice_object: Value<'_>,
    mesh: &Mesh,
    positions: &[[f32; 3]],
    lattice_world: Mat4,
    hooks: Option<&Hooks<'_>>,
) -> Option<Vec<[f32; 3]>> {
    // The owner has already been sampled for the current frame. A parent
    // with a pose action is not a static reference, but ordinary object
    // parenting still supplies a valid world transform here. Bone parents
    // and object constraints are resolved later and cannot use this path.
    let mut parent = file.get(owner.old)?;
    let mut ancestors = std::collections::HashSet::new();
    loop {
        // The parent type only has a meaning with a parent.
        if (parent.ptr("parent") != 0 && parent.int("partype") & 15 != 0)
            || parent.list("constraints").any(constrains)
            || parent.ptr("id.lib") != 0
            || (hooks.is_some() && transform_driven(parent))
        {
            return None;
        }
        if parent.ptr("parent") == 0 {
            break;
        }
        if !ancestors.insert(parent.old()) {
            return None;
        }
        parent = parent.follow("parent").filter(|v| v.ty() == "Object")?;
    }
    let target_world = affine_matrix(&owner.matrix_world)?;
    deform_with_owner_world(
        file,
        value,
        lattice_object,
        mesh,
        positions,
        target_world,
        lattice_world,
        hooks,
    )
}

/// Deform arbitrary object-space points (e.g. Grease Pencil v3 strokes) with a
/// Blender `Lattice` object, applying optional per-point influence weights.
#[allow(clippy::too_many_arguments)]
pub(in crate::blend_bridge) fn deform_points(
    file: &Blend<'_>,
    lattice_old: u64,
    positions: &[[f32; 3]],
    point_weights: Option<&[f32]>,
    strength: f32,
    target_world: Mat4,
    lattice_world: Mat4,
    poses: &std::collections::HashMap<u64, crate::blend_bridge::rigs::Pose>,
) -> Option<Vec<[f32; 3]>> {
    if lattice_old == 0 || !strength.is_finite() {
        return None;
    }
    let lattice_object = file.get(lattice_old).filter(|v| v.ty() == "Object")?;
    if lattice_object.int("type") != OB_LATTICE {
        return None;
    }
    let proxy = Mesh {
        positions: positions.to_vec(),
        ..Mesh::default()
    };
    let deformed = if let Some(rig) = armature_of(lattice_object) {
        let pose = poses.get(&rig)?;
        let hooks = Hooks {
            rig,
            pose,
            world: lattice_world,
        };
        deform_with_params(
            file,
            0,
            strength,
            "",
            lattice_object,
            &proxy,
            positions,
            target_world,
            lattice_world,
            Some(&hooks),
        )?
    } else {
        deform_with_params(
            file,
            0,
            strength,
            "",
            lattice_object,
            &proxy,
            positions,
            target_world,
            lattice_world,
            None,
        )?
    };
    if let Some(weights) = point_weights
        && weights.len() == positions.len()
    {
        return Some(
            positions
                .iter()
                .zip(deformed.iter())
                .zip(weights.iter())
                .map(|((orig, def), &w)| {
                    let w = w.clamp(0.0, 1.0);
                    [
                        orig[0] + (def[0] - orig[0]) * w,
                        orig[1] + (def[1] - orig[1]) * w,
                        orig[2] + (def[2] - orig[2]) * w,
                    ]
                })
                .collect(),
        );
    }
    Some(deformed)
}

#[allow(clippy::too_many_arguments)]
fn deform_with_owner_world(
    file: &Blend<'_>,
    value: Value<'_>,
    lattice_object: Value<'_>,
    mesh: &Mesh,
    positions: &[[f32; 3]],
    target_world: Mat4,
    lattice_world: Mat4,
    hooks: Option<&Hooks<'_>>,
) -> Option<Vec<[f32; 3]>> {
    let flags = value.int("flag");
    let strength = value.float("strength");
    let group_name = value.string("name");
    deform_with_params(
        file,
        flags,
        strength,
        group_name,
        lattice_object,
        mesh,
        positions,
        target_world,
        lattice_world,
        hooks,
    )
}

#[allow(clippy::too_many_arguments)]
fn deform_with_params(
    file: &Blend<'_>,
    flags: i64,
    strength: f32,
    group_name: &str,
    lattice_object: Value<'_>,
    mesh: &Mesh,
    positions: &[[f32; 3]],
    target_world: Mat4,
    lattice_world: Mat4,
    hooks: Option<&Hooks<'_>>,
) -> Option<Vec<[f32; 3]>> {
    if flags & !LATTICE_INVERT_VGROUP != 0 || !strength.is_finite() {
        return None;
    }
    let data_ptr = lattice_object.ptr("data");
    if data_ptr == 0 {
        return None;
    }
    let lattice = file.get(data_ptr).filter(|v| v.ty() == "Lattice")?;
    if lattice.ptr("id.lib") != 0 || lattice.ptr("adt") != 0 || lattice.ptr("editlatt") != 0 {
        return None;
    }
    let lattice_vgroup = lattice.string("vgroup");

    let pntsu = lattice.int("pntsu");
    let pntsv = lattice.int("pntsv");
    let pntsw = lattice.int("pntsw");
    if !(1..=64).contains(&pntsu) || !(1..=64).contains(&pntsv) || !(1..=64).contains(&pntsw) {
        return None;
    }
    let (pntsu, pntsv, pntsw) = (pntsu as usize, pntsv as usize, pntsw as usize);
    let total_points = pntsu
        .checked_mul(pntsv)
        .and_then(|n| n.checked_mul(pntsw))?;
    if total_points == 0 {
        return None;
    }
    let typeu = lattice.int("typeu");
    let typev = lattice.int("typev");
    let typew = lattice.int("typew");
    if ![typeu, typev, typew]
        .iter()
        .all(|t| (KEY_LINEAR..=KEY_CATMULL_ROM).contains(t))
    {
        return None;
    }
    let fu = lattice.float("fu");
    let fv = lattice.float("fv");
    let fw = lattice.float("fw");
    let du = lattice.float("du");
    let dv = lattice.float("dv");
    let dw = lattice.float("dw");
    if ![fu, fv, fw, du, dv, dw].iter().all(|v| v.is_finite()) {
        return None;
    }
    if lattice.ptr("def") == 0 {
        return None;
    }
    let mut control = Vec::with_capacity(total_points);
    for point in lattice.array("def").take(total_points + 1) {
        if point.ty() != "BPoint" {
            return None;
        }
        let co = point.floats::<3>("vec");
        if co.iter().any(|v| !v.is_finite()) {
            return None;
        }
        control.push(co);
    }
    if control.len() != total_points {
        return None;
    }

    if lattice.ptr("key") != 0 {
        // Lattices store one float3 per control point, just like mesh
        // keys. Do not bind vertex masks against the deformed object.
        use ba_anim::shape;
        let key = lattice.follow("key")?;
        usize::try_from(key.int("totkey"))
            .ok()?
            .checked_mul(total_points)?;
        let keys = shape::shape_keys(lattice).ok()??;
        if keys.blocks.iter().any(|b| !b.vertex_group.is_empty()) {
            return None;
        }
        let prepared = shape::prepare(
            &keys,
            &Mesh {
                positions: control,
                ..Mesh::default()
            },
        )
        .ok()?;
        let weights = keys.blocks.iter().map(|b| b.value).collect::<Vec<_>>();
        let coefficients = shape::coefficients(&keys, &weights, keys.time).ok()?;
        control = shape::blend(&prepared, &coefficients)
            .ok()?
            .into_iter()
            .map(|p| p.to_array())
            .collect();
    }

    if let Some(hooks) = hooks {
        hooks.apply(lattice_object, lattice, &mut control)?;
    }

    if positions.len() != mesh.positions.len() {
        return None;
    }
    if positions.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
        return None;
    }

    let inv_lattice = invert(lattice_world)?;
    let latmat = inv_lattice * target_world;
    if !latmat.is_finite() {
        return None;
    }
    let imat = invert(latmat)?;

    // BKE_lattice_deform_data_create: optional vertex group on the lattice
    // object itself scales each control point's displacement delta.
    let lat_point_weights: Option<Vec<f32>> = if !lattice_vgroup.is_empty()
        && lattice.ptr("dvert") != 0
    {
        let lat_group_idx = if lattice.field("vertex_group_names").is_some() {
            lattice
                .list("vertex_group_names")
                .position(|g| g.string("name") == lattice_vgroup)
        } else {
            lattice_object
                .list("defbase")
                .position(|g| g.string("name") == lattice_vgroup)
        };
        if let Some(grp) = lat_group_idx {
            let dverts = vertex_weights(lattice, total_points)?;
            Some(
                dverts
                    .into_iter()
                    .map(|list| {
                        list.into_iter()
                            .find(|&(id, _)| id == grp as i64)
                            .map_or(0.0, |(_, w)| w)
                    })
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };

    let mut lattice_data = Vec::with_capacity(total_points);
    for (i, [x, y, z]) in control.into_iter().enumerate() {
        let [u, v, w] = [i % pntsu, (i / pntsu) % pntsv, i / (pntsu * pntsv)];
        let delta = Vec4::new(
            x - (fu + u as f32 * du),
            y - (fv + v as f32 * dv),
            z - (fw + w as f32 * dw),
            0.,
        );
        let out = imat * delta;
        let vector = [out.x, out.y, out.z];
        if vector.iter().any(|v| !v.is_finite()) {
            return None;
        }
        lattice_data.push(vector);
    }

    if positions.is_empty() {
        return Some(Vec::new());
    }

    // MOD_get_vgroup: a missing vertex group name or absent CD_MDEFORMVERT
    // layer disables masking so every vertex receives the full deformation.
    let group_index = if group_name.is_empty() || mesh.weights.len() != mesh.positions.len() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|name| name == group_name)
    };
    let use_mesh_weights = group_index.is_some();
    let invert = flags & LATTICE_INVERT_VGROUP != 0;
    let grid = LatticeGrid {
        pntsu,
        pntsv,
        pntsw,
        fu,
        fv,
        fw,
        du,
        dv,
        dw,
        typeu,
        typev,
        typew,
        latmat,
        data: &lattice_data,
        point_weights: lat_point_weights.as_deref(),
    };

    let eval_one = |index: usize, original: [f32; 3]| -> Option<[f32; 3]> {
        let weight = if use_mesh_weights {
            let group = group_index?;
            let raw = mesh.weights[index]
                .iter()
                .find(|&&(id, _)| id as usize == group)
                .map(|&(_, w)| w)
                .unwrap_or(0.0);
            let weight = if invert { 1.0 - raw } else { raw };
            if weight > 0.0 {
                Some(weight * strength)
            } else {
                None
            }
        } else {
            Some(strength)
        };
        if let Some(weight) = weight {
            let co = grid.eval(original, weight)?;
            if co.iter().any(|v| !v.is_finite()) {
                return None;
            }
            Some(co)
        } else {
            Some(original)
        }
    };
    if positions.len() >= 4096 {
        use rayon::prelude::*;
        positions
            .par_iter()
            .enumerate()
            .map(|(index, &original)| eval_one(index, original))
            .collect()
    } else {
        positions
            .iter()
            .enumerate()
            .map(|(index, &original)| eval_one(index, original))
            .collect()
    }
}

struct LatticeGrid<'a> {
    pntsu: usize,
    pntsv: usize,
    pntsw: usize,
    fu: f32,
    fv: f32,
    fw: f32,
    du: f32,
    dv: f32,
    dw: f32,
    typeu: i64,
    typev: i64,
    typew: i64,
    latmat: Mat4,
    data: &'a [[f32; 3]],
    point_weights: Option<&'a [f32]>,
}

impl LatticeGrid<'_> {
    fn eval(&self, co: [f32; 3], weight: f32) -> Option<[f32; 3]> {
        let vec = self.latmat * Vec4::new(co[0], co[1], co[2], 1.0);
        let (ui, tu) = axis_sample(vec.x, self.pntsu, self.fu, self.du, self.typeu)?;
        let (vi, tv) = axis_sample(vec.y, self.pntsv, self.fv, self.dv, self.typev)?;
        let (wi, tw) = axis_sample(vec.z, self.pntsw, self.fw, self.dw, self.typew)?;
        let w_stride = (self.pntsu * self.pntsv) as i64;
        let idx_w_max = ((self.pntsw - 1) * self.pntsu * self.pntsv) as i64;
        let idx_v_max = ((self.pntsv - 1) * self.pntsu) as i64;
        let idx_u_max = (self.pntsu - 1) as i64;
        let mut out = co;
        let mut weight_blend = 0.0f32;
        for (k_w, &tw_value) in tw.iter().enumerate() {
            let ww = wi - 1 + k_w as i64;
            let idx_w = (ww * w_stride).clamp(0, idx_w_max);
            let w_weight = weight * tw_value;
            for (k_v, &tv_value) in tv.iter().enumerate() {
                let vv = vi - 1 + k_v as i64;
                let idx_v = (vv * self.pntsu as i64).clamp(0, idx_v_max);
                let v_weight = w_weight * tv_value;
                for (k_u, &tu_value) in tu.iter().enumerate() {
                    let uu = ui - 1 + k_u as i64;
                    let idx_u = uu.clamp(0, idx_u_max);
                    let u_weight = v_weight * tu_value;
                    let idx = (idx_w + idx_v + idx_u) as usize;
                    let point = self.data.get(idx)?;
                    out[0] += point[0] * u_weight;
                    out[1] += point[1] * u_weight;
                    out[2] += point[2] * u_weight;
                    if let Some(pw) = self.point_weights {
                        weight_blend += u_weight * pw[idx];
                    }
                }
            }
        }
        // BKE_lattice_deform_data_eval_co: interp_v3_v3v3(co, co_prev, co, weight_blend).
        if self.point_weights.is_some() {
            out[0] = co[0] + (out[0] - co[0]) * weight_blend;
            out[1] = co[1] + (out[1] - co[1]) * weight_blend;
            out[2] = co[2] + (out[2] - co[2]) * weight_blend;
        }
        Some(out)
    }
}

fn axis_sample(
    coord: f32,
    points: usize,
    offset: f32,
    step: f32,
    ty: i64,
) -> Option<(i64, [f32; 4])> {
    if points <= 1 {
        return Some((0, [0.0, 1.0, 0.0, 0.0]));
    }
    let limit = points as f32;
    if !coord.is_finite() || step == 0. {
        return None;
    }
    let mut value = (coord - offset) / step;
    if value <= -2.0 {
        value = -2.0;
    } else if value >= limit {
        value = limit;
    }
    let index = value.floor() as i64;
    let t = value - index as f32;
    Some((index, curve_position_weights(t, ty)?))
}

fn curve_position_weights(t: f32, ty: i64) -> Option<[f32; 4]> {
    let t2 = t * t;
    let t3 = t2 * t;
    Some(match ty {
        KEY_LINEAR => [0.0, -t + 1.0, t, 0.0],
        KEY_CARDINAL => {
            let fc = 0.71;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        KEY_BSPLINE => [
            -0.166_666_66 * t3 + 0.5 * t2 - 0.5 * t + 0.166_666_66,
            0.5 * t3 - t2 + 0.666_666_7,
            -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.166_666_66,
            0.166_666_66 * t3,
        ],
        KEY_CATMULL_ROM => {
            let fc = 0.5;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        _ => return None,
    })
}

fn affine_matrix(matrix: &ba_data_abi::blend::scene::Mat4) -> Option<Mat4> {
    let matrix = Mat4::from_cols_array_2d(matrix);
    if !matrix.is_finite() || !matrix.row(3).abs_diff_eq(Vec4::W, 1e-4) {
        return None;
    }
    Some(matrix)
}

fn invert(matrix: Mat4) -> Option<Mat4> {
    let determinant = matrix.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let inverse = matrix.inverse();
    (inverse.is_finite() && affine_mat4(inverse)).then_some(inverse)
}

fn affine_mat4(matrix: Mat4) -> bool {
    matrix.row(3).abs_diff_eq(Vec4::W, 1e-4)
}
