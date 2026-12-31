//! Compile bone, target and IK dependencies once, independently of frame time.
use crate::{
    armature::{Transform, convert_local, solve_bone},
    constraints, ik,
};
use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::blend::{
    pose::{Constraint, Pose},
    rig::Armature,
};
use glam::{Mat4, Vec4};
use std::collections::{HashMap, VecDeque};

const IK: i32 = 3;
const DISABLED: i32 = (1 << 2) | (1 << 9);
const CONNECTED: i32 = 1 << 4;
/// Largest relative difference between a saved and an evaluated pose
/// matrix entry that single precision evaluation of one pose produces.
const SETTLED: f32 = 1e-4;
const CYCLIC: &str = "cyclic pose constraints";
const CHAIN: &str = "unsupported IK chain";
const RELATIONS: &str = "unsupported pose relations";

/// Whether an evaluated matrix still is the saved one.
fn settled(now: Mat4, before: Mat4) -> bool {
    let (now, before) = (now.to_cols_array(), before.to_cols_array());
    let size = before.iter().fold(1.0f32, |a, b| a.max(b.abs()));
    now.iter()
        .zip(before)
        .all(|(a, b)| (a - b).abs() <= SETTLED * size)
}

fn inverse(m: Mat4) -> Result<Mat4> {
    ensure!(
        m.is_finite() && m.determinant().abs() > 1e-20,
        "singular transform"
    );
    Ok(m.inverse())
}

#[derive(Clone, Copy)]
enum Target {
    Bone(usize),
    Object(u64),
}

struct Operation {
    slot: usize,
    path: (String, i32),
    constraint: Constraint,
    target: Option<Target>,
    transform: Option<constraints::transform_constraint::TransformConstraint>,
    stretch: Option<constraints::stretch_to::StretchTo>,
    extra: Option<constraints::rig_constraints::Data>,
}
struct Chain {
    path: (String, i32),
    bones: Vec<usize>,
    target: Target,
    pole: Option<Target>,
    angle: f32,
    head_tail: f32,
    influence: f32,
    iterations: usize,
}

/// Decoded Action, Floor, Limit Distance and Locked Track constraint data
/// aligned with the pose channels, and the actions it refers to.
pub type Extras = (
    Vec<Vec<Option<constraints::rig_constraints::Data>>>,
    Vec<ba_data_abi::blend::rig::Action>,
);

/// Input object transforms. Local is relative to the parent, without parent inverse.
#[derive(Clone, Copy)]
pub struct ObjectSpace {
    pub world: Mat4,
    pub local: Mat4,
}

/// Validated dependency schedule. IK runs after its chain's channels, before
/// reading any affected bone from another branch.
pub struct PosePlan {
    armature: Armature,
    names: HashMap<String, usize>,
    local: Vec<Transform>,
    ops: Vec<Vec<Operation>>,
    chains: Vec<Chain>,
    schedule: Vec<usize>,
    /// `bPoseChannel.pose_mat` per bone: what a bone holds until evaluated.
    saved: Vec<Mat4>,
    /// (bone, constraint) reads whose order Blender leaves to its scheduler.
    racy: Vec<(usize, usize)>,
    /// The relations between the enabled constraints form a cycle.
    cyclic: bool,
    /// Bones on a dependency cycle of Blender's relations, which include
    /// muted and disabled constraints. `None` where those relations are
    /// not modelled; empty where the previous evaluator's order stands.
    settled: Option<Vec<bool>>,
    /// Actions of the Action constraints.
    actions: Vec<ba_data_abi::blend::rig::Action>,
    /// The file carries a saved pose matrix for every channel.
    has_saved: bool,
    /// Evaluate by returning the saved pose matrices directly.
    saved_only: bool,
}

impl PosePlan {
    pub fn new(armature: Armature, object: u64, pose: &Pose) -> Result<Self> {
        Self::new_with_decoded(armature, object, pose, &[], &[], None, None)
    }

    /// Build a plan with decoded Transformation constraint data aligned with
    /// `pose.channels` and each channel's constraint list.
    pub fn new_with_transforms(
        armature: Armature,
        object: u64,
        pose: &Pose,
        transforms: &[Vec<Option<constraints::transform_constraint::TransformConstraint>>],
    ) -> Result<Self> {
        Self::new_with_decoded(armature, object, pose, transforms, &[], None, None)
    }

    /// Build a plan that may evaluate a cyclic pose where it still is the
    /// one `saved` in the file.
    pub fn new_with_saved(
        armature: Armature,
        object: u64,
        pose: &Pose,
        extras: Extras,
        saved: &crate::pose_order::Saved,
    ) -> Result<Self> {
        Self::new_with_decoded(armature, object, pose, &[], &[], Some(extras), Some(saved))
    }

    /// Build a plan with decoded Transformation and Stretch To constraint data.
    /// `saved` lets a cyclic pose evaluate where it is settled.
    pub(crate) fn new_with_decoded(
        armature: Armature,
        object: u64,
        pose: &Pose,
        transforms: &[Vec<Option<constraints::transform_constraint::TransformConstraint>>],
        stretches: &[Vec<Option<constraints::stretch_to::StretchTo>>],
        extras: Option<Extras>,
        saved: Option<&crate::pose_order::Saved>,
    ) -> Result<Self> {
        let (extras, actions) = extras.unwrap_or_default();
        ensure!(
            extras.is_empty() || extras.len() == pose.channels.len(),
            "constraint channel count mismatch"
        );
        ensure!(
            transforms.is_empty() || transforms.len() == pose.channels.len(),
            "transform constraint channel count mismatch"
        );
        ensure!(
            stretches.is_empty() || stretches.len() == pose.channels.len(),
            "stretch constraint channel count mismatch"
        );
        let n = armature.bones.len();
        let mut names = HashMap::new();
        for (i, bone) in armature.bones.iter().enumerate() {
            ensure!(bone.parent.is_none_or(|p| p < i), "invalid bone parent");
            ensure!(
                names.insert(bone.name.clone(), i).is_none(),
                "duplicate bone"
            );
            inverse(Mat4::from_cols_array_2d(&bone.rest))?;
            ensure!(
                bone.length.is_finite() && bone.length >= 0.0,
                "invalid bone length"
            );
        }
        let target = |id: u64, name: &str| -> Result<Option<Target>> {
            if id == 0 {
                return Ok(None);
            }
            if name.is_empty() {
                return Ok(Some(Target::Object(id)));
            }
            ensure!(
                id == object,
                "external armature target {name} requires a separate pose"
            );
            Ok(Some(Target::Bone(
                *names
                    .get(name)
                    .with_context(|| format!("missing target bone {name}"))?,
            )))
        };
        let mut local = vec![Transform::default(); n];
        let mut seen = vec![false; n];
        let mut ops: Vec<Vec<Operation>> = (0..n).map(|_| Vec::new()).collect();
        let mut chains = Vec::new();
        let mut solved_by = vec![None; n];
        for (channel_index, channel) in pose.channels.iter().enumerate() {
            let Some(&i) = names.get(&channel.name) else {
                bail!("missing bone {}", channel.name)
            };
            ensure!(!seen[i], "duplicate pose channel");
            seen[i] = true;
            local[i] = Transform::from_channel(channel);
            let transform_row = transforms.get(channel_index).map(Vec::as_slice);
            if let Some(row) = transform_row {
                ensure!(
                    row.len() == channel.constraints.len(),
                    "transform constraint count mismatch"
                );
            }
            let stretch_row = stretches.get(channel_index).map(Vec::as_slice);
            if let Some(row) = stretch_row {
                ensure!(
                    row.len() == channel.constraints.len(),
                    "stretch constraint count mismatch"
                );
            }
            for (constraint_index, c) in channel.constraints.iter().enumerate() {
                if c.flags & DISABLED != 0 {
                    continue;
                }
                ensure!((0.0..=1.0).contains(&c.influence), "invalid influence");
                let t = target(c.target, &c.subtarget)?;
                let path = (
                    format!(
                        "pose.bones[{:?}].constraints[{:?}].influence",
                        channel.name, c.name
                    ),
                    0,
                );
                if c.kind != IK {
                    let transform = transform_row.and_then(|row| row[constraint_index].clone());
                    if c.kind == constraints::transform_constraint::KIND {
                        ensure!(
                            transform.is_some(),
                            "missing decoded Transformation constraint data"
                        );
                    }
                    let stretch = stretch_row.and_then(|row| row[constraint_index].clone());
                    if c.kind == constraints::stretch_to::KIND {
                        ensure!(
                            stretch.is_some(),
                            "missing decoded Stretch To constraint data"
                        );
                    }
                    let extra = extras
                        .get(channel_index)
                        .and_then(|row| row.get(constraint_index).cloned().flatten());
                    ops[i].push(Operation {
                        slot: constraint_index,
                        path,
                        constraint: c.clone(),
                        target: t,
                        transform,
                        stretch,
                        extra,
                    });
                    continue;
                }
                let mut next = if c.data_flags & 1 != 0 {
                    Some(i)
                } else {
                    armature.bones[i].parent
                };
                let mut bones = Vec::new();
                while let Some(j) = next {
                    ensure!(
                        solved_by[j].replace(n + chains.len()).is_none(),
                        "overlapping IK chains"
                    );
                    bones.push(j);
                    if bones.len() == c.chain_length {
                        break;
                    }
                    next = armature.bones[j].parent;
                }
                if bones.is_empty() {
                    continue;
                }
                let Some(ik_target) = t else {
                    continue;
                };
                bones.reverse();
                chains.push(Chain {
                    path,
                    bones,
                    target: ik_target,
                    pole: target(c.pole_target, &c.pole_subtarget)?,
                    angle: c.pole_angle,
                    head_tail: c.head_tail,
                    influence: c.influence,
                    iterations: c.iterations,
                });
            }
        }
        let count = n + chains.len();
        let mut edges = vec![vec![]; count];
        let mut incoming = vec![0usize; count];
        let mut edge = |from: usize, to: usize| {
            edges[from].push(to);
            incoming[to] += 1;
        };
        for (i, b) in armature.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                edge(
                    if solved_by[i] == solved_by[p] {
                        p
                    } else {
                        solved_by[p].unwrap_or(p)
                    },
                    i,
                );
            }
            for op in &ops[i] {
                if let Some(Target::Bone(j)) = op.target {
                    edge(
                        if solved_by[i] == solved_by[j] {
                            j
                        } else {
                            solved_by[j].unwrap_or(j)
                        },
                        i,
                    );
                }
            }
        }
        for (i, chain) in chains.iter().enumerate() {
            edge(*chain.bones.last().context("missing IK tip")?, n + i);
            for t in [Some(chain.target), chain.pole] {
                if let Some(Target::Bone(j)) = t {
                    edge(solved_by[j].unwrap_or(j), n + i)
                }
            }
        }
        let mut ready: VecDeque<_> = (0..count).filter(|&i| incoming[i] == 0).collect();
        let mut schedule = Vec::with_capacity(count);
        while let Some(i) = ready.pop_front() {
            schedule.push(i);
            for &j in &edges[i] {
                incoming[j] -= 1;
                if incoming[j] == 0 {
                    ready.push_back(j)
                }
            }
        }
        let mut racy = Vec::new();
        let mut settled = Some(Vec::new());
        let cyclic = schedule.len() != count;
        // The relations above leave out muted and disabled constraints.
        // Blender's do not, and its order matters for every pose the
        // previous evaluator declined.
        if cyclic || ops.iter().flatten().any(|op| op.extra.is_some()) {
            let order = saved
                .context(CYCLIC)
                .and_then(|saved| crate::pose_order::schedule(&armature, pose, &names, saved));
            match order {
                Ok(order) => {
                    if cyclic {
                        schedule = order.steps;
                        racy = order.racy;
                    }
                    settled = Some(order.settled);
                }
                Err(error) if cyclic => return Err(error),
                Err(_) => settled = None,
            }
        }
        let has_saved = saved.is_some();
        let saved = match saved {
            Some(saved) => {
                let mut matrices = vec![Mat4::IDENTITY; n];
                for (channel, &m) in pose.channels.iter().zip(&saved.matrices) {
                    matrices[names[&channel.name]] = m;
                }
                matrices
            }
            None => vec![Mat4::IDENTITY; n],
        };
        Ok(Self {
            armature,
            names,
            local,
            ops,
            chains,
            schedule,
            saved,
            racy,
            cyclic,
            settled,
            actions,
            has_saved,
            saved_only: false,
        })
    }

    /// Plan whose pose is the pose saved in the file. Constraint data is not
    /// needed: Blender keeps those matrices for the channels it cannot
    /// re-evaluate before their writer runs, and at the frame the file was
    /// saved they are the pose itself.
    pub(crate) fn from_saved(
        armature: Armature,
        pose: &Pose,
        saved: &crate::pose_order::Saved,
    ) -> Result<Self> {
        let n = armature.bones.len();
        let mut names = HashMap::new();
        for (i, bone) in armature.bones.iter().enumerate() {
            ensure!(bone.parent.is_none_or(|p| p < i), "invalid bone parent");
            ensure!(
                names.insert(bone.name.clone(), i).is_none(),
                "duplicate bone"
            );
            inverse(Mat4::from_cols_array_2d(&bone.rest))?;
            ensure!(
                bone.length.is_finite() && bone.length >= 0.0,
                "invalid bone length"
            );
        }
        ensure!(
            pose.channels.len() == saved.matrices.len(),
            "pose channel list mismatch"
        );
        let mut local = vec![Transform::default(); n];
        let mut matrices = vec![Mat4::IDENTITY; n];
        let mut seen = vec![false; n];
        for (channel, &m) in pose.channels.iter().zip(&saved.matrices) {
            let &i = names.get(&channel.name).context("missing bone")?;
            ensure!(!seen[i], "duplicate pose channel");
            seen[i] = true;
            local[i] = Transform::from_channel(channel);
            ensure!(m.is_finite(), "non-finite saved pose channel");
            matrices[i] = m;
        }
        Ok(Self {
            armature,
            names,
            local,
            ops: (0..n).map(|_| Vec::new()).collect(),
            chains: Vec::new(),
            schedule: Vec::new(),
            saved: matrices,
            racy: Vec::new(),
            cyclic: false,
            settled: None,
            actions: Vec::new(),
            has_saved: true,
            saved_only: true,
        })
    }

    pub(crate) fn saved_only(&self) -> bool {
        self.saved_only
    }

    pub(crate) fn saved_matrices(&self) -> Option<&[Mat4]> {
        self.has_saved.then_some(&self.saved)
    }
    pub fn armature(&self) -> &Armature {
        &self.armature
    }
    pub fn names(&self) -> &HashMap<String, usize> {
        &self.names
    }
    pub(crate) fn unconstrained(&self, bone: usize) -> bool {
        self.ops[bone].is_empty() && !self.chains.iter().any(|c| c.bones.contains(&bone))
    }
    pub fn channels(&self) -> &[Transform] {
        &self.local
    }

    /// Matrix that maps a constraint-space value back to pose space.
    fn basis(&self, i: usize, space: i32, world_inv: Mat4) -> Result<Mat4> {
        let bone = &self.armature.bones[i];
        match space {
            0 => Ok(world_inv),
            2 => Ok(Mat4::IDENTITY),
            3 => Ok(Mat4::from_cols_array_2d(&bone.rest)),
            _ => bail!("unsupported constraint space {space}"),
        }
    }

    fn to_space(
        &self,
        i: usize,
        space: i32,
        m: Mat4,
        pose: &[Mat4],
        world_inv: Mat4,
    ) -> Result<Mat4> {
        if space == 1 {
            return convert_local(&self.armature, i, pose, m, true);
        }
        Ok(inverse(self.basis(i, space, world_inv)?)? * m)
    }
    /// Evaluate in armature space. `objects` contains evaluated object targets,
    /// including the armature itself when targeted without a bone name.
    pub fn evaluate(
        &self,
        local: &[Transform],
        world: Mat4,
        objects: &HashMap<u64, ObjectSpace>,
        values: &crate::action::Values,
    ) -> Result<Vec<Mat4>> {
        let bones = &self.armature.bones;
        ensure!(local.len() == bones.len(), "pose channel count");
        let world_inv = inverse(world)?;
        let mut pose = self.saved.clone();
        let object = |id: &u64| objects.get(id).context("missing constraint target object");
        // The previous evaluator declined a cyclic pose and one with an
        // active constraint of a kind it did not know. Such a pose follows
        // Blender's relations and has no IK solver; any other pose keeps
        // the previous evaluation.
        let ported = self.cyclic
            || self.ops.iter().flatten().any(|op| {
                let influence = values.get(&op.path).copied();
                op.extra.is_some() && influence.unwrap_or(op.constraint.influence) > 0.0
            });
        let settled_bones = if ported {
            self.settled.as_deref().context(RELATIONS)?
        } else {
            &[]
        };
        for &i in &self.schedule {
            if i >= bones.len() {
                let chain = &self.chains[i - bones.len()];
                let influence = values
                    .get(&chain.path)
                    .copied()
                    .unwrap_or(chain.influence)
                    .clamp(0.0, 1.0);
                if influence == 0.0 {
                    continue;
                }
                ensure!(!ported, "{CHAIN}");
                let point = |target: Target, head_tail: f32| -> Result<_> {
                    let m = match target {
                        Target::Bone(j) => {
                            let mut t = pose[j];
                            t.w_axis += t.y_axis * (bones[j].length * head_tail);
                            t
                        }
                        Target::Object(id) => world_inv * object(&id)?.world,
                    };
                    Ok(m.w_axis.truncate())
                };
                let mut mats: Vec<_> = chain.bones.iter().map(|&j| pose[j]).collect();
                let original = mats.clone();
                let lengths: Vec<_> = chain
                    .bones
                    .iter()
                    .map(|&j| bones[j].length * pose[j].y_axis.truncate().length())
                    .collect();
                // SDLS accounts for the offset from each parent tail
                // to its child's head. A virtual bone changes both the
                // reach clamp and the task Jacobian.
                let disconnected = mats.windows(2).zip(&lengths).any(|(pair, &length)| {
                    let tail = pair[0].w_axis.truncate()
                        + pair[0].y_axis.truncate().normalize_or_zero() * length;
                    tail.distance(pair[1].w_axis.truncate()) > 1e-5
                });
                let pole = chain
                    .pole
                    .map(|t| point(t, 0.))
                    .transpose()?
                    .map(|p| (p, chain.angle));
                let mut target = point(chain.target, chain.head_tail)?;
                if pole.is_none() && influence < 1.0 {
                    let tip = mats.len() - 1;
                    let end = mats[tip].w_axis.truncate()
                        + mats[tip].y_axis.truncate().normalize_or_zero() * lengths[tip];
                    target = end.lerp(target, influence);
                }
                if disconnected
                    || !crate::planar::solve(&mut mats, &lengths, target, pole, chain.iterations)
                {
                    ik::solve_saved(&mut mats, &lengths, target, pole, chain.iterations)?;
                }
                for (k, &j) in chain.bones.iter().enumerate() {
                    pose[j] = if influence == 1.0 || pole.is_none() {
                        mats[k]
                    } else {
                        let (base, solved, parent) = if k == 0 {
                            (original[k], mats[k], Mat4::IDENTITY)
                        } else {
                            (
                                inverse(original[k - 1])? * original[k],
                                inverse(mats[k - 1])? * mats[k],
                                pose[chain.bones[k - 1]],
                            )
                        };
                        let mut delta = inverse(base)? * solved;
                        delta.w_axis = Vec4::W;
                        parent
                            * base
                            * constraints::interp_m4_m4m4(Mat4::IDENTITY, delta, influence)
                    };
                    ensure!(pose[j].is_finite(), "invalid IK result");
                }
                continue;
            }
            let b = &bones[i];
            let mut m = solve_bone(&self.armature, i, local[i], b.parent.map(|p| pose[p]))?;
            // On a cycle Blender may run any reader at any stage of this
            // bone, so every stage has to hold the saved matrix.
            let cyclic = settled_bones.get(i).is_some_and(|&cyclic| cyclic);
            ensure!(!cyclic || settled(m, self.saved[i]), "{CYCLIC}");
            let head = m.w_axis;
            // A constraint that converts through this bone sees it as
            // BKE_pose_where_is_bone left it before solving the stack.
            pose[i] = m;
            for op in &self.ops[i] {
                let animated;
                let c = if let Some(&value) = values.get(&op.path) {
                    animated = Constraint {
                        influence: value.clamp(0.0, 1.0),
                        ..op.constraint.clone()
                    };
                    &animated
                } else {
                    &op.constraint
                };
                let ordered;
                let c = if c.euler_order == 0
                    && matches!(c.kind, 5 | 8)
                    && (1..=6).contains(&local[i].rotation_mode)
                {
                    ordered = Constraint {
                        euler_order: local[i].rotation_mode,
                        ..c.clone()
                    };
                    &ordered
                } else {
                    c
                };
                if c.influence == 0.0 {
                    continue;
                }
                ensure!(
                    !self.racy.contains(&(i, op.slot)),
                    "cyclic pose constraints"
                );
                let target = match op.target {
                    None => None,
                    Some(Target::Object(id)) => {
                        let obj = object(&id)?;
                        Some(match c.target_space {
                            0 => obj.world,
                            1 => obj.local,
                            2 => obj.world,
                            _ => bail!("invalid object target space"),
                        })
                    }
                    Some(Target::Bone(j)) => {
                        let mut t = pose[j];
                        t.w_axis += t.y_axis * (c.head_tail * bones[j].length);
                        if c.target_space == 6 {
                            let mut diff = inverse(Mat4::from_cols_array_2d(&b.rest))?
                                * Mat4::from_cols_array_2d(&bones[j].rest);
                            diff.w_axis = Vec4::W;
                            Some(diff * self.to_space(j, 1, t, &pose, world_inv)? * inverse(diff)?)
                        } else {
                            Some(self.to_space(j, c.target_space, t, &pose, world_inv)?)
                        }
                    }
                };
                let owner = self.to_space(i, c.owner_space, m, &pose, world_inv)?;
                let owner_rotation_order = if (1..=6).contains(&local[i].rotation_mode) {
                    local[i].rotation_mode
                } else {
                    1
                };
                let solution = if let Some(extra) = &op.extra {
                    let solved = extra
                        .evaluate(
                            &self.actions,
                            &constraints::rig_constraints::Owner {
                                name: &b.name,
                                rotation_mode: local[i].rotation_mode,
                                connected: b.flag & CONNECTED != 0,
                            },
                            owner,
                            target,
                        )
                        .with_context(|| format!("{}: {}", b.name, c.name))?;
                    if c.owner_space == 1 {
                        convert_local(&self.armature, i, &pose, solved, false)?
                    } else {
                        self.basis(i, c.owner_space, world_inv)? * solved
                    }
                } else if c.kind == ba_data_abi::blend::pose::CHILD_OF && target.is_some() {
                    // Child Of returns world space directly (SPACEONCE).
                    world_inv * constraints::child_of(c, owner, target, world)?
                } else {
                    let solved = constraints::evaluate_bone(
                        c,
                        owner,
                        target,
                        op.transform.as_ref(),
                        op.stretch.as_ref(),
                        owner_rotation_order,
                    )
                    .with_context(|| format!("{}: {}", b.name, c.name))?;
                    if c.owner_space == 1 {
                        convert_local(&self.armature, i, &pose, solved, false)?
                    } else {
                        self.basis(i, c.owner_space, world_inv)? * solved
                    }
                };
                // Influence is applied after converting back to world space.
                // Blending in local space is not equivalent with scaled parents.
                m = if c.influence < 1.0 {
                    world_inv
                        * constraints::interp_m4_m4m4(world * m, world * solution, c.influence)
                } else {
                    solution
                };
            }
            // BKE_pose_where_is_bone restores the head after solving the
            // constraint stack so translation cannot break a connected chain.
            if b.flag & CONNECTED != 0 {
                m.w_axis = head;
            }
            ensure!(m.is_finite(), "invalid pose matrix");
            ensure!(!cyclic || settled(m, self.saved[i]), "{CYCLIC}");
            pose[i] = m;
        }
        // A cyclic rig is only defined where the saved pose already is the
        // evaluated one: then no order of its constraints changes it.
        for (i, _) in settled_bones.iter().enumerate().filter(|(_, c)| **c) {
            ensure!(settled(pose[i], self.saved[i]), "{CYCLIC}");
        }
        Ok(pose)
    }
}
