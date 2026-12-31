//! Evaluation order for poses whose constraints form a dependency cycle.
//!
//! Blender builds one operation per bone stage
//! (`deg_builder_relations_rig.cc`), flags the relation that closes each
//! cycle (`deg_builder_cycle.cc`) and evaluates what is left. A bone read
//! before its own evaluation still holds the matrix saved in the file.
//! Which relation gets flagged depends on where Blender's traversal enters
//! the pose, so a cyclic pose is only defined where that choice cannot
//! matter: every bone on a cycle has to keep its saved matrix through all
//! of its evaluation stages. A pose with an IK solver is not ordered here.
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::{Value, pose::Pose, rig::Armature};
use glam::Mat4;
use std::collections::{HashMap, VecDeque};

const IK: i32 = 3;
const FOLLOW_PATH: i32 = 4;
const CLAMP_TO: i32 = 18;
const SPLINE_IK: i32 = 22;
const FOLLOW_TRACK: i32 = 26;
const TRANSFORM_CACHE: i32 = 29;
const ARMATURE: i32 = 30;
const CONSTRAINT_DISABLE: i32 = 1 << 2;
const CONSTRAINT_BBONE_SHAPE: i32 = 1 << 10;
const CUSTOM_SPACE: i32 = 5;

/// Target of one constraint as the relation builder sees it. Muted and
/// disabled constraints are included: nothing removes a target relation.
#[derive(Clone, Default)]
pub struct Link {
    /// Bone of the same armature named by the target, if any.
    pub bone: Option<String>,
}

/// Saved pose state, per channel in `bPose.chanbase` order.
#[derive(Default)]
pub struct Saved {
    /// `bPoseChannel.pose_mat`.
    pub matrices: Vec<Mat4>,
    /// One entry per constraint of the channel.
    pub links: Vec<Vec<Link>>,
}

impl Saved {
    /// `own` tells whether a serialized object address is the armature
    /// object that owns `pose`.
    pub fn read(owner: Value<'_>, pose: &Pose, own: impl Fn(u64) -> bool) -> Result<Self> {
        let raw = owner.follow("pose").context("missing pose block")?;
        let channels: Vec<_> = raw.list("chanbase").collect();
        ensure!(
            channels.len() == pose.channels.len(),
            "pose channel list mismatch"
        );
        let mut saved = Self::default();
        for (raw, channel) in channels.into_iter().zip(&pose.channels) {
            ensure!(
                raw.string("name") == channel.name,
                "pose channel order mismatch"
            );
            let matrix = Mat4::from_cols_array(&raw.floats("pose_mat"));
            ensure!(
                matrix.is_finite(),
                "non-finite saved pose channel {}",
                channel.name
            );
            saved.matrices.push(matrix);
            let constraints: Vec<_> = raw.list("constraints").collect();
            ensure!(
                constraints.len() == channel.constraints.len(),
                "constraint list mismatch for {}",
                channel.name
            );
            let link = |raw: Value<'_>| {
                let data = raw.follow("data")?;
                let name = data.string("subtarget");
                (own(data.ptr("tar")) && !name.is_empty()).then(|| name.to_owned())
            };
            saved.links.push(
                constraints
                    .into_iter()
                    .map(|raw| Link { bone: link(raw) })
                    .collect(),
            );
        }
        Ok(saved)
    }
}

struct Relation {
    to: usize,
    godmode: bool,
    cyclic: bool,
}

#[derive(Default)]
struct Graph {
    relations: Vec<Relation>,
    /// Relation indices per source operation, in creation order.
    out: Vec<Vec<usize>>,
}

impl Graph {
    fn add(&mut self, from: usize, to: usize, godmode: bool) {
        self.out[from].push(self.relations.len());
        self.relations.push(Relation {
            to,
            godmode,
            cyclic: false,
        });
    }

    /// The walk of `deg_graph_detect_cycles`, entered through the pose's
    /// first operation: what it leaves has an order.
    fn break_cycles(&mut self, entry: usize) {
        #[derive(Clone, Copy, PartialEq)]
        enum State {
            New,
            Stacked,
            Done,
        }
        let mut state = vec![State::New; self.out.len()];
        let mut visited = vec![0usize; self.out.len()];
        // (operation, relation it was reached by)
        let mut stack = vec![(entry, usize::MAX)];
        state[entry] = State::Stacked;
        while let Some(&(node, _)) = stack.last() {
            let mut descended = false;
            for i in visited[node]..self.out[node].len() {
                let relation = self.out[node][i];
                let to = self.relations[relation].to;
                match state[to] {
                    State::Stacked => {
                        let mut victim = relation;
                        if self.relations[relation].godmode {
                            for &(current, via) in stack.iter().rev() {
                                if current == to {
                                    break;
                                }
                                if !self.relations[via].godmode {
                                    victim = via;
                                    break;
                                }
                            }
                        }
                        self.relations[victim].cyclic = true;
                    }
                    State::New => {
                        stack.push((to, relation));
                        state[to] = State::Stacked;
                        visited[node] = i;
                        descended = true;
                        break;
                    }
                    State::Done => {}
                }
            }
            if !descended {
                state[node] = State::Done;
                stack.pop();
            }
        }
    }
}

impl Graph {
    /// Operations that reach themselves: Tarjan's strongly connected
    /// components with more than one operation, and self relations.
    fn cycle_members(&self) -> Vec<usize> {
        const NONE: usize = usize::MAX;
        let count = self.out.len();
        let mut index = vec![NONE; count];
        let mut low = vec![0usize; count];
        let mut on_stack = vec![false; count];
        let mut stack = Vec::new();
        let mut members = Vec::new();
        let mut next = 0usize;
        // (operation, next outgoing relation to look at)
        let mut walk: Vec<(usize, usize)> = Vec::new();
        for start in 0..count {
            if index[start] != NONE {
                continue;
            }
            walk.push((start, 0));
            while let Some(&(node, at)) = walk.last() {
                if at == 0 {
                    index[node] = next;
                    low[node] = next;
                    next += 1;
                    stack.push(node);
                    on_stack[node] = true;
                }
                if let Some(&relation) = self.out[node].get(at) {
                    if let Some(top) = walk.last_mut() {
                        top.1 += 1;
                    }
                    let to = self.relations[relation].to;
                    if index[to] == NONE {
                        walk.push((to, 0));
                    } else if on_stack[to] {
                        low[node] = low[node].min(index[to]);
                    }
                    continue;
                }
                walk.pop();
                if let Some(&(parent, _)) = walk.last() {
                    low[parent] = low[parent].min(low[node]);
                }
                if low[node] != index[node] {
                    continue;
                }
                let first = members.len();
                while let Some(member) = stack.pop() {
                    on_stack[member] = false;
                    members.push(member);
                    if member == node {
                        break;
                    }
                }
                let own = self.out[node]
                    .iter()
                    .any(|&relation| self.relations[relation].to == node);
                if members.len() - first == 1 && !own {
                    members.truncate(first);
                }
            }
        }
        members
    }
}

pub(crate) struct Order {
    /// Bone evaluations in an order that keeps every unflagged relation.
    pub steps: Vec<usize>,
    /// (bone, constraint) pairs that read a target Blender's scheduler may
    /// run on either side of the read. Their result is not defined.
    pub racy: Vec<(usize, usize)>,
    /// Per bone: one of its operations lies on a dependency cycle, so any
    /// relation around it may be the flagged one.
    pub settled: Vec<bool>,
}

/// Blender's relations of a pose: an order of its bones, and the bones
/// that lie on a dependency cycle.
pub(crate) fn schedule(
    armature: &Armature,
    pose: &Pose,
    names: &HashMap<String, usize>,
    saved: &Saved,
) -> Result<Order> {
    const CYCLIC: &str = "cyclic pose constraints";
    let n = armature.bones.len();
    ensure!(
        pose.channels.len() == n && saved.links.len() == n,
        "{CYCLIC}"
    );
    let bone_of: Vec<usize> = pose
        .channels
        .iter()
        .map(|c| names.get(&c.name).copied().context(CYCLIC))
        .collect::<Result<_>>()?;
    let index = |name: &str| names.get(name).copied();
    // Operations: four pose level ones and five per bone.
    const INIT: usize = 0;
    const INIT_IK: usize = 1;
    const CLEANUP: usize = 2;
    const DONE: usize = 3;
    let local = |b: usize| 4 + 5 * b;
    let parent = |b: usize| 5 + 5 * b;
    let constraints = |b: usize| 6 + 5 * b;
    let ready = |b: usize| 7 + 5 * b;
    let done = |b: usize| 8 + 5 * b;
    let mut graph = Graph::default();
    graph.out.resize_with(4 + 5 * n, Vec::new);
    graph.add(INIT, INIT_IK, false);
    graph.add(INIT_IK, DONE, false);
    graph.add(INIT_IK, CLEANUP, false);
    for (channel, (pchan, links)) in pose.channels.iter().zip(&saved.links).enumerate() {
        let b = bone_of[channel];
        for c in &pchan.constraints {
            // Only `CONSTRAINT_DISABLE` keeps an IK constraint from adding
            // its solver (`build_ik_pose`), muted or not.
            ensure!(
                c.kind != SPLINE_IK
                    && c.kind != ARMATURE
                    && (c.kind != IK || c.flags & CONSTRAINT_DISABLE != 0)
                    && c.flags & CONSTRAINT_BBONE_SHAPE == 0
                    && c.owner_space != CUSTOM_SPACE
                    && c.target_space != CUSTOM_SPACE,
                "{CYCLIC}"
            );
        }
        graph.add(INIT, local(b), true);
        graph.add(local(b), parent(b), false);
        if let Some(p) = armature.bones[b].parent {
            graph.add(done(p), parent(b), false);
        }
        if pchan.constraints.is_empty() {
            graph.add(parent(b), ready(b), false);
        } else {
            for (c, link) in pchan.constraints.iter().zip(links) {
                if matches!(c.kind, IK | FOLLOW_PATH | CLAMP_TO)
                    || (FOLLOW_TRACK..=TRANSFORM_CACHE).contains(&c.kind)
                {
                    continue;
                }
                if let Some(name) = &link.bone {
                    graph.add(done(index(name).context(CYCLIC)?), constraints(b), false);
                }
            }
            graph.add(parent(b), constraints(b), false);
            graph.add(local(b), constraints(b), false);
            graph.add(constraints(b), ready(b), false);
        }
        graph.add(ready(b), done(b), false);
        graph.add(done(b), DONE, false);
        graph.add(done(b), CLEANUP, false);
        graph.add(ready(b), CLEANUP, false);
    }
    graph.break_cycles(INIT);

    // The scheduler runs an operation once every kept relation into it is
    // done. Kahn's order over those relations is one such run.
    let count = graph.out.len();
    let mut pending = vec![0usize; count];
    for relation in graph.relations.iter().filter(|r| !r.cyclic) {
        pending[relation.to] += 1;
    }
    let mut queue: VecDeque<usize> = (0..count).filter(|&i| pending[i] == 0).collect();
    let mut order = Vec::with_capacity(count);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        for &relation in &graph.out[node] {
            let relation = &graph.relations[relation];
            if relation.cyclic {
                continue;
            }
            pending[relation.to] -= 1;
            if pending[relation.to] == 0 {
                queue.push_back(relation.to);
            }
        }
    }
    ensure!(order.len() == count, "{CYCLIC}");
    let has_constraints: Vec<bool> = {
        let mut flags = vec![false; n];
        for (channel, pchan) in pose.channels.iter().enumerate() {
            flags[bone_of[channel]] = !pchan.constraints.is_empty();
        }
        flags
    };
    // A dropped relation leaves a read without an order. Accept it when the
    // kept relations still put the writer of the value on one side.
    let reach = |from: usize, to: usize| {
        let mut seen = vec![false; count];
        let mut walk = vec![from];
        seen[from] = true;
        while let Some(node) = walk.pop() {
            if node == to {
                return true;
            }
            for &next in &graph.out[node] {
                let next = &graph.relations[next];
                if !next.cyclic && !seen[next.to] {
                    seen[next.to] = true;
                    walk.push(next.to);
                }
            }
        }
        false
    };
    let ordered = |reader: usize, bone: usize| {
        let writer = if has_constraints[bone] {
            constraints(bone)
        } else {
            parent(bone)
        };
        writer == reader || reach(writer, reader) || reach(reader, writer)
    };
    let channel_of: HashMap<usize, usize> =
        bone_of.iter().enumerate().map(|(c, &b)| (b, c)).collect();
    let mut racy = Vec::new();
    for (from, relations) in graph.out.iter().enumerate() {
        for &relation in relations {
            let relation = &graph.relations[relation];
            if !relation.cyclic {
                continue;
            }
            ensure!(from >= 4 && relation.to >= 4, "{CYCLIC}");
            // The bone whose evaluation loses its order, and the one it reads.
            let (read, bone) = ((from - 4) / 5, (relation.to - 4) / 5);
            ensure!(
                from >= ready(read)
                    && (relation.to == parent(bone) || relation.to == constraints(bone)),
                "{CYCLIC}"
            );
            let reader = relation.to;
            if armature.bones[bone].parent == Some(read) {
                ensure!(
                    relation.to != parent(bone) && ordered(reader, read),
                    "{CYCLIC}"
                );
            }
            let channel = channel_of[&bone];
            for (slot, link) in saved.links[channel].iter().enumerate() {
                if pose.channels[channel].constraints[slot].kind == IK {
                    continue;
                }
                let target = link.bone.as_deref().and_then(index);
                if target == Some(read) && !ordered(reader, read) {
                    racy.push((bone, slot));
                }
            }
        }
    }

    let mut steps = Vec::new();
    for node in order.into_iter().filter(|&node| node >= 4) {
        let bone = (node - 4) / 5;
        let stage = (node - 4) % 5;
        let evaluates = if has_constraints[bone] {
            stage == 2
        } else {
            stage == 1
        };
        if evaluates {
            steps.push(bone);
        }
    }
    let mut settled = vec![false; n];
    for node in graph.cycle_members().into_iter().filter(|&node| node >= 4) {
        settled[(node - 4) / 5] = true;
    }
    Ok(Order {
        steps,
        racy,
        settled,
    })
}
