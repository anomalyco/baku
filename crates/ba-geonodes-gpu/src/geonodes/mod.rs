//! Typed geometry DAG. Node ids index the node array; forward references are
//! legal. Compilation validates all links before allocating device resources.
mod density;
mod face_points;
pub use density::*;
pub use face_points::{FacePoint, face_points};
mod field;
mod instances;
mod primitives;
mod scatter;
mod transform;
mod weld;

pub use field::*;
pub use instances::*;
pub use primitives::*;
pub use scatter::*;
pub use transform::*;
pub use weld::*;

use crate::{Engine, Mat4, Mesh, Modifier, Result, Solidify, Subsurf, Vec3, anyhow, bail, ensure};
use std::collections::VecDeque;

pub type NodeId = usize;
#[derive(Clone)]
pub enum Node {
    Input(Mesh),
    MeshPrimitive(MeshPrimitive),
    Modifier {
        input: NodeId,
        modifier: Modifier,
    },
    TransformGeometry {
        input: NodeId,
        transform: Mat4,
    },
    SetPosition {
        input: NodeId,
        position: FieldExpr,
        offset: FieldExpr,
        selection: FieldExpr,
    },
    SubdivideMesh {
        input: NodeId,
        levels: u32,
    },
    ExtrudeMesh {
        input: NodeId,
        offset: Vec3,
    },
    DistributePointsOnFaces {
        input: NodeId,
        settings: DistributePoints,
    },
    InstanceOnPoints {
        points: NodeId,
        prototype: NodeId,
        transform: Mat4,
    },
    RealizeInstances {
        input: NodeId,
    },
    JoinGeometry(Vec<NodeId>),
    MergeByDistance {
        input: NodeId,
        distance: f32,
    },
    SetShadeSmooth {
        input: NodeId,
        smooth: bool,
    },
    SetMaterial {
        input: NodeId,
        material: u32,
    },
}
#[derive(Clone)]
pub enum SocketValue {
    Mesh(Mesh),
    Instances(Instances),
}

impl SocketValue {
    pub fn mesh(&self) -> Result<&Mesh> {
        match self {
            Self::Mesh(m) => Ok(m),
            _ => bail!("mesh socket required"),
        }
    }
}
#[derive(Clone, Default)]
pub struct NodeGraph {
    pub nodes: Vec<Node>,
    pub output: NodeId,
}

impl Node {
    fn inputs(&self) -> Vec<NodeId> {
        match self {
            Self::Input(_) | Self::MeshPrimitive(_) => vec![],
            Self::InstanceOnPoints {
                points, prototype, ..
            } => vec![*points, *prototype],
            Self::JoinGeometry(ids) => ids.clone(),
            Self::Modifier { input, .. }
            | Self::TransformGeometry { input, .. }
            | Self::SetPosition { input, .. }
            | Self::SubdivideMesh { input, .. }
            | Self::ExtrudeMesh { input, .. }
            | Self::DistributePointsOnFaces { input, .. }
            | Self::RealizeInstances { input }
            | Self::MergeByDistance { input, .. }
            | Self::SetShadeSmooth { input, .. }
            | Self::SetMaterial { input, .. } => vec![*input],
        }
    }
    fn needs_host(&self, terminal: bool) -> bool {
        match self {
            Self::Modifier { modifier, .. } => modifier.needs_host(),
            Self::DistributePointsOnFaces { settings, .. } => {
                !terminal && settings.min_distance > 0.0
            }
            Self::MergeByDistance { .. } => !terminal,
            _ => false,
        }
    }
    fn run(&self, e: &Engine, values: &[Option<SocketValue>]) -> Result<SocketValue> {
        let get = |id: usize| {
            values
                .get(id)
                .and_then(Option::as_ref)
                .ok_or_else(|| anyhow!("missing socket {id}"))
        };
        let mesh = |id| -> Result<Mesh> { get(id)?.mesh()?.resident(e) };
        Ok(SocketValue::Mesh(match self {
            Self::Input(m) => m.resident(e)?,
            Self::MeshPrimitive(p) => p.build(e)?,
            Self::Modifier { input, modifier } => modifier.apply(e, &mesh(*input)?)?,
            Self::TransformGeometry {
                input,
                transform: matrix,
            } => transform(e, &mesh(*input)?, *matrix)?,
            Self::SetPosition {
                input,
                position,
                offset,
                selection,
            } => set_position(e, &mesh(*input)?, position, offset, selection)?,
            Self::SubdivideMesh { input, levels } => Subsurf {
                levels: *levels,
                simple: true,
            }
            .apply(e, &mesh(*input)?)?,
            Self::ExtrudeMesh { input, offset } => Solidify::extrude(e, &mesh(*input)?, *offset)?,
            Self::DistributePointsOnFaces { input, settings } => {
                settings.apply(e, &mesh(*input)?)?
            }
            Self::InstanceOnPoints {
                points,
                prototype,
                transform,
            } => {
                return Ok(SocketValue::Instances(instance_on_points(
                    e,
                    &mesh(*points)?,
                    &mesh(*prototype)?,
                    *transform,
                )?));
            }
            Self::RealizeInstances { input } => {
                let SocketValue::Instances(instances) = get(*input)? else {
                    bail!("expected instance socket")
                };
                realize(e, instances)?
            }
            Self::JoinGeometry(inputs) => join(
                e,
                &inputs
                    .iter()
                    .copied()
                    .map(mesh)
                    .collect::<Result<Vec<_>>>()?,
            )?,
            Self::MergeByDistance { input, distance } => {
                merge_by_distance(e, &mesh(*input)?, *distance)?
            }
            Self::SetShadeSmooth { input, smooth } => {
                let mut m = mesh(*input)?;
                m.smooth = e.filled(m.topology.face_count(), u32::from(*smooth))?;
                m
            }
            Self::SetMaterial { input, material } => {
                let mut m = mesh(*input)?;
                m.materials = e.filled(m.topology.face_count(), *material)?;
                m
            }
        }))
    }
}

/// A validated execution schedule, reusable across frames.
pub struct Plan<'a> {
    graph: &'a NodeGraph,
    order: Vec<NodeId>,
    host: Vec<bool>,
    users: Vec<usize>,
}

impl NodeGraph {
    pub fn compile(&self) -> Result<Plan<'_>> {
        let n = self.nodes.len();
        ensure!(self.output < n, "invalid output");
        let mut children = vec![Vec::new(); n];
        let mut pending = vec![0; n];
        let mut ready = VecDeque::new();
        for (id, node) in self.nodes.iter().enumerate() {
            ensure!(
                !matches!(node,Node::JoinGeometry(v) if v.is_empty()),
                "no join inputs"
            );
            for src in node.inputs() {
                ensure!(src < n, "invalid link {src} -> {id}");
                ensure!(
                    matches!(node, Node::RealizeInstances { .. })
                        == matches!(self.nodes[src], Node::InstanceOnPoints { .. }),
                    "socket type mismatch {src} -> {id}"
                );
                children[src].push(id);
                pending[id] += 1;
            }
            if pending[id] == 0 {
                ready.push_back(id)
            }
        }
        let mut order = Vec::with_capacity(n);
        while let Some(id) = ready.pop_front() {
            order.push(id);
            for &child in &children[id] {
                pending[child] -= 1;
                if pending[child] == 0 {
                    ready.push_back(child)
                }
            }
        }
        ensure!(order.len() == n, "cyclic node graph");
        let mut users = vec![0; n];
        let mut host = vec![false; n];
        users[self.output] = 1;
        for &id in order.iter().rev() {
            if users[id] == 0 {
                continue;
            }
            host[id] |= self.nodes[id].needs_host(id == self.output);
            for src in self.nodes[id].inputs() {
                users[src] += 1;
                host[src] |= host[id];
            }
        }
        order.retain(|&id| users[id] > 0);
        Ok(Plan {
            graph: self,
            order,
            host,
            users,
        })
    }
    pub fn evaluate(&self, e: &Engine) -> Result<SocketValue> {
        self.compile()?.evaluate(e)
    }
}

impl Plan<'_> {
    pub fn host_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.order.iter().copied().filter(|&id| self.host[id])
    }
    pub fn evaluate(&self, e: &Engine) -> Result<SocketValue> {
        let cpu = Engine::cpu();
        let mut values = vec![None; self.graph.nodes.len()];
        let mut users = self.users.clone();
        for &id in &self.order {
            let node = &self.graph.nodes[id];
            let backend = if self.host[id] { &cpu } else { e };
            values[id] = Some(node.run(backend, &values)?);
            for src in node.inputs() {
                users[src] -= 1;
                if users[src] == 0 {
                    values[src] = None;
                }
            }
        }
        let value = values[self.graph.output]
            .take()
            .ok_or_else(|| anyhow!("missing output"))?;
        if let SocketValue::Mesh(m) = value {
            return Ok(SocketValue::Mesh(m.resident(e)?));
        }
        Ok(value)
    }
}
