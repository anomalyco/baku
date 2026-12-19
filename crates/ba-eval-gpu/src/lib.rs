//! Headless, object-local modifier evaluation. A compiled stack owns its
//! topology, sparse tables and GPU buffers. Animated poses are frame-major;
//! intermediate coordinates never cross the device boundary.
mod armature;
mod gpu;
pub use gpu::release_idle;
mod normals;
mod overlap;
pub use overlap::{GPU_MIN_BOUNDS, cpu_pairs, overlap_pairs};
mod resident;
mod shrink;
mod space;
pub use space::TargetSpace;
mod smooth;
mod subdiv;

use anyhow::{Result, ensure};
use glam::Mat4;
use std::collections::HashSet;

pub use resident::{Pose, Resident};

pub const DEFAULT_BUDGET: u64 = 512 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
    /// In Blender order and orientation, including loose edges.
    pub edges: Vec<[u32; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Modifier {
    Armature {
        weights: Vec<Vec<(u32, f32)>>,
        poses: Vec<Vec<Mat4>>,
        /// One rig-to-mesh transform per pose, or empty for mesh-local palettes.
        rig_to_mesh: Vec<Mat4>,
        preserve_volume: bool,
    },
    Subsurf {
        levels: u32,
        keep_corners: bool,
        limit: bool,
    },
    Displace {
        axis: Option<[f32; 3]>,
        distance: f32,
    },
    Shrinkwrap {
        triangles: Vec<[[f32; 3]; 3]>,
        offset: f32,
    },
    Smooth {
        factor: f32,
        iterations: u32,
        axes: [bool; 3],
        corrective: bool,
        only_smooth: bool,
    },
    /// Terminal smooth-fan normals. Modes: area (0), angle (1), product (2).
    WeightedNormal {
        weight: u32,
        threshold: f32,
        mode: u32,
    },
}

#[derive(Debug)]
pub struct Output {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
    pub adapter: String,
}

struct Pass {
    shader: &'static str,
    data: Vec<u32>,
    count: usize,
    repeats: usize,
}

impl Mesh {
    fn validate(&self) -> Result<()> {
        let n = self.positions.len();
        ensure!(
            n > 0 && self.positions.as_flattened().iter().all(|x| x.is_finite()),
            "empty or non-finite mesh"
        );
        let mut edges = HashSet::with_capacity(self.edges.len());
        for &[a, b] in &self.edges {
            ensure!(
                a != b && (a.max(b) as usize) < n && edges.insert((a.min(b), a.max(b))),
                "invalid or duplicate edge"
            );
        }
        for face in &self.faces {
            ensure!(
                (3..=1024).contains(&face.len()),
                "invalid or oversized face"
            );
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                ensure!(edges.contains(&(a.min(b), a.max(b))), "missing face edge");
            }
        }
        Ok(())
    }
}

/// Compile once per topology and pose batch, then replay without reuploading
/// static data. `budget` covers requested device buffers, including staging.
pub struct Evaluator {
    batch: gpu::Batch,
    faces: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Batch(usize),
    Resident,
}

impl Mode {
    fn frames(self) -> usize {
        match self {
            Self::Batch(frames) => frames,
            Self::Resident => 1,
        }
    }
}

struct Plan {
    mode: Mode,
    topology: Option<Mesh>,
    passes: Vec<Pass>,
    streams: resident::Streams,
}

impl Plan {
    fn compile(mesh: &Mesh, stack: &[Modifier], mode: Mode, budget: u64) -> Result<Self> {
        let frames = mode.frames();
        let mut streams = resident::Streams::default();
        ensure!(
            (1..=256).contains(&frames) && stack.len() <= 64,
            "invalid frame or modifier count"
        );
        let min_bytes = if mode == Mode::Resident { 16 } else { 64 };
        let check_size = |n: usize| -> Result<()> {
            ensure!(
                n <= (128 << 20) / 16 / frames && (n as u64) * min_bytes * frames as u64 <= budget,
                "vertex batch exceeds storage or VRAM budget"
            );
            Ok(())
        };
        check_size(mesh.positions.len())?;
        mesh.validate()?;
        let mut topology = None;
        let mut passes = Vec::new();
        let mut weighted = None;
        let mut storage = 0_u64;
        let mut dispatches = 0;
        for modifier in stack {
            ensure!(weighted.is_none(), "weighted normals must be last");
            let current = topology.as_ref().unwrap_or(mesh);
            let first = passes.len();
            match modifier {
                Modifier::Armature {
                    weights,
                    poses,
                    rig_to_mesh,
                    preserve_volume,
                } => {
                    ensure!(
                        poses.len() == frames,
                        "one armature palette per frame required"
                    );
                    let mut pass = armature::build(current, weights, poses, *preserve_volume)?;
                    if mode == Mode::Resident {
                        streams.armature(first, &mut pass, rig_to_mesh)?;
                    } else {
                        armature::bind_spaces(&mut pass, rig_to_mesh)?;
                    }
                    passes.push(pass);
                }
                Modifier::Subsurf {
                    levels,
                    keep_corners,
                    limit,
                } => {
                    ensure!(
                        topology.is_none() && (1..=3).contains(levels),
                        "expected one level 1-3 Subsurf"
                    );
                    let corners: usize = current.faces.iter().map(Vec::len).sum();
                    check_size(
                        current.positions.len()
                            + current.edges.len()
                            + current.faces.len()
                            + (0..levels - 1)
                                .map(|i| corners * 3 * 4usize.pow(i))
                                .sum::<usize>(),
                    )?;
                    ensure!(
                        corners * 4usize.pow(levels - 1) <= 1_000_000,
                        "Subsurf exceeds topology work budget"
                    );
                    let (pass, next) = subdiv::build(current, *levels, *keep_corners, *limit)?;
                    check_size(next.positions.len())?;
                    topology = Some(next);
                    passes.push(pass);
                }
                Modifier::Displace { axis, distance } => {
                    ensure!(distance.is_finite(), "non-finite displacement");
                    passes.push(if let Some(axis) = axis {
                        ensure!(axis.iter().all(|x|x.is_finite()), "non-finite axis");
                        Pass {
                            shader: "fn evaluate(i:u32, frame:u32, base:u32)->vec3<f32> { return point(base,i) + vec3<f32>(f(0u),f(1u),f(2u)); }",
                            data: axis.iter().map(|x| (x*distance).to_bits()).collect(),
                            count: current.positions.len(), repeats: 1
                        }
                    } else {
                        normals::displace(current,*distance)?
                    });
                }
                Modifier::Shrinkwrap { triangles, offset } => {
                    let mut pass = shrink::build(current, triangles, *offset)?;
                    if mode == Mode::Resident {
                        streams.target(first, &mut pass)?;
                    }
                    passes.push(pass);
                }
                Modifier::Smooth {
                    factor,
                    iterations,
                    axes,
                    corrective,
                    only_smooth,
                } => {
                    ensure!(
                        *iterations <= 1024 && factor.is_finite(),
                        "invalid smoothing parameters"
                    );
                    ensure!(
                        !corrective || *only_smooth || topology.is_none(),
                        "corrective rest mesh changes topology"
                    );
                    passes.extend(smooth::build(
                        current,
                        *factor,
                        *iterations,
                        *axes,
                        *corrective,
                        *only_smooth,
                    )?);
                }
                Modifier::WeightedNormal {
                    weight,
                    threshold,
                    mode,
                } => weighted = Some((*weight, *threshold, *mode)),
            }
            for pass in &passes[first..] {
                storage += pass.data.len() as u64 * 4;
                dispatches += pass.repeats;
                ensure!(
                    storage <= budget && dispatches <= 2048,
                    "modifier stack exceeds storage or dispatch budget"
                );
            }
        }
        if mode == Mode::Resident {
            if let Some((weight, threshold, kind)) = weighted {
                normals::validate_weighted(weight, threshold, kind)?;
            }
        } else {
            let current = topology.as_ref().unwrap_or(mesh);
            passes.push(normals::build(current, weighted)?);
        }
        Ok(Plan {
            mode,
            topology,
            passes,
            streams,
        })
    }
}

impl Evaluator {
    pub fn new(mesh: &Mesh, stack: &[Modifier], frames: usize, budget: u64) -> Result<Self> {
        let plan = Plan::compile(mesh, stack, Mode::Batch(frames), budget)?;
        let batch = gpu::Batch::new(&mesh.positions, &plan, budget)?;
        Ok(Self {
            batch,
            faces: plan
                .topology
                .map_or_else(|| mesh.faces.clone(), |m| m.faces),
        })
    }

    pub fn run(&mut self) -> Result<Output> {
        self.execute(None)
    }

    /// Evaluate one zero-based pose from a compiled batch, for scrubbing.
    pub fn run_frame(&mut self, frame: u32) -> Result<Output> {
        self.execute(Some(frame))
    }

    fn execute(&mut self, frame: Option<u32>) -> Result<Output> {
        let (positions, normals) = self.batch.run(frame)?;
        Ok(Output {
            positions,
            normals,
            faces: self.faces.clone(),
            adapter: self.batch.adapter.clone(),
        })
    }
}

pub fn evaluate(mesh: &Mesh, stack: &[Modifier], frames: usize, budget: u64) -> Result<Output> {
    Evaluator::new(mesh, stack, frames, budget)?.run()
}
