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

use anyhow::{Result, anyhow, ensure};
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
            ensure!(face.len() >= 3, "invalid face with fewer than 3 corners");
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
        ensure!(frames >= 1, "invalid frame count");
        let min_bytes = if mode == Mode::Resident { 16 } else { 64 };
        let check_size = |n: usize| -> Result<()> {
            let bytes = (n as u64)
                .checked_mul(min_bytes)
                .and_then(|b| b.checked_mul(frames as u64))
                .ok_or_else(|| anyhow!("vertex batch size overflow"))?;
            ensure!(bytes <= budget, "vertex batch exceeds VRAM budget");
            Ok(())
        };
        check_size(mesh.positions.len())?;
        mesh.validate()?;
        let mut topology = None;
        let mut passes = Vec::new();
        let mut weighted = None;
        let mut storage = 0_u64;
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
                        topology.is_none() && (1..=11).contains(levels),
                        "expected one level 1-11 Subsurf"
                    );
                    let mut corners = 0usize;
                    for face in &current.faces {
                        corners = corners
                            .checked_add(face.len())
                            .ok_or_else(|| anyhow!("Subsurf corner count overflow"))?;
                    }
                    let mut estimated = current
                        .positions
                        .len()
                        .checked_add(current.edges.len())
                        .and_then(|v| v.checked_add(current.faces.len()))
                        .ok_or_else(|| anyhow!("Subsurf topology size overflow"))?;
                    for i in 0..*levels - 1 {
                        let layer = 4usize
                            .checked_pow(i)
                            .and_then(|p| p.checked_mul(corners))
                            .and_then(|v| v.checked_mul(3))
                            .ok_or_else(|| anyhow!("Subsurf topology size overflow"))?;
                        estimated = estimated
                            .checked_add(layer)
                            .ok_or_else(|| anyhow!("Subsurf topology size overflow"))?;
                    }
                    let refined_corners = 4usize
                        .checked_pow(*levels - 1)
                        .and_then(|p| corners.checked_mul(p))
                        .ok_or_else(|| anyhow!("Subsurf corner count overflow"))?;
                    check_size(estimated.max(refined_corners))?;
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
                    ensure!(factor.is_finite(), "invalid smoothing parameters");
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
                let bytes = (pass.data.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("modifier stack storage overflow"))?;
                storage = storage
                    .checked_add(bytes)
                    .ok_or_else(|| anyhow!("modifier stack storage overflow"))?;
                ensure!(
                    storage <= budget,
                    "modifier stack exceeds storage budget"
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

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> Mesh {
        Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            faces: vec![vec![0, 1, 2, 3]],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
        }
    }

    #[test]
    fn plan_accepts_long_batches_high_subdiv_and_many_smooth_iterations() {
        let mesh = quad();
        let budget = 64 << 20;
        let long = Plan::compile(&mesh, &[], Mode::Batch(300), budget).unwrap();
        assert_eq!(long.mode.frames(), 300);
        let subdiv = Plan::compile(
            &mesh,
            &[Modifier::Subsurf {
                levels: 4,
                keep_corners: false,
                limit: false,
            }],
            Mode::Batch(1),
            budget,
        )
        .unwrap();
        let topology = subdiv.topology.as_ref().unwrap();
        assert_eq!(topology.faces.len(), 256);
        let smooth = Plan::compile(
            &mesh,
            &[Modifier::Smooth {
                factor: 0.5,
                iterations: 1500,
                axes: [true; 3],
                corrective: false,
                only_smooth: false,
            }],
            Mode::Batch(1),
            budget,
        )
        .unwrap();
        // 1500 smooth repeats plus the terminal normal pass in Batch mode.
        assert_eq!(
            smooth.passes.iter().map(|p| p.repeats).sum::<usize>(),
            1501
        );
        assert!(
            Plan::compile(
                &mesh,
                &[Modifier::Subsurf {
                    levels: 12,
                    keep_corners: false,
                    limit: false,
                }],
                Mode::Batch(1),
                budget,
            )
            .is_err()
        );
    }

    #[test]
    fn plan_accepts_large_faces_and_high_valence_weighted_fans() {
        let budget = 64 << 20;
        let n = 1025u32;
        let positions = (0..n)
            .map(|i| {
                let a = i as f32 * std::f32::consts::TAU / n as f32;
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let faces = vec![(0..n).collect()];
        let edges = (0..n).map(|i| [i, (i + 1) % n]).collect();
        let polygon = Mesh {
            positions,
            faces,
            edges,
        };
        Plan::compile(&polygon, &[], Mode::Batch(1), budget).unwrap();

        let fan_n = 300u32;
        let mut positions = vec![[0.0, 0.0, 0.0]];
        for i in 0..fan_n {
            let a = i as f32 * std::f32::consts::TAU / fan_n as f32;
            positions.push([a.cos(), a.sin(), 0.0]);
        }
        let mut faces = Vec::new();
        let mut edges = Vec::new();
        for i in 0..fan_n {
            let a = i + 1;
            let b = (i + 1) % fan_n + 1;
            faces.push(vec![0, a, b]);
            edges.push([0, a]);
            edges.push([a, b]);
        }
        let fan = Mesh {
            positions,
            faces,
            edges,
        };
        Plan::compile(
            &fan,
            &[Modifier::WeightedNormal {
                weight: 50,
                threshold: 0.01,
                mode: 0,
            }],
            Mode::Batch(1),
            budget,
        )
        .unwrap();
    }
}
