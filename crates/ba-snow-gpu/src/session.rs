//! A complete snow shot: cover, loose volumes, snowfall, wind and powder.
use std::sync::Arc;

use bytemuck::Zeroable;
use glam::Vec3;

use crate::{
    SnowConfig, SnowError, SnowFrame, SnowParticle, SnowResult, SnowSolver, SnowStats,
    SnowVramStats,
    air::{AirField, PowderConfig, SnowfallConfig, WindConfig},
    cover::{CoverConfig, CoverSkirt, Receiver, sample_cover_with_skirt},
};
use ba_fluid_gpu::gpu_context::GpuContext;

/// World-space triangles that snow rests on or is shaped by.
#[derive(Debug, Clone, Default)]
pub struct Surface {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// False: only shields what lies beneath it.
    pub holds_snow: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Cover {
    pub surfaces: Vec<Surface>,
    pub config: CoverConfig,
}

/// Loose snow placed as a solid shape.
#[derive(Debug, Clone)]
pub enum VolumeShape {
    Box { min: [f32; 3], max: [f32; 3] },
    Ball { center: [f32; 3], radius: f32 },
    Mesh(Surface),
}

#[derive(Debug, Clone)]
pub struct Volume {
    pub shape: VolumeShape,
    pub velocity: [f32; 3],
    pub material: u32,
    /// Starts still and wakes on contact instead of falling at once.
    pub at_rest: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SnowSceneConfig {
    pub solver: SnowConfig,
    pub covers: Vec<Cover>,
    pub volumes: Vec<Volume>,
    pub wind: Option<WindConfig>,
    pub fall: Option<SnowfallConfig>,
    pub powder: Option<PowderConfig>,
}

impl Volume {
    fn sample_chunked(
        &self,
        spacing: f32,
        mut emit: impl FnMut(&[SnowParticle]) -> SnowResult<()>,
    ) -> SnowResult<()> {
        const BATCH: usize = 2_000_000;
        let (min, max) = match &self.shape {
            VolumeShape::Box { min, max } => (Vec3::from(*min), Vec3::from(*max)),
            VolumeShape::Ball { center, radius } => (
                Vec3::from(*center) - Vec3::splat(*radius),
                Vec3::from(*center) + Vec3::splat(*radius),
            ),
            VolumeShape::Mesh(s) => s.vertices.iter().map(|v| Vec3::from(*v)).fold(
                (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
                |(lo, hi), v| (lo.min(v), hi.max(v)),
            ),
        };
        let extent = max - min;
        if !extent.is_finite() || extent.min_element() <= 0.0 {
            return Err(SnowError::InvalidGeometry(
                "snow volume is empty or not finite".into(),
            ));
        }
        let sdf = match &self.shape {
            VolumeShape::Mesh(s) => Some(crate::sdf::MeshSdf::build(
                &s.vertices,
                &s.triangles,
                spacing,
                2.0 * spacing,
                0.0,
            )?),
            _ => None,
        };
        let n = (extent / spacing).ceil().as_uvec3();
        let est = (u64::from(n.x) * u64::from(n.y) * u64::from(n.z)).min(BATCH as u64) as usize;
        let mut out = Vec::with_capacity(est);
        let mut total = 0u64;
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    let p = min + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * spacing;
                    let inside = match &self.shape {
                        VolumeShape::Box { .. } => (max - p).min_element() > 0.0,
                        VolumeShape::Ball { center, radius } => {
                            p.distance((*center).into()) < *radius
                        }
                        VolumeShape::Mesh(_) => {
                            sdf.as_ref().is_some_and(|s| s.sample(p.to_array()) < 0.0)
                        }
                    };
                    if inside {
                        out.push(SnowParticle {
                            position: p.to_array(),
                            fill: 1.0,
                            velocity: self.velocity,
                            material: self.material,
                            overburden: if self.at_rest {
                                (max.z - p.z).max(0.0)
                            } else {
                                0.0
                            },
                            ..Zeroable::zeroed()
                        });
                        total += 1;
                        if out.len() >= BATCH {
                            emit(&out)?;
                            out.clear();
                        }
                    }
                }
            }
        }
        if total == 0 {
            return Err(SnowError::InvalidGeometry(format!(
                "snow volume is thinner than the {spacing} m particle pitch"
            )));
        }
        if !out.is_empty() {
            emit(&out)?;
        }
        Ok(())
    }
}

pub struct SnowSession {
    config: SnowSceneConfig,
    solver: SnowSolver,
    air: Option<AirField>,
    skirts: Vec<CoverSkirt>,
}

impl SnowSession {
    pub fn new(config: SnowSceneConfig) -> SnowResult<Self> {
        Self::with_context(GpuContext::acquire()?, config)
    }

    pub fn with_context(ctx: Arc<GpuContext>, config: SnowSceneConfig) -> SnowResult<Self> {
        let mut solver = SnowSolver::with_context(ctx, config.solver.clone())?;
        if config.wind.is_some() || config.fall.is_some() || config.powder.is_some() {
            solver.disable_tile_paging()?;
        }
        let spacing = config.solver.spacing();
        let mut skirts = Vec::new();
        for cover in &config.covers {
            let receivers: Vec<_> = cover
                .surfaces
                .iter()
                .map(|s| Receiver {
                    vertices: &s.vertices,
                    triangles: &s.triangles,
                    holds_snow: s.holds_snow,
                })
                .collect();
            let (particles, skirt) = sample_cover_with_skirt(&receivers, &cover.config, spacing)?;
            solver.add(&particles, true)?;
            if let Some(skirt) = skirt {
                skirts.push(skirt);
            }
        }
        for volume in &config.volumes {
            volume.sample_chunked(spacing, |chunk| solver.add(chunk, volume.at_rest))?;
        }
        let air = AirField::new(&mut solver, config.wind, config.fall, config.powder)?;
        Ok(Self {
            config,
            solver,
            air,
            skirts,
        })
    }

    /// Last completed frame; 0 before the first step.
    pub fn current_frame(&self) -> u32 {
        self.solver.frame()
    }

    pub fn config(&self) -> &SnowSceneConfig {
        &self.config
    }

    pub fn solver(&self) -> &SnowSolver {
        &self.solver
    }

    pub fn solver_mut(&mut self) -> &mut SnowSolver {
        &mut self.solver
    }

    /// Current GPU buffer bytes owned by the solver.
    pub fn vram_bytes(&self) -> u64 {
        self.solver.vram_bytes()
    }

    /// Detailed GPU/host memory breakdown of the solver.
    pub fn vram_stats(&self) -> SnowVramStats {
        self.solver.vram_stats()
    }

    /// Immediately destroys transient mesher and staging GPU buffers (and
    /// shrinks the active grid when all snow is asleep).
    pub fn release_scratch(&mut self) {
        self.solver.release_scratch();
    }

    /// Reads accumulated per-vertex snow contact feedback for collider `index`.
    pub fn vertex_contact(&self, index: usize) -> SnowResult<Vec<crate::SolidVertexContact>> {
        self.solver.vertex_contact(index)
    }

    pub fn step(&mut self) -> SnowResult<SnowStats> {
        let stats = self.solver.step_frame()?;
        if let Some(air) = &mut self.air {
            air.step(&mut self.solver)?;
        }
        Ok(stats)
    }

    /// Advances snow by one frame coupled with a live GPU liquid velocity/mass view.
    pub fn step_coupled(
        &mut self,
        liq: &ba_fluid_gpu::LiquidCouplingView<'_>,
        cfg: &crate::SnowLiquidCoupling,
    ) -> SnowResult<SnowStats> {
        let stats = self.solver.step_frame_coupled(liq, cfg)?;
        if let Some(air) = &mut self.air {
            air.step(&mut self.solver)?;
        }
        Ok(stats)
    }

    /// Everything a renderer needs for the current frame.
    pub fn frame(&mut self) -> SnowResult<SnowFrame> {
        let mut mesh = self.solver.mesh()?;
        for skirt in &self.skirts {
            crate::mesher::apply_boundary_skirt(&mut mesh, skirt, self.config.solver.cell);
        }
        Ok(SnowFrame {
            frame: self.solver.frame(),
            mesh,
            air: match &self.air {
                Some(air) => air.read(&self.solver)?,
                None => Vec::new(),
            },
        })
    }
}
