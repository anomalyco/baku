//! A complete snow shot: cover, loose volumes, snowfall, wind and powder.
use std::{collections::HashMap, sync::Arc};

use bytemuck::Zeroable;
use glam::Vec3;

use crate::{
    SnowConfig, SnowError, SnowFrame, SnowParticle, SnowResult, SnowSolver, SnowStats,
    SnowVramStats,
    air::{AirField, PowderConfig, SnowfallConfig, WindConfig},
    cling::ClingTracker,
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

/// Groups cover particles into vertical lattice columns keyed by their world
/// column coordinate, recovering exact column centres from the unjittered
/// bottom and anchored top layers so interior jitter never splits a column.
fn group_cover_columns(
    particles: &[SnowParticle],
    spacing: f32,
    jitter_tol: f32,
) -> HashMap<(i32, i32), Vec<usize>> {
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for p in particles {
        *counts
            .entry((p.position[0].to_bits(), p.position[1].to_bits()))
            .or_insert(0) += 1;
    }
    let mut centers: Vec<[f32; 2]> = Vec::new();
    for (&(xb, yb), &count) in &counts {
        if count >= 2 {
            centers.push([f32::from_bits(xb), f32::from_bits(yb)]);
        }
    }
    let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, c) in centers.iter().enumerate() {
        let key = (
            (c[0] / spacing).floor() as i32,
            (c[1] / spacing).floor() as i32,
        );
        buckets.entry(key).or_default().push(i);
    }
    let tol2 = jitter_tol * jitter_tol;
    let mut columns: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, p) in particles.iter().enumerate() {
        let x = p.position[0];
        let y = p.position[1];
        let bx = (x / spacing).floor() as i32;
        let by = (y / spacing).floor() as i32;
        let mut best = None;
        let mut best_d2 = f32::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = buckets.get(&(bx + dx, by + dy)) {
                    for &ci in list {
                        let c = centers[ci];
                        let d2 = (x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some(ci);
                        }
                    }
                }
            }
        }
        let [cx, cy] = match best {
            Some(ci) if best_d2 <= tol2 => centers[ci],
            _ => [x, y],
        };
        let key = ((cx / spacing).round() as i32, (cy / spacing).round() as i32);
        columns.entry(key).or_default().push(i);
    }
    columns
}

struct ColumnSpan {
    base: f32,
    top: f32,
    particles: Vec<(usize, usize)>,
}

/// Stacks later covers directly on top of earlier ones without double mass:
/// columns sharing support are lifted to the previous top, lower layers gain
/// the overburden of the new snow, and dense sub-layers keep resting compaction.
fn stack_cover_layers(layers: &mut [Vec<SnowParticle>], spacing: f32, config: &SnowConfig) {
    if layers.len() <= 1 || !spacing.is_finite() || spacing <= 0.0 {
        return;
    }
    let mut spans: HashMap<(i32, i32), Vec<ColumnSpan>> = HashMap::new();
    let jitter_tol = 0.55 * spacing;
    for ci in 0..layers.len() {
        if layers[ci].is_empty() {
            continue;
        }
        let columns = group_cover_columns(&layers[ci], spacing, jitter_tol);
        let (earlier, rest) = layers.split_at_mut(ci);
        let current = &mut rest[0];
        type LayerColumn = ((i32, i32), f32, f32, Vec<usize>);
        let mut current_columns: Vec<LayerColumn> =
            Vec::with_capacity(columns.len());
        for (key, idxs) in columns {
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            for &idx in &idxs {
                let z = current[idx].position[2];
                if z < min_z {
                    min_z = z;
                }
                if z > max_z {
                    max_z = z;
                }
            }
            if !min_z.is_finite() || !max_z.is_finite() {
                continue;
            }
            let base = min_z - 0.5 * spacing;
            let top = max_z + 0.5 * spacing;
            current_columns.push((key, base, top, idxs));
        }
        for (key, new_base, new_top, idxs) in current_columns {
            let span_list = spans.entry(key).or_default();
            let mut matched = None;
            let mut best = f32::INFINITY;
            for (si, span) in span_list.iter().enumerate() {
                let d = (new_base - span.base).abs();
                if d <= 2.5 * spacing && d < best {
                    best = d;
                    matched = Some(si);
                }
            }
            if let Some(si) = matched {
                let span = &mut span_list[si];
                let dz = (span.top - new_base).max(0.0);
                let added = (new_top - new_base).max(0.0);
                span.top += added;
                for &(pl, pi) in &span.particles {
                    let p = &mut earlier[pl][pi];
                    p.overburden += added;
                    if config
                        .materials
                        .get(p.material as usize)
                        .is_some_and(|m| m.density > 200.0)
                    {
                        let seed = (0.18 + 0.22 * (added / 0.25).min(1.0)).min(0.40);
                        p.compaction = p.compaction.max(seed);
                    }
                }
                for &idx in &idxs {
                    current[idx].position[2] += dz;
                }
                span.particles.extend(idxs.into_iter().map(|idx| (ci, idx)));
            } else {
                let refs: Vec<(usize, usize)> = idxs.into_iter().map(|idx| (ci, idx)).collect();
                span_list.push(ColumnSpan {
                    base: new_base,
                    top: new_top,
                    particles: refs,
                });
            }
        }
    }
}

pub struct SnowSession {
    config: SnowSceneConfig,
    solver: SnowSolver,
    air: Option<AirField>,
    skirts: Vec<CoverSkirt>,
    cling: ClingTracker,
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
        let cling = ClingTracker::new(&config.solver);
        if config.covers.len() <= 1 {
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
                let (particles, skirt) =
                    sample_cover_with_skirt(&receivers, &cover.config, spacing)?;
                solver.add(&particles, true)?;
                if let Some(skirt) = skirt {
                    skirts.push(skirt);
                }
            }
        } else {
            let mut layers = Vec::with_capacity(config.covers.len());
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
                let (particles, skirt) =
                    sample_cover_with_skirt(&receivers, &cover.config, spacing)?;
                if let Some(skirt) = skirt {
                    skirts.push(skirt);
                }
                layers.push(particles);
            }
            stack_cover_layers(&mut layers, spacing, &config.solver);
            if skirts.len() > 1 {
                let total_depth: f32 = skirts.iter().map(|s| s.depth_m).sum();
                for skirt in &mut skirts {
                    skirt.depth_m = skirt.depth_m.max(total_depth);
                }
            }
            for layer in &layers {
                solver.add(layer, true)?;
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
            cling,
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
        let contacts = self.solver.all_vertex_contacts()?;
        let cling = if self.cling.is_empty() || contacts.is_empty() {
            Vec::new()
        } else {
            self.cling
                .evaluate(&self.config.solver, self.solver.frame(), &contacts)
        };
        Ok(SnowFrame {
            frame: self.solver.frame(),
            mesh,
            air: match &self.air {
                Some(air) => air.read(&self.solver)?,
                None => Vec::new(),
            },
            contacts,
            cling,
        })
    }
}
