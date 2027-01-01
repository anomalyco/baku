//! High-level, stateful GPU fluid session.
//!
//! [`FluidSession`] is the unified entry point for Baku (`bake.physics`, `program.run`
//! `ba.fluid`, standalone CLI `ba fluid`, and Tear MBT/PBT tests):
//! - **Lazy GPU initialization:** [`FluidSession::new`] and [`FluidSession::init_domain`]
//!   never initialize `wgpu` or allocate VRAM. GPU resources are acquired only on the first
//!   call to [`FluidSession::step_frame`], [`FluidSession::extract_mesh`], or
//!   [`FluidSession::extract_gas_frame`].
//! - **Unified delegation:** delegates directly to [`GpuLiquidSolver`], [`GpuGasSolver`],
//!   [`GpuMesher`], and [`crate::vdb_writer::write_vdb_file`] with zero shader shims.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::collider::{Clearance, Collider, ColliderPose, ColliderShape};
use crate::config::{DomainConfig, SolverMode};
use crate::emitter::LiquidEmitterShape;
use crate::emitter::{GasEmitter, LiquidEmitter};
use crate::error::{FluidError, FluidResult};
use crate::gas_solver::{GasVolumeFrame, GpuGasSolver};
use crate::gpu_context::{GpuAdapterSummary, GpuContext};
use crate::liquid_solver::GpuLiquidSolver;
use crate::liquid_solver::sparse::{SparseLiquidSolver, SparseStats};
use crate::liquid_solver::window::{WindowShiftStats, WindowState, reconcile_particles_for_window};
use crate::mesher::{
    ExtractedFluidMesh, FluidMesh, GpuMesher, append_ballistic_spheres,
    ballistic_sphere_unit_normals,
};
use crate::nested::{CoarseSnapshot, NestedFeedStats};
use crate::shallow_water::{ShallowWaterConfig, ShallowWaterSolver, ShallowWaterStats};
use crate::thin_film::{ThinFilmConfig, ThinFilmSolver, ThinFilmStats};
use crate::transform::DomainTransform;
use crate::types::{GpuParticle, GpuWhitewater};
use crate::vdb_writer::{self, VdbWriteOptions};
use crate::wetting::{self, Chart, Receiver};
use glam::Vec3;

/// Per-frame telemetry for the liquid solver.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiquidTelemetry {
    #[serde(default)]
    pub band: Option<crate::liquid_solver::BandStats>,
    #[serde(default)]
    pub resident_bytes: u64,
    pub substeps: u32,
    #[serde(default)]
    pub requested_substeps: u32,
    #[serde(default)]
    pub primary_speed_clamps: u32,
    pub particle_count: u32,
    pub whitewater_count: u32,
    #[serde(default)]
    pub whitewater_rejected: u32,
    pub stuck_particles: u32,
    pub max_speed: f32,
    pub step_ms: f64,
    pub overflow_flags: u32,
}

/// Per-frame telemetry for the gas/smoke/fire solver.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GasTelemetry {
    pub substeps: u32,
    pub active_bricks: u32,
    pub max_temp_k: f32,
    pub step_ms: f64,
}

/// Combined per-frame telemetry returned by [`FluidSession::step_frame`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameTelemetry {
    pub frame: u32,
    pub time_s: f32,
    pub liquid: Option<LiquidTelemetry>,
    pub gas: Option<GasTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thin_film: Option<ThinFilmStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shallow_water: Option<ShallowWaterStats>,
}

/// Structured fail-closed validation finding for emitter/collider misuse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneValidationIssue {
    pub code: String,
    pub message: String,
    pub fix_hint: String,
}

/// Result of [`FluidSession::validate_scene`] (zero GPU work).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SceneValidationReport {
    pub issues: Vec<SceneValidationIssue>,
}

impl SceneValidationReport {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.issues.is_empty()
    }
}

/// Stateful, lazily-initialized 3D GPU fluid simulation session.
pub struct FluidSession {
    domain: Option<DomainConfig>,
    liquid_emitters: Vec<LiquidEmitter>,
    gas_emitters: Vec<GasEmitter>,
    colliders: Vec<Collider>,
    // One per collider: what the birth test builds once, not on every frame.
    clearance: Vec<Clearance>,
    // Resolve after the complete obstacle rig has been authored. Sequence
    // preflight (CPU-only) and GPU initialization share the same allocation.
    charts: OnceLock<Vec<Chart>>,
    // Film on sticky meshes: found on the GPU, advanced along mesh edges here.
    skin_film: Mutex<wetting::Film>,
    explicit_receivers: bool,
    colliders_dirty: bool,
    frame: u32,
    time_s: f32,
    cancelled: Arc<AtomicBool>,
    ctx: Option<Arc<GpuContext>>,
    transform: DomainTransform,
    liquid: Option<GpuLiquidSolver>,
    sparse_liquid: Option<SparseLiquidSolver>,
    sparse_window: Option<WindowState>,
    last_window_stats: Option<WindowShiftStats>,
    band_summary: Option<BandSummary>,
    gas: Option<GpuGasSolver>,
    mesher: Option<GpuMesher>,
    /// Export-only film data reconciled against this frame's actual surface.
    render_drops: Option<(Vec<GpuWhitewater>, crate::sequence::PointFields)>,
    thin_film_cfg: Option<ThinFilmConfig>,
    thin_film: Option<ThinFilmSolver>,
    shallow_water_cfg: Option<ShallowWaterConfig>,
    shallow_water: Option<ShallowWaterSolver>,
    sw_impact_applied: bool,
    last_telemetry: Option<FrameTelemetry>,
}

impl Default for FluidSession {
    fn default() -> Self {
        Self::new()
    }
}

impl FluidSession {
    /// Create a brand-new, completely lazy session (zero GPU work, zero VRAM allocated).
    pub fn new() -> Self {
        Self {
            domain: None,
            liquid_emitters: Vec::new(),
            gas_emitters: Vec::new(),
            colliders: Vec::new(),
            clearance: Vec::new(),
            charts: OnceLock::new(),
            skin_film: Mutex::default(),
            explicit_receivers: false,
            colliders_dirty: true,
            frame: 0,
            time_s: 0.0,
            cancelled: Arc::new(AtomicBool::new(false)),
            ctx: None,
            transform: DomainTransform::identity(),
            liquid: None,
            sparse_liquid: None,
            sparse_window: None,
            last_window_stats: None,
            band_summary: None,
            gas: None,
            mesher: None,
            render_drops: None,
            thin_film_cfg: None,
            thin_film: None,
            shallow_water_cfg: None,
            shallow_water: None,
            sw_impact_applied: false,
            last_telemetry: None,
        }
    }

    /// Validate and store the simulation domain without touching the GPU.
    /// Re-initializing a domain drops any previously allocated GPU solver buffers.
    pub fn init_domain(&mut self, mut config: DomainConfig) -> FluidResult<()> {
        config.validate()?;
        config.meshing.surface_scale = config.effective_surface_scale(u64::MAX);
        self.transform = config.transform;
        self.domain = Some(config);
        self.render_drops = None;
        self.frame = 0;
        self.time_s = 0.0;
        self.cancelled.store(false, Ordering::SeqCst);
        self.liquid = None;
        self.sparse_liquid = None;
        self.sparse_window = None;
        self.last_window_stats = None;
        self.band_summary = None;
        if !self.explicit_receivers {
            self.charts.take();
        }
        self.gas = None;
        self.mesher = None;
        self.thin_film = None;
        self.shallow_water = None;
        self.sw_impact_applied = false;
        self.colliders_dirty = true;
        self.last_telemetry = None;
        Ok(())
    }

    /// Override automatic sticky-face discovery with an explicit box list.
    /// Passing an empty list disables the optical receiver layer.
    /// Bind after adding the collision rig, before the first step.
    pub fn set_receivers(&mut self, receivers: &[Receiver]) -> FluidResult<()> {
        if self.liquid.is_some() || self.require_domain()?.mode == SolverMode::Gas {
            return Err(FluidError::InvalidState(
                "set wetting receivers before the first liquid step".into(),
            ));
        }
        self.charts = OnceLock::from(wetting::bind(receivers, &self.colliders)?);
        self.explicit_receivers = true;
        Ok(())
    }

    /// Restore automatic discovery after a manual list. This is the
    /// default for every new liquid session.
    pub fn set_auto_receivers(&mut self) -> FluidResult<()> {
        if self.liquid.is_some() || self.require_domain()?.mode == SolverMode::Gas {
            return Err(FluidError::InvalidState(
                "set automatic receivers before the first liquid step".into(),
            ));
        }
        self.explicit_receivers = false;
        self.charts.take();
        Ok(())
    }

    pub(crate) fn receiver_charts(&self) -> FluidResult<&[Chart]> {
        if let Some(charts) = self.charts.get() {
            return Ok(charts);
        }
        let mut resolved = self.require_domain()?.clone();
        if let Some(ctx) = &self.ctx {
            resolved.memory_budget.max_vram_bytes = resolved.memory_budget.resolve(&ctx.summary);
        }
        let charts = wetting::automatic(&resolved, &self.colliders, self.film_config())?;
        Ok(self.charts.get_or_init(|| charts))
    }

    pub fn wetting_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        if self.charts.get().is_none_or(Vec::is_empty) {
            return Ok(vec![]);
        }
        let mut cells = self
            .liquid
            .as_ref()
            .ok_or_else(|| FluidError::InvalidState("wetting requires a liquid step".into()))?
            .wetting_state()?;
        if let Some(charts) = self.charts.get() {
            let mut film = self
                .skin_film
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            wetting::advance_skins(
                charts,
                &mut film,
                &mut cells,
                self.frame,
                self.require_domain()?,
            )?;
        }
        Ok(cells)
    }

    /// Extract the persistent surface-wetting thin-film mesh for all sticky receiver colliders.
    ///
    /// Returns `Ok(None)` when no wetting receivers are active, the solver has not stepped yet,
    /// or no fluid has contacted any receiver surface yet.
    pub fn extract_wetting_surface(&self) -> FluidResult<Option<crate::sequence::Surface>> {
        let Some(charts) = self.charts.get() else {
            return Ok(None);
        };
        if charts.is_empty() || self.liquid.is_none() {
            return Ok(None);
        }
        let cells = self.wetting_state()?;
        if cells.is_empty() {
            return Ok(None);
        }
        let domain = self.require_domain()?;
        let surface = wetting::surface(charts, &cells, self.frame, domain.frame_dt())?;
        if surface.mesh.indices.is_empty() {
            return Ok(None);
        }
        Ok(Some(surface))
    }

    /// Attach a lazy 2D GPU conservative thin-film rivulet patch (vertical wall/glass/skin).
    pub fn attach_thin_film(&mut self, config: ThinFilmConfig) -> FluidResult<()> {
        config.validate()?;
        if !self.explicit_receivers && self.liquid.is_none() {
            self.charts.take();
        }
        self.thin_film_cfg = Some(config);
        self.thin_film = None;
        Ok(())
    }

    /// Attach a lazy 2D GPU shallow-water wave/wake heightfield patch (lakes/swamps/pools).
    pub fn attach_shallow_water(&mut self, config: ShallowWaterConfig) -> FluidResult<()> {
        config.validate()?;
        self.shallow_water_cfg = Some(config);
        self.shallow_water = None;
        self.sw_impact_applied = false;
        Ok(())
    }

    pub(crate) fn film_config(&self) -> Option<&ThinFilmConfig> {
        self.thin_film_cfg.as_ref()
    }

    pub(crate) fn water_config(&self) -> Option<&ShallowWaterConfig> {
        self.shallow_water_cfg.as_ref()
    }

    /// Row-major film cells: physical thickness, two tangential fluxes, persistent wet mask.
    pub(crate) fn render_fields(&self, film: bool) -> FluidResult<Vec<[f32; 4]>> {
        if film {
            self.thin_film
                .as_ref()
                .ok_or_else(|| FluidError::InvalidState("film not stepped".into()))?
                .render_state()
        } else {
            self.shallow_water
                .as_ref()
                .ok_or_else(|| FluidError::InvalidState("water not stepped".into()))?
                .render_state()
        }
    }

    pub fn thin_film_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        self.thin_film
            .as_ref()
            .ok_or_else(|| {
                FluidError::InvalidState("thin_film requires a stepped film layer".into())
            })?
            .read_state()
    }

    /// Row-major wave cells: depth, X and Y momentum, bed elevation.
    pub fn shallow_water_state(&self) -> FluidResult<Vec<[f32; 4]>> {
        self.shallow_water
            .as_ref()
            .ok_or_else(|| {
                FluidError::InvalidState("shallow_water requires a stepped wave layer".into())
            })?
            .read_state()
    }

    /// Cumulative per-cell discharge magnitude `sum(h * |u| * dt)` in m^2.
    pub fn shallow_water_flow_accum(&self) -> FluidResult<Vec<f32>> {
        self.shallow_water
            .as_ref()
            .ok_or_else(|| {
                FluidError::InvalidState("shallow_water requires a stepped wave layer".into())
            })?
            .read_flow_accum()
    }

    /// Run one fast-forward GPU warmup step on the attached shallow-water solver,
    /// returning `true` if a step ran and `false` once warmup is complete.
    pub fn warmup_shallow_water_step(&mut self) -> FluidResult<bool> {
        let Some(cfg) = self.shallow_water_cfg.as_ref() else {
            return Ok(false);
        };
        if cfg.warmup_steps == 0 {
            return Ok(false);
        }
        let domain = self.require_domain()?.clone();
        if self.shallow_water.is_none() {
            let cfg = cfg.clone();
            let ctx = self.ensure_gpu()?;
            self.shallow_water = Some(ShallowWaterSolver::new(ctx, cfg)?);
        }
        if let Some(sw) = self.shallow_water.as_mut() {
            sw.step_warmup_one(domain.frame_dt(), &self.colliders)
        } else {
            Ok(false)
        }
    }

    /// Validate emitters against colliders & each other (CPU-only, zero GPU work).
    ///
    /// Detects:
    /// * `EMITTER_INSIDE_COLLIDER`: emitter intersects a posed solid at injection
    /// * `OVERLAPPING_EMITTERS`: pairwise overlap between active emitters
    pub fn validate_scene(&self) -> FluidResult<SceneValidationReport> {
        let mut issues = Vec::new();
        let enabled_colliders: Vec<&Collider> =
            self.colliders.iter().filter(|c| c.enabled).collect();
        let enabled_emitters: Vec<&LiquidEmitter> =
            self.liquid_emitters.iter().filter(|e| e.enabled).collect();

        let domain = self.require_domain()?;
        for emitter in &enabled_emitters {
            for collider in &enabled_colliders {
                if crate::overlap::obstacle(&emitter.shape, collider, emitter.start_frame, domain) {
                    issues.push(overlap_issue(emitter, collider, emitter.start_frame));
                }
            }
        }
        // 2. Check pairwise volume overlap between simultaneously active emitters
        for (i, a) in enabled_emitters.iter().enumerate() {
            for b in &enabled_emitters[i + 1..] {
                let start = a.start_frame.max(b.start_frame);
                let now = f64::from(start) + 1.;
                if a.is_active(start)
                    && b.is_active(start)
                    && crate::overlap::sources(&a.at(now).shape, &b.at(now).shape, domain)
                {
                    issues.push(SceneValidationIssue {
                        code: "OVERLAPPING_EMITTERS".into(),
                        message: format!(
                            "Emitters '{}' and '{}' overlap at solver step {start}.",
                            a.id, b.id
                        ),
                        fix_hint: "Merge the volumes into one connected emitter, separate them spatially or stagger their emission windows.".into(),
                    });
                }
            }
        }

        Ok(SceneValidationReport { issues })
    }

    /// Re-check a continuous nozzle as a moving obstacle approaches. A
    /// valid source at the opening frame may be inside a later pose.
    pub fn moving_source_overlap(&self) -> FluidResult<Option<SceneValidationIssue>> {
        let domain = self.require_domain()?;
        for e in &self.liquid_emitters {
            if !e.continuous || !e.is_active(self.frame) {
                continue;
            }
            for c in &self.colliders {
                if c.enabled
                    && (!c.keyframes.is_empty() || !e.keyframes.is_empty())
                    && crate::overlap::obstacle(
                        &e.at(f64::from(self.frame) + 1.).shape,
                        c,
                        self.frame,
                        domain,
                    )
                {
                    return Ok(Some(overlap_issue(e, c, self.frame)));
                }
            }
        }
        Ok(None)
    }

    /// Fail-closed validation: returns [`FluidError::InvalidConfig`] with exact
    /// `fix_hint` whenever an emitter intersects a collider or another active source.
    pub fn validate_scene_strict(&self) -> FluidResult<()> {
        let report = self.validate_scene()?;
        if let Some(first) = report.issues.first() {
            return Err(FluidError::InvalidConfig(format!(
                "[{}] {} Fix: {}",
                first.code, first.message, first.fix_hint
            )));
        }
        Ok(())
    }

    /// Add a validated liquid particle emitter.
    pub fn add_emitter(&mut self, emitter: LiquidEmitter) -> FluidResult<()> {
        emitter.validate()?;
        if emitter.phase.is_some() && self.liquid.is_some() {
            return Err(FluidError::InvalidState(
                "bind phases before the first step".into(),
            ));
        }
        if let Some(phase) = &emitter.phase
            && let Some(domain) = &self.domain
        {
            phase.resolve(domain)?;
        }
        self.liquid_emitters.push(emitter);
        Ok(())
    }

    /// Add a validated gas/smoke/fire emitter.
    pub fn add_gas_emitter(&mut self, emitter: GasEmitter) -> FluidResult<()> {
        emitter.validate()?;
        self.gas_emitters.push(emitter);
        Ok(())
    }

    /// Add a validated analytic or triangle-mesh collider obstacle.
    pub fn add_obstacle(&mut self, collider: Collider) -> FluidResult<()> {
        collider.validate()?;
        if !collider.keyframes.is_empty() && self.require_domain()?.mode != SolverMode::Liquid {
            return Err(FluidError::InvalidConfig(
                "animated colliders require mode: liquid".into(),
            ));
        }
        if !self.explicit_receivers && self.liquid.is_none() {
            self.charts.take();
        }
        self.colliders.push(collider);
        self.clearance.push(Clearance::default());
        self.colliders_dirty = true;
        Ok(())
    }

    pub fn clear_emitters(&mut self) {
        self.liquid_emitters.clear();
        self.gas_emitters.clear();
    }

    pub fn clear_obstacles(&mut self) {
        self.colliders.clear();
        self.clearance.clear();
        self.charts.take();
        self.explicit_receivers = false;
        if let Some(solver) = self.liquid.as_mut() {
            solver.clear_receivers();
        }
        self.colliders_dirty = true;
    }

    /// Request cooperative cancellation of the session.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    pub fn current_frame(&self) -> u32 {
        self.frame
    }

    /// True when the next [`Self::step_frame`] has existing liquid particles,
    /// retired narrow-band interior liquid, or at least one active liquid emitter.
    #[must_use]
    pub fn has_or_will_emit_liquid(&self) -> bool {
        if self
            .liquid
            .as_ref()
            .is_some_and(|l| l.particle_count() > 0 || l.has_grid_interior_liquid())
        {
            return true;
        }
        if self
            .sparse_liquid
            .as_ref()
            .is_some_and(|s| s.total_particle_count() > 0)
        {
            return true;
        }
        let f = self.frame;
        self.liquid_emitters.iter().any(|e| e.is_active(f))
    }

    pub fn current_time_s(&self) -> f32 {
        self.time_s
    }

    pub fn domain(&self) -> Option<&DomainConfig> {
        self.domain.as_ref()
    }

    /// Rigid local-to-world transform authored on the domain.
    #[must_use]
    pub fn domain_transform(&self) -> DomainTransform {
        self.transform
    }

    fn local_domain(&self, domain: &DomainConfig) -> DomainConfig {
        let mut local = domain.clone();
        if !self.transform.is_identity() {
            local.gravity = self.transform.dir_world_to_local(domain.gravity);
            local.wind = self.transform.dir_world_to_local(domain.wind);
            local.transform = DomainTransform::identity();
        }
        local
    }

    fn local_colliders(&self) -> Option<Vec<Collider>> {
        (!self.transform.is_identity()).then(|| {
            self.colliders
                .iter()
                .map(|c| c.transformed_to_local(&self.transform))
                .collect()
        })
    }

    fn local_liquid_emitters(&self) -> Option<Vec<LiquidEmitter>> {
        (!self.transform.is_identity()).then(|| {
            self.liquid_emitters
                .iter()
                .map(|e| e.transformed_to_local(&self.transform))
                .collect()
        })
    }

    fn local_gas_emitters(&self) -> Option<Vec<GasEmitter>> {
        (!self.transform.is_identity()).then(|| {
            self.gas_emitters
                .iter()
                .map(|e| e.transformed_to_local(&self.transform))
                .collect()
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.domain.is_some()
    }

    pub fn liquid_emitters(&self) -> &[LiquidEmitter] {
        &self.liquid_emitters
    }

    pub fn gas_emitters(&self) -> &[GasEmitter] {
        &self.gas_emitters
    }

    pub fn obstacles(&self) -> &[Collider] {
        &self.colliders
    }

    pub fn last_telemetry(&self) -> Option<&FrameTelemetry> {
        self.last_telemetry.as_ref()
    }

    pub fn adapter_summary(&self) -> Option<GpuAdapterSummary> {
        self.ctx.as_ref().map(|c| c.summary.clone())
    }

    /// Initializes the GPU liquid solver and uploads colliders without stepping.
    /// Used by two-way GPU coupling (e.g. `ba-snow-gpu`) to bind GPU buffers
    /// directly before the first coupled frame.
    pub fn prepare_liquid_solver(&mut self) -> FluidResult<()> {
        self.ensure_solvers()?;
        self.sync_colliders_if_needed()?;
        Ok(())
    }

    #[must_use]
    pub fn liquid_solver(&self) -> Option<&GpuLiquidSolver> {
        self.liquid.as_ref()
    }

    pub fn liquid_solver_mut(&mut self) -> Option<&mut GpuLiquidSolver> {
        self.liquid.as_mut()
    }

    fn require_domain(&self) -> FluidResult<&DomainConfig> {
        self.domain
            .as_ref()
            .ok_or_else(|| FluidError::InvalidState("domain is not initialized".into()))
    }

    fn ensure_gpu(&mut self) -> FluidResult<Arc<GpuContext>> {
        if let Some(ctx) = &self.ctx {
            return Ok(Arc::clone(ctx));
        }
        let ctx = GpuContext::acquire()?;
        self.ctx = Some(Arc::clone(&ctx));
        Ok(ctx)
    }

    /// A pure wave/film take has no FLIP sources. Keep the 3D marker
    /// pool, pressure grid, surface pages and collision sweeps completely lazy.
    pub(crate) fn sheet_only(&self) -> bool {
        // Explicit receivers and preflighted UV bakes require the contact
        // solver even on an emitterless take. Resolve this before allocation.
        self.liquid_emitters.is_empty()
            && self.charts.get().is_none_or(Vec::is_empty)
            && self.liquid.is_none()
            && (self
                .thin_film_cfg
                .as_ref()
                .is_some_and(|cfg| cfg.capillary.is_some())
                || self.shallow_water_cfg.as_ref().is_some_and(|cfg| {
                    cfg.capillary.is_some() || !cfg.bed.is_empty() || !cfg.sinks.is_empty()
                }))
    }

    /// Sample the current frame on its final welded mesh. This temporarily
    /// borrows solver scratch between substeps, without advancing the fluid.
    pub fn surface_attributes(
        &mut self,
        mesh: &FluidMesh,
    ) -> FluidResult<crate::sequence::PointFields> {
        let local_mesh = if self.transform.is_identity() {
            None
        } else {
            let mut m = mesh.clone();
            for p in &mut m.positions {
                *p = self.transform.point_world_to_local(*p);
            }
            for n in &mut m.normals {
                *n = self.transform.dir_world_to_local(*n);
            }
            for v in &mut m.velocities {
                *v = self.transform.dir_world_to_local(*v);
            }
            Some(m)
        };
        let query = local_mesh.as_ref().unwrap_or(mesh);
        match &mut self.liquid {
            Some(s) => s.attributes(query, self.mesher.as_ref().and_then(GpuMesher::staging)),
            None => Ok(vec![]),
        }
    }

    /// Sample optical surface attributes at arbitrary world-space positions
    /// (e.g. reordered MC vertices followed by ballistic sphere centres).
    pub(crate) fn surface_attributes_at(
        &mut self,
        world_positions: &[[f32; 3]],
    ) -> FluidResult<crate::sequence::PointFields> {
        let local = if self.transform.is_identity() {
            None
        } else {
            Some(
                world_positions
                    .iter()
                    .map(|&p| self.transform.point_world_to_local(p))
                    .collect::<Vec<_>>(),
            )
        };
        let query = local.as_deref().unwrap_or(world_positions);
        match &mut self.liquid {
            Some(s) => s.attributes_at_positions(
                query,
                self.mesher.as_ref().and_then(GpuMesher::staging),
            ),
            None => Ok(vec![]),
        }
    }

    /// Solver-side whitewater hints `(drop_time, radius_step, lifetime_cap)`.
    pub(crate) fn whitewater_cache_hints(&self) -> (Option<f32>, Option<f32>, Option<f32>) {
        match &self.liquid {
            Some(s) => {
                let (dt, rs, cap) = s.whitewater_cache_hints();
                (Some(dt), Some(rs), Some(cap))
            }
            None => (None, None, None),
        }
    }

    /// Effective surface voxel pitch in metres (`voxel_size / surface_scale`).
    pub(crate) fn surface_voxel_size(&self) -> Option<f32> {
        self.domain
            .as_ref()
            .map(|d| d.voxel_size() / self.surface_scale().max(1) as f32)
    }

    pub fn is_mixed(&self) -> bool {
        if let Some(solver) = &self.liquid {
            return solver.palette.mixed();
        }
        self.domain.as_ref().is_some_and(|d| {
            crate::phase::Palette::new(d, &self.liquid_emitters).is_ok_and(|p| p.mixed())
        })
    }

    fn ensure_solvers(&mut self) -> FluidResult<()> {
        let domain = self.require_domain()?.clone();
        let local = self.local_domain(&domain);
        let ctx = self.ensure_gpu()?;

        if matches!(domain.mode, SolverMode::Liquid | SolverMode::Coupled)
            && self.liquid.is_none()
            && self.sparse_liquid.is_none()
            && !self.sheet_only()
        {
            if local.mode == SolverMode::Liquid && local.liquid.sparse.enabled {
                let solver = SparseLiquidSolver::new(ctx.as_ref(), &local)?;
                self.sparse_liquid = Some(solver);
                self.sparse_window = Some(WindowState::new(local.domain_min, local.domain_max));
                self.colliders_dirty = true;
            } else {
                let local_emitters = self.local_liquid_emitters();
                let emitters = local_emitters.as_deref().unwrap_or(&self.liquid_emitters);
                let solver = GpuLiquidSolver::with_receivers(
                    Arc::clone(&ctx),
                    local.clone(),
                    self.receiver_charts()?,
                    crate::phase::Palette::new(&local, emitters)?,
                )?;
                self.liquid = Some(solver);
                self.colliders_dirty = true;
            }
        }
        if matches!(domain.mode, SolverMode::Gas | SolverMode::Coupled) && self.gas.is_none() {
            let solver = GpuGasSolver::new(Arc::clone(&ctx), local)?;
            self.gas = Some(solver);
            self.colliders_dirty = true;
        }
        Ok(())
    }

    fn sync_colliders_if_needed(&mut self) -> FluidResult<()> {
        if !self.colliders_dirty {
            return Ok(());
        }
        let local_colliders = self.local_colliders();
        let colliders = local_colliders.as_deref().unwrap_or(&self.colliders);
        if let Some(liquid) = self.liquid.as_mut() {
            liquid.upload_colliders(colliders)?;
        }
        if let Some(gas) = self.gas.as_mut() {
            gas.upload_colliders(colliders)?;
        }
        self.colliders_dirty = false;
        Ok(())
    }

    /// Current sparse active-brick solver statistics, if sparse execution is active.
    #[must_use]
    pub fn sparse_stats(&self) -> Option<SparseStats> {
        self.sparse_liquid.as_ref().map(SparseLiquidSolver::stats)
    }

    /// Exact byte size of the active solver's grid buffers.
    #[must_use]
    pub fn grid_vram_bytes(&self) -> u64 {
        if let Some(sparse) = &self.sparse_liquid {
            return sparse.stats().gpu_grid_bytes;
        }
        self.liquid
            .as_ref()
            .map_or(0, GpuLiquidSolver::grid_vram_bytes)
    }

    /// Restore every parked sleeping sparse tile to GPU memory.
    pub fn page_in_all_sleeping(&mut self) -> FluidResult<usize> {
        if self.sparse_liquid.is_none() {
            return Ok(0);
        }
        let ctx = self.ensure_gpu()?;
        self.sparse_liquid
            .as_mut()
            .map_or(Ok(0), |solver| solver.page_in_all(ctx.as_ref()))
    }

    /// Statistics of the most recent moving-window shift.
    #[must_use]
    pub fn last_window_stats(&self) -> Option<WindowShiftStats> {
        self.last_window_stats
    }

    /// Current local-space simulation bounds.
    #[must_use]
    pub fn current_domain_bounds_local(&self) -> ([f32; 3], [f32; 3]) {
        self.domain
            .as_ref()
            .map_or(([0.0; 3], [0.0; 3]), |d| (d.domain_min, d.domain_max))
    }

    /// Move the simulation window to center on a world-space point, snapping
    /// the grid origin to exact integer cells.
    pub fn set_window_center_world(
        &mut self,
        center_world: [f32; 3],
    ) -> FluidResult<WindowShiftStats> {
        if center_world.iter().any(|v| !v.is_finite()) {
            return Err(FluidError::InvalidConfig(format!(
                "window center {center_world:?} must be finite"
            )));
        }
        let domain = self.require_domain()?.clone();
        let center_local = self.transform.point_world_to_local(center_world);
        if center_local.iter().any(|v| !v.is_finite()) {
            return Err(FluidError::InvalidConfig(format!(
                "local window center {center_local:?} must be finite"
            )));
        }
        let dx = domain.voxel_size();
        let cfg = domain.window.clone();
        let stats = if let Some(liquid) = self.liquid.as_mut() {
            liquid.shift_domain_to_center(center_local, &cfg)?
        } else {
            let state = self
                .sparse_window
                .get_or_insert_with(|| WindowState::new(domain.domain_min, domain.domain_max));
            let delta = state.compute_delta(center_local, dx);
            if delta == [0; 3] {
                let (new_min, new_max) = state.current_bounds(dx);
                WindowShiftStats {
                    shift_cells: [0; 3],
                    total_offset_cells: state.cell_offset,
                    shift_events: state.shift_events,
                    new_min,
                    new_max,
                    ..WindowShiftStats::default()
                }
            } else {
                let (new_min, new_max) = state.apply_delta(delta, dx);
                let total_offset_cells = state.cell_offset;
                let shift_events = state.shift_events;
                let sparse_ctx = if self.sparse_liquid.is_some() {
                    Some(self.require_ctx()?)
                } else {
                    None
                };
                let (culled_particles, damped_particles) =
                    if let Some(sparse) = self.sparse_liquid.as_mut() {
                        let ctx = sparse_ctx.as_ref().ok_or_else(|| {
                            FluidError::InvalidState("sparse GPU context missing".into())
                        })?;
                        let mut particles = sparse.read_particles(ctx)?;
                        let (culled, damped) = reconcile_particles_for_window(
                            &mut particles,
                            new_min,
                            new_max,
                            dx,
                            &domain.boundaries,
                            cfg.sponge_cells,
                            cfg.sponge_strength,
                            cfg.outflow_only,
                            delta,
                        );
                        sparse.set_domain_bounds(new_min, new_max);
                        sparse.upload_particles(ctx, &particles)?;
                        (culled, damped)
                    } else {
                        (0, 0)
                    };
                WindowShiftStats {
                    shift_cells: delta,
                    total_offset_cells,
                    shift_events,
                    culled_particles,
                    damped_particles,
                    new_min,
                    new_max,
                }
            }
        };
        if stats.shift_cells != [0; 3] {
            if let Some(dom) = self.domain.as_mut() {
                dom.domain_min = stats.new_min;
                dom.domain_max = stats.new_max;
            }
            if let Some(mesher) = self.mesher.as_mut() {
                mesher.set_domain_bounds(stats.new_min, stats.new_max);
            }
        }
        self.last_window_stats = Some(stats);
        Ok(stats)
    }

    fn require_ctx(&self) -> FluidResult<Arc<GpuContext>> {
        self.ctx
            .as_ref()
            .cloned()
            .ok_or_else(|| FluidError::InvalidState("GPU context missing".into()))
    }

    /// Advance the simulation by one frame (`frame_dt = time_scale / fps`).
    ///
    /// A frame is committed all-or-nothing: cancellation is only observed at the top of
    /// the call, before any particle or grid buffer is mutated. Once emission has begun
    /// the liquid and gas phases always run to completion, so a cancelled session never
    /// leaves partial particles behind or a desynced `Coupled` liquid/gas frame.
    pub fn step_frame(&mut self) -> FluidResult<FrameTelemetry> {
        if self.is_cancelled() {
            return Err(FluidError::Cancelled);
        }
        let _ = self.require_domain()?;
        self.ensure_solvers()?;
        self.sync_colliders_if_needed()?;

        let frame_idx = self.frame;
        let time_s = self.time_s;

        let window_center = self
            .require_domain()?
            .window
            .evaluate_center(frame_idx as f32);
        if let Some(center_world) = window_center {
            self.set_window_center_world(center_world)?;
        }

        let nested_parent = {
            let d = self.require_domain()?;
            if d.nested.enabled {
                d.nested.parent_dir.clone()
            } else {
                None
            }
        };
        if let Some(dir) = nested_parent {
            let mut snapshot = None;
            let mut f = frame_idx;
            loop {
                let path = Path::new(&dir).join(crate::nested::snapshot_filename(f));
                if path.is_file() {
                    snapshot = Some(crate::nested::read_bnst_file(&path)?);
                    break;
                }
                if f == 0 {
                    break;
                }
                f -= 1;
            }
            if let Some(snap) = snapshot {
                let _ = self.apply_nested_snapshot(&snap)?;
            }
        }

        let world_domain = self.require_domain()?.clone();
        let domain = self.local_domain(&world_domain);
        let local_colliders = self.local_colliders();
        let colliders: &[Collider] = local_colliders.as_deref().unwrap_or(&self.colliders);
        let local_liquid_emitters = self.local_liquid_emitters();
        let liquid_emitters: &[LiquidEmitter] = local_liquid_emitters
            .as_deref()
            .unwrap_or(&self.liquid_emitters);
        let clearance = &self.clearance;

        let mut liquid_tel = None;
        let mut gas_tel = None;

        if self.liquid.is_some() {
            if self.is_cancelled() {
                return Err(FluidError::Cancelled);
            }
            let solver = self
                .liquid
                .as_mut()
                .ok_or_else(|| FluidError::InvalidState("liquid solver missing".into()))?;
            let current_count = solver.particle_count() as usize;
            let max_particles = domain.liquid.max_particles as usize;
            let mut remaining = max_particles.saturating_sub(current_count);
            let dx = domain.voxel_size();
            let active_colliders: Vec<_> = colliders
                .iter()
                .zip(clearance)
                .filter(|(c, _)| c.enabled)
                .map(|(c, clearance)| {
                    (
                        &c.shape,
                        c.pose(f64::from(frame_idx), domain.frame_dt()),
                        clearance,
                    )
                })
                .collect();
            // A lip inlet is seeded after the step: its plug is sampled where
            // it is born, so the column leaves the origin in every frame.
            let mut stats = None;
            for after_step in [false, true] {
                if after_step {
                    // No cancellation check between the emitter append above and the liquid
                    // step: a frame is all-or-nothing, so once particles have been
                    // appended the step must run to completion to avoid committing a partial
                    // particle set (and desyncing a Coupled liquid/gas frame).
                    if domain.liquid.v6 && domain.liquid.lip_inlet {
                        let jets: Vec<_> = liquid_emitters
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| e.at_lip(&domain) && e.is_active(frame_idx))
                            .collect();
                        let speed = jets
                            .iter()
                            .map(|(_, e)| Vec3::from(e.initial_velocity).length())
                            .fold(0., f32::max)
                            .min(domain.max_speed);
                        let budget = remaining;
                        stats = Some(solver.step_with_inlets(
                            frame_idx,
                            time_s,
                            colliders,
                            speed,
                            |step, steps, palette, births| {
                                for &(ei, emitter) in &jets {
                                    if births.len() >= budget {
                                        break;
                                    }
                                    let seed = domain.seed.wrapping_add(
                                        (ei as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    );
                                    let mut batch = emitter.emit_substep(
                                        &domain, frame_idx, seed, budget, step, steps,
                                    )?;
                                    if !batch.is_empty() && !colliders.is_empty() {
                                        let end = f64::from(frame_idx)
                                            + f64::from(step + 1) / f64::from(steps);
                                        let posed: Vec<_> = colliders
                                            .iter()
                                            .zip(clearance)
                                            .filter(|(c, _)| c.enabled)
                                            .map(|(c, clearance)| {
                                                (
                                                    &c.shape,
                                                    c.pose(end, domain.frame_dt()),
                                                    clearance,
                                                )
                                            })
                                            .collect();
                                        let push_out = !emitter.id.starts_with("Prefill.");
                                        project_or_filter_births(
                                            &mut batch, &posed, &domain, end, dx, push_out,
                                        );
                                    }
                                    if emitter.phase.is_some() {
                                        palette.bind(ei, &mut batch);
                                    }
                                    batch.truncate(budget - births.len());
                                    births.extend(batch);
                                }
                                Ok(())
                            },
                        )?);
                        break;
                    }
                    stats = Some(solver.step_frame_synced(frame_idx, time_s, colliders)?);
                    remaining = max_particles.saturating_sub(solver.particle_count() as usize);
                }
                for (ei, emitter) in liquid_emitters.iter().enumerate() {
                    if remaining == 0 {
                        break;
                    }
                    if emitter.at_lip(&domain) != after_step {
                        continue;
                    }
                    // Mix frame_idx for continuous emitters so nozzles never repeat static bands
                    let frame_mix = if emitter.continuous {
                        (u64::from(frame_idx)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    } else {
                        0
                    };
                    let seed = domain
                        .seed
                        .wrapping_add((ei as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add(frame_mix);
                    let mut batch = emitter.emit_particles(&domain, frame_idx, seed, remaining)?;
                    // Project overlapping emitter seeds cleanly outside solid collider SDFs
                    // (with >= 0.5 * dx outward bias), or clip one-shot Prefill volumes and
                    // completely enclosed seeds that cannot escape into the domain.
                    if !active_colliders.is_empty() && !batch.is_empty() {
                        let push_out = !emitter.id.starts_with("Prefill.");
                        project_or_filter_births(
                            &mut batch,
                            &active_colliders,
                            &domain,
                            f64::from(frame_idx),
                            dx,
                            push_out,
                        );
                    }
                    if !batch.is_empty() {
                        if emitter.phase.is_some() {
                            solver.palette.bind(ei, &mut batch);
                        }
                        let new_total = solver.append_particles(&batch)?;
                        remaining = max_particles.saturating_sub(new_total as usize);
                    }
                }
            }
            let stats = stats.expect("the second pass steps the solver");
            liquid_tel = Some(LiquidTelemetry {
                band: stats.band,
                resident_bytes: stats.resident_bytes,
                substeps: stats.substeps,
                requested_substeps: stats.requested_substeps,
                primary_speed_clamps: stats.primary_speed_clamps,
                particle_count: stats.particle_count,
                whitewater_count: stats.whitewater_count,
                whitewater_rejected: stats.whitewater_rejected,
                stuck_particles: stats.stuck_particles,
                max_speed: stats.max_speed,
                step_ms: stats.step_ms,
                overflow_flags: stats.overflow_flags,
            });
        } else if self.sparse_liquid.is_some() {
            if self.is_cancelled() {
                return Err(FluidError::Cancelled);
            }
            let dx = domain.voxel_size();
            let active_colliders: Vec<_> = colliders
                .iter()
                .zip(clearance)
                .filter(|(c, _)| c.enabled)
                .map(|(c, clearance)| {
                    (
                        &c.shape,
                        c.pose(f64::from(frame_idx), domain.frame_dt()),
                        clearance,
                    )
                })
                .collect();
            let ctx = self
                .ctx
                .as_deref()
                .ok_or_else(|| FluidError::InvalidState("GPU context missing".into()))?;
            let palette = if liquid_emitters.iter().any(|e| e.phase.is_some()) {
                Some(crate::phase::Palette::new(&domain, liquid_emitters)?)
            } else {
                None
            };
            let sparse = self
                .sparse_liquid
                .as_mut()
                .ok_or_else(|| FluidError::InvalidState("sparse liquid solver missing".into()))?;
            let max_particles = domain.liquid.max_particles as usize;
            let mut remaining = max_particles.saturating_sub(sparse.total_particle_count());
            let mut emitted = Vec::new();
            for (ei, emitter) in liquid_emitters.iter().enumerate() {
                if remaining == 0 {
                    break;
                }
                let frame_mix = if emitter.continuous {
                    (u64::from(frame_idx)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                } else {
                    0
                };
                let seed = domain
                    .seed
                    .wrapping_add((ei as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add(frame_mix);
                let mut batch = emitter.emit_particles(&domain, frame_idx, seed, remaining)?;
                if !active_colliders.is_empty() && !batch.is_empty() {
                    let push_out = !emitter.id.starts_with("Prefill.");
                    project_or_filter_births(
                        &mut batch,
                        &active_colliders,
                        &domain,
                        f64::from(frame_idx),
                        dx,
                        push_out,
                    );
                }
                if !batch.is_empty() {
                    if emitter.phase.is_some()
                        && let Some(palette) = &palette
                    {
                        palette.bind(ei, &mut batch);
                    }
                    remaining = remaining.saturating_sub(batch.len());
                    emitted.extend(batch);
                }
            }
            if !emitted.is_empty() {
                sparse.append_particles(ctx, &emitted)?;
            }
            let frame_dt = domain.frame_dt();
            let speed = domain.max_speed.max(1.0e-3);
            let dt_cfl = domain.cfl * dx / speed;
            let min_substeps = domain.min_substeps.max(1);
            let max_substeps = domain.max_substeps.max(min_substeps);
            let requested = if dt_cfl.is_finite() && dt_cfl > 0.0 {
                ((frame_dt / dt_cfl).ceil() as u32).max(min_substeps)
            } else {
                max_substeps
            };
            let substeps = requested.clamp(min_substeps, max_substeps);
            let started = Instant::now();
            let stats =
                sparse.step_frame(ctx, frame_dt, time_s, domain.gravity, substeps, colliders)?;
            let particle_count = u32::try_from(sparse.total_particle_count()).unwrap_or(u32::MAX);
            liquid_tel = Some(LiquidTelemetry {
                band: None,
                resident_bytes: stats
                    .gpu_grid_bytes
                    .saturating_add(u64::from(particle_count).saturating_mul(80)),
                substeps,
                requested_substeps: requested,
                primary_speed_clamps: 0,
                particle_count,
                whitewater_count: 0,
                whitewater_rejected: 0,
                stuck_particles: 0,
                max_speed: 0.0,
                step_ms: started.elapsed().as_secs_f64() * 1000.0,
                overflow_flags: 0,
            });
        }

        if matches!(domain.mode, SolverMode::Gas | SolverMode::Coupled) {
            // Likewise, the gas phase always completes once the liquid phase has
            // advanced: bailing out here would advance liquid without gas and
            // desync the coupled frame.
            let local_gas_emitters = self.local_gas_emitters();
            let gas_emitters = local_gas_emitters.as_deref().unwrap_or(&self.gas_emitters);
            let solver = self
                .gas
                .as_mut()
                .ok_or_else(|| FluidError::InvalidState("gas solver missing".into()))?;
            let stats = solver.step_frame(frame_idx, time_s, gas_emitters, colliders)?;
            gas_tel = Some(GasTelemetry {
                substeps: stats.substeps,
                active_bricks: stats.active_bricks,
                max_temp_k: stats.max_temp_k,
                step_ms: stats.step_ms,
            });
        }

        let mut thin_film_tel = None;
        if self.thin_film_cfg.is_some() {
            if self.thin_film.is_none()
                && let Some(cfg) = self.thin_film_cfg.clone()
            {
                let ctx = self.ensure_gpu()?;
                self.thin_film = Some(ThinFilmSolver::new(ctx, cfg)?);
            }
            let part_view = self
                .liquid
                .as_ref()
                .map(|l| (l.particle_buffer(), l.particle_count()));
            if let Some(film) = self.thin_film.as_mut() {
                let film_colliders: &[Collider] =
                    local_colliders.as_deref().unwrap_or(&self.colliders);
                thin_film_tel =
                    Some(film.step_with_colliders(domain.frame_dt(), part_view, film_colliders)?);
            }
        }

        let mut shallow_water_tel = None;
        if self.shallow_water_cfg.is_some() {
            if self.shallow_water.is_none()
                && let Some(cfg) = self.shallow_water_cfg.clone()
            {
                let ctx = self.ensure_gpu()?;
                self.shallow_water = Some(ShallowWaterSolver::new(ctx, cfg)?);
            }
            if let Some(sw) = self.shallow_water.as_mut() {
                while sw.warmup_remaining() > 0 {
                    sw.step_warmup_one(domain.frame_dt(), &self.colliders)?;
                }
                // Legacy one-shot impulse: fire once on the first shot frame
                // after any warmup completes so warmup never dissipates or skips it.
                if !self.sw_impact_applied {
                    self.sw_impact_applied = true;
                    if self
                        .shallow_water_cfg
                        .as_ref()
                        .is_some_and(|c| c.capillary.is_none())
                        && let Some(first) =
                            self.liquid_emitters.iter().find(|e| e.is_active(frame_idx))
                        && let Some((c, r)) = emitter_bounds(&first.shape)
                    {
                        sw.apply_impact(c[0], c[1], r.max(0.25), 0.14, [0.0, 0.0], 1.6);
                    }
                }
                shallow_water_tel =
                    Some(sw.step_with_colliders(domain.frame_dt(), &self.colliders)?);
            }
        }

        let nested_export = {
            let d = self.require_domain()?;
            if d.nested.enabled {
                d.nested.export_dir.clone()
            } else {
                None
            }
        };
        if let Some(dir) = nested_export
            && (self.liquid.is_some() || self.sparse_liquid.is_some())
        {
            let path = Path::new(&dir);
            std::fs::create_dir_all(path)?;
            let snap = self.capture_nested_snapshot()?;
            crate::nested::write_bnst_file(
                path.join(crate::nested::snapshot_filename(frame_idx)),
                &snap,
            )?;
        }

        self.render_drops = None;
        self.frame = self.frame.saturating_add(1);
        if let Some(b) = liquid_tel.as_ref().and_then(|t| t.band) {
            let total = self.band_summary.get_or_insert_default();
            total.retired += u64::from(b.retired);
            total.refined += u64::from(b.refined);
            total.reseeded += u64::from(b.reseeded);
            total.deferred_seeds += u64::from(b.deferred_seeds);
            total.deferred_splits += u64::from(b.deferred_splits);
            total.peak_grid_volume_m3 = total.peak_grid_volume_m3.max(b.grid_volume_m3);
            total.grid_volume_m3 = b.grid_volume_m3;
            total.particle_volume_m3 = b.particle_volume_m3;
        }
        self.time_s += domain.frame_dt();
        let telemetry = FrameTelemetry {
            frame: self.frame,
            time_s: self.time_s,
            liquid: liquid_tel,
            gas: gas_tel,
            thin_film: thin_film_tel,
            shallow_water: shallow_water_tel,
        };
        self.last_telemetry = Some(telemetry.clone());
        Ok(telemetry)
    }

    /// Extract the 2D GPU thin-film rivulet displaced mesh (if a thin film is attached).
    pub fn extract_thin_film_mesh(
        &self,
        min_thickness_m: f32,
        visual_thickness_scale: f32,
    ) -> FluidResult<Option<FluidMesh>> {
        match self.thin_film.as_ref() {
            Some(film) => Ok(Some(
                film.extract_mesh(min_thickness_m, visual_thickness_scale)?,
            )),
            None => Ok(None),
        }
    }

    /// Extract the 2D GPU shallow-water wave/wake mesh (if shallow water is attached).
    pub fn extract_shallow_water_mesh(&self) -> FluidResult<Option<FluidMesh>> {
        match self.shallow_water.as_ref() {
            Some(sw) => Ok(Some(sw.extract_mesh()?)),
            None => Ok(None),
        }
    }

    /// Aggregate only executed frames; culling and seed demand are counts,
    /// not bytes or a proxy for the number of live surface particles.
    pub fn band_summary(&self) -> Option<&BandSummary> {
        self.band_summary.as_ref()
    }

    /// Actual live wgpu buffer lengths, including the staging high-water
    /// mark. Does not include graphics driver or pipeline cache overhead.
    pub fn liquid_live_bytes(&self) -> u64 {
        let solver_bytes = if let Some(sparse) = &self.sparse_liquid {
            sparse.stats().gpu_grid_bytes
                + u64::try_from(sparse.total_particle_count())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(80)
        } else {
            self.liquid
                .as_ref()
                .map_or(0, |s| s.last_stats().resident_bytes)
        };
        solver_bytes + self.mesher.as_ref().map_or(0, |m| m.live_buffer_bytes())
    }

    /// Estimated peak of solver-resident buffers plus mesher and readback capacity.
    pub fn liquid_buffer_bytes(&self) -> u64 {
        let solver_bytes = if let Some(sparse) = &self.sparse_liquid {
            sparse.stats().gpu_grid_bytes
                + u64::try_from(sparse.total_particle_count())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(80)
        } else {
            self.liquid
                .as_ref()
                .map_or(0, |s| s.last_stats().resident_bytes)
        };
        solver_bytes + self.mesher.as_ref().map_or(0, |m| m.reserved_bytes())
    }
    /// Actual linear sampling scale, after budget and device checks.
    pub fn surface_scale(&self) -> u32 {
        self.mesher
            .as_ref()
            .map(|m| m.config().meshing.surface_scale)
            .or_else(|| self.domain.as_ref().map(|d| d.meshing.surface_scale))
            .unwrap_or(1)
    }

    /// Extract a smooth liquid surface mesh via GPU anisotropic SDF + Marching Cubes.
    pub fn extract_mesh(&mut self) -> FluidResult<FluidMesh> {
        self.extract_ordered_mesh(false)
    }

    pub(crate) fn extract_ordered_mesh(&mut self, canonical: bool) -> FluidResult<FluidMesh> {
        let parts = self.extract_ordered_mesh_parts(canonical)?;
        parts.into_expanded(&self.transform)
    }

    pub(crate) fn extract_ordered_mesh_parts(
        &mut self,
        canonical: bool,
    ) -> FluidResult<ExtractedFluidMesh> {
        if self.is_cancelled() {
            return Err(FluidError::Cancelled);
        }
        let domain = self.require_domain()?.clone();
        if !matches!(domain.mode, SolverMode::Liquid | SolverMode::Coupled) {
            return Err(FluidError::InvalidState(
                "extract_mesh requires Liquid or Coupled solver mode".into(),
            ));
        }
        if !domain.meshing.enabled {
            return Ok(ExtractedFluidMesh::default());
        }
        if self.sparse_liquid.is_some() {
            return self.extract_sparse_mesh_parts(canonical);
        }
        let Some(liquid) = self.liquid.as_ref() else {
            return Ok(ExtractedFluidMesh::default());
        };
        let count = liquid.particle_count();
        if count == 0 && !liquid.has_grid_interior_liquid() {
            return Ok(ExtractedFluidMesh::default());
        }
        let local_domain = self.local_domain(&domain);
        if self.mesher.is_none() {
            let ctx = self.ensure_gpu()?;
            self.mesher = Some(GpuMesher::new(ctx, local_domain.clone())?);
        }
        let local_colliders = self.local_colliders();
        let colliders = local_colliders.as_deref().unwrap_or(&self.colliders);
        let (mut parts, optical) = {
            let liquid = self.liquid.as_ref().expect("liquid checked above");
            let mesher = self.mesher.as_mut().expect("mesher initialized above");
            let shapes: Vec<_> = colliders
                .iter()
                .filter(|c| c.enabled && c.shape.is_analytic())
                .map(|c| {
                    (
                        &c.shape,
                        c.pose(f64::from(self.frame), mesher.config().frame_dt()),
                    )
                })
                .collect();
            // Don't perform a deprojected collider read per SDF splat
            // in an empty scene. Triangle bands still count as obstacles.
            let obstacles = if colliders.iter().any(|c| c.enabled) {
                liquid.obstacle_sdf().clone()
            } else {
                mesher.empty_obstacles()
            };
            let parts = mesher.extract_with_solids_parts(
                liquid.particle_buffer(),
                count,
                &obstacles,
                liquid.grid_interior(),
                &shapes,
                canonical,
            )?;
            let optical = if mesher.config().liquid.v6 && mesher.config().liquid.uses_foam() {
                Some(liquid.optical_drops()?)
            } else {
                None
            };
            (parts, optical)
        };
        if let Some((mut points, mut fields)) = optical {
            if parts.ballistic_spheres.is_empty() {
                crate::mesher::foam::reconcile(
                    &parts.mesh,
                    &mut points,
                    &mut fields,
                    local_domain.voxel_size(),
                );
            } else {
                let mc_v = parts.mesh.positions.len();
                let mc_i = parts.mesh.indices.len();
                append_ballistic_spheres(
                    &mut parts.mesh,
                    &parts.ballistic_spheres,
                    &DomainTransform::identity(),
                )?;
                crate::mesher::foam::reconcile(
                    &parts.mesh,
                    &mut points,
                    &mut fields,
                    local_domain.voxel_size(),
                );
                parts.mesh.positions.truncate(mc_v);
                parts.mesh.normals.truncate(mc_v);
                parts.mesh.velocities.truncate(mc_v);
                parts.mesh.indices.truncate(mc_i);
            }
            self.render_drops = Some((points, fields));
        }
        self.transform_mesh_to_world(&mut parts.mesh);
        if !self.transform.is_identity() {
            for s in &mut parts.ballistic_spheres {
                s.centre = self.transform.point_local_to_world(s.centre);
                s.velocity = self.transform.dir_local_to_world(s.velocity);
            }
        }
        self.check_dry_witness_parts(&parts, &domain)?;
        Ok(parts)
    }

    fn transform_mesh_to_world(&self, mesh: &mut FluidMesh) {
        if self.transform.is_identity() {
            return;
        }
        for p in &mut mesh.positions {
            *p = self.transform.point_local_to_world(*p);
        }
        for n in &mut mesh.normals {
            *n = self.transform.dir_local_to_world(*n);
        }
        for v in &mut mesh.velocities {
            *v = self.transform.dir_local_to_world(*v);
        }
    }

    fn check_dry_witness(&self, mesh: &FluidMesh, domain: &DomainConfig) -> FluidResult<()> {
        if let Some(box_) = &domain.dry_witness
            && self.frame <= box_.through
            && let Some(point) = mesh.positions.iter().find(|p| box_.contains(**p))
        {
            return Err(FluidError::InvalidState(format!(
                "DRY_WITNESS F{}: liquid vertex at {point:?}. Check closed door, jamb and lintel geometry.",
                self.frame
            )));
        }
        Ok(())
    }

    fn check_dry_witness_parts(
        &self,
        parts: &ExtractedFluidMesh,
        domain: &DomainConfig,
    ) -> FluidResult<()> {
        self.check_dry_witness(&parts.mesh, domain)?;
        if let Some(box_) = &domain.dry_witness
            && self.frame <= box_.through
            && !parts.ballistic_spheres.is_empty()
        {
            let identity = self.transform.is_identity();
            for s in &parts.ballistic_spheres {
                for rn in ballistic_sphere_unit_normals() {
                    let rn = if identity {
                        rn.to_array()
                    } else {
                        self.transform.dir_local_to_world(rn.to_array())
                    };
                    let point = [
                        s.centre[0] + rn[0] * s.radius,
                        s.centre[1] + rn[1] * s.radius,
                        s.centre[2] + rn[2] * s.radius,
                    ];
                    if box_.contains(point) {
                        return Err(FluidError::InvalidState(format!(
                            "DRY_WITNESS F{}: liquid vertex at {point:?}. Check closed door, jamb and lintel geometry.",
                            self.frame
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn extract_sparse_mesh_parts(
        &mut self,
        canonical: bool,
    ) -> FluidResult<ExtractedFluidMesh> {
        let domain = self.require_domain()?.clone();
        if !domain.meshing.enabled {
            return Ok(ExtractedFluidMesh::default());
        }
        let ctx = self.ensure_gpu()?;
        let live: Vec<GpuParticle> = {
            let sparse = self
                .sparse_liquid
                .as_ref()
                .ok_or_else(|| FluidError::InvalidState("sparse liquid solver missing".into()))?;
            let all = sparse.read_particles(ctx.as_ref())?;
            all.into_iter()
                .filter(|p| {
                    p.c2_flags[3].to_bits() & 1 != 0
                        && p.pos_mass[..3].iter().all(|v| v.is_finite())
                })
                .collect()
        };
        if live.is_empty() {
            return Ok(ExtractedFluidMesh::default());
        }
        let dx = domain.voxel_size();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &live {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p.pos_mass[axis]);
                hi[axis] = hi[axis].max(p.pos_mass[axis]);
            }
        }
        let pad = 4.0 * dx;
        let mut domain_min = [0.0f32; 3];
        let mut resolution = [0u32; 3];
        for axis in 0..3 {
            let raw_min = ((lo[axis] - pad) / dx).floor() * dx;
            let raw_max = ((hi[axis] + pad) / dx).ceil() * dx;
            let span = ((raw_max - raw_min) / dx).ceil();
            if !raw_min.is_finite() || !raw_max.is_finite() || !span.is_finite() || span <= 0.0 {
                return Err(FluidError::InvalidGeometry(
                    "sparse mesh bounds are not finite".into(),
                ));
            }
            let cells = (span as u32).max(8);
            let cells = cells
                .checked_add(7)
                .and_then(|v| v.checked_div(8))
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| FluidError::InvalidGeometry("sparse mesh grid overflow".into()))?;
            domain_min[axis] = raw_min;
            resolution[axis] = cells;
        }
        let mut local_cfg = self.local_domain(&domain);
        local_cfg.domain_min = domain_min;
        local_cfg.domain_max = [
            domain_min[0] + resolution[0] as f32 * dx,
            domain_min[1] + resolution[1] as f32 * dx,
            domain_min[2] + resolution[2] as f32 * dx,
        ];
        local_cfg.resolution = resolution;
        local_cfg.liquid.sparse.enabled = false;
        let reuse = self
            .mesher
            .as_ref()
            .is_some_and(|m| m.config().resolution == resolution);
        if reuse {
            if let Some(mesher) = self.mesher.as_mut() {
                mesher.set_domain_bounds(local_cfg.domain_min, local_cfg.domain_max);
            }
        } else {
            self.mesher = Some(GpuMesher::new(Arc::clone(&ctx), local_cfg.clone())?);
        }
        let live_count = u32::try_from(live.len()).map_err(|_| FluidError::BufferOverflow {
            kind: "sparse mesh particles",
            needed: live.len() as u64,
            capacity: u64::from(u32::MAX),
        })?;
        let bytes = (live.len() as u64)
            .saturating_mul(std::mem::size_of::<GpuParticle>() as u64)
            .max(16);
        let particles_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse mesh particles"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&particles_buf, 0, bytemuck::cast_slice(&live));
        let local_colliders = self.local_colliders();
        let colliders = local_colliders.as_deref().unwrap_or(&self.colliders);
        let frame_dt = local_cfg.frame_dt();
        let shapes: Vec<_> = colliders
            .iter()
            .filter(|c| c.enabled && c.shape.is_analytic())
            .map(|c| (&c.shape, c.pose(f64::from(self.frame), frame_dt)))
            .collect();
        let mut parts = {
            let mesher = self
                .mesher
                .as_mut()
                .ok_or_else(|| FluidError::InvalidState("mesher missing".into()))?;
            let obstacles = mesher.empty_obstacles();
            mesher.extract_with_solids_parts(
                &particles_buf,
                live_count,
                &obstacles,
                None,
                &shapes,
                canonical,
            )?
        };
        self.transform_mesh_to_world(&mut parts.mesh);
        if !self.transform.is_identity() {
            for s in &mut parts.ballistic_spheres {
                s.centre = self.transform.point_local_to_world(s.centre);
                s.velocity = self.transform.dir_local_to_world(s.velocity);
            }
        }
        self.check_dry_witness_parts(&parts, &domain)?;
        Ok(parts)
    }

    /// Read active 8^3 sparse gas/smoke/fire bricks from GPU.
    pub fn extract_gas_frame(&mut self, threshold: f32) -> FluidResult<GasVolumeFrame> {
        if self.is_cancelled() {
            return Err(FluidError::Cancelled);
        }
        let domain = self.require_domain()?.clone();
        if !matches!(domain.mode, SolverMode::Gas | SolverMode::Coupled) {
            return Err(FluidError::InvalidState(
                "extract_gas_frame requires Gas or Coupled solver mode".into(),
            ));
        }
        self.ensure_solvers()?;
        let gas = self
            .gas
            .as_ref()
            .ok_or_else(|| FluidError::InvalidState("gas solver missing".into()))?;
        gas.extract_volume_frame(self.frame, threshold)
    }

    fn gas_vdb_frame(
        &mut self,
        include_velocity: bool,
    ) -> FluidResult<(GasVolumeFrame, VdbWriteOptions)> {
        let mut frame = self.extract_gas_frame(1e-3)?;
        let identity = self.transform.is_identity();
        if !identity {
            for brick in &mut frame.active_bricks {
                for velocity in &mut brick.velocity {
                    *velocity = self.transform.dir_local_to_world(*velocity);
                }
            }
        }
        let opts = VdbWriteOptions {
            include_velocity,
            affine_row_vector: (!identity).then(|| {
                self.transform
                    .to_vdb_affine_row_vector(frame.domain_min, frame.voxel_size)
            }),
        };
        Ok((frame, opts))
    }

    /// Export the current gas/smoke/fire frame directly as an OpenVDB 224 `.vdb` file
    /// readable natively by Blender 5.3 `Volume` objects.
    pub fn export_vdb(&mut self, path: &Path, include_velocity: bool) -> FluidResult<usize> {
        let (frame, opts) = self.gas_vdb_frame(include_velocity)?;
        vdb_writer::write_vdb_file_with_options(path, &frame, &opts)
    }

    /// Encode the current gas/smoke/fire frame as OpenVDB 224 bytes.
    pub fn export_vdb_bytes(&mut self, include_velocity: bool) -> FluidResult<Vec<u8>> {
        let (frame, opts) = self.gas_vdb_frame(include_velocity)?;
        vdb_writer::write_vdb_bytes_with_options(&frame, &opts)
    }

    /// Number of live liquid particles (dense or sparse solver).
    #[must_use]
    pub fn particle_count(&self) -> u32 {
        if let Some(sparse) = &self.sparse_liquid {
            return u32::try_from(sparse.total_particle_count()).unwrap_or(u32::MAX);
        }
        self.liquid
            .as_ref()
            .map_or(0, GpuLiquidSolver::particle_count)
    }

    /// Read current liquid particles in domain-local space.
    pub fn read_particles_local(&self) -> FluidResult<Vec<GpuParticle>> {
        let domain = self.require_domain()?;
        if !matches!(domain.mode, SolverMode::Liquid | SolverMode::Coupled) {
            return Err(FluidError::InvalidState(
                "read_particles requires Liquid or Coupled mode".into(),
            ));
        }
        if let Some(sparse) = &self.sparse_liquid {
            let ctx = self
                .ctx
                .as_deref()
                .ok_or_else(|| FluidError::InvalidState("sparse GPU context missing".into()))?;
            let mut particles = sparse.read_particles(ctx)?;
            particles.retain(|p| p.c2_flags[3].to_bits() & 1 != 0);
            return Ok(particles);
        }
        match self.liquid.as_ref() {
            Some(solver) => solver.read_particles(),
            None => Ok(Vec::new()),
        }
    }

    /// Read current liquid particles back to host memory in world space.
    pub fn read_particles(&self) -> FluidResult<Vec<GpuParticle>> {
        let mut particles = self.read_particles_local()?;
        if !self.transform.is_identity() {
            for p in &mut particles {
                let pos = self.transform.point_local_to_world([
                    p.pos_mass[0],
                    p.pos_mass[1],
                    p.pos_mass[2],
                ]);
                p.pos_mass[..3].copy_from_slice(&pos);
                let vel =
                    self.transform
                        .dir_local_to_world([p.vel_vol[0], p.vel_vol[1], p.vel_vol[2]]);
                p.vel_vol[..3].copy_from_slice(&vel);
            }
        }
        Ok(particles)
    }

    pub(crate) fn optical_drops(
        &self,
    ) -> FluidResult<(Vec<GpuWhitewater>, crate::sequence::PointFields)> {
        let (mut drops, fields) = if let Some(drops) = &self.render_drops {
            drops.clone()
        } else {
            self.liquid
                .as_ref()
                .ok_or_else(|| FluidError::InvalidState("missing liquid".into()))?
                .optical_drops()?
        };
        if !self.transform.is_identity() {
            for drop in &mut drops {
                let pos = self.transform.point_local_to_world([
                    drop.pos_life[0],
                    drop.pos_life[1],
                    drop.pos_life[2],
                ]);
                drop.pos_life[..3].copy_from_slice(&pos);
                let vel = self.transform.dir_local_to_world([
                    drop.vel_kind[0],
                    drop.vel_kind[1],
                    drop.vel_kind[2],
                ]);
                drop.vel_kind[..3].copy_from_slice(&vel);
            }
        }
        Ok((drops, fields))
    }

    /// Read current secondary whitewater particles in domain-local space.
    pub fn read_whitewater_local(&self) -> FluidResult<Vec<GpuWhitewater>> {
        let domain = self.require_domain()?;
        if !matches!(domain.mode, SolverMode::Liquid | SolverMode::Coupled) {
            return Err(FluidError::InvalidState(
                "read_whitewater requires Liquid or Coupled mode".into(),
            ));
        }
        if self.sparse_liquid.is_some() {
            return Ok(Vec::new());
        }
        match self.liquid.as_ref() {
            Some(solver) => solver.read_whitewater(),
            None => Ok(Vec::new()),
        }
    }

    /// Read current secondary whitewater (spray/foam/bubble) particles back to host memory.
    pub fn read_whitewater(&self) -> FluidResult<Vec<GpuWhitewater>> {
        let mut drops = self.read_whitewater_local()?;
        if !self.transform.is_identity() {
            for drop in &mut drops {
                let pos = self.transform.point_local_to_world([
                    drop.pos_life[0],
                    drop.pos_life[1],
                    drop.pos_life[2],
                ]);
                drop.pos_life[..3].copy_from_slice(&pos);
                let vel = self.transform.dir_local_to_world([
                    drop.vel_kind[0],
                    drop.vel_kind[1],
                    drop.vel_kind[2],
                ]);
                drop.vel_kind[..3].copy_from_slice(&vel);
            }
        }
        Ok(drops)
    }

    /// Capture the current local particle state as a coarse `BNST` snapshot.
    pub fn capture_nested_snapshot(&self) -> FluidResult<CoarseSnapshot> {
        let domain = self.require_domain()?.clone();
        let particles_local = self.read_particles_local()?;
        Ok(crate::nested::build_from_particles(
            self.frame,
            f64::from(self.time_s),
            domain.frame_dt(),
            domain.voxel_size(),
            domain.resolution,
            domain.domain_min,
            &self.transform,
            &particles_local,
            domain.nested.particles_per_cell,
        ))
    }

    /// Feed a coarse parent snapshot into this child's boundary band.
    pub fn apply_nested_snapshot(&mut self, snap: &CoarseSnapshot) -> FluidResult<NestedFeedStats> {
        self.ensure_solvers()?;
        let domain = self.require_domain()?.clone();
        let coarse = crate::nested::CoarseField::from_snapshot(snap);
        let mut particles_local = self.read_particles_local()?;
        let (seeded, stats) = crate::nested::apply_boundary_feed(
            &coarse,
            domain.domain_min,
            domain.resolution,
            domain.voxel_size(),
            &self.transform,
            domain.nested.band_cells,
            domain.nested.relax_rate,
            domain.nested.particles_per_cell,
            &mut particles_local,
            domain.seed,
            self.frame,
            domain.liquid.rest_density,
        );
        particles_local.extend(seeded);
        let cap = domain.liquid.max_particles as usize;
        if particles_local.len() > cap {
            particles_local.truncate(cap);
        }
        if self.sparse_liquid.is_some() {
            let ctx = self.require_ctx()?;
            if let Some(sparse) = self.sparse_liquid.as_mut() {
                sparse.upload_particles(ctx.as_ref(), &particles_local)?;
            }
        } else if let Some(liquid) = self.liquid.as_mut() {
            liquid.replace_particles(&particles_local)?;
        }
        Ok(stats)
    }

    /// Reset simulation state (frame=0, time=0, clear cancellation, clear GPU particle & grid buffers).
    pub fn reset(&mut self) -> FluidResult<()> {
        let _ = self.require_domain()?;
        self.render_drops = None;
        self.frame = 0;
        self.time_s = 0.0;
        self.cancelled.store(false, Ordering::SeqCst);
        self.last_telemetry = None;
        self.thin_film = None;
        self.shallow_water = None;
        self.sw_impact_applied = false;
        self.band_summary = None;
        self.sparse_liquid = None;
        self.sparse_window = None;
        self.last_window_stats = None;
        *self
            .skin_film
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = wetting::Film::default();
        if let Some(liquid) = self.liquid.as_mut() {
            liquid.reset()?;
        }
        if let Some(gas) = self.gas.as_mut() {
            gas.reset()?;
        }
        self.colliders_dirty = true;
        Ok(())
    }
}

/// Keep emitted liquid seeds strictly outside every active solid collider.
///
/// When `push_out` is true (wound emitters, nozzles touching a body/pipe),
/// seeds within `0.5 * dx` of (or inside) a collider are projected outward
/// along the collider SDF normal to `0.55 * dx` (guaranteeing `>= 0.5 * dx`
/// clearance after rounding) and any inward velocity component is removed.
/// Seeds that remain trapped (e.g. completely enclosed zero-volume pockets)
/// or leave the simulation domain are discarded. When `push_out` is false
/// (one-shot `Prefill.*` basin volumes), interior seeds are clipped directly
/// so mass does not pile up along thick basin walls.
fn project_or_filter_births(
    batch: &mut Vec<GpuParticle>,
    colliders: &[(&ColliderShape, ColliderPose, &Clearance)],
    domain: &DomainConfig,
    frame: f64,
    dx: f32,
    push_out: bool,
) {
    if colliders.is_empty() || batch.is_empty() {
        return;
    }
    let frame_dt = domain.frame_dt();
    let skin = if push_out { 0.5 * dx } else { 0.15 * dx };
    let target = 0.55 * dx;
    let margin = 1e-4 * dx;
    let dom_min = Vec3::from(domain.domain_min) + Vec3::splat(margin);
    let dom_max = Vec3::from(domain.domain_max) - Vec3::splat(margin);
    batch.retain_mut(|p| {
        let mut pos = Vec3::new(p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]);
        if colliders.iter().all(|(shape, pose, clearance)| {
            clearance.clear_at(shape, pose, frame, frame_dt, pos, skin)
        }) {
            return true;
        }
        if !push_out {
            return false;
        }
        let mut vel = Vec3::new(p.vel_vol[0], p.vel_vol[1], p.vel_vol[2]);
        for _ in 0..4 {
            let mut moved = false;
            for (shape, pose, clearance) in colliders {
                if clearance.clear_at(shape, pose, frame, frame_dt, pos, skin) {
                    continue;
                }
                let (normal, dist) = clearance.evaluate_at(shape, pose, frame, frame_dt, pos);
                if !dist.is_finite() {
                    return false;
                }
                if dist < target {
                    let dir = normal
                        .try_normalize()
                        .or_else(|| vel.try_normalize())
                        .unwrap_or(Vec3::Z);
                    pos += dir * (target - dist);
                    let vn = vel.dot(dir);
                    if vn < 0.0 {
                        vel -= dir * vn;
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if !pos.is_finite() || pos.cmplt(dom_min).any() || pos.cmpgt(dom_max).any() {
            return false;
        }
        if !colliders.iter().all(|(shape, pose, clearance)| {
            clearance.clear_at(shape, pose, frame, frame_dt, pos, skin)
        }) {
            return false;
        }
        p.pos_mass[0] = pos.x;
        p.pos_mass[1] = pos.y;
        p.pos_mass[2] = pos.z;
        p.vel_vol[0] = vel.x;
        p.vel_vol[1] = vel.y;
        p.vel_vol[2] = vel.z;
        true
    });
}

fn overlap_issue(emitter: &LiquidEmitter, collider: &Collider, frame: u32) -> SceneValidationIssue {
    SceneValidationIssue {
        code: "EMITTER_INSIDE_COLLIDER".into(),
        message: format!(
            "Liquid emitter '{}' overlaps solid collider '{}' at solver step {frame}.",
            emitter.id, collider.id
        ),
        fix_hint: format!(
            "Move or shrink '{}' so its entire source is outside '{}', or delay start_frame until the moving collider clears it.",
            emitter.id, collider.id
        ),
    }
}

/// Approximate radius for the optional shallow-water impact.
fn emitter_bounds(shape: &LiquidEmitterShape) -> Option<([f32; 3], f32)> {
    Some(match *shape {
        LiquidEmitterShape::Sphere { center, radius } => (center, radius),
        LiquidEmitterShape::Box { min, max } => {
            let lo = Vec3::from(min);
            let hi = Vec3::from(max);
            (((lo + hi) * 0.5).to_array(), (hi - lo).length() * 0.5)
        }
        LiquidEmitterShape::Cylinder {
            center,
            radius,
            height,
        } => (center, radius.max(0.5 * height)),
        LiquidEmitterShape::Jet { origin, radius, .. }
        | LiquidEmitterShape::WallSplat { origin, radius, .. } => (origin, radius),
        LiquidEmitterShape::CrownRing {
            center,
            major_radius,
            tube_radius,
            ..
        } => (center, major_radius + tube_radius),
        LiquidEmitterShape::MeshSurface { .. } => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::ColliderShape;
    use crate::emitter::{GasEmitterShape, LiquidEmitterShape};

    #[test]
    fn new_session_is_lazy_and_uninitialized() {
        let s = FluidSession::new();
        assert!(!s.is_initialized());
        assert_eq!(s.current_frame(), 0);
        assert!(s.adapter_summary().is_none());
    }

    #[test]
    fn step_and_extract_before_init_fail_cleanly() {
        let mut s = FluidSession::new();
        assert!(matches!(s.step_frame(), Err(FluidError::InvalidState(_))));
        assert!(matches!(s.extract_mesh(), Err(FluidError::InvalidState(_))));
        assert!(matches!(
            s.extract_gas_frame(1e-3),
            Err(FluidError::InvalidState(_))
        ));
        assert!(matches!(s.reset(), Err(FluidError::InvalidState(_))));
    }

    #[test]
    fn init_domain_rejects_invalid_config_without_gpu() {
        let mut s = FluidSession::new();
        let mut bad = DomainConfig::default();
        bad.gravity[2] = f32::NAN;
        assert!(matches!(
            s.init_domain(bad),
            Err(FluidError::InvalidConfig(_))
        ));
        assert!(!s.is_initialized());
    }

    #[test]
    fn cancel_short_circuits_and_reset_clears_cancel() {
        let mut s = FluidSession::new();
        s.init_domain(DomainConfig {
            resolution: [16, 16, 16],
            ..DomainConfig::default()
        })
        .unwrap();
        let handle = s.cancel_handle();
        handle.store(true, Ordering::SeqCst);
        assert!(s.is_cancelled());
        assert!(matches!(s.step_frame(), Err(FluidError::Cancelled)));
        assert!(matches!(s.extract_mesh(), Err(FluidError::Cancelled)));
        s.reset().unwrap();
        assert!(!s.is_cancelled());
    }

    #[test]
    fn mode_guards_reject_wrong_extract() {
        let mut s = FluidSession::new();
        s.init_domain(DomainConfig {
            mode: SolverMode::Gas,
            resolution: [16, 16, 16],
            ..DomainConfig::default()
        })
        .unwrap();
        assert!(matches!(s.extract_mesh(), Err(FluidError::InvalidState(_))));
        assert!(matches!(
            s.read_particles(),
            Err(FluidError::InvalidState(_))
        ));
    }

    #[test]
    fn emitters_and_obstacles_register_and_clear() {
        let mut s = FluidSession::new();
        s.init_domain(DomainConfig {
            resolution: [16, 16, 16],
            ..DomainConfig::default()
        })
        .unwrap();
        s.add_emitter(LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "drop".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 1.0],
                radius: 0.2,
            },
            initial_velocity: [0.0, 0.0, 0.0],
            continuous: false,
            particles_per_cell: 2,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            enabled: true,
        })
        .unwrap();
        s.add_gas_emitter(GasEmitter {
            id: "fire".into(),
            shape: GasEmitterShape::Sphere {
                center: [0.0, 0.0, 0.3],
                radius: 0.2,
            },
            density: 1.0,
            temperature_k: 1800.0,
            fuel: 1.0,
            speed: 2.0,
            emission_rate: 1.0,
            start_frame: 0,
            end_frame: None,
            enabled: true,
        })
        .unwrap();
        s.add_obstacle(Collider {
            id: "wall".into(),
            shape: ColliderShape::Plane {
                normal: [-1.0, 0.0, 0.0],
                offset: -0.5,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: true,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();
        assert_eq!(s.liquid_emitters().len(), 1);
        assert_eq!(s.gas_emitters().len(), 1);
        assert_eq!(s.obstacles().len(), 1);
        s.clear_emitters();
        s.clear_obstacles();
        assert!(s.liquid_emitters().is_empty());
        assert!(s.gas_emitters().is_empty());
        assert!(s.obstacles().is_empty());
    }
}

#[derive(Default, Debug, Clone, serde::Serialize)]
pub struct BandSummary {
    pub retired: u64,
    pub refined: u64,
    pub reseeded: u64,
    pub deferred_seeds: u64,
    pub deferred_splits: u64,
    pub peak_grid_volume_m3: f64,
    pub grid_volume_m3: f64,
    pub particle_volume_m3: f64,
}
