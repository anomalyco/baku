//! Two-way GPU snow-liquid coupling coordinator and C ABI entry point.
//!
//! Zero-overhead invariant:
//! - When a scene has only liquids, only snow, non-overlapping domains, or
//!   coupling explicitly disabled, [`prepare_coupled_frame`] returns
//!   immediately without allocating coupling buffers or running extra passes.
//! - When overlapping snow and liquid sources coexist and coupling is enabled
//!   (the smart default), both solvers step lockstep frame-by-frame on the
//!   shared `GpuContext` with zero per-substep CPU readbacks, caching every
//!   solved frame under the combined coupled BLAKE3 key so backward seeks and
//!   warm re-renders stay instant.

use super::*;
use ba_snow_gpu::{CoupledStepper, SnowLiquidCoupling, overlap_bounds};

/// C ABI configuration for two-way GPU snow-liquid coupling. Mirrors `baku.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaSnowLiquidCoupling {
    pub enabled: u32,
    pub momentum_transfer: f32,
    pub wet_rate: f32,
    pub melt_rate: f32,
    pub porosity_drag: f32,
    pub stain_absorption: f32,
    pub stain_wicking: f32,
    pub stain_color: [f32; 3],
    pub solid_threshold: f32,
    pub liquid_temp_c: f32,
    pub snow_temp_c: f32,
    pub thermal_conductance: f32,
}

impl Default for BaSnowLiquidCoupling {
    fn default() -> Self {
        let d = SnowLiquidCoupling::default();
        Self {
            enabled: u32::from(d.enabled),
            momentum_transfer: d.momentum_transfer,
            wet_rate: d.wet_rate,
            melt_rate: d.melt_rate,
            porosity_drag: d.porosity_drag,
            stain_absorption: d.stain_absorption,
            stain_wicking: d.stain_wicking,
            stain_color: d.stain_color,
            solid_threshold: d.solid_threshold,
            liquid_temp_c: d.liquid_temp_c,
            snow_temp_c: d.snow_temp_c,
            thermal_conductance: d.thermal_conductance,
        }
    }
}

impl From<BaSnowLiquidCoupling> for SnowLiquidCoupling {
    fn from(c: BaSnowLiquidCoupling) -> Self {
        Self {
            enabled: c.enabled != 0,
            momentum_transfer: c.momentum_transfer,
            wet_rate: c.wet_rate,
            melt_rate: c.melt_rate,
            porosity_drag: c.porosity_drag,
            stain_absorption: c.stain_absorption,
            stain_wicking: c.stain_wicking,
            stain_color: c.stain_color,
            solid_threshold: c.solid_threshold,
            liquid_temp_c: c.liquid_temp_c,
            snow_temp_c: c.snow_temp_c,
            thermal_conductance: c.thermal_conductance,
        }
    }
}

fn hash_coupling(
    liq_hash: [u8; 32],
    snow_hash: [u8; 32],
    cfg: &SnowLiquidCoupling,
    resolved_stain: [f32; 3],
    resolved_temp_c: f32,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"ba_snow_liquid_coupled_v3");
    h.update(&liq_hash);
    h.update(&snow_hash);
    h.update(&[u8::from(cfg.enabled)]);
    for v in [
        cfg.momentum_transfer,
        cfg.wet_rate,
        cfg.melt_rate,
        cfg.porosity_drag,
        cfg.stain_absorption,
        cfg.stain_wicking,
        resolved_stain[0],
        resolved_stain[1],
        resolved_stain[2],
        cfg.solid_threshold,
        resolved_temp_c,
        cfg.snow_temp_c,
        cfg.thermal_conductance,
    ] {
        h.update(&v.to_bits().to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Configure two-way GPU snow-liquid coupling on a scene.
/// Passing null resets to smart defaults (auto-enabled when overlapping snow
/// and liquid coexist).
///
/// # Safety
/// `cfg` must be null or point to one initialized [`BaSnowLiquidCoupling`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_couple_snow_liquid(
    scene: u64,
    cfg: *const BaSnowLiquidCoupling,
) -> BaStatus {
    boundary(|| {
        let parsed = if cfg.is_null() {
            None
        } else {
            let raw = unsafe { cfg.read() };
            let c = SnowLiquidCoupling::from(raw);
            c.validate().map_err(|e| invalid(&e.to_string()))?;
            Some(c)
        };
        if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                let doc = ctx.overlay.ensure_doc();
                doc.film.snow_liquid_coupling = parsed;
                // Invalidate materialized fluid objects so a toggle takes effect immediately.
                ctx.overlay.liquid_sources_gen = ctx.overlay.liquid_sources_gen.wrapping_add(1);
                ctx.overlay.snow_sources_gen = ctx.overlay.snow_sources_gen.wrapping_add(1);
                ctx.overlay.materialized_key = None;
                Ok(())
            })
        } else {
            with(&SCENES, scene, |doc| {
                doc.film.snow_liquid_coupling = parsed;
                doc.edited = true;
                Ok(())
            })
        }
    })
}

/// Synchronizes any overlapping `(liquid, snow)` pairs up to `frame` on GPU
/// before either source is sampled or materialized.
///
/// Zero-overhead fast path: returns immediately when either source list is
/// empty, coupling is explicitly disabled, or no bounding boxes overlap.
/// Assign deterministic coupled cache keys (and default coupled liquid
/// `cache_dir` under `<snow_cache_dir>/liquid`) without stepping the GPU solver.
pub(crate) fn sync_coupled_cache_keys(doc: &Document) -> anyhow::Result<()> {
    if doc.film.liquids.is_empty() || doc.film.snow.is_empty() {
        return Ok(());
    }
    let base_cfg = doc.film.snow_liquid_coupling.unwrap_or_default();
    if !base_cfg.enabled {
        return Ok(());
    }
    for sn_arc in &doc.film.snow {
        let mut sn = sn_arc
            .lock()
            .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
        let (s_min, s_max) = sn.domain_bounds();
        let s_hash = sn.config_hash();
        let mut matched = None;
        for (li, liq_arc) in doc.film.liquids.iter().enumerate() {
            let liq = liq_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;
            if let Some(info) = liq.coupling_info()
                && overlap_bounds(info.min, info.max, s_min, s_max).is_some()
            {
                matched = Some((li, info.config_hash, info.auto_stain_color, info.auto_temp_c));
                break;
            }
        }
        let Some((liq_idx, l_hash, auto_stain, auto_temp_c)) = matched else {
            continue;
        };
        let mut liq = doc.film.liquids[liq_idx]
            .lock()
            .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;
        let resolved_stain = base_cfg.resolved_stain_color(auto_stain);
        let resolved_temp_c = base_cfg.resolved_liquid_temp_c(auto_temp_c);
        let cfg = SnowLiquidCoupling {
            stain_color: resolved_stain,
            liquid_temp_c: resolved_temp_c,
            ..base_cfg
        };
        let coupled_hash = hash_coupling(l_hash, s_hash, &cfg, resolved_stain, resolved_temp_c);
        if let Some(dir) = sn.cache_dir() {
            liq.set_cache_dir_if_unset(dir.join("liquid"), sn.is_auto_cache())?;
        }
        liq.set_coupled_hash(coupled_hash);
        sn.set_coupled_hash(coupled_hash);
    }
    Ok(())
}

pub(crate) fn prepare_coupled_frame(doc: &Document, frame: u32) -> anyhow::Result<()> {
    prepare_coupled_frame_with_scratch(doc, frame, true)
}

pub(crate) fn prepare_coupled_frame_with_scratch(
    doc: &Document,
    frame: u32,
    release_scratch_on_target: bool,
) -> anyhow::Result<()> {
    if doc.film.liquids.is_empty() || doc.film.snow.is_empty() {
        return Ok(());
    }
    let base_cfg = doc.film.snow_liquid_coupling.unwrap_or_default();
    if !base_cfg.enabled {
        // Ensure any previously coupled sources clear their coupled key override
        // so uncoupled caches are used cleanly.
        for liq in &doc.film.liquids {
            let mut g = liq
                .lock()
                .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;
            g.clear_coupled_hash();
        }
        for sn in &doc.film.snow {
            let mut g = sn
                .lock()
                .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
            g.clear_coupled_hash();
        }
        return Ok(());
    }

    // Match each snow source with overlapping live GPU liquid sources.
    for sn_arc in &doc.film.snow {
        let mut sn = sn_arc
            .lock()
            .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
        if frame > sn.last_frame() {
            continue;
        }
        let (s_min, s_max) = sn.domain_bounds();
        let s_hash = sn.config_hash();

        // Find the first overlapping live GPU liquid source for this snow solver.
        let mut matched = None;
        for (li, liq_arc) in doc.film.liquids.iter().enumerate() {
            let liq = liq_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;
            if let Some(info) = liq.coupling_info()
                && overlap_bounds(info.min, info.max, s_min, s_max).is_some()
            {
                matched = Some((li, info.config_hash, info.auto_stain_color, info.auto_temp_c));
                break;
            }
        }
        let Some((liq_idx, l_hash, auto_stain, auto_temp_c)) = matched else {
            sn.clear_coupled_hash();
            continue;
        };

        let mut liq = doc.film.liquids[liq_idx]
            .lock()
            .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;

        let resolved_stain = base_cfg.resolved_stain_color(auto_stain);
        let resolved_temp_c = base_cfg.resolved_liquid_temp_c(auto_temp_c);
        let cfg = SnowLiquidCoupling {
            stain_color: resolved_stain,
            liquid_temp_c: resolved_temp_c,
            ..base_cfg
        };
        let coupled_hash = hash_coupling(l_hash, s_hash, &cfg, resolved_stain, resolved_temp_c);

        if let Some(dir) = sn.cache_dir() {
            liq.set_cache_dir_if_unset(dir.join("liquid"), sn.is_auto_cache())?;
        }
        liq.set_coupled_hash(coupled_hash);
        sn.set_coupled_hash(coupled_hash);

        // Instant O(1) cache hit if both sides already have `frame` cached for this coupled config!
        if liq.has_cached_frame(coupled_hash, frame) && sn.has_cached_frame(coupled_hash, frame)? {
            continue;
        }

        // Determine if we can resume incrementally from the live coupled solvers
        // or if we need to reset both cleanly to frame 0 (e.g. backward seek or hash change).
        let can_resume = liq.active_coupled_hash() == Some(coupled_hash)
            && sn.active_coupled_hash() == Some(coupled_hash)
            && sn.live_frame().is_some_and(|sf| sf <= frame)
            && liq.live_frame().is_some_and(|lf| lf <= frame);

        if !can_resume {
            liq.reset_for_coupling(coupled_hash)?;
            sn.reset_for_coupling(coupled_hash)?;
            // Initialize frame 0 cleanly (handling liquid prefill if present).
            let (fluid_sim, has_prefill) = liq.coupled_sim_mut()?;
            let snow_session = sn.coupled_session_mut()?;
            CoupledStepper::prepare(fluid_sim, snow_session, &cfg)
                .map_err(|e| anyhow::anyhow!(e))?;
            if has_prefill {
                if let Some(ls) = fluid_sim.liquid_solver()
                    && let Some(bufs) = ls.dynamic_solid_buffers()
                {
                    snow_session
                        .solver_mut()
                        .rasterize_to_liquid(&bufs, &cfg)
                        .map_err(|e| anyhow::anyhow!(e))?;
                }
                fluid_sim.step_frame()?;
            }
            let has_disk_cache = sn.cache_dir().is_some();
            if frame == 0 || has_disk_cache || frame <= 8 {
                if !liq.has_cached_frame(coupled_hash, 0) {
                    liq.capture_and_cache_frame(coupled_hash, 0)?;
                }
                if !sn.has_cached_frame(coupled_hash, 0)? {
                    sn.capture_and_cache_frame(
                        coupled_hash,
                        0,
                        frame == 0 && release_scratch_on_target,
                    )?;
                }
            }
        }

        let has_disk_cache = sn.cache_dir().is_some();
        let mut cur = sn.live_frame().unwrap_or(0);
        while cur < frame {
            let next = cur + 1;
            {
                let (fluid_sim, _) = liq.coupled_sim_mut()?;
                let snow_session = sn.coupled_session_mut()?;
                CoupledStepper::step_frame(fluid_sim, snow_session, &cfg)
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
            liq.record_coupled_step();
            sn.record_coupled_step();
            let is_target = next == frame;
            // Without a disk cache, skip meshing frames far behind the target
            // (retaining a small recent window for short backward seeks).
            let should_capture = is_target || has_disk_cache || frame.saturating_sub(next) <= 8;
            if should_capture {
                if is_target || !liq.has_cached_frame(coupled_hash, next) {
                    liq.capture_and_cache_frame(coupled_hash, next)?;
                }
                if is_target || !sn.has_cached_frame(coupled_hash, next)? {
                    sn.capture_and_cache_frame(
                        coupled_hash,
                        next,
                        is_target && release_scratch_on_target,
                    )?;
                }
            }
            cur = next;
        }
    }
    Ok(())
}