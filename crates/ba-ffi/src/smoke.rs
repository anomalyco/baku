use super::*;
use ba_fluid_gpu::{
    BoundaryMask, DomainConfig, GasConfig, GasPreset, SolverMode,
    collider::{Collider, ColliderShape, TriangleMeshData},
    emitter::{GasEmitter, GasEmitterShape},
    session::FluidSession,
    vdb_writer,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaSmoke {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub grid: [u32; 3],
    pub fps: f32,
    pub center: [f32; 3],
    pub radius: f32,
    pub first: u32,
    pub last: u32,
    pub density: f32,
    pub temperature_k: f32,
    pub speed: f32,
    pub emission_rate: f32,
    pub color: [f32; 3],
    pub density_scale: f32,
    pub anisotropy: f32,
    pub threshold: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaGasEmitter {
    pub shape: u32,
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub density: f32,
    pub temperature_k: f32,
    pub fuel: f32,
    pub speed: f32,
    pub emission_rate: f32,
    pub start_frame: u32,
    pub end_frame: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaSmokeEx {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub grid: [u32; 3],
    pub fps: f32,
    pub preset: u32,
    pub open_boundaries: u32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub vortex_strength: f32,
    pub buoyancy_alpha: f32,
    pub buoyancy_beta: f32,
    pub vorticity: f32,
    pub density_dissipation: f32,
    pub temp_cooling: f32,
    pub burn_rate: f32,
    pub heat_release_k: f32,
    pub soot_rate: f32,
    pub expansion_rate: f32,
    pub color: [f32; 3],
    pub density_scale: f32,
    pub anisotropy: f32,
    pub threshold: f32,
    pub emission_strength: f32,
    pub emission_color: [f32; 3],
    pub blackbody_intensity: f32,
    pub blackbody_tint: [f32; 3],
    pub temperature_scale: f32,
}

#[derive(Clone, Copy)]
struct VolumeOptics {
    min: [f32; 3],
    max: [f32; 3],
    first: u32,
    color: [f32; 3],
    density_scale: f32,
    anisotropy: f32,
    threshold: f32,
    emission_strength: f32,
    emission_color: [f32; 3],
    blackbody_intensity: f32,
    blackbody_tint: [f32; 3],
    temperature: f32,
}

pub(super) struct Smoke {
    sim: FluidSession,
    optics: VolumeOptics,
}

impl Smoke {
    pub(super) fn bounds(&self, frame: u32) -> Option<[[f32; 3]; 2]> {
        (frame > self.optics.first).then_some([self.optics.min, self.optics.max])
    }

    fn sample(&mut self, frame: u32) -> anyhow::Result<Vec<u8>> {
        if frame < self.sim.current_frame() {
            self.sim.reset()?;
        }
        while self.sim.current_frame() < frame {
            self.sim.step_frame()?;
        }
        Ok(vdb_writer::write_vdb_bytes(
            &self.sim.extract_gas_frame(self.optics.threshold)?,
            false,
        )?)
    }

    pub fn append(
        &mut self,
        g: &mut ba_data_abi::scene_graph::Scene,
        i: usize,
        frame: u32,
    ) -> anyhow::Result<()> {
        if frame <= self.optics.first {
            return Ok(());
        }
        let bytes = self.sample(frame)?;
        let o = self.optics;
        ba_core::blend_bridge::add_smoke_ex(
            g,
            scene::id(7, i),
            &format!("Smoke.{i}"),
            bytes,
            o.color,
            o.density_scale,
            o.anisotropy,
            o.emission_strength,
            o.emission_color,
            o.blackbody_intensity,
            o.blackbody_tint,
            o.temperature,
        )
    }
}

/// # Safety
/// cfg points to an initialized smoke domain; out receives its index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_smoke(
    scene: u64,
    cfg: *const BaSmoke,
    out: *mut u32,
) -> BaStatus {
    dynamics::edit_scene(scene, &[], |d, _| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let out = pointer(out)?;
        if !c
            .color
            .into_iter()
            .chain([c.density_scale, c.threshold])
            .all(|v| v.is_finite() && v >= 0.)
            || !(-1.0..=1.).contains(&c.anisotropy)
        {
            return Err(invalid("invalid volume optics"));
        }
        let (gravity, wind, vortex) =
            dynamics::combine_force_fields(&d.film.force_fields, [0.0, 0.0, -9.81], [0.0; 3], 0);
        let mut sim = FluidSession::new();
        sim.init_domain(DomainConfig {
            mode: SolverMode::Gas,
            resolution: c.grid,
            domain_min: c.min,
            domain_max: c.max,
            gravity,
            wind,
            vortex_strength: vortex,
            fps: c.fps,
            ..Default::default()
        })
        .map_err(engine)?;
        sim.add_gas_emitter(GasEmitter {
            id: "Smoke".into(),
            shape: GasEmitterShape::Sphere {
                center: c.center,
                radius: c.radius,
            },
            density: c.density,
            temperature_k: c.temperature_k,
            fuel: 0.,
            speed: c.speed,
            emission_rate: c.emission_rate,
            start_frame: c.first,
            end_frame: Some(c.last),
            enabled: true,
        })
        .map_err(engine)?;
        let optics = VolumeOptics {
            min: c.min,
            max: c.max,
            first: c.first,
            color: c.color,
            density_scale: c.density_scale,
            anisotropy: c.anisotropy,
            threshold: c.threshold,
            emission_strength: 0.0,
            emission_color: [1.0; 3],
            blackbody_intensity: 0.0,
            blackbody_tint: [1.0; 3],
            temperature: 1000.0,
        };
        unsafe { out.write(d.film.smoke.len() as u32) };
        d.film.smoke.push(Arc::new(Mutex::new(Smoke { sim, optics })));
        Ok(())
    })
}

/// # Safety
/// cfg, emitters (emitter_count items), colliders (collider_count mesh IDs), and out are valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_smoke_ex(
    scene: u64,
    cfg: *const BaSmokeEx,
    emitters: *const BaGasEmitter,
    emitter_count: usize,
    colliders: *const u32,
    collider_count: usize,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let emit_list = unsafe { slice(emitters, emitter_count)? };
        let col_ids = unsafe { slice(colliders, collider_count)? };
        let out = pointer(out)?;
        dynamics::edit_document(scene, col_ids, |d, map| {
        if emit_list.is_empty() {
            return Err(invalid("smoke_ex requires at least one gas emitter"));
        }
        if !c
            .color
            .into_iter()
            .chain(c.emission_color)
            .chain(c.blackbody_tint)
            .chain([
                c.density_scale,
                c.threshold,
                c.emission_strength,
                c.blackbody_intensity,
                c.temperature_scale,
            ])
            .all(|v| v.is_finite() && v >= 0.)
            || !(-1.0..=1.).contains(&c.anisotropy)
        {
            return Err(invalid("invalid smoke_ex volume/blackbody optics"));
        }
        let preset = match c.preset {
            0 => GasPreset::Smoke,
            1 => GasPreset::Fire,
            2 => GasPreset::Explosion,
            3 => GasPreset::Steam,
            4 => GasPreset::Custom,
            _ => return Err(invalid("unknown gas preset (0=Smoke,1=Fire,2=Explosion,3=Steam,4=Custom)")),
        };
        let mut gas = GasConfig::from_preset(preset);
        if c.buoyancy_alpha.is_finite() && c.buoyancy_alpha >= 0.0 {
            gas.buoyancy_alpha = c.buoyancy_alpha;
        }
        if c.buoyancy_beta.is_finite() && c.buoyancy_beta >= 0.0 {
            gas.buoyancy_beta = c.buoyancy_beta;
        }
        if c.vorticity.is_finite() && c.vorticity >= 0.0 {
            gas.vorticity = c.vorticity;
        }
        if c.density_dissipation.is_finite() && c.density_dissipation >= 0.0 {
            gas.density_dissipation = c.density_dissipation;
        }
        if c.temp_cooling.is_finite() && c.temp_cooling >= 0.0 {
            gas.temp_cooling = c.temp_cooling;
        }
        if c.burn_rate.is_finite() && c.burn_rate >= 0.0 {
            gas.burn_rate = c.burn_rate;
        }
        if c.heat_release_k.is_finite() && c.heat_release_k >= 0.0 {
            gas.heat_release_k = c.heat_release_k;
        }
        if c.soot_rate.is_finite() && c.soot_rate >= 0.0 {
            gas.soot_rate = c.soot_rate;
        }
        if c.expansion_rate.is_finite() && c.expansion_rate >= 0.0 {
            gas.expansion_rate = c.expansion_rate;
        }
        let boundaries = BoundaryMask {
            x_min_closed: c.open_boundaries & 1 == 0,
            x_max_closed: c.open_boundaries & 2 == 0,
            y_min_closed: c.open_boundaries & 4 == 0,
            y_max_closed: c.open_boundaries & 8 == 0,
            z_min_closed: c.open_boundaries & 16 == 0,
            z_max_closed: c.open_boundaries & 32 == 0,
        };
        let (gravity, wind, field_vortex) =
            dynamics::combine_force_fields(&d.film.force_fields, c.gravity, c.wind, 0);
        let mut sim = FluidSession::new();
        sim.init_domain(DomainConfig {
            mode: SolverMode::Gas,
            resolution: c.grid,
            domain_min: c.min,
            domain_max: c.max,
            gravity,
            wind,
            vortex_strength: c.vortex_strength + field_vortex,
            fps: c.fps,
            boundaries,
            gas,
            ..Default::default()
        })
        .map_err(engine)?;
        let mut min_first = u32::MAX;
        for (idx, e) in emit_list.iter().enumerate() {
            min_first = min_first.min(e.start_frame);
            let shape = match e.shape {
                0 => GasEmitterShape::Sphere {
                    center: e.center,
                    radius: e.size[0],
                },
                1 => GasEmitterShape::Box {
                    center: e.center,
                    half_extents: e.size,
                },
                2 => GasEmitterShape::Cylinder {
                    center: e.center,
                    radius: e.size[0],
                    half_height: e.size[1],
                },
                _ => return Err(invalid("gas emitter shape must be 0=Sphere, 1=Box, 2=Cylinder")),
            };
            sim.add_gas_emitter(GasEmitter {
                id: format!("GasEmitter.{idx}"),
                shape,
                density: e.density,
                temperature_k: e.temperature_k,
                fuel: e.fuel,
                speed: e.speed,
                emission_rate: e.emission_rate,
                start_frame: e.start_frame,
                end_frame: (e.end_frame != u32::MAX).then_some(e.end_frame),
                enabled: true,
            })
            .map_err(engine)?;
        }
        let s0 = d.film.geometry(&d.scene, 0)?;
        for &mid in col_ids {
            let local_mid = map.get(&mid).copied().unwrap_or(mid);
            let (tri, _) = model::world_in(&s0, local_mid)?;
            let shape = ColliderShape::TriangleMesh(TriangleMeshData {
                vertices: tri.positions,
                triangles: tri.indices,
            });
            sim.add_obstacle(Collider {
                id: format!("GasCollider.{mid}"),
                shape,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                keyframes: Vec::new(),
                pivot: None,
                sticky: false,
                friction_override: None,
                adhesion_override: None,
                enabled: true,
            })
            .map_err(engine)?;
        }
        let optics = VolumeOptics {
            min: c.min,
            max: c.max,
            first: if min_first == u32::MAX { 0 } else { min_first },
            color: c.color,
            density_scale: c.density_scale,
            anisotropy: c.anisotropy,
            threshold: c.threshold,
            emission_strength: c.emission_strength,
            emission_color: c.emission_color,
            blackbody_intensity: c.blackbody_intensity,
            blackbody_tint: c.blackbody_tint,
            temperature: if c.temperature_scale > 0.0 {
                c.temperature_scale
            } else {
                1000.0
            },
        };
        unsafe { out.write(d.film.smoke.len() as u32) };
        d.film.smoke.push(Arc::new(Mutex::new(Smoke { sim, optics })));
        Ok(())
        })
    })
}

/// # Safety
/// path is a NUL-terminated output path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_vdb(
    scene: u64,
    id: u32,
    frame: u32,
    path: *const c_char,
) -> BaStatus {
    boundary(|| {
        let smoke = if engine::is_engine_scene(scene) {
            engine::with_engine(scene, |ctx| {
                ctx.overlay
                    .doc
                    .as_ref()
                    .and_then(|doc| doc.film.smoke.get(id as usize))
                    .cloned()
                    .ok_or_else(|| invalid("smoke index"))
            })?
        } else {
            with(&SCENES, scene, |d| {
                d.film
                    .smoke
                    .get(id as usize)
                    .cloned()
                    .ok_or_else(|| invalid("smoke index"))
            })?
        };
        let mut guard = smoke.lock().map_err(|_| engine("smoke lock poisoned"))?;
        fs::write(
            unsafe { path_text(path)? },
            guard.sample(frame).map_err(engine)?,
        )
        .map_err(io)
    })
}