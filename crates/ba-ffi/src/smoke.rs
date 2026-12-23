use super::*;
use ba_fluid_gpu::{
    DomainConfig, SolverMode,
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
pub(super) struct Smoke {
    sim: FluidSession,
    cfg: BaSmoke,
}
impl Smoke {
    pub(super) fn bounds(&self, frame: u32) -> Option<[[f32; 3]; 2]> {
        (frame > self.cfg.first).then_some([self.cfg.min, self.cfg.max])
    }

    fn sample(&mut self, frame: u32) -> anyhow::Result<Vec<u8>> {
        if frame < self.sim.current_frame() {
            self.sim.reset()?;
        }
        while self.sim.current_frame() < frame {
            self.sim.step_frame()?;
        }
        Ok(vdb_writer::write_vdb_bytes(
            &self.sim.extract_gas_frame(self.cfg.threshold)?,
            false,
        )?)
    }
    pub fn append(
        &mut self,
        g: &mut ba_scene_graph::Scene,
        i: usize,
        frame: u32,
    ) -> anyhow::Result<()> {
        if frame <= self.cfg.first {
            return Ok(());
        }
        let bytes = self.sample(frame)?;
        let c = self.cfg;
        ba_core::blend_bridge::add_smoke(
            g,
            scene::id(7, i),
            &format!("Smoke.{i}"),
            bytes,
            c.color,
            c.density_scale,
            c.anisotropy,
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
    film::edit(scene, |d| {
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
        let mut sim = FluidSession::new();
        sim.init_domain(DomainConfig {
            mode: SolverMode::Gas,
            resolution: c.grid,
            domain_min: c.min,
            domain_max: c.max,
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
        unsafe { out.write(d.film.smoke.len() as u32) };
        d.film.smoke.push(Arc::new(Mutex::new(Smoke { sim, cfg: c })));
        Ok(())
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
        with(&SCENES, scene, |d| {
            let smoke = d
                .film
                .smoke
                .get(id as usize)
                .ok_or_else(|| invalid("smoke index"))?;
            let mut guard = smoke.lock().map_err(|_| engine("smoke lock poisoned"))?;
            fs::write(unsafe { path_text(path)? }, guard.sample(frame).map_err(engine)?).map_err(io)
        })
    })
}
