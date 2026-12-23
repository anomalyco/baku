//! Native GPU sources live with their scene; only the requested surface is
//! transferred. Absolute seeks replay the solver if necessary.
use super::*;
use ba_fluid_gpu::{
    AirShearConfig, DomainConfig, GpuWhitewater, LiquidPreset, LiquidRecipe,
    emitter::{EmitterKeyframe, LiquidEmitter, LiquidEmitterShape},
    mesher::FluidMesh,
    precipitation::{PrecipitationField, PuddlePreset, RainConfig, RainPreset},
    sequence::{Layer, Sequence, Surface},
    session::FluidSession,
};
use std::path::PathBuf;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaJet {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub grid: [u32; 3],
    pub fps: f32,
    pub origin: [f32; 3],
    pub velocity: [f32; 3],
    pub radius: f32,
    pub first: u32,
    pub last: u32,
    pub rate: f32,
    pub weber: f32,
    pub eject: f32,
    pub spread: f32,
    pub turbulence: f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaRain {
    pub drops: u32,
    pub seed: u32,
    pub fps: f32,
    pub rate_mm_hr: f32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub wind: [f32; 2],
    pub center: [f32; 2],
    pub radius: [f32; 2],
    pub road_z: f32,
}

pub(super) struct Source {
    material: u32,
    input: Input,
}

enum Input {
    Jet(Box<FluidSession>),
    Rain(Box<(RainConfig, PrecipitationField)>),
    Cache(PathBuf, Box<Sequence>),
}

impl Source {
    fn install(d: &mut Document, material: u32, input: Input) -> Result {
        d.film.liquids.push(Self { material, input });
        Ok(())
    }

    pub fn append(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
    ) -> anyhow::Result<()> {
        let mut add = |label: &str, mesh: FluidMesh| -> anyhow::Result<()> {
            anyhow::ensure!(
                !mesh.vertex_overflow && !mesh.triangle_overflow,
                "truncated fluid mesh at frame {frame}"
            );
            if mesh.indices.is_empty() {
                return Ok(());
            }
            let scene = sample.scene.to_mut();
            let name = format!("Fluid.{index}.{label}");
            anyhow::ensure!(
                !scene.meshes.iter().any(|m| m.name == name),
                "duplicate mesh {name}"
            );
            let mut geometry = film::triangles(mesh.positions, mesh.indices)
                .map_err(|(_, msg)| anyhow::anyhow!(msg))?;
            geometry.material_indices = vec![self.material as i32; geometry.face_offsets.len() - 1];
            if mesh.normals.len() == geometry.positions.len() {
                sample.normals.push((scene.meshes.len(), mesh.normals));
            }
            scene.meshes.push(MeshObject {
                name,
                geometry,
                ..Default::default()
            });
            Ok(())
        };
        match &mut self.input {
            Input::Jet(sim) => {
                if frame < sim.current_frame() {
                    sim.reset()?;
                }
                while sim.current_frame() < frame {
                    sim.step_frame()?;
                }
                add("Liquid", sim.extract_mesh()?)?;
                let spray = sim.read_whitewater()?;
                if !spray.is_empty() {
                    add(
                        "Spray",
                        Surface::droplets(&spray, sim.domain().unwrap().fps)?.mesh,
                    )?;
                }
            }
            Input::Rain(rain) => {
                let (cfg, field) = rain.as_mut();
                let result = field.frame(
                    frame
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("rain frame overflow"))?,
                )?;
                if let Some(pool) = result.water_surface(cfg) {
                    add("Pool", pool.mesh)?;
                }
                // Convert the native shutter interval to the droplet mesher's
                // position, diameter and exposure-scaled velocity.
                let drops: Vec<_> = result
                    .streaks
                    .iter()
                    .filter(|s| s.head[3] > 0.)
                    .map(|s| {
                        let head = glam::Vec4::from(s.head).truncate();
                        let tail = glam::Vec4::from(s.tail).truncate();
                        GpuWhitewater {
                            pos_life: ((head + tail) * 0.5).extend(1.).into(),
                            vel_kind: ((head - tail) * cfg.fps).extend(s.motion[3]).into(),
                            meta: [s.head[3] * 0.5, 1., 0., 0.],
                        }
                    })
                    .collect();
                add("Rain", Surface::droplets(&drops, cfg.fps)?.mesh)?;
            }
            Input::Cache(path, seq) => {
                for layer in [Layer::Liquid, Layer::Spray] {
                    if seq.layers.contains_key(&layer) {
                        add(layer.name(), seq.load(path, layer, frame)?.mesh)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// # Safety
/// preset and jet are readable for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_jet(
    scene: u64,
    preset: *const c_char,
    material: u32,
    jet: *const BaJet,
) -> BaStatus {
    film::edit(scene, |d| {
        film::check_material(d, material)?;
        let cfg = unsafe { pointer(jet.cast_mut())?.read() };
        let preset = LiquidPreset::parse(&unsafe { text(preset)? })
            .ok_or_else(|| invalid("liquid preset"))?;
        let mut domain = DomainConfig {
            resolution: cfg.grid,
            domain_min: cfg.min,
            domain_max: cfg.max,
            fps: cfg.fps,
            ..Default::default()
        };
        LiquidRecipe::from_preset(preset).apply(&mut domain);
        domain.liquid.lip_inlet = true;
        domain.liquid.v6 = true;
        let shear = AirShearConfig {
            rate: cfg.rate,
            weber: cfg.weber,
            eject: cfg.eject,
        };
        if cfg.rate != 0. {
            shear.validate().map_err(|e| invalid(&e.to_string()))?;
            domain.liquid.whitewater.air_shear = Some(shear);
            domain.liquid.whitewater.enabled = true;
        }
        let emitter = LiquidEmitter {
            id: "Jet".into(),
            shape: LiquidEmitterShape::Jet {
                origin: cfg.origin,
                direction: cfg.velocity,
                radius: cfg.radius,
            },
            initial_velocity: cfg.velocity,
            continuous: true,
            particles_per_cell: 8,
            start_frame: cfg.first,
            end_frame: Some(cfg.last),
            jitter: 0.7,
            enabled: true,
            keyframes: vec![EmitterKeyframe {
                frame: 0,
                origin: None,
                direction: None,
                radius: None,
                speed: None,
                initial_velocity: None,
                spread: Some(cfg.spread),
                turbulence: Some(cfg.turbulence),
                turbulence_scale: None,
            }],
            phase: None,
        };
        let mut sim = FluidSession::new();
        sim.init_domain(domain)
            .map_err(|e| invalid(&e.to_string()))?;
        sim.add_emitter(emitter)
            .map_err(|e| invalid(&e.to_string()))?;
        sim.validate_scene_strict()
            .map_err(|e| invalid(&e.to_string()))?;
        Source::install(d, material, Input::Jet(Box::new(sim)))
    })
}

/// # Safety
/// rain points to one initialized BaRain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_rain(scene: u64, material: u32, rain: *const BaRain) -> BaStatus {
    film::edit(scene, |d| {
        film::check_material(d, material)?;
        let r = unsafe { pointer(rain.cast_mut())?.read() };
        let mut cfg = RainConfig {
            drops: r.drops,
            seed: r.seed,
            fps: r.fps,
            rate_mm_hr: r.rate_mm_hr,
            domain_min: r.min,
            domain_max: r.max,
            wind: r.wind,
            ..RainPreset::BloodRain.config()
        };
        if r.radius != [0.; 2] {
            let mut pool = PuddlePreset::BloodPool.config();
            pool.center = r.center;
            pool.radius = r.radius;
            pool.road_z = r.road_z;
            cfg.puddle = Some(pool);
        }
        cfg.validate().map_err(|e| invalid(&e.to_string()))?;
        let field = PrecipitationField::new(cfg.clone()).map_err(engine)?;
        Source::install(d, material, Input::Rain(Box::new((cfg, field))))
    })
}

/// # Safety
/// directory is a NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_sequence(
    scene: u64,
    material: u32,
    directory: *const c_char,
) -> BaStatus {
    film::edit(scene, |d| {
        film::check_material(d, material)?;
        let path = fs::canonicalize(unsafe { text(directory)? }).map_err(io)?;
        let seq = Sequence::open(&path).map_err(engine)?;
        if !seq.layers.contains_key(&Layer::Liquid) && !seq.layers.contains_key(&Layer::Spray) {
            return Err(invalid("no liquid or spray in sequence"));
        }
        Source::install(d, material, Input::Cache(path, Box::new(seq)))
    })
}
