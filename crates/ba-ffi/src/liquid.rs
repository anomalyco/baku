//! Native GPU sources live with their scene; only the requested surface is
//! transferred. Absolute seeks replay the solver if necessary.
use super::*;
use ba_fluid_gpu::{
    AirShearConfig, DomainConfig, LiquidPreset, LiquidRecipe,
    collider::{Collider, ColliderShape, TriangleMeshData},
    emitter::{EmitterKeyframe, LiquidEmitter, LiquidEmitterShape},
    mesher::FluidMesh,
    precipitation::{
        DropletMesher, PrecipitationField, PuddlePreset, RainConfig, RainOptics, RainPreset,
        SurfacePreset, streak_surface,
    },
    sequence::{Layer, Sequence, Surface},
    session::FluidSession,
};
use optics::Layers;
use std::path::PathBuf;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaCollider {
    pub scene: u64,
    pub id: u32,
    pub sticky: u32,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct BaWeather {
    pub tint: [f32; 3],
    pub width: f32,
    pub opacity: f32,
    pub roughness: f32,
    pub glint: f32,
    pub show_streaks: u32,
    pub override_optics: u32,
    pub shutter_angle: f32,
    pub min_mm: f32,
    pub max_mm: f32,
    pub gust: f32,
    pub shear: f32,
    pub splash: f32,
    pub depth_mm: f32,
    pub resolution: u32,
    pub shape_noise: f32,
    pub wet_rim_m: f32,
    pub preroll: u32,
    pub water_grid: [u32; 2],
    pub water_origin: [f32; 2],
    pub water_size: [f32; 2],
    pub water_depth: f32,
    pub water_z: f32,
    pub drag: f32,
    pub film_grid: [u32; 2],
    pub film_origin: [f32; 3],
    pub film_u: [f32; 3],
    pub film_v: [f32; 3],
    pub film_size: [f32; 2],
    pub viscosity: f32,
    pub tension: f32,
    pub surface_origin: [f32; 3],
    pub surface_u: [f32; 3],
    pub surface_v: [f32; 3],
    pub surface_size: [f32; 2],
    pub count: u32,
    pub sliding: u32,
    pub mist: f32,
}

pub(super) fn rain_attribute(
    graph: &mut ba_scene_graph::Scene,
    i: usize,
    label: &str,
    weights: Vec<f32>,
) -> anyhow::Result<()> {
    let mesh = &graph.meshes[&scene::id(4, i)];
    anyhow::ensure!(
        weights.len() == mesh.positions.len(),
        "invalid rain weights"
    );
    graph.entities.get_mut(&scene::id(3, i)).unwrap().visibility &= !32;
    let mut data = (label.len() as u32).to_le_bytes().to_vec();
    data.extend(label.as_bytes());
    data.push(0);
    for w in weights {
        data.extend([w, w, w, 1.].into_iter().flat_map(scene::color_bytes));
    }
    scene::mesh_attribute(&mut graph.assets, mesh, i, &data)
}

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
    layers: Layers,
    input: Input,
}

struct CachedJetSurface {
    frame: u32,
    liquid: FluidMesh,
    spray: Option<FluidMesh>,
}

enum Input {
    Jet(Box<FluidSession>, Option<Box<CachedJetSurface>>),
    Rain(Box<(RainConfig, PrecipitationField, Option<DropletMesher>)>),
    Cache(PathBuf, Box<Sequence>),
}

impl Source {
    fn install(d: &mut Document, layers: Layers, input: Input) -> Result {
        d.film.liquids.push(Arc::new(Mutex::new(Self { layers, input })));
        Ok(())
    }

    pub fn append(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
    ) -> anyhow::Result<()> {
        let eye = sample.scene.camera.location;
        let layers = self.layers;
        let fps = match &self.input {
            Input::Jet(sim, _) => sim.domain().unwrap().fps,
            Input::Rain(r) => r.0.fps,
            Input::Cache(_, seq) => seq.fps,
        };
        let mut add = |label: &str,
                       mesh: FluidMesh,
                       material: u32,
                       weights: Option<Vec<f32>>,
                       faces: Option<Vec<i32>>|
         -> anyhow::Result<()> {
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
            geometry.material_indices = match faces {
                Some(f) => f
                    .into_iter()
                    .map(|slot| {
                        if slot == 3 {
                            layers.body as i32
                        } else {
                            material as i32
                        }
                    })
                    .collect(),
                None => vec![material as i32; geometry.face_offsets.len() - 1],
            };
            if let Some(w) = weights {
                let label = if label == "Rain" {
                    ".cycles.attr.rain_weight"
                } else {
                    ".cycles.attr.wet_mask"
                };
                sample.rain.push((scene.meshes.len(), label, w));
            }
            if !mesh.velocities.is_empty() && mesh.velocities.len() == geometry.positions.len() {
                sample
                    .velocity
                    .insert(scene.meshes.len(), (fps, mesh.velocities));
            }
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
            Input::Jet(sim, cached) => {
                let (liquid_mesh, spray_mesh) = if let Some(hit) = cached
                    .as_ref()
                    .filter(|c| c.frame == frame && sim.current_frame() == frame)
                {
                    (hit.liquid.clone(), hit.spray.clone())
                } else {
                    if frame < sim.current_frame() {
                        sim.reset()?;
                    }
                    while sim.current_frame() < frame {
                        sim.step_frame()?;
                    }
                    let liquid = sim.extract_mesh()?;
                    let spray = sim.read_whitewater()?;
                    let spray_mesh = if !spray.is_empty() {
                        Some(Surface::droplets(&spray, sim.domain().unwrap().fps)?.mesh)
                    } else {
                        None
                    };
                    *cached = Some(Box::new(CachedJetSurface {
                        frame,
                        liquid: liquid.clone(),
                        spray: spray_mesh.clone(),
                    }));
                    (liquid, spray_mesh)
                };
                add("Liquid", liquid_mesh, layers.body, None, None)?;
                if let Some(spray_mesh) = spray_mesh {
                    add("Spray", spray_mesh, layers.spray, None, None)?;
                }
            }
            Input::Rain(rain) => {
                let (cfg, field, mesher) = rain.as_mut();
                let result = field.frame(
                    frame
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("rain frame overflow"))?,
                )?;
                if let Some(pool) = result.water_surface(cfg) {
                    let weights = pool
                        .scalars
                        .into_iter()
                        .find(|(k, _)| *k == "wet_mask")
                        .map(|(_, v)| v)
                        .unwrap_or_else(|| vec![1.; pool.mesh.positions.len()]);
                    add("Pool", pool.mesh, layers.pool, Some(weights), None)?;
                }
                if let Some(film) = result.film_surface(cfg) {
                    let weights = film
                        .scalars
                        .into_iter()
                        .find(|(k, _)| *k == "wet_mask")
                        .map(|(_, v)| v)
                        .unwrap_or_else(|| vec![1.; film.mesh.positions.len()]);
                    add("Film", film.mesh, layers.pool, Some(weights), None)?;
                }
                if let Some(mesher) = mesher {
                    let drops = mesher.mesh(&result.beads)?;
                    add(
                        "Beads",
                        FluidMesh {
                            positions: drops.positions,
                            normals: drops.normals,
                            indices: drops.indices.into_iter().map(|i| i as u32).collect(),
                            ..Default::default()
                        },
                        layers.spray,
                        None,
                        Some(drops.materials),
                    )?;
                }
                if cfg.show_streaks {
                    let ribbons = streak_surface(cfg, &result.streaks, Some(eye))?;
                    let weights = ribbons
                        .scalars
                        .into_iter()
                        .find(|(key, _)| *key == "rain_weight")
                        .map(|(_, v)| v);
                    add("Rain", ribbons.mesh, layers.streaks, weights, None)?;
                }
            }
            Input::Cache(path, seq) => {
                for layer in [Layer::Liquid, Layer::Spray] {
                    if seq.layers.contains_key(&layer) {
                        add(
                            layer.name(),
                            seq.load(path, layer, frame)?.mesh,
                            if layer == Layer::Spray {
                                layers.spray
                            } else {
                                layers.body
                            },
                            None,
                            None,
                        )?;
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
    unsafe {
        ba_scene_fluid(
            scene,
            preset,
            material,
            jet,
            &BaLiquidLook::default(),
            std::ptr::null(),
            0,
            8,
            0.7,
        )
    }
}

/// # Safety
/// jet and look must be initialized. obstacles borrows count colliders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_fluid(
    scene: u64,
    preset: *const c_char,
    material: u32,
    jet: *const BaJet,
    look: *const BaLiquidLook,
    obstacles: *const BaCollider,
    count: usize,
    particles: u32,
    jitter: f32,
) -> BaStatus {
    film::edit(scene, |d| {
        let cfg = unsafe { pointer(jet.cast_mut())?.read() };
        let preset = LiquidPreset::parse(&unsafe { text(preset)? })
            .ok_or_else(|| invalid("liquid preset"))?;
        let look = unsafe { pointer(look.cast_mut())?.read() }.resolve(preset)?;
        if count > isize::MAX as usize / size_of::<BaCollider>() {
            return Err(invalid("collider count"));
        }
        let obstacles = if count == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(pointer(obstacles.cast_mut())?.as_ptr(), count) }
        };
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
            particles_per_cell: particles,
            start_frame: cfg.first,
            end_frame: Some(cfg.last),
            jitter,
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
        for (i, c) in obstacles.iter().enumerate() {
            let shape = if c.scene == 0 {
                ColliderShape::Box {
                    center: c.center,
                    half_extents: c.half_extents,
                }
            } else {
                if c.scene != scene {
                    return Err(bad_handle());
                }
                let (g, _) = model::world(d, c.id)?;
                ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices: g.positions,
                    triangles: g.indices,
                })
            };
            sim.add_obstacle(Collider {
                id: format!("Collider.{i}"),
                shape,
                sticky: c.sticky != 0,
                enabled: true,
                linear_velocity: [0.; 3],
                angular_velocity: [0.; 3],
                keyframes: vec![],
                pivot: None,
                friction_override: None,
                adhesion_override: None,
            })
            .map_err(|e| invalid(&e.to_string()))?;
        }
        sim.validate_scene_strict()
            .map_err(|e| invalid(&e.to_string()))?;
        let layers = Layers::resolve(d, material, &look, None)?;
        Source::install(d, layers, Input::Jet(Box::new(sim), None))
    })
}

/// # Safety
/// rain points to one initialized BaRain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_rain(scene: u64, material: u32, rain: *const BaRain) -> BaStatus {
    unsafe {
        ba_scene_weather(
            scene,
            c"blood".as_ptr(),
            material,
            rain,
            &BaLiquidLook::default(),
            std::ptr::null(),
            c"blood_pool".as_ptr(),
            c"none".as_ptr(),
        )
    }
}

/// # Safety
/// See baku.h. Null weather uses the native rain preset without overrides.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_weather(
    scene: u64,
    preset: *const c_char,
    material: u32,
    rain: *const BaRain,
    look: *const BaLiquidLook,
    weather: *const BaWeather,
    puddle: *const c_char,
    surface: *const c_char,
) -> BaStatus {
    film::edit(scene, |d| {
        let r = unsafe { pointer(rain.cast_mut())?.read() };
        let preset =
            LiquidPreset::parse(&unsafe { text(preset)? }).ok_or_else(|| invalid("rain look"))?;
        let look = unsafe { pointer(look.cast_mut())?.read() }.resolve(preset)?;
        let base = if matches!(
            preset,
            LiquidPreset::ArterialBlood | LiquidPreset::ThickBlood
        ) {
            RainPreset::BloodRain
        } else {
            RainPreset::SteadyRain
        };
        let mut cfg = RainConfig {
            drops: r.drops,
            seed: r.seed,
            fps: r.fps,
            rate_mm_hr: r.rate_mm_hr,
            domain_min: r.min,
            domain_max: r.max,
            wind: r.wind,
            ..base.config()
        };
        if r.radius != [0.; 2] {
            let mut pool = match unsafe { text(puddle)? }.as_str() {
                "blood_pool" => PuddlePreset::BloodPool,
                "asphalt_puddle" => PuddlePreset::AsphaltPuddle,
                "cobblestone_puddle" => PuddlePreset::CobblestonePuddle,
                _ => return Err(invalid("unknown puddle preset")),
            }
            .config();
            pool.center = r.center;
            pool.radius = r.radius;
            pool.road_z = r.road_z;
            cfg.puddle = Some(pool);
        }
        if !weather.is_null() {
            let w = unsafe { pointer(weather.cast_mut())?.read() };
            if w.override_optics != 0 {
                cfg.optics = RainOptics {
                    tint: w.tint,
                    width: w.width,
                    opacity: w.opacity,
                    roughness: w.roughness,
                    glint: w.glint,
                };
                cfg.show_streaks = w.show_streaks != 0;
            }
            cfg.shutter_angle = w.shutter_angle;
            cfg.min_mm = w.min_mm;
            cfg.max_mm = w.max_mm;
            cfg.gust = w.gust;
            cfg.shear = w.shear;
            cfg.splash = w.splash;
            if let Some(p) = &mut cfg.puddle {
                p.shape_noise = w.shape_noise;
                p.depth_mm = w.depth_mm;
                p.resolution = w.resolution;
                p.wet_rim_m = w.wet_rim_m;
                p.preroll_frames = w.preroll;
            }
            let sheet = ba_fluid_gpu::capillary::CapillaryConfig {
                density_kg_m3: 1000.,
                sigma_n_m: 0.072,
                viscosity: 0.001,
                yield_pa: 0.,
                ..Default::default()
            };
            if w.water_grid != [0; 2] {
                use ba_fluid_gpu::shallow_water::ShallowWaterConfig;
                cfg.shallow_water = Some(ShallowWaterConfig {
                    capillary: Some(sheet),
                    resolution: w.water_grid,
                    origin_xy: w.water_origin,
                    size_xy: w.water_size,
                    base_depth_m: w.water_depth,
                    surface_z: w.water_z,
                    drag_rate: w.drag,
                    ..ShallowWaterConfig::lake_splash()
                });
            }
            if w.film_grid != [0; 2] {
                use ba_fluid_gpu::thin_film::ThinFilmConfig;
                cfg.thin_film = Some(ThinFilmConfig {
                    capillary: Some(ba_fluid_gpu::capillary::CapillaryConfig {
                        viscosity: w.viscosity,
                        sigma_n_m: w.tension,
                        ..Default::default()
                    }),
                    resolution: w.film_grid,
                    origin: w.film_origin,
                    tangent_u: w.film_u,
                    tangent_v: w.film_v,
                    width_m: w.film_size[0],
                    height_m: w.film_size[1],
                    viscosity: w.viscosity,
                    surface_tension: w.tension,
                    ..ThinFilmConfig::arterial_blood_wall()
                });
            }
            if w.count != 0 {
                let name = unsafe { text(surface)? };
                let preset: SurfacePreset = serde_json::from_value(name.into())
                    .map_err(|_| invalid("surface drop preset"))?;
                let mut beads = preset.config();
                beads.origin = w.surface_origin;
                beads.tangent_u = w.surface_u;
                beads.tangent_v = w.surface_v;
                beads.width_m = w.surface_size[0];
                beads.height_m = w.surface_size[1];
                beads.count = w.count;
                beads.sliding = w.sliding;
                beads.mist = w.mist;
                cfg.surface_drops = Some(beads);
            }
        }
        cfg.validate().map_err(|e| invalid(&e.to_string()))?;
        let field = PrecipitationField::new(cfg.clone()).map_err(engine)?;
        let mesher = cfg
            .surface_drops
            .as_ref()
            .map(|c| DropletMesher::new(ba_fluid_gpu::gpu_context::GpuContext::acquire()?, c))
            .transpose()
            .map_err(engine)?;
        let layers = Layers::resolve(d, material, &look, Some(&cfg))?;
        Source::install(d, layers, Input::Rain(Box::new((cfg, field, mesher))))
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
        let path = fs::canonicalize(unsafe { path_text(directory)? }).map_err(io)?;
        let seq = Sequence::open(&path).map_err(engine)?;
        if !seq.layers.contains_key(&Layer::Liquid) && !seq.layers.contains_key(&Layer::Spray) {
            return Err(invalid("no liquid or spray in sequence"));
        }
        let look = if let Some(l) = &seq.optics {
            l.clone()
        } else {
            BaLiquidLook::default().resolve(
                LiquidPreset::parse(seq.look.as_deref().unwrap_or("water"))
                    .ok_or_else(|| invalid("sequence optics"))?,
            )?
        };
        let layers = Layers::resolve(d, material, &look, None)?;
        Source::install(d, layers, Input::Cache(path, Box::new(seq)))
    })
}
