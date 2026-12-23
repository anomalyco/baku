//! Native GPU sources live with their scene; only the requested surface is
//! transferred. Absolute seeks replay the solver if necessary.
use super::*;
use ba_fluid_gpu::{
    AirShearConfig, DomainConfig, GpuWhitewater, LiquidPreset, LiquidRecipe,
    collider::{Collider, ColliderShape, TriangleMeshData},
    emitter::{EmitterKeyframe, LiquidEmitter, LiquidEmitterShape},
    mesher::FluidMesh,
    precipitation::{
        DropletMesher, PrecipitationField, PuddlePreset, RainConfig, RainOptics, RainPreset,
        SurfacePreset, streak_surface,
    },
    sequence::{Layer, Sequence},
    session::FluidSession,
};
use glam::Vec3;
use optics::Layers;
use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaCollider {
    pub scene: u64,
    pub id: u32,
    pub sticky: u32,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
}

/// Extended fluid obstacle collider with optional per-collider adhesion and
/// friction overrides. Negative `adhesion` or `friction` inherits the domain default.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaObstacle {
    pub scene: u64,
    pub id: u32,
    pub sticky: u32,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub adhesion: f32,
    pub friction: f32,
}

/// Emitter shape codes for [`BaEmitter::kind`].
pub const BA_EMITTER_JET: u32 = 0;
pub const BA_EMITTER_BOX: u32 = 1;
pub const BA_EMITTER_SPHERE: u32 = 2;
pub const BA_EMITTER_CYLINDER: u32 = 3;
pub const BA_EMITTER_MESH_VOLUME: u32 = 4;
pub const BA_EMITTER_MESH_SURFACE: u32 = 5;
pub const BA_EMITTER_CROWN_RING: u32 = 6;
pub const BA_EMITTER_WALL_SPLAT: u32 = 7;

/// General liquid emitter descriptor mapping directly onto `ba-fluid-gpu`'s
/// `LiquidEmitter` & `LiquidEmitterShape`.
///
/// - `kind == 0 (Jet)`: `p0 = origin`, `p1 = direction` (or `velocity` if zero),
///   `r0 = radius`, `spread`, `turbulence`.
/// - `kind == 1 (Box)`: `p0 = min`, `p1 = max`.
/// - `kind == 2 (Sphere)`: `p0 = center`, `r0 = radius`.
/// - `kind == 3 (Cylinder)`: `p0 = center`, `r0 = radius`, `r1 = height`.
/// - `kind == 4 (MeshVolume)`: closed mesh `(scene, id)` filled as a 3D volume.
/// - `kind == 5 (MeshSurface)`: triangle mesh `(scene, id)` surface emitter.
/// - `kind == 6 (CrownRing)`: `p0 = center`, `r0 = major_radius`, `r1 = tube_radius`,
///   `spread = outward_speed`, `turbulence = upward_speed`.
/// - `kind == 7 (WallSplat)`: `p0 = origin`, `p1 = target_normal`, `r0 = radius`,
///   `r1 = speed`, `spread = spread_angle_rad`.
///
/// Set `end_frame = u32::MAX` for unbounded emission, `particles_per_cell = 0`
/// to inherit the domain default, and `jitter < 0.0` to inherit the domain default.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct BaEmitter {
    pub scene: u64,
    pub kind: u32,
    pub id: u32,
    pub continuous: u32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub particles_per_cell: u32,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub velocity: [f32; 3],
    pub r0: f32,
    pub r1: f32,
    pub spread: f32,
    pub turbulence: f32,
    pub jitter: f32,
}

/// Full liquid domain, rheology, air-shear, adhesion, and splash/whitewater configuration.
/// Negative `viscosity` / `surface_tension` and zero `max_particles` / `max_whitewater`
/// inherit the chosen preset's calibrated defaults.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BaLiquidDomain {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub grid: [u32; 3],
    pub fps: f32,
    pub particles_per_cell: u32,
    pub jitter: f32,
    pub rate: f32,
    pub weber: f32,
    pub eject: f32,
    pub custom_adhesion: u32,
    pub adhesion_strength: f32,
    pub contact_angle_deg: f32,
    pub wall_friction: f32,
    pub yield_stress: f32,
    pub detach_velocity: f32,
    pub band_voxels: f32,
    pub pin_noise: f32,
    pub custom_splash: u32,
    pub splash_enabled: u32,
    pub velocity_threshold: f32,
    pub crest_threshold: f32,
    pub radius_min_m: f32,
    pub radius_max_m: f32,
    pub lifetime_s: f32,
    pub air_drag: f32,
    pub max_particles: u32,
    pub max_whitewater: u32,
    pub viscosity: f32,
    pub surface_tension: f32,
}

impl Default for BaLiquidDomain {
    fn default() -> Self {
        Self {
            min: [-1.0, -1.0, 0.0],
            max: [1.0, 1.0, 2.0],
            grid: [96, 96, 96],
            fps: 24.0,
            particles_per_cell: 8,
            jitter: 0.7,
            rate: 0.0,
            weber: 3.0,
            eject: 0.2,
            custom_adhesion: 0,
            adhesion_strength: 18.0,
            contact_angle_deg: 28.0,
            wall_friction: 0.85,
            yield_stress: 4.5,
            detach_velocity: 1.4,
            band_voxels: 2.5,
            pin_noise: 0.25,
            custom_splash: 0,
            splash_enabled: 1,
            velocity_threshold: 1.25,
            crest_threshold: 0.085,
            radius_min_m: 0.0012,
            radius_max_m: 0.0045,
            lifetime_s: 2.0,
            air_drag: 0.25,
            max_particles: 0,
            max_whitewater: 0,
            viscosity: -1.0,
            surface_tension: -1.0,
        }
    }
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

struct UnitSphere {
    verts: Vec<Vec3>,
    indices: Vec<u32>,
}

fn icosphere_templates() -> &'static (UnitSphere, UnitSphere) {
    static TEMPLATES: OnceLock<(UnitSphere, UnitSphere)> = OnceLock::new();
    TEMPLATES.get_or_init(|| {
        let t = (1.0 + 5_f32.sqrt()) * 0.5;
        let mut verts = Vec::with_capacity(42);
        for a in [-1.0_f32, 1.0] {
            for b in [-t, t] {
                verts.extend([
                    Vec3::new(0.0, a, b).normalize(),
                    Vec3::new(b, 0.0, a).normalize(),
                    Vec3::new(a, b, 0.0).normalize(),
                ]);
            }
        }
        let mut mid = [[0u32; 12]; 12];
        for i in 0..12 {
            for j in 0..i {
                if verts[i].dot(verts[j]) > 0.0 {
                    mid[i][j] = verts.len() as u32;
                    verts.push((verts[i] + verts[j]).normalize());
                }
            }
        }
        let mut coarse_indices = Vec::with_capacity(60);
        let mut fine_indices = Vec::with_capacity(240);
        for i in 0..12 {
            for j in 0..i {
                for k in 0..j {
                    let (a, b, c) = (mid[i][j], mid[j][k], mid[i][k]);
                    if a == 0 || b == 0 || c == 0 {
                        continue;
                    }
                    let [pi, pj, pk] = [i as u32, j as u32, k as u32];
                    let vol = verts[i].dot(verts[j].cross(verts[k]));
                    if vol > 0.0 {
                        coarse_indices.extend([pi, pj, pk]);
                    } else {
                        coarse_indices.extend([pi, pk, pj]);
                    }
                    for [p, q, r] in [[pi, a, c], [pj, b, a], [pk, c, b], [a, b, c]] {
                        let v = verts[p as usize]
                            .dot(verts[q as usize].cross(verts[r as usize]));
                        if v > 0.0 {
                            fine_indices.extend([p, q, r]);
                        } else {
                            fine_indices.extend([p, r, q]);
                        }
                    }
                }
            }
        }
        let coarse = UnitSphere {
            verts: verts[..12].to_vec(),
            indices: coarse_indices,
        };
        let fine = UnitSphere {
            verts,
            indices: fine_indices,
        };
        (coarse, fine)
    })
}

/// Tessellate whitewater splash/spray particles into smooth, volume-preserving
/// 80-triangle (42-vertex) velocity-aligned ellipsoidal icospheres with exact
/// analytical ellipsoid normals. Falls back to 20-triangle smooth icospheres
/// only for huge clouds (> 12,000 live droplets) to keep scene memory bounded.
fn smooth_droplets(
    points: &[GpuWhitewater],
    fps: f32,
    ballistic_only: bool,
) -> anyhow::Result<FluidMesh> {
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let live: Vec<&GpuWhitewater> = points
        .iter()
        .filter(|w| {
            w.meta[0] > 0.0
                && w.pos_life[3] > 0.0
                && w.pos_life[3] <= w.meta[1] + 1e-5
                && (!ballistic_only || w.vel_kind[3] < 0.5)
        })
        .collect();
    if live.is_empty() {
        return Ok(FluidMesh::default());
    }
    let (coarse, fine) = icosphere_templates();
    let template = if live.len() <= 12_000 { fine } else { coarse };
    let v_per = template.verts.len();
    let i_per = template.indices.len();

    let mut mesh = FluidMesh::default();
    mesh.positions.reserve(live.len() * v_per);
    mesh.normals.reserve(live.len() * v_per);
    mesh.velocities.reserve(live.len() * v_per);
    mesh.indices.reserve(live.len() * i_per);

    for w in live {
        let [x, y, z, _life] = w.pos_life;
        let [vx, vy, vz, _kind] = w.vel_kind;
        let radius = w.meta[0].max(0.0012);
        let velocity = Vec3::new(vx, vy, vz);
        let speed = velocity.length();
        let dir = velocity.try_normalize().unwrap_or(Vec3::Z);
        // Volume-preserving prolate ellipsoid: r_perp^2 * r_axial = radius^3
        let stretch = (1.0 + 0.14 * speed / (fps * radius)).clamp(1.0, 2.8);
        let r_axial = radius * stretch;
        let r_perp = radius / stretch.sqrt();
        let helper = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let across = dir.cross(helper).normalize();
        let side = dir.cross(across);
        let center = Vec3::new(x, y, z);
        let inv_perp = 1.0 / r_perp;
        let inv_axial = 1.0 / r_axial;

        let base = mesh.positions.len() as u32;
        for &u in &template.verts {
            let p =
                center + across * (u.x * r_perp) + side * (u.y * r_perp) + dir * (u.z * r_axial);
            let n = (across * (u.x * inv_perp)
                + side * (u.y * inv_perp)
                + dir * (u.z * inv_axial))
                .normalize_or_zero();
            mesh.positions.push(p.to_array());
            mesh.normals.push(n.to_array());
            mesh.velocities.push([vx, vy, vz]);
        }
        mesh.indices
            .extend(template.indices.iter().map(|&idx| base + idx));
    }
    Ok(mesh)
}

/// Convert a closed world-space mesh into 1..=4 non-overlapping axis-aligned
/// Z-slice `Box` volumes that hug tapered/curved basins (like a bathtub interior)
/// while preserving solid 3D APIC/FLIP particle density.
fn mesh_volume_boxes(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> Result<Vec<([f32; 3], [f32; 3])>> {
    if verts.len() < 3 || tris.is_empty() {
        return Err(invalid("mesh volume emitter needs at least one triangle"));
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &v in verts {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(invalid("non-finite vertex in mesh volume emitter"));
        }
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if (0..3).any(|k| hi[k] - lo[k] < 1e-4) {
        return Err(invalid("degenerate zero-thickness mesh volume emitter"));
    }

    const SLICES: usize = 4;
    let dz = (hi[2] - lo[2]) / SLICES as f32;
    let gap = (dz * 0.002).min(1e-4);
    let mut slices = Vec::with_capacity(SLICES);
    for s in 0..SLICES {
        let z0 = lo[2] + s as f32 * dz + if s == 0 { 0.0 } else { gap };
        let z1 = lo[2] + (s + 1) as f32 * dz - if s + 1 == SLICES { 0.0 } else { gap };
        let z_mid = 0.5 * (z0 + z1);
        let mut x0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y0 = f32::INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        // Intersect all triangle edges with the slice's mid-plane AND include vertices inside [z0, z1]
        for &v in verts {
            if v[2] >= z0 && v[2] <= z1 {
                x0 = x0.min(v[0]);
                x1 = x1.max(v[0]);
                y0 = y0.min(v[1]);
                y1 = y1.max(v[1]);
            }
        }
        for &[ia, ib, ic] in tris {
            let pts = [
                verts.get(ia as usize).copied(),
                verts.get(ib as usize).copied(),
                verts.get(ic as usize).copied(),
            ];
            let [Some(a), Some(b), Some(c)] = pts else {
                continue;
            };
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let du = u[2] - z_mid;
                let dv = v[2] - z_mid;
                if (du <= 0.0 && dv >= 0.0) || (du >= 0.0 && dv <= 0.0) {
                    let denom = v[2] - u[2];
                    let t = if denom.abs() > 1e-9 {
                        ((z_mid - u[2]) / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let px = u[0] + t * (v[0] - u[0]);
                    let py = u[1] + t * (v[1] - u[1]);
                    x0 = x0.min(px);
                    x1 = x1.max(px);
                    y0 = y0.min(py);
                    y1 = y1.max(py);
                }
            }
        }
        if x0.is_finite() && x1 - x0 >= 1e-4 && y1 - y0 >= 1e-4 && z1 - z0 >= 1e-4 {
            slices.push(([x0, y0, z0], [x1, y1, z1]));
        }
    }
    if slices.is_empty() {
        return Ok(vec![(lo, hi)]);
    }
    // Collapse to a single clean box if all slices match the overall XY extent within 2%.
    let span_x = (hi[0] - lo[0]).max(1e-4);
    let span_y = (hi[1] - lo[1]).max(1e-4);
    let uniform = slices.iter().all(|(a, b)| {
        (a[0] - lo[0]).abs() < 0.02 * span_x
            && (hi[0] - b[0]).abs() < 0.02 * span_x
            && (a[1] - lo[1]).abs() < 0.02 * span_y
            && (hi[1] - b[1]).abs() < 0.02 * span_y
    });
    if uniform {
        Ok(vec![(lo, hi)])
    } else {
        Ok(slices)
    }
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
    Jet {
        sim: Box<FluidSession>,
        has_prefill: bool,
        ballistic_only: bool,
        cached: Option<Box<CachedJetSurface>>,
    },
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
            Input::Jet { sim, .. } => sim.domain().unwrap().fps,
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
            Input::Jet {
                sim,
                has_prefill,
                ballistic_only,
                cached,
            } => {
                let target = if *has_prefill {
                    frame
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("fluid frame overflow"))?
                } else {
                    frame
                };
                let (liquid_mesh, spray_mesh) = if let Some(hit) = cached
                    .as_ref()
                    .filter(|c| c.frame == frame && sim.current_frame() == target)
                {
                    (hit.liquid.clone(), hit.spray.clone())
                } else {
                    if target < sim.current_frame() {
                        sim.reset()?;
                    }
                    while sim.current_frame() < target {
                        sim.step_frame()?;
                    }
                    let liquid = sim.extract_mesh()?;
                    let spray = sim.read_whitewater()?;
                    let spray_mesh = if !spray.is_empty() {
                        let mesh =
                            smooth_droplets(&spray, sim.domain().unwrap().fps, *ballistic_only)?;
                        (!mesh.indices.is_empty()).then_some(mesh)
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
    if jet.is_null() || look.is_null() || count > isize::MAX as usize / size_of::<BaCollider>() {
        return BaStatus::InvalidArgument;
    }
    let cfg = unsafe { jet.read() };
    let domain = BaLiquidDomain {
        min: cfg.min,
        max: cfg.max,
        grid: cfg.grid,
        fps: cfg.fps,
        particles_per_cell: particles,
        jitter,
        rate: cfg.rate,
        weber: cfg.weber,
        eject: cfg.eject,
        ..Default::default()
    };
    let emitter = BaEmitter {
        scene: 0,
        kind: BA_EMITTER_JET,
        id: 0,
        continuous: 1,
        start_frame: cfg.first,
        end_frame: cfg.last,
        particles_per_cell: particles,
        p0: cfg.origin,
        p1: cfg.velocity,
        velocity: cfg.velocity,
        r0: cfg.radius,
        r1: 0.0,
        spread: cfg.spread,
        turbulence: cfg.turbulence,
        jitter,
    };
    let converted: Vec<BaObstacle> = if count == 0 {
        Vec::new()
    } else {
        if obstacles.is_null() {
            return BaStatus::InvalidArgument;
        }
        let slice = unsafe { std::slice::from_raw_parts(obstacles, count) };
        slice
            .iter()
            .map(|c| BaObstacle {
                scene: c.scene,
                id: c.id,
                sticky: c.sticky,
                center: c.center,
                half_extents: c.half_extents,
                adhesion: -1.0,
                friction: -1.0,
            })
            .collect()
    };
    unsafe {
        ba_scene_liquid(
            scene,
            preset,
            material,
            &domain,
            look,
            &emitter,
            1,
            if converted.is_empty() {
                std::ptr::null()
            } else {
                converted.as_ptr()
            },
            converted.len(),
        )
    }
}

/// Full native `ba-fluid-gpu` liquid scene source with arbitrary emitter list
/// (`Jet`, `Box`, `Sphere`, `Cylinder`, `MeshVolume`, `MeshSurface`, `CrownRing`,
/// `WallSplat`), arbitrary collider list (`Box`, `Mesh`, `sticky`, `adhesion`,
/// `friction`), air-shear + impact/crest whitewater droplets, and PR #487
/// multi-node optics.
///
/// # Safety
/// `preset`, `domain`, and `look` must be valid pointers. `emitters` borrows
/// `emitter_count` elements when non-zero; `obstacles` borrows `obstacle_count`
/// elements when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_liquid(
    scene: u64,
    preset: *const c_char,
    material: u32,
    domain_cfg: *const BaLiquidDomain,
    look: *const BaLiquidLook,
    emitters: *const BaEmitter,
    emitter_count: usize,
    obstacles: *const BaObstacle,
    obstacle_count: usize,
) -> BaStatus {
    film::edit(scene, |d| {
        let cfg = unsafe { pointer(domain_cfg.cast_mut())?.read() };
        let preset = LiquidPreset::parse(&unsafe { text(preset)? })
            .ok_or_else(|| invalid("liquid preset"))?;
        let look = unsafe { pointer(look.cast_mut())?.read() }.resolve(preset)?;
        if emitter_count == 0 || emitter_count > isize::MAX as usize / size_of::<BaEmitter>() {
            return Err(invalid("fluid requires at least one emitter"));
        }
        if obstacle_count > isize::MAX as usize / size_of::<BaObstacle>() {
            return Err(invalid("collider count"));
        }
        let emitters = unsafe {
            std::slice::from_raw_parts(pointer(emitters.cast_mut())?.as_ptr(), emitter_count)
        };
        let obstacles = if obstacle_count == 0 {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(pointer(obstacles.cast_mut())?.as_ptr(), obstacle_count)
            }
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

        if cfg.max_particles > 0 {
            domain.liquid.max_particles = cfg.max_particles;
        }
        if cfg.max_whitewater > 0 {
            domain.liquid.whitewater.max_particles = cfg.max_whitewater;
        }
        if cfg.viscosity >= 0.0 {
            domain.liquid.viscosity = cfg.viscosity;
        }
        if cfg.surface_tension >= 0.0 {
            domain.liquid.surface_tension = cfg.surface_tension;
        }

        // Visible room-scale droplet defaults for blood/water splash emission
        if domain.liquid.whitewater.enabled {
            domain.liquid.whitewater.radius_min_m =
                domain.liquid.whitewater.radius_min_m.max(0.0012);
            domain.liquid.whitewater.radius_max_m =
                domain.liquid.whitewater.radius_max_m.max(0.0045);
        }

        if cfg.custom_adhesion != 0 {
            domain.liquid.adhesion.enabled = cfg.adhesion_strength > 0.0;
            domain.liquid.adhesion.strength = cfg.adhesion_strength;
            domain.liquid.adhesion.contact_angle_deg = cfg.contact_angle_deg;
            domain.liquid.adhesion.wall_friction = cfg.wall_friction;
            domain.liquid.adhesion.yield_stress = cfg.yield_stress;
            domain.liquid.adhesion.detach_velocity = cfg.detach_velocity;
            domain.liquid.adhesion.band_voxels = cfg.band_voxels;
            domain.liquid.adhesion.pin_noise = cfg.pin_noise;
        }
        if cfg.custom_splash != 0 {
            domain.liquid.whitewater.enabled = cfg.splash_enabled != 0;
            domain.liquid.whitewater.velocity_threshold = cfg.velocity_threshold;
            domain.liquid.whitewater.crest_threshold = cfg.crest_threshold;
            domain.liquid.whitewater.radius_min_m = cfg.radius_min_m;
            domain.liquid.whitewater.radius_max_m = cfg.radius_max_m;
            domain.liquid.whitewater.lifetime_s = cfg.lifetime_s;
            domain.liquid.whitewater.air_drag = cfg.air_drag;
        }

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

        // In V6, ba-fluid-gpu gates whitewater allocation on `foam.enabled`.
        // For presets like ArterialBlood where `whitewater.enabled == true` and
        // `foam.enabled == false`, activate the V6 whitewater pool with zero foam
        // nucleation so real impact/crest splash + air_shear droplets fire cleanly
        // without creating white soapy foam rafts.
        let mut ballistic_only = false;
        if domain.liquid.whitewater.enabled
            && domain.liquid.whitewater.max_particles > 0
            && !domain.liquid.foam.enabled
        {
            domain.liquid.foam.enabled = true;
            domain.liquid.foam.trapped_air_rate = 0.0;
            domain.liquid.foam.nucleation_rate = 0.0;
            domain.liquid.foam.dissolve_rate_s = 12.0;
            ballistic_only = true;
        }

        let mut sim = FluidSession::new();
        sim.init_domain(domain)
            .map_err(|e| invalid(&e.to_string()))?;

        let mut has_prefill = false;
        for (i, em) in emitters.iter().enumerate() {
            let continuous = em.continuous != 0;
            let ppc = if em.particles_per_cell > 0 {
                em.particles_per_cell
            } else {
                cfg.particles_per_cell.max(1)
            };
            let jitter = if em.jitter >= 0.0 {
                em.jitter
            } else {
                cfg.jitter
            };
            let end_frame = if !continuous {
                Some(em.start_frame)
            } else if em.end_frame == u32::MAX {
                None
            } else {
                Some(em.end_frame)
            };
            if !continuous && em.start_frame == 0 {
                has_prefill = true;
            }
            let prefix = if continuous { "Emitter" } else { "Prefill" };

            if em.kind == BA_EMITTER_MESH_VOLUME {
                if em.scene != scene {
                    return Err(bad_handle());
                }
                let (g, _) = model::world(d, em.id)?;
                let boxes = mesh_volume_boxes(&g.positions, &g.indices)?;
                for (si, (bmin, bmax)) in boxes.into_iter().enumerate() {
                    sim.add_emitter(LiquidEmitter {
                        id: format!("{prefix}.{i}.{si}"),
                        shape: LiquidEmitterShape::Box {
                            min: bmin,
                            max: bmax,
                        },
                        initial_velocity: em.velocity,
                        continuous,
                        particles_per_cell: ppc,
                        start_frame: em.start_frame,
                        end_frame,
                        jitter,
                        enabled: true,
                        keyframes: vec![],
                        phase: None,
                    })
                    .map_err(|e| invalid(&e.to_string()))?;
                }
                continue;
            }

            let (shape, keyframes) = match em.kind {
                BA_EMITTER_JET => {
                    let dir = if em.p1[0] * em.p1[0] + em.p1[1] * em.p1[1] + em.p1[2] * em.p1[2]
                        > 1e-12
                    {
                        em.p1
                    } else {
                        em.velocity
                    };
                    (
                        LiquidEmitterShape::Jet {
                            origin: em.p0,
                            direction: dir,
                            radius: em.r0,
                        },
                        vec![EmitterKeyframe {
                            frame: 0,
                            origin: None,
                            direction: None,
                            radius: None,
                            speed: None,
                            initial_velocity: None,
                            spread: Some(em.spread),
                            turbulence: Some(em.turbulence),
                            turbulence_scale: None,
                        }],
                    )
                }
                BA_EMITTER_BOX => (
                    LiquidEmitterShape::Box {
                        min: em.p0,
                        max: em.p1,
                    },
                    vec![],
                ),
                BA_EMITTER_SPHERE => (
                    LiquidEmitterShape::Sphere {
                        center: em.p0,
                        radius: em.r0,
                    },
                    vec![],
                ),
                BA_EMITTER_CYLINDER => (
                    LiquidEmitterShape::Cylinder {
                        center: em.p0,
                        radius: em.r0,
                        height: em.r1,
                    },
                    vec![],
                ),
                BA_EMITTER_MESH_SURFACE => {
                    if em.scene != scene {
                        return Err(bad_handle());
                    }
                    let (g, _) = model::world(d, em.id)?;
                    (
                        LiquidEmitterShape::MeshSurface {
                            vertices: g.positions,
                            triangles: g.indices,
                        },
                        vec![],
                    )
                }
                BA_EMITTER_CROWN_RING => (
                    LiquidEmitterShape::CrownRing {
                        center: em.p0,
                        major_radius: em.r0,
                        tube_radius: em.r1,
                        outward_speed: em.spread,
                        upward_speed: em.turbulence,
                    },
                    vec![],
                ),
                BA_EMITTER_WALL_SPLAT => (
                    LiquidEmitterShape::WallSplat {
                        origin: em.p0,
                        target_normal: em.p1,
                        radius: em.r0,
                        speed: em.r1,
                        spread_angle_rad: em.spread,
                    },
                    vec![],
                ),
                _ => return Err(invalid("unknown liquid emitter kind")),
            };

            sim.add_emitter(LiquidEmitter {
                id: format!("{prefix}.{i}"),
                shape,
                initial_velocity: em.velocity,
                continuous,
                particles_per_cell: ppc,
                start_frame: em.start_frame,
                end_frame,
                jitter,
                enabled: true,
                keyframes,
                phase: None,
            })
            .map_err(|e| invalid(&e.to_string()))?;
        }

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
            let adhesion_override = (c.adhesion >= 0.0).then_some(c.adhesion);
            let friction_override = (c.friction >= 0.0).then_some(c.friction);
            sim.add_obstacle(Collider {
                id: format!("Collider.{i}"),
                shape,
                sticky: c.sticky != 0 || adhesion_override.is_some_and(|a| a > 0.0),
                enabled: true,
                linear_velocity: [0.; 3],
                angular_velocity: [0.; 3],
                keyframes: vec![],
                pivot: None,
                friction_override,
                adhesion_override,
            })
            .map_err(|e| invalid(&e.to_string()))?;
        }

        // Strict overlap checks for continuous emitters, while allowing one-shot
        // Prefill.* volumes to clip cleanly against curved basin colliders
        // (step_frame strips any prefill particle inside a solid via MeshClearance).
        let report = sim.validate_scene().map_err(|e| invalid(&e.to_string()))?;
        for issue in report.issues {
            let prefill_clip = issue.code == "EMITTER_INSIDE_COLLIDER"
                && issue.message.contains("'Prefill.");
            let multi_prefill = issue.code == "TOO_MANY_SIMULTANEOUS_EMITTERS" && has_prefill;
            if !prefill_clip && !multi_prefill {
                return Err(invalid(&format!("{}: {}", issue.code, issue.message)));
            }
        }

        let layers = Layers::resolve(d, material, &look, None)?;
        Source::install(
            d,
            layers,
            Input::Jet {
                sim: Box::new(sim),
                has_prefill,
                ballistic_only,
                cached: None,
            },
        )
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a closed, outward-oriented hollow tub mesh (inner basin + flat rim +
    /// outer walls + solid bottom) to exercise thin/curved hollow shell collision,
    /// frame-0 prefill, pouring tap jet, impact splash droplets, and sticky rim spill.
    fn build_hollow_tub_mesh() -> (Vec<f32>, Vec<u32>) {
        // Cylindrical hollow tub centered at (0,0), bottom z=0.06..0.12, walls z=0.12..0.46,
        // inner radius 0.30, outer radius 0.36 (6 cm thick porcelain shell with 32 segments).
        let segs = 32usize;
        let r_in = 0.30f32;
        let r_out = 0.36f32;
        let z_bot_out = 0.06f32;
        let z_bot_in = 0.12f32;
        let z_rim = 0.46f32;

        // Profile rings (closed loop in (r, z), CCW in rz -> outward normals around Z)
        // Outer bottom -> outer top -> inner top -> inner bottom
        let profile = [
            (r_out, z_bot_out),
            (r_out, z_rim),
            (r_in, z_rim),
            (r_in, z_bot_in),
        ];
        let mut verts: Vec<[f32; 3]> = Vec::new();
        // Bottom cap center (outer bottom, normal -Z) = idx 0
        verts.push([0.0, 0.0, z_bot_out]);
        // Inner floor center (normal +Z) = idx 1
        verts.push([0.0, 0.0, z_bot_in]);
        // 4 rings of segs vertices starting at idx 2
        for &(r, z) in &profile {
            for s in 0..segs {
                let a = std::f32::consts::TAU * (s as f32) / (segs as f32);
                verts.push([r * a.cos(), r * a.sin(), z]);
            }
        }
        let ring = |k: usize, s: usize| (2 + k * segs + (s % segs)) as u32;
        let mut tris: Vec<u32> = Vec::new();
        // Outer bottom disk (normal -Z)
        for s in 0..segs {
            tris.extend([0, ring(0, s + 1), ring(0, s)]);
        }
        // 3 cylindrical/annular strips: outer wall (0->1), rim (1->2), inner wall (2->3)
        for k in 0..3 {
            for s in 0..segs {
                let a = ring(k, s);
                let b = ring(k, s + 1);
                let c = ring(k + 1, s + 1);
                let d = ring(k + 1, s);
                tris.extend([a, b, c, a, c, d]);
            }
        }
        // Inner floor disk (normal +Z)
        for s in 0..segs {
            tris.extend([1, ring(3, s), ring(3, s + 1)]);
        }
        let xyz: Vec<f32> = verts.into_iter().flatten().collect();
        (xyz, tris)
    }

    #[test]
    fn prefill_tap_jet_sticky_rim_and_smooth_droplets_ten_frame_sanity() {
        let mut scene = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut scene) }, BaStatus::Ok);

        let (xyz, indices) = build_hollow_tub_mesh();
        let mut tub_id = 0u32;
        assert_eq!(
            unsafe {
                ba_scene_add_mesh(
                    scene,
                    c"Tub".as_ptr(),
                    xyz.as_ptr(),
                    xyz.len() / 3,
                    indices.as_ptr(),
                    indices.len() / 3,
                    &mut tub_id,
                )
            },
            BaStatus::Ok
        );

        let domain = BaLiquidDomain {
            min: [-0.65, -0.65, 0.0],
            max: [0.65, 0.65, 1.0],
            grid: [64, 64, 48],
            fps: 24.0,
            particles_per_cell: 8,
            jitter: 0.7,
            rate: 90.0,
            weber: 1.5,
            eject: 0.28,
            custom_adhesion: 1,
            adhesion_strength: 22.0,
            contact_angle_deg: 26.0,
            wall_friction: 0.95,
            yield_stress: 4.5,
            detach_velocity: 1.4,
            band_voxels: 2.5,
            pin_noise: 0.25,
            custom_splash: 1,
            splash_enabled: 1,
            velocity_threshold: 0.9,
            crest_threshold: 0.06,
            radius_min_m: 0.0015,
            radius_max_m: 0.0045,
            lifetime_s: 2.0,
            air_drag: 0.25,
            max_particles: 0,
            max_whitewater: 0,
            viscosity: -1.0,
            surface_tension: -1.0,
        };
        let look = BaLiquidLook::default();
        // Prefill tub nearly to the brim (z=0.13..0.445) + pouring tap jet from above
        let emitters = [
            BaEmitter {
                kind: BA_EMITTER_BOX,
                continuous: 0,
                start_frame: 0,
                end_frame: 0,
                p0: [-0.27, -0.27, 0.13],
                p1: [0.27, 0.27, 0.445],
                jitter: -1.0,
                ..Default::default()
            },
            BaEmitter {
                kind: BA_EMITTER_JET,
                continuous: 1,
                start_frame: 0,
                end_frame: 12,
                p0: [-0.14, 0.0, 0.74],
                p1: [0.55, 0.0, -3.2],
                velocity: [0.55, 0.0, -3.2],
                r0: 0.042,
                spread: 0.04,
                turbulence: 0.08,
                jitter: -1.0,
                ..Default::default()
            },
        ];
        let obstacles = [
            BaObstacle {
                scene,
                id: tub_id,
                sticky: 1,
                center: [0.0; 3],
                half_extents: [0.0; 3],
                adhesion: 24.0,
                friction: 1.0,
            },
            BaObstacle {
                scene: 0,
                id: 0,
                sticky: 1,
                center: [0.0, 0.0, 0.03],
                half_extents: [0.65, 0.65, 0.03],
                adhesion: 16.0,
                friction: 0.85,
            },
        ];
        assert_eq!(
            unsafe {
                ba_scene_liquid(
                    scene,
                    c"blood".as_ptr(),
                    u32::MAX,
                    &domain,
                    &look,
                    emitters.as_ptr(),
                    emitters.len(),
                    obstacles.as_ptr(),
                    obstacles.len(),
                )
            },
            BaStatus::Ok,
            "ba_scene_liquid failed: {:?}",
            host::last_error_string()
        );

        // Verify frame 0 has real prefilled liquid mesh + PR #487 multi-node blood shader
        let (f0_liquid_verts, f0_liquid_tris) = with(&SCENES, scene, |d| {
            let body_graph = d
                .textures
                .graphs
                .values()
                .find(|g| g.nodes.values().any(|n| n.ty == "mix_closure"))
                .expect("expected PR #487 dual-BSDF blood shader graph");
            assert!(body_graph.nodes.values().any(|n| n.ty == "rgb_ramp"));
            assert!(body_graph.nodes.values().any(|n| n.ty == "bump"));
            assert!(body_graph.nodes.values().any(|n| n.ty == "add_closure"));

            let sample0 = d.film.sample(&d.scene, 0)?;
            let liq = sample0
                .scene
                .meshes
                .iter()
                .find(|m| m.name == "Fluid.0.Liquid")
                .expect("frame 0 must contain prefilled Fluid.0.Liquid mesh");
            let tris = liq.geometry.face_offsets.len().saturating_sub(1);
            Ok((liq.geometry.positions.len(), tris))
        })
        .unwrap();
        assert!(f0_liquid_verts > 500, "frame 0 prefill verts={f0_liquid_verts}");
        assert!(f0_liquid_tris > 500, "frame 0 prefill tris={f0_liquid_tris}");

        // Verify frame 10 has smooth 80-tri spray droplets AND liquid spilling over the rim down the sticky outer wall
        let (f10_liquid_verts, f10_spray_verts, f10_spray_tris, outer_wall_verts) =
            with(&SCENES, scene, |d| {
                let sample10 = d.film.sample(&d.scene, 10)?;
                let liq = sample10
                    .scene
                    .meshes
                    .iter()
                    .find(|m| m.name == "Fluid.0.Liquid")
                    .expect("frame 10 must contain Fluid.0.Liquid");
                let spray = sample10
                    .scene
                    .meshes
                    .iter()
                    .find(|m| m.name == "Fluid.0.Spray")
                    .expect("frame 10 must contain Fluid.0.Spray droplets");
                let outer_wall = liq
                    .geometry
                    .positions
                    .iter()
                    .filter(|p| {
                        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                        r > 0.355 && p[2] < 0.455 && p[2] > 0.06
                    })
                    .count();
                Ok((
                    liq.geometry.positions.len(),
                    spray.geometry.positions.len(),
                    spray.geometry.face_offsets.len().saturating_sub(1),
                    outer_wall,
                ))
            })
            .unwrap();
        eprintln!(
            "SANITY_OK: f0_liquid_verts={f0_liquid_verts} f0_liquid_tris={f0_liquid_tris}              f10_liquid_verts={f10_liquid_verts} f10_spray_verts={f10_spray_verts}              f10_spray_tris={f10_spray_tris} outer_wall_spill_verts={outer_wall_verts}"
        );
        assert!(f10_spray_verts > 0 && f10_spray_tris > 0, "expected real spray droplets at frame 10");
        assert_eq!(f10_spray_tris % 80, 0, "expected 80-tri smooth ellipsoidal droplets");
        assert!(
            outer_wall_verts > 20,
            "expected blood spilling over the sticky rim down the outer wall (got {outer_wall_verts})"
        );
        assert_eq!(unsafe { ba_scene_free(scene) }, BaStatus::Ok);
    }
}