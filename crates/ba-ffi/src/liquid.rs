//! Native GPU sources live with their scene; solved frames are cached per
//! simulation configuration so backward seeks and warm re-renders are instant.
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
use std::collections::BTreeMap;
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
    values: Vec<[f32; 4]>,
    hashes: &scene::MeshHashes,
) -> anyhow::Result<()> {
    let mesh_id = scene::id(4, i);
    let mesh = &graph.meshes[&mesh_id];
    anyhow::ensure!(values.len() == mesh.positions.len(), "invalid rain weights");
    if matches!(label, ".cycles.attr.rain_weight" | ".cycles.attr.wet_mask") {
        graph.entities.get_mut(&scene::id(3, i)).unwrap().visibility &= !32;
    }
    scene::mesh_attribute_hashed(
        &mut graph.assets,
        mesh,
        i,
        hashes.get(&mesh_id),
        4 + label.len() + 1 + values.len() * 16,
        |data| {
            data.extend((label.len() as u32).to_le_bytes());
            data.extend(label.as_bytes());
            data.push(0);
            scene::append_f32_array_bytes(data, &values);
        },
    )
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
    _fps: f32,
    ballistic_only: bool,
) -> anyhow::Result<FluidMesh> {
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
        // Small airborne blood droplets are dominated by surface tension
        // (nearly spherical / subtle teardrop <= 1.45x aspect ratio); Cycles
        // shutter motion blur (from mesh.velocities) handles fast streaks.
        // Volume-preserving prolate ellipsoid: r_perp^2 * r_axial = radius^3
        // with aspect = r_axial / r_perp = stretch^(3/2) <= 1.45.
        let aspect = (1.0 + 0.08 * (speed - 0.5).max(0.0)).clamp(1.0, 1.45);
        let stretch = aspect.powf(2.0 / 3.0);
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

pub(crate) struct LiquidCouplingInfo {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub config_hash: [u8; 32],
    pub auto_stain_color: [f32; 3],
    pub auto_temp_c: f32,
}

pub(super) struct Source {
    layers: Layers,
    input: Input,
}

struct CachedJetSurface {
    liquid: FluidMesh,
    spray: Option<FluidMesh>,
    wetting: Option<(FluidMesh, Vec<f32>)>,
}

const MAX_CACHED_SIM_CONFIGS: usize = 16;

#[derive(Default)]
struct SharedLiquidCache {
    order: Vec<[u8; 32]>,
    by_config: HashMap<[u8; 32], BTreeMap<u32, Arc<CachedJetSurface>>>,
}

impl SharedLiquidCache {
    fn get(&mut self, config_hash: [u8; 32], frame: u32) -> Option<Arc<CachedJetSurface>> {
        let surface = self.by_config.get(&config_hash)?.get(&frame).cloned()?;
        if let Some(pos) = self.order.iter().position(|h| *h == config_hash) {
            self.order.remove(pos);
            self.order.push(config_hash);
        }
        Some(surface)
    }

    fn insert(&mut self, config_hash: [u8; 32], frame: u32, surface: Arc<CachedJetSurface>) {
        if let Some(pos) = self.order.iter().position(|h| *h == config_hash) {
            self.order.remove(pos);
        } else if self.order.len() >= MAX_CACHED_SIM_CONFIGS {
            let evicted = self.order.remove(0);
            self.by_config.remove(&evicted);
        }
        self.order.push(config_hash);
        // Zero arbitrary frame cap within a simulation configuration: every
        // solved frame stays cached for instant backward seeks.
        self.by_config
            .entry(config_hash)
            .or_default()
            .insert(frame, surface);
    }
}

fn shared_liquid_cache() -> &'static Mutex<SharedLiquidCache> {
    static CACHE: OnceLock<Mutex<SharedLiquidCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(SharedLiquidCache::default()))
}

fn extract_jet_surface(
    sim: &mut FluidSession,
    ballistic_only: bool,
) -> anyhow::Result<Arc<CachedJetSurface>> {
    let liquid = sim.extract_mesh()?;
    let spray_pts = sim.read_whitewater()?;
    let fps = sim.domain().map(|d| d.fps).unwrap_or(24.0);
    let spray = if !spray_pts.is_empty() {
        let mesh = smooth_droplets(&spray_pts, fps, ballistic_only)?;
        (!mesh.indices.is_empty()).then_some(mesh)
    } else {
        None
    };
    let wetting = sim.extract_wetting_surface()?.map(|surf| {
        let mask = surf
            .scalars
            .into_iter()
            .find(|(k, _)| *k == "wet_mask")
            .map(|(_, v)| v)
            .unwrap_or_else(|| vec![1.0; surf.mesh.positions.len()]);
        (surf.mesh, mask)
    });
    Ok(Arc::new(CachedJetSurface {
        liquid,
        spray,
        wetting,
    }))
}

enum Input {
    Jet {
        sim: Box<FluidSession>,
        sim_config_hash: [u8; 32],
        auto_stain_color: [f32; 3],
        auto_temp_c: f32,
        coupled_hash: Option<[u8; 32]>,
        active_coupled_hash: Option<[u8; 32]>,
        has_prefill: bool,
        ballistic_only: bool,
        sim_steps: u64,
        local_cache: BTreeMap<u32, Arc<CachedJetSurface>>,
    },
    Rain(Box<(RainConfig, PrecipitationField, Option<DropletMesher>)>),
    Cache(PathBuf, Box<Sequence>),
}

impl Source {
    fn install(d: &mut Document, layers: Layers, input: Input) -> Result {
        d.film.liquids.push(Arc::new(Mutex::new(Self { layers, input })));
        Ok(())
    }

    pub(crate) fn sim_steps(&self) -> u64 {
        match &self.input {
            Input::Jet { sim_steps, .. } => *sim_steps,
            _ => 0,
        }
    }

    pub(crate) fn sim_config_hash(&self) -> Option<[u8; 32]> {
        match &self.input {
            Input::Jet { sim_config_hash, .. } => Some(*sim_config_hash),
            _ => None,
        }
    }

    pub(crate) fn set_layers(&mut self, layers: Layers) {
        self.layers = layers;
    }

    pub(crate) fn layers(&self) -> Layers {
        self.layers
    }

    pub(crate) fn coupling_info(&self) -> Option<LiquidCouplingInfo> {
        match &self.input {
            Input::Jet {
                sim,
                sim_config_hash,
                auto_stain_color,
                auto_temp_c,
                ..
            } => {
                let d = sim.domain()?;
                Some(LiquidCouplingInfo {
                    min: d.domain_min,
                    max: d.domain_max,
                    config_hash: *sim_config_hash,
                    auto_stain_color: *auto_stain_color,
                    auto_temp_c: *auto_temp_c,
                })
            }
            _ => None,
        }
    }

    pub(crate) fn set_coupled_hash(&mut self, hash: [u8; 32]) {
        if let Input::Jet {
            coupled_hash,
            local_cache,
            ..
        } = &mut self.input
            && *coupled_hash != Some(hash)
        {
            *coupled_hash = Some(hash);
            local_cache.clear();
        }
    }

    pub(crate) fn clear_coupled_hash(&mut self) {
        if let Input::Jet {
            sim,
            coupled_hash,
            active_coupled_hash,
            local_cache,
            ..
        } = &mut self.input
            && (coupled_hash.take().is_some() || active_coupled_hash.take().is_some())
        {
            local_cache.clear();
            if let Some(ls) = sim.liquid_solver_mut() {
                ls.disable_dynamic_solid();
            }
            let _ = sim.reset();
        }
    }

    pub(crate) fn active_coupled_hash(&self) -> Option<[u8; 32]> {
        match &self.input {
            Input::Jet {
                active_coupled_hash,
                ..
            } => *active_coupled_hash,
            _ => None,
        }
    }

    pub(crate) fn live_frame(&self) -> Option<u32> {
        match &self.input {
            Input::Jet {
                sim, has_prefill, ..
            } => {
                let cur = sim.current_frame();
                if *has_prefill {
                    cur.checked_sub(1)
                } else {
                    Some(cur)
                }
            }
            _ => None,
        }
    }

    pub(crate) fn has_cached_frame(&mut self, hash: [u8; 32], frame: u32) -> bool {
        let Input::Jet {
            coupled_hash,
            local_cache,
            ..
        } = &mut self.input
        else {
            return false;
        };
        if *coupled_hash == Some(hash) && local_cache.contains_key(&frame) {
            return true;
        }
        if let Some(hit) = shared_liquid_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(hash, frame)
        {
            *coupled_hash = Some(hash);
            local_cache.insert(frame, hit);
            return true;
        }
        false
    }

    pub(crate) fn reset_for_coupling(&mut self, hash: [u8; 32]) -> anyhow::Result<()> {
        let Input::Jet {
            sim,
            coupled_hash,
            active_coupled_hash,
            local_cache,
            ..
        } = &mut self.input
        else {
            return Err(anyhow::anyhow!("not a live GPU liquid source"));
        };
        sim.reset()?;
        *coupled_hash = Some(hash);
        *active_coupled_hash = Some(hash);
        local_cache.clear();
        Ok(())
    }

    pub(crate) fn coupled_sim_mut(&mut self) -> anyhow::Result<(&mut FluidSession, bool)> {
        match &mut self.input {
            Input::Jet {
                sim, has_prefill, ..
            } => Ok((sim.as_mut(), *has_prefill)),
            _ => Err(anyhow::anyhow!("not a live GPU liquid source")),
        }
    }

    pub(crate) fn record_coupled_step(&mut self) {
        if let Input::Jet { sim_steps, .. } = &mut self.input {
            *sim_steps += 1;
        }
    }

    pub(crate) fn capture_and_cache_frame(
        &mut self,
        hash: [u8; 32],
        frame: u32,
    ) -> anyhow::Result<()> {
        let Input::Jet {
            sim,
            ballistic_only,
            local_cache,
            ..
        } = &mut self.input
        else {
            return Err(anyhow::anyhow!("not a live GPU liquid source"));
        };
        let built = extract_jet_surface(sim, *ballistic_only)?;
        shared_liquid_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(hash, frame, Arc::clone(&built));
        local_cache.insert(frame, built);
        Ok(())
    }

    pub fn append(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
    ) -> anyhow::Result<()> {
        let eye = sample.scene.camera.location;
        let layers = self.layers();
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
                let values = w.into_iter().map(|w| [w, w, w, 1.0]).collect();
                sample.rain.push((scene.meshes.len(), label, values));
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
                sim_config_hash,
                coupled_hash,
                has_prefill,
                ballistic_only,
                sim_steps,
                local_cache,
                ..
            } => {
                let cache_hash = coupled_hash.unwrap_or(*sim_config_hash);
                let surface = if let Some(hit) = local_cache.get(&frame).cloned() {
                    hit
                } else if let Some(hit) = shared_liquid_cache()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(cache_hash, frame)
                {
                    local_cache.insert(frame, Arc::clone(&hit));
                    hit
                } else {
                    let target = if *has_prefill {
                        frame
                            .checked_add(1)
                            .ok_or_else(|| anyhow::anyhow!("fluid frame overflow"))?
                    } else {
                        frame
                    };
                    if target == 0 {
                        if sim.current_frame() > 0 {
                            sim.reset()?;
                        }
                        let built = extract_jet_surface(sim, *ballistic_only)?;
                        shared_liquid_cache()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(cache_hash, 0, Arc::clone(&built));
                        local_cache.insert(0, Arc::clone(&built));
                        built
                    } else {
                        if target < sim.current_frame() {
                            sim.reset()?;
                        }
                        if !*has_prefill
                            && sim.current_frame() == 0
                            && !local_cache.contains_key(&0)
                        {
                            let built = extract_jet_surface(sim, *ballistic_only)?;
                            shared_liquid_cache()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(cache_hash, 0, Arc::clone(&built));
                            local_cache.insert(0, built);
                        }
                        while sim.current_frame() < target {
                            sim.step_frame()?;
                            *sim_steps += 1;
                            let cur = sim.current_frame();
                            let solved_frame = if *has_prefill { cur - 1 } else { cur };
                            if let std::collections::btree_map::Entry::Vacant(slot) =
                                local_cache.entry(solved_frame)
                            {
                                let shared_hit = shared_liquid_cache()
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .get(cache_hash, solved_frame);
                                let entry = if let Some(hit) = shared_hit {
                                    // Keep host-side mesh-skin wetting film advancing frame-by-frame
                                    // even when reusing a previously cached frame mesh.
                                    let _ = sim.wetting_state();
                                    hit
                                } else {
                                    let built = extract_jet_surface(sim, *ballistic_only)?;
                                    shared_liquid_cache()
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(cache_hash, solved_frame, Arc::clone(&built));
                                    built
                                };
                                slot.insert(entry);
                            }
                        }
                        local_cache
                            .get(&frame)
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("missing cached fluid frame {frame}"))?
                    }
                };
                add("Liquid", surface.liquid.clone(), layers.body, None, None)?;
                if let Some(spray_mesh) = &surface.spray {
                    add("Spray", spray_mesh.clone(), layers.spray, None, None)?;
                }
                if let Some((wetting_mesh, wet_mask)) = &surface.wetting {
                    add(
                        "Wetting.0",
                        wetting_mesh.clone(),
                        layers.pool,
                        Some(wet_mask.clone()),
                        None,
                    )?;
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
    boundary(|| {
        let cfg = unsafe { pointer(domain_cfg.cast_mut())?.read() };
        let preset = LiquidPreset::parse(&unsafe { text(preset)? })
            .ok_or_else(|| invalid("liquid preset"))?;
        let look_raw = unsafe { pointer(look.cast_mut())?.read() };
        let look = look_raw.resolve(preset)?;
        let auto_stain_color = ba_snow_gpu::derive_stain_color(
            preset,
            if look_raw.custom != 0 { Some(&look) } else { None },
        );
        let auto_temp_c = ba_snow_gpu::derive_liquid_temp_c(preset);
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
        let mut refs = Vec::new();
        for em in emitters {
            if matches!(em.kind, BA_EMITTER_MESH_VOLUME | BA_EMITTER_MESH_SURFACE) {
                if em.scene != scene {
                    return Err(bad_handle());
                }
                refs.push(em.id);
            }
        }
        for collider in obstacles {
            if collider.scene != 0 {
                if collider.scene != scene {
                    return Err(bad_handle());
                }
                refs.push(collider.id);
            }
        }
        dynamics::edit_liquid_document(scene, &refs, material, |d, map, material, prev_liquids| {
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

        let mut config_hasher = blake3::Hasher::new();
        config_hasher.update(b"ba_scene_liquid_v2");
        config_hasher.update(&[u8::from(ballistic_only)]);
        config_hasher.update(
            &serde_json::to_vec(&domain).map_err(|e| invalid(&e.to_string()))?,
        );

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
                let (g, _) = model::world(d, map.get(&em.id).copied().unwrap_or(em.id))?;
                let boxes = mesh_volume_boxes(&g.positions, &g.indices)?;
                for (si, (bmin, bmax)) in boxes.into_iter().enumerate() {
                    let emitter = LiquidEmitter {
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
                    };
                    config_hasher.update(
                        &serde_json::to_vec(&emitter).map_err(|e| invalid(&e.to_string()))?,
                    );
                    sim.add_emitter(emitter)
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
                    let (g, _) = model::world(d, map.get(&em.id).copied().unwrap_or(em.id))?;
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

            let emitter = LiquidEmitter {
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
            };
            config_hasher.update(
                &serde_json::to_vec(&emitter).map_err(|e| invalid(&e.to_string()))?,
            );
            sim.add_emitter(emitter)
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
                let (g, _) = model::world(d, map.get(&c.id).copied().unwrap_or(c.id))?;
                ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices: g.positions,
                    triangles: g.indices,
                })
            };
            let adhesion_override = (c.adhesion >= 0.0).then_some(c.adhesion);
            let friction_override = (c.friction >= 0.0).then_some(c.friction);
            let collider = Collider {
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
            };
            config_hasher.update(
                &serde_json::to_vec(&collider).map_err(|e| invalid(&e.to_string()))?,
            );
            sim.add_obstacle(collider)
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

        config_hasher.update(&[u8::from(has_prefill)]);
        let sim_config_hash = *config_hasher.finalize().as_bytes();
        let layers = Layers::resolve(d, material, &look, None)?;
        let mut reused = None;
        for source in prev_liquids {
            let mut guard = source
                .lock()
                .map_err(|_| engine("fluid source poisoned"))?;
            if guard.sim_config_hash() == Some(sim_config_hash) {
                guard.set_layers(layers);
                reused = Some(Arc::clone(source));
                break;
            }
        }
        if let Some(source) = reused {
            d.film.liquids.push(source);
            return Ok(());
        }
        Source::install(
            d,
            layers,
            Input::Jet {
                sim: Box::new(sim),
                sim_config_hash,
                auto_stain_color,
                auto_temp_c,
                coupled_hash: None,
                active_coupled_hash: None,
                has_prefill,
                ballistic_only,
                sim_steps: 0,
                local_cache: BTreeMap::new(),
            },
        )
        })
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
    boundary(|| dynamics::edit_liquid_document(scene, &[], material, |d, _, material, _| {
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
    }))
}

/// # Safety
/// directory is a NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_sequence(
    scene: u64,
    material: u32,
    directory: *const c_char,
) -> BaStatus {
    boundary(|| dynamics::edit_liquid_document(scene, &[], material, |d, _, material, _| {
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
    }))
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

    #[test]
    fn smooth_droplets_caps_velocity_aspect_ratio_and_preserves_volume() {
        let r = 0.0025_f32;
        let slow = GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 0.2, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast = GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 25.0, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let m_slow = smooth_droplets(&[slow], 24.0, true).unwrap();
        let m_fast = smooth_droplets(&[fast], 24.0, true).unwrap();
        assert_eq!(m_slow.indices.len(), 240);
        assert_eq!(m_fast.indices.len(), 240);

        let extent = |m: &FluidMesh, axis: usize| -> f32 {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for p in &m.positions {
                lo = lo.min(p[axis]);
                hi = hi.max(p[axis]);
            }
            hi - lo
        };
        let signed_volume = |m: &FluidMesh| -> f32 {
            let mut sum = 0.0_f32;
            for tri in m.indices.as_chunks::<3>().0 {
                let a = Vec3::from(m.positions[tri[0] as usize]);
                let b = Vec3::from(m.positions[tri[1] as usize]);
                let c = Vec3::from(m.positions[tri[2] as usize]);
                sum += a.dot(b.cross(c)) / 6.0;
            }
            sum
        };

        let slow_aspect = extent(&m_slow, 2) / extent(&m_slow, 0);
        let fast_aspect = extent(&m_fast, 2) / extent(&m_fast, 0);
        assert!(
            (slow_aspect - 1.0).abs() < 1e-3,
            "slow droplet should stay spherical: aspect={slow_aspect}"
        );
        assert!(
            (1.40..=1.451).contains(&fast_aspect),
            "fast droplet aspect must cap at <= 1.45x: aspect={fast_aspect}"
        );
        let v_slow = signed_volume(&m_slow);
        let v_fast = signed_volume(&m_fast);
        assert!(
            ((v_fast / v_slow) - 1.0).abs() < 1e-4,
            "ellipsoid must preserve sphere volume: {v_fast} vs {v_slow}"
        );
    }

    #[test]
    fn sticky_floor_box_accumulates_persistent_wet_mask_thin_film() {
        let mut scene = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut scene) }, BaStatus::Ok);

        let domain = BaLiquidDomain {
            min: [-0.5, -0.5, 0.0],
            max: [0.5, 0.5, 0.8],
            grid: [48, 48, 40],
            fps: 24.0,
            particles_per_cell: 8,
            jitter: 0.7,
            ..Default::default()
        };
        let look = BaLiquidLook::default();
        // Pouring blood jet directly down onto the sticky floor box (frames 0..=4),
        // then turn off the jet so we can verify wet_mask persistence on later frames!
        let emitters = [BaEmitter {
            kind: BA_EMITTER_JET,
            continuous: 1,
            start_frame: 0,
            end_frame: 4,
            p0: [0.0, 0.0, 0.42],
            p1: [0.0, 0.0, -3.5],
            velocity: [0.0, 0.0, -3.5],
            r0: 0.055,
            spread: 0.05,
            turbulence: 0.05,
            jitter: -1.0,
            ..Default::default()
        }];
        let obstacles = [BaObstacle {
            scene: 0,
            id: 0,
            sticky: 1,
            center: [0.0, 0.0, 0.04],
            half_extents: [0.48, 0.48, 0.04],
            adhesion: 18.0,
            friction: 0.85,
        }];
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

        let inspect_wetting = |frame: u32| -> (usize, usize, f32) {
            with(&SCENES, scene, |d| {
                let sample = d.film.sample(&d.scene, frame)?;
                let (mesh_idx, wet_mesh) = sample
                    .scene
                    .meshes
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.name.starts_with("Fluid.0.Wetting."))
                    .expect("expected Fluid.0.Wetting.* thin-film mesh on sticky floor");
                let (_, attr_label, weights) = sample
                    .rain
                    .iter()
                    .find(|(idx, _, _)| *idx == mesh_idx)
                    .expect("expected wet_mask attribute on wetting mesh");
                assert_eq!(*attr_label, ".cycles.attr.wet_mask");
                assert_eq!(weights.len(), wet_mesh.geometry.positions.len());
                let wet_verts = weights.iter().filter(|w| w[0] > 0.05).count();
                let max_wet = weights.iter().map(|w| w[0]).fold(0.0_f32, f32::max);
                Ok((wet_mesh.geometry.positions.len(), wet_verts, max_wet))
            })
            .unwrap()
        };

        let (v6, wet6, max6) = inspect_wetting(6);
        let (v10, wet10, max10) = inspect_wetting(10);
        assert!(
            v6 > 0 && wet6 > 10 && max6 > 0.2,
            "frame 6 must accumulate non-zero wet_mask on sticky floor (verts={v6}, wet={wet6}, max={max6})"
        );
        assert!(
            v10 > 0 && wet10 > 10 && max10 > 0.2,
            "frame 10 must retain persistent wet_mask after jet stops (verts={v10}, wet={wet10}, max={max10})"
        );
        assert_eq!(unsafe { ba_scene_free(scene) }, BaStatus::Ok);
    }

    #[test]
    fn backward_frame_seek_hits_cache_with_zero_sim_steps() {
        let mut scene = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut scene) }, BaStatus::Ok);

        let domain = BaLiquidDomain {
            min: [-0.45, -0.45, 0.0],
            max: [0.45, 0.45, 0.75],
            grid: [40, 40, 36],
            fps: 24.0,
            particles_per_cell: 8,
            jitter: 0.65,
            ..Default::default()
        };
        let look = BaLiquidLook::default();
        let emitters = [BaEmitter {
            kind: BA_EMITTER_JET,
            continuous: 1,
            start_frame: 0,
            end_frame: 12,
            p0: [0.02, -0.01, 0.48],
            p1: [0.15, 0.0, -3.1],
            velocity: [0.15, 0.0, -3.1],
            r0: 0.048,
            spread: 0.04,
            turbulence: 0.06,
            jitter: -1.0,
            ..Default::default()
        }];
        let obstacles = [BaObstacle {
            scene: 0,
            id: 0,
            sticky: 1,
            center: [0.0, 0.0, 0.03],
            half_extents: [0.44, 0.44, 0.03],
            adhesion: 16.0,
            friction: 0.85,
        }];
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

        let eval_and_steps = |sc: u64, frame: u32| -> (u64, Vec<[f32; 3]>, Vec<i32>) {
            with(&SCENES, sc, |d| {
                let sample = d.film.sample(&d.scene, frame)?;
                let liq = sample
                    .scene
                    .meshes
                    .iter()
                    .find(|m| m.name == "Fluid.0.Liquid")
                    .expect("expected Fluid.0.Liquid mesh");
                let steps = d.film.liquids[0].lock().unwrap().sim_steps();
                Ok((
                    steps,
                    liq.geometry.positions.clone(),
                    liq.geometry.corner_verts.clone(),
                ))
            })
            .unwrap()
        };

        // Jump directly to frame 10 (solves & caches frames 0..=10)
        let (steps_after_10, pos_10, _idx_10) = eval_and_steps(scene, 10);
        assert!(steps_after_10 >= 10, "expected >= 10 sim steps for frame 10, got {steps_after_10}");
        assert!(!pos_10.is_empty());

        // Seek backward to frame 3: MUST hit cache with ZERO additional sim steps!
        let (steps_after_3, pos_3, idx_3) = eval_and_steps(scene, 3);
        assert_eq!(
            steps_after_3, steps_after_10,
            "backward seek f10 -> f3 must execute 0 sim steps"
        );
        assert!(!pos_3.is_empty());
        assert_ne!(
            pos_3, pos_10,
            "frame 3 mesh must be distinct from frame 10 mesh"
        );

        // Repeat backward seek to frame 3: still 0 sim steps and exact bit-for-bit mesh!
        let (steps_repeat_3, pos_3_again, idx_3_again) = eval_and_steps(scene, 3);
        assert_eq!(steps_repeat_3, steps_after_10);
        assert_eq!(pos_3_again, pos_3);
        assert_eq!(idx_3_again, idx_3);

        // Warm re-creation with identical sim config (e.g. lighting/camera edit in warm session):
        // MUST hit shared cache with ZERO sim steps and return exact frame-3 mesh!
        let mut scene2 = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut scene2) }, BaStatus::Ok);
        assert_eq!(
            unsafe {
                ba_scene_liquid(
                    scene2,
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
            BaStatus::Ok
        );
        let (warm_steps, warm_pos_3, warm_idx_3) = eval_and_steps(scene2, 3);
        assert_eq!(
            warm_steps, 0,
            "warm re-render with identical sim config must hit cache with 0 sim steps"
        );
        assert_eq!(warm_pos_3, pos_3);
        assert_eq!(warm_idx_3, idx_3);

        assert_eq!(unsafe { ba_scene_free(scene2) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_free(scene) }, BaStatus::Ok);
    }
}