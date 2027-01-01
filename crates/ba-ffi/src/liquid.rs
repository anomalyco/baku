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

/// Flag bits packed into [`BaObstacle::sticky`] (preserving the 48-byte C ABI).
pub const BA_OBSTACLE_STICKY: u32 = 1;
pub const BA_OBSTACLE_KIND_MASK: u32 = 0xff << 8;
pub const BA_OBSTACLE_STATIC: u32 = 0;
pub const BA_OBSTACLE_DEFORMING_MESH: u32 = 1 << 8;
pub const BA_OBSTACLE_ACTOR: u32 = 2 << 8;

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

/// One explicit moving-window keyframe for [`BaLiquidOptions`]. Mirrors `baku.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaWindowKey {
    pub frame: i32,
    pub center: [f32; 3],
}

const _: () = assert!(size_of::<BaWindowKey>() == 16);

pub const BA_LIQUID_HAS_TRANSFORM: u32 = 1 << 0;
pub const BA_LIQUID_HAS_BOUNDARIES: u32 = 1 << 1;
pub const BA_LIQUID_SPARSE_ENABLED: u32 = 1 << 2;
pub const BA_LIQUID_SPARSE_HOST_PAGING: u32 = 1 << 3;
pub const BA_LIQUID_WINDOW_ENABLED: u32 = 1 << 4;
pub const BA_LIQUID_WINDOW_OUTFLOW_ONLY: u32 = 1 << 5;
pub const BA_LIQUID_NESTED_ENABLED: u32 = 1 << 6;
pub const BA_LIQUID_HAS_CLOSING_ITERS: u32 = 1 << 7;
pub const BA_LIQUID_CULL_INTERIOR_CAVITIES: u32 = 1 << 8;

const BA_LIQUID_KNOWN_FLAGS: u32 = BA_LIQUID_HAS_TRANSFORM
    | BA_LIQUID_HAS_BOUNDARIES
    | BA_LIQUID_SPARSE_ENABLED
    | BA_LIQUID_SPARSE_HOST_PAGING
    | BA_LIQUID_WINDOW_ENABLED
    | BA_LIQUID_WINDOW_OUTFLOW_ONLY
    | BA_LIQUID_NESTED_ENABLED
    | BA_LIQUID_HAS_CLOSING_ITERS
    | BA_LIQUID_CULL_INTERIOR_CAVITIES;

/// Extended native liquid domain options (92 bytes, 23 packed 4-byte fields).
/// Mirrors `BaLiquidOptions` in `baku.h`; every field is 4-byte aligned with zero
/// implicit padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaLiquidOptions {
    pub abi_size: u32,
    pub version: u32,
    pub flags: u32,
    pub boundary_closed_mask: u32,
    pub origin: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub sparse_ghost_bricks: u32,
    pub sparse_sleep_frames: u32,
    pub sparse_sleep_speed: f32,
    pub window_anchor_offset: [f32; 3],
    pub window_sponge_cells: u32,
    pub window_sponge_strength: f32,
    pub nested_band_cells: u32,
    pub nested_relax_rate: f32,
    pub nested_ppc: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<BaLiquidOptions>() == 92);

impl Default for BaLiquidOptions {
    fn default() -> Self {
        Self {
            abi_size: 92,
            version: 1,
            flags: 0,
            boundary_closed_mask: 0,
            origin: [0.0; 3],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            sparse_ghost_bricks: 1,
            sparse_sleep_frames: 0,
            sparse_sleep_speed: 0.02,
            window_anchor_offset: [0.0; 3],
            window_sponge_cells: 4,
            window_sponge_strength: 0.35,
            nested_band_cells: 4,
            nested_relax_rate: 0.65,
            nested_ppc: 8,
            reserved: 0,
        }
    }
}

impl BaLiquidOptions {
    fn validate(&self) -> Result {
        if self.abi_size != 92 {
            return Err(invalid("BaLiquidOptions.abi_size must be 92"));
        }
        if self.version != 1 {
            return Err(invalid("BaLiquidOptions.version must be 1"));
        }
        if self.flags & !BA_LIQUID_KNOWN_FLAGS != 0 {
            return Err(invalid("BaLiquidOptions.flags has unknown bits"));
        }
        Ok(())
    }

    fn hash_into(&self, h: &mut blake3::Hasher) {
        let put_u32 = |h: &mut blake3::Hasher, v: u32| {
            h.update(&v.to_le_bytes());
        };
        put_u32(h, self.abi_size);
        put_u32(h, self.version);
        put_u32(h, self.flags);
        put_u32(h, self.boundary_closed_mask);
        for v in self.origin {
            h.update(&v.to_bits().to_le_bytes());
        }
        for v in self.rotation_xyzw {
            h.update(&v.to_bits().to_le_bytes());
        }
        put_u32(h, self.sparse_ghost_bricks);
        put_u32(h, self.sparse_sleep_frames);
        for v in [
            self.sparse_sleep_speed,
            self.window_anchor_offset[0],
            self.window_anchor_offset[1],
            self.window_anchor_offset[2],
        ] {
            h.update(&v.to_bits().to_le_bytes());
        }
        put_u32(h, self.window_sponge_cells);
        h.update(&self.window_sponge_strength.to_bits().to_le_bytes());
        put_u32(h, self.nested_band_cells);
        h.update(&self.nested_relax_rate.to_bits().to_le_bytes());
        put_u32(h, self.nested_ppc);
        put_u32(h, self.reserved);
    }
}

struct ResolvedLiquidOptions {
    raw: BaLiquidOptions,
    non_default: bool,
}

fn resolve_liquid_options(
    raw: BaLiquidOptions,
    has_window_keys: bool,
    has_nested_parent: bool,
    has_nested_export: bool,
) -> Result<ResolvedLiquidOptions> {
    raw.validate()?;
    let non_default = raw.flags != 0
        || raw.boundary_closed_mask != 0
        || has_window_keys
        || has_nested_parent
        || has_nested_export;
    Ok(ResolvedLiquidOptions { raw, non_default })
}

fn apply_liquid_options(
    domain: &mut DomainConfig,
    opts: &BaLiquidOptions,
    keys: &[BaWindowKey],
    nested_parent_dir: Option<&str>,
    nested_export_dir: Option<&str>,
) -> Result {
    let flags = opts.flags;
    if flags & BA_LIQUID_HAS_TRANSFORM != 0 {
        domain.transform = ba_fluid_gpu::DomainTransform::from_origin_quat_xyzw(
            opts.origin,
            opts.rotation_xyzw,
        )
        .map_err(|e| invalid(&e.to_string()))?;
    }
    if flags & BA_LIQUID_HAS_BOUNDARIES != 0 {
        let m = opts.boundary_closed_mask;
        domain.boundaries = ba_fluid_gpu::BoundaryMask {
            x_min_closed: m & (1 << 0) != 0,
            x_max_closed: m & (1 << 1) != 0,
            y_min_closed: m & (1 << 2) != 0,
            y_max_closed: m & (1 << 3) != 0,
            z_min_closed: m & (1 << 4) != 0,
            z_max_closed: m & (1 << 5) != 0,
        };
    }
    if flags & BA_LIQUID_SPARSE_ENABLED != 0 {
        let d = ba_fluid_gpu::SparseGridConfig::default();
        domain.liquid.sparse = ba_fluid_gpu::SparseGridConfig {
            enabled: true,
            ghost_bricks: if opts.sparse_ghost_bricks == 0 {
                d.ghost_bricks
            } else {
                opts.sparse_ghost_bricks
            },
            sleep_frames: opts.sparse_sleep_frames,
            sleep_speed_mps: if opts.sparse_sleep_speed <= 0.0 {
                d.sleep_speed_mps
            } else {
                opts.sparse_sleep_speed
            },
            host_paging: flags & BA_LIQUID_SPARSE_HOST_PAGING != 0,
            vram_target_bytes: 0,
        };
    }
    if flags & BA_LIQUID_WINDOW_ENABLED != 0 {
        if flags & BA_LIQUID_HAS_BOUNDARIES == 0 {
            domain.boundaries = ba_fluid_gpu::BoundaryMask::open_all();
        }
        let d = ba_fluid_gpu::WindowConfig::default();
        domain.window = ba_fluid_gpu::WindowConfig {
            enabled: true,
            keyframes: keys
                .iter()
                .map(|k| ba_fluid_gpu::WindowKeyframe {
                    frame: k.frame,
                    center: k.center,
                })
                .collect(),
            anchor_offset: opts.window_anchor_offset,
            sponge_cells: if opts.window_sponge_cells == 0 {
                d.sponge_cells
            } else {
                opts.window_sponge_cells
            },
            sponge_strength: if opts.window_sponge_strength == 0.0 {
                d.sponge_strength
            } else {
                opts.window_sponge_strength
            },
            outflow_only: flags & BA_LIQUID_WINDOW_OUTFLOW_ONLY != 0,
        };
    }
    let nested_requested = flags & BA_LIQUID_NESTED_ENABLED != 0
        || nested_parent_dir.is_some()
        || nested_export_dir.is_some();
    if nested_requested {
        let d = ba_fluid_gpu::NestedConfig::default();
        domain.nested = ba_fluid_gpu::NestedConfig {
            enabled: true,
            band_cells: if opts.nested_band_cells == 0 {
                d.band_cells
            } else {
                opts.nested_band_cells
            },
            relax_rate: if opts.nested_relax_rate <= 0.0 {
                d.relax_rate
            } else {
                opts.nested_relax_rate
            },
            particles_per_cell: if opts.nested_ppc == 0 {
                d.particles_per_cell
            } else {
                opts.nested_ppc
            },
            parent_dir: nested_parent_dir.map(str::to_owned),
            export_dir: nested_export_dir.map(str::to_owned),
        };
    }
    if flags & BA_LIQUID_HAS_CLOSING_ITERS != 0 {
        domain.meshing.closing_iters = Some(opts.reserved);
    }
    if flags & BA_LIQUID_CULL_INTERIOR_CAVITIES != 0 {
        domain.meshing.cull_interior_cavities = true;
    }
    Ok(())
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

pub(crate) struct CachedJetSurface {
    pub(crate) liquid: FluidMesh,
    pub(crate) spray: Option<FluidMesh>,
    pub(crate) wetting: Option<(FluidMesh, Vec<f32>)>,
}

pub const BFLUID01_MAGIC: [u8; 8] = *b"BFLUID01";
const BFLUID01_VERSION: u32 = 1;
const BFLUID01_FLAG_QUANTIZED: u32 = 1;
const BFLUID01_FLAG_ZSTD: u32 = 2;
const BFLUID01_HEADER_LEN: usize = 48;
const BFLUID01_VERT_CHUNK: usize = 16384;
const DISK_BACKED_LIQUID_RAM_WINDOW: usize = 2;

static BFLUID_TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn fluid_mesh_heap_bytes(mesh: &FluidMesh) -> usize {
    mesh.positions
        .len()
        .saturating_mul(size_of::<[f32; 3]>())
        .saturating_add(mesh.normals.len().saturating_mul(size_of::<[f32; 3]>()))
        .saturating_add(mesh.velocities.len().saturating_mul(size_of::<[f32; 3]>()))
        .saturating_add(mesh.indices.len().saturating_mul(size_of::<u32>()))
}

impl CachedJetSurface {
    fn heap_bytes(&self) -> usize {
        let mut total = fluid_mesh_heap_bytes(&self.liquid);
        if let Some(spray) = &self.spray {
            total = total.saturating_add(fluid_mesh_heap_bytes(spray));
        }
        if let Some((wet, mask)) = &self.wetting {
            total = total
                .saturating_add(fluid_mesh_heap_bytes(wet))
                .saturating_add(mask.len().saturating_mul(size_of::<f32>()));
        }
        total
    }
}

fn oct_encode_i16(n: [f32; 3]) -> [i16; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !l1.is_finite() || l1 <= 1e-20 {
        return [0, 0];
    }
    let mut x = n[0] / l1;
    let mut y = n[1] / l1;
    if n[2] < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [q(x), q(y)]
}

fn oct_decode_i16(q: [i16; 2]) -> [f32; 3] {
    let x = f32::from(q[0]) / 32767.0;
    let y = f32::from(q[1]) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    let nx = x + if x >= 0.0 { -t } else { t };
    let ny = y + if y >= 0.0 { -t } else { t };
    let len = (nx * nx + ny * ny + z * z).sqrt();
    if len > 1e-20 {
        [nx / len, ny / len, z / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn encode_vec3_quantized(out: &mut Vec<u8>, vals: &[[f32; 3]]) -> anyhow::Result<()> {
    let count = u32::try_from(vals.len()).map_err(|_| anyhow::anyhow!("BFLUID01 count overflow"))?;
    out.extend_from_slice(&count.to_le_bytes());
    for chunk in vals.chunks(BFLUID01_VERT_CHUNK) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in chunk {
            for a in 0..3 {
                anyhow::ensure!(v[a].is_finite(), "non-finite BFLUID01 vector");
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        for v in lo {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for v in hi {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let inv = [
            if hi[0] > lo[0] { 65535.0 / (hi[0] - lo[0]) } else { 0.0 },
            if hi[1] > lo[1] { 65535.0 / (hi[1] - lo[1]) } else { 0.0 },
            if hi[2] > lo[2] { 65535.0 / (hi[2] - lo[2]) } else { 0.0 },
        ];
        // Store per-axis planar u16 streams so zstd achieves higher compression.
        for a in 0..3 {
            for v in chunk {
                let q = ((v[a] - lo[a]) * inv[a]).clamp(0.0, 65535.0).round() as u16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
    }
    Ok(())
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("BFLUID01 offset overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("truncated BFLUID01 payload"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> anyhow::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> anyhow::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> anyhow::Result<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap(),
        )))
    }
}

fn decode_vec3_quantized(r: &mut ByteReader<'_>) -> anyhow::Result<Vec<[f32; 3]>> {
    let count = usize::try_from(r.u32()?)?;
    let mut out = Vec::with_capacity(count);
    let mut remaining = count;
    while remaining > 0 {
        let n = remaining.min(BFLUID01_VERT_CHUNK);
        let lo = [r.f32()?, r.f32()?, r.f32()?];
        let hi = [r.f32()?, r.f32()?, r.f32()?];
        for a in 0..3 {
            anyhow::ensure!(
                lo[a].is_finite() && hi[a].is_finite() && lo[a] <= hi[a],
                "invalid BFLUID01 chunk bounds"
            );
        }
        let span = [
            (hi[0] - lo[0]) / 65535.0,
            (hi[1] - lo[1]) / 65535.0,
            (hi[2] - lo[2]) / 65535.0,
        ];
        let base = out.len();
        out.resize(base + n, [0.0; 3]);
        for a in 0..3 {
            let bytes = r.take(n * 2)?;
            for i in 0..n {
                let q = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out[base + i][a] = lo[a] + f32::from(q) * span[a];
            }
        }
        remaining -= n;
    }
    Ok(out)
}

fn encode_fluid_mesh(out: &mut Vec<u8>, mesh: &FluidMesh) -> anyhow::Result<()> {
    let flags = u8::from(mesh.vertex_overflow) | (u8::from(mesh.triangle_overflow) << 1);
    out.push(flags);
    out.extend_from_slice(&mesh.active_cells.to_le_bytes());
    out.extend_from_slice(&mesh.extract_ms.to_bits().to_le_bytes());
    encode_vec3_quantized(out, &mesh.positions)?;
    let n_count =
        u32::try_from(mesh.normals.len()).map_err(|_| anyhow::anyhow!("normal count overflow"))?;
    out.extend_from_slice(&n_count.to_le_bytes());
    for n in &mesh.normals {
        let [qx, qy] = oct_encode_i16(*n);
        out.extend_from_slice(&qx.to_le_bytes());
        out.extend_from_slice(&qy.to_le_bytes());
    }
    encode_vec3_quantized(out, &mesh.velocities)?;
    // Exact delta + zigzag + byte-shuffled u32 triangle indices.
    let i_count =
        u32::try_from(mesh.indices.len()).map_err(|_| anyhow::anyhow!("index count overflow"))?;
    out.extend_from_slice(&i_count.to_le_bytes());
    let mut prev = 0i64;
    let mut zz = Vec::with_capacity(mesh.indices.len());
    for &idx in &mesh.indices {
        let delta = i64::from(idx) - prev;
        prev = i64::from(idx);
        let d32 = delta as i32;
        let encoded = ((d32 << 1) ^ (d32 >> 31)) as u32;
        zz.push(encoded);
    }
    for byte_lane in 0..4 {
        for &v in &zz {
            out.push((v >> (byte_lane * 8)) as u8);
        }
    }
    Ok(())
}

fn decode_fluid_mesh(r: &mut ByteReader<'_>) -> anyhow::Result<FluidMesh> {
    let flags = r.u8()?;
    let active_cells = r.u32()?;
    let extract_ms = r.f64()?;
    let positions = decode_vec3_quantized(r)?;
    let n_count = usize::try_from(r.u32()?)?;
    let n_bytes = r.take(
        n_count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("BFLUID01 normal overflow"))?,
    )?;
    let mut normals = Vec::with_capacity(n_count);
    for i in 0..n_count {
        let qx = i16::from_le_bytes([n_bytes[i * 4], n_bytes[i * 4 + 1]]);
        let qy = i16::from_le_bytes([n_bytes[i * 4 + 2], n_bytes[i * 4 + 3]]);
        normals.push(oct_decode_i16([qx, qy]));
    }
    let velocities = decode_vec3_quantized(r)?;
    let i_count = usize::try_from(r.u32()?)?;
    let i_bytes = r.take(
        i_count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("BFLUID01 index overflow"))?,
    )?;
    let mut indices = Vec::with_capacity(i_count);
    let mut prev = 0i64;
    for i in 0..i_count {
        let encoded = u32::from_le_bytes([
            i_bytes[i],
            i_bytes[i_count + i],
            i_bytes[2 * i_count + i],
            i_bytes[3 * i_count + i],
        ]);
        let d32 = ((encoded >> 1) as i32) ^ (-((encoded & 1) as i32));
        prev += i64::from(d32);
        let idx = u32::try_from(prev).map_err(|_| anyhow::anyhow!("corrupt BFLUID01 index"))?;
        anyhow::ensure!(
            (idx as usize) < positions.len(),
            "BFLUID01 index out of range"
        );
        indices.push(idx);
    }
    Ok(FluidMesh {
        positions,
        normals,
        velocities,
        indices,
        active_cells,
        vertex_overflow: flags & 1 != 0,
        triangle_overflow: flags & 2 != 0,
        extract_ms,
    })
}

pub(crate) fn encode_bfluid01(frame: u32, surface: &CachedJetSurface) -> anyhow::Result<Vec<u8>> {
    let mut raw = Vec::new();
    let presence = u8::from(surface.spray.is_some()) | (u8::from(surface.wetting.is_some()) << 1);
    raw.push(presence);
    encode_fluid_mesh(&mut raw, &surface.liquid)?;
    if let Some(spray) = &surface.spray {
        encode_fluid_mesh(&mut raw, spray)?;
    }
    if let Some((wet, mask)) = &surface.wetting {
        encode_fluid_mesh(&mut raw, wet)?;
        let m_count =
            u32::try_from(mask.len()).map_err(|_| anyhow::anyhow!("wet_mask count overflow"))?;
        raw.extend_from_slice(&m_count.to_le_bytes());
        for &w in mask {
            let q = (w.clamp(0.0, 1.0) * 65535.0).round() as u16;
            raw.extend_from_slice(&q.to_le_bytes());
        }
    }
    let compressed =
        ruzstd::encoding::compress_to_vec(raw.as_slice(), ruzstd::encoding::CompressionLevel::Fastest);
    let (use_zstd, payload): (bool, &[u8]) = if compressed.len() < raw.len() {
        (true, &compressed)
    } else {
        (false, &raw)
    };
    let flags = BFLUID01_FLAG_QUANTIZED | if use_zstd { BFLUID01_FLAG_ZSTD } else { 0 };
    let digest = blake3::hash(payload);
    let mut out = Vec::with_capacity(BFLUID01_HEADER_LEN + payload.len());
    out.extend_from_slice(&BFLUID01_MAGIC);
    out.extend_from_slice(&BFLUID01_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&frame.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest.as_bytes()[..16]);
    debug_assert_eq!(out.len(), BFLUID01_HEADER_LEN);
    out.extend_from_slice(payload);
    Ok(out)
}

pub(crate) fn decode_bfluid01(bytes: &[u8], expected_frame: u32) -> anyhow::Result<CachedJetSurface> {
    anyhow::ensure!(bytes.len() >= BFLUID01_HEADER_LEN, "truncated BFLUID01 header");
    anyhow::ensure!(&bytes[..8] == BFLUID01_MAGIC.as_slice(), "bad BFLUID01 magic");
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    anyhow::ensure!(
        version == BFLUID01_VERSION,
        "unsupported BFLUID01 version {version}"
    );
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    anyhow::ensure!(
        flags & !(BFLUID01_FLAG_QUANTIZED | BFLUID01_FLAG_ZSTD) == 0
            && flags & BFLUID01_FLAG_QUANTIZED != 0,
        "unsupported BFLUID01 flags {flags}"
    );
    let frame = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    anyhow::ensure!(
        frame == expected_frame,
        "cached BFLUID01 frame {frame} != expected {expected_frame}"
    );
    let raw_len = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().unwrap()))?;
    let expected_digest = &bytes[32..48];
    let payload = &bytes[BFLUID01_HEADER_LEN..];
    let actual_digest = blake3::hash(payload);
    anyhow::ensure!(
        &actual_digest.as_bytes()[..16] == expected_digest,
        "BFLUID01 checksum mismatch"
    );
    let raw = if flags & BFLUID01_FLAG_ZSTD != 0 {
        use std::io::Read;
        let mut dec = ruzstd::decoding::StreamingDecoder::new(payload)
            .map_err(|e| anyhow::anyhow!("invalid BFLUID01 zstd stream: {e}"))?;
        let mut buf = vec![0u8; raw_len];
        let mut filled = 0usize;
        while filled < raw_len {
            let n = dec
                .read(&mut buf[filled..])
                .map_err(|e| anyhow::anyhow!("corrupt BFLUID01 zstd stream: {e}"))?;
            anyhow::ensure!(n > 0, "truncated BFLUID01 zstd stream");
            filled += n;
        }
        buf
    } else {
        anyhow::ensure!(payload.len() == raw_len, "BFLUID01 raw length mismatch");
        payload.to_vec()
    };
    let mut r = ByteReader { data: &raw, pos: 0 };
    let presence = r.u8()?;
    let liquid = decode_fluid_mesh(&mut r)?;
    let spray = if presence & 1 != 0 {
        Some(decode_fluid_mesh(&mut r)?)
    } else {
        None
    };
    let wetting = if presence & 2 != 0 {
        let mesh = decode_fluid_mesh(&mut r)?;
        let m_count = usize::try_from(r.u32()?)?;
        let mut mask = Vec::with_capacity(m_count);
        for _ in 0..m_count {
            mask.push(f32::from(r.u16()?) / 65535.0);
        }
        Some((mesh, mask))
    } else {
        None
    };
    anyhow::ensure!(r.pos == raw.len(), "trailing bytes in BFLUID01 payload");
    Ok(CachedJetSurface {
        liquid,
        spray,
        wetting,
    })
}

fn bfluid_frame_path(cache_dir: &std::path::Path, hash: [u8; 32], frame: u32) -> PathBuf {
    cache_dir
        .join(hex::encode(&hash[..8]))
        .join(format!("fluid_{frame:06}.bfluid"))
}

fn has_bfluid_frame(cache_dir: &std::path::Path, hash: [u8; 32], frame: u32) -> bool {
    use std::io::Read;
    let path = bfluid_frame_path(cache_dir, hash, frame);
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < BFLUID01_HEADER_LEN as u64 {
        return false;
    }
    let Ok(mut f) = fs::File::open(&path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && magic == BFLUID01_MAGIC
}

fn write_bfluid_frame(
    cache_dir: &std::path::Path,
    hash: [u8; 32],
    frame: u32,
    surface: &CachedJetSurface,
) -> anyhow::Result<PathBuf> {
    use std::io::Write;
    let path = bfluid_frame_path(cache_dir, hash, frame);
    if has_bfluid_frame(cache_dir, hash, frame) {
        return Ok(path);
    }
    let dir = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("invalid BFLUID01 cache path"))?;
    fs::create_dir_all(dir)?;
    let bytes = encode_bfluid01(frame, surface)?;
    let (mut file, tmp) = loop {
        let serial = BFLUID_TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!(
            ".fluid_{frame:06}_{}_{serial}.tmp",
            std::process::id()
        ));
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => break (f, tmp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    if let Err(e) = file.write_all(&bytes) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(path)
}

fn read_bfluid_frame(
    cache_dir: &std::path::Path,
    hash: [u8; 32],
    frame: u32,
) -> anyhow::Result<Option<Arc<CachedJetSurface>>> {
    let path = bfluid_frame_path(cache_dir, hash, frame);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err(anyhow::anyhow!("not a regular .bfluid file: {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let bytes = fs::read(&path)?;
    Ok(Some(Arc::new(decode_bfluid01(&bytes, frame)?)))
}

struct LocalLiquidCache {
    entries: BTreeMap<u32, (Arc<CachedJetSurface>, usize, u64)>,
    lru: BTreeMap<u64, u32>,
    next_tick: u64,
    total_bytes: usize,
    budget_bytes: usize,
    max_frames: Option<usize>,
}

impl LocalLiquidCache {
    fn new(disk_backed: bool) -> Self {
        Self::with_limits(
            crate::snow::sim_ram_budget_bytes(),
            disk_backed.then_some(DISK_BACKED_LIQUID_RAM_WINDOW),
        )
    }

    fn with_limits(budget_bytes: usize, max_frames: Option<usize>) -> Self {
        Self {
            entries: BTreeMap::new(),
            lru: BTreeMap::new(),
            next_tick: 1,
            total_bytes: 0,
            budget_bytes,
            max_frames,
        }
    }

    fn set_disk_backed(&mut self, disk_backed: bool) {
        self.max_frames = disk_backed.then_some(DISK_BACKED_LIQUID_RAM_WINDOW);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_bytes = 0;
    }

    fn contains_key(&self, frame: &u32) -> bool {
        self.entries.contains_key(frame)
    }

    fn get(&mut self, frame: &u32) -> Option<Arc<CachedJetSurface>> {
        let tick = self.next_tick;
        let entry = self.entries.get_mut(frame)?;
        self.lru.remove(&entry.2);
        entry.2 = tick;
        self.lru.insert(tick, *frame);
        self.next_tick = self.next_tick.wrapping_add(1);
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, frame: u32, surface: Arc<CachedJetSurface>) {
        let bytes = surface.heap_bytes();
        if let Some((_, old_bytes, old_tick)) = self.entries.remove(&frame) {
            self.lru.remove(&old_tick);
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
        let tick = self.next_tick;
        self.next_tick = self.next_tick.wrapping_add(1);
        self.entries.insert(frame, (surface, bytes, tick));
        self.lru.insert(tick, frame);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        while self.entries.len() > 1 {
            let over_frames = self.max_frames.is_some_and(|m| self.entries.len() > m.max(1));
            let over_bytes = self.total_bytes > self.budget_bytes;
            if !over_frames && !over_bytes {
                break;
            }
            let Some((&oldest_tick, &oldest_frame)) = self.lru.iter().next() else {
                break;
            };
            if oldest_frame == frame {
                break;
            }
            self.lru.remove(&oldest_tick);
            if let Some((_, removed_bytes, _)) = self.entries.remove(&oldest_frame) {
                self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
            }
        }
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

type LiquidCacheEntry = (Arc<CachedJetSurface>, usize, u64);

struct SharedLiquidCache {
    by_config: HashMap<[u8; 32], BTreeMap<u32, LiquidCacheEntry>>,
    lru: BTreeMap<u64, ([u8; 32], u32)>,
    next_tick: u64,
    total_bytes: usize,
    budget_bytes: usize,
}

impl Default for SharedLiquidCache {
    fn default() -> Self {
        Self::with_budget(crate::snow::sim_ram_budget_bytes())
    }
}

impl SharedLiquidCache {
    fn with_budget(budget_bytes: usize) -> Self {
        Self {
            by_config: HashMap::new(),
            lru: BTreeMap::new(),
            next_tick: 1,
            total_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&mut self, config_hash: [u8; 32], frame: u32) -> Option<Arc<CachedJetSurface>> {
        let tick = self.next_tick;
        let entry = self.by_config.get_mut(&config_hash)?.get_mut(&frame)?;
        self.lru.remove(&entry.2);
        entry.2 = tick;
        self.lru.insert(tick, (config_hash, frame));
        self.next_tick = self.next_tick.wrapping_add(1);
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, config_hash: [u8; 32], frame: u32, surface: Arc<CachedJetSurface>) {
        let bytes = surface.heap_bytes();
        if let Some(frames) = self.by_config.get_mut(&config_hash)
            && let Some((_, old_bytes, old_tick)) = frames.remove(&frame)
        {
            self.lru.remove(&old_tick);
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
        let tick = self.next_tick;
        self.next_tick = self.next_tick.wrapping_add(1);
        self.by_config
            .entry(config_hash)
            .or_default()
            .insert(frame, (surface, bytes, tick));
        self.lru.insert(tick, (config_hash, frame));
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        while self.lru.len() > 1 && self.total_bytes > self.budget_bytes {
            let Some((&oldest_tick, &(old_hash, old_frame))) = self.lru.iter().next() else {
                break;
            };
            if old_hash == config_hash && old_frame == frame {
                break;
            }
            self.lru.remove(&oldest_tick);
            let mut empty = false;
            if let Some(frames) = self.by_config.get_mut(&old_hash) {
                if let Some((_, removed_bytes, _)) = frames.remove(&old_frame) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
                }
                empty = frames.is_empty();
            }
            if empty {
                self.by_config.remove(&old_hash);
            }
        }
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.lru.len()
    }
}

fn cache_jet_surface(
    local_cache: &mut LocalLiquidCache,
    cache_dir: Option<&std::path::Path>,
    hash: [u8; 32],
    frame: u32,
    surface: Arc<CachedJetSurface>,
) -> anyhow::Result<()> {
    if let Some(dir) = cache_dir {
        write_bfluid_frame(dir, hash, frame, &surface)?;
    }
    shared_liquid_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(hash, frame, Arc::clone(&surface));
    local_cache.insert(frame, surface);
    Ok(())
}

fn lookup_jet_surface(
    local_cache: &mut LocalLiquidCache,
    cache_dir: Option<&std::path::Path>,
    hash: [u8; 32],
    frame: u32,
) -> anyhow::Result<Option<Arc<CachedJetSurface>>> {
    if let Some(hit) = local_cache.get(&frame) {
        return Ok(Some(hit));
    }
    if let Some(hit) = shared_liquid_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(hash, frame)
    {
        local_cache.insert(frame, Arc::clone(&hit));
        return Ok(Some(hit));
    }
    if let Some(dir) = cache_dir
        && let Some(hit) = read_bfluid_frame(dir, hash, frame)?
    {
        shared_liquid_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(hash, frame, Arc::clone(&hit));
        local_cache.insert(frame, Arc::clone(&hit));
        return Ok(Some(hit));
    }
    Ok(None)
}

/// Test-only probes driving the real `BFLUID01` codec and bounded liquid RAM LRU caches.
#[cfg(feature = "test-hooks")]
pub mod test_hooks {
    use super::*;
    use std::path::Path;

    #[derive(Clone)]
    pub struct BfluidSurface(pub(super) Arc<CachedJetSurface>);

    impl BfluidSurface {
        pub fn new(
            liquid: FluidMesh,
            spray: Option<FluidMesh>,
            wetting: Option<(FluidMesh, Vec<f32>)>,
        ) -> Self {
            Self(Arc::new(CachedJetSurface {
                liquid,
                spray,
                wetting,
            }))
        }

        pub fn liquid(&self) -> &FluidMesh {
            &self.0.liquid
        }

        pub fn spray(&self) -> Option<&FluidMesh> {
            self.0.spray.as_ref()
        }

        pub fn wetting(&self) -> Option<&(FluidMesh, Vec<f32>)> {
            self.0.wetting.as_ref()
        }

        pub fn heap_bytes(&self) -> usize {
            self.0.heap_bytes()
        }
    }

    pub fn encode_bfluid01(frame: u32, surface: &BfluidSurface) -> anyhow::Result<Vec<u8>> {
        super::encode_bfluid01(frame, &surface.0)
    }

    pub fn decode_bfluid01(bytes: &[u8], expected_frame: u32) -> anyhow::Result<BfluidSurface> {
        super::decode_bfluid01(bytes, expected_frame).map(|s| BfluidSurface(Arc::new(s)))
    }

    pub fn write_bfluid_frame(
        cache_dir: &Path,
        hash: [u8; 32],
        frame: u32,
        surface: &BfluidSurface,
    ) -> anyhow::Result<PathBuf> {
        super::write_bfluid_frame(cache_dir, hash, frame, &surface.0)
    }

    pub fn read_bfluid_frame(
        cache_dir: &Path,
        hash: [u8; 32],
        frame: u32,
    ) -> anyhow::Result<Option<BfluidSurface>> {
        super::read_bfluid_frame(cache_dir, hash, frame).map(|opt| opt.map(BfluidSurface))
    }

    pub struct LocalLiquidCacheProbe(LocalLiquidCache);

    impl LocalLiquidCacheProbe {
        pub fn with_limits(budget_bytes: usize, max_frames: Option<usize>) -> Self {
            Self(LocalLiquidCache::with_limits(budget_bytes, max_frames))
        }

        pub fn insert(&mut self, frame: u32, surface: &BfluidSurface) {
            self.0.insert(frame, Arc::clone(&surface.0));
        }

        pub fn get(&mut self, frame: u32) -> Option<BfluidSurface> {
            self.0.get(&frame).map(BfluidSurface)
        }

        pub fn contains(&self, frame: u32) -> bool {
            self.0.contains_key(&frame)
        }

        pub fn len(&self) -> usize {
            self.0.entries.len()
        }

        pub fn is_empty(&self) -> bool {
            self.0.entries.is_empty()
        }

        pub fn total_bytes(&self) -> usize {
            self.0.total_bytes
        }

        pub fn cache_surface(
            &mut self,
            cache_dir: Option<&Path>,
            hash: [u8; 32],
            frame: u32,
            surface: &BfluidSurface,
        ) -> anyhow::Result<()> {
            cache_jet_surface(&mut self.0, cache_dir, hash, frame, Arc::clone(&surface.0))
        }

        pub fn lookup_surface(
            &mut self,
            cache_dir: Option<&Path>,
            hash: [u8; 32],
            frame: u32,
        ) -> anyhow::Result<Option<BfluidSurface>> {
            lookup_jet_surface(&mut self.0, cache_dir, hash, frame)
                .map(|opt| opt.map(BfluidSurface))
        }
    }

    pub struct SharedLiquidCacheProbe(SharedLiquidCache);

    impl SharedLiquidCacheProbe {
        pub fn with_budget(budget_bytes: usize) -> Self {
            Self(SharedLiquidCache::with_budget(budget_bytes))
        }

        pub fn insert(&mut self, config_hash: [u8; 32], frame: u32, surface: &BfluidSurface) {
            self.0.insert(config_hash, frame, Arc::clone(&surface.0));
        }

        pub fn get(&mut self, config_hash: [u8; 32], frame: u32) -> Option<BfluidSurface> {
            self.0.get(config_hash, frame).map(BfluidSurface)
        }

        pub fn len(&self) -> usize {
            self.0.lru.len()
        }

        pub fn is_empty(&self) -> bool {
            self.0.lru.is_empty()
        }

        pub fn total_bytes(&self) -> usize {
            self.0.total_bytes
        }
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
        cache_dir: Option<PathBuf>,
        auto_cache: bool,
        local_cache: Box<LocalLiquidCache>,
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

    pub(crate) fn bfluid01_cache_info(&self) -> Option<(PathBuf, f32)> {
        match &self.input {
            Input::Jet {
                sim,
                sim_config_hash,
                coupled_hash,
                cache_dir: Some(dir),
                ..
            } => {
                let hash = coupled_hash.unwrap_or(*sim_config_hash);
                let fps = sim.domain().map_or(24.0, |d| d.fps);
                Some((dir.join(hex::encode(&hash[..8])), fps))
            }
            _ => None,
        }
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
                let (min, max) = d.world_aabb();
                Some(LiquidCouplingInfo {
                    min,
                    max,
                    config_hash: *sim_config_hash,
                    auto_stain_color: *auto_stain_color,
                    auto_temp_c: *auto_temp_c,
                })
            }
            _ => None,
        }
    }

    /// Whether this source steps a GPU solver, whose frames `BFLUID01` holds.
    /// Rain and replayed takes do not.
    pub(crate) fn is_gpu_liquid(&self) -> bool {
        matches!(self.input, Input::Jet { .. })
    }

    pub(crate) fn is_auto_cache(&self) -> bool {
        matches!(
            self.input,
            Input::Jet {
                auto_cache: true,
                ..
            }
        )
    }

    /// Spill solved frames under `dir` from now on, starting with those in memory.
    pub(crate) fn set_cache_dir_if_unset(
        &mut self,
        dir: PathBuf,
        auto: bool,
    ) -> anyhow::Result<()> {
        if let Input::Jet {
            cache_dir,
            auto_cache,
            local_cache,
            ..
        } = &mut self.input
            && cache_dir.is_none()
        {
            *cache_dir = Some(dir);
            *auto_cache = auto;
            local_cache.set_disk_backed(true);
            self.flush_cached_frames()?;
        }
        Ok(())
    }

    /// Follow an automatic cache that was copied to `dir`.
    pub(crate) fn move_auto_cache(&mut self, dir: PathBuf) {
        if let Input::Jet { cache_dir, .. } = &mut self.input {
            *cache_dir = Some(dir);
        }
    }

    /// Write every frame held in memory that is not on disk yet.
    pub(crate) fn flush_cached_frames(&self) -> anyhow::Result<()> {
        if let Input::Jet {
            sim_config_hash,
            coupled_hash,
            cache_dir: Some(dir),
            local_cache,
            ..
        } = &self.input
        {
            let hash = coupled_hash.unwrap_or(*sim_config_hash);
            for (&frame, (surface, ..)) in &local_cache.entries {
                write_bfluid_frame(dir, hash, frame, surface)?;
            }
        }
        Ok(())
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
            cache_dir,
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
        if let Some(dir) = cache_dir.as_deref()
            && has_bfluid_frame(dir, hash, frame)
        {
            *coupled_hash = Some(hash);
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
            cache_dir,
            local_cache,
            ..
        } = &mut self.input
        else {
            return Err(anyhow::anyhow!("not a live GPU liquid source"));
        };
        let built = extract_jet_surface(sim, *ballistic_only)?;
        cache_jet_surface(local_cache, cache_dir.as_deref(), hash, frame, built)
    }

    /// The solved surfaces of `frame`, stepping the solver only as far as no
    /// cache already reaches.
    fn jet_surface(&mut self, frame: u32) -> anyhow::Result<Arc<CachedJetSurface>> {
        let Input::Jet {
            sim,
            sim_config_hash,
            coupled_hash,
            has_prefill,
            ballistic_only,
            sim_steps,
            cache_dir,
            local_cache,
            ..
        } = &mut self.input
        else {
            return Err(anyhow::anyhow!("not a live GPU liquid source"));
        };
        let cache_hash = coupled_hash.unwrap_or(*sim_config_hash);
        let disk_dir = cache_dir.as_deref();
        if let Some(hit) = lookup_jet_surface(local_cache, disk_dir, cache_hash, frame)? {
            return Ok(hit);
        }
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
            cache_jet_surface(local_cache, disk_dir, cache_hash, 0, Arc::clone(&built))?;
            Ok(built)
        } else {
            if target < sim.current_frame() {
                sim.reset()?;
            }
            if !*has_prefill && sim.current_frame() == 0 && !local_cache.contains_key(&0) {
                let built = extract_jet_surface(sim, *ballistic_only)?;
                cache_jet_surface(local_cache, disk_dir, cache_hash, 0, built)?;
            }
            while sim.current_frame() < target {
                sim.step_frame()?;
                *sim_steps += 1;
                let cur = sim.current_frame();
                let solved_frame = if *has_prefill { cur - 1 } else { cur };
                if !local_cache.contains_key(&solved_frame) {
                    if let Some(_hit) =
                        lookup_jet_surface(local_cache, disk_dir, cache_hash, solved_frame)?
                    {
                        // Keep host-side mesh-skin wetting film advancing frame-by-frame
                        // even when reusing a previously cached frame mesh.
                        let _ = sim.wetting_state();
                    } else {
                        let built = extract_jet_surface(sim, *ballistic_only)?;
                        cache_jet_surface(local_cache, disk_dir, cache_hash, solved_frame, built)?;
                    }
                }
            }
            local_cache
                .get(&frame)
                .ok_or_else(|| anyhow::anyhow!("missing cached fluid frame {frame}"))
        }
    }

    /// Solve `frame` if needed and leave its `BFLUID01` file on disk.
    pub(crate) fn ensure_frame_cached(&mut self, frame: u32) -> anyhow::Result<()> {
        let Input::Jet {
            sim_config_hash,
            coupled_hash,
            cache_dir: Some(dir),
            ..
        } = &self.input
        else {
            return Ok(());
        };
        let (dir, hash) = (dir.clone(), coupled_hash.unwrap_or(*sim_config_hash));
        if !has_bfluid_frame(&dir, hash, frame) {
            let surface = self.jet_surface(frame)?;
            write_bfluid_frame(&dir, hash, frame, &surface)?;
        }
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
        let split_ballistic = sample.split_ballistic;
        let mut pending_clouds: Vec<film::BallisticCloud> = Vec::new();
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
            Input::Jet { .. } => {
                let surface = self.jet_surface(frame)?;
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
                        let material = if layer == Layer::Spray {
                            layers.spray
                        } else {
                            layers.body
                        };
                        if split_ballistic && layer == Layer::Liquid {
                            let parts = seq.load_liquid_parts(path, frame)?;
                            add(layer.name(), parts.surface.mesh, material, None, None)?;
                            if !parts.spheres.is_empty() {
                                pending_clouds.push(film::BallisticCloud {
                                    name: format!("Fluid.{index}.liquid.drops"),
                                    material: layers.body,
                                    spheres: parts.spheres,
                                    scalars: parts.sphere_scalars,
                                    mixed: seq.mixed,
                                    foam: seq.foam.is_some(),
                                });
                            }
                        } else {
                            add(
                                layer.name(),
                                seq.load(path, layer, frame)?.mesh,
                                material,
                                None,
                                None,
                            )?;
                        }
                    }
                }
            }
        }
        sample.ballistic_clouds.extend(pending_clouds);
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
    unsafe {
        ba_scene_liquid_ex(
            scene,
            preset,
            material,
            domain_cfg,
            look,
            emitters,
            emitter_count,
            obstacles,
            obstacle_count,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    }
}

/// Extended native liquid scene source with optional domain transform,
/// boundaries, sparse bricks, moving window and nested band options.
///
/// # Safety
/// All non-null pointers must be readable for the duration of the call and
/// slices must contain their declared element counts.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_liquid_ex(
    scene: u64,
    preset: *const c_char,
    material: u32,
    domain_cfg: *const BaLiquidDomain,
    look: *const BaLiquidLook,
    emitters: *const BaEmitter,
    emitter_count: usize,
    obstacles: *const BaObstacle,
    obstacle_count: usize,
    options: *const BaLiquidOptions,
    window_keys: *const BaWindowKey,
    window_key_count: usize,
    nested_parent_dir: *const c_char,
    nested_export_dir: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        scene_liquid_impl(
            scene,
            preset,
            material,
            domain_cfg,
            look,
            emitters,
            emitter_count,
            obstacles,
            obstacle_count,
            options,
            window_keys,
            window_key_count,
            nested_parent_dir,
            nested_export_dir,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn scene_liquid_impl(
    scene: u64,
    preset: *const c_char,
    material: u32,
    domain_cfg: *const BaLiquidDomain,
    look: *const BaLiquidLook,
    emitters: *const BaEmitter,
    emitter_count: usize,
    obstacles: *const BaObstacle,
    obstacle_count: usize,
    options: *const BaLiquidOptions,
    window_keys: *const BaWindowKey,
    window_key_count: usize,
    nested_parent_dir: *const c_char,
    nested_export_dir: *const c_char,
) -> Result {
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
        let raw_options = if options.is_null() {
            BaLiquidOptions::default()
        } else {
            unsafe { pointer(options.cast_mut())?.read() }
        };
        let keys = unsafe { slice(window_keys, window_key_count)? };
        let nested_parent = if nested_parent_dir.is_null() {
            None
        } else {
            Some(unsafe { path_text(nested_parent_dir)? })
        };
        let nested_export = if nested_export_dir.is_null() {
            None
        } else {
            Some(unsafe { path_text(nested_export_dir)? })
        };
        let resolved_options = resolve_liquid_options(
            raw_options,
            !keys.is_empty(),
            nested_parent.is_some(),
            nested_export.is_some(),
        )?;
        if emitter_count == 0 && nested_parent.is_none() {
            return Err(invalid("fluid requires at least one emitter"));
        }
        if emitter_count > isize::MAX as usize / size_of::<BaEmitter>() {
            return Err(invalid("fluid requires at least one emitter"));
        }
        if obstacle_count > isize::MAX as usize / size_of::<BaObstacle>() {
            return Err(invalid("collider count"));
        }
        let emitters = unsafe { slice(emitters, emitter_count)? };
        let obstacles = unsafe { slice(obstacles, obstacle_count)? };
        let mut refs = Vec::new();
        for em in emitters {
            if matches!(em.kind, BA_EMITTER_MESH_VOLUME | BA_EMITTER_MESH_SURFACE) {
                if em.scene != scene {
                    return Err(bad_handle());
                }
                refs.push(em.id);
            }
        }
        let mut deform_mesh_ids = Vec::new();
        let mut deform_actor_ids = Vec::new();
        let mut explicit_last_frame = 0u32;
        for collider in obstacles {
            let kind = collider.sticky & BA_OBSTACLE_KIND_MASK;
            if !matches!(
                kind,
                BA_OBSTACLE_STATIC | BA_OBSTACLE_DEFORMING_MESH | BA_OBSTACLE_ACTOR
            ) {
                return Err(invalid("unknown fluid collider kind"));
            }
            if collider.scene != 0 {
                if collider.scene != scene {
                    return Err(bad_handle());
                }
                match kind {
                    BA_OBSTACLE_STATIC => refs.push(collider.id),
                    BA_OBSTACLE_DEFORMING_MESH => {
                        deform_mesh_ids.push(collider.id);
                        if collider.center[0].is_finite() && collider.center[0] > 0.0 {
                            explicit_last_frame =
                                explicit_last_frame.max(collider.center[0].round() as u32);
                        }
                    }
                    BA_OBSTACLE_ACTOR => {
                        deform_actor_ids.push(collider.id);
                        if collider.center[0].is_finite() && collider.center[0] > 0.0 {
                            explicit_last_frame =
                                explicit_last_frame.max(collider.center[0].round() as u32);
                        }
                    }
                    _ => unreachable!(),
                }
            } else if kind != BA_OBSTACLE_STATIC {
                return Err(invalid("deforming/actor fluid collider requires a scene handle"));
            }
        }
        let max_emitter_end = emitters
            .iter()
            .filter(|e| e.end_frame != u32::MAX)
            .map(|e| e.end_frame)
            .max()
            .unwrap_or(0);
        let (sampled_deform_meshes, sampled_deform_actors) =
            if (!deform_mesh_ids.is_empty() || !deform_actor_ids.is_empty())
                && engine::is_engine_scene(scene)
            {
                engine::with_engine(scene, |ctx| {
                    let last_frame = if explicit_last_frame > 0 {
                        explicit_last_frame
                    } else {
                        let sc = ctx.engine.active_scene().map_err(engine::shim_err)?;
                        let efra = ctx
                            .engine
                            .value(sc)
                            .map_err(engine::shim_err)?
                            .int("r.efra")
                            .max(0);
                        let efra_u32 = u32::try_from(efra).unwrap_or(i32::MAX as u32);
                        efra_u32.max(max_emitter_end)
                    };
                    crate::actor::sample_engine_deforming_batch(
                        ctx,
                        &deform_mesh_ids,
                        &deform_actor_ids,
                        last_frame,
                    )
                })?
            } else {
                if !deform_actor_ids.is_empty() {
                    return Err(invalid(
                        "actor fluid colliders require an engine-backed scene",
                    ));
                }
                (HashMap::new(), HashMap::new())
            };
        let doc_deform_last = if explicit_last_frame > 0 {
            explicit_last_frame
        } else {
            max_emitter_end.max(24)
        };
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

        apply_liquid_options(
            &mut domain,
            &resolved_options.raw,
            keys,
            nested_parent.as_deref(),
            nested_export.as_deref(),
        )?;

        let mut config_hasher = blake3::Hasher::new();
        config_hasher.update(b"ba_scene_liquid_v2");
        config_hasher.update(&[u8::from(ballistic_only)]);
        config_hasher.update(
            &serde_json::to_vec(&domain).map_err(|e| invalid(&e.to_string()))?,
        );
        if resolved_options.non_default {
            config_hasher.update(b"ba_liquid_options_v1");
            resolved_options.raw.hash_into(&mut config_hasher);
            config_hasher.update(
                &u64::try_from(keys.len())
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
            for k in keys {
                config_hasher.update(&k.frame.to_le_bytes());
                for v in k.center {
                    config_hasher.update(&v.to_bits().to_le_bytes());
                }
            }
            for dir in [nested_parent.as_deref(), nested_export.as_deref()] {
                match dir {
                    Some(s) => {
                        config_hasher.update(&[1]);
                        config_hasher.update(
                            &u64::try_from(s.len())
                                .unwrap_or(u64::MAX)
                                .to_le_bytes(),
                        );
                        config_hasher.update(s.as_bytes());
                    }
                    None => {
                        config_hasher.update(&[0]);
                    }
                }
            }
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
            let kind = c.sticky & BA_OBSTACLE_KIND_MASK;
            let shape = if c.scene == 0 {
                ColliderShape::Box {
                    center: c.center,
                    half_extents: c.half_extents,
                }
            } else {
                if c.scene != scene {
                    return Err(bad_handle());
                }
                match kind {
                    BA_OBSTACLE_DEFORMING_MESH => {
                        let mesh = if let Some(entry) = sampled_deform_meshes.get(&c.id) {
                            entry.mesh.clone()
                        } else {
                            crate::actor::sample_doc_deforming_mesh(d, c.id, doc_deform_last)?
                        };
                        ColliderShape::DeformingMesh(mesh)
                    }
                    BA_OBSTACLE_ACTOR => {
                        let entry = sampled_deform_actors
                            .get(&c.id)
                            .ok_or_else(|| invalid("missing deforming fluid actor"))?;
                        ColliderShape::DeformingMesh(entry.mesh.clone())
                    }
                    _ => {
                        let (g, _) = model::world(d, map.get(&c.id).copied().unwrap_or(c.id))?;
                        ColliderShape::TriangleMesh(TriangleMeshData {
                            vertices: g.positions,
                            triangles: g.indices,
                        })
                    }
                }
            };
            let adhesion_override = (c.adhesion >= 0.0).then_some(c.adhesion);
            let friction_override = (c.friction >= 0.0).then_some(c.friction);
            let is_sticky =
                (c.sticky & BA_OBSTACLE_STICKY) != 0 || adhesion_override.is_some_and(|a| a > 0.0);
            let collider = Collider {
                id: format!("Collider.{i}"),
                shape,
                sticky: is_sticky,
                enabled: true,
                linear_velocity: [0.; 3],
                angular_velocity: [0.; 3],
                keyframes: vec![],
                pivot: None,
                friction_override,
                adhesion_override,
            };
            if let ColliderShape::DeformingMesh(mesh) = &collider.shape {
                config_hasher.update(b"deform-collider-v1");
                config_hasher.update(collider.id.as_bytes());
                config_hasher.update(&[u8::from(collider.sticky), u8::from(collider.enabled)]);
                config_hasher.update(&adhesion_override.unwrap_or(-1.0).to_le_bytes());
                config_hasher.update(&friction_override.unwrap_or(-1.0).to_le_bytes());
                mesh.hash_into(&mut config_hasher);
            } else {
                config_hasher.update(
                    &serde_json::to_vec(&collider).map_err(|e| invalid(&e.to_string()))?,
                );
            }
            sim.add_obstacle(collider)
                .map_err(|e| invalid(&e.to_string()))?;
        }

        // Emitters overlapping colliders (e.g. a wound on a body or a nozzle touching
        // a pipe) are projected cleanly outside the solid SDF with >= 0.5 * dx bias in
        // FluidSession::step_frame, and one-shot Prefill.* volumes clip against solids.
        // Invalid emitter/collider/domain inputs are already rejected above.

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
                cache_dir: std::env::var_os("BAKU_LIQUID_CACHE_DIR")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from),
                auto_cache: false,
                local_cache: Box::new(LocalLiquidCache::new(
                    std::env::var_os("BAKU_LIQUID_CACHE_DIR").is_some_and(|v| !v.is_empty()),
                )),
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

        // Verify frame 0 has real prefilled liquid mesh + consolidated single-BSDF blood shader (#753)
        let (f0_liquid_verts, f0_liquid_tris) = with(&SCENES, scene, |d| {
            let body_graph = d
                .textures
                .graphs
                .values()
                .find(|g| {
                    g.nodes.values().any(|n| n.ty == "add_closure")
                        && g.nodes.values().any(|n| n.ty == "rgb_ramp")
                })
                .expect("expected consolidated single-BSDF blood shader graph");
            assert!(!body_graph.nodes.values().any(|n| n.ty == "mix_closure"));
            assert!(body_graph.nodes.values().any(|n| n.ty == "bump"));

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

    fn synthetic_jet_surface(frame: u32, verts: usize) -> Arc<CachedJetSurface> {
        let mut positions = Vec::with_capacity(verts);
        let mut normals = Vec::with_capacity(verts);
        let mut velocities = Vec::with_capacity(verts);
        for i in 0..verts {
            let x = (i % 128) as f32 * 0.02;
            let y = (i / 128) as f32 * 0.02;
            let z = 0.5 + 0.05 * (x * 2.0 + frame as f32 * 0.1).sin();
            positions.push([x, y, z]);
            normals.push([0.0, 0.0, 1.0]);
            velocities.push([1.0, 0.0, -0.2 * frame as f32]);
        }
        let mut indices = Vec::with_capacity((verts / 3) * 3);
        for t in 0..(verts / 3) as u32 {
            indices.extend_from_slice(&[t * 3, t * 3 + 1, t * 3 + 2]);
        }
        let liquid = FluidMesh {
            positions,
            normals,
            velocities,
            indices,
            active_cells: (verts / 4) as u32,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: 1.25,
        };
        let spray = FluidMesh {
            positions: vec![[0.0, 0.0, 1.0], [0.01, 0.0, 1.0], [0.0, 0.01, 1.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.5, 0.0, -2.0]; 3],
            indices: vec![0, 1, 2],
            active_cells: 1,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: 0.1,
        };
        let wet_mesh = FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: Vec::new(),
            indices: vec![0, 1, 2],
            active_cells: 1,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: 0.05,
        };
        Arc::new(CachedJetSurface {
            liquid,
            spray: Some(spray),
            wetting: Some((wet_mesh, vec![0.0, 0.5, 1.0])),
        })
    }

    #[test]
    fn liquid_lru_stays_bounded_and_bfluid01_roundtrips_with_compression() {
        let s0 = synthetic_jet_surface(0, 6_000);
        let one_bytes = s0.heap_bytes();
        assert!(one_bytes > 200_000);

        // 1. Both LocalLiquidCache and SharedLiquidCache stay strictly O(1) across 60 frames.
        let budget = one_bytes * 2;
        let mut local = LocalLiquidCache::with_limits(budget, None);
        let mut shared = SharedLiquidCache::with_budget(budget);
        let hash = [0x42u8; 32];
        for f in 0..60u32 {
            let surf = synthetic_jet_surface(f, 6_000);
            shared.insert(hash, f, Arc::clone(&surf));
            local.insert(f, surf);
            assert!(local.total_bytes() <= budget);
            assert!(shared.total_bytes() <= budget);
            assert!(local.len() <= 2);
            assert!(shared.len() <= 2);
        }
        assert!(!local.contains_key(&0));
        assert!(shared.get(hash, 0).is_none());
        assert!(local.contains_key(&59));
        assert!(shared.get(hash, 59).is_some());

        // Single oversized frame is still retained as the active frame.
        let mut tiny = SharedLiquidCache::with_budget(1);
        tiny.insert(hash, 0, Arc::clone(&s0));
        tiny.insert(hash, 1, synthetic_jet_surface(1, 6_000));
        assert_eq!(tiny.len(), 1);
        assert!(tiny.get(hash, 1).is_some());

        // 2. BFLUID01 disk spill round-trip, compression ratio, and backward seek.
        let dir = tempfile::tempdir().unwrap();
        let mut disk_local = LocalLiquidCache::with_limits(budget, Some(DISK_BACKED_LIQUID_RAM_WINDOW));
        let mut total_disk = 0u64;
        for f in 0..10u32 {
            let surf = synthetic_jet_surface(f, 6_000);
            let path = write_bfluid_frame(dir.path(), hash, f, &surf).unwrap();
            let raw_file = fs::read(&path).unwrap();
            assert_eq!(&raw_file[..8], &BFLUID01_MAGIC);
            total_disk += raw_file.len() as u64;
            disk_local.insert(f, surf);
            assert!(disk_local.len() <= DISK_BACKED_LIQUID_RAM_WINDOW);
        }
        let total_raw = (one_bytes as u64) * 10;
        let ratio = total_raw as f64 / total_disk as f64;
        println!("BFLUID01 10 frames: disk={total_disk} B, raw={total_raw} B ({ratio:.1}x)");
        assert!(
            ratio >= 3.0,
            "expected >=3x BFLUID01 compression vs raw arrays, got {ratio:.2}x"
        );

        assert!(!disk_local.contains_key(&0));
        assert!(has_bfluid_frame(dir.path(), hash, 0));
        let reloaded = read_bfluid_frame(dir.path(), hash, 0).unwrap().expect("frame 0 on disk");
        assert_eq!(reloaded.liquid.positions.len(), s0.liquid.positions.len());
        assert_eq!(reloaded.liquid.indices, s0.liquid.indices);
        assert_eq!(reloaded.liquid.active_cells, s0.liquid.active_cells);
        for (a, b) in reloaded.liquid.positions.iter().zip(&s0.liquid.positions) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-3, "pos mismatch {a:?} vs {b:?}");
            }
        }
        for (a, b) in reloaded.liquid.normals.iter().zip(&s0.liquid.normals) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-3, "normal mismatch {a:?} vs {b:?}");
            }
        }
        let (rw, rm) = reloaded.wetting.as_ref().expect("wetting");
        assert_eq!(rw.indices, vec![0, 1, 2]);
        assert!((rm[0] - 0.0).abs() < 1e-4);
        assert!((rm[1] - 0.5).abs() < 1e-4);
        assert!((rm[2] - 1.0).abs() < 1e-4);
        assert!(reloaded.spray.is_some());
    }

    #[test]
    fn closing_iters_flag_sets_meshing_and_changes_config_hash() {
        let base = BaLiquidOptions {
            flags: BA_LIQUID_HAS_CLOSING_ITERS,
            reserved: 0,
            ..Default::default()
        };
        assert!(base.validate().is_ok());
        let mut domain = DomainConfig::default();
        apply_liquid_options(&mut domain, &base, &[], None, None).unwrap();
        assert_eq!(domain.meshing.closing_iters, Some(0));

        let two = BaLiquidOptions {
            reserved: 2,
            ..base
        };
        assert!(two.validate().is_ok());
        apply_liquid_options(&mut domain, &two, &[], None, None).unwrap();
        assert_eq!(domain.meshing.closing_iters, Some(2));

        let digest = |options: &BaLiquidOptions| {
            let mut hasher = blake3::Hasher::new();
            options.hash_into(&mut hasher);
            *hasher.finalize().as_bytes()
        };
        assert_ne!(digest(&base), digest(&two));

        let culled = BaLiquidOptions {
            flags: BA_LIQUID_CULL_INTERIOR_CAVITIES,
            ..Default::default()
        };
        assert!(culled.validate().is_ok());
        let mut culled_domain = DomainConfig::default();
        assert!(!culled_domain.meshing.cull_interior_cavities);
        apply_liquid_options(&mut culled_domain, &culled, &[], None, None).unwrap();
        assert!(culled_domain.meshing.cull_interior_cavities);
        assert_ne!(digest(&BaLiquidOptions::default()), digest(&culled));

        let unknown = BaLiquidOptions {
            flags: 1 << 9,
            ..Default::default()
        };
        assert!(unknown.validate().is_err());
    }
}
