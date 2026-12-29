//! Native GPU snow sources. Frames are cached as `.bsnow` files keyed by the
//! full configuration so a shot simulates once and renders many times.
use super::*;
use ba_fluid_gpu::{
    collider::{ColliderKeyframe, ColliderShape, TriangleMeshData},
    gas_solver::{GasBrickData, GasVolumeFrame},
    vdb_writer,
};
use ba_scene_graph::MaterialGraph;
use ba_snow_gpu::{
    AirKind, AirborneSnow, ContactLoad, Cover, PowderConfig, SnowCollider, SnowConfig, SnowFrame,
    SnowMaterial,
    SnowSceneConfig, SnowSession, SnowStats as CoreStats, SnowfallConfig, Surface, Volume,
    VolumeShape, WindConfig, cache,
    cover::CoverConfig,
    crystal::{self, Mist},
};
use glam::{Quat, Vec3};
use std::collections::HashSet;
use std::path::PathBuf;

pub mod snow_recipe {
    pub const SNOW_MATERIAL: &str = "Snow.Look";
    pub const FLAKE_MATERIAL: &str = "Snow.Flake";
    pub const GRAIN: f32 = 1.0;
    /// Share of ice facets that can flash.
    pub const SPARKLE: f32 = 0.018;
    /// Log-compaction range mapped to [0, 1] (0.05..0.75 spans settled snow to
    /// heavily boot-packed ~550 kg/m^3, well below pore close-off at ~830 kg/m^3).
    pub const PACKED_RANGE: [f32; 4] = [0.05, 0.75, 0.0, 1.0];
    pub const TINT_POS: [f32; 3] = [0.0, 0.45, 1.0];
    /// Physical dry-snow diffuse albedo (Bohren & Barkstrom 1974; Wiscombe &
    /// Warren 1980; Warren & Brandt 2008; Picard et al. 2016): visible albedo
    /// is independent of density below pore close-off and drops only mildly
    /// with grain coarsening (r_eff ~50-100 um -> 200 um -> 500-800 um), with
    /// subtle red-biased ice absorption. Only liquid water or grit darkens snow.
    pub const TINT_COLORS: [[f32; 4]; 3] = [
        [0.97, 0.985, 0.995, 1.0],
        [0.945, 0.97, 0.99, 1.0],
        [0.90, 0.945, 0.98, 1.0],
    ];
    pub const PATCH_NOISE: [f32; 3] = [3.0, 4.0, 0.55];
    pub const MOTTLE_RANGE: [f32; 4] = [0.3, 0.7, 0.97, 1.0];
    pub const CLOD_NOISE: [f32; 3] = [55.0, 3.0, 0.5];
    pub const FINE_NOISE: [f32; 3] = [420.0, 5.0, 0.7];
    /// Relief of whole and of broken snow, then its height in metres.
    /// Strengths stay strictly <= 1.0 because Cycles' bump node does not clamp
    /// strength above 1.0 and would extrapolate normals below the horizon;
    /// distances keep RMS micro-slopes crisp (~0.1-0.25) without diffuse loss.
    pub const CLOD_BUMP: [f32; 3] = [0.35, 0.72, 0.005];
    pub const FINE_BUMP: [f32; 3] = [0.35, 0.60, 0.0012];
    pub const BROKEN_RANGE: [f32; 2] = [0.15, 0.85];
    /// Dry compacted snow stays matte; only liquid water and glaze drop roughness.
    pub const ROUGH_RANGE: [f32; 4] = [0.0, 1.0, 0.86, 0.72];
    /// Pore-water saturation onset (pendular-to-funicular transition ~0.10,
    /// Denoth 1982 / Colbeck 1982) so moist 0.05-0.08 packed snow stays bright.
    pub const WET_STATE_RANGE: [f32; 4] = [0.10, 0.88, 0.0, 1.0];
    /// Camera-ray-gated isotropic Random-Walk SSS (metres): 8 mm in loose
    /// powder down to 2 mm in compacted snow matches the physical transport
    /// mean free path l* (Warren et al. 2006: ~4-8 mm at 130 kg/m^3, ~2-3.5 mm
    /// at 300 kg/m^3) with g = 0.0 so l_tr = d directly. Near-neutral radius
    /// reflects wavelength-independent geometric scattering (Q_ext = 2) and
    /// avoids the warm-beige inverse-color fringe on thin clods over dark
    /// colliders. Thin/exposed rims gate weight to 0 via `snow_state.a`.
    pub const DEPTH_RANGE: [f32; 4] = [0.0, 1.0, 0.008, 0.002];
    pub const SUBSURFACE_WEIGHT: f32 = 0.85;
    pub const SUBSURFACE_RADIUS: [f32; 3] = [0.88, 0.95, 1.0];
    pub const SUBSURFACE_IOR: f32 = 1.31;
    pub const SUBSURFACE_ANISOTROPY: f32 = 0.0;
    pub const DIFFUSE_ROUGHNESS: f32 = 0.75;
    pub const SPECULAR: f32 = 0.30;
    pub const IOR: f32 = 1.31;
    pub const SHEEN_ROUGHNESS: f32 = 0.65;
    pub const SHEEN_TINT: [f32; 3] = [0.96, 0.98, 1.0];
    pub const RIPPLE_NOISE: [f32; 3] = [11.0, 4.0, 0.55];
    pub const COARSE_GRAIN_SCALE: f32 = 320.0;
    pub const VORONOI_SCALE: f32 = 1250.0;
    /// Medium- and far-distance sparkle crystal scales (m^-1) so glints stay
    /// visible across camera distances without vanishing under OIDN.
    pub const VORONOI_SCALE_MID: f32 = 220.0;
    pub const VORONOI_SCALE_FAR: f32 = 42.0;
    /// View-distance crossfade bands (metres) for near -> mid -> far sparkle.
    pub const SPARKLE_MID_DIST: [f32; 2] = [1.5, 5.0];
    pub const SPARKLE_FAR_DIST: [f32; 2] = [8.0, 22.0];
    /// Dark road-grit / dirt albedo blended in by the optional `snow_grit` attribute.
    pub const GRIT_COLOR: [f32; 3] = [0.065, 0.058, 0.050];
    pub const TILT_CENTER: [f32; 3] = [0.5, 0.5, 0.5];
    pub const FACET_SCALE: f32 = 1.5;
    pub const SPARKLE_WIDTH: f32 = 0.004;
    pub const SPARKLE_TO: [f32; 2] = [0.0, 0.6];
    pub const MIRROR_COLOR: [f32; 3] = [0.95, 0.97, 1.0];
    pub const MIRROR_ROUGHNESS: f32 = 0.13;
    pub const FLAKE_COLOR: [f32; 3] = [0.98, 0.99, 1.0];
    pub const FLAKE_ROUGHNESS: f32 = 0.72;
    pub const FLAKE_TRANSMISSION: f32 = 0.08;
    pub const FLAKE_IOR: f32 = 1.31;
    pub const FLAKE_SPECULAR: f32 = 0.25;
    pub const FLAKE_DIFFUSE_ROUGHNESS: f32 = 0.80;
    pub const FLAKE_SHEEN: f32 = 0.40;
    pub const CLING_MATERIAL: &str = "Snow.Cling";
    pub const CLING_COLOR: [f32; 3] = [0.96, 0.975, 0.995];
    pub const CLING_ROUGHNESS: f32 = 0.84;
    pub const CLING_DIFFUSE_ROUGHNESS: f32 = 0.80;
    pub const CLING_SPECULAR: f32 = 0.22;
    pub const CLING_SHEEN: f32 = 0.45;
    pub const CLING_SHEEN_ROUGHNESS: f32 = 0.65;
    pub const CLING_GRAIN_SCALE: f32 = 900.0;
    /// Subtle fine-grain bump strength and height in metres for clinging frost.
    pub const CLING_BUMP: [f32; 2] = [0.25, 0.0008];
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowMaterial {
    pub density: f32,
    pub youngs: f32,
    pub poisson: f32,
    pub stiffening: f32,
    pub crush: f32,
    pub crush_hardening: f32,
    pub tensile: f32,
    pub cohesion: f32,
    pub strength_hardening: f32,
    pub friction_deg: f32,
    pub crack_opening: f32,
    pub crack_slip: f32,
    pub healing: f32,
    pub sinter_time: f32,
    pub residual: f32,
    pub displacement: f32,
    pub damping: f32,
    pub variation: f32,
    pub wetness: f32,
}

impl Default for BaSnowMaterial {
    fn default() -> Self {
        Self::from(SnowMaterial::powder())
    }
}

impl From<SnowMaterial> for BaSnowMaterial {
    fn from(m: SnowMaterial) -> Self {
        Self {
            density: m.density,
            youngs: m.youngs,
            poisson: m.poisson,
            stiffening: m.stiffening,
            crush: m.crush,
            crush_hardening: m.crush_hardening,
            tensile: m.tensile,
            cohesion: m.cohesion,
            strength_hardening: m.strength_hardening,
            friction_deg: m.friction_deg,
            crack_opening: m.crack_opening,
            crack_slip: m.crack_slip,
            healing: m.healing,
            sinter_time: m.sinter_time,
            residual: m.residual,
            displacement: m.displacement,
            damping: m.damping,
            variation: m.variation,
            wetness: m.wetness,
        }
    }
}

impl From<BaSnowMaterial> for SnowMaterial {
    fn from(m: BaSnowMaterial) -> Self {
        Self {
            density: m.density,
            youngs: m.youngs,
            poisson: m.poisson,
            stiffening: m.stiffening,
            crush: m.crush,
            crush_hardening: m.crush_hardening,
            tensile: m.tensile,
            cohesion: m.cohesion,
            strength_hardening: m.strength_hardening,
            friction_deg: m.friction_deg,
            crack_opening: m.crack_opening,
            crack_slip: m.crack_slip,
            healing: m.healing,
            sinter_time: m.sinter_time,
            residual: m.residual,
            displacement: m.displacement,
            damping: m.damping,
            variation: m.variation,
            wetness: m.wetness,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowConfig {
    pub cell: f32,
    pub fps: f32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gravity: [f32; 3],
    pub substeps: u32,
    pub courant: f32,
    pub rest_speed: f32,
    pub rest_frames: u32,
    pub measure_contact: u32,
    pub last_frame: u32,
}

impl Default for BaSnowConfig {
    fn default() -> Self {
        let c = SnowConfig::default();
        Self {
            cell: c.cell,
            fps: c.fps,
            min: c.min,
            max: c.max,
            gravity: c.gravity,
            substeps: c.substeps,
            courant: c.courant,
            rest_speed: c.rest_speed,
            rest_frames: c.rest_frames,
            measure_contact: 0,
            last_frame: 24,
        }
    }
}

pub const BA_SNOW_SOLID_MESH: u32 = 0;
pub const BA_SNOW_SOLID_PLANE: u32 = 1;
pub const BA_SNOW_SOLID_BOX: u32 = 2;
pub const BA_SNOW_SOLID_SPHERE: u32 = 3;
pub const BA_SNOW_SOLID_CAPSULE: u32 = 4;
pub const BA_SNOW_SOLID_CYLINDER: u32 = 5;
pub const BA_SNOW_SOLID_DEFORMING_MESH: u32 = 6;
pub const BA_SNOW_SOLID_ACTOR: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowSolid {
    pub id: u32,
    pub kind: u32,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub r: f32,
    pub h: f32,
    pub friction: f32,
    pub adhesion: f32,
    pub shell: f32,
}

impl Default for BaSnowSolid {
    fn default() -> Self {
        Self {
            id: 0,
            kind: BA_SNOW_SOLID_MESH,
            p0: [0.0; 3],
            p1: [0.0; 3],
            r: 0.0,
            h: 0.0,
            friction: 0.35,
            adhesion: 60.0,
            shell: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowCover {
    pub depth_m: f32,
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub max_slope_deg: f32,
    pub edge_rounding_m: f32,
    pub overhang_m: f32,
    pub undulation: f32,
    pub undulation_scale_m: f32,
    pub grain: f32,
    pub clearance_m: f32,
    pub sky_exposure: f32,
    pub wind: [f32; 2],
    pub material: u32,
    pub seed: u32,
    pub first_receiver: u32,
    pub receiver_count: u32,
    /// Outer perimeter taper width in metres onto the underlying receiver
    /// surface (0 disables). Occupies the 4-byte alignment slot before `holds`.
    pub feather_m: f32,
    /// `receiver_count` flags; null lets every receiver hold snow.
    pub holds: *const u32,
}

impl Default for BaSnowCover {
    fn default() -> Self {
        let c = CoverConfig::default();
        Self {
            depth_m: c.depth_m,
            min: c.min,
            max: c.max,
            max_slope_deg: c.max_slope_deg,
            edge_rounding_m: c.edge_rounding_m,
            overhang_m: c.overhang_m,
            undulation: c.undulation,
            undulation_scale_m: c.undulation_scale_m,
            grain: c.grain,
            clearance_m: c.clearance_m,
            sky_exposure: c.sky_exposure,
            wind: c.wind,
            material: c.material,
            seed: c.seed,
            first_receiver: 0,
            receiver_count: 0,
            feather_m: c.feather_m,
            holds: std::ptr::null(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaSnowVolumeKind {
    Box = 0,
    Ball = 1,
    Mesh = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaSnowVolume {
    pub kind: u32,
    pub id: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub material: u32,
    pub at_rest: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowWind {
    pub velocity: [f32; 3],
    pub gust: f32,
    pub turbulence: f32,
    pub eddy: f32,
    pub cell: f32,
    pub seed: u32,
}

impl Default for BaSnowWind {
    fn default() -> Self {
        let w = WindConfig::default();
        Self {
            velocity: w.velocity,
            gust: w.gust,
            turbulence: w.turbulence,
            eddy: w.eddy,
            cell: w.cell,
            seed: w.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowFall {
    pub flakes: u32,
    pub size: [f32; 2],
    pub mix: [f32; 4],
    pub accumulation: f32,
    pub material: u32,
    pub seed: u32,
}

impl Default for BaSnowFall {
    fn default() -> Self {
        let f = SnowfallConfig::default();
        Self {
            flakes: f.flakes,
            size: f.size,
            mix: f.mix,
            accumulation: f.accumulation,
            material: f.material,
            seed: f.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowPowder {
    pub capacity: u32,
    pub threshold: f32,
    pub rate: f32,
    pub radius: [f32; 2],
    pub seed: u32,
}

impl Default for BaSnowPowder {
    fn default() -> Self {
        let p = PowderConfig::default();
        Self {
            capacity: p.capacity,
            threshold: p.threshold,
            rate: p.rate,
            radius: p.radius,
            seed: p.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowLook {
    pub snow_material: u32,
    pub flake_material: u32,
    pub powder_material: u32,
    pub show_powder_mesh: u32,
    pub mist_density: f32,
    pub mist_cell: f32,
}

impl Default for BaSnowLook {
    fn default() -> Self {
        Self {
            snow_material: u32::MAX,
            flake_material: u32::MAX,
            powder_material: u32::MAX,
            show_powder_mesh: 1,
            mist_density: 0.0,
            mist_cell: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaSnowStats {
    pub frame: u32,
    pub substeps: u32,
    pub sorts: u32,
    pub particles: u32,
    pub active: u32,
    pub blocks: u32,
    pub active_blocks: u32,
    pub grid_blocks: u32,
    pub escaped: u32,
    pub limited: u32,
    pub max_speed: f32,
}

impl From<&CoreStats> for BaSnowStats {
    fn from(s: &CoreStats) -> Self {
        Self {
            frame: s.frame,
            substeps: s.substeps,
            sorts: s.sorts,
            particles: s.particles,
            active: s.active,
            blocks: s.blocks,
            active_blocks: s.active_blocks,
            grid_blocks: s.grid_blocks,
            escaped: s.escaped,
            limited: s.limited,
            max_speed: s.max_speed,
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<BaSnowMaterial>() == 76);
    assert!(size_of::<BaSnowConfig>() == 68);
    assert!(size_of::<BaSnowSolid>() == 52);
    assert!(size_of::<BaSnowCover>() == 88);
    assert!(std::mem::offset_of!(BaSnowCover, feather_m) == 76);
    assert!(std::mem::offset_of!(BaSnowCover, holds) == 80);
    assert!(size_of::<BaSnowVolume>() == 68);
    assert!(size_of::<BaSnowWind>() == 32);
    assert!(size_of::<BaSnowFall>() == 40);
    assert!(size_of::<BaSnowPowder>() == 24);
    assert!(size_of::<BaSnowLook>() == 24);
    assert!(size_of::<BaSnowStats>() == 44);
};

pub(crate) fn mist_frame(mist: &Mist) -> GasVolumeFrame {
    let [nx, ny, nz] = mist.dims;
    let mut active_bricks = Vec::new();
    if mist.cell > 0.0 && nx > 0 && ny > 0 && nz > 0 {
        let brick = ba_fluid_gpu::config::BRICK_DIM;
        let bx = nx.div_ceil(brick);
        let by = ny.div_ceil(brick);
        let bz = nz.div_ceil(brick);
        for z in 0..bz {
            for y in 0..by {
                for x in 0..bx {
                    let mut data = GasBrickData::new([x, y, z], 0.0);
                    let mut any = false;
                    for lz in 0..brick {
                        for ly in 0..brick {
                            for lx in 0..brick {
                                let (gx, gy, gz) = (x * brick + lx, y * brick + ly, z * brick + lz);
                                if gx < nx && gy < ny && gz < nz {
                                    let idx = ((gz * ny + gy) * nx + gx) as usize;
                                    let value = mist.density.get(idx).copied().unwrap_or(0.0);
                                    if value != 0.0 {
                                        any = true;
                                    }
                                    data.density[GasBrickData::voxel_index(lx, ly, lz)] = value;
                                }
                            }
                        }
                    }
                    if any {
                        active_bricks.push(data);
                    }
                }
            }
        }
    }
    GasVolumeFrame {
        frame: 0,
        resolution: mist.dims,
        domain_min: mist.origin,
        voxel_size: mist.cell,
        active_bricks,
        total_density: 0.0,
        max_temp_k: 0.0,
        step_ms: 0.0,
    }
}

struct ConfigHasher(blake3::Hasher);

impl ConfigHasher {
    fn new() -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"ba_scene_snow_v1");
        Self(h)
    }
    fn u32(&mut self, v: u32) {
        self.0.update(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.update(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.update(&v.to_bits().to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.0.update(&[u8::from(v)]);
    }
    fn len(&mut self, n: usize) -> anyhow::Result<()> {
        self.u64(u64::try_from(n).map_err(|_| anyhow::anyhow!("snow input length overflow"))?);
        Ok(())
    }
    fn vec2(&mut self, v: [f32; 2]) {
        for x in v {
            self.f32(x);
        }
    }
    fn vec3(&mut self, v: [f32; 3]) {
        for x in v {
            self.f32(x);
        }
    }
    fn vec4(&mut self, v: [f32; 4]) {
        for x in v {
            self.f32(x);
        }
    }
    fn opt_f32(&mut self, v: Option<f32>) {
        self.bool(v.is_some());
        if let Some(x) = v {
            self.f32(x);
        }
    }
    fn opt_vec3(&mut self, v: Option<[f32; 3]>) {
        self.bool(v.is_some());
        if let Some(x) = v {
            self.vec3(x);
        }
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.update(s.as_bytes());
    }
    fn finish(self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
    }
}

fn hash_surface(h: &mut ConfigHasher, s: &Surface) -> anyhow::Result<()> {
    h.bool(s.holds_snow);
    h.len(s.vertices.len())?;
    for v in &s.vertices {
        h.vec3(*v);
    }
    h.len(s.triangles.len())?;
    for t in &s.triangles {
        for i in *t {
            h.u32(i);
        }
    }
    Ok(())
}

fn hash_scene_config(config: &SnowSceneConfig) -> anyhow::Result<ConfigHasher> {
    let mut h = ConfigHasher::new();
    h.0.update(&ba_snow_gpu::revision());
    let c = &config.solver;
    h.f32(c.cell);
    h.f32(c.fps);
    h.vec3(c.min);
    h.vec3(c.max);
    h.vec3(c.gravity);
    h.u32(c.substeps);
    h.f32(c.courant);
    h.f32(c.rest_speed);
    h.u32(c.rest_frames);
    h.bool(c.measure_contact);
    h.u32(c.materials.len() as u32);
    for m in &c.materials {
        for v in [
            m.density,
            m.youngs,
            m.poisson,
            m.stiffening,
            m.crush,
            m.crush_hardening,
            m.tensile,
            m.cohesion,
            m.strength_hardening,
            m.friction_deg,
            m.crack_opening,
            m.crack_slip,
            m.healing,
            m.sinter_time,
            m.residual,
            m.displacement,
            m.damping,
            m.variation,
            m.wetness,
        ] {
            h.f32(v);
        }
    }
    h.u32(c.colliders.len() as u32);
    for col in &c.colliders {
        let s = &col.solid;
        h.str(&s.id);
        h.vec3(s.linear_velocity);
        h.vec3(s.angular_velocity);
        h.bool(s.sticky);
        h.opt_f32(s.friction_override);
        h.opt_f32(s.adhesion_override);
        h.bool(s.enabled);
        h.opt_vec3(s.pivot);
        h.u32(s.keyframes.len() as u32);
        for k in &s.keyframes {
            h.i32(k.frame);
            h.vec3(k.translation);
            h.vec4(k.rotation);
        }
        match &s.shape {
            ColliderShape::Plane { normal, offset } => {
                h.u32(0);
                h.vec3(*normal);
                h.f32(*offset);
            }
            ColliderShape::Box {
                center,
                half_extents,
            } => {
                h.u32(1);
                h.vec3(*center);
                h.vec3(*half_extents);
            }
            ColliderShape::Sphere { center, radius } => {
                h.u32(2);
                h.vec3(*center);
                h.f32(*radius);
            }
            ColliderShape::Capsule { a, b, radius } => {
                h.u32(3);
                h.vec3(*a);
                h.vec3(*b);
                h.f32(*radius);
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                h.u32(4);
                h.vec3(*center);
                h.f32(*radius);
                h.f32(*half_height);
            }
            ColliderShape::TriangleMesh(mesh) => {
                h.u32(5);
                h.u32(mesh.vertices.len() as u32);
                for v in &mesh.vertices {
                    h.vec3(*v);
                }
                h.u32(mesh.triangles.len() as u32);
                for t in &mesh.triangles {
                    for i in *t {
                        h.u32(i);
                    }
                }
            }
            ColliderShape::DeformingMesh(mesh) => {
                h.u32(6);
                mesh.hash_into(&mut h.0);
            }
        }
        h.bool(col.track_contact);
        h.f32(col.friction);
        h.f32(col.adhesion);
        h.f32(col.shell);
        h.f32(col.cling);
    }
    h.u32(config.covers.len() as u32);
    for cover in &config.covers {
        let cc = &cover.config;
        h.f32(cc.depth_m);
        h.vec2(cc.min);
        h.vec2(cc.max);
        h.f32(cc.max_slope_deg);
        h.f32(cc.edge_rounding_m);
        h.f32(cc.overhang_m);
        h.f32(cc.undulation);
        h.f32(cc.undulation_scale_m);
        h.f32(cc.grain);
        h.f32(cc.clearance_m);
        h.f32(cc.sky_exposure);
        h.vec2(cc.wind);
        h.u32(cc.material);
        h.u32(cc.seed);
        h.f32(cc.feather_m);
        h.u32(cover.surfaces.len() as u32);
        for s in &cover.surfaces {
            hash_surface(&mut h, s)?;
        }
    }
    h.u32(config.volumes.len() as u32);
    for v in &config.volumes {
        match &v.shape {
            VolumeShape::Box { min, max } => {
                h.u32(0);
                h.vec3(*min);
                h.vec3(*max);
            }
            VolumeShape::Ball { center, radius } => {
                h.u32(1);
                h.vec3(*center);
                h.f32(*radius);
            }
            VolumeShape::Mesh(s) => {
                h.u32(2);
                hash_surface(&mut h, s)?;
            }
        }
        h.vec3(v.velocity);
        h.u32(v.material);
        h.bool(v.at_rest);
    }
    match &config.wind {
        Some(w) => {
            h.bool(true);
            h.vec3(w.velocity);
            h.f32(w.gust);
            h.f32(w.turbulence);
            h.f32(w.eddy);
            h.f32(w.cell);
            h.u32(w.seed);
        }
        None => h.bool(false),
    }
    match &config.fall {
        Some(f) => {
            h.bool(true);
            h.u32(f.flakes);
            h.vec2(f.size);
            h.vec4(f.mix);
            h.f32(f.accumulation);
            h.u32(f.material);
            h.u32(f.seed);
        }
        None => h.bool(false),
    }
    match &config.powder {
        Some(p) => {
            h.bool(true);
            h.u32(p.capacity);
            h.f32(p.threshold);
            h.f32(p.rate);
            h.vec2(p.radius);
            h.u32(p.seed);
        }
        None => h.bool(false),
    }
    Ok(h)
}

type MeshData = (Vec<[f32; 3]>, Vec<[u32; 3]>);

fn world_mesh(scene: &Scene, id: u32) -> Result<MeshData> {
    let (tri, _) = model::world_in(scene, id)?;
    Ok((tri.positions, tri.indices))
}

fn validate_solid(solid: &BaSnowSolid) -> Result<()> {
    if ![
        solid.r,
        solid.h,
        solid.friction,
        solid.adhesion,
        solid.shell,
        solid.p0[0],
        solid.p0[1],
        solid.p0[2],
        solid.p1[0],
        solid.p1[1],
        solid.p1[2],
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        return Err(invalid("non-finite snow solid"));
    }
    if matches!(
        solid.kind,
        BA_SNOW_SOLID_MESH | BA_SNOW_SOLID_DEFORMING_MESH | BA_SNOW_SOLID_ACTOR
    ) && solid.p0[1] > 0.5
        && solid.p0[0] < 0.0
    {
        return Err(invalid("negative snow solid cling"));
    }
    Ok(())
}

fn solid_cling(solid: &BaSnowSolid) -> f32 {
    let deformable = matches!(
        solid.kind,
        BA_SNOW_SOLID_MESH | BA_SNOW_SOLID_DEFORMING_MESH | BA_SNOW_SOLID_ACTOR
    );
    if !deformable {
        return 0.0;
    }
    if solid.p0[1] > 0.5 {
        return solid.p0[0].max(0.0);
    }
    if matches!(solid.kind, BA_SNOW_SOLID_DEFORMING_MESH | BA_SNOW_SOLID_ACTOR)
        && solid.adhesion >= 120.0
    {
        ((solid.adhesion - 60.0) / 240.0).clamp(0.25, 1.0)
    } else {
        0.0
    }
}

fn primitive_shape(solid: BaSnowSolid) -> Result<ColliderShape> {
    Ok(match solid.kind {
        BA_SNOW_SOLID_PLANE => {
            let normal = Vec3::from(solid.p1);
            if normal.length_squared() <= 1e-12 || !normal.is_finite() {
                return Err(invalid("snow plane normal"));
            }
            let n = normal.normalize();
            ColliderShape::Plane {
                normal: n.to_array(),
                offset: n.dot(Vec3::from(solid.p0)),
            }
        }
        BA_SNOW_SOLID_BOX => ColliderShape::Box {
            center: solid.p0,
            half_extents: solid.p1,
        },
        BA_SNOW_SOLID_SPHERE => ColliderShape::Sphere {
            center: solid.p0,
            radius: solid.r,
        },
        BA_SNOW_SOLID_CAPSULE => ColliderShape::Capsule {
            a: solid.p0,
            b: solid.p1,
            radius: solid.r,
        },
        BA_SNOW_SOLID_CYLINDER => ColliderShape::Cylinder {
            center: solid.p0,
            radius: solid.r,
            half_height: solid.h,
        },
        _ => return Err(invalid("unknown snow solid kind")),
    })
}

fn finish_collider(
    solid: &BaSnowSolid,
    index: usize,
    shape: ColliderShape,
    keys: Vec<ColliderKeyframe>,
    moving_pivot: bool,
) -> SnowCollider {
    let mut collider = SnowCollider::new(format!("SnowSolid.{index}"), shape);
    collider.friction = solid.friction;
    collider.adhesion = solid.adhesion;
    collider.shell = solid.shell;
    collider = collider.cling(solid_cling(solid));
    if !keys.is_empty() {
        collider.solid.keyframes = keys;
    }
    if moving_pivot {
        collider.solid.pivot = Some([0.0; 3]);
    }
    collider
}

fn mesh_collider(
    solid: &BaSnowSolid,
    index: usize,
    local: ba_shape::Geometry,
    base: &Transform,
    poses: &[Transform],
) -> Result<SnowCollider> {
    let base_matrix = scene::mat4_from_transform(base).map_err(engine)?;
    let changed = poses.iter().any(|t| {
        t.location != base.location || t.rotation != base.rotation || t.scale != base.scale
    });
    if !changed {
        let mut triangles = local.indices;
        if base_matrix.determinant() < 0.0 {
            for triangle in &mut triangles {
                triangle.swap(0, 1);
            }
        }
        let vertices = local
            .positions
            .iter()
            .map(|&p| base_matrix.transform_point3(Vec3::from(p)).to_array())
            .collect();
        return Ok(finish_collider(
            solid,
            index,
            ColliderShape::TriangleMesh(TriangleMeshData {
                vertices,
                triangles,
            }),
            Vec::new(),
            false,
        ));
    }
    let mut decomposed = Vec::with_capacity(poses.len());
    for transform in poses {
        let matrix = scene::mat4_from_transform(transform).map_err(engine)?;
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        decomposed.push((translation, rotation, scale));
    }
    let scale = decomposed[0].2;
    if decomposed
        .iter()
        .any(|(_, _, s)| !s.abs_diff_eq(scale, 1e-4 * scale.abs().max_element()))
    {
        return Err(invalid(
            "a snow solid changes scale over time; key its location and rotation only",
        ));
    }
    let vertices = local
        .positions
        .iter()
        .map(|p| (Vec3::from(*p) * scale).to_array())
        .collect();
    let mut keys = Vec::with_capacity(decomposed.len());
    if decomposed.len() - 1 > i32::MAX as usize {
        return Err(invalid("snow last_frame exceeds keyframe range"));
    }
    let mut prev: Option<Quat> = None;
    for (frame, (translation, rotation, _)) in decomposed.iter().enumerate() {
        let mut q = rotation.normalize();
        if let Some(p) = prev
            && p.dot(q) < 0.0
        {
            q = -q;
        }
        prev = Some(q);
        keys.push(ColliderKeyframe {
            frame: i32::try_from(frame).map_err(|_| invalid("snow keyframe overflow"))?,
            translation: translation.to_array(),
            rotation: q.to_array(),
        });
    }
    Ok(finish_collider(
        solid,
        index,
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices,
            triangles: local.indices,
        }),
        keys,
        true,
    ))
}

fn solid_from_c(
    d: &mut Document,
    solid: BaSnowSolid,
    index: usize,
    last_frame: u32,
) -> Result<SnowCollider> {
    validate_solid(&solid)?;
    if solid.kind == BA_SNOW_SOLID_ACTOR {
        return Err(invalid("actor snow solids require an engine-backed scene"));
    }
    if solid.kind == BA_SNOW_SOLID_DEFORMING_MESH {
        let mesh = crate::actor::sample_doc_deforming_mesh(d, solid.id, last_frame)?;
        return Ok(finish_collider(
            &solid,
            index,
            ColliderShape::DeformingMesh(mesh),
            Vec::new(),
            false,
        ));
    }
    if solid.kind != BA_SNOW_SOLID_MESH {
        return Ok(finish_collider(
            &solid,
            index,
            primitive_shape(solid)?,
            Vec::new(),
            false,
        ));
    }
    if d.scene.meshes.get(solid.id as usize).is_none() {
        return Err(invalid("snow solid mesh index"));
    }
    let s0 = d.film.geometry(&d.scene, 0)?;
    let obj = s0
        .meshes
        .get(solid.id as usize)
        .ok_or_else(|| invalid("snow solid mesh index"))?;
    let local = model::unpack(&obj.geometry);
    let base = obj.transform.clone();
    let mut poses = Vec::with_capacity(last_frame as usize + 1);
    for frame in 0..=last_frame {
        let s = if frame == 0 {
            std::borrow::Cow::Borrowed(&*s0)
        } else {
            d.film.geometry(&d.scene, frame)?
        };
        let o = s
            .meshes
            .get(solid.id as usize)
            .ok_or_else(|| invalid("snow solid mesh index"))?;
        poses.push(o.transform.clone());
    }
    mesh_collider(&solid, index, local, &base, &poses)
}

fn solid_from_engine(
    d: &mut Document,
    solid: BaSnowSolid,
    index: usize,
    poses: &[Transform],
) -> Result<SnowCollider> {
    validate_solid(&solid)?;
    if solid.kind != BA_SNOW_SOLID_MESH {
        return Ok(finish_collider(
            &solid,
            index,
            primitive_shape(solid)?,
            Vec::new(),
            false,
        ));
    }
    let obj = d
        .scene
        .meshes
        .get(solid.id as usize)
        .ok_or_else(|| invalid("snow solid mesh index"))?;
    if poses.is_empty() {
        return Err(invalid("snow solid has no sampled pose"));
    }
    let local = model::unpack(&obj.geometry);
    let base = obj.transform.clone();
    mesh_collider(&solid, index, local, &base, poses)
}

fn cover_config(c: &BaSnowCover) -> CoverConfig {
    CoverConfig {
        depth_m: c.depth_m,
        min: c.min,
        max: c.max,
        max_slope_deg: c.max_slope_deg,
        edge_rounding_m: c.edge_rounding_m,
        overhang_m: c.overhang_m,
        undulation: c.undulation,
        undulation_scale_m: c.undulation_scale_m,
        grain: c.grain,
        clearance_m: c.clearance_m,
        sky_exposure: c.sky_exposure,
        wind: c.wind,
        material: c.material,
        seed: c.seed,
        feather_m: c.feather_m,
    }
}

fn volume_from_c(scene: &Scene, v: BaSnowVolume, index: usize) -> Result<Volume> {
    if ![
        v.min[0],
        v.min[1],
        v.min[2],
        v.max[0],
        v.max[1],
        v.max[2],
        v.center[0],
        v.center[1],
        v.center[2],
        v.radius,
        v.velocity[0],
        v.velocity[1],
        v.velocity[2],
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        return Err(invalid("non-finite snow volume"));
    }
    let shape = match v.kind {
        0 => VolumeShape::Box {
            min: v.min,
            max: v.max,
        },
        1 => VolumeShape::Ball {
            center: v.center,
            radius: v.radius,
        },
        2 => {
            let (positions, triangles) =
                world_mesh(scene, v.id).map_err(|_| invalid("snow volume mesh index"))?;
            VolumeShape::Mesh(Surface {
                vertices: positions,
                triangles,
                holds_snow: true,
            })
        }
        _ => return Err(invalid(&format!("snow volume {index} has unknown kind"))),
    };
    Ok(Volume {
        shape,
        velocity: v.velocity,
        material: v.material,
        at_rest: v.at_rest != 0,
    })
}

fn install_material(
    d: &mut Document,
    name: &str,
    build: impl FnOnce(&mut Document) -> Result<MaterialGraph>,
) -> Result<u32> {
    if let Some(index) = d.scene.materials.iter().position(|m| m.name == name) {
        if !d.textures.graphs.contains_key(&index) {
            let graph = build(d)?;
            d.textures.graphs.insert(index, graph);
        }
        return u32::try_from(index).map_err(|_| invalid("material count"));
    }
    let graph = build(d)?;
    let index = d.scene.materials.len();
    let id = u32::try_from(index).map_err(|_| invalid("material count"))?;
    d.scene.materials.push(ba_blend::writer::Shader {
        name: name.to_owned(),
        ..Default::default()
    });
    d.textures.graphs.insert(index, graph);
    Ok(id)
}

fn built_snow_graph(d: &mut Document, grain: f32, sparkle: f32) -> Result<MaterialGraph> {
    use ba_scene_graph::MaterialGraph;
    use ba_scene_graph::shader::Value::*;
    use snow_recipe as r;
    if !grain.is_finite() || !sparkle.is_finite() {
        return Err(invalid("non-finite snow look parameters"));
    }
    let mut g = MaterialGraph::principled([0.8; 3]);
    let state = shader::add(&mut g, "attribute")?;
    shader::set(
        &mut g,
        state,
        "attribute",
        Str(".cycles.attr.snow_state".into()),
    )?;
    shader::set(&mut g, state, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, state, "missing_alpha", F32(0.0))?;
    let rgb = shader::add(&mut g, "separate_color")?;
    shader::link(&mut g, state, "color", rgb, "color")?;
    let pos = shader::add(&mut g, "geometry")?;
    let map_range = |g: &mut MaterialGraph, range: [f32; 4]| -> Result<u32> {
        let id = shader::add(g, "map_range")?;
        shader::set(g, id, "from_min", F32(range[0]))?;
        shader::set(g, id, "from_max", F32(range[1]))?;
        shader::set(g, id, "to_min", F32(range[2]))?;
        shader::set(g, id, "to_max", F32(range[3]))?;
        shader::set(g, id, "clamp", Bool(true))?;
        Ok(id)
    };
    let math2 = |g: &mut MaterialGraph, op: &str| -> Result<u32> {
        let id = shader::add(g, "math")?;
        shader::set(g, id, "math_type", Enum(op.into()))?;
        Ok(id)
    };
    let mix_c = |g: &mut MaterialGraph, op: &str| -> Result<u32> {
        let id = shader::add(g, "mix")?;
        shader::set(g, id, "mix_type", Enum(op.into()))?;
        shader::set(g, id, "use_clamp", Bool(true))?;
        Ok(id)
    };

    // Optional per-vertex snow_pack attribute (0 when absent) raises effective
    // compaction so rigid/deforming solids receiving contact feedback render
    // with compacted-snow tint, roughness and specular.
    let pack_attr = shader::add(&mut g, "attribute")?;
    shader::set(&mut g, pack_attr, "attribute", Str("snow_pack".into()))?;
    shader::set(&mut g, pack_attr, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, pack_attr, "missing_alpha", F32(0.0))?;
    let pack_extra = map_range(&mut g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(&mut g, pack_attr, "fac", pack_extra, "value")?;
    let pack_base = math2(&mut g, "maximum")?;
    shader::link(&mut g, rgb, "r", pack_base, "value1")?;
    shader::link(&mut g, pack_extra, "result", pack_base, "value2")?;
    let packed = map_range(&mut g, r::PACKED_RANGE)?;
    shader::link(&mut g, pack_base, "value", packed, "value")?;

    let tint = shader::add(&mut g, "color_ramp")?;
    let data = shader::ramp(&r::TINT_POS, &r::TINT_COLORS)?;
    let hash = ba_scene_graph::wire::slab_hash(13, 8, 16, 257, &data);
    shader::set(&mut g, tint, "color_ramp", Array(hash))?;
    d.textures.arrays.insert(hash, data);
    shader::link(&mut g, packed, "result", tint, "fac")?;

    let noise = |g: &mut MaterialGraph, params: [f32; 3]| -> Result<u32> {
        let id = shader::add(g, "noise_texture")?;
        shader::set(g, id, "scale", F32(params[0]))?;
        shader::set(g, id, "detail", F32(params[1]))?;
        shader::set(g, id, "roughness", F32(params[2]))?;
        shader::link(g, pos, "position", id, "vector")?;
        Ok(id)
    };
    let patch = noise(&mut g, r::PATCH_NOISE)?;
    let clod = noise(&mut g, r::CLOD_NOISE)?;

    // Coarse ~3.1 mm granular crystal Voronoi F1: drives micro-crevice albedo
    // contrast and the coarse granular relief bump. Domain-warp its input
    // slightly with the low-frequency clod noise so cell edges twist
    // organically instead of reading as polygonal cracked clay.
    let vor_warp = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, vor_warp, "math_type", Enum("subtract".into()))?;
    shader::link(&mut g, clod, "color", vor_warp, "vector1")?;
    shader::set(&mut g, vor_warp, "vector2", F3([0.5, 0.5, 0.5]))?;
    let vor_warp_scale = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, vor_warp_scale, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, vor_warp, "vector", vor_warp_scale, "vector1")?;
    shader::set(&mut g, vor_warp_scale, "scale", F32(0.004))?;
    let coarse_coord = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, coarse_coord, "math_type", Enum("add".into()))?;
    shader::link(&mut g, pos, "position", coarse_coord, "vector1")?;
    shader::link(&mut g, vor_warp_scale, "vector", coarse_coord, "vector2")?;
    let coarse_vor = shader::add(&mut g, "voronoi_texture")?;
    shader::set(&mut g, coarse_vor, "scale", F32(r::COARSE_GRAIN_SCALE))?;
    shader::set(&mut g, coarse_vor, "feature", Enum("f1".into()))?;
    shader::link(&mut g, coarse_coord, "vector", coarse_vor, "vector")?;
    let grain_ao = map_range(&mut g, [0.05, 0.75, 1.0, 0.975])?;
    shader::link(&mut g, coarse_vor, "distance", grain_ao, "value")?;
    let mottled = map_range(&mut g, r::MOTTLE_RANGE)?;
    shader::link(&mut g, patch, "fac", mottled, "value")?;
    let mottled_ao = math2(&mut g, "multiply")?;
    shader::link(&mut g, mottled, "result", mottled_ao, "value1")?;
    shader::link(&mut g, grain_ao, "result", mottled_ao, "value2")?;
    let color = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, color, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, tint, "color", color, "vector1")?;
    shader::link(&mut g, mottled_ao, "value", color, "scale")?;

    // Wind-sculpted crust/ripple relief: fracture-compacted shells lose their
    // ripple texture (0.28 intact -> 0.10 broken/compacted), anisotropic stretch
    // along the wind axis.
    let ripple_coord = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, ripple_coord, "math_type", Enum("multiply".into()))?;
    shader::link(&mut g, pos, "position", ripple_coord, "vector1")?;
    shader::set(&mut g, ripple_coord, "vector2", F3([1.0, 2.4, 1.0]))?;
    let ripple_noise = shader::add(&mut g, "noise_texture")?;
    shader::set(&mut g, ripple_noise, "scale", F32(r::RIPPLE_NOISE[0]))?;
    shader::set(&mut g, ripple_noise, "detail", F32(r::RIPPLE_NOISE[1]))?;
    shader::set(&mut g, ripple_noise, "roughness", F32(r::RIPPLE_NOISE[2]))?;
    shader::link(&mut g, ripple_coord, "vector", ripple_noise, "vector")?;

    let fine = noise(&mut g, r::FINE_NOISE)?;
    let ripple_strength = map_range(
        &mut g,
        [
            0.0,
            0.8,
            (0.28 * grain).clamp(0.0, 1.0),
            (0.10 * grain).clamp(0.0, 1.0),
        ],
    )?;
    let crust_base = math2(&mut g, "maximum")?;
    shader::link(&mut g, rgb, "g", crust_base, "value1")?;
    shader::link(&mut g, packed, "result", crust_base, "value2")?;
    shader::link(&mut g, crust_base, "value", ripple_strength, "value")?;
    let b0 = shader::add(&mut g, "bump")?;
    shader::link(&mut g, ripple_strength, "result", b0, "strength")?;
    shader::set(&mut g, b0, "distance", F32(0.006))?;
    shader::link(&mut g, ripple_noise, "fac", b0, "height")?;
    let b1 = shader::add(&mut g, "bump")?;
    let torn = map_range(
        &mut g,
        [
            r::BROKEN_RANGE[0],
            r::BROKEN_RANGE[1],
            (r::CLOD_BUMP[0] * grain).clamp(0.0, 1.0),
            (r::CLOD_BUMP[1] * grain).clamp(0.0, 1.0),
        ],
    )?;
    shader::link(&mut g, rgb, "g", torn, "value")?;
    shader::link(&mut g, torn, "result", b1, "strength")?;
    shader::set(&mut g, b1, "distance", F32(r::CLOD_BUMP[2]))?;
    shader::link(&mut g, clod, "fac", b1, "height")?;
    shader::link(&mut g, b0, "normal", b1, "normal")?;
    let b2 = shader::add(&mut g, "bump")?;
    let rasp = map_range(
        &mut g,
        [
            r::BROKEN_RANGE[0],
            r::BROKEN_RANGE[1],
            (r::FINE_BUMP[0] * grain).clamp(0.0, 1.0),
            (r::FINE_BUMP[1] * grain).clamp(0.0, 1.0),
        ],
    )?;
    shader::link(&mut g, rgb, "g", rasp, "value")?;
    shader::link(&mut g, rasp, "result", b2, "strength")?;
    shader::set(&mut g, b2, "distance", F32(r::FINE_BUMP[2]))?;
    shader::link(&mut g, fine, "fac", b2, "height")?;
    shader::link(&mut g, b1, "normal", b2, "normal")?;

    let rough = map_range(&mut g, r::ROUGH_RANGE)?;
    shader::link(&mut g, packed, "result", rough, "value")?;
    let depth = map_range(&mut g, r::DEPTH_RANGE)?;
    shader::link(&mut g, packed, "result", depth, "value")?;

    // Multi-phase porous snow / wet-snow / stained-slush / refrozen-glaze optics:
    //   - `snow_state.b`   = pore-water saturation S_w in [0, 1] (0.05 base for packed snow)
    //   - `snow_stain`     = (linear pigment RGB, stain_amount A in [0, 1])
    //   - `snow_stain_fac` = optional scalar stain factor in [0, 1] (for static terrain)
    //   - `snow_glaze.r`   = refrozen ice glaze G in [0, 1]
    //   - `snow_wet`       = optional scalar wetness in [0, 1] (darkens, lowers roughness, boosts coat)
    //   - `snow_grit`      = optional scalar road grit/slush in [0, 1] (darkens + micro-bump)
    // All default to 0 on static meshes without attributes -> crisp bright white snow!
    let stain = shader::add(&mut g, "attribute")?;
    shader::set(
        &mut g,
        stain,
        "attribute",
        Str(".cycles.attr.snow_stain".into()),
    )?;
    shader::set(&mut g, stain, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, stain, "missing_alpha", F32(0.0))?;

    let stain_fac_attr = shader::add(&mut g, "attribute")?;
    shader::set(
        &mut g,
        stain_fac_attr,
        "attribute",
        Str("snow_stain_fac".into()),
    )?;
    shader::set(&mut g, stain_fac_attr, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, stain_fac_attr, "missing_alpha", F32(0.0))?;
    let stain_fac = map_range(&mut g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(&mut g, stain_fac_attr, "fac", stain_fac, "value")?;

    let wet_attr = shader::add(&mut g, "attribute")?;
    shader::set(&mut g, wet_attr, "attribute", Str("snow_wet".into()))?;
    shader::set(&mut g, wet_attr, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, wet_attr, "missing_alpha", F32(0.0))?;
    let wet_extra = map_range(&mut g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(&mut g, wet_attr, "fac", wet_extra, "value")?;

    let grit_attr = shader::add(&mut g, "attribute")?;
    shader::set(&mut g, grit_attr, "attribute", Str("snow_grit".into()))?;
    shader::set(&mut g, grit_attr, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, grit_attr, "missing_alpha", F32(0.0))?;
    let grit = map_range(&mut g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(&mut g, grit_attr, "fac", grit, "value")?;

    let glaze_attr = shader::add(&mut g, "attribute")?;
    shader::set(
        &mut g,
        glaze_attr,
        "attribute",
        Str(".cycles.attr.snow_glaze".into()),
    )?;
    shader::set(&mut g, glaze_attr, "missing", F3([0.0, 0.0, 0.0]))?;
    shader::set(&mut g, glaze_attr, "missing_alpha", F32(0.0))?;
    let glaze_sep = shader::add(&mut g, "separate_color")?;
    shader::link(&mut g, glaze_attr, "color", glaze_sep, "color")?;
    let glaze_inv = map_range(&mut g, [0.0, 1.0, 1.0, 0.0])?;
    shader::link(&mut g, glaze_sep, "r", glaze_inv, "value")?;

    // Fail-safe guard for static meshes without snow_stain (even in engines where
    // missing attribute alpha defaults to 1.0): length(stain.color) == 0 forces 0.
    let stain_len = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, stain_len, "math_type", Enum("length".into()))?;
    shader::link(&mut g, stain, "color", stain_len, "vector1")?;
    let color_present = map_range(&mut g, [0.005, 0.03, 0.0, 1.0])?;
    shader::link(&mut g, stain_len, "value", color_present, "value")?;
    let stain_amt = math2(&mut g, "maximum")?;
    shader::link(&mut g, stain, "alpha", stain_amt, "value1")?;
    shader::link(&mut g, stain_fac, "result", stain_amt, "value2")?;
    let stain_safe = math2(&mut g, "multiply")?;
    shader::link(&mut g, stain_amt, "value", stain_safe, "value1")?;
    shader::link(&mut g, color_present, "result", stain_safe, "value2")?;

    // Organic multi-octave fractal crushed-ice noise (no circular polka dots!)
    // paired with fine ~1.1 mm (900 m^-1) Voronoi F1 micro-crystal bump/glints.
    let slush_noise = noise(&mut g, [145.0, 10.0, 0.82])?;
    let grain_vor = shader::add(&mut g, "voronoi_texture")?;
    shader::set(&mut g, grain_vor, "scale", F32(900.0))?;
    shader::set(&mut g, grain_vor, "feature", Enum("f1".into()))?;
    shader::link(&mut g, pos, "position", grain_vor, "vector")?;

    // Drive capillary-rim jitter from fine (420 m^-1) + slush (145 m^-1) fractal
    // noise so wicking feathers organically like real porous snow crystals.
    let grain_jitter = map_range(&mut g, [0.28, 0.72, -0.10, 0.10])?;
    shader::link(&mut g, fine, "fac", grain_jitter, "value")?;
    let slush_jitter = map_range(&mut g, [0.28, 0.72, -0.11, 0.11])?;
    shader::link(&mut g, slush_noise, "fac", slush_jitter, "value")?;
    let total_jitter = math2(&mut g, "add")?;
    shader::link(&mut g, grain_jitter, "result", total_jitter, "value1")?;
    shader::link(&mut g, slush_jitter, "result", total_jitter, "value2")?;

    // Effective pore saturation S_w above the pendular-regime threshold (0.10),
    // combined with optional static-mesh `snow_wet` point attribute.
    let wet_state = map_range(&mut g, r::WET_STATE_RANGE)?;
    shader::link(&mut g, rgb, "b", wet_state, "value")?;
    let wet_base = math2(&mut g, "maximum")?;
    shader::link(&mut g, wet_state, "result", wet_base, "value1")?;
    shader::link(&mut g, wet_extra, "result", wet_base, "value2")?;
    let wet_raw = math2(&mut g, "add")?;
    shader::link(&mut g, wet_base, "value", wet_raw, "value1")?;
    shader::link(&mut g, total_jitter, "value", wet_raw, "value2")?;
    let wet_gate = map_range(&mut g, [0.02, 0.14, 0.0, 1.0])?;
    shader::link(&mut g, wet_base, "value", wet_gate, "value")?;
    let wet_eff = math2(&mut g, "multiply")?;
    shader::link(&mut g, wet_raw, "value", wet_eff, "value1")?;
    shader::link(&mut g, wet_gate, "result", wet_eff, "value2")?;

    // Effective pigment stain modulated by irregular fractal snow-grain noise.
    let stain_raw = math2(&mut g, "add")?;
    shader::link(&mut g, stain_safe, "value", stain_raw, "value1")?;
    shader::link(&mut g, total_jitter, "value", stain_raw, "value2")?;
    let stain_gate = map_range(&mut g, [0.002, 0.04, 0.0, 1.0])?;
    shader::link(&mut g, stain_safe, "value", stain_gate, "value")?;
    let stain_eff = math2(&mut g, "multiply")?;
    shader::link(&mut g, stain_raw, "value", stain_eff, "value1")?;
    shader::link(&mut g, stain_gate, "result", stain_eff, "value2")?;

    let wet_or_stain = math2(&mut g, "maximum")?;
    shader::link(&mut g, wet_eff, "value", wet_or_stain, "value1")?;
    shader::link(&mut g, stain_eff, "value", wet_or_stain, "value2")?;

    // Coarse ~3.1 mm granular crystal bump (fades under refrozen glaze).
    let coarse_str_raw = map_range(
        &mut g,
        [
            0.0,
            1.0,
            (0.20 * grain).clamp(0.0, 1.0),
            (0.12 * grain).clamp(0.0, 1.0),
        ],
    )?;
    shader::link(&mut g, packed, "result", coarse_str_raw, "value")?;
    let coarse_str = math2(&mut g, "multiply")?;
    shader::link(&mut g, coarse_str_raw, "result", coarse_str, "value1")?;
    shader::link(&mut g, glaze_inv, "result", coarse_str, "value2")?;
    let b_coarse = shader::add(&mut g, "bump")?;
    shader::link(&mut g, coarse_str, "value", b_coarse, "strength")?;
    shader::set(&mut g, b_coarse, "distance", F32(0.0010))?;
    shader::link(&mut g, coarse_vor, "distance", b_coarse, "height")?;
    shader::link(&mut g, b2, "normal", b_coarse, "normal")?;

    // Fine 1.1 mm Voronoi crystal-facet bump: always on for dry snow too,
    // scaled to physical sub-millimetre relief so normals stay above the
    // geometric horizon (no diffuse darkening); wet/stained snow is rougher.
    let dry_grain_str = map_range(
        &mut g,
        [
            0.0,
            1.0,
            (0.28 * grain).clamp(0.0, 1.0),
            (0.20 * grain).clamp(0.0, 1.0),
        ],
    )?;
    shader::link(&mut g, packed, "result", dry_grain_str, "value")?;
    let wet_grain_str = map_range(&mut g, [0.04, 0.55, 0.0, (0.65 * grain).clamp(0.0, 1.0)])?;
    shader::link(&mut g, wet_or_stain, "value", wet_grain_str, "value")?;
    let grain_bump_max = math2(&mut g, "maximum")?;
    shader::link(&mut g, dry_grain_str, "result", grain_bump_max, "value1")?;
    shader::link(&mut g, wet_grain_str, "result", grain_bump_max, "value2")?;
    let grain_bump_str = math2(&mut g, "multiply")?;
    shader::link(&mut g, grain_bump_max, "value", grain_bump_str, "value1")?;
    shader::link(&mut g, glaze_inv, "result", grain_bump_str, "value2")?;
    let b3 = shader::add(&mut g, "bump")?;
    shader::link(&mut g, grain_bump_str, "value", b3, "strength")?;
    shader::set(&mut g, b3, "distance", F32(0.00055))?;
    shader::link(&mut g, grain_vor, "distance", b3, "height")?;
    shader::link(&mut g, b_coarse, "normal", b3, "normal")?;

    let pit_bump_raw = map_range(&mut g, [0.05, 0.60, 0.0, 0.75])?;
    shader::link(&mut g, wet_or_stain, "value", pit_bump_raw, "value")?;
    let pit_bump_str = math2(&mut g, "multiply")?;
    shader::link(&mut g, pit_bump_raw, "result", pit_bump_str, "value1")?;
    shader::link(&mut g, glaze_inv, "result", pit_bump_str, "value2")?;
    let b4 = shader::add(&mut g, "bump")?;
    shader::link(&mut g, pit_bump_str, "value", b4, "strength")?;
    shader::set(&mut g, b4, "distance", F32(0.0030))?;
    shader::link(&mut g, slush_noise, "fac", b4, "height")?;
    shader::link(&mut g, b3, "normal", b4, "normal")?;

    // Optional road-grit micro-bump (strength 0 when `snow_grit` is absent).
    let grit_bump_str = map_range(&mut g, [0.0, 1.0, 0.0, 0.95])?;
    shader::link(&mut g, grit, "result", grit_bump_str, "value")?;
    let b5 = shader::add(&mut g, "bump")?;
    shader::link(&mut g, grit_bump_str, "result", b5, "strength")?;
    shader::set(&mut g, b5, "distance", F32(0.0045))?;
    shader::link(&mut g, grain_vor, "distance", b5, "height")?;
    shader::link(&mut g, b4, "normal", b5, "normal")?;

    // Separate grain-broken Coat Normal so saturated slush glints on individual
    // ice grains (never a flat plastic sheet!), while glaze (G=1) is smooth ice.
    let coat_bump_str = map_range(&mut g, [0.0, 1.0, 0.90, 0.0])?;
    shader::link(&mut g, glaze_sep, "r", coat_bump_str, "value")?;
    let b_coat = shader::add(&mut g, "bump")?;
    shader::link(&mut g, coat_bump_str, "result", b_coat, "strength")?;
    shader::set(&mut g, b_coat, "distance", F32(0.0024))?;
    shader::link(&mut g, grain_vor, "distance", b_coat, "height")?;

    // Stage 1: Clear-water refractive-index-matching darkening (n_ice=1.31,
    // n_water=1.333 vs air 1.0 -> cool slate-blue wet granular snow).
    // Suppress cold slate-blue darkening wherever un-jittered pigment is
    // present so warm/crimson capillary rims blend against bright white snow
    // into a soft translucent tinted halo instead of cancelling into grey grains.
    let wet_dark_raw = map_range(&mut g, [0.0, 0.62, 0.0, 0.88])?;
    shader::link(&mut g, wet_eff, "value", wet_dark_raw, "value")?;
    let clear_wet_mask = map_range(&mut g, [0.002, 0.06, 1.0, 0.0])?;
    shader::link(&mut g, stain_safe, "value", clear_wet_mask, "value")?;
    let wet_dark_fac = math2(&mut g, "multiply")?;
    shader::link(&mut g, wet_dark_raw, "result", wet_dark_fac, "value1")?;
    shader::link(&mut g, clear_wet_mask, "result", wet_dark_fac, "value2")?;
    let wet_color = mix_c(&mut g, "mix")?;
    shader::link(&mut g, wet_dark_fac, "value", wet_color, "fac")?;
    shader::link(&mut g, color, "vector", wet_color, "color1")?;
    shader::set(&mut g, wet_color, "color2", F3([0.16, 0.21, 0.29]))?;

    // Stage 2: Beer-Lambert / Kubelka-Munk pigment staining:
    // bright translucent diluted capillary rim (2x, clamped in mix_c) ->
    // saturated pigment body -> deep concentrated slush (0.24x).
    let rim_stain = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, rim_stain, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, stain, "color", rim_stain, "vector1")?;
    shader::set(&mut g, rim_stain, "scale", F32(2.0))?;
    let rim_fac = map_range(&mut g, [0.04, 0.32, 0.0, 1.0])?;
    shader::link(&mut g, stain_eff, "value", rim_fac, "value")?;
    let mid_stain = mix_c(&mut g, "mix")?;
    shader::link(&mut g, rim_fac, "result", mid_stain, "fac")?;
    shader::link(&mut g, rim_stain, "vector", mid_stain, "color1")?;
    shader::link(&mut g, stain, "color", mid_stain, "color2")?;

    let deep_stain = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, deep_stain, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, stain, "color", deep_stain, "vector1")?;
    shader::set(&mut g, deep_stain, "scale", F32(0.24))?;
    let sat_fac = map_range(&mut g, [0.32, 0.90, 0.0, 1.0])?;
    shader::link(&mut g, stain_eff, "value", sat_fac, "value")?;
    let stain_albedo = mix_c(&mut g, "mix")?;
    shader::link(&mut g, sat_fac, "result", stain_albedo, "fac")?;
    shader::link(&mut g, mid_stain, "color", stain_albedo, "color1")?;
    shader::link(&mut g, deep_stain, "vector", stain_albedo, "color2")?;

    // Organic fractal grain-level shading (brighter ruby crystal crests, deeper
    // soaked pore crevices — zero circular polka dots!).
    let grain_shade = map_range(&mut g, [0.28, 0.72, 0.58, 1.38])?;
    shader::link(&mut g, slush_noise, "fac", grain_shade, "value")?;
    let stain_grained = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, stain_grained, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, stain_albedo, "color", stain_grained, "vector1")?;
    shader::link(&mut g, grain_shade, "result", stain_grained, "scale")?;

    // Blend smoothly from snow into translucent tinted rim and saturated stain.
    let albedo_fac = map_range(&mut g, [0.004, 0.30, 0.0, 0.98])?;
    shader::link(&mut g, stain_eff, "value", albedo_fac, "value")?;
    let stained_color = mix_c(&mut g, "mix")?;
    shader::link(&mut g, albedo_fac, "result", stained_color, "fac")?;
    shader::link(&mut g, wet_color, "color", stained_color, "color1")?;
    shader::link(&mut g, stain_grained, "vector", stained_color, "color2")?;

    // Stage 3: Optional speckled road-grit / dirt darkening (`snow_grit`, 0 when absent).
    let grit_speck = map_range(&mut g, [0.25, 0.72, 0.45, 1.15])?;
    shader::link(&mut g, fine, "fac", grit_speck, "value")?;
    let grit_raw = math2(&mut g, "multiply")?;
    shader::link(&mut g, grit, "result", grit_raw, "value1")?;
    shader::link(&mut g, grit_speck, "result", grit_raw, "value2")?;
    let grit_dark_fac = map_range(&mut g, [0.0, 1.0, 0.0, 0.92])?;
    shader::link(&mut g, grit_raw, "value", grit_dark_fac, "value")?;
    let final_color = mix_c(&mut g, "mix")?;
    shader::link(&mut g, grit_dark_fac, "result", final_color, "fac")?;
    shader::link(&mut g, stained_color, "color", final_color, "color1")?;
    shader::set(&mut g, final_color, "color2", F3(r::GRIT_COLOR))?;

    // Roughness: unsaturated wet/stained snow (S_w < 0.70) stays MATTE-TO-DAMP
    // (0.62..0.82); only saturated slush (S_w >= 0.70) drops to ~0.34 with
    // per-grain Voronoi variation; refrozen glaze drops to smooth ice.
    let damp_rough = map_range(&mut g, [0.0, 0.68, 1.0, 0.86])?;
    shader::link(&mut g, wet_eff, "value", damp_rough, "value")?;
    let slush_rough = map_range(&mut g, [0.68, 0.96, 1.0, 0.52])?;
    shader::link(&mut g, wet_eff, "value", slush_rough, "value")?;
    let rough_mul = math2(&mut g, "multiply")?;
    shader::link(&mut g, damp_rough, "result", rough_mul, "value1")?;
    shader::link(&mut g, slush_rough, "result", rough_mul, "value2")?;
    let rough_wet = math2(&mut g, "multiply")?;
    shader::link(&mut g, rough, "result", rough_wet, "value1")?;
    shader::link(&mut g, rough_mul, "value", rough_wet, "value2")?;
    // Always-on crystal-facet roughness dip driven by grain_vor.distance:
    // tiny crystal centers dip toward 0.18 while most of the surface stays
    // crisp matte (0.85..0.92).
    let grain_r_var = map_range(&mut g, [0.02, 0.22, -0.62, 0.06])?;
    shader::link(&mut g, grain_vor, "distance", grain_r_var, "value")?;
    let rough_grained = math2(&mut g, "add")?;
    shader::link(&mut g, rough_wet, "value", rough_grained, "value1")?;
    shader::link(&mut g, grain_r_var, "result", rough_grained, "value2")?;
    let grit_rough_add = map_range(&mut g, [0.0, 1.0, 0.0, 0.18])?;
    shader::link(&mut g, grit, "result", grit_rough_add, "value")?;
    let rough_with_grit = math2(&mut g, "add")?;
    shader::link(&mut g, rough_grained, "value", rough_with_grit, "value1")?;
    shader::link(&mut g, grit_rough_add, "result", rough_with_grit, "value2")?;
    let final_rough = map_range(&mut g, [0.18, 0.94, 0.18, 0.94])?;
    shader::link(&mut g, rough_with_grit, "value", final_rough, "value")?;

    // Coat Weight: STRICTLY 0.0 for all unsaturated snow (S_w < 0.68)!
    // Subtle grain-broken wet glint on saturated slush (S_w >= 0.68);
    // hard crisp clearcoat on refrozen ice glaze (G > 0).
    let slush_coat_base = map_range(&mut g, [0.68, 0.95, 0.0, 0.28])?;
    shader::link(&mut g, wet_base, "value", slush_coat_base, "value")?;
    let grain_crest = map_range(&mut g, [0.05, 0.48, 1.0, 0.15])?;
    shader::link(&mut g, grain_vor, "distance", grain_crest, "value")?;
    let slush_coat = math2(&mut g, "multiply")?;
    shader::link(&mut g, slush_coat_base, "result", slush_coat, "value1")?;
    shader::link(&mut g, grain_crest, "result", slush_coat, "value2")?;
    let glaze_coat = map_range(&mut g, [0.02, 0.70, 0.0, 0.92])?;
    shader::link(&mut g, glaze_sep, "r", glaze_coat, "value")?;
    let final_coat = math2(&mut g, "maximum")?;
    shader::link(&mut g, slush_coat, "value", final_coat, "value1")?;
    shader::link(&mut g, glaze_coat, "result", final_coat, "value2")?;
    let coat_rough = map_range(&mut g, [0.0, 0.70, 0.20, 0.035])?;
    shader::link(&mut g, glaze_sep, "r", coat_rough, "value")?;

    // Subsurface scattering: icy-blue for dry & clear-water wet snow; shifts to
    // pigment-tinted short-MFP SSS ONLY when stained (no red tint on clear water!).
    let stain_sss_scaled = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, stain_sss_scaled, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, stain, "color", stain_sss_scaled, "vector1")?;
    shader::set(&mut g, stain_sss_scaled, "scale", F32(2.2))?;
    let stain_sss = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, stain_sss, "math_type", Enum("add".into()))?;
    shader::link(&mut g, stain_sss_scaled, "vector", stain_sss, "vector1")?;
    shader::set(&mut g, stain_sss, "vector2", F3([0.02, 0.02, 0.02]))?;
    let sss_fac = map_range(&mut g, [0.01, 0.25, 0.0, 1.0])?;
    shader::link(&mut g, stain_safe, "value", sss_fac, "value")?;
    let final_sss = mix_c(&mut g, "mix")?;
    shader::link(&mut g, sss_fac, "result", final_sss, "fac")?;
    shader::set(&mut g, final_sss, "color1", F3(r::SUBSURFACE_RADIUS))?;
    shader::link(&mut g, stain_sss, "vector", final_sss, "color2")?;

    let surface_mask = math2(&mut g, "maximum")?;
    shader::link(&mut g, wet_or_stain, "value", surface_mask, "value1")?;
    shader::link(&mut g, grit, "result", surface_mask, "value2")?;

    // Gate Random-Walk SSS by local exposure/thinness (`snow_state.a`, 0 on
    // bulk snow and -> 1 on sparse/thin edges and small clods) so random-walk
    // rays cannot exit a shadowed backface against a dark collider and turn
    // thin rims gray, and by Light Path -> Is Camera Ray for fast bounces.
    // Wet/stained bulk snow tapers to ~0.22 SSS at full saturation.
    let light_path = shader::add(&mut g, "light_path")?;
    let wet_sss_damp = map_range(&mut g, [0.0, 0.85, 0.0, 0.75])?;
    shader::link(&mut g, surface_mask, "value", wet_sss_damp, "value")?;
    let thin_sss_damp = map_range(&mut g, [0.18, 0.55, 0.0, 1.0])?;
    shader::link(&mut g, state, "alpha", thin_sss_damp, "value")?;
    let sss_damp = math2(&mut g, "maximum")?;
    shader::link(&mut g, wet_sss_damp, "result", sss_damp, "value1")?;
    shader::link(&mut g, thin_sss_damp, "result", sss_damp, "value2")?;
    let sss_weight = map_range(&mut g, [0.0, 1.0, r::SUBSURFACE_WEIGHT, 0.0])?;
    shader::link(&mut g, sss_damp, "value", sss_weight, "value")?;
    let sss_gated = math2(&mut g, "multiply")?;
    shader::link(&mut g, sss_weight, "result", sss_gated, "value1")?;
    shader::link(&mut g, light_path, "is_camera_ray", sss_gated, "value2")?;
    let depth_scale = map_range(&mut g, [0.05, 0.65, 1.0, 0.14])?;
    shader::link(&mut g, surface_mask, "value", depth_scale, "value")?;
    let final_depth = math2(&mut g, "multiply")?;
    shader::link(&mut g, depth, "result", final_depth, "value1")?;
    shader::link(&mut g, depth_scale, "result", final_depth, "value2")?;

    // Pore-state driven specular and sheen: dry powder stays matte (low
    // specular, soft dry sheen), compacted/wet snow gains crisp specular and
    // loses its downy sheen.
    let spec_base = math2(&mut g, "maximum")?;
    shader::link(&mut g, packed, "result", spec_base, "value1")?;
    shader::link(&mut g, wet_eff, "value", spec_base, "value2")?;
    let spec_level = map_range(&mut g, [0.0, 1.0, 0.25, 0.46])?;
    shader::link(&mut g, spec_base, "value", spec_level, "value")?;
    let sheen_base = math2(&mut g, "maximum")?;
    shader::link(&mut g, packed, "result", sheen_base, "value1")?;
    shader::link(&mut g, surface_mask, "value", sheen_base, "value2")?;
    let sheen_weight = map_range(&mut g, [0.0, 1.0, 0.35, 0.05])?;
    shader::link(&mut g, sheen_base, "value", sheen_weight, "value")?;

    shader::set(&mut g, 1, "ior", F32(r::IOR))?;
    shader::set(&mut g, 1, "coat_ior", F32(1.333))?;
    shader::set(&mut g, 1, "diffuse_roughness", F32(r::DIFFUSE_ROUGHNESS))?;
    shader::set(&mut g, 1, "subsurface_ior", F32(r::SUBSURFACE_IOR))?;
    shader::set(&mut g, 1, "subsurface_anisotropy", F32(r::SUBSURFACE_ANISOTROPY))?;
    shader::set(&mut g, 1, "sheen_roughness", F32(r::SHEEN_ROUGHNESS))?;
    shader::set(&mut g, 1, "sheen_tint", F3(r::SHEEN_TINT))?;
    shader::link(&mut g, spec_level, "result", 1, "specular_ior_level")?;
    shader::link(&mut g, sheen_weight, "result", 1, "sheen_weight")?;
    shader::link(&mut g, sss_gated, "value", 1, "subsurface_weight")?;
    shader::link(&mut g, final_color, "color", 1, "base_color")?;
    shader::link(&mut g, final_rough, "result", 1, "roughness")?;
    shader::link(&mut g, final_coat, "value", 1, "coat")?;
    shader::link(&mut g, coat_rough, "result", 1, "coat_roughness")?;
    shader::link(&mut g, b_coat, "normal", 1, "coat_normal")?;
    shader::link(&mut g, final_sss, "color", 1, "subsurface_radius")?;
    shader::link(&mut g, final_depth, "value", 1, "subsurface_scale")?;
    shader::link(&mut g, b5, "normal", 1, "normal")?;

    // Multi-scale distance-aware ice-crystal sparkle (near / mid / far) driven
    // by Camera Data -> View Distance so glints read cleanly at every range
    // without vanishing under OIDN. Combined via Add Shader (never Mix Shader)
    // so non-glinting tilted facets never turn into dark specks on the snow,
    // and gated to camera rays to stay firefly-free and energy-safe on bounces.
    let cam = shader::add(&mut g, "camera_info")?;
    let lit_bounds = [
        1.0 - sparkle,
        1.0 - sparkle + r::SPARKLE_WIDTH,
        r::SPARKLE_TO[0],
        r::SPARKLE_TO[1],
    ];
    let sparkle_band = |g: &mut MaterialGraph, scale: f32| -> Result<(u32, u32)> {
        let cells = shader::add(g, "voronoi_texture")?;
        shader::set(g, cells, "scale", F32(scale))?;
        shader::set(g, cells, "feature", Enum("f1".into()))?;
        shader::link(g, pos, "position", cells, "vector")?;
        let chance = shader::add(g, "separate_color")?;
        shader::link(g, cells, "color", chance, "color")?;
        let band_lit = map_range(g, lit_bounds)?;
        shader::link(g, chance, "b", band_lit, "value")?;
        Ok((cells, band_lit))
    };
    let (cells_near, lit_near) = sparkle_band(&mut g, r::VORONOI_SCALE)?;
    let (cells_mid, lit_mid) = sparkle_band(&mut g, r::VORONOI_SCALE_MID)?;
    let (cells_far, lit_far) = sparkle_band(&mut g, r::VORONOI_SCALE_FAR)?;

    let near_w = map_range(
        &mut g,
        [r::SPARKLE_MID_DIST[0], r::SPARKLE_MID_DIST[1], 1.0, 0.0],
    )?;
    shader::link(&mut g, cam, "view_distance", near_w, "value")?;
    let mid_in = map_range(
        &mut g,
        [r::SPARKLE_MID_DIST[0], r::SPARKLE_MID_DIST[1], 0.0, 1.0],
    )?;
    shader::link(&mut g, cam, "view_distance", mid_in, "value")?;
    let mid_out = map_range(
        &mut g,
        [r::SPARKLE_FAR_DIST[0], r::SPARKLE_FAR_DIST[1], 1.0, 0.0],
    )?;
    shader::link(&mut g, cam, "view_distance", mid_out, "value")?;
    let far_w = map_range(
        &mut g,
        [r::SPARKLE_FAR_DIST[0], r::SPARKLE_FAR_DIST[1], 0.0, 1.0],
    )?;
    shader::link(&mut g, cam, "view_distance", far_w, "value")?;
    let mid_w = math2(&mut g, "multiply")?;
    shader::link(&mut g, mid_in, "result", mid_w, "value1")?;
    shader::link(&mut g, mid_out, "result", mid_w, "value2")?;

    let lit_n = math2(&mut g, "multiply")?;
    shader::link(&mut g, lit_near, "result", lit_n, "value1")?;
    shader::link(&mut g, near_w, "result", lit_n, "value2")?;
    let lit_m = math2(&mut g, "multiply")?;
    shader::link(&mut g, lit_mid, "result", lit_m, "value1")?;
    shader::link(&mut g, mid_w, "value", lit_m, "value2")?;
    let lit_f = math2(&mut g, "multiply")?;
    shader::link(&mut g, lit_far, "result", lit_f, "value1")?;
    shader::link(&mut g, far_w, "result", lit_f, "value2")?;
    let lit_nm = math2(&mut g, "maximum")?;
    shader::link(&mut g, lit_n, "value", lit_nm, "value1")?;
    shader::link(&mut g, lit_m, "value", lit_nm, "value2")?;
    let lit = math2(&mut g, "maximum")?;
    shader::link(&mut g, lit_nm, "value", lit, "value1")?;
    shader::link(&mut g, lit_f, "value", lit, "value2")?;

    let cell_nm = mix_c(&mut g, "mix")?;
    shader::link(&mut g, mid_in, "result", cell_nm, "fac")?;
    shader::link(&mut g, cells_near, "color", cell_nm, "color1")?;
    shader::link(&mut g, cells_mid, "color", cell_nm, "color2")?;
    let cell_color = mix_c(&mut g, "mix")?;
    shader::link(&mut g, far_w, "result", cell_color, "fac")?;
    shader::link(&mut g, cell_nm, "color", cell_color, "color1")?;
    shader::link(&mut g, cells_far, "color", cell_color, "color2")?;

    let tilt = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, tilt, "math_type", Enum("subtract".into()))?;
    shader::link(&mut g, cell_color, "color", tilt, "vector1")?;
    shader::set(&mut g, tilt, "vector2", F3(r::TILT_CENTER))?;
    let wide = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, wide, "math_type", Enum("scale".into()))?;
    shader::link(&mut g, tilt, "vector", wide, "vector1")?;
    shader::set(&mut g, wide, "scale", F32(r::FACET_SCALE))?;
    let facing = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, facing, "math_type", Enum("add".into()))?;
    shader::link(&mut g, wide, "vector", facing, "vector1")?;
    shader::link(&mut g, pos, "normal", facing, "vector2")?;
    let facet = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, facet, "math_type", Enum("normalize".into()))?;
    shader::link(&mut g, facing, "vector", facet, "vector1")?;

    let dry_sparkle = map_range(&mut g, [0.0, 0.35, 1.0, 0.0])?;
    shader::link(&mut g, surface_mask, "value", dry_sparkle, "value")?;
    let slush_glint = map_range(&mut g, [0.68, 0.95, 0.0, 0.65])?;
    shader::link(&mut g, wet_base, "value", slush_glint, "value")?;
    let sparkle_mask = math2(&mut g, "maximum")?;
    shader::link(&mut g, dry_sparkle, "result", sparkle_mask, "value1")?;
    shader::link(&mut g, slush_glint, "result", sparkle_mask, "value2")?;
    let final_lit = math2(&mut g, "multiply")?;
    shader::link(&mut g, lit, "value", final_lit, "value1")?;
    shader::link(&mut g, sparkle_mask, "value", final_lit, "value2")?;
    let final_lit_cam = math2(&mut g, "multiply")?;
    shader::link(&mut g, final_lit, "value", final_lit_cam, "value1")?;
    shader::link(&mut g, light_path, "is_camera_ray", final_lit_cam, "value2")?;

    let mirror_color = shader::add(&mut g, "vector_math")?;
    shader::set(&mut g, mirror_color, "math_type", Enum("scale".into()))?;
    shader::set(&mut g, mirror_color, "vector1", F3(r::MIRROR_COLOR))?;
    shader::link(&mut g, final_lit_cam, "value", mirror_color, "scale")?;
    let mirror = shader::add(&mut g, "glossy_bsdf")?;
    shader::link(&mut g, mirror_color, "vector", mirror, "color")?;
    shader::set(&mut g, mirror, "roughness", F32(r::MIRROR_ROUGHNESS))?;
    shader::link(&mut g, facet, "vector", mirror, "normal")?;
    let add = shader::add(&mut g, "add_shader")?;
    shader::link(&mut g, 1, "BSDF", add, "closure1")?;
    shader::link(&mut g, mirror, "BSDF", add, "closure2")?;
    shader::link(&mut g, add, "closure", 0, "surface")?;
    Ok(g)
}

pub(crate) fn snow_material_graph(d: &mut Document) -> Result<MaterialGraph> {
    built_snow_graph(d, snow_recipe::GRAIN, snow_recipe::SPARKLE)
}

fn built_flake_graph() -> Result<MaterialGraph> {
    use ba_scene_graph::MaterialGraph;
    use ba_scene_graph::shader::Value::*;
    use snow_recipe as r;
    let mut g = MaterialGraph::principled(r::FLAKE_COLOR);
    shader::set(&mut g, 1, "roughness", F32(r::FLAKE_ROUGHNESS))?;
    shader::set(&mut g, 1, "transmission", F32(r::FLAKE_TRANSMISSION))?;
    shader::set(&mut g, 1, "ior", F32(r::FLAKE_IOR))?;
    shader::set(&mut g, 1, "specular_ior_level", F32(r::FLAKE_SPECULAR))?;
    shader::set(&mut g, 1, "diffuse_roughness", F32(r::FLAKE_DIFFUSE_ROUGHNESS))?;
    shader::set(&mut g, 1, "sheen_weight", F32(r::FLAKE_SHEEN))?;
    Ok(g)
}

/// Lightweight matte dry-frost material for tiny clinging snow beads: no
/// random-walk subsurface scattering (which leaks blue on millimetre points).
pub(crate) fn cling_material_graph() -> Result<MaterialGraph> {
    use ba_scene_graph::MaterialGraph;
    use ba_scene_graph::shader::Value::*;
    use snow_recipe as r;
    let mut g = MaterialGraph::principled(r::CLING_COLOR);
    let pos = shader::add(&mut g, "geometry")?;
    let grain = shader::add(&mut g, "noise_texture")?;
    shader::set(&mut g, grain, "scale", F32(r::CLING_GRAIN_SCALE))?;
    shader::set(&mut g, grain, "detail", F32(3.0))?;
    shader::set(&mut g, grain, "roughness", F32(0.5))?;
    shader::link(&mut g, pos, "position", grain, "vector")?;
    let bump = shader::add(&mut g, "bump")?;
    shader::set(&mut g, bump, "strength", F32(r::CLING_BUMP[0]))?;
    shader::set(&mut g, bump, "distance", F32(r::CLING_BUMP[1]))?;
    shader::link(&mut g, grain, "fac", bump, "height")?;
    shader::link(&mut g, bump, "normal", 1, "normal")?;
    shader::set(&mut g, 1, "roughness", F32(r::CLING_ROUGHNESS))?;
    shader::set(&mut g, 1, "diffuse_roughness", F32(r::CLING_DIFFUSE_ROUGHNESS))?;
    shader::set(&mut g, 1, "specular_ior_level", F32(r::CLING_SPECULAR))?;
    shader::set(&mut g, 1, "sheen_weight", F32(r::CLING_SHEEN))?;
    shader::set(&mut g, 1, "sheen_roughness", F32(r::CLING_SHEEN_ROUGHNESS))?;
    shader::set(&mut g, 1, "sheen_tint", F3(r::SHEEN_TINT))?;
    shader::set(&mut g, 1, "ior", F32(r::IOR))?;
    shader::set(&mut g, 1, "subsurface_weight", F32(0.0))?;
    Ok(g)
}

/// Idempotency marker stored on the outer `ShaderNodeMixShader` label of any
/// material wrapped by Baku's universal snow-contact shader.
pub const SNOW_CONTACT_MARKER: &str = "baku_snow_contact";

/// Returns `true` for built-in snow materials that already shade `snow_pack`,
/// `snow_wet`, and `snow_stain` directly and must never be wrapped.
pub fn is_builtin_snow_material(name: &str) -> bool {
    const PREFIXES: [&str; 5] = [
        snow_recipe::SNOW_MATERIAL,
        snow_recipe::CLING_MATERIAL,
        snow_recipe::FLAKE_MATERIAL,
        "Snow.Powder",
        "BA Snow",
    ];
    PREFIXES.iter().any(|&base| {
        name == base
            || name
                .strip_prefix(base)
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PrincipledDampPins {
    pub base_color_mul: u32,
    pub rough_mul: u32,
    pub coat_max: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SnowContactPins {
    pub outer_gate: u32,
    pub frosted_mix: u32,
    pub principled: Option<PrincipledDampPins>,
    pub closure_damp: Option<u32>,
}

/// Append the universal snow-contact shading nodes into `g` and return the
/// splice pins to connect against the existing surface root.
///
/// When `snow_pack == 0 && snow_wet == 0`, `outer_gate` receives `fac == 0.0`
/// (from `max(pack, wet) > 0.0`) so the underlying closure is left untouched
/// and the snow/AO branch is skipped.
fn append_snow_contact_layer(
    g: &mut MaterialGraph,
    is_principled: bool,
) -> Result<SnowContactPins> {
    use ba_scene_graph::shader::Value::*;
    use snow_recipe as r;

    let map_range = |g: &mut MaterialGraph, range: [f32; 4]| -> Result<u32> {
        let id = shader::add(g, "map_range")?;
        shader::set(g, id, "from_min", F32(range[0]))?;
        shader::set(g, id, "from_max", F32(range[1]))?;
        shader::set(g, id, "to_min", F32(range[2]))?;
        shader::set(g, id, "to_max", F32(range[3]))?;
        shader::set(g, id, "clamp", Bool(true))?;
        Ok(id)
    };
    let math2 = |g: &mut MaterialGraph, op: &str| -> Result<u32> {
        let id = shader::add(g, "math")?;
        shader::set(g, id, "math_type", Enum(op.into()))?;
        Ok(id)
    };
    let vmath = |g: &mut MaterialGraph, op: &str| -> Result<u32> {
        let id = shader::add(g, "vector_math")?;
        shader::set(g, id, "math_type", Enum(op.into()))?;
        Ok(id)
    };
    let attr = |g: &mut MaterialGraph, name: &str| -> Result<u32> {
        let id = shader::add(g, "attribute")?;
        shader::set(g, id, "attribute", Str(name.into()))?;
        shader::set(g, id, "missing", F3([0.0, 0.0, 0.0]))?;
        shader::set(g, id, "missing_alpha", F32(0.0))?;
        Ok(id)
    };
    let noise3 = |g: &mut MaterialGraph, pos: u32, params: [f32; 3]| -> Result<u32> {
        let id = shader::add(g, "noise_texture")?;
        shader::set(g, id, "scale", F32(params[0]))?;
        shader::set(g, id, "detail", F32(params[1]))?;
        shader::set(g, id, "roughness", F32(params[2]))?;
        shader::link(g, pos, "position", id, "vector")?;
        Ok(id)
    };

    // Per-vertex contact attributes (strictly zero when absent).
    let pack_attr = attr(g, "snow_pack")?;
    let wet_attr = attr(g, "snow_wet")?;
    let stain_attr = attr(g, "snow_stain")?;

    let pack = map_range(g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(g, pack_attr, "fac", pack, "value")?;
    let wet = map_range(g, [0.0, 1.0, 0.0, 1.0])?;
    shader::link(g, wet_attr, "fac", wet, "value")?;

    // Exact zero-contact gate: 0.0 when snow_pack == 0 && snow_wet == 0.
    let contact_any = math2(g, "maximum")?;
    shader::link(g, pack, "result", contact_any, "value1")?;
    shader::link(g, wet, "result", contact_any, "value2")?;
    let contact_gate = math2(g, "greater_than")?;
    shader::link(g, contact_any, "value", contact_gate, "value1")?;
    shader::set(g, contact_gate, "value2", F32(0.0))?;

    // Fail-safe stain guard: length(stain.color) == 0 forces 0 even if a
    // backend defaults missing attribute alpha to 1.0.
    let stain_len = vmath(g, "length")?;
    shader::link(g, stain_attr, "color", stain_len, "vector1")?;
    let stain_present = map_range(g, [0.005, 0.03, 0.0, 1.0])?;
    shader::link(g, stain_len, "value", stain_present, "value")?;
    let stain_safe = math2(g, "multiply")?;
    shader::set(g, stain_safe, "use_clamp", Bool(true))?;
    shader::link(g, stain_attr, "alpha", stain_safe, "value1")?;
    shader::link(g, stain_present, "result", stain_safe, "value2")?;

    // Wetness + subtle wicking halo around packed snow (0.0 when clean).
    let wick = map_range(g, [0.0, 0.35, 0.0, 0.45])?;
    shader::link(g, pack, "result", wick, "value")?;
    let wet_eff = math2(g, "maximum")?;
    shader::link(g, wet, "result", wet_eff, "value1")?;
    shader::link(g, wick, "result", wet_eff, "value2")?;

    // World-space multi-scale 3D noise + local AO cavity + upward-normal bias.
    let geom = shader::add(g, "geometry")?;
    let macro_noise = noise3(g, geom, [26.0, 4.0, 0.60])?;
    let clod_noise = noise3(g, geom, r::CLOD_NOISE)?;
    let fine_noise = noise3(g, geom, r::FINE_NOISE)?;

    let macro_w = math2(g, "multiply")?;
    shader::link(g, macro_noise, "fac", macro_w, "value1")?;
    shader::set(g, macro_w, "value2", F32(0.65))?;
    let fine_w = math2(g, "multiply")?;
    shader::link(g, fine_noise, "fac", fine_w, "value1")?;
    shader::set(g, fine_w, "value2", F32(0.35))?;
    let patch_mix = math2(g, "add")?;
    shader::link(g, macro_w, "value", patch_mix, "value1")?;
    shader::link(g, fine_w, "value", patch_mix, "value2")?;
    let patch_jitter = map_range(g, [0.25, 0.75, -0.28, 0.28])?;
    shader::link(g, patch_mix, "value", patch_jitter, "value")?;

    let ao = shader::add(g, "ambient_occlusion")?;
    shader::set(g, ao, "distance", F32(0.04))?;
    shader::set(g, ao, "samples", I32(4))?;
    shader::set(g, ao, "only_local", Bool(true))?;
    let cavity = map_range(g, [0.25, 0.95, 0.22, 0.0])?;
    shader::link(g, ao, "ao", cavity, "value")?;

    let up_dot = vmath(g, "dot_product")?;
    shader::link(g, geom, "normal", up_dot, "vector1")?;
    shader::set(g, up_dot, "vector2", F3([0.0, 0.0, 1.0]))?;
    let up_bias = map_range(g, [-0.6, 0.8, -0.10, 0.14])?;
    shader::link(g, up_dot, "value", up_bias, "value")?;

    let bias_a = math2(g, "add")?;
    shader::link(g, pack, "result", bias_a, "value1")?;
    shader::link(g, patch_jitter, "result", bias_a, "value2")?;
    let bias_b = math2(g, "add")?;
    shader::link(g, cavity, "result", bias_b, "value1")?;
    shader::link(g, up_bias, "result", bias_b, "value2")?;
    let pack_biased = math2(g, "add")?;
    shader::link(g, bias_a, "value", pack_biased, "value1")?;
    shader::link(g, bias_b, "value", pack_biased, "value2")?;

    let raw_mask = map_range(g, [0.24, 0.52, 0.0, 1.0])?;
    shader::link(g, pack_biased, "value", raw_mask, "value")?;
    // Envelope keeps snow_mask strictly 0 when snow_pack == 0 (even in creases).
    let pack_env = map_range(g, [0.0, 0.12, 0.0, 1.0])?;
    shader::link(g, pack, "result", pack_env, "value")?;
    let snow_mask = math2(g, "multiply")?;
    shader::link(g, raw_mask, "result", snow_mask, "value1")?;
    shader::link(g, pack_env, "result", snow_mask, "value2")?;

    // Bright matte granular packed snow matching Snow.Look's physical optics.
    let c0 = r::TINT_COLORS[0];
    let c2 = r::TINT_COLORS[2];
    let snow_tint = shader::add(g, "mix")?;
    shader::set(g, snow_tint, "mix_type", Enum("mix".into()))?;
    shader::set(g, snow_tint, "use_clamp", Bool(true))?;
    shader::set(g, snow_tint, "color1", F3([c0[0], c0[1], c0[2]]))?;
    shader::set(g, snow_tint, "color2", F3([c2[0], c2[1], c2[2]]))?;
    shader::link(g, pack, "result", snow_tint, "fac")?;

    let snow_wet_fac = map_range(g, r::WET_STATE_RANGE)?;
    shader::link(g, wet, "result", snow_wet_fac, "value")?;
    let snow_wet_scale = map_range(g, [0.0, 1.0, 1.0, 0.78])?;
    shader::link(g, snow_wet_fac, "result", snow_wet_scale, "value")?;
    let snow_damp_col = vmath(g, "scale")?;
    shader::link(g, snow_tint, "color", snow_damp_col, "vector1")?;
    shader::link(g, snow_wet_scale, "result", snow_damp_col, "scale")?;

    // Gate stain tint linearly with alpha so interpolated boundaries fade
    // cleanly into white snow instead of dipping through a dark premul edge.
    let stain_fac = map_range(g, [0.0, 0.85, 0.0, 0.95])?;
    shader::link(g, stain_safe, "value", stain_fac, "value")?;
    let snow_col = shader::add(g, "mix")?;
    shader::set(g, snow_col, "mix_type", Enum("mix".into()))?;
    shader::set(g, snow_col, "use_clamp", Bool(true))?;
    shader::link(g, stain_fac, "result", snow_col, "fac")?;
    shader::link(g, snow_damp_col, "vector", snow_col, "color1")?;
    shader::link(g, stain_attr, "color", snow_col, "color2")?;

    let snow_dry_rough = map_range(g, [0.0, 1.0, 0.89, 0.83])?;
    shader::link(g, pack, "result", snow_dry_rough, "value")?;
    let snow_wet_rough = map_range(g, [0.0, 1.0, 1.0, 0.68])?;
    shader::link(g, snow_wet_fac, "result", snow_wet_rough, "value")?;
    let snow_rough = math2(g, "multiply")?;
    shader::link(g, snow_dry_rough, "result", snow_rough, "value1")?;
    shader::link(g, snow_wet_rough, "result", snow_rough, "value2")?;

    // Crisp clod + micro-grain bump (strengths strictly <= 1.0 for Cycles 5.3).
    let b_clod = shader::add(g, "bump")?;
    shader::set(g, b_clod, "strength", F32(0.45))?;
    shader::set(g, b_clod, "distance", F32(r::CLOD_BUMP[2]))?;
    shader::link(g, clod_noise, "fac", b_clod, "height")?;
    let b_fine = shader::add(g, "bump")?;
    shader::set(g, b_fine, "strength", F32(0.50))?;
    shader::set(g, b_fine, "distance", F32(r::FINE_BUMP[2]))?;
    shader::link(g, fine_noise, "fac", b_fine, "height")?;
    shader::link(g, b_clod, "normal", b_fine, "normal")?;

    // Dampen downy white sheen and dry-crystal sparkle when wet or stained,
    // matching Snow.Look so pigmented snow stays rich instead of chalky/glittery.
    let wet_or_stain = math2(g, "maximum")?;
    shader::link(g, snow_wet_fac, "result", wet_or_stain, "value1")?;
    shader::link(g, stain_safe, "value", wet_or_stain, "value2")?;
    let sheen_w = map_range(g, [0.0, 0.6, 0.35, 0.04])?;
    shader::link(g, wet_or_stain, "value", sheen_w, "value")?;

    let snow_bsdf = shader::add(g, "principled_bsdf")?;
    shader::set(g, snow_bsdf, "ior", F32(r::IOR))?;
    shader::set(g, snow_bsdf, "coat_ior", F32(1.333))?;
    shader::set(g, snow_bsdf, "specular_ior_level", F32(r::SPECULAR))?;
    shader::set(g, snow_bsdf, "diffuse_roughness", F32(r::DIFFUSE_ROUGHNESS))?;
    shader::link(g, sheen_w, "result", snow_bsdf, "sheen_weight")?;
    shader::set(g, snow_bsdf, "sheen_roughness", F32(r::SHEEN_ROUGHNESS))?;
    shader::set(g, snow_bsdf, "sheen_tint", F3(r::SHEEN_TINT))?;
    shader::set(g, snow_bsdf, "subsurface_weight", F32(0.0))?;
    shader::link(g, snow_col, "color", snow_bsdf, "base_color")?;
    shader::link(g, snow_rough, "value", snow_bsdf, "roughness")?;
    shader::link(g, b_fine, "normal", snow_bsdf, "normal")?;

    // Sparse camera-ray-gated additive Voronoi ice-crystal sparkle (dry snow).
    let cells = shader::add(g, "voronoi_texture")?;
    shader::set(g, cells, "scale", F32(480.0))?;
    shader::set(g, cells, "feature", Enum("f1".into()))?;
    shader::link(g, geom, "position", cells, "vector")?;
    let chance = shader::add(g, "separate_color")?;
    shader::link(g, cells, "color", chance, "color")?;
    let lit = map_range(
        g,
        [
            1.0 - r::SPARKLE,
            1.0 - r::SPARKLE + r::SPARKLE_WIDTH,
            r::SPARKLE_TO[0],
            r::SPARKLE_TO[1],
        ],
    )?;
    shader::link(g, chance, "b", lit, "value")?;
    let dry_sparkle = map_range(g, [0.0, 0.35, 1.0, 0.0])?;
    shader::link(g, wet_or_stain, "value", dry_sparkle, "value")?;
    let lit_dry = math2(g, "multiply")?;
    shader::link(g, lit, "result", lit_dry, "value1")?;
    shader::link(g, dry_sparkle, "result", lit_dry, "value2")?;
    let lp = shader::add(g, "light_path")?;
    let lit_cam = math2(g, "multiply")?;
    shader::link(g, lit_dry, "value", lit_cam, "value1")?;
    shader::link(g, lp, "is_camera_ray", lit_cam, "value2")?;
    let tilt = vmath(g, "subtract")?;
    shader::link(g, cells, "color", tilt, "vector1")?;
    shader::set(g, tilt, "vector2", F3(r::TILT_CENTER))?;
    let wide = vmath(g, "scale")?;
    shader::link(g, tilt, "vector", wide, "vector1")?;
    shader::set(g, wide, "scale", F32(r::FACET_SCALE))?;
    let facing = vmath(g, "add")?;
    shader::link(g, wide, "vector", facing, "vector1")?;
    shader::link(g, geom, "normal", facing, "vector2")?;
    let facet = vmath(g, "normalize")?;
    shader::link(g, facing, "vector", facet, "vector1")?;
    let mirror_col = vmath(g, "scale")?;
    shader::set(g, mirror_col, "vector1", F3(r::MIRROR_COLOR))?;
    shader::link(g, lit_cam, "value", mirror_col, "scale")?;
    let mirror = shader::add(g, "glossy_bsdf")?;
    shader::link(g, mirror_col, "vector", mirror, "color")?;
    shader::set(g, mirror, "roughness", F32(r::MIRROR_ROUGHNESS))?;
    shader::link(g, facet, "vector", mirror, "normal")?;
    let snow_closure = shader::add(g, "add_shader")?;
    shader::link(g, snow_bsdf, "BSDF", snow_closure, "closure1")?;
    shader::link(g, mirror, "BSDF", snow_closure, "closure2")?;

    let frosted_mix = shader::add(g, "mix_shader")?;
    shader::link(g, snow_mask, "value", frosted_mix, "fac")?;
    shader::link(g, snow_closure, "closure", frosted_mix, "closure2")?;

    let (principled, closure_damp) = if is_principled {
        // Direct Principled BSDF dampness modulation (exact identity at wet_eff == 0).
        let damp_scale = map_range(g, [0.0, 0.75, 1.0, 0.60])?;
        shader::link(g, wet_eff, "value", damp_scale, "value")?;
        let base_color_mul = vmath(g, "scale")?;
        shader::link(g, damp_scale, "result", base_color_mul, "scale")?;

        let rough_scale = map_range(g, [0.0, 1.0, 1.0, 0.68])?;
        shader::link(g, wet_eff, "value", rough_scale, "value")?;
        let rough_mul = math2(g, "multiply")?;
        shader::link(g, rough_scale, "result", rough_mul, "value2")?;

        let wet_coat = map_range(g, [0.12, 1.0, 0.0, 0.28])?;
        shader::link(g, wet_eff, "value", wet_coat, "value")?;
        let coat_max = math2(g, "maximum")?;
        shader::link(g, wet_coat, "result", coat_max, "value2")?;
        (
            Some(PrincipledDampPins {
                base_color_mul,
                rough_mul,
                coat_max,
            }),
            None,
        )
    } else {
        // Energy-conserving damp attenuation + subtle wet Fresnel coat (IOR 1.333)
        // for arbitrary non-Principled closure graphs (MixShader/Diffuse/Glossy/etc.).
        let damp_fac = map_range(g, [0.0, 0.75, 0.0, 0.38])?;
        shader::link(g, wet_eff, "value", damp_fac, "value")?;
        let damp_absorb = shader::add(g, "diffuse_bsdf")?;
        shader::set(g, damp_absorb, "color", F3([0.0, 0.0, 0.0]))?;
        shader::set(g, damp_absorb, "roughness", F32(1.0))?;
        let damp_mix = shader::add(g, "mix_shader")?;
        shader::link(g, damp_fac, "result", damp_mix, "fac")?;
        shader::link(g, damp_absorb, "BSDF", damp_mix, "closure2")?;

        let wet_fresnel = shader::add(g, "fresnel")?;
        shader::set(g, wet_fresnel, "IOR", F32(1.333))?;
        let wet_coat_w = map_range(g, [0.12, 1.0, 0.0, 0.35])?;
        shader::link(g, wet_eff, "value", wet_coat_w, "value")?;
        let wet_coat_fac = math2(g, "multiply")?;
        shader::link(g, wet_fresnel, "fac", wet_coat_fac, "value1")?;
        shader::link(g, wet_coat_w, "result", wet_coat_fac, "value2")?;
        let wet_glossy = shader::add(g, "glossy_bsdf")?;
        shader::set(g, wet_glossy, "color", F3([1.0, 1.0, 1.0]))?;
        shader::set(g, wet_glossy, "roughness", F32(0.12))?;
        let wet_coat_mix = shader::add(g, "mix_shader")?;
        shader::link(g, wet_coat_fac, "value", wet_coat_mix, "fac")?;
        shader::link(g, damp_mix, "closure", wet_coat_mix, "closure1")?;
        shader::link(g, wet_glossy, "BSDF", wet_coat_mix, "closure2")?;
        shader::link(g, wet_coat_mix, "closure", frosted_mix, "closure1")?;
        (None, Some(damp_mix))
    };

    let outer_gate = shader::add(g, "mix_shader")?;
    shader::link(g, contact_gate, "value", outer_gate, "fac")?;
    shader::link(g, frosted_mix, "closure", outer_gate, "closure2")?;

    Ok(SnowContactPins {
        outer_gate,
        frosted_mix,
        principled,
        closure_damp,
    })
}

pub(crate) fn build_snow_contact_fragment(
    is_principled: bool,
) -> Result<(MaterialGraph, SnowContactPins)> {
    let mut g = MaterialGraph {
        nodes: std::collections::BTreeMap::new(),
        links: Vec::new(),
    };
    let pins = append_snow_contact_layer(&mut g, is_principled)?;
    Ok((g, pins))
}

fn is_snow_attr_source(graph: &MaterialGraph, node_id: u32, expected: &str) -> bool {
    use ba_scene_graph::shader::Value::Str;
    let Some(node) = graph.nodes.get(&node_id) else {
        return false;
    };
    let target = if node.ty == "map_range" {
        let Some(link) = graph
            .links
            .iter()
            .find(|l| l.dst == node_id && l.inlet == "value")
        else {
            return false;
        };
        match graph.nodes.get(&link.src) {
            Some(src) => src,
            None => return false,
        }
    } else {
        node
    };
    if target.ty != "attribute" {
        return false;
    }
    matches!(
        target.params.get("attribute"),
        Some(Str(name)) if name.strip_prefix(".cycles.attr.").unwrap_or(name) == expected
    )
}

/// Returns `true` if `graph` already carries Baku's universal snow-contact
/// outer gate (or an explicit `baku_snow_contact` attribute marker).
pub fn has_snow_contact_shader(graph: &MaterialGraph) -> bool {
    use ba_scene_graph::shader::Value::{Enum, F32, Str};
    if graph.nodes.values().any(|n| {
        n.ty == "attribute"
            && matches!(n.params.get("attribute"), Some(Str(s)) if s == SNOW_CONTACT_MARKER)
    }) {
        return true;
    }
    let Some(surf) = graph
        .links
        .iter()
        .find(|l| l.dst == 0 && l.inlet == "surface")
    else {
        return false;
    };
    if !graph
        .nodes
        .get(&surf.src)
        .is_some_and(|n| n.ty == "mix_closure")
    {
        return false;
    }
    let Some(fac_link) = graph
        .links
        .iter()
        .find(|l| l.dst == surf.src && l.inlet == "fac")
    else {
        return false;
    };
    let Some(gt) = graph.nodes.get(&fac_link.src) else {
        return false;
    };
    if gt.ty != "math"
        || !matches!(gt.params.get("math_type"), Some(Enum(op)) if op == "greater_than")
        || gt.params.get("value2") != Some(&F32(0.0))
    {
        return false;
    }
    let Some(max_link) = graph
        .links
        .iter()
        .find(|l| l.dst == fac_link.src && l.inlet == "value1")
    else {
        return false;
    };
    let Some(max_node) = graph.nodes.get(&max_link.src) else {
        return false;
    };
    if max_node.ty != "math"
        || !matches!(max_node.params.get("math_type"), Some(Enum(op)) if op == "maximum")
    {
        return false;
    }
    let v1 = graph
        .links
        .iter()
        .find(|l| l.dst == max_link.src && l.inlet == "value1")
        .map(|l| l.src);
    let v2 = graph
        .links
        .iter()
        .find(|l| l.dst == max_link.src && l.inlet == "value2")
        .map(|l| l.src);
    match (v1, v2) {
        (Some(a), Some(b)) => {
            (is_snow_attr_source(graph, a, "snow_pack")
                && is_snow_attr_source(graph, b, "snow_wet"))
                || (is_snow_attr_source(graph, a, "snow_wet")
                    && is_snow_attr_source(graph, b, "snow_pack"))
        }
        _ => false,
    }
}

/// Rewrite unprefixed `snow_pack` / `snow_wet` / `snow_stain` attribute names
/// in an exported BSG1 `MaterialGraph` to `.cycles.attr.*` so live overlay
/// `solid_feedback` streams bind even before `s.snow_apply_contact` is called.
pub(crate) fn rewrite_snow_contact_attr_labels(graph: &mut MaterialGraph) {
    use ba_scene_graph::shader::Value::Str;
    for node in graph.nodes.values_mut() {
        if node.ty != "attribute" {
            continue;
        }
        let Some(Str(name)) = node.params.get("attribute") else {
            continue;
        };
        if matches!(name.as_str(), "snow_pack" | "snow_wet" | "snow_stain") {
            let prefixed = format!(".cycles.attr.{name}");
            node.params.insert("attribute", Str(prefixed));
        }
    }
}

fn splice_snow_contact_graph_inner(graph: &mut MaterialGraph, mat_name: &str) -> Result<bool> {
    use ba_scene_graph::shader::Value::{F3, F32};
    if is_builtin_snow_material(mat_name) || has_snow_contact_shader(graph) {
        return Ok(false);
    }
    let Some((orig_src, orig_out)) = graph
        .links
        .iter()
        .find(|l| l.dst == 0 && l.inlet == "surface")
        .map(|l| (l.src, l.out))
    else {
        return Ok(false);
    };
    let is_principled = graph
        .nodes
        .get(&orig_src)
        .is_some_and(|n| n.ty == "principled_bsdf");
    let pins = append_snow_contact_layer(graph, is_principled)?;

    if let Some(p) = pins.principled {
        let bc_link = graph
            .links
            .iter()
            .find(|l| l.dst == orig_src && l.inlet == "base_color")
            .map(|l| (l.src, l.out));
        if let Some((s, o)) = bc_link {
            shader::link(graph, s, o, p.base_color_mul, "vector1")?;
        } else {
            let col = match graph
                .nodes
                .get(&orig_src)
                .and_then(|n| n.params.get("base_color"))
            {
                Some(F3(c)) => *c,
                _ => [0.8; 3],
            };
            shader::set(graph, p.base_color_mul, "vector1", F3(col))?;
        }
        shader::link(graph, p.base_color_mul, "vector", orig_src, "base_color")?;

        let r_link = graph
            .links
            .iter()
            .find(|l| l.dst == orig_src && l.inlet == "roughness")
            .map(|l| (l.src, l.out));
        if let Some((s, o)) = r_link {
            shader::link(graph, s, o, p.rough_mul, "value1")?;
        } else {
            let val = match graph
                .nodes
                .get(&orig_src)
                .and_then(|n| n.params.get("roughness"))
            {
                Some(F32(v)) => *v,
                _ => 0.5,
            };
            shader::set(graph, p.rough_mul, "value1", F32(val))?;
        }
        shader::link(graph, p.rough_mul, "value", orig_src, "roughness")?;

        let c_link = graph
            .links
            .iter()
            .find(|l| l.dst == orig_src && l.inlet == "coat")
            .map(|l| (l.src, l.out));
        if let Some((s, o)) = c_link {
            shader::link(graph, s, o, p.coat_max, "value1")?;
        } else {
            let val = match graph
                .nodes
                .get(&orig_src)
                .and_then(|n| n.params.get("coat"))
            {
                Some(F32(v)) => *v,
                _ => 0.0,
            };
            shader::set(graph, p.coat_max, "value1", F32(val))?;
            if val <= 0.0 {
                let ior_linked = graph
                    .links
                    .iter()
                    .any(|l| l.dst == orig_src && l.inlet == "coat_ior");
                if !ior_linked {
                    shader::set(graph, orig_src, "coat_ior", F32(1.333))?;
                }
                let cr_linked = graph
                    .links
                    .iter()
                    .any(|l| l.dst == orig_src && l.inlet == "coat_roughness");
                if !cr_linked {
                    shader::set(graph, orig_src, "coat_roughness", F32(0.14))?;
                }
            }
        }
        shader::link(graph, p.coat_max, "value", orig_src, "coat")?;
        shader::link(graph, orig_src, orig_out, pins.frosted_mix, "closure1")?;
    } else if let Some(damp_mix) = pins.closure_damp {
        shader::link(graph, orig_src, orig_out, damp_mix, "closure1")?;
    }

    shader::link(graph, orig_src, orig_out, pins.outer_gate, "closure1")?;
    shader::link(graph, pins.outer_gate, "closure", 0, "surface")?;
    Ok(true)
}

/// Idempotently splice Baku's universal snow-contact surface layer (`snow_pack`,
/// `snow_wet`, `snow_stain`) onto any BSG1 `MaterialGraph`. Returns `Ok(true)`
/// if the graph was modified, or `Ok(false)` if skipped (built-in snow material,
/// already spliced, or no surface link).
pub fn splice_snow_contact_shader(
    graph: &mut MaterialGraph,
    mat_name: &str,
) -> std::result::Result<bool, String> {
    splice_snow_contact_graph_inner(graph, mat_name).map_err(|(_, msg)| msg)
}

/// Returns `true` if a `NativeEngine` material already carries the
/// [`SNOW_CONTACT_MARKER`] splice node.
pub fn has_snow_contact_engine_material(
    eng: &ba_core::dom::NativeEngine,
    mat: ba_core::dom::Handle,
) -> bool {
    engine::shader_ops::has_node_label(eng, mat, SNOW_CONTACT_MARKER).unwrap_or(false)
}

/// Idempotently splice Baku's universal snow-contact surface layer onto a
/// `NativeEngine` material data-block.
pub fn splice_snow_contact_engine_material(
    eng: &mut ba_core::dom::NativeEngine,
    mat: ba_core::dom::Handle,
) -> std::result::Result<bool, String> {
    let name = eng
        .value(mat)
        .map_err(|e| e.to_string())?
        .id_name()
        .to_owned();
    if is_builtin_snow_material(&name) {
        return Ok(false);
    }
    engine::shader_ops::splice_snow_contact_material(eng, mat, SNOW_CONTACT_MARKER)
        .map_err(|(_, msg)| msg)
}

/// Idempotently splice Baku's universal snow-contact surface layer onto every
/// material assigned to `object` (both object-linked and data-linked slots).
/// Linked-library materials with a loaded node tree are localized via `copy_id`
/// for this slot; unloaded linked placeholders are skipped cleanly and spliced
/// during live BSG1 overlay export.
pub fn splice_snow_contact_object_materials(
    eng: &mut ba_core::dom::NativeEngine,
    object: ba_core::dom::Handle,
) -> std::result::Result<bool, String> {
    let mut slots = eng.material_slots(object).map_err(|e| e.to_string())?;
    if slots.is_empty()
        && let Ok(Some(data)) = eng.ptr(object, "data")
        && let Ok(data_slots) = eng.material_slots(data)
    {
        slots = data_slots;
    }
    let mut changed = false;
    let mut seen = HashSet::new();
    for (slot_idx, slot) in slots.into_iter().enumerate() {
        let Some(mut mat) = slot else {
            continue;
        };
        let (name, is_linked) = {
            let val = eng.value(mat).map_err(|e| e.to_string())?;
            (val.id_name().to_owned(), val.ptr("id.lib") != 0)
        };
        if is_builtin_snow_material(&name) || has_snow_contact_engine_material(eng, mat) {
            continue;
        }
        if is_linked {
            if eng.node_tree(mat).map_err(|e| e.to_string())?.is_none() {
                continue;
            }
            let local = eng.copy_id(mat).map_err(|e| e.to_string())?;
            eng.set_material_slot(object, slot_idx, Some(local))
                .map_err(|e| e.to_string())?;
            mat = local;
            changed = true;
        }
        if !seen.insert(mat.old()) {
            continue;
        }
        changed |= splice_snow_contact_engine_material(eng, mat)?;
    }
    Ok(changed)
}

fn splice_snow_contact_doc_object(d: &mut Document, object_id: u32) -> Result<bool> {
    let Some(mesh) = d.scene.meshes.get(object_id as usize) else {
        return Ok(false);
    };
    let mut mat_ids: Vec<u32> = mesh
        .geometry
        .material_indices
        .iter()
        .copied()
        .filter_map(|raw| u32::try_from(raw).ok())
        .collect();
    if mat_ids.is_empty() && !d.scene.materials.is_empty() {
        mat_ids.push(0);
    }
    mat_ids.sort_unstable();
    mat_ids.dedup();
    let mut changed = false;
    for mat_id in mat_ids {
        let Some(name) = d
            .scene
            .materials
            .get(mat_id as usize)
            .map(|m| m.name.clone())
        else {
            continue;
        };
        if is_builtin_snow_material(&name) {
            continue;
        }
        let g = shader::graph(d, mat_id)?;
        changed |= splice_snow_contact_graph_inner(g, &name)?;
    }
    Ok(changed)
}

pub(crate) fn snow_optics_meta() -> crate::optics::OpticsMatMeta {
    crate::optics::OpticsMatMeta {
        ramp_stops: snow_recipe::TINT_POS
            .iter()
            .copied()
            .zip(snow_recipe::TINT_COLORS)
            .collect(),
        ..Default::default()
    }
}

fn builtin_snow_material(d: &mut Document) -> Result<u32> {
    let id = install_material(d, snow_recipe::SNOW_MATERIAL, |d| {
        built_snow_graph(d, snow_recipe::GRAIN, snow_recipe::SPARKLE)
    })?;
    d.textures
        .optics_meta
        .entry(id as usize)
        .or_insert_with(snow_optics_meta);
    Ok(id)
}

fn builtin_flake_material(d: &mut Document) -> Result<u32> {
    install_material(d, snow_recipe::FLAKE_MATERIAL, |_| built_flake_graph())
}

#[derive(Clone, Copy)]
pub(crate) struct ResolvedLook {
    pub(crate) snow_material: u32,
    pub(crate) flake_material: u32,
    pub(crate) powder_material: u32,
    pub(crate) show_powder_mesh: bool,
    pub(crate) mist_density: f32,
    pub(crate) mist_cell: f32,
}

impl ResolvedLook {
    fn new(d: &mut Document, look: BaSnowLook) -> Result<Self> {
        if !look.mist_density.is_finite()
            || look.mist_density < 0.0
            || !look.mist_cell.is_finite()
            || look.mist_cell < 0.0
        {
            return Err(invalid("invalid snow mist parameters"));
        }
        let resolve = |d: &Document, m: u32, what: &str| -> Result<u32> {
            d.scene
                .materials
                .get(m as usize)
                .ok_or_else(|| invalid(&format!("snow {what} material index")))?;
            Ok(m)
        };
        let snow_material = if look.snow_material == u32::MAX {
            builtin_snow_material(d)?
        } else {
            resolve(d, look.snow_material, "surface")?
        };
        let flake_material = if look.flake_material == u32::MAX {
            builtin_flake_material(d)?
        } else {
            resolve(d, look.flake_material, "flake")?
        };
        let powder_material = if look.powder_material == u32::MAX {
            builtin_flake_material(d)?
        } else {
            resolve(d, look.powder_material, "powder")?
        };
        Ok(Self {
            snow_material,
            flake_material,
            powder_material,
            show_powder_mesh: look.show_powder_mesh != 0,
            mist_density: look.mist_density,
            mist_cell: look.mist_cell,
        })
    }
}

pub(super) struct MistVolume {
    pub index: usize,
    pub bytes: Vec<u8>,
    pub density: f32,
}

pub(super) fn emit_mist(
    graph: &mut ba_scene_graph::Scene,
    ordinal: usize,
    mist: &MistVolume,
) -> anyhow::Result<()> {
    ba_core::blend_bridge::add_smoke_ex(
        graph,
        scene::id(7, ordinal),
        &format!("Snow.{}.Mist", mist.index),
        mist.bytes.clone(),
        [0.88, 0.92, 0.96],
        mist.density,
        0.4,
        0.0,
        [1.0; 3],
        0.0,
        [1.0; 3],
        1000.0,
    )
}

pub(crate) const DEFAULT_SIM_RAM_BUDGET_BYTES: usize = 512 * 1024 * 1024;
const DISK_BACKED_SNOW_RAM_WINDOW: usize = 2;

/// Process-wide per-cache RAM budget for solved simulation frames.
/// Defaults to 512 MiB and is configurable via `BAKU_SIM_RAM_BUDGET_MB`.
/// Callers always retain at least the single most recently inserted frame.
pub(crate) fn sim_ram_budget_bytes() -> usize {
    std::env::var("BAKU_SIM_RAM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_SIM_RAM_BUDGET_BYTES)
}

fn snow_frame_heap_bytes(frame: &SnowFrame) -> usize {
    let m = &frame.mesh;
    let contacts = frame.contacts.iter().fold(0usize, |acc, contact| {
        acc.saturating_add(size_of::<ba_snow_gpu::SolidContactFrame>())
            .saturating_add(
                contact
                    .vertices
                    .len()
                    .saturating_mul(size_of::<ba_snow_gpu::SolidVertexContact>()),
            )
    });
    m.positions
        .len()
        .saturating_mul(size_of::<[f32; 3]>())
        .saturating_add(m.normals.len().saturating_mul(size_of::<[f32; 3]>()))
        .saturating_add(m.indices.len().saturating_mul(size_of::<u32>()))
        .saturating_add(m.surface.len().saturating_mul(size_of::<[f32; 4]>()))
        .saturating_add(m.velocities.len().saturating_mul(size_of::<[f32; 3]>()))
        .saturating_add(m.stain.len().saturating_mul(size_of::<[f32; 4]>()))
        .saturating_add(m.glaze.len().saturating_mul(size_of::<f32>()))
        .saturating_add(
            frame
                .air
                .len()
                .saturating_mul(size_of::<ba_snow_gpu::AirborneSnow>()),
        )
        .saturating_add(contacts)
        .saturating_add(
            frame
                .cling
                .len()
                .saturating_mul(size_of::<ba_snow_gpu::ClingPoint>()),
        )
}

struct CoupledSnowCache {
    entries: std::collections::BTreeMap<u32, (Arc<SnowFrame>, usize, u64)>,
    lru: std::collections::BTreeMap<u64, u32>,
    next_tick: u64,
    total_bytes: usize,
    budget_bytes: usize,
    max_frames: Option<usize>,
}

impl CoupledSnowCache {
    fn new(disk_backed: bool) -> Self {
        Self::with_limits(
            sim_ram_budget_bytes(),
            disk_backed.then_some(DISK_BACKED_SNOW_RAM_WINDOW),
        )
    }

    fn with_limits(budget_bytes: usize, max_frames: Option<usize>) -> Self {
        Self {
            entries: std::collections::BTreeMap::new(),
            lru: std::collections::BTreeMap::new(),
            next_tick: 1,
            total_bytes: 0,
            budget_bytes,
            max_frames,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_bytes = 0;
    }

    fn contains(&self, frame: u32) -> bool {
        self.entries.contains_key(&frame)
    }

    fn get(&mut self, frame: u32) -> Option<&SnowFrame> {
        let tick = self.next_tick;
        let entry = self.entries.get_mut(&frame)?;
        self.lru.remove(&entry.2);
        entry.2 = tick;
        self.lru.insert(tick, frame);
        self.next_tick = self.next_tick.wrapping_add(1);
        Some(entry.0.as_ref())
    }

    fn get_arc(&mut self, frame: u32) -> Option<Arc<SnowFrame>> {
        let tick = self.next_tick;
        let entry = self.entries.get_mut(&frame)?;
        self.lru.remove(&entry.2);
        entry.2 = tick;
        self.lru.insert(tick, frame);
        self.next_tick = self.next_tick.wrapping_add(1);
        Some(Arc::clone(&entry.0))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn insert(&mut self, frame: u32, solved: SnowFrame) {
        self.insert_arc(frame, Arc::new(solved));
    }

    fn insert_arc(&mut self, frame: u32, solved: Arc<SnowFrame>) {
        let bytes = snow_frame_heap_bytes(&solved);
        if let Some((_, old_bytes, old_tick)) = self.entries.remove(&frame) {
            self.lru.remove(&old_tick);
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
        let tick = self.next_tick;
        self.next_tick = self.next_tick.wrapping_add(1);
        self.entries.insert(frame, (solved, bytes, tick));
        self.lru.insert(tick, frame);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.evict_keeping(frame);
    }

    fn evict_keeping(&mut self, keep: u32) {
        while self.entries.len() > 1 {
            let over_frames = self
                .max_frames
                .is_some_and(|max| self.entries.len() > max.max(1));
            let over_bytes = self.total_bytes > self.budget_bytes;
            if !over_frames && !over_bytes {
                break;
            }
            let Some((&oldest_tick, &oldest_frame)) = self.lru.iter().next() else {
                break;
            };
            if oldest_frame == keep {
                break;
            }
            self.lru.remove(&oldest_tick);
            if let Some((_, removed_bytes, _)) = self.entries.remove(&oldest_frame) {
                self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

/// Test-only probe driving the real `CoupledSnowCache` bounded RAM LRU.
#[cfg(feature = "test-hooks")]
pub mod snow_test_hooks {
    use super::*;

    pub fn frame_heap_bytes(frame: &SnowFrame) -> usize {
        snow_frame_heap_bytes(frame)
    }

    pub struct CoupledSnowCacheProbe(CoupledSnowCache);

    impl CoupledSnowCacheProbe {
        pub fn with_limits(budget_bytes: usize, max_frames: Option<usize>) -> Self {
            Self(CoupledSnowCache::with_limits(budget_bytes, max_frames))
        }

        pub fn insert(&mut self, frame: u32, solved: SnowFrame) {
            self.0.insert(frame, solved);
        }

        pub fn get(&mut self, frame: u32) -> Option<&SnowFrame> {
            self.0.get(frame)
        }

        pub fn contains(&self, frame: u32) -> bool {
            self.0.contains(frame)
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
    }
}

pub(super) struct Source {
    scene_config: SnowSceneConfig,
    config_hash: [u8; 32],
    coupled_hash: Option<[u8; 32]>,
    active_coupled_hash: Option<[u8; 32]>,
    coupled_cache: CoupledSnowCache,
    cache_dir: Option<PathBuf>,
    auto_cache: bool,
    look: ResolvedLook,
    fps: f32,
    last_frame: u32,
    solid_count: usize,
    feedback_targets: Vec<Vec<crate::actor::SampledDeformingPart>>,
    session: Option<SnowSession>,
    /// Stores solved frames while the next one is being solved.
    writer: Option<cache::Writer>,
    stats: BaSnowStats,
    last_contact: Option<Vec<ContactLoad>>,
    last_vertex_contact: Vec<Option<Vec<ba_snow_gpu::SolidVertexContact>>>,
    sim_steps: u64,
}

impl Source {
    fn new(
        scene_config: SnowSceneConfig,
        config_hash: [u8; 32],
        cache_dir: Option<PathBuf>,
        auto_cache: bool,
        look: ResolvedLook,
        last_frame: u32,
        solid_count: usize,
    ) -> Self {
        let fps = scene_config.solver.fps;
        Self {
            scene_config,
            config_hash,
            coupled_hash: None,
            active_coupled_hash: None,
            coupled_cache: CoupledSnowCache::new(cache_dir.is_some()),
            cache_dir,
            auto_cache,
            look,
            fps,
            last_frame,
            solid_count,
            feedback_targets: Vec::new(),
            session: None,
            writer: None,
            stats: BaSnowStats::default(),
            last_contact: None,
            last_vertex_contact: Vec::new(),
            sim_steps: 0,
        }
    }

    /// Immediately drops the live GPU `SnowSession`, destroying all solver and
    /// mesher buffers and releasing this source's `GpuContext` reference.
    pub(crate) fn release_gpu(&mut self) {
        if let Some(session) = &self.session {
            let mut saved = Vec::new();
            let mut any = false;
            for i in 0..self.solid_count {
                if session.solver().has_vertex_contact(i)
                    && let Ok(v) = session.vertex_contact(i)
                {
                    any = true;
                    saved.push(Some(v));
                } else {
                    saved.push(None);
                }
            }
            if any {
                self.last_vertex_contact = saved;
            }
        }
        self.session = None;
    }

    /// Immediately destroys transient mesher and staging GPU buffers while
    /// keeping the live solver state for subsequent frames.
    pub(crate) fn release_scratch(&mut self) {
        if let Some(session) = &mut self.session {
            session.release_scratch();
        }
    }

    fn flush_writer_only(&mut self) -> anyhow::Result<()> {
        if let Some(writer) = self.writer.take() {
            writer.finish().map_err(|e| anyhow::anyhow!(e))?;
        }
        Ok(())
    }

    fn record_contact(&mut self) {
        if let Some(session) = &self.session
            && session.solver().config().measure_contact
        {
            self.last_contact = Some(session.solver().contact().to_vec());
        }
    }

    pub(crate) fn sim_steps(&self) -> u64 {
        self.sim_steps
    }

    pub(crate) fn last_frame(&self) -> u32 {
        self.last_frame
    }

    pub(crate) fn feedback_targets(&self) -> &[Vec<crate::actor::SampledDeformingPart>] {
        &self.feedback_targets
    }

    fn sync_last_vertex_contact(&mut self, frame: &SnowFrame) {
        if frame.contacts.is_empty() {
            return;
        }
        if self.last_vertex_contact.len() != self.solid_count {
            self.last_vertex_contact = vec![None; self.solid_count];
        }
        for contact in &frame.contacts {
            if let Some(slot) = self.last_vertex_contact.get_mut(contact.collider_index as usize) {
                *slot = Some(contact.vertices.clone());
            }
        }
    }

    pub(crate) fn collect_feedback_from_frame(
        &self,
        frame: &SnowFrame,
    ) -> anyhow::Result<Vec<(crate::actor::SampledDeformingPart, Vec<ba_snow_gpu::SolidVertexContact>)>> {
        if frame.contacts.is_empty() {
            return self.collect_feedback();
        }
        let mut out = Vec::new();
        for (solid_idx, parts) in self.feedback_targets.iter().enumerate() {
            if parts.is_empty() {
                continue;
            }
            let Some(contact) = frame
                .contacts
                .iter()
                .find(|contact| contact.collider_index as usize == solid_idx)
            else {
                continue;
            };
            let all = &contact.vertices;
            for part in parts {
                let end = part.vertex_offset.saturating_add(part.vertex_count);
                if end <= all.len() {
                    out.push((part.clone(), all[part.vertex_offset..end].to_vec()));
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn collect_feedback(
        &self,
    ) -> anyhow::Result<Vec<(crate::actor::SampledDeformingPart, Vec<ba_snow_gpu::SolidVertexContact>)>> {
        let mut out = Vec::new();
        for (solid_idx, parts) in self.feedback_targets.iter().enumerate() {
            if parts.is_empty() {
                continue;
            }
            let all = if let Some(session) = &self.session {
                if !session.solver().has_vertex_contact(solid_idx) {
                    continue;
                }
                session.vertex_contact(solid_idx)?
            } else if let Some(Some(saved)) = self.last_vertex_contact.get(solid_idx) {
                saved.clone()
            } else {
                continue;
            };
            for part in parts {
                let end = part.vertex_offset.saturating_add(part.vertex_count);
                if end <= all.len() {
                    out.push((part.clone(), all[part.vertex_offset..end].to_vec()));
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn domain_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.scene_config.solver.min, self.scene_config.solver.max)
    }

    pub(crate) fn config_hash(&self) -> [u8; 32] {
        self.config_hash
    }

    pub(crate) fn cache_dir(&self) -> Option<&std::path::Path> {
        self.cache_dir.as_deref()
    }

    pub(crate) fn is_auto_cache(&self) -> bool {
        self.auto_cache
    }

    pub(crate) fn set_auto_cache_dir(&mut self, dir: PathBuf) -> anyhow::Result<()> {
        if self.cache_dir.as_deref() == Some(dir.as_path()) {
            self.auto_cache = true;
            return Ok(());
        }
        self.flush_writer_only()?;
        self.cache_dir = Some(dir);
        self.auto_cache = true;
        Ok(())
    }

    pub(crate) fn set_coupled_hash(&mut self, hash: [u8; 32]) {
        if self.coupled_hash != Some(hash) {
            self.coupled_hash = Some(hash);
            self.coupled_cache.clear();
            self.writer = None;
        }
    }

    pub(crate) fn clear_coupled_hash(&mut self) {
        if self.coupled_hash.take().is_some() || self.active_coupled_hash.take().is_some() {
            self.coupled_cache.clear();
            self.session = None;
            self.writer = None;
        }
    }

    pub(crate) fn active_coupled_hash(&self) -> Option<[u8; 32]> {
        self.active_coupled_hash
    }

    pub(crate) fn live_frame(&self) -> Option<u32> {
        self.session.as_ref().map(SnowSession::current_frame)
    }

    pub(crate) fn has_cached_frame(&mut self, hash: [u8; 32], frame: u32) -> anyhow::Result<bool> {
        if self.coupled_hash != Some(hash) {
            return Ok(false);
        }
        if self.coupled_cache.contains(frame) {
            return Ok(true);
        }
        let Some(dir) = self.cache_key_dir() else {
            return Ok(false);
        };
        // Check `is_pending` before `has_frame` so a concurrent publish is
        // never missed and the background writer stays overlapped (never
        // drained/restarted per frame).
        if let Some(writer) = &self.writer {
            writer.check_error().map_err(|e| anyhow::anyhow!(e))?;
            if writer.is_pending(frame) {
                return Ok(true);
            }
        }
        Ok(cache::has_frame(&dir, frame))
    }

    pub(crate) fn reset_for_coupling(&mut self, hash: [u8; 32]) -> anyhow::Result<()> {
        self.coupled_hash = Some(hash);
        self.active_coupled_hash = Some(hash);
        self.coupled_cache.clear();
        self.writer = None;
        self.restart()?;
        Ok(())
    }

    pub(crate) fn coupled_session_mut(&mut self) -> anyhow::Result<&mut SnowSession> {
        if self.session.is_none() {
            self.restart()?;
        }
        self.session
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("snow session is missing"))
    }

    pub(crate) fn record_coupled_step(&mut self) {
        self.sim_steps += 1;
    }

    pub(crate) fn capture_and_cache_frame(
        &mut self,
        _hash: [u8; 32],
        frame: u32,
        release_scratch: bool,
    ) -> anyhow::Result<()> {
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("snow session is missing"))?;
        let solved = session.frame().map_err(|e| anyhow::anyhow!(e))?;
        self.stats = BaSnowStats::from(session.solver().stats());
        self.record_contact();
        self.sync_last_vertex_contact(&solved);
        anyhow::ensure!(solved.frame == frame, "coupled snow frame mismatch");
        let solved = Arc::new(solved);
        if self.cache_dir.is_some() {
            self.store_arc(Arc::clone(&solved))?;
        }
        self.coupled_cache.insert_arc(frame, solved);
        if self.cache_dir.is_some() && frame >= self.last_frame {
            self.flush_writer_only()?;
            self.release_gpu();
        } else if release_scratch {
            self.release_scratch();
        }
        Ok(())
    }

    pub(crate) fn cache_key_dir_for(&self, root: &std::path::Path) -> PathBuf {
        let key = self.coupled_hash.unwrap_or(self.config_hash);
        let hex = hex::encode(&key[..8]);
        root.join(hex)
    }

    pub(crate) fn cache_key_dir(&self) -> Option<PathBuf> {
        self.cache_dir
            .as_deref()
            .map(|dir| self.cache_key_dir_for(dir))
    }

    pub(crate) fn ensure_frame_cached(&mut self, frame: u32) -> anyhow::Result<()> {
        if frame > self.last_frame {
            return Err(anyhow::anyhow!(
                "snow frame {frame} exceeds last_frame {}",
                self.last_frame
            ));
        }
        let dir = self
            .cache_key_dir()
            .ok_or_else(|| anyhow::anyhow!("snow source has no cache directory"))?;
        if let Some(writer) = &self.writer {
            writer.check_error().map_err(|e| anyhow::anyhow!(e))?;
            if writer.is_pending(frame) {
                return Ok(());
            }
        }
        if cache::has_frame(&dir, frame) {
            return Ok(());
        }
        if self.coupled_hash.is_some()
            && let Some(cached) = self.coupled_cache.get_arc(frame)
        {
            self.store_arc(cached)?;
            return Ok(());
        }
        let _ = self.frame(frame)?;
        Ok(())
    }

    pub(crate) fn flush_writer(&mut self) -> anyhow::Result<()> {
        self.flush_writer_only()?;
        // Once `.bsnow` frames are flushed to disk for persistence/rendering,
        // release the live GPU session immediately so Cycles or another sim
        // has the full VRAM budget.
        if self.cache_dir.is_some() {
            self.release_gpu();
        } else {
            self.release_scratch();
        }
        Ok(())
    }

    pub(crate) fn look(&self) -> ResolvedLook {
        self.look
    }

    pub(crate) fn fps(&self) -> f32 {
        self.fps
    }

    fn read_cached(&self, frame: u32) -> anyhow::Result<Option<SnowFrame>> {
        let Some(dir) = self.cache_key_dir() else {
            return Ok(None);
        };
        match cache::read_frame(&dir, frame) {
            Ok(cached) => {
                if cached.frame != frame {
                    return Err(anyhow::anyhow!(
                        "cached snow frame has index {} instead of {frame}",
                        cached.frame
                    ));
                }
                Ok(Some(cached))
            }
            Err(ba_snow_gpu::SnowError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok(None)
            }
            Err(e) => Err(anyhow::anyhow!(e)),
        }
    }

    fn store(&mut self, frame: SnowFrame) -> anyhow::Result<()> {
        self.store_arc(Arc::new(frame))
    }

    fn store_arc(&mut self, frame: Arc<SnowFrame>) -> anyhow::Result<()> {
        let Some(dir) = self.cache_key_dir() else {
            return Ok(());
        };
        self.writer
            .get_or_insert_with(|| cache::Writer::new(dir))
            .submit_arc(frame)
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn restart(&mut self) -> anyhow::Result<()> {
        // Drop any previous GPU session before allocating the replacement so
        // two full solver allocations never overlap in VRAM.
        self.release_gpu();
        self.session =
            Some(SnowSession::new(self.scene_config.clone()).map_err(|e| anyhow::anyhow!(e))?);
        Ok(())
    }

    fn solve(&mut self, target: u32) -> anyhow::Result<SnowFrame> {
        if self
            .session
            .as_ref()
            .is_none_or(|s| s.current_frame() > target)
        {
            self.restart()?;
        }
        let cache_key_dir = self.cache_key_dir();
        let cached = cache_key_dir.is_some();
        let mut first = true;
        loop {
            let session = self
                .session
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("snow session is missing"))?;
            let fresh = first && session.current_frame() == 0;
            first = false;
            if !fresh && session.current_frame() < target {
                session.step().map_err(|e| anyhow::anyhow!(e))?;
                self.sim_steps += 1;
            }
            let current = session.current_frame();
            // Without a cache nobody ever sees the frames on the way; with a
            // cache, skip re-meshing intermediate frames already on disk.
            if current < target
                && (!cached
                    || cache_key_dir
                        .as_deref()
                        .is_some_and(|dir| cache::has_frame(dir, current)))
            {
                continue;
            }
            let frame = session.frame().map_err(|e| anyhow::anyhow!(e))?;
            self.stats = BaSnowStats::from(session.solver().stats());
            self.record_contact();
            self.sync_last_vertex_contact(&frame);
            anyhow::ensure!(frame.frame == current, "snow session frame mismatch");
            if current == target {
                if cached {
                    self.store(frame.clone())?;
                }
                if cached && current >= self.last_frame {
                    self.flush_writer_only()?;
                    self.release_gpu();
                } else {
                    self.release_scratch();
                }
                return Ok(frame);
            }
            self.store(frame)?;
        }
    }

    fn frame(&mut self, target: u32) -> anyhow::Result<SnowFrame> {
        if self.coupled_hash.is_some()
            && let Some(frame) = self.coupled_cache.get(target).cloned()
        {
            self.sync_last_vertex_contact(&frame);
            return Ok(frame);
        }
        // Only flush if the wanted frame is actually in flight in the writer.
        if let Some(writer) = self.writer.as_mut() {
            writer.check_error().map_err(|e| anyhow::anyhow!(e))?;
            if writer.is_pending(target) {
                writer.flush().map_err(|e| anyhow::anyhow!(e))?;
            }
        }
        if let Some(frame) = self.read_cached(target)? {
            self.sync_last_vertex_contact(&frame);
            return Ok(frame);
        }
        self.solve(target)
    }

    pub(crate) fn frame_for_export(&mut self, frame: u32) -> anyhow::Result<SnowFrame> {
        if frame > self.last_frame {
            return Err(anyhow::anyhow!(
                "snow frame {frame} exceeds last_frame {}",
                self.last_frame
            ));
        }
        self.frame(frame)
    }

    pub fn append(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
    ) -> anyhow::Result<()> {
        self.append_with_frame(frame, index, sample, None).map(|_| ())
    }

    fn append_with_frame(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
        overlay_powder: Option<&mut Vec<OverlayPowder>>,
    ) -> anyhow::Result<AppendedSnow> {
        if frame > self.last_frame {
            return Err(anyhow::anyhow!(
                "snow frame {frame} exceeds last_frame {}",
                self.last_frame
            ));
        }
        let snow_frame = self.frame(frame)?;
        let feedback = self.collect_feedback_from_frame(&snow_frame)?;
        let SnowFrame { mesh, air, cling, .. } = snow_frame;
        let look = self.look;
        let fps = self.fps;
        let eye = sample.scene.camera.location;
        let pixel_angle = 36.0 / (sample.scene.lens.max(1.0) * 1280.0);
        type Attribute = (&'static str, Vec<[f32; 4]>);
        type AddMesh<'a> = dyn FnMut(
                &str,
                Vec<[f32; 3]>,
                Vec<[f32; 3]>,
                Vec<u32>,
                Vec<[f32; 3]>,
                u32,
                Vec<Attribute>,
            ) -> anyhow::Result<()>
            + 'a;
        let mut add_mesh = |label: &str,
                            positions: Vec<[f32; 3]>,
                            normals: Vec<[f32; 3]>,
                            indices: Vec<u32>,
                            velocities: Vec<[f32; 3]>,
                            material: u32,
                            attributes: Vec<Attribute>|
         -> anyhow::Result<()> {
            if indices.is_empty() {
                return Ok(());
            }
            let scene = sample.scene.to_mut();
            let name = format!("Snow.{index}.{label}");
            anyhow::ensure!(
                !scene.meshes.iter().any(|m| m.name == name),
                "duplicate mesh {name}"
            );
            let mut geometry =
                film::triangles(positions, indices).map_err(|(_, msg)| anyhow::anyhow!(msg))?;
            geometry.material_indices = vec![material as i32; geometry.face_offsets.len() - 1];
            let mesh_index = scene.meshes.len();
            for (attr, values) in attributes {
                anyhow::ensure!(
                    values.len() == geometry.positions.len(),
                    "snow attribute length mismatch"
                );
                sample.rain.push((mesh_index, attr, values));
            }
            if velocities.len() == geometry.positions.len() && !velocities.is_empty() {
                sample.velocity.insert(mesh_index, (fps, velocities));
            }
            if normals.len() == geometry.positions.len() {
                sample.normals.push((mesh_index, normals));
            }
            scene.meshes.push(MeshObject {
                name,
                geometry,
                ..Default::default()
            });
            Ok(())
        };

        let mut surface_attrs = vec![(".cycles.attr.snow_state", mesh.surface)];
        if !mesh.stain.is_empty() {
            surface_attrs.push((".cycles.attr.snow_stain", mesh.stain));
        }
        if !mesh.glaze.is_empty() {
            let glaze_rgba: Vec<[f32; 4]> = mesh.glaze.iter().map(|&g| [g, g, g, g]).collect();
            surface_attrs.push((".cycles.attr.snow_glaze", glaze_rgba));
        }
        add_mesh(
            "Surface",
            mesh.positions,
            mesh.normals,
            mesh.indices,
            mesh.velocities,
            look.snow_material,
            surface_attrs,
        )?;

        let (powder, flakes): (Vec<AirborneSnow>, Vec<AirborneSnow>) =
            air.iter().partition(|a| a.kind == AirKind::Powder as u32);
        let emit_air = |label: &str,
                        air: &[AirborneSnow],
                        material: u32,
                        add_mesh: &mut AddMesh<'_>|
         -> anyhow::Result<()> {
            if air.is_empty() {
                return Ok(());
            }
            let mesh = crystal::mesh(air, Some(eye), pixel_angle)?;
            if mesh.indices.is_empty() {
                return Ok(());
            }
            anyhow::ensure!(
                mesh.positions.len() == mesh.shade.len(),
                "flake shade length mismatch"
            );
            add_mesh(
                label,
                mesh.positions,
                mesh.normals,
                mesh.indices,
                mesh.velocities,
                material,
                vec![(".cycles.attr.flake_shade", mesh.shade)],
            )
        };
        emit_air("Flakes", &flakes, look.flake_material, &mut add_mesh)?;
        if look.show_powder_mesh {
            if let Some(out) = overlay_powder {
                if !powder.is_empty() {
                    out.push(OverlayPowder {
                        index,
                        material: look.powder_material,
                        points: powder,
                    });
                }
            } else {
                emit_air("Powder", &powder, look.powder_material, &mut add_mesh)?;
            }
        }

        if look.mist_density > 0.0
            && let Some(grid) = crystal::density_grid(&air, look.mist_cell)?
        {
            {
                let frame = mist_frame(&grid);
                if !frame.is_empty() {
                    let bytes = vdb_writer::write_vdb_bytes(&frame, false)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    sample.snow_mist.push(MistVolume {
                        index,
                        bytes,
                        density: look.mist_density,
                    });
                }
            }
        }
        for (part, contacts) in &feedback {
            let idx = part.object_id as usize;
            if let Some(target) = sample.scene.meshes.get(idx)
                && target.name == part.object_name
                && target.geometry.positions.len() == contacts.len()
            {
                let pack: Vec<[f32; 4]> = contacts
                    .iter()
                    .map(|c| [c.snow_pack, c.snow_pack, c.snow_pack, 1.0])
                    .collect();
                let wet: Vec<[f32; 4]> = contacts
                    .iter()
                    .map(|c| [c.snow_wet, c.snow_wet, c.snow_wet, 1.0])
                    .collect();
                let stain: Vec<[f32; 4]> = contacts.iter().map(|c| c.snow_stain).collect();
                sample.rain.push((idx, ".cycles.attr.snow_pack", pack));
                sample.rain.push((idx, ".cycles.attr.snow_wet", wet));
                sample.rain.push((idx, ".cycles.attr.snow_stain", stain));
            }
        }
        Ok(AppendedSnow { cling, feedback })
    }
}

struct AppendedSnow {
    cling: Vec<ba_snow_gpu::ClingPoint>,
    feedback: Vec<(crate::actor::SampledDeformingPart, Vec<ba_snow_gpu::SolidVertexContact>)>,
}

pub(crate) struct OverlayCling {
    pub index: usize,
    pub material: u32,
    pub points: Vec<ba_snow_gpu::ClingPoint>,
}

pub(crate) struct OverlayPowder {
    pub index: usize,
    pub material: u32,
    pub points: Vec<ba_snow_gpu::AirborneSnow>,
}

pub(super) struct OverlaySnowSample {
    pub scene: Scene,
    pub normals: Vec<(usize, Vec<[f32; 3]>)>,
    pub rain: Vec<(usize, &'static str, Vec<[f32; 4]>)>,
    pub velocity: HashMap<usize, (f32, Vec<[f32; 3]>)>,
    pub snow_mist: Vec<MistVolume>,
    pub solid_feedback: Vec<(String, Vec<ba_snow_gpu::SolidVertexContact>)>,
    pub cling: Vec<OverlayCling>,
    pub powder: Vec<OverlayPowder>,
}

pub(super) fn sample_overlay_snow(
    sources: &[Arc<Mutex<Source>>],
    frame: u32,
    camera_location: [f32; 3],
    lens: f32,
) -> anyhow::Result<OverlaySnowSample> {
    let mut base = Scene::default();
    base.camera.location = camera_location;
    base.lens = lens;
    let mut sample = film::Sample {
        scene: std::borrow::Cow::Owned(base),
        normals: Vec::new(),
        rain: Vec::new(),
        velocity: HashMap::new(),
        snow_mist: Vec::new(),
    };
    let mut solid_feedback = Vec::new();
    let mut cling = Vec::new();
    let mut powder = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        let mut guard = source
            .lock()
            .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
        let appended = guard.append_with_frame(frame, index, &mut sample, Some(&mut powder))?;
        for (part, contacts) in appended.feedback {
            solid_feedback.push((part.object_name, contacts));
        }
        if !appended.cling.is_empty() {
            let material = guard.look().snow_material;
            cling.push(OverlayCling {
                index,
                material,
                points: appended.cling,
            });
        }
    }
    let film::Sample {
        scene,
        normals,
        rain,
        velocity,
        snow_mist,
    } = sample;
    Ok(OverlaySnowSample {
        scene: scene.into_owned(),
        normals,
        rain,
        velocity,
        snow_mist,
        solid_feedback,
        cling,
        powder,
    })
}

pub(super) fn apply_overlay_motion(
    graph: &mut ba_scene_graph::Scene,
    entries: &[(ba_scene_graph::Id, f32, Vec<[f32; 3]>)],
) -> anyhow::Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let [open, close] = graph.render.shutter;
    if open == close {
        return Ok(());
    }
    if !(open.is_finite() && close.is_finite()) || !(open <= 0.0 && close >= 0.0) {
        return Err(anyhow::anyhow!(
            "invalid scene shutter interval for snow motion blur"
        ));
    }
    let frames = [open, open + (close - open) * 0.5, close];
    let [fps_num, fps_den] = graph.fps;
    if fps_num == 0 || fps_den == 0 {
        return Err(anyhow::anyhow!(
            "invalid scene frame rate for snow motion blur"
        ));
    }
    let seconds = frames.map(|t| t * fps_den as f32 / fps_num as f32);
    let mut time_bytes = Vec::with_capacity(12);
    for value in seconds {
        time_bytes.extend_from_slice(&scene::color_bytes(value));
    }
    let times = graph.resources.raw(5, time_bytes)?;
    for (mesh_id, fps, velocity) in entries {
        if !fps.is_finite() || *fps <= 0.0 {
            return Err(anyhow::anyhow!("invalid snow frame rate"));
        }
        let positions = match graph.meshes.get(mesh_id) {
            Some(mesh) => mesh.positions.clone(),
            None => return Err(anyhow::anyhow!("missing snow mesh for motion blur")),
        };
        if velocity.len() != positions.len() {
            return Err(anyhow::anyhow!("snow velocity length mismatch"));
        }
        if velocity.iter().flatten().any(|value| !value.is_finite()) {
            return Err(anyhow::anyhow!("non-finite snow velocity"));
        }
        let mut hashes = Vec::with_capacity(frames.len());
        for dt in frames {
            let factor = dt / *fps;
            let mut points = vec![[0.0f32; 3]; positions.len()];
            if size_of_val(points.as_slice()) >= scene::PARALLEL_BYTES {
                use rayon::prelude::*;
                let chunk = scene::par_chunk_size(points.len());
                points
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(ci, out)| {
                        let base = ci * chunk;
                        for (j, point) in out.iter_mut().enumerate() {
                            let value = (Vec3::from(positions[base + j])
                                + Vec3::from(velocity[base + j]) * factor)
                                .to_array();
                            *point = value.map(scene::canonical_zero);
                        }
                    });
            } else {
                for (index, point) in points.iter_mut().enumerate() {
                    let value = (Vec3::from(positions[index])
                        + Vec3::from(velocity[index]) * factor)
                        .to_array();
                    *point = value.map(scene::canonical_zero);
                }
            }
            let mut bytes = Vec::with_capacity(points.len() * 12);
            scene::append_f32_array_bytes(&mut bytes, &points);
            hashes.push(graph.resources.raw(7, bytes)?);
        }
        let values = graph.resources.raw(1, hashes.into_flattened())?;
        let motion = graph.resources.motion(&ba_scene_graph::Motion {
            mode: 2,
            n: 3,
            open: seconds[0],
            close: seconds[2],
            times,
            values,
        })?;
        if let Some(mesh) = graph.meshes.get_mut(mesh_id) {
            mesh.deform = motion;
        }
    }
    Ok(())
}

struct SnowArgs {
    c: BaSnowConfig,
    mats: Vec<SnowMaterial>,
    solids: Vec<BaSnowSolid>,
    covers: Vec<BaSnowCover>,
    receivers: Vec<u32>,
    volumes: Vec<BaSnowVolume>,
    wind: Option<WindConfig>,
    fall: Option<SnowfallConfig>,
    powder: Option<PowderConfig>,
    look: BaSnowLook,
    cache: Option<PathBuf>,
}

fn build_covers_and_volumes(
    d: &mut Document,
    covers: &[BaSnowCover],
    receivers: &[u32],
    volumes: &[BaSnowVolume],
) -> Result<(Vec<Cover>, Vec<Volume>)> {
    let s0 = d.film.geometry(&d.scene, 0)?;
    let mut snow_covers = Vec::with_capacity(covers.len());
    for (ci, cover) in covers.iter().enumerate() {
        let start = cover.first_receiver as usize;
        let count = cover.receiver_count as usize;
        let end = start
            .checked_add(count)
            .ok_or_else(|| invalid("snow cover receiver range overflow"))?;
        if end > receivers.len() {
            return Err(invalid("snow cover receiver range"));
        }
        let holds = if cover.holds.is_null() || count == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(cover.holds, count) })
        };
        let mut surfaces = Vec::with_capacity(count);
        for (offset, &id) in receivers[start..end].iter().enumerate() {
            let (vertices, triangles) = world_mesh(&s0, id)
                .map_err(|_| invalid(&format!("snow cover {ci} receiver mesh {id}")))?;
            surfaces.push(Surface {
                vertices,
                triangles,
                holds_snow: holds.is_none_or(|h| h[offset] != 0),
            });
        }
        snow_covers.push(Cover {
            surfaces,
            config: cover_config(cover),
        });
    }
    let mut snow_volumes = Vec::with_capacity(volumes.len());
    for (i, v) in volumes.iter().enumerate() {
        snow_volumes.push(volume_from_c(&s0, *v, i)?);
    }
    Ok((snow_covers, snow_volumes))
}

#[allow(clippy::too_many_arguments)]
fn finish_snow_source(
    d: &mut Document,
    c: BaSnowConfig,
    mats: Vec<SnowMaterial>,
    colliders: Vec<SnowCollider>,
    covers: Vec<Cover>,
    volumes: Vec<Volume>,
    wind: Option<WindConfig>,
    fall: Option<SnowfallConfig>,
    powder: Option<PowderConfig>,
    look: BaSnowLook,
    cache: Option<PathBuf>,
    auto_cache: bool,
    prev_snow: &[Arc<Mutex<Source>>],
    feedback_targets: Vec<Vec<crate::actor::SampledDeformingPart>>,
) -> Result<u32> {
    let resolved_look = ResolvedLook::new(d, look)?;
    let scene_config = SnowSceneConfig {
        solver: SnowConfig {
            cell: c.cell,
            fps: c.fps,
            min: c.min,
            max: c.max,
            gravity: c.gravity,
            materials: mats,
            colliders,
            substeps: c.substeps,
            courant: c.courant,
            rest_speed: c.rest_speed,
            rest_frames: c.rest_frames,
            measure_contact: c.measure_contact != 0,
            ..Default::default()
        },
        covers,
        volumes,
        wind,
        fall,
        powder,
    };
    scene_config
        .solver
        .validate()
        .map_err(|e| invalid(&e.to_string()))?;
    let hash = hash_scene_config(&scene_config).map_err(engine)?;
    let config_hash = hash.finish();
    for source in prev_snow {
        let mut guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
        if guard.config_hash == config_hash
            && guard.last_frame == c.last_frame
            && (guard.cache_dir == cache || (auto_cache && guard.auto_cache))
        {
            guard.look = resolved_look;
            guard.feedback_targets = feedback_targets;
            let index = u32::try_from(d.film.snow.len()).map_err(|_| invalid("snow count"))?;
            d.film.snow.push(Arc::clone(source));
            return Ok(index);
        }
    }
    // Release GPU memory from prior cached snow sources (and transient scratch
    // from uncached ones) before registering a new simulation so multiple
    // `s.snow()` calls do not accumulate idle VRAM in the same scene.
    for existing in d.film.snow.iter().chain(prev_snow.iter()) {
        if let Ok(mut guard) = existing.lock() {
            if guard.cache_dir.is_some() {
                let _ = guard.flush_writer_only();
                guard.release_gpu();
            } else {
                guard.release_scratch();
            }
        }
    }
    let index = u32::try_from(d.film.snow.len()).map_err(|_| invalid("snow count"))?;
    let solid_count = scene_config.solver.colliders.len();
    let mut src = Source::new(
        scene_config,
        config_hash,
        cache,
        auto_cache,
        resolved_look,
        c.last_frame,
        solid_count,
    );
    src.feedback_targets = feedback_targets;
    d.film.snow.push(Arc::new(Mutex::new(src)));
    Ok(index)
}

fn sample_engine_matrices(
    ctx: &mut crate::engine::EngineCtx<'_>,
    handles: &[(u32, ba_core::dom::Handle)],
    solid_ids: &HashSet<u32>,
    last_frame: u32,
) -> Result<HashMap<u32, Vec<Transform>>> {
    let mut sampled = HashMap::with_capacity(handles.len());
    for (id, _) in handles {
        let capacity = if solid_ids.contains(id) {
            last_frame as usize + 1
        } else {
            1
        };
        sampled.insert(*id, Vec::with_capacity(capacity));
    }
    if handles.is_empty() {
        return Ok(sampled);
    }
    let last = if solid_ids.is_empty() { 0 } else { last_frame };
    let _ =
        i32::try_from(last).map_err(|_| invalid("snow last_frame exceeds scene frame range"))?;
    let mut solid_entries = Vec::new();
    let mut static_entries = Vec::new();
    for &(id, handle) in handles {
        if last > 0 && solid_ids.contains(&id) {
            solid_entries.push((id, handle));
        } else {
            static_entries.push((id, handle));
        }
    }
    let mut record = |entries: &[(u32, ba_core::dom::Handle)], frames: &[f32]| -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let targets: Vec<_> = entries.iter().map(|&(_, handle)| handle).collect();
        let matrices = ctx
            .engine
            .sample_world_matrices(&targets, frames)
            .map_err(engine::shim_err)?;
        for (&(id, handle), poses) in entries.iter().zip(matrices) {
            let poses = poses.ok_or_else(|| {
                let name = ctx.object_name_str(handle);
                invalid(&format!(
                    "snow object '{name}' is missing from the evaluated frame"
                ))
            })?;
            if poses.len() != frames.len() {
                let name = ctx.object_name_str(handle);
                return Err(invalid(&format!(
                    "snow object '{name}' has no evaluated transform"
                )));
            }
            let out = sampled
                .get_mut(&id)
                .ok_or_else(|| invalid("missing sampled snow object"))?;
            for matrix in poses {
                out.push(scene::transform_from_mat4(matrix).map_err(engine)?);
            }
        }
        Ok(())
    };
    record(&static_entries, &[0.0])?;
    if !solid_entries.is_empty() {
        let frames: Vec<f32> = (0..=last).map(|f| f as f32).collect();
        record(&solid_entries, &frames)?;
    }
    for (id, poses) in &sampled {
        if !solid_ids.contains(id) && poses.len() != 1 {
            return Err(invalid("snow receiver pose sample count mismatch"));
        }
    }
    Ok(sampled)
}

/// # Safety
/// cfg, materials, solids, covers, receivers, volumes, look and out follow baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow(
    scene: u64,
    cfg: *const BaSnowConfig,
    materials: *const BaSnowMaterial,
    material_count: usize,
    solids: *const BaSnowSolid,
    solid_count: usize,
    covers: *const BaSnowCover,
    cover_count: usize,
    receivers: *const u32,
    receiver_count: usize,
    volumes: *const BaSnowVolume,
    volume_count: usize,
    wind: *const BaSnowWind,
    fall: *const BaSnowFall,
    powder: *const BaSnowPowder,
    look: *const BaSnowLook,
    cache_dir: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let look_raw = unsafe { pointer(look.cast_mut())?.read() };
        let out = pointer(out)?;
        let materials = unsafe { slice(materials, material_count)? };
        let solids = unsafe { slice(solids, solid_count)? };
        let covers = unsafe { slice(covers, cover_count)? };
        let receivers = unsafe { slice(receivers, receiver_count)? };
        let volumes = unsafe { slice(volumes, volume_count)? };
        if !c
            .gravity
            .into_iter()
            .chain(c.min)
            .chain(c.max)
            .chain([c.cell, c.fps, c.courant, c.rest_speed])
            .all(f32::is_finite)
        {
            return Err(invalid("non-finite snow config"));
        }
        let mats: Vec<SnowMaterial> = if materials.is_empty() {
            vec![SnowMaterial::packed()]
        } else {
            materials.iter().map(|m| SnowMaterial::from(*m)).collect()
        };
        for m in &mats {
            m.validate().map_err(|e| invalid(&e.to_string()))?;
        }
        let wind_cfg = if wind.is_null() {
            None
        } else {
            let w = unsafe { pointer(wind.cast_mut())?.read() };
            if !w
                .velocity
                .into_iter()
                .chain([w.gust, w.turbulence, w.eddy, w.cell])
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow wind"));
            }
            Some(WindConfig {
                velocity: w.velocity,
                gust: w.gust,
                turbulence: w.turbulence,
                eddy: w.eddy,
                cell: w.cell,
                seed: w.seed,
            })
        };
        let fall_cfg = if fall.is_null() {
            None
        } else {
            let f = unsafe { pointer(fall.cast_mut())?.read() };
            if !f
                .size
                .into_iter()
                .chain(f.mix)
                .chain([f.accumulation])
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow fall"));
            }
            Some(SnowfallConfig {
                flakes: f.flakes,
                size: f.size,
                mix: f.mix,
                accumulation: f.accumulation,
                material: f.material,
                seed: f.seed,
            })
        };
        let powder_cfg = if powder.is_null() {
            None
        } else {
            let p = unsafe { pointer(powder.cast_mut())?.read() };
            if ![p.threshold, p.rate, p.radius[0], p.radius[1]]
                .into_iter()
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow powder"));
            }
            Some(PowderConfig {
                capacity: p.capacity,
                threshold: p.threshold,
                rate: p.rate,
                radius: p.radius,
                seed: p.seed,
            })
        };
        let cache = if cache_dir.is_null() {
            None
        } else {
            Some(PathBuf::from(unsafe { path_text(cache_dir)? }))
        };
        let args = SnowArgs {
            c,
            mats,
            solids: solids.to_vec(),
            covers: covers.to_vec(),
            receivers: receivers.to_vec(),
            volumes: volumes.to_vec(),
            wind: wind_cfg,
            fall: fall_cfg,
            powder: powder_cfg,
            look: look_raw,
            cache,
        };
        if engine::is_engine_scene(scene) {
            let index = engine::with_engine(scene, |ctx| {
                let prepared_now = !ctx.overlay.snow_turn_prepared;
                if prepared_now {
                    ctx.overlay.prepare_snow_turn();
                }
                let saved_snow = if prepared_now {
                    ctx.overlay.prev_snow.clone()
                } else {
                    ctx.overlay
                        .doc
                        .as_ref()
                        .map(|doc| doc.film.snow.clone())
                        .unwrap_or_default()
                };
                let prev_snow = ctx.overlay.prev_snow.clone();
                let outcome = (|| -> Result<u32> {
                    let mut local_look = args.look;
                    if local_look.snow_material != u32::MAX {
                        local_look.snow_material =
                            dynamics::ensure_overlay_material(ctx, local_look.snow_material)?;
                    }
                    if local_look.flake_material != u32::MAX {
                        local_look.flake_material =
                            dynamics::ensure_overlay_material(ctx, local_look.flake_material)?;
                    }
                    if local_look.powder_material != u32::MAX {
                        local_look.powder_material =
                            dynamics::ensure_overlay_material(ctx, local_look.powder_material)?;
                    }
                    let mut refs: Vec<u32> = Vec::new();
                    let mut seen = HashSet::new();
                    for solid in &args.solids {
                        if solid.kind == BA_SNOW_SOLID_MESH && seen.insert(solid.id) {
                            refs.push(solid.id);
                        }
                    }
                    for &id in &args.receivers {
                        if seen.insert(id) {
                            refs.push(id);
                        }
                    }
                    for volume in &args.volumes {
                        if volume.kind == 2 && seen.insert(volume.id) {
                            refs.push(volume.id);
                        }
                    }
                    let mut handles = Vec::with_capacity(refs.len());
                    for &id in &refs {
                        let (object, _) = ctx.resolve_mesh_object(id)?;
                        handles.push((id, object));
                    }
                    let solid_ids: HashSet<u32> = args
                        .solids
                        .iter()
                        .filter(|solid| solid.kind == BA_SNOW_SOLID_MESH)
                        .map(|solid| solid.id)
                        .collect();
                    let mut solid_names = HashMap::with_capacity(solid_ids.len());
                    for &(id, object) in &handles {
                        if solid_ids.contains(&id) {
                            solid_names.insert(id, ctx.object_name_str(object));
                        }
                    }
                    let sampled =
                        sample_engine_matrices(ctx, &handles, &solid_ids, args.c.last_frame)?;
                    let deform_mesh_ids: Vec<u32> = args
                        .solids
                        .iter()
                        .filter(|s| s.kind == BA_SNOW_SOLID_DEFORMING_MESH)
                        .map(|s| s.id)
                        .collect();
                    let deform_actor_ids: Vec<u32> = args
                        .solids
                        .iter()
                        .filter(|s| s.kind == BA_SNOW_SOLID_ACTOR)
                        .map(|s| s.id)
                        .collect();
                    let (sampled_deform_meshes, sampled_deform_actors) =
                        crate::actor::sample_engine_deforming_batch(
                            ctx,
                            &deform_mesh_ids,
                            &deform_actor_ids,
                            args.c.last_frame,
                        )?;
                    let mut local_map = HashMap::with_capacity(refs.len());
                    for &id in &refs {
                        let local = dynamics::ensure_overlay_mesh(ctx, id)?;
                        local_map.insert(id, local);
                    }
                    {
                        let doc = ctx.overlay.ensure_doc();
                        for &id in &refs {
                            let local = *local_map
                                .get(&id)
                                .ok_or_else(|| invalid("snow overlay mesh mapping is stale"))?;
                            let pose = sampled
                                .get(&id)
                                .and_then(|poses| poses.first())
                                .ok_or_else(|| invalid("missing snow mesh frame 0 pose"))?;
                            let mesh = doc
                                .scene
                                .meshes
                                .get_mut(local as usize)
                                .ok_or_else(|| invalid("snow overlay mesh mapping is stale"))?;
                            mesh.transform = pose.clone();
                            doc.edited = true;
                        }
                    }
                    let mut mapped_solids = Vec::with_capacity(args.solids.len());
                    for solid in &args.solids {
                        let mut mapped = *solid;
                        if mapped.kind == BA_SNOW_SOLID_MESH {
                            mapped.id = *local_map
                                .get(&solid.id)
                                .ok_or_else(|| invalid("unknown snow solid object"))?;
                        }
                        mapped_solids.push(mapped);
                    }
                    let mapped_receivers = args
                        .receivers
                        .iter()
                        .map(|id| {
                            local_map
                                .get(id)
                                .copied()
                                .ok_or_else(|| invalid("unknown snow receiver object"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut mapped_volumes = Vec::with_capacity(args.volumes.len());
                    for volume in &args.volumes {
                        let mut mapped = *volume;
                        if mapped.kind == 2 {
                            mapped.id = *local_map
                                .get(&volume.id)
                                .ok_or_else(|| invalid("unknown snow volume object"))?;
                        }
                        mapped_volumes.push(mapped);
                    }
                    let (effective_cache, auto_cache) = match args.cache {
                        Some(dir) => (Some(dir), false),
                        None => match ctx.overlay.default_snow_cache_dir.clone() {
                            Some(dir) => (Some(dir), true),
                            None => (None, false),
                        },
                    };
                    let doc = ctx.overlay.ensure_doc();
                    let mut colliders = Vec::with_capacity(mapped_solids.len());
                    let mut feedback_targets = Vec::with_capacity(mapped_solids.len());
                    for (i, solid) in mapped_solids.iter().enumerate() {
                        if solid.kind == BA_SNOW_SOLID_MESH {
                            let engine_id = args.solids[i].id;
                            let poses = sampled
                                .get(&engine_id)
                                .ok_or_else(|| invalid("missing snow solid poses"))?;
                            let collider = solid_from_engine(doc, *solid, i, poses)?;
                            let track_contact = collider.track_contact;
                            colliders.push(collider);
                            if track_contact {
                                let vertex_count = doc
                                    .scene
                                    .meshes
                                    .get(solid.id as usize)
                                    .map_or(0, |mesh| mesh.geometry.positions.len());
                                feedback_targets.push(vec![crate::actor::SampledDeformingPart {
                                    object_id: engine_id,
                                    object_name: solid_names
                                        .get(&engine_id)
                                        .cloned()
                                        .unwrap_or_default(),
                                    vertex_offset: 0,
                                    vertex_count,
                                }]);
                            } else {
                                feedback_targets.push(Vec::new());
                            }
                        } else if solid.kind == BA_SNOW_SOLID_DEFORMING_MESH {
                            validate_solid(solid)?;
                            let entry = sampled_deform_meshes
                                .get(&args.solids[i].id)
                                .ok_or_else(|| invalid("missing deforming snow solid mesh"))?;
                            colliders.push(finish_collider(
                                solid,
                                i,
                                ColliderShape::DeformingMesh(entry.mesh.clone()),
                                Vec::new(),
                                false,
                            ));
                            feedback_targets.push(entry.parts.clone());
                        } else if solid.kind == BA_SNOW_SOLID_ACTOR {
                            validate_solid(solid)?;
                            let entry = sampled_deform_actors
                                .get(&args.solids[i].id)
                                .ok_or_else(|| invalid("missing deforming snow actor"))?;
                            colliders.push(finish_collider(
                                solid,
                                i,
                                ColliderShape::DeformingMesh(entry.mesh.clone()),
                                Vec::new(),
                                false,
                            ));
                            feedback_targets.push(entry.parts.clone());
                        } else {
                            colliders.push(solid_from_engine(doc, *solid, i, &[])?);
                            feedback_targets.push(Vec::new());
                        }
                    }
                    let (snow_covers, snow_volumes) = build_covers_and_volumes(
                        doc,
                        &args.covers,
                        &mapped_receivers,
                        &mapped_volumes,
                    )?;
                    finish_snow_source(
                        doc,
                        args.c,
                        args.mats,
                        colliders,
                        snow_covers,
                        snow_volumes,
                        args.wind,
                        args.fall,
                        args.powder,
                        local_look,
                        effective_cache,
                        auto_cache,
                        &prev_snow,
                        feedback_targets,
                    )
                })();
                match outcome {
                    Ok(index) => {
                        let target_ids: Vec<u32> = {
                            let doc = ctx.overlay.ensure_doc();
                            doc.edited = true;
                            doc.film
                                .snow
                                .get(index as usize)
                                .and_then(|arc| arc.lock().ok())
                                .map(|sn| {
                                    sn.feedback_targets()
                                        .iter()
                                        .flatten()
                                        .map(|part| part.object_id)
                                        .collect()
                                })
                                .unwrap_or_default()
                        };
                        for object_id in target_ids {
                            if let Ok((obj_h, _)) = ctx.resolve_mesh_object(object_id) {
                                splice_snow_contact_object_materials(ctx.engine, obj_h)
                                    .map_err(engine)?;
                            }
                        }
                        ctx.overlay.snow_sources_gen = ctx.overlay.snow_sources_gen.wrapping_add(1);
                        ctx.mark_edited();
                        Ok(index)
                    }
                    Err(error) => {
                        let doc = ctx.overlay.ensure_doc();
                        doc.film.snow = saved_snow;
                        if prepared_now {
                            ctx.overlay.snow_turn_prepared = false;
                            ctx.overlay.prev_snow.clear();
                        }
                        Err(error)
                    }
                }
            })?;
            unsafe { out.write(index) };
            return Ok(());
        }
        with(&SCENES, scene, |d| {
            let mut colliders = Vec::with_capacity(args.solids.len());
            let mut feedback_targets = Vec::with_capacity(args.solids.len());
            for (i, solid) in args.solids.iter().enumerate() {
                let col = solid_from_c(d, *solid, i, args.c.last_frame)?;
                let track_mesh_contact = solid.kind == BA_SNOW_SOLID_MESH && col.track_contact;
                if (solid.kind == BA_SNOW_SOLID_DEFORMING_MESH || track_mesh_contact)
                    && let Some(obj) = d.scene.meshes.get(solid.id as usize)
                {
                    feedback_targets.push(vec![crate::actor::SampledDeformingPart {
                        object_id: solid.id,
                        object_name: obj.name.clone(),
                        vertex_offset: 0,
                        vertex_count: obj.geometry.positions.len(),
                    }]);
                } else {
                    feedback_targets.push(Vec::new());
                }
                colliders.push(col);
            }
            let (snow_covers, snow_volumes) =
                build_covers_and_volumes(d, &args.covers, &args.receivers, &args.volumes)?;
            let index = finish_snow_source(
                d,
                args.c,
                args.mats,
                colliders,
                snow_covers,
                snow_volumes,
                args.wind,
                args.fall,
                args.powder,
                args.look,
                args.cache,
                false,
                &[],
                feedback_targets,
            )?;
            let target_ids: Vec<u32> = d
                .film
                .snow
                .get(index as usize)
                .and_then(|arc| arc.lock().ok())
                .map(|sn| {
                    sn.feedback_targets()
                        .iter()
                        .flatten()
                        .map(|part| part.object_id)
                        .collect()
                })
                .unwrap_or_default();
            for object_id in target_ids {
                splice_snow_contact_doc_object(d, object_id)?;
            }
            unsafe { out.write(index) };
            d.edited = true;
            Ok(())
        })
    })
}

fn with_snow_source_ref<T>(
    scene: u64,
    index: u32,
    f: impl FnOnce(&Source) -> Result<T>,
) -> Result<T> {
    if engine::is_engine_scene(scene) {
        engine::with_engine(scene, |ctx| {
            let doc = ctx
                .overlay
                .doc
                .as_ref()
                .ok_or_else(|| invalid("snow index"))?;
            let source = doc
                .film
                .snow
                .get(index as usize)
                .ok_or_else(|| invalid("snow index"))?;
            let guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
            f(&guard)
        })
    } else {
        with(&SCENES, scene, |d| {
            let source = d
                .film
                .snow
                .get(index as usize)
                .ok_or_else(|| invalid("snow index"))?;
            let guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
            f(&guard)
        })
    }
}

/// # Safety
/// out points to one writable BaSnowStats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_stats(
    scene: u64,
    index: u32,
    out: *mut BaSnowStats,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        with_snow_source_ref(scene, index, |source| {
            unsafe { out.write(source.stats) };
            Ok(())
        })
    })
}

/// # Safety
/// out points to six writable floats: linear then angular impulse.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_contact(
    scene: u64,
    index: u32,
    solid: u32,
    out: *mut f32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        with_snow_source_ref(scene, index, |source| {
            if solid as usize >= source.solid_count {
                return Err(invalid("snow solid index"));
            }
            let load = source
                .session
                .as_ref()
                .filter(|s| s.solver().config().measure_contact)
                .and_then(|s| s.solver().contact().get(solid as usize).copied())
                .or_else(|| {
                    source
                        .last_contact
                        .as_ref()
                        .and_then(|c| c.get(solid as usize).copied())
                })
                .ok_or_else(|| {
                    invalid("no contact load: set measure_contact and solve this frame uncached")
                })?;
            let values = [
                load.impulse[0],
                load.impulse[1],
                load.impulse[2],
                load.angular_impulse[0],
                load.angular_impulse[1],
                load.angular_impulse[2],
            ];
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out.as_ptr(), values.len()) };
            Ok(())
        })
    })
}

/// Read accumulated per-vertex snow contact feedback (`snow_pack`, `snow_wet`,
/// `snow_stain` RGBA — 6 floats per vertex) for a tracked deforming/actor solid.
///
/// Uses the length-query protocol: `out` may be null to query `out_len` (in `f32`
/// elements, i.e. `6 * vertex_count`).
///
/// # Safety
/// `out_len` must be writable; when non-null, `out` must hold at least `cap` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_vertex_contact(
    scene: u64,
    index: u32,
    solid: u32,
    out: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        let out_len = pointer(out_len)?;
        let flat = with_snow_source_ref(scene, index, |source| {
            if solid as usize >= source.solid_count {
                return Err(invalid("snow solid index"));
            }
            let contacts = if let Some(session) = &source.session {
                session
                    .vertex_contact(solid as usize)
                    .map_err(|e| engine(e.to_string()))?
            } else if let Some(Some(saved)) = source.last_vertex_contact.get(solid as usize) {
                saved.clone()
            } else {
                return Ok(Vec::new());
            };
            let mut buf = Vec::with_capacity(contacts.len() * 6);
            for c in contacts {
                buf.extend_from_slice(&[
                    c.snow_pack,
                    c.snow_wet,
                    c.snow_stain[0],
                    c.snow_stain[1],
                    c.snow_stain[2],
                    c.snow_stain[3],
                ]);
            }
            Ok(buf)
        })?;
        unsafe { out_len.write(flat.len()) };
        if flat.is_empty() {
            return Ok(());
        }
        if out.is_null() || cap < flat.len() {
            return Err((
                BaStatus::BufferTooSmall,
                format!(
                    "output buffer too small: need {} floats, have {cap}",
                    flat.len()
                ),
            ));
        }
        let out = pointer(out)?;
        unsafe { std::ptr::copy_nonoverlapping(flat.as_ptr(), out.as_ptr(), flat.len()) };
        Ok(())
    })
}

/// Solve snow source `index` up to `frame` (if not already solved) and write
/// accumulated `snow_pack` (float), `snow_wet` (float), and `snow_stain` (RGBA)
/// point attributes directly onto every registered deforming/actor solid mesh.
///
/// # Safety
/// `scene` must be a valid scene handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_apply_contact(
    scene: u64,
    index: u32,
    frame: u32,
) -> BaStatus {
    boundary(|| {
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                let source_arc = {
                    let doc = ctx
                        .overlay
                        .doc
                        .as_ref()
                        .ok_or_else(|| invalid("snow index"))?;
                    doc.film
                        .snow
                        .get(index as usize)
                        .cloned()
                        .ok_or_else(|| invalid("snow index"))?
                };
                let items = {
                    let mut guard = source_arc
                        .lock()
                        .map_err(|_| engine("snow source poisoned"))?;
                    let snow_frame = guard
                        .frame_for_export(frame)
                        .map_err(|e| engine(format!("{e:#}")))?;
                    guard
                        .collect_feedback_from_frame(&snow_frame)
                        .map_err(|e| engine(format!("{e:#}")))?
                };
                for (part, contacts) in items {
                    let Ok((obj_h, mesh_h)) = ctx.resolve_mesh_object(part.object_id) else {
                        continue;
                    };
                    let Ok(geo) = ctx.engine.mesh_geometry(mesh_h) else {
                        continue;
                    };
                    if geo.positions.len() != contacts.len() {
                        continue;
                    }
                    let pack: Vec<f32> = contacts.iter().map(|c| c.snow_pack).collect();
                    let wet: Vec<f32> = contacts.iter().map(|c| c.snow_wet).collect();
                    let mut stain = Vec::with_capacity(contacts.len() * 4);
                    for c in &contacts {
                        stain.extend_from_slice(&c.snow_stain);
                    }
                    engine::mesh_ops::set_attribute(ctx, part.object_id, "snow_pack", 0, 1, &pack)?;
                    engine::mesh_ops::set_attribute(ctx, part.object_id, "snow_wet", 0, 1, &wet)?;
                    engine::mesh_ops::set_attribute(
                        ctx,
                        part.object_id,
                        "snow_stain",
                        0,
                        4,
                        &stain,
                    )?;
                    splice_snow_contact_object_materials(ctx.engine, obj_h).map_err(engine)?;
                }
                Ok(())
            });
        }
        with(&SCENES, scene, |d| {
            let source_arc = d
                .film
                .snow
                .get(index as usize)
                .cloned()
                .ok_or_else(|| invalid("snow index"))?;
            let items = {
                let mut guard = source_arc
                    .lock()
                    .map_err(|_| engine("snow source poisoned"))?;
                let snow_frame = guard
                    .frame_for_export(frame)
                    .map_err(|e| engine(format!("{e:#}")))?;
                guard
                    .collect_feedback_from_frame(&snow_frame)
                    .map_err(|e| engine(format!("{e:#}")))?
            };
            for (part, contacts) in items {
                let Some(mesh) = d.scene.meshes.get(part.object_id as usize) else {
                    continue;
                };
                if mesh.geometry.positions.len() != contacts.len() {
                    continue;
                }
                let pack: Vec<[f32; 4]> = contacts
                    .iter()
                    .map(|c| [c.snow_pack, c.snow_pack, c.snow_pack, 1.0])
                    .collect();
                let wet: Vec<[f32; 4]> = contacts
                    .iter()
                    .map(|c| [c.snow_wet, c.snow_wet, c.snow_wet, 1.0])
                    .collect();
                let stain: Vec<[f32; 4]> = contacts.iter().map(|c| c.snow_stain).collect();
                d.film
                    .objects
                    .attrs
                    .insert((part.object_id, "snow_pack".to_owned()), (false, pack));
                d.film
                    .objects
                    .attrs
                    .insert((part.object_id, "snow_wet".to_owned()), (false, wet));
                d.film
                    .objects
                    .attrs
                    .insert((part.object_id, "snow_stain".to_owned()), (false, stain));
                splice_snow_contact_doc_object(d, part.object_id)?;
                d.edited = true;
            }
            Ok(())
        })
    })
}
/// Return (or create and install) the shared built-in `Snow.Look` Cycles material
/// so static terrain, snowbanks, and boughs match `ba-snow-gpu` surfaces and
/// coupled snow-liquid staining/wetting in one call. Reuses `Snow.Look` if present.
///
/// # Safety
/// `out` points to one writable `u32` receiving the material handle id.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_look(scene: u64, out: *mut u32) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        if engine::is_engine_scene(scene) {
            let id = engine::with_engine(scene, |ctx| {
                let (doc_id, graph, meta) = {
                    let doc = ctx.overlay.ensure_doc();
                    let doc_id = builtin_snow_material(doc)?;
                    let graph = doc
                        .textures
                        .graphs
                        .get(&(doc_id as usize))
                        .cloned()
                        .ok_or_else(|| invalid("missing built-in Snow.Look graph"))?;
                    (doc_id, graph, snow_optics_meta())
                };
                let handle = match ctx
                    .engine
                    .find(ba_core::dom::Kind::Material, snow_recipe::SNOW_MATERIAL)
                {
                    Ok(handle) => {
                        if ctx
                            .engine
                            .node_tree(handle)
                            .map_err(engine::shim_err)?
                            .is_none()
                        {
                            engine::shader_ops::install_material_graph(
                                ctx.engine,
                                handle,
                                &graph,
                                Some(&meta),
                            )?;
                        }
                        handle
                    }
                    Err(_) => {
                        let handle = ctx
                            .engine
                            .create(ba_core::dom::Kind::Material, snow_recipe::SNOW_MATERIAL)
                            .map_err(engine::shim_err)?;
                        engine::shader_ops::install_material_graph(
                            ctx.engine,
                            handle,
                            &graph,
                            Some(&meta),
                        )?;
                        handle
                    }
                };
                ctx.overlay
                    .materialized_materials
                    .insert((doc_id as u64, 0), snow_recipe::SNOW_MATERIAL.to_owned());
                Ok(ctx.intern_material(handle))
            })?;
            unsafe { out.write(id) };
            return Ok(());
        }
        with(&SCENES, scene, |d| {
            let id = builtin_snow_material(d)?;
            d.edited = true;
            unsafe { out.write(id) };
            Ok(())
        })
    })
}

/// # Safety
/// name is a NUL-terminated UTF-8 preset; out receives the material.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_snow_material(
    name: *const c_char,
    out: *mut BaSnowMaterial,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let out = pointer(out)?;
        let material = SnowMaterial::named(&name).map_err(|e| invalid(&e.to_string()))?;
        unsafe { out.write(BaSnowMaterial::from(material)) };
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> bool {
        let ok = ba_fluid_gpu::gpu_context::gpu_available();
        if !ok {
            eprintln!("no GPU adapter; skipped");
        }
        ok
    }

    fn scene() -> u64 {
        let mut s = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut s) }, BaStatus::Ok);
        s
    }

    fn base_config(last_frame: u32) -> BaSnowConfig {
        BaSnowConfig {
            cell: 0.04,
            fps: 24.0,
            min: [-0.5, -0.5, -0.1],
            max: [0.5, 0.5, 1.0],
            gravity: [0.0, 0.0, -9.81],
            substeps: 2,
            courant: 0.45,
            rest_speed: 0.03,
            rest_frames: 5,
            measure_contact: 0,
            last_frame,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn snow_args(
        _s: u64,
        scene_id: u64,
        cfg: &BaSnowConfig,
        materials: &[BaSnowMaterial],
        solids: &[BaSnowSolid],
        covers: &[BaSnowCover],
        receivers: &[u32],
        volumes: &[BaSnowVolume],
        look: &BaSnowLook,
        cache: Option<&std::ffi::CStr>,
    ) -> BaStatus {
        let mut out = 0u32;
        unsafe {
            ba_scene_snow(
                scene_id,
                cfg,
                materials.as_ptr(),
                materials.len(),
                solids.as_ptr(),
                solids.len(),
                covers.as_ptr(),
                covers.len(),
                receivers.as_ptr(),
                receivers.len(),
                volumes.as_ptr(),
                volumes.len(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                look,
                cache.map_or(std::ptr::null(), |c| c.as_ptr()),
                &mut out,
            )
        }
    }

    #[test]
    fn snow_material_and_null_or_bad_arguments() {
        let mut material = BaSnowMaterial {
            density: 0.0,
            ..Default::default()
        };
        assert_eq!(
            unsafe { ba_snow_material(c"powder".as_ptr(), &mut material) },
            BaStatus::Ok
        );
        assert_eq!(material.density, 130.0);
        assert_eq!(
            unsafe { ba_snow_material(c"crunchy".as_ptr(), &mut material) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_snow_material(std::ptr::null(), &mut material) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_snow_material(c"packed".as_ptr(), std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        let s = scene();
        let cfg = base_config(0);
        let mat = [BaSnowMaterial::default()];
        let look = BaSnowLook::default();
        let mut out = 99u32;
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    std::ptr::null(),
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            BaStatus::InvalidArgument
        );
        let bad_solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_MESH,
            id: 99,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[bad_solid], &[], &[], &[], &look, None),
            BaStatus::InvalidArgument
        );
        let cover = BaSnowCover {
            first_receiver: 0,
            receiver_count: 1,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[cover], &[99], &[], &look, None),
            BaStatus::InvalidArgument
        );
        let bad_volume = BaSnowVolume {
            kind: 2,
            id: 99,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[], &[], &[bad_volume], &look, None),
            BaStatus::InvalidArgument
        );
        let bad_look = BaSnowLook {
            snow_material: 7,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[], &[], &[], &bad_look, None),
            BaStatus::InvalidArgument
        );
        let solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p1: [0.0, 0.0, 1.0],
            ..Default::default()
        };
        snow_args(s, s, &cfg, &mat, &[solid], &[], &[], &[], &look, None);
        let mut stats = BaSnowStats::default();
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, &mut stats) },
            BaStatus::Ok
        );
        assert_eq!(stats.particles, 0);
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 5, &mut stats) },
            BaStatus::InvalidArgument
        );
        let mut contact = [0.0f32; 6];
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 0, contact.as_mut_ptr()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 1, contact.as_mut_ptr()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 0, std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    type SurfaceFrame = (Vec<[f32; 3]>, Vec<u32>, Vec<[f32; 4]>, u64, u32);

    fn surface_frame(s: u64, frame: u32) -> SurfaceFrame {
        with(&SCENES, s, |d| {
            let sample = d.film.sample(&d.scene, frame)?;
            let (idx, mesh) = sample
                .scene
                .meshes
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == "Snow.0.Surface")
                .ok_or_else(|| invalid("missing Snow.0.Surface"))?;
            assert!(!mesh.geometry.positions.is_empty());
            assert!(!mesh.geometry.face_offsets.is_empty());
            let attr = sample
                .rain
                .iter()
                .find(|(i, label, _)| *i == idx && *label == ".cycles.attr.snow_state")
                .ok_or_else(|| invalid("missing snow_state attribute"))?;
            assert_eq!(attr.2.len(), mesh.geometry.positions.len());
            assert!(sample.normals.iter().any(|(i, _)| *i == idx));
            let a = mesh.geometry.positions.clone();
            let b = mesh
                .geometry
                .corner_verts
                .iter()
                .map(|&v| v as u32)
                .collect();
            let attr_values = attr.2.clone();
            let guard = d.film.snow[0].lock().map_err(|_| engine("snow poisoned"))?;
            let steps = guard.sim_steps();
            let current = guard
                .session
                .as_ref()
                .map_or(u32::MAX, |s| s.current_frame());
            Ok((a, b, attr_values, steps, current))
        })
        .unwrap()
    }

    #[test]
    fn snow_look_graphs_contain_recipe_and_validate() {
        let mut d = Document::default();
        let graph = built_snow_graph(&mut d, snow_recipe::GRAIN, snow_recipe::SPARKLE).unwrap();
        for ty in [
            "attribute",
            "separate_color",
            "geometry",
            "map_range",
            "rgb_ramp",
            "noise_texture",
            "vector_math",
            "bump",
            "principled_bsdf",
            "voronoi_texture",
            "glossy_bsdf",
            "add_closure",
            "light_path",
            "camera_info",
        ] {
            assert!(
                graph.nodes.values().any(|n| n.ty == ty),
                "snow graph missing {ty}"
            );
        }
        // Sparkle must use Add Shader (never Mix Shader) so non-glinting facets
        // do not become dark specks.
        assert!(
            !graph.nodes.values().any(|n| n.ty == "mix_closure"),
            "snow graph must not use mix_closure for sparkle"
        );
        assert_eq!(
            graph
                .nodes
                .values()
                .filter(|n| n.ty == "noise_texture")
                .count(),
            5
        );
        assert_eq!(
            graph.nodes.values().filter(|n| n.ty == "map_range").count(),
            58
        );
        assert_eq!(graph.nodes.values().filter(|n| n.ty == "bump").count(), 8);
        assert_eq!(
            graph
                .nodes
                .values()
                .filter(|n| n.ty == "voronoi_texture")
                .count(),
            5
        );
        for scale in [
            snow_recipe::VORONOI_SCALE,
            snow_recipe::VORONOI_SCALE_MID,
            snow_recipe::VORONOI_SCALE_FAR,
        ] {
            assert!(
                graph.nodes.values().any(|n| n.ty == "voronoi_texture"
                    && n.params.get("scale") == Some(&ba_scene_graph::shader::Value::F32(scale))),
                "snow graph missing sparkle voronoi scale {scale}"
            );
        }
        for attr in ["snow_pack", "snow_stain_fac", "snow_wet", "snow_grit"] {
            assert!(
                graph.nodes.values().any(|n| {
                    n.ty == "attribute"
                        && n.params.get("attribute")
                            == Some(&ba_scene_graph::shader::Value::Str(attr.to_owned()))
                        && n.params.get("missing")
                            == Some(&ba_scene_graph::shader::Value::F3([0.0, 0.0, 0.0]))
                        && n.params.get("missing_alpha")
                            == Some(&ba_scene_graph::shader::Value::F32(0.0))
                }),
                "snow graph missing optional zero-default attribute {attr}"
            );
        }
        // Subsurface weight must be gated by Light Path -> Is Camera Ray.
        let sss_link = graph
            .links
            .iter()
            .find(|l| l.dst == 1 && l.inlet == "subsurface_weight")
            .expect("subsurface_weight must be linked");
        let sss_gate = &graph.nodes[&sss_link.src];
        assert_eq!(sss_gate.ty, "math");
        assert_eq!(
            sss_gate.params.get("math_type"),
            Some(&ba_scene_graph::shader::Value::Enum("multiply".to_owned()))
        );
        assert!(
            graph.links.iter().any(|l| l.dst == sss_link.src
                && l.out == "is_camera_ray"
                && graph.nodes[&l.src].ty == "light_path"),
            "subsurface_weight must be multiplied by light_path.is_camera_ray"
        );
        let sss_weight = graph
            .links
            .iter()
            .find(|l| l.dst == sss_link.src && l.inlet == "value1")
            .and_then(|l| graph.nodes.get(&l.src))
            .expect("subsurface_weight must be driven by a map_range node");
        assert_eq!(sss_weight.ty, "map_range");
        assert_eq!(
            sss_weight.params.get("to_min"),
            Some(&ba_scene_graph::shader::Value::F32(
                snow_recipe::SUBSURFACE_WEIGHT
            ))
        );
        assert_eq!(
            sss_weight.params.get("to_max"),
            Some(&ba_scene_graph::shader::Value::F32(0.0)),
            "thin/exposed snow edges must gate subsurface_weight down to 0.0"
        );
        assert!(
            graph.links.iter().any(|l| {
                l.out == "alpha"
                    && graph.nodes[&l.src].ty == "attribute"
                    && graph.nodes[&l.src].params.get("attribute")
                        == Some(&ba_scene_graph::shader::Value::Str(
                            ".cycles.attr.snow_state".to_owned(),
                        ))
            }),
            "snow_state.alpha must drive thin-edge subsurface damping"
        );
        let principled = &graph.nodes[&1];
        assert_eq!(
            principled.params.get("diffuse_roughness"),
            Some(&ba_scene_graph::shader::Value::F32(
                snow_recipe::DIFFUSE_ROUGHNESS
            ))
        );
        assert_eq!(
            principled.params.get("subsurface_anisotropy"),
            Some(&ba_scene_graph::shader::Value::F32(
                snow_recipe::SUBSURFACE_ANISOTROPY
            ))
        );
        // Multi-scale sparkle must read Camera Data -> View Distance.
        assert!(
            graph
                .links
                .iter()
                .any(|l| l.out == "view_distance" && graph.nodes[&l.src].ty == "camera_info"),
            "sparkle must be driven by camera_info.view_distance"
        );
        assert!(graph.nodes.values().any(|n| {
            n.ty == "attribute"
                && n.params.get("attribute")
                    == Some(&ba_scene_graph::shader::Value::Str(
                        ".cycles.attr.snow_glaze".to_owned(),
                    ))
                && n.params.get("missing")
                    == Some(&ba_scene_graph::shader::Value::F3([0.0, 0.0, 0.0]))
        }));
        assert!(graph.nodes.values().any(|n| {
            n.ty == "attribute"
                && n.params.get("attribute")
                    == Some(&ba_scene_graph::shader::Value::Str(
                        ".cycles.attr.snow_state".to_owned(),
                    ))
        }));
        assert!(graph.nodes.values().any(|n| {
            n.ty == "attribute"
                && n.params.get("attribute")
                    == Some(&ba_scene_graph::shader::Value::Str(
                        ".cycles.attr.snow_stain".to_owned(),
                    ))
                && n.params.get("missing")
                    == Some(&ba_scene_graph::shader::Value::F3([0.0, 0.0, 0.0]))
                && n.params.get("missing_alpha") == Some(&ba_scene_graph::shader::Value::F32(0.0))
        }));
        // Color-length gate ensures static meshes without snow_stain stay bright dry white snow
        // even in renderers where missing attribute alpha defaults to 1.0.
        assert!(graph.nodes.values().any(|n| {
            n.ty == "vector_math"
                && n.params.get("math_type")
                    == Some(&ba_scene_graph::shader::Value::Enum("length".to_owned()))
        }));
        assert!(graph.nodes.values().any(|n| {
            n.ty == "glossy_bsdf"
                && n.params.get("roughness")
                    == Some(&ba_scene_graph::shader::Value::F32(
                        snow_recipe::MIRROR_ROUGHNESS,
                    ))
        }));
        assert!(graph.links.iter().any(|l| l.dst == 0
            && l.inlet == "surface"
            && graph.nodes[&l.src].ty == "add_closure"));
        assert_eq!(d.textures.arrays.len(), 1);
        let (bytes, strings) = graph.encode().unwrap();
        ba_scene_graph::shader::validate(&bytes, &strings).unwrap();

        let flake = built_flake_graph().unwrap();
        let params = &flake.nodes[&1].params;
        assert_eq!(
            params.get("ior"),
            Some(&ba_scene_graph::shader::Value::F32(snow_recipe::FLAKE_IOR))
        );
        assert_eq!(
            params.get("transmission"),
            Some(&ba_scene_graph::shader::Value::F32(
                snow_recipe::FLAKE_TRANSMISSION
            ))
        );
        let (bytes, strings) = flake.encode().unwrap();
        ba_scene_graph::shader::validate(&bytes, &strings).unwrap();
    }

    #[test]
    fn snow_recipe_dry_optics_stay_bright_matte_and_bump_strength_is_bounded() {
        // Dry snow albedo remains bright and subtly cool-blue across compaction.
        for (i, c) in snow_recipe::TINT_COLORS.iter().enumerate() {
            let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            assert!(y >= 0.90, "dry snow stop {i} luma {y:.3} < 0.90");
            assert!(c[0] >= 0.88, "dry snow stop {i} red {:.3} < 0.88", c[0]);
            assert!(
                c[2] >= c[1] && c[1] >= c[0],
                "dry snow stop {i} must preserve red-biased ice absorption: {c:?}"
            );
        }
        const {
            assert!(snow_recipe::ROUGH_RANGE[2] >= 0.80);
            assert!(snow_recipe::ROUGH_RANGE[3] >= 0.70);
            assert!(
                snow_recipe::SUBSURFACE_WEIGHT >= 0.80 && snow_recipe::SUBSURFACE_WEIGHT <= 1.0
            );
            // Pendular-regime moist packed snow (0.05..0.08) stays above the darkening floor.
            assert!(snow_recipe::WET_STATE_RANGE[0] >= 0.08);
            assert!(snow_recipe::WET_STATE_RANGE[0] <= 0.12);
        }
        // Even with extreme caller grain, every bump strength stays in [0, 1] so
        // Cycles never extrapolates shading normals below the geometric horizon.
        let mut d = Document::default();
        let g = built_snow_graph(&mut d, 5.0, snow_recipe::SPARKLE).unwrap();
        for (id, node) in &g.nodes {
            if node.ty != "bump" {
                continue;
            }
            if let Some(link) = g.links.iter().find(|l| l.dst == *id && l.inlet == "strength") {
                let src = &g.nodes[&link.src];
                if src.ty == "map_range" {
                    for key in ["to_min", "to_max"] {
                        if let Some(ba_scene_graph::shader::Value::F32(v)) = src.params.get(key) {
                            assert!(
                                (0.0..=1.0).contains(v),
                                "bump {id} strength {key}={v} exceeds [0, 1]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn default_look_creates_shared_snow_and_flake_materials_once() {
        let mut d = Document::default();
        let first = ResolvedLook::new(&mut d, BaSnowLook::default()).unwrap();
        assert_eq!(d.scene.materials.len(), 2);
        assert_eq!(d.textures.graphs.len(), 2);
        assert_eq!(
            d.scene.materials[first.snow_material as usize].name,
            snow_recipe::SNOW_MATERIAL
        );
        assert_eq!(
            d.scene.materials[first.flake_material as usize].name,
            snow_recipe::FLAKE_MATERIAL
        );
        assert_ne!(first.snow_material, first.flake_material);
        assert_eq!(first.powder_material, first.flake_material);

        let second = ResolvedLook::new(&mut d, BaSnowLook::default()).unwrap();
        assert_eq!(second.snow_material, first.snow_material);
        assert_eq!(second.flake_material, first.flake_material);
        assert_eq!(second.powder_material, first.powder_material);
        assert_eq!(d.scene.materials.len(), 2);

        let custom = ResolvedLook::new(
            &mut d,
            BaSnowLook {
                snow_material: first.flake_material,
                flake_material: first.snow_material,
                powder_material: first.snow_material,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(custom.snow_material, first.flake_material);
        assert_eq!(custom.flake_material, first.snow_material);
        assert_eq!(custom.powder_material, first.snow_material);
        assert_eq!(d.scene.materials.len(), 2);
    }

    #[test]
    fn ba_scene_snow_look_reuses_shared_material_in_doc_and_engine() {
        // Document-backed scene
        let s = scene();
        assert_eq!(
            unsafe { ba_scene_snow_look(s, std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        let mut first = u32::MAX;
        let mut second = u32::MAX;
        assert_eq!(unsafe { ba_scene_snow_look(s, &mut first) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_snow_look(s, &mut second) }, BaStatus::Ok);
        assert_eq!(first, second);
        with(&SCENES, s, |d| {
            assert_eq!(d.scene.materials.len(), 1);
            assert_eq!(
                d.scene.materials[first as usize].name,
                snow_recipe::SNOW_MATERIAL
            );
            let look = ResolvedLook::new(d, BaSnowLook::default()).unwrap();
            assert_eq!(look.snow_material, first);
            Ok(())
        })
        .unwrap();
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);

        // NativeEngine-backed scene (direct-engine ba run path)
        let mut eng = ba_core::dom::NativeEngine::new().unwrap();
        let mut overlay = crate::engine::overlay::EngineOverlay::default();
        crate::with_engine_scene_overlay(&mut eng, &mut overlay, |es| {
            let mut a = u32::MAX;
            let mut b = u32::MAX;
            assert_eq!(unsafe { ba_scene_snow_look(es, &mut a) }, BaStatus::Ok);
            assert_eq!(unsafe { ba_scene_snow_look(es, &mut b) }, BaStatus::Ok);
            assert_eq!(a, b);
        });
        let mat_h = eng
            .find(ba_core::dom::Kind::Material, snow_recipe::SNOW_MATERIAL)
            .expect("Snow.Look installed in NativeEngine");
        assert!(eng.node_tree(mat_h).unwrap().is_some());
        assert_eq!(
            eng.items(ba_core::dom::Kind::Material)
                .into_iter()
                .filter(|&h| h == mat_h)
                .count(),
            1
        );
    }

    #[test]
    fn default_look_tiny_export_binds_snow_surface_material() {
        use ba_snow_gpu::SnowMesh;
        let dir = tempfile::tempdir().unwrap();
        let hash = [9u8; 32];
        let frame = SnowFrame {
            frame: 0,
            mesh: SnowMesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                indices: vec![0, 1, 2],
                surface: vec![[0.2, 0.1, 0.0, 1.0]; 3],
                velocities: vec![[0.0; 3]; 3],
                stain: Vec::new(),
                glaze: Vec::new(),
            },
            air: Vec::new(),
            ..Default::default()
        };
        cache::write_frame(&dir.path().join(hex::encode(&hash[..8])), &frame).unwrap();
        let mut d = Document::default();
        let look = ResolvedLook::new(&mut d, BaSnowLook::default()).unwrap();
        let mut source = Source::new(
            SnowSceneConfig::default(),
            hash,
            Some(dir.path().to_path_buf()),
            false,
            look,
            0,
            0,
        );
        let mut sample = film::Sample {
            scene: std::borrow::Cow::Borrowed(&d.scene),
            normals: Vec::new(),
            rain: Vec::new(),
            velocity: HashMap::new(),
            snow_mist: Vec::new(),
        };
        source.append(0, 0, &mut sample).unwrap();
        let mesh = sample
            .scene
            .meshes
            .iter()
            .find(|m| m.name == "Snow.0.Surface")
            .unwrap();
        assert!(!mesh.geometry.material_indices.is_empty());
        assert!(
            mesh.geometry
                .material_indices
                .iter()
                .all(|&m| m == look.snow_material as i32)
        );
        assert!(
            d.textures
                .graphs
                .contains_key(&(look.snow_material as usize))
        );
        d.scene = sample.scene.into_owned();
        let (descriptor, arena) = d.export(0, 8, 8, 1).unwrap();
        assert!(!descriptor.is_empty() && !arena.is_empty());
    }

    #[test]
    fn snow_box_on_plane_bakes_exports_and_caches() {
        if !gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let cache = CString::new(dir.path().to_str().unwrap()).unwrap();
        let cfg = base_config(3);
        let mat = [BaSnowMaterial::from(SnowMaterial::packed())];
        let solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p1: [0.0, 0.0, 1.0],
            ..Default::default()
        };
        let volume = BaSnowVolume {
            kind: 0,
            min: [-0.12, -0.12, 0.12],
            max: [0.12, 0.12, 0.28],
            velocity: [0.0; 3],
            material: 0,
            at_rest: 0,
            ..Default::default()
        };
        let look = BaSnowLook::default();
        let s = scene();
        assert_eq!(
            snow_args(
                s,
                s,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                Some(&cache),
            ),
            BaStatus::Ok
        );
        with(&SCENES, s, |d| {
            let sample = d.film.sample(&d.scene, 0)?;
            let (_, mesh) = sample
                .scene
                .meshes
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == "Snow.0.Surface")
                .ok_or_else(|| invalid("missing Snow.0.Surface"))?;
            let snow = d
                .scene
                .materials
                .iter()
                .position(|m| m.name == snow_recipe::SNOW_MATERIAL)
                .ok_or_else(|| invalid("missing default snow material"))?
                as i32;
            assert!(!mesh.geometry.material_indices.is_empty());
            assert!(
                mesh.geometry
                    .material_indices
                    .iter()
                    .all(|&material| material == snow)
            );
            assert!(d.textures.graphs.contains_key(&(snow as usize)));
            Ok(())
        })
        .unwrap();
        let (pos2, idx2, attr2, steps2, cur2) = surface_frame(s, 2);
        assert_eq!(steps2, 2);
        assert_eq!(cur2, 2);
        assert_eq!(attr2.len(), pos2.len());
        assert!(pos2.iter().all(|p| p.iter().all(|v| v.is_finite())));
        let mut stats = BaSnowStats::default();
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, &mut stats) },
            BaStatus::Ok
        );
        assert_eq!(stats.frame, 2);
        assert!(stats.particles > 0);
        with(&SCENES, s, |d| {
            let (descriptor, arena) = d.export(2, 64, 64, 1)?;
            assert!(!descriptor.is_empty() && !arena.is_empty());
            Ok(())
        })
        .unwrap();

        let (pos0, _, _, steps0, _) = surface_frame(s, 0);
        assert_eq!(steps0, 2, "cached frame 0 must not rebuild the session");
        assert!(!pos0.is_empty());
        assert_ne!(pos0, pos2);

        let s2 = scene();
        assert_eq!(
            snow_args(
                s2,
                s2,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                Some(&cache),
            ),
            BaStatus::Ok
        );
        let (warm2, warm_idx2, _, warm_steps2, _) = surface_frame(s2, 2);
        assert_eq!(warm_steps2, 0, "cache hit must execute zero steps");
        let cached2 = with(&SCENES, s, |d| {
            let guard = d.film.snow[0].lock().map_err(|_| engine("snow poisoned"))?;
            let dir = guard
                .cache_key_dir()
                .ok_or_else(|| invalid("missing cache dir"))?;
            let frame = cache::read_frame(&dir, 2).map_err(engine)?;
            Ok(frame.mesh.positions)
        })
        .unwrap();
        assert_eq!(warm2, cached2);
        assert_eq!(warm_idx2, idx2);
        let s3 = scene();
        assert_eq!(
            snow_args(
                s3,
                s3,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                None
            ),
            BaStatus::Ok
        );
        let (_, _, _, steps_forward, cur_forward) = surface_frame(s3, 2);
        assert_eq!(steps_forward, 2);
        assert_eq!(cur_forward, 2);
        let (back0, _, _, steps_back, cur_back) = surface_frame(s3, 0);
        assert!(!back0.is_empty());
        assert_ne!(back0, pos2);
        assert_eq!(steps_back, steps_forward);
        assert_eq!(cur_back, 0, "backward seek without cache rebuilds session");

        // Solving through `last_frame` with a cache flushes `.bsnow` and drops
        // the live GPU session immediately, while keeping stats and cached reads.
        let (pos3, _, _, steps3, cur3) = surface_frame(s, 3);
        assert!(!pos3.is_empty());
        assert_eq!(steps3, 3);
        assert_eq!(
            cur3,
            u32::MAX,
            "cached snow source must release its GPU session once last_frame completes"
        );
        let (pos3_cached, _, _, steps3_cached, cur3_cached) = surface_frame(s, 3);
        assert_eq!(pos3_cached.len(), pos3.len());
        assert_eq!(steps3_cached, 3, "re-reading last_frame must hit .bsnow cache");
        assert_eq!(cur3_cached, u32::MAX, "cache hit must not recreate GPU session");

        assert_eq!(unsafe { ba_scene_free(s3) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_free(s2) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    fn synthetic_snow_frame(frame: u32, verts: usize) -> SnowFrame {
        let mut positions = Vec::with_capacity(verts);
        let mut normals = Vec::with_capacity(verts);
        let mut surface = Vec::with_capacity(verts);
        let mut velocities = Vec::with_capacity(verts);
        for i in 0..verts {
            positions.push([
                (i % 64) as f32 * 0.1,
                (i / 64) as f32 * 0.1,
                frame as f32 * 0.01,
            ]);
            normals.push([0.0, 0.0, 1.0]);
            surface.push([0.4, 0.0, 0.1, 1.0]);
            velocities.push([0.0, 0.0, -0.05 * frame as f32]);
        }
        let mut indices = Vec::with_capacity((verts / 3) * 3);
        for t in 0..(verts / 3) as u32 {
            indices.extend_from_slice(&[t * 3, t * 3 + 1, t * 3 + 2]);
        }
        SnowFrame {
            frame,
            mesh: ba_snow_gpu::SnowMesh {
                positions,
                normals,
                indices,
                surface,
                velocities,
                stain: Vec::new(),
                glaze: Vec::new(),
            },
            air: Vec::new(),
            ..Default::default()
        }
    }

    #[test]
    fn coupled_snow_cache_stays_bounded_across_60_frames_and_reloads_from_disk() {
        let one = synthetic_snow_frame(0, 3_000);
        let one_bytes = snow_frame_heap_bytes(&one);
        assert!(one_bytes > 100_000);

        // Without cache_dir: strictly bounded by byte budget (O(1) with frame count), 0 disk writes.
        let budget = one_bytes * 2;
        let mut mem_only = CoupledSnowCache::with_limits(budget, None);
        let mut peak_bytes = 0usize;
        for f in 0..60u32 {
            mem_only.insert(f, synthetic_snow_frame(f, 3_000));
            peak_bytes = peak_bytes.max(mem_only.total_bytes());
            assert!(mem_only.total_bytes() <= budget);
            assert!(mem_only.contains(f));
        }
        assert!(mem_only.len() <= 2);
        assert!(!mem_only.contains(0));
        assert!(peak_bytes <= budget);

        // Even when a single frame exceeds the budget, the latest frame is always retained.
        let mut tiny = CoupledSnowCache::with_limits(1, None);
        for f in 0..10u32 {
            tiny.insert(f, synthetic_snow_frame(f, 3_000));
            assert_eq!(tiny.len(), 1);
            assert!(tiny.contains(f));
        }

        // With cache_dir: RAM window capped at <= 2 frames while all 60 frames reload via BSNOW002.
        let dir = tempfile::tempdir().unwrap();
        let mut disk_cache = CoupledSnowCache::with_limits(
            DEFAULT_SIM_RAM_BUDGET_BYTES,
            Some(DISK_BACKED_SNOW_RAM_WINDOW),
        );
        for f in 0..60u32 {
            let solved = synthetic_snow_frame(f, 3_000);
            cache::write_frame(dir.path(), &solved).unwrap();
            disk_cache.insert(f, solved);
            assert!(disk_cache.len() <= DISK_BACKED_SNOW_RAM_WINDOW);
            assert!(disk_cache.total_bytes() <= one_bytes * DISK_BACKED_SNOW_RAM_WINDOW);
        }
        assert!(!disk_cache.contains(0));
        assert!(!disk_cache.contains(17));
        assert!(cache::has_frame(dir.path(), 0));
        assert!(cache::has_frame(dir.path(), 17));
        for f in [0u32, 17, 42] {
            let expected =
                cache::decode(&cache::encode_v2(&synthetic_snow_frame(f, 3_000)).unwrap()).unwrap();
            let reloaded = cache::read_frame(dir.path(), f).unwrap();
            assert_eq!(reloaded, expected);
        }
    }

    #[test]
    fn sample_engine_matrices_keyframed_and_constrained_zero_bsg1_and_zero_actor_eval() {
        let mut eng = ba_core::dom::NativeEngine::init_default(false).unwrap();
        let tri = ba_core::dom::mesh::MeshGeometry {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            uvs: vec![],
            material_indices: vec![0],
            sharp_face: vec![true],
            sharp_edge: vec![false, false, false],
        };
        let ((), _) = crate::engine::with_engine_scene(&mut eng, |scene| {
            crate::engine::with_engine(scene, |ctx| {
                let solid_id = ctx.make_mesh_object("Boot", &tri, false)?;
                let follower_id = ctx.make_mesh_object("Follower", &tri, false)?;
                let child_id = ctx.make_mesh_object("Child", &tri, false)?;
                let recv_id = ctx.make_mesh_object("Ground", &tri, false)?;
                let solid = ctx.resolve_object(solid_id)?;
                let follower = ctx.resolve_object(follower_id)?;
                let child = ctx.resolve_object(child_id)?;
                let recv = ctx.resolve_object(recv_id)?;

                ctx.engine
                    .set_vec(recv, "location", &[3.0, -2.0, 0.5])
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .keyframes_insert_batch(
                        solid,
                        &[
                            (
                                "location".to_owned(),
                                vec![(0.0, vec![0.0, 0.0, 1.0]), (120.0, vec![6.0, -3.0, 4.0])],
                            ),
                            (
                                "rotation_euler".to_owned(),
                                vec![(0.0, vec![0.0, 0.0, 0.0]), (120.0, vec![0.0, 0.0, 1.0])],
                            ),
                            (
                                "scale".to_owned(),
                                vec![(0.0, vec![1.0, 1.0, 1.0]), (120.0, vec![2.0, 2.0, 2.0])],
                            ),
                        ],
                    )
                    .map_err(engine::shim_err)?;

                // Constrained collider copying Boot's location, plus a child parented to it.
                let con = ctx
                    .engine
                    .create_constraint(follower, "COPY_LOCATION", "FollowBoot")
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .set_ptr(con, "target", Some(solid))
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .set_ptr(child, "parent", Some(follower))
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .set_vec(child, "location", &[0.0, 1.5, -0.25])
                    .map_err(engine::shim_err)?;

                // Reference poses from full snapshot evaluation before installing the sentinel.
                let check_frames = [0u32, 1, 17, 60, 103, 120];
                let mut expected: HashMap<(&str, u32), Transform> = HashMap::new();
                for &frame in &check_frames {
                    ctx.engine
                        .frame_set(frame as i32)
                        .map_err(engine::shim_err)?;
                    ctx.engine.flush_deferred_eval().map_err(engine::shim_err)?;
                    let snap = ctx.engine.snapshot();
                    for name in ["Boot", "Follower", "Child"] {
                        let eid = ctx.engine.object_entity_id(name).unwrap();
                        let a = snap.entity(eid).unwrap().transform;
                        let m = glam::Mat4::from_cols_array(&[
                            a[0], a[4], a[8], 0.0, a[1], a[5], a[9], 0.0, a[2], a[6], a[10], 0.0,
                            a[3], a[7], a[11], 1.0,
                        ]);
                        expected.insert((name, frame), scene::transform_from_mat4(m).unwrap());
                    }
                }
                ctx.engine.frame_set(4).map_err(engine::shim_err)?;

                // Unrelated object with an invalid actor binding: any frame_set or
                // flush_deferred_eval call triggers refresh_frame_data() and fails.
                let sentinel = ctx
                    .engine
                    .create_object("ActorSentinel", None)
                    .map_err(engine::shim_err)?;
                ctx.engine
                    .idprop_set_bytes(
                        sentinel,
                        ba_core::dom::frame_data::BINDING_KEY,
                        b"invalid-actor-binding",
                    )
                    .map_err(engine::shim_err)?;
                assert!(
                    ctx.engine.flush_deferred_eval().is_err(),
                    "sentinel must fail if flush_deferred_eval runs"
                );

                let handles = vec![
                    (solid_id, solid),
                    (follower_id, follower),
                    (child_id, child),
                    (recv_id, recv),
                ];
                let solid_ids = HashSet::from([solid_id, follower_id, child_id]);
                let lower_before = ba_core::dom::eval::bsg_lower_calls();
                let sampled = sample_engine_matrices(ctx, &handles, &solid_ids, 120).expect(
                    "keyframed and constrained colliders must not evaluate unrelated actors",
                );
                assert_eq!(
                    ba_core::dom::eval::bsg_lower_calls(),
                    lower_before,
                    "sampling 120 frames must perform zero BSG1 re-lowerings"
                );
                assert_eq!(ctx.engine.frame(), 4, "scene frame must remain untouched");

                for (name, id) in [
                    ("Boot", solid_id),
                    ("Follower", follower_id),
                    ("Child", child_id),
                ] {
                    let poses = &sampled[&id];
                    assert_eq!(poses.len(), 121);
                    for &frame in &check_frames {
                        let got = &poses[frame as usize];
                        let want = &expected[&(name, frame)];
                        for axis in 0..3 {
                            assert!(
                                (got.location[axis] - want.location[axis]).abs() < 1e-4,
                                "{name} frame {frame} loc[{axis}]: got {:?}, want {:?}",
                                got.location,
                                want.location
                            );
                            assert!(
                                (got.rotation[axis] - want.rotation[axis]).abs() < 1e-4,
                                "{name} frame {frame} rot[{axis}]: got {:?}, want {:?}",
                                got.rotation,
                                want.rotation
                            );
                            assert!(
                                (got.scale[axis] - want.scale[axis]).abs() < 1e-4,
                                "{name} frame {frame} scale[{axis}]: got {:?}, want {:?}",
                                got.scale,
                                want.scale
                            );
                        }
                    }
                }
                // Confirm the constrained follower actually moved with Boot.
                assert!((sampled[&follower_id][120].location[0] - 6.0).abs() < 1e-4);
                assert!((sampled[&child_id][120].location[1] - (-3.0 + 1.5)).abs() < 1e-4);

                let recv_poses = &sampled[&recv_id];
                assert_eq!(recv_poses.len(), 1);
                assert_eq!(recv_poses[0].location, [3.0, -2.0, 0.5]);
                Ok(())
            })
            .unwrap();
        });
    }

    fn build_complex_mix_cloth_graph() -> MaterialGraph {
        use ba_scene_graph::shader::Value::*;
        let mut g = MaterialGraph {
            nodes: std::collections::BTreeMap::new(),
            links: Vec::new(),
        };
        let geom = shader::add(&mut g, "geometry").unwrap();
        let weave = shader::add(&mut g, "noise_texture").unwrap();
        shader::set(&mut g, weave, "scale", F32(180.0)).unwrap();
        shader::set(&mut g, weave, "detail", F32(4.0)).unwrap();
        shader::set(&mut g, weave, "roughness", F32(0.6)).unwrap();
        shader::link(&mut g, geom, "position", weave, "vector").unwrap();

        let ao = shader::add(&mut g, "ambient_occlusion").unwrap();
        shader::set(&mut g, ao, "distance", F32(0.08)).unwrap();
        shader::set(&mut g, ao, "samples", I32(4)).unwrap();
        shader::set(&mut g, ao, "color", F3([0.09, 0.11, 0.08])).unwrap();

        let bump = shader::add(&mut g, "bump").unwrap();
        shader::set(&mut g, bump, "strength", F32(0.35)).unwrap();
        shader::set(&mut g, bump, "distance", F32(0.002)).unwrap();
        shader::link(&mut g, weave, "fac", bump, "height").unwrap();

        let diff = shader::add(&mut g, "diffuse_bsdf").unwrap();
        shader::set(&mut g, diff, "roughness", F32(0.85)).unwrap();
        shader::link(&mut g, ao, "color", diff, "color").unwrap();
        shader::link(&mut g, bump, "normal", diff, "normal").unwrap();

        let gloss = shader::add(&mut g, "glossy_bsdf").unwrap();
        shader::set(&mut g, gloss, "color", F3([0.22, 0.24, 0.26])).unwrap();
        shader::set(&mut g, gloss, "roughness", F32(0.32)).unwrap();
        shader::link(&mut g, bump, "normal", gloss, "normal").unwrap();

        let mix = shader::add(&mut g, "mix_shader").unwrap();
        shader::set(&mut g, mix, "fac", F32(0.28)).unwrap();
        shader::link(&mut g, diff, "BSDF", mix, "closure1").unwrap();
        shader::link(&mut g, gloss, "BSDF", mix, "closure2").unwrap();
        shader::link(&mut g, mix, "closure", 0, "surface").unwrap();
        g
    }

    fn assert_contact_graph_invariants(g: &MaterialGraph) {
        use ba_scene_graph::shader::Value::{F3, F32, Str};
        assert!(has_snow_contact_shader(g));
        // Must encode and pass strict BSG1 DAG, socket-type, and orphan checks.
        let (bytes, strings) = g.encode().expect("spliced graph must encode cleanly");
        let decoded = MaterialGraph::decode(&bytes, &strings).expect("decode spliced graph");
        assert!(has_snow_contact_shader(&decoded));

        for name in ["snow_pack", "snow_wet", "snow_stain"] {
            let found = g.nodes.values().any(|n| {
                n.ty == "attribute"
                    && n.params.get("attribute") == Some(&Str(name.to_owned()))
                    && n.params.get("missing") == Some(&F3([0.0, 0.0, 0.0]))
                    && n.params.get("missing_alpha") == Some(&F32(0.0))
            });
            assert!(found, "missing zero-default attribute node {name}");
        }
        // Every bump node strength must stay strictly within [0, 1] for Cycles 5.3.
        for node in g.nodes.values().filter(|n| n.ty == "bump") {
            if let Some(F32(s)) = node.params.get("strength") {
                assert!((0.0..=1.0).contains(s), "bump strength out of [0, 1]: {s}");
            }
        }
    }

    #[test]
    fn splice_snow_contact_shader_principled_complex_idempotent_and_skips_builtin() {
        use ba_scene_graph::shader::Value::F32;

        // (a) Simple Principled PBR material, 5x idempotency.
        let mut pbr = MaterialGraph::principled([0.12, 0.15, 0.09]);
        shader::set(&mut pbr, 1, "roughness", F32(0.78)).unwrap();
        let orig_nodes = pbr.nodes.len();
        assert!(splice_snow_contact_shader(&mut pbr, "OliveCloth").unwrap());
        assert!(pbr.nodes.len() > orig_nodes);
        assert_contact_graph_invariants(&pbr);
        let (n1, l1) = (pbr.nodes.len(), pbr.links.len());
        for _ in 0..4 {
            assert!(!splice_snow_contact_shader(&mut pbr, "OliveCloth").unwrap());
            assert_eq!((pbr.nodes.len(), pbr.links.len()), (n1, l1));
        }

        // Principled with linked base_color/roughness and existing coat > 0
        // preserves custom coat_ior and coat_roughness.
        let mut coated = MaterialGraph::principled([0.2, 0.05, 0.05]);
        let tex = shader::add(&mut coated, "noise_texture").unwrap();
        shader::link(&mut coated, tex, "color", 1, "base_color").unwrap();
        shader::link(&mut coated, tex, "fac", 1, "roughness").unwrap();
        shader::set(&mut coated, 1, "coat", F32(0.8)).unwrap();
        shader::set(&mut coated, 1, "coat_ior", F32(1.52)).unwrap();
        shader::set(&mut coated, 1, "coat_roughness", F32(0.04)).unwrap();
        assert!(splice_snow_contact_shader(&mut coated, "TruckPaint").unwrap());
        assert_contact_graph_invariants(&coated);
        assert_eq!(coated.nodes[&1].params.get("coat_ior"), Some(&F32(1.52)));
        assert_eq!(
            coated.nodes[&1].params.get("coat_roughness"),
            Some(&F32(0.04))
        );

        // (b) Complex multi-node MixShader + AmbientOcclusion + Bump graph, 5x idempotency.
        let mut complex = build_complex_mix_cloth_graph();
        let complex_orig_nodes = complex.nodes.len();
        assert!(splice_snow_contact_shader(&mut complex, "WovenCloth").unwrap());
        assert!(complex.nodes.len() > complex_orig_nodes);
        assert_contact_graph_invariants(&complex);
        assert!(
            complex.nodes.values().any(|n| n.ty == "fresnel"),
            "non-Principled splice must include wet Fresnel coat"
        );
        let (cn1, cl1) = (complex.nodes.len(), complex.links.len());
        for _ in 0..4 {
            assert!(!splice_snow_contact_shader(&mut complex, "WovenCloth").unwrap());
            assert_eq!((complex.nodes.len(), complex.links.len()), (cn1, cl1));
        }

        // (c) Built-in snow materials are strictly skipped.
        for name in [
            "Snow.Look",
            "Snow.Look.Custom",
            "Snow.Cling",
            "Snow.Flake",
            "Snow.Powder",
            "BA Snow",
            "BA Snow.001",
        ] {
            let mut g = MaterialGraph::principled([0.95; 3]);
            let before = (g.nodes.len(), g.links.len());
            assert!(
                !splice_snow_contact_shader(&mut g, name).unwrap(),
                "{name} must be skipped"
            );
            assert_eq!((g.nodes.len(), g.links.len()), before);
        }
    }

    #[test]
    fn splice_snow_contact_engine_material_idempotent_across_blend_reopen_and_bsg1() {
        use ba_core::dom::{Kind, NativeEngine};
        let mut eng = NativeEngine::new().unwrap();
        eng.file_reset(64, 64, 4, 24).unwrap();

        let pbr_h = eng.create(Kind::Material, "OlivePbr").unwrap();
        eng.enable_nodes(pbr_h).unwrap();
        let mix_h = eng.create(Kind::Material, "BumperMix").unwrap();
        let complex = build_complex_mix_cloth_graph();
        engine::shader_ops::install_material_graph(&mut eng, mix_h, &complex, None).unwrap();
        let snow_h = eng.create(Kind::Material, "Snow.Look").unwrap();
        eng.enable_nodes(snow_h).unwrap();
        let cling_h = eng.create(Kind::Material, "Snow.Cling").unwrap();
        eng.enable_nodes(cling_h).unwrap();
        let ba_snow_h = eng.create(Kind::Material, "BA Snow").unwrap();
        eng.enable_nodes(ba_snow_h).unwrap();

        let counts = |e: &NativeEngine, m: ba_core::dom::Handle| {
            let t = e.node_tree(m).unwrap().unwrap();
            (e.nodes(t).unwrap().len(), e.links(t).unwrap().len())
        };

        // Splice both Principled and custom MixShader 5 times each.
        assert!(splice_snow_contact_engine_material(&mut eng, pbr_h).unwrap());
        assert!(has_snow_contact_engine_material(&eng, pbr_h));
        let pbr_counts = counts(&eng, pbr_h);
        for _ in 0..4 {
            assert!(!splice_snow_contact_engine_material(&mut eng, pbr_h).unwrap());
            assert_eq!(counts(&eng, pbr_h), pbr_counts);
        }

        assert!(splice_snow_contact_engine_material(&mut eng, mix_h).unwrap());
        assert!(has_snow_contact_engine_material(&eng, mix_h));
        let mix_counts = counts(&eng, mix_h);
        for _ in 0..4 {
            assert!(!splice_snow_contact_engine_material(&mut eng, mix_h).unwrap());
            assert_eq!(counts(&eng, mix_h), mix_counts);
        }

        // Built-in snow materials skipped untouched.
        for h in [snow_h, cling_h, ba_snow_h] {
            let before = counts(&eng, h);
            assert!(!splice_snow_contact_engine_material(&mut eng, h).unwrap());
            assert!(!has_snow_contact_engine_material(&eng, h));
            assert_eq!(counts(&eng, h), before);
        }

        // Save to .blend and reopen: marker persists and re-splice is a no-op.
        let tmp = tempfile::tempdir().unwrap();
        let blend = tmp.path().join("contact_splice.blend");
        eng.flush_deferred().unwrap();
        eng.file_save(&blend, false, false).unwrap();

        let mut reopened = NativeEngine::new().unwrap();
        reopened.file_open(&blend).unwrap();
        for (name, expected) in [("OlivePbr", pbr_counts), ("BumperMix", mix_counts)] {
            let h = reopened.find(Kind::Material, name).unwrap();
            assert!(
                has_snow_contact_engine_material(&reopened, h),
                "{name} lost {SNOW_CONTACT_MARKER} marker across .blend reopen"
            );
            assert!(!splice_snow_contact_engine_material(&mut reopened, h).unwrap());
            assert_eq!(counts(&reopened, h), expected);
        }

        // Export to BSG1 after attaching both materials to meshes to prove
        // blend_bridge lowers every spliced node and link into valid Cycles BSG1.
        let mut overlay = crate::engine::overlay::EngineOverlay::default();
        let bsg = tmp.path().join("scene.bsg");
        let bin = tmp.path().join("scene.bin");
        let bsg_c = std::ffi::CString::new(bsg.to_str().unwrap()).unwrap();
        let bin_c = std::ffi::CString::new(bin.to_str().unwrap()).unwrap();
        crate::with_engine_scene_overlay(&mut reopened, &mut overlay, |es| unsafe {
            let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let tris: [u32; 3] = [0, 1, 2];
            for (obj_name, mat_name) in [("A", "OlivePbr"), ("B", "BumperMix")] {
                let on = std::ffi::CString::new(obj_name).unwrap();
                let mn = std::ffi::CString::new(mat_name).unwrap();
                let mut oid = 0u32;
                let mut mid = 0u32;
                assert_eq!(
                    crate::ba_scene_add_mesh(es, on.as_ptr(), verts.as_ptr(), 3, tris.as_ptr(), 1, &mut oid),
                    BaStatus::Ok
                );
                assert_eq!(
                    crate::ba_scene_find_material(es, mn.as_ptr(), &mut mid),
                    BaStatus::Ok
                );
                assert_eq!(crate::ba_scene_assign(es, oid, mid), BaStatus::Ok);
            }
            assert_eq!(
                crate::ba_scene_export_bsg1(es, bsg_c.as_ptr(), bin_c.as_ptr(), 64, 64, 4),
                BaStatus::Ok,
                "BSG1 export failed: {}",
                crate::last_error_string()
            );
        });
        assert!(bsg.metadata().unwrap().len() > 0);
    }
}
