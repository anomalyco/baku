//! Strictly 16-byte-aligned `#[repr(C)]` GPU structs mirroring all standalone `.wgsl` shaders.
//!
//! Every struct here avoids packed `vec3` arrays and satisfies WGSL std140/std430 alignment
//! across Linux Vulkan, macOS Metal, and Windows DX12.

use bytemuck::{Pod, Zeroable};

/// Liquid particle with full 3x3 APIC affine velocity matrix `C` (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    /// `xyz` = world position (m), `w` = particle mass (kg).
    pub pos_mass: [f32; 4],
    /// `xyz` = velocity (m/s), `w` = rest volume / current density ratio.
    pub vel_vol: [f32; 4],
    /// `xyz` = APIC matrix `C` row 0, `w` = wall-wetness / adhesion state [0..1].
    pub c0_wet: [f32; 4],
    /// `xyz` = APIC matrix `C` row 1, `w` = particle age (seconds), or negative packed phase coordinates.
    pub c1_age: [f32; 4],
    /// `xyz` = APIC matrix `C` row 2, `w` = flags bitcast (`u32`: bit0=active, bit1=stuck, bit2=spawn, 3..18=emission phase).
    pub c2_flags: [f32; 4],
}

/// Secondary spray / foam / bubble particle (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuWhitewater {
    /// `xyz` = world position (m), `w` = remaining lifetime (s; <= 0 inactive).
    pub pos_life: [f32; 4],
    /// `xyz` = velocity (m/s), `w` = kind (0.0=spray, 1.0=foam, 2.0=bubble).
    pub vel_kind: [f32; 4],
    /// `x` = radius (m), `y` = initial lifetime (s), `z` = birth time (s), `w` = stable pool slot.
    pub meta: [f32; 4],
}

/// Uniform parameters for Liquid P2G, Grid Update, Pressure, G2P, and Whitewater (400 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuSimParams {
    /// `nx, ny, nz, particle_count`.
    pub grid_dims: [u32; 4],
    /// `min_x, min_y, min_z, dx`.
    pub domain_min_dx: [f32; 4],
    /// `max_x, max_y, max_z, inv_dx`.
    pub domain_max_inv_dx: [f32; 4],
    /// `gx, gy, gz, dt`.
    pub gravity_dt: [f32; 4],
    /// `rest_density, bulk_modulus, viscosity, surface_tension`.
    pub fluid_phys: [f32; 4],
    /// `shear_thinning_n, yield_stress, flip_ratio, max_speed`.
    pub rheology: [f32; 4],
    /// `adhesion_strength, contact_angle_cos, wall_friction, detach_velocity`.
    pub adhesion_a: [f32; 4],
    /// `rivulet_aniso, band_voxels, pin_noise, kinetic_friction_ratio`.
    pub adhesion_b: [f32; 4],
    /// `emit_vel_thresh, emit_crest_thresh, air_drag, max_whitewater_f32`.
    pub whitewater_cfg: [f32; 4],
    /// `wind_x, wind_y, wind_z, vortex_strength`.
    pub force_field: [f32; 4],
    /// `boundary_mask, substep_index, frame_index, max_particles`.
    pub bounds_flags: [u32; 4],
    /// `time_s, spray_radius_min_m, adhesion_yield_stress, secondary_lifetime_s`.
    pub extra: [f32; 4],
    /// Downstream dry witness; min.w enables checking this substep.
    pub witness_min: [f32; 4],
    /// xyz: witness maximum; w: maximum spray radius in metres.
    pub witness_max: [f32; 4],
    pub foam_a: [f32; 4],
    pub foam_b: [f32; 4],
    /// One column per phase. A zero base density selects the V4 fast path.
    pub densities: [f32; 4],
    pub viscosities: [f32; 4],
    pub exponents: [f32; 4],
    pub yields: [f32; 4],
    pub tensions: [f32; 4],
    pub mixing: [f32; 4],
    pub zero_mu: [f32; 4],
    pub inf_mu: [f32; 4],
    /// Zero disables the bounded law independently for each phase.
    pub seconds: [f32; 4],
}

/// Uniform parameters for EmberGen-class Gas/Smoke/Fire compute passes (160 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuGasParams {
    /// `nx, ny, nz, emitter_count`.
    pub grid_dims: [u32; 4],
    /// `min_x, min_y, min_z, dx`.
    pub domain_min_dx: [f32; 4],
    /// `gx, gy, gz, dt`.
    pub gravity_dt: [f32; 4],
    /// `buoyancy_alpha, buoyancy_beta, ambient_temp_k, vorticity_eps`.
    pub buoyancy_vort: [f32; 4],
    /// `density_diss, temp_cooling, fuel_diss, flame_diss`.
    pub dissipation: [f32; 4],
    /// `ignition_temp_k, burn_rate, heat_release_k, soot_rate`.
    pub combustion: [f32; 4],
    /// `expansion_rate, wind_x, wind_y, wind_z`.
    pub expansion_wind: [f32; 4],
    /// `rad_cooling, vel_damping, maccormack_f32, time_s`.
    pub radiative: [f32; 4],
    /// `boundary_mask, frame_index, substep_index, sor_parity`.
    pub bounds_flags: [u32; 4],
    /// `sor_omega, max_speed, inv_dx, collider_count_f32`.
    pub sor_extra: [f32; 4],
}

/// Gas/smoke/fire voxel emitter on GPU (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuGasEmitter {
    /// `shape (0=Sphere,1=Box,2=Cylinder,3=Jet), active, seed, pad`.
    pub shape_flags: [u32; 4],
    /// `xyz` = center, `w` = radius.
    pub pos_radius: [f32; 4],
    /// `xyz` = half-extents or jet direction, `w` = emission strength.
    pub extents_rate: [f32; 4],
    /// `density, temperature_k, fuel, speed`.
    pub fields: [f32; 4],
}

/// Analytic collider primitive for GPU narrow-band SDF & moving-wall velocity voxelization (128 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuColliderPrim {
    /// Kind (0..4 analytic, 5 keyed mesh), wall flags, keyed marker
    /// (BVH root for meshes), packed wetting chart range.
    pub kind_flags: [u32; 4],
    /// `xyz` = center or plane unit normal, `w` = plane offset or radius.
    pub p0: [f32; 4],
    /// `xyz` = half-extents or capsule endpoint B, `w` = height/radius2.
    pub p1: [f32; 4],
    /// `xyz` = linear velocity (m/s), `w` = adhesion override (<0 uses domain default).
    pub vel_lin: [f32; 4],
    /// `xyz` = angular velocity (rad/s), `w` = friction override (<0 uses domain default).
    pub vel_ang_adh: [f32; 4],
    /// Substep endpoint rotation (unit quaternion, xyzw).
    pub rotation: [f32; 4],
    /// World-space pivot at rest.
    pub pivot: [f32; 4],
    /// Translation of the pivot at the substep end, metres.
    pub translation: [f32; 4],
}

/// Uniform parameters for GPU Anisotropic PCA SDF + Narrow-Band Smoothing + Marching Cubes (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuSurfaceParams {
    /// `nx, ny, nz, particle_count`.
    pub grid_dims: [u32; 4],
    /// `min_x, min_y, min_z, dx`.
    pub domain_min_dx: [f32; 4],
    /// `particle_radius_vox, iso_level, aniso_kr, smooth_weight`.
    pub kernel: [f32; 4],
    /// `max_vertices, max_triangles, use_anisotropic (0/1), pass_index`.
    pub caps: [u32; 4],
    /// Surface page table dimensions, page count and capacity.
    pub band: [u32; 4],
}

/// Extracted fluid surface mesh vertex with smooth normal and motion-blur velocity (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuMeshVertex {
    /// `xyz` = world position (m), `w` = 1.0.
    pub pos: [f32; 4],
    /// `xyz` = unit normal, `w` = mean curvature.
    pub normal: [f32; 4],
    /// `xyz` = velocity (m/s) for Cycles motion blur, `w` = wetness/foam factor.
    pub velocity: [f32; 4],
}

/// GPU indirect compute dispatch arguments (16 bytes; hardware reads first 12 bytes `x, y, z`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuDispatchArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub _pad: u32,
}

/// Sparse 8^3-brick page table & active brick compaction uniforms (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuSparseParams {
    /// `nx, ny, nz, brick_dim (8)`.
    pub grid_dims: [u32; 4],
    /// `nbx, nby, nbz, total_bricks`.
    pub brick_dims: [u32; 4],
    /// `max_active_bricks, particle_count, mode (0=liquid,1=gas), threshold_bits`.
    pub pool: [u32; 4],
    /// `min_x, min_y, min_z, inv_dx`.
    pub domain_min_inv_dx: [f32; 4],
}

/// GPU atomic counters (32 bytes). MC and liquid own separate buffers.
/// Liquid reuses the first three lanes for rejected births and primary /
/// secondary substep hits inside the optional dry witness.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuCounters {
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub active_cell_count: u32,
    pub whitewater_count: u32,
    pub active_brick_count: u32,
    pub overflow_flags: u32,
    pub max_speed_fixed: u32,
    pub stuck_particle_count: u32,
}

/// Uniform parameters for shared `pressure_solve.wgsl` (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuPressureParams {
    /// `nx, ny, nz, mode (0=liquid free-surface, 1=gas all-fluid)`.
    pub grid_dims: [u32; 4],
    /// `dx, inv_dx, dt, rest_density`.
    pub domain_dx: [f32; 4],
    /// `sor_omega, max_speed, expansion_scale, pad`.
    pub solver: [f32; 4],
    /// `boundary_mask, parity, warm_start, pad`.
    pub flags: [u32; 4],
}

/// Uniform parameters for `morton_sort.wgsl` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuSortParams {
    /// `particle_count, padded_pow2, k_stage, j_step`.
    pub counts: [u32; 4],
    /// `min_x, min_y, min_z, inv_dx`.
    pub domain_min_inv_dx: [f32; 4],
    /// `nx, ny, nz, pad`.
    pub grid_dims: [u32; 4],
}

/// Uniform parameters for `collider_sdf.wgsl` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuColliderParams {
    /// `nx, ny, nz, prim_count`.
    pub grid_dims: [u32; 4],
    /// `min_x, min_y, min_z, dx`.
    pub domain_min_dx: [f32; 4],
    /// `band_bits (frozen=1, keyed=2), primitive_offset, sweep_distance_bits, chart_count`.
    pub flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuPressureParams>() == 64);
const _: () = assert!(std::mem::size_of::<GpuSortParams>() == 48);
const _: () = assert!(std::mem::size_of::<GpuColliderParams>() == 48);

/// Fixed-point momentum scaling constants shared between Rust and `liquid_p2g.wgsl` / `liquid_grid_update.wgsl`.
pub const FIXED_POINT_MASS_SCALE: f32 = 262_144.0;
pub const FIXED_POINT_VEL_SCALE: f32 = 4_096.0;

// Compile-time WGSL 16-byte alignment & exact size assertions.
const _: () = assert!(std::mem::size_of::<GpuParticle>() == 80);
const _: () = assert!(std::mem::size_of::<GpuWhitewater>() == 48);
const _: () = assert!(std::mem::size_of::<GpuSimParams>() == 400);
const _: () = assert!(std::mem::size_of::<GpuGasParams>() == 160);
const _: () = assert!(std::mem::size_of::<GpuGasEmitter>() == 64);
const _: () = assert!(std::mem::size_of::<GpuColliderPrim>() == 128);
const _: () = assert!(std::mem::size_of::<GpuSurfaceParams>() == 80);
const _: () = assert!(std::mem::size_of::<GpuMeshVertex>() == 48);
const _: () = assert!(std::mem::size_of::<GpuDispatchArgs>() == 16);
const _: () = assert!(std::mem::size_of::<GpuSparseParams>() == 64);
const _: () = assert!(std::mem::size_of::<GpuCounters>() == 32);
